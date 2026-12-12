"""質數辨認任務（task=prime）：獨立研究軌，不屬於 RSA 七級流程。

Jack 2026-12-08 授權將此任務接進既有 NeuroRSA 序列模型。最小接線設計：

* 輸入重用既有三欄版面 ``(None, None, n)``：n 放 c 欄、a/b 全為 MASK，
  序列長度 ``2*bits+1``，與 ``ModelConfig.widths`` 一致；凍結核心
  （domain/encoding/model）零改動。
* 目標是 1 bit（1=質數、0=複合）進既有分類頭；bit 頭結構性使用全 IGNORE
  目標，``losses()`` 的 numeric 項恆退化為 0，不加新 loss、不加新 head。
* 資料集載入讀 primality manifest（schema 3），逐檔驗證 SHA-256 與列數，
  並精確镜像 ``tools/generate_primes.assign_splits``（shuffle(range(rows))
  加 80/10/10）重建 splits。
* 評估為獨立實作（1-bit exact match、按 source 分層、基準線與 Wilson CI）；
  不重用 RSA benchmark 的 ABC 語義，不碰 gate_pool_v1/blind_eval，
  也不產出任何「七級進度」宣稱。
"""

import json
import math
import random
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from .artifact import atomic_output
from .benchmark import wilson
from .dataset_store import write_json
from .domain import MODULUS_PROFILES
from .encoding import CLS, IGNORE, MASK, encode
from .model import ModelConfig, NeuroRSA
from .quantization import PRECISIONS, QUANTIZED_PRECISIONS
from .training import losses, training_environment

TASK_NAME = "prime"
SPLITS = ("train", "validation", "test")
UNIVERSE_SPLIT_SEED = 42


@dataclass(frozen=True)
class PrimeSplit:
    """質數任務的一個 split。

    tokens: (N, sum(widths)+1) int64；labels: (N,) ∈ {0, 1}；
    strata: 每列的分層標籤（資料集為 source 欄，全宇宙模式為 prime/composite）。
    沒有 targets 欄：bit 頭在本任務結構性不受監督，目標於訓練時即場生成。
    """

    name: str
    tokens: torch.Tensor
    labels: torch.Tensor
    strata: tuple[str, ...]
    widths: tuple[int, int, int]

    def __len__(self) -> int:
        return len(self.labels)

    def rows(self, index: Tensor) -> tuple[Tensor, Tensor]:
        return self.tokens[index], self.labels[index]

    def ignore_targets(self, batch_size: int) -> Tensor:
        # Jack 2026-12-08 授權：bit 頭不受監督，全 IGNORE 使 losses() 的 numeric 項恆為 0。
        return torch.full((batch_size, sum(self.widths) + 1), IGNORE, dtype=torch.long)


def prime_widths(bits: int) -> tuple[int, int, int]:
    """镜像 ModelConfig.widths：(bits//2, bits//2, bits)。"""
    if type(bits) is not int or bits not in MODULUS_PROFILES:
        raise ValueError(f"modulus_bits must be one of {MODULUS_PROFILES}")
    return bits // 2, bits // 2, bits


def encode_prime(value: int, widths: tuple[int, int, int]) -> list[int]:
    """質數任務輸入編碼：n 放 c 欄，a/b 為 MASK（Jack 2026-12-08 授權）。"""
    return encode((None, None, value), widths)


def encode_values(values: list[int], widths: tuple[int, int, int]) -> Tensor:
    """批次編碼整數列為 token 矩陣（numpy 快速路徑，语义與 encode_prime 一致）。"""
    bits = widths[2]
    length = sum(widths) + 1
    prefix = [CLS] + [MASK] * (length - 1 - bits)
    tokens = np.empty((len(values), length), dtype=np.int64)
    tokens[:, : length - bits] = prefix
    for row, value in enumerate(values):
        if not 0 <= value < 1 << bits:
            raise ValueError("input does not fit the encoder capacity")
        tokens[row, length - bits:] = np.frombuffer(f"{value:0{bits}b}".encode("ascii"), dtype=np.uint8) - 48
    return torch.from_numpy(tokens)


def split_indices(total: int, split_seed: int) -> dict[str, list[int]]:
    """精確镜像 tools/generate_primes.assign_splits：shuffle(range(total)) 後 80/10/10 索引切。"""
    n_train = (total * 8) // 10
    n_val = total // 10
    order = list(range(total))
    random.Random(split_seed).shuffle(order)
    return {"train": order[:n_train],
            "validation": order[n_train:n_train + n_val],
            "test": order[n_train + n_val:]}


def load_prime_manifest(root: Path) -> dict:
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{manifest_path} is not a primality dataset manifest")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("schema_version") != 3:
        raise ValueError("primality manifest must use schema_version 3")
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("primality manifest lists no data files")
    return manifest


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return file_digest(stream, sha256).hexdigest()


def load_prime_dataset(root: Path, *, bits: int, split_seed: int | None = None) -> dict[str, PrimeSplit]:
    """載入 primality manifest（schema 3）重建 80/10/10 splits；驗證 SHA-256、列數與 label/kind 一致性。"""
    root = Path(root)
    manifest = load_prime_manifest(root)
    widths = prime_widths(bits)
    prefix = f"{bits}/"
    entries = {relative: entry for relative, entry in manifest["files"].items()
               if relative.startswith(prefix)}
    if not entries:
        raise ValueError(f"primality manifest has no {bits}-bit files")
    if split_seed is None:
        split_seed = int(manifest.get("split_seed", UNIVERSE_SPLIT_SEED))
    rows_by_split: dict[str, list[tuple[int, int, str]]] = {name: [] for name in SPLITS}
    for relative in sorted(entries):
        entry = entries[relative]
        kind = entry.get("kind")
        if kind not in {"primes", "composites"}:
            raise ValueError(f"{relative}: unknown file kind {kind!r}")
        path = root / relative
        if not path.is_file():
            raise ValueError(f"primality data file is missing: {relative}")
        if file_sha256(path) != entry.get("sha256"):
            raise ValueError(f"{relative} does not match its manifest SHA-256")
        expected_rows = entry.get("rows")
        expected_splits = entry.get("splits") or {}
        values: list[int] = []
        labels: list[int] = []
        strata: list[str] = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row["n"]
                if not isinstance(text, str) or not text.isdigit():
                    raise ValueError(f"{relative}: n must be a decimal string")
                value = int(text)
                if value.bit_length() != int(row.get("bits", bits)) or value.bit_length() > bits:
                    raise ValueError(f"{relative}: row does not carry exactly {bits}-bit values")
                label = int(row["label"])
                if (kind == "primes") != bool(label):
                    raise ValueError(f"{relative}: label disagrees with file kind")
                source = row.get("source")
                strata.append(source if isinstance(source, str) and source else "unattributed")
                values.append(value)
                labels.append(label)
        if expected_rows is not None and len(values) != expected_rows:
            raise ValueError(f"{relative}: expected {expected_rows} rows, found {len(values)}")
        indices = split_indices(len(values), split_seed)
        for name in SPLITS:
            if name in expected_splits and len(indices[name]) != expected_splits[name]:
                raise ValueError(f"{relative}: split {name} does not match its manifest count")
            for index in indices[name]:
                rows_by_split[name].append((values[index], labels[index], strata[index]))
    splits = {}
    for name in SPLITS:
        rows = rows_by_split[name]
        splits[name] = PrimeSplit(
            name=name,
            tokens=encode_values([value for value, _, _ in rows], widths),
            labels=torch.tensor([label for _, label, _ in rows], dtype=torch.long),
            strata=tuple(stratum for _, _, stratum in rows),
            widths=widths,
        )
    return splits


def build_prime_universe(bits: int, split_seed: int = UNIVERSE_SPLIT_SEED) -> dict[str, PrimeSplit]:
    """16-bit 健全性軌：列舉 [0, 2**bits) 全宇宙，gmpy2 標號（不可按時退回 domain.is_prime）。"""
    widths = prime_widths(bits)
    total = 1 << bits
    try:
        from gmpy2 import is_prime as gmpy_is_prime

        labels = [int(bool(gmpy_is_prime(value))) for value in range(total)]
    except ImportError:
        from .domain import is_prime

        labels = [int(is_prime(value)) for value in range(total)]
    indices = split_indices(total, split_seed)
    splits = {}
    for name in SPLITS:
        rows = indices[name]
        splits[name] = PrimeSplit(
            name=name,
            tokens=encode_values(rows, widths),
            labels=torch.tensor([labels[value] for value in rows], dtype=torch.long),
            strata=tuple("prime" if labels[value] else "composite" for value in rows),
            widths=widths,
        )
    return splits


@dataclass(frozen=True)
class PrimeSettings:
    seed: int = 42
    batch_size: int = 64
    learning_rate: float = 3e-4
    seconds: float = 600.0
    validation_every_seconds: float = 60.0
    validation_subsample: int = 4096
    report_every: int = 100
    accumulation_steps: int = 1
    precision: str = "fp32"
    split_seed: int | None = None
    # Jack 2026-12-08 授权：16-bit 全宇宙质数仅占 ~10%，均匀采样会让二元交叉熵
    # 坍缩到多数类（实测 prime 层准确率 0）；balanced 每批对半抽质数/合数。
    sampling: str = "balanced"

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**63 or (self.split_seed is not None and not 0 <= self.split_seed < 2**63):
            raise ValueError("seeds must be in [0, 2**63)")
        if min(self.batch_size, self.report_every, self.accumulation_steps, self.validation_subsample) < 1:
            raise ValueError("batch size, report interval, accumulation and subsample must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        if not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("seconds must be finite and positive")
        if not math.isfinite(self.validation_every_seconds) or self.validation_every_seconds <= 0:
            raise ValueError("validation cadence must be finite and positive")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
        if self.sampling not in {"balanced", "uniform"}:
            raise ValueError("sampling must be 'balanced' or 'uniform'")


@torch.inference_mode()
def evaluate_prime(model: NeuroRSA, split: PrimeSplit, device: torch.device, batch_size: int) -> dict:
    """質數任務評估：1-bit exact match（等於分類準確率）、按分層報告、基準線與 Wilson CI。"""
    model.eval()
    started = perf_counter()
    predictions = []
    for batch in split.tokens.split(batch_size):
        classes, _ = model(batch.to(device))
        predictions.append(classes.argmax(dim=-1).cpu())
    predicted = torch.cat(predictions)
    labels = split.labels
    correct = predicted.eq(labels)
    total = len(split)
    matches = int(correct.sum())
    by_stratum: dict[str, list[int]] = {}
    for row, stratum in enumerate(split.strata):
        by_stratum.setdefault(stratum, []).append(row)
    strata = {}
    for stratum, rows in sorted(by_stratum.items()):
        index = torch.tensor(rows)
        stratum_matches = int(correct[index].sum())
        strata[stratum] = {"examples": len(rows), "exact_matches": stratum_matches,
                           "accuracy": stratum_matches / len(rows), "ci95": wilson(stratum_matches, len(rows))}
    primes = int(labels.sum())
    seconds = perf_counter() - started
    return {
        "examples": total,
        "prime_examples": primes,
        "composite_examples": total - primes,
        "exact_matches": matches,
        "exact_match": matches / total,
        "cls_acc": matches / total,
        "ci95": wilson(matches, total),
        "baselines": {"random_guess": 0.5, "all_prime_guess": primes / total,
                      "all_composite_guess": (total - primes) / total,
                      "majority_guess": max(primes, total - primes) / total},
        "strata": strata,
        "model_seconds": seconds,
        "samples_per_second": total / max(seconds, 1e-9),
    }


def prime_latency(model: NeuroRSA, split: PrimeSplit, device: torch.device, sample_limit: int = 32,
                  seed: int = 0) -> dict:
    """單樣本推論延遲（p50/p95 ms），输出形状镜像 benchmark.latency_sample。"""
    model.eval()
    rows = random.Random(seed).sample(range(len(split)), min(sample_limit, len(split)))
    times = []
    with torch.inference_mode():
        for row in rows:
            token = split.tokens[row:row + 1].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            model(token)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((perf_counter() - started) * 1000.0)
    quantiles = torch.quantile(torch.tensor(times, dtype=torch.float64),
                               torch.tensor([0.5, 0.95], dtype=torch.float64)).tolist()
    return {"samples": len(times), "p50_ms": quantiles[0], "p95_ms": quantiles[1]}


def train_prime(model_config: ModelConfig, settings: PrimeSettings, device: torch.device, *,
                output: Path, dataset: Path | None = None, universe_bits: int | None = None) -> dict:
    """質數任務的時間預算訓練迴路（Jack 2026-12-08 授權之獨立研究軌）。

    与 training.train 不同：這是 wall-clock 預算（--seconds）而非 step 數，
    評估走 evaluate_prime（1-bit 語義），且不發布 .nrsa 套件——質數模型不是
    RSA 求解器，不進 models/ 目录、不進七級流程。
    """
    output = Path(output)
    if (output / "metrics.json").exists() or (output / "prime_checkpoint.pt").exists():
        raise ValueError(f"{output} already contains a prime run; choose another --output")
    if (dataset is None) == (universe_bits is None):
        raise ValueError("specify exactly one of --dataset or --universe-bits")
    output.mkdir(parents=True, exist_ok=True)
    bits = model_config.modulus_bits
    if universe_bits is not None and universe_bits != bits:
        raise ValueError("--universe-bits must equal --modulus-bits")
    if settings.precision == "bf16":
        if device.type != "cuda":
            raise ValueError("bf16 training requires a CUDA device with native BF16 support")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("the selected CUDA device does not support native BF16")

    data_started = perf_counter()
    if universe_bits is not None:
        split_seed = UNIVERSE_SPLIT_SEED if settings.split_seed is None else settings.split_seed
        splits = build_prime_universe(bits, split_seed)
        provenance = {"source": "exhaustive-universe", "bits": bits, "split_seed": split_seed,
                      "universe_size": 1 << bits}
    else:
        root = Path(dataset)
        manifest = load_prime_manifest(root)
        split_seed = int(manifest.get("split_seed", UNIVERSE_SPLIT_SEED)) if settings.split_seed is None \
            else settings.split_seed
        splits = load_prime_dataset(root, bits=bits, split_seed=split_seed)
        provenance = {"source": "primality-manifest", "manifest": str(root), "bits": bits, "split_seed": split_seed,
                      "manifest_sha256": sha256((root / "manifest.json").read_bytes()).hexdigest()}
    train_split, validation, test_split = splits["train"], splits["validation"], splits["test"]
    for split in splits.values():
        if len(split) < 2:
            raise ValueError(f"split {split.name} has fewer than two examples")
    prime_rows = (train_split.labels == 1).nonzero().flatten()
    composite_rows = (train_split.labels == 0).nonzero().flatten()
    if settings.sampling == "balanced" and (len(prime_rows) == 0 or len(composite_rows) == 0):
        raise ValueError("balanced sampling requires both classes in the train split")
    data_seconds = perf_counter() - data_started

    random.seed(settings.seed)
    np.random.seed(settings.seed % 2**32)
    torch.manual_seed(settings.seed)
    torch.use_deterministic_algorithms(True)
    environment = training_environment(device)
    generator = torch.Generator().manual_seed(settings.seed + 1)
    model = NeuroRSA(model_config, weight_bits=QUANTIZED_PRECISIONS.get(settings.precision)).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)

    # 中途驗證用固定種子子樣本，避免每次驗證吃掉訓練時間預算。
    if settings.validation_subsample < len(validation):
        rows = torch.tensor(sorted(random.Random(settings.seed + 7).sample(range(len(validation)),
                                                                          settings.validation_subsample)),
                             dtype=torch.long)
        intermediate = PrimeSplit("validation-subsample", validation.tokens[rows], validation.labels[rows],
                                  tuple(validation.strata[index] for index in rows.tolist()), validation.widths)
    else:
        intermediate = validation

    history: list[dict] = []
    validations: list[dict] = []
    step = draw_count = 0
    started = perf_counter()
    deadline = started + settings.seconds
    last_validation = started
    model.train()
    validations.append({"step": 0, **evaluate_prime(model, intermediate, device, settings.batch_size)})
    write_json(output / "validation.json", {"history": validations})
    while True:
        step_started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        class_total = numeric_total = 0.0
        for _ in range(settings.accumulation_steps):
            if settings.sampling == "balanced":
                # 對半抽質數/合數，抵銷全宇宙 9:1 的類別不平衡（1024-bit 訓練集本就平衡）。
                half = settings.batch_size // 2
                rows = torch.cat((prime_rows[torch.randint(len(prime_rows), (half,), generator=generator)],
                                  composite_rows[torch.randint(len(composite_rows),
                                                               (settings.batch_size - half,), generator=generator)]))
            else:
                rows = torch.randint(len(train_split), (settings.batch_size,), generator=generator)
            draw_count += len(rows)
            tokens, labels = train_split.rows(rows)
            tokens, labels = tokens.to(device), labels.to(device)
            targets = train_split.ignore_targets(settings.batch_size).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=settings.precision == "bf16"):
                classes, bit_outputs = model(tokens)
                classification, numeric = losses(classes, bit_outputs, labels, targets, None)
                scaled_loss = (classification + numeric) / settings.accumulation_steps
            scaled_loss.backward()
            class_total += classification.item()
            numeric_total += numeric.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        record = {"step": step, "classification_loss": class_total / settings.accumulation_steps,
                  "numeric_loss": numeric_total / settings.accumulation_steps,
                  "elapsed_s": round(perf_counter() - started, 3),
                  "samples_per_second": settings.batch_size * settings.accumulation_steps /
                  max(1e-9, perf_counter() - step_started),
                  "memory_peak_mib": torch.cuda.max_memory_allocated(device) / 1024**2
                  if device.type == "cuda" else None}
        history.append(record)
        if step == 1 or step % settings.report_every == 0:
            print(json.dumps(record), flush=True)
        now = perf_counter()
        if now - last_validation >= settings.validation_every_seconds:
            validations.append({"step": step, **evaluate_prime(model, intermediate, device, settings.batch_size)})
            write_json(output / "validation.json", {"history": validations})
            model.train()
            last_validation = now
        if now >= deadline:
            break
    final_seconds = perf_counter() - started

    benchmark = {"validation": evaluate_prime(model, validation, device, settings.batch_size),
                 "test": evaluate_prime(model, test_split, device, settings.batch_size)}
    benchmark["latency"] = prime_latency(model, test_split, device)
    properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    metadata = {
        "run_id": output.name, "task": TASK_NAME, "finished": True,
        "architecture": model_config.as_dict(), "settings": asdict(settings),
        "widths": list(model_config.widths), "sequence_length": sum(model_config.widths) + 1,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "pci_bus_id": str(getattr(properties, "pci_bus_id", "") or "") if properties else None,
        "steps": step, "samples_drawn": draw_count,
        "train_seconds": round(final_seconds, 3), "budget_seconds": settings.seconds,
        "data_seconds": round(data_seconds, 3), "provenance": provenance,
        "splits": {name: len(split) for name, split in splits.items()},
        "environment": environment,
        "peak_vram_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
    }
    write_json(output / "metrics.json", {"run": metadata, "loss": history,
                                         "validation_history": validations, "benchmark": benchmark})
    with atomic_output(output / "prime_checkpoint.pt") as temporary:
        torch.save({"format_version": 1, "task": TASK_NAME, "step": step,
                    "configuration": {"architecture": model_config.as_dict(), "settings": asdict(settings)},
                    "model": model.state_dict()}, temporary)
    print(json.dumps({"output": str(output), "steps": step, "train_seconds": round(final_seconds, 3),
                      "validation": benchmark["validation"], "test": benchmark["test"]}, indent=2), flush=True)
    return {"run": metadata, "benchmark": benchmark}
