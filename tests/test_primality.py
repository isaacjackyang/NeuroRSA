"""質數辨認任務（task=prime）測試 — Jack 2026-12-08 授權之獨立研究軌。

只測質數軌自身：編碼版面、切分镜像、manifest 載入驗證、全宇宙建構、
訓練迴路冒煙、評估分層與 CLI 接線。不觸碰 RSA 七級流程或 gate_pool。
"""

import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import random

import pytest
import torch

from neurorsa.domain import is_prime
from neurorsa.encoding import CLS, MASK, encode
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.primality import (PrimeSettings, PrimeSplit, build_prime_universe, encode_prime,
                                encode_values, evaluate_prime, load_prime_dataset, prime_latency,
                                prime_widths, split_indices, train_prime)


def write_fixture_dataset(root, *, per_file=40, bits=16, split_seed=42, tamper=None):
    """在 tmp 目录建一个小型 schema-3 primality fixture（16-bit、sha256 正確）。"""
    root = Path(root)
    (root / str(bits)).mkdir(parents=True, exist_ok=True)
    candidates = list(range(1 << (bits - 1), 1 << bits))
    random.Random(7).shuffle(candidates)
    primes = [value for value in candidates if is_prime(value)][:per_file]
    composites = [value for value in candidates if not is_prime(value)][:per_file]
    assert len(primes) == per_file and len(composites) == per_file
    files = {}
    for name, kind, members, label, source in (
            ("primes", "primes", primes, 1, "next_prime_chain"),
            ("composites", "composites", composites, 0, "small_factor")):
        relative = f"{bits}/{name}_{bits}_fixture.jsonl"
        lines = []
        for index, value in enumerate(members):
            row = {"n": str(value), "label": label, "bits": bits, "source": source}
            if tamper == "label" and kind == "primes" and index == 0:
                row["label"] = 0
            lines.append(json.dumps(row))
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        (root / relative).write_bytes(payload)
        indices = split_indices(len(members), split_seed)
        files[relative] = {"kind": kind, "rows": len(members), "sha256": sha256(payload).hexdigest(),
                           "splits": {split_name: len(ids) for split_name, ids in indices.items()}}
    manifest = {"schema_version": 3, "dataset": "fixture", "split_seed": split_seed,
                "splits": {"train": 0.8, "validation": 0.1, "test": 0.1}, "files": files}
    if tamper == "schema":
        manifest["schema_version"] = 1
    if tamper == "sha":
        files[sorted(files)[0]]["sha256"] = "0" * 64
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def test_prime_widths_mirrors_model_config():
    for bits in (16, 512, 1024, 2048, 3072, 4096):
        assert prime_widths(bits) == ModelConfig(modulus_bits=bits).widths
    with pytest.raises(ValueError):
        prime_widths(17)


def test_encode_prime_places_n_in_c_field():
    widths = prime_widths(16)
    tokens = encode_prime(5, widths)
    assert tokens == encode((None, None, 5), widths)
    assert len(tokens) == 2 * 16 + 1
    assert tokens[0] == CLS
    assert tokens[1:-16] == [MASK] * 16
    assert tokens[-16:] == list(map(int, f"{5:016b}"))
    with pytest.raises(ValueError):
        encode_prime(1 << 16, widths)


def test_split_indices_mirror_generator():
    # 直接加载 tools/generate_primes.py 的 assign_splits 对照（非循环验证）。
    tool_path = Path(__file__).resolve().parents[1] / "tools" / "generate_primes.py"
    spec = importlib.util.spec_from_file_location("generate_primes_under_test", tool_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    total, seed = 500, 42
    values = list(range(1000, 1000 + total))
    expected = module.assign_splits(values, seed)
    splits = split_indices(total, seed)
    assert {name: {values[index] for index in ids} for name, ids in splits.items()} == expected
    combined = splits["train"] + splits["validation"] + splits["test"]
    assert sorted(combined) == list(range(total))


def test_load_prime_dataset_fixture(tmp_path):
    root = write_fixture_dataset(tmp_path / "data")
    splits = load_prime_dataset(root, bits=16)
    assert set(splits) == {"train", "validation", "test"}
    widths = prime_widths(16)
    assert {name: len(split) for name, split in splits.items()} == {"train": 64, "validation": 8, "test": 8}
    for split in splits.values():
        assert split.tokens.shape == (len(split), sum(widths) + 1)
        assert split.tokens.dtype == torch.int64
        assert set(split.labels.tolist()) <= {0, 1}
        assert len(split.strata) == len(split)
        assert split.widths == widths
        for label, stratum in zip(split.labels.tolist(), split.strata):
            assert (stratum == "next_prime_chain") == bool(label)
    # split_seed 可覆载；bits 与 manifest 目录不符时拒绝。
    assert load_prime_dataset(root, bits=16, split_seed=123)["train"] is not None
    with pytest.raises(ValueError, match="no 512-bit files"):
        load_prime_dataset(root, bits=512)


def test_load_prime_dataset_rejects_tampering(tmp_path):
    with pytest.raises(ValueError, match="SHA-256"):
        load_prime_dataset(write_fixture_dataset(tmp_path / "sha", tamper="sha"), bits=16)
    with pytest.raises(ValueError, match="schema_version"):
        load_prime_dataset(write_fixture_dataset(tmp_path / "schema", tamper="schema"), bits=16)
    with pytest.raises(ValueError, match="label disagrees"):
        load_prime_dataset(write_fixture_dataset(tmp_path / "label", tamper="label"), bits=16)


def test_build_prime_universe_16bit():
    splits = build_prime_universe(16, 42)
    assert {name: len(split) for name, split in splits.items()} == {"train": 52428, "validation": 6553, "test": 6555}
    labels = torch.cat([split.labels for split in splits.values()])
    assert int(labels.sum()) == 6542  # π(65536)，gmpy2 已独立验证
    strata_counts = {}
    for split in splits.values():
        for stratum in split.strata:
            strata_counts[stratum] = strata_counts.get(stratum, 0) + 1
    assert strata_counts == {"prime": 6542, "composite": 65536 - 6542}
    # 切分成员镜像生成器：validation tokens == encode_values(split_indices(...))
    indices = split_indices(65536, 42)
    assert torch.equal(splits["validation"].tokens, encode_values(indices["validation"], prime_widths(16)))


def test_prime_settings_validation():
    with pytest.raises(ValueError):
        PrimeSettings(seconds=0)
    with pytest.raises(ValueError):
        PrimeSettings(batch_size=0)
    with pytest.raises(ValueError):
        PrimeSettings(learning_rate=-1.0)
    with pytest.raises(ValueError):
        PrimeSettings(precision="int4")
    with pytest.raises(ValueError):
        PrimeSettings(sampling="stratified")


def test_evaluate_prime_strata_and_baselines():
    widths = prime_widths(16)
    values = [2, 3, 4, 5, 6, 7, 8, 9]
    labels = [1, 1, 0, 1, 0, 1, 0, 0]
    strata = ("prime", "prime", "small_factor", "prime", "small_factor", "prime", "semiprime_512x512",
              "small_factor")
    split = PrimeSplit("test", encode_values(values, widths), torch.tensor(labels), strata, widths)
    model = NeuroRSA(ModelConfig(hidden=16, heads=4, blocks=1, loops=1, kind="standard", modulus_bits=16))
    report = evaluate_prime(model, split, torch.device("cpu"), 4)
    assert report["examples"] == 8 and report["prime_examples"] == 4
    assert report["exact_match"] == report["cls_acc"]
    assert 0.0 <= report["exact_match"] <= 1.0
    assert report["baselines"]["random_guess"] == 0.5
    assert report["baselines"]["all_prime_guess"] == 0.5
    assert report["baselines"]["majority_guess"] == 0.5
    assert set(report["strata"]) == {"prime", "small_factor", "semiprime_512x512"}
    assert sum(entry["examples"] for entry in report["strata"].values()) == 8
    latency = prime_latency(model, split, torch.device("cpu"), sample_limit=3)
    assert latency["samples"] == 3 and latency["p50_ms"] >= 0.0


def test_train_prime_smoke_cpu(tmp_path):
    root = write_fixture_dataset(tmp_path / "data")
    config = ModelConfig(hidden=16, heads=4, blocks=1, loops=2, kind="looped", modulus_bits=16)
    settings = PrimeSettings(seed=42, batch_size=16, learning_rate=3e-3, seconds=1.5,
                             validation_every_seconds=0.75, validation_subsample=8, report_every=25)
    result = train_prime(config, settings, torch.device("cpu"), output=tmp_path / "run", dataset=root)
    assert result["run"]["finished"] is True
    assert result["run"]["task"] == "prime"
    assert result["run"]["steps"] >= 1
    assert (tmp_path / "run" / "metrics.json").is_file()
    assert (tmp_path / "run" / "validation.json").is_file()
    assert (tmp_path / "run" / "prime_checkpoint.pt").is_file()
    benchmark = result["benchmark"]
    for name in ("validation", "test"):
        assert benchmark[name]["examples"] > 0
        assert benchmark[name]["cls_acc"] == benchmark[name]["exact_match"]
    assert benchmark["latency"]["samples"] > 0
    # bit 頭結構性不受監督：所有訓練紀錄的 numeric_loss 必為 0。
    metrics = json.loads((tmp_path / "run" / "metrics.json").read_bytes())
    assert metrics["loss"] and all(record["numeric_loss"] == 0.0 for record in metrics["loss"])
    # 重复写入同一目录必须拒绝（防误覆盖既有 run）。
    with pytest.raises(ValueError, match="already contains"):
        train_prime(config, settings, torch.device("cpu"), output=tmp_path / "run", dataset=root)


def test_train_prime_requires_exactly_one_source(tmp_path):
    config = ModelConfig(hidden=16, heads=4, blocks=1, loops=1, kind="standard", modulus_bits=16)
    settings = PrimeSettings(seconds=0.1)
    with pytest.raises(ValueError, match="exactly one"):
        train_prime(config, settings, torch.device("cpu"), output=tmp_path / "none")
    root = write_fixture_dataset(tmp_path / "data", per_file=8)
    with pytest.raises(ValueError, match="exactly one"):
        train_prime(config, settings, torch.device("cpu"), output=tmp_path / "both", dataset=root, universe_bits=16)
    with pytest.raises(ValueError, match="must equal"):
        train_prime(config, settings, torch.device("cpu"), output=tmp_path / "mismatch", universe_bits=512)


def test_prime_cli_end_to_end(tmp_path, monkeypatch):
    from neurorsa import cli

    root = write_fixture_dataset(tmp_path / "data", per_file=24)
    monkeypatch.setattr("sys.argv", ["neurorsa", "prime", "--dataset", str(root), "--modulus-bits", "16",
                                     "--output", str(tmp_path / "run"), "--device", "cpu", "--seconds", "0.8",
                                     "--batch-size", "8", "--validation-every-seconds", "0.5",
                                     "--validation-subsample", "8", "--hidden", "16", "--heads", "4",
                                     "--blocks", "1", "--loops", "1", "--kind", "standard"])
    cli.main()
    metrics = json.loads((tmp_path / "run" / "metrics.json").read_bytes())
    assert metrics["run"]["task"] == "prime"
    assert metrics["run"]["finished"] is True
    assert metrics["benchmark"]["validation"]["examples"] == 4