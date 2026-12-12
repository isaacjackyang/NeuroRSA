"""Seven-level course training: one model, one optimizer, no weights on disk before final commit.

The contract lives in NeuroRSA_Curriculum_Checkpoint_Spec.md. Weights, optimizer state, RNG
state and deployment packages leave memory only through ``_final_commit``, which runs after the
frozen gate pool passes 3/3 on every active capacity and is re-checked with the same weights.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from os import cpu_count
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
from random import Random
import random as python_random
from time import perf_counter, sleep
from uuid import uuid4

from filelock import FileLock, Timeout
import numpy as np
import torch

from .artifact import MODEL_NAME, export_model, retry_shared_file
from .benchmark import evaluate
from .data import Dataset, make_dataset
from .diagnostics import json_safe
from .dataset_store import json_hash, write_json
from .domain import is_valid_candidate
from .encoding import MASK, decode, encode
from .external_data import ExternalDataset, TASKS, load_relations, partition_relations, samples_for
from .model import ModelConfig, NeuroRSA
from .quantization import PRECISIONS, QUANTIZED_PRECISIONS
from .training import (CHECKPOINT_VERSION, losses, rng_states, save_checkpoint, training_environment)

STAGES = (128, 256, 512, 1024, 2048, 3072, 4096)
BLOCKS = ("A", "B", "C", "D", "E")
BATCH_SIZES = {128: 64, 256: 32, 512: 8, 1024: 2, 2048: 1, 3072: 1, 4096: 1}
LOSS_HISTORY = 10_000
LIVE_LOSS_HISTORY = 500
GATE_HISTORY = 256
GATE_ROWS_PER_LEVEL = 3
MIN_TRAIN_RELATIONS = 540
PAUSE_POLL_SECONDS = 0.5


def encode_cache_chunk(job: tuple[list, tuple]) -> tuple:
    """CPU worker: encode (relation, task) samples once into compact int8 tensors.

    Tokens are 0..4 (ZERO/ONE/MASK/PAD/CLS) and targets are 0/1/IGNORE, so int8 is lossless.
    A 160k-relation 128-bit split becomes ~0.8 GB and stays resident in VRAM, which removes the
    per-step Python sampling and the host->device copy that starve a small model on a big GPU.
    """
    from .data import make_dataset
    from .external_data import samples_for

    relations, widths = job
    samples = [sample for relation in relations for sample in samples_for(relation)]
    batch = make_dataset(samples, [], widths)
    return (batch.tokens.to(torch.int8), batch.labels.to(torch.int8), batch.targets.to(torch.int8))


class CourseRefusal(RuntimeError):
    """A commit condition failed; nothing derived from the weights may be written."""


def widths_for(bits: int) -> tuple[int, int, int]:
    return bits // 2, bits // 2, bits


def token_length(bits: int) -> int:
    return 2 * bits + 1


@dataclass(frozen=True)
class GateQuestion:
    question_id: str
    bits: int
    modulus: int


@dataclass(frozen=True)
class GatePool:
    block: str
    stages: tuple[int, ...]
    questions: tuple[GateQuestion, ...]
    answers: dict[str, tuple[int, int]]
    fingerprints: dict

    def for_stage(self, bits: int) -> tuple[GateQuestion, ...]:
        return tuple(question for question in self.questions if question.bits == bits)

    @property
    def total(self) -> int:
        return len(self.questions)

    def lock_record(self) -> dict:
        return {"schema_version": 1, "gate_pool": "gate_pool_v1", "block": self.block,
                "policy": "cumulative 100 percent", "per_level_required": GATE_ROWS_PER_LEVEL,
                "stages": list(self.stages), "total_questions": self.total, "levels": self.fingerprints}

    @classmethod
    def load(cls, directory: Path, block: str, stages: tuple[int, ...],
             train_moduli: dict[int, set[int]]) -> "GatePool":
        if block not in BLOCKS:
            raise ValueError(f"gate block must be one of {', '.join(BLOCKS)}")
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if (manifest.get("schema_version") != 1 or manifest.get("task") != "factor"
                or manifest.get("policy") != "cumulative 100 percent"
                or manifest.get("per_block_per_level") != GATE_ROWS_PER_LEVEL):
            raise ValueError("gate pool manifest does not match the cumulative 100 percent contract")
        questions: list[GateQuestion] = []
        answers: dict[str, tuple[int, int]] = {}
        fingerprints: dict[str, dict] = {}
        for bits in stages:
            entry = manifest["profiles"][str(bits)][block]
            question_path = directory / entry["questions"]
            answer_path = directory / entry["answers"]
            raw_questions = retry_shared_file(question_path.read_bytes)
            raw_answers = retry_shared_file(answer_path.read_bytes)
            if (sha256(raw_questions).hexdigest() != entry["questions_sha256"]
                    or sha256(raw_answers).hexdigest() != entry["answers_sha256"]):
                raise ValueError(f"{bits}-bit gate {block} files do not match the manifest SHA-256")
            rows = [json.loads(line) for line in raw_questions.splitlines() if line.strip()]
            keys = [json.loads(line) for line in raw_answers.splitlines() if line.strip()]
            if (len(rows) != GATE_ROWS_PER_LEVEL or len(keys) != GATE_ROWS_PER_LEVEL
                    or entry.get("rows") != GATE_ROWS_PER_LEVEL):
                raise ValueError(f"{bits}-bit gate {block} must provide exactly {GATE_ROWS_PER_LEVEL} rows")
            identifiers = []
            for row, key in zip(rows, keys):
                question_id = row["id"]
                if (row.get("modulus_bits") != bits or row.get("task") != "factor"
                        or row["input"].get("a") is not None or row["input"].get("b") is not None
                        or key.get("id") != question_id or key.get("label") != "RSA"
                        or key["target"].get("c") != row["input"]["c"]):
                    raise ValueError(f"gate question {question_id} is not a locked {bits}-bit factor question")
                modulus = int(row["input"]["c"])
                a, b = int(key["target"]["a"]), int(key["target"]["b"])
                half = bits // 2
                if (a * b != modulus or min(a, b) < 3 or max(a, b) >= 1 << half
                        or modulus >= 1 << bits or not is_valid_candidate((a, b, modulus))):
                    raise ValueError(f"gate question {question_id} fails its independent integer check")
                if modulus in train_moduli.get(bits, set()):
                    raise ValueError(f"gate question {question_id} overlaps the training split")
                identifiers.append(question_id)
                answers[question_id] = (min(a, b), max(a, b))
                questions.append(GateQuestion(question_id, bits, modulus))
            fingerprints[str(bits)] = {"ids": identifiers, "rows": GATE_ROWS_PER_LEVEL,
                                       "questions_sha256": entry["questions_sha256"],
                                       "answers_sha256": entry["answers_sha256"]}
        return cls(block, stages, tuple(questions), answers, fingerprints)


@dataclass
class StageSource:
    bits: int
    widths: tuple[int, int, int]
    train: ExternalDataset
    validation: Dataset
    fingerprint: dict

    @property
    def moduli(self) -> set[int]:
        return {relation[2] for relation in self.train.relations}


def load_stage(manifest_path: Path, bits: int, data_seed: int, eval_relations: int) -> StageSource:
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("schema_version") != 3:
        raise ValueError("the course requires the dataset v3 manifest")
    profile = manifest["profiles"][str(bits)]
    if profile.get("source_type") != "external":
        raise ValueError(f"{bits}-bit course data must be an external ABC source")
    source = manifest_path.parent / profile["file"]
    with source.open("rb") as stream:
        source_sha256 = file_digest(stream, "sha256").hexdigest()
    if source_sha256 != profile["sha256"]:
        raise ValueError(f"{bits}-bit dataset source differs from the manifest SHA-256")
    widths = widths_for(bits)
    splits = partition_relations(load_relations(source, widths), data_seed)
    declared = profile["splits"]
    if any(len(splits[name]) < declared[name] for name in ("train", "validation", "test")):
        raise ValueError(f"{bits}-bit split counts fall below the frozen manifest ({declared})")
    if len(splits["train"]) < MIN_TRAIN_RELATIONS:
        raise ValueError(f"{bits}-bit training split needs at least {MIN_TRAIN_RELATIONS} relations")
    validation = evaluation_split(splits["validation"], widths, eval_relations, data_seed)
    return StageSource(bits, widths, ExternalDataset(splits["train"], widths), validation,
                       {"file": profile["file"], "sha256": profile["sha256"],
                        "train_relations": len(splits["train"]),
                        "validation_relations": len(splits["validation"]), "data_seed": data_seed})


def evaluation_split(relations, widths, limit: int, seed: int) -> Dataset:
    indices = Random(seed).sample(range(len(relations)), min(limit, len(relations)))
    return make_dataset([sample for index in indices for sample in samples_for(relations[index])], [], widths)


@dataclass(frozen=True)
class CourseConfig:
    seed: int = 42
    data_seed: int = 42
    hidden: int = 48
    heads: int = 4
    blocks: int = 2
    loops: int = 1
    kind: str = "standard"
    h0_alpha: float | None = None
    state_slots: int = 0
    learning_rate: float = 3e-4
    accumulation_steps: int = 1
    precision: str = "fp32"
    gate_block: str = "A"
    gate_every: int = 100
    validation_every: int = 500
    eval_relations: int = 8
    report_every: int = 25
    replay_ratio: float = 0.0
    batch_sizes: dict = field(default_factory=lambda: dict(BATCH_SIZES))
    stages: tuple = STAGES
    dataset_manifest: Path = Path("dataset/dataset_v3/manifest.json")
    gate_pool: Path = Path("evaluation/gate_pool_v1")
    gpu_data_cache: bool = False
    cache_workers: int = 8

    def __post_init__(self) -> None:
        if self.kind not in {"looped", "standard"}:
            raise ValueError("the course needs a variable-length Transformer; MLP fixes the sequence length")
        stages = tuple(self.stages)
        if (not stages or any(bits not in STAGES for bits in stages)
                or list(stages) != sorted(set(stages))):
            raise ValueError(f"course stages must be an increasing subset of {STAGES}")
        object.__setattr__(self, "stages", stages)
        if not 0 <= self.seed < 2**63 or not 0 <= self.data_seed < 2**63:
            raise ValueError("seeds must be in [0, 2**63)")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
        if self.gate_block not in BLOCKS:
            raise ValueError(f"gate block must be one of {', '.join(BLOCKS)}")
        if min(self.gate_every, self.validation_every, self.report_every, self.eval_relations,
               self.accumulation_steps) < 1:
            raise ValueError("cadence, evaluation size and accumulation must be positive")
        if not 0 <= self.replay_ratio <= 0.5:
            raise ValueError("replay ratio must be in [0, 0.5]")
        for bits in self.stages:
            if self.batch_sizes.get(bits, BATCH_SIZES[bits]) < 1:
                raise ValueError("batch sizes must be positive")
        if self.cache_workers < 1:
            raise ValueError("cache workers must be positive")

    def model_config(self) -> ModelConfig:
        return ModelConfig(self.hidden, self.heads, self.blocks, self.loops, self.kind, self.h0_alpha,
                           max(self.stages), state_slots=self.state_slots)

    def batch_size(self, bits: int) -> int:
        return self.batch_sizes.get(bits, BATCH_SIZES[bits])

    def json_safe(self) -> dict:
        record = asdict(self)
        for name in ("dataset_manifest", "gate_pool"):
            record[name] = str(record[name])
        record["stages"] = list(self.stages)
        record["batch_sizes"] = {str(key): value for key, value in record["batch_sizes"].items()}
        return record


class _StageForward:
    """Callable adapter so the shared evaluator can score one capacity at a time."""

    def __init__(self, model: NeuroRSA, widths: tuple[int, int, int]):
        self.model, self.widths = model, widths

    def eval(self):
        return self

    def train(self, mode: bool = True):
        return self

    def __call__(self, tokens: torch.Tensor):
        return self.model(tokens, widths=self.widths)


@torch.inference_mode()
def factor_predictions(model: NeuroRSA, questions: tuple[GateQuestion, ...], device: torch.device) -> list[dict]:
    outcomes = []
    for question in questions:
        widths = widths_for(question.bits)
        tokens = encode((None, None, question.modulus), widths)
        if len(tokens) != token_length(question.bits):
            raise ValueError("gate input length does not match 2 * modulus bits + 1")
        started = perf_counter()
        _, bits = model(torch.tensor([tokens], device=device), widths=widths)
        prediction = bits[0].argmax(dim=-1).tolist()
        candidate = decode([guess if token == MASK else token for token, guess in zip(tokens, prediction)], widths)
        a, b, c = candidate
        outcomes.append({
            "id": question.question_id, "bits": question.bits,
            "predicted_a": str(a), "predicted_b": str(b),
            "product_ok": a * b == question.modulus == c,
            "candidate_verified": is_valid_candidate(candidate),
            "model_ms": (perf_counter() - started) * 1000,
        })
    return outcomes


class CourseTrainer:
    def __init__(self, config: CourseConfig, device: torch.device, output: Path,
                 control: Path | None = None):
        self.config, self.device, self.output = config, device, output
        self.control = control if control is not None else output / "course.control"
        self.gate_lock_path = self.output / "gate_lock.json"
        self.history: deque = deque(maxlen=LOSS_HISTORY)
        self.gate_log: deque = deque(maxlen=GATE_HISTORY)
        self.validation_log: deque = deque(maxlen=256)
        self.stage_report: list[dict] = []
        self.sources: dict[int, StageSource] = {}
        self.pool: GatePool | None = None
        self.model: NeuroRSA | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.generator = torch.Generator()
        self.configuration: dict = {}
        self.configuration_hash = ""
        self.dataset_fingerprint: dict = {}
        self.environment: dict = {}
        self.committed = False
        self.weight_writes = 0
        self.last_review: dict | None = None
        self.index = 0
        self.step = 0
        self.draw_count = 0

    # --- non-weight records -------------------------------------------------------------

    def _append(self, name: str, record: dict) -> None:
        record = json_safe(record)
        with (self.output / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _live(self, name: str, record: dict) -> None:
        # Events also go to stdout so a background run can be watched from its console log.
        self._append(name, record)
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

    def _report(self, name: str, record: dict) -> None:
        write_json(self.output / name, record)

    def _identity(self) -> dict:
        if self.model is None or self.optimizer is None:
            return {}
        parameter = next(self.model.parameters())
        return {"model_id": id(self.model), "optimizer_id": id(self.optimizer),
                "parameter_ptr": parameter.data_ptr(), "parameter_shape": list(parameter.shape),
                "parameters": sum(value.numel() for value in self.model.parameters())}

    def _control_command(self) -> str | None:
        try:
            return retry_shared_file(self.control.read_bytes).decode("utf-8").strip() or None
        except FileNotFoundError:
            return None

    def _pause(self) -> str | None:
        # In-memory pause only: the process stays alive and nothing is written.
        while True:
            command = self._control_command()
            if command != "pause":
                return command
            sleep(PAUSE_POLL_SECONDS)

    # --- setup --------------------------------------------------------------------------

    def prepare(self) -> None:
        config = self.config
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / "checkpoint.pt").exists():
            raise ValueError(f"{self.output / 'checkpoint.pt'} exists; a committed round lives here, use a new run")
        self.sources = {bits: load_stage(config.dataset_manifest, bits, config.data_seed, config.eval_relations)
                        for bits in config.stages}
        self.pool = GatePool.load(config.gate_pool, config.gate_block, config.stages,
                                  {bits: source.moduli for bits, source in self.sources.items()})
        record = self.pool.lock_record()
        if self.gate_lock_path.is_file():
            if json.loads(self.gate_lock_path.read_bytes()) != record:
                raise ValueError("the locked gate list differs from this run; retries reuse the locked questions")
        else:
            self._report("gate_lock.json", record)
        self.configuration = {"architecture": config.model_config().as_dict(), "course": config.json_safe()}
        self.configuration_hash = json_hash(self.configuration)
        self.dataset_fingerprint = {str(bits): source.fingerprint for bits, source in self.sources.items()}
        self.data_version = 3
        self.environment = training_environment(self.device)
        self._prepare_optimisation()
        plan = {
            "schema_version": 1, "run_id": self.output.name, "configuration": config.json_safe(),
            "configuration_sha256": self.configuration_hash, "model": self._identity(),
            "environment": self.environment, "gate_pool": str(config.gate_pool),
            "gate_block": config.gate_block, "gate_lock": str(self.gate_lock_path),
            "gate_total_questions": self.pool.total, "gate_sha256": json_hash(self.pool.fingerprints),
            "dataset_manifest": str(config.dataset_manifest), "dataset_fingerprints": self.dataset_fingerprint,
            "stages": [{"bits": bits, "widths": list(widths_for(bits)), "token_length": token_length(bits),
                        "batch_size": config.batch_size(bits), "train_relations": len(self.sources[bits].train.relations),
                        "source_sha256": self.sources[bits].fingerprint["sha256"]} for bits in config.stages],
            "persistence": "final_commit only; no checkpoint, snapshot or export before every gate passes",
            "steps_limit": None,
        }
        self._report("course_plan.json", plan)
        # studio.json is what Studio lists runs by; it carries no weights, only identity and status.
        self._report("studio.json", {"name": self.output.name, "launched_by": "cli-course",
                                     "stages": list(config.stages), "gate_block": config.gate_block,
                                     "gate_lock": str(self.gate_lock_path), "steps_limit": None,
                                     "device": str(self.device), "control_file": str(self.control),
                                     "finished": False})

    def _prepare_optimisation(self) -> None:
        config = self.config
        if config.precision == "bf16":
            if self.device.type != "cuda":
                raise ValueError("bf16 training requires a CUDA device with native BF16 support")
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError("the selected CUDA device does not support native BF16")
        python_random.seed(config.seed)
        np.random.seed(config.seed % 2**32)
        torch.manual_seed(config.seed)
        self.generator = torch.Generator().manual_seed(config.seed + 1)
        self.caches: dict[int, tuple] = {}
        self.cache_generator = (torch.Generator(device=self.device).manual_seed(config.seed + 1)
                                if config.gpu_data_cache and self.device.type == "cuda" else None)
        self.model = NeuroRSA(config.model_config(),
                              weight_bits=QUANTIZED_PRECISIONS.get(config.precision)).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.task_names = tuple(TASKS)
        self.task_index = {task: index for index, task in enumerate(self.task_names)}

    # --- sampling -----------------------------------------------------------------------

    def _batches(self) -> list[tuple[int, int]]:
        bits = self.config.stages[self.index]
        size = self.config.batch_size(bits)
        earlier = self.config.stages[:self.index]
        if not earlier or self.config.replay_ratio <= 0:
            return [(bits, size)]
        share = max(1, round(size * self.config.replay_ratio))
        replay = max(0, size - share)
        plan = [(bits, replay)] if replay else []
        per = share // len(earlier)
        extra = share - per * len(earlier)
        for position, stage in enumerate(earlier):
            plan.append((stage, per + (1 if position < extra else 0)))
        return [entry for entry in plan if entry[1] > 0]

    def _cache_for(self, bits: int) -> tuple:
        """Encode one capacity's whole training split once (CPU worker pool) and keep it in VRAM.

        The cache is int8 (tokens 0..4, targets 0/1/IGNORE) so a 160k-relation 128-bit split costs
        ~0.8 GB. Building it uses the CPU cores; the training loop then only indexes GPU tensors.
        """
        source = self.sources[bits]
        relations = source.train.relations
        workers = max(1, min(self.config.cache_workers, cpu_count() or 1, len(relations) // 256))
        chunk = max(256, -(-len(relations) // max(1, workers * 4)))
        jobs = [(relations[start:start + chunk], source.widths) for start in range(0, len(relations), chunk)]
        started = perf_counter()
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                parts = list(executor.map(encode_cache_chunk, jobs))
        else:
            parts = [encode_cache_chunk(job) for job in jobs]
        tokens = torch.cat([part[0] for part in parts])
        labels = torch.cat([part[1] for part in parts])
        targets = torch.cat([part[2] for part in parts])
        tasks = torch.arange(tokens.shape[0], dtype=torch.int8) % len(TASKS)
        cache = tuple(tensor.to(self.device) for tensor in (tokens, labels, targets, tasks))
        self.caches[bits] = cache
        self._live("progress.jsonl", {"event": "data_cache", "step": self.step, "stage": bits,
                                      "samples": int(tokens.shape[0]), "workers": workers,
                                      "mib": round(sum(t.numel() * t.element_size() for t in cache) / 1024**2, 1),
                                      "seconds": round(perf_counter() - started, 1)})
        return cache

    def _sample(self, bits: int, rows: int):
        source = self.sources[bits]
        pool = len(source.train.relations) * len(TASKS)
        if self.config.gpu_data_cache:
            # Sampling and the host->device copy happen on the GPU: the capacity is cached as int8,
            # so the loop stops idling while Python builds each batch.
            cache = self.caches.get(bits) or self._cache_for(bits)
            selection = torch.randint(pool, (rows,), generator=self.cache_generator, device=self.device)
            batch = tuple(tensor[selection].long() for tensor in cache)
            self.draw_count += rows
            return (*batch, source.widths)
        selection = torch.randint(pool, (rows,), generator=self.generator)
        tokens, labels, targets = source.train.batch(selection)
        tasks = torch.tensor([self.task_index[TASKS[int(row) % len(TASKS)]] for row in selection.tolist()])
        self.draw_count += rows
        return (tokens.to(self.device), labels.to(self.device), targets.to(self.device),
                tasks.to(self.device), source.widths)

    # --- optimisation -------------------------------------------------------------------

    def train_step(self) -> dict:
        config = self.config
        started = perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        class_sum = numeric_sum = None
        plan = self._batches()
        for bits, rows in plan:
            tokens, labels, targets, tasks, widths = self._sample(bits, rows)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=config.precision == "bf16"):
                classes, bits_out = self.model(tokens, widths=widths)
                classification, numeric = losses(classes, bits_out, labels, targets, tasks)
                scaled = (classification + numeric) / (len(plan) * config.accumulation_steps)
            scaled.backward()
            class_sum = classification.detach() if class_sum is None else class_sum + classification.detach()
            numeric_sum = numeric.detach() if numeric_sum is None else numeric_sum + numeric.detach()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        # One device sync per step instead of two per micro-batch: this tiny-model loop is launch bound.
        class_total, numeric_total = (value / len(plan) for value in
                                      torch.stack([class_sum, numeric_sum]).cpu().tolist())
        stage = self.config.stages[self.index]
        elapsed = max(1e-9, perf_counter() - started)
        drawn = sum(rows for _, rows in plan)
        return {"step": self.step, "stage": stage, "classification_loss": class_total,
                "numeric_loss": numeric_total, "seconds": elapsed, "samples_per_second": drawn / elapsed,
                "memory_peak_mib": (torch.cuda.max_memory_allocated(self.device) / 1024**2
                                    if self.device.type == "cuda" else None),
                "token_length": token_length(stage), "batch": drawn}

    # --- gate ---------------------------------------------------------------------------

    def _score(self, bits: int) -> dict:
        questions = self.pool.for_stage(bits)
        self.model.eval()
        outcomes = factor_predictions(self.model, questions, self.device)
        correct = 0
        for outcome in outcomes:
            expected = self.pool.answers[outcome["id"]]
            predicted = {outcome["predicted_a"], outcome["predicted_b"]}
            outcome["exact_match"] = predicted == {str(expected[0]), str(expected[1])}
            outcome["passed"] = outcome["exact_match"] and outcome["product_ok"] and outcome["candidate_verified"]
            correct += int(outcome["passed"])
        return {"stage": bits, "block": self.config.gate_block, "step": self.step,
                "correct": correct, "required": len(questions), "passed": correct == len(questions),
                "questions": outcomes}

    def _final_review(self) -> dict:
        reviews = [self._score(bits) for bits in self.config.stages]
        correct = sum(review["correct"] for review in reviews)
        required = sum(review["required"] for review in reviews)
        return {"step": self.step, "block": self.config.gate_block, "correct": correct, "required": required,
                "passed": correct == required and all(review["passed"] for review in reviews),
                "levels": [{"bits": review["stage"], "correct": review["correct"],
                            "required": review["required"], "passed": review["passed"]} for review in reviews]}

    def _validate(self, bits: int) -> dict:
        source = self.sources[bits]
        report = evaluate(_StageForward(self.model, source.widths), source.validation, self.device, 8)
        factor = report["tasks"].get("reverse", {})
        return {"step": self.step, "stage": bits, "exact_match": factor.get("exact_match"),
                "exact_matches": factor.get("exact_matches"), "numeric_examples": factor.get("numeric_examples"),
                "verified_candidates": factor.get("verified_candidates"), "bit_accuracy": factor.get("bit_accuracy")}

    # --- commit ------------------------------------------------------------------------

    def commit_conditions(self, review: dict) -> list[str]:
        config = self.config
        failures: list[str] = []
        if tuple(entry["bits"] for entry in self.stage_report) != config.stages:
            failures.append("the seven stage promotions are not complete and in order")
        if any(not entry["gate"]["passed"] for entry in self.stage_report):
            failures.append("a stage promotion gate did not pass every question")
        if self.stage_report and self.stage_report[-1]["bits"] != max(config.stages):
            failures.append("the final review did not run on the last stage")
        if not review["passed"]:
            failures.append("the final review with the same weights did not pass every capacity")
        for level in review["levels"]:
            if level["correct"] != level["required"] or level["required"] != GATE_ROWS_PER_LEVEL:
                failures.append(f"{level['bits']}-bit final review is not {GATE_ROWS_PER_LEVEL}/{GATE_ROWS_PER_LEVEL}")
        if len(review["levels"]) != len(config.stages):
            failures.append("a capacity is missing from the final review")
        if self.step < 1:
            failures.append("no optimizer updates were completed")
        if self.weight_writes:
            failures.append("weights were persisted before the final commit gate")
        return failures

    def final_commit(self, review: dict) -> dict:
        if self.committed:
            return self.report(review, package=f"{MODEL_NAME}.nrsa")
        failures = self.commit_conditions(review)
        if failures:
            raise CourseRefusal("; ".join(failures))
        self.weight_writes += 1
        payload = {
            "format_version": CHECKPOINT_VERSION, "configuration": self.configuration,
            "configuration_sha256": self.configuration_hash, "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "sampler_rng": self.generator.get_state(),
            "rng": rng_states(self.device), "step": self.step, "stage": self.config.stages[self.index],
            "stages_completed": [entry["bits"] for entry in self.stage_report],
            "samples_drawn": self.draw_count, "data_version": self.data_version,
            "dataset_sha256": json_hash(self.dataset_fingerprint), "gate_sha256": json_hash(self.pool.fingerprints),
            "environment": self.environment, "history": list(self.history),
            "gate_history": list(self.gate_log), "final_review": review, "model_identity": self._identity(),
        }
        save_checkpoint(self.output / "checkpoint.pt", payload)
        benchmark = {"final_review": review,
                     **{f"stage_{entry['bits']}": entry["gate"] for entry in self.stage_report}}
        canonical = self.output / f"{MODEL_NAME}.nrsa"
        package = canonical if not canonical.exists() else self.output / f"{MODEL_NAME}-step-{self.step}-{uuid4().hex[:8]}.nrsa"
        metadata = {
            **self.configuration, "configuration_sha256": self.configuration_hash,
            "dataset_sha256": json_hash(self.dataset_fingerprint), "gate_sha256": json_hash(self.pool.fingerprints),
            "data_version": self.data_version, "run_id": self.output.name, "step": self.step,
            "device": str(self.device), "torch": str(torch.__version__), "environment": self.environment,
            "tested_widths": [list(widths_for(bits)) for bits in self.config.stages], "finished": True,
            "package": package.name, "course": {"stages": self.stage_report, "final_review": review,
                                                "gate_lock": str(self.gate_lock_path)},
            "peak_vram_mib": (torch.cuda.max_memory_allocated(self.device) / 1024**2
                              if self.device.type == "cuda" else None),
        }
        export_model(package, self.model, metadata, benchmark)
        self.committed = True
        self._live("progress.jsonl", {"event": "committed", "step": self.step, "package": package.name})
        return self.report(review, package=package.name)

    def report(self, review: dict | None = None, package: str | None = None,
               status: str | None = None, failure: str | None = None) -> dict:
        review = self.last_review if review is None else review
        self.last_review = review
        record = {
            "schema_version": 1, "run_id": self.output.name,
            "status": status or ("committed" if self.committed else "running"),
            "step": self.step, "stage": self.config.stages[self.index],
            "stages_completed": [entry["bits"] for entry in self.stage_report],
            "gate_block": self.config.gate_block, "gate_total_questions": self.pool.total if self.pool else None,
            "final_review": review, "model_package": package, "failure": failure,
            "finished": self.committed, "launched_by": "cli-course",
            "weights_persisted": self.committed, "optimizer_updates": self.step,
            "samples_drawn": self.draw_count, "model_identity": self._identity(),
            "gate_history_tail": list(self.gate_log)[-12:],
        }
        self._report("course_report.json", record)
        # metrics.json is the live dashboard file; the full history stays in progress.jsonl.
        write_json(self.output / "metrics.json", {
            "run": record, "loss": list(self.history)[-LIVE_LOSS_HISTORY:], "gate_history": list(self.gate_log),
            "validation_history": list(self.validation_log)[-40:],
            "stages": self.stage_report, "final_review": review,
        })
        return record

    # --- main loop ---------------------------------------------------------------------

    def run(self) -> dict:
        self.prepare()
        config = self.config
        self.model.train()
        self._live("progress.jsonl", {"event": "started", "step": 0, "stage": config.stages[0],
                                      "identity": self._identity()})
        failure = None
        try:
            while True:
                self.step += 1
                record = self.train_step()
                self.history.append(record)
                if self.step % config.report_every == 0:
                    self._live("progress.jsonl", record)
                command = self._control_command()
                if command == "pause":
                    command = self._pause()
                if command == "cancel":
                    self._live("progress.jsonl", {"event": "cancelled", "step": self.step,
                                                  "stage": config.stages[self.index]})
                    return self.report(status="cancelled")
                if self.step % config.validation_every == 0:
                    check = self._validate(config.stages[self.index])
                    self.validation_log.append(check)
                    self._append("validation.jsonl", check)
                    self.model.train()
                if self.step % config.gate_every == 0:
                    score = self._score(config.stages[self.index])
                    self.gate_log.append({key: value for key, value in score.items() if key != "questions"} |
                                         {"questions": [{key: outcome[key] for key in
                                                         ("id", "passed", "exact_match", "product_ok")}
                                                        for outcome in score["questions"]]})
                    self._append("gate.jsonl", score)
                    self.model.train()
                    self.report(status="running")
                    if score["passed"]:
                        self.stage_report.append({"bits": config.stages[self.index], "step": self.step,
                                                  "gate": {key: score[key] for key in
                                                           ("correct", "required", "passed")},
                                                  "identity": self._identity()})
                        self._live("progress.jsonl", {"event": "promoted", "step": self.step,
                                                      "stage": config.stages[self.index],
                                                      "identity": self._identity()})
                        if self.index == len(config.stages) - 1:
                            review = self._final_review()
                            self._live("gate.jsonl", {"event": "final_review", **review})
                            if review["passed"]:
                                return self.final_commit(review)
                            self.report(review, status="final_review_failed")
                            self.model.train()
                        else:
                            self.index += 1
                            self._live("progress.jsonl", {"event": "stage_entered", "step": self.step,
                                                          "stage": config.stages[self.index],
                                                          "identity": self._identity()})
                if command == "stop":
                    self._live("progress.jsonl", {"event": "stopped", "step": self.step,
                                                  "stage": config.stages[self.index],
                                                  "weights_persisted": False})
                    return self.report(status="stopped_without_weights")
        except (torch.cuda.OutOfMemoryError, RuntimeError, FloatingPointError) as exc:
            failure = f"{type(exc).__name__}: {exc}"
            self._live("progress.jsonl", {"event": "failed", "step": self.step,
                                          "stage": config.stages[self.index], "error": failure})
            return self.report(status="failed", failure=failure)


def run_course(config: CourseConfig, device: torch.device, output: Path,
               control: Path | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".course.lock", timeout=0):
            trainer = CourseTrainer(config, device, output, control)
            return trainer.run()
    except Timeout as exc:
        raise ValueError(f"a course training process is already using {output}") from exc
