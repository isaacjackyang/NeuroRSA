"""Adaptive curriculum loop (ANLS V0.1): observe, decide, change the next mix, re-evaluate.

The controller is a plain Python module so one configuration reruns identically from the command
line. Difficulty comes from one pre-registered rule (the product's bit length). The sampler only
sees train rows, the controller only reads frozen dev statistics, and the held-out slice is scored
once after the run's decisions are fixed in the log.

This is the independent engineering smoke track, not the seven-level course: it writes no weights,
optimizer state, RNG state, snapshot or deployment package (see NeuroRSA_Curriculum_Checkpoint_Spec.md).
"""
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
import math
from itertools import combinations
from pathlib import Path
import random as python_random
from random import Random
from time import perf_counter, sleep

import numpy as np
import torch

from .benchmark import evaluate, wilson
from .diagnostics import (dev_predictions, forgetting_report, json_safe, layer_gradient_norms, learning_progress,
                          parameter_delta, parameter_snapshot, probe_rules, run_overfit_probe,
                          strata_report, taxonomy_report)
from .data import PRIMES, Sample, make_dataset
from .dataset_store import json_hash, write_json
from .domain import ADAPTIVE_FACTOR_BITS, WIDTHS, is_prime, is_valid_candidate
from .model import ModelConfig, NeuroRSA
from .quantization import PRECISIONS, QUANTIZED_PRECISIONS
from .training import losses, training_environment

SCHEMA_VERSION = 1
POLICIES = ("fixed-random", "fixed-curriculum", "adaptive")
ACTIONS = ("STOP", "ABORT", "HOLD", "REPLAY", "PROMOTE", "REMEDIATE", "SCHEDULE")
SPLITS = ("train", "dev", "held_out")
DEFAULT_BUCKETS = (("low", 3, 9), ("mid", 10, 12), ("high", 13, 16))


@dataclass(frozen=True)
class BucketSpec:
    """One difficulty bucket: a closed range of product (C) bit lengths."""
    name: str
    c_bits_min: int
    c_bits_max: int

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("bucket name must not be empty")
        if type(self.c_bits_min) is not int or type(self.c_bits_max) is not int:
            raise ValueError("bucket bounds must be integers")
        if self.c_bits_min < 1 or self.c_bits_max < self.c_bits_min:
            raise ValueError(f"bucket {self.name} needs 1 <= min <= max")

    def contains(self, c_bits: int) -> bool:
        return self.c_bits_min <= c_bits <= self.c_bits_max

    def as_dict(self) -> dict:
        return {"name": self.name, "c_bits_min": self.c_bits_min, "c_bits_max": self.c_bits_max}


@dataclass(frozen=True)
class AdaptiveConfig:
    """Versioned experiment settings; every control threshold is adjustable here."""
    schema_version: int = SCHEMA_VERSION
    task: str = "multiply"
    policy: str = "adaptive"
    seed: int = 42
    data_seed: int = 42
    device: str = "cpu"
    precision: str = "fp32"
    model: dict = field(default_factory=lambda: {"kind": "standard", "hidden": 48, "heads": 4,
                                                 "blocks": 2, "loops": 1, "modulus_bits": 16})
    learning_rate: float = 3e-4
    batch_size: int = 16
    max_steps: int = 60
    max_seconds: float | None = None
    evaluate_every: int = 20
    min_eval_examples_per_bucket: int = 16
    min_held_out_per_bucket: int = 4
    promote_exact_match: float = 0.8
    promote_consecutive_windows: int = 2
    regression_delta: float = 0.1
    buckets: tuple[BucketSpec, ...] = tuple(BucketSpec(*row) for row in DEFAULT_BUCKETS)
    split_fractions: tuple[float, float, float] = (0.76, 0.14, 0.10)
    initial_mix: tuple[float, ...] | None = None
    schedule: tuple[tuple[int, tuple[float, ...]], ...] = ()
    focus_mass: float = 0.65
    prerequisite_mass: float = 0.25
    replay_focus_mass: float = 0.45
    replay_prerequisite_mass: float = 0.45
    replay_next_mass: float = 0.10
    diagnostics: bool = True
    probe_every_windows: int = 2
    probe_steps: int = 40
    probe_batch: int = 32
    probe_target_loss: float = 0.05
    probe_delta_floor: float = 1e-4
    starve_floor: float = 0.05
    explode_factor: float = 20.0
    collapse_share: float = 0.6
    near_bits: float = 0.9

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
        if self.task not in {"multiply", "factor"}:
            raise ValueError("adaptive research supports multiply and factor")
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {', '.join(POLICIES)}")
        for name in ("seed", "data_seed"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError(f"{name} must be an integer in [0, 2**63)")
        for name, maximum in (("batch_size", 4096), ("max_steps", 10**9), ("evaluate_every", 10**7)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if self.max_seconds is not None and (not math.isfinite(self.max_seconds) or self.max_seconds <= 0):
            raise ValueError("max_seconds must be finite and positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
        for name in ("min_eval_examples_per_bucket", "min_held_out_per_bucket", "promote_consecutive_windows"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("promote_exact_match", "regression_delta", "focus_mass", "prerequisite_mass",
                     "replay_focus_mass", "replay_prerequisite_mass", "replay_next_mass"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 < self.promote_exact_match <= 1:
            raise ValueError("promote_exact_match must be in (0, 1]")
        if self.regression_delta > 1:
            raise ValueError("regression_delta must be in [0, 1]")
        if self.focus_mass + self.prerequisite_mass > 1:
            raise ValueError("focus_mass + prerequisite_mass must not exceed 1")
        if type(self.diagnostics) is not bool:
            raise ValueError("diagnostics must be a boolean")
        if type(self.probe_every_windows) is not int or self.probe_every_windows < 1:
            raise ValueError("probe_every_windows must be a positive integer")
        for probe_name, probe_max in (("probe_steps", 10000), ("probe_batch", 4096)):
            probe_value = getattr(self, probe_name)
            if type(probe_value) is not int or not 1 <= probe_value <= probe_max:
                raise ValueError(f"{probe_name} must be an integer in [1, {probe_max}]")
        for stat_name in ("probe_target_loss", "probe_delta_floor", "starve_floor", "explode_factor",
                          "collapse_share", "near_bits"):
            stat_value = getattr(self, stat_name)
            if not math.isfinite(stat_value) or stat_value < 0:
                raise ValueError(f"{stat_name} must be finite and non-negative")
        if not 0 < self.collapse_share <= 1 or not 0 < self.near_bits <= 1:
            raise ValueError("collapse_share and near_bits must be in (0, 1]")
        if self.replay_focus_mass + self.replay_prerequisite_mass + self.replay_next_mass > 1:
            raise ValueError("replay mix masses must not sum above 1")
        if not self.buckets:
            raise ValueError("at least one difficulty bucket is required")
        names = [bucket.name for bucket in self.buckets]
        if len(set(names)) != len(names):
            raise ValueError("bucket names must be unique")
        ordered = sorted(self.buckets, key=lambda bucket: bucket.c_bits_min)
        if ordered != list(self.buckets):
            raise ValueError("buckets must be ordered by ascending c_bits_min")
        for left, right in zip(ordered, ordered[1:]):
            if right.c_bits_min <= left.c_bits_max:
                raise ValueError(f"buckets {left.name} and {right.name} overlap")
        bits = self.model_config.modulus_bits
        supported = ADAPTIVE_FACTOR_BITS if self.task == "factor" else (WIDTHS[2],)
        if bits not in supported:
            raise ValueError(f"{self.task} research supports modulus sizes {supported}")
        if ordered[-1].c_bits_max > bits:
            raise ValueError(f"bucket {ordered[-1].name} exceeds the {bits}-bit product capacity")
        fractions = tuple(self.split_fractions)
        if len(fractions) != 3 or any(not math.isfinite(value) or value <= 0 for value in fractions):
            raise ValueError("split_fractions needs three positive numbers")
        if abs(sum(fractions) - 1) > 1e-6:
            raise ValueError("split_fractions must sum to 1")
        if self.initial_mix is not None:
            self._check_mix(self.initial_mix, "initial_mix")
        if self.policy == "adaptive" and self.initial_mix is None:
            raise ValueError("the adaptive policy needs an initial_mix")
        if self.policy == "fixed-curriculum":
            if not self.schedule:
                raise ValueError("fixed-curriculum needs a pre-registered schedule")
            steps = [step for step, _ in self.schedule]
            if steps[0] != 0 or steps != sorted(steps) or len(set(steps)) != len(steps):
                raise ValueError("the schedule must start at step 0 with ascending unique steps")
            for step, mix in self.schedule:
                self._check_mix(mix, f"schedule[{step}]")

    def _check_mix(self, mix, label: str) -> None:
        mix = tuple(mix)
        if len(mix) != len(self.buckets):
            raise ValueError(f"{label} needs one probability per bucket ({len(self.buckets)})")
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in mix):
            raise ValueError(f"{label} values must be in [0, 1]")
        if abs(sum(mix) - 1) > 1e-6:
            raise ValueError(f"{label} must sum to 1")

    @property
    def model_config(self) -> ModelConfig:
        settings = dict(self.model)
        kind = settings.pop("kind", "standard")
        return ModelConfig(kind=kind, **settings)

    def as_dict(self) -> dict:
        record = {key: value for key, value in asdict(self).items() if key != "buckets"}
        record["buckets"] = [bucket.as_dict() for bucket in self.buckets]
        record["split_fractions"] = list(self.split_fractions)
        if self.initial_mix is not None:
            record["initial_mix"] = list(self.initial_mix)
        record["schedule"] = [[step, list(mix)] for step, mix in self.schedule]
        return record

    @classmethod
    def from_mapping(cls, mapping: dict) -> "AdaptiveConfig":
        known = {field_.name for field_ in cls.__dataclass_fields__.values()}
        unknown = sorted(set(mapping).difference(known))
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        settings = dict(mapping)
        if "buckets" in settings:
            settings["buckets"] = tuple(BucketSpec(**bucket) if isinstance(bucket, dict)
                                        else bucket if isinstance(bucket, BucketSpec)
                                        else BucketSpec(*bucket) for bucket in settings["buckets"])
        for name in ("initial_mix", "split_fractions"):
            if name in settings and settings[name] is not None:
                settings[name] = tuple(settings[name])
        if "schedule" in settings and settings["schedule"]:
            settings["schedule"] = tuple((int(step), tuple(mix)) for step, mix in settings["schedule"])
        return cls(**settings)

    @classmethod
    def from_json(cls, path: Path) -> "AdaptiveConfig":
        return cls.from_mapping(json.loads(Path(path).read_bytes()))


# --- data planning --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Relation:
    a: int
    b: int
    c: int
    bucket: int

    @property
    def key(self) -> tuple[int, int]:
        # Canonical form: the swapped pair is the same relation and gets the same split.
        return (min(self.a, self.b), max(self.a, self.b))

    def sample_for(self, task: str) -> Sample:
        inputs = (None, None, self.c) if task == "factor" else (self.a, self.b, None)
        return Sample(inputs, (self.a, self.b, self.c))

    @property
    def sample(self) -> Sample:
        return self.sample_for("multiply")


@dataclass(frozen=True)
class SplitView:
    relations: tuple[Relation, ...]
    rows_by_bucket: tuple[torch.Tensor, ...]
    keys_by_bucket: tuple[tuple[tuple[int, int], ...], ...]
    counts: tuple[int, ...]


@dataclass(frozen=True)
class DataPlan:
    buckets: tuple[BucketSpec, ...]
    splits: dict[str, SplitView]
    dev_dataset: object
    dev_bucket_of_row: tuple[int, ...]
    held_out_dataset: object
    held_out_bucket_of_row: tuple[int, ...]
    non_empty: tuple[bool, ...]
    fingerprint: dict
    summary: dict


def bucket_index(c_bits: int, buckets: tuple[BucketSpec, ...]) -> int | None:
    for index, bucket in enumerate(buckets):
        if bucket.contains(c_bits):
            return index
    return None


def all_relations(buckets: tuple[BucketSpec, ...]) -> tuple[Relation, ...]:
    relations = []
    for index, left in enumerate(sorted(PRIMES)):
        for right in sorted(PRIMES)[index + 1:]:
            product = left * right
            if product >= 1 << WIDTHS[2]:
                continue
            bucket = bucket_index(product.bit_length(), buckets)
            if bucket is not None:
                relations.append(Relation(left, right, product, bucket))
    return tuple(relations)


def split_of(relation: Relation, data_seed: int, fractions: tuple[float, float, float]) -> str:
    """Stable per-relation assignment: the same relation always lands in the same split."""
    digest = sha256(f"{data_seed}\0{relation.key[0]}\0{relation.key[1]}\0{relation.c}".encode()).hexdigest()
    value = int(digest[:16], 16) / float(1 << 64)
    train, dev, _held = fractions
    return "train" if value < train else ("dev" if value < train + dev else "held_out")


def factor_training_pairs(width: int, excluded: set[int], seed: int) -> list[tuple[int, int]]:
    rng = Random(seed)
    low, high = 1 << (width - 1), 1 << width
    if width == WIDTHS[0]:
        primes = {p for p in PRIMES if low <= p < high and p not in excluded}
    else:
        primes = set()
        for _ in range(16384):
            candidate = rng.randrange(low + 1, high, 2)
            if candidate not in excluded and candidate not in primes and is_prime(candidate):
                primes.add(candidate)
                if len(primes) == 128:
                    break
    pairs = list(combinations(sorted(primes), 2))
    rng.shuffle(pairs)
    return pairs[:4096]


def plan_data(config: AdaptiveConfig, *, evaluation: dict[str, list[tuple[int, int, int]]] | None = None) -> DataPlan:
    groups: dict[str, list[list[Relation]]] = {split: [[] for _ in config.buckets] for split in SPLITS}
    evaluation = evaluation or {}
    factor_task = config.task == "factor"
    widths = config.model_config.widths
    if factor_task and set(evaluation) != {"dev", "held_out"}:
        raise ValueError("分解研究須同時指定目標驗證集和最終測試集")
    reserved: set[int] = set()
    reserved_factors: set[int] = set()
    labels = {"dev": "目標驗證集", "held_out": "最終測試集"}
    for split, rows in evaluation.items():
        if not rows:
            raise ValueError(f"{labels[split]}沒有題目")
        factors: set[int] = set()
        for a, b, c in rows:
            index = bucket_index(c.bit_length(), config.buckets)
            if index is None or not is_valid_candidate((a, b, c)):
                raise ValueError(f"{labels[split]}的 C={c} 須由兩個不同的質數相乘，並符合研究難度範圍")
            if factor_task and (a.bit_length(), b.bit_length(), c.bit_length()) != widths:
                raise ValueError(f"{labels[split]}的 C={c} 和質因數須符合 RSA-{widths[2]} 的位寬")
            if c in reserved:
                raise ValueError(f"目標驗證集與最終測試集有重複題目（C={c}）")
            reserved.add(c)
            if factor_task:
                a, b = sorted((a, b))
                factors.update((a, b))
            groups[split][index].append(Relation(a, b, c, index))
        if factors & reserved_factors:
            raise ValueError("目標驗證集與最終測試集共用了分解質因數")
        reserved_factors.update(factors)

    if factor_task:
        for a, b in factor_training_pairs(widths[0], reserved_factors, config.data_seed):
            c = a * b
            index = bucket_index(c.bit_length(), config.buckets)
            if index is not None:
                groups["train"][index].append(Relation(a, b, c, index))
    else:
        for relation in all_relations(config.buckets):
            split = split_of(relation, config.data_seed, config.split_fractions)
            if relation.c not in reserved and split not in evaluation:
                groups[split][relation.bucket].append(relation)

    splits, summaries = {}, {}
    for split in SPLITS:
        rows_by_bucket, keys_by_bucket, counts = [], [], []
        for bucket in groups[split]:
            ordered = sorted(bucket, key=lambda relation: relation.key)
            keys_by_bucket.append(tuple(relation.key for relation in ordered))
            rows_by_bucket.append(torch.arange(len(ordered), dtype=torch.long))
            counts.append(len(ordered))
        splits[split] = SplitView(tuple(relation for bucket in groups[split] for relation in sorted(bucket,
                                       key=lambda item: item.key)), tuple(rows_by_bucket),
                                  tuple(keys_by_bucket), tuple(counts))
        summaries[split] = {config.buckets[index].name: count for index, count in enumerate(counts)}

    non_empty = tuple(count > 0 for count in summaries["train"].values())
    deficits = []
    for index, bucket in enumerate(config.buckets):
        train_count = splits["train"].counts[index]
        dev_count = splits["dev"].counts[index]
        held_out_count = splits["held_out"].counts[index]
        if train_count == 0:
            deficits.append(f"{bucket.name}: no train relations")
        minimum = config.min_eval_examples_per_bucket
        if "dev" in evaluation:
            if 0 < dev_count < minimum:
                deficits.append(f"{bucket.name}: 目標驗證集 {dev_count} 題，至少需要 {minimum} 題")
        elif dev_count < minimum:
            deficits.append(f"{bucket.name}: dev {dev_count} < min_eval_examples_per_bucket {minimum}")
        if (factor_task or "held_out" not in evaluation) and held_out_count < config.min_held_out_per_bucket:
            deficits.append(f"{bucket.name}: held_out {held_out_count} < min_held_out_per_bucket "
                            f"{config.min_held_out_per_bucket}")
    if deficits:
        raise ValueError("the frozen split cannot support this bucket plan; re-register the bucket "
                         "boundaries before comparing: " + "; ".join(deficits))

    def dataset_for(split: str) -> tuple[object, tuple[int, ...]]:
        rows = splits[split].relations
        group = sorted({value for relation in rows for value in relation.key})
        return make_dataset([row.sample_for(config.task) for row in rows], group, widths), tuple(row.bucket for row in rows)

    dev_dataset, dev_bucket_of_row = dataset_for("dev")
    held_out_dataset, held_out_bucket_of_row = dataset_for("held_out")
    lines = "\n".join(f"{split}\t{relation.key[0]}\t{relation.key[1]}\t{relation.c}\t{relation.bucket}"
                      for split in SPLITS for relation in sorted(splits[split].relations,
                                                                 key=lambda item: item.key))
    if factor_task:
        lines = f"factor\t{widths[2]}\n{lines}"
    fingerprint = {
        "schema_version": SCHEMA_VERSION, "data_seed": config.data_seed, "widths": list(widths),
        "buckets": [bucket.as_dict() for bucket in config.buckets],
        "split_fractions": list(config.split_fractions), "counts": summaries,
        "relations_sha256": sha256(lines.encode()).hexdigest(),
    }
    summary = {
        "relations": sum(count for values in summaries.values() for count in values.values()),
        "counts": summaries,
        "bucket_rules": [bucket.as_dict() for bucket in config.buckets],
        "non_empty_buckets": [bucket.name for bucket, filled in zip(config.buckets, non_empty) if filled],
    }
    return DataPlan(config.buckets, splits, dev_dataset, dev_bucket_of_row, held_out_dataset,
                    held_out_bucket_of_row, non_empty, fingerprint, summary)


# --- sampling -------------------------------------------------------------------------------------


class MixSampler:
    """Draws train rows by mix. It only reads train rows; the controller never gets this data."""

    def __init__(self, plan: DataPlan, config: AdaptiveConfig):
        self.plan, self.config = plan, config
        self.train = plan.splits["train"]
        self.datasets = []
        widths = config.model_config.widths
        for index, bucket in enumerate(config.buckets):
            relations = [relation for relation in self.train.relations if relation.bucket == index]
            samples = [relation.sample_for(config.task) for relation in relations]
            group = sorted({value for relation in relations for value in relation.key})
            self.datasets.append(make_dataset(samples, group, widths) if samples else None)
        self.rng = Random(config.data_seed)
        self.exposed_rows = 0
        self.unique_relations: set[tuple[int, int]] = set()

    def normalize(self, mix) -> tuple[float, ...]:
        weights = [value if filled else 0.0 for value, filled in zip(mix, self.plan.non_empty)]
        total = sum(weights)
        if total <= 0:
            filled = [1.0 if value else 0.0 for value in self.plan.non_empty]
            return tuple(value / sum(filled) for value in filled)
        return tuple(value / total for value in weights)

    def draw(self, mix, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Counter]:
        weights = self.normalize(mix)
        picks = Counter(self.rng.choices(range(len(self.config.buckets)), weights=list(weights), k=rows))
        tokens, labels, targets = [], [], []
        for index, count in sorted(picks.items()):
            dataset = self.datasets[index]
            if dataset is None or count == 0:
                continue
            rows_index = torch.tensor([self.rng.randrange(len(dataset)) for _ in range(count)],
                                      dtype=torch.long)
            part = dataset.batch(rows_index)
            tokens.append(part[0])
            labels.append(part[1])
            targets.append(part[2])
            self.unique_relations.update(self.train.keys_by_bucket[index][int(row) % len(dataset)]
                                         for row in rows_index.tolist())
        if not tokens:
            raise ValueError("the sampler produced an empty batch; every bucket in the mix is empty")
        self.exposed_rows += rows
        return torch.cat(tokens), torch.cat(labels), torch.cat(targets), picks


# --- dev gate, diagnostics and policy -------------------------------------------------------------


def gate_metrics(model: NeuroRSA, dataset, plan: DataPlan, config: AdaptiveConfig,
                 device: torch.device, *, progress: Callable[[int], None] | None = None) -> list[dict]:
    """Deterministic inference on the frozen slices using the existing integer scoring."""
    report = evaluate(model, dataset, device, config.batch_size, detailed=True, progress=progress)
    factor_task = config.task == "factor"
    task = "reverse" if factor_task else "forward"
    groups = report["tasks"].get(task, {}).get("groups", [])
    minimum = (config.min_held_out_per_bucket if factor_task and dataset is plan.held_out_dataset
               else config.min_eval_examples_per_bucket)
    totals = [{"examples": 0, "numeric_examples": 0, "exact_matches": 0, "bit_hits": 0, "bit_total": 0}
              for _ in config.buckets]
    for group in groups:
        index = bucket_index(group["c_bits"], config.buckets)
        if index is None:
            continue
        totals[index]["examples"] += group["examples"]
        totals[index]["numeric_examples"] += group["numeric_examples"]
        # A verified factor pair for a known semiprime is its exact answer in either order.
        totals[index]["exact_matches"] += group["verified_candidates"] if factor_task else group["exact_matches"]
        if group["bit_accuracy"] is not None and group["numeric_examples"]:
            totals[index]["bit_hits"] += group["bit_accuracy"] * group["numeric_examples"]
            totals[index]["bit_total"] += group["numeric_examples"]
    metrics = []
    for index, bucket in enumerate(config.buckets):
        values = totals[index]
        denominator = values["numeric_examples"]
        exact_match = values["exact_matches"] / denominator if denominator else None
        metrics.append({
            "bucket": bucket.name,
            "examples": values["examples"],
            "numeric_examples": denominator,
            "exact_matches": values["exact_matches"],
            "exact_match": exact_match,
            "exact_match_ci95": wilson(values["exact_matches"], denominator) if denominator else None,
            "bit_accuracy": values["bit_hits"] / values["bit_total"] if values["bit_total"] else None,
            "missing": denominator == 0,
            "insufficient_denominator": denominator < minimum,
        })
    return metrics


def diagnose(metrics: list[dict], previous: list[dict] | None, window: dict, config: AdaptiveConfig,
             state: "LoopState") -> dict:
    """Per-bucket trend flags. Missing values and zero denominators stay separate."""
    buckets = []
    for index, current in enumerate(metrics):
        entry = dict(current)
        entry["index"] = index
        meets_target = (not current["missing"] and not current["insufficient_denominator"]
                        and current["exact_match"] is not None
                        and current["exact_match"] >= config.promote_exact_match)
        # The streak counts this window too, so a promotion is decided in the window that completes it.
        entry["streak"] = state.streaks[index] + (1 if meets_target else 0)
        comparable = None
        if previous is not None:
            candidate = previous[index]
            # A slice change resets the comparison baseline: only equal denominators are comparable.
            if (not candidate["missing"] and not current["missing"]
                    and candidate["numeric_examples"] == current["numeric_examples"]):
                comparable = candidate["exact_match"]
        entry["previous_exact_match"] = comparable
        entry["delta"] = (current["exact_match"] - comparable) if comparable is not None else None
        steps = max(1, state.window_steps)
        entry["learning_progress"] = ((current["exact_match"] - comparable) / steps
                                      if comparable is not None else None)
        entry["best_exact_match"] = state.best[index]
        entry["regressed"] = (entry["streak"] >= config.promote_consecutive_windows
                              and state.best[index] is not None and current["exact_match"] is not None
                              and state.best[index] - current["exact_match"] >= config.regression_delta)
        buckets.append(entry)
    signals = [name for name, value in (("classification_loss", window["classification_loss"]),
                                        ("numeric_loss", window["numeric_loss"]),
                                        ("gradient_norm", window["gradient_norm"]))
               if value is None or not math.isfinite(value)]
    if not state.fingerprints_ok:
        signals.append("data_fingerprint")
    return {"buckets": buckets, "non_finite_signals": signals,
            "classification_loss": window["classification_loss"], "numeric_loss": window["numeric_loss"],
            "gradient_norm": window["gradient_norm"]}


def target_mix(focus: int, kind: str, config: AdaptiveConfig, non_empty: tuple[bool, ...]) -> tuple[float, ...]:
    """Deterministic mix for one focus bucket; only non-empty buckets receive mass."""
    count = len(config.buckets)
    usable = [index for index, filled in enumerate(non_empty) if filled]
    if not usable:
        raise ValueError("no non-empty training bucket to sample")
    masses = [0.0] * count
    if kind == "replay":
        primary, secondary, tertiary = (config.replay_focus_mass, config.replay_prerequisite_mass,
                                        config.replay_next_mass)
    else:
        primary, secondary, tertiary = config.focus_mass, config.prerequisite_mass, 0.0
    focus = focus if focus in usable else min(usable, key=lambda index: abs(index - focus))
    masses[focus] += primary
    used = primary
    for neighbour, mass in ((focus - 1, secondary), (focus + 1, tertiary)):
        if mass > 0 and 0 <= neighbour < count and non_empty[neighbour]:
            masses[neighbour] += mass
            used += mass
    remainder = max(0.0, 1.0 - used)
    others = [index for index in usable if masses[index] == 0.0]
    if remainder > 0 and others:
        share = remainder / len(others)
        for index in others:
            masses[index] += share
    elif remainder > 0:
        masses[focus] += remainder
    total = sum(masses)
    return tuple(value / total for value in masses)


@dataclass(frozen=True)
class LoopState:
    """Frozen snapshot the pure policy reads. Same snapshot in, same decision out."""
    step: int
    window: int
    mix: tuple[float, ...]
    focus: int
    streaks: tuple[int, ...]
    best: tuple[float | None, ...]
    non_empty: tuple[bool, ...]
    budget_reached: bool = False
    stop_requested: bool = False
    fingerprints_ok: bool = True
    window_steps: int = 1
    best_step: tuple[int, ...] = ()


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    mix: tuple[float, ...]
    focus: int
    evidence: dict


def decide(diagnostics: dict, state: LoopState, config: AdaptiveConfig) -> Decision:
    """Rule policy in the guide's priority order. Pure: no I/O, no RNG, no mutation."""
    buckets = diagnostics["buckets"]
    mix = state.mix
    evidence = {"step": state.step, "window": state.window, "focus": state.focus,
                "exact_matches": {entry["bucket"]: entry["exact_match"] for entry in buckets}}

    if state.budget_reached:
        return Decision("STOP", "step budget reached", mix, state.focus, evidence)
    if state.stop_requested:
        return Decision("STOP", "stop signal received", mix, state.focus, evidence)
    if diagnostics["non_finite_signals"]:
        return Decision("ABORT", "non-finite signal in " + ", ".join(diagnostics["non_finite_signals"]),
                        mix, state.focus, evidence)
    scored = [entry for entry in buckets if not entry["missing"] and not entry["insufficient_denominator"]]
    if not scored:
        missing = [entry["bucket"] for entry in buckets if entry["missing"]]
        thin = [entry["bucket"] for entry in buckets if not entry["missing"] and entry["insufficient_denominator"]]
        return Decision("HOLD", f"no usable dev slice (missing: {missing}, below denominator: {thin})",
                        mix, state.focus, evidence)

    focus = state.focus
    current = buckets[focus] if 0 <= focus < len(buckets) else None

    regressed = [entry for entry in buckets if entry["regressed"] and entry["index"] < focus]
    if regressed:
        entry = min(regressed, key=lambda item: item["exact_match"])
        return Decision("REPLAY",
                        f"{entry['bucket']} dropped from {entry['best_exact_match']:.4g} to "
                        f"{entry['exact_match']:.4g} (>= regression_delta {config.regression_delta})",
                        target_mix(focus, "replay", config, state.non_empty), focus,
                        {**evidence, "trigger_bucket": entry["bucket"],
                         "trigger_delta": entry["delta"], "trigger_best": entry["best_exact_match"]})

    if current is not None and current["streak"] >= config.promote_consecutive_windows:
        harder = [entry["index"] for entry in scored if entry["index"] > focus and state.non_empty[entry["index"]]]
        if harder:
            return Decision("PROMOTE",
                            f"{current['bucket']} reached {current['exact_match']:.4g} exact match for "
                            f"{current['streak']} consecutive windows",
                            target_mix(harder[0], "focus", config, state.non_empty), harder[0],
                            {**evidence, "promoted_from": current["bucket"]})

    prerequisite = focus - 1
    if (current is not None and prerequisite >= 0 and state.non_empty[prerequisite]
            and current["exact_match"] is not None
            and current["exact_match"] < config.promote_exact_match):
        prior = buckets[prerequisite]
        if (prior["exact_match"] is not None and prior["exact_match"] < config.promote_exact_match
                and not prior["missing"] and not prior["insufficient_denominator"]):
            return Decision("REMEDIATE",
                            f"{current['bucket']} at {current['exact_match']:.4g} and prerequisite "
                            f"{prior['bucket']} at {prior['exact_match']:.4g} are both below "
                            f"{config.promote_exact_match}",
                            target_mix(prerequisite, "focus", config, state.non_empty), prerequisite,
                            {**evidence, "remediate_to": prior["bucket"]})

    return Decision("HOLD", "no promotion, regression, remediation or stop signal applies", mix, focus,
                    evidence)


def advance(state: LoopState, decision: Decision, diagnostics: dict, config: AdaptiveConfig,
            steps_done: int) -> LoopState:
    """Pure state update: streaks, best scores, focus and the next window's mix."""
    streaks = list(state.streaks)
    best = list(state.best)
    best_step = list(state.best_step) + [0] * (len(config.buckets) - len(state.best_step))
    for entry in diagnostics["buckets"]:
        index = entry["index"]
        if (not entry["missing"] and not entry["insufficient_denominator"]
                and entry["exact_match"] is not None
                and entry["exact_match"] >= config.promote_exact_match):
            streaks[index] = streaks[index] + 1
        else:
            streaks[index] = 0
        if entry["exact_match"] is not None:
            previous = best[index]
            if previous is None or entry["exact_match"] > previous:
                best[index] = entry["exact_match"]
                best_step[index] = state.step + steps_done
    return LoopState(step=state.step + steps_done, window=state.window + 1, mix=decision.mix, focus=decision.focus,
                     streaks=tuple(streaks), best=tuple(best), non_empty=state.non_empty,
                     fingerprints_ok=state.fingerprints_ok, window_steps=config.evaluate_every,
                     best_step=tuple(best_step))


def fixed_decision(policy: str, state: LoopState, weights, diagnostics: dict,
                   plan: DataPlan) -> Decision:
    """Non-adaptive controls: budget and stop signals only; the mix never adapts."""
    evidence = {"step": state.step, "window": state.window, "focus": state.focus}
    if diagnostics["non_finite_signals"]:
        return Decision("ABORT", "non-finite signal in " + ", ".join(diagnostics["non_finite_signals"]),
                        weights, state.focus, evidence)
    if state.budget_reached:
        return Decision("STOP", "step budget reached", weights, state.focus, evidence)
    if state.stop_requested:
        return Decision("STOP", "stop signal received", weights, state.focus, evidence)
    if policy == "fixed-curriculum":
        return Decision("SCHEDULE", "pre-registered schedule at the next window", weights, state.focus,
                        evidence)
    return Decision("HOLD", "fixed-random keeps the uniform mix", uniform_mix(plan), state.focus, evidence)


def schedule_mix(config: AdaptiveConfig, step: int) -> tuple[float, ...]:
    """The mix registered for the window containing this step."""
    mix = None
    for registered, values in config.schedule:
        if registered <= step:
            mix = values
    if mix is None:
        raise ValueError("the schedule has no entry at or before this step")
    return tuple(mix)


def uniform_mix(plan: DataPlan) -> tuple[float, ...]:
    filled = sum(1 for value in plan.non_empty if value)
    return tuple((1.0 / filled) if value else 0.0 for value in plan.non_empty)


# --- run loop -------------------------------------------------------------------------------------


def diagnostic_block(model, plan: DataPlan, config: AdaptiveConfig, device: torch.device,
                     state: LoopState, metrics: list[dict], previous_metrics: list[dict] | None,
                     strata_sums: dict[str, float], steps_in_window: int, snapshot: dict,
                     baseline_denominators: dict[str, int], probe_batch) -> dict:
    """V0.2 observations for one window. Every rule carries the control that can refute it."""
    means = {key: value / max(1, steps_in_window) for key, value in strata_sums.items()}
    exact = {row["bucket"]: row["exact_match"] for row in metrics}
    previous = {row["bucket"]: row["exact_match"] for row in (previous_metrics or [])}
    denominators = {row["bucket"]: row["numeric_examples"] for row in metrics}
    denominators_ok = {bucket: denominators[bucket] == baseline_denominators.get(bucket, denominators[bucket])
                       for bucket in denominators}
    best = {row["bucket"]: value for row, value in zip(metrics, state.best) if value is not None}
    best_step = {row["bucket"]: step for row, step in zip(metrics, state.best_step)}
    strata = strata_report(means, parameter_delta(model, snapshot), config, exact)
    taxonomy = taxonomy_report(dev_predictions(model, plan.dev_dataset, device, config.batch_size), config)
    block = {"strata": strata, "taxonomy": taxonomy,
             "learning_progress": learning_progress(exact, previous, max(1, state.window_steps)),
             "forgetting": forgetting_report(best, best_step, exact, state.step, denominators_ok, config)}
    rules = list(strata["rules"]) + list(taxonomy["rules"]) + list(block["forgetting"]["rules"])
    if probe_batch is not None and (state.window + 1) % config.probe_every_windows == 0:
        probe = run_overfit_probe(model, probe_batch, device, config)
        rules += probe_rules(probe, exact)
        block["probe"] = probe
    block["rules_fired"] = [item["rule"] for item in rules]
    block["rules"] = rules
    return block


def read_control(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8").strip() or None
    except (FileNotFoundError, UnicodeDecodeError):
        return None


def run_adaptive(config: AdaptiveConfig, device: torch.device, output: Path,
                 control: Path | None = None) -> dict:
    """One reproducible adaptive run. Writes run_plan.json, events.jsonl and run_report.json only."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty; refusing to overwrite an existing run")
    if output.exists():
        raise ValueError(f"{output} already exists; use a new run directory")
    output.mkdir(parents=True)
    control = Path(control) if control is not None else output / "adaptive.control"

    plan = plan_data(config)
    environment = training_environment(device)
    sampler = MixSampler(plan, config)
    initial = (list(config.initial_mix) if config.initial_mix is not None
               else list(uniform_mix(plan)))
    weights = sampler.normalize(initial)
    python_random.seed(config.seed)
    np.random.seed(config.seed % 2**32)
    torch.manual_seed(config.seed)
    model = NeuroRSA(config.model_config, weight_bits=QUANTIZED_PRECISIONS.get(config.precision)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    parameters = sum(value.numel() for value in model.parameters())
    configuration_hash = json_hash(config.as_dict())

    write_json(output / "run_plan.json", {
        "schema_version": SCHEMA_VERSION, "run_id": output.name, "configuration": config.as_dict(),
        "configuration_sha256": configuration_hash,
        "model": {"architecture": config.model_config.as_dict(), "parameters": parameters,
                  "device": str(device)},
        "policy": config.policy, "initial_mix": list(weights),
        "data_fingerprint": plan.fingerprint, "data_summary": plan.summary,
        "budget": {"max_steps": config.max_steps, "max_seconds": config.max_seconds,
                   "evaluate_every": config.evaluate_every, "batch_size": config.batch_size},
        "environment": environment,
        "persistence": "no weights, optimizer state, RNG state, snapshot or export are written",
    })

    started = perf_counter()
    events = output / "events.jsonl"
    state = LoopState(step=0, window=0, mix=weights, focus=0, streaks=(0,) * len(config.buckets),
                      best=(None,) * len(config.buckets), non_empty=plan.non_empty,
                      window_steps=config.evaluate_every, best_step=(0,) * len(config.buckets))
    probe_batch = sampler.draw(uniform_mix(plan), config.probe_batch)[:3] if config.diagnostics else None
    baseline_denominators: dict[str, int] = {}
    previous_metrics: list[dict] | None = None
    status, failure, action, reason = "running", None, "HOLD", "run started"
    window_losses = {"classification_loss": 0.0, "numeric_loss": 0.0, "gradient_norm": 0.0}
    window_exposed = 0
    window_sampled: Counter = Counter()
    peak_vram_mib = None
    last_v02: dict | None = None

    def emit(record: dict) -> None:
        record = json_safe(record)
        with events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

    fingerprint_check = json_hash(plan.fingerprint)

    def studio_record(status: str, step: int, mix, focus: int, rules: list[str],
                      finished: bool = False, report: dict | None = None) -> None:
        """Non-weight Studio record: identity, live status and the control file path only."""
        write_json(output / "studio.json", {
            "name": output.name, "launched_by": "cli-adaptive", "kind": "adaptive",
            "policy": config.policy, "device": str(device), "status": status, "step": step,
            "steps_limit": config.max_steps, "mix": [round(value, 6) for value in mix],
            "focus": config.buckets[focus].name, "buckets": [bucket.name for bucket in config.buckets],
            "rules_fired": rules, "control_file": str(control), "finished": finished,
            "final_action": (report or {}).get("final_action"),
            "events": "events.jsonl", "run_report": "run_report.json",
        })

    studio_record("running", 0, weights, 0, [])
    emit({"event": "start", "run_id": output.name, "policy": config.policy, "mix": list(weights),
          "buckets": [bucket.name for bucket in config.buckets], "parameters": parameters,
          "data_sha256": plan.fingerprint["relations_sha256"]})

    try:
        while state.step < config.max_steps:
            window_start = state.step
            window_end = min(state.step + config.evaluate_every, config.max_steps)
            if config.policy == "fixed-curriculum":
                weights = sampler.normalize(schedule_mix(config, window_start))
            elif config.policy == "fixed-random":
                weights = uniform_mix(plan)
            window_losses = {"classification_loss": 0.0, "numeric_loss": 0.0, "gradient_norm": 0.0}
            window_exposed = 0
            window_sampled = Counter()
            snapshot = parameter_snapshot(model) if config.diagnostics else {}
            strata_sums: dict[str, float] = {}
            model.train()
            steps_in_window = 0
            aborted = False
            for _ in range(window_end - window_start):
                tokens, labels, targets, picks = sampler.draw(weights, config.batch_size)
                tokens, labels, targets = tokens.to(device), labels.to(device), targets.to(device)
                window_sampled.update(picks)
                window_exposed += config.batch_size
                optimizer.zero_grad(set_to_none=True)
                classes, bits = model(tokens)
                classification, numeric = losses(classes, bits, labels, targets)
                try:
                    (classification + numeric).backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                                   error_if_nonfinite=True)
                except (FloatingPointError, RuntimeError) as exc:
                    failure = f"non-finite gradient at step {state.step + steps_in_window}: {exc}"
                    aborted = True
                    break
                if config.diagnostics:
                    for stratum_key, stratum_value in layer_gradient_norms(model).items():
                        strata_sums[stratum_key] = strata_sums.get(stratum_key, 0.0) + stratum_value
                optimizer.step()
                steps_in_window += 1
                for name, value in (("classification_loss", float(classification.detach())),
                                    ("numeric_loss", float(numeric.detach())),
                                    ("gradient_norm", float(gradient_norm))):
                    window_losses[name] += value / (window_end - window_start)
                if device.type == "cuda":
                    peak_vram_mib = torch.cuda.max_memory_allocated(device) / 1024**2
                if config.max_seconds and perf_counter() - started > config.max_seconds:
                    break
            state = replace(state, step=window_start + steps_in_window, mix=weights)
            if aborted:
                status, action, reason = "failed", "ABORT", failure
                break
            state = replace(state, window_steps=max(1, state.step - window_start))
            model.eval()
            metrics = gate_metrics(model, plan.dev_dataset, plan, config, device)
            v02 = (diagnostic_block(model, plan, config, device, state, metrics, previous_metrics,
                                    strata_sums, steps_in_window, snapshot, baseline_denominators,
                                    probe_batch) if config.diagnostics else None)
            if config.diagnostics and not baseline_denominators:
                baseline_denominators = {row["bucket"]: row["numeric_examples"] for row in metrics}
            model.train()
            diagnostics = diagnose(metrics, previous_metrics, window_losses, config, state)
            while read_control(control) == "pause":  # in-memory pause: nothing is written
                studio_record("pausing", state.step, weights, state.focus,
                              list((v02 or {}).get("rules_fired", [])))
                sleep(0.5)
            stop_requested = read_control(control) == "stop"
            budget_reached = (state.step >= config.max_steps
                              or (config.max_seconds and perf_counter() - started > config.max_seconds))
            state = replace(state, stop_requested=stop_requested, budget_reached=budget_reached,
                            fingerprints_ok=json_hash(plan.fingerprint) == fingerprint_check)
            decision = (decide(diagnostics, state, config) if config.policy == "adaptive"
                        else fixed_decision(config.policy, state, weights, diagnostics, plan))
            sampled_counts = {config.buckets[index].name: count for index, count in window_sampled.items()}
            emit({"event": "window", "window": state.window, "start_step": window_start,
                  "end_step": state.step, "exposed_rows": window_exposed,
                  "unique_relations": len(sampler.unique_relations),
                  "requested_mix": [round(value, 6) for value in weights],
                  "sampled_by_bucket": sampled_counts,
                  "dev": metrics, "loss": window_losses, "gradient_norm": window_losses["gradient_norm"],
                  "diagnostics": {"non_finite_signals": diagnostics["non_finite_signals"],
                                  "regressed": [entry["bucket"] for entry in diagnostics["buckets"]
                                                if entry["regressed"]],
                                  "learning_progress": {entry["bucket"]: entry["learning_progress"]
                                                        for entry in diagnostics["buckets"]}},
                  "action": decision.action, "reason": decision.reason,
                  "next_mix": [round(value, 6) for value in decision.mix],
                  "focus": config.buckets[decision.focus].name, "evidence": decision.evidence,
                  "v02": v02,
                  "seconds": round(perf_counter() - started, 3)})
            studio_record("running", state.step, weights, state.focus,
                          list((v02 or {}).get("rules_fired", [])))
            action, reason = decision.action, decision.reason
            previous_metrics = metrics
            if v02 is not None:
                last_v02 = v02
            if decision.action == "ABORT":
                status, failure = "failed", decision.reason
                break
            state = advance(state, decision, diagnostics, config, 0)
            weights = sampler.normalize(decision.mix)
            if decision.action == "STOP":
                status = "stopped" if reason == "stop signal received" else "completed"
                break
            if config.max_seconds and perf_counter() - started > config.max_seconds:
                status = "completed"
                break
        else:
            status = "completed"
    except Exception as exc:  # keep the failure run, the log and the reason
        status, failure, action = "failed", f"{type(exc).__name__}: {exc}", "ABORT"
        emit({"event": "failure", "step": state.step, "reason": failure})

    held_out = None
    if status in {"completed", "stopped"}:
        model.eval()
        held_out = gate_metrics(model, plan.held_out_dataset, plan, config, device)
    report = {
        "schema_version": SCHEMA_VERSION, "run_id": output.name, "status": status,
        "policy": config.policy, "configuration_sha256": configuration_hash,
        "data_sha256": plan.fingerprint["relations_sha256"], "final_action": action, "final_reason": reason,
        "steps": state.step, "optimizer_updates": state.step,
        "exposed_rows": sampler.exposed_rows, "unique_train_relations": len(sampler.unique_relations),
        "total_tokens": state.step * config.batch_size * (sum(config.model_config.widths) + 1),
        "last_dev": previous_metrics, "held_out": held_out,
        "diagnostics": (None if last_v02 is None else {
            "version": "V0.2", "rules_fired": last_v02["rules_fired"],
            "median_gradient_norm": last_v02["strata"]["median_norm"],
            "strata": last_v02["strata"]["strata"], "taxonomy": last_v02["taxonomy"],
            "learning_progress": last_v02["learning_progress"], "forgetting": last_v02["forgetting"],
            "probe": (None if last_v02.get("probe") is None else
                      {key: last_v02["probe"][key] for key in
                       ("steps", "batch_rows", "initial_loss", "final_loss", "loss_ratio", "memorized")}),
            "caveat": last_v02["strata"]["caveat"]}),
        "resources": {"wall_clock_seconds": round(perf_counter() - started, 3), "device": str(device),
                      "peak_vram_mib": peak_vram_mib, "parameters": parameters},
        "failure": failure,
        "persistence": "no weights written; rerun with the same config reproduces the plan, sampling and decisions",
    }
    write_json(output / "run_report.json", report)
    studio_record(status, state.step, weights, state.focus,
                  list((last_v02 or {}).get("rules_fired", [])), finished=True, report=report)
    return report
