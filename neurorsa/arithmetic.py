"""Four-arithmetic dataset family: addition, subtraction, multiplication and division.

The RSA pipeline (``domain``, ``data``, ``dataset_store``, ``external_data``) stays untouched.
An arithmetic relation is ``(op, a, b, c)`` with ``op`` in ``add|sub|mul|div`` and the operands
restricted to ``[0, 255]``; the result fits ``[0, 65535]``. Subtraction requires ``a >= b``
(a non-negative result) and division requires an exact quotient with ``b >= 1``.

Rows are encoded as four fields with widths ``(2, 8, 8, 16)`` so the operation is an explicit
model input instead of something the model must infer from the values. Frozen layout follows
the ``dataset_store`` conventions: ``manifest.json`` plus per-split JSONL relation files, each
sealed with SHA-256. Task samples (forward / commuted / validate / wrong answer) are derived
from the frozen positive relations exactly like ``external_data.samples_for`` does for RSA.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch
from torch import Tensor

from .artifact import atomic_output
from .data import SPLITS, Sample
from .dataset_store import json_bytes, write_json
from .encoding import encode, masked_target

OPERATIONS = ("add", "sub", "mul", "div")
OP_SYMBOLS = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
OP_CODES = {name: index for index, name in enumerate(OPERATIONS)}
CODED_OPERATIONS = tuple(OPERATIONS)
ARITH_WIDTHS = (2, 8, 8, 16)
ARITH_FIELD_NAMES = ("op", "a", "b", "c")
MAX_OPERAND = (1 << ARITH_WIDTHS[1]) - 1
MAX_RESULT = (1 << ARITH_WIDTHS[3]) - 1
ARITH_DATA_VERSION = 1
MIN_OPERAND_GROUP = 2
DEFAULT_OPERAND_GROUPS = {"train": 144, "validation": 56, "test": 56}
DEFAULT_RELATIONS_PER_OPERATION = {"train": 300, "validation": 40, "test": 40}
ARITH_TASKS = ("forward", "validate")
ARITH_PATTERNS = {
    (True, True, True, False): "forward",
    (True, True, True, True): "validate",
}

ArithValues = tuple[int, int, int, int | None]
Relation = tuple[str, int, int, int]


def operation_result(op: str, a: int, b: int) -> int | None:
    """Result of ``a op b`` under the dataset constraints; None when the pair is not a relation."""
    if op not in OP_CODES:
        raise ValueError(f"unknown operation {op!r}")
    if op == "add":
        return a + b
    if op == "sub":
        return a - b if a >= b else None
    if op == "mul":
        return a * b
    return a // b if b >= 1 and a % b == 0 else None


def relation_error(op: str, a: int, b: int, c: int) -> str | None:
    """Exact verification for a full ``(op, a, b, c)`` relation; None means the relation is valid."""
    if op not in OP_CODES:
        return "unknown_operation"
    for operand in (a, b):
        if not 0 <= operand <= MAX_OPERAND:
            return "operand_out_of_range"
    if c > MAX_RESULT:
        return "result_out_of_range"
    result = operation_result(op, a, b)
    if result is None:
        if op == "sub":
            return "negative_result"
        return "division_by_zero" if b == 0 else "inexact_division"
    return None if c == result else "result_mismatch"


def is_valid_relation(op: str, a: int, b: int, c: int) -> bool:
    return relation_error(op, a, b, c) is None


def arith_task_for(values: ArithValues) -> str:
    pattern = tuple(value is not None for value in values)
    try:
        return ARITH_PATTERNS[pattern]
    except KeyError as exc:
        raise ValueError("supply OP, A and B, or all four values") from exc


def samples_for(relation: Relation) -> tuple[Sample, ...]:
    """Task samples for one frozen relation: forward, commuted operands, validate, wrong answer.

    The commuted sample is positive when the operation still accepts the swapped operands and a
    constraint negative otherwise (negative subtraction result, division by zero, inexact division).
    """
    op, a, b, c = relation
    code = OP_CODES[op]
    samples = [
        Sample((code, a, b, None), (code, a, b, c)),
        Sample((code, a, b, c), (code, a, b, c)),
        Sample((code, a, b, c ^ 1), None, "result_mismatch"),
    ]
    result = operation_result(op, b, a)
    if result is not None:
        samples.append(Sample((code, b, a, None), (code, b, a, result)))
    elif op == "sub":
        samples.append(Sample((code, b, a, None), None, "negative_result"))
    else:
        samples.append(Sample((code, b, a, None), None, "division_by_zero" if a == 0 else "inexact_division"))
    return tuple(samples)


@dataclass(frozen=True)
class ArithDataset:
    tokens: Tensor
    labels: Tensor
    targets: Tensor
    tasks: tuple[str, ...]
    samples: tuple[Sample, ...]
    operands: tuple[int, ...]
    widths: tuple[int, int, int, int] = ARITH_WIDTHS

    def __len__(self) -> int:
        return len(self.tokens)

    def batch(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.tokens[rows], self.labels[rows], self.targets[rows]


def make_arithmetic_dataset(samples: list[Sample], operands: list[int],
                            widths: tuple[int, int, int, int] = ARITH_WIDTHS) -> ArithDataset:
    if not samples:
        raise ValueError("dataset split is empty")
    encoded = [encode(sample.inputs, widths) for sample in samples]
    token_length = sum(widths) + 1
    return ArithDataset(
        tokens=torch.tensor(encoded, dtype=torch.long).reshape(-1, token_length),
        labels=torch.tensor([int(sample.answer is not None) for sample in samples], dtype=torch.long),
        targets=torch.tensor([masked_target(tokens, sample.answer, widths)
                              for tokens, sample in zip(encoded, samples)],
                             dtype=torch.long).reshape(-1, token_length),
        tasks=tuple(arith_task_for(sample.inputs) for sample in samples),
        samples=tuple(samples),
        operands=tuple(sorted(operands)),
        widths=widths,
    )


def _split_counts(overrides: dict[str, int] | None, defaults: dict[str, int], label: str,
                  minimum: int = 1) -> dict[str, int]:
    values = {**defaults, **(overrides or {})}
    unknown = set(values) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split names in {label}: {sorted(unknown)}")
    resolved = {}
    for name in SPLITS:
        value = values[name]
        if type(value) is not int or value < minimum:
            raise ValueError(f"each split needs at least {minimum} for {label}")
        resolved[name] = value
    return resolved


def _relation_space(op: str, operands: list[int]) -> int:
    size = len(operands)
    if op in {"add", "mul"}:
        return size * size
    if op == "sub":
        return size * (size + 1) // 2
    return sum(1 for divisor in operands if divisor >= 1
               for dividend in operands if dividend % divisor == 0)


def _operation_relations(op: str, operands: list[int], count: int, random: Random) -> list[Relation]:
    space = _relation_space(op, operands)
    if count > space:
        raise ValueError(f"{op} has {space} distinct operand pairs but {count} relations were requested")
    pairs = set()
    if op == "div":
        pairs.update((dividend, divisor) for divisor in operands if divisor >= 1
                     for dividend in operands if dividend % divisor == 0)
    elif op == "sub":
        pairs.update((max(a, b), min(a, b)) for a in operands for b in operands)
    else:
        pairs.update((a, b) for a in operands for b in operands)
    values = sorted(pairs)
    random.shuffle(values)
    return [(op, a, b, operation_result(op, a, b)) for a, b in values[:count]]


def generate_splits(seed: int, operand_groups: dict[str, int],
                   relations_per_operation: dict[str, int]) -> tuple[dict[str, list[Relation]], dict[str, list[int]]]:
    """Disjoint operand groups per split, then the requested relations of every operation per split."""
    random = Random(seed)
    operands = list(range(MAX_OPERAND + 1))
    random.shuffle(operands)
    sizes = [operand_groups[name] for name in SPLITS]
    if sum(sizes) > len(operands):
        raise ValueError(f"operand groups need at most {len(operands)} values in total")
    groups: dict[str, list[int]] = {}
    cursor = 0
    for name, size in zip(SPLITS, sizes):
        groups[name] = operands[cursor:cursor + size]
        cursor += size
    relations: dict[str, list[Relation]] = {}
    for name in SPLITS:
        bucket = []
        for op in OPERATIONS:
            bucket.extend(_operation_relations(op, groups[name], relations_per_operation[name], random))
        relations[name] = bucket
    return relations, groups


def build_split_dataset(relations: list[Relation], operands: list[int]) -> ArithDataset:
    samples: list[Sample] = []
    for relation in relations:
        samples.extend(samples_for(relation))
    unique: dict[ArithValues, Sample] = {}
    for sample in samples:
        original = unique.setdefault(sample.inputs, sample)
        if original != sample:
            raise ValueError("conflicting labels for the same task input")
    return make_arithmetic_dataset(list(unique.values()), operands)


def build_arithmetic_datasets(seed: int, *, operand_groups: dict[str, int] | None = None,
                              relations_per_operation: dict[str, int] | None = None,
                              version: int = ARITH_DATA_VERSION) -> dict[str, ArithDataset]:
    if version != ARITH_DATA_VERSION:
        raise ValueError("unsupported arithmetic dataset generator version")
    groups = _split_counts(operand_groups, DEFAULT_OPERAND_GROUPS, "operand group", MIN_OPERAND_GROUP)
    counts = _split_counts(relations_per_operation, DEFAULT_RELATIONS_PER_OPERATION, "relations per operation")
    relations, operands = generate_splits(seed, groups, counts)
    datasets = {name: build_split_dataset(relations[name], operands[name]) for name in SPLITS}
    audit_arithmetic_splits(datasets)
    return datasets


def audit_arithmetic_splits(datasets: dict[str, ArithDataset]) -> None:
    seen_inputs: set[ArithValues] = set()
    seen_relations: set[tuple] = set()
    seen_operands: set[int] = set()
    for name, data in datasets.items():
        operands = set(data.operands)
        if operands & seen_operands:
            raise ValueError("operand groups overlap")
        seen_operands.update(operands)
        inputs: set[ArithValues] = set()
        relations: set[tuple] = set()
        for sample in data.samples:
            code, a, b, c = sample.inputs
            if type(code) is not int or not 0 <= code < len(CODED_OPERATIONS):
                raise ValueError(f"unknown operation code in {name}")
            op = CODED_OPERATIONS[code]
            inputs.add(sample.inputs)
            if a not in operands or b not in operands:
                raise ValueError(f"operand outside the {name} group in {name}")
            if sample.answer is not None:
                if c is not None:
                    if relation_error(op, a, b, c) is not None:
                        raise ValueError(f"invalid positive relation in {name}")
                    relations.add((op, a, b, c))
                else:
                    answer_code, answer_a, answer_b, answer_c = sample.answer
                    if (answer_code, answer_a, answer_b) != (code, a, b) or answer_c is None:
                        raise ValueError(f"target contradicts the visible input in {name}")
                    if relation_error(op, a, b, answer_c) is not None:
                        raise ValueError(f"invalid target in {name}")
                    relations.add((op, a, b, answer_c))
            else:
                if not sample.negative_reason:
                    raise ValueError(f"negative sample without a reason in {name}")
                if c is None:
                    if operation_result(op, a, b) is not None:
                        raise ValueError(f"negative sample could still be completed in {name}")
                elif relation_error(op, a, b, c) is None:
                    raise ValueError(f"negative sample is actually valid in {name}")
        if len(inputs) != len(data.samples):
            raise ValueError(f"task inputs are duplicated in {name}")
        if inputs & seen_inputs or relations & seen_relations:
            raise ValueError("dataset relations or task inputs overlap across splits")
        seen_inputs.update(inputs)
        seen_relations.update(relations)


def relation_row(relation: Relation) -> bytes:
    op, a, b, c = relation
    return json_bytes({"op": op, "a": a, "b": b, "c": c})


def parse_relation_row(row: dict) -> Relation:
    if not isinstance(row, dict) or set(row) != set(ARITH_FIELD_NAMES):
        raise ValueError("arithmetic rows must carry exactly op, a, b and c")
    values = []
    for key in ("a", "b", "c"):
        value = row[key]
        if type(value) is not int:
            raise ValueError(f"{key} must be a JSON integer")
        values.append(value)
    relation = (row["op"], *values)
    error = relation_error(*relation)
    if error is not None:
        raise ValueError(f"frozen arithmetic dataset contains an invalid record: {error}")
    return relation


def arithmetic_split_stats(data: ArithDataset, relations: list[Relation]) -> dict:
    counts = Counter()
    operand_frequency = Counter()
    for sample, task in zip(data.samples, data.tasks):
        counts[(task, sample.negative_reason or "valid")] += 1
    for _, a, b, _ in relations:
        operand_frequency[a] += 1
        operand_frequency[b] += 1
    unique = len({sample.inputs for sample in data.samples})
    by_task = {}
    for (task, label), count in sorted(counts.items()):
        by_task.setdefault(task, {})[label] = count
    return {
        "relations": len(relations), "unique_count": unique, "duplicate_count": len(data.samples) - unique,
        "rows": len(data.samples), "operands": list(data.operands),
        "operand_frequency": {str(value): count for value, count in sorted(operand_frequency.items())},
        "tasks": by_task,
    }


def ensure_arithmetic_dataset(directory: Path, seed: int, *, operand_groups: dict[str, int] | None = None,
                              relations_per_operation: dict[str, int] | None = None,
                              version: int = ARITH_DATA_VERSION, verify_only: bool = False
                              ) -> tuple[dict[str, ArithDataset], dict]:
    """Freeze (or re-verify) the arithmetic dataset family under ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if not 0 <= seed < 2**63:
        raise ValueError("seed must be in [0, 2**63)")
    if version != ARITH_DATA_VERSION:
        raise ValueError("unsupported arithmetic dataset generator version")
    groups = _split_counts(operand_groups, DEFAULT_OPERAND_GROUPS, "operand group", MIN_OPERAND_GROUP)
    counts = _split_counts(relations_per_operation, DEFAULT_RELATIONS_PER_OPERATION, "relations per operation")
    config = {"generator_version": version, "seed": seed, "operations": list(OPERATIONS),
              "operand_groups": groups, "relations_per_operation": counts, "widths": list(ARITH_WIDTHS)}
    if path.exists():
        manifest = json.loads(path.read_bytes())
        if manifest.get("schema_version") != 1 or manifest.get("configuration") != config:
            raise ValueError("frozen dataset configuration does not match this run")
        datasets = {}
        for name in SPLITS:
            entry = manifest["splits"][name]
            raw = (directory / f"{name}.jsonl").read_bytes()
            if sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"frozen {name} dataset SHA-256 does not match the manifest")
            relations = [parse_relation_row(json.loads(line)) for line in raw.splitlines() if line.strip()]
            if len(relations) != entry["relations"]:
                raise ValueError(f"frozen {name} relation count does not match the manifest")
            datasets[name] = build_split_dataset(relations, entry["operands"])
            if arithmetic_split_stats(datasets[name], relations) != {k: v for k, v in entry.items() if k != "sha256"}:
                raise ValueError(f"frozen {name} dataset statistics do not match the manifest")
        audit_arithmetic_splits(datasets)
        return datasets, manifest
    if verify_only:
        raise ValueError(f"{path} does not exist; drop --verify-only to generate the dataset")
    relations, operands = generate_splits(seed, groups, counts)
    datasets = {name: build_split_dataset(relations[name], operands[name]) for name in SPLITS}
    audit_arithmetic_splits(datasets)
    splits = {}
    for name in SPLITS:
        raw = b"".join(relation_row(relation) for relation in relations[name])
        splits[name] = {**arithmetic_split_stats(datasets[name], relations[name]),
                        "sha256": sha256(raw).hexdigest()}
        with atomic_output(directory / f"{name}.jsonl") as temporary:
            temporary.write_bytes(raw)
    manifest = {"schema_version": 1, "configuration": config, "splits": splits}
    write_json(path, manifest)
    return datasets, manifest