from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .artifact import atomic_output
from .data import DATA_VERSION, PRIMES, RESEARCH_SPLITS, SPLITS, Dataset, Sample, build_datasets, make_dataset
from .domain import FIELD_NAMES, PUBLIC_TASK, WIDTHS, capacity_exceeded, is_prime, is_valid_candidate, parse_values, task_for


def json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def json_hash(value) -> str:
    return sha256(json_bytes(value)).hexdigest()


def write_json(path: Path, value) -> None:
    with atomic_output(path) as temporary:
        temporary.write_bytes(json_bytes(value))


def values_dict(values) -> dict:
    return {field: None if value is None else str(value) for field, value in zip(FIELD_NAMES, values)}


def dataset_rows(split: str, samples: tuple[Sample, ...]) -> bytes:
    rows = []
    for index, sample in enumerate(samples):
        task = task_for(sample.inputs)
        rows.append(json_bytes({
            "schema_version": 1, "sample_id": f"{split}-{index:06d}", "split": split,
            "task": PUBLIC_TASK.get(task, task), "input": values_dict(sample.inputs),
            "target": values_dict(sample.answer) if sample.answer is not None else None,
            "label": "RSA" if sample.answer is not None else "not RSA",
            "negative_reason": sample.negative_reason, "width": dict(zip(FIELD_NAMES, WIDTHS)),
        }))
    return b"".join(rows)


def split_stats(data: Dataset) -> dict:
    counts = Counter()
    factors = Counter()
    for sample, task in zip(data.samples, data.tasks):
        task = PUBLIC_TASK.get(task, task)
        counts[(task, sample.negative_reason or "RSA")] += 1
        if sample.answer is not None:
            factors.update(sample.answer[:2])
    unique = len({sample.inputs for sample in data.samples})
    by_task = {}
    for (task, label), count in sorted(counts.items()):
        by_task.setdefault(task, {})[label] = count
    return {
        "rows": len(data.samples), "unique_count": unique, "duplicate_count": len(data.samples) - unique,
        "primes": list(data.primes), "prime_frequency": {str(p): count for p, count in sorted(factors.items())},
        "tasks": by_task,
    }


def audit_splits(datasets: dict[str, Dataset], version: int, held_out_c_bits: int | None = None) -> None:
    seen_inputs = set()
    seen_relations = set()
    seen_primes = set()
    for name, data in datasets.items():
        inputs = set()
        relations = set()
        primes = set(data.primes)
        if name in RESEARCH_SPLITS:
            if primes != set(datasets["train"].primes):
                raise ValueError("research magnitude splits must use the training prime group")
        elif primes & seen_primes:
            raise ValueError("prime groups overlap")
        seen_primes.update(primes)
        excluded = set(PRIMES).difference(primes)
        for sample in data.samples:
            inputs.add(sample.inputs)
            if sample.answer is not None:
                a, b, c = sample.answer
                if a not in primes or b not in primes or not is_valid_candidate(sample.answer):
                    raise ValueError(f"invalid positive sample in {name}")
                if any(known is not None and known != value for known, value in zip(sample.inputs, sample.answer)):
                    raise ValueError(f"target contradicts the visible input in {name}")
                relations.add((min(a, b), max(a, b), c))
            else:
                if not sample.negative_reason or can_complete(sample.inputs):
                    raise ValueError(f"invalid negative sample in {name}")
                if version == DATA_VERSION and any(
                    value is not None and any(value % prime == 0 for prime in excluded) for value in sample.inputs
                ):
                    raise ValueError(f"excluded prime divides a negative example in {name}")
            product = sample.answer[2] if sample.answer else sample.inputs[2]
            if product is not None and held_out_c_bits is not None:
                if name == "train" and product.bit_length() == held_out_c_bits:
                    raise ValueError("held-out product length appears in the training split")
                if name == "test_c" and product.bit_length() != held_out_c_bits:
                    raise ValueError("length test contains an unexpected product length")
        if version == DATA_VERSION and len(inputs) != len(data.samples):
            raise ValueError(f"task inputs are duplicated in {name}")
        if inputs & seen_inputs or relations & seen_relations:
            raise ValueError("dataset relationships or task inputs overlap across splits")
        seen_inputs.update(inputs)
        seen_relations.update(relations)


def can_complete(values) -> bool:
    a, b, c = values
    if a is not None and b is not None:
        return a != b and is_prime(a) and is_prime(b) and (c is None or a * b == c)
    if a is not None or b is not None:
        factor = a if a is not None else b
        return is_prime(factor) and c % factor == 0 and c // factor != factor and is_prime(c // factor)
    return any(c % prime == 0 and c // prime != prime and is_prime(c // prime) for prime in PRIMES)


def ensure_dataset(directory: Path, seed: int, train_primes: int, validation_primes: int, version: int,
                   held_out_c_bits: int | None = None) -> tuple[dict[str, Dataset], dict]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    config = {"generator_version": version, "seed": seed, "train_primes": train_primes,
              "validation_primes": validation_primes, "widths": list(WIDTHS)}
    names = SPLITS
    if held_out_c_bits is not None:
        config["held_out_c_bits"] = held_out_c_bits
        names += RESEARCH_SPLITS
    if path.exists():
        manifest = json.loads(path.read_bytes())
        if manifest.get("schema_version") != 1 or manifest.get("configuration") != config:
            raise ValueError("frozen dataset configuration does not match this run")
        datasets = {}
        for name in names:
            entry = manifest["splits"][name]
            raw = (directory / f"{name}.jsonl").read_bytes()
            if sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"frozen {name} dataset SHA-256 does not match the manifest")
            samples = [parse_row(json.loads(line)) for line in raw.splitlines()]
            dataset = make_dataset(samples, entry["primes"])
            if split_stats(dataset) != {k: v for k, v in entry.items() if k != "sha256"}:
                raise ValueError(f"frozen {name} dataset statistics do not match the manifest")
            datasets[name] = dataset
        audit_splits(datasets, version, held_out_c_bits)
        return datasets, manifest

    datasets = build_datasets(seed, train_primes=train_primes, validation_primes=validation_primes,
                              version=version, held_out_c_bits=held_out_c_bits)
    audit_splits(datasets, version, held_out_c_bits)
    splits = {}
    for name, dataset in datasets.items():
        raw = dataset_rows(name, dataset.samples)
        splits[name] = {**split_stats(dataset), "sha256": sha256(raw).hexdigest()}
        with atomic_output(directory / f"{name}.jsonl") as temporary:
            temporary.write_bytes(raw)
    manifest = {"schema_version": 1, "configuration": config, "splits": splits}
    write_json(path, manifest)
    return datasets, manifest


def parse_row(row: dict) -> Sample:
    inputs = parse_values(**row["input"])
    answer = parse_values(**row["target"]) if row["target"] is not None else None
    task = task_for(inputs)
    if (row["schema_version"] != 1 or row["width"] != dict(zip(FIELD_NAMES, WIDTHS))
        or row["task"] != PUBLIC_TASK.get(task, task) or row["label"] != ("RSA" if answer else "not RSA")
        or capacity_exceeded(inputs) or (answer is not None and capacity_exceeded(answer))):
        raise ValueError("frozen dataset contains an invalid record")
    return Sample(inputs, answer, row["negative_reason"])
