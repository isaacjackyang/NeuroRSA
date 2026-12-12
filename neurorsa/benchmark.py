from collections import Counter
from collections.abc import Callable
from math import sqrt
from time import perf_counter

import torch

from .data import Dataset
from .dataset_store import values_dict
from .domain import invalid_reason, is_valid_candidate
from .encoding import IGNORE, MASK, decode
from .model import NeuroRSA

RECENT_EVALUATION_ANSWERS = 5


def wilson(success: int, count: int) -> list[float] | None:
    if count == 0:
        return None
    z = 1.95996398454
    fraction = success / count
    scale = 1 + z * z / count
    center = (fraction + z * z / (2 * count)) / scale
    margin = z * sqrt(fraction * (1 - fraction) / count + z * z / (4 * count * count)) / scale
    return [max(0.0, center - margin), min(1.0, center + margin)]


def numeric_matches(correct_bits: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    numeric = mask.any(dim=1)
    return numeric, (correct_bits | ~mask).all(dim=1) & numeric


def score_subset(data: Dataset, rows: list[int], predicted: torch.Tensor, bits: torch.Tensor,
                 statuses: list[str], candidates_verified: list[bool]) -> dict:
    labels = data.labels[rows]
    class_predictions = predicted[rows]
    targets = data.targets[rows]
    correct_bits = bits[rows].eq(targets)
    mask = targets.ne(IGNORE)
    numeric, matches = numeric_matches(correct_bits, mask)
    complete = int(matches.sum())
    numeric_count = int(numeric.sum())
    positives = int(labels.sum())
    classification = int(class_predictions.eq(labels).sum())
    false_accept = int(((class_predictions == 1) & (labels == 0)).sum())
    false_reject = int(((class_predictions == 0) & (labels == 1)).sum())
    verification = Counter(statuses[index] for index in rows)
    verified_candidates = sum(candidates_verified[index] for index in rows)
    return {
        "examples": len(rows), "positive_examples": positives, "negative_examples": len(rows) - positives,
        "classification_correct": classification, "classification_accuracy": classification / len(rows),
        "classification_ci95": wilson(classification, len(rows)),
        "numeric_examples": numeric_count,
        "bit_accuracy": float(correct_bits[mask].double().mean()) if mask.any() else None,
        "exact_matches": complete, "exact_match": complete / numeric_count if numeric_count else None,
        "exact_match_ci95": wilson(complete, numeric_count),
        "verified_candidates": verified_candidates,
        "verified_answer_rate": verified_candidates / numeric_count if numeric_count else None,
        "verified_statuses": dict(verification),
        "coverage": (verification["RSA"] + verification["not RSA"]) / len(rows),
        "not_solved_rate": verification["not_solved"] / len(rows),
        "false_acceptance": {"count": false_accept, "total": len(rows) - positives},
        "false_rejection": {"count": false_reject, "total": positives},
    }


def evaluation_question(data: Dataset, index: int) -> dict:
    return {"index": index + 1, "task": data.tasks[index], "input": values_dict(data.samples[index].inputs)}


def evaluation_batch_scores(data: Dataset, start: int, classes: torch.Tensor, bits: torch.Tensor) -> dict:
    end = start + len(classes)
    labels, targets = data.labels[start:end], data.targets[start:end]
    classification = classes.eq(labels)
    numeric, matches = numeric_matches(bits.eq(targets), targets.ne(IGNORE))
    recent = []
    for row in range(max(0, len(classes) - RECENT_EVALUATION_ANSWERS), len(classes)):
        index = start + row
        question = evaluation_question(data, index)
        missing = [key for key, value in question["input"].items() if value is None]
        predicted = values_dict(decode(bits[row].tolist(), data.widths)) if missing else {}
        answer = data.samples[index].answer
        expected = values_dict(answer) if answer is not None else {}
        recent.append({
            **question,
            "prediction": {key: predicted[key] for key in missing},
            "target": {key: expected[key] for key in missing if key in expected},
            "predicted_rsa": bool(classes[row]), "target_rsa": bool(labels[row]),
            "class_correct": bool(classification[row]), "numeric_correct": bool(matches[row]) if numeric[row] else None,
        })
    return {"classification_correct": int(classification.sum()), "numeric_examples": int(numeric.sum()),
            "exact_matches": int(matches.sum()), "recent": recent}


@torch.inference_mode()
def evaluate(model: NeuroRSA, data: Dataset, device: torch.device, batch_size: int, *, detailed: bool = False,
             progress: Callable[[int], None] | None = None, trace: Callable[[dict], None] | None = None) -> dict:
    model.eval()
    started = perf_counter()
    class_outputs, bit_outputs = [], []
    processed = 0
    progress_seconds = 0.0
    for batch in data.tokens.split(batch_size):
        if trace is not None:
            update_started = perf_counter()
            trace({"completed": processed, "batch_end": processed + len(batch),
                   "current": evaluation_question(data, processed)})
            progress_seconds += perf_counter() - update_started
        classes, bits = model(batch.to(device))
        predicted_classes, predicted_bits = classes.argmax(dim=-1).cpu(), bits.argmax(dim=-1).cpu()
        class_outputs.append(predicted_classes)
        bit_outputs.append(predicted_bits)
        if progress is not None or trace is not None:
            update_started = perf_counter()
            start = processed
            processed += len(batch)
            if progress is not None:
                progress(processed)
            if trace is not None:
                trace({"completed": processed, **evaluation_batch_scores(data, start, predicted_classes, predicted_bits)})
            progress_seconds += perf_counter() - update_started
    predictions, bits = torch.cat(class_outputs), torch.cat(bit_outputs)
    model_seconds = perf_counter() - started - progress_seconds
    indices = {}
    for index, task in enumerate(data.tasks):
        indices.setdefault(task, []).append(index)

    sources = data.samples
    outcomes, candidates = [], []
    verifier_started = perf_counter()
    for index, sample in enumerate(sources):
        values = sample.inputs
        if invalid_reason(values):
            outcomes.append("not RSA")
            candidates.append(False)
        elif None not in values:
            outcomes.append("RSA")
            candidates.append(False)
        else:
            candidate = decode([guess if token == MASK else token for token, guess in
                                zip(data.tokens[index].tolist(), bits[index].tolist())], data.widths)
            verified = is_valid_candidate(candidate)
            outcomes.append("RSA" if verified else "not_solved")
            candidates.append(verified)
    verification_seconds = perf_counter() - verifier_started
    scores = {}
    for task, rows in indices.items():
        score = score_subset(data, rows, predictions, bits, outcomes, candidates)
        if detailed:
            groups = {}
            for index in rows:
                sample = sources[index]
                c = sample.answer[2] if sample.answer else sample.inputs[2]
                reason = sample.negative_reason or "positive"
                groups.setdefault((c.bit_length() if c is not None else None, reason), []).append(index)
            score["groups"] = [
                {"c_bits": length, "category": category, **score_subset(data, group, predictions, bits, outcomes, candidates)}
                for (length, category), group in groups.items()
            ]
        scores[task] = score
    return {"primes": list(data.primes), "tasks": scores,
            "resources": {"model_seconds": model_seconds, "verification_seconds": verification_seconds,
                          "samples_per_second": len(sources) / max(model_seconds, 1e-9)}}


def latency_sample(model: NeuroRSA, data: Dataset, device: torch.device, sample_limit: int = 32) -> dict:
    from .runtime import Runtime

    engine = Runtime(model, device)
    times = {"model": [], "verification": []}
    for sample in data.samples[:sample_limit]:
        result = engine.solve(sample.inputs)
        if result.loops_executed:
            times["model"].append(result.model_ms)
        times["verification"].append(result.verification_ms)
    output = {}
    for name, values in times.items():
        if not values:
            output[name] = {"samples": 0, "p50_ms": None, "p95_ms": None}
        else:
            p50, p95 = torch.quantile(torch.tensor(values, dtype=torch.float64), torch.tensor([0.5, 0.95],
                                                                                    dtype=torch.float64)).tolist()
            output[name] = {"samples": len(values), "p50_ms": p50, "p95_ms": p95}
    return output
