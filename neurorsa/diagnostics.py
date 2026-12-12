"""ANLS V0.2 diagnostics: gradient stratification, single-batch overfit probe, error taxonomy,
learning progress and forgetting rate.

Every rule returns the observation that triggered it plus the control that can refute it. A
diagnostic that no measurement can contradict is not a diagnostic: each rule below names the
observation (a later window, a paired probe, a denominator check) that makes it false.

Nothing here writes weights, and nothing here decides the mix. The V0.1 policy stays in charge;
these records explain what the loop is doing.
"""
import copy
from contextlib import contextmanager
import json
from math import hypot, isfinite, sqrt
from time import perf_counter

import torch

from .domain import is_valid_candidate
from .encoding import IGNORE, MASK, decode
from .training import losses


def stratum(name: str) -> str:
    """Group parameters by the module that owns them; blocks stay separate per index."""
    parts = name.split(".")
    return ".".join(parts[:2]) if parts and parts[0] == "blocks" else (parts[0] if parts else name)


def layer_gradient_norms(model: torch.nn.Module) -> dict[str, float]:
    """Per-stratum gradient norm, read after backward and before the optimizer step."""
    strata: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        key = stratum(name)
        if parameter.grad is None:
            strata.setdefault(key, 0.0)
            continue
        value = float(parameter.grad.detach().norm())
        strata[key] = hypot(strata.get(key, 0.0), value) if key in strata else value
    return strata


@contextmanager
def profile_blocks(model):
    """Measure block outputs and sparse routing during a caller's training-only calibration."""
    hooks = []
    gradients = layer_gradient_norms(model)
    blocks = []
    records = []
    try:
        for index, block in enumerate(model.blocks):
            device = next(block.parameters()).device
            sum_square = torch.zeros((), dtype=torch.float64, device=device)
            count = []
            router = getattr(block, "sparse_ffn", None)
            counts = (torch.zeros(len(router.experts), dtype=torch.float32, device=device) if router is not None else None)

            def measure(_layer, args, output, *, total=sum_square, counts=count):
                keep = args[1] if len(args) > 1 else None
                values = output.float().square()
                if keep is not None:
                    values = values * keep.unsqueeze(-1)
                total.add_(values.sum(dtype=torch.float64))
                counts.append(output.numel() if keep is None else keep.sum().item() * output.size(-1))

            def routes(_layer, _args, output, *, histogram=counts):
                choices = output.argmax(dim=-1)
                histogram.scatter_add_(0, choices, torch.ones_like(choices, dtype=histogram.dtype))

            hooks.append(block.register_forward_hook(measure))
            if router is not None:
                hooks.append(router.router.register_forward_hook(routes))
            blocks.append((index, block, sum_square, count, counts))
        yield records
        for index, block, total, count, routes_count in blocks:
            weight = hypot(*(parameter.detach().norm().item() for parameter in block.parameters()))
            activation = sqrt(total.item() / max(1, sum(count)))
            gradient = gradients.get(f"blocks.{index}", 0.0)
            record = {"block": index, "weight_l2": weight, "activation_rms": activation, "gradient_l2": gradient}
            if not all(isfinite(value) for value in record.values()):
                raise ValueError("non-finite architecture block profile")
            if routes_count is not None:
                record["expert_tokens"] = [int(value) for value in routes_count.tolist()]
            records.append(record)
    finally:
        for hook in hooks:
            hook.remove()


def parameter_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def parameter_delta(model: torch.nn.Module, snapshot: dict[str, torch.Tensor]) -> dict[str, float]:
    """How far each stratum's weights actually moved since the snapshot (the control for norms)."""
    moved: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        previous = snapshot.get(name)
        value = 0.0 if previous is None else float((parameter.detach() - previous).norm())
        key = stratum(name)
        moved[key] = hypot(moved[key], value) if key in moved else value
    return moved


def rule(rule_id: str, fired: bool, observation: dict, refuted_by: str, control: dict) -> dict:
    """One diagnostic claim with its trigger, its refutation, and the control that decides it."""
    return {"rule": rule_id, "fired": fired, "observation": observation, "refuted_by": refuted_by,
            "control": control}


def strata_report(window_norms: dict[str, float], deltas: dict[str, float], config,
                  dev_exact_match: dict[str, float | None]) -> dict:
    """Gradient stratification. Norm size alone never claims learning; the weight delta and the
    dev exact match in the same window are the controls."""
    positive = [value for value in window_norms.values() if value > 0 and isfinite(value)]
    median = sorted(positive)[len(positive) // 2] if positive else 0.0
    strata, rules = {}, []
    for key, value in sorted(window_norms.items()):
        delta = deltas.get(key, 0.0)
        entry = {"gradient_norm": value, "weight_delta": delta,
                 "ratio_to_median": (value / median) if median > 0 else None}
        strata[key] = entry
        if value == 0.0:
            rules.append(rule(f"{key}:no_gradient", True, {"gradient_norm": 0.0},
                              f"{key} shows a nonzero gradient norm in a later window",
                              {"weight_delta_since_snapshot": delta}))
        elif median > 0 and value < config.starve_floor * median:
            rules.append(rule(f"{key}:starved", True,
                              {"gradient_norm": value, "median": median,
                               "ratio": value / median},
                              f"{key} weight delta stays above {config.probe_delta_floor} while any "
                              "bucket's dev exact match rises in the same window",
                              {"weight_delta_since_snapshot": delta,
                               "dev_exact_match": dev_exact_match}))
        elif median > 0 and value > config.explode_factor * median:
            rules.append(rule(f"{key}:exploding", True,
                              {"gradient_norm": value, "median": median, "ratio": value / median},
                              "the same stratum's norm falls back under the cap after clipping and "
                              "dev exact match does not drop",
                              {"weight_delta_since_snapshot": delta,
                               "dev_exact_match": dev_exact_match}))
    return {"strata": strata, "median_norm": median, "rules": rules,
            "caveat": "gradient norm size is not evidence of learning; only dev exact match is"}


def run_overfit_probe(model: torch.nn.Module, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                      device: torch.device, config) -> dict:
    """Memorise one fixed train batch on a throwaway copy of the current weights.

    Success with flat dev scores points at the curriculum, not the optimiser. Failure points at
    capacity/optimisation. Both readings are refutable by the probe's own loss curve.
    """
    tokens, labels, targets = (tensor.to(device) for tensor in batch)
    probe = copy.deepcopy(model)
    probe.train()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=config.learning_rate)
    started = perf_counter()
    history = []
    for _ in range(config.probe_steps):
        optimizer.zero_grad(set_to_none=True)
        classes, bits = probe(tokens)
        classification, numeric = losses(classes, bits, labels, targets)
        total = classification + numeric
        history.append(float(total.detach()))
        total.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    initial, final = history[0], history[-1]
    quarter = history[: max(1, len(history) // 4)]
    return {
        "steps": config.probe_steps, "batch_rows": int(tokens.shape[0]), "loss_history": history,
        "initial_loss": initial, "final_loss": final,
        "loss_ratio": (final / initial) if initial > 0 else None,
        "target_loss": config.probe_target_loss, "memorized": final <= config.probe_target_loss,
        "improving": final <= min(quarter), "probe_seconds": round(perf_counter() - started, 3),
    }


def probe_rules(probe: dict, dev_exact_match: dict[str, float | None]) -> list[dict]:
    """What the probe can and cannot claim, with the paired dev score as the control."""
    dev_best = max((value for value in dev_exact_match.values() if value is not None), default=None)
    flat_dev = dev_best is not None and dev_best < 0.05
    rules = []
    if probe["memorized"] and flat_dev:
        rules.append(rule("probe:memorises_but_dev_flat", True,
                          {"final_loss": probe["final_loss"], "dev_best_exact_match": dev_best},
                          "dev exact match rises in a later window with the same mix, which removes "
                          "the curriculum explanation",
                          {"probe_loss_history": probe["loss_history"], "dev_exact_match": dev_exact_match}))
    if not probe["memorized"]:
        rules.append(rule("probe:cannot_memorise_batch", True,
                          {"initial_loss": probe["initial_loss"], "final_loss": probe["final_loss"],
                           "target_loss": probe["target_loss"]},
                          "the probe reaches the target with the same weights at a larger probe_steps "
                          "budget, which removes the capacity explanation",
                          {"probe_loss_history": probe["loss_history"]}))
    if not probe["improving"]:
        rules.append(rule("probe:loss_not_decreasing", True,
                          {"initial_loss": probe["initial_loss"], "final_loss": probe["final_loss"]},
                          "the probe loss falls monotonically in the tail on a rerun of this probe",
                          {"probe_loss_history": probe["loss_history"]}))
    return rules


def dev_predictions(model: torch.nn.Module, dataset, device: torch.device, batch_size: int) -> list[dict]:
    """Per-sample dev outcomes verified with the same integer checker."""
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            batch = dataset.tokens[start:start + batch_size].to(device)
            classes, bits = model(batch)
            class_pred = classes.argmax(dim=-1).cpu()
            bit_pred = bits.argmax(dim=-1).cpu()
            for offset in range(batch.shape[0]):
                index = start + offset
                sample = dataset.samples[index]
                tokens = dataset.tokens[index].tolist()
                guesses = bit_pred[offset].tolist()
                predicted = decode([guess if token == MASK else token
                                    for token, guess in zip(tokens, guesses)], dataset.widths)
                target = dataset.targets[index]
                masked = target.ne(IGNORE)
                hits = int(bit_pred[offset].eq(target)[masked].sum()) if bool(masked.any()) else 0
                rows.append({
                    "index": index,
                    "label": int(dataset.labels[index]),
                    "class_predicted": int(class_pred[offset]),
                    "predicted": list(predicted),
                    "expected": list(sample.answer),
                    "masked_bits": int(masked.sum()),
                    "bit_hits": hits,
                    "bit_accuracy": hits / int(masked.sum()) if bool(masked.any()) else None,
                    "candidate_verified": is_valid_candidate(tuple(predicted)),
                })
    return rows


def classify_prediction(row: dict, near_bits: float) -> str:
    """One failure category per numeric dev sample, in fixed priority order."""
    expected_a, expected_b, expected_c = row["expected"]
    predicted_a, predicted_b, predicted_c = row["predicted"]
    if row["label"] == 1 and row["class_predicted"] == 0:
        return "class_reject"
    if predicted_c == expected_c and predicted_a == expected_a and predicted_b == expected_b:
        return "correct"
    if row["bit_accuracy"] is not None and row["bit_accuracy"] >= near_bits:
        return "near_miss"
    if row["masked_bits"] and row["bit_hits"] == 0:
        return "zero_output"
    if not row["candidate_verified"]:
        return "invalid_candidate"
    return "wrong_product"


def taxonomy_report(rows: list[dict], config) -> dict:
    """Error taxonomy plus the collapse controls that refute 'the model learned structure'."""
    counts: dict[str, int] = {}
    factor_task = getattr(config, "task", "multiply") == "factor"
    for row in rows:
        category = ("correct" if factor_task and row["candidate_verified"]
                    else classify_prediction(row, config.near_bits))
        counts[category] = counts.get(category, 0) + 1
    numeric = len(rows)
    predicted_values = [tuple(sorted(row["predicted"][:2])) if factor_task else tuple(row["predicted"]) for row in rows]
    distinct = len(set(predicted_values))
    majority = max((predicted_values.count(value) for value in set(predicted_values)), default=0)
    classes = [row["class_predicted"] for row in rows]
    class_majority = max((classes.count(0), classes.count(1)), default=0)
    shares = {key: value / numeric for key, value in counts.items()} if numeric else {}
    near = shares.get("near_miss", 0.0)
    rules = []
    if numeric and class_majority / numeric >= config.collapse_share:
        rules.append(rule("taxonomy:class_collapse", True,
                          {"majority_class_share": class_majority / numeric,
                           "class_counts": {"0": classes.count(0), "1": classes.count(1)}},
                          "the predicted class distribution falls under the collapse share in a "
                          "later window", {"dev_exact_match": counts.get("correct", 0) / numeric}))
    if numeric and majority / numeric >= config.collapse_share:
        rules.append(rule("taxonomy:constant_output", True,
                          {"most_frequent_output_share": majority / numeric, "distinct_outputs": distinct},
                          "distinct outputs rise above 1 / (1 - collapse_share) in a later window",
                          {"distinct_outputs": distinct}))
    if near >= config.near_bits:
        rules.append(rule("taxonomy:near_miss_dominates", True, {"near_miss_share": near},
                          "the near-miss share falls once the numeric head moves, i.e. the residual "
                          "is not the binding constraint",
                          {"bit_accuracy_mean": sum(row["bit_accuracy"] or 0.0 for row in rows) / max(1, numeric)}))
    return {"numeric_examples": numeric, "counts": counts, "shares": shares,
            "distinct_outputs": distinct,
            "bit_accuracy_mean": sum(row["bit_accuracy"] or 0.0 for row in rows) / max(1, numeric),
            "rules": rules}


def learning_progress(current: dict[str, float | None], previous: dict[str, float | None],
                      window_updates: int) -> dict:
    """LP_i(t) = (A_i(t) - A_i(t-k)) / k over frozen slices, k in real optimizer updates."""
    out = {}
    for bucket, value in current.items():
        base = previous.get(bucket) if previous else None
        out[bucket] = {"exact_match": value, "previous_exact_match": base,
                       "window_updates": window_updates,
                       "learning_progress": ((value - base) / window_updates
                                             if value is not None and base is not None and window_updates
                                             else None)}
    return out


def forgetting_report(best: dict[str, float], best_step: dict[str, int], current: dict[str, float | None],
                      step: int, denominators_ok: dict[str, bool], config) -> dict:
    """Forgetting rate per 1000 updates. A slice change is never counted as forgetting."""
    buckets, rules = {}, []
    for bucket, best_value in best.items():
        value = current.get(bucket)
        elapsed = max(0, step - best_step.get(bucket, step))
        drop = (best_value - value) if value is not None else None
        entry = {"best_exact_match": best_value, "best_step": best_step.get(bucket),
                 "current_exact_match": value, "updates_since_best": elapsed,
                 "drop": drop,
                 "forgetting_per_1k_updates": (drop / elapsed * 1000
                                               if drop is not None and elapsed > 0 else None)}
        buckets[bucket] = entry
        if drop is not None and drop >= config.regression_delta:
            if not denominators_ok.get(bucket, True):
                rules.append(rule(f"{bucket}:forgetting_rejected", True,
                                  {"drop": drop, "reason": "dev denominator changed"},
                                  "the same denominator in the next window reproduces the drop",
                                  {"denominators_ok": denominators_ok}))
                continue
            rules.append(rule(f"{bucket}:forgetting", True,
                              {"drop": drop, "best": best_value, "current": value,
                               "updates_since_best": elapsed},
                              "the bucket recovers to within regression_delta of its best in the next "
                              "window, or the drop is matched by the fixed-mix control at the same step",
                              {"best_step": best_step.get(bucket), "step": step}))
    return {"buckets": buckets, "rules": rules}


def json_safe(record: dict) -> dict:
    """Make a record serializable with allow_nan=False: non-finite floats become None.

    Telemetry writers (events.jsonl, progress.jsonl) refuse NaN and infinity, so one
    exploded diagnostic value must not take a whole run down with it.
    """
    def clean(value):
        if isinstance(value, float) and not isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        return value
    return json.loads(json.dumps(clean(record), ensure_ascii=False, allow_nan=False, default=str))
