"""Tests for the adaptive curriculum loop (ANLS V0.1).

Covers the guide's acceptance items: split isolation, determinism, that decisions really change
the teaching mix, failure and boundary paths, budget fairness inputs, and that no weights land.
"""
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from neurorsa import adaptive
from neurorsa.adaptive import (AdaptiveConfig, BucketSpec, DataPlan, LoopState, MixSampler,
                               advance, all_relations, decide, diagnose, plan_data, run_adaptive,
                               split_of, target_mix, uniform_mix)

NAMES = ("low", "mid", "high")


def config(**overrides) -> AdaptiveConfig:
    settings = {"policy": "adaptive", "initial_mix": (0.8, 0.15, 0.05), "max_steps": 4,
                "evaluate_every": 2, "batch_size": 8, "min_eval_examples_per_bucket": 16,
                "model": {"kind": "standard", "hidden": 16, "heads": 2, "blocks": 1, "loops": 1,
                          "modulus_bits": 16}}
    settings.update(overrides)
    return AdaptiveConfig.from_mapping(settings)


def metrics(exact, denominators=None, names=NAMES, min_eval=16):
    """Synthetic dev statistics in the shape gate_metrics returns."""
    denominators = denominators or [32] * len(exact)
    rows = []
    for name, value, denominator in zip(names, exact, denominators):
        rows.append({"bucket": name, "examples": denominator, "numeric_examples": denominator,
                     "exact_matches": int(round(value * denominator)) if value is not None else 0,
                     "exact_match": value, "exact_match_ci95": None, "bit_accuracy": value,
                     "missing": denominator == 0,
                     "insufficient_denominator": denominator < min_eval})
    return rows


def state(mix=(0.8, 0.15, 0.05), focus=0, streaks=(0, 0, 0), best=(None, None, None), **flags) -> LoopState:
    return LoopState(step=flags.pop("step", 2), window=1, mix=mix, focus=focus, streaks=streaks,
                     best=best, non_empty=(True, True, True),
                     window_steps=flags.pop("window_steps", 2), **flags)


def window(gradient_norm=0.4):
    return {"classification_loss": 0.5, "numeric_loss": 0.7, "gradient_norm": gradient_norm}


# --- configuration --------------------------------------------------------------------------------


def test_config_accepts_the_starter_proposal():
    settings = {"schema_version": 1, "task": "multiply", "policy": "adaptive", "seed": 42,
                "data_seed": 42, "device": "cpu", "precision": "fp32",
                "model": {"kind": "standard", "hidden": 48, "heads": 4, "blocks": 2, "loops": 1,
                          "modulus_bits": 16},
                "learning_rate": 0.0003, "batch_size": 16, "max_steps": 60, "evaluate_every": 20,
                "min_eval_examples_per_bucket": 16, "promote_exact_match": 0.8,
                "promote_consecutive_windows": 2, "regression_delta": 0.1,
                "buckets": [{"name": "low", "c_bits_min": 3, "c_bits_max": 9},
                            {"name": "mid", "c_bits_min": 10, "c_bits_max": 12},
                            {"name": "high", "c_bits_min": 13, "c_bits_max": 16}],
                "initial_mix": [0.8, 0.15, 0.05]}
    settings = AdaptiveConfig.from_mapping(settings)
    assert settings.model_config.kind == "standard"
    assert settings.model_config.widths == (8, 8, 16)
    assert len(settings.buckets) == 3


def test_config_rejects_invalid_settings():
    with pytest.raises(ValueError, match="unknown config keys"):
        AdaptiveConfig.from_mapping({"policy": "adaptive", "initial_mix": [1, 0, 0], "nope": 1})
    with pytest.raises(ValueError, match="sum to 1"):
        AdaptiveConfig.from_mapping({"policy": "adaptive", "initial_mix": [0.5, 0.2, 0.1]})
    with pytest.raises(ValueError, match="one probability per bucket"):
        AdaptiveConfig.from_mapping({"policy": "adaptive", "initial_mix": [0.5, 0.5]})
    with pytest.raises(ValueError, match="needs an initial_mix"):
        AdaptiveConfig.from_mapping({"policy": "adaptive", "initial_mix": None})
    with pytest.raises(ValueError, match="overlap"):
        AdaptiveConfig.from_mapping({"buckets": [BucketSpec("a", 3, 10), BucketSpec("b", 9, 16)]})
    with pytest.raises(ValueError, match="policy"):
        AdaptiveConfig.from_mapping({"policy": "teleport"})
    with pytest.raises(ValueError, match="fixed-curriculum needs a pre-registered schedule"):
        AdaptiveConfig.from_mapping({"policy": "fixed-curriculum"})


def test_fixed_curriculum_requires_a_registered_schedule():
    settings = AdaptiveConfig.from_mapping({"policy": "fixed-curriculum",
                                            "schedule": [[0, [1.0, 0.0, 0.0]], [4, [0.0, 1.0, 0.0]]]})
    assert adaptive.schedule_mix(settings, 5) == (0.0, 1.0, 0.0)
    assert adaptive.schedule_mix(settings, 0) == (1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="start at step 0"):
        AdaptiveConfig.from_mapping({"policy": "fixed-curriculum", "schedule": [[2, [1.0, 0.0, 0.0]]]})


# --- split isolation ------------------------------------------------------------------------------


def test_split_is_canonical_and_isolated():
    settings = config()
    relations = all_relations(settings.buckets)
    keys = {relation.key for relation in relations}
    assert len(keys) == len(relations)  # canonical (min, max) dedupe
    low, high = relations[0], relations[-1]
    swapped = adaptive.Relation(high.b, high.a, high.c, high.bucket)
    assert swapped.key == high.key
    assert split_of(high, 42, settings.split_fractions) == split_of(swapped, 42, settings.split_fractions)
    plan = plan_data(settings)
    seen = {}
    for split in adaptive.SPLITS:
        rows = {relation.key for relation in plan.splits[split].relations}
        assert rows.isdisjoint(seen.keys()), f"{split} overlaps an earlier split"
        seen.update(dict.fromkeys(rows))
    assert len(seen) == len(relations)


def test_split_is_stable_for_the_same_data_seed():
    settings = config()
    first, second = plan_data(settings), plan_data(settings)
    assert first.fingerprint == second.fingerprint
    other = plan_data(config(data_seed=7))
    assert other.fingerprint["relations_sha256"] != first.fingerprint["relations_sha256"]


def test_split_deficit_names_the_bucket_and_refuses_to_start():
    with pytest.raises(ValueError, match="no train relations"):
        plan_data(AdaptiveConfig.from_mapping({
            "policy": "fixed-random", "initial_mix": (1.0,),
            "buckets": (BucketSpec("too_short", 1, 2),), "min_eval_examples_per_bucket": 1}))
    with pytest.raises(ValueError, match="dev .* < min_eval_examples_per_bucket"):
        plan_data(config(min_eval_examples_per_bucket=10000))


# --- sampling -------------------------------------------------------------------------------------


def test_sampler_only_draws_train_rows_and_counts_uniques():
    settings = config()
    plan = plan_data(settings)
    sampler = MixSampler(plan, settings)
    train_keys = {relation.key for relation in plan.splits["train"].relations}
    dev_keys = {relation.key for relation in plan.splits["dev"].relations}
    for _ in range(20):
        tokens, labels, targets, picks = sampler.draw((0.8, 0.15, 0.05), 16)
        assert tokens.shape[0] == 16 == labels.shape[0] == targets.shape[0]
    assert sampler.exposed_rows == 320
    assert sampler.unique_relations <= train_keys
    assert sampler.unique_relations.isdisjoint(dev_keys)
    assert sampler.exposed_rows >= len(sampler.unique_relations)


def test_sampler_ignores_empty_buckets_and_renormalises():
    settings = config()
    full = plan_data(settings)
    assert MixSampler(full, settings).normalize((1.0, 0.0, 0.0)) == (1.0, 0.0, 0.0)
    sparse = replace(full, non_empty=(False, True, True))
    sampler = MixSampler(sparse, settings)
    assert sampler.normalize((1.0, 0.0, 0.0)) == (0.0, 0.5, 0.5)  # falls back to the available buckets
    weights = sampler.normalize((0.5, 0.2, 0.3))
    assert weights[0] == 0.0 and abs(sum(weights) - 1) < 1e-9
    tokens, labels, targets, picks = sampler.draw((1.0, 0.0, 0.0), 8)
    assert set(picks) <= {1, 2}
    assert "low" not in [settings.buckets[index].name for index in picks]


def test_mix_mass_only_lands_on_non_empty_buckets():
    settings = config()
    mix = target_mix(1, "focus", settings, (True, True, False))
    assert abs(sum(mix) - 1) < 1e-9
    assert mix[2] == 0.0
    assert mix[1] > mix[0] > 0
    replay = target_mix(2, "replay", settings, (True, True, True))
    assert abs(sum(replay) - 1) < 1e-9
    assert all(0 <= value <= 1 for value in replay)


# --- policy branches ------------------------------------------------------------------------------


def branch(diagnostics, settings, **flags):
    return decide(diagnostics, state(**flags), settings)


def test_stop_and_abort_precede_everything():
    settings = config()
    diagnostics = diagnose(metrics([1.0, 1.0, 1.0]), None, window(), settings, state())
    assert branch(diagnostics, settings, budget_reached=True).action == "STOP"
    assert branch(diagnostics, settings, stop_requested=True).reason == "stop signal received"
    broken = diagnose(metrics([1.0, 1.0, 1.0]), None, window(gradient_norm=float("nan")), settings, state())
    assert branch(broken, settings).action == "ABORT"
    mismatched = diagnose(metrics([1.0, 1.0, 1.0]), None, window(), settings,
                          state(fingerprints_ok=False))
    assert branch(mismatched, settings).action == "ABORT"


def test_hold_when_the_dev_slice_is_missing_or_thin():
    settings = config()
    missing = diagnose(metrics([None, None, None], denominators=[0, 0, 0]), None, window(), settings, state())
    decision = branch(missing, settings)
    assert decision.action == "HOLD" and "missing" in decision.reason
    thin = diagnose(metrics([1.0, 1.0, 1.0], denominators=[4, 4, 4]), None, window(), settings, state())
    assert branch(thin, settings).action == "HOLD"
    assert decision.mix == state().mix  # a HOLD keeps the mix


def test_promote_after_consecutive_windows_with_a_harder_bucket():
    settings = config()
    current = metrics([1.0, 0.2, 0.1], denominators=[16] * 3)
    diagnostics = diagnose(current, current, window(), settings, state(streaks=(2, 0, 0), best=(1.0, None, None)))
    decision = branch(diagnostics, settings, streaks=(2, 0, 0), best=(1.0, None, None))
    assert decision.action == "PROMOTE"
    assert decision.focus == 1
    assert decision.mix[1] > decision.mix[0]
    assert abs(sum(decision.mix) - 1) < 1e-9


def test_promote_stops_at_the_hardest_bucket_and_holds():
    settings = config()
    current = metrics([1.0, 1.0, 1.0], denominators=[16] * 3)
    diagnostics = diagnose(current, current, window(), settings,
                           state(focus=2, streaks=(2, 2, 2), best=(1.0, 1.0, 1.0)))
    assert branch(diagnostics, settings, focus=2, streaks=(2, 2, 2),
                  best=(1.0, 1.0, 1.0)).action == "HOLD"


def test_replay_on_a_learned_easy_bucket_regression():
    settings = config()
    previous = metrics([14 / 16, 0.3, 0.1], denominators=[16] * 3)
    current = metrics([12 / 16, 0.35, 0.1], denominators=[16] * 3)
    flags = {"focus": 1, "streaks": (2, 0, 0), "best": (14 / 16, None, None)}
    diagnostics = diagnose(current, previous, window(), settings, state(**flags))
    decision = branch(diagnostics, settings, **flags)
    assert decision.action == "REPLAY"
    assert decision.evidence["trigger_bucket"] == "low"
    assert decision.mix[0] > 0.4  # demo replay shape keeps mass on the learned prerequisite
    assert abs(sum(decision.mix) - 1) < 1e-9


def test_remediate_when_the_prerequisite_is_also_weak():
    settings = config()
    current = metrics([0.25, 0.2, 0.05], denominators=[16] * 3)
    flags = {"focus": 1, "streaks": (0, 0, 0), "best": (0.25, 0.2, None)}
    diagnostics = diagnose(current, current, window(), settings, state(**flags))
    decision = branch(diagnostics, settings, **flags)
    assert decision.action == "REMEDIATE"
    assert decision.focus == 0
    assert decision.mix[0] > 0.5
    assert advance(state(**flags), decision, diagnostics, settings, 2).focus == 0


def test_decide_is_pure_and_deterministic():
    settings = config()
    current = metrics([1.0, 0.2, 0.1], denominators=[16] * 3)
    snapshot = state(streaks=(2, 0, 0), best=(1.0, None, None))
    diagnostics = diagnose(current, current, window(), settings, snapshot)
    first, second = decide(diagnostics, snapshot, settings), decide(diagnostics, snapshot, settings)
    assert first == second
    assert diagnostics["buckets"][0]["exact_match"] == 1.0  # decide does not mutate its input


def test_advance_moves_focus_and_streaks():
    settings = config()
    current = metrics([1.0, 0.2, 0.1], denominators=[16] * 3)
    snapshot = state(streaks=(1, 0, 0), best=(1.0, None, None))
    diagnostics = diagnose(current, current, window(), settings, snapshot)
    decision = decide(diagnostics, snapshot, settings)
    moved = advance(snapshot, decision, diagnostics, settings, 2)
    assert moved.streaks[0] == 2 and moved.step == snapshot.step + 2
    assert moved.mix == decision.mix
    assert moved.window == snapshot.window + 1


def test_learning_progress_uses_the_window_step_denominator():
    settings = config()
    previous = metrics([0.5, 0.2, 0.1], denominators=[16] * 3)
    current = metrics([0.75, 0.2, 0.1], denominators=[16] * 3)
    diagnostics = diagnose(current, previous, window(), settings, state(window_steps=2))
    assert diagnostics["buckets"][0]["learning_progress"] == pytest.approx(0.125)
    changed = metrics([0.75, 0.2, 0.1], denominators=[32, 16, 16])
    reset = diagnose(changed, previous, window(), settings, state(window_steps=2))
    assert reset["buckets"][0]["previous_exact_match"] is None  # new denominator resets the baseline


# --- end to end -----------------------------------------------------------------------------------


def read_events(output: Path) -> list[dict]:
    return [json.loads(line) for line in (output / "events.jsonl").read_text("utf-8").splitlines()]


def plan(device="cpu"):
    return torch.device(device)


def test_smoke_run_writes_reports_and_no_weights(tmp_path):
    output = tmp_path / "anls-smoke"
    report = run_adaptive(config(), plan(), output)
    assert report["status"] == "completed"
    assert report["steps"] == 4
    assert (output / "run_plan.json").is_file() and (output / "run_report.json").is_file()
    events = read_events(output)
    windows = [event for event in events if event["event"] == "window"]
    assert len(windows) == 2
    for window_event in windows:
        assert len(window_event["dev"]) == 3
        assert window_event["sampled_by_bucket"], "a window must record actual sampling"
        assert window_event["next_mix"] and abs(sum(window_event["next_mix"]) - 1) < 1e-6
    assert report["exposed_rows"] >= report["unique_train_relations"] > 0
    assert report["resources"]["peak_vram_mib"] is None
    assert report["held_out"] and len(report["held_out"]) == 3
    written = [path.name for path in output.rglob("*")
               if path.suffix in {".pt", ".nrsa", ".ckpt", ".bin", ".safetensors"}]
    assert written == []


def test_same_config_reproduces_plan_sampling_and_decisions(tmp_path):
    first, second = tmp_path / "anls-a", tmp_path / "anls-b"
    run_adaptive(config(), plan(), first)
    run_adaptive(config(), plan(), second)
    assert json.loads((first / "run_plan.json").read_bytes())["data_fingerprint"] == \
        json.loads((second / "run_plan.json").read_bytes())["data_fingerprint"]
    left = [(event["window"], event["action"], event["requested_mix"], event["sampled_by_bucket"],
             event["next_mix"]) for event in read_events(first) if event["event"] == "window"]
    right = [(event["window"], event["action"], event["requested_mix"], event["sampled_by_bucket"],
              event["next_mix"]) for event in read_events(second) if event["event"] == "window"]
    assert left == right
    for a, b in zip(read_events(first), read_events(second)):
        if a["event"] != "window":
            continue
        for left_row, right_row in zip(a["dev"], b["dev"]):
            assert left_row["exact_matches"] == right_row["exact_matches"]
            assert (left_row["exact_match"] or 0) == pytest.approx(right_row["exact_match"] or 0, abs=1e-6)


def test_refuses_an_existing_run_directory(tmp_path):
    output = tmp_path / "anls-clash"
    output.mkdir()
    (output / "events.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        run_adaptive(config(), plan(), output)
    empty = tmp_path / "anls-empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        run_adaptive(config(), plan(), empty)


def test_stop_signal_ends_the_run_and_keeps_the_report(tmp_path):
    output = tmp_path / "anls-stop"
    control = tmp_path / "stop.control"
    control.write_text("stop", encoding="utf-8")
    report = run_adaptive(config(max_steps=100, evaluate_every=2), plan(), output, control)
    assert report["status"] == "stopped"
    assert report["final_action"] == "STOP"
    assert report["steps"] < 100
    assert report["failure"] is None
    assert (output / "run_report.json").is_file()
    assert not list(output.rglob("*.pt"))


def test_controlled_gate_forces_promote_then_replay_and_moves_the_mix(tmp_path, monkeypatch):
    """Scripted dev scores drive PROMOTE then REPLAY; the next window's sampling must change."""
    sequence = [
        metrics([16 / 16, 0.2, 0.1]),   # window 1: focus learned once
        metrics([16 / 16, 0.2, 0.1]),   # window 2: consecutive -> PROMOTE
        metrics([14 / 16, 0.3, 0.1]),   # window 3: best recorded, no regression yet
        metrics([12 / 16, 0.3, 0.1]),   # window 4: 14/16 -> 12/16 -> REPLAY
    ]
    calls = {"index": 0}

    def scripted(model, dataset, settings, plan_obj, device):
        index = min(calls["index"], len(sequence) - 1)
        calls["index"] += 1
        return [dict(row) for row in sequence[index]]

    monkeypatch.setattr(adaptive, "gate_metrics", scripted)
    output = tmp_path / "anls-controlled"
    report = run_adaptive(config(max_steps=8, evaluate_every=2, batch_size=64), plan(), output)
    events = [event for event in read_events(output) if event["event"] == "window"]
    actions = [event["action"] for event in events]
    assert actions == ["HOLD", "PROMOTE", "REPLAY", "STOP"], actions
    requested = [dict(zip(("low", "mid", "high"), event["requested_mix"])) for event in events]
    assert requested[0]["low"] > requested[2]["low"], "PROMOTE must move mass off the learned bucket"
    assert requested[3]["low"] > requested[2]["low"], "REPLAY must raise the prerequisite share"
    low = [event["sampled_by_bucket"].get("low", 0) for event in events]
    assert low[0] > low[2], "the sampler must follow the reduced low-bucket share"
    assert low[3] > low[2], "the sampler must follow the restored prerequisite share"
    assert events[1]["focus"] == "mid"
    assert report["final_action"] == "STOP"
    assert all(len(event["next_mix"]) == 3 and abs(sum(event["next_mix"]) - 1) < 1e-6 for event in events)


def test_fixed_policies_keep_the_mix_registered(tmp_path):
    random_run = tmp_path / "anls-random"
    report = run_adaptive(config(policy="fixed-random", initial_mix=None), plan(), random_run)
    mixes = {tuple(event["requested_mix"]) for event in read_events(random_run)
             if event["event"] == "window"}
    assert mixes == {tuple(round(value, 6) for value in uniform_mix(plan_data(config())))}
    assert report["final_action"] == "STOP"

    curriculum = tmp_path / "anls-curriculum"
    schedule = [(0, (1.0, 0.0, 0.0)), (2, (0.0, 0.0, 1.0))]
    report = run_adaptive(config(policy="fixed-curriculum", schedule=schedule), plan(), curriculum)
    events = [event for event in read_events(curriculum) if event["event"] == "window"]
    assert events[0]["sampled_by_bucket"].get("high", 0) == 0
    assert events[1]["sampled_by_bucket"].get("low", 0) == 0
    assert all(event["action"] in {"SCHEDULE", "STOP"} for event in events)


def test_json_safe_strips_non_finite_values_for_telemetry():
    from neurorsa.diagnostics import json_safe
    record = json_safe({"loss": float("inf"), "progress": float("nan"), "steps": 3,
                        "nested": {"ratio": float("-inf"), "exact": 0.5, "list": [1.0, float("nan")]}})
    assert record["loss"] is None and record["progress"] is None
    assert record["nested"]["ratio"] is None and record["nested"]["exact"] == 0.5
    assert record["nested"]["list"] == [1.0, None]
    json.dumps(record, ensure_ascii=False, allow_nan=False)
