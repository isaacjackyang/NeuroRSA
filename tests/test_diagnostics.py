"""Tests for ANLS V0.2 diagnostics.

The rule that matters here is the guide's: every diagnostic must ship with the observation that
can refute it. These tests assert that each rule carries an observation, a refutation and a control,
and that the pure math (learning progress, forgetting rate) behaves on the boundary cases.
"""
import json
from pathlib import Path

import pytest
import torch

from neurorsa import adaptive
from neurorsa.adaptive import (AdaptiveConfig, MixSampler, plan_data, run_adaptive, uniform_mix)
from neurorsa.diagnostics import (classify_prediction, dev_predictions, forgetting_report,
                                  layer_gradient_norms, learning_progress, parameter_delta,
                                  parameter_snapshot, probe_rules, run_overfit_probe, strata_report,
                                  stratum, taxonomy_report)
from neurorsa.model import ModelConfig, NeuroRSA


def config(**overrides) -> AdaptiveConfig:
    settings = {"policy": "fixed-random", "max_steps": 4, "evaluate_every": 2, "batch_size": 8,
                "min_eval_examples_per_bucket": 16, "probe_every_windows": 2, "probe_steps": 6,
                "probe_batch": 8, "probe_target_loss": 5.0,
                "model": {"kind": "standard", "hidden": 16, "heads": 2, "blocks": 1, "loops": 1,
                          "modulus_bits": 16}}
    settings.update(overrides)
    return AdaptiveConfig.from_mapping(settings)


def model() -> NeuroRSA:
    torch.manual_seed(0)
    return NeuroRSA(ModelConfig(hidden=16, heads=2, blocks=1, loops=1, kind="standard", modulus_bits=16))


def train_batch(settings: AdaptiveConfig, rows: int = 8):
    plan = plan_data(settings)
    sampler = MixSampler(plan, settings)
    return sampler.draw(uniform_mix(plan), rows)[:3], plan


def row(**overrides) -> dict:
    base = {"index": 0, "label": 1, "class_predicted": 1, "predicted": [3, 5, 15], "expected": [3, 5, 15],
            "masked_bits": 4, "bit_hits": 4, "bit_accuracy": 1.0, "candidate_verified": True}
    base.update(overrides)
    return base


# --- gradient stratification ----------------------------------------------------------------------


def test_stratum_groups_blocks_by_index():
    assert stratum("blocks.1.ffn_in.weight") == "blocks.1"
    assert stratum("blocks.0.attention_out.bias") == "blocks.0"
    assert stratum("bit_head.weight") == "bit_head"
    assert stratum("tokens.weight") == "tokens"


def test_layer_gradient_norms_are_positive_after_backward():
    settings = config()
    (tokens, labels, targets), _ = train_batch(settings)
    net = model()
    classes, bits = net(tokens)
    from neurorsa.training import losses
    classification, numeric = losses(classes, bits, labels, targets)
    (classification + numeric).backward()
    norms = layer_gradient_norms(net)
    assert norms, "no strata found"
    assert all(value > 0 for value in norms.values()), norms
    assert "bit_head" in norms and "tokens" in norms


def test_strata_report_flags_and_refutations():
    settings = config()
    report = strata_report({"tokens": 1.0, "blocks.0": 0.001, "blocks.1": 40.0, "bit_head": 0.0},
                           {"tokens": 0.5, "blocks.0": 0.0, "blocks.1": 0.5, "bit_head": 0.0},
                           settings, {"low": 0.0, "mid": 0.0, "high": 0.0})
    fired = {item["rule"] for item in report["rules"]}
    assert "blocks.0:starved" in fired and "blocks.1:exploding" in fired and "bit_head:no_gradient" in fired
    for item in report["rules"]:
        assert item["observation"] and item["refuted_by"] and item["control"]
        assert "weight_delta_since_snapshot" in item["control"]
    assert "not evidence of learning" in report["caveat"]


def test_parameter_delta_zero_then_positive():
    net = model()
    snapshot = parameter_snapshot(net)
    assert parameter_delta(net, snapshot)
    assert all(value == 0.0 for value in parameter_delta(net, snapshot).values())
    with torch.no_grad():
        net.bit_head.weight.add_(1.0)
    moved = parameter_delta(net, snapshot)
    assert moved["bit_head"] > 0.0 and moved["tokens"] == 0.0


# --- single-batch overfit probe -------------------------------------------------------------------


def test_overfit_probe_memorises_a_fixed_batch():
    settings = config(probe_steps=40, probe_target_loss=0.5)
    (tokens, labels, targets), _ = train_batch(settings, rows=16)
    probe = run_overfit_probe(model(), (tokens, labels, targets), torch.device("cpu"), settings)
    assert probe["steps"] == 40 and probe["batch_rows"] == 16
    assert probe["loss_history"] and len(probe["loss_history"]) == 40
    assert probe["final_loss"] < probe["initial_loss"]
    assert probe["improving"]
    assert probe["memorized"] == (probe["final_loss"] <= 0.5)


def test_probe_rules_pair_with_the_dev_score():
    settings = config()
    memorising = {"memorized": True, "improving": True, "initial_loss": 2.0, "final_loss": 0.01,
                  "target_loss": 0.05, "loss_history": [2.0, 1.0, 0.01]}
    rules = probe_rules(memorising, {"low": 0.0, "mid": 0.0, "high": 0.0})
    assert [item["rule"] for item in rules] == ["probe:memorises_but_dev_flat"]
    assert rules[0]["control"]["dev_exact_match"]["low"] == 0.0
    assert "probe_loss_history" in rules[0]["control"]
    failing = probe_rules({"memorized": False, "improving": True, "initial_loss": 2.0,
                           "final_loss": 1.9, "target_loss": 0.05, "loss_history": [2.0, 1.9]},
                          {"low": 0.5, "mid": 0.0, "high": 0.0})
    assert [item["rule"] for item in failing] == ["probe:cannot_memorise_batch"]
    stalled = probe_rules({"memorized": False, "improving": False, "initial_loss": 2.0,
                           "final_loss": 2.1, "target_loss": 0.05, "loss_history": [2.0, 2.1]},
                          {"low": 0.5, "mid": 0.0, "high": 0.0})
    assert {item["rule"] for item in stalled} == {"probe:cannot_memorise_batch", "probe:loss_not_decreasing"}


# --- error taxonomy -------------------------------------------------------------------------------


def test_classification_of_dev_predictions():
    assert classify_prediction(row(), 0.9) == "correct"
    assert classify_prediction(row(class_predicted=0), 0.9) == "class_reject"
    assert classify_prediction(row(predicted=[3, 5, 14], bit_accuracy=0.95, bit_hits=3,
                                  candidate_verified=False), 0.9) == "near_miss"
    assert classify_prediction(row(predicted=[3, 5, 0], bit_accuracy=0.0, bit_hits=0), 0.9) == "zero_output"
    assert classify_prediction(row(predicted=[3, 5, 9], bit_accuracy=0.5, bit_hits=2,
                                  candidate_verified=False), 0.9) == "invalid_candidate"
    assert classify_prediction(row(predicted=[2, 3, 6], bit_accuracy=0.5, bit_hits=2,
                                  candidate_verified=True), 0.9) == "wrong_product"


def test_taxonomy_counts_and_collapse_controls():
    settings = config()
    rows = [row(predicted=[3, 5, 0], bit_accuracy=0.0, bit_hits=0) for _ in range(6)]
    report = taxonomy_report(rows, settings)
    assert report["numeric_examples"] == 6
    assert sum(report["counts"].values()) == 6
    assert report["counts"]["zero_output"] == 6
    assert report["distinct_outputs"] == 1
    fired = {item["rule"] for item in report["rules"]}
    assert {"taxonomy:class_collapse", "taxonomy:constant_output"} <= fired
    for item in report["rules"]:
        assert item["observation"] and item["refuted_by"] and item["control"]
    diverse = [row(predicted=[3, 5, 100 + index], bit_accuracy=0.0, bit_hits=0,
                   class_predicted=index % 2, index=index) for index in range(10)]
    diverse_report = taxonomy_report(diverse, settings)
    assert {item["rule"] for item in diverse_report["rules"]} == set()
    assert diverse_report["distinct_outputs"] == 10


def test_dev_predictions_on_real_data():
    settings = config()
    plan = plan_data(settings)
    rows = dev_predictions(model(), plan.dev_dataset, torch.device("cpu"), 16)
    assert len(rows) == len(plan.dev_dataset)
    for sample in rows[:5]:
        assert set(sample) >= {"predicted", "expected", "bit_accuracy", "candidate_verified"}
        assert sample["label"] == 1 and sample["expected"][2] == sample["expected"][0] * sample["expected"][1]


# --- learning progress and forgetting -------------------------------------------------------------


def test_learning_progress_uses_real_update_counts():
    report = learning_progress({"low": 0.5, "mid": None}, {"low": 0.25, "mid": None}, 100)
    assert report["low"]["learning_progress"] == pytest.approx(0.0025)
    assert report["low"]["window_updates"] == 100
    assert report["mid"]["learning_progress"] is None
    assert learning_progress({"low": 0.5}, {}, 0)["low"]["learning_progress"] is None


def test_forgetting_rate_and_its_rejections():
    settings = config(regression_delta=0.1)
    best = {"low": 1.0}
    best_step = {"low": 1000}
    report = forgetting_report(best, best_step, {"low": 0.6}, 3000, {"low": True}, settings)
    entry = report["buckets"]["low"]
    assert entry["drop"] == pytest.approx(0.4)
    assert entry["updates_since_best"] == 2000
    assert entry["forgetting_per_1k_updates"] == pytest.approx(0.2)
    assert [item["rule"] for item in report["rules"]] == ["low:forgetting"]
    assert "fixed-mix control" in report["rules"][0]["refuted_by"]
    slice_change = forgetting_report(best, best_step, {"low": 0.6}, 3000, {"low": False}, settings)
    assert [item["rule"] for item in slice_change["rules"]] == ["low:forgetting_rejected"]
    no_time = forgetting_report(best, best_step, {"low": 0.6}, 1000, {"low": True}, settings)
    assert no_time["buckets"]["low"]["forgetting_per_1k_updates"] is None
    small = forgetting_report(best, best_step, {"low": 0.95}, 3000, {"low": True}, settings)
    assert small["rules"] == []


# --- integration ----------------------------------------------------------------------------------


def windows(output: Path) -> list[dict]:
    return [json.loads(line) for line in (output / "events.jsonl").read_text("utf-8").splitlines()
            if json.loads(line)["event"] == "window"]


def test_run_records_v02_blocks_with_refutations(tmp_path):
    output = tmp_path / "anls-v02"
    report = run_adaptive(config(), torch.device("cpu"), output)
    events = windows(output)
    assert len(events) == 2
    for event in events:
        block = event["v02"]
        assert set(block) >= {"strata", "taxonomy", "learning_progress", "forgetting", "rules", "rules_fired"}
        assert block["strata"]["strata"], "no gradient strata recorded"
        assert block["taxonomy"]["numeric_examples"] > 0
        for item in block["rules"]:
            assert item["observation"] and item["refuted_by"] and item["control"]
    assert events[0]["v02"].get("probe") is None
    assert events[1]["v02"]["probe"]["steps"] == 6
    assert report["diagnostics"]["version"] == "V0.2"
    assert report["diagnostics"]["probe"]["memorized"] is True
    assert report["diagnostics"]["taxonomy"]["counts"]


def test_diagnostics_can_be_switched_off(tmp_path):
    output = tmp_path / "anls-no-diagnostics"
    report = run_adaptive(config(diagnostics=False), torch.device("cpu"), output)
    assert all(event["v02"] is None for event in windows(output))
    assert report["diagnostics"] is None


def test_v02_records_are_reproducible(tmp_path):
    first, second = tmp_path / "anls-v02-a", tmp_path / "anls-v02-b"
    run_adaptive(config(), torch.device("cpu"), first)
    run_adaptive(config(), torch.device("cpu"), second)
    left, right = windows(first), windows(second)
    assert [event["v02"]["rules_fired"] for event in left] == [event["v02"]["rules_fired"] for event in right]
    for a, b in zip(left, right):
        assert a["v02"]["taxonomy"]["counts"] == b["v02"]["taxonomy"]["counts"]
        assert a["v02"]["strata"]["median_norm"] == pytest.approx(b["v02"]["strata"]["median_norm"], abs=1e-6)
        if a["v02"].get("probe") and b["v02"].get("probe"):
            assert a["v02"]["probe"]["final_loss"] == pytest.approx(b["v02"]["probe"]["final_loss"], abs=1e-6)


def test_config_validates_the_diagnostics_settings():
    with pytest.raises(ValueError, match="probe_steps must be an integer"):
        AdaptiveConfig.from_mapping({"policy": "fixed-random", "probe_steps": 0})
    with pytest.raises(ValueError, match="collapse_share and near_bits"):
        AdaptiveConfig.from_mapping({"policy": "fixed-random", "collapse_share": 1.5})
    with pytest.raises(ValueError, match="probe_every_windows"):
        AdaptiveConfig.from_mapping({"policy": "fixed-random", "probe_every_windows": 0})
    settings = AdaptiveConfig.from_mapping({"policy": "fixed-random", "diagnostics": False})
    assert settings.diagnostics is False
