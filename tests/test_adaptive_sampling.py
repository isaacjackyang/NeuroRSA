import json

import pytest
import torch

from neurorsa.adaptive_sampling import AdaptiveSampler
from neurorsa.model import ModelConfig
from neurorsa.runtime import configure_device
from neurorsa.studio import Studio
from neurorsa.training import TrainingConfig, train


def test_task_sampler_prioritizes_regression_and_keeps_tasks_with_thin_validation():
    sampler = AdaptiveSampler({"forward": 0, "reverse": 1, "validate": 2}, torch.arange(3).repeat(10))
    reports = {"forward": {"numeric_examples": 12, "exact_match": 0.9},
               "reverse": {"numeric_examples": 12, "exact_match": 0.5},
               "validate": {"examples": 3, "classification_accuracy": 0.0}}
    first = sampler.update(reports)
    assert first["action"] == "adjust"
    assert first["next_mix"]["reverse"] > first["next_mix"]["forward"]
    assert first["next_mix"]["validate"] == pytest.approx(1 / 3)

    reports["forward"]["exact_match"] = 0.5
    second = sampler.update(reports)
    assert second["next_mix"]["forward"] > second["next_mix"]["reverse"]
    assert sum(second["next_mix"].values()) == pytest.approx(1)
    rows = sampler.sample(10_000, torch.Generator().manual_seed(42))
    realized = torch.bincount(rows % 3) / len(rows)
    assert realized.tolist() == pytest.approx(list(second["next_mix"].values()), abs=0.02)


def test_mainline_adaptive_sampling_resumes_across_an_unscheduled_final_validation(tmp_path):
    device = configure_device("cpu")
    config = ModelConfig(hidden=4, heads=1, blocks=1, loops=1, kind="standard")
    settings = TrainingConfig(42, 16, 0.001, validation_every=2, precision="q4", sampling="adaptive")
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train(config, settings, device, output=full, steps=4, resume=False)
    train(config, settings, device, output=resumed, steps=3, resume=False)
    train(config, settings, device, output=resumed, steps=4, resume=True)
    first, second = [torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
                     for folder in (full, resumed)]
    assert first["adaptive_sampling"] == second["adaptive_sampling"]
    assert all(torch.equal(weight, second["model"][name]) for name, weight in first["model"].items())
    history = json.loads((resumed / "validation.json").read_bytes())["history"]
    assert [row["step"] for row in history if "adaptive_sampling" in row] == [2, 4]
    assert history[0]["adaptive_sampling"]["next_mix"] != history[0]["adaptive_sampling"]["previous_mix"]
    detail = Studio(tmp_path, device).detail("resumed")
    assert detail["adaptive_sampling"]["step"] == 4
    assert detail["adaptive_sampling"]["next_mix"] == second["adaptive_sampling"]["mix"]
