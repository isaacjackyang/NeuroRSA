import asyncio
from itertools import combinations
import json

import httpx
import pytest
import torch
from torch.nn import functional as F

from neurorsa.artifact import load_model, run_package
from neurorsa.data import build_datasets
from neurorsa.domain import parse_values
from neurorsa.encoding import IGNORE, MASK, PAD, decode, encode
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.runtime import Runtime, configure_device
from neurorsa.server import create_app
from neurorsa.training import TrainingConfig, losses, train


class FixedPrediction(torch.nn.Module):
    def __init__(self, candidate):
        super().__init__()
        self.candidate = torch.tensor([0, *encode(candidate)[1:]])

    def forward(self, tokens, *, trace=None):
        if trace is not None:
            latent = tokens.float().unsqueeze(-1)
            trace.extend((latent, latent + 1))
        return torch.tensor([[2.0, 0.0]]), F.one_hot(self.candidate.unsqueeze(0), num_classes=2).float()


@pytest.fixture(scope="module")
def cpu():
    return configure_device("cpu")


@pytest.mark.parametrize(("values", "expected"), [
    ((11, 13, None), ("11", "13", "143")),
    ((None, None, 143), ("11", "13", "143")),
    ((None, 11, 143), ("13", "11", "143")),
    ((13, None, 143), ("13", "11", "143")),
    ((11, 13, 143), ("11", "13", "143")),
])
def test_predictions_preserve_known_fields_and_verify(cpu, values, expected):
    result = Runtime(FixedPrediction((13, 11, 143)), cpu).solve(values)
    assert (result.status, result.verified) == ("RSA", True)
    assert (result.a, result.b, result.c) == expected


def test_failed_prediction_stays_unsolved_and_invalidity_requires_evidence(cpu):
    runtime = Runtime(FixedPrediction((7, 9, 64)), cpu)
    for positive in [(None, None, 143), (11, 13, None), (None, 13, 143), (13, None, 143)]:
        result = runtime.solve(positive)
        assert (result.status, result.verified) == ("not_solved", False)
    for negative in [(12, 13, None), (11, 11, None), (11, 13, 145), (None, None, 30), (None, None, 121)]:
        result = runtime.solve(negative)
        assert (result.status, result.verified) == ("not RSA", True)
    assert Runtime(FixedPrediction((5, 29, 145)), cpu).solve((None, None, 145)).status == "RSA"


def test_api_checks_schema_and_reports_latent_state(cpu):
    async def check():
        app = create_app(Runtime(FixedPrediction((13, 11, 143)), cpu), enable_inspect=True)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/v1/status")).json()["widths"] == [8, 8, 16]
            assert (await client.get("/v1/models")).json()["data"][0]["id"] == "NeuroRSA-Base"
            factor = {"a": None, "b": None, "c": "143", "task": "factor"}
            reverse = (await client.post("/v1/solve", json=factor)).json()
            assert (reverse["a"], reverse["b"]) == ("11", "13")
            assert reverse["task"] == "factor" and reverse["head_disagreement"]
            assert reverse["model_prediction"] == "not RSA" and reverse["answer_source"] == "neural_model"
            assert reverse["verification_level"] == "exact"
            for bad in [{"c": 143}, {"a": "1"}, {"c": "９"}, {"extra": 1}, {"task": "multiply"}]:
                response = await client.post("/v1/solve", json=factor | bad)
                assert response.status_code == 422 and response.json()["status"] == "invalid_request"
            unsupported = (await client.post("/v1/solve", json=factor | {"c": "65536"})).json()
            assert unsupported["status"] == "unsupported" and not unsupported["verified"]
            negative = (await client.post("/v1/solve", json=factor | {"c": "-1"})).json()
            assert negative["status"] == "not RSA" and negative["answer_source"] == "verifier"
            missing = await client.post("/v1/solve", json={"c": "143"})
            assert missing.status_code == 422 and missing.json()["status"] == "invalid_request"
            classification = (await client.post("/v1/classify", json={"c": "143"})).json()
            assert (classification["status"], classification["a"], classification["b"]) == ("RSA", None, None)
            inspection = (await client.post("/v1/inspect", json=factor | {"token_index": 0})).json()
            assert len(inspection["bit_logits"]) == 33
            assert inspection["states"][1]["delta_rms"] == 1.0
            assert inspection["states"][1]["activation"] == [5.0]
            assert (await client.post("/v1/inspect", json=factor | {"token_index": 33})).status_code == 422

    asyncio.run(check())


def test_data_splits_and_masked_labels(cpu):
    splits = build_datasets(42)
    splits_c = []
    for data in splits.values():
        reverse = torch.tensor([task == "reverse" for task in data.tasks])
        splits_c.append({decode(row)[2] for row in data.tokens[reverse].tolist()})
        labels = {}
        for row, label, target in zip(data.tokens.tolist(), data.labels.tolist(), data.targets.tolist()):
            assert labels.setdefault(tuple(row), label) == label
            if label == 0:
                assert all(bit == IGNORE for bit in target)
    for a, b in combinations(splits_c, 2):
        assert not a & b
    for a, b in combinations(splits.values(), 2):
        assert not set(a.primes) & set(b.primes)
    _, numeric = losses(torch.zeros(1, 2), torch.zeros(1, 33, 2), torch.zeros(1, dtype=torch.long),
                        torch.full((1, 33), IGNORE))
    assert numeric.item() == 0.0


def test_numeric_loss_balances_samples_then_tasks():
    classes = torch.zeros(3, 2)
    bits = torch.tensor([
        [[0., 0.], [0., 8.], [0., 8.]],
        [[0., 2.], [0., 2.], [0., 2.]],
        [[0., 1.], [0., 1.], [0., 1.]],
    ])
    targets = torch.tensor([[0, IGNORE, IGNORE], [0, 0, 0], [0, 0, IGNORE]])
    _, numeric = losses(classes, bits, torch.ones(3, dtype=torch.long), targets, torch.tensor([0, 0, 1]))
    ce = F.softplus(torch.tensor([0., 2., 1.]))
    torch.testing.assert_close(numeric, ((ce[0] + ce[1]) / 2 + ce[2]) / 2)


def test_fixed_encoder_and_pad_do_not_leak_hidden_capacity(cpu):
    for field, limit in enumerate((256, 256, 65536)):
        values = [0, 0, 0]
        for value in range(limit):
            values[field] = value
            assert decode(encode(tuple(values))) == tuple(values)
    assert encode((None, 11, 143))[1:9] == [MASK] * 8
    tokens = torch.tensor([encode((None, 11, 143))])
    tokens[0, 1] = PAD
    model = NeuroRSA(ModelConfig(hidden=8, heads=2, blocks=2, loops=3)).eval()
    with torch.inference_mode():
        classes, bits = model(tokens)
        model.tokens.weight[PAD] += 100
        new_classes, new_bits = model(tokens)
    torch.testing.assert_close(classes, new_classes)
    torch.testing.assert_close(bits[tokens != PAD], new_bits[tokens != PAD])


def test_loop_reuses_identical_blocks_and_previous_state(cpu):
    config = ModelConfig(hidden=8, heads=2, blocks=2, loops=3)
    model = NeuroRSA(config).eval()
    inputs = torch.tensor([encode((None, None, 143))])
    calls, trace = [], []
    hooks = [block.register_forward_hook(lambda module, args, output: calls.append((module, args[0], output)))
             for block in model.blocks]
    try:
        with torch.inference_mode():
            classes, bits = model(inputs, trace=trace)
            injected = model.reinject(trace[0])
    finally:
        for hook in hooks:
            hook.remove()
    assert classes.shape == (1, 2) and bits.shape == (1, 33, 2)
    assert [entry[0] for entry in calls] == list(model.blocks) * 3
    for step in range(config.loops):
        torch.testing.assert_close(calls[step * 2][1], trace[step] + injected)
        torch.testing.assert_close(calls[step * 2 + 1][2], trace[step + 1])
    single = NeuroRSA(ModelConfig(hidden=8, heads=2, blocks=2, loops=1))
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in single.parameters())


def test_resume_and_package_match_uninterrupted_training(cpu, tmp_path):
    config = ModelConfig(hidden=8, heads=2, blocks=1, loops=1)
    settings = TrainingConfig(seed=42, batch_size=128, learning_rate=0.0003)
    continued = tmp_path / "continued"
    uninterrupted = tmp_path / "uninterrupted"
    train(config, settings, cpu, output=continued, steps=1, resume=False)
    checkpoint_path = continued / "checkpoint.pt"
    original_model = continued / "NeuroRSA-Base.nrsa"
    original_weights = original_model.read_bytes()
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    correct = checkpoint_path.read_bytes()
    checkpoint["configuration"]["training"].pop("data_seed")
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="SHA-256"):
        train(config, settings, cpu, output=continued, steps=2, resume=True)
    checkpoint_path.write_bytes(correct)
    train(config, settings, cpu, output=continued, steps=2, resume=True)
    train(config, settings, cpu, output=uninterrupted, steps=2, resume=False)
    assert original_model.read_bytes() == original_weights and run_package(continued) != original_model
    resumed = load_model(run_package(continued), cpu)
    straight = load_model(uninterrupted / "NeuroRSA-Base.nrsa", cpu)
    value = torch.tensor([encode(parse_values(None, None, "143"))])
    for left, right in zip(resumed(value), straight(value)):
        assert torch.equal(left, right)
    metrics = json.loads((continued / "metrics.json").read_text(encoding="utf-8"))
    assert [item["step"] for item in metrics["loss"]] == [1, 2]
    assert metrics["benchmark"]["test"]["tasks"]["reverse"]["numeric_examples"] == 28


def test_legacy_checkpoint_preserves_original_dataset_policy(cpu, tmp_path):
    from dataclasses import asdict
    from neurorsa.model import NeuroRSA

    config = ModelConfig(hidden=8, heads=2, blocks=1, loops=1)
    settings = TrainingConfig(seed=42, batch_size=8, learning_rate=0.0003)
    torch.manual_seed(settings.seed)
    model = NeuroRSA(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    torch.save({
        "format_version": 1, "step": 0, "history": [], "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "sampler_rng": torch.Generator().manual_seed(43).get_state(),
        "configuration": {"architecture": {key: asdict(config)[key] for key in ("hidden", "heads", "blocks", "loops")},
                          "training": {"seed": 42, "batch_size": 8, "learning_rate": 0.0003}},
    }, tmp_path / "checkpoint.pt")
    train(config, settings, cpu, output=tmp_path, steps=1, resume=True)
    persisted = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert persisted["step"] == 1 and persisted["data_version"] == 1
