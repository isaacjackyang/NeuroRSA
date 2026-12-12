import asyncio
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import httpx
import pytest
import torch
from fastapi import FastAPI

from neurorsa.adaptive import AdaptiveConfig, gate_metrics, plan_data
from neurorsa.adaptive_factor import FACTOR_EVALUATION_ROOT, load_factor_evaluation
from neurorsa.adaptive_v1 import Experiment, initial_model, open_checkpoint, run_comparison, run_experiment, select_branch
from neurorsa.artifact import export_model, load_package
from neurorsa.dataset_store import json_hash, write_json
from neurorsa.encoding import decode, encode
from neurorsa.learned_growth import FactorizedGrowth
from neurorsa.model import NeuroRSA, collect_router_losses, routing_loss
from neurorsa.model_growth import (ResearchModel, calibrated_prune, ffn_layers, grow_lossless, grow_model, growth_check, prune_model,
                                   separate_added_heads, separate_widened_embeddings, separate_widened_ffn)
from neurorsa.studio import AdaptiveModelShape, AdaptiveStudyRequest, Studio, adaptive_decision_history, mount_studio, shape_info
from neurorsa.training import CHECKPOINT_VERSION


@pytest.fixture
def learning():
    return AdaptiveConfig(initial_mix=(0.8, 0.15, 0.05), batch_size=8, diagnostics=False, precision="q4",
                          model={"kind": "looped", "hidden": 8, "heads": 2, "blocks": 1, "loops": 1})


@pytest.mark.parametrize(("limit", "stop_reason"), [(5, "step_budget"), (None, "requested")])
def test_unlimited_rounds_use_training_parameters_and_can_finalize(tmp_path, learning, monkeypatch, limit, stop_reason):
    from neurorsa import adaptive_v1

    learning = replace(learning, learning_rate=0.0007, batch_size=2, evaluate_every=1, precision="q3")
    experiment = Experiment(learning, policy="adaptive", rounds=None, max_steps=limit,
                            steps_per_round=3, accumulation_steps=2)
    control = tmp_path / "adaptive-v1.control"
    run_branch = adaptive_v1.run_branch
    updates = []
    publish_progress = adaptive_v1.publish_progress

    def record_progress(path, value):
        if path.name == "export.json" and value["stage"] == "evaluate":
            updates.append(value)
        publish_progress(path, value)

    def finish_after_first_branch(plan, job):
        result = run_branch(plan, job)
        if limit is None:
            control.write_text("finish", encoding="utf-8")
        return result

    monkeypatch.setattr(adaptive_v1, "run_branch", finish_after_first_branch)
    monkeypatch.setattr(adaptive_v1, "publish_progress", record_progress)
    report = run_experiment(experiment, ("cpu",), tmp_path, control=control)
    history = json.loads((tmp_path / "registry.json").read_bytes())["rounds"]
    first = history[0]["branches"][0]
    assert report["stop_reason"] == stop_reason and report["total_optimizer_steps"] == (limit or 3)
    assert report["total_training_rows"] == report["total_optimizer_steps"] * 4
    assert report["package"] and not control.exists()
    assert first["periodic_validations"] == 2 and first["latest_periodic_validation"]["step"] == 2
    assert first["knobs"]["learning_rate"] == 0.0007
    assert first["batch_size"] == 2 and first["accumulation_steps"] == 2
    assert updates[0]["completed"] == 0 and updates[-1]["completed"] == updates[0]["total"] > 0


@pytest.mark.skipif(not os.environ.get("NEURORSA_TEST_HYBRID_GPU"), reason="select a CUDA card explicitly")
def test_adaptive_retries_oom_branch_and_completes_final_evaluation(tmp_path, learning, monkeypatch):
    from neurorsa import adaptive_v1

    gpu = os.environ["NEURORSA_TEST_HYBRID_GPU"]
    attempt = adaptive_v1.run_branch_attempt
    evaluate = adaptive_v1.gate_metrics
    retries = []

    def branch_attempt(plan, job, recovery):
        retries.append((job.branch.name, job.device, recovery))
        return attempt(plan, job, recovery)

    def oom_evaluation(model, data, plan, config, device, **options):
        if device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("test CUDA evaluation allocation")
        return evaluate(model, data, plan, config, device, **options)

    monkeypatch.setattr(adaptive_v1, "run_branch_attempt", branch_attempt)
    monkeypatch.setattr(adaptive_v1, "gate_metrics", oom_evaluation)
    experiment = Experiment(learning, policy="evolving", rounds=1, steps_per_round=1, population=2, allow_growth=False)
    report = run_experiment(experiment, (gpu,), tmp_path)
    registry = json.loads((tmp_path / "registry.json").read_bytes())
    assert report["status"] == "completed" and report["evaluation_device"] == "cpu"
    assert registry["seed_device"] == "cpu"
    for branch in registry["rounds"][0]["branches"]:
        assert branch["status"] != "failed" and branch["steps"] == 1
        assert branch["requested_device"] == gpu and branch["device"] == "cpu" and branch["memory_recovery"] == "cpu"
        assert [(device, mode) for name, device, mode in retries if name == branch["branch"]] == [
            (gpu, None), (gpu, "activation"), ("cpu", "cpu")]


def test_research_initializes_from_exported_weights(tmp_path, learning):
    model = NeuroRSA(learning.model_config)
    package = tmp_path / "origin.nrsa"
    export_model(package, model, {}, {})
    experiment = Experiment(learning=learning, initial_weights=str(package))
    loaded, source = initial_model(experiment)
    assert source["kind"] == "model" and source["file"] == package.name
    assert loaded.weight_bits == 4
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected)
    tokens = plan_data(learning).dev_dataset.tokens[:2]
    assert all(torch.isfinite(values).all() for values in loaded(tokens))


def test_studio_manual_shape_uses_source_checkpoint_and_trains_requested_model(tmp_path, learning, monkeypatch):
    app = FastAPI()
    studio = Studio(tmp_path / "runs", torch.device("cpu"), model_root=tmp_path / "models")
    monkeypatch.setattr(studio, "_spawn", lambda *args, **kwargs: None)
    mount_studio(app, studio)
    lane = studio.runs / "adaptive-v1" / "anls-20261209-091954-10b82a"
    source = lane / "research" / "checkpoints" / "seed.pt"
    source.parent.mkdir(parents=True)
    original = grow_model(ResearchModel(learning.model_config, weight_bits=4), "loops")
    torch.save({"architecture": original.config.as_dict(), "gated_loops": [1], "weight_bits": 4,
                "state": {"step": 7}, "model": original.state_dict()}, source)
    before = source.read_bytes()
    write_json(lane / "research" / "registry.json", {"incumbent": source.name})
    write_json(lane / "adaptive.json", {"settings": {"name": "來源", "mode": "evolving"}})

    async def start():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            session = (await client.get("/studio/api/session")).json()
            assert "adaptive_manual_shape" in session["capabilities"]
            source_fields = {"research_checkpoint_id": lane.name}
            endpoint = "/studio/api/adaptive"
            invalid = await client.post(endpoint, json={**source_fields, "manual_model_shape": {"heads": 3}})
            assert invalid.status_code == 422 and "整除" in invalid.json()["detail"]
            incompatible = await client.post(endpoint, json={**source_fields, "preserve_source_weights": True,
                                                             "manual_model_shape": {"hidden": 10}})
            assert incompatible.status_code == 422
            shape = {"hidden": 10, "heads": 3, "attention_hidden": 9, "blocks": 2, "ffn_hidden": 23,
                     "loops": 1, "experts": 2}
            response = await client.post(endpoint, json={**source_fields, "rounds": 1, "steps_per_round": 1,
                                                         "mode": "fixed-random", "manual_model_shape": shape})
            assert response.status_code == 201, response.text
            record = response.json()
            assert record["settings"]["manual_model_shape"] == shape
            return studio.runs / "adaptive-v1" / record["id"]

    directory = asyncio.run(start())
    experiment = Experiment.from_json(directory / "config.json")
    model, initialization = initial_model(experiment)
    shape = model.config
    assert (shape.hidden, shape.heads, shape.attention_size, shape.blocks, shape.intermediate_size, shape.loops,
            shape.experts, shape.loop_gate_indices) == (10, 3, 9, 2, 23, 1, 2, ())
    assert initialization["step"] == 7
    assert initialization["source_architecture"] == original.config.as_dict()
    assert initialization["target_architecture"] == shape.as_dict()
    torch.testing.assert_close(model.tokens.weight[:, :8], original.tokens.weight)
    old, new = original.blocks[0], model.blocks[0]
    torch.testing.assert_close(new.qkv.weight.reshape(3, 3, 3, 10)[:, :2, :, :8],
                               old.qkv.weight.reshape(3, 2, 4, 8)[:, :, :3, :])
    torch.testing.assert_close(ffn_layers(new)[0][0].weight[:, :8], old.ffn_in.weight[:23])
    assert torch.count_nonzero(model.blocks[1].attention_out.weight) == 0
    report = run_experiment(experiment, ("cpu",), directory / "research")
    assert report["status"] == "completed" and report["total_optimizer_steps"] == 1
    assert report["architecture"] == shape.as_dict()
    assert source.read_bytes() == before


def test_manual_shape_prunes_exported_sparse_model_and_configures_new_model(tmp_path, learning):
    config = replace(learning.model_config, experts=2)
    model = ResearchModel(config)
    package = tmp_path / "sparse.nrsa"
    export_model(package, model, {}, {})
    edits = AdaptiveModelShape(hidden=6, attention_hidden=4, heads=1, ffn_hidden=15, experts=1)
    request = AdaptiveStudyRequest(manual_model_shape=edits)
    fresh, origin = initial_model(request.experiment())
    assert fresh.config.hidden == 6 and fresh.config.attention_size == 4 and origin is None
    restored, _ = initial_model(request.experiment(package, config.as_dict()))
    assert restored.config.hidden == 6 and restored.config.experts == 1
    sparse_input = ffn_layers(model.blocks[0])[0][0]
    torch.testing.assert_close(restored.blocks[0].ffn_in.weight, sparse_input.weight[:15, :6])
    mlp = replace(learning.model_config, kind="mlp", heads=2)
    modified = AdaptiveModelShape(hidden=7).apply(mlp.as_dict())
    assert (modified["hidden"], modified["heads"]) == (7, 1)


@pytest.mark.parametrize("axis,weight_bits", [(axis, bits) for axis in ("width", "depth", "loops", "ffn", "heads")
                                             for bits in (None, 4)])
def test_growth_copies_outputs_and_starts_trainable(learning, axis, weight_bits):
    torch.set_num_threads(2)
    torch.manual_seed(1)
    parent = ResearchModel(learning.model_config, weight_bits=weight_bits)
    tokens = plan_data(learning).dev_dataset.tokens[:8]
    grown = grow_model(parent, axis)
    assert growth_check(parent, grown, tokens, 8)["passed"]
    grown.train()
    classes, bits = grown(tokens)
    (classes.square().mean() + bits.square().mean()).backward()
    if axis == "width":
        assert grown.config.hidden == 16
        assert grown.blocks[0].qkv.weight.grad.abs().sum().item() > 0
        separate_widened_embeddings(grown)
        torch.optim.AdamW(grown.parameters(), lr=1e-3).step()
        first, second = grown.tokens.weight.chunk(2, dim=1)
        assert not torch.equal(first, second)
    elif axis == "depth":
        assert grown.config.blocks == 2
        assert grown.blocks[-1].attention_out.weight.grad.abs().sum().item() > 0
    elif axis == "loops":
        assert grown.config.loops == 2
        assert grown.extra_loops["1"].grad.abs().item() > 0
    else:
        assert grown.config.hidden == parent.config.hidden
        if axis == "ffn":
            separate_widened_ffn(grown)
            assert grown.config.intermediate_size == 2 * parent.config.intermediate_size
            projected = grown.blocks[0].ffn_in.weight
        else:
            separate_added_heads(grown)
            assert grown.config.heads == 2 * parent.config.heads
            projected = grown.blocks[0].qkv.weight.unflatten(0, (3, -1))[0]
        torch.optim.AdamW(grown.parameters(), lr=1e-3).step()
        assert not torch.equal(*projected.chunk(2, dim=0))


def test_custom_transformer_package_round_trip(tmp_path, learning):
    parent = ResearchModel(learning.model_config, weight_bits=4)
    model = grow_model(grow_model(parent, "ffn"), "heads")
    model = prune_model(model, "ffn")
    path = tmp_path / "resized.nrsa"
    export_model(path, model, {}, {})
    loaded, metadata = load_package(path, torch.device("cpu"), allow_legacy=False)
    assert loaded.config == model.config
    assert metadata["architecture_version"] == 3
    tokens = plan_data(learning).dev_dataset.tokens[:8]
    for expected, actual in zip(model(tokens), loaded(tokens), strict=True):
        torch.testing.assert_close(actual, expected)
    diagram = shape_info(loaded.config.as_dict())
    rows = {row["name"]: row["value"] for row in diagram["rows"]}
    assert rows["FFN Size"] == "32" and rows["Attention Width"] == "16" and rows["Head Dimension"] == "4"
    assert diagram["total_params"] == sum(parameter.numel() for parameter in loaded.parameters())


def test_sparse_expert_transfer_and_export(tmp_path, learning):
    torch.manual_seed(1234)
    parent = ResearchModel(learning.model_config, weight_bits=4)
    dataset = plan_data(learning).dev_dataset
    tokens, labels, targets = dataset.batch(torch.arange(8))
    sparse = grow_model(parent, "experts")
    assert sparse.config.experts == 2 and growth_check(parent, sparse, tokens, 8)["passed"]
    sparse.train()
    sparse.distribute_blocks((torch.device("cpu"),), (sparse.config.blocks,))
    with collect_router_losses() as costs:
        classes, bits = sparse(tokens)
    assert len(costs) == sparse.config.loops * sparse.config.blocks
    (classes.square().mean() + bits.square().mean() + 0.01 * routing_loss(costs, tokens.device)).backward()
    router_grad = sparse.blocks[0].sparse_ffn.router.weight.grad
    assert torch.isfinite(router_grad).all() and router_grad.abs().sum() > 0
    torch.optim.AdamW(sparse.parameters(), lr=1e-3).step()
    # Also grow from trained, nonidentical sparse experts to exercise duplicated router rows.
    expanded = grow_model(sparse, "experts")
    assert expanded.config.experts == 3 and growth_check(sparse, expanded, tokens, 8)["passed"]
    selected, profile = calibrated_prune(expanded, "experts", (tokens, labels, targets), 4)
    assert selected.config.experts == 2
    assert len(profile["candidates"]) == expanded.config.blocks * expanded.config.experts
    compact, _ = calibrated_prune(selected, "experts", (tokens, labels, targets), 4)
    assert compact.config.experts == 1 and "experts" not in compact.config.as_dict()
    assert sum(p.numel() for p in compact.parameters()) < sum(p.numel() for p in selected.parameters())
    with torch.no_grad():
        for head in (expanded.classifier, expanded.bit_head):
            head.weight[:, :4].zero_()
            head.weight[:, 4:].fill_(1)
    narrower, width_profile = calibrated_prune(expanded, "width", (tokens, labels, targets), 4)
    assert width_profile["selected"]["kept_channels"] == 4
    torch.testing.assert_close(narrower.tokens.weight, expanded.tokens.weight[:, 4:])
    torch.testing.assert_close(narrower.reinject.weight, expanded.reinject.weight[4:, 4:])
    torch.testing.assert_close(narrower.blocks[0].sparse_ffn.router.weight,
                               expanded.blocks[0].sparse_ffn.router.weight[:, 4:])
    package = tmp_path / "experts.nrsa"
    export_model(package, selected, {}, {})
    model, metadata = load_package(package, torch.device("cpu"), allow_legacy=False)
    assert metadata["architecture_version"] == 4 and model.config == selected.config
    assert shape_info(model.config.as_dict())["total_params"] == sum(p.numel() for p in model.parameters())
    for expected, actual in zip(selected(tokens), model(tokens), strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("weight_bits,experts", [(None, 1), (4, 1), (4, 2)])
def test_nonmultiple_rms_expansion_preserves_outputs_and_can_train(weight_bits, experts, learning):
    torch.manual_seed(9)
    source = replace(learning.model_config, loops=2, experts=experts)
    parent = ResearchModel(source, weight_bits=weight_bits)
    inputs = plan_data(learning).dev_dataset.tokens[:8]
    child = grow_lossless(parent, replace(source, hidden=13, heads=3, attention_hidden=15, ffn_hidden=45, blocks=3))
    assert child.config.embedding_gain
    assert growth_check(parent, child, inputs, 4)["passed"]
    child.train()
    cls, bits = child(inputs)
    (cls.square().mean() + bits.square().mean()).backward()
    assert child.embedding_gain.grad[source.hidden:].abs().sum() > 0
    torch.optim.AdamW(child.parameters(), lr=0.001).step()
    second = grow_lossless(child, replace(child.config, hidden=17))
    assert growth_check(child, second, inputs, 4)["passed"]


def test_adaptive_lossless_candidate_uses_a_verified_nonmultiple_shape(tmp_path, learning):
    study = Experiment(learning, rounds=1, steps_per_round=1, population=3, growth_patience=0,
                       advanced_shape_search=True, lossless_expansion=True, calibration_samples=8)
    assert run_experiment(study, ("cpu",), tmp_path)["status"] == "completed"
    branches = json.loads((tmp_path / "registry.json").read_bytes())["rounds"][0]["branches"]
    branch = next(row for row in branches if row["branch"] == "grow-lossless")
    assert branch["status"] != "failed", branch.get("reason")
    assert branch["transfer_gate"]["passed"] and branch["transfer_gate"]["required"]
    assert branch["architecture"]["hidden"] == 12


def test_adaptive_search_calibrates_and_distills_experts(tmp_path, learning):
    learning = replace(learning, model={**learning.model_config.as_dict(), "experts": 2})
    study = Experiment(learning, rounds=1, steps_per_round=1, population=6, growth_patience=0, allow_pruning=True,
                       advanced_shape_search=True, calibration_samples=8, max_experts=3)
    assert run_experiment(study, ("cpu",), tmp_path)["status"] == "completed"
    branches = json.loads((tmp_path / "registry.json").read_bytes())["rounds"][0]["branches"]
    branches = {row["branch"]: row for row in branches}
    grown, pruned = branches["grow-experts"], branches["prune-experts"]
    assert grown["status"] != "failed", grown.get("reason")
    assert grown["architecture"]["experts"] == 3 and grown["loss"]["routing_balance_loss"] > 0
    layer = grown["layer_profile"][0]
    assert layer["weight_l2"] and layer["activation_rms"] and layer["gradient_l2"]
    assert len(layer["expert_tokens"]) == 3 and sum(layer["expert_tokens"]) == 8 * 33
    assert pruned["status"] != "failed", pruned.get("reason")
    assert pruned["prune_profile"]["selected"]["kept_per_block"] == 1
    assert pruned["distillation"]["teacher"] == "seed.pt"


def candidate(name, *values):
    rows = [{"bucket": str(index), "numeric_examples": 100, "exact_match": value,
             "missing": value is None, "insufficient_denominator": False} for index, value in enumerate(values)]
    return {"branch": name, "status": "evaluated", "dev": rows, "parameters": 100}


def test_matched_continuation_gate_and_rollback():
    past = candidate("past", 0.4, 0.4)["dev"]
    control = candidate("control", 0.5, 0.43)
    same = candidate("same", 0.5, 0.43)
    regressed = candidate("regressed", 0.40, 0.80)
    better = candidate("better", 0.55, 0.5)
    missing = candidate("missing", None, 0.7)
    assert select_branch([control, same, regressed, better, missing], past, 0.02) is better
    assert control["status"] == "outscored"
    assert same["gate_failures"] == ["no improvement over the matched continuation"]
    assert "regressed" in regressed["gate_failures"][0]
    assert "denominator" in missing["gate_failures"][0]

    control = candidate("control", 0.37, 0.4)
    proposal = candidate("regressed", 0.2, 0.9)
    assert select_branch([control, proposal], past, 0.02) is None
    assert control["status"] == proposal["status"] == "rejected"
    assert select_branch([{"status": "failed"}, candidate("proposal", 0.6, 0.6)], past, 0.02) is None


def test_pruning_can_win_with_equal_accuracy_and_fewer_parameters():
    control = candidate("control", 0.5, 0.5)
    pruned = {**candidate("prune-depth", 0.5, 0.5), "prune": "depth", "parameters": 75}
    assert select_branch([control, pruned], control["dev"], 0.02) is pruned

    control = candidate("control", 0.5, 0.5)
    pruned = {**candidate("prune-width", 0.47, 0.53), "prune": "width", "parameters": 75}
    assert select_branch([control, pruned], control["dev"], 0.02) is control


def test_pruning_research_runs_smaller_q4_branches_without_growth(tmp_path, learning):
    learning = replace(learning, model={**asdict(learning.model_config), "blocks": 2})
    study = Experiment(learning, rounds=1, steps_per_round=1, population=4,
                       growth_patience=0, allow_growth=False, allow_pruning=True)
    report = run_experiment(study, ("cpu",), tmp_path)
    assert report["status"] == "completed"
    rows = json.loads((tmp_path / "registry.json").read_bytes())["rounds"][0]["branches"]
    assert all(row["growth"] is None for row in rows)
    assert {row["prune"] for row in rows if "prune" in row} == {"width", "depth"}
    for row in rows:
        if "prune" in row:
            assert row["status"] != "failed", row
            assert row["parameters"] < rows[0]["parameters"] and row["steps"] == 1
            assert not row["optimizer_inherited"]


def test_studio_runs_only_specified_shape_strategies_and_reports_parent_shape(tmp_path, monkeypatch):
    app = FastAPI()
    studio = Studio(tmp_path / "runs", torch.device("cpu"), model_root=tmp_path / "models")
    monkeypatch.setattr(studio, "_spawn", lambda *args, **kwargs: None)
    mount_studio(app, studio)

    async def start():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            session = (await client.get("/studio/api/session")).json()
            strategies = session["adaptive_shape_strategies"]
            assert len({item["group"] for item in strategies if item["id"].startswith("grow-")}) == 6
            assert len({item["group"] for item in strategies if item["id"].startswith("prune-")}) == 6
            endpoint = "/studio/api/adaptive"
            unavailable = await client.post(endpoint, json={"shape_strategies": ["grow-learned-ffn"]})
            assert unavailable.status_code == 422 and "校準式成長" in unavailable.json()["detail"]
            invalid = await client.post(endpoint, json={"shape_strategies": ["grow-depth", "grow-depth"]})
            assert invalid.status_code == 422
            response = await client.post(endpoint, json={"shape_strategies": ["grow-depth", "prune-depth", "grow-random",
                                                                               "prune-loops"],
                                                         "rounds": 1, "steps_per_round": 1, "population": 5,
                                                         "growth_patience": 99, "allow_pruning": True,
                                                         "advanced_shape_search": True, "calibration_samples": 4})
            assert response.status_code == 201, response.text
            return response.json()["id"]

    run_id = asyncio.run(start())
    directory = studio.runs / "adaptive-v1" / run_id
    experiment = Experiment.from_json(directory / "config.json")
    assert experiment.shape_strategies == ("grow-depth", "prune-depth", "grow-random", "prune-loops")
    lane = directory / "research"
    report = run_experiment(experiment, ("cpu",), lane)
    assert report["status"] == "completed"
    detail = studio.adaptive_detail(run_id, 1)
    attempt = detail["round"]
    assert attempt["parent_architecture"] == experiment.learning.model_config.as_dict()
    branches = {branch["branch"]: branch for branch in attempt["branches"]}
    assert set(branches) == {"control", "grow-depth", "prune-depth", "grow-random", "prune-loops"}
    assert branches["grow-depth"]["architecture"]["blocks"] == 3
    assert branches["prune-depth"]["architecture"]["blocks"] == 1
    assert branches["prune-depth"]["prune_profile"]["selected"]["removed_block"] in {0, 1}
    assert branches["grow-random"]["architecture"]["blocks"] == 3
    assert not branches["grow-random"]["transfer_gate"]["required"]
    assert branches["prune-loops"]["architecture"]["loops"] == 1
    assert all(branch["steps"] == 1 for branch in branches.values())

    registry_path = lane / "registry.json"
    registry = json.loads(registry_path.read_bytes())
    del registry["rounds"][0]["parent_architecture"]
    write_json(registry_path, registry)
    assert studio.adaptive_detail(run_id, 1)["round"]["parent_architecture"] == attempt["parent_architecture"]


def test_export_paused_study_for_testing_and_maintain_artifacts(tmp_path, learning):
    app = FastAPI()
    runs, models = tmp_path / "runs", tmp_path / "models"
    studio = Studio(runs, torch.device("cpu"), model_root=models)
    mount_studio(app, studio)
    study = runs / "adaptive-v1" / "paused-study"
    lane = study / "research"
    checkpoint = lane / "checkpoints" / "seed.pt"
    checkpoint.parent.mkdir(parents=True)
    model = grow_model(ResearchModel(learning.model_config, weight_bits=4), "loops")
    torch.save({"architecture": model.config.as_dict(), "weight_bits": 4, "gated_loops": [1],
                "model": model.state_dict(), "state": {"step": 23}, "dev": []}, checkpoint)
    write_json(study / "adaptive.json", {"settings": {"name": "待匯出", "mode": "evolving", "precision": "q4"},
                                       "exit_code": 0})
    write_json(lane / "registry.json", {"incumbent": checkpoint.name, "status": "paused"})
    standalone = runs / "ordinary-run" / "checkpoint.pt"
    standalone.parent.mkdir()
    standalone.write_bytes(b"standalone checkpoint")

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            base = "/studio/api"
            endpoint = f"{base}/adaptive/{study.name}"
            assert (await client.get(endpoint)).json()["can_export"]
            first = await client.post(f"{endpoint}/export", json={})
            assert first.status_code == 201, first.text
            exported = first.json()
            assert exported["precision"] == "q4" and exported["step"] == 23
            assert exported["architecture"] == model.config.as_dict()
            assert (await client.post(f"{endpoint}/export", json={})).json()["id"] == exported["id"]
            inventory = (await client.get(f"{base}/maintenance")).json()
            assert {entry["kind"] for entry in inventory["checkpoints"]} == {"training-checkpoint", "research-checkpoint"}
            delete_url = f"{base}/maintenance/delete"
            selection = {"kind": "model", "id": exported["id"]}
            renamed = await client.post(f"{base}/maintenance/rename", json={**selection, "name": "新名稱"})
            assert renamed.status_code == 200 and renamed.json()["name"] == "新名稱"
            catalog = (await client.get(f"{base}/session")).json()["models"]
            assert any(row["id"] == exported["id"] and row["name"] == "新名稱" for row in catalog)
            solve_url = f"{base}/models/{exported['id']}/solve"
            inputs = {"a": "3", "b": "5", "c": None}
            assert (await client.post(solve_url, json=inputs)).status_code == 200
            bad = await client.post(delete_url, json={"kind": "research-checkpoint", "id": study.name,
                                                      "checkpoint": "../../other.pt"})
            assert bad.status_code == 404
            research_entry = next(entry for entry in inventory["checkpoints"] if entry["kind"] == "research-checkpoint")
            research_entry = {key: research_entry[key] for key in ("kind", "id", "checkpoint")}
            assert (await client.post(delete_url, json=research_entry)).status_code == 200
            assert not checkpoint.exists()
            assert (await client.post(f"{endpoint}/resume", json={})).status_code == 409
            assert (await client.post(delete_url, json={"kind": "study", "id": study.name})).status_code == 200
            assert not study.exists()
            assert (await client.post(solve_url, json=inputs)).status_code == 200
            assert (await client.post(delete_url, json={"kind": "training-checkpoint", "id": standalone.parent.name})).status_code == 200
            assert not standalone.exists()
            removed = await client.post(delete_url, json=selection)
            assert removed.status_code == 200
            assert (models / ".studio-trash" / removed.json()["trash"]).is_file()
            assert (await client.post(solve_url, json=inputs)).status_code == 404

    asyncio.run(check())


def test_model_deletion_previews_and_moves_only_linked_artifacts(tmp_path, learning, monkeypatch):
    app = FastAPI()
    runs, models = tmp_path / "runs", tmp_path / "models"
    studio = Studio(runs, torch.device("cpu"), model_root=models)
    mount_studio(app, studio)
    model = NeuroRSA(learning.model_config)
    source = runs / "origin"
    unrelated = runs / "unrelated"
    for path in (source, unrelated):
        path.mkdir()
        export_model(path / "NeuroRSA-Base.nrsa", model, {}, {})
        (path / "checkpoint.pt").write_bytes(b"checkpoint")
        write_json(path / "studio.json", {"name": "同名模型", "training": model.config.as_dict()})
    snapshot = source / "NeuroRSA-Base-step-20-12345678.nrsa"
    export_model(snapshot, model, {"step": 20}, {})
    original_id = next(entry["id"] for entry in studio.session()["models"] if entry["file"] == snapshot.name)
    derived_run = runs / "derived"
    derived_run.mkdir()
    derived_checkpoint = derived_run / "checkpoint.pt"
    derived_checkpoint.write_bytes(b"checkpoint")
    write_json(derived_run / "studio.json", {"name": "衍生訓練", "training": model.config.as_dict(),
                                             "initial_checkpoint": str(source / "checkpoint.pt")})

    def create_study(name, **source_settings):
        study = runs / "adaptive-v1" / name
        checkpoints = study / "research" / "checkpoints"
        checkpoints.mkdir(parents=True)
        write_json(study / "adaptive.json", {"settings": {"name": name, "mode": "evolving", **source_settings}})
        return study, checkpoints

    study, checkpoints = create_study("linked", model_id=original_id)
    checkpoint = checkpoints / "seed.pt"
    checkpoint.write_bytes(b"checkpoint")
    child, _ = create_study("child", research_checkpoint_id=study.name)
    other_study, _ = create_study("other", checkpoint_run_id=unrelated.name)
    exported = models / "research" / child.name / "seed.nrsa"
    exported.parent.mkdir(parents=True)
    export_model(exported, model, {"scope": "adaptive_research", "run_id": child.name}, {})
    export_id = next(entry["id"] for entry in studio.session()["models"] if entry["file"] == exported.name)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            api = "/studio/api/maintenance/models"
            selected = {"ids": [original_id]}
            preview = (await client.post(f"{api}/preview", json=selected)).json()
            assert {row["id"] for row in preview["items"] if row["kind"] == "study"} == {study.name, child.name}
            assert {row["id"] for row in preview["items"] if row["kind"] == "training-checkpoint"} == {source.name, derived_run.name}
            assert {row["file"] for row in preview["items"] if row["kind"] == "model"} == {snapshot.name, "NeuroRSA-Base.nrsa", exported.name}
            assert next(row for row in preview["items"] if row["id"] == study.name)["checkpoint_count"] == 1
            assert snapshot.is_file() and study.exists()

            exported_preview = (await client.post(f"{api}/preview", json={"ids": [export_id]})).json()
            assert {row["id"] for row in exported_preview["items"]} == {child.name, export_id}

            stale = await client.post(f"{api}/delete", json={**selected, "preview_id": "0" * 64})
            assert stale.status_code == 409 and snapshot.is_file() and study.exists()

            rename = Path.rename

            def fail_study_move(path, target):
                if path == study:
                    raise OSError("simulated move failure")
                return rename(path, target)

            with monkeypatch.context() as patch:
                patch.setattr(Path, "rename", fail_study_move)
                failed = await client.post(f"{api}/delete", json={**selected, "preview_id": preview["preview_id"]})
            assert failed.status_code == 409 and "回收區" in failed.json()["detail"]
            assert snapshot.is_file() and checkpoint.is_file() and exported.is_file() and derived_checkpoint.is_file()

            preview = (await client.post(f"{api}/preview", json=selected)).json()
            removed = await client.post(f"{api}/delete", json={**selected, "preview_id": preview["preview_id"]})
            assert removed.status_code == 200, removed.text
            assert (runs / ".studio-trash" / removed.json()["trash"][original_id]).is_file()
            assert not snapshot.exists() and not study.exists() and not child.exists() and not exported.exists()
            assert not derived_checkpoint.exists() and (derived_run / "studio.json").is_file()
            assert other_study.exists() and (unrelated / "checkpoint.pt").is_file()
            assert (unrelated / "NeuroRSA-Base.nrsa").is_file()

    asyncio.run(check())


def test_maintenance_deletes_experiment_records_with_their_family(tmp_path, learning, monkeypatch):
    """維護頁面的「實驗紀錄」：整包 run 目錄連同模型、衍生 Checkpoint 與衍生研究進回收區。"""
    app = FastAPI()
    runs, models = tmp_path / "runs", tmp_path / "models"
    studio = Studio(runs, torch.device("cpu"), model_root=models)
    mount_studio(app, studio)
    model = NeuroRSA(learning.model_config)

    def create_run(name, **metadata):
        path = runs / name
        path.mkdir()
        export_model(path / "NeuroRSA-Base.nrsa", model, {}, {})
        (path / "checkpoint.pt").write_bytes(b"checkpoint")
        write_json(path / "studio.json", {"name": name, "training": model.config.as_dict(), **metadata})
        return path

    origin = create_run("origin")
    derived = create_run("derived", initial_checkpoint=str(origin / "checkpoint.pt"))
    unrelated = create_run("unrelated")
    trial = runs / "autoresearch" / "trials" / "probe-1" / "course"
    trial.mkdir(parents=True)
    write_json(trial / "metrics.json", {"run": {"status": "committed", "weights_persisted": True}})

    def create_study(name, **settings):
        study = runs / "adaptive-v1" / name
        (study / "research" / "checkpoints").mkdir(parents=True)
        write_json(study / "adaptive.json", {"settings": {"name": name, "mode": "evolving", **settings}})
        return study

    study = create_study("from-run", checkpoint_run_id=origin.name)
    untouched = create_study("untouched", checkpoint_run_id=unrelated.name)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            base = "/studio/api"
            api = f"{base}/maintenance/family"
            listed = (await client.get(f"{base}/maintenance")).json()["runs"]
            assert {row["id"] for row in listed} == {origin.name, derived.name, unrelated.name}
            assert all(row["kind"] == "run" and row["has_checkpoint"] and row["model_count"] == 1 for row in listed)
            assert "probe-1" not in {row["id"] for row in listed}

            preview = (await client.post(f"{api}/preview", json={"run_ids": [origin.name]})).json()
            assert {row["id"] for row in preview["items"] if row["kind"] == "run"} == {origin.name}
            assert {row["id"] for row in preview["items"] if row["kind"] == "study"} == {study.name}
            assert {row["file"] for row in preview["items"] if row["kind"] == "model"} == {"NeuroRSA-Base.nrsa"}
            assert next(row for row in preview["items"] if row["kind"] == "run")["model_count"] == 1
            assert origin.is_dir() and study.exists()

            assert (await client.post(f"{api}/preview", json={})).status_code == 422
            assert (await client.post(f"{api}/preview", json={"run_ids": ["missing-run"]})).status_code == 404
            # 探測輪現在是認得出的種子（不再是「找不到」404），但缺 studio.json 的畸形 trial
            # 不得刪 → 422。
            assert (await client.post(f"{api}/preview", json={"run_ids": ["probe-1"]})).status_code == 422
            assert (await client.post(f"{api}/delete", json={"run_ids": [origin.name]})).status_code == 422
            stale = await client.post(f"{api}/delete", json={"run_ids": [origin.name], "preview_id": "0" * 64})
            assert stale.status_code == 409 and origin.is_dir() and study.exists()

            removed = await client.post(f"{api}/delete",
                                        json={"run_ids": [origin.name], "preview_id": preview["preview_id"]})
            assert removed.status_code == 200, removed.text
            assert (runs / ".studio-trash" / removed.json()["trash"][origin.name]).is_dir()
            assert not origin.exists() and not study.exists()
            assert not (derived / "checkpoint.pt").exists() and (derived / "studio.json").is_file()
            assert unrelated.is_dir() and (unrelated / "checkpoint.pt").is_file() and untouched.exists()
            assert (trial / "metrics.json").is_file()
            session_runs = (await client.get(f"{base}/session")).json()["runs"]
            assert origin.name not in {row["id"] for row in session_runs}

            single = await client.post(f"{base}/maintenance/delete", json={"kind": "run", "id": derived.name})
            assert single.status_code == 200, single.text
            assert not derived.exists() and (runs / ".studio-trash" / single.json()["trash"]).is_dir()

            rename = Path.rename

            def fail_run_move(path, target):
                if path == unrelated:
                    raise OSError("simulated move failure")
                return rename(path, target)

            preview = (await client.post(f"{api}/preview", json={"run_ids": [unrelated.name]})).json()
            assert {row["id"] for row in preview["items"] if row["kind"] == "study"} == {untouched.name}
            with monkeypatch.context() as patch:
                patch.setattr(Path, "rename", fail_run_move)
                failed = await client.post(f"{api}/delete",
                                           json={"run_ids": [unrelated.name], "preview_id": preview["preview_id"]})
            assert failed.status_code == 409 and "回收區" in failed.json()["detail"]
            assert unrelated.is_dir() and (unrelated / "NeuroRSA-Base.nrsa").is_file()

    asyncio.run(check())


def test_calibration_and_distillation_in_live_q4_research(tmp_path, learning):
    learning = replace(learning, model={**learning.model_config.as_dict(), "blocks": 2})
    study = Experiment(learning, rounds=1, steps_per_round=2, population=6, allow_growth=False,
                       allow_pruning=True, advanced_shape_search=True, calibration_samples=8)
    report = run_experiment(study, ("cpu",), tmp_path)
    assert report["status"] == "completed" and report["estimated_training_macs"] > 0
    rows = json.loads((tmp_path / "registry.json").read_bytes())["rounds"][0]["branches"]
    control, *proposals = rows
    pruned = {row["prune"]: row for row in proposals if row.get("prune")}
    assert {"depth", "ffn", "heads"} <= pruned.keys()
    assert len(pruned["depth"]["prune_profile"]["candidates"]) == 2
    for row in pruned.values():
        assert row["status"] != "failed", row
        assert row["parameters"] < control["parameters"] and row["forward_macs"] < control["forward_macs"]
        assert row["prune_profile"]["examples"] == 8
        assert row["distillation"]["teacher"] == "seed.pt" and row["loss"]["distillation_loss"] >= -1e-7
        assert row["exposed_rows"] == 2 * learning.batch_size


def test_learned_ffn_branch_fits_the_growth_map_on_training_rows(tmp_path, learning):
    study = Experiment(learning, rounds=1, steps_per_round=1, population=3, growth_patience=0,
                       advanced_shape_search=True, calibration_samples=9, operator_steps=2)
    assert run_experiment(study, ("cpu",), tmp_path)["status"] == "completed"
    rows = json.loads((tmp_path / "registry.json").read_bytes())["rounds"][0]["branches"]
    row = next(row for row in rows if row["growth"] == "learned-ffn")
    assert row["status"] != "failed", row.get("reason")
    assert row["architecture"]["ffn_hidden"] == 2 * learning.model_config.intermediate_size
    assert row["growth_operator"]["steps"] == 2 and row["growth_operator"]["examples"] == 9
    assert row["transfer_gate"]["required"] is False


def test_ligo_factorizes_width_and_depth_and_trains_the_mapping(tmp_path, learning):
    torch.manual_seed(11)
    shape = replace(learning.model_config, blocks=2, experts=2)
    parent = ResearchModel(shape, weight_bits=4)
    grown = ResearchModel(replace(shape, blocks=3, hidden=16, heads=4, attention_hidden=16, ffn_hidden=64),
                          weight_bits=4)
    operator = FactorizedGrowth(parent, grown, rank=3)
    with torch.no_grad():
        grown.load_state_dict(operator(), strict=True)
    assert growth_check(parent, grown, plan_data(learning).dev_dataset.tokens[:8], 4)["passed"]
    learning = replace(learning, model=shape.as_dict())
    experiment = Experiment(learning, rounds=1, steps_per_round=1, population=3, growth_patience=0,
                            advanced_shape_search=True, calibration_samples=9, operator_mode="ligo", operator_steps=2)
    assert run_experiment(experiment, ("cpu",), tmp_path)["status"] == "completed"
    history = json.loads((tmp_path / "registry.json").read_bytes())
    branch = next(row for row in history["rounds"][0]["branches"] if row["branch"] == "grow-ligo")
    assert branch["status"] != "failed", branch.get("reason")
    assert branch["growth_operator"]["method"] == "ligo" and branch["growth_operator"]["steps"] == 2
    assert branch["architecture"]["blocks"] == 3
    assert branch["architecture"]["hidden"] == 16 and branch["architecture"]["experts"] == 2


def test_staged_shape_comparison_matches_final_shapes_and_update_budgets(tmp_path, learning):
    experiment = Experiment(learning, rounds=5, steps_per_round=1, calibration_samples=4)
    report = run_comparison(experiment, ("cpu",), tmp_path, (42,), shapes=True)
    arms = report["seeds"][0]["arms"]
    assert report["planned_steps_per_arm"] == 5
    assert len({json_hash(row["architecture"]) for row in arms.values()}) == 1
    assert len({row["parameters"] for row in arms.values()}) == 1
    assert {row["total_optimizer_steps"] for row in arms.values()} == {5}
    assert {row["total_training_rows"] for row in arms.values()} == {5 * learning.batch_size}
    assert all(row["held_out_evaluation_seconds"] > 0 and row["estimated_training_flops"] == 2 * row["estimated_training_macs"]
               for row in arms.values())
    assert arms["C"]["estimated_training_macs"] > arms["A"]["estimated_training_macs"] > arms["B"]["estimated_training_macs"]
    assert {arm for arm, row in arms.items() if row.get("package")} == {"D"}
    assert run_comparison(experiment, ("cpu",), tmp_path, (42,), shapes=True, resume=True) == report


@pytest.mark.parametrize("bits,counts", [(16, (6, 5)), (32, (256, 256)), (64, (256, 256))])
def test_factor_gate_accepts_swapped_factors_and_keeps_eval_primes_out_of_training(bits, counts):
    evaluation = load_factor_evaluation(FACTOR_EVALUATION_ROOT, bits)
    config = AdaptiveStudyRequest().experiment(factor_bits=bits, evaluation=evaluation).learning
    plan = plan_data(config, evaluation=evaluation)
    widths = config.model_config.widths
    groups = {split: {p for row in view.relations for p in row.key} for split, view in plan.splits.items()}
    assert all(not (groups[left] & groups[right]) for left, right in
               (("train", "dev"), ("train", "held_out"), ("dev", "held_out")))
    assert (len(plan.dev_dataset), len(plan.held_out_dataset)) == counts
    assert all(row.inputs == (None, None, row.answer[2]) for row in plan.dev_dataset.samples)

    answers = {c: (b, a) for a, b, c in evaluation["dev"]}

    class Predictor(torch.nn.Module):
        def forward(self, tokens):
            predictions = []
            for row in tokens.tolist():
                c = decode(row, widths)[2]
                a, b = answers[c]
                predictions.append([0] + encode((a, b, c), widths)[1:])
            return torch.ones(len(tokens), 2), torch.nn.functional.one_hot(torch.tensor(predictions), 2)

    device = torch.device("cpu")
    assert gate_metrics(Predictor(), plan.dev_dataset, plan, config, device)[0]["exact_match"] == 1.0
    c = next(iter(answers))
    answers[c] = (1, answers[c][1])
    assert gate_metrics(Predictor(), plan.dev_dataset, plan, config, device)[0]["exact_matches"] == counts[0] - 1


def test_studio_selects_factor_bank_and_freezes_both_splits(tmp_path, monkeypatch, learning):
    app = FastAPI()
    studio = Studio(tmp_path / "runs", torch.device("cpu"), model_root=tmp_path / "models")
    monkeypatch.setattr(studio, "_spawn", lambda *args, **kwargs: None)
    mount_studio(app, studio)
    completed = studio.runs / "adaptive-v1" / "anls-20261209-091954-10b82a"
    lane = completed / "research"
    checkpoint = lane / "checkpoints" / "round-00001-control.pt"
    checkpoint.parent.mkdir(parents=True)
    original = grow_model(ResearchModel(learning.model_config, weight_bits=4), "loops")
    torch.save({"architecture": original.config.as_dict(), "gated_loops": [1], "weight_bits": 4,
                "state": {"step": 7}, "model": original.state_dict()}, checkpoint)
    write_json(lane / "registry.json", {"incumbent": checkpoint.name})
    write_json(lane / "report.json", {"status": "completed"})
    write_json(completed / "adaptive.json", {"settings": {"name": "舊研究", "mode": "evolving", "modulus_bits": 16}})

    async def check():
        base = "/studio/api"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            session = (await client.get(f"{base}/session")).json()
            assert "adaptive_capacity_transfer" in session["capabilities"]
            assert "adaptive_preserve_source_weights" in session["capabilities"]
            assert "adaptive_throughput_tuning" in session["capabilities"]
            matched = await client.post(f"{base}/adaptive", json={"mode": "comparison", "tune_throughput": True})
            assert matched.status_code == 422
            entries = session["adaptive_factor_datasets"]
            assert {entry["bits"] for entry in entries} == {16, 32, 64}
            assert not {32, 64}.intersection(session["modulus_profiles"])
            assert all(entry["id"] not in session["dataset_files"] for entry in entries)
            mismatch = await client.post(f"{base}/adaptive", json={"target_validation_dataset": "factor-rsa-16",
                                                                  "final_test_dataset": "factor-rsa-64"})
            assert mismatch.status_code == 422
            preserve = {"research_checkpoint_id": completed.name, "preserve_source_weights": True}
            unchanged = await client.post(f"{base}/adaptive", json={**preserve, "target_validation_dataset": "factor-rsa-16"})
            assert unchanged.status_code == 422 and "較大的評測容量" in unchanged.json()["detail"]
            for entry in entries:
                response = await client.post(f"{base}/adaptive", json={"target_validation_dataset": entry["id"],
                                                                      "research_checkpoint_id": completed.name})
                assert response.status_code == 201, response.text
                detail = response.json()
                assert detail["settings"]["task"] == "factor"
                assert detail["settings"]["modulus_bits"] == entry["bits"]
                assert detail["settings"]["final_test_dataset"] == entry["id"]
                directory = tmp_path / "runs" / "adaptive-v1" / detail["id"]
                experiment = Experiment.from_json(directory / "config.json")
                assert experiment.learning.model_config.modulus_bits == entry["bits"]
                assert experiment.initial_weights == str(checkpoint)
                assert [len(Path(file).read_text().splitlines()) for file in
                        (experiment.target_validation_dataset, experiment.final_test_dataset)] == [
                            entry["validation_count"], entry["test_count"]]
                restored, initialization = initial_model(experiment)
                assert restored.config.modulus_bits == entry["bits"]
                assert restored.config.loop_gate_indices == original.config.loop_gate_indices
                assert initialization["step"] == 7
                if entry["bits"] != 16:
                    assert initialization["source_modulus_bits"] == 16
                    assert initialization["target_modulus_bits"] == entry["bits"]
                for name, weight in original.state_dict().items():
                    loaded = restored.state_dict()[name]
                    if name in {"positions.weight", "widths.weight"}:
                        loaded = loaded[:weight.size(0)]
                    torch.testing.assert_close(loaded, weight, rtol=0, atol=0)
            frozen = await client.post(f"{base}/adaptive", json={**preserve, "target_validation_dataset": "factor-rsa-32"})
            assert frozen.status_code == 201, frozen.text
            settings = frozen.json()["settings"]
            assert settings["preserve_source_weights"] and not settings["allow_growth"] and not settings["allow_pruning"]
            path = studio.runs / "adaptive-v1" / frozen.json()["id"] / "config.json"
            assert Experiment.from_json(path).preserve_source_weights

    asyncio.run(check())


def test_adaptive_preserves_inherited_weights_across_save_and_resume(tmp_path, learning, monkeypatch):
    from neurorsa import adaptive_v1

    seed = ResearchModel(learning.model_config, weight_bits=4)
    source = tmp_path / "source.pt"
    torch.save({"architecture": seed.config.as_dict(), "gated_loops": [], "state": {"step": 3},
                "model": seed.state_dict()}, source)
    before = source.read_bytes()
    evaluation = load_factor_evaluation(FACTOR_EVALUATION_ROOT, 32)
    request = AdaptiveStudyRequest(preserve_source_weights=True, research_checkpoint_id="completed",
                                   rounds=2, steps_per_round=2, population=2)
    experiment = request.experiment(source, seed.config.as_dict(), factor_bits=32, evaluation=evaluation)
    experiment = replace(experiment, policy="fixed-random", learning=replace(experiment.learning, diagnostics=False))
    plan = plan_data(experiment.learning, evaluation=evaluation)
    output = tmp_path / "preserve"
    run_branch = adaptive_v1.run_branch

    def pause_after_first_round(data, job):
        result = run_branch(data, job)
        if job.round_number == 1:
            (output / "adaptive-v1.control").write_text("pause", encoding="utf-8")
        return result

    monkeypatch.setattr(adaptive_v1, "run_branch", pause_after_first_round)
    paused = run_experiment(experiment, ("cpu",), output, data_plan=plan)
    assert paused["status"] == "paused" and paused["rounds"] == 1
    parent = open_checkpoint(output / "checkpoints" / "seed.pt")
    report = run_experiment(experiment, ("cpu",), output, resume=True, data_plan=plan)
    assert report["status"] == "completed" and report["selected_optimizer_steps"] == 4
    assert report["initialization"]["preserved_source_weights"] is True
    trained = open_checkpoint(output / "checkpoints" / report["selected"])
    assert trained["preserved_source_bits"] == 16
    assert len(trained["optimizer"]["state"]) == 2
    for name, old in seed.state_dict().items():
        actual = trained["model"][name]
        if name in {"positions.weight", "widths.weight"}:
            assert not torch.equal(actual[len(old):], parent["model"][name][len(old):])
            actual = actual[:len(old)]
        torch.testing.assert_close(actual, old, rtol=0, atol=0)
    assert source.read_bytes() == before


def test_small_model_pacing_reuses_measurement_until_shape_changes(tmp_path, learning, monkeypatch):
    from neurorsa import adaptive_v1

    experiment = Experiment(learning, rounds=3, steps_per_round=2, population=6, allow_growth=False, tune_throughput=True)
    measured = []

    def probe(_plan, _config, parent, device):
        measured.append(open_checkpoint(parent)["architecture"]["blocks"])
        rates = [{"batch_size": size, "steps_per_second": rate, "samples_per_second": size * rate, "probe_steps": 4}
                 for size, rate in ((8, 100), (16, 90), (32, 70))]
        return {"device": device, "rates": rates, "error": None}

    plan_branches = adaptive_v1.branch_plan

    def grow_on_first_round(config, incumbent, number, *args):
        branches = plan_branches(config, incumbent, number, *args)
        if number == 1:
            branches[0] = replace(branches[0], growth="depth")
        return branches

    run_branch = adaptive_v1.run_branch

    def pause_after_first_round(plan, job):
        result = run_branch(plan, job)
        if job.round_number == 1:
            (tmp_path / "adaptive-v1.control").write_text("pause", encoding="utf-8")
        return result

    monkeypatch.setattr(adaptive_v1, "probe_throughput", probe)
    monkeypatch.setattr(adaptive_v1, "branch_plan", grow_on_first_round)
    monkeypatch.setattr(adaptive_v1, "run_branch", pause_after_first_round)
    assert run_experiment(experiment, ("cpu",), tmp_path)["status"] == "paused"
    report = run_experiment(experiment, ("cpu",), tmp_path, resume=True)
    registry = json.loads((tmp_path / "registry.json").read_bytes())
    assert measured == [1, 2]
    assert len(registry["rounds"]) == 3
    assert [row["throughput"]["batch_size"] for row in registry["rounds"]] == [8, 16, 16]
    assert all(row["throughput"]["population"] == 2 and row["throughput"]["steps_per_branch"] == 5
               for row in registry["rounds"])
    assert report["planned_optimizer_steps"] == report["total_optimizer_steps"] == 30
    assert report["total_training_rows"] == 400 and report["throughput_probe_steps"] == 24
    assert registry["throughput"]["samples_per_second"] == 1440


def test_paused_study_resumes_without_scoring_held_out(tmp_path, learning):
    directory = tmp_path / "adaptive-v1" / "v1"
    output = directory / "research"
    output.mkdir(parents=True)
    write_json(directory / "adaptive.json", {"settings": {"name": "V1", "mode": "evolving"}})
    control = output / "adaptive-v1.control"
    control.write_text("pause", encoding="utf-8")
    study = Experiment(learning, rounds=1, steps_per_round=1, population=7, growth_patience=0)
    assert run_experiment(study, ("cpu",), output)["status"] == "paused"
    assert not (output / "report.json").exists()
    assert not list(output.glob("*.nrsa"))
    with pytest.raises(ValueError, match="different study configuration"):
        run_experiment(replace(study, steps_per_round=2), ("cpu",), output, resume=True)

    report = run_experiment(study, ("cpu",), output, resume=True)
    assert report["status"] == "completed"
    assert report["planned_optimizer_steps"] == report["total_optimizer_steps"] == 7
    assert all(row["numeric_examples"] for row in report["held_out"])
    registry = json.loads((output / "registry.json").read_bytes())
    rows = registry["rounds"][0]["branches"]
    assert {row["growth"] for row in rows if row.get("transfer_gate", {}).get("passed")} == {"width", "depth", "loops"}
    assert all("held_out" not in branch for branch in rows)
    assert all(row["parent"] == "seed.pt" for row in rows)
    saved = open_checkpoint(output / "checkpoints" / report["selected"])
    assert saved["state"]["step"] == report["selected_optimizer_steps"]
    assert report == run_experiment(study, ("cpu",), output, resume=True)
    package = output / report["package"]
    model, manifest = load_package(package, torch.device("cpu"), allow_legacy=False)
    assert manifest["weight_quantization"]["bits"] == 4
    assert model.config.as_dict() == report["architecture"]
    assert json.loads((output / "export.json").read_bytes()) == {"stage": "complete", "percent": 100}

    studio = Studio(tmp_path, torch.device("cpu"), model_root=tmp_path / "models")
    app = FastAPI()
    mount_studio(app, studio)

    async def verify_export():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            detail = (await client.get("/studio/api/adaptive/v1")).json()
            assert detail["package_ready"] and detail["report"]["package"] == package.name
            download = await client.get("/studio/api/adaptive/v1/package")
            assert download.status_code == 200 and download.content == package.read_bytes()
            entry, = (await client.get("/studio/api/session")).json()["models"]
            assert entry["architecture"] == report["architecture"] and entry["precision"] == "q4"
            assert studio.load_model(entry["id"]).model.config == model.config

    asyncio.run(verify_export())


def test_custom_target_and_final_data_are_frozen_separately(tmp_path, learning, monkeypatch):
    from neurorsa import adaptive_v1

    built_in = plan_data(learning)
    train = built_in.splits["train"].relations
    target = [row for row in train if row.bucket == 1][:learning.min_eval_examples_per_bucket]
    test = next(row for row in train if row.bucket == 2)
    target_file = tmp_path / "target.csv"
    target_file.write_text("a,b,c\n" + "".join(f"{row.a},{row.b},{row.c}\n" for row in target), encoding="utf-8")
    final_file = tmp_path / "final.jsonl"

    def test_row(row):
        final_file.write_text(json.dumps({"a": row.b, "b": row.a, "c": row.c}) + "\n", encoding="utf-8")

    study = Experiment(learning, rounds=1, steps_per_round=1, population=2,
                       target_validation_dataset=str(target_file), final_test_dataset=str(final_file))
    test_row(target[0])
    with pytest.raises(ValueError, match="重複題目"):
        study.data_plan()
    test_row(test)
    plan = study.data_plan()
    assert {row.c for row in plan.splits["dev"].relations} == {row.c for row in target}
    assert {row.c for row in plan.splits["held_out"].relations} == {test.c}
    assert {row.c for row in plan.splits["train"].relations}.isdisjoint({test.c, *(row.c for row in target)})

    original = adaptive_v1.run_branch

    def branch(working, job):
        assert set(working.splits) == {"train"}
        assert working.held_out_dataset is None and job.experiment.final_test_dataset is None
        activity = json.loads((output / adaptive_v1.LIVE_ROUND_FILE).read_bytes())
        assert activity["round"] == job.round_number and activity["work_directory"] == job.target.parent.name
        result = original(working, job)
        progress = json.loads(job.target.with_suffix(".progress.json").read_bytes())
        assert progress == {"status": "evaluated", "steps": 1}
        return result

    monkeypatch.setattr(adaptive_v1, "run_branch", branch)
    output = tmp_path / "research"
    output.mkdir()
    control = output / "adaptive-v1.control"
    control.write_text("pause", encoding="utf-8")
    assert run_experiment(study, ("cpu",), output)["status"] == "paused"
    assert not (output / "report.json").exists()
    test_row(next(row for row in train if row.bucket == 2 and row != test))
    with pytest.raises(ValueError, match="different study configuration or data split"):
        run_experiment(study, ("cpu",), output, resume=True)
    test_row(test)
    report = run_experiment(study, ("cpu",), output, resume=True)
    assert [row["numeric_examples"] for row in report["dev"]] == [0, len(target), 0]
    assert [row["numeric_examples"] for row in report["held_out"]] == [0, 0, 1]


def test_monitor_tracks_the_adopted_shape_and_live_branches(tmp_path, learning):
    from neurorsa.adaptive_v1 import LIVE_ROUND_FILE

    class Running:
        def poll(self):
            return None

    studio = Studio(tmp_path, torch.device("cpu"))
    directory = tmp_path / "adaptive-v1" / "study"
    lane = directory / "research"
    checkpoints = lane / "checkpoints"
    work = lane / "shaping-test"
    checkpoints.mkdir(parents=True)
    work.mkdir()
    write_json(directory / "adaptive.json", {"settings": {"name": "Test", "mode": "evolving"}, "launched_ns": 20})
    studio._active[directory] = Running()
    seed = ResearchModel(learning.model_config, weight_bits=4)
    grown = grow_model(seed, "loops")

    def save_model(model, name):
        torch.save({"architecture": model.config.as_dict(), "weight_bits": model.weight_bits,
                    "gated_loops": list(model.loop_gates()), "model": model.state_dict()}, checkpoints / name)
        return {"architecture": model.config.as_dict(), "parameters": sum(p.numel() for p in model.parameters())}

    seed_shape = save_model(seed, "seed.pt")
    grown_name = "round-00002-grow-loops.pt"
    grown_shape = save_model(grown, grown_name)
    rollback = {"round": 1, "parent": "seed.pt", "action": "rollback", "adopted": "seed.pt",
                "branches": [{"branch": "grow-loops", "status": "rejected", **grown_shape}]}
    registry = {"incumbent": "seed.pt", "rounds": [rollback]}
    write_json(lane / "registry.json", registry)
    manifest = {"round": 2, "started_ns": 21, "work_directory": work.name,
                "branches": [{"branch": "control", "device": "cuda:0", "planned_steps": 10},
                             {"branch": "grow-loops", "device": "cuda:1", "planned_steps": 10}]}
    write_json(lane / LIVE_ROUND_FILE, manifest)
    write_json(work / "control.progress.json", {"status": "training", "steps": 3})

    active = studio.adaptive_detail(directory.name, 1)
    assert active["current_model"] == seed_shape
    assert active["accepted_decisions"]["items"] == []
    assert active["live_round"] == {"round": 2, "branches": [
        {**manifest["branches"][0], "status": "training", "steps": 3},
        {**manifest["branches"][1], "status": "queued", "steps": 0},
    ]}

    registry["incumbent"] = grown_name
    registry["rounds"].append({"round": 2, "parent": "seed.pt", "action": "select", "adopted": grown_name,
                               "branches": [{"branch": "grow-loops", "status": "selected", **grown_shape}]})
    write_json(lane / "registry.json", registry)
    adopted = studio.adaptive_detail(directory.name, 1)
    assert adopted["round"] == rollback and adopted["current_model"] == grown_shape
    assert adopted["current_model"]["parameters"] == seed_shape["parameters"] + 1
    assert adopted["accepted_decisions"]["items"] == [{"round": 2, "checkpoint": grown_name, "branch": "grow-loops",
                                                       "learning_action": None, "knobs": None, "growth": None,
                                                       "architecture": grown_shape["architecture"]}]
    assert adopted["live_round"] is None

    write_json(lane / LIVE_ROUND_FILE, {**manifest, "round": 3, "started_ns": 19})
    assert studio.adaptive_detail(directory.name, 0)["live_round"] is None


def test_accepted_decisions_pages_exclude_rollbacks():
    history = [{"round": number, "action": "select" if number % 2 else "rollback",
                "adopted": f"round-{number:05d}-control.pt",
                "branches": [{"status": "selected", "branch": "control"}]} for number in range(1, 24)]
    latest = adaptive_decision_history(history, 1)
    older = adaptive_decision_history(history, 2)
    assert latest["total"] == 12 and latest["pages"] == 2
    assert [row["round"] for row in latest["items"]] == list(range(23, 4, -2))
    assert [row["round"] for row in older["items"]] == [3, 1]
    whole = adaptive_decision_history(history, None)
    assert whole["total"] == 12 and whole["pages"] == 1
    assert [row["round"] for row in whole["items"]] == list(range(1, 24, 2))


def test_studio_comparison_accumulates_accepted_decisions_across_arms(tmp_path):
    directory = tmp_path / "adaptive-v1" / "comparison"
    seed_root = directory / "research" / "42"
    for letter in "AB":
        lane = seed_root / letter
        lane.mkdir(parents=True)
        write_json(lane / "registry.json", {"rounds": [
            {"round": 1, "action": "select", "adopted": "round-00001-control.pt",
             "branches": [{"status": "selected", "branch": "control"}]},
            {"round": 2, "action": "rollback", "branches": [{"status": "rejected"}]},
        ]})
    write_json(seed_root / "A" / "report.json", {"status": "completed"})
    started_at_ms = 1796806800000
    write_json(directory / "adaptive.json", {"settings": {"name": "Test", "mode": "comparison", "seed": 42},
                                             "started_at_ms": started_at_ms})
    app = FastAPI()
    mount_studio(app, Studio(tmp_path, torch.device("cpu")))

    async def request_detail():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            entries = await client.get("/studio/api/adaptive")
            entries.raise_for_status()
            response = await client.get("/studio/api/adaptive/comparison", params={"window": 2, "all_decisions": True})
            response.raise_for_status()
            return entries.json()["studies"][0], response.json()

    summary, detail = asyncio.run(request_detail())
    assert summary["started_at_ms"] == started_at_ms
    assert summary["accepted_decision_count"] == detail["accepted_decisions"]["total"] == 2
    assert detail["arm"] == "B" and detail["round"]["action"] == "rollback"
    assert [(row["arm"], row["round"]) for row in detail["accepted_decisions"]["items"]] == [("A", 1), ("B", 1)]


def test_studio_runs_training_and_research_concurrently_with_independent_controls(tmp_path, monkeypatch):
    class Process:
        exit_code = None

        def poll(self):
            return self.exit_code

    processes = []

    def launch(args, **_):
        process = Process()
        processes.append((process, args))
        return process

    monkeypatch.setattr("neurorsa.studio.subprocess.Popen", launch)
    monkeypatch.setattr("neurorsa.studio.gpu_telemetry", lambda: [])
    app = FastAPI()
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    test_source = datasets / "reserved.csv"
    test_source.write_text("A,B,C\n7,11,77\n", encoding="utf-8")
    mount_studio(app, Studio(tmp_path, torch.device("cpu"), dataset_root=datasets))
    source = tmp_path / "initial-run" / "checkpoint.pt"
    source.parent.mkdir()
    configuration = {"architecture": {"hidden": 8, "heads": 2, "blocks": 1, "loops": 1},
                     "training": {"seed": 42, "batch_size": 1, "learning_rate": 0.001}}
    torch.save({"format_version": CHECKPOINT_VERSION, "step": 100, "configuration": configuration,
                "configuration_sha256": json_hash(configuration)}, source)
    endpoint = "/studio/api/adaptive"

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            assert (await client.post(endpoint, json={"devices": ["cpu", "cpu"]})).status_code == 422
            assert (await client.post(endpoint, json={"mode": "comparison", "rounds": None})).status_code == 422
            assert (await client.post(endpoint, json={"target_validation_dataset": "../outside.csv"})).status_code == 422
            too_small = await client.post(endpoint, json={"target_validation_dataset": test_source.name})
            assert too_small.status_code == 422 and "16 題" in too_small.json()["detail"]
            started = await client.post(endpoint, json={"rounds": 2, "steps_per_round": 1, "population": 2,
                                                        "max_steps": 8, "learning_rate": 0.0015, "validation_every": 3,
                                                        "accumulation_steps": 2, "batch_size": 4, "precision": "q3",
                                                        "checkpoint_run_id": source.parent.name,
                                                        "allow_growth": False, "allow_pruning": True,
                                                        "final_test_dataset": test_source.name,
                                                        "target_validation_note": "內建乘法驗證",
                                                        "final_test_note": "獨立保留的乘法題"})
            assert started.status_code == 201, started.text
            initial = started.json()
            run_id = initial["id"]
            assert initial["started_at_ms"] > 0 and initial["ended_at_ms"] is None
            training = "/studio/api/runs"
            first_training = await client.post(training, json={"name": "first"})
            second_training = await client.post(training, json={"name": "second"})
            second_study = await client.post(endpoint, json={"name": "another study"})
            assert first_training.status_code == second_training.status_code == second_study.status_code == 201
            first_run, second_run, other_study = (response.json() for response in
                                                  (first_training, second_training, second_study))
            assert [first_run["serial"], second_run["serial"]] == [1, 2]
            assert [initial["serial"], other_study["serial"]] == [1, 2]
            session = (await client.get("/studio/api/session")).json()
            assert "adaptive_weight_sources" in session["capabilities"]
            assert "adaptive_evaluation_sources" in session["capabilities"]
            assert "adaptive_evaluation_notes" in session["capabilities"]
            assert "adaptive_shape_search" in session["capabilities"]
            assert session["active_run"] == first_run["id"] and session["active_adaptive"] == run_id
            assert session["active_runs"] == [first_run["id"], second_run["id"]]
            assert session["active_adaptives"] == [run_id, other_study["id"]]
            assert (await client.post(f'{training}/{second_run["id"]}/stop', json={})).json()["status"] == "stopping"
            assert (await client.get(f'{training}/{first_run["id"]}')).json()["status"] == "running"
            processes[2][0].exit_code = 0
            session = (await client.get("/studio/api/session")).json()
            assert session["active_runs"] == [first_run["id"]]
            assert session["active_adaptives"] == [run_id, other_study["id"]]

            location = f"{endpoint}/{run_id}"
            assert (await client.post(f"{location}/pause", json={})).json()["status"] == "pausing"
            directory = tmp_path / "adaptive-v1" / run_id
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            assert config["initial_weights"] == str(source)
            assert config["max_steps"] == 8 and config["accumulation_steps"] == 2
            assert config["learning"]["learning_rate"] == 0.0015 and config["learning"]["evaluate_every"] == 3
            assert config["learning"]["batch_size"] == 4 and config["learning"]["precision"] == "q3"
            assert config["learning"]["model"]["hidden"] == 8
            assert config["allow_growth"] is False and config["allow_pruning"] is True
            test_source.unlink()
            frozen = json.loads((directory / "final_test_dataset.jsonl").read_text(encoding="utf-8"))
            assert config["final_test_dataset"] == str(directory / "final_test_dataset.jsonl")
            assert frozen == {"a": 7, "b": 11, "c": 77}
            assert (directory / "adaptive-v1.control").read_text() == "pause"
            assert not (directory / "training.control").exists()
            research = directory / "research"
            research.mkdir()
            checkpoints = research / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / "round-00001-control.pt").touch()
            registry_path = research / "registry.json"
            write_json(registry_path, {"status": "paused", "incumbent": "round-00001-control.pt"})
            processes[0][0].exit_code = 0
            paused = (await client.get(location)).json()
            assert paused["status"] == "paused"
            assert paused["ended_at_ms"] == registry_path.stat().st_mtime_ns // 1_000_000
            assert paused["started_at_ms"] == initial["started_at_ms"]
            assert paused["checkpoint_state"] == {"path": "research/checkpoints/round-00001-control.pt", "round": 1}
            assert paused["has_checkpoint"] and paused["settings"]["final_test_dataset"] == test_source.name
            resumed = (await client.post(f"{location}/resume", json={})).json()
            assert resumed["status"] == "running" and resumed["ended_at_ms"] is None
            assert resumed["serial"] == initial["serial"]
            assert (await client.get(f'{endpoint}/{other_study["id"]}')).json()["status"] == "running"
            assert resumed["started_at_ms"] == initial["started_at_ms"]
            assert resumed["settings"]["target_validation_note"] == "內建乘法驗證"
            assert resumed["settings"]["final_test_note"] == "獨立保留的乘法題"
            assert "adaptive-v1" in processes[-1][1] and "--resume" in processes[-1][1]
            finishing = (await client.post(f"{location}/finish", json={})).json()
            assert finishing["status"] == "stopping"
            assert (directory / "adaptive-v1.control").read_text() == "finish"
            error = "RuntimeError: CUDA out of memory"
            (research / "registry.json").write_text(json.dumps({
                "failed_attempt": {"round": 1, "branches": [{"reason": error}]},
            }), encoding="utf-8")
            with (directory / "progress.log").open("a", encoding="utf-8") as log:
                log.write("neurorsa: all branches failed; see registry.json for details\n")
            processes[-1][0].exit_code = 4
            detail = (await client.get(location)).json()
            assert detail["status"] == "failed" and detail["error"] == error
            assert "all branches failed" in detail["log_tail"]

    asyncio.run(check())


def test_branch_worker_death_is_isolated_and_the_study_completes(tmp_path, learning, monkeypatch):
    from neurorsa import adaptive_v1

    run_branch = adaptive_v1.run_branch

    def crash_non_control(plan, job):
        if job.branch.name != "control":
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return run_branch(plan, job)

    monkeypatch.setattr(adaptive_v1, "run_branch", crash_non_control)
    experiment = Experiment(learning, policy="evolving", rounds=1, steps_per_round=2, population=3)
    report = run_experiment(experiment, ("cpu",), tmp_path)
    assert report["status"] == "completed" and report["package"]
    assert report["total_optimizer_steps"] == 2 and report["total_probe_steps"] == 0
    history = json.loads((tmp_path / "registry.json").read_bytes())["rounds"]
    records = {row["branch"]: row for row in history[0]["branches"]}
    assert "can't allocate memory" in records["lower-lr"]["reason"]
    assert records["lower-lr"]["status"] == "failed" and records["lower-lr"]["steps"] == 0
    assert records["control"]["status"] in {"selected", "outscored", "rejected"}
