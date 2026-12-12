import asyncio
from pathlib import Path

import httpx
import pytest
import torch

from neurorsa import artifact, training
from neurorsa.artifact import export_model
from neurorsa.data import DATA_VERSION, PRIMES
from neurorsa.dataset_store import ensure_dataset, json_hash, write_json
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.runtime import InspectionInputError, Runtime, configure_device
from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio, read_json


def test_studio_reads_metrics_during_windows_file_replacement(tmp_path, monkeypatch):
    target = tmp_path / "metrics.json"
    target.write_text('{"step": 1}', encoding="utf-8")
    read_bytes = Path.read_bytes
    replace = Path.replace
    reads = replacements = 0

    def transient_read(path):
        nonlocal reads
        if path == target:
            reads += 1
            if reads == 1:
                raise PermissionError("file replacement is in progress")
        return read_bytes(path)

    def transient_replace(path, destination):
        nonlocal replacements
        if destination == target:
            replacements += 1
            if replacements == 1:
                raise PermissionError("a reader still owns the file handle")
        return replace(path, destination)

    monkeypatch.setattr(artifact, "OS_NAME", "nt")
    monkeypatch.setattr(Path, "read_bytes", transient_read)
    monkeypatch.setattr(Path, "replace", transient_replace)

    write_json(target, {"step": 2})
    assert read_json(target) == {"step": 2}
    assert reads == replacements == 2


def test_studio_selects_checkpoints_and_passes_frozen_configuration_to_resume(tmp_path, monkeypatch):
    directory = tmp_path / "complete-run"
    directory.mkdir()
    configuration = {"architecture": {"hidden": 64, "heads": 4, "blocks": 2, "loops": 1, "kind": "standard"},
                     "training": {"seed": 11, "batch_size": 32, "learning_rate": 0.001, "held_out_c_bits": 16}}
    torch.save({"step": 100, "format_version": 2, "configuration": configuration,
                "configuration_sha256": json_hash(configuration)}, directory / "checkpoint.pt")
    (directory / "NeuroRSA-Base.nrsa").touch()
    write_json(directory / "metrics.json", {"run": {"device": "cpu"}, "loss": [{"step": 100}]})
    studio = Studio(tmp_path, configure_device("cpu"))
    app = create_app()
    mount_studio(app, studio)
    launches = []

    def capture(path, metadata, *, resume):
        launches.append((path, metadata["training"], resume))

    monkeypatch.setattr(studio, "_launch", capture)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            route = "/studio/api/runs/complete-run"
            assert (await client.get(route)).json()["can_resume"]
            checkpoint = (await client.get(route + "/checkpoint")).json()
            assert checkpoint["step"] == 100 and checkpoint["architecture"]["kind"] == "standard"
            assert (await client.post(route + "/resume", json={"steps": 100})).status_code == 422
            assert (await client.post(route + "/resume", json={"steps": 150, "hidden": 96})).status_code == 422
            assert not launches
            assert (await client.post(route + "/resume", json={"steps": 150, "device": "cpu"})).status_code == 200
            assert launches == [(directory, checkpoint["architecture"] | checkpoint["training"] |
                                 {"steps": 150, "device": "cpu"}, True)]
            mlp = await client.post("/studio/api/runs", json={"kind": "mlp", "loops": 1,
                                                           "device": "cpu", "precision": "fp32"})
            assert mlp.status_code == 201 and launches[-1][1]["kind"] == "mlp" and not launches[-1][2]

    asyncio.run(check())


def test_studio_run_detail_shows_the_current_attempt_log_and_failure(tmp_path):
    directory = tmp_path / "failed-run"
    directory.mkdir()
    prior = b"neurorsa: previous attempt failed\n"
    progress = '{"step": 3, "numeric_loss": 0.4, "classification_loss": 0.2}'
    error = "rsa128.jsonl:1: ABC row exceeds the selected 16-bit profile"
    log = directory / "progress.log"
    log.write_bytes(prior + f"{progress}\nneurorsa: {error}\n".encode())
    record = directory / "studio.json"
    write_json(record, {"exit_code": 1, "resume_step": 2, "progress_offset": len(prior)})
    studio = Studio(tmp_path, torch.device("cpu"))

    detail = studio.detail(directory.name)
    assert detail["status"] == "failed" and detail["error"] == error
    assert detail["log_tail"] == f"{progress}\nneurorsa: {error}"
    assert detail["step"] == 3

    write_json(record, {"exit_code": 137, "progress_offset": log.stat().st_size})
    detail = studio.detail(directory.name)
    assert "137" in detail["error"] and not detail["log_tail"]


def test_frozen_data_checksums_and_held_out_primes(tmp_path):
    datasets, manifest = ensure_dataset(tmp_path, 42, 38, 8, DATA_VERSION)
    held_out = set(PRIMES) - set(datasets["train"].primes)
    for sample in datasets["train"].samples:
        if sample.answer is None:
            assert all(value % prime for value in sample.inputs if value is not None for prime in held_out)
    _, loaded = ensure_dataset(tmp_path, 42, 38, 8, DATA_VERSION)
    assert loaded == manifest
    for split, stats in manifest["splits"].items():
        assert stats["rows"] == stats["unique_count"] == len(datasets[split].samples)
    with (tmp_path / "test.jsonl").open("ab") as output:
        output.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_dataset(tmp_path, 42, 38, 8, DATA_VERSION)


def test_snapshot_round_trip_and_binding(tmp_path):
    device = configure_device("cpu")
    path = tmp_path / "model.nrsa"
    export_model(path, NeuroRSA(ModelConfig(hidden=8, heads=2, blocks=1, loops=3)), {}, {})
    runtime = Runtime.from_package(path, device, allow_legacy=False)
    values = (None, None, 143)
    result = runtime.solve(values)
    assert all(runtime.solve(values) == result for _ in range(10))
    original = runtime.inspect(values, snapshot_loop=1)
    snapshot = original["snapshot"]
    restored = runtime.inspect(values, restore=snapshot)
    assert [item["loop"] for item in restored["states"]] == [1, 2, 3]
    assert restored["bit_logits"] == original["bit_logits"]
    assert restored["classification_logits"] == original["classification_logits"]
    assert restored["states"][-1]["candidate"] == original["states"][-1]["candidate"]
    with pytest.raises(InspectionInputError, match="does not match"):
        runtime.inspect((None, None, 145), restore=snapshot)
    with pytest.raises(InspectionInputError, match="checksum"):
        runtime.inspect(values, restore=snapshot | {"tensor_sha256": "invalid"})
    assert runtime.inspect(values)["bit_logits"] == original["bit_logits"]


def test_research_splits_hold_out_products_primes_and_length(tmp_path):
    splits, manifest = ensure_dataset(tmp_path, 42, 38, 8, DATA_VERSION, held_out_c_bits=16)
    assert set(manifest["splits"]) == {"train", "validation", "test", "test_a", "test_c", "test_d"}
    products = lambda dataset: {sample.answer[2] for sample in dataset.samples if sample.answer is not None}
    assert not products(splits["train"]) & products(splits["test_a"])
    assert not set(splits["train"].primes) & set(splits["test"].primes)
    assert all(product.bit_length() != 16 for product in products(splits["train"]))
    assert products(splits["test_c"]) and all(value.bit_length() == 16 for value in products(splits["test_c"]))
    assert {sample.negative_reason for sample, task in zip(splits["test_d"].samples, splits["test_d"].tasks)
            if task == "reverse" and sample.answer is None} == {"prime_product"}


def test_studio_pauses_resumes_and_cancels_real_training(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    studio = Studio(tmp_path, configure_device("cpu"))
    app = create_app()
    mount_studio(app, studio)

    async def check():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://127.0.0.1:8088") as client:
                prefix = "/studio/api/runs"
                setup = {"hidden": 8, "heads": 2, "blocks": 1, "loops": 2, "steps": 2, "batch_size": 8,
                         "device": "cpu", "precision": "fp32"}

                async def wait_for(run_path, state):
                    for _ in range(150):
                        current = (await client.get(run_path)).json()
                        if current["status"] == state:
                            return current
                        assert current["status"] not in {"failed", "disconnected"}, current
                        await asyncio.sleep(0.1)
                    pytest.fail(f"run failed to reach {state}: {current}")

                first = await client.post(prefix, json=setup)
                assert first.status_code == 201, first.text
                first_id = first.json()["id"]
                run_path = prefix + "/" + first_id
                paused = await client.post(run_path + "/pause", json={})
                assert paused.status_code == 200, paused.text
                detail = await wait_for(run_path, "paused")
                checkpoint = torch.load(tmp_path / first_id / "checkpoint.pt", weights_only=True)
                assert detail["save_progress"] == {"operation": "pause", "stage": "complete", "percent": 100,
                                                   "step": checkpoint["step"]}
                resumed = await client.post(run_path + "/resume", json={})
                assert resumed.status_code == 200, resumed.text
                completed = await wait_for(run_path, "completed")
                assert completed["step"] == 2 and completed["validation_history"][-1]["step"] == 2
                assert completed["dataset"]["configuration"]["generator_version"] == DATA_VERSION

                second = await client.post(prefix, json=setup)
                assert second.status_code == 201, second.text
                route = prefix + "/" + second.json()["id"]
                cancelled = await client.post(route + "/cancel", json={})
                assert cancelled.status_code == 200, cancelled.text
                assert not (await wait_for(route, "cancelled"))["package_ready"]

    try:
        asyncio.run(check())
    finally:
        for child in studio._active.values():
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)


def test_unlimited_training_saves_a_model_and_keeps_running_until_stop(tmp_path, monkeypatch):
    source = tmp_path / "test.csv"
    source.write_text("a,b,c\n5,7,35\n11,13,143\n17,19,323\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    control = run / "training.control"
    save_request = training.save_request_path(control)
    export = training.export_model
    save_checkpoint = training.save_checkpoint
    exports = []
    progress_updates = []
    evaluation_updates = []
    export_updates = []

    def request_save_after_first_checkpoint(path, payload, *, on_verify):
        save_checkpoint(path, payload, on_verify=on_verify)
        if payload["step"] == 1:
            save_request.touch()

    def request_stop_after_first_export(path, model, metadata, benchmark, *, progress):
        def report(stage, fraction):
            export_updates.append((stage, fraction))
            progress(stage, fraction)

        export(path, model, metadata, benchmark, progress=report)
        exports.append((path, metadata["step"], bool(benchmark)))
        if len(exports) == 1:
            control.write_text("stop", encoding="utf-8")

    def record_progress(path, data):
        if path.name == training.SAVE_PROGRESS_FILE:
            progress_updates.append(data)
        write_json(path, data)
        if path.name == training.FINAL_EVALUATION_FILE:
            evaluation_updates.append(read_json(path))

    monkeypatch.setattr(training, "export_model", request_stop_after_first_export)
    monkeypatch.setattr(training, "save_checkpoint", request_save_after_first_checkpoint)
    monkeypatch.setattr(training, "write_json", record_progress)
    config = ModelConfig(hidden=8, heads=2, blocks=1, loops=1)
    settings = training.TrainingConfig(42, 1, 0.001, dataset=str(source), eval_relations=1, precision="q4",
                                       validation_every=1)
    result = training.train(config, settings, configure_device("cpu"), output=run, steps=None, resume=False)

    assert [(step, evaluated) for _, step, evaluated in exports] == [(2, False), (3, True)]
    snapshot, stopped = (entry[0] for entry in exports)
    assert snapshot.is_file() and artifact.run_package(run) == stopped
    _, manifest = artifact.load_package(stopped, configure_device("cpu"), allow_legacy=False)
    assert artifact.quantized_bits(manifest) == 4
    assert read_json(run / f"{snapshot.stem}.metrics.json")["benchmark"] is None
    assert read_json(run / "metrics.json")["benchmark"] == result
    assert torch.load(run / "checkpoint.pt", weights_only=True)["step"] == 3
    assert not save_request.exists() and not control.exists()
    regular_phases = [update["stage"] for update in progress_updates if update["operation"] == "training"]
    assert regular_phases[:7] == ["initialize", "training", "validation", "validation_publish", "checkpoint_write",
                                 "checkpoint_verify", "training"]
    final = [update for update in progress_updates if update["operation"] == "final"]
    assert list(dict.fromkeys(update["stage"] for update in final)) == [
        "checkpoint_write", "checkpoint_verify", "evaluate", "latency", "prepare_export", "quantize", "weights", "package",
        "publish", "complete",
    ]
    assert [update["split"] for update in final if update["stage"] == "evaluate" and not update["completed"]] == [
        "train", "validation", "test",
    ]
    assert [update["percent"] for update in final] == sorted(update["percent"] for update in final)
    assert read_json(run / training.SAVE_PROGRESS_FILE) == {"operation": "final", "stage": "complete", "percent": 100}
    first, last = evaluation_updates[0], evaluation_updates[-1]
    assert first["step"] == 3 and first["split"] == "train"
    assert first["current"] == {"index": 1, "task": "reverse", "input": {"a": None, "b": None, "c": "323"}}
    assert first["recent"] == [] and last["current"] is None
    for split, scores in last["splits"].items():
        tasks = result[split]["tasks"].values()
        assert scores["completed"] == scores["total"] == sum(task["examples"] for task in tasks)
        for key in ("classification_correct", "numeric_examples", "exact_matches"):
            assert scores[key] == sum(task[key] for task in tasks)
    assert len(last["recent"]) == 5
    negative, *_, positive, invalid = last["recent"]
    assert negative["split"] == "test" and negative["target"] == {} and negative["numeric_correct"] is None
    assert positive["task"] == invalid["task"] == "validate"
    assert positive["prediction"] == {} and positive["target_rsa"] and not invalid["target_rsa"]
    assert ("quantize", 1) in export_updates and ("package", 0) in export_updates and ("package", 1) in export_updates


def test_studio_defaults_to_unlimited_and_handles_save_stop_and_resume(tmp_path, monkeypatch):
    launches = []

    class Child:
        returncode = None

        def __init__(self, command, **options):
            launches.append((self, command))

        def poll(self):
            return self.returncode

    monkeypatch.setattr("neurorsa.studio.gpu_telemetry", list)
    monkeypatch.setattr("neurorsa.studio.subprocess.Popen", Child)
    studio = Studio(tmp_path, configure_device("cpu"))
    app = create_app()
    mount_studio(app, studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            assert (await client.get("/studio/api/session")).json()["defaults"]["steps"] is None
            response = await client.post("/studio/api/runs", json={"device": "cpu", "precision": "fp32"})
            run_id = response.json()["id"]
            folder = tmp_path / run_id
            route = f"/studio/api/runs/{run_id}"
            assert "--unlimited" in launches[-1][1] and "--steps" not in launches[-1][1]
            validation = {"operation": "training", "stage": "validation", "step": 3,
                          "split": "validation", "completed": 4, "total": 8}
            write_json(folder / training.SAVE_PROGRESS_FILE, validation)
            run = (await client.get("/studio/api/session")).json()["runs"][0]
            assert (run["status"], run["activity"]) == ("running", validation)
            detail = (await client.get(route)).json()
            assert detail["activity"] == validation and detail["save_progress"] is None
            assert (await client.post(route + "/save", json={})).json()["save_pending"]
            assert (await client.post(route + "/save", json={})).status_code == 409
            assert (await client.post(route + "/stop", json={})).json()["status"] == "stopping"
            assert (folder / "training.control").read_text() == "stop"
            detail = (await client.get(route)).json()
            assert detail["activity"] == validation
            assert detail["save_progress"] == {**validation, "operation": "final", "percent": 0}
            packing = {"operation": "final", "stage": "package", "percent": 94}
            write_json(folder / training.SAVE_PROGRESS_FILE, packing)
            trace = {"step": 3, "split": "test", "splits": {}, "current": None, "recent": []}
            write_json(folder / training.FINAL_EVALUATION_FILE, trace)
            detail = (await client.get(route)).json()
            assert detail["activity"] == detail["save_progress"] == packing
            assert detail["final_evaluation"] == trace
            configuration = {"architecture": {"hidden": 8, "heads": 1, "blocks": 1, "loops": 1},
                             "training": {"seed": 42, "batch_size": 1, "learning_rate": 0.001}}
            torch.save({"step": 3, "format_version": 2, "configuration": configuration,
                        "configuration_sha256": json_hash(configuration)}, folder / "checkpoint.pt")
            (folder / "NeuroRSA-Base.nrsa").touch()
            write_json(folder / "metrics.json", {"run": {"step": 3}, "loss": [{"step": 3}]})
            launches[-1][0].returncode = 0
            detail = (await client.get(route)).json()
            assert (detail["status"], detail["saved_step"], detail["can_resume"]) == ("stopped", 3, True)
            assert detail["activity"] is None
            assert detail["save_progress"] == {"operation": "final", "stage": "complete", "percent": 100}
            assert detail["final_evaluation"] == trace
            assert (await client.post(route + "/resume", json={"steps": 3})).status_code == 422
            assert (await client.post(route + "/resume", json={"steps": None})).status_code == 200
            assert "--resume" in launches[-1][1] and "--unlimited" in launches[-1][1]
            assert not training.save_request_path(folder / "training.control").exists()
            assert not (folder / training.SAVE_PROGRESS_FILE).exists()
            detail = (await client.get(route)).json()
            assert detail["save_progress"] is None and detail["final_evaluation"] is None

    asyncio.run(check())
