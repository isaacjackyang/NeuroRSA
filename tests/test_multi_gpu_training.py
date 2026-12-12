import json
import os
from time import monotonic
from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException

from neurorsa.artifact import load_package, run_package
from neurorsa import training
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.runtime import configure_device
from neurorsa.studio import ResumeRequest, Studio, StudioTrainingRequest, read_progress
from neurorsa.training import TrainingConfig, block_partition, memory_partition, train, training_device_names


def test_studio_lists_windows_gpu_order_with_vram_matched_by_uuid(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    uuids = ["first", "second", "unreported"]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(
        name="Same GPU model", uuid=uuids[index], total_memory=16 * 1024**3))
    monkeypatch.setattr("neurorsa.studio.task_manager_gpu_order", lambda: {
        (2, 0, 0): 0, (10, 0, 1): 1, (66, 0, 0): 2,
    })
    monkeypatch.setattr("neurorsa.studio.gpu_telemetry", lambda: [
        {"index": 8, "gpu_id": "GPU-second", "pci_bus_id": "00000000:0A:00.1",
         "vram_used_mib": 112, "vram_total_mib": 16311},
        {"index": 4, "gpu_id": "GPU-first", "pci_bus_id": "00000000:42:00.0",
         "vram_used_mib": 4060, "vram_total_mib": 16303},
    ])
    studio = Studio(tmp_path / "runs", torch.device("cpu"), dataset_root=tmp_path / "datasets",
                    model_root=tmp_path / "models")
    cpu, second, first, unreported = studio.session()["devices"]
    assert cpu == {"id": "cpu", "label": "CPU"}
    assert (first["id"], first["vram_used_mib"], first["vram_total_mib"]) == ("cuda:0", 4060, 16303)
    assert (second["id"], second["vram_used_mib"], second["vram_total_mib"]) == ("cuda:1", 112, 16311)
    assert (second["task_manager_index"], first["task_manager_index"]) == (1, 2)
    assert unreported["vram_used_mib"] is None and unreported["vram_total_mib"] == 16384
    assert unreported["task_manager_index"] is None
    studio._telemetry = (monotonic(), [])
    assert [(card["id"], card.get("task_manager_index"), card.get("vram_used_mib"))
            for card in studio.session()["devices"]] == [
                ("cpu", None, None), ("cuda:1", 1, None), ("cuda:0", 2, None), ("cuda:2", None, None),
            ]


def test_studio_validates_and_reuses_multi_gpu_placement(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    studio = Studio(tmp_path, torch.device("cpu"))
    studio.devices += [{"id": f"cuda:{index}", "label": "GPU"} for index in (1, 2, 3)]
    launches = []

    def capture(directory, metadata, *, resume):
        launches.append((directory, metadata["training"], resume))

    monkeypatch.setattr(studio, "_launch", capture)
    for device, partition in (("cuda:1,cuda:1", None), ("cuda:1,cuda:4", None), ("cuda:1,cuda:2", "2,3")):
        with pytest.raises(HTTPException) as error:
            studio.start(StudioTrainingRequest(device=device, blocks=4, blocks_per_device=partition))
        assert error.value.status_code == 422
    assert not launches
    assert block_partition(128, 3, None) == (43, 43, 42)
    studio.start(StudioTrainingRequest(device="cuda:1,cpu,cuda:2", blocks=1, offload_activations=True))
    assert launches[-1][1]["device"] == "cuda:1,cpu,cuda:2"

    studio.start(StudioTrainingRequest(device="cuda:1, cuda:2,cuda:3", blocks=4, blocks_per_device="2,1,1"))
    directory, settings, resume = launches[-1]
    assert (settings["device"], settings["blocks_per_device"], resume) == ("cuda:1,cuda:2,cuda:3", "2,1,1", False)

    monkeypatch.setattr(studio, "_summary", lambda _: {"can_resume": True})
    monkeypatch.setattr(studio, "_checkpoint", lambda _: {
        "architecture": {"blocks": 4}, "training": {"precision": "q4"}, "step": 1, "previous_target": 4,
        "device": settings["device"], "blocks_per_device": settings["blocks_per_device"],
    })
    studio.resume(directory.name, ResumeRequest())
    _, resumed, resume = launches[-1]
    assert (resumed["device"], resumed["blocks_per_device"], resume) == (settings["device"], "2,1,1", True)


def test_automatic_placement_uses_ram_when_vram_is_tight(monkeypatch):
    model = NeuroRSA(ModelConfig(hidden=128, heads=4, blocks=8, loops=2))
    devices = tuple(map(torch.device, ("cuda:0", "cpu", "cuda:1")))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda gpu: ((260 if gpu.index == 0 else 0) * 1024**2, 16 * 1024**3))
    counts = memory_partition(model, devices, batch_size=1, offload_activations=True)
    assert counts[0] > 0 and counts[1] > 0 and counts[2] == 0
    assert sum(counts) == model.config.blocks


def test_cuda_oom_retries_from_checkpoint_and_rewinds_live_log(tmp_path, monkeypatch):
    attempts = []

    def fail_twice(config, settings, device, *, output, recovery_mode, resume, **kwargs):
        attempts.append((recovery_mode, resume, kwargs["initial_package"]))
        if recovery_mode is None:
            (output / "checkpoint.pt").touch()
            raise RuntimeError("CUDA error: out of memory")
        if recovery_mode == "hybrid":
            raise torch.cuda.OutOfMemoryError("test CUDA allocation failure")
        return {"ok": True}

    monkeypatch.setattr(training, "train_in_directory", fail_twice)
    monkeypatch.setattr(training, "release_cuda_memory", lambda: None)
    source = tmp_path / "source.nrsa"
    result = train(ModelConfig(), TrainingConfig(42, 2, 0.001), torch.device("cuda:0"), output=tmp_path,
                   steps=10, resume=False, initial_package=source)
    assert result == {"ok": True}
    assert attempts == [(None, False, source), ("hybrid", True, None), ("cpu", True, None)]

    path = tmp_path / "progress.log"
    records = [{"step": step, "numeric_loss": 0, "classification_loss": 0} for step in (1, 2, 3)]
    path.write_text("\n".join(map(json.dumps, [*records, {"event": "memory_recovery", "step": 1}, records[1]])), encoding="utf-8")
    assert [point["step"] for point in read_progress(path)[0]] == [1, 2]


@pytest.mark.skipif(not os.environ.get("NEURORSA_TEST_HYBRID_GPU"), reason="select a CUDA card explicitly")
@pytest.mark.parametrize("precision", ("q4", "bf16"))
def test_mixed_cpu_cuda_can_resume_after_real_step_and_injected_oom(tmp_path, monkeypatch, precision):
    gpu = configure_device(os.environ["NEURORSA_TEST_HYBRID_GPU"])
    cpu = configure_device("cpu")
    source = tmp_path / "sample.csv"
    source.write_text("a,b,c\n5,7,35\n11,13,143\n17,19,323\n", encoding="utf-8")
    settings = TrainingConfig(42, 2, 0.001, validation_every=1, precision=precision, dataset=str(source), eval_relations=1)
    config = ModelConfig(hidden=32, heads=4, blocks=2, loops=2)
    run = tmp_path / "run"
    train(config, settings, cpu, output=run, steps=1, resume=False, extra_devices=(gpu,),
          blocks_per_device="1,1", offload_activations=True)
    first = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert first["environment"]["blocks_per_device"] == {"cpu": 1, str(gpu): 1}
    assert first["environment"]["activation_offload_active"]
    train(config, settings, gpu, output=run, steps=2, resume=True, extra_devices=(cpu,), blocks_per_device="1,1")
    second = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert second["step"] == 2 and second["environment"]["activation_offload_active"]
    assert not torch.equal(first["model"]["blocks.0.qkv.weight"], second["model"]["blocks.0.qkv.weight"])

    evaluate = training.evaluate

    def cuda_oom(model, data, device, *args, **kwargs):
        if device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("test CUDA evaluation allocation")
        return evaluate(model, data, device, *args, **kwargs)

    monkeypatch.setattr(training, "evaluate", cuda_oom)
    train(config, settings, gpu, output=run, steps=3, resume=True)
    final = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert final["step"] == 3 and [record["step"] for record in final["history"]] == [1, 2, 3]
    assert final["environment"]["blocks_per_device"] == {"cpu": 2}
    assert final["environment"]["memory_recovery"] == "cpu"
    assert final["environment"]["recovery_step"] == 2
    assert final["environment"]["effective_precision"] == ("q4" if precision == "q4" else "fp32")
    model, _ = load_package(run_package(run), cpu, allow_legacy=False)
    assert model.config == config


@pytest.mark.skipif(not os.environ.get("NEURORSA_TEST_GPU_IDS"), reason="select available CUDA cards explicitly")
@pytest.mark.parametrize("precision", ("q4", "bf16"))
def test_split_cuda_training_saves_reloads_and_resumes(tmp_path, precision):
    names = training_device_names(os.environ["NEURORSA_TEST_GPU_IDS"])
    primary, *others = map(configure_device, names)
    assert others
    source = tmp_path / "sample.csv"
    source.write_text("a,b,c\n5,7,35\n11,13,143\n17,19,323\n", encoding="utf-8")
    settings = TrainingConfig(42, 2, 0.001, validation_every=1, precision=precision, dataset=str(source),
                              eval_relations=1, sampling="adaptive")
    config = ModelConfig(hidden=32, heads=4, blocks=len(names), loops=2)
    run = tmp_path / "run"
    train(config, settings, primary, output=run, steps=1, resume=False, extra_devices=tuple(others))
    first = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    train(config, settings, primary, output=run, steps=2, resume=True, extra_devices=tuple(reversed(others)))
    last = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert last["step"] == 2 and last["samples_drawn"] == 4
    assert last["adaptive_sampling"] == first["adaptive_sampling"]
    assert set(last["environment"]["blocks_per_device"]) == set(names)
    for index in range(config.blocks):
        name = f"blocks.{index}.qkv.weight"
        assert not torch.equal(first["model"][name], last["model"][name])
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["run"]["peak_vram_by_device_mib"]) == set(names)
    model, manifest = load_package(run_package(run), torch.device("cpu"), allow_legacy=False)
    assert model.config == config
    if precision == "q4":
        assert manifest["weight_quantization"]["bits"] == 4
