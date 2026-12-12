import asyncio
from hashlib import sha256
import json
from zipfile import ZipFile

import httpx
import pytest
from safetensors.torch import load, save
import torch

from neurorsa.artifact import MODEL_NAME, Q4_STORAGE, WEIGHTS_FILE, export_model, load_package, run_package
from neurorsa.dataset_store import write_json
from neurorsa.encoding import encode
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.quantization import QUANTIZED_LAYERS, QUANTIZED_PRECISIONS, fake_quantize, project_weight
from neurorsa.runtime import configure_device
from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio
from neurorsa.training import TrainingConfig, train


@pytest.mark.parametrize("bits", QUANTIZED_PRECISIONS.values())
def test_weight_quantization_fills_the_grid_and_updates_master_weights(bits):
    row = torch.linspace(-1, 1, 1025)
    master = torch.stack((row, row * 2, torch.zeros_like(row))).requires_grad_()
    weights = fake_quantize(master, bits)
    assert len(weights[0].unique()) == 1 << bits
    assert torch.equal(weights[1], weights[0] * 2)
    assert weights[2].count_nonzero() == 0
    weights.sum().backward()
    assert torch.equal(master.grad, torch.ones_like(master))


def test_q3_training_checkpoint_and_export_keep_their_respective_weights(tmp_path):
    device = configure_device("cpu")
    source = tmp_path / "sample.csv"
    source.write_text("a,b,c\n5,7,35\n11,13,143\n17,19,323\n", encoding="utf-8")
    settings = TrainingConfig(1, 1, 0.001, precision="q3", dataset=str(source), eval_relations=1)
    config = ModelConfig(hidden=8, heads=1, blocks=1, loops=1)
    run = tmp_path / "q3-run"
    train(config, settings, device, output=run, steps=1, resume=False)
    first = run_package(run)
    train(config, settings, device, output=run, steps=2, resume=True)
    checkpoint = torch.load(run / "checkpoint.pt", weights_only=True)
    assert checkpoint["step"] == 2 and checkpoint["configuration"]["training"]["precision"] == "q3"
    latest = run_package(run)
    assert first.is_file() and latest != first

    frozen, manifest = load_package(latest, device, allow_legacy=False)
    assert manifest["weight_quantization"] == {"bits": 3, "scheme": "per_row_v1"}
    weight = checkpoint["model"]["blocks.0.qkv.weight"]
    frozen_weight = frozen.blocks[0].qkv.weight
    assert not torch.equal(weight, frozen_weight)
    assert torch.equal(project_weight(weight, 3), frozen_weight)
    original = NeuroRSA(config, weight_bits=3).eval()
    original.load_state_dict(checkpoint["model"])
    tokens = torch.tensor([encode((5, 7, None))])
    with torch.inference_mode():
        for expected, actual in zip(original(tokens), frozen(tokens)):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_q4_package_packs_odd_matrix_width_and_loads_legacy_float_storage(tmp_path):
    device = configure_device("cpu")
    model = NeuroRSA(ModelConfig(hidden=17, heads=1, blocks=1, loops=2, loop_gate_indices=(1,)),
                     weight_bits=4).eval()
    with torch.no_grad():
        model.tokens.weight[0].zero_()
        model.extra_loops["1"].fill_(0.25)
    package = tmp_path / "packed.nrsa"
    export_model(package, model, {}, {})
    with ZipFile(package) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    packed = load(entries[WEIGHTS_FILE])
    assert packed["tokens.weight.codes"].dtype == torch.uint8
    assert packed["tokens.weight.codes"].shape == (model.tokens.num_embeddings, 9)
    assert not (packed["tokens.weight.codes"][:, -1] >> 4).any()
    restored, manifest = load_package(package, device, allow_legacy=False)
    assert manifest["weight_quantization"]["storage"] == Q4_STORAGE
    assert manifest["architecture_version"] == 6
    state = model.state_dict()
    for name, layer in model.named_modules():
        if isinstance(layer, QUANTIZED_LAYERS):
            state[f"{name}.weight"] = project_weight(layer.weight, 4)
    assert len(entries[WEIGHTS_FILE]) < len(save(state))
    tokens = torch.tensor([encode((5, 7, None))])
    with torch.inference_mode():
        for expected, actual in zip(model(tokens), restored(tokens), strict=True):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    legacy = tmp_path / "unpacked.nrsa"
    entries[WEIGHTS_FILE] = save(state)
    metadata = json.loads(entries["manifest.json"])
    del metadata["weight_quantization"]["storage"]
    metadata["weights_sha256"] = sha256(entries[WEIGHTS_FILE]).hexdigest()
    entries["manifest.json"] = json.dumps(metadata)
    with ZipFile(legacy, "w") as archive:
        for name, contents in entries.items():
            archive.writestr(name, contents)
    previous, _ = load_package(legacy, device, allow_legacy=False)
    for name, weight in previous.state_dict().items():
        torch.testing.assert_close(weight, restored.state_dict()[name], rtol=0, atol=0)


def test_studio_catalog_chooses_independent_exports_and_imported_models(tmp_path):
    device = configure_device("cpu")
    run = tmp_path / "runs" / "example"
    models = tmp_path / "models"
    initial = run / f"{MODEL_NAME}.nrsa"
    newer = run / f"{MODEL_NAME}-step-20-1234abcd.nrsa"
    older_config = ModelConfig(hidden=8, heads=1, blocks=1, loops=1, kind="standard")
    new_config = ModelConfig(hidden=4, heads=1, blocks=1, loops=2, kind="looped")
    export_model(initial, NeuroRSA(older_config), {"step": 10}, {})
    export_model(newer, NeuroRSA(new_config, weight_bits=5), {"step": 20}, {})
    export_model(models / "local.nrsa", NeuroRSA(older_config), {}, {})
    (models / "broken.nrsa").write_text("invalid", encoding="utf-8")
    write_json(run / "metrics.json", {"run": {"package": newer.name}})
    studio = Studio(run.parent, device, model_root=models)
    app = create_app()
    mount_studio(app, studio)

    async def verify():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            session = (await client.get("/studio/api/session")).json()
            assert session["precisions"][-7:] == list(QUANTIZED_PRECISIONS)
            records = {entry["file"]: entry for entry in session["models"]}
            assert records.keys() == {initial.name, newer.name, "local.nrsa"}
            assert not records[initial.name]["latest"] and records[initial.name]["step"] == 10
            assert records[newer.name]["latest"] and records[newer.name]["precision"] == "q5"
            assert studio.load_model(records[initial.name]["id"]).model.config == older_config
            assert studio.load_model(records[newer.name]["id"]).model.config == new_config
            url = f"/studio/api/models/{records['local.nrsa']['id']}/solve"
            payload = {"a": "5", "b": "7", "c": "35"}
            result = await client.post(url, json=payload)
            assert result.status_code == 200 and result.json()["status"] == "RSA"
            assert (await client.post("/studio/api/models/missing/solve", json=payload)).status_code == 404
            assert (await client.post("/studio/api/runs", json={"precision": "q7"})).status_code == 422

    asyncio.run(verify())
