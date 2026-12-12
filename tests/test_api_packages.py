import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import httpx
import pytest
import torch
from safetensors.torch import load, save

from neurorsa.artifact import WEIGHTS_FILE, export_model, load_package
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.runtime import Runtime, configure_device
from neurorsa.server import MAX_BODY_BYTES, create_app


OPERANDS = {"a": None, "b": None, "c": "143"}


@asynccontextmanager
async def client_for(app):
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client


def alter_weights(path: Path, destination: Path) -> None:
    with ZipFile(path) as source, ZipFile(destination, "w") as target:
        for name in source.namelist():
            raw = source.read(name)
            if name == WEIGHTS_FILE:
                tensors = load(raw)
                tensors["classifier.bias"] += 1
                raw = save(tensors)
            target.writestr(name, raw)


def test_model_integrity_and_api_lifecycle(tmp_path):
    device = configure_device("cpu")
    model = NeuroRSA(ModelConfig(hidden=8, heads=2, blocks=1, loops=2))
    package = tmp_path / "good.nrsa"
    altered = tmp_path / "altered.nrsa"
    export_model(package, model, {"run_id": "test-run"}, {})
    alter_weights(package, altered)
    with pytest.raises(ValueError, match="SHA-256"):
        load_package(altered, device, allow_legacy=False)

    async def check():
        app = create_app(model_root=tmp_path, device=device, admin_key="local-test")
        headers = {"X-API-Key": "local-test"}
        async with client_for(app) as client:
            unloaded = await client.get("/health")
            assert unloaded.status_code == 503 and unloaded.json()["status"] == "error"
            unavailable = await client.post("/v1/solve", json=OPERANDS)
            assert unavailable.status_code == 503 and unavailable.json()["status"] == "error"
            assert (await client.post("/v1/models/load", json={"path": package.name})).status_code == 403
            ready = await client.post("/v1/models/load", json={"path": package.name}, headers=headers)
            assert ready.status_code == 200 and ready.json()["weight_integrity_verified"]
            checksum = ready.json()["package_sha256"]
            assert (await client.get("/health")).json()["status"] == "ready"
            for path in (altered.name, "../elsewhere.nrsa"):
                assert (await client.post("/v1/models/load", json={"path": path}, headers=headers)).status_code == 422
                assert (await client.get("/v1/models")).json()["data"][0]["package_sha256"] == checksum
            assert (await client.post("/v1/inspect", json=OPERANDS, headers=headers)).status_code == 403
            malformed = await client.post("/v1/solve", content="{", headers={"Content-Type": "application/json"})
            assert malformed.status_code == 422 and malformed.json()["status"] == "invalid_request"
            oversized = await client.post("/v1/solve", content=b" " * (MAX_BODY_BYTES + 1))
            assert oversized.status_code == 413 and oversized.json()["status"] == "invalid_request"
            large = "9" * 600
            unsupported = (await client.post("/v1/solve", json=OPERANDS | {"c": large})).json()
            assert unsupported["status"] == "unsupported" and unsupported["c"] == large
            assert (await client.post("/v1/models/unload", json={}, headers=headers)).json()["status"] == "unloaded"
            assert (await client.get("/v1/models")).json() == {"data": []}

    asyncio.run(check())


def test_model_checks_version_and_shape_after_hash_validation(tmp_path):
    device = configure_device("cpu")
    package = tmp_path / "good.nrsa"
    export_model(package, NeuroRSA(ModelConfig(hidden=8, heads=2, blocks=1, loops=2)), {}, {})
    with ZipFile(package) as archive:
        original = {name: archive.read(name) for name in archive.namelist()}
    bad = tmp_path / "bad.nrsa"
    manifest = json.loads(original["manifest.json"])
    with ZipFile(bad, "w") as target:
        for name, raw in (original | {"manifest.json": json.dumps(manifest | {"architecture_version": 999})}).items():
            target.writestr(name, raw)
    with pytest.raises(ValueError, match="manifest"):
        load_package(bad, device, allow_legacy=False)

    tensors = load(original[WEIGHTS_FILE])
    tensors["classifier.bias"] = tensors["classifier.bias"][:1].clone()
    weights = save(tensors)
    updated = original | {WEIGHTS_FILE: weights, "manifest.json": json.dumps(
        manifest | {"weights_sha256": sha256(weights).hexdigest()})}
    with ZipFile(bad, "w") as target:
        for name, raw in updated.items():
            target.writestr(name, raw)
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_package(bad, device, allow_legacy=False)


def test_timeout_retains_slot_until_running_inference_exits():
    started = Event()
    released = Event()

    class SlowModel(torch.nn.Module):
        def forward(self, tokens):
            started.set()
            released.wait(timeout=5)
            return torch.zeros(1, 2), torch.zeros(1, tokens.shape[1], 2)

    async def check():
        app = create_app(Runtime(SlowModel(), configure_device("cpu")), timeout=0.1, queue_capacity=0)
        async with client_for(app) as client:
            try:
                response = await client.post("/v1/solve", json=OPERANDS)
                assert started.is_set()
                assert response.status_code == 504 and response.json()["status"] == "error"
                full = await client.post("/v1/solve", json=OPERANDS)
                assert full.status_code == 503 and full.json()["status"] == "error"
            finally:
                released.set()

    asyncio.run(check())
