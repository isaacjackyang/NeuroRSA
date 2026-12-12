import asyncio
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import httpx
import pytest
import torch
from fastapi import FastAPI

from neurorsa.artifact import export_model, load_package
from neurorsa.dataset_store import json_hash
from neurorsa.domain import MODULUS_PROFILES, capacity_exceeded, parse_values
from neurorsa.encoding import MASK, decode, encode
from neurorsa.external_data import (ensure_external_dataset, load_relations, partition_relations, source_format_supported,
                                   source_rows)
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.runtime import Runtime, configure_device
from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio
from neurorsa.training import TrainingConfig, initialize_model, train


@pytest.mark.parametrize("bits", MODULUS_PROFILES[1:])
def test_rsa_profile_round_trips_full_width_without_truncating(bits):
    config = ModelConfig(hidden=8, heads=1, modulus_bits=bits)
    a, b, c = parse_values(str((1 << (bits // 2)) - 1), "3", str((1 << bits) - 1))
    tokens = encode((a, b, c), config.widths)
    assert len(tokens) == 2 * bits + 1
    assert decode(tokens, config.widths) == (a, b, c)
    assert encode((None, None, c), config.widths)[1:bits + 1] == [MASK] * bits
    assert capacity_exceeded((None, None, 1 << bits), config.widths)


def test_4096_package_and_runtime_report_the_selected_profile(tmp_path):
    config = ModelConfig(hidden=8, heads=1, blocks=1, loops=1, modulus_bits=4096)
    path = tmp_path / "model.nrsa"
    export_model(path, NeuroRSA(config), {}, {})
    model, manifest = load_package(path, torch.device("cpu"), allow_legacy=False)
    assert manifest["width_limits"] == [2048, 2048, 4096] and manifest["encoder_version"] == 2
    assert model.position_ids.numel() == 8193
    runtime = Runtime(model, torch.device("cpu"), manifest)
    a, b = (1 << 61) - 1, (1 << 127) - 1
    result = runtime.solve((a, b, a * b))
    assert result.status == "RSA" and result.verification_level == "probable_prime"
    assert runtime.solve((a, b, a * b + 2)).status == "not RSA"


def test_crOCS_zip_and_frozen_external_data_use_disjoint_factor_groups(tmp_path):
    source = tmp_path / "source.zip"
    relations = [(5, 7), (5, 11), (13, 17), (19, 23), (29, 31)]
    with ZipFile(source, "w") as archive:
        rows = ["id;n;e;p;q;d;t"]
        for index, (a, b) in enumerate(relations):
            rows.append(f"{index};{a*b:x};10001;{a:x};{b:x};0;0")
        archive.writestr("fixtures/chunk.csv", "\n".join(rows))
    widths = (512, 512, 1024)
    rows = load_relations(source, widths)
    partitions = partition_relations(rows, 42)
    assert sum(map(len, partitions.values())) == len(relations)
    assert sum(any(a == 5 for a, b, c in split) for split in partitions.values()) == 1

    frozen = tmp_path / "frozen"
    datasets, manifest = ensure_external_dataset(frozen, source, widths, 42, resume=False)
    assert datasets["train"].batch(torch.tensor([0, 1]))[0].shape == (2, 2049)
    source.unlink()
    assert ensure_external_dataset(frozen, source, widths, 42, resume=True)[1] == manifest
    with (frozen / "test.abc.jsonl").open("ab") as stream:
        stream.write(b'["37","41","1517"]\n')
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_external_dataset(frozen, source, widths, 42, resume=True)


def test_external_training_resume_reuses_frozen_data_without_original_source(tmp_path):
    source = tmp_path / "abc.jsonl"
    source.write_text("\n".join(json.dumps({"a": str(a), "b": str(b), "c": str(a*b)})
                               for a, b in ((5, 7), (11, 13), (17, 19))), encoding="utf-8")
    config = ModelConfig(hidden=8, heads=1, blocks=1, loops=1, modulus_bits=1024)
    settings = TrainingConfig(42, 1, .0003, dataset=str(source), eval_relations=1)
    run = tmp_path / "run"
    device = configure_device("cpu")
    train(config, settings, device, output=run, steps=1, resume=False)
    source.unlink()
    report = train(config, settings, device, output=run, steps=2, resume=True)
    assert report["test"]["evaluation_scope"] == {"relations": 1, "available_relations": 1}
    checkpoint = torch.load(run / "checkpoint.pt", weights_only=True)
    assert checkpoint["step"] == 2 and checkpoint["configuration"]["training"]["dataset"] == str(source)


def test_q4_checkpoint_can_continue_at_2048_bits_with_its_adamw_state(tmp_path):
    short = tmp_path / "short.jsonl"
    wide = tmp_path / "wide.jsonl"
    for path, relations in [(short, [(5, 7), (11, 13), (17, 19)]),
                            (wide, [(65537, 65539), (65543, 65551), (65557, 65563)])]:
        path.write_text("".join(json.dumps({"a": a, "b": b, "c": a * b}) + "\n" for a, b in relations),
                        encoding="utf-8")
    config = ModelConfig(hidden=8, heads=1, blocks=1, loops=1)
    target = replace(config, modulus_bits=2048)
    settings = TrainingConfig(42, 1, 0.0003, dataset=str(short), eval_relations=1, precision="q4")
    device = configure_device("cpu")
    origin = tmp_path / "origin"
    train(config, settings, device, output=origin, steps=1, resume=False)
    checkpoint_path = origin / "checkpoint.pt"
    original_bytes = checkpoint_path.read_bytes()
    original = torch.load(checkpoint_path, weights_only=True)

    model = initialize_model(config, config, original["model"], 4).eval()
    expanded = initialize_model(target, config, original["model"], 4).eval()
    tokens = torch.tensor([encode((None, None, 35), config.widths)])
    with torch.inference_mode():
        for previous, imported in zip(model(tokens), expanded(tokens, widths=config.widths), strict=True):
            torch.testing.assert_close(previous, imported, rtol=0, atol=0)

    run = tmp_path / "expanded"
    train(target, replace(settings, dataset=str(wide)), device, output=run, steps=1, resume=False,
          initial_checkpoint=checkpoint_path)
    updated = torch.load(run / "checkpoint.pt", weights_only=True)
    assert updated["step"] == 1
    assert updated["initialization"]["source_modulus_bits"] == 16
    assert updated["initialization"]["target_modulus_bits"] == 2048
    assert updated["initialization"]["optimizer_restored"]
    assert updated["dataset_sha256"] != original["dataset_sha256"]
    for name, index in zip(model.state_dict(), updated["optimizer"]["param_groups"][0]["params"], strict=True):
        moments = updated["optimizer"]["state"][index]
        assert moments["step"].item() == 2 and moments["exp_avg"].shape == updated["model"][name].shape
    assert checkpoint_path.read_bytes() == original_bytes


def test_studio_trains_reshaped_checkpoint_with_fresh_optimizer(tmp_path, monkeypatch):
    config = ModelConfig(hidden=8, heads=2, blocks=1, loops=1)
    dataset = tmp_path / "small.csv"
    dataset.write_text("a,b,c\n5,7,35\n11,13,143\n17,19,323\n", encoding="utf-8")
    settings = TrainingConfig(42, 1, 0.0003, dataset=str(dataset), eval_relations=1, precision="q4")
    runs = tmp_path / "runs"
    origin = runs / "origin"
    train(config, settings, configure_device("cpu"), output=origin, steps=1, resume=False)
    source = origin / "checkpoint.pt"
    before = source.read_bytes()
    studio = Studio(runs, torch.device("cpu"), dataset_root=tmp_path, model_root=tmp_path / "models")
    app = FastAPI()
    mount_studio(app, studio)
    launches = []
    monkeypatch.setattr(studio, "_spawn", lambda _record, _meta, args, **_options: launches.append(args))

    async def start():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await client.post("/studio/api/runs", json={
                "checkpoint_run_id": "origin", "device": "cpu", "precision": "q4",
                "steps": 1, "eval_relations": 1, "batch_size": 1, "dataset": dataset.name,
                "manual_model_shape": {"hidden": 10, "heads": 2, "blocks": 2, "ffn_hidden": 24},
            })
            assert response.status_code == 201, response.text
            return response.json()["id"]

    run_id = asyncio.run(start())
    assert "--reshape-initial-weights" in launches[0]
    completed = subprocess.run(launches[0], capture_output=True, text=True, encoding="utf-8", timeout=45)
    assert completed.returncode == 0, completed.stderr
    changed = torch.load(runs / run_id / "checkpoint.pt", weights_only=True)
    assert changed["configuration"]["architecture"] == replace(config, hidden=10, blocks=2, ffn_hidden=24).as_dict()
    assert changed["initialization"]["step"] == 1
    assert not changed["initialization"]["optimizer_restored"]
    assert source.read_bytes() == before


def test_studio_lists_local_data_and_passes_profile_to_trainer(tmp_path, monkeypatch):
    source = tmp_path / "dataset" / "abc-4096.jsonl"
    source.parent.mkdir()
    source.touch()
    studio = Studio(tmp_path / "runs", torch.device("cpu"), dataset_root=source.parent)
    origin = studio.runs / "origin"
    origin.mkdir()
    config = ModelConfig(hidden=16, heads=2, blocks=1, loops=1)
    settings = TrainingConfig(42, 1, 0.0003, precision="q4")
    configuration = {"architecture": asdict(config), "training": asdict(settings)}
    torch.save({"format_version": 2, "configuration": configuration,
                "configuration_sha256": json_hash(configuration), "step": 2}, origin / "checkpoint.pt")
    export_model(origin / "NeuroRSA-Base.nrsa", NeuroRSA(config), {}, {})
    payloads = []
    monkeypatch.setattr(studio, "_launch", lambda folder, metadata, resume: payloads.append(metadata))
    app = create_app()
    mount_studio(app, studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            session = (await client.get("/studio/api/session")).json()
            assert session["dataset_files"] == [source.name] and session["modulus_profiles"][-1] == 4096
            assert "capacity_transfer" in session["capabilities"]
            route = "/studio/api/runs"
            assert (await client.post(route, json={"modulus_bits": 4096})).status_code == 422
            assert (await client.post(route, json={"dataset": "../abc.jsonl", "modulus_bits": 4096})).status_code == 422
            response = await client.post(route, json={"dataset": source.name, "modulus_bits": 4096, "batch_size": 1,
                                                      "device": "cpu", "precision": "fp32"})
            assert response.status_code == 201
            assert Path(payloads[0]["training"]["dataset"]) == source and payloads[0]["training"]["modulus_bits"] == 4096
            model_id = next(model["id"] for model in session["models"] if model["run_id"] == origin.name)
            for selected, key in [({"checkpoint_run_id": "origin"}, "initial_checkpoint"),
                                  ({"model_id": model_id}, "initial_package")]:
                payload = selected | {"target_modulus_bits": 2048, "device": "cpu", "precision": "q4"}
                assert (await client.post(route, json=payload)).status_code == 422
                response = await client.post(route, json=payload | {"dataset": source.name})
                assert response.status_code == 201
                assert Path(payloads[-1][key]).parent == origin
                assert payloads[-1]["training"]["modulus_bits"] == 2048 and payloads[-1]["training"]["hidden"] == 16

    asyncio.run(check())


def test_studio_hides_non_factor_datasets_from_the_dataset_menu(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "abc.jsonl").write_text('{"a":3,"b":7,"c":21}\n', encoding="utf-8")
    (root / "abc.csv").write_text("a,b,c\n5,7,35\n11,13,143\n", encoding="utf-8")
    (root / "labeled.jsonl").write_text(json.dumps({"input": {"a": None, "b": None, "c": "14"}, "label": "RSA",
                                                   "target": {"a": "2", "b": "7", "c": "14"},
                                                   "task": "factor"}) + "\n", encoding="utf-8")
    (root / "arithmetic.jsonl").write_text('{"op":"add","a":1,"b":2,"c":3}\n', encoding="utf-8")
    (root / "op.csv").write_text("op,a,b,c\nadd,1,2,3\n", encoding="utf-8")
    studio = Studio(tmp_path / "runs", torch.device("cpu"), dataset_root=root)
    app = create_app()
    mount_studio(app, studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            session = (await client.get("/studio/api/session")).json()
            assert session["dataset_files"] == ["abc.csv", "abc.jsonl"]
            for hidden in ("labeled.jsonl", "arithmetic.jsonl", "op.csv"):
                response = await client.post("/studio/api/runs",
                                             json={"dataset": hidden, "modulus_bits": 16, "device": "cpu",
                                                   "precision": "fp32"})
                assert response.status_code == 422 and "不是 RSA 因數資料" in response.json()["detail"]

    asyncio.run(check())


def test_jsonl_row_errors_name_the_missing_field_in_readable_text(tmp_path):
    cases = [
        (json.dumps({"input": {"a": None}, "target": {"a": "2"}, "label": "RSA"}), "找不到 a 欄位", "target 裡層"),
        ('{"A":3,"B":7,"C":21}', "找不到 a 欄位", "大寫欄位"),
        ('[1,2,3]', "這行不是物件", None),
        ('{"a":3,"b":7,"c":20}', "expected distinct odd factors", "A × B = C"),
        ("not json", "這行不是合法 JSON", None),
    ]
    for row, *fragments in cases:
        source = tmp_path / "train.jsonl"
        source.write_text(row + "\n", encoding="utf-8")
        with source.open(encoding="utf-8") as stream:
            with pytest.raises(ValueError) as captured:
                list(source_rows(stream, source.name, (8, 8, 16)))
        message = str(captured.value)
        assert message.startswith("train.jsonl:1: "), message
        for fragment in filter(None, fragments):
            assert fragment in message, message


def test_source_format_probe_keeps_unknown_and_empty_files_visible(tmp_path):
    assert source_format_supported(tmp_path / "empty.jsonl") is True
    (tmp_path / "empty.jsonl").write_text("\n\n", encoding="utf-8")
    assert source_format_supported(tmp_path / "empty.jsonl") is True
    (tmp_path / "partial.jsonl").write_text('{"a":3,"b":7}\n', encoding="utf-8")
    assert source_format_supported(tmp_path / "partial.jsonl") is True
    (tmp_path / "crocs.csv").write_text("id,n,e,p,q,d,t\n1,3F,10001,5,11,1,2\n", encoding="utf-8")
    assert source_format_supported(tmp_path / "crocs.csv") is True
    (tmp_path / "archive.zip").write_bytes(b"not a zip yet")
    assert source_format_supported(tmp_path / "archive.zip") is True
