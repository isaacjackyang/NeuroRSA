"""Studio device defaults and maintenance operations on disposable experiment directories."""
from pathlib import Path

import pytest
import torch
from fastapi import HTTPException
from filelock import FileLock

from neurorsa.curriculum import CourseTrainer
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.runtime import Runtime
from neurorsa.studio import ARCHIVE_METADATA, PACKAGE, Studio, StudioTrainingRequest, shape_info, write_json


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("neurorsa.studio.gpu_telemetry", list)
    return Studio(tmp_path / "runs", torch.device("cpu"), model_root=tmp_path / "models",
                  dataset_root=tmp_path / "datasets")


def make_run(studio, name):
    folder = studio.runs / name
    folder.mkdir()
    write_json(folder / "studio.json", {"name": name, "exit_code": 0})
    return folder


def test_training_uses_session_defaults_and_respects_explicit_precision(studio, monkeypatch):
    launched = []
    monkeypatch.setattr(studio, "_launch", lambda folder, data, resume: launched.append(data["training"]))
    defaults = studio.session()["defaults"]
    assert (defaults["device"], defaults["precision"]) == ("cpu", "fp32")
    studio.start(StudioTrainingRequest())
    assert launched[0]["device"] == "cpu" and launched[0]["precision"] == "fp32"
    with pytest.raises(HTTPException) as error:
        studio.start(StudioTrainingRequest(precision="bf16"))
    assert error.value.status_code == 422 and len(launched) == 1
    studio.devices.append({"id": "cuda:0", "label": "GPU"})
    studio.device = torch.device("cuda")
    studio.start(StudioTrainingRequest())
    assert (launched[1]["device"], launched[1]["precision"]) == ("cuda:0", "bf16")
    studio.start(StudioTrainingRequest(device="cpu"))
    assert launched[2]["precision"] == "fp32"


def test_top_level_course_is_not_a_trial(studio):
    course = make_run(studio, "course")
    other = make_run(studio, "other")
    ids = studio.archive_runs(["course"])["archived"]
    assert not course.exists() and other.is_dir()
    assert studio.unarchive_runs(ids)["restored"] == ["course"]
    assert (course / "studio.json").is_file()


def test_unarchive_preflights_entire_batch_and_deduplicates(studio):
    a, b = (make_run(studio, name) for name in ("one", "two"))
    ids = studio.archive_runs([a.name, b.name])["archived"]
    b.write_text("occupied", encoding="utf-8")
    with pytest.raises(HTTPException) as error:
        studio.unarchive_runs(ids)
    assert error.value.status_code == 409
    assert not a.exists() and b.read_text(encoding="utf-8") == "occupied"
    assert len(studio.archived_entries()) == 2
    assert studio.unarchive_runs([ids[0], ids[0]])["restored"] == [a.name]


def test_unarchive_refuses_invalid_destination(studio, tmp_path):
    folder = make_run(studio, "one")
    key = studio.archive_runs([folder.name])["archived"][0]
    record = studio.runs / ".studio-archive" / key / ARCHIVE_METADATA
    write_json(record, {"original": str(tmp_path / "one")})
    with pytest.raises(HTTPException) as error:
        studio.unarchive_runs([key])
    assert error.value.status_code == 422
    assert record.exists() and not (tmp_path / "one").exists()


def test_unarchive_rolls_back_if_second_move_fails(studio, monkeypatch):
    a, b = (make_run(studio, name) for name in ("one", "two"))
    ids = studio.archive_runs([a.name, b.name])["archived"]
    rename = Path.rename

    def fail_second(source, destination):
        if destination == b:
            raise OSError("busy")
        return rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_second)
    with pytest.raises(HTTPException) as error:
        studio.unarchive_runs(ids)
    assert error.value.status_code == 409
    assert not a.exists() and not b.exists()
    assert {entry["id"] for entry in studio.archived_entries()} == set(ids)


def test_model_and_parent_run_share_a_single_trash_destination(studio, monkeypatch):
    folder = make_run(studio, "course")
    (folder / PACKAGE).touch()
    monkeypatch.setattr("neurorsa.studio.package_summary", lambda path: {"parameters": 100})
    model_id = studio.session()["models"][0]["id"]
    selection = dict(ids=[model_id], run_ids=[folder.name], study_ids=[])
    preview = studio.maintain_family(**selection, delete=False)
    result = studio.maintain_family(**selection, delete=True, preview_id=preview["preview_id"])
    assert result["trash"][model_id] == result["trash"][folder.name]
    assert (studio.runs / ".studio-trash" / result["trash"][model_id] / PACKAGE).is_file()


def test_course_with_stale_progress_can_continue_in_memory(studio):
    folder = make_run(studio, "course")
    write_json(folder / "studio.json", {"launched_by": "cli-course"})
    write_json(folder / "metrics.json", {"run": {"step": 7, "status": "final_review_failed"}})
    with FileLock(folder / ".course.lock"):
        assert studio.control("course", "pause")["status"] == "pausing"
        assert (folder / "course.control").read_text() == "pause"
        assert not studio.session()["runs"][0]["archivable"]
        with pytest.raises(HTTPException):
            studio.archive_runs(["course"])
        assert studio.control("course", "continue")["status"] == "running"
        assert not (folder / "course.control").exists()
        with pytest.raises(HTTPException):
            studio.control("course", "continue")
        assert studio.control("course", "stop")["status"] == "stopping"
        assert not studio.session()["runs"][0]["deletable"]
    assert studio.session()["runs"][0]["status"] == "disconnected"


@pytest.mark.parametrize("action", ["cancel", "stop", None])
def test_pause_returns_the_waking_command(monkeypatch, action):
    commands = iter(["pause", action])
    monkeypatch.setattr("neurorsa.curriculum.sleep", lambda _: None)
    trainer = CourseTrainer.__new__(CourseTrainer)
    trainer._control_command = lambda: next(commands)
    assert trainer._pause() == action


def test_runtime_round_trips_slot_snapshots_and_old_shape_metadata():
    config = ModelConfig(hidden=16, heads=2, blocks=1, loops=3, state_slots=4)
    runtime = Runtime(NeuroRSA(config), torch.device("cpu"), {"package_sha256": "test"})
    values = (None, None, 143)
    original = runtime.inspect(values, snapshot_loop=1)
    snapshot = original["snapshot"]
    assert snapshot["shape"] == [1, 37, 16]
    context = next(row for row in shape_info(config.as_dict())["rows"] if row["name"] == "Context Length")
    assert context["value"] == "37 tokens"
    for shape in (snapshot["shape"], [1, 33, 16]):
        restored = runtime.inspect(values, restore={**snapshot, "shape": shape})
        assert restored["bit_logits"] == original["bit_logits"]
        assert restored["classification_logits"] == original["classification_logits"]
