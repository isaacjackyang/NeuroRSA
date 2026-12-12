"""停止訓練的三種獨立選項：halt（單純停止）／save_stop（停止＋存 Checkpoint）／stop（停止＋跑測驗集＋存）。

釘選語意：
- halt：步邊界立即離場，不寫 Checkpoint、不評測、不匯出；CLI exit 77、Studio 狀態 halted、不可續訓。
- save_stop：只寫可續訓 Checkpoint，跳過最終評測與匯出；exit 78、狀態 save_stopped 且可續訓。
- stop：維持原行為（Checkpoint＋最終評測＋.nrsa 匯出）；exit 0、狀態 stopped。
- 七級課程（cli-course）提交前不落盤權重，halt／save_stop 一律拒絕（422）。
"""
import asyncio
from pathlib import Path

import httpx
import pytest
import torch

from neurorsa.model import ModelConfig
from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio, write_json
from neurorsa.training import TrainingConfig, TrainingInterrupted, train


@pytest.fixture(scope="module")
def cpu():
    return torch.device("cpu")


def run_one_step(cpu, output: Path, command: str):
    """小模型跑一步，用控制檔指令停止；回傳 TrainingInterrupted 或 benchmark。"""
    control = output.parent / f"{output.name}.control"
    control.write_text(command, encoding="utf-8")
    config = ModelConfig(hidden=8, heads=2, blocks=1, loops=1)
    settings = TrainingConfig(seed=42, batch_size=8, learning_rate=0.0003)
    try:
        return train(config, settings, cpu, output=output, steps=None, resume=False, control=control)
    except TrainingInterrupted as exc:
        return exc


def test_halt_leaves_without_weights(cpu, tmp_path):
    output = tmp_path / "halt-run"
    result = run_one_step(cpu, output, "halt")
    assert isinstance(result, TrainingInterrupted) and result.state == "halted"
    assert result.step == 1
    assert not (output / "checkpoint.pt").exists(), "單純停止不得寫入 Checkpoint"
    assert not list(output.glob("*.nrsa")), "單純停止不得匯出模型"
    assert not (output / "final-evaluation.json").exists()
    assert not (output / "metrics.json").exists()
    assert not (tmp_path / "halt-run.control").exists(), "消耗掉的控制檔要清掉"


def test_save_stop_persists_checkpoint_without_evaluation(cpu, tmp_path):
    output = tmp_path / "save-stop-run"
    result = run_one_step(cpu, output, "save_stop")
    assert isinstance(result, TrainingInterrupted) and result.state == "save_stopped"
    checkpoint_path = output / "checkpoint.pt"
    assert checkpoint_path.is_file(), "停止＋存檔必須寫入 Checkpoint"
    persisted = torch.load(checkpoint_path, weights_only=True)
    assert persisted["step"] == 1
    assert not persisted.get("stop_requested"), "save_stop 續訓應接續訓練，不是直接收尾"
    assert not list(output.glob("*.nrsa")), "save_stop 不跑最終評測與匯出"
    assert not (output / "final-evaluation.json").exists()
    assert not (output / "metrics.json").exists()
    assert not (tmp_path / "save-stop-run.control").exists()


def test_stop_still_runs_evaluation_and_export(cpu, tmp_path):
    output = tmp_path / "stop-run"
    result = run_one_step(cpu, output, "stop")
    assert not isinstance(result, TrainingInterrupted), "stop 维持原行为：跑完最终评測並匯出後正常返回"
    persisted = torch.load(output / "checkpoint.pt", weights_only=True)
    assert persisted.get("stop_requested") is True
    assert list(output.glob("*.nrsa")), "stop 仍要匯出 .nrsa 模型包"
    assert (output / "metrics.json").is_file()
    assert not (tmp_path / "stop-run.control").exists()


class FakeProcess:
    def poll(self):
        return None


def make_single_run(root: Path, name: str, **metadata_extra) -> Path:
    directory = root / "runs" / name
    directory.mkdir(parents=True)
    metadata = {"name": name, "training": {"hidden": 8, "heads": 2, "blocks": 1, "loops": 1,
                                           "modulus_bits": 16, "steps": None, "precision": "fp32",
                                           "device": "cpu"}}
    metadata.update(metadata_extra)
    write_json(directory / "studio.json", metadata)
    return directory


def build_client(studio: Studio):
    app = create_app()
    mount_studio(app, studio)
    return app


def test_studio_control_accepts_halt_and_save_stop(tmp_path):
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    halt_run = make_single_run(tmp_path, "single-halt")
    save_run = make_single_run(tmp_path, "single-save")
    stop_run = make_single_run(tmp_path, "single-stop")
    studio._active[halt_run] = FakeProcess()
    studio._active[save_run] = FakeProcess()
    studio._active[stop_run] = FakeProcess()
    app = build_client(studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            response = await client.post("/studio/api/runs/single-halt/halt", json={})
            assert response.status_code == 200, response.text
            assert (halt_run / "training.control").read_text(encoding="utf-8") == "halt"
            assert response.json()["status"] == "stopping"
            # 已提出停止要求的實驗不得再疊第二個停止請求
            assert (await client.post("/studio/api/runs/single-halt/save_stop", json={})).status_code == 409

            response = await client.post("/studio/api/runs/single-save/save_stop", json={})
            assert response.status_code == 200, response.text
            assert (save_run / "training.control").read_text(encoding="utf-8") == "save_stop"

            response = await client.post("/studio/api/runs/single-stop/stop", json={})
            assert response.status_code == 200, response.text
            assert (stop_run / "training.control").read_text(encoding="utf-8") == "stop"

            # 未定義的动作由 Literal 擋下
            assert (await client.post("/studio/api/runs/single-stop/bogus", json={})).status_code == 422

    asyncio.run(check())


def test_studio_maps_new_exit_codes(tmp_path):
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    halted = make_single_run(tmp_path, "single-halted", exit_code=77)
    saved = make_single_run(tmp_path, "single-save-stopped", exit_code=78)
    (saved / "checkpoint.pt").touch()

    halted_summary = studio._summary(halted)
    assert halted_summary["status"] == "halted"
    assert halted_summary["can_resume"] is False, "單純停止沒寫 Checkpoint，無從續訓"

    saved_summary = studio._summary(saved)
    assert saved_summary["status"] == "save_stopped"
    assert saved_summary["can_resume"] is True


def test_course_rejects_halt_and_save_stop(tmp_path):
    directory = tmp_path / "runs" / "course-split"
    directory.mkdir(parents=True)
    write_json(directory / "studio.json", {"name": "course-split", "launched_by": "cli-course"})
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    app = build_client(studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            for action in ("halt", "save_stop"):
                response = await client.post(f"/studio/api/runs/course-split/{action}", json={})
                assert response.status_code == 422, response.text
                assert not (directory / "course.control").exists()

    asyncio.run(check())


def test_frontend_offers_three_stop_options():
    static = Path(__file__).resolve().parents[1] / "neurorsa" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "studio.js").read_text(encoding="utf-8")
    for action in ("halt", "save_stop", "stop"):
        assert f'data-action="{action}"' in html, f"run 面板缺少 {action} 按鈕"
    assert "halt: running && !course" in script
    assert "save_stop: running && state.session?.capabilities?.includes('manual_save_stop') && !course" in script
    assert "halted:" in script and "save_stopped:" in script, "狀態文字缺少新狀態"