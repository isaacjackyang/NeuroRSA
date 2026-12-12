"""左側實驗紀錄列上的「刪除／封存」動作（2026-12-12 Jack 指定）。

需求：點到卡片要立刻變色；卡片上要有刪除按鈕（整包進維護回收區）與封存按鈕
（整包搬進 `runs/.studio-archive`＝點目錄開頭不被掃描＝左側清單消失，可原路還原）。

前端閘門（寫法測試）＋後端行為（API 測試）都在這裡：
* `/session` 每筆自帶 `deletable` / `deletable_reason` / `archivable`，前端不必再打維護 API。
* 封存／還原不得動到 `results.tsv` 帳本（`autoresearch status` 的 trial_count 要照舊）。
* 執行中一律 409；研究迴路在跑時探測輪 422（控制權在迴路）。
"""
import asyncio
from pathlib import Path

import httpx
import torch

from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio, write_json

STATIC = Path(__file__).resolve().parent.parent / "neurorsa" / "static"
SCRIPT = (STATIC / "studio.js").read_text(encoding="utf-8")
PAGE = (STATIC / "index.html").read_text(encoding="utf-8")


def test_run_rows_have_select_and_action_areas():
    """列結構：選取按鈕與動作按鈕不得巢在一起（HTML 不合法），且點到就立刻變色。"""
    assert "function runRow(row)" in SCRIPT and "function archivedRow(entry)" in SCRIPT
    assert "wrap.append(button);" in SCRIPT, "選取區與動作區必須是同一列的兩段"
    assert "button.append(info, node('span', null, `run-dot ${row.status}`));" in SCRIPT
    assert "function syncRunListSelection()" in SCRIPT
    assert "syncRunListSelection();  // 立刻變色，不等 refresh" in SCRIPT
    assert "button.parentElement?.classList.toggle('selected', selected);" in SCRIPT
    # 動作按鈕用 dataset 分派，避免巢狀 button 讓點擊落到選取區。
    for action in ("archive", "delete", "unarchive"):
        assert f"[data-{action}]" in SCRIPT, action
    assert "$('archive-toggle').addEventListener" in SCRIPT
    # 側欄刪除走同一組 maintenance API（先預覽拿 preview_id 再刪），不得自己長一套刪除邏輯。
    assert "/maintenance/family/preview" in SCRIPT and "/maintenance/family/delete" in SCRIPT
    assert "if (!state.session?.capabilities?.includes('maintenance_family'))" in SCRIPT
    # 側欄要有封存切換與狀態列（否則封存後的使用者看不到怎麼還原）。
    assert 'id="archive-toggle"' in PAGE and 'id="run-list-status"' in PAGE
    assert "history-actions" in PAGE


class _Running:
    """_active 的值型別是 subprocess.Popen；測試只要 poll() 一直回 None（沒結束）。"""

    def poll(self):
        return None


def _fixture(tmp_path: Path) -> tuple[Studio, Path, Path]:
    runs = tmp_path / "runs"
    studio = Studio(runs, torch.device("cpu"), model_root=tmp_path / "models")
    finished = runs / "run-finished"
    finished.mkdir(parents=True)
    (finished / "NeuroRSA-Base.nrsa").touch()
    write_json(finished / "studio.json", {"name": "run-finished"})
    trial = runs / "autoresearch" / "trials" / "probe-1" / "course"
    trial.mkdir(parents=True)
    write_json(trial / "studio.json", {"name": "probe-1", "launched_by": "cli-course"})
    write_json(trial / "metrics.json", {"run": {"status": "committed", "weights_persisted": True,
                                                "finished": True, "launched_by": "cli-course", "step": 12}})
    (trial / "checkpoint.pt").write_bytes(b"trial checkpoint")
    return studio, finished, trial


def test_session_rows_carry_delete_and_archive_flags(tmp_path, monkeypatch):
    """每筆都自帶可刪／可封存旗標＋原因：卡片上的按鈕不能按了才被拒。"""
    studio, finished, trial = _fixture(tmp_path)
    app = create_app()
    mount_studio(app, studio)
    monkeypatch.setattr(studio, "autoresearch_status",
                        lambda: {"available": True, "running": False, "control": None, "trial_count": 1})

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            rows = {row["id"]: row for row in (await client.get("/studio/api/session")).json()["runs"]}
            assert set(rows) == {"run-finished", "probe-1"}
            assert rows["run-finished"]["deletable"] is True and rows["run-finished"]["archivable"] is True
            assert rows["probe-1"]["trial"] is True and rows["probe-1"]["deletable"] is True

            busy = tmp_path / "runs" / "run-busy"
            busy.mkdir()
            write_json(busy / "studio.json", {"name": "run-busy"})
            studio._active[busy] = _Running()
            rows = {row["id"]: row for row in (await client.get("/studio/api/session")).json()["runs"]}
            assert rows["run-busy"]["deletable"] is False and rows["run-busy"]["deletable_reason"] == "正在執行中"
            assert rows["run-finished"]["deletable"] is True
            del studio._active[busy]

            monkeypatch.setattr(studio, "autoresearch_status",
                                lambda: {"available": True, "running": True, "control": None, "trial_count": 1})
            rows = {row["id"]: row for row in (await client.get("/studio/api/session")).json()["runs"]}
            assert rows["probe-1"]["deletable"] is False and "研究迴路正在跑" in rows["probe-1"]["deletable_reason"]
            assert rows["run-finished"]["deletable"] is True, "一般實驗不受迴路影響"

    asyncio.run(check())


def test_archive_hides_the_row_and_unarchive_puts_it_back(tmp_path, monkeypatch):
    """封存＝整包進 runs/.studio-archive（左側消失、帳本留著）；還原＝搬回原位。"""
    studio, finished, trial = _fixture(tmp_path)
    app = create_app()
    mount_studio(app, studio)
    monkeypatch.setattr(studio, "autoresearch_status",
                        lambda: {"available": True, "running": False, "control": None, "trial_count": 1})
    ledger = tmp_path / "runs" / "autoresearch" / "results.tsv"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("trial\tstatus\nprobe-1\tcommitted\n", encoding="utf-8")
    trial_root = trial.parent

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            session = (await client.get("/studio/api/session")).json()
            assert session["archived"] == []

            archived = await client.post("/studio/api/maintenance/archive", json={"run_ids": ["probe-1"]})
            assert archived.status_code == 200, archived.text
            target = archived.json()["archived"][0]
            assert target.endswith("-probe-1")
            assert not trial_root.exists()
            assert (tmp_path / "runs" / ".studio-archive" / target / "__archive.json").is_file()
            assert ledger.is_file(), "封存不得動到 results.tsv 帳本"

            session = (await client.get("/studio/api/session")).json()
            assert "probe-1" not in {row["id"] for row in session["runs"]}, "封存後左側清單要消失"
            assert [row["id"] for row in session["archived"]] == [target]
            assert session["archived"][0]["name"] == "probe-1" and session["archived"][0]["original_exists"] is False
            listed = (await client.get("/studio/api/maintenance")).json()["runs"]
            assert {row["id"] for row in listed} == {"run-finished"}

            # 原位被新實驗占用時不得蓋掉。
            trial_root.mkdir(parents=True)
            clash = await client.post("/studio/api/maintenance/unarchive", json={"ids": [target]})
            assert clash.status_code == 409 and (tmp_path / "runs" / ".studio-archive" / target).is_dir()
            trial_root.rmdir()

            restored = await client.post("/studio/api/maintenance/unarchive", json={"ids": [target]})
            assert restored.status_code == 200 and restored.json()["restored"] == ["probe-1"]
            assert (trial_root / "course" / "metrics.json").is_file()
            assert not (trial_root / "__archive.json").exists(), "還原後中繼檔要清掉"
            rows = {row["id"]: row for row in (await client.get("/studio/api/session")).json()["runs"]}
            assert rows["probe-1"]["trial"] is True and rows["probe-1"]["deletable"] is True
            assert (await client.get("/studio/api/session")).json()["archived"] == []

            unknown = await client.post("/studio/api/maintenance/archive", json={"run_ids": ["nope"]})
            assert unknown.status_code == 404
            empty = await client.post("/studio/api/maintenance/archive", json={"run_ids": []})
            assert empty.status_code == 422

    asyncio.run(check())


def test_archive_is_refused_while_training_or_while_the_loop_runs(tmp_path, monkeypatch):
    """執行中 409；研究迴路在跑時探測輪 422（控制權在迴路，封存等於搶走它的種子）。"""
    studio, finished, trial = _fixture(tmp_path)
    app = create_app()
    mount_studio(app, studio)
    monkeypatch.setattr(studio, "autoresearch_status",
                        lambda: {"available": True, "running": True, "control": None, "trial_count": 1})

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            blocked = await client.post("/studio/api/maintenance/archive", json={"run_ids": ["probe-1"]})
            assert blocked.status_code == 422 and trial.parent.is_dir()

            busy = tmp_path / "runs" / "run-busy"
            busy.mkdir()
            write_json(busy / "studio.json", {"name": "run-busy"})
            studio._active[busy] = _Running()
            refused = await client.post("/studio/api/maintenance/archive", json={"run_ids": ["run-finished"]})
            assert refused.status_code == 409 and finished.is_dir()
            del studio._active[busy]

            monkeypatch.setattr(studio, "autoresearch_status",
                                lambda: {"available": True, "running": False, "control": None, "trial_count": 1})
            allowed = await client.post("/studio/api/maintenance/archive", json={"run_ids": ["run-finished"]})
            assert allowed.status_code == 200 and not finished.exists()
            target = allowed.json()["archived"][0]
            assert (tmp_path / "runs" / ".studio-archive" / target).is_dir()

    asyncio.run(check())
