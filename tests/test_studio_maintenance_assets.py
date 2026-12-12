"""維護頁「實驗紀錄」清單的兩條閘門（2026-12-12 bug 迴歸）。

症狀：進入維護頁後把類型切成「實驗紀錄」，清單一片空白，左側卻列著滿滿的實驗。
根因：清單只看 `state.session.capabilities` 裡有沒有 `maintenance_family`，而
`/session` 要 1.25–3.5 秒才回來（runs 在 USB HDD 上）。能力清單還沒到的那幾秒，
gate 判成「不支援」→ 清單清空並顯示「請重新啟動 Studio」，之後也不會自己補渲染。
第二條隱患：`index.html` 與 `studio.js` 沒有 `Cache-Control`，瀏覽器用启发式快取，
改版後使用者吃的是舊 JS（舊 JS 根本不認得 `run` 類型 → 清單同樣空白）。

2026-12-12 追加（Jack 指定解禁）：已結束的 autoresearch 探測輪可在研究迴路空閒時整包清掉，
搬的是 `<trial>` 根目錄（含 `course`），帳本 `results.tsv` 留著，實體檔進 `runs/.studio-trash`
可還原；迴路在跑或 trial 正在執行時一律從清單排除並回 422。
"""
import asyncio
import re
from pathlib import Path

import httpx
import torch

from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio, write_json

STATIC = Path(__file__).resolve().parent.parent / "neurorsa" / "static"
SCRIPT = (STATIC / "studio.js").read_text(encoding="utf-8")
PAGE = (STATIC / "index.html").read_text(encoding="utf-8")


def test_experiment_list_is_gated_on_the_inventory_not_the_session():
    """能力清單沒到時不得把清單清空：改用 /maintenance 的形狀判定，並在能力抵達後補渲染。"""
    # 舊寫法：/session 抵達前一律判為「不支援」→ 空白清單。斷言範圍限縮在清單函式本身：
    # 側欄卡片上的刪除閘門也用同一個能力檢查，但不能因此讓這項回歸失效。
    gate = SCRIPT[SCRIPT.index("function listMaintenanceEntries("):SCRIPT.index("async function applyMaintenance(")]
    assert "!state.session?.capabilities?.includes('maintenance_family')" not in gate
    assert "kind === 'run' && maintenance.inventory && !maintenanceSupports('maintenance_family')" in gate
    assert "function maintenanceSupports(capability)" in SCRIPT
    # /session 抵達後要自動補渲染空清單，否則使用者非得按「重新整理」才看到項目。
    assert "state.view === 'maintenance' && !maintenance.loading && !maintenance.entries.length" in SCRIPT
    # 刪除路徑共用同一個判定，避免能力未到時按刪除被誤導成「要重啟 Studio」。
    assert "maintenanceSupports('maintenance_model_family')" in SCRIPT
    assert "const family = maintenanceSupports('maintenance_family');" in SCRIPT
    # 左側清單與維護清單的落差要在介面上講清楚（探測輪的解禁條件／訓練中不列入）。
    assert "autoresearch 探測輪只有「已結束」且「研究迴路沒在跑」時才列入" in SCRIPT
    assert "正在訓練或受研究迴路控制，不在此清單" in SCRIPT


def test_index_and_script_share_one_asset_version():
    """快取破壞：兩份資產要用同一個 ?v= 標籤，缺標籤＝改版吃不到（舊 JS 讓清單空白）。"""
    tags = re.findall(r"/studio/assets/studio\.(?:js|css)\?v=([\w-]+)", PAGE)
    assert len(tags) == 2, tags
    assert tags[0] == tags[1], tags


def test_static_assets_are_served_with_revalidation(tmp_path):
    """`/` 與 `/studio/assets/*` 必須每次回貼驗證，新版 JS 才不用請使用者 Ctrl+F5。"""
    app = create_app()
    mount_studio(app, Studio(tmp_path / "runs", torch.device("cpu"), model_root=tmp_path / "models"))

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            for url in ("/", "/studio/assets/studio.js", "/studio/assets/studio.css"):
                response = await client.get(url)
                assert response.status_code == 200, url
                assert response.headers.get("cache-control") == "no-cache", (url, response.headers)
            assert "maintenanceSupports" in (await client.get("/studio/assets/studio.js")).text
            assert "/studio/assets/studio.js?v=" in (await client.get("/")).text

    asyncio.run(check())


def test_probe_trials_show_up_flagged_and_are_deletable_when_the_loop_is_idle(tmp_path, monkeypatch):
    """探測輪在左側清單是監控面；維護清單也列出來，但標成探測輪，且研究迴路在跑時不得刪。"""
    app = create_app()
    runs = tmp_path / "runs"
    studio = Studio(runs, torch.device("cpu"), model_root=tmp_path / "models")
    mount_studio(app, studio)

    finished = runs / "course-committed"
    finished.mkdir(parents=True)
    (finished / "NeuroRSA-Base.nrsa").touch()
    write_json(finished / "studio.json", {"name": "course-committed", "launched_by": "cli-course"})
    trial = runs / "autoresearch" / "trials" / "probe-1" / "course"
    trial.mkdir(parents=True)
    write_json(trial / "studio.json", {"name": "probe-1", "launched_by": "cli-course"})
    write_json(trial / "metrics.json", {"run": {"status": "committed", "weights_persisted": True,
                                                "finished": True, "launched_by": "cli-course", "step": 12}})
    (trial / "checkpoint.pt").write_bytes(b"trial checkpoint")
    (trial / "NeuroRSA-Base.nrsa").touch()
    (trial / ".train.lock").write_text("", encoding="utf-8")

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            session = (await client.get("/studio/api/session")).json()["runs"]
            listed = (await client.get("/studio/api/maintenance")).json()["runs"]
            assert {row["id"] for row in session} == {"course-committed", "probe-1"}
            assert next(row for row in session if row["id"] == "probe-1")["external"] is True
            assert {row["id"] for row in listed} == {"course-committed", "probe-1"}
            trial_row = next(row for row in listed if row["id"] == "probe-1")
            assert trial_row["trial"] is True and next(r for r in listed if r["id"] == "course-committed")["trial"] is False

            trial_root = tmp_path / "runs" / "autoresearch" / "trials" / "probe-1"
            preview = (await client.post("/studio/api/maintenance/family/preview",
                                         json={"run_ids": ["probe-1"]})).json()
            assert {row["id"] for row in preview["items"] if row["kind"] == "run"} == {"probe-1"}
            assert next(row for row in preview["items"] if row["id"] == "probe-1")["trial"] is True

            # 迴路跑起來＝控制權回去，探測輪從清單消失，硬删被 422 擋掉。
            monkeypatch.setattr(studio, "autoresearch_status",
                                lambda: {"available": True, "running": True, "control": None, "trial_count": 1})
            assert "probe-1" not in {row["id"] for row in (await client.get("/studio/api/maintenance")).json()["runs"]}
            blocked = await client.post("/studio/api/maintenance/family/preview", json={"run_ids": ["probe-1"]})
            assert blocked.status_code == 422 and trial_root.is_dir()
            monkeypatch.setattr(studio, "autoresearch_status",
                                lambda: {"available": True, "running": False, "control": None, "trial_count": 1})

            removed = await client.post("/studio/api/maintenance/family/delete",
                                        json={"run_ids": ["probe-1"], "preview_id": preview["preview_id"]})
            assert removed.status_code == 200, removed.text
            assert not trial_root.exists() and (tmp_path / "runs" / "autoresearch" / "trials").is_dir()
            moved = tmp_path / "runs" / ".studio-trash" / removed.json()["trash"]["probe-1"]
            assert (moved / "course" / "metrics.json").is_file()
            assert "course-committed" in [row["id"] for row in (await client.get("/studio/api/maintenance")).json()["runs"]]
            assert "probe-1" not in [row["id"] for row in (await client.get("/studio/api/maintenance")).json()["runs"]]

    asyncio.run(check())
