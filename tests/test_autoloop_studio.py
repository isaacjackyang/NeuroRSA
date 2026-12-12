"""Studio 的自迴路（autoloop）端點：監控兩條 cron 自轉、控制旗標、發車閘門與設定檔值域。

兩條自轉＝調參演化（tools/autoresearch.py）與模型進化（neurorsa.cli adaptive-v1）。它們由 Hermes cron
脱離 Studio 發車，所以「在不在跑」只能讀檔案介面（帳本、租約、控制檔、registry），不能看 Studio 自己的
行程表；這裡釘的就是那層檔案契約。
"""
import asyncio
import json
import os
import shutil
import time
from pathlib import Path

import httpx
import torch

from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio, write_json

REPO = Path(__file__).resolve().parents[1]
LEDGER_HEADER = ("trial_id\tcreated_at\trole\tchanged_key\tafter_value\tseed\tgate_block\tstatus\t"
                 "primary\tbaseline_primary\tdelta_primary\tgate_rate\tgate_delta\tsamples_per_second\t"
                 "optimizer_updates\tmemory_peak_mib\tdevice\tdecision\ttrial_dir")
DEV_BUCKETS = [{"bucket": "low", "exact_match": 0.25, "exact_matches": 6, "examples": 24,
                "insufficient_denominator": False},
               {"bucket": "mid", "exact_match": 0.0, "exact_matches": 0, "examples": 24,
                "insufficient_denominator": False}]


def ledger_row(*fields: str) -> str:
    return "\t".join(fields)


def seed(root: Path) -> None:
    runs = root / "runs"
    research = runs / "autoresearch"
    research.mkdir(parents=True)
    (research / "results.tsv").write_text("\n".join([
        LEDGER_HEADER,
        ledger_row("t-1", "2026-12-11T10:00:00Z", "baseline", "", "", "0", "A", "ok", "0.000000",
                   "0.000000", "0.000000", "0.000000", "0.000000", "120.0", "60", "512", "cuda:1",
                   "baseline", "trials/t-1"),
        ledger_row("t-2", "2026-12-11T10:05:00Z", "probe", "numeric_weight", "0.6", "0", "A", "ok",
                   "0.000000", "0.000000", "0.000000", "0.100000", "0.100000", "118.0", "60", "512",
                   "cuda:1", "promoted", "trials/t-2"),
    ]) + "\n", encoding="utf-8")
    write_json(research / "best_trial.json", {"baseline_id": "t-1", "status": "ok", "gate_block": "A",
                                             "changed_key": "numeric_weight", "after_value": "0.6",
                                             "seed_metrics": {"0": {"primary": 0.0}}})
    write_json(research / "pending_promotions.json", [])
    write_json(research / "autoloop_state.json", {"runner_pid": 999999, "device": 1, "gate": "launched",
                                                 "evolve_pid": 999998, "evolve_device": 0,
                                                 "updated_utc": "2026-12-11T11:20:26Z"})
    # 租約用測試行程自己的 PID：owner_alive 必須走「活著」那條路徑（Windows 用 OpenProcess 判定）。
    (runs / "autoloop").mkdir()
    write_json(runs / "autoloop" / "gpu.lease.json",
               {"loop": "ar", "pid": os.getpid(), "device": 1,
                "acquired_utc": "2026-12-11T12:00:00Z", "acquired_epoch": time.time() - 120})
    evolve = runs / "adaptive-v1" / "evolve-v1"
    evolve.mkdir(parents=True)
    write_json(evolve / "registry.json", {
        "incumbent": "round-00002-higher-lr.pt", "peak_score": 0.1111, "plateau": 0, "status": "completed",
        "best_dev": DEV_BUCKETS,
        "rounds": [{"round": 1, "action": "rollback", "parent": "seed", "adopted": "round-00001-x.pt",
                    "branches": [{"branch": "control", "status": "selected", "score": 0.05,
                                  "parameters": 12000, "dev": DEV_BUCKETS[:1], "steps": 1500, "seconds": 900,
                                  "knobs": {"learning_rate": 0.0003, "numeric_weight": 0.5,
                                             "replay_ratio": 0.15}},
                                 {"branch": "higher-lr", "status": "rejected", "score": 0.0,
                                  "parameters": 12000, "dev": DEV_BUCKETS, "steps": 1500, "seconds": 910,
                                  "knobs": {"learning_rate": 0.001}}]}]})
    write_json(evolve / "live-round.json", {"round": 2, "phase": "saving",
                                           "branches": [{"branch": "control", "planned_steps": 1500},
                                                        {"branch": "higher-lr", "planned_steps": 1500}],
                                           "started_ns": 1})
    (evolve / "adaptive-v1.control").write_text("stop\n", encoding="utf-8")
    configs = root / "configs"
    configs.mkdir()
    # 研究設定檔直接拿倉庫裡真的那份：UI 寫回的檔必須過同一個 Experiment.from_json。
    shutil.copyfile(REPO / "configs" / "anls-evolve-v1.json", configs / "anls-evolve-v1.json")


def build_client(root: Path):
    app = create_app()
    mount_studio(app, Studio(root / "runs", torch.device("cpu")))
    return app


def call(app, method: str, path: str, payload: dict = {}):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            response = await client.request(method, f"/studio/api{path}",
                                            json=None if method == "GET" else payload)
            return response.status_code, response.json()
    return asyncio.run(run())


def test_autoloop_monitors_the_two_self_loops_from_files(tmp_path):
    seed(tmp_path)
    app = build_client(tmp_path)
    status, session = call(app, "GET", "/session")
    assert status == 200 and "autoloop_control" in session["capabilities"]
    data = session["autoloop"]

    tuning = data["tuning"]
    assert tuning["available"] and tuning["trial_count"] == 2 and tuning["promoted_count"] == 1
    assert tuning["best"]["gate_block"] == "A"
    assert tuning["runner_alive"] is False, "帳本裡的 pid 是死的，不能報成在跑"
    assert tuning["contract"]["cycles"] == 2 and tuning["contract"]["proposer"] == "grid"
    assert tuning["latest_trials"][-1]["decision"] == "promoted"

    evolve = data["evolve"]
    assert evolve["available"] and evolve["rounds"] == 1 and evolve["incumbent"].endswith(".pt")
    assert evolve["control"] == "stop", "人工 stop 旗標必須看得见（發車器會永久拒發）"
    assert evolve["rollbacks"] == 1
    assert evolve["dev_exact_match"] == 0.125, "dev 是逐難度 list：各桶等權平均，缺桶不計"
    assert evolve["branches"][0]["dev_exact_match"] == 0.25
    assert evolve["branches"][0]["knobs"]["learning_rate"] == 0.0003
    assert evolve["live_round"]["round"] == 2 and evolve["live_round"]["planned_steps"] == [1500, 1500]

    # 租約＝兩條自轉不重疊的保證；持有者活著時必須顯示為佔用。
    lease = data["lease"]
    assert lease["held"] is True and lease["loop"] == "ar" and lease["owner_alive"] is True
    assert 1.0 <= lease["age_minutes"] <= 60.0


def test_control_flags_are_written_and_cleared(tmp_path):
    seed(tmp_path)
    app = build_client(tmp_path)
    assert call(app, "POST", "/autoloop/tuning/pause")[0] == 200
    assert (tmp_path / "runs/autoresearch/run.control").read_text(encoding="utf-8") == "pause"
    status, data = call(app, "GET", "/autoloop")
    assert data["tuning"]["control"] == "pause"

    assert call(app, "POST", "/autoloop/evolve/stop")[0] == 200
    assert (tmp_path / "runs/adaptive-v1/evolve-v1/adaptive-v1.control").read_text(encoding="utf-8") == "stop"
    assert call(app, "POST", "/autoloop/evolve/clear")[0] == 200
    assert not (tmp_path / "runs/adaptive-v1/evolve-v1/adaptive-v1.control").exists()
    _, data = call(app, "GET", "/autoloop")
    assert data["evolve"]["control"] is None


def test_launch_gates_refuse_before_touching_the_gpu(tmp_path):
    seed(tmp_path)
    app = build_client(tmp_path)
    # 人工旗標在 → 不發車（要你先按解除旗標；這條比租約更硬，先報它）
    status, body = call(app, "POST", "/autoloop/evolve/launch")
    assert status == 422 and "控制檔" in body["detail"]
    call(app, "POST", "/autoloop/evolve/clear")
    # 租約被另一條自轉佔用 → 不發第二條
    status, body = call(app, "POST", "/autoloop/evolve/launch")
    assert status == 409 and "租約" in body["detail"]
    (tmp_path / "runs/autoloop/gpu.lease.json").unlink()
    # 磁碟下限 → 不發車（把下限拉到超過真實剩餘空間，保證這支測試不會真的起 GPU 行程）
    status, _ = call(app, "PUT", "/autoloop/config", {"evolve": {"max_disk_gb": 100.0},
                                                     "resources": {"min_disk_gb": 3900.0}})
    assert status == 200
    for loop in ("tuning", "evolve"):
        status, body = call(app, "POST", f"/autoloop/{loop}/launch")
        assert status == 409 and "磁碟" in body["detail"]
    # enabled=false → 直接拒
    assert call(app, "PUT", "/autoloop/config", {"tuning": {"enabled": False}})[0] == 200
    status, body = call(app, "POST", "/autoloop/tuning/launch")
    assert status == 422 and "enabled" in body["detail"]


def test_knob_updates_clean_values_and_report_rejections(tmp_path):
    seed(tmp_path)
    app = build_client(tmp_path)
    status, body = call(app, "PUT", "/autoloop/config",
                        {"tuning": {"cycles": 99, "proposer": "quantum", "max_minutes": 90, "bogus": 1},
                         "resources": {"min_free_vram_gb": 20.0}})
    assert status == 200
    assert body["config"]["tuning"]["max_minutes"] == 90
    assert body["config"]["tuning"]["cycles"] == 2 and body["config"]["tuning"]["proposer"] == "grid", \
        "值域外的鍵要退回預設，不能寫怪值進去"
    rejected = "；".join(body["rejected"])
    assert "cycles" in rejected and "proposer" in rejected and "tuning.bogus" in rejected
    assert json.loads((tmp_path / "configs/autoloop-v1.json").read_text(encoding="utf-8"))["resources"][
        "min_free_vram_gb"] == 20.0
    # 路徑必須落在 runs 底下且設定檔真的存在，否則發車器會帶著幽靈路徑空轉
    assert call(app, "PUT", "/autoloop/config", {"evolve": {"output": "../evil"}})[0] == 422
    assert call(app, "PUT", "/autoloop/config", {"evolve": {"config": "configs/nope.json"}})[0] == 422
    # 偏好顯卡：UI 現在送的是「現測到的整張卡型號」或「不指定＝空字串」，兩邊都要收
    status, body = call(app, "PUT", "/autoloop/config", {"resources": {"prefer_model": "NVIDIA GeForce RTX 5070 Ti"}})
    assert status == 200 and body["config"]["resources"]["prefer_model"] == "NVIDIA GeForce RTX 5070 Ti"
    status, body = call(app, "PUT", "/autoloop/config", {"resources": {"prefer_model": ""}})
    assert status == 200 and body["config"]["resources"]["prefer_model"] == ""
    status, body = call(app, "PUT", "/autoloop/config", {"tuning": {"epsilon_primary": "not-a-number"}})
    assert status == 200 and any("epsilon_primary" in line for line in body["rejected"])
    assert body["config"]["tuning"]["epsilon_primary"] == 0.01


def test_evolve_study_config_is_validated_by_the_runner_loader(tmp_path):
    seed(tmp_path)
    app = build_client(tmp_path)
    status, body = call(app, "GET", "/autoloop/evolve-config")
    assert status == 200 and body["available"] and body["limits"]["population"] == [2, 7]
    target = tmp_path / "configs/anls-evolve-v1.json"

    status, body = call(app, "PUT", "/autoloop/evolve-config", {"rounds": 3, "learning_rate": 0.001})
    assert status == 200
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["rounds"] == 3 and saved["learning"]["learning_rate"] == 0.001

    # 訓練參數住在 learning 裡：UI 寫回後必須能被 Experiment.from_json 接受
    status, body = call(app, "PUT", "/autoloop/evolve-config", {"max_hidden": 8})
    assert status == 422 and "growth limits" in body["detail"]
    assert call(app, "PUT", "/autoloop/evolve-config", {"precision": "nope"})[0] == 422

    status, _ = call(app, "PUT", "/autoloop/evolve-config", {"rounds": None})
    assert status == 200 and json.loads(target.read_text(encoding="utf-8"))["rounds"] is None
    assert not list(target.parent.glob(".anls-evolve-v1.json.validate"))
