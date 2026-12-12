"""Studio must monitor CLI-launched seven-level course runs and follow the live one.

Course runs never write weights before the final commit, so the monitor reads only the non-weight
files (studio.json identity, metrics.json observations, progress.jsonl freshness).
"""
import asyncio
import json
import sys
from pathlib import Path

import httpx
import torch

from neurorsa.server import create_app
from neurorsa.studio import Studio, mount_studio, write_json

STAGES = [128, 256, 512, 1024, 2048, 3072, 4096]


def make_course_run(root: Path, name: str = "course-live", step: int = 500, finished: bool = False,
                    directory: Path | None = None) -> Path:
    directory = directory or root / "runs" / name
    directory.mkdir(parents=True)
    plan = {"configuration": {"stages": STAGES, "hidden": 48, "heads": 4, "blocks": 2, "loops": 1,
                              "kind": "standard", "precision": "fp32", "gate_block": "A",
                              "learning_rate": 0.0003, "batch_sizes": {"128": 64, "4096": 1}},
            "environment": {"device": "cuda:0", "torch": "2.10.0+cu128"},
            "gate_total_questions": 21, "gate_sha256": "4dfea3fd11956f38",
            "dataset_manifest": "dataset/dataset_v3/manifest.json", "steps_limit": None,
            "stages": [{"bits": bits} for bits in STAGES]}
    write_json(directory / "course_plan.json", plan)
    record = {"schema_version": 1, "run_id": name, "status": "committed" if finished else "running",
              "step": step, "stage": 128, "stages_completed": [], "gate_block": "A",
              "gate_total_questions": 21, "final_review": None,
              "model_package": "NeuroRSA-Base.nrsa" if finished else None, "failure": None,
              "finished": finished, "launched_by": "cli-course", "weights_persisted": finished,
              "optimizer_updates": step, "samples_drawn": step * 64,
              "gate_history_tail": [{"stage": 128, "step": step, "correct": 1, "required": 3, "passed": False}]}
    write_json(directory / "studio.json", {"name": name, "launched_by": "cli-course", "stages": STAGES,
                                           "gate_block": "A", "steps_limit": None,
                                           "control_file": str(directory / "course.control"),
                                           "finished": finished})
    write_json(directory / "metrics.json", {
        "run": record,
        "loss": [{"step": index, "classification_loss": 0.69 - index / 1000, "numeric_loss": 0.69}
                 for index in range(100, step + 1, 100)],
        "gate_history": [], "validation_history": [{"step": 100, "stage": 128, "exact_match": 0.0,
                                                   "exact_matches": 0, "numeric_examples": 8,
                                                   "verified_candidates": 0, "bit_accuracy": 0.5}],
        "stages": [], "final_review": None})
    (directory / "progress.jsonl").write_text(json.dumps(
        {"step": step, "stage": 128, "classification_loss": 0.2, "numeric_loss": 0.69}) + "\n", encoding="utf-8")
    if finished:
        (directory / "NeuroRSA-Base.nrsa").touch()
    return directory


def build_client(studio: Studio):
    app = create_app()
    mount_studio(app, studio)
    return app


def test_studio_monitors_and_controls_cli_course_runs(tmp_path):
    directory = make_course_run(tmp_path)
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    app = build_client(studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            session = (await client.get("/studio/api/session")).json()
            runs = {run["id"]: run for run in session["runs"]}
            assert runs["course-live"]["status"] == "running"
            assert runs["course-live"]["launched_by"] == "cli-course"
            assert runs["course-live"]["stage"] == 128

            detail = (await client.get("/studio/api/runs/course-live")).json()
            assert detail["step"] == 500 and detail["loss"], "loss curve must reach the monitor"
            assert detail["training"]["hidden"] == 48 and detail["training"]["modulus_bits"] == 4096
            assert detail["training"]["steps"] is None, "the course has no step limit"
            assert detail["course"]["gate_total_questions"] == 21
            assert detail["course"]["gate_tail"][-1]["correct"] == 1
            assert detail["validation_history"][0]["tasks"]["reverse"]["numeric_examples"] == 8
            assert detail["weights_persisted"] is False

            # Weights stay in memory until the final commit, so manual save must be refused.
            assert (await client.post("/studio/api/runs/course-live/save", json={})).status_code == 422
            assert not (directory / "checkpoint.pt").exists()

            response = await client.post("/studio/api/runs/course-live/stop", json={})
            assert response.status_code == 200
            assert (directory / "course.control").read_text(encoding="utf-8") == "stop"

    asyncio.run(check())


def test_studio_reports_terminal_and_stale_course_states(tmp_path):
    stopped = make_course_run(tmp_path, "course-stopped")
    write_json(stopped / "metrics.json", {"run": {"schema_version": 1, "run_id": "course-stopped",
                                                 "status": "stopped_without_weights", "step": 124,
                                                 "stage": 128, "stages_completed": [], "gate_block": "A",
                                                 "finished": False, "weights_persisted": False,
                                                 "optimizer_updates": 124},
                                          "loss": [], "gate_history": [], "validation_history": [],
                                          "stages": [], "final_review": None})
    stale = make_course_run(tmp_path, "course-stale")
    import os
    import time
    touched = stale / "progress.jsonl"
    past = time.time() - 3600
    os.utime(touched, (past, past))
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    app = build_client(studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            runs = {run["id"]: run for run in (await client.get("/studio/api/session")).json()["runs"]}
            assert runs["course-stopped"]["status"] == "stopped", "a stopped course must not read as training"
            assert runs["course-stale"]["status"] == "disconnected", "a dead process must not read as running"

    asyncio.run(check())


def test_chart_x_axis_switches_between_history_and_recent(tmp_path):
    directory = make_course_run(tmp_path, "course-long", step=200)
    lines = [json.dumps({"step": step, "stage": 128, "classification_loss": 0.69 - step / 10000,
                         "numeric_loss": 0.69, "samples_per_second": 1700.0})
             for step in range(25, 5001, 25)]
    (directory / "progress.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    metrics["run"].update(step=5000, optimizer_updates=5000)
    metrics["loss"] = [{"step": step, "classification_loss": 0.5, "numeric_loss": 0.69}
                       for step in range(4525, 5001, 25)]
    write_json(directory / "metrics.json", metrics)
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    app = build_client(studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            history = (await client.get("/studio/api/runs/course-long?window=history")).json()
            recent = (await client.get("/studio/api/runs/course-long?window=recent")).json()
            custom = (await client.get("/studio/api/runs/course-long?window=custom&recent_steps=26")).json()
            interval = (await client.get("/studio/api/runs/course-long?window=range&start_step=100&end_step=170")).json()
            default = (await client.get("/studio/api/runs/course-long")).json()
            assert default["chart"]["window"] == "history"
            # History must reach the first recorded step, not just the 1 MB log tail.
            assert history["chart"] == {"window": "history", "recent_steps": 2000, "max_points": 600,
                                        "first_step": 25, "last_step": 5000,
                                        "shown_points": 200, "total_points": 200}
            assert len(history["loss"]) == 200 and history["loss"][0]["step"] == 25
            assert recent["chart"]["first_step"] == 3025 and recent["chart"]["shown_points"] == 80
            assert all(point["step"] > 3000 for point in recent["loss"])
            assert history["step"] == 5000, "the run step readout is not windowed"
            assert [point["step"] for point in custom["loss"]] == [4975, 5000]
            assert (custom["chart"]["range_start"], custom["chart"]["range_end"]) == (4975, 5000)
            assert [point["step"] for point in interval["loss"]] == [100, 125, 150]
            assert (interval["chart"]["range_start"], interval["chart"]["range_end"]) == (100, 170)
            assert interval["step"] == interval["latest_loss"]["step"] == 5000
            same = await client.get("/studio/api/runs/course-long?window=range&start_step=100&end_step=100")
            assert [point["step"] for point in same.json()["loss"]] == [100]
            outside = await client.get("/studio/api/runs/course-long?window=range&start_step=0&end_step=10")
            assert not outside.json()["loss"]
            assert (await client.get("/studio/api/runs/course-long?window=range&start_step=200&end_step=150")).status_code == 422
            assert (await client.get("/studio/api/runs/course-long?window=custom&recent_steps=0")).status_code == 422
            assert (await client.get("/studio/api/runs/course-long?window=bogus")).status_code == 422

    asyncio.run(check())


def test_long_loss_chart_preserves_raw_extrema_and_endpoints():
    points = [{"step": step, "classification_loss": 0.5, "numeric_loss": 0.5} for step in range(1001)]
    for step, key, value in [(45, "classification_loss", 9.0), (46, "numeric_loss", 7.0),
                             (123, "numeric_loss", 0.01), (124, "classification_loss", 0.001)]:
        points[step][key] = value
    chart = Studio.chart_data(points, "history", 2000, None, None)
    assert len(chart["loss"]) <= chart["chart"]["max_points"]
    steps = [point["step"] for point in chart["loss"]]
    assert steps == sorted(set(steps))
    assert {0, 45, 46, 123, 124, 1000}.issubset(steps)


def test_monitor_reads_gate_and_validation_from_live_logs(tmp_path):
    """metrics.json can freeze when the trainer cannot replace a shared file; the append-only logs are truth."""
    directory = make_course_run(tmp_path, "course-logs", step=900)
    gates = [{"stage": 128, "block": "A", "step": step, "correct": 0, "required": 3, "passed": False,
              "questions": [{"id": f"gate-128-A-{index}", "passed": False, "exact_match": False,
                             "product_ok": False} for index in range(1, 4)]}
             for step in (300, 600, 900)]
    (directory / "gate.jsonl").write_text("\n".join(json.dumps(row) for row in gates) + "\n", encoding="utf-8")
    checks = [{"step": step, "stage": 128, "exact_match": 0.0, "exact_matches": 0, "numeric_examples": 8,
               "verified_candidates": 0, "bit_accuracy": 0.5 + step / 100000} for step in (500, 900)]
    (directory / "validation.jsonl").write_text("\n".join(json.dumps(row) for row in checks) + "\n",
                                                encoding="utf-8")
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    metrics["run"].update(step=100)  # a stale snapshot must not win over the live logs
    metrics["validation_history"] = []
    write_json(directory / "metrics.json", metrics)
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    app = build_client(studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            runs = {run["id"]: run for run in (await client.get("/studio/api/session")).json()["runs"]}
            assert runs["course-logs"]["step"] == 900, "step must follow progress.jsonl"
            assert runs["course-logs"]["gate_attempts"] == 3
            detail = (await client.get("/studio/api/runs/course-logs")).json()
            assert detail["step"] == 900
            assert detail["course"]["gate_attempts"] == 3
            assert [row["step"] for row in detail["course"]["gate_tail"]] == [300, 600, 900]
            assert detail["course"]["gate_tail"][-1]["passed"] is False
            assert len(detail["validation_history"]) == 2, "validation card must read validation.jsonl"
            assert detail["validation_history"][-1]["tasks"]["reverse"]["bit_accuracy"] > 0.5
            assert detail["classification_loss"] == 0.2, "live rates come from the progress tail"

    asyncio.run(check())


def test_studio_controls_autoresearch_trial_probes(tmp_path):
    """探測輪由迴路推進，但 UI 得能停這輪：寫 <trial>/course.control；手動保存仍然禁止。"""
    trial = make_course_run(tmp_path, directory=tmp_path / "runs" / "autoresearch" / "trials" / "probe-1" / "course")
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    app = build_client(studio)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            session = (await client.get("/studio/api/session")).json()
            runs = {run["id"]: run for run in session["runs"]}
            assert runs["probe-1"]["external"] is True and runs["probe-1"]["status"] == "running"
            assert "trial_training_control" in session["capabilities"]

            assert (await client.post("/studio/api/runs/probe-1/save", json={})).status_code == 422
            assert not (trial / "course.control").exists(), "refused save must not write a control file"

            stopped = await client.post("/studio/api/runs/probe-1/stop", json={})
            assert stopped.status_code == 200, stopped.text
            assert stopped.json()["trial_stopped"] == "stop"
            assert (trial / "course.control").read_text(encoding="utf-8") == "stop"

            paused = await client.post("/studio/api/runs/probe-1/pause", json={})
            assert paused.status_code == 200, paused.text
            assert (trial / "course.control").read_text(encoding="utf-8") == "pause"

    asyncio.run(check())


def test_studio_exposes_autoresearch_ledger_controls(tmp_path):
    """UI 讀迴路狀態、寫 run.control；帳本不存在時不憑空建檔。"""
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    app = build_client(studio)
    root = tmp_path / "runs" / "autoresearch"

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            base = "/studio/api"
            assert (await client.get(f"{base}/autoresearch")).json() == {
                "available": False, "running": False, "control": None, "trial_count": 0}
            assert (await client.post(f"{base}/autoresearch/stop", json={})).status_code == 404
            assert not root.exists(), "a missing ledger must not be created by the UI"

            root.mkdir(parents=True)
            (root / "results.tsv").write_text("trial_id\tstatus\nprobe-1\tdone\nprobe-2\tdone\n", encoding="utf-8")
            status = (await client.get(f"{base}/autoresearch")).json()
            assert status["available"] and status["trial_count"] == 2 and status["control"] is None
            session = (await client.get(f"{base}/session")).json()
            assert session["autoresearch"]["trial_count"] == 2
            assert "autoresearch_control" in session["capabilities"]

            stopped = (await client.post(f"{base}/autoresearch/stop", json={})).json()
            assert stopped["control"] == "stop"
            assert (root / "run.control").read_text(encoding="utf-8") == "stop"
            cleared = (await client.post(f"{base}/autoresearch/clear", json={})).json()
            assert cleared["control"] is None and not (root / "run.control").exists()
            assert (await client.post(f"{base}/autoresearch/restart", json={})).status_code == 422

    asyncio.run(check())


def test_studio_detects_a_running_autoresearch_loop(tmp_path):
    """迴路持有 .autoresearch.lock 時，/session 要回報 running，UI 才顯示停止按鈕。"""
    from filelock import FileLock

    root = tmp_path / "runs" / "autoresearch"
    root.mkdir(parents=True)
    studio = Studio(tmp_path / "runs", torch.device("cpu"))
    assert studio.autoresearch_status()["running"] is False
    lock = FileLock(root / ".autoresearch.lock")
    lock.acquire()
    try:
        # Windows 的 msvcrt 鎖連本行程都擋；POSIX flock 允許同行程重複持鎖，故只驗 Windows。
        assert studio.autoresearch_status()["running"] is (sys.platform == "win32")
    finally:
        lock.release()
    assert studio.autoresearch_status()["running"] is False
