import asyncio
from concurrent.futures import ThreadPoolExecutor
import socket
from threading import Thread
from time import monotonic, sleep

from fastapi import HTTPException
from filelock import FileLock
import pytest
import uvicorn

from neurorsa.cluster import Completion, Orchestrator, WorkerStatus, cluster_app
from neurorsa.studio import TrainingRequest
from neurorsa.worker import ClusterClient, run_worker


def test_expired_lease_is_reassigned_and_stale_completion_rejected(tmp_path):
    now = [0.0]
    root = tmp_path / "runs"
    state = tmp_path / "coordinator.json"
    coordinator = Orchestrator(state, root, lease_seconds=5, clock=lambda: now[0])
    submitted = coordinator.submit(TrainingRequest(steps=2))
    first = WorkerStatus(worker_id="worker-a", node_id="node-a", gpu_id="cuda:0")
    second = WorkerStatus(worker_id="worker-b", node_id="node-b", gpu_id="cuda:0")
    old = coordinator.heartbeat(first)["job"]
    assert old["status"] == "reserved"
    assert coordinator.heartbeat(first.model_copy(update={"lease": old["lease"]}))["job"]["status"] == "running"
    now[0] = 6.0
    coordinator = Orchestrator(state, root, lease_seconds=5, clock=lambda: now[0])
    with FileLock(root / old["id"] / ".train.lock"):
        assert coordinator.heartbeat(second)["job"] is None
    new = coordinator.heartbeat(second)["job"]
    assert new["id"] == old["id"] == submitted["id"]
    assert new["attempt"] == 2 and new["lease"] != old["lease"]
    with pytest.raises(HTTPException) as rejected:
        coordinator.finish(old["id"], Completion(worker_id=first.worker_id, lease=old["lease"], outcome="completed"))
    assert rejected.value.status_code == 409
    states = {item["worker_id"]: item["status"] for item in coordinator.status()["workers"]}
    assert states == {"worker-a": "offline", "worker-b": "reserved"}
    result = coordinator.finish(new["id"], Completion(worker_id=second.worker_id, lease=new["lease"], outcome="completed"))
    assert result["status"] == "queued"
    assert result["error"] and not result["checksums"]


def test_resumed_run_keeps_attempt_numbers_and_has_a_fresh_retry_limit(tmp_path):
    root = tmp_path / "runs"
    coordinator = Orchestrator(tmp_path / "state.json", root)
    run_id = coordinator.submit(TrainingRequest(steps=2))["id"]
    worker = WorkerStatus(worker_id="worker-a", node_id="node-a", gpu_id="cuda:0")
    original = coordinator.heartbeat(worker)["job"]
    assert original["attempt"] == 1
    (root / run_id / "checkpoint.pt").touch()
    assert coordinator.control(run_id, "pause")["status"] == "pausing"
    paused = coordinator.finish(run_id, Completion(worker_id=worker.worker_id,
                                                     lease=original["lease"], outcome="paused"))
    assert paused["status"] == "paused"
    assert coordinator.control(run_id, "resume")["attempt"] == 1

    for attempt, expected_state in ((2, "queued"), (3, "queued"), (4, "failed")):
        assignment = coordinator.heartbeat(worker)["job"]
        assert assignment["attempt"] == attempt
        finished = coordinator.finish(run_id, Completion(worker_id=worker.worker_id,
                                                          lease=assignment["lease"], outcome="failed"))
        assert finished["status"] == expected_state
    assert coordinator.heartbeat(worker)["job"] is None


def test_service_start_reads_latest_state_after_acquiring_ownership(tmp_path):
    path = tmp_path / "state.json"
    root = tmp_path / "runs"
    previous = Orchestrator(path, root)
    replacement = Orchestrator(path, root)
    created = previous.submit(TrainingRequest(steps=2))
    app = cluster_app(replacement, "local-test-key")

    async def check_after_startup():
        async with app.router.lifespan_context(app):
            assert replacement.status()["runs"] == [created]

    asyncio.run(check_after_startup())


def test_four_local_workers_train_independently_and_verify_shared_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    root = tmp_path / "shared"
    coordinator = Orchestrator(tmp_path / "state.json", root, lease_seconds=30)
    config = {"hidden": 8, "heads": 2, "blocks": 1, "loops": 2, "steps": 1, "batch_size": 8, "precision": "fp32"}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        app = cluster_app(coordinator, "integration-test-key")
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        server_thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        server_thread.start()
        end = monotonic() + 10
        try:
            while not server.started and monotonic() < end:
                sleep(0.05)
            assert server.started
            client = ClusterClient(f"http://127.0.0.1:{sock.getsockname()[1]}", "integration-test-key")
            runs = [client.request("/cluster/runs", config | {"seed": 100 + i}) for i in range(4)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                workers = [
                    pool.submit(run_worker, client, root, f"cpu-worker-{i}", "cpu",
                                node_id=f"test-node-{i // 2}", gpu_id=f"cpu-slot-{i % 2}", interval=0.25, once=True)
                    for i in range(4)
                ]
                for worker in workers:
                    worker.result(timeout=90)
            status = client.request("/cluster/status")
            completed = {item["id"]: item for item in status["runs"]}
            assert set(completed) == {run["id"] for run in runs}
            assert len(status["workers"]) == 4
            assert all(worker["error"] is None for worker in status["workers"])
            assert len({item["last_worker_id"] for item in completed.values()}) == 4
            for run_id, job in completed.items():
                assert job["status"] == "completed" and job["attempt"] == 1, job
                assert len(job["checksums"]) == 3 and (root / run_id / "dataset" / "manifest.json").is_file()
        finally:
            server.should_exit = True
            server_thread.join(timeout=10)
