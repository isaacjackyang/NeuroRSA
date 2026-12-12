from collections.abc import Callable
from contextlib import asynccontextmanager
from hashlib import file_digest
from hmac import compare_digest
import json
from pathlib import Path
from threading import Lock
from time import time
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException
from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field

from .artifact import atomic_output, retry_shared_file, run_package
from .dataset_store import write_json
from .studio import CONTROL_FILE, TrainingRequest

LEASED = {"reserved", "running", "pausing", "cancelling"}
MAX_ATTEMPTS_PER_RESUME = 3


class WorkerStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    worker_id: str = Field(pattern=r"^[\w.-]{1,80}$")
    node_id: str = Field(min_length=1, max_length=80)
    gpu_id: str = Field(min_length=1, max_length=100)
    vram_total_mib: int | None = Field(default=None, ge=0)
    vram_free_mib: int | None = Field(default=None, ge=0)
    step: int = Field(default=0, ge=0)
    samples_per_second: float | None = Field(default=None, ge=0)
    memory_peak_mib: float | None = Field(default=None, ge=0)
    checkpoint: str | None = Field(default=None, max_length=120)
    error: str | None = Field(default=None, max_length=600)
    lease: str | None = Field(default=None, max_length=80)


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    worker_id: str
    lease: str
    outcome: Literal["completed", "paused", "cancelled", "failed"]
    checksums: dict[str, str] = Field(default_factory=dict, max_length=3)
    error: str | None = Field(default=None, max_length=600)


def artifact_checksums(directory: Path) -> dict[str, str]:
    checksums = {}
    for name in (run_package(directory).name, "metrics.json", "checkpoint.pt"):
        with (directory / name).open("rb") as source:
            checksums[name] = file_digest(source, "sha256").hexdigest()
    return checksums


class Orchestrator:
    def __init__(self, state: Path, shared_runs: Path, *, lease_seconds: float = 30.0,
                 clock: Callable[[], float] = time):
        if lease_seconds <= 0:
            raise ValueError("lease duration must be positive")
        self.state = state
        self.root = shared_runs.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state.parent.mkdir(parents=True, exist_ok=True)
        self.lease_seconds = lease_seconds
        self.clock = clock
        self.lock = Lock()
        self.reload()

    def reload(self) -> None:
        try:
            saved = json.loads(retry_shared_file(self.state.read_bytes))
        except FileNotFoundError:
            self.jobs, self.workers = {}, {}
        else:
            self.jobs, self.workers = saved["jobs"], saved["workers"]

    def save(self) -> None:
        write_json(self.state, {"jobs": self.jobs, "workers": self.workers})

    def can_reserve(self, job: dict) -> bool:
        try:
            with FileLock(self.root / job["id"] / ".train.lock", timeout=0):
                return True
        except Timeout:
            return False

    def expire(self, now: float) -> None:
        for run_id, job in self.jobs.items():
            if job["status"] not in LEASED or job["lease_until"] > now:
                continue
            job["error"] = "worker heartbeat expired"
            if job["status"] == "cancelling":
                status = "cancelled"
            elif job["status"] == "pausing" and (self.root / run_id / "checkpoint.pt").is_file():
                status = "paused"
            else:
                status = "queued" if has_attempts_left(job) else "failed"
            job.update(status=status, lease=None, worker_id=None, lease_until=None)

    def submit(self, request: TrainingRequest) -> dict:
        with self.lock:
            run_id = "cluster-" + uuid4().hex
            directory = self.root / run_id
            directory.mkdir()
            parameters = request.model_dump(exclude={"name", "device"})
            self.jobs[run_id] = {
                "id": run_id, "name": request.name or run_id, "configuration": parameters, "status": "queued",
                "attempt": 0, "lease": None, "lease_until": None, "worker_id": None, "error": None,
                "queued_at": self.clock(), "checksums": {},
            }
            self.save()
            return self.public_job(self.jobs[run_id])

    def heartbeat(self, report: WorkerStatus) -> dict:
        with self.lock:
            now = self.clock()
            self.expire(now)
            for existing in self.workers.values():
                if (existing["worker_id"] != report.worker_id and existing["node_id"] == report.node_id
                    and existing["gpu_id"] == report.gpu_id and existing["heartbeat"] + self.lease_seconds > now):
                    raise HTTPException(409, "another worker already owns this node and device")
            worker = self.workers.get(report.worker_id)
            if worker and (worker["node_id"], worker["gpu_id"]) != (report.node_id, report.gpu_id):
                raise HTTPException(409, "worker identity cannot change devices")
            self.workers[report.worker_id] = report.model_dump(exclude={"lease"}) | {"heartbeat": now}
            owned = next((job for job in self.jobs.values() if job["worker_id"] == report.worker_id
                          and job["status"] in LEASED), None)
            if report.lease is not None:
                if owned is None or owned["lease"] != report.lease:
                    self.save()
                    raise HTTPException(409, "worker lease is no longer valid")
                owned["lease_until"] = now + self.lease_seconds
                if owned["status"] == "reserved":
                    owned["status"] = "running"
            elif owned is not None:
                # The previous process must first lose its lease.
                self.save()
                raise HTTPException(409, "worker has an outstanding lease")
            else:
                queued = sorted((job for job in self.jobs.values() if job["status"] == "queued"),
                                key=lambda job: job["queued_at"])
                owned = next((job for job in queued if self.can_reserve(job)), None)
                if owned is not None:
                    control = self.root / owned["id"] / CONTROL_FILE
                    control.unlink(missing_ok=True)
                    owned.update(status="reserved", attempt=owned["attempt"] + 1,
                                 worker_id=report.worker_id, lease=uuid4().hex,
                                 lease_until=now + self.lease_seconds, error=None)
            self.save()
            assignment = self.public_job(owned) | {"lease": owned["lease"]} if owned is not None else None
            return {"job": assignment, "lease_seconds": self.lease_seconds}

    def finish(self, run_id: str, report: Completion) -> dict:
        with self.lock:
            self.expire(self.clock())
            job = self.jobs.get(run_id)
            if (job is None or job["lease"] != report.lease or job["worker_id"] != report.worker_id
                or job["status"] not in LEASED):
                raise HTTPException(409, "worker no longer owns this run")
            outcome, error = report.outcome, report.error
            directory = self.root / run_id
            if outcome == "completed":
                try:
                    hashes = artifact_checksums(directory)
                    metrics = json.loads((directory / "metrics.json").read_bytes())
                    if hashes != report.checksums or metrics["run"]["step"] != job["configuration"]["steps"]:
                        raise ValueError("completion checksums or step count disagree")
                    job["checksums"] = hashes
                except (OSError, ValueError, KeyError) as exc:
                    outcome, error = "failed", str(exc)
            if outcome == "paused" and not (directory / "checkpoint.pt").is_file():
                outcome, error = "failed", "paused run has no checkpoint"
            if outcome == "failed" and has_attempts_left(job):
                outcome = "queued"
            job.update(status=outcome, last_worker_id=report.worker_id, worker_id=None, lease=None,
                       lease_until=None, error=error)
            self.save()
            return self.public_job(job)

    def control(self, run_id: str, action: str) -> dict:
        with self.lock:
            self.expire(self.clock())
            job = self.jobs.get(run_id)
            if job is None:
                raise HTTPException(404, "run was not found")
            if action == "resume" and job["status"] == "paused":
                if not (self.root / run_id / "checkpoint.pt").is_file():
                    raise HTTPException(409, "paused run has no checkpoint")
                job.update(status="queued", attempt_limit=job["attempt"] + MAX_ATTEMPTS_PER_RESUME,
                           queued_at=self.clock(), error=None)
            elif action == "cancel" and job["status"] in {"queued", "paused"}:
                job["status"] = "cancelled"
            elif action in {"pause", "cancel"} and job["status"] in {"reserved", "running", "pausing"}:
                with atomic_output(self.root / run_id / CONTROL_FILE) as target:
                    target.write_text(action, encoding="utf-8")
                job["status"] = "pausing" if action == "pause" else "cancelling"
            else:
                raise HTTPException(409, "action is incompatible with the run state")
            self.save()
            return self.public_job(job)

    @staticmethod
    def public_job(job: dict) -> dict:
        return {key: value for key, value in job.items() if key not in {"lease", "attempt_limit"}}

    def status(self) -> dict:
        with self.lock:
            now = self.clock()
            self.expire(now)
            self.save()
            workers = []
            for worker in self.workers.values():
                job = next((job for job in self.jobs.values() if job["worker_id"] == worker["worker_id"]), None)
                online = worker["heartbeat"] + self.lease_seconds > now
                workers.append({**worker, "online": online, "run_id": job["id"] if job else None,
                                "status": job["status"] if online and job else "idle" if online else "offline"})
            return {"runs": [self.public_job(job) for job in self.jobs.values()], "workers": workers}


def has_attempts_left(job: dict) -> bool:
    return job["attempt"] < job.get("attempt_limit", MAX_ATTEMPTS_PER_RESUME)


def cluster_app(orchestrator: Orchestrator, api_key: str) -> FastAPI:
    if not api_key:
        raise ValueError("NEURORSA_CLUSTER_KEY is required")
    @asynccontextmanager
    async def lifespan(_app):
        with FileLock(orchestrator.state.with_suffix(".lock"), timeout=0):
            orchestrator.reload()
            yield

    app = FastAPI(title="NeuroRSA Orchestrator", lifespan=lifespan)

    def authenticate(x_api_key: str = Header(default="")) -> None:
        if not compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(403, "cluster key is required")

    @app.get("/cluster/status", dependencies=[Depends(authenticate)])
    def status():
        return orchestrator.status()

    @app.post("/cluster/runs", status_code=201, dependencies=[Depends(authenticate)])
    def submit(request: TrainingRequest):
        return orchestrator.submit(request)

    @app.post("/cluster/workers/heartbeat", dependencies=[Depends(authenticate)])
    def heartbeat(report: WorkerStatus):
        return orchestrator.heartbeat(report)

    @app.post("/cluster/runs/{run_id}/finish", dependencies=[Depends(authenticate)])
    def finish(run_id: str, report: Completion):
        return orchestrator.finish(run_id, report)

    @app.post("/cluster/runs/{run_id}/{action}", dependencies=[Depends(authenticate)])
    def control(run_id: str, action: Literal["pause", "resume", "cancel"]):
        return orchestrator.control(run_id, action)

    return app
