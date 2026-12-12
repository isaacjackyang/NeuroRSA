import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .cluster import artifact_checksums
from .runtime import configure_device
from .studio import CONTROL_FILE, TrainingRequest, read_progress, training_cli_arguments
from .telemetry import gpu_telemetry

RUN_ID = re.compile(r"cluster-[0-9a-f]{32}")


class ClusterClient:
    def __init__(self, url: str, key: str):
        endpoint = urlsplit(url)
        if not key or endpoint.scheme not in {"http", "https"} or not endpoint.hostname or endpoint.path not in {"", "/"}:
            raise ValueError("cluster URL and NEURORSA_CLUSTER_KEY are required")
        self.url, self.key = url.rstrip("/"), key

    def request(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        request = Request(self.url + path, data=data, headers={"X-API-Key": self.key, "Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            return json.load(response)


def training_process(directory: Path, job: dict, device: str) -> tuple[subprocess.Popen, Path]:
    log = directory / f"worker-attempt-{job['attempt']}.log"
    args = [sys.executable, "-X", "utf8", "-m", "neurorsa.cli", "train", "--output", str(directory),
            "--device", device, "--report-every", "5", "--control", str(directory / CONTROL_FILE)]
    configuration = job["configuration"]
    settings = TrainingRequest.model_validate(configuration).model_dump(exclude={"name", "device"})
    args.extend(training_cli_arguments(settings))
    if (directory / "checkpoint.pt").is_file():
        args.append("--resume")
    with log.open("ab") as stream:
        process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return process, log


def run_worker(client: ClusterClient, shared_runs: Path, worker_id: str, device_name: str, *,
               node_id: str | None = None, gpu_id: str | None = None, interval: float = 2.0,
               once: bool = False) -> None:
    import torch

    if interval <= 0:
        raise ValueError("heartbeat interval must be positive")
    device = configure_device(device_name)
    visible_index = (device.index or 0) if device.type == "cuda" else None
    node = node_id or socket.gethostname()
    if gpu_id is None and visible_index is not None:
        identifiers = gpu_telemetry()
        props = torch.cuda.get_device_properties(visible_index)
        uuid = str(getattr(props, "uuid", ""))
        match = next((row for row in identifiers if uuid and row["gpu_id"] == uuid), None)
        if match is None:
            match = next((row for row in identifiers if row["index"] == visible_index), None)
        gpu_id = match["gpu_id"] if match else str(device)
    gpu_id = gpu_id or "cpu"
    root = shared_runs.resolve()
    process = None
    job = None
    completion = None
    deadline = float("inf")
    try:
        while True:
            try:
                if completion is not None:
                    client.request(f"/cluster/runs/{job['id']}/finish", completion)
                    completion, job, process = None, None, None
                    if once:
                        return
                report = {"worker_id": worker_id, "node_id": node, "gpu_id": gpu_id}
                if visible_index is not None:
                    gpu = next((row for row in gpu_telemetry() if row["gpu_id"] == gpu_id), {})
                    total, used = gpu.get("vram_total_mib"), gpu.get("vram_used_mib")
                    report |= {"vram_total_mib": total,
                               "vram_free_mib": total - used if total is not None and used is not None else None}
                if job is not None:
                    points, detail = read_progress(log)
                    latest = points[-1] if points else {}
                    exit_code = process.poll() if process is not None else None
                    error = detail if exit_code not in {None, 0, 75, 76} else None
                    report |= {"lease": job["lease"], "step": latest.get("step", 0),
                               "samples_per_second": latest.get("samples_per_second"),
                               "memory_peak_mib": latest.get("memory_peak_mib"),
                               "checkpoint": "checkpoint.pt" if (directory / "checkpoint.pt").is_file() else None,
                               "error": error}
                assignment = client.request("/cluster/workers/heartbeat", report)
                deadline = monotonic() + assignment["lease_seconds"]
                if process is None and assignment["job"] is not None:
                    job = assignment["job"]
                    if not RUN_ID.fullmatch(job["id"]):
                        raise ValueError("coordinator returned an invalid run identifier")
                    directory = root / job["id"]
                    if directory.resolve().parent != root or not directory.is_dir():
                        failure = "run directory is unavailable on the shared path"
                        completion = {"worker_id": worker_id, "lease": job["lease"], "outcome": "failed", "error": failure}
                    else:
                        try:
                            process, log = training_process(directory, job, str(device))
                        except (OSError, ValueError) as exc:
                            completion = {"worker_id": worker_id, "lease": job["lease"],
                                          "outcome": "failed", "error": str(exc)[:600]}
                if process is None and job is None and once:
                    return
                if process is not None and completion is None and (code := process.poll()) is not None:
                    outcome = {0: "completed", 75: "paused", 76: "cancelled"}.get(code, "failed")
                    completion = {"worker_id": worker_id, "lease": job["lease"], "outcome": outcome}
                    if outcome == "completed":
                        try:
                            completion["checksums"] = artifact_checksums(directory)
                        except (OSError, ValueError) as exc:
                            completion |= {"outcome": "failed", "error": str(exc)[:600]}
                    elif outcome == "failed":
                        _, detail = read_progress(log)
                        completion["error"] = detail or f"training exited with code {code}"
            except HTTPError as exc:
                if exc.code not in {409, 500, 502, 503, 504}:
                    raise ValueError(f"coordinator rejected the worker with HTTP {exc.code}") from exc
                if exc.code == 409 and job is not None:
                    stop_child(process)
                    process, job, completion = None, None, None
                    if once:
                        return
                elif exc.code == 409 and once:
                    raise ValueError("worker identity or lease is already in use") from exc
            except (URLError, TimeoutError, ConnectionError):
                pass
            if job is not None and monotonic() >= deadline:
                stop_child(process)
                process, job, completion = None, None, None
                if once:
                    raise ValueError("coordinator could not renew the worker lease")
            sleep(min(interval, max(0.1, (deadline - monotonic()) / 3)))
    finally:
        stop_child(process)


def stop_child(process: subprocess.Popen | None) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
