import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from hmac import compare_digest
import logging
import math
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal
from zipfile import BadZipFile

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictStr
from starlette.exceptions import HTTPException as StarletteHTTPException
import torch

from .artifact import MODEL_NAME
from .domain import MODULUS_PROFILES, PUBLIC_TASK, TASKS, WIDTHS, Values, parse_values, task_for
from .runtime import InspectionInputError, Result, Runtime

LOGGER = logging.getLogger(__name__)
MAX_BODY_BYTES = 16 * 1024


class SolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["NeuroRSA-Base"] = MODEL_NAME
    a: StrictStr | None
    b: StrictStr | None
    c: StrictStr | None
    task: Literal["multiply", "factor", "complete_a", "complete_b", "validate"] | None = None

    def values(self) -> Values:
        return solve_values(self.a, self.b, self.c, self.task)


def solve_values(a: str | None, b: str | None, c: str | None, task: str | None = None) -> Values:
    try:
        values = parse_values(a, b, c)
        inferred = task_for(values)
        if task is not None and PUBLIC_TASK.get(inferred, inferred) != task:
            raise ValueError("task does not match the supplied fields")
        return values
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["NeuroRSA-Base"] = MODEL_NAME
    c: StrictStr


class InspectRequest(SolveRequest):
    token_index: int | None = Field(default=None, ge=0, le=2 * max(MODULUS_PROFILES), strict=True)
    snapshot_loop: int | None = Field(default=None, ge=0, le=16, strict=True)
    restore: dict | None = None


class PackageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: StrictStr = Field(min_length=1, max_length=512)


class UnloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["NeuroRSA-Base"] = MODEL_NAME


class LimitJSONBody:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith(("/v1/", "/studio/api/")):
            await self.app(scope, receive, send)
            return
        body = bytearray()
        limit = 24 * 1024**2 if scope["path"].endswith("/inspect") else MAX_BODY_BYTES
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                response = JSONResponse(
                    {"status": "invalid_request", "detail": "request body exceeds the size limit"}, status_code=413
                )
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body"):
                break

        async def replay():
            nonlocal body
            if body is not None:
                message = {"type": "http.request", "body": bytes(body), "more_body": False}
                body = None
                return message
            return await receive()

        await self.app(scope, replay, send)


def create_app(runtime: Runtime | None = None, *, model_root: Path | None = None,
               device: torch.device | None = None, timeout: float = 15.0,
               queue_capacity: int = 8, enable_inspect: bool = False, admin_key: str | None = None) -> FastAPI:
    if not math.isfinite(timeout) or timeout <= 0 or queue_capacity < 0:
        raise ValueError("timeout must be positive and queue capacity cannot be negative")
    root = model_root.resolve() if model_root is not None else None
    selected_device = device or (runtime.device if runtime else torch.device("cpu"))
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="neurorsa-runtime")
    slots = BoundedSemaphore(queue_capacity + 1)
    management = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="NeuroRSA", version="0.1.0", lifespan=lifespan)
    app.add_middleware(LimitJSONBody)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = jsonable_encoder(exc.errors(), exclude={"ctx"}, custom_encoder={ValueError: str})
        status = {"status": "invalid_request"} if request.url.path.startswith("/v1/") else {}
        return JSONResponse({**status, "detail": detail}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        status = {}
        if request.url.path.startswith("/v1/") or request.url.path == "/health":
            status["status"] = "error" if exc.status_code >= 500 else "invalid_request"
        return JSONResponse({**status, "detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    def authorize_management(request: Request, x_api_key: str | None = Header(default=None)) -> None:
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers['host']}":
            raise HTTPException(403, "management and inspection require the service origin")
        if admin_key and (x_api_key is None or not compare_digest(x_api_key.encode(), admin_key.encode())):
            raise HTTPException(403, "management key is required")

    def current() -> Runtime:
        if runtime is None:
            raise HTTPException(503, "model is not loaded")
        return runtime

    async def run_model(call, *args, **kwargs):
        if not slots.acquire(blocking=False):
            raise HTTPException(503, "inference queue is full")
        try:
            job = pool.submit(call, *args, **kwargs)
        except RuntimeError as exc:
            slots.release()
            raise HTTPException(503, "inference executor is unavailable") from exc
        job.add_done_callback(lambda _: slots.release())
        pending = asyncio.wrap_future(job)
        try:
            return await asyncio.wait_for(pending, timeout=timeout)
        except TimeoutError as exc:
            job.cancel()
            raise HTTPException(504, "inference timed out") from exc
        except InspectionInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("NeuroRSA inference failed")
            raise HTTPException(500, "inference execution failed") from exc

    @app.get("/health")
    def health() -> dict:
        current()
        return {"status": "ready"}

    @app.get("/v1/status")
    def status() -> dict:
        selected = runtime
        return {
            "status": "ready" if selected else "unloaded",
            "model": MODEL_NAME if selected else None,
            "device": str(selected_device),
            "widths": selected.widths if selected else WIDTHS, "runtime_version": app.version,
            "backend": "pytorch", "torch": str(torch.__version__), "precision": "fp32",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        }

    @app.get("/v1/models")
    def models() -> dict:
        selected = runtime
        return {"data": [{
            **selected.metadata, "id": MODEL_NAME, "widths": selected.widths, "supported_tasks": TASKS,
        }]} if selected else {"data": []}

    @app.post("/v1/models/load", dependencies=[Depends(authorize_management)])
    async def load(request: PackageRequest) -> dict:
        nonlocal runtime
        if root is None:
            raise HTTPException(403, "model management has no trusted directory configured")
        relative = Path(request.path)
        if relative.is_absolute() or relative.drive:
            raise HTTPException(422, "package path must be relative to the trusted model directory")
        async with management:
            try:
                candidate = (root / relative).resolve()
                if not candidate.is_relative_to(root) or candidate.suffix.lower() != ".nrsa":
                    raise ValueError("invalid model package path")
                selected = await asyncio.to_thread(Runtime.from_package, candidate, selected_device, allow_legacy=False)
            except (BadZipFile, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                LOGGER.warning("Could not load model package: %s", exc)
                raise HTTPException(422, "model package could not be validated") from exc
            runtime = selected
        return {"status": "ready", "model": MODEL_NAME, **selected.metadata}

    @app.post("/v1/models/unload", dependencies=[Depends(authorize_management)])
    async def unload(_request: UnloadRequest) -> dict:
        nonlocal runtime
        async with management:
            runtime = None
        return {"status": "unloaded"}

    @app.post("/v1/solve")
    async def solve(request: SolveRequest) -> Result:
        values = request.values()
        return await run_model(current().solve, values)

    @app.post("/v1/classify")
    async def classify(request: ClassifyRequest) -> Result:
        values = solve_values(None, None, request.c)
        return await run_model(current().solve, values, classify=True)

    @app.post("/v1/inspect", dependencies=[Depends(authorize_management)])
    async def inspect(request: InspectRequest) -> dict:
        if not enable_inspect:
            raise HTTPException(403, "inspection is disabled")
        values = request.values()
        return await run_model(current().inspect, values, request.token_index,
                               snapshot_loop=request.snapshot_loop, restore=request.restore)

    return app
