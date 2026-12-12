from dataclasses import dataclass, field
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from safetensors import SafetensorError
from safetensors.torch import load as load_tensors, save as save_tensors
from torch.nn.functional import cosine_similarity

from .artifact import MODEL_NAME, load_package, run_package
from .domain import EXACT_PRIMALITY_BITS, FIELD_NAMES, PUBLIC_TASK, WIDTHS, Values, capacity_exceeded, invalid_reason, is_valid_candidate, task_for
from .encoding import MASK, decode, encode
from .model import NeuroRSA

MAX_SNAPSHOT_LENGTH = 100_000


class InspectionInputError(ValueError):
    pass


def configure_device(name: str) -> torch.device:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda:0" if name == "auto" and torch.cuda.is_available() else
                          "cpu" if name == "auto" else name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  (device.index is not None and device.index >= torch.cuda.device_count())):
        raise ValueError(f"CUDA device {name} is unavailable in this PyTorch environment")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.use_deterministic_algorithms(True)
    return device


@dataclass(frozen=True)
class Result:
    model: str
    task: str
    status: str
    verified: bool
    a: str | None
    b: str | None
    c: str | None
    reason: str | None = None
    verification_level: str = "unknown"
    model_prediction: str | None = None
    answer_source: str | None = None
    loops_executed: int = 0
    head_disagreement: bool = False
    model_ms: float = field(default=0.0, compare=False)
    verification_ms: float = field(default=0.0, compare=False)


class Runtime:
    def __init__(self, model: NeuroRSA, device: torch.device, metadata: dict | None = None):
        self.model = model.eval()
        self.device = device
        self.metadata = metadata or {}
        self.widths = getattr(getattr(model, "config", None), "widths", WIDTHS)

    @classmethod
    def from_package(cls, path: Path, device: torch.device, *, allow_legacy: bool = True) -> "Runtime":
        if path.is_dir():
            path = run_package(path)
        model, metadata = load_package(path, device, allow_legacy=allow_legacy)
        return cls(model, device, metadata)

    @torch.inference_mode()
    def solve(self, values: Values, *, classify: bool = False) -> Result:
        internal_task = task_for(values)
        if classify and internal_task != "reverse":
            raise ValueError("classification requires C alone")
        task = "classify" if classify else PUBLIC_TASK.get(internal_task, internal_task)
        if capacity_exceeded(values, self.widths):
            return self.result(task, "unsupported", values, "capacity_exceeded")

        started = perf_counter()
        reason = invalid_reason(values)
        verification_ms = (perf_counter() - started) * 1000
        if reason is not None:
            return self.result(task, "not RSA", values, reason, answer_source="verifier",
                               verification_ms=verification_ms)
        if task == "validate":
            return self.result(task, "RSA", values, answer_source="verifier", verification_ms=verification_ms,
                               verification_level=self.factor_verification(*values[:2]))

        started = perf_counter()
        tokens = encode(values, self.widths)
        classes, logits = self.model(torch.tensor([tokens], device=self.device))
        prediction = ("not RSA", "RSA")[classes[0].argmax().item()]
        predictions = logits[0].argmax(dim=-1).tolist()
        candidate = decode([pred if token == MASK else token for token, pred in zip(tokens, predictions)], self.widths)
        model_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        valid = is_valid_candidate(candidate)
        details = {
            "model_prediction": prediction, "loops_executed": getattr(getattr(self.model, "config", None), "loops", 0),
            "model_ms": model_ms, "verification_ms": verification_ms + (perf_counter() - started) * 1000,
        }
        if valid:
            a, b, c = candidate
            details["verification_level"] = self.factor_verification(a, b)
            if classify:
                return self.result(task, "RSA", values, answer_source="neural_model",
                                   head_disagreement=prediction != "RSA", **details)
            if task == "factor" and a > b:
                candidate = (b, a, c)
            return self.result(task, "RSA", candidate, answer_source="neural_model",
                               head_disagreement=prediction != "RSA", **details)
        return self.result(task, "not_solved", values, "candidate_failed_verification", **details)

    @torch.inference_mode()
    def inspect(self, values: Values, token_index: int | None = None, *,
                snapshot_loop: int | None = None, restore: dict | None = None) -> dict:
        internal_task = task_for(values)
        task = PUBLIC_TASK.get(internal_task, internal_task)
        if capacity_exceeded(values, self.widths):
            raise InspectionInputError("input exceeds the model capacity")
        if any(value is not None and value < 0 for value in values):
            raise InspectionInputError("negative inputs cannot be encoded for inspection")
        if token_index is not None and not 0 <= token_index <= sum(self.widths):
            raise InspectionInputError("token index exceeds the model capacity")
        tokens = encode(values, self.widths)
        trace = []
        request_tokens = torch.tensor([tokens], device=self.device)
        start_loop = 0
        if snapshot_loop is not None or restore is not None:
            identity = self.snapshot_identity(tokens)
        if restore is not None:
            start_loop, resume_state = self.restore_snapshot(identity, restore)
            classification, bits = self.model(request_tokens, trace=trace, start_loop=start_loop,
                                              resume_state=resume_state)
        else:
            classification, bits = self.model(request_tokens, trace=trace)
        states = []
        previous = None
        for step, latent in enumerate(trace, start=start_loop):
            summary = {
                "loop": step,
                "rms": latent.square().mean().sqrt().item(),
                "delta_rms": (latent - previous).square().mean().sqrt().item() if previous is not None else None,
                "cosine_similarity": cosine_similarity(latent.flatten(), previous.flatten(), dim=0).item()
                if previous is not None else None,
            }
            if hasattr(self.model, "readout"):
                classes, raw_bits = self.model.readout(latent[:, :len(tokens)])
                prediction = raw_bits[0].argmax(dim=-1).tolist()
                candidate = decode([bit if token == MASK else token for token, bit in zip(tokens, prediction)], self.widths)
                summary["model_prediction"] = ("not RSA", "RSA")[classes[0].argmax().item()]
                summary["candidate"] = dict(zip(FIELD_NAMES, map(str, candidate)))
            if token_index is not None:
                summary["activation"] = latent[0, token_index].tolist()
            states.append(summary)
            previous = latent
        response = {
            "model": MODEL_NAME,
            "task": task,
            "tokens": tokens,
            "token_index": token_index,
            "classification_logits": classification[0].tolist(),
            "bit_logits": bits[0].tolist(),
            "states": states,
        }
        if snapshot_loop is not None:
            index = snapshot_loop - start_loop
            if not 0 <= index < len(trace):
                raise InspectionInputError("requested snapshot loop was not executed")
            blob = save_tensors({"hidden": trace[index].cpu().contiguous()})
            response["snapshot"] = {
                **identity, "loop": snapshot_loop, "tensor_sha256": sha256(blob).hexdigest(),
                "tensor": base64.b64encode(blob).decode("ascii"),
            }
        return response

    def snapshot_identity(self, tokens: list[int]) -> dict:
        checksum = self.metadata.get("package_sha256")
        if checksum is None:
            raise InspectionInputError("snapshot requires an identified model package")
        return {
            "schema_version": 1, "model_sha256": checksum,
            "encoder_version": self.metadata.get("encoder_version", 1),
            "architecture_version": self.metadata.get("architecture_version", 1),
            "request_fingerprint": sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
            "shape": [1, len(tokens) + self.model.config.state_slots, self.model.config.hidden], "dtype": "fp32",
        }

    def restore_snapshot(self, identity: dict, snapshot: dict) -> tuple[int, torch.Tensor]:
        # Early slot-enabled snapshots omitted the slots in metadata only. The
        # tensor below must still match the full state of this exact package.
        slots = self.model.config.state_slots
        _, length, width = identity["shape"]
        if slots and snapshot.get("shape") == [1, length - slots, width]:
            snapshot = {**snapshot, "shape": identity["shape"]}
        if any(snapshot.get(key) != value for key, value in identity.items()):
            raise InspectionInputError("snapshot does not match this model, request or encoder")
        loop = snapshot.get("loop")
        blob = snapshot.get("tensor")
        if type(loop) is not int or not 0 <= loop <= self.model.config.loops:
            raise InspectionInputError("snapshot loop is out of range")
        _, tokens, hidden = identity["shape"]
        limit = max(MAX_SNAPSHOT_LENGTH, 4 * ((tokens * hidden * 4 + 1024 + 2) // 3))
        if not isinstance(blob, str) or len(blob) > limit:
            raise InspectionInputError("invalid snapshot size")
        try:
            raw = base64.b64decode(blob, validate=True)
            if sha256(raw).hexdigest() != snapshot.get("tensor_sha256"):
                raise InspectionInputError("snapshot tensor SHA-256 does not match")
            state = load_tensors(raw)["hidden"]
        except (KeyError, SafetensorError, ValueError) as exc:
            raise InspectionInputError("invalid snapshot tensor or checksum") from exc
        if list(state.shape) != identity["shape"] or state.dtype != torch.float32 or not torch.isfinite(state).all():
            raise InspectionInputError("snapshot shape, dtype or values are invalid")
        return loop, state.to(self.device)

    @staticmethod
    def factor_verification(a: int, b: int) -> str:
        return "exact" if max(a.bit_length(), b.bit_length()) <= EXACT_PRIMALITY_BITS else "probable_prime"

    @staticmethod
    def result(task: str, status: str, values: Values, reason: str | None = None,
               verification_level: str | None = None, **evidence) -> Result:
        fields = {key: str(value) if value is not None else None for key, value in zip(FIELD_NAMES, values)}
        verified = status in {"RSA", "not RSA"}
        return Result(MODEL_NAME, task, status, verified, **fields, reason=reason,
                      verification_level=verification_level or ("exact" if verified else "unknown"), **evidence)
