from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from hashlib import file_digest, sha256
import json
from os import name as OS_NAME
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic, sleep
from typing import TypeVar
from zipfile import ZIP_DEFLATED, ZIP64_LIMIT, ZipFile

from safetensors import SafetensorError
from safetensors.torch import load, save_file
import torch

from .domain import TASKS, WIDTHS
from .encoding import CLS, MASK, ONE, PAD, ZERO
from .model import ARCHITECTURES, ModelConfig, NeuroRSA
from .quantization import (PRECISIONS, QUANTIZED_LAYERS, QUANTIZED_PRECISIONS, WEIGHT_QUANTIZATION,
                           per_row_codes, project_weight)

MODEL_NAME = "NeuroRSA-Base"
LEGACY_MANIFEST = {"name": MODEL_NAME, "version": "0.1.0", "format_version": 1}
FORMAT_VERSION = 2
VERSIONS = {"architecture_version": 1, "encoder_version": 1, "decoder_version": 1, "policy_version": 1}
ENCODER = {"widths": list(WIDTHS), "bit_order": "msb_first", "tokens": {
    "zero": ZERO, "one": ONE, "mask": MASK, "pad": PAD, "cls": CLS,
}}
DECODER = {"selection": "argmax", "classes": ["not RSA", "RSA"]}
WEIGHTS_FILE = "weights.safetensors"
Q4_STORAGE = "packed_nibbles_v1"
PACKAGE_NAME = re.compile(r"NeuroRSA-Base(?:-step-[0-9]+-[0-9a-f]{8})?\.nrsa")
SMALL_WEIGHTS_LIMIT = 160 * 1024**2
WEIGHTS_HEADER_LIMIT = 16 * 1024**2
ENTRY_LIMITS = {
    **{f"{name}.json": 4 * 1024**2 for name in
       ("manifest", "architecture", "encoder", "decoder", "runtime", "training_info", "benchmark")},
    WEIGHTS_FILE: 8 * 1024**3,
}
T = TypeVar("T")


def specification(config: ModelConfig) -> tuple[dict, dict]:
    versions = VERSIONS if config.widths == WIDTHS else {
        **VERSIONS, "architecture_version": 2, "encoder_version": 2, "policy_version": 2,
    }
    if config.ffn_hidden is not None or config.attention_hidden is not None:
        versions = {**versions, "architecture_version": 3}
    if config.experts > 1:
        versions = {**versions, "architecture_version": 4}
    if config.embedding_gain:
        versions = {**versions, "architecture_version": 5}
    if config.loop_gate_indices:
        versions = {**versions, "architecture_version": 6}
    return versions, {**ENCODER, "widths": list(config.widths)}


def retry_shared_file(operation: Callable[[], T]) -> T:
    # Windows can briefly deny opens or replacements while another process publishes a file.
    retry_until = monotonic() + 0.5
    while True:
        try:
            return operation()
        except PermissionError:
            if OS_NAME != "nt" or monotonic() >= retry_until:
                raise
            sleep(0.02)


def run_package(directory: Path) -> Path:
    metrics = directory / "metrics.json"
    name = f"{MODEL_NAME}.nrsa"
    try:
        record = retry_shared_file(metrics.read_bytes)
    except FileNotFoundError:
        pass
    else:
        name = json.loads(record).get("run", {}).get("package", name)
    if not isinstance(name, str) or not PACKAGE_NAME.fullmatch(name):
        raise ValueError("invalid active model name in the run record")
    path = directory / name
    if path.resolve().parent != directory.resolve():
        raise ValueError("active model is outside the run directory")
    return path


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        yield temporary_path
        retry_shared_file(lambda: temporary_path.replace(path))
    finally:
        temporary_path.unlink(missing_ok=True)


def export_model(path: Path, model: NeuroRSA, training: dict, benchmark: dict, *,
                 progress: Callable[[str, float], None] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = model.state_dict()
    packed = model.weight_bits == 4
    if packed and sum(value.numel() * 4 for value in weights.values()) > ENTRY_LIMITS[WEIGHTS_FILE]:
        raise ValueError("decoded model weights exceed the package size limit")
    if model.weight_bits is not None:
        layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, QUANTIZED_LAYERS)]
        if progress is not None:
            progress("quantize", 0)
        for index, (name, layer) in enumerate(layers, 1):
            key = f"{name}.weight"
            if packed:
                codes, lower, scale = per_row_codes(layer.weight.detach(), 4)
                codes = codes.to(torch.uint8)
                packed_codes = codes[:, ::2].contiguous()
                odd = codes[:, 1::2]
                packed_codes[:, :odd.size(1)].bitwise_or_(odd << 4)
                del weights[key]
                weights[f"{key}.codes"] = packed_codes.cpu()
                weights[f"{key}.lower"] = lower.cpu()
                weights[f"{key}.scale"] = scale.cpu()
            else:
                weights[key] = project_weight(layer.weight, model.weight_bits).cpu()
            if progress is not None:
                progress("quantize", index / len(layers))
    versions, encoder = specification(model.config)
    architecture = model.config.as_dict()
    if model.config.widths == WIDTHS:
        architecture.pop("modulus_bits")
    tested_widths = training.get("tested_widths", [list(model.config.widths)] if benchmark else [])
    metadata = {
        "manifest": {
            "model_id": MODEL_NAME, "format_version": FORMAT_VERSION,
            "architecture_id": ARCHITECTURES[model.config.kind], **versions,
            "supported_tasks": list(TASKS), "width_limits": list(model.config.widths),
            "tested_widths": tested_widths, "trained_loops": model.config.loops,
            "default_loops": model.config.loops, "dtype": "fp32",
            "training_run_id": training.get("run_id", path.parent.name),
            "benchmark_status": "evaluated" if benchmark else "not_evaluated",
        },
        "architecture": architecture,
        "encoder": encoder,
        "decoder": DECODER,
        "runtime": {"loops": model.config.loops, "precision": "fp32"},
        "training_info": training,
        "benchmark": benchmark,
    }
    if model.weight_bits is not None:
        metadata["manifest"]["weight_quantization"] = {
            "bits": model.weight_bits, "scheme": WEIGHT_QUANTIZATION,
        }
        if packed:
            metadata["manifest"]["weight_quantization"]["storage"] = Q4_STORAGE
    if progress is not None:
        progress("weights", 0)
    with TemporaryDirectory(dir=path.parent) as staging:
        weights_path = Path(staging) / WEIGHTS_FILE
        save_file({name: value.detach().cpu().contiguous() for name, value in weights.items()}, weights_path)
        size = weights_path.stat().st_size
        if size > ENTRY_LIMITS[WEIGHTS_FILE]:
            raise ValueError("model weights exceed the package size limit")
        with weights_path.open("rb") as source:
            metadata["manifest"]["weights_sha256"] = file_digest(source, "sha256").hexdigest()
        if progress is not None:
            progress("package", 0)
        with atomic_output(path) as temporary_path:
            level = 1 if size > SMALL_WEIGHTS_LIMIT else None
            with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED, compresslevel=level) as archive:
                for name, content in metadata.items():
                    archive.writestr(f"{name}.json", json.dumps(content, indent=2, allow_nan=False))
                if progress is None:
                    archive.write(weights_path, WEIGHTS_FILE)
                else:
                    with (weights_path.open("rb") as source,
                          archive.open(WEIGHTS_FILE, "w", force_zip64=size * 1.05 >= ZIP64_LIMIT) as destination):
                        copied = 0
                        while chunk := source.read(8 * 1024**2):
                            destination.write(chunk)
                            copied += len(chunk)
                            progress("package", copied / size)


def load_model(path: Path, device: torch.device, *, allow_legacy: bool = True) -> NeuroRSA:
    model, _ = load_package(path, device, allow_legacy=allow_legacy)
    return model


def read_package_metadata(archive: ZipFile, names: tuple[str, ...]) -> dict:
    entries = archive.infolist()
    if len(entries) != len(ENTRY_LIMITS) or {item.filename for item in entries} != ENTRY_LIMITS.keys():
        raise ValueError("invalid or duplicate model package entries")
    if any(item.file_size > ENTRY_LIMITS[item.filename] for item in entries):
        raise ValueError("model package entry exceeds its decoded size limit")
    metadata = {name: json.loads(archive.read(f"{name}.json")) for name in names}
    if not all(isinstance(value, dict) for value in metadata.values()):
        raise ValueError("model package metadata must be JSON objects")
    weights_size = archive.getinfo(WEIGHTS_FILE).file_size
    manifest = metadata["manifest"]
    quantized_bits(manifest)
    packed = manifest.get("weight_quantization", {}).get("storage") == Q4_STORAGE
    if packed or weights_size > SMALL_WEIGHTS_LIMIT:
        # Check the decompressed size against the declared model before reading large tensors.
        config = ModelConfig(**metadata["architecture"])
        with torch.device("meta"):
            sample = NeuroRSA(replace(config, blocks=1))
        q4_weights = {f"{name}.weight" for name, layer in sample.named_modules() if isinstance(layer, QUANTIZED_LAYERS)}
        tensor_size = decoded_size = 0
        for name, tensor in sample.named_parameters():
            count = config.blocks if name.startswith("blocks.") else 1
            size = tensor.numel() * 4
            decoded_size += size * count
            if packed and name in q4_weights:
                rows, columns = tensor.shape
                size = rows * ((columns + 1) // 2 + 8)
            tensor_size += size * count
        if decoded_size > ENTRY_LIMITS[WEIGHTS_FILE]:
            raise ValueError("decoded model weights exceed the package size limit")
        if not tensor_size < weights_size <= tensor_size + WEIGHTS_HEADER_LIMIT:
            raise ValueError("model weight size does not match the package architecture")
    return metadata


def quantized_bits(manifest: dict) -> int | None:
    if "weight_quantization" not in manifest:
        return None
    quantization = manifest["weight_quantization"]
    if (not isinstance(quantization, dict) or quantization.get("scheme") != WEIGHT_QUANTIZATION
        or type(quantization.get("bits")) is not int or quantization["bits"] not in QUANTIZED_PRECISIONS.values()):
        raise ValueError("unsupported model weight quantization")
    if "storage" in quantization and (quantization["storage"] != Q4_STORAGE or quantization["bits"] != 4):
        raise ValueError("unsupported packed weight storage")
    return quantization["bits"]


def unpack_q4(model: NeuroRSA, weights: dict[str, torch.Tensor]) -> None:
    for name, layer in model.named_modules():
        if not isinstance(layer, QUANTIZED_LAYERS):
            continue
        key = f"{name}.weight"
        rows, columns = layer.weight.shape
        codes = weights.pop(f"{key}.codes", None)
        lower = weights.pop(f"{key}.lower", None)
        scale = weights.pop(f"{key}.scale", None)
        if (key in weights or codes is None or codes.dtype != torch.uint8 or codes.shape != (rows, (columns + 1) // 2)
                or any(t is None or t.dtype != torch.float32 or t.shape != (rows, 1)
                       or not torch.isfinite(t).all().item() for t in (lower, scale))
                or (scale <= 0).any().item() or (lower > 0).any().item()
                or (columns % 2 and (codes[:, -1] >> 4).any().item())):
            raise ValueError("invalid packed Q4 tensors for " + key)
        weight = torch.empty(rows, columns, dtype=torch.float32, device="cpu")
        weight[:, ::2] = lower + (codes & 15) * scale
        weight[:, 1::2] = lower + (codes[:, :columns // 2] >> 4) * scale
        weights[key] = weight


def package_summary(path: Path) -> dict:
    with ZipFile(path) as archive:
        metadata = read_package_metadata(archive, ("manifest", "architecture", "training_info"))
    manifest = metadata["manifest"]
    if manifest != LEGACY_MANIFEST and (manifest.get("model_id"), manifest.get("format_version")) != (MODEL_NAME, FORMAT_VERSION):
        raise ValueError("unsupported model package")
    architecture = ModelConfig(**metadata["architecture"])
    info = metadata["training_info"]
    training = info.get("training")
    step = info.get("step")
    bits = quantized_bits(manifest)
    precision = training.get("precision") if isinstance(training, dict) else None
    if bits is not None:
        precision = f"q{bits}"
    elif precision not in PRECISIONS:
        precision = "fp32"
    summary = {"architecture": architecture.as_dict(), "step": step if type(step) is int else None, "precision": precision}
    if info.get("scope") == "adaptive_research" and isinstance(info.get("run_id"), str):
        summary["study_id"] = info["run_id"]
    return summary


def load_package(path: Path, device: torch.device, *, allow_legacy: bool) -> tuple[NeuroRSA, dict]:
    with path.open("rb") as source:
        source.seek(0, 2)
        if source.tell() > sum(ENTRY_LIMITS.values()) + 1024**2:
            raise ValueError("model package exceeds the archive size limit")
        source.seek(0)
        package_hash = file_digest(source, "sha256").hexdigest()
        with ZipFile(source) as archive:
            metadata = read_package_metadata(archive,
                ("manifest", "architecture", "encoder", "decoder", "runtime", "training_info", "benchmark"))
            manifest = metadata["manifest"]
            quantized_bits(manifest)
            legacy = manifest == LEGACY_MANIFEST
            if legacy and not allow_legacy:
                raise ValueError("legacy model package lacks required weight integrity metadata")
            config = ModelConfig(**metadata["architecture"])
            versions, encoder = specification(config)
            if metadata["encoder"] != encoder or metadata["decoder"] != DECODER:
                raise ValueError("unsupported encoder or decoder specification")
            if legacy and (config.kind != "looped" or config.h0_alpha is not None or config.widths != WIDTHS):
                raise ValueError("legacy packages only support the original looped architecture")
            if metadata["runtime"] != {"loops": config.loops, "precision": "fp32"}:
                raise ValueError("runtime settings disagree with the model architecture")
            weight_bytes = archive.read(WEIGHTS_FILE)

    if not legacy:
        expected = {
            "model_id": MODEL_NAME, "format_version": FORMAT_VERSION, "architecture_id": ARCHITECTURES[config.kind],
            **versions, "supported_tasks": list(TASKS), "width_limits": list(config.widths),
            "trained_loops": config.loops, "default_loops": config.loops, "dtype": "fp32",
            "benchmark_status": "evaluated" if metadata["benchmark"] else "not_evaluated",
        }
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("unsupported or inconsistent NeuroRSA package manifest")
        widths = manifest.get("tested_widths")
        if not isinstance(widths, list) or any(
            not isinstance(width, list) or len(width) != len(WIDTHS)
            or any(type(bits) is not int or not 1 <= bits <= limit for bits, limit in zip(width, config.widths))
            for width in widths
        ):
            raise ValueError("invalid tested widths in the package manifest")
        if not isinstance(manifest.get("training_run_id"), str) or not manifest["training_run_id"]:
            raise ValueError("model package must identify its training run")
        if manifest.get("weights_sha256") != sha256(weight_bytes).hexdigest():
            raise ValueError("model weight SHA-256 does not match the manifest")

    try:
        weights = load(weight_bytes)
    except SafetensorError as exc:
        raise ValueError("model weights are not a valid SafeTensors file") from exc
    del weight_bytes
    # Loading a model must not advance the caller's training RNG.
    with torch.device("meta"):
        model = NeuroRSA(config)
    if manifest.get("weight_quantization", {}).get("storage") == Q4_STORAGE:
        unpack_q4(model, weights)
    if any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all() for tensor in weights.values()):
        raise ValueError("model weights must be finite FP32 tensors")
    model.load_state_dict(weights, strict=True, assign=True)
    # Non-persistent position buffers are initialized by the constructor rather than the package.
    for name, values in model.input_metadata().items():
        setattr(model, name, torch.tensor(values))
    return model.to(device=device).eval(), {
        **manifest, "package_sha256": package_hash, "weight_integrity_verified": not legacy,
    }
