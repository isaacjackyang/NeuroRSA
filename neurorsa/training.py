from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import gc
from hashlib import file_digest, sha256
from itertools import count
import json
import math
from pathlib import Path
import platform
import random
import re
import subprocess
from time import perf_counter
from uuid import uuid4

from filelock import FileLock, Timeout
import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from .adaptive_sampling import AdaptiveSampler, SAMPLING_POLICIES
from .artifact import MODEL_NAME, atomic_output, export_model, load_package, retry_shared_file, run_package
from .benchmark import RECENT_EVALUATION_ANSWERS, evaluate, latency_sample
from .data import DATA_VERSION, DEFAULT_TRAIN_PRIMES, DEFAULT_VALIDATION_PRIMES
from .dataset_store import ensure_dataset, json_hash, write_json
from .domain import WIDTHS
from .encoding import IGNORE
from .external_data import ensure_external_dataset
from .model import ModelConfig, NeuroRSA, ROUTER_BALANCE_WEIGHT, collect_router_losses, routing_loss
from .quantization import PRECISIONS, QUANTIZED_PRECISIONS
from .telemetry import peak_ram_mib

CHECKPOINT_VERSION = 2
SAVE_PROGRESS_FILE = "save-progress.json"
FINAL_EVALUATION_FILE = "final-evaluation.json"
LIVE_LOSS_HISTORY = 10_000
LIVE_VALIDATION_HISTORY = 256


def training_device_names(value: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in value.split(","))
    if len(names) > 1 and (len(set(names)) != len(names) or not all(
            re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]*)", name) for name in names)):
        raise ValueError("split training requires distinct devices, e.g. cuda:0,cuda:1 or cpu,cuda:0")
    return names


def block_partition(blocks: int, device_count: int, value: str | None) -> tuple[int, ...]:
    if value is None:
        if blocks < device_count:
            raise ValueError("training needs at least one block per selected device")
        per_device, remainder = divmod(blocks, device_count)
        return tuple(per_device + (index < remainder) for index in range(device_count))
    if device_count > 1 and re.fullmatch(r"[0-9]+(?:\s*,\s*[0-9]+)*", value.strip()):
        counts = tuple(map(int, value.split(",")))
        if len(counts) == device_count and min(counts) >= 1 and sum(counts) == blocks:
            return counts
    raise ValueError("blocks per device must list one positive count per selected device and sum to --blocks")


def memory_partition(model: NeuroRSA, devices: tuple[torch.device, ...], batch_size: int,
                     offload_activations: bool) -> tuple[int, ...]:
    """Estimate how many blocks fit above the allocator's available-memory reserve."""
    config = model.config
    model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    block_bytes = sum(p.numel() * p.element_size() for p in model.blocks[0].parameters())
    batch_tokens = batch_size * (sum(config.widths) + 1)
    workspace = 4 * batch_tokens * (4 * config.hidden + 3 * config.intermediate_size + 3 * config.attention_size)
    # Parameters, gradients and AdamW moments are all stored in FP32, including for QAT.
    shared = 4 * (model_bytes - config.blocks * block_bytes)
    per_block = 4 * block_bytes
    if not offload_activations:
        per_block += 4 * batch_tokens * config.hidden * config.loops
    counts = {}
    remaining = config.blocks
    for gpu in devices:
        if gpu.type != "cuda" or not remaining:
            continue
        free, _ = torch.cuda.mem_get_info(gpu)
        budget = free - max(256 * 1024**2, free // 5) - workspace - shared
        counts[gpu] = min(remaining, max(0, budget // per_block))
        remaining -= counts[gpu]
    return tuple(remaining if selected.type == "cpu" else counts.get(selected, 0) for selected in devices)


def is_cuda_oom(error: RuntimeError) -> bool:
    message = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(text in message for text in (
        "cuda out of memory", "cuda error: out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
    ))


def release_cuda_memory() -> None:
    # Call only after the failed attempt and its exception traceback have gone out of scope.
    gc.collect()
    torch.cuda.empty_cache()


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    batch_size: int
    learning_rate: float
    data_seed: int | None = None
    train_primes: int = DEFAULT_TRAIN_PRIMES
    validation_primes: int = DEFAULT_VALIDATION_PRIMES
    validation_every: int = 250
    accumulation_steps: int = 1
    precision: str = "fp32"
    task: str | None = None
    held_out_c_bits: int | None = None
    dataset: str | None = None
    eval_relations: int = 16
    sampling: str = "uniform"

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**63 or (self.data_seed is not None and not 0 <= self.data_seed < 2**63):
            raise ValueError("seeds must be in [0, 2**63)")
        if min(self.batch_size, self.validation_every, self.accumulation_steps) < 1:
            raise ValueError("batch size, validation cadence and accumulation must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
        if self.eval_relations < 1:
            raise ValueError("eval_relations must be positive")
        if self.sampling not in SAMPLING_POLICIES:
            raise ValueError(f"sampling must be one of {', '.join(SAMPLING_POLICIES)}")


class TrainingInterrupted(Exception):
    def __init__(self, state: str, step: int):
        super().__init__(f"training {state} at optimizer step {step}")
        self.state, self.step = state, step


def numeric_per_sample(bits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    count = targets.ne(IGNORE).sum(dim=1)
    per_bit = cross_entropy(bits.transpose(1, 2), targets, ignore_index=IGNORE, reduction="none")
    return per_bit.sum(dim=1) / count.clamp_min(1), count


def losses(classes: Tensor, bits: Tensor, labels: Tensor, targets: Tensor,
           tasks: Tensor | None = None, *, legacy: bool = False) -> tuple[Tensor, Tensor]:
    classification = cross_entropy(classes, labels)
    per_sample, counts = numeric_per_sample(bits, targets)
    if legacy:
        return classification, (per_sample * counts).sum() / counts.sum().clamp_min(1)
    valid = counts > 0
    if tasks is None:
        return classification, per_sample.sum() / valid.sum().clamp_min(1)
    if not valid.any():
        return classification, per_sample.sum()
    group_means = [per_sample[valid & (tasks == task)].mean() for task in tasks[valid].unique()]
    return classification, torch.stack(group_means).mean()


def training_environment(device: torch.device) -> dict:
    package = Path(__file__).resolve().parent
    digest = sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    commit = None
    repo = package.parent
    lock_path = repo / ("requirements-cuda.lock" if device.type == "cuda" else "requirements.lock")
    if (repo / ".git").exists():
        try:
            result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                                    capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                commit = result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {
        "python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
        "torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "commit": commit, "source_sha256": digest.hexdigest(),
        "dependency_lock": lock_path.name if lock_path.is_file() else None,
        "dependency_lock_sha256": sha256(lock_path.read_bytes()).hexdigest() if lock_path.is_file() else None,
    }


def rng_states(device: torch.device, extra_devices: tuple[torch.device, ...] = ()) -> dict:
    engine, values, offset, has_gauss, gauss = np.random.get_state()
    states = {
        "python": random.getstate(), "numpy": (engine, values.tolist(), offset, has_gauss, gauss),
        "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if extra_devices:
        states["torch_cuda_extra"] = {str(gpu): torch.cuda.get_rng_state(gpu) for gpu in extra_devices if gpu.type == "cuda"}
    return states


def restore_rng(states: dict, device: torch.device, extra_devices: tuple[torch.device, ...] = ()) -> None:
    random.setstate(states["python"])
    engine, values, offset, has_gauss, gauss = states["numpy"]
    np.random.set_state((engine, np.asarray(values, dtype=np.uint32), offset, has_gauss, gauss))
    torch.set_rng_state(states["torch_cpu"])
    if device.type == "cuda" and states["torch_cuda"] is not None:
        torch.cuda.set_rng_state(states["torch_cuda"], device)
    extras = states.get("torch_cuda_extra", {})
    for gpu in extra_devices:
        if gpu.type == "cuda" and str(gpu) in extras:
            torch.cuda.set_rng_state(extras[str(gpu)], gpu)


def save_checkpoint(path: Path, payload: dict, *, on_verify: Callable[[], None] | None = None) -> None:
    with atomic_output(path) as temporary_path:
        torch.save(payload, temporary_path)
        if on_verify is not None:
            on_verify()
        written = torch.load(temporary_path, map_location="cpu", weights_only=True)
        if (written["step"], written["configuration_sha256"]) != (payload["step"], payload["configuration_sha256"]):
            raise ValueError("checkpoint validation failed")


def checkpoint_configuration(checkpoint: dict) -> dict:
    saved = checkpoint["configuration"]
    version = checkpoint.get("format_version")
    if version not in {1, CHECKPOINT_VERSION}:
        raise ValueError("unsupported checkpoint version")
    if version == CHECKPOINT_VERSION and checkpoint["configuration_sha256"] != json_hash(saved):
        raise ValueError("checkpoint configuration SHA-256 does not match this run")
    return {"architecture": ModelConfig(**saved["architecture"]).as_dict(),
            "training": asdict(TrainingConfig(**saved["training"]))}


def save_request_path(control: Path) -> Path:
    return control.with_name(control.name + ".save")


CAPACITY_PARAMETERS = ("positions.weight", "widths.weight")


def resize_embedding_rows(rows: Tensor, shape: torch.Size, *, initialize: bool = False) -> Tensor:
    if rows.shape == shape:
        return rows
    if rows.ndim != 2 or rows.shape[1] != shape[1]:
        raise ValueError("the saved embedding has an incompatible shape")
    shared = min(rows.shape[0], shape[0])
    resized = rows.new_empty(shape)
    resized[:shared].copy_(rows[:shared])
    if initialize:
        resized[shared:].normal_()
    else:
        resized[shared:].zero_()
    return resized


def load_initial_weights(model: NeuroRSA, source: ModelConfig, weights: dict) -> None:
    config = model.config
    if replace(source, modulus_bits=config.modulus_bits) != config:
        raise ValueError("the starting weights must match the architecture apart from the modulus capacity")
    if source.modulus_bits != config.modulus_bits:
        target = model.state_dict()
        weights = weights.copy()
        for name in CAPACITY_PARAMETERS:
            # Position ids count up from the least significant bit. Width ids index the actual field width.
            weights[name] = resize_embedding_rows(weights[name], target[name].shape, initialize=True)
    model.load_state_dict(weights, assign=True)
    for name, values in model.input_metadata().items():
        setattr(model, name, torch.tensor(values))


def initialize_model(config: ModelConfig, source: ModelConfig, weights: dict, weight_bits: int | None, *,
                     reshape: bool = False) -> NeuroRSA:
    if reshape and replace(source, modulus_bits=config.modulus_bits) != config:
        from .model_growth import ResearchModel, reshape_model

        with torch.device("meta"):
            parent = ResearchModel(source, weight_bits=weight_bits)
        load_initial_weights(parent, source, weights)
        return reshape_model(parent, config)
    with torch.device("meta"):
        model = NeuroRSA(config, weight_bits=weight_bits)
    load_initial_weights(model, source, weights)
    return model


def restore_initial_optimizer(optimizer: torch.optim.Optimizer, model: NeuroRSA, saved: dict) -> None:
    current = optimizer.state_dict()
    (saved_group,) = saved["param_groups"]
    (current_group,) = current["param_groups"]
    for (name, parameter), old_id, new_id in zip(model.named_parameters(), saved_group["params"],
                                                 current_group["params"], strict=True):
        if old_id not in saved["state"]:
            continue
        state = saved["state"][old_id].copy()
        if name in CAPACITY_PARAMETERS:
            for moment in ("exp_avg", "exp_avg_sq"):
                state[moment] = resize_embedding_rows(state[moment], parameter.shape)
        current["state"][new_id] = state
    optimizer.load_state_dict(current)


def train(model_config: ModelConfig, settings: TrainingConfig, device: torch.device, *,
          output: Path, steps: int | None, resume: bool, report_every: int = 100,
          control: Path | None = None, extra_devices: tuple[torch.device, ...] = (),
          blocks_per_device: str | None = None, initial_package: Path | None = None,
          initial_checkpoint: Path | None = None, reshape_initial_weights: bool = False,
          offload_activations: bool | None = None) -> dict:
    if (steps is not None and steps < 1) or report_every < 1:
        raise ValueError("steps and report interval must be positive")
    if sum((resume, initial_package is not None, initial_checkpoint is not None)) > 1:
        raise ValueError("choose one training source")
    if reshape_initial_weights and initial_package is None and initial_checkpoint is None:
        raise ValueError("reshaping requires an initial package or checkpoint")
    if initial_checkpoint is not None and initial_checkpoint.resolve() == (output / "checkpoint.pt").resolve():
        raise ValueError("starting from a checkpoint requires a new output directory")
    if steps is None and control is None:
        control = output / "training.control"
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".train.lock", timeout=0):
            devices = (device, *extra_devices)
            has_cuda = any(selected.type == "cuda" for selected in devices)
            auto_split = has_cuda and any(selected.type == "cpu" for selected in devices) and blocks_per_device is None
            attempts: list[str | None] = [None]
            if has_cuda:
                if not auto_split:
                    attempts.append("hybrid")
                attempts.append("cpu")
            recovery = None
            for attempt in attempts:
                if attempt is not None:
                    from .runtime import configure_device

                    configure_device("cpu")
                    resume = (output / "checkpoint.pt").is_file()
                try:
                    return train_in_directory(model_config, settings, device, output=output, steps=steps, resume=resume,
                                              report_every=report_every, control=control, extra_devices=extra_devices,
                                              blocks_per_device=blocks_per_device,
                                              initial_package=initial_package if not resume else None,
                                              initial_checkpoint=initial_checkpoint if not resume else None,
                                              reshape_initial_weights=reshape_initial_weights and not resume,
                                              offload_activations=offload_activations, recovery_mode=attempt,
                                              recovery_reason=recovery)
                except RuntimeError as exc:
                    if attempt == attempts[-1] or not is_cuda_oom(exc):
                        raise
                    recovery = str(exc)
                release_cuda_memory()
    except Timeout as exc:
        raise ValueError(f"a training process is already using {output}") from exc


def train_in_directory(model_config: ModelConfig, settings: TrainingConfig, device: torch.device, *,
                       output: Path, steps: int | None, resume: bool, report_every: int, control: Path | None,
                       extra_devices: tuple[torch.device, ...] = (), blocks_per_device: str | None = None,
                       initial_package: Path | None = None, initial_checkpoint: Path | None = None,
                       reshape_initial_weights: bool = False, offload_activations: bool | None = None,
                       recovery_mode: str | None = None, recovery_reason: str | None = None) -> dict:
    devices = (device, *extra_devices)
    cuda_devices = tuple(selected for selected in devices if selected.type == "cuda")
    uses_cuda = bool(cuda_devices)
    if extra_devices and (len(set(devices)) != len(devices) or any(
            selected.type not in {"cpu", "cuda"} or (selected.type == "cpu" and selected.index is not None)
            for selected in devices) or any(gpu.index is None or gpu.index >= torch.cuda.device_count() for gpu in cuda_devices)):
        raise ValueError("layer placement requires distinct available devices (cpu or indexed CUDA)")
    requested_device = ",".join(map(str, devices))
    automatic = bool(cuda_devices and any(selected.type == "cpu" for selected in devices) and blocks_per_device is None)
    if settings.precision == "bf16" and not cuda_devices:
        raise ValueError("bf16 training requires a CUDA device with native BF16 support")
    if recovery_mode == "cpu":
        devices, partition = (torch.device("cpu"),), (model_config.blocks,)
        automatic = False
    elif recovery_mode == "hybrid":
        devices, automatic = (*cuda_devices, torch.device("cpu")), True
    if not automatic and recovery_mode != "cpu":
        partition = block_partition(model_config.blocks, len(devices), blocks_per_device)
    checkpoint_path = output / "checkpoint.pt"
    save_request = save_request_path(control) if control is not None else None
    command = None
    if (checkpoint_path.exists() or run_package(output).is_file()) and not resume:
        raise ValueError(f"{checkpoint_path} exists; use --resume or specify another output directory")

    evaluation_path = output / FINAL_EVALUATION_FILE
    retry_shared_file(lambda: evaluation_path.unlink(missing_ok=True))
    last_activity = {}
    placement = {}
    last_update_time = 0.0

    def report_activity(operation: str, stage: str, percent: float | None = None, **detail) -> None:
        nonlocal last_activity, last_update_time
        update = {"operation": operation, "stage": stage, **detail}
        if uses_cuda:
            update.update(placement)
        if percent is not None:
            update["percent"] = int(percent)
        if update == last_activity:
            return
        now = perf_counter()
        group = (operation, stage, detail.get("split"))
        previous = tuple(last_activity.get(key) for key in ("operation", "stage", "split"))
        if group == previous and now - last_update_time < 0.6:
            return
        try:
            write_json(output / SAVE_PROGRESS_FILE, update)
        except OSError:
            # Telemetry is optional even if another process temporarily locks its file.
            return
        last_activity, last_update_time = update, now

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True) if resume else None
    if recovery_mode:
        step = checkpoint["step"] if checkpoint is not None else 0
        placement.update(memory_recovery=recovery_mode, recovery_step=step, requested_device=requested_device)
        report_activity("training", "memory_recovery", step=step)
        print(json.dumps({"event": "memory_recovery", "mode": recovery_mode, "step": step, "reason": recovery_reason}),
              flush=True)
        evaluations = checkpoint.get("validation_history", []) if checkpoint is not None else []
        write_json(output / "validation.json", {"history": evaluations})
    else:
        report_activity("training", "initialize")
    if offload_activations is None:
        offload_activations = automatic or bool(cuda_devices and checkpoint and
                                                checkpoint.get("environment", {}).get("offload_activations"))
    if offload_activations and not cuda_devices:
        raise ValueError("activation offload requires at least one CUDA device")
    configuration = {"architecture": model_config.as_dict(), "training": asdict(settings)}
    configuration_hash = json_hash(configuration)
    if checkpoint is not None and checkpoint_configuration(checkpoint) != configuration:
        raise ValueError("checkpoint configuration does not match this training run")
    data_version = (checkpoint.get("data_version", 1) if checkpoint is not None else DATA_VERSION)
    if settings.precision == "bf16" and recovery_mode is None:
        for gpu in cuda_devices:
            with torch.cuda.device(gpu):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError(f"{gpu} does not support native BF16")

    random.seed(settings.seed)
    np.random.seed(settings.seed % 2**32)
    torch.manual_seed(settings.seed)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(settings.seed + 1)
    seed = settings.seed if settings.data_seed is None else settings.data_seed
    if settings.dataset is not None:
        if settings.held_out_c_bits is not None:
            raise ValueError("held-out C length is available only for synthetic datasets")
        datasets, manifest = ensure_external_dataset(output / "dataset", Path(settings.dataset), model_config.widths,
                                                     seed, resume=resume)
        evaluation = {name: split.evaluation(settings.eval_relations, seed) for name, split in datasets.items()}
        evaluation_scope = {name: {"relations": min(settings.eval_relations, len(split.relations)),
                                   "available_relations": len(split.relations)} for name, split in datasets.items()}
    else:
        if model_config.widths != WIDTHS:
            raise ValueError("profiles above 16 bits require an external --dataset")
        datasets, manifest = ensure_dataset(output / "dataset", seed, settings.train_primes,
                                           settings.validation_primes, data_version, settings.held_out_c_bits)
        evaluation = datasets
        evaluation_scope = {}
    dataset_hash = json_hash(manifest)
    data = datasets["train"]
    task_names = tuple(dict.fromkeys(data.tasks))
    task_index = {task: index for index, task in enumerate(task_names)}
    task_ids = torch.tensor([task_index[task] for task in data.tasks])
    if settings.task is not None and settings.task not in task_index:
        raise ValueError("training task is not supported")
    valid_rows = (task_ids == task_index[settings.task]).nonzero().flatten() if settings.task else None
    sampler = AdaptiveSampler(task_index, task_ids, settings.task) if settings.sampling == "adaptive" else None
    weight_bits = QUANTIZED_PRECISIONS.get(settings.precision)
    initialization = checkpoint.get("initialization") if checkpoint is not None else None
    initial_optimizer = None
    if initial_checkpoint is not None:
        with initial_checkpoint.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            source = torch.load(stream, map_location="cpu", weights_only=True)
        architecture = ModelConfig(**checkpoint_configuration(source)["architecture"])
        model = initialize_model(model_config, architecture, source["model"], weight_bits, reshape=reshape_initial_weights)
        if replace(architecture, modulus_bits=model_config.modulus_bits) == model_config:
            initial_optimizer = source["optimizer"]
        initialization = {"kind": "checkpoint", "file": initial_checkpoint.name, "sha256": digest,
                          "run_id": initial_checkpoint.parent.name, "step": source["step"],
                          "source_modulus_bits": architecture.modulus_bits}
        del source
    elif initial_package is not None:
        source, metadata = load_package(initial_package, torch.device("cpu"), allow_legacy=True)
        model = initialize_model(model_config, source.config, source.state_dict(), weight_bits, reshape=reshape_initial_weights)
        initialization = {"kind": "model", "file": initial_package.name, "sha256": metadata["package_sha256"],
                          "source_modulus_bits": source.config.modulus_bits}
        del source
    else:
        model = NeuroRSA(model_config, weight_bits=weight_bits)
    if initialization is not None and not resume:
        initialization.update(target_modulus_bits=model_config.modulus_bits,
                              optimizer_restored=initial_optimizer is not None)
    if automatic:
        partition = memory_partition(model, devices, settings.batch_size, offload_activations or bool(recovery_mode))
        assignment = [(selected, blocks) for selected, blocks in zip(devices, partition) if blocks]
        devices, partition = map(tuple, zip(*assignment))
    device, *others = devices
    extra_devices = tuple(others)
    cuda_devices = tuple(selected for selected in devices if selected.type == "cuda")
    use_bf16 = bool(cuda_devices) and settings.precision == "bf16"
    offload_active = bool(cuda_devices) and (offload_activations or bool(recovery_mode))
    activation_saves = torch.autograd.graph.save_on_cpu if offload_active else nullcontext
    placement.update(blocks_per_device=dict(zip(map(str, devices), partition)), activation_offload_active=offload_active,
                     effective_precision="fp32" if settings.precision == "bf16" and not use_bf16 else settings.precision)
    if uses_cuda:
        report_activity("training", "memory_recovery" if recovery_mode else "placement")
    environment = training_environment(cuda_devices[0] if cuda_devices else device)
    environment.update(placement, device=",".join(map(str, devices)), requested_device=requested_device,
                       automatic_memory_placement=automatic, offload_activations=offload_activations,
                       activation_checkpointing=bool(extra_devices))
    if extra_devices:
        model.distribute_blocks(devices, partition)
    else:
        model.to(device)
    for gpu in cuda_devices:
        torch.cuda.reset_peak_memory_stats(gpu)
    # Foreach AdamW keeps a tensor list of intermediates on each GPU. Update in place per parameter on split models.
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  foreach=False if extra_devices or offload_active else None)
    if initial_optimizer is not None:
        restore_initial_optimizer(optimizer, model, initial_optimizer)
        del initial_optimizer
    history, evaluations = [], []
    start = draw_count = 0
    finish_stop = False
    if checkpoint is not None:
        if "dataset_sha256" in checkpoint and checkpoint["dataset_sha256"] != dataset_hash:
            raise ValueError("frozen dataset does not match the checkpoint")
        start = checkpoint["step"]
        finish_stop = recovery_mode is not None and checkpoint.get("stop_requested", False)
        if steps is not None and start > steps:
            raise ValueError(f"--steps must be at least the checkpoint step ({start})")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["sampler_rng"])
        history = checkpoint["history"]
        evaluations = checkpoint.get("validation_history", [])
        draw_count = checkpoint.get("samples_drawn", start * settings.batch_size)
        if "rng" in checkpoint:
            restore_rng(checkpoint["rng"], device, extra_devices)
        if sampler is not None:
            sampler.load_state_dict(checkpoint["adaptive_sampling"])
        # The CPU tensors used to restore optimizer state can be several GiB.
        del checkpoint
    if extra_devices or offload_active:
        for group in optimizer.param_groups:
            group["foreach"] = False
    if steps is None:
        history = deque(history, maxlen=LIVE_LOSS_HISTORY)
        evaluations = deque(evaluations, maxlen=LIVE_VALIDATION_HISTORY)

    def persist(step: int, operation: str) -> None:
        writing, verifying = {"manual": (5, 18), "final": (5, 18), "save_stop": (5, 18), "pause": (0, 50)}.get(operation, (None, None))
        report_activity(operation, "checkpoint_write", writing, step=step)
        payload = {
            "format_version": CHECKPOINT_VERSION, "configuration": configuration,
            "configuration_sha256": configuration_hash, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "sampler_rng": generator.get_state(), "rng": rng_states(device, extra_devices),
            "step": step, "epoch": draw_count // (len(valid_rows) if valid_rows is not None else len(data)),
            "samples_drawn": draw_count, "data_version": data_version, "dataset_sha256": dataset_hash,
            "environment": environment, "history": list(history), "validation_history": list(evaluations),
        }
        if sampler is not None:
            payload["adaptive_sampling"] = sampler.state_dict()
        if initialization:
            payload["initialization"] = initialization
        if command == "stop":
            payload["stop_requested"] = True
        def report_verification() -> None:
            report_activity(operation, "checkpoint_verify", verifying, step=step)

        save_checkpoint(checkpoint_path, payload, on_verify=report_verification)

    def publish(step: int, benchmark: dict, operation: str) -> None:
        ranges = {"quantize": (25, 59), "weights": (59, 72), "package": (72, 98)} if operation == "manual" else {
            "quantize": (78, 85), "weights": (85, 89), "package": (89, 98),
        }

        def report_export(stage: str, fraction: float) -> None:
            start_percent, end_percent = ranges[stage]
            report_activity(operation, stage, start_percent + (end_percent - start_percent) * fraction, step=step)

        report_activity(operation, "prepare_export", ranges["quantize"][0], step=step)
        canonical = output / f"{MODEL_NAME}.nrsa"
        metrics_path = output / "metrics.json"
        package = canonical if not canonical.exists() else output / f"{MODEL_NAME}-step-{step}-{uuid4().hex[:8]}.nrsa"
        if metrics_path.is_file():
            prior = run_package(output)
            archived = output / f"{prior.stem}.metrics.json"
            if not archived.exists():
                with atomic_output(archived) as temporary:
                    temporary.write_bytes(metrics_path.read_bytes())
        peaks = {str(gpu): torch.cuda.max_memory_allocated(gpu) / 1024**2 for gpu in cuda_devices}
        metadata = {**configuration, "configuration_sha256": configuration_hash, "dataset_sha256": dataset_hash,
                    "data_version": data_version, "run_id": output.name, "step": step, "device": environment["device"],
                    "torch": str(torch.__version__), "environment": environment,
                    "tested_widths": [list(model_config.widths)] if benchmark else [], "finished": bool(benchmark),
                    "package": package.name, "peak_ram_mib": peak_ram_mib(),
                    "peak_vram_mib": max(peaks.values(), default=None)}
        if extra_devices:
            metadata["peak_vram_by_device_mib"] = peaks
        if initialization:
            metadata["initialization"] = initialization
        export_model(package, model, metadata, benchmark, progress=report_export)
        report_activity(operation, "publish", 99, step=step)
        write_json(metrics_path, {"run": metadata, "loss": list(history), "validation_history": list(evaluations),
                                  "benchmark": benchmark or None})

    model.train()
    last_step = start
    iterations = count(start + 1) if steps is None else range(start + 1, steps + 1)
    if finish_stop:
        command, iterations = "stop", ()
    elif start != steps:
        report_activity("training", "training")
    for step in iterations:
        last_step = step
        iteration_started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        class_total = numeric_total = routing_total = 0.0
        task_totals = {}
        for _ in range(settings.accumulation_steps):
            if sampler is not None:
                rows = sampler.sample(settings.batch_size, generator)
            else:
                pool_size = len(data) if valid_rows is None else len(valid_rows)
                rows = torch.randint(pool_size, (settings.batch_size,), generator=generator)
                if valid_rows is not None:
                    rows = valid_rows[rows]
            draw_count += len(rows)
            tokens, labels, targets = (value.to(device) for value in data.batch(rows))
            tasks = task_ids[rows].to(device)
            with activation_saves(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                with collect_router_losses() as routing_costs:
                    classes, bits = model(tokens)
                if use_bf16 and device.type == "cpu":
                    classes, bits = classes.float(), bits.float()
                classification, numeric = losses(classes, bits, labels, targets, tasks, legacy=data_version == 1)
                scaled_loss = (classification + numeric) / settings.accumulation_steps
                if routing_costs:
                    route = routing_loss(routing_costs, device)
                    routing_total += route.item()
                    scaled_loss = scaled_loss + ROUTER_BALANCE_WEIGHT * route / settings.accumulation_steps
            scaled_loss.backward()
            class_total += classification.item()
            numeric_total += numeric.item()
            with torch.no_grad():
                per_sample, counts = numeric_per_sample(bits.float(), targets)
                class_losses = cross_entropy(classes.float(), labels, reduction="none")
                for key in tasks.unique().tolist():
                    selected = tasks == key
                    supervised = selected & (counts > 0)
                    totals = task_totals.setdefault(task_names[key], [0.0, 0, 0.0, 0])
                    totals[0] += class_losses[selected].sum().item()
                    totals[1] += int(selected.sum())
                    totals[2] += per_sample[supervised].sum().item()
                    totals[3] += int(supervised.sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        peaks = {str(gpu): torch.cuda.max_memory_allocated(gpu) / 1024**2 for gpu in cuda_devices}
        record = {"step": step, "classification_loss": class_total / settings.accumulation_steps,
                  "numeric_loss": numeric_total / settings.accumulation_steps,
                  "samples_per_second": settings.batch_size * settings.accumulation_steps /
                  max(1e-9, perf_counter() - iteration_started),
                  "memory_peak_mib": max(peaks.values(), default=None),
                  "tasks": {key: {"classification_loss": cl / n, "examples": n,
                                  "numeric_loss": nl / nn if nn else None, "numeric_examples": nn}
                            for key, (cl, n, nl, nn) in task_totals.items()}}
        if extra_devices:
            record["memory_peak_by_device_mib"] = peaks
        if model_config.experts > 1:
            record["routing_balance_loss"] = routing_total / settings.accumulation_steps
        history.append(record)
        reported = step == 1 or step % report_every == 0 or step == steps
        if reported:
            print(json.dumps(record), flush=True)
        verification_boundary = step % settings.validation_every == 0 or step == steps
        if verification_boundary:
            validation = evaluation["validation"]

            def report_validation(processed: int) -> None:
                report_activity("training", "validation", step=step, split="validation",
                                completed=processed, total=len(validation))

            report_validation(0)
            report = evaluate(model, validation, device, settings.batch_size, progress=report_validation)
            if sampler is not None and step % settings.validation_every == 0:
                report["adaptive_sampling"] = sampler.update(report["tasks"])
            if evaluation_scope:
                report["evaluation_scope"] = evaluation_scope["validation"]
            evaluations.append({"step": step, **report})
            report_activity("training", "validation_publish", step=step)
            write_json(output / "validation.json", {"history": list(evaluations)})
            model.train()
        command = None
        if control is not None:
            try:
                command = retry_shared_file(control.read_bytes).decode("utf-8").strip()
            except FileNotFoundError:
                pass
        manual_save = save_request is not None and save_request.is_file()
        if not reported and (manual_save or command in {"stop", "save_stop", "halt"}):
            print(json.dumps(record), flush=True)
        if command == "halt":
            # 單純停止：在步邊界立即離場，不寫 Checkpoint、不評測、不匯出。
            if control is not None:
                retry_shared_file(lambda: control.unlink(missing_ok=True))
            raise TrainingInterrupted("halted", step)
        if command == "save_stop":
            # 停止並存 Checkpoint：只寫可續訓權重，跳過最終評測與匯出。
            persist(step, "save_stop")
            report_activity("save_stop", "complete", 100, step=step)
            if save_request is not None:
                retry_shared_file(lambda: save_request.unlink(missing_ok=True))
            if control is not None:
                retry_shared_file(lambda: control.unlink(missing_ok=True))
            raise TrainingInterrupted("save_stopped", step)
        final_save = command == "stop" or (step == steps and command not in {"pause", "cancel"})
        if verification_boundary or manual_save or command in {"pause", "cancel", "stop"}:
            operation = "final" if final_save else "manual" if manual_save else "pause" if command == "pause" else "training"
            persist(step, operation)
        if command == "stop":
            break
        if manual_save and (step != steps or command in {"pause", "cancel"}):
            publish(step, {}, "manual")
            report_activity("manual", "complete", 100)
            retry_shared_file(lambda: save_request.unlink(missing_ok=True))
        if command in {"pause", "cancel"}:
            if command == "pause":
                report_activity("pause", "complete", 100, step=step)
            raise TrainingInterrupted({"pause": "paused", "cancel": "cancelled"}[command], step)
        if not final_save and (verification_boundary or manual_save):
            report_activity("training", "training")

    benchmark = {}
    evaluated = 0
    total = sum(map(len, evaluation.values()))
    split_scores = {name: {"completed": 0, "total": len(split), "classification_correct": 0,
                           "numeric_examples": 0, "exact_matches": 0}
                    for name, split in evaluation.items()}
    recent = deque(maxlen=RECENT_EVALUATION_ANSWERS)
    last_trace_time = 0.0
    for name, split in evaluation.items():
        split_score = split_scores[name]

        def report_evaluation(update: dict) -> None:
            nonlocal last_trace_time
            completed = update["completed"]
            current = update.get("current")
            if current is None:
                split_score["completed"] = completed
                for key in ("classification_correct", "numeric_examples", "exact_matches"):
                    split_score[key] += update[key]
                recent.extend({**answer, "split": name} for answer in update["recent"])
                # Publish scores with the next question, or on the last answer of the split.
                if completed < len(split):
                    return
            report_activity("final", "evaluate", 25 + 47 * (evaluated + 0.95 * completed) / total,
                            step=last_step, split=name, completed=completed, total=len(split))
            now = perf_counter()
            if completed not in {0, settings.batch_size, len(split)} and now - last_trace_time < 0.6:
                return
            try:
                write_json(evaluation_path, {"step": last_step, "split": name, "splits": split_scores,
                                             "current": current, "batch_end": update.get("batch_end"),
                                             "recent": list(recent)})
            except OSError:
                return
            last_trace_time = now

        benchmark[name] = evaluate(model, split, device, settings.batch_size, detailed=True, trace=report_evaluation)
        evaluated += len(split)
    for name, scope in evaluation_scope.items():
        benchmark[name]["evaluation_scope"] = scope
    report_activity("final", "latency", 72, step=last_step)
    benchmark["test"]["resources"]["latency"] = latency_sample(model, evaluation["test"], device)
    publish(last_step, benchmark, "final")
    if save_request is not None:
        retry_shared_file(lambda: save_request.unlink(missing_ok=True))
    if command == "stop" and control is not None:
        retry_shared_file(lambda: control.unlink(missing_ok=True))
    report_activity("final", "complete", 100)
    return benchmark
