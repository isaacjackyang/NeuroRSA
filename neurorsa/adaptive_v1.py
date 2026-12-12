"""Checkpointed adaptive curriculum research on isolated synthetic arithmetic splits."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
import json
import math
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns

from filelock import FileLock, Timeout
import torch
from torch.nn import functional as F

from .adaptive import (AdaptiveConfig, DataPlan, LoopState, MixSampler, advance, decide, diagnose,
                       diagnostic_block, fixed_decision, gate_metrics, plan_data, read_control, schedule_mix,
                       target_mix, uniform_mix)
from .artifact import MODEL_NAME, atomic_output, export_model, load_package, retry_shared_file
from .dataset_store import json_hash, write_json
from .diagnostics import layer_gradient_norms, parameter_snapshot, profile_blocks
from .encoding import IGNORE
from .external_data import load_relations
from .learned_growth import FactorizedGrowth
from .model import ModelConfig, ROUTER_BALANCE_WEIGHT, collect_router_losses, routing_loss
from .model_growth import (ResearchModel, calibrated_prune, calibration_score, ffn_layers, grow_lossless, grow_model, growth_check,
                           prune_model, reshape_model, separate_added_heads, separate_widened_embeddings, separate_widened_ffn)
from .quantization import QUANTIZED_PRECISIONS
from .runtime import configure_device
from .training import CAPACITY_PARAMETERS, checkpoint_configuration, is_cuda_oom, load_initial_weights, losses, release_cuda_memory


POLICIES = ("fixed-random", "fixed-curriculum", "adaptive", "evolving")
LIVE_ROUND_FILE = "live-round.json"
THROUGHPUT_PARAMETER_LIMIT = 5_000_000
# Widths are multiples of one quarter of the common final FFN size.
SHAPE_TRACKS = {"A": (4,), "B": (1, 2, 4), "C": (8, 4), "D": (1, 2, 4, 8, 4)}
SHAPE_STRATEGIES = {
    "grow-width": "basic", "grow-depth": "basic", "grow-loops": "basic",
    "grow-ffn": "calibrated", "grow-stack": "calibrated", "grow-heads": "calibrated",
    "grow-learned-ffn": "ffn", "grow-ligo": "ligo",
    "grow-experts": "experts", "grow-lossless": "lossless",
    "grow-random": "basic",
    "prune-depth": "basic", "prune-width": "basic",
    "prune-ffn": "calibrated", "prune-heads": "calibrated", "prune-experts": "calibrated",
    "prune-loops": "basic",
}
SHAPE_METHOD_GROUPS = {
    "grow-random": "隨機初始化", "grow-depth": "恆等初始化", "grow-stack": "層堆疊",
    "grow-lossless": "LEMON 無損擴張", "grow-ligo": "學習式映射（LiGO／FFN）",
    "grow-learned-ffn": "學習式映射（LiGO／FFN）",
    "grow-width": "函數保持轉換（含 Net2Net）", "grow-loops": "函數保持轉換（含 Net2Net）",
    "grow-ffn": "函數保持轉換（含 Net2Net）", "grow-heads": "函數保持轉換（含 Net2Net）",
    "grow-experts": "函數保持轉換（含 Net2Net）",
}


@dataclass(frozen=True)
class Experiment:
    learning: AdaptiveConfig
    policy: str = "evolving"
    rounds: int | None = 4
    steps_per_round: int = 20
    population: int = 4
    growth_patience: int = 2
    max_hidden: int = 384
    max_blocks: int = 12
    max_loops: int = 8
    gate_tolerance: float = 0.02
    initial_weights: str | None = None
    preserve_source_weights: bool = False
    reshape_initial_weights: bool = False
    tune_throughput: bool = False
    throughput_parameter_limit: int = THROUGHPUT_PARAMETER_LIMIT
    target_validation_dataset: str | None = None
    final_test_dataset: str | None = None
    allow_growth: bool = True
    allow_pruning: bool = False
    advanced_shape_search: bool = False
    calibration_samples: int = 24
    distill_weight: float = 0.5
    distill_temperature: float = 2.0
    resource_penalty: float = 0.01
    max_ffn_hidden: int = 32768
    operator_steps: int = 0
    operator_mode: str = "ffn"
    max_experts: int = 1
    lossless_expansion: bool = False
    shape_track: str | None = None
    shape_strategies: tuple[str, ...] | None = None
    max_steps: int | None = None
    accumulation_steps: int = 1

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {', '.join(POLICIES)}")
        if self.operator_mode not in {"ffn", "ligo"}:
            raise ValueError("operator_mode must be ffn or ligo")
        for name in ("allow_growth", "allow_pruning", "advanced_shape_search", "lossless_expansion", "preserve_source_weights",
                     "reshape_initial_weights", "tune_throughput"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.preserve_source_weights and (self.initial_weights is None or self.shape_track is not None):
            raise ValueError("preserving source weights requires imported weights and a fixed model shape")
        if self.reshape_initial_weights and (self.initial_weights is None or self.preserve_source_weights):
            raise ValueError("reshaping starting weights requires imported, trainable weights")
        if self.tune_throughput and self.shape_track is not None:
            raise ValueError("throughput tuning requires a study without staged budget matching")
        if self.shape_strategies is not None:
            strategies = self.shape_strategies
            if (not isinstance(strategies, (list, tuple)) or not strategies
                    or any(not isinstance(name, str) or name not in SHAPE_STRATEGIES for name in strategies)
                    or len(set(strategies)) != len(strategies)):
                raise ValueError("請至少選擇一項支援的策略，每項策略只能選擇一次")
            if self.preserve_source_weights or self.shape_track is not None:
                raise ValueError("指定形狀策略須使用可調整形狀的研究")
            for name in strategies:
                method = SHAPE_STRATEGIES[name]
                enabled = self.allow_growth if name.startswith("grow-") else self.allow_pruning
                if not enabled:
                    raise ValueError(f"{name} 需要先允許擴大或剪枝")
                if method != "basic" and not self.advanced_shape_search:
                    raise ValueError(f"{name} 需要啟用校準式成長與剪枝")
                if method in {"ffn", "ligo"} and (self.operator_mode != method or not self.operator_steps):
                    raise ValueError(f"{name} 需要相符的權重映射方式及至少一步成長算子校準")
                if method == "experts" and self.max_experts < 2:
                    raise ValueError(f"{name} 需要每區塊 FFN 專家上限至少為 2")
                if method == "lossless" and not self.lossless_expansion:
                    raise ValueError(f"{name} 需要啟用無損非整倍數擴張")
            object.__setattr__(self, "shape_strategies", tuple(strategies))
        for name, low, high in (("rounds", 1, 10000), ("steps_per_round", 1, 10**7),
                                ("max_steps", 1, 10**12), ("accumulation_steps", 1, 32),
                                ("population", 2, 7), ("growth_patience", 0, 10000),
                                ("max_hidden", 1, 8192), ("max_blocks", 1, 8192), ("max_loops", 1, 16),
                                ("throughput_parameter_limit", 1, 100_000_000),
                                ("calibration_samples", 1, 256), ("max_ffn_hidden", 1, 32768),
                                ("operator_steps", 0, 32), ("max_experts", 1, 16)):
            value = getattr(self, name)
            if value is None and name in {"rounds", "max_steps"}:
                continue
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
        if not math.isfinite(self.gate_tolerance) or not 0 <= self.gate_tolerance < 1:
            raise ValueError("gate_tolerance must be in [0, 1)")
        for name, low, high in (("distill_weight", 0, 10), ("distill_temperature", 0.25, 16),
                                ("resource_penalty", 0, 1)):
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} must be in [{low}, {high}]")
        shape = self.learning.model_config
        if shape.hidden > self.max_hidden or shape.blocks > self.max_blocks or shape.loops > self.max_loops:
            raise ValueError("the starting model exceeds the configured growth limits")
        if self.advanced_shape_search and shape.intermediate_size > self.max_ffn_hidden:
            raise ValueError("the starting model exceeds max_ffn_hidden")
        if self.shape_track is not None:
            if (self.shape_track not in SHAPE_TRACKS or self.rounds is None or self.rounds < 5
                    or self.policy != "fixed-random"):
                raise ValueError("a staged shape arm needs a known track, fixed-random sampling and at least five rounds")
            widths = SHAPE_TRACKS[self.shape_track]
            if shape.intermediate_size % widths[0] or shape.intermediate_size // widths[0] * max(widths) > self.max_ffn_hidden:
                raise ValueError("the staged FFN shape is incompatible with the size limit")
        if self.learning.schedule:
            replace(self.learning, policy="fixed-curriculum")

    @classmethod
    def from_json(cls, path: Path) -> "Experiment":
        fields = json.loads(path.read_bytes())
        if not isinstance(fields, dict) or fields.pop("schema_version", None) != 1:
            raise ValueError("adaptive-v1 config requires schema_version 1")
        settings = fields.pop("learning")
        if not isinstance(settings, dict):
            raise ValueError("learning must be an adaptive settings object")
        settings.setdefault("initial_mix", [0.8, 0.15, 0.05])
        settings["policy"] = "adaptive"
        return cls(AdaptiveConfig.from_mapping(settings), **fields)

    def specification(self) -> dict:
        spec = {**asdict(self), "learning": self.learning.as_dict(), "schema_version": 1}
        # Default configurations keep their previous fingerprint when resumed.
        if self.allow_growth:
            spec.pop("allow_growth")
        if not self.allow_pruning:
            spec.pop("allow_pruning")
        if not self.advanced_shape_search:
            for name in ("advanced_shape_search", "calibration_samples", "distill_weight",
                         "distill_temperature", "resource_penalty", "max_ffn_hidden", "operator_steps"):
                del spec[name]
        for name in ("initial_weights", "target_validation_dataset", "final_test_dataset", "shape_track", "shape_strategies"):
            if spec[name] is None:
                del spec[name]
        if self.max_experts == 1:
            del spec["max_experts"]
        if not self.lossless_expansion:
            del spec["lossless_expansion"]
        if not self.preserve_source_weights:
            del spec["preserve_source_weights"]
        if not self.reshape_initial_weights:
            del spec["reshape_initial_weights"]
        if not self.tune_throughput:
            del spec["tune_throughput"], spec["throughput_parameter_limit"]
        if self.operator_mode == "ffn":
            del spec["operator_mode"]
        if self.max_steps is None:
            del spec["max_steps"]
        if self.accumulation_steps == 1:
            del spec["accumulation_steps"]
        return spec

    def data_plan(self) -> DataPlan:
        evaluation = {split: load_relations(Path(path), self.learning.model_config.widths)
                      for split, path in (("dev", self.target_validation_dataset), ("held_out", self.final_test_dataset))
                      if path is not None}
        return plan_data(self.learning, evaluation=evaluation)


@dataclass(frozen=True)
class Knobs:
    learning_rate: float
    replay_ratio: float = 0.0
    numeric_weight: float = 1.0


@dataclass(frozen=True)
class Branch:
    name: str
    knobs: Knobs
    growth: str | None = None
    prune: str | None = None


@dataclass(frozen=True)
class Job:
    branch: Branch
    experiment: Experiment
    device: str
    round_number: int
    parent: Path
    target: Path
    batch_size: int | None = None


def restore_model(checkpoint: dict, device: torch.device) -> ResearchModel:
    model = ResearchModel(ModelConfig(**checkpoint["architecture"]), weight_bits=checkpoint["weight_bits"],
                          gated_loops=tuple(checkpoint["gated_loops"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def save_branch(path: Path, model: ResearchModel, optimizer: torch.optim.AdamW, sampler: MixSampler,
                state: LoopState, metrics: list[dict], knobs: Knobs, round_number: int, *,
                preserved_source_bits: int | None = None) -> None:
    payload = {"architecture": model.config.as_dict(), "gated_loops": list(model.loop_gates()),
               "weight_bits": model.weight_bits, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "sampler_rng": sampler.rng.getstate(), "unique_relations": sorted(sampler.unique_relations),
               "exposed_rows": sampler.exposed_rows, "state": asdict(state), "dev": metrics, "knobs": asdict(knobs),
               "round": round_number}
    if preserved_source_bits is not None:
        payload["preserved_source_bits"] = preserved_source_bits
    with atomic_output(path) as temporary:
        torch.save(payload, temporary)


def open_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def build_optimizer(model: ResearchModel, knobs: Knobs, inherited: dict | None = None, *,
                    offload_activations: bool = False) -> torch.optim.AdamW:
    optimizer = torch.optim.AdamW((value for value in model.parameters() if value.requires_grad),
                                  lr=knobs.learning_rate, foreach=False if offload_activations else None)
    if inherited is not None:
        optimizer.load_state_dict(inherited)
        for group in optimizer.param_groups:
            group["lr"] = knobs.learning_rate
            if offload_activations:
                group["foreach"] = False
    return optimizer


def freeze_source_parameters(model: ResearchModel, source_bits: int | None) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if source_bits is None:
        return ()
    if type(source_bits) is not int or not 0 < source_bits < model.config.modulus_bits:
        raise ValueError("preserving source weights requires a larger target modulus")
    model.requires_grad_(False)
    trainable = []
    for name, row_count in zip(CAPACITY_PARAMETERS, (source_bits, source_bits + 1), strict=True):
        parameter = model.get_parameter(name).requires_grad_(True)
        trainable.append((parameter, parameter[:row_count].detach().clone()))
    return tuple(trainable)


def update_weights(model: ResearchModel, optimizer: torch.optim.AdamW,
                   frozen_rows: tuple[tuple[torch.Tensor, torch.Tensor], ...], norms: Counter | None = None) -> float:
    for parameter, source in frozen_rows:
        if parameter.grad is not None:
            parameter.grad[:len(source)].zero_()
    if norms is not None:
        norms.update(layer_gradient_norms(model))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if frozen_rows:
        # AdamW also decays weights with zero gradient.
        with torch.no_grad():
            for parameter, source in frozen_rows:
                parameter[:len(source)].copy_(source)
    return norm.item()


def measure_training_rate(plan: DataPlan, config: AdaptiveConfig, origin: dict, device: torch.device,
                          batch_size: int, accumulation_steps: int) -> dict:
    model = restore_model(origin, device).train()
    frozen = freeze_source_parameters(model, origin.get("preserved_source_bits"))
    knobs = Knobs(**origin["knobs"])
    optimizer = build_optimizer(model, knobs)
    sampler = MixSampler(plan, config)
    mix = uniform_mix(plan)
    timed_steps = 3
    for step in range(timed_steps + 1):
        if step == 1:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation_steps):
            batch = sampler.draw(mix, batch_size)[:3]
            tokens, labels, targets = (value.to(device) for value in batch)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.precision == "bf16"):
                with collect_router_losses() as routing_costs:
                    classes, bits = model(tokens)
                classification, numeric = losses(classes, bits, labels, targets)
                loss = classification + knobs.numeric_weight * numeric
                if routing_costs:
                    loss = loss + ROUTER_BALANCE_WEIGHT * routing_loss(routing_costs, device)
            (loss / accumulation_steps).backward()
        update_weights(model, optimizer, frozen)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    updates = timed_steps / max(perf_counter() - started, 1e-9)
    return {"batch_size": batch_size, "steps_per_second": updates,
            "samples_per_second": updates * batch_size * accumulation_steps,
            "probe_steps": timed_steps + 1}


def probe_throughput(plan: DataPlan, experiment: Experiment, checkpoint: Path, device_name: str) -> dict:
    config = experiment.learning
    device = configure_device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    origin = open_checkpoint(checkpoint)
    base = config.batch_size
    sizes = sorted({base, max(base, min(128, 2 * base)), max(base, min(128, 4 * base))})
    rates = []
    error = None
    for batch_size in sizes:
        try:
            torch.manual_seed(config.seed)
            rates.append(measure_training_rate(plan, config, origin, device, batch_size, experiment.accumulation_steps))
        except (RuntimeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        if error:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break
    return {"device": device_name, "rates": rates, "error": error}


def throughput_settings(experiment: Experiment, devices: tuple[str, ...], probes: list[dict]) -> dict:
    base = experiment.learning.batch_size
    common = {row["batch_size"] for row in probes[0]["rates"]} if probes else set()
    rates_by_device = [{row["batch_size"]: row for row in probe["rates"]} for probe in probes]
    for rates in rates_by_device:
        common.intersection_update(rates)
    if base not in common:
        return {"status": "unavailable", "batch_size": base, "steps_per_branch": experiment.steps_per_round,
                "population": experiment.population}
    # A shared batch keeps competing branches on the same update and sample budget.
    eligible = [batch for batch in sorted(common) if all(rates[batch]["steps_per_second"] >=
                0.85 * rates[base]["steps_per_second"] for rates in rates_by_device)]
    batch = max(eligible, key=lambda size: min(rates[size]["samples_per_second"] for rates in rates_by_device))
    baseline = min(rates[base]["steps_per_second"] for rates in rates_by_device)
    selected = min(rates[batch]["steps_per_second"] for rates in rates_by_device)
    population = min(experiment.population, max(2, len(devices))) if experiment.policy == "evolving" else 1
    saved_waves = (math.ceil(experiment.population / len(devices)) / math.ceil(population / len(devices))
                   if experiment.policy == "evolving" else 1)
    # Leave more time between validation passes, using at most three times the configured updates.
    time_multiplier = min(3.0, max(2.0, saved_waves))
    steps = max(experiment.steps_per_round, round(experiment.steps_per_round * time_multiplier * selected / baseline))
    steps = min(steps, 3 * experiment.steps_per_round, 10**7)
    return {"status": "active", "batch_size": batch, "steps_per_branch": steps, "population": population,
            "steps_per_second": selected, "samples_per_second": min(rates[batch]["samples_per_second"]
                                                                    for rates in rates_by_device)}


def teaching_mix(job: Job, state: LoopState, plan: DataPlan) -> tuple[float, ...]:
    if job.experiment.policy == "fixed-random":
        return uniform_mix(plan)
    if job.experiment.policy == "fixed-curriculum":
        if job.experiment.learning.schedule:
            return schedule_mix(job.experiment.learning, state.step)
        curriculum_rounds = job.experiment.rounds or len(plan.buckets)
        index = min(len(plan.buckets) - 1, (job.round_number - 1) * len(plan.buckets) // curriculum_rounds)
        return tuple(0.8 if position == index else 0.2 / (len(plan.buckets) - 1)
                     for position in range(len(plan.buckets))) if len(plan.buckets) > 1 else (1.0,)

    ratio = job.branch.knobs.replay_ratio
    learned = [index for index in range(state.focus) if state.best[index] is not None
               and state.best[index] >= job.experiment.learning.promote_exact_match]
    if not learned:
        return state.mix
    return tuple(weight * (1 - ratio) + (ratio / len(learned) if index in learned else 0)
                 for index, weight in enumerate(state.mix))


def publish_progress(path: Path, value: dict) -> None:
    try:
        write_json(path, value)
    except OSError:
        # Progress telemetry must not interrupt training or mask a checkpoint failure.
        pass


def evaluation_progress(total: int, emit):
    last_update = 0.0

    def report(completed: int) -> None:
        nonlocal last_update
        now = perf_counter()
        if completed in {0, total} or now - last_update >= 0.6:
            emit(completed, total)
            last_update = now

    report(0)
    return report


def distillation_loss(student: tuple[torch.Tensor, torch.Tensor], teacher: tuple[torch.Tensor, torch.Tensor],
                      targets: torch.Tensor, temperature: float) -> torch.Tensor:
    def divergence(actual, expected):
        return F.kl_div(F.log_softmax(actual.float() / temperature, dim=-1),
                        F.softmax(expected.float() / temperature, dim=-1), reduction="none").sum(dim=-1)

    mask = targets.ne(IGNORE)
    numeric = divergence(student[1], teacher[1])
    return (divergence(student[0], teacher[0]).mean()
            + (numeric * mask).sum() / mask.sum().clamp_min(1)) * temperature ** 2


def shape_profiles(model: ResearchModel, plan: DataPlan, experiment: Experiment,
                   training_batch: tuple[torch.Tensor, ...], *, layers: bool = False) -> dict:
    config = experiment.learning
    model.eval()
    generator = torch.Generator().manual_seed(config.data_seed)
    count = min(len(plan.dev_dataset), 4 * experiment.calibration_samples)
    rows = torch.randperm(len(plan.dev_dataset), generator=generator)[:count]
    options = {"batch_size": config.batch_size, "factor": config.task == "factor"}
    profiles = {}
    if layers:
        with profile_blocks(model) as profiles["layer_profile"]:
            profiles["training_profile"] = calibration_score(model, *training_batch, **options)
    else:
        profiles["training_profile"] = calibration_score(model, *training_batch, **options)
    profiles["validation_profile"] = calibration_score(model, *plan.dev_dataset.batch(rows), **options)
    return profiles


def fit_ffn_growth(parent: ResearchModel, child: ResearchModel, batch: tuple[torch.Tensor, ...],
                   experiment: Experiment) -> dict:
    """Fit shared low-rank corrections to the Net2Net FFN width maps on training rows."""
    device = next(child.parameters()).device
    width = parent.config.intermediate_size
    rank = min(4, width)
    names = {module: name for name, module in child.named_modules()}
    transfers = []
    for before, after in zip(parent.blocks, child.blocks, strict=True):
        for (source_in, source_out), (target_in, target_out) in zip(ffn_layers(before), ffn_layers(after), strict=True):
            transfers.append((names[target_in], names[target_out], source_in.weight.detach(),
                              source_in.bias.detach(), source_out.weight.detach().T))
    left = torch.nn.Parameter(torch.zeros(2, 2 * width, rank, device=device))
    right = torch.nn.Parameter(torch.randn(2, rank, width, device=device) / math.sqrt(width))
    def mapped():
        weights = {}
        for input_name, output_name, input_weight, bias, output_weight in transfers:
            combined = torch.cat((input_weight, bias[:, None]), dim=1)
            expanded = combined.repeat(2, 1) + left[0] @ (right[0] @ combined)
            reduced = output_weight.repeat(2, 1) / 2 + left[1] @ (right[1] @ output_weight)
            weights[f"{input_name}.weight"] = expanded[:, :-1]
            weights[f"{input_name}.bias"] = expanded[:, -1]
            weights[f"{output_name}.weight"] = reduced.T
        return weights

    return {"method": "ffn", "rank": rank, **fit_weight_mapping(child, batch, experiment, mapped, (left, right))}


def fit_weight_mapping(child: ResearchModel, batch: tuple[torch.Tensor, ...], experiment: Experiment,
                       mapped, trainable: tuple[torch.nn.Parameter, ...]) -> dict:
    device = next(child.parameters()).device
    optimizer = torch.optim.AdamW(trainable, lr=experiment.learning.learning_rate)
    tokens, labels, targets = (tensor.to(device) for tensor in batch)
    batch_size = experiment.learning.batch_size
    batches = tuple(zip(tokens.split(batch_size), labels.split(batch_size), targets.split(batch_size), strict=True))
    totals = []
    child.eval().requires_grad_(False)
    for _ in range(experiment.operator_steps):
        optimizer.zero_grad(set_to_none=True)
        weights = mapped()
        total = 0.0
        for index, (inputs, truth, target) in enumerate(batches):
            classification, numeric = losses(*torch.func.functional_call(child, weights, (inputs,)), truth, target)
            task = (classification + numeric) * (len(inputs) / len(tokens))
            if not task.isfinite().item():
                raise ValueError("non-finite learned growth operator loss")
            task.backward(retain_graph=index + 1 < len(batches))
            total += task.item()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        totals.append(total)
    with torch.no_grad():
        parameters = dict(child.named_parameters())
        for name, weight in mapped().items():
            parameters[name].copy_(weight)
    child.requires_grad_(True)
    return {"steps": len(totals), "examples": len(tokens),
            "first_loss": totals[0], "last_loss": totals[-1]}


def ligo_target(experiment: Experiment, source: ModelConfig) -> ModelConfig | None:
    if source.kind == "mlp":
        return None
    hidden = source.hidden * (2 if 2 * source.hidden <= experiment.max_hidden else 1)
    ffn = source.intermediate_size * (2 if 2 * source.intermediate_size <= experiment.max_ffn_hidden else 1)
    attention_limit = max(experiment.max_hidden, experiment.learning.model_config.attention_size)
    head_scale = 2 if 2 * source.attention_size <= attention_limit and source.heads <= 64 else 1
    blocks = min(experiment.max_blocks, source.blocks + 1)
    if (hidden, ffn, head_scale, blocks) == (source.hidden, source.intermediate_size, 1, source.blocks):
        return None
    return replace(source, hidden=hidden, ffn_hidden=ffn, heads=source.heads * head_scale,
                   attention_hidden=source.attention_size * head_scale, blocks=blocks)


def lossless_target(experiment: Experiment, shape: ModelConfig) -> ModelConfig | None:
    if shape.kind == "mlp" or experiment.learning.precision == "q1":
        return None
    head_dimension = shape.attention_size // shape.heads
    attention_limit = max(experiment.max_hidden, experiment.learning.model_config.attention_size)
    heads = min(128, attention_limit // head_dimension, shape.heads + 1)
    hidden = min(experiment.max_hidden, shape.hidden + max(1, shape.hidden // 2))
    ffn = min(experiment.max_ffn_hidden, shape.intermediate_size + max(1, shape.intermediate_size // 2))
    blocks = min(experiment.max_blocks, shape.blocks + 1)
    if (hidden, heads, ffn, blocks) == (shape.hidden, shape.heads, shape.intermediate_size, shape.blocks):
        return None
    return replace(shape, hidden=hidden, heads=heads, attention_hidden=heads * head_dimension,
                   ffn_hidden=ffn, blocks=blocks)


def failed_branch_record(job: Job, exc: BaseException, steps_per_round: int) -> dict:
    """Synthesize a failed-branch record when a worker process dies outright.

    A RAM OOM, an unpicklable exception or a full disk inside one branch must not take
    the whole study down: the caller keeps collecting the remaining branches, and the
    round proceeds with this branch excluded from selection.
    """
    return {"branch": job.branch.name, "parent": job.parent.name, "device": job.device,
            "knobs": asdict(job.branch.knobs), "growth": job.branch.growth, "prune": job.branch.prune,
            "planned_steps": steps_per_round, "batch_size": job.batch_size, "previous_step": None,
            "status": "failed", "reason": f"{type(exc).__name__}: {exc}",
            "steps": 0, "probe_steps": 0, "seconds": 0.0, "tokens": 0, "training_rows": 0}


def run_branch(plan: DataPlan, job: Job) -> dict:
    attempts = [(job, None)]
    if job.device.startswith("cuda:"):
        attempts.extend(((job, "activation"), (replace(job, device="cpu"), "cpu")))
    memory_error = None
    retry_seconds = 0.0
    for attempt, recovery in attempts:
        started = perf_counter()
        if recovery:
            print(f"{job.branch}: CUDA OOM on {job.device}; retrying from {job.parent.name} ({recovery})", flush=True)
        cpu_slot = nullcontext()
        if recovery == "cpu":
            publish_progress(job.target.with_suffix(".progress.json"),
                             {"status": "waiting_ram", "steps": 0, "device": "cpu", "memory_recovery": recovery})
            cpu_slot = FileLock(job.target.parent / ".ram-fallback.lock")
        try:
            with cpu_slot:
                result = run_branch_attempt(plan, attempt, recovery)
        except RuntimeError as exc:
            if attempt.device == "cpu" or not is_cuda_oom(exc):
                raise
            memory_error = str(exc)
        else:
            if recovery:
                result.update(requested_device=job.device, memory_recovery=recovery, recovered_from=memory_error,
                              retry_cuda_seconds=retry_seconds)
                result["seconds"] += retry_seconds
            return result
        retry_seconds += perf_counter() - started
        release_cuda_memory()


def run_branch_attempt(plan: DataPlan, job: Job, recovery: str | None) -> dict:
    experiment, branch = job.experiment, job.branch
    config, knobs = experiment.learning, branch.knobs
    batch_size = job.batch_size or config.batch_size
    progress_path = job.target.with_suffix(".progress.json")

    def progress(status: str, steps: int, **detail) -> None:
        value = {"status": status, "steps": steps, **detail}
        if recovery:
            value.update(device=job.device, memory_recovery=recovery)
        publish_progress(progress_path, value)

    progress("initializing", 0)
    device = configure_device(job.device)
    offload_activations = recovery == "activation"
    activation_saves = torch.autograd.graph.save_on_cpu if offload_activations else nullcontext
    use_bf16 = device.type == "cuda" and config.precision == "bf16"
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed((config.seed + job.round_number) % (2**63))
    origin = open_checkpoint(job.parent)
    state = LoopState(**origin["state"])
    steps = probe_steps = 0
    started = perf_counter()
    result = {"branch": branch.name, "parent": job.parent.name, "device": str(device),
              "knobs": asdict(knobs), "growth": branch.growth, "planned_steps": experiment.steps_per_round,
              "batch_size": batch_size,
              "previous_step": state.step}
    if config.precision == "bf16" and not use_bf16:
        result["effective_precision"] = "fp32"
    if branch.prune is not None:
        result["prune"] = branch.prune
    advanced = experiment.advanced_shape_search and (experiment.policy == "evolving" or experiment.shape_track is not None)
    try:
        model = restore_model(origin, device)
        factor = config.task == "factor"
        teacher = None
        calibration = None
        if advanced:
            profile_sampler = MixSampler(plan, config)
            calibration = profile_sampler.draw(uniform_mix(plan), experiment.calibration_samples)[:3]
            if branch.growth or branch.prune:
                progress("profiling", steps)
            if experiment.distill_weight and (branch.prune or branch.growth == "stack"):
                teacher = model.eval().requires_grad_(False)
        if branch.growth is not None:
            learned = branch.growth in {"learned-ffn", "ligo"}
            if learned and (calibration is None or not experiment.operator_steps):
                raise ValueError("learned growth requires enabled calibration and operator steps")
            if branch.growth == "random":
                target = replace(model.config, blocks=model.config.blocks + 1)
                child = reshape_model(model, target, neutral_blocks=False)
            elif branch.growth == "lossless":
                target = lossless_target(experiment, model.config)
                if target is None:
                    raise ValueError("there is no supported larger shape for lossless expansion")
                child = grow_lossless(model, target)
            elif branch.growth == "ligo":
                target = ligo_target(experiment, model.config)
                if target is None:
                    raise ValueError("there is no supported larger shape for factorized width/depth expansion")
                child = ResearchModel(target, weight_bits=model.weight_bits, gated_loops=tuple(model.loop_gates())).to(device)
                rank = min(4, model.config.hidden, model.config.intermediate_size, model.config.attention_size)
                operator = FactorizedGrowth(model, child, rank).to(device)
                result["growth_operator"] = {"method": "ligo", "rank": rank, **fit_weight_mapping(
                    child, calibration, experiment, operator, tuple(operator.parameters()))}
                del operator
            else:
                child = grow_model(model, "ffn" if learned else branch.growth)
            result["architecture"] = child.config.as_dict()
            tokens = calibration[0] if calibration is not None else plan.dev_dataset.tokens
            if branch.growth == "learned-ffn":
                result["growth_operator"] = fit_ffn_growth(model, child, calibration, experiment)
            check = growth_check(model, child, tokens, config.batch_size)
            check["required"] = branch.growth not in {"stack", "random"} and not learned
            result["transfer_gate"] = check
            if check["required"] and not check["passed"]:
                raise ValueError("the expanded model changed outputs before training")
            model = child
            del child
        elif branch.prune is not None:
            if calibration is None:
                model = prune_model(model, branch.prune)
            else:
                model, result["prune_profile"] = calibrated_prune(model, branch.prune, calibration,
                                                                   config.batch_size, factor=factor)
        result["architecture"] = model.config.as_dict()
        result["parameters"] = sum(parameter.numel() for parameter in model.parameters())
        result["forward_macs"] = model.config.forward_macs()
        if teacher is not None:
            result["distillation"] = {"teacher": job.parent.name, "weight": experiment.distill_weight,
                                      "temperature": experiment.distill_temperature,
                                      "forward_macs": teacher.config.forward_macs()}
        inherit_optimizer = branch.growth is None and branch.prune is None
        result["optimizer_inherited"] = inherit_optimizer
        preserved_source_bits = origin["preserved_source_bits"] if experiment.preserve_source_weights else None
        frozen_rows = freeze_source_parameters(model, preserved_source_bits)
        optimizer = build_optimizer(model, knobs, origin["optimizer"] if inherit_optimizer else None,
                                    offload_activations=offload_activations)
        del origin["model"], origin["optimizer"]
        sampler = MixSampler(plan, config)
        sampler.rng.setstate(origin["sampler_rng"])
        for _ in range(job.round_number - origin.get("round", job.round_number - 1) - 1):
            # Following a rollback, start another deterministic sample sequence from the same parent.
            sampler.rng.getrandbits(64)
        sampler.unique_relations.update(origin["unique_relations"])
        sampler.exposed_rows = origin["exposed_rows"]
        mix = sampler.normalize(teaching_mix(job, state, plan))
        snapshot = parameter_snapshot(model) if config.diagnostics else {}
        norms, observed = Counter(), Counter()
        totals = Counter({"classification_loss": 0.0, "numeric_loss": 0.0, "gradient_norm": 0.0})
        model.train()
        progress("training", steps)
        next_progress = perf_counter() + 1
        training_started = perf_counter()
        validation_seconds = 0.0
        accumulation = experiment.accumulation_steps
        checks = 0

        def validate_branch() -> list[dict]:
            report = evaluation_progress(len(plan.dev_dataset), lambda completed, total: progress(
                "evaluating", steps, completed=completed, total=total))
            return gate_metrics(model, plan.dev_dataset, plan, config, device, progress=report)

        for _ in range(experiment.steps_per_round):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(accumulation):
                tokens, labels, targets, picks = sampler.draw(mix, batch_size)
                tokens, labels, targets = (tensor.to(device) for tensor in (tokens, labels, targets))
                observed.update(picks)
                with activation_saves(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    with collect_router_losses() as routing_costs:
                        classes, logits = model(tokens)
                    classification, numeric = losses(classes, logits, labels, targets)
                    loss = classification + knobs.numeric_weight * numeric
                    if routing_costs:
                        route = routing_loss(routing_costs, device)
                        loss = loss + ROUTER_BALANCE_WEIGHT * route
                        totals["routing_balance_loss"] += route.item() / accumulation
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_outputs = teacher(tokens)
                        distill = distillation_loss((classes, logits), teacher_outputs, targets,
                                                    experiment.distill_temperature)
                        loss = loss + experiment.distill_weight * distill
                        totals["distillation_loss"] += distill.item() / accumulation
                if not torch.isfinite(loss).item():
                    raise ValueError("non-finite training loss")
                (loss / accumulation).backward()
                totals.update({"classification_loss": classification.item() / accumulation,
                               "numeric_loss": numeric.item() / accumulation})
            if steps == 0 and branch.growth == "width":
                separate_widened_embeddings(model)
            elif steps == 0 and branch.growth == "ffn":
                separate_widened_ffn(model)
            elif steps == 0 and branch.growth == "heads":
                separate_added_heads(model)
            norm = update_weights(model, optimizer, frozen_rows, norms if config.diagnostics else None)
            steps += 1
            totals["gradient_norm"] += norm
            if steps % config.evaluate_every == 0 and steps < experiment.steps_per_round:
                validation_started = perf_counter()
                validation = validate_branch()
                validation_seconds += perf_counter() - validation_started
                checks += 1
                result["latest_periodic_validation"] = {"step": steps, "macro_exact_match": score(validation)}
                model.train()
                progress("training", steps)
                next_progress = perf_counter() + 1
            now = perf_counter()
            if now >= next_progress and steps < experiment.steps_per_round:
                progress("training", steps)
                next_progress = now + 1
        training_seconds = max(perf_counter() - training_started - validation_seconds, 1e-9)
        result.update(training_seconds=training_seconds, steps_per_second=steps / training_seconds,
                      samples_per_second=steps * batch_size * accumulation / training_seconds,
                      accumulation_steps=accumulation, periodic_validations=checks)

        del teacher
        observed_state = replace(state, step=state.step + steps, window_steps=steps)
        dev = validate_branch()
        if advanced:
            result.update(shape_profiles(model, plan, experiment, calibration, layers=True))
        means = {name: total / steps for name, total in totals.items()}
        diagnosis = diagnose(dev, origin["dev"], means, config, observed_state)
        if experiment.policy in {"fixed-random", "fixed-curriculum"}:
            decision = fixed_decision(experiment.policy, observed_state, mix, diagnosis, plan)
        else:
            decision = decide(diagnosis, observed_state, config)
        if decision.action == "ABORT":
            raise ValueError(decision.reason)
        next_state = advance(observed_state, decision, diagnosis, config, 0)
        details = None
        if config.diagnostics:
            probe_batch = None
            if (state.window + 1) % config.probe_every_windows == 0 and branch.name == "control":
                probe_batch = MixSampler(plan, config).draw(uniform_mix(plan), config.probe_batch)[:3]
            details = diagnostic_block(model, plan, config, device, observed_state, dev, origin["dev"], norms,
                                       steps, snapshot, {row["bucket"]: row["numeric_examples"] for row in origin["dev"]},
                                       probe_batch)
            if details.get("probe"):
                probe_steps = details["probe"]["steps"]
        progress("saving", steps)
        save_branch(job.target, model, optimizer, sampler, next_state, dev, knobs, job.round_number,
                    preserved_source_bits=preserved_source_bits)
        result.update(status="evaluated", dev=dev, learning=asdict(decision), diagnostics=details,
                      loss=means, mix=mix, sampled={plan.buckets[index].name: count for index, count in observed.items()},
                      exposed_rows=sampler.exposed_rows, unique_relations=len(sampler.unique_relations))
    except (RuntimeError, ValueError) as exc:
        if device.type == "cuda" and isinstance(exc, RuntimeError) and is_cuda_oom(exc):
            raise
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    progress(result["status"], steps)
    training_rows = steps * batch_size * experiment.accumulation_steps
    result.update(steps=steps, probe_steps=probe_steps,
                  training_rows=training_rows,
                  tokens=training_rows * (sum(config.model_config.widths) + 1),
                  seconds=perf_counter() - started,
                  peak_vram_mib=torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None)
    if result.get("forward_macs"):
        teacher_macs = (result.get("distillation") or {}).get("forward_macs", 0)
        result["estimated_training_macs"] = training_rows * (3 * result["forward_macs"] + teacher_macs)
        operator = result.get("growth_operator")
        if operator:
            result["estimated_training_macs"] += 3 * operator["steps"] * operator["examples"] * result["forward_macs"]
    return result


def shape_signal(experiment: Experiment, incumbent: dict, plateau: int,
                 rules: list[str], profile: dict | None) -> str:
    if plateau < experiment.growth_patience:
        return "before_growth_patience"
    if any(rule.endswith(":exploding") for rule in rules):
        return "unstable_gradients"
    validation = score(incumbent["dev"])
    if validation >= experiment.learning.promote_exact_match:
        return "validation_target_met"
    if not profile:
        return "waiting_for_calibration"
    train = profile["training_profile"]
    dev = profile["validation_profile"]
    if not train["numeric_examples"] or not dev["numeric_examples"]:
        return "missing_numeric_calibration"
    if train["exact"] / train["numeric_examples"] - validation > 0.15:
        return "training_validation_gap"
    # Allow capacity trials when both splits lack exact answers and have material prediction loss.
    return "capacity_candidate" if min(train["loss"], dev["loss"]) >= 0.15 else "low_calibration_loss"


def branch_plan(experiment: Experiment, incumbent: dict, round_number: int, plateau: int,
                rules: list[str], profile: dict | None = None) -> list[Branch]:
    knobs = Knobs(**incumbent["knobs"])
    control = Branch("control", knobs)
    if experiment.shape_track:
        stages = SHAPE_TRACKS[experiment.shape_track]
        for index, (before, after) in enumerate(zip(stages, stages[1:]), 1):
            if round_number == index * experiment.rounds // len(stages) + 1:
                return [Branch("grow-ffn", knobs, growth="ffn") if after > before
                        else Branch("prune-ffn", knobs, prune="ffn")]
        return [control]
    if experiment.policy != "evolving":
        return [control]
    low = experiment.learning.learning_rate / 16
    high = experiment.learning.learning_rate * 16
    choices = [Branch("lower-lr", replace(knobs, learning_rate=max(low, knobs.learning_rate / 1.5))),
               Branch("more-replay", replace(knobs, replay_ratio=min(0.5, knobs.replay_ratio + 0.15))),
               Branch("more-numeric-loss", replace(knobs, numeric_weight=min(2.0, knobs.numeric_weight * 1.25))),
               Branch("higher-lr", replace(knobs, learning_rate=min(high, knobs.learning_rate * 1.5))),
               Branch("less-replay", replace(knobs, replay_ratio=max(0.0, knobs.replay_ratio - 0.15))),
               Branch("less-numeric-loss", replace(knobs, numeric_weight=max(0.5, knobs.numeric_weight / 1.25)))]
    config = ModelConfig(**incumbent["architecture"])
    shape_changes = []
    advanced = experiment.advanced_shape_search
    specified = experiment.shape_strategies is not None
    plateau_ready = plateau >= experiment.growth_patience
    growth_ready = specified or (shape_signal(experiment, incumbent, plateau, rules, profile)
                                 == "capacity_candidate" if advanced else plateau_ready)
    growing = not experiment.preserve_source_weights and experiment.allow_growth and growth_ready
    pruning = not experiment.preserve_source_weights and experiment.allow_pruning and (specified or advanced or plateau_ready)
    if advanced:
        growth_shape = config.ffn_hidden or config.intermediate_size * 2
        attention_limit = max(experiment.max_hidden, experiment.learning.model_config.attention_size)
        can_double_attention = 2 * config.attention_size <= attention_limit and 2 * config.heads <= 128
        if growing and experiment.operator_steps:
            if experiment.operator_mode == "ligo" and ligo_target(experiment, config) is not None:
                shape_changes.append(Branch("grow-ligo", knobs, "ligo"))
            elif experiment.operator_mode == "ffn" and config.intermediate_size * 2 <= experiment.max_ffn_hidden:
                shape_changes.append(Branch("grow-learned-ffn", knobs, "learned-ffn"))
        if growing and experiment.lossless_expansion and lossless_target(experiment, config) is not None:
            shape_changes.append(Branch("grow-lossless", knobs, "lossless"))
        if growing and config.kind != "mlp" and config.experts < experiment.max_experts:
            shape_changes.append(Branch("grow-experts", knobs, "experts"))
        if pruning and config.experts > 1:
            shape_changes.append(Branch("prune-experts", knobs, prune="experts"))
        if growing and config.blocks < experiment.max_blocks:
            shape_changes.append(Branch("grow-depth", knobs, "depth"))
        if pruning and config.blocks > 1:
            shape_changes.append(Branch("prune-depth", knobs, prune="depth"))
        if growing and config.intermediate_size * 2 <= experiment.max_ffn_hidden:
            shape_changes.append(Branch("grow-ffn", knobs, "ffn"))
        if pruning and config.intermediate_size > 1:
            shape_changes.append(Branch("prune-ffn", knobs, prune="ffn"))
        if growing and config.blocks < experiment.max_blocks:
            shape_changes.append(Branch("grow-stack", knobs, "stack"))
        if growing and can_double_attention and config.hidden * 2 <= experiment.max_hidden and growth_shape <= experiment.max_ffn_hidden:
            shape_changes.append(Branch("grow-width", knobs, "width"))
        if pruning and config.kind != "mlp" and config.heads > 1:
            shape_changes.append(Branch("prune-heads", knobs, prune="heads"))
        if growing and config.kind != "mlp" and can_double_attention:
            shape_changes.append(Branch("grow-heads", knobs, "heads"))
        if growing and config.kind == "looped" and config.loops < experiment.max_loops:
            shape_changes.append(Branch("grow-loops", knobs, "loops"))
        if pruning and config.hidden > 1:
            shape_changes.append(Branch("prune-width", knobs, prune="width"))
    elif not experiment.preserve_source_weights and (specified or plateau_ready):
        if experiment.allow_growth and config.hidden * 2 <= experiment.max_hidden and config.heads * 2 <= 128:
            shape_changes.append(Branch("grow-width", knobs, "width"))
        if experiment.allow_pruning and config.blocks > 1:
            shape_changes.append(Branch("prune-depth", knobs, prune="depth"))
        if experiment.allow_growth and config.blocks < experiment.max_blocks:
            shape_changes.append(Branch("grow-depth", knobs, "depth"))
        if experiment.allow_pruning and config.hidden > 1:
            shape_changes.append(Branch("prune-width", knobs, prune="width"))
        if experiment.allow_growth and config.kind == "looped" and config.loops < experiment.max_loops:
            shape_changes.append(Branch("grow-loops", knobs, "loops"))
    if specified:
        if experiment.allow_growth and config.blocks < experiment.max_blocks:
            shape_changes.append(Branch("grow-random", knobs, "random"))
        if experiment.allow_pruning and config.kind == "looped" and config.loops > 1:
            shape_changes.append(Branch("prune-loops", knobs, prune="loops"))
        shape_changes = [candidate for candidate in shape_changes if candidate.name in experiment.shape_strategies]
    rotation = (round_number - 1) % len(choices)
    mutations = choices[rotation:] + choices[:rotation]
    if any(rule.endswith(":exploding") for rule in rules):
        mutations.remove(choices[0])
        mutations.insert(0, choices[0])
    mutations = [candidate for candidate in mutations if candidate.knobs != knobs]
    if shape_changes:
        offset = (round_number - 1 if specified else (round_number - 1) // 2) % len(shape_changes)
        shape_changes = shape_changes[offset:] + shape_changes[:offset]
    # Automatically selected strategies alternate with optimizer trials in a two-branch round.
    if shape_changes and (specified or not mutations or (experiment.population == 2 and round_number % 2 == 0)):
        proposals = shape_changes + mutations
    elif shape_changes:
        proposals = mutations[:1] + shape_changes + mutations[1:]
    else:
        proposals = mutations
    selected = [control, *proposals[:experiment.population - 1]]
    return selected + [Branch(f"continuation-{index}", knobs) for index in range(len(selected), experiment.population)]


def score(metrics: list[dict]) -> float:
    values = [row["exact_match"] for row in metrics if row["exact_match"] is not None]
    return sum(values) / len(values)


def gate(candidate: list[dict], reference: list[dict], tolerance: float) -> list[str]:
    prior = {row["bucket"]: row for row in reference}
    if not prior or len(prior) != len(candidate) or prior.keys() != {row["bucket"] for row in candidate}:
        return ["validation bucket set changed"]
    failures = []
    for row in candidate:
        name = row["bucket"]
        baseline = prior[name]
        if row["missing"] and baseline["missing"] and row["numeric_examples"] == baseline["numeric_examples"] == 0:
            continue
        if (row["missing"] or row["insufficient_denominator"]
                or row["numeric_examples"] != baseline["numeric_examples"] or row["exact_match"] is None
                or not math.isfinite(row["exact_match"]) or baseline["exact_match"] is None):
            failures.append(f"{name}: validation denominator invalid")
        elif baseline["exact_match"] - row["exact_match"] > tolerance + 1e-12:
            failures.append(f"{name}: exact match regressed from {baseline['exact_match']:.4f} to {row['exact_match']:.4f}")
    return failures


def select_branch(results: list[dict], reference: list[dict], tolerance: float, *,
                  resource_penalty: float | None = None) -> dict | None:
    control = results[0]
    control_dev = control["dev"] if control["status"] == "evaluated" else None
    if control_dev is not None and gate(control_dev, reference, 1.0):
        control_dev = None
    control_score = score(control_dev) if control_dev is not None else None
    accepted = []
    for candidate in results:
        if candidate["status"] != "evaluated":
            continue
        failures = gate(candidate["dev"], reference, tolerance)
        if not failures:
            candidate["score"] = score(candidate["dev"])
            if resource_penalty is not None and control_dev is not None:
                params = candidate["parameters"] / control["parameters"]
                macs = candidate["forward_macs"] / control["forward_macs"]
                adjustment = resource_penalty * (math.log2(params) + math.log2(macs)) / 2
                candidate["selection_objective"] = candidate["score"] - adjustment
                candidate["resource_ratios"] = {"parameters": params, "forward_macs": macs}
        if not failures and candidate is not control:
            if control_dev is None:
                failures.append("the matched continuation could not be scored")
            else:
                failures = gate(candidate["dev"], control_dev, tolerance)
                difference = candidate.get("selection_objective", candidate["score"]) - control_score
                smaller_tie = (candidate.get("prune") and candidate["parameters"] < control["parameters"]
                               and abs(difference) <= 1e-12)
                if not failures and difference <= 1e-12 and not smaller_tie:
                    failures.append("no improvement over the matched continuation")
        candidate["gate_failures"] = failures
        candidate["status"] = "rejected" if failures else "eligible"
        if not failures:
            accepted.append(candidate)
    winner = max(accepted, default=None,
                 key=lambda item: (item.get("selection_objective", item["score"]), -item["parameters"]))
    for candidate in accepted:
        candidate["status"] = "selected" if candidate is winner else "outscored"
    return winner


def initial_model(experiment: Experiment) -> tuple[ResearchModel, dict | None]:
    config = experiment.learning
    architecture = config.model_config
    weight_bits = QUANTIZED_PRECISIONS.get(config.precision)
    if experiment.initial_weights is None:
        return ResearchModel(architecture, weight_bits=weight_bits), None
    path = Path(experiment.initial_weights)
    step = None
    if path.suffix.lower() == ".nrsa":
        model, manifest = load_package(path, torch.device("cpu"), allow_legacy=True)
        source_config, weights = model.config, model.state_dict()
        digest = manifest["package_sha256"]
        kind = "model"
    else:
        with path.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        if "configuration" in checkpoint:
            source_config = ModelConfig(**checkpoint_configuration(checkpoint)["architecture"])
            step = checkpoint["step"]
        else:
            source_config = ModelConfig(**checkpoint["architecture"])
            gates = tuple(checkpoint["gated_loops"])
            if not source_config.loop_gate_indices and gates:
                source_config = replace(source_config, loop_gate_indices=gates)
            step = checkpoint["state"]["step"]
        weights = checkpoint["model"]
        del checkpoint
        kind = "checkpoint"
    if not experiment.reshape_initial_weights and not architecture.loop_gate_indices and source_config.loop_gate_indices:
        architecture = replace(architecture, loop_gate_indices=source_config.loop_gate_indices)
    if experiment.preserve_source_weights and source_config.modulus_bits >= architecture.modulus_bits:
        raise ValueError("preserving source weights requires a larger target modulus")
    reshape = experiment.reshape_initial_weights and replace(source_config, modulus_bits=architecture.modulus_bits) != architecture
    with torch.device("meta"):
        result = ResearchModel(source_config if reshape else architecture, weight_bits=weight_bits)
    load_initial_weights(result, source_config, weights)
    initialization = {"kind": kind, "file": path.name, "sha256": digest, "step": step}
    if reshape:
        result = reshape_model(result, architecture)
        initialization.update(source_architecture=source_config.as_dict(), target_architecture=result.config.as_dict())
    if source_config.modulus_bits != architecture.modulus_bits:
        initialization.update(source_modulus_bits=source_config.modulus_bits, target_modulus_bits=architecture.modulus_bits)
    if experiment.preserve_source_weights:
        initialization["preserved_source_weights"] = True
    return result, initialization


def start_experiment(experiment: Experiment, device: str, output: Path, plan: DataPlan) -> dict:
    config = experiment.learning
    torch.manual_seed(config.seed)
    model, initialization = initial_model(experiment)
    # Keep the seed checkpoint and its frozen validation evidence before exploring any branches.
    primary = configure_device(device)
    model.to(primary)
    preserved_source_bits = initialization["source_modulus_bits"] if experiment.preserve_source_weights else None
    freeze_source_parameters(model, preserved_source_bits)
    knobs = Knobs(config.learning_rate)
    optimizer = build_optimizer(model, knobs)
    sampler = MixSampler(plan, config)
    dev = gate_metrics(model, plan.dev_dataset, plan, config, primary)
    focus = next(index for index, row in enumerate(dev) if not row["missing"])
    initial_mix = target_mix(focus, "focus", config, plan.non_empty) if focus else config.initial_mix
    mix = sampler.normalize(initial_mix or uniform_mix(plan))
    state = LoopState(0, 0, mix, focus, (0,) * len(mix), (None,) * len(mix), plan.non_empty,
                      window_steps=experiment.steps_per_round)
    path = output / "checkpoints" / "seed.pt"
    path.parent.mkdir(exist_ok=True)
    save_branch(path, model, optimizer, sampler, state, dev, knobs, 0, preserved_source_bits=preserved_source_bits)
    registry = {"schema_version": 1, "config_sha256": json_hash(experiment.specification()),
                "data_sha256": plan.fingerprint["relations_sha256"], "status": "running", "rounds": [],
                "incumbent": path.name, "peak_score": score(dev), "best_dev": dev, "plateau": 0,
                "seconds": 0.0, "rules": [], "seed_device": str(primary)}
    if experiment.advanced_shape_search and experiment.policy == "evolving":
        batch = sampler.draw(uniform_mix(plan), experiment.calibration_samples)[:3]
        registry["shape_profile"] = shape_profiles(model, plan, experiment, batch)
    study_plan = {"configuration": experiment.specification(), "data": plan.fingerprint,
                  "status_contract": "research checkpoints; held-out scored after selection"}
    if initialization:
        registry["initialization"] = initialization
        study_plan["initialization"] = initialization
    write_json(output / "plan.json", study_plan)
    return registry


def publish_selected_model(experiment: Experiment, output: Path, model: ResearchModel, report: dict) -> None:
    package = output / f"{MODEL_NAME}.nrsa"
    started = perf_counter()
    previous = None

    def progress(stage: str, fraction: float) -> None:
        nonlocal previous
        start, end = {"quantize": (0, 40), "weights": (40, 60), "package": (60, 99), "complete": (100, 100)}[stage]
        current = {"stage": stage, "percent": round(start + (end - start) * fraction)}
        if current != previous:
            write_json(output / "export.json", current)
            previous = current

    training = {"run_id": output.parent.name if output.name == "research" else output.name,
                "step": report["selected_optimizer_steps"], "checkpoint": report["selected"],
                "training": {"precision": experiment.learning.precision}, "scope": "adaptive_research",
                "data_sha256": report["data_sha256"], "tested_widths": []}
    progress("quantize" if model.weight_bits is not None else "weights", 0)
    export_model(package, model, training, {"scope": "adaptive_research", "held_out": report["held_out"]}, progress=progress)
    progress("complete", 1)
    report.update(package=package.name, export_seconds=perf_counter() - started)


def recover_evaluation(operation, experiment: Experiment, device: str, *args, **kwargs) -> dict:
    try:
        return operation(experiment, device, *args, **kwargs)
    except RuntimeError as exc:
        if device == "cpu" or not is_cuda_oom(exc):
            raise
    release_cuda_memory()
    print(f"{operation.__name__}: CUDA OOM on {device}; continuing on CPU RAM", flush=True)
    return operation(experiment, "cpu", *args, **kwargs)


def finalize(experiment: Experiment, device: str, output: Path, plan: DataPlan, registry: dict,
             *, publish: bool) -> dict:
    report_path = output / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_bytes())
        if publish and (not report.get("package") or not (output / f"{MODEL_NAME}.nrsa").is_file()):
            registry["status"] = "finalizing"
            write_json(output / "registry.json", registry)
            checkpoint = open_checkpoint(output / "checkpoints" / registry["incumbent"])
            model = restore_model(checkpoint, configure_device(device))
            publish_selected_model(experiment, output, model, report)
            write_json(report_path, report)
        if registry["status"] != "completed":
            registry["status"] = "completed"
            write_json(output / "registry.json", registry)
        return report
    registry["status"] = "finalizing"
    publish_progress(output / "export.json", {"stage": "prepare_evaluation"})
    write_json(output / "registry.json", registry)
    started = perf_counter()
    checkpoint = open_checkpoint(output / "checkpoints" / registry["incumbent"])
    primary = configure_device(device)
    model = restore_model(checkpoint, primary)
    if primary.type == "cuda":
        torch.cuda.synchronize(primary)
    evaluation_started = perf_counter()
    progress = evaluation_progress(len(plan.held_out_dataset), lambda completed, total: publish_progress(
        output / "export.json", {"stage": "evaluate", "completed": completed, "total": total}))
    held_out = gate_metrics(model, plan.held_out_dataset, plan, experiment.learning, primary, progress=progress)
    if primary.type == "cuda":
        torch.cuda.synchronize(primary)
    evaluation_seconds = perf_counter() - evaluation_started
    branches = [branch for history in registry["rounds"] for branch in history["branches"]]
    report = {"schema_version": 1, "status": "completed", "policy": experiment.policy,
              "config_sha256": registry["config_sha256"], "data_sha256": registry["data_sha256"],
              "selected": registry["incumbent"], "rounds": len(registry["rounds"]),
              "stop_reason": registry.get("stop_reason", "round_budget"),
              "rollbacks": sum(history["action"] == "rollback" for history in registry["rounds"]),
              "architecture": model.config.as_dict(), "knobs": checkpoint["knobs"], "dev": checkpoint["dev"],
              "held_out": held_out, "selected_optimizer_steps": checkpoint["state"]["step"],
              "selected_exposed_rows": checkpoint["exposed_rows"],
              "selected_unique_train_relations": len(checkpoint["unique_relations"]),
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "planned_optimizer_steps": sum(branch["planned_steps"] for branch in branches),
              "total_optimizer_steps": sum(branch["steps"] for branch in branches),
              "total_training_tokens": sum(branch["tokens"] for branch in branches),
              "total_training_rows": sum(branch.get("training_rows", branch["steps"] * experiment.learning.batch_size)
                                         for branch in branches),
              "total_probe_steps": sum(branch["probe_steps"] for branch in branches),
              "branch_seconds": sum(branch["seconds"] for branch in branches),
              "held_out_evaluation_seconds": evaluation_seconds,
              "evaluation_device": str(primary),
              "forward_macs": model.config.forward_macs(),
              "gpu_hours": sum(branch["seconds"] if branch["device"].startswith("cuda") else
                               branch.get("retry_cuda_seconds", 0) for branch in branches) / 3600,
              "seconds": registry["seconds"] + perf_counter() - started}
    if all("estimated_training_macs" in branch for branch in branches if branch["steps"]):
        macs = sum(branch.get("estimated_training_macs", 0) for branch in branches)
        report.update(estimated_training_macs=macs, estimated_training_flops=2 * macs)
    report["growth_operator_steps"] = sum((branch.get("growth_operator") or {}).get("steps", 0) for branch in branches)
    if registry.get("initialization"):
        report["initialization"] = registry["initialization"]
    if experiment.tune_throughput:
        report["throughput_probe_steps"] = registry.get("throughput_probe_steps", 0)
    if publish:
        publish_selected_model(experiment, output, model, report)
    write_json(report_path, report)
    registry["status"] = "completed"
    write_json(output / "registry.json", registry)
    return report


def run_rounds(experiment: Experiment, devices: tuple[str, ...], output: Path, plan: DataPlan,
               registry: dict, control: Path, *, publish: bool) -> dict:
    # Workers only receive training and development rows. Final evaluation uses the unmodified plan.
    working = replace(plan, splits={"train": plan.splits["train"]}, held_out_dataset=None, held_out_bucket_of_row=())
    worker_settings = replace(experiment, final_test_dataset=None)
    probe_devices = devices[:experiment.population] if experiment.policy == "evolving" else devices[:1]
    used_steps = sum(branch["steps"] for entry in registry["rounds"] for branch in entry["branches"])
    with ExitStack() as stack:
        executors = ([stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")))
                      for _ in devices] if len(devices) > 1 else [])
        while True:
            command = read_control(control)
            if command == "finish":
                registry.update(status="finalizing", stop_reason="requested")
                write_json(output / "registry.json", registry)
                retry_shared_file(lambda: control.unlink(missing_ok=True))
                break
            if command in {"pause", "stop"}:
                registry.update(status="paused", control=command)
                write_json(output / "registry.json", registry)
                retry_shared_file(lambda: control.unlink(missing_ok=True))
                return {"status": "paused", "rounds": len(registry["rounds"]), "selected": registry["incumbent"]}
            number = len(registry["rounds"]) + 1
            if experiment.rounds is not None and number > experiment.rounds:
                break
            remaining = None if experiment.max_steps is None else experiment.max_steps - used_steps
            if remaining is not None and remaining <= 0:
                registry["stop_reason"] = "step_budget"
                break
            budget = experiment.learning.max_seconds
            if budget is not None and registry["seconds"] >= budget:
                registry["stop_reason"] = "time_budget"
                break
            started = perf_counter()
            parent_path = output / "checkpoints" / registry["incumbent"]
            parent = open_checkpoint(parent_path)
            round_settings = worker_settings
            batch_size = experiment.learning.batch_size
            pace = None
            if experiment.tune_throughput:
                key = json_hash({"architecture": parent["architecture"], "devices": probe_devices})
                speed = registry.get("throughput", {})
                if speed.get("key") != key or speed.get("status") == "benchmarking":
                    parameters = sum(value.numel() for value in parent["model"].values())
                    speed = {"key": key, "parameters": parameters, "status": "above_limit"}
                    if parameters <= experiment.throughput_parameter_limit:
                        registry["throughput"] = {**speed, "status": "benchmarking", "started_ns": time_ns()}
                        write_json(output / "registry.json", registry)
                        probe_started = perf_counter()
                        if executors:
                            futures = [executor.submit(probe_throughput, working, experiment, parent_path, device)
                                       for executor, device in zip(executors[:len(probe_devices)], probe_devices, strict=True)]
                            probes = [future.result() for future in futures]
                        else:
                            probes = [probe_throughput(working, experiment, parent_path, devices[0])]
                        speed.update(throughput_settings(experiment, probe_devices, probes), probes=probes)
                        registry["throughput_probe_steps"] = registry.get("throughput_probe_steps", 0) + sum(
                            sample["probe_steps"] for probe in probes for sample in probe["rates"])
                        registry["seconds"] += perf_counter() - probe_started
                        started = perf_counter()
                    registry["throughput"] = speed
                    write_json(output / "registry.json", registry)
                    if read_control(control) in {"pause", "stop", "finish"} or (budget is not None and registry["seconds"] >= budget):
                        continue
                if speed["status"] == "active":
                    round_settings = replace(worker_settings, steps_per_round=speed["steps_per_branch"],
                                             population=max(2, speed["population"]))
                    batch_size = speed["batch_size"]
            profile = registry.get("shape_profile")
            candidates = branch_plan(round_settings, parent, number, registry["plateau"], registry["rules"], profile)
            if remaining is not None:
                candidates = candidates[:remaining]
                round_settings = replace(round_settings,
                                         steps_per_round=min(round_settings.steps_per_round, remaining // len(candidates)))
            if experiment.tune_throughput:
                shape_change = any(branch.growth or branch.prune for branch in candidates)
                if shape_change:
                    # The batch probe measured the parent architecture. Use the common base batch for shape trials.
                    batch_size = experiment.learning.batch_size
                pace = {"batch_size": batch_size, "steps_per_branch": round_settings.steps_per_round,
                        "population": len(candidates), "shape_trials": shape_change}
            advanced = experiment.advanced_shape_search and experiment.policy == "evolving"
            signal = (shape_signal(experiment, parent, registry["plateau"], registry["rules"], profile)
                      if advanced and experiment.shape_strategies is None else None)
            prior_dev = parent["dev"]
            parent_architecture = parent["architecture"]
            del parent
            with TemporaryDirectory(prefix="shaping-", dir=output) as directory:
                paths = [Path(directory) / f"{candidate.name}.pt" for candidate in candidates]
                jobs = [Job(branch, round_settings, devices[index % len(devices)], number, parent_path, paths[index], batch_size)
                        for index, branch in enumerate(candidates)]
                live_round = {
                    "round": number, "started_ns": time_ns(), "work_directory": Path(directory).name,
                    "branches": [{"branch": job.branch.name, "device": job.device,
                                  "planned_steps": round_settings.steps_per_round} for job in jobs],
                }
                if pace is not None:
                    live_round["throughput"] = pace
                publish_progress(output / LIVE_ROUND_FILE, live_round)
                def collect(job: Job, invoke) -> dict:
                    # A branch process that dies outright (RAM OOM, disk full) is recorded
                    # as a failed branch; the round keeps its remaining branches.
                    try:
                        return invoke()
                    except (RuntimeError, ValueError, OSError) as exc:
                        return failed_branch_record(job, exc, round_settings.steps_per_round)

                if executors:
                    futures = [executors[index % len(executors)].submit(run_branch, working, job)
                               for index, job in enumerate(jobs)]
                    results = [collect(job, lambda: future.result())
                               for job, future in zip(jobs, futures, strict=True)]
                else:
                    results = [collect(job, lambda job=job: run_branch(working, job)) for job in jobs]
                used_steps += sum(branch["steps"] for branch in results)
                publish_progress(output / LIVE_ROUND_FILE, {**live_round, "phase": "selecting"})
                evolving = experiment.policy == "evolving"
                reference = registry["best_dev"] if evolving else prior_dev
                winner = select_branch(results, reference, experiment.gate_tolerance if evolving else 1.0,
                                       resource_penalty=experiment.resource_penalty if advanced else None)
                if all(branch["status"] == "failed" for branch in results) or (experiment.shape_track and winner is None):
                    registry.update(status="failed", failed_attempt={"round": number, "parent_architecture": parent_architecture,
                                                                     "branches": results})
                    write_json(output / "registry.json", registry)
                    return {"status": "failed", "rounds": len(registry["rounds"]), "branches": results}
                publish_progress(output / LIVE_ROUND_FILE, {**live_round, "phase": "saving"})
                if winner is not None:
                    name = f"round-{number:05d}-{winner['branch']}.pt"
                    target = output / "checkpoints" / name
                    retry_shared_file(lambda: paths[results.index(winner)].replace(target))
                    registry["incumbent"] = name
                    registry["rules"] = (winner.get("diagnostics") or {}).get("rules_fired", [])
                    if advanced:
                        registry["shape_profile"] = {key: winner[key] for key in ("training_profile", "validation_profile")}
                    registry["best_dev"] = [old if new["exact_match"] is None
                                            else max(old, new, key=lambda row: row["exact_match"])
                                            for old, new in zip(reference, winner["dev"], strict=True)]
                improved = winner is not None and winner["score"] > registry["peak_score"] + 1e-12
                if improved:
                    registry.update(peak_score=winner["score"], plateau=0)
                else:
                    registry["plateau"] += 1
                registry["rounds"].append({"round": number, "parent": parent_path.name,
                                           "adopted": registry["incumbent"], "action": "select" if winner else "rollback",
                                           "branches": results})
                if any(candidate.growth or candidate.prune for candidate in candidates):
                    registry["rounds"][-1]["parent_architecture"] = parent_architecture
                if signal is not None:
                    registry["rounds"][-1]["shape_signal"] = signal
                if pace is not None:
                    registry["rounds"][-1]["throughput"] = pace
                registry["seconds"] += perf_counter() - started
                registry["status"] = "running"
                write_json(output / "registry.json", registry)
                print(json.dumps({"event": "round", "round": number, "selected": registry["incumbent"],
                                  "decisions": {record["branch"]: record["status"] for record in results}}), flush=True)
    return recover_evaluation(finalize, experiment, devices[0], output, plan, registry, publish=publish)


def run_experiment(experiment: Experiment, devices: tuple[str, ...], output: Path, *, resume: bool = False,
                   control: Path | None = None, data_plan: DataPlan | None = None, publish: bool = True) -> dict:
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("provide distinct device slots for adaptive-v1")
    for name in devices:
        device = configure_device(name)
        if str(device) != name or (len(devices) > 1 and device.type != "cuda"):
            raise ValueError("use cpu or explicit cuda:<index> devices; parallel slots require distinct CUDA cards")
        if experiment.learning.precision == "bf16":
            if device.type != "cuda":
                raise ValueError("BF16 needs CUDA devices with native BF16 support")
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError(f"{device} does not support native BF16")
    output = output.resolve()
    control = control or output / "adaptive-v1.control"
    output.mkdir(parents=True, exist_ok=True)
    registry_path = output / "registry.json"
    try:
        with FileLock(output / ".adaptive-v1.lock", timeout=0):
            from_disk = registry_path.is_file()
            if from_disk != resume:
                raise ValueError("existing adaptive-v1 runs require --resume; new runs need a new output directory")
            if not resume and any(path.name != ".adaptive-v1.lock" and path.resolve() != control.resolve()
                                  for path in output.iterdir()):
                raise ValueError("the output directory contains unrelated files")
            plan = data_plan if data_plan is not None else experiment.data_plan()
            if resume:
                registry = json.loads(registry_path.read_bytes())
                if (registry["config_sha256"] != json_hash(experiment.specification())
                        or registry["data_sha256"] != plan.fingerprint["relations_sha256"]):
                    raise ValueError("cannot resume with a different study configuration or data split")
                if registry["status"] in {"completed", "finalizing"}:
                    return recover_evaluation(finalize, experiment, devices[0], output, plan, registry, publish=publish)
            else:
                registry = {"schema_version": 1, "status": "initializing",
                            "config_sha256": json_hash(experiment.specification()),
                            "data_sha256": plan.fingerprint["relations_sha256"]}
                write_json(registry_path, registry)
            if registry["status"] == "initializing":
                registry = recover_evaluation(start_experiment, experiment, devices[0], output, plan)
                write_json(registry_path, registry)
            return run_rounds(experiment, devices, output, plan, registry, control, publish=publish)
    except Timeout as exc:
        raise ValueError(f"an adaptive-v1 process is already using {output}") from exc


def run_comparison(experiment: Experiment, devices: tuple[str, ...], output: Path, seeds: tuple[int, ...], *,
                   resume: bool = False, control: Path | None = None, shapes: bool = False) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**63 for seed in seeds):
        raise ValueError("comparison needs distinct seeds in [0, 2**63)")
    if experiment.learning.max_seconds is not None:
        raise ValueError("remove learning.max_seconds for step-budget comparisons")
    if experiment.rounds is None or experiment.max_steps is not None:
        raise ValueError("matched-budget comparisons require finite rounds and use their per-round step budget")
    if experiment.tune_throughput:
        raise ValueError("throughput tuning is incompatible with matched-budget comparisons")
    final_ffn = experiment.learning.model_config.intermediate_size
    if shapes and (experiment.rounds < 5 or final_ffn % 4 or 2 * final_ffn > experiment.max_ffn_hidden
                   or experiment.initial_weights is not None or experiment.shape_strategies is not None):
        raise ValueError("shape comparison requires at least five rounds, no imported weights, and an FFN divisible "
                         "by four with room to double")
    if shapes:
        experiment = replace(experiment, advanced_shape_search=True)
    total_rounds = experiment.rounds if shapes else experiment.rounds * experiment.population
    if total_rounds > 10000:
        raise ValueError("comparison needs rounds times population at most 10000")
    output = output.resolve()
    control = control or output / "adaptive-v1.control"
    output.mkdir(parents=True, exist_ok=True)
    specification = {"configuration": experiment.specification(), "seeds": list(seeds)}
    if shapes:
        specification["shape_tracks"] = {name: list(stages) for name, stages in SHAPE_TRACKS.items()}
    plan_path = output / "comparison-plan.json"
    try:
        with FileLock(output / ".comparison.lock", timeout=0):
            plan = experiment.data_plan()
            if experiment.target_validation_dataset or experiment.final_test_dataset:
                specification["data_sha256"] = plan.fingerprint["relations_sha256"]
            if resume:
                if not plan_path.is_file() or json.loads(plan_path.read_bytes()) != specification:
                    raise ValueError("comparison resume needs the original configuration and seeds")
            else:
                if any(path.name != ".comparison.lock" and path.resolve() != control.resolve()
                       for path in output.iterdir()):
                    raise ValueError("the comparison directory is in use; choose a new path or use --resume")
                write_json(plan_path, specification)
            pairs = []
            for seed in seeds:
                arms = {}
                for letter, policy in zip("ABCD", POLICIES, strict=True):
                    learning = replace(experiment.learning, seed=seed)
                    if shapes:
                        initial_ffn = final_ffn // 4 * SHAPE_TRACKS[letter][0]
                        model = replace(learning.model_config, ffn_hidden=initial_ffn)
                        study = replace(experiment, policy="fixed-random", shape_track=letter,
                                        advanced_shape_search=True, learning=replace(learning, model=model.as_dict()))
                    else:
                        study = replace(experiment, policy=policy, learning=learning,
                                        rounds=experiment.rounds if letter == "D" else total_rounds)
                    lane = output / str(seed) / letter
                    report = run_experiment(study, devices, lane, resume=(lane / "registry.json").is_file(),
                                            control=control, data_plan=plan, publish=letter == "D")
                    if report["status"] != "completed":
                        return {**report, "seed": seed, "arm": letter}
                    arms[letter] = report
                    if shapes and report["architecture"]["ffn_hidden"] != final_ffn:
                        raise ValueError(f"shape arm {letter} did not reach the registered final FFN size")
                pairs.append({"seed": seed, "arms": arms, "held_out_macro_exact_vs_A": {
                    letter: score(arms[letter]["held_out"]) - score(arms["A"]["held_out"]) for letter in "BCD"}})
            result = {"schema_version": 1, "status": "completed", "seeds": pairs,
                      "planned_steps_per_arm": total_rounds * experiment.steps_per_round,
                      "budget_unit": "optimizer updates across all branches; probes reported separately"}
            if shapes:
                result.update(comparison="staged_ffn", final_ffn_hidden=final_ffn)
            write_json(output / "comparison.json", result)
            return result
    except Timeout as exc:
        raise ValueError(f"a comparison is already using {output}") from exc
