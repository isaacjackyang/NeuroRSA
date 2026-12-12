from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import IGNORE
from .model import ModelConfig, NeuroRSA
from .quantization import project_weight


class ResearchModel(NeuroRSA):
    """Restore loop gates also from research checkpoints predating portable architectures."""

    def __init__(self, config: ModelConfig, *, weight_bits: int | None = None,
                 gated_loops: tuple[int, ...] | None = None):
        if gated_loops is not None and gated_loops != config.loop_gate_indices:
            if config.loop_gate_indices:
                raise ValueError("research checkpoint loop gates disagree with its architecture")
            config = replace(config, loop_gate_indices=gated_loops)
        super().__init__(config, weight_bits=weight_bits)


def ffn_layers(block: nn.Module) -> tuple[tuple[nn.Linear, nn.Linear], ...]:
    if hasattr(block, "sparse_ffn"):
        return tuple((expert[0], expert[-1]) for expert in block.sparse_ffn.experts)
    if hasattr(block, "channels"):
        return ((block.channels[1], block.channels[-1]),)
    return ((block.ffn_in, block.ffn_out),)


def zero_residual_outputs(block: nn.Module) -> None:
    residual = block.mix[-1] if hasattr(block, "mix") else block.attention_out
    for layer in (residual, *(output for _, output in ffn_layers(block))):
        layer.weight.zero_()
        layer.bias.zero_()


@torch.no_grad()
def reshape_model(parent: ResearchModel, target: ModelConfig, *, neutral_blocks: bool = True) -> ResearchModel:
    """Warm-start a user-selected shape with the shared channels, heads and blocks."""
    source = parent.config
    if source.kind != target.kind:
        raise ValueError("manual reshaping requires the same architecture type")
    device = next(parent.parameters()).device
    with torch.device(device):
        child = ResearchModel(target, weight_bits=parent.weight_bits)
    previous = parent.state_dict()

    def copy_shared(old: torch.Tensor, new: torch.Tensor) -> None:
        overlap = tuple(slice(0, min(before, after)) for before, after in zip(old.shape, new.shape, strict=True))
        new[overlap].copy_(old[overlap])

    for name, parameter in child.named_parameters():
        if name not in previous:
            continue
        old = previous[name]
        if ".qkv." in name:
            old = old.unflatten(0, (3, source.heads, -1))
            parameter = parameter.unflatten(0, (3, target.heads, -1))
        elif name.endswith(".attention_out.weight"):
            old = old.unflatten(1, (source.heads, -1))
            parameter = parameter.unflatten(1, (target.heads, -1))
        copy_shared(old, parameter)

    if (source.experts == 1) != (target.experts == 1):
        for old_block, new_block in zip(parent.blocks, child.blocks):
            for old_layer, new_layer in zip(ffn_layers(old_block)[0], ffn_layers(new_block)[0], strict=True):
                copy_shared(old_layer.weight, new_layer.weight)
                copy_shared(old_layer.bias, new_layer.bias)
            if target.experts > 1:
                router = new_block.sparse_ffn.router
                router.weight.zero_()
                router.bias.zero_()
    if neutral_blocks:
        for index in range(source.blocks, target.blocks):
            zero_residual_outputs(child.blocks[index])
    return child


@torch.no_grad()
def grow_model(parent: ResearchModel, axis: str) -> ResearchModel:
    config = parent.config
    if axis in {"depth", "stack"}:
        config = replace(config, blocks=config.blocks + 1)
    elif axis == "width":
        config = replace(config, hidden=config.hidden * 2, heads=config.heads * 2,
                         attention_hidden=None if config.attention_hidden is None else 2 * config.attention_size)
    elif axis == "heads" and config.kind != "mlp":
        config = replace(config, heads=config.heads * 2, attention_hidden=config.attention_size * 2)
    elif axis == "ffn":
        config = replace(config, ffn_hidden=config.intermediate_size * 2)
    elif axis == "experts" and config.kind != "mlp":
        config = replace(config, experts=config.experts + 1)
    elif axis == "loops" and config.kind == "looped":
        config = replace(config, loops=config.loops + 1, loop_gate_indices=(*config.loop_gate_indices, config.loops))
    else:
        raise ValueError(f"unsupported growth axis for {config.kind}: {axis}")

    device = next(parent.parameters()).device
    child = ResearchModel(config, weight_bits=parent.weight_bits).to(device)
    previous = parent.state_dict()
    for name, parameter in child.named_parameters():
        source = previous.get(name)
        if source is None:
            continue
        if axis == "experts" and ".sparse_ffn.router." in name:
            parameter[:len(source)].copy_(source)
            parameter[-1].copy_(source[-1])
            continue
        if source.shape != parameter.shape:
            module_name, field = name.rsplit(".", 1)
            module = child.get_submodule(module_name)
            repeat = tuple(after // before for before, after in zip(source.shape, parameter.shape, strict=True))
            if module_name.endswith(".qkv"):
                # Repeat complete heads inside each of the Q, K and V projections.
                source = source.unflatten(0, (3, -1)).repeat(1, *repeat).flatten(0, 1)
            else:
                source = source.repeat(*repeat)
            if isinstance(module, nn.Linear) and field == "weight":
                source = source / repeat[1]
        parameter.copy_(source)

    if axis == "depth":
        zero_residual_outputs(child.blocks[-1])
    elif axis == "stack":
        child.blocks[-1].load_state_dict(parent.blocks[-1].state_dict())
    elif axis == "experts":
        for original, expanded in zip(parent.blocks, child.blocks, strict=True):
            previous_experts = ffn_layers(original)
            copies = ffn_layers(expanded)
            for (old_in, old_out), (new_in, new_out) in zip(
                    (*previous_experts, previous_experts[-1]), copies, strict=True):
                new_in.load_state_dict(old_in.state_dict())
                new_out.load_state_dict(old_out.state_dict())
    return child


@torch.no_grad()
def grow_lossless(parent: ResearchModel, target: ModelConfig) -> ResearchModel:
    """Expand a pre-RMSNorm Transformer with a zero-padded residual subspace."""
    source = parent.config
    old_dim = source.attention_size // source.heads
    new_dim = target.attention_size // target.heads
    if source.kind == "mlp" or (source.kind, source.modulus_bits, source.loops, source.h0_alpha, source.experts) != (
            target.kind, target.modulus_bits, target.loops, target.h0_alpha, target.experts):
        raise ValueError("lossless expansion requires matching Transformer, modulus, loops and expert count")
    if (target.hidden < source.hidden or target.heads < source.heads or new_dim < old_dim
            or target.intermediate_size < source.intermediate_size or target.blocks < source.blocks):
        raise ValueError("lossless expansion cannot reduce model dimensions")
    if parent.weight_bits == 1:
        raise ValueError("lossless expansion requires FP32, BF16 or per-row quantization with at least two bits")
    device = next(parent.parameters()).device
    target = replace(target, embedding_gain=source.embedding_gain or target.hidden > source.hidden)
    child = ResearchModel(target, weight_bits=parent.weight_bits).to(device)
    state_scale = math.sqrt(target.hidden / source.hidden)

    def effective(weight):
        # Start from the source quantization grid so rescaling cannot flip a rounded half-step.
        return project_weight(weight, parent.weight_bits) if parent.weight_bits else weight

    for name in ("tokens", "positions", "fields", "widths"):
        old = effective(getattr(parent, name).weight) * state_scale
        expanded = getattr(child, name).weight
        expanded.copy_(old[:, :1].expand_as(expanded))
        expanded[:, :source.hidden].copy_(old)
    if target.embedding_gain:
        child.embedding_gain.zero_()
        if source.embedding_gain:
            child.embedding_gain[:source.hidden].copy_(parent.embedding_gain)
        else:
            child.embedding_gain[:source.hidden].fill_(1)
    for original, expanded in ((parent.initial_norm, child.initial_norm), (parent.final_norm, child.final_norm)):
        expanded.weight[:source.hidden].copy_(original.weight)
    for loop, gate in parent.loop_gates().items():
        child.loop_gates()[loop].copy_(gate)

    def linear(old, new, input_indices=None, output_indices=None, *, input_scale=1,
               output_scale=1):
        if input_indices is None:
            input_indices = torch.arange(old.in_features, device=device)
        if output_indices is None:
            output_indices = torch.arange(old.out_features, device=device)
        weights = effective(old.weight) / input_scale * output_scale
        extended = weights[:, :1].expand(-1, new.in_features).clone()
        extended.index_copy_(1, input_indices, weights)
        new.weight.zero_()
        new.weight.index_copy_(0, output_indices, extended)
        if old.bias is not None:
            new.bias.zero_()
            new.bias.index_copy_(0, output_indices, old.bias * (output_scale.flatten() if torch.is_tensor(output_scale)
                                                                    else output_scale))

    if hasattr(parent, "reinject"):
        linear(parent.reinject, child.reinject, input_scale=state_scale, output_scale=state_scale)
    for old, new in ((parent.classifier, child.classifier), (parent.bit_head, child.bit_head)):
        linear(old, new, input_scale=state_scale)
    attention = (torch.arange(source.heads, device=device)[:, None] * new_dim
                 + torch.arange(old_dim, device=device)).flatten()
    qkv = torch.cat([attention + i * target.attention_size for i in range(3)])
    qkv_scale = torch.ones(3 * source.attention_size, 1, device=device)
    qkv_scale[:source.attention_size] = math.sqrt(new_dim / old_dim)
    for old, new in zip(parent.blocks, child.blocks):
        for name in ("attention_norm", "ffn_norm"):
            getattr(new, name).weight[:source.hidden].copy_(getattr(old, name).weight)
        linear(old.qkv, new.qkv, output_indices=qkv, input_scale=state_scale, output_scale=qkv_scale)
        linear(old.attention_out, new.attention_out, input_indices=attention, output_scale=state_scale)
        if source.experts > 1:
            linear(old.sparse_ffn.router, new.sparse_ffn.router, input_scale=state_scale)
        for (before_in, before_out), (after_in, after_out) in zip(ffn_layers(old), ffn_layers(new), strict=True):
            linear(before_in, after_in, input_scale=state_scale)
            # Extra FFN channels start with constant activations, so their outgoing edges have a gradient.
            extra = slice(source.intermediate_size, target.intermediate_size)
            after_in.bias[extra].fill_(0.1)
            linear(before_out, after_out, output_scale=state_scale)
            if target.intermediate_size > source.intermediate_size:
                after_out.bias.sub_(effective(after_out.weight)[:, extra] @ F.gelu(after_in.bias[extra]))
    for block in child.blocks[source.blocks:]:
        zero_residual_outputs(block)
    return child


def narrower_config(config: ModelConfig) -> ModelConfig:
    heads = max(1, config.heads // 2)
    if config.attention_hidden is None:
        hidden = config.hidden // config.heads * heads if config.heads > 1 else config.hidden // 2
        return replace(config, hidden=hidden, heads=heads)
    return replace(config, hidden=config.hidden // 2, heads=heads,
                   attention_hidden=config.attention_size // config.heads * heads)


def residual_pruning_axes(model: ResearchModel) -> dict[str, tuple[int, ...]]:
    """Locate residual axes independently of similarly sized attention and FFN axes."""
    inputs = [model.tokens, model.positions, model.fields, model.widths, model.classifier, model.bit_head]
    outputs = []
    norms = [model.initial_norm, model.final_norm]
    for block in model.blocks:
        if hasattr(block, "qkv"):
            inputs.append(block.qkv)
            outputs.append(block.attention_out)
            norms.extend((block.attention_norm, block.ffn_norm))
            if hasattr(block, "sparse_ffn"):
                inputs.append(block.sparse_ffn.router)
        else:
            norms.extend((block.norm, block.channels[0]))
        for expand, contract in ffn_layers(block):
            inputs.append(expand)
            outputs.append(contract)
    names = {module: name for name, module in model.named_modules()}
    axes = {f"{names[layer]}.weight": (1,) for layer in inputs}
    for layer in outputs:
        axes[f"{names[layer]}.weight"] = axes[f"{names[layer]}.bias"] = (0,)
    axes.update({f"{names[layer]}.weight": (0,) for layer in norms})
    if hasattr(model, "reinject"):
        axes["reinject.weight"] = (0, 1)
    if model.config.embedding_gain:
        axes["embedding_gain"] = (0,)
    return axes


@torch.no_grad()
def prune_model(parent: ResearchModel, axis: str, *, remove_block: int | None = None,
                keep_channels: tuple[torch.Tensor, ...] = (), keep_experts: tuple[torch.Tensor, ...] = (),
                keep_residual: torch.Tensor | None = None) -> ResearchModel:
    config = parent.config
    if axis == "depth" and config.blocks > 1:
        remove_block = config.blocks - 1 if remove_block is None else remove_block
        if not 0 <= remove_block < config.blocks:
            raise ValueError("removed block is outside the model")
        config = replace(config, blocks=config.blocks - 1)
    elif axis == "width" and config.hidden > 1:
        config = narrower_config(config)
    elif axis == "heads" and config.kind != "mlp" and config.heads > 1:
        heads = max(1, config.heads // 2)
        config = replace(config, heads=heads, attention_hidden=config.attention_size // config.heads * heads)
    elif axis == "ffn" and config.intermediate_size > 1:
        config = replace(config, ffn_hidden=config.intermediate_size // 2)
    elif axis == "loops" and config.kind == "looped" and config.loops > 1:
        loops = config.loops - 1
        config = replace(config, loops=loops, loop_gate_indices=tuple(i for i in config.loop_gate_indices if i < loops))
    elif axis == "experts" and config.experts > 1:
        config = replace(config, experts=config.experts - 1)
    else:
        raise ValueError(f"cannot prune model {axis} any further")

    device = next(parent.parameters()).device
    child = ResearchModel(config, weight_bits=parent.weight_bits).to(device)
    previous = parent.state_dict()
    residual_axes = residual_pruning_axes(parent) if axis == "width" and keep_residual is not None else {}
    for name, parameter in child.named_parameters():
        source_name = name
        if axis == "depth" and name.startswith("blocks."):
            prefix, index, field = name.split(".", 2)
            index = int(index)
            source_name = f"{prefix}.{index + (index >= remove_block)}.{field}"
        source = previous.get(source_name)
        if source is None and axis == "experts":
            continue
        if axis in {"width", "heads"} and ".qkv." in name:
            # Slice Q, K and V separately so the smaller projection retains all three.
            source = source.unflatten(0, (3, -1))[:, :config.attention_size].flatten(0, 1)
        for dimension in residual_axes.get(name, ()):
            source = source.index_select(dimension, keep_residual)
        parameter.copy_(source[tuple(slice(0, size) for size in parameter.shape)])
    old_blocks = parent.blocks if keep_channels else ()
    new_blocks = child.blocks if keep_channels else ()
    for old, new, indices in zip(old_blocks, new_blocks, keep_channels, strict=True):
        if axis == "ffn":
            for (old_in, old_out), (new_in, new_out) in zip(ffn_layers(old), ffn_layers(new), strict=True):
                new_in.weight.copy_(old_in.weight.index_select(0, indices))
                new_in.bias.copy_(old_in.bias.index_select(0, indices))
                new_out.weight.copy_(old_out.weight.index_select(1, indices))
        else:
            old_in, old_out, new_in, new_out = old.qkv, old.attention_out, new.qkv, new.attention_out
            attention = parent.config.attention_size
            projections = torch.cat(tuple(indices + stride * attention for stride in range(3)))
            new_in.weight.copy_(old_in.weight.index_select(0, projections))
            new_in.bias.copy_(old_in.bias.index_select(0, projections))
            new_out.weight.copy_(old_out.weight.index_select(1, indices))
    if axis == "experts":
        indices_by_block = keep_experts or (torch.arange(config.experts, device=device),) * config.blocks
        for old, new, indices in zip(parent.blocks, child.blocks, indices_by_block, strict=True):
            old_experts = ffn_layers(old)
            for old_index, (new_in, new_out) in zip(indices.tolist(), ffn_layers(new), strict=True):
                old_in, old_out = old_experts[old_index]
                new_in.load_state_dict(old_in.state_dict())
                new_out.load_state_dict(old_out.state_dict())
            if config.experts > 1:
                for name in ("weight", "bias"):
                    source = getattr(old.sparse_ffn.router, name)
                    getattr(new.sparse_ffn.router, name).copy_(source.index_select(0, indices))
    return child


@torch.inference_mode()
def calibration_score(model: ResearchModel, tokens: torch.Tensor, labels: torch.Tensor,
                      targets: torch.Tensor, *, batch_size: int, factor: bool = False) -> dict:
    exact = numeric_examples = 0
    total = 0.0
    device = next(model.parameters()).device
    for inputs, truth, target in zip(tokens.split(batch_size), labels.split(batch_size),
                                     targets.split(batch_size), strict=True):
        inputs, truth, target = (tensor.to(device) for tensor in (inputs, truth, target))
        classes, bits = model(inputs)
        mask = target.ne(IGNORE)
        valid = mask.any(dim=-1)
        predicted = bits.argmax(-1)
        correct = (predicted.eq(target) | ~mask).all(dim=-1)
        if factor:
            width = model.config.widths[0]
            left, right = slice(1, 1 + width), slice(1 + width, 1 + 2 * width)
            swapped = target.clone()
            swapped[:, left], swapped[:, right] = target[:, right], target[:, left]
            correct |= (predicted.eq(swapped) | ~mask).all(dim=-1)
        exact += (correct & valid).sum().item()
        numeric_examples += valid.sum().item()
        classification = F.cross_entropy(classes, truth, reduction="sum")
        numeric = F.cross_entropy(bits[mask], target[mask], reduction="sum") if mask.any() else 0.0
        combined = classification + numeric / max(1, mask.sum().item()) * len(inputs)
        if not combined.isfinite().item():
            raise ValueError("non-finite architecture calibration loss")
        total += combined.item()
    return {"exact": exact, "numeric_examples": numeric_examples, "loss": total / len(tokens)}


@torch.no_grad()
def calibrated_prune(parent: ResearchModel, axis: str, batch: tuple[torch.Tensor, ...],
                     batch_size: int, *, factor: bool = False) -> tuple[ResearchModel, dict]:
    """Profile training rows, then score physically compacted candidates."""
    parent.eval()
    baseline = calibration_score(parent, *batch, batch_size=batch_size, factor=factor)
    candidates = []
    if axis == "loops":
        child = prune_model(parent, axis)
        chosen = {"axis": axis, "removed_loop": parent.config.loops - 1}
    elif axis == "depth":
        for index, block in enumerate(parent.blocks):
            # Ablate the same block on every shared-weight pass without copying the model at each trial.
            hook = block.register_forward_hook(lambda _layer, args, _result: args[0])
            try:
                candidates.append({"removed_block": index, **calibration_score(
                    parent, *batch, batch_size=batch_size, factor=factor)})
            finally:
                hook.remove()
        chosen = max(candidates, key=lambda item: (item["exact"], -item["loss"]))
        child = prune_model(parent, axis, remove_block=chosen["removed_block"])
    elif axis == "experts":
        device = next(parent.parameters()).device
        removed = []
        for block_index, block in enumerate(parent.blocks):
            trials = []
            for expert_index in range(parent.config.experts):
                def suppress(_module, _inputs, output, index=expert_index):
                    scores = output.clone()
                    scores[:, index] = -torch.inf
                    return scores

                hook = block.sparse_ffn.router.register_forward_hook(suppress)
                try:
                    trials.append({"block": block_index, "expert": expert_index, **calibration_score(
                        parent, *batch, batch_size=batch_size, factor=factor)})
                finally:
                    hook.remove()
            candidates.extend(trials)
            removed.append(max(trials, key=lambda item: (item["exact"], -item["loss"]))["expert"])
        indices = tuple(torch.tensor([index for index in range(parent.config.experts) if index != drop], device=device)
                        for drop in removed)
        child = prune_model(parent, axis, keep_experts=indices)
        chosen = {"axis": axis, "removed_experts": removed, "previous_per_block": parent.config.experts,
                  "kept_per_block": child.config.experts, "selection": "expert ablation"}
    elif axis in {"ffn", "heads"}:
        # Use the contribution to the residual update, then keep complete neurons or heads.
        ffn = axis == "ffn"
        channels = parent.config.intermediate_size if ffn else parent.config.attention_size
        groups = channels if ffn else parent.config.heads
        group_size = channels // groups
        device = next(parent.parameters()).device
        importance = [torch.zeros(channels, device=device) for _ in parent.blocks]
        hooks = []
        for block, total in zip(parent.blocks, importance, strict=True):
            outputs = [output for _, output in ffn_layers(block)] if ffn else [block.attention_out]
            for output in outputs:
                weight = project_weight(output.weight, parent.weight_bits) if parent.weight_bits else output.weight
                influence = weight.float().abs().sum(dim=0)

                def accumulate(_layer, args, *, total=total, influence=influence):
                    activations = args[0].reshape(-1, channels).float().abs()
                    total.add_(activations.sum(dim=0) * influence)

                hooks.append(output.register_forward_pre_hook(accumulate))
        try:
            for inputs in batch[0].split(batch_size):
                parent(inputs.to(device))
        finally:
            for hook in hooks:
                hook.remove()
        selected = [values.reshape(groups, group_size).sum(dim=1).argsort(descending=True, stable=True)
                    [:groups // 2].sort().values for values in importance]
        indices = tuple((keep[:, None] * group_size + torch.arange(group_size, device=device)).flatten()
                        for keep in selected)
        child = prune_model(parent, axis, keep_channels=indices)
        chosen = {"kept_per_block": groups // 2, "previous_per_block": groups, "axis": axis,
                  "selection": "mean absolute activation × output weight magnitude"}
    elif axis == "width":
        device = next(parent.parameters()).device
        importance = torch.zeros(parent.config.hidden, device=device)
        for head in (parent.classifier, parent.bit_head):
            weight = project_weight(head.weight, parent.weight_bits) if parent.weight_bits else head.weight
            importance.add_(weight.abs().sum(dim=0))
        activation = torch.zeros_like(importance)

        def accumulate(_layer, _inputs, output):
            activation.add_(output.reshape(-1, parent.config.hidden).float().abs().sum(dim=0))

        hook = parent.final_norm.register_forward_hook(accumulate)
        try:
            for inputs in batch[0].split(batch_size):
                parent(inputs.to(device))
        finally:
            hook.remove()
        width = narrower_config(parent.config).hidden
        kept = (importance * activation).argsort(descending=True, stable=True)[:width].sort().values
        child = prune_model(parent, axis, keep_residual=kept)
        chosen = {"axis": axis, "kept_channels": width, "previous_channels": parent.config.hidden,
                  "selection": "mean absolute residual activation × readout weight magnitude"}
    else:
        raise ValueError(f"unsupported calibrated pruning axis: {axis}")
    after = calibration_score(child.eval(), *batch, batch_size=batch_size, factor=factor)
    return child, {"examples": len(batch[0]), "before": baseline, "after": after,
                   "selected": chosen, "candidates": candidates}


@torch.inference_mode()
def growth_check(parent: ResearchModel, child: ResearchModel, tokens: torch.Tensor, batch_size: int) -> dict:
    parent.eval()
    child.eval()
    device = next(parent.parameters()).device
    max_error = 0.0
    passed = True
    for batch in tokens.split(batch_size):
        inputs = batch.to(device)
        for original, grown in zip(parent(inputs), child(inputs), strict=True):
            error = (original - grown).abs().max()
            max_error = max(max_error, error.nan_to_num(nan=float("inf")).item())
            passed &= torch.allclose(original, grown, atol=1e-5, rtol=1e-4)
    return {"passed": passed, "max_logit_error": max_error if math.isfinite(max_error) else None,
            "examples": len(tokens)}


def separate_widened_embeddings(model: ResearchModel) -> None:
    # Keep transfer logits intact, then break duplication on the first update so the new width can learn independently.
    gradient = model.tokens.weight.grad
    gradient[:, model.config.hidden // 2:].zero_()


def separate_widened_ffn(model: ResearchModel) -> None:
    for block in model.blocks:
        for expanded, _ in ffn_layers(block):
            for parameter in (expanded.weight, expanded.bias):
                if parameter.grad is not None:
                    parameter.grad[model.config.intermediate_size // 2:].zero_()


def separate_added_heads(model: ResearchModel) -> None:
    for block in model.blocks:
        for parameter in (block.qkv.weight, block.qkv.bias):
            if parameter.grad is not None:
                parameter.grad.unflatten(0, (3, -1))[:, model.config.attention_size // 2:].zero_()
