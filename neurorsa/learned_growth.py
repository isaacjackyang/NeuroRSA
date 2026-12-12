import math

import torch
from torch import nn

from .model_growth import ResearchModel, ffn_layers


class WidthMap(nn.Module):
    """A fixed repeat/split map with a learned low-rank correction."""

    def __init__(self, source: int, target: int, rank: int, *, split: bool = False):
        super().__init__()
        if target % source:
            raise ValueError("factorized learned growth needs whole copies along each expanded axis")
        self.register_buffer("indices", torch.arange(target) % source, persistent=False)
        self.factor = source / target if split else 1.0
        self.left = nn.Parameter(torch.zeros(target, rank))
        self.right = nn.Parameter(torch.randn(rank, source) / math.sqrt(source))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value.index_select(0, self.indices) * self.factor + self.left @ (self.right @ value)


class FactorizedGrowth(nn.Module):
    """Apply per-axis linear width maps followed by learned mixing across source blocks."""

    def __init__(self, parent: ResearchModel, child: ResearchModel, rank: int):
        super().__init__()
        source, target = parent.config, child.config
        if target.kind != source.kind or target.kind == "mlp" or target.experts != source.experts:
            raise ValueError("factorized growth requires the same Transformer kind and expert count")
        self.source = source
        self.target = target
        # Keep source tensors outside the optimizer and the operator state dict.
        self.weights = {name: value.detach() for name, value in parent.named_parameters()}
        self.maps = nn.ModuleDict()
        for name, before, after in (("residual", source.hidden, target.hidden),
                                    ("attention", source.attention_size, target.attention_size),
                                    ("ffn", source.intermediate_size, target.intermediate_size)):
            self.maps[f"{name}_in"] = WidthMap(before, after, rank, split=True)
            self.maps[f"{name}_out"] = WidthMap(before, after, rank)
        rows = torch.arange(target.blocks)
        identity = torch.zeros(target.blocks, source.blocks)
        identity[rows, rows.clamp_max(source.blocks - 1)] = 1
        self.depth = nn.Parameter(identity)
        residual_depth = identity.clone()
        residual_depth[source.blocks:] = 0
        self.residual_depth = nn.Parameter(residual_depth)
        modules = {module: name for name, module in parent.blocks[0].named_modules()}
        self.layer_axes = {"qkv": ("residual", "attention"), "attention_out": ("attention", "residual")}
        self.residual_layers = {"attention_out"}
        for ffn_in, ffn_out in ffn_layers(parent.blocks[0]):
            self.layer_axes[modules[ffn_in]] = ("residual", "ffn")
            self.layer_axes[modules[ffn_out]] = ("ffn", "residual")
            self.residual_layers.add(modules[ffn_out])
        if source.experts > 1:
            self.layer_axes["sparse_ffn.router"] = ("residual", None)

    def along(self, name: str, axis: int, value: torch.Tensor) -> torch.Tensor:
        first = value.movedim(axis, 0)
        enlarged = self.maps[name](first.reshape(first.size(0), -1))
        return enlarged.reshape(-1, *first.shape[1:]).movedim(0, axis)

    def width(self, field: str, value: torch.Tensor, layers: dict[str, tuple]) -> torch.Tensor:
        module_name, variable = field.rsplit(".", 1)
        input_axis, output_axis = layers.get(module_name, (None, "residual"))
        if variable == "weight" and input_axis:
            value = self.along(f"{input_axis}_in", 1, value)
        if output_axis:
            if module_name == "qkv":
                groups = value.unflatten(0, (3, self.source.attention_size))
                value = self.along("attention_out", 1, groups).flatten(0, 1)
            else:
                value = self.along(f"{output_axis}_out", 0, value)
        return value

    def forward(self) -> dict[str, torch.Tensor]:
        weights = {}
        outer = {"classifier": ("residual", None), "bit_head": ("residual", None),
                 "reinject": ("residual", "residual")}
        for name, value in self.weights.items():
            if name.startswith("blocks."):
                _, index, field = name.split(".", 2)
                if index != "0":
                    continue
                expanded = torch.stack([self.width(field, self.weights[f"blocks.{layer}.{field}"], self.layer_axes)
                                        for layer in range(self.source.blocks)])
                module_name = field.rsplit(".", 1)[0]
                mixing = self.residual_depth if module_name in self.residual_layers else self.depth
                mapped = (mixing @ expanded.flatten(1)).reshape(-1, *expanded.shape[1:])
                weights.update({f"blocks.{layer}.{field}": tensor for layer, tensor in enumerate(mapped)})
            elif name.startswith("extra_loops."):
                weights[name] = value
            elif name in {"tokens.weight", "positions.weight", "fields.weight", "widths.weight"}:
                weights[name] = self.along("residual_out", 1, value)
            elif name == "embedding_gain":
                weights[name] = self.along("residual_out", 0, value)
            else:
                weights[name] = self.width(name, value, outer)
        return weights
