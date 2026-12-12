import torch
from torch import Tensor, nn
from torch.nn.functional import embedding, linear


QUANTIZED_PRECISIONS = {f"q{bits}": bits for bits in (1, 2, 3, 4, 5, 6, 8)}
PRECISIONS = ("fp32", "bf16", *QUANTIZED_PRECISIONS)
WEIGHT_QUANTIZATION = "per_row_v1"


def per_row_codes(weight: Tensor, bits: int) -> tuple[Tensor, Tensor, Tensor]:
    levels = (1 << bits) - 1
    lower = weight.amin(dim=-1, keepdim=True).clamp_max(0)
    upper = weight.amax(dim=-1, keepdim=True).clamp_min(0)
    scale = (upper - lower) / levels
    scale = torch.where(scale > 0, scale, 1)
    codes = ((weight - lower) / scale).round().clamp(0, levels)
    return codes, lower, scale


@torch.no_grad()
def project_weight(weight: Tensor, bits: int) -> Tensor:
    if bits == 1:
        magnitude = weight.abs().mean(dim=-1, keepdim=True)
        return torch.where(weight < 0, -magnitude, magnitude)

    codes, lower, scale = per_row_codes(weight, bits)
    return lower + codes * scale


def fake_quantize(weight: Tensor, bits: int) -> Tensor:
    projected = project_weight(weight, bits)
    # The forward pass uses the projected weights and the optimizer updates the FP32 weights.
    return projected + (weight - weight.detach()) if torch.is_grad_enabled() else projected


class QuantizedLinear(nn.Linear):
    weight_bits: int | None = None

    def forward(self, inputs: Tensor) -> Tensor:
        if self.weight_bits is None:
            return super().forward(inputs)
        return linear(inputs, fake_quantize(self.weight, self.weight_bits), self.bias)


class QuantizedEmbedding(nn.Embedding):
    weight_bits: int | None = None

    def forward(self, inputs: Tensor) -> Tensor:
        if self.weight_bits is None:
            return super().forward(inputs)
        return embedding(inputs, fake_quantize(self.weight, self.weight_bits))


QUANTIZED_LAYERS = (QuantizedLinear, QuantizedEmbedding)
