from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn.functional import gelu, scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint

from .domain import MODEL_MODULUS_PROFILES
from .encoding import CLS, PAD, token_metadata
from .quantization import QUANTIZED_LAYERS, QuantizedEmbedding, QuantizedLinear

ARCHITECTURES = {"looped": "bidirectional_looped_transformer",
                 "standard": "bidirectional_transformer", "mlp": "mlp_mixer"}
ROUTER_BALANCE_WEIGHT = 0.01
_router_losses: ContextVar[list[Tensor] | None] = ContextVar("router_losses", default=None)


@contextmanager
def collect_router_losses():
    """Collect differentiable routing costs from one training forward pass."""
    values = []
    token = _router_losses.set(values)
    try:
        yield values
    finally:
        _router_losses.reset(token)


def routing_loss(costs: list[Tensor], device: torch.device) -> Tensor:
    return torch.stack([cost.to(device) for cost in costs]).mean()


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 48
    heads: int = 4
    blocks: int = 2
    loops: int = 2
    kind: str = "looped"
    h0_alpha: float | None = None
    modulus_bits: int = 16
    ffn_hidden: int | None = None
    attention_hidden: int | None = None
    experts: int = 1
    embedding_gain: bool = False
    loop_gate_indices: tuple[int, ...] = ()
    state_slots: int = 0

    def __post_init__(self) -> None:
        for name, value, maximum in zip(
            ("hidden", "heads", "blocks", "loops"),
            (self.hidden, self.heads, self.blocks, self.loops),
            (8192, 128, 8192, 16),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if self.ffn_hidden is not None and (type(self.ffn_hidden) is not int or not 1 <= self.ffn_hidden <= 32768):
            raise ValueError("ffn_hidden must be an integer in [1, 32768]")
        if self.kind not in ARCHITECTURES or (self.kind != "looped" and self.loops != 1):
            raise ValueError("standard and MLP models require one loop")
        if self.attention_hidden is not None and (type(self.attention_hidden) is not int
                                                  or not 1 <= self.attention_hidden <= 8192 or self.kind == "mlp"):
            raise ValueError("attention_hidden must be an integer in [1, 8192] and requires a Transformer")
        if self.attention_size % self.heads:
            raise ValueError("attention dimension must be divisible by attention heads")
        if type(self.experts) is not int or not 1 <= self.experts <= 16:
            raise ValueError("experts must be an integer in [1, 16]")
        if self.experts > 1 and self.kind == "mlp":
            raise ValueError("sparse experts require a Transformer")
        if type(self.embedding_gain) is not bool:
            raise ValueError("embedding_gain must be boolean")
        if not isinstance(self.loop_gate_indices, (list, tuple)):
            raise ValueError("loop_gate_indices must be a sequence of loop indices")
        gates = tuple(self.loop_gate_indices)
        if gates and (self.kind != "looped" or any(type(index) is not int or not 1 <= index < self.loops for index in gates)
                      or gates != tuple(sorted(set(gates)))):
            raise ValueError("loop_gate_indices must be distinct increasing indices of added loops")
        object.__setattr__(self, "loop_gate_indices", gates)
        if self.h0_alpha is not None and (self.kind != "looped" or not math.isfinite(self.h0_alpha)):
            raise ValueError("H0 alpha must be finite and can only be used with the looped model")
        if type(self.state_slots) is not int or not 0 <= self.state_slots <= 64:
            raise ValueError("state_slots must be an integer in [0, 64]")
        if self.state_slots and self.kind != "looped":
            raise ValueError("state_slots requires the looped model")
        if type(self.modulus_bits) is not int or self.modulus_bits not in MODEL_MODULUS_PROFILES:
            raise ValueError(f"modulus_bits must be one of {MODEL_MODULUS_PROFILES}")
        if self.modulus_bits != 16 and self.kind == "mlp":
            raise ValueError("profiles above 16 bits require a Transformer architecture")

    @property
    def widths(self) -> tuple[int, int, int]:
        return self.modulus_bits // 2, self.modulus_bits // 2, self.modulus_bits

    @property
    def intermediate_size(self) -> int:
        return self.ffn_hidden if self.ffn_hidden is not None else 4 * self.hidden

    @property
    def attention_size(self) -> int:
        return self.attention_hidden if self.attention_hidden is not None else self.hidden

    def as_dict(self) -> dict:
        values = asdict(self)
        for name in ("ffn_hidden", "attention_hidden"):
            if values[name] is None:
                del values[name]
        if self.experts == 1:
            del values["experts"]
        if not self.embedding_gain:
            del values["embedding_gain"]
        if self.loop_gate_indices:
            values["loop_gate_indices"] = list(self.loop_gate_indices)
        else:
            del values["loop_gate_indices"]
        if not self.state_slots:
            del values["state_slots"]
        return values

    def forward_macs(self) -> int:
        """Forward multiply-accumulates at maximum context, including one expert per token."""
        length = sum(self.widths) + 1 + self.state_slots
        hidden = self.hidden
        ffn = 2 * length * hidden * self.intermediate_size
        if self.kind == "mlp":
            block = ffn + 2 * hidden * length ** 2
        else:
            block = ffn + 4 * length * hidden * self.attention_size + 2 * length ** 2 * self.attention_size
        if self.experts > 1:
            block += length * hidden * self.experts
        reinject = length * hidden ** 2 if self.kind == "looped" and self.h0_alpha is None else 0
        state_head = self.state_slots * hidden ** 2 * self.loops if self.state_slots else 0
        return self.blocks * self.loops * block + reinject + state_head + 2 * hidden * (length + 1)


class SparseFFN(nn.Module):
    """Route each token to one expert without dropping tokens or computing inactive experts."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.router = QuantizedLinear(config.hidden, config.experts)
        self.experts = nn.ModuleList(
            nn.Sequential(QuantizedLinear(config.hidden, config.intermediate_size), nn.GELU(),
                          QuantizedLinear(config.intermediate_size, config.hidden))
            for _ in range(config.experts)
        )

    def forward(self, inputs: Tensor, keep: Tensor | None = None) -> Tensor:
        flat = inputs.flatten(0, 1)
        scores = self.router(flat).float()
        choice = scores.argmax(dim=-1)
        if self.training and torch.is_grad_enabled():
            probability = scores.softmax(dim=-1)
            selected = probability.gather(1, choice[:, None])
            # Hard routing has unit gain. The selected probability supplies a straight-through gradient.
            gain = (1 + (selected - selected.detach())).to(flat.dtype)
            costs = _router_losses.get()
            if costs is not None:
                mask = keep.reshape(-1).float() if keep is not None else torch.ones_like(choice, dtype=torch.float32)
                count = mask.sum().clamp_min(1)
                load = torch.zeros_like(scores[0]).scatter_add_(0, choice, mask) / count
                mean_probability = (probability * mask[:, None]).sum(dim=0) / count
                costs.append(len(self.experts) * (load * mean_probability).sum())
        else:
            gain = None
        output = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            rows = torch.where(choice == index)[0]
            if rows.numel():
                values = expert(flat.index_select(0, rows)).to(output.dtype)
                if gain is not None:
                    values = values * gain.index_select(0, rows)
                output.index_copy_(0, rows, values)
        return output.reshape_as(inputs)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = config.hidden
        self.heads = config.heads
        self.attention_size = config.attention_size
        self.attention_norm = nn.RMSNorm(hidden)
        self.qkv = QuantizedLinear(hidden, 3 * self.attention_size)
        self.attention_out = QuantizedLinear(self.attention_size, hidden)
        self.ffn_norm = nn.RMSNorm(hidden)
        if config.experts > 1:
            self.sparse_ffn = SparseFFN(config)
        else:
            self.ffn_in = QuantizedLinear(hidden, config.intermediate_size)
            self.ffn_out = QuantizedLinear(config.intermediate_size, hidden)

    def forward(self, state: Tensor, keep: Tensor | None = None) -> Tensor:
        batch, length, _ = state.shape
        projections = self.qkv(self.attention_norm(state))
        q, k, v = projections.reshape(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        mask = None if keep is None else keep[:, None, None, :]
        if length > 1025 and q.is_cuda and (q.dtype == torch.float32 or q.size(-1) % 8):
            # Keep the CUDA math fallback bounded without changing which tokens attend to each other.
            def attend(queries, keys, values):
                return scaled_dot_product_attention(queries, keys, values, attn_mask=mask)

            if torch.is_grad_enabled():
                attention = torch.cat([checkpoint(attend, chunk, k, v, use_reentrant=False)
                                       for chunk in q.split(256, dim=-2)], dim=-2)
            else:
                attention = torch.cat([attend(chunk, k, v) for chunk in q.split(256, dim=-2)], dim=-2)
        else:
            attention = scaled_dot_product_attention(q, k, v, attn_mask=mask)
        state = state + self.attention_out(attention.transpose(1, 2).reshape(batch, length, self.attention_size))
        inputs = self.ffn_norm(state)
        update = (self.sparse_ffn(inputs, keep) if hasattr(self, "sparse_ffn")
                  else self.ffn_out(gelu(self.ffn_in(inputs))))
        return state + update


class MLPBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm = nn.RMSNorm(config.hidden)
        length = sum(config.widths) + 1
        self.mix = nn.Sequential(QuantizedLinear(length, length), nn.GELU(), QuantizedLinear(length, length))
        self.channels = nn.Sequential(nn.RMSNorm(config.hidden), QuantizedLinear(config.hidden, config.intermediate_size),
                                      nn.GELU(), QuantizedLinear(config.intermediate_size, config.hidden))

    def forward(self, state: Tensor, keep: Tensor | None = None) -> Tensor:
        inputs = self.norm(state)
        if keep is not None:
            inputs = inputs * keep.unsqueeze(-1)
        state = state + self.mix(inputs.transpose(1, 2)).transpose(1, 2)
        return state + self.channels(state)


class NeuroRSA(nn.Module):
    def __init__(self, config: ModelConfig, *, weight_bits: int | None = None):
        super().__init__()
        self.config = config
        self.weight_bits = weight_bits
        self._block_stages: tuple[tuple[torch.device, range], ...] = ()
        hidden = config.hidden
        self.tokens = QuantizedEmbedding(CLS + 1, hidden)
        self.positions = QuantizedEmbedding(config.modulus_bits, hidden)
        self.fields = QuantizedEmbedding(4, hidden)
        self.widths = QuantizedEmbedding(config.modulus_bits + 1, hidden)
        if config.embedding_gain:
            self.embedding_gain = nn.Parameter(torch.ones(hidden))
        for name, values in self.input_metadata().items():
            self.register_buffer(name, torch.tensor(values), persistent=False)
        self.initial_norm = nn.RMSNorm(hidden)
        if config.kind == "looped" and config.h0_alpha is None:
            self.reinject = QuantizedLinear(hidden, hidden, bias=False)
        block = MLPBlock if config.kind == "mlp" else TransformerBlock
        self.blocks = nn.ModuleList(block(config) for _ in range(config.blocks))
        self.final_norm = nn.RMSNorm(hidden)
        self.classifier = QuantizedLinear(hidden, 2)
        self.bit_head = QuantizedLinear(hidden, 2)
        self.extra_loops = nn.ParameterDict({str(index): nn.Parameter(torch.zeros(()))
                                            for index in config.loop_gate_indices})
        # 狀態槽最後建立：同種子下基礎權重的 RNG 消耗與 state_slots=0 完全一致，
        # A/B 對比因此受控；slots=0 不領取任何隨機數，行為與舊版逐位元相同。
        if config.state_slots:
            self.state_embedding = nn.Parameter(torch.randn(config.state_slots, hidden) * hidden ** -0.5)
            self.state_head = QuantizedLinear(hidden, hidden, bias=False)
            # gate 初始 +2（sigmoid≈0.88）讓回授結構性作用：實測 3000 步 A/B 中
            # gate 梯度方向一致性僅 0.113（純雜訊、無方向壓力），初始 0.5 會使
            # 狀態路徑全程半休眠、head/embedding 學不到使用方式（2026-12-12 探針）。
            self.state_gate = nn.Parameter(torch.full((), 2.0))
        if weight_bits is not None:
            self.set_weight_precision(weight_bits)

    def set_weight_precision(self, weight_bits: int | None) -> None:
        self.weight_bits = weight_bits
        for layer in self.modules():
            if isinstance(layer, QUANTIZED_LAYERS):
                layer.weight_bits = weight_bits

    def distribute_blocks(self, devices: tuple[torch.device, ...], block_counts: tuple[int, ...]) -> None:
        """Place contiguous block groups without changing parameter names or the saved architecture."""
        first = devices[0]
        self.extra_loops.to(first)
        if self.config.embedding_gain:
            self.embedding_gain.data = self.embedding_gain.data.to(first)
        if self.config.state_slots:
            self.state_embedding.data = self.state_embedding.data.to(first)
            self.state_gate.data = self.state_gate.data.to(first)
        for name in ("tokens", "positions", "fields", "widths", "initial_norm", "reinject", "state_head"):
            layer = getattr(self, name, None)
            if layer is not None:
                layer.to(first)
        for name, buffer in self.named_buffers(recurse=False):
            setattr(self, name, buffer.to(first))
        for layer in (self.final_norm, self.classifier, self.bit_head):
            layer.to(devices[-1])

        stages = []
        start = 0
        for device, count in zip(devices, block_counts, strict=True):
            indices = range(start, start + count)
            for index in indices:
                self.blocks[index].to(device)
            stages.append((device, indices))
            start += count
        self._block_stages = tuple(stages)

    def input_metadata(self) -> dict[str, list[int]]:
        return token_metadata(self.config.widths)

    def stage_metadata(self, widths: tuple[int, int, int], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        """Position, field and width ids for one capacity, cached per device.

        Digit positions keep the same meaning at every capacity: position 0 of a field is always
        its most significant bit, so a 128-bit row reuses embedding rows that a 4096-bit row also
        uses. PAD is never part of a stage batch; it only aligns mixed-shape batches and masks.
        """
        cache = self.__dict__.setdefault("_stage_metadata", {})
        key = (tuple(widths), str(device))
        if key not in cache:
            if any(width < 1 for width in widths) or max(widths) > self.config.modulus_bits:
                raise ValueError(f"{widths} does not fit the model capacity of {self.config.modulus_bits} bits")
            cache[key] = tuple(torch.tensor(values, dtype=torch.long, device=device)
                               for values in token_metadata(widths).values())
        return cache[key]

    def readout(self, state: Tensor) -> tuple[Tensor, Tensor]:
        output_device = state.device
        if self._block_stages:
            state = state.to(self._block_stages[-1][0])
        normalized = self.final_norm(state)
        return self.classifier(normalized[:, 0]).to(output_device), self.bit_head(normalized).to(output_device)

    def loop_gates(self) -> dict[int, Tensor]:
        return {int(index): gate for index, gate in self.extra_loops.items()}

    def forward(self, tokens: Tensor, *, trace: list[Tensor] | None = None,
                resume_state: Tensor | None = None, start_loop: int = 0,
                widths: tuple[int, int, int] | None = None) -> tuple[Tensor, Tensor]:
        if widths is None:
            position_ids, field_ids, width_ids = self.position_ids, self.field_ids, self.width_ids
        else:
            position_ids, field_ids, width_ids = self.stage_metadata(tuple(widths), tokens.device)
        embedding = self.tokens(tokens) + self.positions(position_ids) + self.fields(field_ids) + self.widths(width_ids)
        if self.config.embedding_gain:
            embedding = embedding * self.embedding_gain
        initial = self.initial_norm(embedding)
        if self.config.kind == "looped" and self.config.h0_alpha is None:
            injected = self.reinject(initial)
        else:
            injected = self.config.h0_alpha * initial if self.config.h0_alpha is not None else None
        keep = tokens.ne(PAD)
        keep = None if keep.all() else keep
        state = initial if resume_state is None else resume_state
        data_length = tokens.shape[1]
        slots = self.config.state_slots
        if slots:
            batch, hidden = state.shape[0], state.shape[2]
            if state.shape[1] < data_length + slots:
                # Data-only state (fresh run, or a resume that predates the slots):
                # append working-memory slots. A trace-resumed state already carries
                # them, so we skip appending to avoid doubling the slot block.
                slot_embeddings = self.state_embedding.unsqueeze(0).expand(batch, -1, -1)
                state = torch.cat([state, slot_embeddings], dim=1)
            if injected is not None and injected.shape[1] < state.shape[1]:
                pad = state.shape[1] - injected.shape[1]
                injected = torch.cat([injected, torch.zeros(batch, pad, hidden,
                                   dtype=injected.dtype, device=injected.device)], dim=1)
            if keep is not None and keep.shape[1] < state.shape[1]:
                pad = state.shape[1] - keep.shape[1]
                keep = torch.cat([keep, torch.ones(batch, pad,
                                   dtype=keep.dtype, device=keep.device)], dim=1)
        stage_masks = tuple(None if keep is None else keep.to(device) for device, _ in self._block_stages)
        recompute = self.training and torch.is_grad_enabled()
        if trace is not None:
            trace.append(state.detach())
        gates = self.loop_gates()
        for loop in range(start_loop, self.config.loops):
            gate = gates.get(loop)
            previous = state if gate is not None else None
            if injected is not None and (loop != 0 or self.config.h0_alpha is None):
                state = state.to(injected.device) + injected
            if self._block_stages:
                for (device, indices), mask in zip(self._block_stages, stage_masks):
                    state = state.to(device, dtype=self.initial_norm.weight.dtype if device.type == "cpu" else state.dtype)
                    for index in indices:
                        block = self.blocks[index]
                        # Recompute on the owning device and retain only the block input for backward.
                        if recompute:
                            # Reproduce the routing-loss operations without appending a second loss.
                            contexts = (lambda: (nullcontext(), collect_router_losses())
                                        if _router_losses.get() is not None else (nullcontext(), nullcontext()))
                            state = checkpoint(block, state, mask, use_reentrant=False, context_fn=contexts)
                        else:
                            state = block(state, mask)
            else:
                for block in self.blocks:
                    state = block(state, keep)
            if previous is not None:
                previous = previous.to(state.device)
                state = previous + gate.to(state.device) * (state - previous)
            if slots:
                # Residual state feedback: read the working-memory slots, predict a
                # residual with state_head, and write it back through a learnable
                # scalar sigmoid gate (slots <- slots + g * pred).
                slot_states = state[:, -slots:]
                head_device = self.state_head.weight.device
                predicted = self.state_head(slot_states.to(head_device)).to(slot_states.device)
                gate_scalar = torch.sigmoid(self.state_gate).to(slot_states.device)
                state = torch.cat([state[:, :data_length], slot_states + gate_scalar * predicted], dim=1)
            if trace is not None:
                trace.append(state.detach().to(tokens.device))
        classes, bits = self.readout(state[:, :data_length] if slots else state)
        return classes.to(tokens.device), bits.to(tokens.device)
