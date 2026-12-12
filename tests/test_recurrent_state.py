"""Recurrent working-memory state slots (Phase 1).

state_slots=0 must be byte-for-byte the old model; state_slots=K appends K
learned working-memory tokens to the recurrent sequence, lets the shared
Transformer blocks attend over them, and slices them back off before the
readout so the training loss contract (bits == data length) is unchanged.
"""
import pytest
import torch

from neurorsa.domain import WIDTHS
from neurorsa.encoding import encode
from neurorsa.model import ModelConfig, NeuroRSA


def _tokens():
    # encode((1, 2, 3), WIDTHS) -> [CLS] + 8 + 8 + 16 bits = 33 positions.
    return torch.tensor([encode((1, 2, 3), WIDTHS)])


def _config(**kw):
    kw.setdefault("hidden", 8)
    kw.setdefault("heads", 2)
    kw.setdefault("blocks", 1)
    kw.setdefault("loops", 2)
    return ModelConfig(**kw)


def test_state_slots_zero_is_default_and_has_no_embedding():
    config = _config()
    assert config.state_slots == 0
    model = NeuroRSA(config)
    assert not hasattr(model, "state_embedding")


def test_state_slots_zero_output_is_data_length():
    model = NeuroRSA(_config(state_slots=0))
    model.eval()
    tokens = _tokens()
    with torch.no_grad():
        classes, bits = model(tokens)
    assert classes.shape == (1, 2)
    assert bits.shape == (1, tokens.shape[1], 2)


def test_state_slots_extend_internally_but_slice_before_readout():
    model = NeuroRSA(_config(state_slots=4))
    model.eval()
    tokens = _tokens()
    with torch.no_grad():
        classes, bits = model(tokens)
    # readout must drop the K state slots so bits stays at data length
    assert classes.shape == (1, 2)
    assert bits.shape == (1, tokens.shape[1], 2)
    assert model.state_embedding.shape == (4, 8)


def test_state_slots_are_processed_not_inert():
    # Perturbing the state embedding must change the readout, proving the
    # slots flow through the shared blocks and influence the data tokens.
    torch.manual_seed(0)
    model = NeuroRSA(_config(state_slots=4))
    model.eval()
    tokens = _tokens()
    with torch.no_grad():
        _, base = model(tokens)
        model.state_embedding.data += 1.0
        _, perturbed = model(tokens)
    assert not torch.allclose(base, perturbed)


def test_state_slots_receive_finite_gradients():
    model = NeuroRSA(_config(state_slots=4))
    model.train()
    tokens = _tokens()
    classes, bits = model(tokens)
    (classes.sum() + bits.sum()).backward()
    grad = model.state_embedding.grad
    assert grad is not None
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("bad_slots", [-1, 65, 1.5, "4"])
def test_state_slots_range_validation(bad_slots):
    with pytest.raises(ValueError):
        _config(state_slots=bad_slots)


def test_state_slots_require_looped_model():
    # kind != looped forces loops == 1; with loops == 1 the state_slots
    # guard is what rejects a non-looped model.
    with pytest.raises(ValueError, match="state_slots requires the looped model"):
        _config(kind="standard", loops=1, state_slots=4)


def test_as_dict_omits_zero_state_slots():
    assert "state_slots" not in _config(state_slots=0).as_dict()
    assert _config(state_slots=4).as_dict()["state_slots"] == 4


def test_forward_macs_grows_with_state_slots():
    base = _config(state_slots=0).forward_macs()
    grown = _config(state_slots=4).forward_macs()
    assert grown > base

def test_state_head_and_gate_exist_only_with_slots():
    m4 = NeuroRSA(_config(state_slots=4))
    assert hasattr(m4, "state_head")
    assert hasattr(m4, "state_gate")
    assert m4.state_gate.shape == ()
    m0 = NeuroRSA(_config(state_slots=0))
    assert not hasattr(m0, "state_head")
    assert not hasattr(m0, "state_gate")


def test_state_head_is_quantized_linear():
    from neurorsa.quantization import QuantizedLinear
    model = NeuroRSA(_config(state_slots=4))
    assert isinstance(model.state_head, QuantizedLinear)


def test_writeback_parameters_receive_gradients():
    model = NeuroRSA(_config(state_slots=4))
    model.train()
    tokens = _tokens()
    classes, bits = model(tokens)
    (classes.sum() + bits.sum()).backward()
    assert model.state_head.weight.grad is not None
    assert torch.isfinite(model.state_head.weight.grad).all()
    assert model.state_gate.grad is not None
    assert torch.isfinite(model.state_gate.grad).all()


def test_gate_modulates_residual_writeback():
    # gate ~ 0 disables the residual writeback; gate ~ 1 applies it fully.
    # The two must produce different readouts, proving the feedback path is live.
    torch.manual_seed(0)
    model = NeuroRSA(_config(state_slots=4))
    model.eval()
    tokens = _tokens()
    with torch.no_grad():
        model.state_gate.data.fill_(-30.0)
        _, low = model(tokens)
        model.state_gate.data.fill_(30.0)
        _, high = model(tokens)
    assert not torch.allclose(low, high)


def test_writeback_keeps_readout_at_data_length():
    model = NeuroRSA(_config(state_slots=4, loops=3))
    model.eval()
    tokens = _tokens()
    with torch.no_grad():
        classes, bits = model(tokens)
    assert bits.shape == (1, tokens.shape[1], 2)


def test_resume_with_state_slots_matches_full_run():
    # A trace-resumed state already carries the working-memory slots, so a
    # mid-loop resume must reproduce the uninterrupted run (no double-append).
    torch.manual_seed(0)
    model = NeuroRSA(_config(state_slots=4, loops=4))
    model.eval()
    tokens = _tokens()
    with torch.no_grad():
        trace = []
        _, full = model(tokens, trace=trace)
        assert len(trace) == 5  # initial state + one entry per loop
        _, resumed = model(tokens, resume_state=trace[2], start_loop=2)
    assert torch.allclose(full, resumed, atol=1e-6)


def test_resume_state_slots_zero_backward_compatible():
    # resume machinery for state_slots=0 must be untouched by the slot logic.
    torch.manual_seed(0)
    model = NeuroRSA(_config(state_slots=0, loops=3))
    model.eval()
    tokens = _tokens()
    with torch.no_grad():
        trace = []
        _, full = model(tokens, trace=trace)
        _, resumed = model(tokens, resume_state=trace[1], start_loop=1)
    assert torch.allclose(full, resumed, atol=1e-6)

def test_state_slots_do_not_shift_base_initialization():
    # A/B 公平性：同種子下 state_slots=4 的基礎權重必須與 state_slots=0
    # 逐位元相同（狀態參數最後建立，RNG 消耗一致），對比 run 量到的才是
    # 機制差異而非初始化雜訊。
    torch.manual_seed(123)
    base = NeuroRSA(_config(state_slots=0))
    torch.manual_seed(123)
    slotful = NeuroRSA(_config(state_slots=4))
    slotful_params = dict(slotful.named_parameters())
    base_names = {name for name, _ in base.named_parameters()}
    for name, param in base.named_parameters():
        assert torch.equal(param, slotful_params[name]), f'base weight {name} shifted'
    extra = set(slotful_params) - base_names
    assert extra == {'state_embedding', 'state_head.weight', 'state_gate'}

def test_state_gate_opens_feedback_at_init():
    # gate 初始 +2（sigmoid≈0.88）：回授結構性作用。探針實測 gate 梯度為方向
    # 雜訊（coherence 0.113），若停在初始 0.5 狀態路徑會全程半休眠。
    model = NeuroRSA(_config(state_slots=4))
    assert model.state_gate.shape == ()
    assert torch.allclose(model.state_gate, torch.tensor(2.0))
    gate = torch.sigmoid(model.state_gate).item()
    assert 0.85 < gate < 0.92
