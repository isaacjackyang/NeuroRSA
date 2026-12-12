"""Studio 接線 for recurrent state slots (state_slots).

釘住 Phase 4b 的 Studio 暴露：shape_info 狀態槽段對賬、StudioTrainingRequest
驗證／邊界、training_cli_arguments 轉 --state-slots。純函數測試，不需起伺服器。
"""
import pytest

from neurorsa.studio import shape_info, StudioTrainingRequest, training_cli_arguments

_BASE = {"kind": "looped", "hidden": 8, "heads": 2, "blocks": 1, "loops": 2, "modulus_bits": 16}


def test_shape_info_state_segment_reconciles_total():
    info = shape_info({**_BASE, "state_slots": 4})
    total = info["total_params"]
    seg_sum = sum(s.get("params", 0) for s in info["segments"])
    assert total == seg_sum, "segments must reconcile with total_params"
    state = [s for s in info["segments"] if s["key"] == "state"]
    assert len(state) == 1
    assert state[0]["params"] == 97  # 32 embed (4×8) + 64 head (8×8) + 1 gate
    kids = dict(state[0]["children"])
    assert kids["狀態嵌入 K×w"] == 32
    assert kids["state_head h→h（無 bias）"] == 64
    assert kids["純量 gate"] == 1


def test_shape_info_state_disabled_adds_nothing():
    info0 = shape_info({**_BASE, "state_slots": 0})
    assert info0["total_params"] == sum(s.get("params", 0) for s in info0["segments"])
    assert not [s for s in info0["segments"] if s["key"] == "state"], "no state segment when disabled"
    info4 = shape_info({**_BASE, "state_slots": 4})
    assert info4["total_params"] - info0["total_params"] == 97


def test_studio_request_state_slots_validates():
    req = StudioTrainingRequest(kind="looped", loops=2, state_slots=4)
    assert req.state_slots == 4
    assert req.model_dump()["state_slots"] == 4
    with pytest.raises(Exception):
        StudioTrainingRequest(kind="standard", loops=1, state_slots=4)  # requires looped


def test_studio_request_state_slots_bounds():
    with pytest.raises(Exception):
        StudioTrainingRequest(kind="looped", loops=2, state_slots=-1)
    with pytest.raises(Exception):
        StudioTrainingRequest(kind="looped", loops=2, state_slots=65)


def test_studio_defaults_include_state_slots_zero():
    assert StudioTrainingRequest().model_dump()["state_slots"] == 0


def test_training_cli_arguments_emits_state_slots():
    args = training_cli_arguments({**_BASE, "state_slots": 4})
    assert "--state-slots" in args
    assert args[args.index("--state-slots") + 1] == "4"