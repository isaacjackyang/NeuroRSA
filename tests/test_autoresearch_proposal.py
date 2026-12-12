"""批次 2 測試：v1 grid proposer 值域與單鍵改變（純 CPU）。

對應架構書 §8.4 tests/test_autoresearch_proposal.py 函數清單。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_core import proposal  # noqa: E402


def base_config(**overrides: object) -> dict:
    config = {
        "kind": "standard", "hidden": 128, "heads": 4, "blocks": 2, "loops": 1,
        "learning-rate": 0.0003, "batch-size": 32, "accumulation-steps": 1,
        "precision": "fp32", "seed": 42, "stages": ["128", "512"],
        "gate-every": 200, "validation-every": 100, "eval-relations": 16,
        "gpu-data-cache": False, "cache-workers": 0,
    }
    config.update(overrides)
    return config


def make_ctx(**overrides: object) -> proposal.ProposalContext:
    kwargs = dict(
        baseline_id="baseline-1a2b3c4d5e6f",
        baseline_config=base_config(),
        baseline_seeds=[42, 43],
        proposal_seed=0,
        gate_block="A",
        budget_seconds=600,
        dataset_sha256="ab" * 32,
        gate_pool="evaluation/gate_pool_v1",
        device="cuda:0",
        python_executable=".venv-cuda/Scripts/python.exe",
        used_proposal_ids=set(),
    )
    kwargs.update(overrides)
    return proposal.ProposalContext(**kwargs)


def test_domain_values_allowed() -> None:
    config = base_config()
    for key in proposal.KEY_ORDER:
        if key == "stages":
            continue
        for value in proposal.neighbor_values(key, config.get(key)):
            assert value in proposal.DOMAINS[key]


def test_hidden_heads_divisible() -> None:
    ctx = make_ctx(baseline_config=base_config(hidden=64))
    assert proposal.constraint_ok("heads", 8, ctx) is True   # 64 % 8 == 0
    assert proposal.constraint_ok("heads", 3, ctx) is False  # 64 % 3 != 0
    # 提案結果須整除 hidden
    result = proposal.GridProposer().propose(make_ctx(baseline_config=base_config(hidden=64)))
    assert result is not None
    if result.changed_key == "heads":
        assert 64 % result.after_value == 0


def test_blocks_max_8() -> None:
    assert max(proposal.DOMAINS["blocks"]) <= 8
    for value in proposal.neighbor_values("blocks", 2):
        assert value <= 8


def test_stages_subset_capacity() -> None:
    """[128] 子集＝容量 128，ModelConfig 收不到 → 不得提案（真實地雷迴歸測試）。"""
    ctx = make_ctx()
    assert proposal.constraint_ok("stages", ["512"], ctx) is True
    assert proposal.constraint_ok("stages", ["128"], ctx) is False
    assert proposal.constraint_ok("stages", ["128", "512"], ctx) is True
    assert proposal.GridProposer()._build(ctx, "stages", ["128"]) is None


def test_single_key_change_only() -> None:
    proposer = proposal.GridProposer()
    ctx = make_ctx()
    checked = 0
    for key in proposal.KEY_ORDER:
        for after in proposer._candidates(key, ctx):
            built = proposer._build(ctx, key, after)
            if built is None:
                continue
            new_config = dict(ctx.baseline_config)
            new_config[key] = after
            diff = {k for k in ctx.baseline_config if ctx.baseline_config[k] != new_config[k]}
            assert diff == {key}, f"proposal changed more than one key: {diff}"
            checked += 1
    assert checked > 0


def test_deterministic_with_proposal_seed() -> None:
    first = proposal.GridProposer().propose(make_ctx(proposal_seed=7))
    second = proposal.GridProposer().propose(make_ctx(proposal_seed=7))
    assert first is not None and second is not None
    assert first.proposal_id == second.proposal_id
    assert first.changed_key == second.changed_key
    assert first.after_value == second.after_value


def test_skip_duplicate_proposal_id() -> None:
    first = proposal.GridProposer().propose(make_ctx())
    assert first is not None
    ctx2 = make_ctx(used_proposal_ids={first.proposal_id})
    second = proposal.GridProposer().propose(ctx2)
    assert second is not None
    assert second.proposal_id != first.proposal_id


def test_cpu_precision_constraint() -> None:
    cpu_ctx = make_ctx(device="cpu")
    cuda_ctx = make_ctx(device="cuda:0")
    assert proposal.constraint_ok("precision", "fp32", cpu_ctx) is True
    assert proposal.constraint_ok("precision", "fp16", cpu_ctx) is False
    assert proposal.constraint_ok("precision", "bf16", cpu_ctx) is False
    assert proposal.constraint_ok("precision", "fp16", cuda_ctx) is True


def test_effective_batch_limit() -> None:
    ctx = make_ctx(baseline_config=base_config(**{"batch-size": 256, "accumulation-steps": 16}))
    assert proposal.constraint_ok("batch-size", 128, ctx) is True   # 128*16=2048 <= 4096
    assert proposal.constraint_ok("batch-size", 512, ctx) is False  # 512*16=8192 > 4096
    assert proposal.constraint_ok("accumulation-steps", 32, ctx) is False  # 256*32 > 4096
