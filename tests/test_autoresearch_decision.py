"""批次 2 測試：decision 純函數留丟邊界（純 CPU）。

對應架構書 §8.4 tests/test_autoresearch_decision.py 函數清單。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_core import decision  # noqa: E402

DATASET = "ab" * 32


def tm(
    seed: int = 42,
    primary: float = 0.15,
    gate: float = 0.0,
    sps: float = 100.0,
    updates: int = 1000,
    mem: float = 512.0,
    block: str = "A",
    dataset: str = DATASET,
    budget: int = 600,
) -> decision.TrialMetrics:
    return decision.TrialMetrics(
        seed=seed, gate_block=block, dataset_sha256=dataset, budget_seconds=budget,
        primary_score=primary, gate_correct_rate=gate, samples_per_second=sps,
        optimizer_updates=updates, memory_peak_mib=mem,
        numeric_loss=0.01, classification_loss=0.02,
    )


def decide(cands, base, *, role="candidate", eps=0.01, eps_gate=0.05):
    return decision._improvement_decision(
        cands, base, epsilon_primary=eps, epsilon_gate=eps_gate, role=role
    )


def test_gate_regression_blocks_improvement() -> None:
    cands = [tm(42, 0.19, gate=0.0), tm(43, 0.18, gate=0.0)]
    base = {42: tm(42, 0.15, gate=0.07), 43: tm(43, 0.15, gate=0.07)}
    result = decide(cands, base)
    assert not result.improved
    assert result.reasons[0].startswith("gate_regression")
    assert result.paired_deltas  # regression 先擋，但 deltas 仍計算留檔


def test_two_seed_positive_above_epsilon_improved() -> None:
    cands = [tm(42, 0.1812), tm(43, 0.1701)]
    base = {42: tm(42, 0.15), 43: tm(43, 0.15)}
    result = decide(cands, base)
    assert result.improved
    assert "all_seeds_above_epsilon" in result.reasons
    assert "awaiting_block_B_confirmation" in result.reasons
    assert abs(result.paired_deltas[42] - 0.0312) < 1e-9


def test_one_seed_negative_rejected() -> None:
    cands = [tm(42, 0.18), tm(43, 0.14)]
    base = {42: tm(42, 0.15), 43: tm(43, 0.15)}
    result = decide(cands, base)
    assert not result.improved
    assert any(r.startswith("seed_negative_delta") for r in result.reasons)


def test_delta_below_epsilon_not_improved() -> None:
    cands = [tm(42, 0.158), tm(43, 0.1542)]
    base = {42: tm(42, 0.15), 43: tm(43, 0.15)}
    result = decide(cands, base)
    assert not result.improved
    assert any(r.startswith("primary_delta_below_epsilon") for r in result.reasons)


def test_delta_equal_epsilon_improved() -> None:
    # delta 恰好等於 epsilon_primary 視為 improved（>= 門檻）
    cands = [tm(42, 0.11), tm(43, 0.11)]
    base = {42: tm(42, 0.10), 43: tm(43, 0.10)}
    result = decide(cands, base)
    assert result.improved


def test_tie_break_samples_per_second() -> None:
    cands = [tm(42, 0.15, sps=200.0), tm(43, 0.15, sps=200.0)]
    base = {42: tm(42, 0.15, sps=100.0), 43: tm(43, 0.15, sps=100.0)}
    result = decide(cands, base)
    assert not result.improved
    assert result.tie_break == "samples_per_second"


def test_tie_break_memory_lower() -> None:
    cands = [tm(42, 0.15, sps=100.0, mem=256.0), tm(43, 0.15, sps=100.0, mem=256.0)]
    base = {42: tm(42, 0.15, sps=100.0, mem=512.0), 43: tm(43, 0.15, sps=100.0, mem=512.0)}
    result = decide(cands, base)
    assert not result.improved
    assert result.tie_break == "memory_peak_mib"


def test_confirmation_non_negative_passes() -> None:
    cands = [tm(42, 0.15, block="B"), tm(43, 0.155, block="B")]
    base = {42: tm(42, 0.15, block="B"), 43: tm(43, 0.15, block="B")}
    result = decide(cands, base, role="confirmation")
    assert result.improved
    assert "block_B_paired_delta_non_negative" in result.reasons


def test_confirmation_negative_fails() -> None:
    cands = [tm(42, 0.149, block="B"), tm(43, 0.155, block="B")]
    base = {42: tm(42, 0.15, block="B"), 43: tm(43, 0.15, block="B")}
    result = decide(cands, base, role="confirmation")
    assert not result.improved
    assert any(r.startswith("block_B_seed_negative_delta") for r in result.reasons)


def test_dataset_mismatch_rejected() -> None:
    cands = [tm(42, 0.19, dataset="cd" * 32), tm(43, 0.18, dataset="cd" * 32)]
    base = {42: tm(42, 0.15), 43: tm(43, 0.15)}
    result = decide(cands, base)
    assert not result.improved
    assert result.reasons == ["dataset_sha256_mismatch"]


def test_single_seed_insufficient() -> None:
    # program.md §6：單 seed 的進步只能列為待驗證
    result = decide([tm(42, 0.20)], {42: tm(42, 0.15)})
    assert not result.improved
    assert result.reasons == ["insufficient_seeds"]
