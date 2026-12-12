"""純函數留／丟決策（架構書 §6.4–§6.11）。

函數簽章照 §6.9 決策函數契約；純函數：不讀檔、不 subprocess、不寫 JSON、
不依賴全域狀態、輸入相同輸出相同。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrialMetrics:
    """§6.9 契約。"""

    seed: int
    gate_block: str
    dataset_sha256: str
    budget_seconds: int
    primary_score: float
    gate_correct_rate: float
    samples_per_second: float
    optimizer_updates: int
    memory_peak_mib: float
    numeric_loss: float
    classification_loss: float


@dataclass(frozen=True)
class Decision:
    """§6.9 契約。"""

    improved: bool
    reasons: list[str]
    paired_deltas: dict[int, float]
    gate_delta: float | None
    tie_break: str | None


# §6.7 tie-break 順序：(指標, 越高越好)
_TIE_BREAK_ORDER: tuple[tuple[str, bool], ...] = (
    ("samples_per_second", True),
    ("optimizer_updates", True),
    ("memory_peak_mib", False),
    ("numeric_loss", False),
    ("classification_loss", False),
    ("gate_correct_rate", True),
)


def _tie_break(
    candidates: list[TrialMetrics],
    baselines: dict[int, TrialMetrics],
    deltas: dict[int, float],
    epsilon_primary: float,
) -> str | None:
    """§6.7：只用於排序，不用於 promote。

    ARCH DECISION: §6.7 寫「abs(delta_primary) < epsilon_primary」但未指明哪個 seed；
    以平均 |delta| 作為代表值觸發。比較時對各 seed 取平均後依序比較，
    第一個不同的指標即為 tie-break 結果；全部相同回傳 "tie"。
    """
    mean_abs = sum(abs(d) for d in deltas.values()) / len(deltas)
    if mean_abs >= epsilon_primary:
        return None
    for metric, _higher_better in _TIE_BREAK_ORDER:
        cand_mean = sum(getattr(c, metric) for c in candidates) / len(candidates)
        base_mean = sum(getattr(baselines[c.seed], metric) for c in candidates) / len(candidates)
        if cand_mean != base_mean:
            return metric
    return "tie"


def _improvement_decision(
    candidates: list[TrialMetrics],
    baselines: dict[int, TrialMetrics],
    *,
    epsilon_primary: float,
    epsilon_gate: float,
    role: str = "candidate",
) -> Decision:
    """留／丟決策（§6.10 流程）。

    role="candidate"：block A dev 面，需 2 seeds 同向且全部 >= epsilon_primary。
    role="confirmation"：block B/C 確認輪，只需每個 seed delta >= 0 且 gate 不劣化（§6.8）。
    """
    if not candidates:
        return Decision(False, ["no_candidate_metrics"], {}, None, None)

    # --- 1. 基本一致性檢查（§6.10 step 1） ---
    for cand in candidates:
        base = baselines.get(cand.seed)
        if base is None:
            # §6.4：缺 baseline seed 應先補跑；決策函數本身只回報缺漏。
            return Decision(False, [f"baseline_seed_metrics_missing:{cand.seed}"], {}, None, None)
        if cand.dataset_sha256 != base.dataset_sha256:
            return Decision(False, ["dataset_sha256_mismatch"], {}, None, None)
        if cand.gate_block != base.gate_block:
            return Decision(False, ["gate_block_mismatch"], {}, None, None)
        if cand.budget_seconds != base.budget_seconds:
            return Decision(False, ["budget_mismatch"], {}, None, None)
        if not (math.isfinite(cand.primary_score) and math.isfinite(base.primary_score)):
            return Decision(False, ["primary_score_unavailable"], {}, None, None)

    # --- 3. paired deltas（§6.4） ---
    deltas = {c.seed: c.primary_score - baselines[c.seed].primary_score for c in candidates}

    # ARCH DECISION: 多 seed 時 gate_delta 取各 seed 的最小值（保守：regression gate
    # 用最差 seed，避免單一 seed 掩護其他 seed 的劣化）。
    gate_delta = min(
        c.gate_correct_rate - baselines[c.seed].gate_correct_rate for c in candidates
    )

    # --- 2. regression gate 先擋（§6.10 step 2） ---
    if gate_delta < -epsilon_gate:
        return Decision(
            False,
            [f"gate_regression:{gate_delta:.4f}<-{epsilon_gate:.4f}"],
            deltas,
            gate_delta,
            None,
        )

    if role == "confirmation":
        # --- §6.8 block B 通過條件：每個 seed delta >= 0、gate 不劣化 ---
        negative = [s for s, d in deltas.items() if d < 0]
        if negative:
            reasons = [f"block_B_seed_negative_delta:{s}:{deltas[s]:.4f}<0" for s in negative]
            return Decision(False, reasons, deltas, gate_delta, None)
        return Decision(
            True,
            ["block_B_gate_no_regression", "block_B_paired_delta_non_negative"],
            deltas,
            gate_delta,
            None,
        )

    # --- candidate（block A）：§6.6 2-seed 同向規則 ---
    if len(candidates) < 2:
        # program.md §6：單 seed 的進步只能列為待驗證。
        return Decision(False, ["insufficient_seeds"], deltas, gate_delta, None)

    negative = [s for s, d in deltas.items() if d < 0]
    if negative:
        reasons = [f"seed_negative_delta:{s}:{deltas[s]:.4f}<0" for s in negative]
        return Decision(False, reasons, deltas, gate_delta, None)

    reasons = ["gate_no_regression", "all_seeds_positive"]
    min_delta = min(deltas.values())

    # --- 5. epsilon 檢查（§6.10 step 5） ---
    # 浮點容差：例如 0.11-0.10=0.009999... 應視為 >= 0.01（delta==epsilon 算 improved）
    if min_delta >= epsilon_primary - 1e-9:
        reasons.append("all_seeds_above_epsilon")
        reasons.append("awaiting_block_B_confirmation")
        return Decision(True, reasons, deltas, gate_delta, None)

    reasons.append(f"primary_delta_below_epsilon:{min_delta:.4f}<{epsilon_primary:.4f}")
    # --- 6. tie-break（§6.10 step 6） ---
    tie = _tie_break(candidates, baselines, deltas, epsilon_primary)
    return Decision(False, reasons, deltas, gate_delta, tie)
