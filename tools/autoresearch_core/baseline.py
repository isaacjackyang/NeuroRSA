"""讀寫 best_trial.json、pending_promotions.json、baseline seed metrics。

架構書 §4.5–§4.6 與 §6.6／§6.8。所有寫入驗證 schema 後原子寫。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import schema
from .lock import utc_now_iso
from .report import write_json_atomic


# --- best_trial.json（§4.5） ---


def load_best_trial(path: Path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_best_trial(path: Path, best: dict[str, Any]) -> Path:
    errors = schema.validate_best_trial(best)
    if errors:
        raise schema.SchemaError("best_trial", errors)
    return write_json_atomic(path, best)


def get_seed_metric(best: dict[str, Any], seed: int) -> dict[str, Any] | None:
    """取某 seed 的 baseline metrics（§6.4 配對鍵之一）。"""
    return (best.get("seed_metrics") or {}).get(str(seed))


def make_seed_metric(
    primary_score: float,
    gate_correct_rate: float,
    gate_block: str,
    dataset_sha256: str,
    source_trial_id: str,
) -> dict[str, Any]:
    """§4.5 seed_metrics 欄位。"""
    return {
        "primary_score": primary_score,
        "gate_correct_rate": gate_correct_rate,
        "gate_block": gate_block,
        "dataset_sha256": dataset_sha256,
        "source_trial_id": source_trial_id,
    }


def set_seed_metric(best: dict[str, Any], seed: int, metric: dict[str, Any]) -> None:
    best.setdefault("seed_metrics", {})[str(seed)] = metric


def make_promotion_history_entry(
    trial_id: str,
    changed_key: str,
    after_value: Any,
    from_baseline_id: str,
    to_baseline_id: str,
    reasons: list[str],
) -> dict[str, Any]:
    """§4.5 promotion_history 欄位。"""
    return {
        "timestamp": utc_now_iso(),
        "trial_id": trial_id,
        "changed_key": changed_key,
        "after_value": after_value,
        "from_baseline_id": from_baseline_id,
        "to_baseline_id": to_baseline_id,
        "reasons": reasons,
    }


# --- pending_promotions.json（§4.6） ---


def empty_pending() -> dict[str, Any]:
    return {"schema_version": schema.SCHEMA_VERSION, "updated_at": utc_now_iso(), "items": []}


def load_pending(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return empty_pending()
    return json.loads(path.read_text(encoding="utf-8"))


def save_pending(path: Path, pending: dict[str, Any]) -> Path:
    pending["updated_at"] = utc_now_iso()
    errors = schema.validate_pending_promotions(pending)
    if errors:
        raise schema.SchemaError("pending_promotions", errors)
    return write_json_atomic(path, pending)


def make_pending_item(
    candidate_trial_id: str,
    proposal_id: str,
    changed_key: str,
    after_value: Any,
    seeds: list[int],
    dev_gate_block: str = "A",
    required_confirmation_blocks: tuple[str, ...] = ("B",),
    reasons: list[str] | None = None,
) -> dict[str, Any]:
    """§4.6 pending item；status 預設 pending（§6.8）。"""
    now = utc_now_iso()
    return {
        "candidate_trial_id": candidate_trial_id,
        "proposal_id": proposal_id,
        "changed_key": changed_key,
        "after_value": after_value,
        "seeds": list(seeds),
        "dev_gate_block": dev_gate_block,
        "required_confirmation_blocks": list(required_confirmation_blocks),
        "confirmation_trials": {},
        "status": "pending",
        "created_at": now,
        "updated_at": now,
        "reasons": list(reasons or []),
    }


def find_pending_item(pending: dict[str, Any], candidate_trial_id: str) -> dict[str, Any] | None:
    for item in pending.get("items", []):
        if item.get("candidate_trial_id") == candidate_trial_id:
            return item
    return None


def upsert_pending_item(pending: dict[str, Any], item: dict[str, Any]) -> None:
    """依 candidate_trial_id 取代或新增。"""
    items = pending.setdefault("items", [])
    for index, existing in enumerate(items):
        if existing.get("candidate_trial_id") == item["candidate_trial_id"]:
            items[index] = item
            return
    items.append(item)


def update_pending_status(
    pending: dict[str, Any],
    candidate_trial_id: str,
    status: str,
    reasons: list[str] | None = None,
) -> None:
    """§6.8：pending / confirmation_passed / confirmation_failed / needs_block_C。"""
    item = find_pending_item(pending, candidate_trial_id)
    if item is None:
        raise KeyError(f"pending candidate not found: {candidate_trial_id}")
    item["status"] = status
    item["updated_at"] = utc_now_iso()
    if reasons is not None:
        item["reasons"] = list(reasons)


def remove_pending_item(pending: dict[str, Any], candidate_trial_id: str) -> None:
    pending["items"] = [
        item for item in pending.get("items", [])
        if item.get("candidate_trial_id") != candidate_trial_id
    ]


# --- §6.6 seed_consistency ---


def seed_consistency_block(
    seeds: list[int],
    deltas: dict[int, float],
    gate_block: str,
    epsilon_primary: float,
    confirmed: bool = False,
) -> dict[str, Any]:
    """§6.6 寫入 best_trial.json 的 seed_consistency 欄位。

    ARCH DECISION: direction 語義——全部 delta > 0 為 improved、
    全部 delta < 0 為 regressed、其餘（含混合正負）為 neutral。
    """
    values = [deltas[s] for s in seeds]
    all_positive = all(d > 0 for d in values)
    all_above_epsilon = all(d >= epsilon_primary for d in values)
    if all_positive:
        direction = "improved"
    elif all(d < 0 for d in values):
        direction = "regressed"
    else:
        direction = "neutral"
    return {
        "seeds": list(seeds),
        "gate_block": gate_block,
        "all_positive": all_positive,
        "all_above_epsilon": all_above_epsilon,
        "min_delta": min(values) if values else None,
        "deltas": {str(s): deltas[s] for s in seeds},
        "direction": direction,
        "confirmed": confirmed,
    }
