"""寫 trial_report.json、DONE 標記、history.jsonl（架構書 §4.4、§4.7、§4.8）。

所有寫入採 temp + os.replace 原子寫（§10：Windows 檔案鎖風險）。
"""
from __future__ import annotations

import json
import math
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import json_hash as jh
from . import schema
from .lock import utc_now_iso
from .paths import ARTIFACT_NAMES, DONE_NAME, REPORT_NAME


def write_json_atomic(path: Path, obj: Any) -> Path:
    """temp + os.replace 原子寫 JSON（UTF-8）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_trial_report(trial_dir: Path, report: dict[str, Any]) -> Path:
    """驗證後寫 trial_report.json；schema 失敗 raise SchemaError（exit code 10）。"""
    errors = schema.validate_trial_report(report)
    if errors:
        raise schema.SchemaError("trial_report", errors)
    return write_json_atomic(Path(trial_dir) / REPORT_NAME, report)


# --- §4.8 DONE 寫入條件（純函數判定） ---


def evaluate_done_conditions(
    report: dict[str, Any],
    *,
    artifacts: dict[str, bool],
    control_written_ok: bool,
    baseline_dataset_sha256: str | None,
    weights_saved: bool = False,
    forbidden_files: tuple[str, ...] = (),
) -> list[str]:
    """回傳擋住 DONE 的原因列表（空列表 = 可寫 DONE）。

    對應 §4.8「寫入條件」全部成立、「禁止寫入條件」任一不成立。
    """
    reasons: list[str] = []
    if report.get("status") != "completed":
        reasons.append("status_not_completed")
    if report.get("valid") is not True:
        reasons.append("report_not_valid")
    for key, present in artifacts.items():
        if not present:
            reasons.append(f"missing_artifacts:{key}")
    if not control_written_ok:
        reasons.append("control_not_written")
    if report.get("exit_code") != 0:
        reasons.append("nonzero_exit")
    if report.get("termination") != "normal":
        reasons.append(f"termination_{report.get('termination')}")
    if baseline_dataset_sha256 is not None and report.get("dataset_sha256") != baseline_dataset_sha256:
        reasons.append("dataset_sha256_mismatch")
    if report.get("primary_score") is None:
        reasons.append("primary_score_unavailable")
    if not report.get("gate_summary"):
        reasons.append("gate_summary_missing")
    if weights_saved or forbidden_files:
        reasons.append("weights_saved")
    return reasons


def _file_sha256(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def write_done(
    trial_dir: Path,
    *,
    trial_id: str,
    plan_path: Path,
    report_path: Path,
    course_dir: Path,
    dataset_sha256: str,
) -> Path:
    """寫 DONE 標記（§4.8）。呼叫端須先確認 evaluate_done_conditions 回傳空列表。"""
    artifacts: dict[str, str | None] = {}
    for key, name in ARTIFACT_NAMES.items():
        path = Path(course_dir) / name
        artifacts[key] = _file_sha256(path) if path.is_file() else None
    done = {
        "schema_version": schema.SCHEMA_VERSION,
        "trial_id": trial_id,
        "valid": True,
        "completed_at": utc_now_iso(),
        "plan_sha256": _file_sha256(plan_path),
        "report_sha256": _file_sha256(report_path),
        "artifacts_sha256": jh.json_hash(artifacts),
        "dataset_sha256": dataset_sha256,
    }
    return write_json_atomic(Path(trial_dir) / DONE_NAME, done)


# --- §4.7 history.jsonl ---


def make_history_event(
    event: str,
    trial_id: str,
    role: str,
    status: str,
    valid: bool,
    decision: str | None,
    primary_score: float | None,
    baseline_primary_score: float | None,
    delta_primary: float | None,
    gate_correct_rate: float | None,
    gate_delta: float | None,
    reasons: list[str],
) -> dict[str, Any]:
    """組出 §4.7 history 事件物件。"""
    return {
        "event": event,
        "timestamp": utc_now_iso(),
        "trial_id": trial_id,
        "role": role,
        "status": status,
        "valid": valid,
        "decision": decision,
        "primary_score": primary_score,
        "baseline_primary_score": baseline_primary_score,
        "delta_primary": delta_primary,
        "gate_correct_rate": gate_correct_rate,
        "gate_delta": gate_delta,
        "reasons": reasons,
    }


def append_history(history_path: Path, event: dict[str, Any]) -> None:
    """附加一行到 history.jsonl；讀舊內容 + temp + replace 原子寫。"""
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    line = json.dumps(event, ensure_ascii=False, sort_keys=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(existing + line + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --- §7.5 by_source 統計（LLM 提案器 §1.3：cycle_summary 分 source 區塊） ---
# 純函數：只組裝統計，不寫檔、不改 history/run 迴路語意（§0.2 N3）。

# §7.4：budget_skip 與 constraint_fail 不計入降級率（分子分母都排除，避免比率失真）。
_NON_DEGRADE_CODES = frozenset({"budget_skip", "constraint_ok_fail", "constraint_fail"})


def classify_proposal_source(source: Any) -> str:
    """proposal_source → "grid" / "llm" / "unknown"（§1.3：映射失敗記 unknown，計入 unmapped）。"""
    if not isinstance(source, str) or not source:
        return "unknown"
    # v1_grid＝既有 GridProposer.source 實值（grid 路徑零副作用，不改它）。
    if source in ("grid", "v1_grid"):
        return "grid"
    if source.startswith("llm:"):
        return "llm"
    return "unknown"


def degrade_stats(events: Any, *, llm_trials: int = 0) -> dict[str, Any]:
    """§7.4 降級率＋§7.5 reason_code_hist。

    events：history.jsonl 事件可迭代物（dict）；llm_trials：LLM 提案被接受的 trial 數。
    degrade_rate = 降級數 / (降級數 + llm_trials)；budget_skip / constraint_ok_fail 不計入；
    分母為 0 → None。reason_code_hist 含全部 reason_code（觀測用，不排除）。
    """
    fallbacks = [
        e for e in (events or [])
        if isinstance(e, dict) and e.get("event") == "proposer_fallback"
    ]
    hist: dict[str, int] = {}
    for e in fallbacks:
        code = str(e.get("reason_code") or "unknown")
        hist[code] = hist.get(code, 0) + 1
    counted = [
        e for e in fallbacks
        if str(e.get("reason_code") or "") not in _NON_DEGRADE_CODES
    ]
    denominator = len(counted) + max(0, int(llm_trials))
    return {
        "degraded": len(counted),
        "attempted": denominator,
        "degrade_rate": (len(counted) / denominator) if denominator else None,
        "reason_code_hist": hist,
    }


def by_source_summary(
    records: Any,
    *,
    events: Any = None,
    model_id: str | None = None,
    prompt_hash: str | None = None,
    latency_p95_ms: int | None = None,
) -> dict[str, Any]:
    """§7.5 cycle_summary.by_source 區塊（必填；無 LLM trial 時 llm 區塊仍須存在）。

    records：dict 可迭代物，每筆 {"source": str|None, "delta_primary": float|None,
    "failed": bool}。§7.3 勝率口徑：win_rate = #(delta>0) / #(delta 有值)；
    delta 缺值（None/NaN）不計入分子分母；分母為 0 → win_rate="n/a"，不參與升全開判定。
    """
    buckets: dict[str, list[dict]] = {"grid": [], "llm": []}
    unmapped = 0
    for rec in records:
        if not isinstance(rec, dict):
            unmapped += 1
            continue
        cls = classify_proposal_source(rec.get("source"))
        if cls == "unknown":
            unmapped += 1
        else:
            buckets[cls].append(rec)

    def _block(rows: list[dict]) -> dict[str, Any]:
        deltas: list[float] = []
        fails = 0
        for rec in rows:
            d = rec.get("delta_primary")
            if isinstance(d, bool) or d is None:
                pass
            elif isinstance(d, float) and math.isnan(d):
                pass  # §7.3：NaN／未收斂缺值不計入
            elif isinstance(d, (int, float)):
                deltas.append(float(d))
            if rec.get("failed"):
                fails += 1
        wins = sum(1 for d in deltas if d > 0)
        return {
            "trials": len(rows),
            "delta_primary_mean": (sum(deltas) / len(deltas)) if deltas else None,
            "delta_primary_best": max(deltas) if deltas else None,
            "win_rate": (wins / len(deltas)) if deltas else "n/a",
            "fail": fails,
        }

    grid_block = _block(buckets["grid"])
    llm_block = _block(buckets["llm"])
    stats = degrade_stats(events, llm_trials=llm_block["trials"])
    llm_block.update({
        "degrade_rate": stats["degrade_rate"],
        "reason_code_hist": stats["reason_code_hist"],
        "model_id": model_id,
        "prompt_hash": prompt_hash,
        "latency_p95_ms": latency_p95_ms,
    })
    return {"grid": grid_block, "llm": llm_block, "unmapped": unmapped}
