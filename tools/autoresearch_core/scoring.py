"""純函數解析 course 產物（架構書 §6.1–§6.3）。

不 subprocess、不 import torch、不寫檔；只讀 course_dir 下產物並計算指標。
對齊規則（§6.1）：
- JSONL 逐行解析，partial line 忽略。
- validation/gate 取 timestamp <= training_started_at + budget_seconds 的紀錄。
- progress 取最後一筆完整紀錄（不做預算過濾）。
- dataset_sha256 從 course_plan.json 的 dataset_fingerprints 取。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# --- 主指標權重（§6.2） ---
PRIMARY_WEIGHT_EXACT_MATCH = 0.5
PRIMARY_WEIGHT_VERIFIED_CANDIDATE = 0.5


@dataclass(frozen=True)
class ValidationSummary:
    records: int
    exact_match_rate: float
    verified_candidate_rate: float
    last_step: int
    last_timestamp: str
    numeric_loss: float
    classification_loss: float


@dataclass(frozen=True)
class GateSummary:
    block: str
    records: int
    correct: int
    total: int
    correct_rate: float


@dataclass(frozen=True)
class ProgressSummary:
    final_step: int
    samples_per_second: float
    memory_peak_mib: float
    optimizer_updates: int
    device: str


@dataclass(frozen=True)
class CourseReportSummary:
    final_step: int
    dataset_sha256: str
    gate_correct_rate: float
    weights_saved: bool


@dataclass(frozen=True)
class TrialScore:
    """score_trial 的完整結果；valid=False 時 reasons 給 failure code 用。"""

    valid: bool
    reasons: list[str]
    primary_score: float | None
    exact_match_rate: float | None
    verified_candidate_rate: float | None
    gate_correct_rate: float | None
    dataset_sha256: str | None
    validation_summary: ValidationSummary | None
    gate_summary: GateSummary | None
    progress_summary: ProgressSummary | None
    course_report_summary: CourseReportSummary | None
    metrics: dict[str, Any] | None


# --- 基礎解析 ---


def _read_json(path: Path) -> Any:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def parse_jsonl(path: Path) -> list[dict[str, Any]]:
    """逐行解析 JSONL；空行與無法解析的行（partial line）忽略（§6.1 規則 1/2）。"""
    path = Path(path)
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def parse_timestamp(value: Any) -> datetime | None:
    """解析 ISO 8601（結尾 Z 或 +00:00）；失敗回傳 None。"""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def budget_boundary(training_started_at: str, budget_seconds: int) -> datetime | None:
    """計時終點 = training_started_at + budget_seconds（§5.4）。"""
    start = parse_timestamp(training_started_at)
    if start is None:
        return None
    return start + timedelta(seconds=budget_seconds)


def align_records(records: list[dict[str, Any]], boundary: datetime) -> list[dict[str, Any]]:
    """取 timestamp <= boundary 的紀錄（§6.1 規則 3）。

    ARCH DECISION: 無 timestamp 或 timestamp 不可解析的紀錄視為對齊保留——
    無法判定是否超過預算時，保留比整組 trial 判 invalid 寬容。
    """
    aligned: list[dict[str, Any]] = []
    for record in records:
        ts = parse_timestamp(record.get("timestamp"))
        if ts is None or ts <= boundary:
            aligned.append(record)
    return aligned


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _rate_in_range(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 1.0


# --- §6.2 主指標 ---


def compute_validation_summary(
    records: list[dict[str, Any]], boundary: datetime
) -> ValidationSummary | None:
    """從 validation.jsonl 計算主指標成分；無對齊紀錄回傳 None（trial invalid）。

    ARCH DECISION: aggregate 紀錄（含 exact_match_rate 欄位）取最後一筆對齊紀錄；
    per-example 紀錄對「全部對齊紀錄」取 mean（§6.2 只說 mean(bool(record.exact_match))，
    未指明集合；對全部對齊紀錄取平均才有意義）。
    """
    aligned = align_records(records, boundary)
    if not aligned:
        return None
    last = aligned[-1]

    if _is_number(last.get("exact_match_rate")):
        exact = float(last["exact_match_rate"])
        if _is_number(last.get("verified_candidate_rate")):
            verified = float(last["verified_candidate_rate"])
        else:
            # ARCH DECISION: aggregate 紀錄缺 verified_candidate_rate 時，
            # 用 product_ok/candidate_verified 欄位回退計算。
            flags = [
                bool(r.get("product_ok")) and bool(r.get("candidate_verified"))
                for r in aligned
                if "product_ok" in r or "candidate_verified" in r
            ]
            verified = (sum(flags) / len(flags)) if flags else 0.0
    else:
        exact = sum(bool(r.get("exact_match")) for r in aligned) / len(aligned)
        verified = (
            sum(bool(r.get("product_ok")) and bool(r.get("candidate_verified")) for r in aligned)
            / len(aligned)
        )

    numeric = last.get("numeric_loss")
    classification = last.get("classification_loss")
    return ValidationSummary(
        records=len(aligned),
        exact_match_rate=exact,
        verified_candidate_rate=verified,
        last_step=int(last.get("step", 0) or 0),
        last_timestamp=str(last.get("timestamp", "") or ""),
        numeric_loss=float(numeric) if _is_number(numeric) else 0.0,
        classification_loss=float(classification) if _is_number(classification) else 0.0,
    )


def primary_score_from_rates(exact_match_rate: float, verified_candidate_rate: float) -> float:
    """primary_score = 0.5*exact_match_rate + 0.5*verified_candidate_rate（§6.2）。"""
    return PRIMARY_WEIGHT_EXACT_MATCH * exact_match_rate + PRIMARY_WEIGHT_VERIFIED_CANDIDATE * verified_candidate_rate


# --- §6.3 gate 指標 ---


def compute_gate_summary(
    records: list[dict[str, Any]], boundary: datetime, block: str = "A"
) -> GateSummary | None:
    """從 gate.jsonl 計算 gate correct rate；無對齊紀錄回傳 None。"""
    aligned = align_records(records, boundary)
    if not aligned:
        return None
    last = aligned[-1]
    if _is_number(last.get("correct_rate")):
        return GateSummary(
            block=block,
            records=len(aligned),
            correct=int(last.get("correct", 0) or 0),
            total=int(last.get("total", 0) or 0),
            correct_rate=float(last["correct_rate"]),
        )
    correct = sum(bool(r.get("correct")) for r in aligned)
    total = len(aligned)
    return GateSummary(
        block=block,
        records=total,
        correct=correct,
        total=total,
        correct_rate=(correct / total) if total else 0.0,
    )


# --- 成本與摘要 ---


def compute_progress_summary(records: list[dict[str, Any]]) -> ProgressSummary | None:
    """progress.jsonl 取最後一筆完整紀錄（§6.1，不做預算過濾）。"""
    if not records:
        return None
    last = records[-1]
    return ProgressSummary(
        final_step=int(last.get("step", 0) or 0),
        samples_per_second=float(last.get("samples_per_second") or 0.0),
        memory_peak_mib=float(last.get("memory_peak_mib") or 0.0),
        optimizer_updates=int(last.get("optimizer_updates", last.get("step", 0)) or 0),
        device=str(last.get("device", "unknown") or "unknown"),
    )


def compute_course_report_summary(
    report_obj: Any, weights_saved: bool = False
) -> CourseReportSummary | None:
    """course_report.json 摘要。

    ARCH DECISION: weights_saved 以 course_report.json 欄位為準；若無此欄位，
    由呼叫端（批次 3 runner 的目錄掃描）傳入偵測結果，預設 False。
    """
    if not isinstance(report_obj, dict):
        return None
    return CourseReportSummary(
        final_step=int(report_obj.get("final_step", 0) or 0),
        dataset_sha256=str(report_obj.get("dataset_sha256", "") or ""),
        gate_correct_rate=float(report_obj.get("gate_correct_rate") or 0.0),
        weights_saved=bool(report_obj.get("weights_saved", weights_saved)),
    )


def compute_metrics(metrics_obj: Any, progress: ProgressSummary | None) -> dict[str, Any]:
    """成本指標（§6.1：metrics.json 優先，缺欄位回退 progress.jsonl）。"""
    obj = metrics_obj if isinstance(metrics_obj, dict) else {}

    def pick(key: str, fallback: Any) -> Any:
        value = obj.get(key)
        return fallback if value is None else value

    return {
        "optimizer_updates": int(pick("optimizer_updates", progress.optimizer_updates if progress else 0)),
        "samples_per_second": float(pick("samples_per_second", progress.samples_per_second if progress else 0.0)),
        "memory_peak_mib": float(pick("memory_peak_mib", progress.memory_peak_mib if progress else 0.0)),
        "device": str(pick("device", progress.device if progress else "unknown")),
    }


def extract_dataset_sha256(course_plan: Any) -> str | None:
    """從 course_plan.json 的 dataset_fingerprints 取 dataset SHA256。

    ARCH DECISION: 架構書未定義 dataset_fingerprints 的內部結構；
    支援 dict（優先 train/dataset/manifest/validation 鍵，否則取第一值）、
    list（取第一元素）、純字串。
    """
    if not isinstance(course_plan, dict):
        return None
    fingerprints = course_plan.get("dataset_fingerprints")
    if isinstance(fingerprints, dict):
        for key in ("train", "dataset", "manifest", "validation"):
            if key in fingerprints:
                return str(fingerprints[key])
        values = list(fingerprints.values())
        return str(values[0]) if values else None
    if isinstance(fingerprints, list) and fingerprints:
        return str(fingerprints[0])
    if isinstance(fingerprints, str):
        return fingerprints
    return None


# --- 總入口 ---


def score_trial(
    course_dir: Path,
    *,
    training_started_at: str,
    budget_seconds: int,
    baseline_dataset_sha256: str | None = None,
    gate_block: str = "A",
) -> TrialScore:
    """解析 course 產物並計算主指標、gate 指標、成本（§6.1–§6.3）。

    valid=False 時 reasons 使用 §4.9 的 failure code 字串
    （missing_validation / missing_gate / primary_score_unavailable /
    dataset_sha256_mismatch 等），供 runner 直接引用。
    """
    course_dir = Path(course_dir)
    reasons: list[str] = []
    boundary = budget_boundary(training_started_at, budget_seconds)

    plan = _read_json(course_dir / "course_plan.json")
    dataset_sha = extract_dataset_sha256(plan)
    report_obj = _read_json(course_dir / "course_report.json")
    if dataset_sha is None and isinstance(report_obj, dict):
        # ARCH DECISION: course_plan 缺 fingerprints 時回退 course_report.json。
        fallback = report_obj.get("dataset_sha256")
        dataset_sha = str(fallback) if fallback else None

    if not (course_dir / "validation.jsonl").is_file():
        reasons.append("missing_validation")
    if not (course_dir / "gate.jsonl").is_file():
        reasons.append("missing_gate")

    validation_summary: ValidationSummary | None = None
    gate_summary: GateSummary | None = None
    if boundary is not None:
        validation_summary = compute_validation_summary(
            parse_jsonl(course_dir / "validation.jsonl"), boundary
        )
        gate_summary = compute_gate_summary(
            parse_jsonl(course_dir / "gate.jsonl"), boundary, gate_block
        )
    else:
        reasons.append("primary_score_unavailable")

    primary: float | None = None
    exact: float | None = None
    verified: float | None = None
    if validation_summary is not None:
        exact = validation_summary.exact_match_rate
        verified = validation_summary.verified_candidate_rate
        if _rate_in_range(exact) and _rate_in_range(verified):
            primary = primary_score_from_rates(exact, verified)
        else:
            reasons.append("primary_score_unavailable")
    else:
        reasons.append("primary_score_unavailable")

    gate_rate: float | None = None
    if gate_summary is not None:
        if _rate_in_range(gate_summary.correct_rate):
            gate_rate = gate_summary.correct_rate
        else:
            reasons.append("gate_correct_rate_out_of_range")
    else:
        reasons.append("gate_record_unavailable")

    if (
        dataset_sha is not None
        and baseline_dataset_sha256 is not None
        and dataset_sha != baseline_dataset_sha256
    ):
        reasons.append("dataset_sha256_mismatch")

    progress_summary = compute_progress_summary(parse_jsonl(course_dir / "progress.jsonl"))
    metrics = compute_metrics(_read_json(course_dir / "metrics.json"), progress_summary)
    course_report_summary = compute_course_report_summary(report_obj)

    return TrialScore(
        valid=not reasons,
        reasons=reasons,
        primary_score=primary,
        exact_match_rate=exact,
        verified_candidate_rate=verified,
        gate_correct_rate=gate_rate,
        dataset_sha256=dataset_sha,
        validation_summary=validation_summary,
        gate_summary=gate_summary,
        progress_summary=progress_summary,
        course_report_summary=course_report_summary,
        metrics=metrics,
    )
