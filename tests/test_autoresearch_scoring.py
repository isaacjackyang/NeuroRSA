"""批次 2 測試：scoring 純函數（fake JSONL 產物，純 CPU，不跑訓練）。

對應架構書 §8.4 tests/test_autoresearch_scoring.py 函數清單。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_core import scoring  # noqa: E402

DATASET_SHA = "ab" * 32
START = "2026-12-07T12:00:00Z"
BUDGET = 600  # boundary = 12:10:00Z


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def make_course(
    tmp_path: Path,
    *,
    validation: list[dict] | None = None,
    gate: list[dict] | None = None,
    progress: list[dict] | None = None,
    plan_fingerprints: dict | None = None,
    course_report: dict | None = None,
    metrics: dict | None = None,
) -> Path:
    course = tmp_path / "course"
    course.mkdir(parents=True, exist_ok=True)
    if validation is not None:
        write_jsonl(course / "validation.jsonl", validation)
    if gate is not None:
        write_jsonl(course / "gate.jsonl", gate)
    if progress is not None:
        write_jsonl(course / "progress.jsonl", progress)
    plan = {
        "dataset_fingerprints": (
            plan_fingerprints if plan_fingerprints is not None else {"train": DATASET_SHA}
        )
    }
    (course / "course_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    report = course_report if course_report is not None else {
        "final_step": 100, "dataset_sha256": DATASET_SHA,
        "gate_correct_rate": 0.0, "weights_saved": False,
    }
    (course / "course_report.json").write_text(json.dumps(report), encoding="utf-8")
    metrics_obj = metrics if metrics is not None else {
        "optimizer_updates": 100, "samples_per_second": 200.0,
        "memory_peak_mib": 512.0, "device": "cuda:0",
    }
    (course / "metrics.json").write_text(json.dumps(metrics_obj), encoding="utf-8")
    return course


def score(course: Path, **kw) -> scoring.TrialScore:
    return scoring.score_trial(
        course,
        training_started_at=kw.pop("training_started_at", START),
        budget_seconds=kw.pop("budget_seconds", BUDGET),
        **kw,
    )


AGG_VALIDATION = [{
    "timestamp": "2026-12-07T12:05:00Z", "step": 100,
    "exact_match_rate": 0.4, "verified_candidate_rate": 0.2,
    "numeric_loss": 0.01, "classification_loss": 0.02,
}]
AGG_GATE = [{"timestamp": "2026-12-05T12:05:00Z", "correct_rate": 0.0, "correct": 0, "total": 3}]


def test_primary_from_aggregate_validation(tmp_path: Path) -> None:
    course = make_course(tmp_path, validation=AGG_VALIDATION, gate=AGG_GATE)
    result = score(course)
    assert result.valid
    assert abs(result.primary_score - (0.5 * 0.4 + 0.5 * 0.2)) < 1e-9
    assert result.exact_match_rate == 0.4
    assert result.verified_candidate_rate == 0.2


def test_primary_from_per_example_validation(tmp_path: Path) -> None:
    records = [
        {"timestamp": "2026-12-07T12:05:00Z", "exact_match": True,
         "product_ok": True, "candidate_verified": True},
        {"timestamp": "2026-12-07T12:06:00Z", "exact_match": False,
         "product_ok": True, "candidate_verified": False},
        {"timestamp": "2026-12-07T12:07:00Z", "exact_match": True,
         "product_ok": False, "candidate_verified": True},
    ]
    course = make_course(tmp_path, validation=records, gate=AGG_GATE)
    result = score(course)
    assert result.valid
    assert abs(result.exact_match_rate - 2 / 3) < 1e-9
    assert abs(result.verified_candidate_rate - 1 / 3) < 1e-9
    assert abs(result.primary_score - 0.5) < 1e-9


def test_verified_candidate_rate_requires_product_and_candidate(tmp_path: Path) -> None:
    records = [
        {"timestamp": "2026-12-07T12:05:00Z", "exact_match": True,
         "product_ok": True, "candidate_verified": False},
        {"timestamp": "2026-12-07T12:06:00Z", "exact_match": False,
         "product_ok": False, "candidate_verified": True},
    ]
    course = make_course(tmp_path, validation=records, gate=AGG_GATE)
    result = score(course)
    assert result.valid
    assert result.verified_candidate_rate == 0.0  # 兩個條件須同時成立


def test_gate_from_aggregate(tmp_path: Path) -> None:
    course = make_course(
        tmp_path, validation=AGG_VALIDATION,
        gate=[{"timestamp": "2026-12-07T12:05:00Z", "correct_rate": 0.5, "correct": 1, "total": 2}],
    )
    result = score(course)
    assert result.valid
    assert result.gate_correct_rate == 0.5
    assert result.gate_summary is not None
    assert result.gate_summary.correct == 1 and result.gate_summary.total == 2


def test_gate_from_per_example(tmp_path: Path) -> None:
    course = make_course(
        tmp_path, validation=AGG_VALIDATION,
        gate=[
            {"timestamp": "2026-12-07T12:05:00Z", "correct": True},
            {"timestamp": "2026-12-07T12:06:00Z", "correct": False},
            {"timestamp": "2026-12-07T12:07:00Z", "correct": True},
        ],
    )
    result = score(course)
    assert result.valid
    assert abs(result.gate_correct_rate - 2 / 3) < 1e-9


def test_last_record_aligned_to_budget(tmp_path: Path) -> None:
    records = [
        {"timestamp": "2026-12-07T12:05:00Z", "exact_match_rate": 0.2, "verified_candidate_rate": 0.1},
        {"timestamp": "2026-12-07T12:09:59Z", "exact_match_rate": 0.4, "verified_candidate_rate": 0.3},
        {"timestamp": "2026-12-07T12:11:00Z", "exact_match_rate": 0.9, "verified_candidate_rate": 0.9},
    ]
    course = make_course(tmp_path, validation=records, gate=AGG_GATE)
    result = score(course)
    assert result.valid
    assert result.exact_match_rate == 0.4  # 取 budget 前最後一筆


def test_ignore_records_after_budget(tmp_path: Path) -> None:
    records = [
        {"timestamp": "2026-12-07T12:05:00Z", "exact_match_rate": 0.4, "verified_candidate_rate": 0.2},
        {"timestamp": "2026-12-07T12:30:00Z", "exact_match_rate": 1.0, "verified_candidate_rate": 1.0},
    ]
    course = make_course(tmp_path, validation=records, gate=AGG_GATE)
    result = score(course)
    assert result.exact_match_rate == 0.4
    assert result.validation_summary is not None
    assert result.validation_summary.records == 1


def test_missing_validation_invalid(tmp_path: Path) -> None:
    course = make_course(tmp_path, gate=AGG_GATE)  # 不寫 validation.jsonl
    result = score(course)
    assert not result.valid
    assert "missing_validation" in result.reasons
    assert "primary_score_unavailable" in result.reasons
    assert result.primary_score is None


def test_missing_gate_invalid(tmp_path: Path) -> None:
    course = make_course(tmp_path, validation=AGG_VALIDATION)  # 不寫 gate.jsonl
    result = score(course)
    assert not result.valid
    assert "missing_gate" in result.reasons
    assert result.gate_correct_rate is None


def test_dataset_sha256_mismatch_invalid(tmp_path: Path) -> None:
    course = make_course(
        tmp_path, validation=AGG_VALIDATION, gate=AGG_GATE,
        plan_fingerprints={"train": "cd" * 32},
    )
    result = score(course, baseline_dataset_sha256=DATASET_SHA)
    assert not result.valid
    assert "dataset_sha256_mismatch" in result.reasons
    assert result.dataset_sha256 == "cd" * 32


def test_dataset_sha256_match_valid(tmp_path: Path) -> None:
    course = make_course(tmp_path, validation=AGG_VALIDATION, gate=AGG_GATE)
    result = score(course, baseline_dataset_sha256=DATASET_SHA)
    assert result.valid
    assert result.dataset_sha256 == DATASET_SHA


def test_partial_line_ignored(tmp_path: Path) -> None:
    course = make_course(tmp_path, gate=AGG_GATE)
    path = course / "validation.jsonl"
    path.write_text(
        json.dumps(AGG_VALIDATION[0]) + "\n" + '{"timestamp": "2026-12-07T12:06:00Z", "exact',
        encoding="utf-8",
    )
    result = score(course)
    assert result.valid
    assert result.validation_summary is not None
    assert result.validation_summary.records == 1  # partial line 被忽略
