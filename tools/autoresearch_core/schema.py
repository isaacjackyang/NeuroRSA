"""JSON schema 驗證（架構書 §4.3–§4.6、§4.8）。

驗證函數回傳錯誤字串列表（空列表 = valid），供 §3.7 validate 子命令彙整 reasons；
load_and_validate 讀檔驗證，失敗 raise SchemaError（exit code 10）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

ROLES = ("candidate", "baseline", "confirmation")
STATUSES = ("completed", "failed", "invalid", "timeout", "killed", "crashed")
GATE_BLOCKS = ("A", "B", "C", "D")  # E 禁止用於調參（§4.2）
TERMINATIONS = ("normal", "timeout", "terminate", "kill", "crash")
BEST_STATUSES = ("confirmed", "provisional")
PENDING_STATUSES = ("pending", "confirmation_passed", "confirmation_failed", "needs_block_C")


class SchemaError(ValueError):
    """schema 驗證失敗。"""

    def __init__(self, kind: str, errors: list[str]):
        self.kind = kind
        self.errors = errors
        super().__init__(f"{kind} schema invalid: " + "; ".join(errors))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _type_ok(value: Any, spec: str) -> bool:
    nullable = spec.endswith("|null")
    if nullable and value is None:
        return True
    base = spec[:-5] if nullable else spec
    if base == "int":
        return _is_int(value)
    # ARCH DECISION: float 欄位接受 int（例如 primary_score=0 是合法數值）。
    if base == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if base == "str":
        return isinstance(value, str)
    if base == "bool":
        return isinstance(value, bool)
    if base == "any":
        return True
    if base == "object":
        return isinstance(value, dict)
    if base.endswith("[]"):
        if not isinstance(value, list):
            return False
        inner = base[:-2]
        return all(_type_ok(item, inner) for item in value)
    raise ValueError(f"unknown type spec: {spec}")


def _check_fields(obj: dict, fields: dict[str, tuple[str, bool]], prefix: str, errors: list[str]) -> None:
    for name, (spec, required) in fields.items():
        if name not in obj:
            if required:
                errors.append(f"{prefix}.{name}: missing")
            continue
        if not _type_ok(obj[name], spec):
            errors.append(f"{prefix}.{name}: expected {spec}")


def _check_enum(obj: dict, name: str, allowed: tuple[str, ...], prefix: str, errors: list[str]) -> None:
    value = obj.get(name)
    if isinstance(value, str) and value not in allowed:
        errors.append(f"{prefix}.{name}: {value!r} not in {list(allowed)}")


def _check_version(obj: dict, prefix: str, errors: list[str]) -> None:
    if obj.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"{prefix}.schema_version: expected {SCHEMA_VERSION}")


def _check_nested(obj: dict, name: str, fields: dict[str, str], prefix: str, errors: list[str]) -> None:
    value = obj.get(name)
    if isinstance(value, dict):
        _check_fields(value, {k: (v, True) for k, v in fields.items()}, f"{prefix}.{name}", errors)


def _check_list_of_objects(obj: dict, name: str, fields: dict[str, str], prefix: str, errors: list[str]) -> None:
    value = obj.get(name)
    if not isinstance(value, list):
        return
    for index, item in enumerate(value):
        if isinstance(item, dict):
            _check_fields(item, {k: (v, True) for k, v in fields.items()}, f"{prefix}.{name}[{index}]", errors)


# --- §4.3 trial_plan.json ---

_PLAN_FIELDS: dict[str, tuple[str, bool]] = {
    "schema_version": ("int", True),
    "trial_id": ("str", True),
    "proposal_id": ("str", True),
    "baseline_id": ("str", True),
    "role": ("str", True),
    "changed_key": ("str|null", True),
    "before_value": ("any|null", True),
    "after_value": ("any|null", True),
    "hypothesis": ("str", True),
    "expected_effect": ("str", False),
    "seeds": ("int[]", True),
    "seed": ("int", True),
    "gate_block": ("str", True),
    "budget_seconds": ("int", True),
    "setup_timeout_seconds": ("int", True),
    "stop_grace_seconds": ("int", True),
    "kill_grace_seconds": ("int", True),
    "dataset_manifest": ("str", True),
    "dataset_sha256": ("str", True),
    "gate_pool": ("str", True),
    "device": ("str", True),
    "python_executable": ("str", True),
    "course_output": ("str", True),
    "control_path": ("str", True),
    "course_args": ("str[]", True),
    "created_at": ("str", True),
    "parent_trial_id": ("str|null", True),
    "confirmation_of_trial_id": ("str|null", True),
    "notes": ("str", False),
}


def validate_trial_plan(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["trial_plan: not an object"]
    _check_fields(obj, _PLAN_FIELDS, "trial_plan", errors)
    _check_version(obj, "trial_plan", errors)
    _check_enum(obj, "role", ROLES, "trial_plan", errors)
    _check_enum(obj, "gate_block", GATE_BLOCKS, "trial_plan", errors)
    # §4.3：candidate 至少 2 個 seeds
    if obj.get("role") == "candidate" and isinstance(obj.get("seeds"), list) and len(obj["seeds"]) < 2:
        errors.append("trial_plan.seeds: candidate requires at least 2 seeds")
    return errors


# --- §4.4 trial_report.json ---

_REPORT_FIELDS: dict[str, tuple[str, bool]] = {
    "schema_version": ("int", True),
    "trial_id": ("str", True),
    "role": ("str", True),
    "status": ("str", True),
    "valid": ("bool", True),
    "done_written": ("bool", True),
    "plan_path": ("str", True),
    "course_dir": ("str", True),
    "control_path": ("str", True),
    "started_at": ("str", True),
    "training_started_at": ("str|null", True),
    "stopped_at": ("str|null", True),
    "ended_at": ("str", True),
    "wall_clock_seconds": ("float", True),
    "setup_seconds": ("float", True),
    "exit_code": ("int", True),
    "termination": ("str", True),
    "control_written": ("bool", True),
    "artifacts": ("object", True),
    "dataset_sha256": ("str|null", True),
    "baseline_dataset_sha256": ("str|null", True),
    "primary_score": ("float|null", True),
    "baseline_primary_score": ("float|null", True),
    "delta_primary": ("float|null", True),
    "gate_correct_rate": ("float|null", True),
    "baseline_gate_correct_rate": ("float|null", True),
    "gate_delta": ("float|null", True),
    "gate_block": ("str", True),
    "gate_summary": ("object", True),
    "validation_summary": ("object", True),
    "progress_summary": ("object", True),
    "course_report_summary": ("object", True),
    "metrics": ("object", True),
    "decision": ("object", True),
    "failure": ("object|null", True),
    "notes": ("str", False),
}

_ARTIFACT_FIELDS = {
    "course_plan": "bool", "progress": "bool", "validation": "bool", "gate": "bool",
    "course_report": "bool", "metrics": "bool", "control": "bool",
}
_GATE_SUMMARY_FIELDS = {"block": "str", "records": "int", "correct": "int", "total": "int", "correct_rate": "float"}
_VALIDATION_SUMMARY_FIELDS = {
    "records": "int", "exact_match_rate": "float", "verified_candidate_rate": "float",
    "last_step": "int", "last_timestamp": "str", "numeric_loss": "float", "classification_loss": "float",
}
_PROGRESS_SUMMARY_FIELDS = {
    "final_step": "int", "samples_per_second": "float", "memory_peak_mib": "float",
    "optimizer_updates": "int", "device": "str",
}
_COURSE_REPORT_SUMMARY_FIELDS = {
    "final_step": "int", "dataset_sha256": "str", "gate_correct_rate": "float", "weights_saved": "bool",
}
_METRICS_FIELDS = {"optimizer_updates": "int", "samples_per_second": "float", "memory_peak_mib": "float", "device": "str"}
_DECISION_FIELDS = {
    "improved": "bool", "promoted": "bool", "pending_confirmation": "bool", "reasons": "str[]",
    "paired_deltas": "object", "gate_delta": "float|null", "tie_break": "str|null",
}
_FAILURE_FIELDS = {"code": "str", "reason": "str", "message": "str", "stderr_tail": "str"}


def validate_trial_report(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["trial_report: not an object"]
    _check_fields(obj, _REPORT_FIELDS, "trial_report", errors)
    _check_version(obj, "trial_report", errors)
    _check_enum(obj, "role", ROLES, "trial_report", errors)
    _check_enum(obj, "status", STATUSES, "trial_report", errors)
    _check_enum(obj, "termination", TERMINATIONS, "trial_report", errors)
    _check_enum(obj, "gate_block", GATE_BLOCKS, "trial_report", errors)
    _check_nested(obj, "artifacts", _ARTIFACT_FIELDS, "trial_report", errors)
    _check_nested(obj, "gate_summary", _GATE_SUMMARY_FIELDS, "trial_report", errors)
    _check_nested(obj, "validation_summary", _VALIDATION_SUMMARY_FIELDS, "trial_report", errors)
    _check_nested(obj, "progress_summary", _PROGRESS_SUMMARY_FIELDS, "trial_report", errors)
    _check_nested(obj, "course_report_summary", _COURSE_REPORT_SUMMARY_FIELDS, "trial_report", errors)
    _check_nested(obj, "metrics", _METRICS_FIELDS, "trial_report", errors)
    _check_nested(obj, "decision", _DECISION_FIELDS, "trial_report", errors)
    _check_nested(obj, "failure", _FAILURE_FIELDS, "trial_report", errors)
    return errors


# --- §4.5 best_trial.json ---

_BEST_FIELDS: dict[str, tuple[str, bool]] = {
    "schema_version": ("int", True),
    "baseline_id": ("str", True),
    "status": ("str", True),
    "created_at": ("str", True),
    "updated_at": ("str", True),
    "source_trial_id": ("str", True),
    "config": ("object", True),
    "changed_key": ("str|null", True),
    "before_value": ("any|null", True),
    "after_value": ("any|null", True),
    "seeds": ("int[]", True),
    "seed_metrics": ("object", True),
    "gate_block": ("str", True),
    "dataset_manifest": ("str", True),
    "dataset_sha256": ("str", True),
    "gate_pool": ("str", True),
    "device": ("str", True),
    "python_executable": ("str", True),
    "budget_seconds": ("int", True),
    "promotion_history": ("object[]", True),
    "notes": ("str", False),
}

_CONFIG_FIELDS = {
    "kind": "str", "hidden": "int", "heads": "int", "blocks": "int", "loops": "int",
    "learning-rate": "float", "batch-size": "int", "accumulation-steps": "int", "precision": "str",
    "seed": "int", "stages": "str[]", "gate-every": "int", "validation-every": "int",
    "eval-relations": "int", "gpu-data-cache": "bool", "cache-workers": "int",
}
_SEED_METRIC_FIELDS = {
    "primary_score": "float", "gate_correct_rate": "float", "gate_block": "str",
    "dataset_sha256": "str", "source_trial_id": "str",
}
_PROMOTION_HISTORY_FIELDS = {
    "timestamp": "str", "trial_id": "str", "changed_key": "str", "after_value": "any",
    "from_baseline_id": "str", "to_baseline_id": "str", "reasons": "str[]",
}


def validate_best_trial(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["best_trial: not an object"]
    _check_fields(obj, _BEST_FIELDS, "best_trial", errors)
    _check_version(obj, "best_trial", errors)
    _check_enum(obj, "status", BEST_STATUSES, "best_trial", errors)
    _check_enum(obj, "gate_block", GATE_BLOCKS, "best_trial", errors)
    _check_nested(obj, "config", _CONFIG_FIELDS, "best_trial", errors)
    # seed_metrics：key 為 seed 字串，值為 seed metric object
    metrics = obj.get("seed_metrics")
    if isinstance(metrics, dict):
        for seed_key, metric in metrics.items():
            if not isinstance(seed_key, str) or not seed_key.lstrip("-").isdigit():
                errors.append(f"best_trial.seed_metrics: key {seed_key!r} not a seed string")
            if isinstance(metric, dict):
                _check_fields(metric, {k: (v, True) for k, v in _SEED_METRIC_FIELDS.items()},
                              f"best_trial.seed_metrics.{seed_key}", errors)
    _check_list_of_objects(obj, "promotion_history", _PROMOTION_HISTORY_FIELDS, "best_trial", errors)
    return errors


# --- §4.6 pending_promotions.json ---

_PENDING_FIELDS: dict[str, tuple[str, bool]] = {
    "schema_version": ("int", True),
    "updated_at": ("str", True),
    "items": ("object[]", True),
}
_PENDING_ITEM_FIELDS = {
    "candidate_trial_id": "str", "proposal_id": "str", "changed_key": "str", "after_value": "any",
    "seeds": "int[]", "dev_gate_block": "str", "required_confirmation_blocks": "str[]",
    "confirmation_trials": "object", "status": "str", "created_at": "str", "updated_at": "str",
    "reasons": "str[]",
}


def validate_pending_promotions(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["pending_promotions: not an object"]
    _check_fields(obj, _PENDING_FIELDS, "pending_promotions", errors)
    _check_version(obj, "pending_promotions", errors)
    items = obj.get("items")
    if isinstance(items, list):
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"pending_promotions.items[{index}]: not an object")
                continue
            _check_fields(item, {k: (v, True) for k, v in _PENDING_ITEM_FIELDS.items()},
                          f"pending_promotions.items[{index}]", errors)
            _check_enum(item, "status", PENDING_STATUSES, f"pending_promotions.items[{index}]", errors)
    return errors


# --- §4.8 DONE ---

_DONE_FIELDS: dict[str, tuple[str, bool]] = {
    "schema_version": ("int", True),
    "trial_id": ("str", True),
    "valid": ("bool", True),
    "completed_at": ("str", True),
    "plan_sha256": ("str", True),
    "report_sha256": ("str", True),
    "artifacts_sha256": ("str", True),
    "dataset_sha256": ("str", True),
}


def validate_done(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["done: not an object"]
    _check_fields(obj, _DONE_FIELDS, "done", errors)
    _check_version(obj, "done", errors)
    return errors


# --- 提案檔（proposals/prop-<id>.json）驗證與 proposal_source（LLM 提案器 §1.3） ---

import re as _re

# 任務規格：proposal_source 由僅准 "grid" 放寬為
# ^(?:grid|llm:[A-Za-z0-9][A-Za-z0-9._-]{0,63})$
PROPOSAL_SOURCE_RE = _re.compile(r"^(?:grid|llm:[A-Za-z0-9][A-Za-z0-9._-]{0,63})$")
# 向後相容：既有 GridProposer.source 實值是 "v1_grid"（proposal.py docstring
# 「v1 是 v1_grid」＋舊提案檔實錄）。grid 路徑零副作用 → 不改 GridProposer，
# 驗證端必須同時收錄 legacy 值，否則舊提案檔全部失效。
_LEGACY_PROPOSAL_SOURCES = frozenset({"grid", "v1_grid"})


def validate_proposal_source(value: Any) -> bool:
    """proposal_source 是否合法（grid／legacy v1_grid／llm:<model_id>）。"""
    if not isinstance(value, str):
        return False
    if value in _LEGACY_PROPOSAL_SOURCES:
        return True
    return bool(PROPOSAL_SOURCE_RE.match(value))


_PROPOSAL_FIELDS: dict[str, tuple[str, bool]] = {
    "proposal_id": ("str", True),
    "proposal_source": ("str", True),
    "changed_key": ("str|null", True),
    "before_value": ("any|null", True),
    "after_value": ("any|null", True),
    "seeds": ("int[]", True),
    "hypothesis": ("str", True),
    "expected_effect": ("str", True),
    "notes": ("object", True),
    # 寫入端附加欄位（cmd_propose／cycle_candidate 的 asdict | {...}）
    "baseline_id": ("str", False),
    "created_at": ("str", False),
    # LLM 提案器新增（§1.3：預設 None；舊提案檔無此欄位仍可解析）
    "source_meta": ("object|null", False),
}
# 未定義欄位（C08：warn 級）不阻擋驗證——proposal 本體仍可用。


def validate_proposal(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["proposal: not an object"]
    _check_fields(obj, _PROPOSAL_FIELDS, "proposal", errors)
    source = obj.get("proposal_source")
    if isinstance(source, str) and not validate_proposal_source(source):
        errors.append(f"proposal.proposal_source: {source!r} not grid|v1_grid|llm:<model_id>")
    return errors


# --- dispatch ---

_VALIDATORS = {
    "trial_plan": validate_trial_plan,
    "trial_report": validate_trial_report,
    "best_trial": validate_best_trial,
    "pending_promotions": validate_pending_promotions,
    "done": validate_done,
    "proposal": validate_proposal,
}


def validate(kind: str, obj: Any) -> list[str]:
    """依 kind 驗證；回傳錯誤列表（空 = valid）。"""
    if kind not in _VALIDATORS:
        raise ValueError(f"unknown schema kind: {kind}")
    return _VALIDATORS[kind](obj)


def load_and_validate(path: Path, kind: str) -> dict:
    """讀 JSON 檔並驗證；失敗 raise SchemaError（exit code 10）。"""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate(kind, obj)
    if errors:
        raise SchemaError(kind, errors)
    return obj
