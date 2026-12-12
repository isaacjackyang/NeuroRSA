"""批次 1 測試：路徑解析、json_hash 相容、lock 互斥、schema valid/invalid。

純 CPU、不跑訓練。json_hash 相容測試 import neurorsa（測試跑在 .venv-cuda）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# ARCH DECISION: tools/ 沒有 __init__.py，測試直接把 tools/ 加入 sys.path 再 import 套件。
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_core import json_hash as jh  # noqa: E402
from autoresearch_core import lock as lockmod  # noqa: E402
from autoresearch_core import paths as paths_mod  # noqa: E402
from autoresearch_core import schema  # noqa: E402

# --- paths ---


def test_paths_layout(tmp_path: Path) -> None:
    root = tmp_path / "runs" / "autoresearch"
    p = paths_mod.AutoresearchPaths(root)
    assert p.lock_path == root / ".autoresearch.lock"
    assert p.best_trial_path == root / "best_trial.json"
    assert p.pending_path == root / "pending_promotions.json"
    assert p.history_path == root / "history.jsonl"
    assert p.proposals_dir == root / "proposals"
    assert p.trials_dir == root / "trials"
    trial = p.trial_dir("t1")
    assert trial == root / "trials" / "t1"
    assert p.trial_plan_path("t1") == trial / "trial_plan.json"
    assert p.trial_report_path("t1") == trial / "trial_report.json"
    assert p.done_path("t1") == trial / "DONE"
    assert p.course_dir("t1") == trial / "course"
    assert p.control_path("t1") == trial / "course" / "course.control"
    assert p.artifact_path("t1", "validation") == trial / "course" / "validation.jsonl"
    assert p.artifact_path("t1", "course_plan") == trial / "course" / "course_plan.json"


def test_resolve_root_relative_and_default(tmp_path: Path) -> None:
    assert paths_mod.resolve_root(tmp_path) == (tmp_path / "runs" / "autoresearch").resolve()
    assert paths_mod.resolve_root(tmp_path, "runs/autoresearch") == (tmp_path / "runs" / "autoresearch").resolve()
    absolute = tmp_path / "elsewhere"
    assert paths_mod.resolve_root(tmp_path, absolute) == absolute


def test_make_trial_id_format() -> None:
    tid = paths_mod.make_trial_id("20261207T120000", 42, "learning-rate", 0.001)
    assert paths_mod.TRIAL_ID_RE.match(tid)
    assert tid.startswith("20261207T120000Z_seed42_")
    assert paths_mod.make_trial_id("20261207T120000", 43, "gpu-data-cache", True).endswith("gpu-data-cache_true")


# --- json_hash 相容 ---


def test_json_hash_matches_neurorsa_dataset_store() -> None:
    ds = pytest.importorskip("neurorsa.dataset_store")
    samples = [
        {"b": 1, "a": [1, 2, {"z": None, "y": True}]},
        "中文",
        [1, 2.5, "x"],
        {"learning-rate": 0.0003, "seed": 42},
    ]
    for value in samples:
        assert jh.json_hash(value) == ds.json_hash(value)
        assert jh.json_bytes(value) == ds.json_bytes(value)


def test_proposal_and_baseline_id_prefixes() -> None:
    pid = jh.proposal_id({"changed_key": "learning-rate", "after_value": 0.001})
    bid = jh.baseline_id({"kind": "standard", "hidden": 128})
    assert pid.startswith("prop-") and len(pid) == len("prop-") + 12
    assert bid.startswith("baseline-") and len(bid) == len("baseline-") + 12
    assert pid == pid  # 決定性


# --- lock ---


def test_lock_acquire_release(tmp_path: Path) -> None:
    lk = lockmod.FileLock(tmp_path / ".autoresearch.lock")
    assert not lk.held
    lk.acquire()
    assert lk.held
    lk.release()
    assert not lk.held


def test_lock_mutual_exclusion(tmp_path: Path) -> None:
    path = tmp_path / ".autoresearch.lock"
    a = lockmod.FileLock(path)
    b = lockmod.FileLock(path)
    a.acquire()
    with pytest.raises(lockmod.LockError):
        b.acquire()  # timeout=0 非阻塞，立即失敗
    a.release()
    b.acquire()  # 釋放後可取得
    b.release()


def test_lock_context_manager(tmp_path: Path) -> None:
    path = tmp_path / ".autoresearch.lock"
    with lockmod.FileLock(path):
        assert path.exists()
        with pytest.raises(lockmod.LockError):
            lockmod.FileLock(path).acquire()
    assert not path.exists()


# --- schema fixtures ---


def _valid_plan(**overrides: object) -> dict:
    plan = {
        "schema_version": 1,
        "trial_id": "20261207T120000Z_seed42_learning-rate_0.001",
        "proposal_id": "prop-9f2a1c7d3e4b",
        "baseline_id": "baseline-1a2b3c4d5e6f",
        "role": "candidate",
        "changed_key": "learning-rate",
        "before_value": 0.0003,
        "after_value": 0.001,
        "hypothesis": "learning-rate higher from 0.0003 to 0.001 improves primary_score within 600s",
        "seeds": [42, 43],
        "seed": 42,
        "gate_block": "A",
        "budget_seconds": 600,
        "setup_timeout_seconds": 1800,
        "stop_grace_seconds": 120,
        "kill_grace_seconds": 30,
        "dataset_manifest": "dataset/dataset_v3/manifest.json",
        "dataset_sha256": "ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12",
        "gate_pool": "evaluation/gate_pool_v1",
        "device": "cuda:0",
        "python_executable": ".venv-cuda/Scripts/python.exe",
        "course_output": "runs/autoresearch/trials/t1/course",
        "control_path": "runs/autoresearch/trials/t1/course/course.control",
        "course_args": ["-m", "neurorsa.cli", "course"],
        "created_at": "2026-12-07T12:00:00Z",
        "parent_trial_id": None,
        "confirmation_of_trial_id": None,
    }
    plan.update(overrides)
    return plan


def _valid_report(**overrides: object) -> dict:
    report = {
        "schema_version": 1,
        "trial_id": "20261207T120000Z_seed42_learning-rate_0.001",
        "role": "candidate",
        "status": "completed",
        "valid": True,
        "done_written": True,
        "plan_path": "runs/autoresearch/trials/t1/trial_plan.json",
        "course_dir": "runs/autoresearch/trials/t1/course",
        "control_path": "runs/autoresearch/trials/t1/course/course.control",
        "started_at": "2026-12-07T12:00:00Z",
        "training_started_at": "2026-12-07T12:00:30Z",
        "stopped_at": "2026-12-07T12:10:30Z",
        "ended_at": "2026-12-07T12:10:40Z",
        "wall_clock_seconds": 640.0,
        "setup_seconds": 30.0,
        "exit_code": 0,
        "termination": "normal",
        "control_written": True,
        "artifacts": {
            "course_plan": True, "progress": True, "validation": True, "gate": True,
            "course_report": True, "metrics": True, "control": True,
        },
        "dataset_sha256": "ab12" * 16,
        "baseline_dataset_sha256": "ab12" * 16,
        "primary_score": 0.182,
        "baseline_primary_score": 0.151,
        "delta_primary": 0.031,
        "gate_correct_rate": 0.0,
        "baseline_gate_correct_rate": 0.0,
        "gate_delta": 0.0,
        "gate_block": "A",
        "gate_summary": {"block": "A", "records": 3, "correct": 0, "total": 3, "correct_rate": 0.0},
        "validation_summary": {
            "records": 10, "exact_match_rate": 0.2, "verified_candidate_rate": 0.164,
            "last_step": 12345, "last_timestamp": "2026-12-07T12:10:00Z",
            "numeric_loss": 0.01, "classification_loss": 0.02,
        },
        "progress_summary": {
            "final_step": 12345, "samples_per_second": 210.5, "memory_peak_mib": 1024.0,
            "optimizer_updates": 12345, "device": "cuda:0",
        },
        "course_report_summary": {
            "final_step": 12345, "dataset_sha256": "ab12" * 16,
            "gate_correct_rate": 0.0, "weights_saved": False,
        },
        "metrics": {"optimizer_updates": 12345, "samples_per_second": 210.5, "memory_peak_mib": 1024.0, "device": "cuda:0"},
        "decision": {
            "improved": True, "promoted": False, "pending_confirmation": True,
            "reasons": ["all_seeds_above_epsilon"], "paired_deltas": {"42": 0.031},
            "gate_delta": 0.0, "tie_break": None,
        },
        "failure": None,
    }
    report.update(overrides)
    return report


def _valid_best(**overrides: object) -> dict:
    best = {
        "schema_version": 1,
        "baseline_id": "baseline-1a2b3c4d5e6f",
        "status": "confirmed",
        "created_at": "2026-12-01T00:00:00Z",
        "updated_at": "2026-12-07T12:00:00Z",
        "source_trial_id": "20261201T000000Z_seed42_learning-rate_0.0003",
        "config": {
            "kind": "standard", "hidden": 128, "heads": 4, "blocks": 2, "loops": 1,
            "learning-rate": 0.0003, "batch-size": 32, "accumulation-steps": 1,
            "precision": "fp32", "seed": 42, "stages": ["128", "512"],
            "gate-every": 250, "validation-every": 600, "eval-relations": 16,
            "gpu-data-cache": False, "cache-workers": 0,
        },
        "changed_key": None,
        "before_value": None,
        "after_value": None,
        "seeds": [42, 43],
        "seed_metrics": {
            "42": {
                "primary_score": 0.151, "gate_correct_rate": 0.0, "gate_block": "A",
                "dataset_sha256": "ab12" * 16, "source_trial_id": "t-base-42",
            },
        },
        "gate_block": "A",
        "dataset_manifest": "dataset/dataset_v3/manifest.json",
        "dataset_sha256": "ab12" * 16,
        "gate_pool": "evaluation/gate_pool_v1",
        "device": "cuda:0",
        "python_executable": ".venv-cuda/Scripts/python.exe",
        "budget_seconds": 600,
        "promotion_history": [],
    }
    best.update(overrides)
    return best


def _valid_pending(**overrides: object) -> dict:
    pending = {
        "schema_version": 1,
        "updated_at": "2026-12-07T12:00:00Z",
        "items": [
            {
                "candidate_trial_id": "20261207T120000Z_seed42_learning-rate_0.001",
                "proposal_id": "prop-9f2a1c7d3e4b",
                "changed_key": "learning-rate",
                "after_value": 0.001,
                "seeds": [42, 43],
                "dev_gate_block": "A",
                "required_confirmation_blocks": ["B"],
                "confirmation_trials": {},
                "status": "pending",
                "created_at": "2026-12-07T12:00:00Z",
                "updated_at": "2026-12-07T12:00:00Z",
                "reasons": ["all_seeds_above_epsilon"],
            },
        ],
    }
    pending.update(overrides)
    return pending


def _valid_done(**overrides: object) -> dict:
    done = {
        "schema_version": 1,
        "trial_id": "20261207T120000Z_seed42_learning-rate_0.001",
        "valid": True,
        "completed_at": "2026-12-07T12:10:00Z",
        "plan_sha256": "cd" * 32,
        "report_sha256": "ef" * 32,
        "artifacts_sha256": "ab" * 32,
        "dataset_sha256": "ab12" * 16,
    }
    done.update(overrides)
    return done


# --- schema valid ---


def test_schema_valid_fixtures() -> None:
    assert schema.validate_trial_plan(_valid_plan()) == []
    assert schema.validate_trial_report(_valid_report()) == []
    assert schema.validate_best_trial(_valid_best()) == []
    assert schema.validate_pending_promotions(_valid_pending()) == []
    assert schema.validate_done(_valid_done()) == []


def test_schema_valid_baseline_role_null_changed_key() -> None:
    plan = _valid_plan(role="baseline", changed_key=None, before_value=None, after_value=None, seeds=[42])
    assert schema.validate_trial_plan(plan) == []


def test_schema_valid_confirmation_links_candidate() -> None:
    plan = _valid_plan(role="confirmation", parent_trial_id="t-cand", confirmation_of_trial_id="t-cand",
                       gate_block="B", seeds=[42, 43])
    assert schema.validate_trial_plan(plan) == []


# --- schema invalid ---


def test_schema_plan_missing_required() -> None:
    plan = _valid_plan()
    del plan["hypothesis"]
    errors = schema.validate_trial_plan(plan)
    assert any("hypothesis" in e for e in errors)


def test_schema_plan_invalid_role_and_gate_block() -> None:
    assert schema.validate_trial_plan(_valid_plan(role="experiment")) != []
    assert schema.validate_trial_plan(_valid_plan(gate_block="E")) != []  # E 禁止用於調參


def test_schema_plan_candidate_single_seed_rejected() -> None:
    assert schema.validate_trial_plan(_valid_plan(seeds=[42])) != []


def test_schema_report_missing_artifact_field() -> None:
    report = _valid_report()
    del report["artifacts"]["gate"]
    assert schema.validate_trial_report(report) != []


def test_schema_report_invalid_status_enum() -> None:
    assert schema.validate_trial_report(_valid_report(status="done")) != []


def test_schema_best_invalid_config_and_seed_metric() -> None:
    best = _valid_best()
    del best["config"]["heads"]
    assert schema.validate_best_trial(best) != []
    best2 = _valid_best()
    best2["seed_metrics"]["42"]["primary_score"] = "high"
    assert schema.validate_best_trial(best2) != []


def test_schema_pending_invalid_status() -> None:
    pending = _valid_pending()
    pending["items"][0]["status"] = "maybe"
    assert schema.validate_pending_promotions(pending) != []


def test_schema_done_missing_dataset_sha256() -> None:
    done = _valid_done()
    del done["dataset_sha256"]
    assert schema.validate_done(done) != []


def test_schema_load_and_validate_raises(tmp_path: Path) -> None:
    import json
    path = tmp_path / "trial_plan.json"
    path.write_text(json.dumps(_valid_plan()), encoding="utf-8")
    assert schema.load_and_validate(path, "trial_plan")["trial_id"]
    path.write_text(json.dumps(_valid_plan(role="nope")), encoding="utf-8")
    with pytest.raises(schema.SchemaError):
        schema.load_and_validate(path, "trial_plan")
