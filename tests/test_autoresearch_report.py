"""批次 2 測試：report（DONE 條件、原子寫、history）與 baseline（best/pending/seed metrics）。

純檔案操作，純 CPU。對應架構書 §4.7–§4.8、§6.6、§8.2 的 DONE 寫入條件測試。
"""
from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_core import baseline, report, schema  # noqa: E402

DATASET_SHA = "ab" * 32


# --- 共用構造 ---


def make_report(**overrides: object) -> dict:
    """§4.8 全部寫入條件成立的 trial_report 雛形。"""
    data: dict = {
        "status": "completed",
        "valid": True,
        "exit_code": 0,
        "termination": "normal",
        "dataset_sha256": DATASET_SHA,
        "primary_score": 0.18,
        "gate_summary": {"correct_rate": 0.0},
    }
    data.update(overrides)
    return data


def done_reasons(**kw: object) -> list[str]:
    return report.evaluate_done_conditions(
        kw.pop("report", make_report()),
        artifacts=kw.pop("artifacts", {"validation": True, "gate": True}),
        control_written_ok=kw.pop("control_written_ok", True),
        baseline_dataset_sha256=kw.pop("baseline_dataset_sha256", DATASET_SHA),
        weights_saved=kw.pop("weights_saved", False),
        forbidden_files=kw.pop("forbidden_files", ()),
    )


def make_best(**overrides: object) -> dict:
    """§4.5 best_trial.json 完整雛形（schema._BEST_FIELDS 所有必填欄位＋完整 config）。"""
    best: dict = {
        "schema_version": schema.SCHEMA_VERSION,
        "baseline_id": "baseline-1a2b3c4d5e6f",
        "status": "provisional",
        "created_at": "2026-12-07T12:00:00Z",
        "updated_at": "2026-12-07T12:00:00Z",
        "source_trial_id": "trial-base-42",
        "config": {
            "kind": "standard", "hidden": 128, "heads": 4, "blocks": 2, "loops": 1,
            "learning-rate": 0.0003, "batch-size": 32, "accumulation-steps": 1,
            "precision": "fp32", "seed": 42, "stages": ["128", "512"],
            "gate-every": 200, "validation-every": 100, "eval-relations": 16,
            "gpu-data-cache": False, "cache-workers": 0,
        },
        "changed_key": None,
        "before_value": None,
        "after_value": None,
        "seeds": [42, 43],
        "seed_metrics": {},
        "gate_block": "A",
        "dataset_manifest": "dataset/dataset_v3",
        "dataset_sha256": DATASET_SHA,
        "gate_pool": "evaluation/gate_pool_v1",
        "device": "cuda:0",
        "python_executable": ".venv-cuda/Scripts/python.exe",
        "budget_seconds": 600,
        "promotion_history": [],
    }
    best.update(overrides)
    return best


def make_pending(**overrides: object) -> dict:
    pending = baseline.empty_pending()
    pending["items"] = [
        baseline.make_pending_item(
            candidate_trial_id="trial-cand-1",
            proposal_id="prop-1",
            changed_key="hidden",
            after_value=256,
            seeds=[42, 43],
        )
    ]
    pending.update(overrides)
    return pending


def setup_done_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """建 trial_dir / course_dir / plan / report 檔案，供 write_done 使用。"""
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    course = tmp_path / "course"
    course.mkdir()
    plan = tmp_path / "plan.json"
    plan.write_text('{"plan": 1}', encoding="utf-8")
    rep = tmp_path / "report.json"
    rep.write_text('{"report": 1}', encoding="utf-8")
    return trial_dir, course, plan, rep


# --- §4.8 DONE 寫入條件（evaluate_done_conditions） ---


def test_done_conditions_all_met_returns_empty() -> None:
    assert done_reasons() == []


def test_status_not_completed_blocks_done() -> None:
    reasons = done_reasons(report=make_report(status="running"))
    assert "status_not_completed" in reasons


def test_report_not_valid_blocks_done() -> None:
    reasons = done_reasons(report=make_report(valid=False))
    assert "report_not_valid" in reasons


def test_missing_artifacts_blocks_done() -> None:
    reasons = done_reasons(artifacts={"validation": True, "gate": False, "progress": False})
    assert "missing_artifacts:gate" in reasons
    assert "missing_artifacts:progress" in reasons
    assert not any(r.startswith("missing_artifacts:validation") for r in reasons)


def test_control_not_written_blocks_done() -> None:
    assert "control_not_written" in done_reasons(control_written_ok=False)


def test_nonzero_exit_blocks_done() -> None:
    reasons = done_reasons(report=make_report(exit_code=1))
    assert "nonzero_exit" in reasons


def test_abnormal_termination_blocks_done() -> None:
    reasons = done_reasons(report=make_report(termination="timeout"))
    assert any(r.startswith("termination_") for r in reasons)


def test_dataset_mismatch_blocks_done() -> None:
    reasons = done_reasons(report=make_report(dataset_sha256="cd" * 32))
    assert "dataset_sha256_mismatch" in reasons


def test_primary_score_none_blocks_done() -> None:
    reasons = done_reasons(report=make_report(primary_score=None))
    assert "primary_score_unavailable" in reasons


def test_gate_summary_missing_blocks_done() -> None:
    reasons = done_reasons(report=make_report(gate_summary=None))
    assert "gate_summary_missing" in reasons


def test_weights_saved_blocks_done() -> None:
    assert "weights_saved" in done_reasons(weights_saved=True)


def test_forbidden_files_block_done() -> None:
    # §4.8 禁止寫入條件：course 目錄出現權重檔等禁檔即擋
    reasons = done_reasons(forbidden_files=("model.pt",))
    assert "weights_saved" in reasons


def test_done_written_only_when_all_conditions_met(tmp_path: Path) -> None:
    # 齊備：evaluate 回空列表 → write_done 成功寫出 DONE
    trial_dir, course, plan, rep = setup_done_files(tmp_path)
    assert done_reasons() == []
    done_path = report.write_done(
        trial_dir,
        trial_id="trial-1",
        plan_path=plan,
        report_path=rep,
        course_dir=course,
        dataset_sha256=DATASET_SHA,
    )
    assert done_path.is_file()
    done = json.loads(done_path.read_text(encoding="utf-8"))
    assert done["trial_id"] == "trial-1"
    assert done["valid"] is True
    assert done["dataset_sha256"] == DATASET_SHA
    assert done["plan_sha256"] == sha256(plan.read_bytes()).hexdigest()
    assert done["report_sha256"] == sha256(rep.read_bytes()).hexdigest()

    # 缺件：evaluate 有 reasons → 呼叫端不寫 DONE，DONE 檔不存在
    reasons = done_reasons(artifacts={"validation": False})
    assert reasons != []
    assert not (trial_dir / "DONE.json").exists()


def test_write_done_hashes_present_artifacts(tmp_path: Path) -> None:
    trial_dir, course, plan, rep = setup_done_files(tmp_path)
    artifact = course / "validation.jsonl"
    artifact.write_text("{}\n", encoding="utf-8")
    done_path = report.write_done(
        trial_dir,
        trial_id="trial-2",
        plan_path=plan,
        report_path=rep,
        course_dir=course,
        dataset_sha256=DATASET_SHA,
    )
    done = json.loads(done_path.read_text(encoding="utf-8"))
    # artifacts_sha256 為 json_hash；存在的產物其 sha256 應可還原驗證
    assert isinstance(done["artifacts_sha256"], str)
    assert done["artifacts_sha256"] != ""


# --- 原子寫（temp + os.replace） ---


def test_write_json_atomic_creates_and_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "out" / "data.json"
    report.write_json_atomic(path, {"v": 1})
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": 1}
    report.write_json_atomic(path, {"v": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": 2}


def test_write_json_atomic_no_tmp_leftover(tmp_path: Path) -> None:
    path = tmp_path / "out" / "data.json"
    report.write_json_atomic(path, {"v": 1})
    assert not (tmp_path / "out" / "data.json.tmp").exists()
    assert list((tmp_path / "out").iterdir()) == [path]


def test_write_trial_report_invalid_raises(tmp_path: Path) -> None:
    # schema 驗證失敗須 raise SchemaError（exit code 10），不寫檔
    import pytest

    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    with pytest.raises(schema.SchemaError):
        report.write_trial_report(trial_dir, {})
    assert not (trial_dir / "trial_report.json").exists()


# --- §4.7 history.jsonl ---


def test_make_history_event_fields() -> None:
    event = report.make_history_event(
        event="trial_completed",
        trial_id="trial-1",
        role="candidate",
        status="completed",
        valid=True,
        decision="improved",
        primary_score=0.18,
        baseline_primary_score=0.15,
        delta_primary=0.03,
        gate_correct_rate=0.0,
        gate_delta=0.0,
        reasons=["all_seeds_positive"],
    )
    assert event["event"] == "trial_completed"
    assert event["trial_id"] == "trial-1"
    assert event["delta_primary"] == 0.03
    assert event["reasons"] == ["all_seeds_positive"]
    assert "timestamp" in event


def test_append_history_creates_file(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "history.jsonl"
    event = report.make_history_event(
        "trial_completed", "t-1", "candidate", "completed", True, None, 0.1, 0.1, 0.0, 0.0, 0.0, []
    )
    report.append_history(path, event)
    assert path.is_file()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["trial_id"] == "t-1"


def test_append_history_appends_in_order(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    for i in range(3):
        event = report.make_history_event(
            "trial_completed", f"t-{i}", "candidate", "completed", True, None,
            0.1, 0.1, 0.0, 0.0, 0.0, [],
        )
        report.append_history(path, event)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert [json.loads(line)["trial_id"] for line in lines] == ["t-0", "t-1", "t-2"]


def test_append_history_atomic_no_tmp_leftover(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    event = report.make_history_event(
        "trial_completed", "t-1", "candidate", "completed", True, None,
        0.1, 0.1, 0.0, 0.0, 0.0, [],
    )
    report.append_history(path, event)
    assert not (tmp_path / "history.jsonl.tmp").exists()


# --- baseline：best_trial.json（§4.5） ---


def test_load_best_trial_missing_returns_none(tmp_path: Path) -> None:
    assert baseline.load_best_trial(tmp_path / "best_trial.json") is None


def test_save_load_best_trial_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "best_trial.json"
    best = make_best()
    baseline.set_seed_metric(
        best, 42, baseline.make_seed_metric(0.15, 0.0, "A", DATASET_SHA, "trial-base-42")
    )
    baseline.save_best_trial(path, best)
    loaded = baseline.load_best_trial(path)
    assert loaded is not None
    assert loaded["baseline_id"] == best["baseline_id"]
    assert loaded["seed_metrics"]["42"]["primary_score"] == 0.15
    assert not (tmp_path / "best_trial.json.tmp").exists()


def test_save_best_trial_invalid_raises(tmp_path: Path) -> None:
    import pytest

    path = tmp_path / "best_trial.json"
    with pytest.raises(schema.SchemaError):
        baseline.save_best_trial(path, {"schema_version": "bogus-version"})
    assert not path.exists()


def test_seed_metric_helpers(tmp_path: Path) -> None:
    best = make_best()
    metric = baseline.make_seed_metric(0.15, 0.07, "A", DATASET_SHA, "trial-base-42")
    baseline.set_seed_metric(best, 42, metric)
    assert baseline.get_seed_metric(best, 42) == metric
    assert baseline.get_seed_metric(best, 43) is None  # 缺 seed 回 None（§6.4 配對鍵）
    # 鍵以字串儲存（JSON 限制）
    assert "42" in best["seed_metrics"]


def test_make_promotion_history_entry_fields() -> None:
    entry = baseline.make_promotion_history_entry(
        trial_id="trial-cand-1",
        changed_key="hidden",
        after_value=256,
        from_baseline_id="baseline-111111111111",
        to_baseline_id="baseline-222222222222",
        reasons=["block_B_gate_no_regression"],
    )
    assert entry["trial_id"] == "trial-cand-1"
    assert entry["changed_key"] == "hidden"
    assert entry["after_value"] == 256
    assert "timestamp" in entry


# --- baseline：pending_promotions.json（§4.6） ---


def test_load_pending_missing_returns_empty(tmp_path: Path) -> None:
    pending = baseline.load_pending(tmp_path / "pending_promotions.json")
    assert pending["items"] == []
    assert pending["schema_version"] == schema.SCHEMA_VERSION


def test_save_load_pending_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "pending_promotions.json"
    pending = make_pending()
    baseline.save_pending(path, pending)
    loaded = baseline.load_pending(path)
    assert len(loaded["items"]) == 1
    assert loaded["items"][0]["candidate_trial_id"] == "trial-cand-1"
    assert loaded["items"][0]["status"] == "pending"
    assert not (tmp_path / "pending_promotions.json.tmp").exists()


def test_save_pending_invalid_raises(tmp_path: Path) -> None:
    import pytest

    path = tmp_path / "pending_promotions.json"
    with pytest.raises(schema.SchemaError):
        baseline.save_pending(path, {"schema_version": schema.SCHEMA_VERSION, "items": "not-a-list"})
    assert not path.exists()


def test_make_pending_item_defaults() -> None:
    item = baseline.make_pending_item("trial-cand-1", "prop-1", "hidden", 256, [42, 43])
    assert item["status"] == "pending"  # §6.8 預設 pending
    assert item["dev_gate_block"] == "A"
    assert item["required_confirmation_blocks"] == ["B"]
    assert item["confirmation_trials"] == {}
    assert item["seeds"] == [42, 43]


def test_find_upsert_remove_pending_item() -> None:
    pending = make_pending()
    assert baseline.find_pending_item(pending, "trial-cand-1") is not None
    assert baseline.find_pending_item(pending, "trial-missing") is None

    # upsert 同 id → 取代；新 id → 新增
    replacement = baseline.make_pending_item("trial-cand-1", "prop-2", "blocks", 3, [42, 43])
    baseline.upsert_pending_item(pending, replacement)
    assert len(pending["items"]) == 1
    assert pending["items"][0]["proposal_id"] == "prop-2"

    new_item = baseline.make_pending_item("trial-cand-2", "prop-3", "loops", 2, [42, 43])
    baseline.upsert_pending_item(pending, new_item)
    assert len(pending["items"]) == 2

    baseline.remove_pending_item(pending, "trial-cand-1")
    assert baseline.find_pending_item(pending, "trial-cand-1") is None
    assert len(pending["items"]) == 1


def test_update_pending_status(tmp_path: Path) -> None:
    import pytest

    pending = make_pending()
    baseline.update_pending_status(pending, "trial-cand-1", "confirmation_passed", ["ok"])
    item = baseline.find_pending_item(pending, "trial-cand-1")
    assert item is not None
    assert item["status"] == "confirmation_passed"
    assert item["reasons"] == ["ok"]

    with pytest.raises(KeyError):
        baseline.update_pending_status(pending, "trial-missing", "pending")


# --- §6.6 seed_consistency ---


def test_seed_consistency_improved() -> None:
    block = baseline.seed_consistency_block([42, 43], {42: 0.03, 43: 0.02}, "A", 0.01)
    assert block["direction"] == "improved"
    assert block["all_positive"] is True
    assert block["all_above_epsilon"] is True
    assert abs(block["min_delta"] - 0.02) < 1e-9
    assert block["deltas"] == {"42": 0.03, "43": 0.02}
    assert block["confirmed"] is False


def test_seed_consistency_positive_below_epsilon() -> None:
    block = baseline.seed_consistency_block([42, 43], {42: 0.005, 43: 0.008}, "A", 0.01)
    assert block["direction"] == "improved"
    assert block["all_positive"] is True
    assert block["all_above_epsilon"] is False


def test_seed_consistency_regressed() -> None:
    block = baseline.seed_consistency_block([42, 43], {42: -0.01, 43: -0.02}, "A", 0.01)
    assert block["direction"] == "regressed"
    assert block["all_positive"] is False
    assert abs(block["min_delta"] - (-0.02)) < 1e-9


def test_seed_consistency_neutral_mixed() -> None:
    block = baseline.seed_consistency_block([42, 43], {42: 0.02, 43: -0.01}, "A", 0.01)
    assert block["direction"] == "neutral"
    assert block["all_positive"] is False


def test_seed_consistency_confirmed_flag() -> None:
    block = baseline.seed_consistency_block(
        [42, 43], {42: 0.03, 43: 0.02}, "B", 0.01, confirmed=True
    )
    assert block["confirmed"] is True
    assert block["gate_block"] == "B"
