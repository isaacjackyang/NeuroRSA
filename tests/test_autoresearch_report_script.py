"""autoresearch 早報腳本測試：tmp_path 造假帳本，斷言計數、promoted、異常 block 警告、空狀態。

純檔案操作、純 CPU、純 stdlib（不 import torch/neurorsa，也不 import runner）。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_report import (  # noqa: E402
    LEDGER_COLUMNS,
    REPORT_FILENAME,
    build_report_data,
    render_text,
)


# --- fixture 構造 ---------------------------------------------------------------


def write_ledger(path: Path, rows: list[list[str]]) -> None:
    lines = ["\t".join(LEDGER_COLUMNS)]
    lines.extend("\t".join(row) for row in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ledger_row(trial_id: str, *, role: str = "candidate", status: str = "completed",
               gate_block: str = "A", decision: str = "rejected",
               delta: str = "", primary: str = "", baseline_primary: str = "",
               sps: str = "", updates: str = "",
               created_at: str = "2026-12-08T08:00:00Z") -> list[str]:
    return [trial_id, created_at, role, "None", "None", "42", gate_block, status,
            primary, baseline_primary, delta, "0.5", "", sps, updates, "0", "cuda:1",
            decision, f"runs\\autoresearch\\trials\\{trial_id}\\course"]


def write_history(path: Path, events: list[dict]) -> None:
    path.write_text("".join(json.dumps(event, ensure_ascii=False) + "\n"
                            for event in events), encoding="utf-8")


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    """一組完整假帳本：2 baseline＋1 candidate（promoted）＋1 timeout 失敗＋E block 警告。"""
    root = tmp_path / "runs" / "autoresearch"
    root.mkdir(parents=True)
    write_ledger(root / "results.tsv", [
        ledger_row("t_base42", role="baseline", decision="baseline",
                   sps="1000.0", updates="200"),
        ledger_row("t_base43", role="baseline", decision="baseline",
                   sps="1200.0", updates="240"),
        ledger_row("t_cand_win", role="candidate", decision="promoted",
                   delta="0.0500", primary="0.1800", baseline_primary="0.1300",
                   sps="1100.0", updates="220"),
        ledger_row("t_cand_lose", role="candidate", decision="rejected",
                   delta="-0.0200", primary="0.1100", baseline_primary="0.1300",
                   sps="900.0", updates="180"),
        ledger_row("t_timeout", role="candidate", status="timeout", gate_block="E",
                   decision="rejected", sps="0.0", updates="0"),
    ])
    write_history(root / "history.jsonl", [
        {"event": "baseline_recorded", "timestamp": "2026-12-08T08:08:57Z",
         "trial_id": "t_base42", "role": "baseline", "status": "completed",
         "valid": True, "decision": None, "reasons": []},
        {"event": "promoted", "timestamp": "2026-12-08T09:00:00Z",
         "trial_id": "t_cand_win", "role": "candidate", "status": "completed",
         "valid": True, "decision": "promoted",
         "reasons": ["gate_no_regression", "all_seeds_positive"]},
        {"event": "invalid_trial", "timestamp": "2026-12-08T09:10:00Z",
         "trial_id": "t_timeout", "role": "candidate", "status": "timeout",
         "valid": False, "decision": "rejected", "reasons": ["termination_timeout"]},
    ])
    (root / "best_trial.json").write_text(json.dumps({
        "schema_version": 1,
        "baseline_id": "baseline-abc123",
        "status": "confirmed",
        "config": {"stages": ["128", "512"], "hidden": 48, "learning-rate": 0.0003,
                   "batch-size": 64},
        "seed_metrics": {"42": {"primary_score": 0.13, "gate_correct_rate": 0.5,
                                "gate_block": "A"}},
        "promotion_history": [
            {"timestamp": "2026-12-08T09:00:00Z", "trial_id": "t_cand_win",
             "changed_key": "learning-rate", "before_value": 0.0001,
             "after_value": 0.0003, "reasons": ["all_seeds_positive"]},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    (root / "pending_promotions.json").write_text(json.dumps({
        "schema_version": 1,
        "items": [{
            "candidate_trial_id": "t_cand_lose", "proposal_id": "p1",
            "changed_key": "hidden", "after_value": 64, "status": "pending",
            "reasons": ["seed_negative_delta:43:-0.0200<0"],
        }],
    }, ensure_ascii=False), encoding="utf-8")
    return root


# --- 測試 -----------------------------------------------------------------------


def test_counts_and_sections(fake_root: Path) -> None:
    data = build_report_data(fake_root)
    assert data["trials"]["total"] == 5
    assert data["trials"]["by_role_status"]["baseline"] == {"completed": 2}
    # candidate：completed 2（win＋lose）、timeout 1
    assert data["trials"]["by_role_status"]["candidate"] == {
        "completed": 2, "timeout": 1}
    assert data["window"]["events"] == 3
    assert data["window"]["first"].startswith("2026-12-08T08:08:57")
    assert data["window"]["last"].startswith("2026-12-08T09:10:00")

    text = render_text(data)
    assert "【跑動時間窗】" in text
    assert "【Trial 統計】" in text
    assert "【目前 baseline】" in text
    assert "【Pending 項】" in text
    assert "【成本地板】" in text
    assert "【失敗分類】" in text
    assert "【Gate block 稽核】" in text
    # baseline 重點與 promotion_history before→after
    assert "baseline-abc123" in text
    assert "learning-rate：0.0001→0.0003" in text
    # pending 項欄位
    assert "changed_key=hidden" in text
    assert "status=pending" in text
    assert "seed_negative_delta:43:-0.0200<0" in text
    # 成本地板：completed 的 sps 中位數 (1000,1200,1100,900) → 1050.0
    assert "1050.0000" in text
    # top5 依 delta 排序，第一名是 win
    top_ids = [item["trial_id"] for item in data["top5"]]
    assert top_ids[0] == "t_cand_win"
    assert "t_cand_win" in text


def test_promoted_list_appears(fake_root: Path) -> None:
    data = build_report_data(fake_root)
    assert [item["trial_id"] for item in data["promoted"]] == ["t_cand_win"]
    text = render_text(data)
    assert "【Promoted 清單】" in text
    assert "t_cand_win" in text.split("【Promoted 清單】")[1]


def test_abnormal_gate_block_warning(fake_root: Path) -> None:
    data = build_report_data(fake_root)
    audit = data["gate_block_audit"]
    assert audit["warnings"], "E block 必須产生警告"
    joined = "\n".join(audit["warnings"])
    assert "gate_block=E" in joined
    assert "t_timeout" in joined
    text = render_text(data)
    assert "gate_block=E" in text
    # 確認輪不在 B 的警告：fake 帳本沒有 confirmation role，不應誤報
    assert "確認輪出現在" not in text


def test_confirmation_wrong_block_warning(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    write_ledger(root / "results.tsv", [
        ledger_row("t_confirm_bad", role="confirmation", gate_block="C",
                   decision="promoted"),
    ])
    data = build_report_data(root)
    joined = "\n".join(data["gate_block_audit"]["warnings"])
    assert "確認輪出現在" in joined
    assert "t_confirm_bad" in joined


def test_empty_state_does_not_crash(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    data = build_report_data(root)
    text = render_text(data)
    assert data["trials"]["total"] == 0
    assert data["baseline"] is None
    assert data["pending"] == []
    assert data["top5"] == []
    assert data["promoted"] == []
    assert "空狀態" in text
    assert "（無）" in text or "（尚無" in text


def test_since_filter(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    write_ledger(root / "results.tsv", [
        ledger_row("t_old", created_at="2026-12-01T00:00:00Z"),
        ledger_row("t_new", created_at="2026-12-08T00:00:00Z"),
    ])
    write_history(root / "history.jsonl", [
        {"event": "x", "timestamp": "2026-12-01T00:00:00Z", "trial_id": "t_old",
         "reasons": []},
        {"event": "x", "timestamp": "2026-12-08T00:00:00Z", "trial_id": "t_new",
         "reasons": []},
    ])
    data = build_report_data(root, since="2026-12-05T00:00:00Z",
                             since_dt=datetime.fromisoformat("2026-12-05T00:00:00+00:00"))
    assert data["trials"]["total"] == 1
    assert data["window"]["events"] == 1
    assert data["window"]["first"].startswith("2026-12-08")


def test_report_file_written_atomically(fake_root: Path) -> None:
    """日報寫入 <root>/daily_report_latest.md（唯一允許新增/覆蓋的目標檔）。"""
    from autoresearch_report import atomic_write_text
    text = render_text(build_report_data(fake_root))
    target = fake_root / REPORT_FILENAME
    assert REPORT_FILENAME == "daily_report_latest.md"
    # 模擬 main 的寫入路徑（不呼叫 CLI）
    atomic_write_text(target, text)
    assert target.is_file()
    assert target.read_text(encoding="utf-8") == text
    assert not target.with_name(target.name + ".tmp").exists()