"""by_source 統計測試（架構書 §6.1 G02／G03；§7.3–§7.5）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_core import report  # noqa: E402

pytestmark = pytest.mark.usefixtures("no_network")


def test_classify_proposal_source():
    assert report.classify_proposal_source("grid") == "grid"
    assert report.classify_proposal_source("v1_grid") == "grid"  # grid 實值
    assert report.classify_proposal_source("llm:Qwen4-35B-A3B") == "llm"
    assert report.classify_proposal_source("nonsense") == "unknown"
    assert report.classify_proposal_source(None) == "unknown"
    assert report.classify_proposal_source("") == "unknown"


def test_by_source_mixed_run_g03():
    """G03：一次 run 內同時產生 grid 與 LLM trial → 各 source 有計數與統計。"""
    records = [
        {"source": "v1_grid", "delta_primary": 0.02, "failed": False},
        {"source": "v1_grid", "delta_primary": -0.01, "failed": False},
        {"source": "v1_grid", "delta_primary": None, "failed": True},
        {"source": "llm:test-model", "delta_primary": 0.03, "failed": False},
        {"source": "llm:test-model", "delta_primary": 0.01, "failed": False},
        {"source": "llm:test-model", "delta_primary": -0.02, "failed": True},
    ]
    summary = report.by_source_summary(records, model_id="test-model",
                                       prompt_hash="abc123abc123",
                                       latency_p95_ms=1200)
    assert summary["grid"]["trials"] == 3
    assert summary["grid"]["win_rate"] == 0.5  # 2 筆有 delta、1 勝
    assert summary["grid"]["fail"] == 1
    assert summary["grid"]["delta_primary_best"] == 0.02
    assert summary["llm"]["trials"] == 3
    assert summary["llm"]["win_rate"] == pytest.approx(2 / 3)
    assert summary["llm"]["delta_primary_mean"] == pytest.approx(0.02 / 3)
    assert summary["llm"]["delta_primary_best"] == 0.03
    assert summary["llm"]["model_id"] == "test-model"
    assert summary["llm"]["prompt_hash"] == "abc123abc123"
    assert summary["llm"]["latency_p95_ms"] == 1200
    assert summary["unmapped"] == 0


def test_win_rate_nan_and_zero_denominator():
    """§7.3：delta 缺值（None/NaN）不計入分子分母；分母 0 → win_rate="n/a"。"""
    records = [
        {"source": "grid", "delta_primary": float("nan"), "failed": False},
        {"source": "grid", "delta_primary": None, "failed": False},
    ]
    summary = report.by_source_summary(records)
    assert summary["grid"]["win_rate"] == "n/a"
    assert summary["grid"]["delta_primary_mean"] is None
    assert summary["grid"]["delta_primary_best"] is None
    assert summary["grid"]["trials"] == 2


def test_llm_block_always_present():
    """§7.5：無 LLM trial 時 llm 區塊仍須存在（trials=0、win_rate="n/a"）。"""
    summary = report.by_source_summary(
        [{"source": "grid", "delta_primary": 0.01, "failed": False}])
    llm = summary["llm"]
    assert llm["trials"] == 0 and llm["win_rate"] == "n/a"
    assert llm["degrade_rate"] is None
    assert llm["reason_code_hist"] == {}
    for field in ("degrade_rate", "reason_code_hist", "model_id",
                  "prompt_hash", "latency_p95_ms"):
        assert field in llm


def test_degrade_rate_g02():
    """G02：混合 20 輪（10 ok／10 降級）→ 降級率 0.5；budget_skip 不入分母。"""
    events = []
    for _ in range(10):
        events.append({"event": "proposer_fallback", "reason_code": "json_parse"})
        events.append({"event": "proposer_fallback", "reason_code": "budget_skip"})
    stats = report.degrade_stats(events, llm_trials=10)
    assert stats["degraded"] == 10  # budget_skip 不計
    assert stats["attempted"] == 20  # 10 降級＋10 ok
    assert stats["degrade_rate"] == 0.5
    # reason_code_hist 含全部代碼（觀測用）
    assert stats["reason_code_hist"]["budget_skip"] == 10
    assert stats["reason_code_hist"]["json_parse"] == 10


def test_degrade_rate_excludes_constraint_fail():
    """§7.4：constraint_fail 不計入降級率；分母 0 → None。"""
    events = [{"event": "proposer_fallback", "reason_code": "constraint_ok_fail"}] * 3
    stats = report.degrade_stats(events, llm_trials=0)
    assert stats["degraded"] == 0
    assert stats["degrade_rate"] is None
    assert stats["reason_code_hist"]["constraint_ok_fail"] == 3


def test_unmapped_records_counted():
    summary = report.by_source_summary([
        {"source": "weird", "delta_primary": 0.01, "failed": False},
        "not-a-dict",
    ])
    assert summary["unmapped"] == 2
    assert summary["grid"]["trials"] == 0
    assert summary["llm"]["trials"] == 0