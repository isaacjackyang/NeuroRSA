"""schema proposal_source 驗證測試（任務規格正則＋向後相容；§1.3）。

任務規格：proposal_source 由僅准 "grid" 放寬為
^(?:grid|llm:[A-Za-z0-9][A-Za-z0-9._-]{0,63})$
向後相容：舊提案檔（無 source_meta、source="v1_grid"）必須仍可解析——
既有 GridProposer.source 實值是 "v1_grid"，grid 零副作用 → 驗證端收錄 legacy 值。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from autoresearch_core import schema  # noqa: E402

pytestmark = pytest.mark.usefixtures("no_network")

# 舊提案檔實錄形态（runs/autoresearch/proposals/prop-6a00cd889048.json 同款）：
# 無 source_meta、source="v1_grid"。
OLD_PROPOSAL = {
    "proposal_id": "prop-6a00cd889048",
    "proposal_source": "v1_grid",
    "changed_key": "learning-rate",
    "before_value": 0.0003,
    "after_value": 0.0001,
    "seeds": [42, 43],
    "hypothesis": "learning-rate lower from 0.0003 to 0.0001 improves primary_score",
    "expected_effect": "lower learning-rate may stabilise training",
    "notes": {"gate_block": "A", "budget_seconds": 600, "dataset_sha256": "abc"},
    "baseline_id": "baseline-9c98a16f9bb2",
    "created_at": "2026-12-08T00:00:00+00:00",
}


def test_legacy_sources_valid():
    assert schema.validate_proposal_source("grid")
    # 向後相容：GridProposer.source 實值（舊提案檔全是用這個）
    assert schema.validate_proposal_source("v1_grid")


def test_llm_sources_valid():
    assert schema.validate_proposal_source("llm:Qwen4-35B-A3B")
    assert schema.validate_proposal_source("llm:Model-1.2_beta-x")
    assert schema.validate_proposal_source("llm:A" + "b" * 63)  # 總長 64 上限


def test_invalid_sources():
    # 正則 llm:[A-Za-z0-9][A-Za-z0-9._-]{0,63}：冒號後最多 1+63=64 字元
    for bad in ("llm:", "llm:-x", "llm:" + "a" * 65, "llm:a b", "llm:a/b",
                "llm:_x", "grid2", "", "llm:x_y z"):
        assert not schema.validate_proposal_source(bad), bad
    assert not schema.validate_proposal_source(None)
    assert not schema.validate_proposal_source(42)


def test_model_id_64_char_boundary():
    # 边界：冒號後恰 64 字元合法、65 字元不合法
    assert schema.validate_proposal_source("llm:" + "a" * 64)
    assert not schema.validate_proposal_source("llm:" + "a" * 65)


def test_regex_matches_task_spec():
    """實作正則與任務規格正則對 grid／llm 值一致（v1_grid 為 legacy 別收）。"""
    spec = re.compile(r"^(?:grid|llm:[A-Za-z0-9][A-Za-z0-9._-]{0,63})$")
    for value in ("grid", "llm:Qwen4-35B-A3B", "llm:a.b-c_d9"):
        assert spec.match(value) and schema.PROPOSAL_SOURCE_RE.match(value)
    for bad in ("llm:", "grid2", "llm:-x"):
        assert not spec.match(bad) and not schema.PROPOSAL_SOURCE_RE.match(bad)


def test_old_proposal_file_still_valid():
    """舊提案檔（無 source_meta）必須仍可解析。"""
    assert schema.validate("proposal", dict(OLD_PROPOSAL)) == []


def test_new_llm_proposal_with_source_meta_valid():
    proposal = dict(OLD_PROPOSAL)
    proposal.update({
        "proposal_source": "llm:test-model",
        "source_meta": {"proposer": "llm", "model_id": "test-model",
                        "prompt_hash": "abc123abc123"},
    })
    assert schema.validate("proposal", proposal) == []


def test_missing_required_key_reported():
    broken = dict(OLD_PROPOSAL)
    del broken["hypothesis"]
    errors = schema.validate("proposal", broken)
    assert any("hypothesis" in error for error in errors)


def test_extra_keys_tolerated():
    # C08：未知欄位 warn 級、不阻擋——proposal 本體仍可用
    proposal = dict(OLD_PROPOSAL)
    proposal["unknown_field"] = "x"
    assert schema.validate("proposal", proposal) == []


def test_proposal_kind_registered():
    assert "proposal" in schema._VALIDATORS