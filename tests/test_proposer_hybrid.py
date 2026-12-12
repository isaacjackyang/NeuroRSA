"""HybridProposer 測試（架構書 §6.1：8 案例；§2.4）。

輪次指派純磁盤推導、冪等；grid 輪語意與 --proposer grid 完全一致（零事件）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT / "tools"), str(ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers.fake_llm import FakeUrlopen, make_response  # noqa: E402
from autoresearch_core import proposal  # noqa: E402
from autoresearch_core.llm_client import LlmClient  # noqa: E402
from autoresearch_core.llm_gate import ProposalGate  # noqa: E402
from autoresearch_core.proposer_hybrid import HybridProposer, resolve_cycle_index  # noqa: E402
from autoresearch_core.proposer_llm import LLMProposer  # noqa: E402

pytestmark = pytest.mark.usefixtures("no_network")

BASELINE = "baseline-test000000"
OK_CONTENT = json.dumps(
    {"changed_key": "hidden", "after_value": 64,
     "hypothesis": "提高 hidden 至 64 以增強表徵能力，改善主要指標。"},
    ensure_ascii=False)


def make_ctx() -> proposal.ProposalContext:
    return proposal.ProposalContext(
        baseline_id=BASELINE,
        baseline_config={
            "kind": "standard", "hidden": 48, "heads": 4, "blocks": 2, "loops": 1,
            "learning-rate": 0.0003, "batch-size": 64, "accumulation-steps": 1,
            "precision": "fp32", "seed": 42, "stages": ["128", "512"],
            "gate-every": 200, "validation-every": 200, "eval-relations": 8,
            "gpu-data-cache": False, "cache-workers": 8,
        },
        baseline_seeds=[42, 43], proposal_seed=17, gate_block="A",
        budget_seconds=600, dataset_sha256="d" * 64,
        gate_pool="evaluation/gate_pool_v1", device="cuda:1",
        python_executable="python", used_proposal_ids=set(),
    )


def make_hybrid(tmp_path: Path, *, llm_on_even: bool = True):
    grid = proposal.GridProposer()
    client = LlmClient(model_id="test-model")
    llm = LLMProposer(client, ProposalGate(), grid, model_id="test-model")
    proposer = HybridProposer(llm, grid, proposal_dir=tmp_path / "proposals",
                              llm_on_even=llm_on_even)
    ctx = {
        "proposal_ctx": make_ctx(),
        "ledger_path": tmp_path / "results.tsv",
        "history_path": tmp_path / "history.jsonl",
        "proposals_dir": tmp_path / "proposals",
        "prompts_dir": tmp_path / "prompts",
    }
    return proposer, ctx


def write_proposal_file(tmp_path: Path, name: str, baseline_id=BASELINE,
                        key: str = "hidden", value: int = 64) -> None:
    directory = tmp_path / "proposals"
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"proposal_id": name, "baseline_id": baseline_id,
               "changed_key": key, "after_value": value}
    (directory / f"{name}.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def read_history(tmp_path: Path) -> list[dict]:
    path = tmp_path / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


# --- resolve_cycle_index（純磁盤、冪等） ---

def test_resolve_clean_state(tmp_path):
    cycle, source = resolve_cycle_index(
        {"history_records": [], "baseline_id": BASELINE}, tmp_path / "proposals")
    assert cycle == 1 and source == "history"


def test_resolve_counts_proposal_files(tmp_path):
    for index in range(3):
        write_proposal_file(tmp_path, f"prop-{index:012x}")
    cycle, source = resolve_cycle_index(
        {"history_records": [], "baseline_id": BASELINE}, tmp_path / "proposals")
    assert cycle == 4
    assert source == "proposals"  # 與 history（0 個 cycle_start）不一致 → 以 proposals 為準


def test_resolve_baseline_filter(tmp_path):
    write_proposal_file(tmp_path, "prop-aaaaaaaaaaaa", BASELINE)
    write_proposal_file(tmp_path, "prop-bbbbbbbbbbbb", "baseline-other")  # 不同 baseline 不計
    cycle, _source = resolve_cycle_index(
        {"history_records": [], "baseline_id": BASELINE}, tmp_path / "proposals")
    assert cycle == 2


def test_resolve_idempotent(tmp_path):
    write_proposal_file(tmp_path, "prop-cccccccccccc")
    first = resolve_cycle_index({"history_records": [], "baseline_id": BASELINE},
                                tmp_path / "proposals")
    second = resolve_cycle_index({"history_records": [], "baseline_id": BASELINE},
                                 tmp_path / "proposals")
    assert first == second  # 同磁盤狀態两次推導一致（跨 process 冪等）


# --- 路由（llm_on_even=True＋1-based → 第一輪奇數走 grid） ---

def test_routing_cycle1_is_grid(tmp_path):
    proposer, ctx = make_hybrid(tmp_path)
    with FakeUrlopen([make_response(OK_CONTENT)]) as fake:
        result = proposer.propose(ctx)
    assert fake.call_count == 0  # grid 輪：不打 LLM
    assert result.proposal_source == "v1_grid"
    assert read_history(tmp_path) == []  # grid 輪零事件（§5.3③）
    assert proposer.last_source_meta is None


def test_routing_cycle2_is_llm(tmp_path):
    proposer, ctx = make_hybrid(tmp_path)
    # 1 個提案 → 第 2 輪；鍵值刻意與 OK_CONTENT 不同，避免 #13 duplicate_pair
    write_proposal_file(tmp_path, "prop-111111111111", key="blocks", value=3)
    with FakeUrlopen([make_response(OK_CONTENT)]) as fake:
        result = proposer.propose(ctx)
    assert fake.call_count == 1
    assert result.proposal_source == "llm:test-model"


def test_llm_on_even_false_flips_routing(tmp_path):
    proposer, ctx = make_hybrid(tmp_path, llm_on_even=False)
    # 第 1 輪（奇數）→ LLM 輪
    with FakeUrlopen([make_response(OK_CONTENT)]) as fake:
        result = proposer.propose(ctx)
    assert fake.call_count == 1
    assert result.proposal_source == "llm:test-model"


def test_duplicate_pair_detected_across_rounds(tmp_path):
    # C13 跨輪：llm 提案落盤後，第二輪相同提案 → duplicate_pair 降級
    proposer, ctx = make_hybrid(tmp_path, llm_on_even=False)
    with FakeUrlopen([make_response(OK_CONTENT)]):
        first = proposer.propose(ctx)
    assert first.proposal_source == "llm:test-model"
    # 模擬 cycle_candidate 落盤
    write_proposal_file(tmp_path, first.proposal_id, key=first.changed_key,
                        value=first.after_value)
    with FakeUrlopen([make_response(OK_CONTENT)]):
        second = proposer.propose(ctx)  # ctx 已快取 cycle_index → 仍 LLM 輪
    assert second.proposal_source == "v1_grid"  # duplicate_pair 降級
    events = read_history(tmp_path)
    assert any(event["event"] == "proposer_fallback"
               and event["reason_code"] == "duplicate_pair" for event in events)