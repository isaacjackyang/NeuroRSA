"""LLMProposer 整合測試（架構書 §6.1：12 案例；§2.3／§6.3 G01–G02）。

真實 ProposalGate＋GridProposer＋LlmClient，只有 transport 是假的
（FakeUrlopen；no_network 禁連兜底）。history 事件寫入 tmp_path。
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

from helpers.fake_llm import FakeUrlopen, make_http_error, make_response  # noqa: E402
from autoresearch_core import proposal  # noqa: E402
from autoresearch_core.llm_client import LlmClient  # noqa: E402
from autoresearch_core.llm_gate import ProposalGate  # noqa: E402
from autoresearch_core.proposer_llm import LLMProposer, NullPolicy  # noqa: E402

pytestmark = pytest.mark.usefixtures("no_network")

BASELINE = "baseline-test000000"
OK_CONTENT = json.dumps(
    {"changed_key": "hidden", "after_value": 64,
     "hypothesis": "提高 hidden 至 64 以增強表徵能力，改善主要指標。"},
    ensure_ascii=False)
NULL_CONTENT = json.dumps(
    {"changed_key": None, "after_value": None,
     "hypothesis": "值域已充分探索，目前無值得嘗試的新提案。"}, ensure_ascii=False)
FORBIDDEN_CONTENT = json.dumps(
    {"changed_key": "seed", "after_value": 43, "hypothesis": "修改隨機種子。"},
    ensure_ascii=False)


def make_ctx(budget: int = 600) -> proposal.ProposalContext:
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
        budget_seconds=budget, dataset_sha256="d" * 64,
        gate_pool="evaluation/gate_pool_v1", device="cuda:1",
        python_executable="python", used_proposal_ids=set(),
    )


def make_setup(tmp_path: Path, *, null_policy: str = "fallback",
               prompt_trace: bool = False, budget: int = 600):
    ctx = make_ctx(budget=budget)
    dict_ctx = {
        "proposal_ctx": ctx,
        "ledger_path": tmp_path / "results.tsv",
        "history_path": tmp_path / "history.jsonl",
        "proposals_dir": tmp_path / "proposals",
        "prompts_dir": tmp_path / "prompts",
    }
    client = LlmClient(base_url="http://127.0.0.1:8081/v1", model_id="test-model")
    proposer = LLMProposer(client, ProposalGate(), proposal.GridProposer(),
                           model_id="test-model",
                           null_policy=NullPolicy(null_policy),
                           prompt_trace=prompt_trace)
    return proposer, dict_ctx


def read_history(tmp_path: Path) -> list[dict]:
    path = tmp_path / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def test_happy_path_accepts_llm_proposal(tmp_path):
    proposer, ctx = make_setup(tmp_path)
    with FakeUrlopen([make_response(OK_CONTENT)]) as fake:
        result = proposer.propose(ctx)
    assert result is not None
    assert result.proposal_source == "llm:test-model"
    assert result.changed_key == "hidden" and result.after_value == 64
    assert fake.call_count == 1  # §6.3：urlopen 呼叫次數符合預期
    assert read_history(tmp_path) == []  # 成功無事件
    meta = proposer.last_source_meta
    assert meta["degraded"] is False
    assert meta["model_id"] == "test-model"
    assert len(meta["prompt_hash"]) == 12


def test_gate_reject_falls_back_to_grid(tmp_path):
    proposer, ctx = make_setup(tmp_path)
    with FakeUrlopen([make_response(FORBIDDEN_CONTENT)]):
        result = proposer.propose(ctx)
    assert result is not None
    assert result.proposal_source == "v1_grid"  # 降級 grid 執行
    assert result.notes.get("degraded") is True
    assert result.notes.get("degrade_reason") == "forbidden_key"
    events = read_history(tmp_path)
    assert len(events) == 1
    event = events[0]
    assert event["event"] == "proposer_fallback"
    assert event["reason_code"] == "forbidden_key"
    assert event["source_attempt"] == "llm:test-model"
    assert event["executed_source"] == "v1_grid"
    assert event["model_id"] == "test-model"
    assert len(event["prompt_hash"]) == 12


def test_null_policy_skip_returns_none(tmp_path):
    proposer, ctx = make_setup(tmp_path, null_policy="skip")
    with FakeUrlopen([make_response(NULL_CONTENT)]):
        result = proposer.propose(ctx)
    assert result is None
    events = read_history(tmp_path)
    assert len(events) == 1
    assert events[0]["event"] == "proposer_abstain"
    assert events[0]["reason_code"] == "null_proposal"


def test_null_policy_fallback_default(tmp_path):
    proposer, ctx = make_setup(tmp_path)  # 預設 fallback
    with FakeUrlopen([make_response(NULL_CONTENT)]):
        result = proposer.propose(ctx)
    assert result is not None and result.proposal_source == "v1_grid"
    events = read_history(tmp_path)
    assert events[0]["event"] == "proposer_fallback"
    assert events[0]["reason_code"] == "null_proposal"


def test_http_error_fallback(tmp_path):
    proposer, ctx = make_setup(tmp_path)
    with FakeUrlopen([make_http_error(500)]):
        result = proposer.propose(ctx)
    assert result.proposal_source == "v1_grid"
    assert read_history(tmp_path)[0]["reason_code"] == "http_error"


def test_timeout_fallback(tmp_path):
    proposer, ctx = make_setup(tmp_path)
    with FakeUrlopen([TimeoutError("slow endpoint")]):
        result = proposer.propose(ctx)
    assert result.proposal_source == "v1_grid"
    assert read_history(tmp_path)[0]["reason_code"] == "timeout"


def test_finish_length_fallback(tmp_path):
    # C20：finish_reason=length 一律判失敗，即使前綴可解析亦不補齊
    truncated = '{"changed_key": "hidden", "after_val'
    with FakeUrlopen([make_response(truncated, finish_reason="length")]):
        proposer, ctx = make_setup(tmp_path)
        result = proposer.propose(ctx)
    assert result.proposal_source == "v1_grid"
    assert read_history(tmp_path)[0]["reason_code"] == "max_tokens_truncated"


def test_unexpected_exception_degrades(tmp_path):
    # I5：未預期例外不得逃進主迴路，一律降級
    class BrokenClient:
        def chat(self, *args, **kwargs):
            raise RuntimeError("boom")

    proposer, ctx = make_setup(tmp_path)
    proposer.client = BrokenClient()
    result = proposer.propose(ctx)
    assert result.proposal_source == "v1_grid"
    assert read_history(tmp_path)[0]["reason_code"] == "internal_error"


def test_budget_skip_no_call(tmp_path):
    # G01：剩餘 budget 不足 → 不發呼叫；budget_skip 不入降級率分母
    proposer, ctx = make_setup(tmp_path, budget=0)
    with FakeUrlopen([make_response(OK_CONTENT)]) as fake:
        result = proposer.propose(ctx)
    assert fake.call_count == 0
    assert result.proposal_source == "v1_grid"
    assert read_history(tmp_path)[0]["reason_code"] == "budget_skip"


def test_prompt_trace_writes_file(tmp_path):
    proposer, ctx = make_setup(tmp_path, prompt_trace=True)
    with FakeUrlopen([make_response(OK_CONTENT)]):
        proposer.propose(ctx)
    trace_files = list((tmp_path / "prompts").glob("cycle_*.txt"))
    assert len(trace_files) == 1
    text = trace_files[0].read_text(encoding="utf-8")
    assert "=== SYSTEM ===" in text and "=== USER ===" in text


def test_accept_meta_fields(tmp_path):
    proposer, ctx = make_setup(tmp_path)
    usage = {"prompt_tokens": 100, "completion_tokens": 20}
    with FakeUrlopen([make_response(OK_CONTENT, usage=usage)]):
        proposer.propose(ctx)
    meta = proposer.last_source_meta
    assert meta["proposer"] == "llm"
    assert meta["tokens_in"] == 100 and meta["tokens_out"] == 20
    assert isinstance(meta["latency_ms"], float)
    assert meta["cycle_index"] == 1  # 空磁盤狀態 → 第 1 輪
    assert meta["executed_source"] == "llm:test-model"


def test_consecutive_failures_counter(tmp_path):
    # C19 斷路器計數：連續失敗 +1，成功歸零
    proposer, ctx = make_setup(tmp_path)
    with FakeUrlopen([make_http_error(500)]):
        proposer.propose(ctx)
    with FakeUrlopen([make_http_error(500)]):
        proposer.propose(ctx)
    assert proposer.consecutive_failures == 2
    with FakeUrlopen([make_response(OK_CONTENT)]):
        proposer.propose(ctx)
    assert proposer.consecutive_failures == 0