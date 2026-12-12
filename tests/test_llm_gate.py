"""守門測試（架構書 §6.1：22 案例；§4／§6.3 C01–C18）。

守門為純函數：不寫檔、不打網路、不讀評測面。白名單唯一來源＝proposal.DOMAINS；
constraint 檢查複用 proposal.constraint_ok（§4.1 #12）。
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

from _llm_fake import load_fixture  # noqa: E402
from autoresearch_core import json_hash as jh, proposal  # noqa: E402
from autoresearch_core.llm_gate import ProposalGate  # noqa: E402

pytestmark = pytest.mark.usefixtures("no_network")

BASELINE = "baseline-test000000"


def make_ctx(**overrides) -> proposal.ProposalContext:
    config = {
        "kind": "standard", "hidden": 48, "heads": 4, "blocks": 2, "loops": 1,
        "learning-rate": 0.0003, "batch-size": 64, "accumulation-steps": 1,
        "precision": "fp32", "seed": 42, "stages": ["128", "512"],
        "gate-every": 200, "validation-every": 200, "eval-relations": 8,
        "gpu-data-cache": False, "cache-workers": 8,
    }
    config.update(overrides)
    return proposal.ProposalContext(
        baseline_id=BASELINE, baseline_config=config,
        baseline_seeds=[42, 43], proposal_seed=17, gate_block="A",
        budget_seconds=600, dataset_sha256="d" * 64,
        gate_pool="evaluation/gate_pool_v1", device="cuda:1",
        python_executable="python", used_proposal_ids=set(),
    )


def evaluate(content, *, ctx=None, tried_pairs=(), gate=None):
    gate = gate or ProposalGate()
    return gate.evaluate(content, {"proposal_ctx": ctx or make_ctx()},
                         tried_pairs=set(tried_pairs))


def proposal_content(key, value, hypothesis="提高以改善主要指標。"):
    return json.dumps({"changed_key": key, "after_value": value,
                       "hypothesis": hypothesis}, ensure_ascii=False)


# --- C01–C03：合法提案 ---

def test_c01_ok_plain():
    result = evaluate(load_fixture("ok_single")["content"])
    assert result.ok and result.reason_code is None
    assert result.proposal is not None
    assert result.proposal.changed_key == "hidden"
    assert result.proposal.after_value == 64
    assert result.proposal.before_value == 48  # 取自 ctx baseline
    assert result.proposal.seeds == [42, 43]
    assert result.proposal.proposal_source == "llm"  # 佔位；LLMProposer 會 replace


def test_c02_ok_markdown_fenced():
    result = evaluate(load_fixture("ok_markdown_fenced")["content"])
    assert result.ok and result.proposal.changed_key == "hidden"


def test_c03_ok_thinking_prefix():
    result = evaluate(load_fixture("ok_thinking_prefix")["content"])
    assert result.ok and result.proposal.changed_key == "blocks"
    assert result.proposal.after_value == 3


# --- C04–C05：解析失敗 ---

def test_c04_bad_json():
    result = evaluate(load_fixture("bad_json")["content"])
    assert not result.ok and result.reason_code == "json_parse"


def test_c05_no_json():
    result = evaluate(load_fixture("no_json")["content"])
    assert not result.ok and result.reason_code == "json_parse"


# --- C06–C09：形態／鍵集合 ---

def test_c06_multi_object():
    result = evaluate('{"changed_key": "hidden"} {}')
    assert not result.ok and result.reason_code == "multi_key_change"


def test_c07_multi_key_dotted():
    result = evaluate(load_fixture("multi_key_dotted")["content"])
    assert not result.ok and result.reason_code == "multi_key_change"


def test_c08_extra_keys():
    result = evaluate(load_fixture("extra_keys")["content"])
    assert not result.ok and result.reason_code == "schema_keys"
    assert "reason" in result.detail.get("extra", [])


def test_c09_missing_key():
    result = evaluate(load_fixture("missing_key")["content"])
    assert not result.ok and result.reason_code == "schema_keys"
    assert "hypothesis" in result.detail.get("missing", [])


# --- C10–C12：值域／約束 ---

def test_c10_key_not_in_domain():
    result = evaluate(load_fixture("key_not_in_domains")["content"])
    assert not result.ok and result.reason_code == "key_not_in_domain"


def test_c11_value_not_in_domain():
    result = evaluate(load_fixture("value_not_in_domain")["content"])
    assert not result.ok and result.reason_code == "value_not_in_domain"


def test_c12_constraint_fail():
    # hidden=512 在值域內，但 > 2*baseline(48)=96 → constraint_ok_fail
    result = evaluate(load_fixture("constraint_fail")["content"])
    assert not result.ok and result.reason_code == "constraint_ok_fail"


# --- C13：dedup ---

def test_c13_duplicate_pair():
    result = evaluate(load_fixture("duplicate_pair")["content"],
                      tried_pairs={("hidden", "64")})
    assert not result.ok and result.reason_code == "duplicate_pair"


# --- C14–C15：黑名單 ---

def test_c14_forbidden_seed():
    result = evaluate(load_fixture("forbidden_key_seed")["content"])
    assert not result.ok and result.reason_code == "forbidden_key"
    # seed 同時在 DOMAINS 白名單 → 黑名單優先＋warning（§4.3）
    assert "blacklist_in_domains" in result.warnings


def test_c15_forbidden_variants():
    # 此 fixture 是原始物件（variants 清單＋hypothesis），非 envelope → 讀原始檔
    from _llm_fake import FIXTURES_DIR
    raw = json.loads((FIXTURES_DIR / "forbidden_key_variants.json")
                     .read_text(encoding="utf-8"))
    for variant in raw["variants"]:
        result = evaluate(proposal_content(variant, 43, raw["hypothesis"]))
        assert not result.ok, variant
        assert result.reason_code == "forbidden_key", variant


# --- C16：null 提案 ---

def test_c16_null_proposal():
    result = evaluate(load_fixture("null_proposal")["content"])
    assert not result.ok and result.reason_code == "null_proposal"


# --- C17–C18：hypothesis 衛生（唯一允許 repair 的檢查） ---

def test_c17_hypothesis_long_repair():
    result = evaluate(load_fixture("hypothesis_long")["content"])
    assert result.ok  # 裁短後仍為合法提案
    assert "hypothesis_truncated" in result.repaired
    assert result.hypothesis is not None and len(result.hypothesis) <= 120


def test_c18_hypothesis_empty():
    for blank in ("", "   ", "\n\n"):
        content = json.dumps({"changed_key": "hidden", "after_value": 64,
                              "hypothesis": blank})
        result = evaluate(content)
        assert not result.ok, repr(blank)
        assert result.reason_code == "hypothesis_empty", repr(blank)


def test_hypothesis_newlines_collapsed():
    content = json.dumps({"changed_key": "hidden", "after_value": 64,
                          "hypothesis": "第一行\n第二行"}, ensure_ascii=False)
    result = evaluate(content)
    assert result.ok and "\n" not in result.hypothesis


# --- 解禁／型別陷阱／id 規則／I5 ---

def test_allow_key_stages():
    # stages 預設被黑名單擋下（#9 先於 #10）
    blocked = evaluate(proposal_content("stages", "512"))
    assert not blocked.ok and blocked.reason_code == "forbidden_key"
    # --allow-key stages 解禁黑名單後，仍須過白名單：stages 不在 DOMAINS
    gate = ProposalGate(allow_keys=frozenset({"stages"}))
    unblocked = gate.evaluate(proposal_content("stages", "512"),
                              {"proposal_ctx": make_ctx()}, tried_pairs=set())
    assert not unblocked.ok and unblocked.reason_code == "key_not_in_domain"


def test_bool_value_type_trap():
    # gpu-data-cache 值域為 (False, True)；int 1 不得當 bool 放行
    result = evaluate(proposal_content("gpu-data-cache", 1))
    assert not result.ok and result.reason_code == "value_not_in_domain"


def test_proposal_id_recipe_matches_grid():
    # §1.3：id 規則不變——與 GridProposer._build 同款 jh.proposal_id 配方
    ctx = make_ctx()
    result = evaluate(proposal_content("hidden", 64), ctx=ctx)
    expected = jh.proposal_id({"baseline_id": BASELINE, "changed_key": "hidden",
                               "before_value": 48, "after_value": 64})
    assert result.proposal.proposal_id == expected


def test_gate_never_raises_on_garbage():
    # I5：守門為純函數，任何輸入都不 raise，一律回 ok=False
    for garbage in (None, 42, "", "[]", "{{{", '{"changed_key": 123}',
                    '["a"]', '{"changed_key": null}'):
        result = evaluate(garbage)
        assert not result.ok