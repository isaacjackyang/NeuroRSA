"""Prompt 渲染測試（架構書 §6.1：11 案例；§3／§6.3 C14）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT / "tools"), str(ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from autoresearch_core import llm_gate, proposal  # noqa: E402
from autoresearch_core.llm_gate import extract_json_object  # noqa: E402
from autoresearch_core.llm_prompt import (  # noqa: E402
    build_messages, collect_tried_pairs, normalize_value, ordered_tried_pairs,
    render_prompt_hash,
)

pytestmark = pytest.mark.usefixtures("no_network")


def test_system_template_renders_forbidden_keys():
    """§3.1：forbidden_keys_json 注入、無佔位符殘留、字面大括號渲染為單括號。"""
    system, _user = build_messages({}, tried_pairs=[])
    assert "{forbidden_keys_json}" not in system
    assert "{{" not in system and "}}" not in system
    for key in llm_gate.DEFAULT_FORBIDDEN_EXACT:
        assert f'"{key}"' in system
    # 輸出契約範例（模板第 49 行 {{...}} 渲染後）
    assert '{"changed_key": null' in system


def test_user_template_all_placeholders_rendered():
    """§3.3：12 個佔位符全部渲染；domains 白名單唯一來源＝proposal.DOMAINS。"""
    ctx = {"best_config": {"hidden": 48}, "baseline_id": "baseline-x",
           "domains": proposal.DOMAINS, "ledger_rows": [], "history_records": [],
           "cycle_index": 3}
    _system, user = build_messages(ctx, tried_pairs=[["hidden", "64"]])
    for placeholder in ("best_config_json", "baseline_id", "primary_metric_text",
                        "domains_json", "constraints_text", "ledger_tail_json",
                        "history_tail_json", "ledger_tail_n", "history_tail_m",
                        "tried_pairs_json", "cycle_index"):
        assert f"{{{placeholder}}}" not in user
    assert "baseline-x" in user
    assert "cycle_index = 3" in user
    assert '["hidden", "64"]' in user
    # 白名單唯一來源（§3.3）：DOMAINS 的 hidden 值域完整渲染
    assert '"hidden": [48, 64, 96, 128, 256, 384, 512]' in user


def test_seed_masked_c14():
    """C14：best_config 渲染前遮罩 seed（框架釘死，LLM 無權限也不該看到）。"""
    ctx = {"best_config": {"hidden": 48, "seed": 42}, "domains": {}}
    _system, user = build_messages(ctx, tried_pairs=[])
    assert '"seed"' not in user
    assert '"hidden": 48' in user


def test_ledger_and_history_tail_truncation():
    """§3.3：ledger 取 N 筆、history 取 M 筆（超出丟最舊）。"""
    rows = [{"trial_id": f"t{i}", "changed_key": "hidden", "after_value": str(i)}
            for i in range(100)]
    history = [{"event": f"e{i}"} for i in range(50)]
    ctx = {"ledger_rows": rows, "history_records": history}
    _system, user = build_messages(ctx, tried_pairs=[], ledger_tail_n=40,
                                   history_tail_m=20)
    assert user.count('"trial_id"') == 40
    assert user.count('"event"') == 20
    assert '"trial_id": "t99"' in user  # 取最新
    assert '"trial_id": "t0"' not in user  # 最舊已丟


def test_eval_path_rows_filtered():
    """§3.3 洩漏防護：含 eval 路徑字串的帳本列／歷史事件整筆剔除。"""
    ctx = {
        "ledger_rows": [
            {"trial_id": "t1", "gate_pool": "evaluation/gate_pool_v1"},
            {"trial_id": "t2", "changed_key": "hidden"},
        ],
        "history_records": [{"event": "x", "path": "evaluation/blind_eval_v1"}],
    }
    _system, user = build_messages(ctx, tried_pairs=[])
    assert "gate_pool_v1" not in user
    assert "blind_eval" not in user
    assert '"trial_id": "t2"' in user


def test_tried_pairs_cap_drops_oldest():
    """§3.3：tried_pairs 最多 200 組，超出丟最舊。"""
    rows = [{"changed_key": "hidden", "after_value": str(i)} for i in range(250)]
    pairs = ordered_tried_pairs(rows, [])
    assert len(pairs) == 200
    assert pairs[0] == ["hidden", "50"]  # 最舊 50 組已丟
    assert pairs[-1] == ["hidden", "249"]


def test_max_chars_trims_history_then_ledger():
    """§1.4：超過 max_chars 先砍 history 再砍 ledger。"""
    rows = [{"trial_id": f"t{i}", "changed_key": "hidden",
             "after_value": str(i), "notes": "x" * 150} for i in range(200)]
    _system, user = build_messages({"ledger_rows": rows}, tried_pairs=[],
                                   ledger_tail_n=200, max_chars=6000)
    assert len(user) <= 6000


def test_normalize_value():
    """§1.4：bool→true/false；float 去尾零；帳本 TSV 字串走同一正規化。"""
    assert normalize_value(True) == "true"
    assert normalize_value(False) == "false"
    assert normalize_value(0.0003) == "0.0003"
    assert normalize_value(1e-05) == "1e-05"
    assert normalize_value(64) == "64"
    assert normalize_value("True") == "true"
    assert normalize_value("0.0003") == "0.0003"
    assert normalize_value("fp32") == "fp32"
    assert normalize_value(" 42 ") == "42"


def test_render_prompt_hash():
    """§1.4：prompt 指紋＝sha256 前 12 碼；確定性＋內容變則指紋變。"""
    first = render_prompt_hash("sys", "usr")
    assert first == render_prompt_hash("sys", "usr")
    assert first != render_prompt_hash("sys", "usr2")
    assert len(first) == 12
    assert all(char in "0123456789abcdef" for char in first)


def test_extract_json_object_forms():
    """§3.4 七形態：plain／圍欄／think 前綴／尾註／截斷／無 JSON／非物件。"""
    obj = {"changed_key": "hidden", "after_value": 64, "hypothesis": "x"}
    text = json.dumps(obj, ensure_ascii=False)
    assert extract_json_object(text) == obj
    assert extract_json_object(f"```json\n{text}\n```") == obj
    assert extract_json_object(f"<think>思考中</think>\n{text}") == obj
    assert extract_json_object(f"{text}\n補充：以上為提案。") == obj
    assert extract_json_object('{"changed_key": "hidden",') is None  # 截斷不修復
    assert extract_json_object("没有任何 JSON") is None
    assert extract_json_object("[1, 2]") is None  # 非物件


def test_constraints_cap_and_tried_pair_collection():
    """§3.3：constraints 最多 20 條；collect_tried_pairs 跳過 baseline 列。"""
    ctx = {"constraints": [f"c{i}" for i in range(25)]}
    _system, user = build_messages(ctx, tried_pairs=[])
    assert user.count("- c") == 20  # 只渲染前 20 條
    ledger, proposals = collect_tried_pairs({
        "ledger_rows": [
            {"changed_key": "hidden", "after_value": 64},
            {"changed_key": "None", "after_value": "x"},  # baseline 列跳過
            {"changed_key": "", "after_value": "y"},
        ],
        "proposal_records": [{"changed_key": "blocks", "after_value": 3}],
    })
    assert ledger == {("hidden", "64")}
    assert proposals == {("blocks", "3")}