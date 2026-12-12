"""Prompt 渲染（架構書 §3）。模板逐字抄自 §3.1／§3.2；字面大括號以 {{ }} 跳脫。

延遲 import 規則（§5.3①）：本模組不得被 grid 路徑 import；它本身也不 import
llm_gate／llm_client（避免循環：llm_gate 依賴本模組的 normalize_value）。
forbidden_keys 預設值在函式內延遲 import llm_gate 取得。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from . import json_hash as jh

# §3.1 原文（逐字）。注意 {{ }} 為 str.format 跳脫後的字面大括號。
SYSTEM_TEMPLATE = """你是一個神經科學表徵空間分析（RSA / encoding model）實驗的超參數提案器。
你的唯一任務：在給定的搜尋空間內，提出「一個」最值得嘗試的設定變更。

## 權限邊界（硬性，違反即被拒絕）
1. 你只能修改「可修改鍵值域」清單中列出的鍵，且新值必須落在該鍵的合法值域內。
2. 每則提案「只允許」修改一個鍵。禁止一次修改多個鍵，禁止使用巢狀路徑（例如 "a.b"）。
3. 你「不可以」修改以下鍵，即使它們出現在其他文件中也一律無效：
{forbidden_keys_json}
4. 你「不可以」修改：基線設定本身、資料集清單、隨機種子、資料種子、
   評測切分方式、gate 與 validation 的執行頻率或開關、以及流程階段定義。
   這些由實驗框架控制，不在你的權限內。
5. 你「不可以」輸出完整設定、不可以輸出 base_config、不可以一次給多個候选。
6. 不要重複提出「已試過配對」清單中已經出現過的 (鍵, 值) 組合。

## 決策原則
- 優先選擇：與主要指標因果關係明確、且與既有觀測方向一致的單一改動。
- 若帳本顯示某個鍵的兩個值已產生相近結果，不要在中間值上浪費輪次。
- 若你評估目前沒有值得嘗試的新提案，請輸出 changed_key 為 null 的提案。
  承認「沒有好提案」比硬凑一個低價值的提案有價值。

## 輸出契約（硬性）
- 只輸出「一個」JSON 物件，前後不得有任何其他文字。
- 禁止使用 Markdown 圍欄（``` 或 ~~~）。
- 禁止輸出思考過程、說明、註解、問候語、免責聲明。
- JSON 物件「只能」包含以下三個鍵，且三個鍵都必須存在：
{{
  "changed_key": "<被修改的鍵名稱，字串；若無提案則為 null>",
  "after_value": "<該鍵的新值，型別需與值域定義一致；若無提案則為 null>",
  "hypothesis": "<一句繁體中文，說明為何這個改動可能提升主要指標>"
}}
- hypothesis 限制：一句話、繁體中文、不超過 120 字元、不得換行、不得含引號以外的跳脫字元。
- 無合法提案時的完整輸出範例：
{{"changed_key": null, "after_value": null, "hypothesis": "值域已充分探索，目前無值得嘗試的新提案。"}}
"""

# §3.2 原文（逐字）。
USER_TEMPLATE = """## 目前最佳設定（best_config，僅供參考，你不可修改它）
{best_config_json}

## 基線設定 id
{baseline_id}

## 主要指標定義
{primary_metric_text}

## 可修改鍵值域（白名單：這是唯一的合法來源）
{domains_json}

## 硬約束（必須全部滿足，任一違反即被拒絕）
{constraints_text}

## 最近訓練帳本（最多 {ledger_tail_n} 筆，僅含訓練切分）
{ledger_tail_json}

## 最近歷史事件（最多 {history_tail_m} 筆）
{history_tail_json}

## 已試過配對（不可重複；格式為 [鍵, 值] 二元組）
{tried_pairs_json}

## 目前輪次
cycle_index = {cycle_index}

請依輸出契約，只輸出單一 JSON 物件。
"""

# §3.3：硬約束文字（最多 20 條，超出記 warning 並截斷）。語意逐條對應
# proposal.constraint_ok 與 program.md §2，不引入新規則。
DEFAULT_CONSTRAINTS: tuple[str, ...] = (
    "heads 必須整除 hidden。",
    "hidden 不得超過 baseline hidden 的 2 倍。",
    "blocks 不得超過 baseline blocks 的 2 倍（CLI 上限 8）。",
    "batch-size × accumulation-steps 不得超過 4096（有效 batch 上限）。",
    "cpu 裝置只允許 precision=fp32。",
    "cache-workers 不得超過主機 CPU 核數。",
    "stages 子集的容量 max(stages) 必須屬於 512/1024/2048/3072/4096。",
    "每則提案只允許修改一個鍵，其他鍵必須與 baseline 相同。",
)

# §3.3：主要指標定義（最多 400 字元；只描述指標定義，不含評測題內容）。
DEFAULT_PRIMARY_METRIC_TEXT = (
    "主要指標＝驗證集（gate block A）的 exact-match 率與通過驗證的候選率，"
    "數值越高越好；delta_primary＝本 trial 减 baseline 的同口徑差值。"
    "本文字只描述指標定義，不含任何評測題內容。"
)

# §2.1 [C]／§3.3：eval 路徑過濾——含這些字串的帳本列／歷史事件整筆剔除。
EVAL_PATH_MARKERS: tuple[str, ...] = ("evaluation/", "blind_eval", "gate_pool")

# C14：best_config 渲染前遮罩的欄位（seed 由框架釘死，LLM 無權限也不该看到）。
_MASKED_CONFIG_KEYS: tuple[str, ...] = ("seed",)


def normalize_value(value: object) -> str:
    """§1.4：bool -> 'true'/'false'；float -> 去尾零字串；其餘 str(value)。比對用，不改原值。

    額外攏絡（文件化裁量）：字串若為 bool 樣式（true/false 大小寫）或可解析為
    有限數值，一律走同一數值／bool 正規化——帳本 TSV 存的是 str(value)（例如
    "True"、"0.0003"、"1e-05"），不比對攏絡則 ledger 侧與 proposal 侧永遠對不起来。
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return _format_float(value)
    if isinstance(value, str):
        text = value.strip()
        lowered = text.lower()
        if lowered in ("true", "false"):
            return lowered
        try:
            number = float(text)
        except ValueError:
            return text
        if math.isfinite(number):
            return _format_float(number)
        return text
    return str(value)


def _format_float(number: float) -> str:
    text = repr(number)
    if "." in text and "e" not in text and "E" not in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _contains_eval_path(text: str) -> bool:
    return any(marker in text for marker in EVAL_PATH_MARKERS)


def filter_training_rows(rows: Iterable[dict]) -> list[dict]:
    """§3.3 洩漏防護：含 eval 路徑字串的整筆剔除（帳本列／歷史事件共用）。"""
    kept: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            text = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = str(row)
        if not _contains_eval_path(text):
            kept.append(row)
    return kept


def collect_tried_pairs(ctx: dict) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """§1.4：回傳 (ledger_pairs, proposal_pairs)。值一律經 normalize_value 正規化為字串。

    ctx 需含 "ledger_rows"（list[dict]，需有 changed_key／after_value 欄）與
    "proposal_records"（list[dict]，同一欄）。changed_key 為空或字面 "None"
    （baseline 列）者跳過。
    """
    ledger_pairs: set[tuple[str, str]] = set()
    for row in ctx.get("ledger_rows") or []:
        if not isinstance(row, dict):
            continue
        key = row.get("changed_key")
        if key is None or str(key).strip() in ("", "None"):
            continue
        ledger_pairs.add((str(key).strip(), normalize_value(row.get("after_value"))))
    proposal_pairs: set[tuple[str, str]] = set()
    for row in ctx.get("proposal_records") or []:
        if not isinstance(row, dict):
            continue
        key = row.get("changed_key")
        if key is None or not isinstance(key, str) or not key.strip():
            continue
        proposal_pairs.add((key.strip(), normalize_value(row.get("after_value"))))
    return ledger_pairs, proposal_pairs


def ordered_tried_pairs(
    ledger_rows: Iterable[dict], proposal_records: Iterable[dict], *, cap: int = 200
) -> list[list[str]]:
    """prompt 渲染用：依時序（帳本→提案檔）去重、取最新 cap 組（§3.3：最多 200 組，超出丟最舊）。"""
    ordered: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in ledger_rows:
        if not isinstance(row, dict):
            continue
        key = row.get("changed_key")
        if key is None or str(key).strip() in ("", "None"):
            continue
        pair = (str(key).strip(), normalize_value(row.get("after_value")))
        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)
    for row in proposal_records:
        if not isinstance(row, dict):
            continue
        key = row.get("changed_key")
        if not isinstance(key, str) or not key.strip():
            continue
        pair = (key.strip(), normalize_value(row.get("after_value")))
        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)
    return [[k, v] for k, v in ordered[-cap:]]


def render_prompt_hash(system: str, user: str) -> str:
    """用既有 json_hash 取 sha256 前 12 碼，作為 prompt 指紋入帳（§1.4）。"""
    return jh.json_hash({"system": system, "user": user})[:12]


_KB_TOOL = Path(__file__).resolve().parents[1] / "diagnostic_kb.py"


def kb_signals_from_ledger(rows: Iterable[dict]) -> list[str]:
    """從帳本行推出「現象」名單（口徑與 tools/diagnostic_kb.py 的帳本偵測器一致）。"""
    materialized = [r for r in rows if isinstance(r, dict)]
    signals: list[str] = []
    negative = [r for r in materialized if str(r.get("gate_delta", "")).startswith("-")]
    if negative:
        signals.append("dataset_distribution")
    if [r for r in negative if str(r.get("decision", "")).lower() == "promoted"]:
        signals.append("harness_bug")
    primary = []
    for row in materialized:
        try:
            primary.append(float(row.get("primary")))
        except (TypeError, ValueError):
            continue
    if len(primary) >= 3:
        mean = sum(primary) / len(primary)
        stdev = (sum((x - mean) ** 2 for x in primary) / len(primary)) ** 0.5
        if stdev > 0.02:
            signals.append("seed_variance")
    deltas = []
    for row in materialized[-3:]:
        try:
            deltas.append(float(row.get("delta_primary")))
        except (TypeError, ValueError):
            continue
    if len(deltas) >= 3 and all(d <= 0 for d in deltas):
        signals.append("loss_stall")
    return signals


def kb_hint_lines(rows: Iterable[dict], limit: int = 4) -> list[str]:
    """知識庫診斷提示（cause 是待檢驗假設，不是結論）。工具缺席／壞掉→回空，不影響提案。"""
    signals = kb_signals_from_ledger(rows)
    if not signals or not _KB_TOOL.is_file():
        return []
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("neurorsa_diagnostic_kb", _KB_TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        hits = module.match_signals(module.load_kb(), signals)
    except Exception:  # 診斷資訊不能讓提案路徑炸掉
        return []
    lines = []
    for hit in hits[:limit]:
        rule = hit["rule"]
        lines.append(
            f"- 診斷知識庫[{hit['priority']}] {rule['id']}：{rule['obs']} → "
            f"待檢驗假設 {rule['cause']}；先做診斷實驗 {rule['test']}；處置 {rule['act']}"
        )
    return lines


def _render_constraints(ctx: dict) -> str:
    constraints = ctx.get("constraints")
    if constraints is None:
        constraints = list(DEFAULT_CONSTRAINTS)
    constraints = [str(item) for item in constraints]
    if len(constraints) > 20:
        # §3.3：最多 20 條，超出記 warning（此處截斷；warning 由呼叫端事件承載）。
        constraints = constraints[:20]
    lines = [f"- {item}" for item in constraints]
    # 診斷知識庫提示走附加區，不算進 §3.3 的 20 條上限（那 20 條是任務約束）。
    lines.extend(kb_hint_lines(ctx.get("ledger_rows") or []))
    return "\n".join(lines)


def build_messages(
    ctx: dict,
    *,
    tried_pairs: Iterable[Iterable[str]],
    ledger_tail_n: int = 40,
    history_tail_m: int = 20,
    max_chars: int = 24000,
) -> tuple[str, str]:
    """§1.4：回傳 (system, user)。max_chars 超過先砍 history 再砍 ledger（§1.4 註）。

    ctx 欄位（缺項用預設）：best_config、baseline_id、domains（key->tuple，白名單
    唯一來源＝proposal.DOMAINS）、constraints、primary_metric_text、ledger_rows、
    history_records、cycle_index、forbidden_keys。ledger_rows／history_records 傳
    「完整」列表亦可：本函數负责 eval 過濾＋tail 截斷。
    """
    if ctx.get("forbidden_keys") is None:
        from .llm_gate import DEFAULT_FORBIDDEN_EXACT  # 函式內延遲 import，避免循環

        forbidden: Iterable[str] = DEFAULT_FORBIDDEN_EXACT
    else:
        forbidden = ctx["forbidden_keys"]

    best_config = dict(ctx.get("best_config") or {})
    # C14：best_config 渲染前遮罩 seed 欄位（框架釘死，LLM 無權限）。
    for masked_key in _MASKED_CONFIG_KEYS:
        best_config.pop(masked_key, None)
    domains = ctx.get("domains") or {}
    domains_json = json.dumps(
        {key: list(values) for key, values in domains.items()}, ensure_ascii=False
    )
    primary_metric_text = str(
        ctx.get("primary_metric_text") or DEFAULT_PRIMARY_METRIC_TEXT
    )[:400]

    ledger_rows = filter_training_rows(ctx.get("ledger_rows") or [])
    history_records = filter_training_rows(ctx.get("history_records") or [])

    def _render(n_ledger: int, n_history: int) -> tuple[str, str]:
        ledger_tail = ledger_rows[-n_ledger:] if n_ledger > 0 else []
        history_tail = history_records[-n_history:] if n_history > 0 else []
        system = SYSTEM_TEMPLATE.format(
            forbidden_keys_json=json.dumps(sorted(forbidden), ensure_ascii=False)
        )
        user = USER_TEMPLATE.format(
            best_config_json=json.dumps(best_config, ensure_ascii=False, default=str),
            baseline_id=str(ctx.get("baseline_id") or ""),
            primary_metric_text=primary_metric_text,
            domains_json=domains_json,
            constraints_text=_render_constraints(ctx),
            ledger_tail_json=json.dumps(ledger_tail, ensure_ascii=False, default=str),
            history_tail_json=json.dumps(history_tail, ensure_ascii=False, default=str),
            ledger_tail_n=ledger_tail_n,
            history_tail_m=history_tail_m,
            tried_pairs_json=json.dumps(
                [[str(k), str(v)] for k, v in tried_pairs], ensure_ascii=False
            ),
            cycle_index=str(ctx.get("cycle_index", 0)),
        )
        return system, user

    system, user = _render(ledger_tail_n, history_tail_m)
    # §1.4：超過 max_chars 先砍 history（減半迭代），再砍 ledger。
    n_history = history_tail_m
    n_ledger = ledger_tail_n
    while len(system) + len(user) > max_chars and n_history > 0:
        n_history = max(0, n_history // 2)
        system, user = _render(n_ledger, n_history)
    while len(system) + len(user) > max_chars and n_ledger > 0:
        n_ledger = max(0, n_ledger // 2)
        system, user = _render(n_ledger, n_history)
    return system, user


# C14 辅助：組 prompt 前遮罩 best_config 的 seed（供測試直接斷言）。
def mask_config_for_prompt(best_config: dict) -> dict:
    masked = dict(best_config)
    for masked_key in _MASKED_CONFIG_KEYS:
        masked.pop(masked_key, None)
    return masked


_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def strip_fences_and_thinking(text: str) -> str:
    """剥離 Markdown 圍欄與 <think>...</think> 區塊（§3.4 步驟 1–2）。"""
    fenced = _FENCE_RE.search(text)
    cleaned = fenced.group(1) if fenced else text
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    return cleaned