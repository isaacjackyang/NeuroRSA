"""本地守門（架構書 §4）。純函數：不寫檔、不打網路、不讀評測面（§1.4）。

檢查順序＝§4.1 檢查順序表（順序即實作順序，短路）。transport 檢查 #1–#4
由 llm_client／LLMProposer 負責；本模組從 #5 parse 開始。

GateResult 同時覆蓋 §1.4（NamedTuple：changed_key/after_value/hypothesis/reason/
warnings）與 §4.2（reason_code/proposal/repaired/detail）兩節的欄位——規格兩節
定義不一致，取聯集，reason 與 reason_code 恆為同值。

白名單唯一來源＝proposal.DOMAINS（§3.3）；constraint 檢查複用
proposal.constraint_ok（使用者地雷提醒：守門複用它不要重寫）。
"""
from __future__ import annotations

import json
import math
from typing import Any, NamedTuple

from . import json_hash as jh
from .llm_prompt import normalize_value, strip_fences_and_thinking
from .proposal import DOMAINS, Proposal, constraint_ok

# §4.3 黑名單（逐字）。
DEFAULT_FORBIDDEN_EXACT: frozenset[str] = frozenset(
    {
        "dataset_manifest",  # 資料集清單
        "gate_block",  # gate 開關
        "seed",  # 隨機種子
        "data-seed",  # 資料種子（連字號變體）
        "gate-every",  # gate 執行頻率
        "validation-every",  # validation 執行頻率
        "eval-relations",  # 評測切分／評測關係定義
        "stages",  # 流程階段定義
    }
)

# 變體攔截（C15）：正規化後「前綴」命中亦拒。前綴選擇已確認不會誤傷任何
# 合法非黑名單鍵（hidden/heads/blocks/loops/learning-rate/batch-size/
# accumulation-steps/precision/gpu-data-cache/cache-workers 均不以這些起頭）。
DEFAULT_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "seed",
    "data",
    "gate",
    "validation",
    "eval",
    "dataset",
    "manifest",
    "stage",
    "random_seed",
    "random-seed",
)

HYPOTHESIS_MAX_CHARS = 120  # §4.1 #14／SYSTEM_TEMPLATE 輸出契約


class GateResult(NamedTuple):
    """§1.4＋§4.2 聯集。ok=True 時 proposal 非 None、reason/reason_code 為 None。"""

    ok: bool
    changed_key: str | None = None
    after_value: object | None = None
    hypothesis: str | None = None
    reason: str | None = None  # §1.4 名稱；與 reason_code 同值
    warnings: tuple[str, ...] = ()
    reason_code: str | None = None  # §4.2 名稱
    proposal: Proposal | None = None  # §4.2：ok=True 時非 None
    repaired: tuple[str, ...] = ()
    detail: dict | None = None  # 僅 --prompt-trace 時落盤


def _scan_object_spans(text: str) -> list[tuple[int, int]]:
    """掃出所有 top-level 平衡 {...} 区間（尊重字串內跳脫）。未閉合者不計。"""
    spans: list[tuple[int, int]] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    spans.append((start, index + 1))
                    start = -1
    return spans


def extract_json_object(text: str) -> dict | None:
    """§3.4：從 LLM 原始輸出取出「第一個」平衡大括號物件。

    處理：剥離圍欄與 <think> 區塊 → 由第一個 '{' 起括號配對（尊重字串內跳脫）
    → json.loads。失敗回傳 None（reason_code = json_parse）。
    不處理：不修復尾端逗號、不補引號、不猜測型別（一律交給 gate 判定）。
    注意：多個 top-level 物件時本函數只回傳第一個；「多物件＝拒收」由
    ProposalGate.evaluate 以 _scan_object_spans 計數判定（C06：不得 silently
    取自選第一個）。
    """
    cleaned = strip_fences_and_thinking(text)
    spans = _scan_object_spans(cleaned)
    if not spans:
        return None
    begin, end = spans[0]
    try:
        parsed = json.loads(cleaned[begin:end])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _key_variants(key: str) -> list[str]:
    """§4.3 變體正規化：小寫、去首尾空白、_ 與 - 互換後各比對一次。"""
    base = key.strip().lower()
    variants = {base, base.replace("_", "-"), base.replace("-", "_")}
    return sorted(variants)


class ProposalGate:
    """§4：LLM 回應 → Proposal 或明確拒絕理由。"""

    def __init__(
        self,
        forbidden_exact: frozenset[str] = DEFAULT_FORBIDDEN_EXACT,
        forbidden_prefixes: tuple[str, ...] = DEFAULT_FORBIDDEN_PREFIXES,
        *,
        allow_keys: frozenset[str] = frozenset(),
    ) -> None:
        self.forbidden_exact = forbidden_exact
        self.forbidden_prefixes = forbidden_prefixes
        # §4.3：僅 stages 可經 --allow-key 顯式解禁；解禁後仍須通過 #10–#13。
        self.allow_keys = frozenset(k.strip().lower() for k in allow_keys)

    # --- 黑名單（#9） ---
    def _is_forbidden(self, key: str) -> bool:
        for variant in _key_variants(key):
            if variant in self.allow_keys:
                return False
            if variant in self.forbidden_exact:
                return True
            for prefix in self.forbidden_prefixes:
                normalized_prefix = prefix.strip().lower()
                if variant.startswith(normalized_prefix):
                    return True
        return False

    # --- 值域比對（#11） ---
    @staticmethod
    def _value_in_domain(value: object, domain: tuple[Any, ...]) -> bool:
        for allowed in domain:
            # bool 與 int 在 Python 互通（isinstance(True, int)），必須先排除型別錯配。
            if isinstance(allowed, bool) != isinstance(value, bool):
                continue
            if isinstance(value, bool):
                if value == allowed:
                    return True
                continue
            if isinstance(value, (int, float)) and isinstance(allowed, (int, float)):
                if value == allowed or math.isclose(
                    float(value), float(allowed), rel_tol=1e-9, abs_tol=0.0
                ):
                    return True
                continue
            if isinstance(value, str) and isinstance(allowed, str):
                if value == allowed:
                    return True
                continue
            if type(value) is type(allowed) and value == allowed:
                return True
        return False

    # --- hypothesis 衛生（#14，唯一允许 repair 的檢查） ---
    @staticmethod
    def _repair_hypothesis(raw: object) -> tuple[str | None, str | None, tuple[str, ...]]:
        """回傳 ( repaired_text, reject_reason, repaired_marks )。"""
        if not isinstance(raw, str):
            return None, "hypothesis_truncated", ()
        text = raw.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        text = text.strip()
        if not text:
            # C18：strip 後為空（""／純空白／僅換行）即拒。
            return None, "hypothesis_empty", ()
        repaired: list[str] = []
        if len(text) > HYPOTHESIS_MAX_CHARS:
            cut = text[:HYPOTHESIS_MAX_CHARS]
            last_period = cut.rfind("。")
            if 0 < last_period < HYPOTHESIS_MAX_CHARS:
                cut = cut[:last_period]
            text = cut
            repaired.append("hypothesis_truncated")
        if not text:
            return None, "hypothesis_truncated", tuple(repaired)
        return text, None, tuple(repaired)

    def evaluate(
        self,
        raw_content: str,
        ctx: dict,
        *,
        tried_pairs: set[tuple[str, str]],
    ) -> GateResult:
        """§1.4 簽名。ctx 需含 "proposal_ctx"（ProposalContext）；可選 "domains"。

        回傳 GateResult；所有失敗都回 ok=False + reason，绝不 raise（I5）。
        """
        pctx = ctx.get("proposal_ctx")
        domains: dict[str, tuple[Any, ...]] = ctx.get("domains") or DOMAINS

        def reject(reason: str, *, warnings: tuple[str, ...] = (),
                   repaired: tuple[str, ...] = (), detail: dict | None = None,
                   **fields: Any) -> GateResult:
            return GateResult(
                ok=False, reason=reason, reason_code=reason, warnings=warnings,
                repaired=repaired, detail=detail or {}, **fields,
            )

        # --- #5 parse ---
        if not isinstance(raw_content, str):
            return reject("json_parse", detail={"stage": "content_type"})
        cleaned = strip_fences_and_thinking(raw_content)
        spans = _scan_object_spans(cleaned)
        if not spans:
            return reject("json_parse", detail={"stage": "no_object"})
        if len(spans) >= 2:
            # C06：多個 top-level 物件不得 silently 取第一個。
            return reject(
                "multi_key_change",
                detail={"stage": "multiple_objects", "count": len(spans)},
            )
        begin, end = spans[0]
        try:
            parsed = json.loads(cleaned[begin:end])
        except json.JSONDecodeError as error:
            return reject("json_parse", detail={"stage": "loads", "error": str(error)})
        if not isinstance(parsed, dict):
            return reject("json_parse", detail={"stage": "not_object"})

        # --- #6 schema：鍵集合恰好三鍵 ---
        expected_keys = {"changed_key", "after_value", "hypothesis"}
        if set(parsed.keys()) != expected_keys:
            return reject(
                "schema_keys",
                detail={
                    "missing": sorted(expected_keys - set(parsed.keys())),
                    "extra": sorted(set(parsed.keys()) - expected_keys),
                },
            )

        changed_key = parsed["changed_key"]
        after_value = parsed["after_value"]
        hypothesis_raw = parsed["hypothesis"]

        # --- #7 null：合法空提案（預期行為，非錯誤；仍記 degrade_reason 供統計） ---
        if changed_key is None:
            return reject("null_proposal")

        # --- #8 shape ---
        if not isinstance(changed_key, str) or not changed_key.strip() or "." in changed_key:
            return reject("multi_key_change", detail={"stage": "changed_key"})
        if isinstance(after_value, (dict, list)):
            # DOMAINS 無 list 值域；stages 不在白名單，list 一律攔截。
            return reject("multi_key_change", detail={"stage": "after_value"})
        changed_key = changed_key.strip()

        warnings: list[str] = []

        # --- #9 blacklist（先於白名單，§4.3） ---
        if self._is_forbidden(changed_key):
            variants = _key_variants(changed_key)
            if any(variant in {k.strip().lower() for k in domains} for variant in variants):
                warnings.append("blacklist_in_domains")
            return reject(
                "forbidden_key", warnings=tuple(warnings),
                detail={"changed_key": changed_key},
            )

        # --- #10 whitelist ---
        if changed_key not in domains:
            return reject(
                "key_not_in_domain", detail={"changed_key": changed_key}
            )
        domain = domains[changed_key]

        # --- #11 domain ---
        if not self._value_in_domain(after_value, domain):
            return reject(
                "value_not_in_domain",
                detail={"changed_key": changed_key, "after_value": repr(after_value)},
            )

        # --- #12 constraint：複用 proposal.constraint_ok，base_config 一律取 ctx ---
        if pctx is None:
            return reject("constraint_ok_fail", detail={"stage": "missing_proposal_ctx"})
        try:
            ok_constraint = constraint_ok(changed_key, after_value, pctx)
        except (TypeError, ValueError):
            ok_constraint = False
        if not ok_constraint:
            return reject(
                "constraint_ok_fail",
                detail={"changed_key": changed_key, "after_value": repr(after_value)},
            )

        # --- #13 dedup（正規化後比對；收集端同樣經 normalize_value） ---
        pair = (normalize_value(changed_key), normalize_value(after_value))
        if pair in tried_pairs:
            return reject(
                "duplicate_pair",
                detail={"changed_key": changed_key, "after_value": repr(after_value)},
            )

        # --- #14 hygiene（唯一允许 repair） ---
        hypothesis, hyp_reject, hyp_repaired = self._repair_hypothesis(hypothesis_raw)
        if hyp_reject is not None:
            return reject(
                hyp_reject, repaired=hyp_repaired,
                detail={"stage": "hypothesis"},
            )

        # --- 通過：組 Proposal（id 規則與 grid 完全同款，§1.3：id 規則不變） ---
        before = pctx.baseline_config.get(changed_key)
        proposal = Proposal(
            proposal_id=jh.proposal_id(
                {
                    "baseline_id": pctx.baseline_id,
                    "changed_key": changed_key,
                    "before_value": before,
                    "after_value": after_value,
                }
            ),
            # 佔位 source；LLMProposer 會 replace 成 llm:<model_id>（§1.4 步驟 5）。
            proposal_source="llm",
            changed_key=changed_key,
            before_value=before,
            after_value=after_value,
            seeds=list(pctx.baseline_seeds),
            hypothesis=hypothesis if hypothesis is not None else "",
            expected_effect=f"changes {changed_key} only; all other config keys unchanged",
            notes={
                "gate_block": pctx.gate_block,
                "budget_seconds": pctx.budget_seconds,
                "dataset_sha256": pctx.dataset_sha256,
            },
        )
        return GateResult(
            ok=True,
            changed_key=changed_key,
            after_value=after_value,
            hypothesis=hypothesis,
            reason=None,
            reason_code=None,
            warnings=tuple(warnings),
            repaired=hyp_repaired,
            proposal=proposal,
            detail={"changed_key": changed_key, "after_value": repr(after_value)},
        )