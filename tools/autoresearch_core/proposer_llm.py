"""LLMProposer（架構書 §1.4 / §2.3）。編排：收集去重集合 → 渲染 prompt →
呼叫 LLM → 守門 → 通過回 Proposal（proposal_source='llm:<model_id>'）；
任何失敗一律降級 grid 提案＋history 事件，絕不讓例外逃進主迴路（I5）。

history 事件型別（§1.3 命名；只新增、不改舊型別）：
  proposer_fallback  LLM 失敗／被守門擋掉 → 降級 grid 執行
  proposer_abstain   NullPolicy=skip → 本輪不產提案
grid 路徑（--proposer grid）不會走到本模組（延遲 import，§5.3①③）。
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Any

from . import report as rep
from .llm_client import LlmError, LlmResponse
from .llm_gate import ProposalGate
from .llm_prompt import (
    DEFAULT_CONSTRAINTS,
    build_messages,
    collect_tried_pairs,
    filter_training_rows,
    normalize_value,
    ordered_tried_pairs,
    render_prompt_hash,
)
from .proposal import DOMAINS, Proposal, ProposalContext


class NullPolicy(str, Enum):
    FALLBACK = "fallback"  # LLM 說「沒有合法提案」-> 降級 grid，避免空轉（預設）
    SKIP = "skip"  # 尊重棄權 -> 回傳 None，讓迴路自然結束


class LLMProposer:
    """§1.4 簽名。propose() 收 dict 上下文（含 ProposalContext 與各產物路徑）。"""

    def __init__(
        self,
        client: Any,
        gate: ProposalGate,
        grid: Any,
        *,
        model_id: str,
        ledger_tail_n: int = 40,
        history_tail_m: int = 20,
        null_policy: NullPolicy = NullPolicy.FALLBACK,
        temperature: float = 0.2,
        max_tokens: int = 256,
        prompt_trace: bool = False,
    ) -> None:
        self.client = client
        self.gate = gate
        self.grid = grid
        self.model_id = model_id
        self.ledger_tail_n = ledger_tail_n
        self.history_tail_m = history_tail_m
        self.null_policy = null_policy
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_trace = prompt_trace
        # 可觀測（C19「斷路器計數 +1」）：transport 連續失敗計數，成功即歸零。
        # 路由冷卻（§8 風險緩解）v1 不实作——§2.3 正規流程無斷路器分支。
        self.consecutive_failures = 0
        self.last_source_meta: dict | None = None

    # --- 磁盤讀取（純讀，grid 模式不會執行到這裡） ---

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict]:
        if not path or not Path(path).is_file():
            return []
        records: list[dict] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
        return records

    @staticmethod
    def _read_ledger_rows(path: Path) -> list[dict]:
        """results.tsv -> list[dict]（表頭固定 19 欄，唯讀）。"""
        if not path or not Path(path).is_file():
            return []
        text = Path(path).read_text(encoding="utf-8")
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            return []
        header = lines[0].split("\t")
        rows: list[dict] = []
        for line in lines[1:]:
            cells = line.split("\t")
            rows.append(dict(zip(header, cells)))
        return rows

    @staticmethod
    def _read_proposal_records(proposals_dir: Path) -> list[dict]:
        records: list[dict] = []
        if not proposals_dir or not Path(proposals_dir).is_dir():
            return records
        for file in sorted(Path(proposals_dir).glob("*.json")):
            try:
                parsed = json.loads(file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
        return records

    # --- history 事件（只新增型別） ---

    def _emit(
        self,
        ctx: dict,
        event_name: str,
        *,
        reason_code: str,
        elapsed_s: float,
        source_attempt: str,
        executed_source: str | None,
        degraded: bool,
        state: dict,
        detail: dict | None = None,
        warnings: tuple[str, ...] = (),
        repaired: tuple[str, ...] = (),
    ) -> None:
        history_path = ctx.get("history_path")
        if not history_path:
            return
        event = rep.make_history_event(
            event_name, "", "", "", False, None, None, None, None, None, None,
            [reason_code],
        )
        event.update(
            {
                "ts": event.get("timestamp"),
                "cycle_index": state.get("cycle_index"),
                "source_attempt": source_attempt,
                "executed_source": executed_source,
                "reason_code": reason_code,
                "reason": reason_code,  # 別名，供統計兩用
                "propose_elapsed_s": round(elapsed_s, 4),
                "duration_ms": round(elapsed_s * 1000.0, 2),
                "model_id": self.model_id,
                "prompt_hash": state.get("prompt_hash"),
                "latency_ms": state.get("latency_ms"),
                "tokens_in": state.get("tokens_in"),
                "tokens_out": state.get("tokens_out"),
                "degraded": degraded,
            }
        )
        if warnings:
            event["warnings"] = list(warnings)
        if repaired:
            event["repaired"] = list(repaired)
        if self.prompt_trace:
            # §2.3：gate_detail 僅 --prompt-trace 時落盤。
            gate_detail = dict(detail or {})
            preview = state.get("response_preview")
            if preview:
                gate_detail["response_preview"] = preview
            gate_detail["parity_source"] = state.get("parity_source")
            event["gate_detail"] = gate_detail
        try:
            rep.append_history(Path(history_path), event)
        except OSError:
            pass  # 事件寫入失敗不得中斷迴路（I5）

    # --- 降級 ---

    def _fallback(
        self,
        ctx: dict,
        pctx: ProposalContext,
        reason_code: str,
        started: float,
        state: dict,
        *,
        detail: dict | None = None,
        warnings: tuple[str, ...] = (),
        repaired: tuple[str, ...] = (),
    ) -> Proposal | None:
        elapsed = time.monotonic() - started
        grid_proposal: Proposal | None = None
        try:
            grid_proposal = self.grid.propose(pctx)
        except Exception:  # grid 也掛掉：回 None，讓迴路走 no_legal_proposal
            grid_proposal = None
        executed_source = (
            grid_proposal.proposal_source if grid_proposal is not None else None
        )
        if grid_proposal is not None:
            grid_proposal = replace(
                grid_proposal,
                notes={
                    **grid_proposal.notes,
                    "degraded": True,
                    "degrade_reason": reason_code,
                },
            )
        self.consecutive_failures += 1
        self.last_source_meta = {
            "proposer": "llm",
            "degraded": True,
            "degrade_reason": reason_code,
            "model_id": self.model_id,
            "prompt_hash": state.get("prompt_hash"),
            "latency_ms": state.get("latency_ms"),
            "tokens_in": state.get("tokens_in"),
            "tokens_out": state.get("tokens_out"),
            "cycle_index": state.get("cycle_index"),
            "executed_source": executed_source,
            "propose_elapsed_s": round(elapsed, 4),
            "consecutive_failures": self.consecutive_failures,
        }
        if detail:
            self.last_source_meta["detail"] = detail
        self._emit(
            ctx,
            "proposer_fallback",
            reason_code=reason_code,
            elapsed_s=elapsed,
            source_attempt=f"llm:{self.model_id}",
            executed_source=executed_source,
            degraded=True,
            state=state,
            detail=detail,
            warnings=warnings,
            repaired=repaired,
        )
        return grid_proposal

    # --- 主流程（§2.1 [C]–[E] 的 proposer 段） ---

    def propose(self, ctx: dict) -> Proposal | None:
        started = time.monotonic()
        pctx: ProposalContext = ctx["proposal_ctx"]
        source_attempt = f"llm:{self.model_id}"
        state: dict[str, Any] = {
            "prompt_hash": None,
            "latency_ms": None,
            "tokens_in": None,
            "tokens_out": None,
            "cycle_index": ctx.get("cycle_index"),
            "parity_source": None,
            "response_preview": None,
        }
        try:
            # G01：剩餘 budget 不足（<=0）-> 不發呼叫，直接降級；不入降級率分母。
            if int(getattr(pctx, "budget_seconds", 0) or 0) <= 0:
                return self._fallback(
                    ctx, pctx, "budget_skip", started, state,
                    detail={"stage": "budget_guard"},
                )

            # --- [C] 收集上下文（帳本／歷史／既有提案；eval 路徑整筆剔除） ---
            ledger_rows = filter_training_rows(self._read_ledger_rows(ctx.get("ledger_path")))
            history_records = self._read_jsonl(ctx.get("history_path"))
            proposal_records = self._read_proposal_records(ctx.get("proposals_dir"))
            ledger_pairs, proposal_pairs = collect_tried_pairs(
                {"ledger_rows": ledger_rows, "proposal_records": proposal_records}
            )
            tried_pairs = ledger_pairs | proposal_pairs
            state["parity_source"] = ctx.get("parity_source")

            # 輪次（hybrid 已resolve 過就用它；否則自行由磁盤推導，冪等）
            if state["cycle_index"] is None:
                from .proposer_hybrid import resolve_cycle_index

                cycle_index, parity_source = resolve_cycle_index(
                    {"history_records": history_records, "baseline_id": pctx.baseline_id},
                    Path(ctx["proposals_dir"]) if ctx.get("proposals_dir") else Path("."),
                )
                state["cycle_index"] = cycle_index
                state["parity_source"] = parity_source

            # --- prompt 渲染 ---
            prompt_ctx = {
                "best_config": pctx.baseline_config,
                "baseline_id": pctx.baseline_id,
                "domains": DOMAINS,
                "constraints": list(DEFAULT_CONSTRAINTS),
                "ledger_rows": ledger_rows,
                "history_records": history_records,
                "cycle_index": state["cycle_index"],
            }
            system, user = build_messages(
                prompt_ctx,
                tried_pairs=ordered_tried_pairs(ledger_rows, proposal_records),
                ledger_tail_n=self.ledger_tail_n,
                history_tail_m=self.history_tail_m,
            )
            state["prompt_hash"] = render_prompt_hash(system, user)
            if self.prompt_trace and ctx.get("prompts_dir"):
                trace_dir = Path(ctx["prompts_dir"])
                trace_dir.mkdir(parents=True, exist_ok=True)
                trace_path = trace_dir / f"cycle_{state['cycle_index']}.txt"
                trace_path.write_text(
                    f"=== SYSTEM ===\n{system}\n\n=== USER ===\n{user}\n",
                    encoding="utf-8",
                )

            # --- transport（§4.1 #1–#4；client 拋 LlmError 即降級） ---
            try:
                response: LlmResponse = self.client.chat(
                    system,
                    user,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except LlmError as error:
                self.consecutive_failures += 0  # _fallback 統一計數
                return self._fallback(
                    ctx, pctx, error.reason_code, started, state,
                    detail={"stage": "transport", "error": str(error),
                            **getattr(error, "detail", {})},
                )
            self.consecutive_failures = 0
            state["latency_ms"] = round(response.latency_ms, 2)
            usage = response.usage or {}
            state["tokens_in"] = usage.get("prompt_tokens")
            state["tokens_out"] = usage.get("completion_tokens")
            state["response_preview"] = (response.content or "")[:200]

            # §4.1 #4：finish_reason=length 一律判失敗不補齊（C20）。
            if response.finish_reason == "length":
                return self._fallback(
                    ctx, pctx, "max_tokens_truncated", started, state,
                    warnings=("suggest increasing --llm-max-tokens",),
                    detail={"stage": "finish_reason"},
                )

            # --- 守門（§4.1 #5–#14） ---
            result = self.gate.evaluate(
                response.content,
                {"proposal_ctx": pctx, "domains": DOMAINS},
                tried_pairs=tried_pairs,
            )
            if result.ok and result.proposal is not None:
                proposal = replace(result.proposal, proposal_source=source_attempt)
                self.last_source_meta = {
                    "proposer": "llm",
                    "degraded": False,
                    "model_id": self.model_id,
                    "prompt_hash": state["prompt_hash"],
                    "temperature": self.temperature,
                    "latency_ms": state["latency_ms"],
                    "tokens_in": state["tokens_in"],
                    "tokens_out": state["tokens_out"],
                    "cycle_index": state["cycle_index"],
                    "executed_source": source_attempt,
                    "propose_elapsed_s": round(time.monotonic() - started, 4),
                    "warnings": list(result.warnings),
                    "repaired": list(result.repaired),
                }
                if self.prompt_trace:
                    self.last_source_meta["response_preview"] = state["response_preview"]
                return proposal

            # --- REJECT -> NullPolicy 分派（§2.3） ---
            reason = result.reason_code or "json_parse"
            if self.null_policy == NullPolicy.SKIP:
                elapsed = time.monotonic() - started
                self.last_source_meta = {
                    "proposer": "llm",
                    "skipped": True,
                    "reason": reason,
                    "model_id": self.model_id,
                    "prompt_hash": state["prompt_hash"],
                    "cycle_index": state["cycle_index"],
                    "propose_elapsed_s": round(elapsed, 4),
                }
                self._emit(
                    ctx,
                    "proposer_abstain",
                    reason_code=reason,
                    elapsed_s=elapsed,
                    source_attempt=source_attempt,
                    executed_source=None,
                    degraded=False,
                    state=state,
                    detail=result.detail,
                    warnings=result.warnings,
                    repaired=result.repaired,
                )
                return None
            return self._fallback(
                ctx, pctx, reason, started, state,
                detail=result.detail, warnings=result.warnings, repaired=result.repaired,
            )
        except Exception as error:  # I5：任何未預期例外 -> 降級，不中斷迴路
            return self._fallback(
                ctx, pctx, "internal_error", started, state,
                detail={"stage": "unexpected", "error": f"{type(error).__name__}: {error}"},
            )