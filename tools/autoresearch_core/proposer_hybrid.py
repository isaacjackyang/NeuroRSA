"""HybridProposer（架構書 §1.4 / §2.4）。

輪次指派採確定性規則（cycle_index 奇偶），不依賴進程內狀態：必須純由磁盤
狀態推導且冪等（跨 process／resume 一致，§2.4「跨 process 一致性」＋§8 風險表）。

裁量備註（規格內部矛盾，取 §1.4 為準）：
- §1.4 `llm_on_even=True`＋§1.2 表格＝「偶數輪 -> LLM」；§2.4 路由表＝「偶數輪
  -> grid」。两者路由效果一致：cycle_index 為 1-based（§1.4「計數 + 1」），
  第一輪恒為奇數 → llm_on_even=True 時第一輪走 grid（先建立 grid 基準，與
  §2.4 理由欄一致），第二輪起交替。
- resolve_cycle_index 回傳 §1.4 的 tuple[int, str]（含 parity_source），
  與 §2.4 的單值版本取聯集；不一致時以 proposals 目錄為準（§1.4 明文）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .proposer_llm import LLMProposer


def _count_proposal_files(proposal_dir: Path, baseline_id: str | None) -> int:
    """proposals/ 目錄中「同 baseline」的提案檔計數（§1.4 次來源）。

    實際檔名為 prop-<12hex>.json（本 repo 慣例），與規格的 cycle_<i>.json
    同義（一檔一提案）；以 *.json 計。檔內無 baseline_id 欄者仍計入
    （同 run 殘留檔），有欄位且與 ctx 不符者不計。
    """
    if not proposal_dir or not Path(proposal_dir).is_dir():
        return 0
    count = 0
    for file in sorted(Path(proposal_dir).glob("*.json")):
        if baseline_id is None:
            count += 1
            continue
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            count += 1  # 讀不了也代表存在過一輪
            continue
        if not isinstance(data, dict) or data.get("baseline_id") in (None, baseline_id):
            count += 1
    return count


def resolve_cycle_index(ctx: dict, proposal_dir: Path) -> tuple[int, str]:
    """§1.4：回傳 (cycle_index, parity_source)。

    主來源：history_records 中 cycle_start 事件計數 + 1。
    次來源：proposals/ 目錄中同 baseline 的提案檔計數 + 1。
    兩者不一致時以 proposals 目錄為準，並回傳 parity_source='proposals' 供記
    warning。（§2.4 舊版以 n_proposals 為 0-based；本 repo history 無
    cycle_start 事件，兩式皆冪等，取 §1.4 明文。）
    """
    history_records = ctx.get("history_records") or []
    n_starts = sum(
        1
        for record in history_records
        if isinstance(record, dict) and record.get("event") == "cycle_start"
    )
    baseline_id = ctx.get("baseline_id")
    n_proposals = _count_proposal_files(Path(proposal_dir), baseline_id)
    if n_proposals != n_starts:
        return n_proposals + 1, "proposals"
    return n_starts + 1, "history"


class HybridProposer:
    """偶數輪 -> LLMProposer；奇數輪 -> GridProposer（llm_on_even=True 預設）。"""

    def __init__(
        self,
        llm: LLMProposer,
        grid: Any,
        *,
        proposal_dir: Path,
        llm_on_even: bool = True,
    ) -> None:
        self.llm = llm
        self.grid = grid
        self.proposal_dir = Path(proposal_dir)
        self.llm_on_even = llm_on_even
        self.last_source_meta: dict | None = None

    def propose(self, ctx: dict) -> Any:
        """回傳 Proposal | None。grid 輪完全等同純 grid 路徑（無事件、無標記）。"""
        if ctx.get("cycle_index") is None:
            history_records = ctx.get("history_records")
            if history_records is None:
                history_records = LLMProposer._read_jsonl(ctx.get("history_path"))
                ctx["history_records"] = history_records
            cycle_index, parity_source = resolve_cycle_index(
                {"history_records": history_records, "baseline_id": ctx.get("baseline_id")
                 or (ctx.get("proposal_ctx").baseline_id if ctx.get("proposal_ctx") else None)},
                self.proposal_dir,
            )
            ctx["cycle_index"] = cycle_index
            ctx["parity_source"] = parity_source
        cycle_index = ctx["cycle_index"]

        use_llm = (cycle_index % 2 == 0) if self.llm_on_even else (cycle_index % 2 == 1)
        if not use_llm:
            # grid 輪：直接走 GridProposer，語意與 --proposer grid 完全一致。
            self.last_source_meta = None
            return self.grid.propose(ctx["proposal_ctx"])

        self.last_source_meta = None
        proposal = self.llm.propose(ctx)
        self.last_source_meta = getattr(self.llm, "last_source_meta", None)
        return proposal