"""v1 grid proposer（架構書 §7）。

v1 是 v1_grid，不是 LLM：讀 baseline config、依固定鍵順序輪流提案、
每個鍵只產生相鄰合法值、每輪只改一個鍵、重複 proposal id 跳過。
Proposer 介面（§7.3）預留給未來 LLM／mutator。
"""
from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from . import json_hash as jh

# --- §7.1 候選鍵合法值域表 ---
DOMAINS: dict[str, tuple[Any, ...]] = {
    # 含 baseline 48 與 96：hidden 不在值域時網格整個跳過該鍵（neighbor_values
    # 回空＝實測盲點），補值鏈後 48→64→96 才輪得到（約束 hidden≤2×baseline 仍生效）。
    "hidden": (48, 64, 96, 128, 256, 384, 512),
    "heads": (1, 2, 4, 8, 16),
    "blocks": (1, 2, 3, 4, 5, 6, 7, 8),
    "loops": (1, 2, 3, 4),
    "learning-rate": (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3),
    "batch-size": (8, 16, 32, 64, 128, 256),
    "accumulation-steps": (1, 2, 4, 8, 16),
    "precision": ("fp32", "bf16", "fp16"),
    "seed": (42, 43, 44, 45, 46, 47, 48, 49, 50, 51),
    "gate-every": (50, 100, 200, 500, 1000),
    "validation-every": (50, 100, 200, 500, 1000),
    "eval-relations": (1, 2, 4, 8, 16, 32),
    "gpu-data-cache": (False, True),
    "cache-workers": (0, 1, 2, 4, 8),
}

# 固定鍵順序（§7.2）。kind 不在表中：v1 不改變。
# stages 已移出輪轉（Jack 2026-12-08 指示「全部都先只訓練RSA128」）：
# 把階梯改成 [512] 的提案會去練 512 位資料，違反 RSA128 專項；容量 128 單階段
# 非法 ModelConfig（VALID_COURSE_CAPACITIES），所以專項形態＝容量固定 512、
# 資料只進 128 階段。constraint_ok 的 stages 容量閘保留當雙保險。
KEY_ORDER: tuple[str, ...] = (
    "learning-rate",
    "batch-size",
    "accumulation-steps",
    "hidden",
    "heads",
    "blocks",
    "loops",
    "precision",
    "gate-every",
    "validation-every",
    "eval-relations",
    "gpu-data-cache",
    "cache-workers",
    "seed",
)

# 全域約束：有效 batch 上限（§7.1）
EFFECTIVE_BATCH_LIMIT = 4096

# course 容量 = max(stages)：16/128/256 不是合法 ModelConfig 容量（16 是歸檔資料），
# stages 子集提案若把容量降到它們，course 在 prepare 直接 ValueError（實測地雷）。
VALID_COURSE_CAPACITIES = (512, 1024, 2048, 3072, 4096)


@dataclass(frozen=True)
class ProposalContext:
    """§7.3 介面。"""

    baseline_id: str
    baseline_config: dict[str, Any]
    baseline_seeds: list[int]
    proposal_seed: int
    gate_block: str
    budget_seconds: int
    dataset_sha256: str
    gate_pool: str
    device: str
    python_executable: str
    used_proposal_ids: set[str]


@dataclass(frozen=True)
class Proposal:
    """§7.3 介面。"""

    proposal_id: str
    proposal_source: str
    changed_key: str
    before_value: Any
    after_value: Any
    seeds: list[int]
    hypothesis: str
    expected_effect: str
    notes: dict[str, Any]


class Proposer(Protocol):
    """§7.3：未來可替換為 llm_proposer／agent_eval_lab_mutator／manual。"""

    def propose(self, ctx: ProposalContext) -> Proposal | None:
        ...


def neighbor_values(key: str, baseline_value: Any) -> list[Any]:
    """相鄰值生成（§7.2）：domain 排序後取 index±1。

    ARCH DECISION: baseline 值不在合法值域時（例如歷史遗留值）跳過該鍵，
    回傳空列表，不報錯。
    """
    if key not in DOMAINS:
        return []
    domain = sorted(DOMAINS[key])
    try:
        index = domain.index(baseline_value)
    except ValueError:
        return []
    neighbors: list[Any] = []
    for i in (index - 1, index + 1):
        if 0 <= i < len(domain):
            neighbors.append(domain[i])
    return neighbors


def constraint_ok(key: str, value: Any, ctx: ProposalContext) -> bool:
    """§7.1 全域約束檢查。"""
    config = ctx.baseline_config
    if key == "heads":
        # hidden % heads == 0
        return int(config.get("hidden", 0)) % int(value) == 0
    if key == "hidden":
        heads = int(config.get("heads", 1))
        if int(value) % heads != 0:
            return False
        # 記憶體安全：hidden*blocks 超過 baseline 兩倍時不提案
        return int(value) <= 2 * int(config.get("hidden", 0))
    if key == "blocks":
        # 記憶體安全 + CLI 上限 8（值域已含上限）
        return int(value) <= 2 * int(config.get("blocks", 0))
    if key == "batch-size":
        return int(value) * int(config.get("accumulation-steps", 1)) <= EFFECTIVE_BATCH_LIMIT
    if key == "accumulation-steps":
        return int(config.get("batch-size", 1)) * int(value) <= EFFECTIVE_BATCH_LIMIT
    if key == "precision":
        # fp16 僅限 CUDA；CPU 測試只用 fp32
        if str(ctx.device).lower().startswith("cpu"):
            return value == "fp32"
        return True
    if key == "cache-workers":
        return int(value) <= (os.cpu_count() or 1)
    if key == "stages":
        values = [int(s) for s in value]
        return bool(values) and max(values) in VALID_COURSE_CAPACITIES
    return True


def _direction(before: Any, after: Any) -> str:
    numeric = (
        isinstance(before, (int, float))
        and isinstance(after, (int, float))
        and not isinstance(before, bool)
        and not isinstance(after, bool)
    )
    if numeric:
        return "higher" if after > before else "lower"
    return "changed"


class GridProposer:
    """v1_grid 提案器（§7.2）。"""

    source = "v1_grid"

    def propose(self, ctx: ProposalContext) -> Proposal | None:
        rng = random.Random(ctx.proposal_seed)
        for key in KEY_ORDER:
            candidates = self._candidates(key, ctx)
            if not candidates:
                continue
            # §7.2 規則 6：proposal_seed 決定同鍵多候選值時的取樣順序。
            rng.shuffle(candidates)
            for after in candidates:
                proposal = self._build(ctx, key, after)
                if proposal is None:
                    continue
                # §7.2 規則 8：已存在的 proposal id 跳過。
                if proposal.proposal_id in ctx.used_proposal_ids:
                    continue
                return proposal
        # §7.2 規則 9：無合法候選回傳 None。
        return None

    def _candidates(self, key: str, ctx: ProposalContext) -> list[Any]:
        if key == "stages":
            # §7.1：v1 只允許 baseline stages 的相鄰子集。
            # ARCH DECISION: 「相鄰子集」實作為「移除單一 stage」的子集（非空）。
            stages = list(ctx.baseline_config.get("stages") or [])
            result: list[Any] = []
            for index in range(len(stages)):
                subset = [s for i, s in enumerate(stages) if i != index]
                if subset:
                    result.append(subset)
            return result
        return neighbor_values(key, ctx.baseline_config.get(key))

    def _build(self, ctx: ProposalContext, key: str, after: Any) -> Proposal | None:
        before = ctx.baseline_config.get(key)
        if key != "stages" and before == after:
            return None
        if not constraint_ok(key, after, ctx):
            return None
        proposal_id = jh.proposal_id(
            {
                "baseline_id": ctx.baseline_id,
                "changed_key": key,
                "before_value": before,
                "after_value": after,
            }
        )
        hypothesis = (
            f"{key} {_direction(before, after)} from {before} to {after} "
            f"improves primary_score within {ctx.budget_seconds}s"
        )
        return Proposal(
            proposal_id=proposal_id,
            proposal_source=self.source,
            changed_key=key,
            before_value=before,
            after_value=after,
            seeds=list(ctx.baseline_seeds),
            hypothesis=hypothesis,
            expected_effect=f"changes {key} only; all other config keys unchanged",
            notes={
                "gate_block": ctx.gate_block,
                "budget_seconds": ctx.budget_seconds,
                "dataset_sha256": ctx.dataset_sha256,
            },
        )


# --- LLM 提案器接入（架構書 §1.3） ------------------------------------------


def write_proposal(paths: Any, proposal: Proposal, *, baseline_id: str = "",
                   created_at: str = "", proposal_source: str = "grid",
                   source_meta: dict | None = None) -> Any:
    """寫提案檔（原子寫，呼叫端须已持有 FileLock；§1.3「寫入仍走既有 lock 模組」）。

    向後相容（§1.3：新參數全部有預設值）：
    - source_meta=None 且 proposal 自帶 proposal_source 時，輸出與修改前的
      inline 寫法（asdict(proposal) | {baseline_id, created_at}）位元組级一致
      ——grid 路徑零副作用。
    - proposal_source 參數僅在 proposal 未自帶 source 時作為 fallback 写入
      （GridProposer 的 source 是 "v1_grid"，不可被 "grid" 預設值覆盖）。
    - id 規則不改（jh.proposal_id，於 _build／gate 端已算好）。
    """
    from . import report as rep  # 延遲 import：保持本模組 top-level 依赖不變

    payload = asdict(proposal)
    if not payload.get("proposal_source") and proposal_source:
        payload["proposal_source"] = proposal_source
    if baseline_id:
        payload["baseline_id"] = baseline_id
    if created_at:
        payload["created_at"] = created_at
    if source_meta is not None:
        payload["source_meta"] = source_meta
    return rep.write_json_atomic(paths.proposal_path(proposal.proposal_id), payload)


def build_proposer(mode: str, **kwargs: Any) -> Any:
    """grid|llm|hybrid -> Proposer 工廠（§1.3／§5.2）。

    延遲 import 規則（§5.3①）：mode="grid" 時绝不 import 任何 llm 模組
    （llm_client／llm_prompt／llm_gate／proposer_llm／proposer_hybrid 不得
    進 sys.modules）；llm／hybrid 分支才在函式内 import。
    未知 mode -> SystemExit（§5.2）。
    """
    if mode == "grid":
        return GridProposer()
    if mode not in ("llm", "hybrid"):
        raise SystemExit(f"unknown --proposer: {mode}")

    from pathlib import Path

    from . import llm_client, llm_gate, proposer_hybrid, proposer_llm

    grid = GridProposer()
    client = llm_client.LlmClient(
        base_url=kwargs.get("base_url", "http://127.0.0.1:8081/v1"),
        model_id=kwargs.get("model_id", "Qwen4-35B-A3B"),
        timeout_s=kwargs.get("timeout_s", 60.0),
        retries=kwargs.get("retries", 0),  # §5.1：retries=0，逾時即降級
        json_mode=kwargs.get("json_mode", False),
    )
    gate = llm_gate.ProposalGate(
        allow_keys=frozenset(kwargs.get("allow_keys") or ())
    )
    llm = proposer_llm.LLMProposer(
        client,
        gate,
        grid,
        model_id=kwargs.get("model_id", "Qwen4-35B-A3B"),
        ledger_tail_n=kwargs.get("ledger_tail_n", 40),
        history_tail_m=kwargs.get("history_tail_m", 20),
        null_policy=proposer_llm.NullPolicy(kwargs.get("null_policy", "fallback")),
        temperature=kwargs.get("temperature", 0.2),
        max_tokens=kwargs.get("max_tokens", 256),
        prompt_trace=kwargs.get("prompt_trace", False),
    )
    if mode == "llm":
        return llm
    return proposer_hybrid.HybridProposer(
        llm,
        grid,
        proposal_dir=Path(kwargs.get("proposals_dir", ".")),
        llm_on_even=kwargs.get("llm_on_even", True),
    )
