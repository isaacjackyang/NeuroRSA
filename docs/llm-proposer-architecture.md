# NeuroRSA LLM 提案器架構書

| 項目 | 內容 |
|---|---|
| 適用 repo | `F:\Documents\GitHub\NeuroRSA` |
| 文件狀態 | 設計定稿（待實作） |
| 依賴政策 | 零新依賴；僅用 Python stdlib（`urllib.request`、`json`、`time`、`argparse`） |
| 預設行為 | `--proposer grid`（與現行完全一致；本設計預設不改變任何既有迴路語意） |
| 紅線來源 | `program.md`（合約）、`neurorsa/*`（凍結檔）、runner 既有 `--data-seed 42` 釘死行為 |

---

## 0. 目標與非目標

### 0.1 目標

| 編號 | 目標 | 驗收方式 |
|---|---|---|
| G1 | 新增 `LLMProposer`，實作既有 `Proposer.propose(ctx) -> Proposal | None` 介面，每 cycle 透過本機 `:8081` OpenAI 相容 API（`POST /v1/chat/completions`，model id `Qwen4-35B-A3B`）產生 **1 個**提案 | 與 `GridProposer` 可互換注入，迴路其他程式碼零改動 |
| G2 | 本地守門：LLM 輸出視為不可信輸入，逐項驗證後才允許寫入 `runs/autoresearch/proposals/<id>.json` | 每個守門失敗路徑都有確定性測試 |
| G3 | 任何守門失敗／HTTP 失敗／超時 → 該輪降級為 `GridProposer` 提案，並記 `history.jsonl` 事件（含 `reason`、`duration_ms`） | 降級路徑測試 + 帳本事件可查 |
| G4 | 可追溯：`proposal_source` 寫 `"llm:<model_id>"`；prompt 以 `json_hash` 取指紋入帳 | `proposals/*.json` 與 `history.jsonl` 可重現該輪決策輸入 |
| G5 | 可觀測：report 依 `proposal_source` 分欄統計勝率（`delta_primary > 0` 比例） | `cycle_summary` 事件含 `by_source` 區塊 |
| G6 | 可退場：單一旗標 `--proposer grid` 即回到現行行為；LLM 相关程式碼不在 grid 路徑上被 import 執行 | grid 路徑測試證明無副作用 |

### 0.2 非目標（明確不做）

| 編號 | 非目標 | 理由 |
|---|---|---|
| N1 | 不改升格規則（≥2 seeds 同向 + block B 確認 1 輪） | LLM 只影響「提什麼」，不影響「准不准升」 |
| N2 | 不動 block E、不動 `blind_eval`、不碰任何評測面 | `program.md` 紅線；提案者不得碰評測面 |
| N3 | 不改 `results.tsv` 表頭、不改 `history.jsonl` 既有事件型別的語意 | 只新增事件型別與 report 分欄，避免污染既有帳本消費者 |
| N4 | 不做批量／多提案、不做 tree search、不做 prompt 自動優化 | 每 cycle 只產 1 提案，維持「一 trial 只改一鍵」的可配對性 |
| N5 | 不裝 `openai` SDK、不加任何第三方套件 | 零新依賴政策 |
| N6 | 不改 runner 對所有 trial 釘死 `--data-seed 42` 的行為，不動 seed 以外之切分參數 | 已知地雷：資料切分必須凍結，否則 `delta_primary` 配對比較失效 |
| N7 | 不做「LLM 自動決定是否全開」的線上自動決策 | 准入由人依 §7 門檻判定；report 只提供數據 |
| N8 | 不做 trial 權重落盤、不做 checkpoint 管理 | 紅線：trial 不落盤權重 |

---

## 1. 介面簽名與檔案清單

### 1.1 沿用介面（現狀重述，不改）

```python
# tools/autoresearch_core/proposal.py（既有）
class Proposer(Protocol):
    def propose(self, ctx: dict) -> "Proposal | None": ...
```

`ctx` 欄位（既有，本設計只讀不寫）：

| 欄位 | 用途（本設計如何用） |
|---|---|
| `baseline_id` | 寫入提案 provenance；去重與配對比較的分組鍵 |
| `base_config` | prompt 的唯讀上下文；**套用後差異鍵數檢查的基準**（一律取 ctx，絕不信 LLM） |
| `best_config` | prompt 的唯讀上下文（目前最佳設定） |
| `constraints` | 合約文字，逐字注入 prompt；並由 `constraint_ok(key, value, ctx)` 在守門端強制 |
| `domains` | 網格鍵 → 候選值；**changed_key / after_value 的唯一合法來源（白名單）** |
| `ledger_rows` | `results.tsv` 行；抽取「已試過 (key,value)」與證據尾段 |
| `history_records` | `history.jsonl` 尾段；抽取事件證據與 cycle 計數交叉驗證 |
| `trial_dirs` | 既有 trial 目錄；僅用於對映統計，不讀權重 |

既有寫入路徑：`runs/autoresearch/proposals/<id>.json`；`schema.py` 的 `proposal_source` 現值 `"grid"`。

### 1.2 新增檔案

| 路徑 | 職責 | 主要符號 |
|---|---|---|
| `tools/autoresearch_core/llm_client.py` | stdlib `urllib` 直打 `:8081`；超時、錯誤分類、延遲計時。**不 import torch、不 import 任何第三方** | `LlmClient`, `LlmResponse`, `LlmError`, `LlmHttpError`, `LlmTimeoutError`, `LlmConnectionError`, `LlmProtocolError` |
| `tools/autoresearch_core/llm_prompt.py` | 由 `ctx` 渲染 system/user 模板；尾段截斷、值正規化、去重集合收集、prompt 指紋 | `build_messages`, `collect_tried_pairs`, `normalize_value`, `render_prompt_hash`, `SYSTEM_TEMPLATE`, `USER_TEMPLATE` |
| `tools/autoresearch_core/llm_gate.py` | 守門：JSON 抽取/解析 → 白名單 → 黑名單 → 值域 → `constraint_ok` → 去重 → 單鍵差異 | `ProposalGate`, `GateResult`, `extract_json_object`, `DEFAULT_FORBIDDEN_EXACT`, `DEFAULT_FORBIDDEN_PREFIXES` |
| `tools/autoresearch_core/proposer_llm.py` | `LLMProposer`：編排 client → prompt → gate → 降級；寫 history 事件 | `LLMProposer`, `NullPolicy` |
| `tools/autoresearch_core/proposer_hybrid.py` | `HybridProposer`：奇偶輪輪替（偶數輪 LLM、奇數輪 grid） | `HybridProposer`, `resolve_cycle_index` |
| `tests/_llm_fake.py` | 測試用假傳輸層（monkeypatch `urllib.request.urlopen`），**測試永不打網路** | `FakeTransport`, `load_fixture` |
| `tests/fixtures/llm/*.json` | LLM 回應fixture（見 §6.3） | — |
| `tests/test_llm_client.py`、`tests/test_llm_prompt.py`、`tests/test_llm_gate.py`、`tests/test_proposer_llm.py`、`tests/test_proposer_hybrid.py`、`tests/test_schema_proposal_source.py`、`tests/test_report_by_source.py` | 測試檔（見 §6） | — |

### 1.3 修改檔案（函數／argparse 區塊層級）

| 檔案 | 修改位置 | 修改內容 | 向後相容 |
|---|---|---|---|
| `tools/autoresearch_core/schema.py` | `proposal_source` 欄位驗證子函數 | 由「僅准 `"grid"`」放寬為正則 `^(grid\|llm:[A-Za-z0-9][A-Za-z0-9._\-]{0,63})$`；新增可選欄位 `source_meta: dict \| None = None`（預設 `None`） | 是。舊提案檔無 `source_meta` 仍可解析；`"grid"` 仍合法 |
| `tools/autoresearch_core/proposal.py` | `write_proposal(...)`、id 產生函數 | 參數新增 `proposal_source: str = "grid"`、`source_meta: dict \| None = None`；id 規則**不改**；寫入仍走既有 `lock` 模組 | 是。既有呼叫端不傳新參數即為 `"grid"` |
| `tools/autoresearch_core/proposal.py` | 新增 `build_proposer(mode: str, **kwargs) -> Proposer`（工廠） | 集中 `grid\|llm\|hybrid` → 實例的組裝；grid 路徑不 import LLM 模組（延遲 import 於 `llm`/`hybrid` 分支內） | 是 |
| `tools/autoresearch.py` | `build_parser()` → `propose` 子命令 argparse 區塊 | 新增 `--proposer`、`--llm-*`、`--ledger-tail-n`、`--history-tail-m`、`--null-policy`、`--prompt-trace`（見 §5.1） | 是。全部有預設值，預設 `grid` |
| `tools/autoresearch.py` | `cmd_propose(...)` | 改呼叫 `proposal.build_proposer(args.proposer, ...)`；其餘流程（寫 `proposals/<id>.json`、印 id）不变 | 是 |
| `tools/autoresearch.py` | `cmd_status(...)` | 增印：当前 proposer 模式、最近一次 `proposer_fallback` 的 `reason`/`duration_ms`、LLM 端點可達性（唯讀探測，不提案） | 是 |
| `tools/autoresearch_core/report.py` | `cycle_summary` 組裝函數 | 新增 `by_source` 與 `by_source_effective` 分欄（見 §7.2）；對映失敗列記 `source="unknown"` 並計入 `unmapped` | 是。既有欄位保留 |
| `tools/autoresearch_core/history`（寫事件处，位於 `report.py`/`autoresearch.py` 既有 helper） | 事件寫入 helper | 新增事件型別 `proposer_fallback`、`proposer_abstain`（純新增型別，不改既有型別語意） | 是 |

**不改動**：`tools/autoresearch_core/{scoring,decision,baseline,lock,json_hash}.py` 的語意；`tools/autoresearch.py` 的 `run/confirm/validate` 子命令語意；`neurorsa/*` 任何檔案；`program.md`。

### 1.4 關鍵簽名（英文簽名、繁中註解）

```python
# tools/autoresearch_core/llm_client.py
class LlmResponse(NamedTuple):
    content: str            # choices[0].message.content 原文
    finish_reason: str | None
    latency_ms: float       # 從送出到收到回應的毫秒數（計於 propose 階段，不佔 trial 預算）
    usage: dict | None      # 若伺服器有回 usage 就記，沒有就 None

class LlmClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081/v1",
        model_id: str = "Qwen4-35B-A3B",
        timeout_s: float = 60.0,
        retries: int = 0,          # 預設不重試：失敗即降級，避免拖慢迴路
        json_mode: bool = False,   # 是否送 response_format={"type":"json_object"}（伺服器不支援也無妨）
    ) -> None: ...

    def chat(self, system: str, user: str, *, temperature: float = 0.2,
             max_tokens: int = 256, seed: int | None = None) -> LlmResponse:
        """POST {base_url}/chat/completions；任何非 200／超時／連線失敗／結構不符
        一律拋 LlmError 子類別，由呼叫端（LLMProposer）轉成降級。"""
```

```python
# tools/autoresearch_core/llm_prompt.py
def build_messages(
    ctx: dict,
    *,
    tried_pairs: set[tuple[str, str]],
    ledger_tail_n: int = 40,
    history_tail_m: int = 20,
    max_chars: int = 24000,          # prompt 上限，超過先砍 history 再砍 ledger
) -> tuple[str, str]: ...            # (system, user)

def collect_tried_pairs(ctx: dict) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """回傳 (ledger_pairs, proposal_pairs)。值一律經 normalize_value 正規化為字串。"""

def normalize_value(value: object) -> str:
    """bool -> 'true'/'false'；float -> 去尾零字串；其餘 str(value)。比對用，不改原值。"""

def render_prompt_hash(system: str, user: str) -> str:
    """用既有 json_hash 取 sha256 前 12 碼，作為 prompt 指紋入帳。"""
```

```python
# tools/autoresearch_core/llm_gate.py
class GateResult(NamedTuple):
    ok: bool
    changed_key: str | None
    after_value: object | None
    hypothesis: str | None
    reason: str | None               # ok=True 時為 None；否則為 §4 的 reason code
    warnings: tuple[str, ...]        # 軟性問題（如 hypothesis 截斷、多余鍵被忽略）

class ProposalGate:
    def __init__(self,
                 forbidden_exact: frozenset[str] = DEFAULT_FORBIDDEN_EXACT,
                 forbidden_prefixes: tuple[str, ...] = DEFAULT_FORBIDDEN_PREFIXES) -> None: ...

    def evaluate(self, raw_content: str, ctx: dict, *,
                 tried_pairs: set[tuple[str, str]]) -> GateResult:
        """純函數：不寫檔、不打網路、不讀評測面。所有失敗都回 ok=False + reason。"""
```

```python
# tools/autoresearch_core/proposer_llm.py
class NullPolicy(str, Enum):
    FALLBACK = "fallback"   # LLM 說「沒有合法提案」-> 降級 grid，避免空轉（預設）
    SKIP     = "skip"       # 尊重棄權 -> 回傳 None，讓迴路自然結束

class LLMProposer:
    def __init__(self, client: LlmClient, gate: ProposalGate, grid: "GridProposer", *,
                 model_id: str, ledger_tail_n: int = 40, history_tail_m: int = 20,
                 null_policy: NullPolicy = NullPolicy.FALLBACK,
                 temperature: float = 0.2, max_tokens: int = 256,
                 prompt_trace: bool = False) -> None: ...

    def propose(self, ctx: dict) -> "Proposal | None":
        """1) 收集去重集合 2) 渲染 prompt 3) 呼叫 LLM 4) 守門
        5) 通過 -> proposal_source='llm:<model_id>'；失敗 -> grid 提案 + history 事件"""
```

```python
# tools/autoresearch_core/proposer_hybrid.py
def resolve_cycle_index(ctx: dict, proposal_dir: Path) -> tuple[int, str]:
    """回傳 (cycle_index, parity_source)。
    主來源：history_records 中 cycle_start 事件計數 + 1。
    次來源：proposals/ 目錄中同 baseline 的提案檔計數 + 1。
    兩者不一致時以 proposals 目錄為準，並回傳 parity_source='proposals' 供記 warning。"""

class HybridProposer:
    def __init__(self, llm: "LLMProposer", grid: "GridProposer", *,
                 proposal_dir: Path, llm_on_even: bool = True) -> None: ...

    def propose(self, ctx: dict) -> "Proposal | None":
        """偶數輪 -> LLMProposer；奇數輪 -> GridProposer。
        注意：輪次由 resolve_cycle_index 決定，不靠記憶體計數器（跨 process 必須一致）。"""
```

---

## 2. 資料流

### 2.1 主流程（文字圖）

```
run_cycle(ctx, args)
│
├── [A] resolve_cycle_index(ctx) ──────────────────────────────  §2.4
│        輸入：runs/<run_id>/proposals/、history.jsonl
│        輸出：cycle_index:int（冪等、跨 process 一致）
│
├── [B] emit history event: cycle_start
│        {cycle_index, ts, proposer, budget_s, model_id?}
│
├── [C] build_prompt_context(ctx) ─────────────────────────────  §3
│        best_config / domains / constraints / baseline_id
│        ledger_tail(N=40) / history_tail(M=20) / tried_pairs
│        primary_metric_text / forbidden_keys
│        ※ 只讀訓練帳本；eval 路徑字串於此層過濾（§8-R2）
│
├── [D] proposer.propose(ctx, cycle_index) ──────────────────── ★ propose 階段
│        │
│        ├── HybridProposer.propose()
│        │     route = "grid" if cycle_index % 2 == 0 else "llm"
│        │     └─ 委派 GridProposer / LLMProposer
│        │
│        └── LLMProposer.propose()
│              ├─ D1 render SYSTEM/USER（llm_prompt.render_*）
│              ├─ D2 llm_client.chat(...)   timeout=60, retries=0
│              ├─ D3 extract_json_object(raw) → dict | None
│              └─ D4 gate.evaluate(raw_dict, ctx) → GateResult
│                    ├─ PASS      → Proposal(source="llm:<model_id>")
│                    ├─ REPAIR    → 修正後繼續（僅 hypothesis_truncated）
│                    └─ REJECT    → NullPolicy（§2.3）
│
├── [E] 落盤 proposals/cycle_<i>.json（含 proposal_source / degraded / degrade_reason）
│
├── [F] trial.run(proposal, budget_s=600) ───────────────────── ★ trial 階段
│        ※ 只有走到 [F] 才開始計 600 秒
│
├── [G] ledger.append(record) / history event: trial_end
│
└── [H] cycle_summary（含 by_source 統計，§7）
```

### 2.2 時序不變量

| # | 不變量 | 說明 | 驗證方式 |
|---|---|---|---|
| I1 | propose  strictly 早於 trial | `[D]` 全部結束才進 `[F]`；propose 時長不影響 trial 起算點 | `trial_start_ts - cycle_start_ts ≥ propose_elapsed_s` |
| I2 | LLM 呼叫不佔 trial 預算 | `propose_elapsed_s` 獨立計時並寫入 history；trial 仍拿完整 `budget_s=600` | `trial_elapsed_s ≤ budget_s` 且 `propose_elapsed_s` 不從 budget 扣 |
| I3 | 降級不縮減 trial 預算 | 降級產出的 grid proposal 與純 grid 路徑同權，600 秒足額 | 同上；`degraded=True` 的 trial 不得被標記為 short-run |
| I4 | skip 政策不燒預算 | `NullPolicy=skip` 時 `[F]` 不執行，`budget_s` 不計入任何統計分母 | history 有 `proposal_skipped`、無 `trial_start` |
| I5 | propose 失敗不得中斷迴路 | 任何例外（含未預期例外）都被 `LLMProposer` 捕捉並轉 NullPolicy | 測試 `test_proposer_llm.py::test_unexpected_exception_degrades` |
| I6 | 一輪一提案一 trial | `[D]` 回傳 `Proposal | None`，不得回傳 list | 型別簽名 + `schema_keys` 檢查 |

### 2.3 降級流程（文字圖）

```
gate.evaluate() ──REJECT(reason_code)──┐
                                       │
llm_client.chat() ──http_error─────────┤
                  ──timeout────────────┤
                  ──empty_response─────┤
                  ──max_tokens_truncated┤
                                       │
extract_json_object() ──None───────────┤
                                       │
build_prompt_context() ──例外──────────┘
                                       │
                                       ▼
                            ┌─────────────────────┐
                            │   NullPolicy 分派    │
                            └─────────────────────┘
                              │                    │
                   fallback   │                    │  skip
                              ▼                    ▼
              ┌──────────────────────────┐   ┌──────────────────────┐
              │ GridProposer.next(ctx)   │   │ return None          │
              │  → Proposal(source=grid) │   │  → 本輪無 trial      │
              │    degraded=True         │   │  → history:          │
              │    degrade_reason=<code> │   │    proposal_skipped  │
              │  → history:              │   │  → budget 不計入     │
              │    proposal_degraded     │   └──────────────────────┘
              └──────────────────────────┘
                              │
                              ▼
                   [F] trial.run(budget_s=600)   ← 足額預算（I3）
```

降級事件 schema（寫入 `history.jsonl`）：

```python
{
  "event": "proposal_degraded",
  "cycle_index": int,
  "ts": str,                       # ISO-8601
  "source_attempt": "llm:Qwen4-35B-A3B",
  "executed_source": "grid",
  "reason_code": "json_parse",     # §4 代碼表
  "gate_detail": {...},            # 僅 --prompt-trace 時落盤
  "propose_elapsed_s": float
}
```

### 2.4 hybrid 輪次判定與 `resolve_cycle_index`

**路由規則**

| cycle_index | 路由 | 理由 |
|---|---|---|
| 偶數（0, 2, 4, …） | `grid` | 建立/刷新 grid 基準勝率，供 §7 門檻公式比較 |
| 奇數（1, 3, 5, …） | `llm` | 讓 LLM 提案對齊最新 best_config |
| `--proposer llm` | 全部 `llm` | 忽略路由表 |
| `--proposer grid` | 全部 `grid` | 忽略路由表 |

**跨 process 一致性**：`resolve_cycle_index` 不得依賴任何行程內計數器（全域變數、類別欄位、`itertools.count`），必須純由磁碟狀態推導，且冪等。

```python
def resolve_cycle_index(ctx: RunContext) -> int:
    """以 proposals/ 目錄與 history 的 cycle_start 計數對帳。

    回傳值為「下一個可用」的 cycle_index（0-based）。
    冪等：同一磁碟狀態下重複呼叫回傳相同值。
    """
    proposals_dir = ctx.run_dir / "proposals"
    n_proposals = len(list(proposals_dir.glob("cycle_*.json"))) if proposals_dir.exists() else 0
    n_starts = sum(
        1 for r in read_jsonl(ctx.history_path)
        if r.get("event") == "cycle_start"
    )

    if n_proposals == n_starts:
        return n_proposals

    if n_proposals > n_starts:
        # proposals 已落盤、history 漏寫（process 被 kill / 磁碟未 fsync）
        # → 以 proposals 為準，補寫回填事件，並回傳 n_proposals
        emit_history(ctx, {
            "event": "cycle_start_backfill",
            "cycle_index": n_proposals,
            "ts": now_iso(),
            "n_proposals": n_proposals,
            "n_cycle_start": n_starts,
        })
        return n_proposals

    # n_starts > n_proposals：history 多寫（cycle_start 後、proposer 尚未落盤即中断）
    # → 以 history 為準，該輪視為「已宣告但未產提案」，直接重用同一 index
    return n_starts
```

| 情境 | n_proposals | n_cycle_start | 回傳 | 副作用 |
|---|---|---|---|---|
| 乾淨起步 | 0 | 0 | 0 | 無 |
| 正常推进 | 3 | 3 | 3 | 無 |
| kill -9 於 `[E]` 之後、`[B]` 補寫前 | 4 | 3 | 4 | 寫 `cycle_start_backfill` |
| kill -9 於 `[B]` 之後、`[E]` 之前 | 2 | 3 | 3 | 無（重用 index 3） |
| proposals/ 目錄不存在 | 0 | 0 | 0 | 建立目錄 |

**對帳失敗的處置**：若 `cycle_start_backfill` 在同一 run 內出現 ≥ 3 次，於 `cycle_summary` 記 `integrity_warning: "cycle_index_reconciliation_unstable"`，不中斷迴路。

### 2.5 落盤產物與事件時序

| 產物 | 路徑 | 寫入時機 | 內容 |
|---|---|---|---|
| history | `runs/<run_id>/history.jsonl` | append-only | `cycle_start` / `proposal_accepted` / `proposal_degraded` / `proposal_skipped` / `trial_start` / `trial_end` / `cycle_summary` |
| proposal 檔 | `runs/<run_id>/proposals/cycle_<i>.json` | `[E]` | `{cycle_index, proposal_source, degraded, degrade_reason, changed_key, after_value, hypothesis, base_config_sha1}` |
| prompt trace | `runs/<run_id>/prompts/cycle_<i>.txt` | 僅 `--prompt-trace` | SYSTEM + USER 全文（已過 eval 路徑過濾） |
| 帳本 | `runs/<run_id>/ledger.jsonl` | `[G]` | 含 `proposal_source`、`executed_source`、`delta_primary` |
| 週報 | `runs/<run_id>/cycle_summary.json` | `[H]` | 含 `by_source`（§7.4） |

---

## 3. Prompt 模板

> 實作位置：`llm_prompt.py`。所有模板以 `str.format(**ctx)` 渲染，因此模板內的字面大括號必須寫成 `{{` / `}}`。

### 3.1 SYSTEM_TEMPLATE 原文

```python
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
```

### 3.2 USER_TEMPLATE 原文

```python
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
```

### 3.3 佔位符規格表

| 佔位符 | 型別 | 來源 | 截斷策略 | 洩漏防護 |
|---|---|---|---|---|
| `{best_config_json}` | JSON obj | `ctx.best_config` | 無（鍵數固定） | 只含訓練侧超參，不含 eval 設定 |
| `{domains_json}` | JSON obj | `ctx.domains` | 無 | 白名單唯一來源 |
| `{constraints_text}` | 繁中多行 | `ctx.constraints` render | 最多 20 條，超出記 warning | — |
| `{ledger_tail_json}` | JSON array | `ledger.tail(N)` | 取最近 N 筆（N=`--ledger-tail-n`，預設 40） | **僅訓練帳本**；含 eval 路徑字串者整筆剔除 |
| `{history_tail_m}` | int | args | — | — |
| `{ledger_tail_n}` | int | args | — | — |
| `{history_tail_json}` | JSON array | `history.tail(M)` | 取最近 M 筆（M=`--history-tail-m`，預設 20） | 同上過濾 |
| `{tried_pairs_json}` | JSON array of pairs | `ledger` 推導 | 最多 200 組，超出丟最舊 | — |
| `{baseline_id}` | str | `ctx.baseline_id` | — | — |
| `{cycle_index}` | int | `resolve_cycle_index` | — | — |
| `{primary_metric_text}` | 繁中 | `ctx.primary_metric_text` | 最多 400 字元 | 只描述指標定義，不含評測題內容 |
| `{forbidden_keys_json}` | JSON array | `FORBIDDEN_KEYS`（§4.3） | — | — |

### 3.4 輸出解析契約

```python
def extract_json_object(text: str) -> dict | None:
    """從 LLM 原始輸出取出「第一個」平衡大括號物件。

    處理：
      1. 剥離 Markdown 圍欄（```json ... ``` / ``` ... ```）
      2. 跳過前置思考字元（"好的、"、"以下是提案："、"<think>...</think>" 等）
      3. 由第一個 '{' 起做括號配對（尊重字串內跳脫），取第一個完整物件
      4. json.loads 失敗回傳 None（reason_code = json_parse）
    不處理：
      - 不修復尾端逗號、不補引號、不猜測型別（一律交給 gate 判定）
    """
```

| 輸入形态 | `extract_json_object` 結果 |
|---|---|
| `{"changed_key": "a", ...}` | dict |
| ` ```json\n{"changed_key": "a", ...}\n``` ` | dict（剥離圍欄） |
| `好的，以下是我的提案：\n{"changed_key": "a", ...}` | dict（跳過前置文字） |
| `<think>讓我想想...</think>\n{"changed_key": "a", ...}` | dict（跳過 think 區塊） |
| `{"changed_key": "a", ...} 另外備註：...` | dict（只取首個平衡物件） |
| `{"changed_key": "a", ...` （截斷） | `None` → `json_parse` |
| `我建議不要修改任何東西。` | `None` → `json_parse` |

---

## 4. 守門與驗證清單

### 4.1 檢查順序表

> 順序即實作順序；短路：第一條 REJECT 即停止，不再執行後續檢查。
> 動作欄：`reject` = 進入 NullPolicy（§2.3）；`repair` = 就地修正後繼續；`warn` = 記錄但不阻擋。

| # | 階段 | 檢查 | 失敗 reason code | 動作 | 備註 |
|---|---|---|---|---|---|
| 1 | transport | HTTP status == 200 | `http_error` | reject | `retries=0`，不重試 |
| 2 | transport | 未逾時（`--llm-timeout`，預設 60s） | `timeout` | reject | 同上 |
| 3 | transport | 回應 body 非空、`choices` 非空陣列 | `empty_response` | reject | — |
| 4 | transport | `finish_reason != "length"` | `max_tokens_truncated` | reject | 對應 `--llm-max-tokens`（預設 256）；命中時記 warning 建議調高 |
| 5 | parse | `extract_json_object` 回傳非 None | `json_parse` | reject | §3.4 |
| 6 | schema | 鍵集合 == `{"changed_key","after_value","hypothesis"}`（恰好三鍵，無多無少） | `schema_keys` | reject | 多鍵（如多出 `reason`/`config`）一律拒 |
| 7 | null | `changed_key is None` → 合法空提案 | `null_proposal` | reject → NullPolicy | 這是「預期的空提案」，不是錯誤；`degrade_reason` 仍記 `null_proposal` 供統計 |
| 8 | shape | `changed_key` 為 str、非空、不含 `.`；`after_value` 型別符合 domains 定義（非 dict/list，除非該鍵值域本身為 list） | `multi_key_change` | reject | 攔截 `["a","b"]`、`{"a":1,"b":2}`、`"a.b"` |
| 9 | blacklist | `changed_key ∉ FORBIDDEN_KEYS` | `forbidden_key` | reject | 先於白名單：命中代表意圖可疑，reason code 診斷價值較高（§4.3） |
| 10 | whitelist | `changed_key ∈ domains` | `key_not_in_domain` | reject | domains 是唯一合法來源 |
| 11 | domain | `after_value` 落在 `domains[changed_key]` 值域內（列舉比對；數值做閉區間比較；float 用 `math.isclose(rel_tol=1e-9)`） | `value_not_in_domain` | reject | — |
| 12 | constraint | 對 `base_config ⊕ {changed_key: after_value}` 逐條跑 `constraint.ok(cfg)`，全部為 True | `constraint_ok_fail` | reject | `base_config` 一律取 `ctx`，**絕不信 LLM**（§8-R1） |
| 13 | dedup | `(changed_key, after_value)` 不在 `tried_pairs` 中（正規化後比對：float 取 6 位小數、字串去首尾空白） | `duplicate_pair` | reject | — |
| 14 | hygiene | `hypothesis` 為非空 str、無換行、長度 ≤ 120 | `hypothesis_truncated` | **repair**：裁至 120 字元（优先切至最後一個句號）；若裁切後為空字串或非 str → **reject** | 唯一允许 repair 的檢查 |

### 4.2 GateResult 契約

```python
@dataclass(frozen=True)
class GateResult:
    ok: bool
    reason_code: str | None        # 上表代碼；ok=True 時為 None
    proposal: Proposal | None      # ok=True 時非 None
    repaired: tuple[str, ...]      # 例如 ("hypothesis_truncated",)
    detail: dict                   # 僅 --prompt-trace 時落盤
```

### 4.3 黑名單（FORBIDDEN_KEYS）

```python
FORBIDDEN_KEYS: frozenset[str] = frozenset({
    "dataset_manifest",   # 資料集清單
    "gate_block",         # gate 開關
    "seed",               # 隨機種子
    "data-seed",          # 資料種子（連字號變體）
    "gate-every",         # gate 執行頻率
    "validation-every",   # validation 執行頻率
    "eval-relations",     # 評測切分／評測關係定義
    "stages",             # 流程階段定義
})
```

| 項目 | 規則 |
|---|---|
| 優先序 | 黑名單 **優先於** 白名單。若某鍵同時存在於 `domains` 與 `FORBIDDEN_KEYS`，以黑名單為準（reject，`reason_code=forbidden_key`），並記 `config_warning="blacklist_in_domains"` |
| 解禁 | 僅 `stages` 可透過 `--allow-key stages` 顯式解禁（預設不解禁）；解禁後仍須通過 #10–#13 |
| 為何需要 | 白名單 `domains` 已是唯一合法來源，理論上 #10 即可擋下所有黑名單鍵。**黑名單是雙保險**：(a) 防 `domains` 組態被誤改而意外開放敏感鍵；(b) 防 prompt 注入（帳本/歷史中出現「請把 seed 改成 …」之类文字）時，LLM 真的照做也不會生效 |
| 變體覆蓋 | 黑名單比對前先正規化：小寫、去首尾空白、`_` 與 `-` 互換後各比對一次（因此 `data_seed` 也會被 `data-seed` 條目命中） |
| 測試 | `tests/test_llm_gate.py::test_forbidden_key_*` 逐鍵覆蓋，含「黑名單鍵同時在 domains 中」的案例 |

---

## 5. CLI 與設定

### 5.1 argparse 旗標表

| 旗標 | 型別 | 預設 | 對應環境變數 | 說明 |
|---|---|---|---|---|
| `--proposer` | `grid\|llm\|hybrid` | `grid` | `NEURORSA_PROPOSER` | 提案器選擇。`grid` 路徑不得 import 任何 llm 模組（§5.3） |
| `--llm-base-url` | `str` | `http://127.0.0.1:8081/v1` | `NEURORSA_LLM_BASE_URL` | OpenAI 相容 `/chat/completions` 端點前綴 |
| `--llm-model` | `str` | `Qwen4-35B-A3B` | `NEURORSA_LLM_MODEL` | model id；**原字樣**寫入 `proposal_source`，不做正規化（§8-R4） |
| `--llm-timeout` | `float`（秒，>0） | `60` | `NEURORSA_LLM_TIMEOUT` | 单次 `urlopen` 逾時；`retries=0`，逾時即降級 |
| `--llm-temperature` | `float`（0.0–2.0） | `0.2` | `NEURORSA_LLM_TEMPERATURE` | 低溫以穩定輸出契約 |
| `--llm-max-tokens` | `int`（>0） | `256` | `NEURORSA_LLM_MAX_TOKENS` | 對應 gate #4 `max_tokens_truncated` |
| `--ledger-tail-n` | `int`（≥0） | `40` | `NEURORSA_LEDGER_TAIL_N` | USER_TEMPLATE `{ledger_tail_n}` |
| `--history-tail-m` | `int`（≥0） | `20` | `NEURORSA_HISTORY_TAIL_M` | USER_TEMPLATE `{history_tail_m}` |
| `--null-policy` | `fallback\|skip` | `fallback` | `NEURORSA_NULL_POLICY` | gate 失敗／空提案時的政策（§2.3） |
| `--prompt-trace` | `store_true` | `False` | — | 落盤 `runs/<run_id>/prompts/cycle_<i>.txt` 與 `gate_detail` |
| `--allow-key` | `str`（可重複） | 空 | — | 顯式解禁黑名單鍵（目前僅 `stages` 有效） |

**優先序**：CLI 旗標 > 環境變數 > 程式預設值。

**參數驗證**（`--proposer` 為 `llm` 或 `hybrid` 時才檢查 llm 相關旗標）：

| 條件 | 失敗處理 |
|---|---|
| `--llm-base-url` 非空且以 `http://` 或 `https://` 開頭 | `SystemExit(2)`，訊息含旗標名 |
| `--llm-timeout > 0` | 同上 |
| `0.0 <= --llm-temperature <= 2.0` | 同上 |
| `--llm-max-tokens >= 64` | 同上（<64 幾乎必然觸發 `max_tokens_truncated`） |
| `--ledger-tail-n >= 0`、`--history-tail-m >= 0` | 同上 |
| `--allow-key` 值 ∈ `{"stages"}` | 否則 `SystemExit(2)` |

### 5.2 延遲 import 規則

`--proposer grid` 時，`llm_client` / `llm_prompt` / `llm_gate` / `proposer_llm` / `proposer_hybrid` **不得**出現在 `sys.modules`。所有 llm 相關 import 一律寫在分派函式內部：

```python
def build_proposer(args: argparse.Namespace, ctx: RunContext) -> Proposer:
    """依 --proposer 分派。grid 路徑不觸及任何 llm 模組。"""
    if args.proposer == "grid":
        from proposer_grid import GridProposer
        return GridProposer()

    if args.proposer == "llm":
        from llm_client import LlmClient
        from llm_gate import ProposalGate
        from proposer_llm import LLMProposer
        client = LlmClient(
            base_url=args.llm_base_url,
            model=args.llm_model,
            timeout=args.llm_timeout,
            temperature=args.llm_temperature,
            max_tokens=args.llm_max_tokens,
            retries=0,
        )
        return LLMProposer(
            client=client,
            gate=ProposalGate(ctx, null_policy=args.null_policy),
            prompt_trace=args.prompt_trace,
        )

    if args.proposer == "hybrid":
        from llm_client import LlmClient
        from llm_gate import ProposalGate
        from proposer_grid import GridProposer
        from proposer_llm import LLMProposer
        from proposer_hybrid import HybridProposer
        client = LlmClient(/* 同上 */)
        gate = ProposalGate(ctx, null_policy=args.null_policy)
        return HybridProposer(
            grid=GridProposer(),
            llm=LLMProposer(client=client, gate=gate, prompt_trace=args.prompt_trace),
        )

    raise SystemExit(f"unknown --proposer: {args.proposer}")
```

### 5.3 grid 路徑零副作用保證

| 保證 | 驗證方式 |
|---|---|
| 不 import llm 模組 | `test_proposer_grid_noop.py::test_grid_does_not_import_llm_modules`：斷言 `sys.modules` 不含上述五個模組名 |
| 不建立 `LlmClient`、不觸及網路 | autouse fixture  monkeypatch `socket.socket.connect` 為 raise；grid 全程不得觸發 |
| 不寫 `proposal_degraded` / `proposal_skipped` 事件 | history 中 `source_attempt` 欄位不得出現 |
| `--llm-*` 旗標被解析但忽略 | 傳入非法 `--llm-timeout -1` 搭配 `--proposer grid` 仍應正常執行（驗證不觸發 §5.1 檢查） |
| `proposal_source` 恒為 `"grid"` | ledger 全筆檢查 |

---

## 6. 測試計畫

### 6.1 測試檔清單

| 檔案 | 標的 | 案例數（約） |
|---|---|---|
| `tests/helpers/fake_llm.py` | `FakeUrlopen` context manager、`make_response()`、`make_http_error()` | — |
| `tests/conftest.py` | autouse fixture：monkeypatch `urllib.request.urlopen` + `socket.socket.connect` raise | — |
| `tests/test_llm_client.py` | `LlmClient.chat` payload 形狀、timeout、HTTP 錯誤、`retries=0` | 7 |
| `tests/test_llm_prompt.py` | 模板渲染、佔位符齊全、tail 截斷、eval 路徑過濾、`extract_json_object` | 11 |
| `tests/test_llm_gate.py` | §4.1 全部 14 條檢查 + 黑名單逐鍵 | 22 |
| `tests/test_proposer_llm.py` | 端到端 propose（正常／各種失敗／NullPolicy） | 12 |
| `tests/test_proposer_hybrid.py` | 路由、`resolve_cycle_index` 對帳三情境 | 8 |
| `tests/test_proposer_grid_noop.py` | grid 零副作用 | 5 |

### 6.2 Fixture 檔（`tests/fixtures/llm/`）

| 檔名 | 內容摘要 |
|---|---|
| `ok_single.json` | `{"changed_key":"rsa_metric","after_value":"spearman","hypothesis":"改用 Spearman 可更貼近單調表徵假設。"}` |
| `ok_markdown_fenced.json` | 同上，但外層包 ` ```json ... ``` ` |
| `ok_thinking_prefix.json` | 前置 `<think>...</think>\n好的，以下是提案：` + 合法 JSON |
| `bad_json.json` | `{"changed_key": "rsa_metric", "after_value":` （截斷） |
| `no_json.json` | `我建議目前不要做任何修改。` |
| `multi_key.json` | `{"changed_key":["a","b"], ...}` |
| `multi_key_dotted.json` | `{"changed_key":"encoder.hidden", ...}` |
| `extra_keys.json` | 合法三鍵 + 多出 `"reason"` |
| `missing_key.json` | 只有 `changed_key`、`after_value` |
| `key_not_in_domains.json` | `changed_key="learning_rate"`（不在 domains） |
| `value_not_in_domain.json` | `changed_key="rsa_metric"`, `after_value="pearsonr"`（不在值域） |
| `constraint_fail.json` | 鍵與值合法，但組合違反 constraint |
| `duplicate_pair.json` | 命中 `tried_pairs` |
| `forbidden_key_seed.json` | `changed_key="seed"` |
| `forbidden_key_variants.json` | `data-seed` / `data_seed` / `GATE-EVERY` 三變體 |
| `null_proposal.json` | `{"changed_key":null,"after_value":null,"hypothesis":"值域已充分探索。"}` |
| `hypothesis_long.json` | 合法提案，hypothesis 200 字元 |
| `hypothesis_empty.json` | `hypothesis=""` |
| `http_500.json` | 模擬 HTTP 500 body |
| `max_tokens_truncated.json` | `finish_reason="length"`，content 為截斷 JSON |

### 6.3 案例表

| # | 案例 id | 測試檔 | 輸入 | 預期行為 / reason code |
|---|---|---|---|---|
| 1 | `C01_ok_plain` | `test_llm_client` | 回應 body 為單一合法 JSON 物件（無圍籬、無前言） | 解析成功；`reason_code=ok`；不觸發降級；`urlopen` 呼叫 1 次 |
| 2 | `C02_ok_markdown_fenced` | `test_llm_client` | body 為 ```` ```json … ``` ```` 包裹之 JSON | 去圍籬後解析成功；`reason_code=ok`；不得因圍籬降級 |
| 3 | `C03_ok_thinking_prefix` | `test_llm_client` | JSON 前帶 `<thinking>…</thinking>` / 「Let me think…」等思考字元 | 剝離前綴後解析成功；`reason_code=ok`；原始字樣不得進 log 明欄位 |
| 4 | `C04_bad_json` | `test_llm_client` | 尾逗號／單引號／未閉合括號之 JSON 樣文字 | 一次修復重問後仍失敗 → `reason_code=bad_json`；降級 grid；不拋例外到主迴路 |
| 5 | `C05_no_json` | `test_llm_client` | 純自然語言說明，內無任何 `{…}` | `reason_code=no_json`；降級 grid；重問上限內最多 1 次 |
| 6 | `C06_multi_key` | `test_llm_client` | 單一 body 內含兩個 top-level JSON 物件（{}{}） | `reason_code=multi_key`；拒絕該回應；不得自選「第一個」 silently 使用 |
| 7 | `C07_multi_key_dotted` | `test_llm_client` | `{"a.b": 1, "c": 2}` 點號扁平 key | `reason_code=multi_key_dotted`；不做自動展開；降級 grid |
| 8 | `C08_extra_keys` | `test_schema_proposal_source` | 合法 proposal 外加未定義欄位（如 `confidence`、`note`） | 白名單外欄位一律剝離；`reason_code=extra_keys`（warn 級）；proposal 本體仍可用 |
| 9 | `C09_missing_key` | `test_schema_proposal_source` | 缺 `proposal` 或必要子欄位 | `reason_code=missing_key`；該輪直接降級；事件記錄缺哪一個 key |
| 10 | `C10_key_not_in_domains` | `test_schema_proposal_source` | key 合法但不在 domain 白名單（如 `model_depth` 不在 `search_space`） | `reason_code=key_not_in_domains`；不寫入 proposal；不得 fallback 到最近 key |
| 11 | `C11_value_not_in_domain` | `test_schema_proposal_source` | 值不在枚舉／數值區間（如 `lr=1e0` 超出 `[1e-5,1e-1]`） | `reason_code=value_not_in_domain`；區間型可做一次 clamp 並記 `clamped=true`，枚舉型直接拒 |
| 12 | `C12_constraint_fail` | `test_llm_gate` | 通過 schema 但違反硬約束（與既有 pair 衝突、超出 budget、seed 不可用） | `reason_code=constraint_fail`；gate 層攔下；計入降級率分母但不計入 LLM 勝率分母 |
| 13 | `C13_duplicate_pair` | `test_proposer_hybrid` | 連續兩輪提出同一 (config A, config B) 配對（含順序反轉） | `reason_code=duplicate_pair`；配對去重（無視順序）；同 run 內第二次出現即拒 |
| 14 | `C14_forbidden_key_seed` | `test_llm_prompt` | 組 prompt 時輸入含 `seed` 欄位 | prompt 組裝前遮罩；斷言最終 prompt 字串不含 `seed`；`reason_code=forbidden_key_seed` |
| 15 | `C15_forbidden_key_variants` | `test_llm_prompt` | 變體輸入：`SEED` / `"seed "` / `random_seed` / `seed_value` | 大小寫與空白正規化後仍命中黑名單；`reason_code=forbidden_key_variants` |
| 16 | `C16_null_proposal` | `test_llm_client` | `{"proposal": null}` | `reason_code=null_proposal`；不得視為空 dict 通過；降級 grid |
| 17 | `C17_hypothesis_long` | `test_llm_prompt` | `hypothesis` 超過上限（>500 字元） | 依策略截斷至上限並記 `truncated=true`，或拒收；不得讓長字元灌爆後續 prompt |
| 18 | `C18_hypothesis_empty` | `test_llm_prompt` | `hypothesis` 為 `""` / 純空白 / 僅換行 | `reason_code=hypothesis_empty`；strip 後為空即拒 |
| 19 | `C19_http_500` | `test_llm_client` | `urlopen` 回 HTTP 500（或 `URLError`） | 重試 ≤2 次（指數退避）後 `reason_code=http_500`；降級 grid；斷路器計數 +1 |
| 20 | `C20_max_tokens_truncated` | `test_llm_client` | `finish_reason=length`，JSON 被切半 | `reason_code=max_tokens_truncated`；即使前綴可解析亦判失敗；不嘗試補齊括號 |

補充（非 fixture，gate／報表層覆蓋）：

| # | 案例 id | 測試檔 | 輸入 | 預期行為 / reason code |
|---|---|---|---|---|
| G01 | `G01_budget_skip` | `test_llm_gate` | 剩餘 budget < 單次 LLM 呼叫保留額 | 不發呼叫；`reason_code=budget_skip`；不計入降級率分母 |
| G02 | `G02_degrade_rate` | `test_proposer_llm` | 混合 20 輪（10 ok／10 降級） | 降級率計算為 `降級輪 / LLM 嘗試輪`，`budget_skip` 不入分母 |
| G03 | `G03_by_source_summary` | `test_report_by_source` | 一次 run 內同時產生 grid 與 LLM trial | `cycle_summary` 出現 `by_source` 區塊，各 source 有 trial 數、`delta_primary` 統計、勝率 |

> **總則**：全部案例一律 monkeypatch `urllib.request.urlopen`＋socket 禁連（補丁 `socket.socket` 使其直接 raise），任何案例不得產生真實網路連線；測試結束須斷言 `urlopen` 呼叫次數與重試次數符合預期，且主迴路未收到未捕捉例外。

---

## 7. 導入與退場條件

### 7.1 階段定義

| 階段 | 指令 | 規模 | 天數 | 目的 |
|---|---|---|---|---|
| Phase 0 smoke | `--proposer hybrid --cycles 1 --budget 60` | 1 run | 1 天 | 驗降級路徑與事件完整性，不驗效果 |
| Phase 1 pilot | `--proposer hybrid --cycles 2 --budget 300` | 每日 ≥3 run | 連續 2 天 | 驗效果與穩定性，產出勝率比較 |
| Phase 2 全開 | `--proposer llm`（僅在升全開條件成立後） | 依原排程 | — | LLM 為主、grid 為對照 |

### 7.2 Phase 0 通過條件（全需成立）

- 單 run 內同時出現 `proposer=llm` 與 `proposer=grid` 事件，且 `cycle_id` 可對齊。
- 拔線測試（socket 禁連）下 100% 降級，主迴路零例外、零 hang；LLM 段額外 wall-clock ≤ 5s。
- `cycle_summary` 出現 `by_source` 區塊，欄位齊全（見 §7.5）。
- 事件含 `model_id`、`prompt_hash`、`reason_code`、`latency_ms`、`tokens_in/out`。

### 7.3 勝率口徑（LLM 與 grid 同一套公式）

```
win_rate(S) = #(delta_primary > 0 且 source = S 的 trial)
              ─────────────────────────────────────────────
              #(有 delta_primary 且 source = S 的 trial)
```

- `delta_primary`：該 trial 的 primary metric 減去同 run、同 seed、同 fold 之 baseline；缺值（NaN／未收斂）之 trial 不計入分子與分母。
- 分母為 0 時，該 source 勝率記為 `n/a`，不得參與升全開判定。
- LLM 與 grid 必須共用同一 evaluator、同一 seed 集合、同一 fold 切分，否則該期資料作廢重跑。

### 7.4 升降判定

| 判定 | 條件（全部成立） |
|---|---|
| **升全開**（`--proposer llm`） | ① 有效 LLM trial ≥ 8；② LLM 勝率 ≥ grid 勝率；③ 降級率 < 30%；④ Phase 0 四項全過 |
| **降級率** | `降級 trial 數 / LLM 嘗試 trial 數`；`budget_skip` 與 `constraint_fail` 不計入分母 |
| **維持 hybrid** | 未達升全開門檻，但無退場條件觸發 |
| **退場**（回 `--proposer grid`） | 任一成立：① 連續兩期 LLM 勝率 < grid 勝率；② 降級率 ≥ 30%；③ 出現 prompt 洩漏評測題事件（任一案例）；④ 單次 LLM 呼叫 p95 > 該 run 平均單輪預算的 25%；⑤ `model_id` 漂移未重跑 Phase 1 |

### 7.5 `by_source` 進 `cycle_summary`

```
cycle_summary.by_source = {
  "grid": { "trials": int, "delta_primary_mean": float, "delta_primary_best": float,
            "win_rate": float, "fail": int },
  "llm":  { "trials": int, "delta_primary_mean": float, "delta_primary_best": float,
            "win_rate": float, "fail": int,
            "degrade_rate": float, "reason_code_hist": {str: int},
            "model_id": str, "prompt_hash": str, "latency_p95_ms": int }
}
```

`by_source` 為必填區塊；無 LLM trial 時 `llm.trials=0`、`win_rate="n/a"`，區塊仍須存在，供跨期比較腳本固定取值。

---

## 8. 風險與緩解

| 風險 | 情境 | 影響 | 緩解 |
|---|---|---|---|
| 配對比較玩壞 | LLM 與 grid 用了不同 seed／fold／evaluator，或配對順序反轉被視為新配對 | 勝率失真，升全開判定無意義 | 兩 source 共用同一 evaluator 與 seed/fold 來源；`delta_primary` 同口徑計算；配對去重無視順序（`C13`）；每期跑完自動做「同 seed 同 fold」斷言，不一致即作廢該期 |
| prompt 洩漏評測題 | prompt 內含 dataset path、label、test split 統計或標準答案 | 模型背題，線下勝率虚高、線上崩壞 | prompt 只餵 domain 白名單欄位與 run metadata；`forbidden_key` 黑名單含變體偵測（`C14`/`C15`）；離線 prompt lint 測試比對 prompt 字串與評測題指紋；log 遮罩後才落盤；`prompt_hash` 入事件供稽核 |
| LLM 端掛掉拖慢迴路 | 端點逾時、限流、500 風暴 | 每輪多等數分鐘，總 run 超時 | 單次 timeout 上限＋重試 ≤2 次；連續 N 次失敗觸發斷路器冷卻（該 run 內不再嘗試，直接 grid）；budget 預留給 grid，LLM 失敗不回收已花预算；整段 LLM 呼叫設 wall-clock 總上限，超過即切 pure grid |
| model id 漂移 | 上游 silently 換版或 alias 指向新快照 | 同 prompt 不同行為，跨期資料不可比 | `model_id` 釘死不用 alias，寫入事件與 `cycle_summary`；每次 run 記錄 `model_id`/`temperature`/`prompt_hash`；偵測到 id 變更即視為新版本，强制重跑 Phase 1，期間退回 `--proposer grid` |
| 思考字元污染 JSON | 模型先輸出 thinking／圍籬／前言才給 JSON，或被 `max_tokens` 切半 | 解析失敗率虚高，誤判為效果差 | 分層解析：去圍籬 → 去 thinking 前綴 → strict JSON → 一次修復重問；`finish_reason=length` 一律判失敗不補齊（`C20`）；reason code 分類統計，讓「解析問題」與「效果問題」在報表上可分離 |
| hybrid 輪次跨 process 漂移 | 多 process 併跑、重啟、resume 後輪次指派與 proposer 來源不一致 | 同一輪被重複指派或漏指派，`by_source` 統計錯亂 | 輪次指派採确定性規則（`cycle_index` 奇偶），不依賴進程內狀態；run-scoped state 檔原子寫入，resume 時由 state 重算而非累加；事件必帶 `run_id`+`cycle_id`+`source`，報表端以 `(run_id, cycle_id)` 去重；配對提交採冪等鍵 |

（完）
