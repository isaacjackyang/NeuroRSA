# 完整自適應訓練系統架構

**Adaptive Neural Network Training System — Architecture & SDD**

| 文件屬性 | 內容 |
|---|---|
| 版本 | v1.0 設計草案 |
| 日期 | 2026-12-10 |
| 用途 | 開發規格、實驗規範、架構設計與驗收 |
| 搭配文件 | `Neural_Network_Diagnostic_Knowledge_Base.html`（15 類、175 條規則） |
| 目標架構 | Dense Transformer、Looped Transformer 優先；其他模型經 adapter 擴充 |
| 建議技術 | Python / PyTorch、SQLite、JSONL、YAML；本地 Windows 優先，Linux 可擴充 |
| 驗證狀態 | 設計提案，尚未在實際訓練任務中實作或驗證 |

> 本文件是通用系統設計，不是對任何模型已實現自主成長、剪枝或演算法泛化的聲明。以下閾值、資源上限及架構尺寸均為可配置的起始假設。診斷規則給出候選原因，只有受控實驗能支持處置決策。不要將有限測驗的 100% 正確率解讀為對所有輸入的數學證明。

## 1. 目的與範圍

一般訓練引擎在固定架構下調整權重；本系統將資料、超參數、模型架構、運算深度及資源成本納入同一閉環，但以可重現實驗、版本化與確定性驗證約束自主操作。

### 1.1 核心能力

1. Self-Diagnosis：觀察異常並提出多個待驗證假設。
2. Self-Optimization：調整 LR、optimizer、batch、sampling、loss 等。
3. Self-Growth：以架構特定的權重映射增加容量。
4. Self-Pruning：先消融、再實體剪除並恢復訓練。
5. Self-Verification：分任務驗證、泛化測試、成本測量及回歸測試。
6. Self-Correction：接受、拒絕或回滾候選版本。
7. Experience Accumulation：記錄成功、失敗、適用條件及不確定性。

### 1.2 非目標

- 不假定 Loss 停滯必然代表容量不足。
- 不允許模型自己修改驗收門檻、封存測試題或系統權限。
- 不以增加參數量保證學會複雜演算法。
- 不宣稱一般 Transformer 可以高效率分解任意 RSA 模數。
- 不以 LLM 的文字判斷取代程式驗證器。
- 不預設多 GPU 或跨機一定加速。

### 1.3 最佳化目標

令 A 為架構、θ 為權重、h 為訓練超參數、D 為資料策略。目標為在必要能力約束下尋找有效率的候選：

```text
minimize:  validation_loss(A, θ, h, D), train_cost, inference_cost
subject to:
  all mandatory task gates pass
  previous capabilities meet regression limits
  no numerical or integrity failures
  resource budgets respected
```

優先採用硬性 Gate + Pareto 比較，而不是將所有分數任意加權成單一數字。若需 scalar objective，權重必須事前固定並版本化。訓練成本包含父模型、失敗試驗、診斷、蒸餾、恢復訓練及候選搜尋。

## 2. 高階系統架構

```mermaid
flowchart TD
    U[使用者 / 固定實驗政策] --> O[Orchestrator]
    O --> T[Trainer / Model Adapter]
    T --> M[Telemetry Collector]
    M --> R[Diagnostic Engine]
    K[Diagnostic Knowledge Base] --> R
    R --> P[Experiment Planner]
    E[Experience Store] --> P
    P --> B{Budget / Policy Check}
    B -->|允許| W[Isolated Candidate Worker]
    B -->|拒絕| S[停止或改為低成本診斷]
    W --> H[Tuning / Data / Objective]
    W --> G[Growth Engine]
    W --> Q[Pruning / Distillation]
    H --> V[Gate Verifier]
    G --> V
    Q --> V
    V --> J{Acceptance Policy}
    J -->|通過| C[Atomic Commit / Registry]
    J -->|失敗| X[Rollback / Reject Candidate]
    C --> E
    X --> E
    C --> O
    X --> O
    D[Versioned Dataset Registry] --> T
    D --> V
    CP[Immutable Checkpoint Store] --> W
    CP --> X
```

### 2.1 三個平面

| 平面 | 職責 | 權限 |
|---|---|---|
| Control Plane | 排程、規則、實驗政策、資源預算、狀態機 | 可提案及啟動已允許操作；不可修改封存測試 |
| Execution Plane | 訓練、消融、成長、剪枝、蒸餾、profiling | 僅可操作實驗分支及授權資料 |
| Verification Plane | 驗收、回歸、完整性、成本與封存評估 | 獨立於候選訓練；只輸出允許的結果 |

### 2.2 模組責任與介面

| 模組 | 輸入 | 輸出 | 不應負責 |
|---|---|---|---|
| Orchestrator | policy、run config、事件 | run state、job dispatch | 直接修改任意 tensor |
| Trainer | model、dataset、train config | checkpoint、metrics | 自行選擇正式版本 |
| Model Adapter | arch spec、checkpoint | forward、hooks、morphism | 將不支援模型當作支援 |
| Telemetry Collector | hooks、runtime counters | metric events、profiles | 單憑曲線判斷因果 |
| Dataset Registry | 資料 manifest、生成器版本 | split、hash、lineage | 將測試集提供訓練 |
| Diagnostic Engine | metrics、rules、evidence | hypotheses、priority | 直接執行破壞性動作 |
| Knowledge Base | 規則版本、適用條件 | 觸發與實驗建議 | 將未知情況強制套規則 |
| Experiment Planner | hypotheses、歷史、budget | 候選實驗、控制組 | 無限重試或同時亂改參數 |
| Resource Manager | profile、budget、worker state | reservation、停止事件 | 假定 VRAM 可以任意合併 |
| Growth Engine | parent、target spec、operator | child checkpoint、mapping report | 自行宣稱能力繼承成功 |
| Pruning Engine | calibration、scores、parent | child、pruning manifest | 只憑小權重永久刪除 |
| Distillation Engine | teacher、student、train data | recovery checkpoint | 使用封存測驗輸出作訓練 |
| Gate Verifier | candidate、gate spec、eval split | 簽署或雜湊綁定的 gate report | 調低 Gate 使候選通過 |
| Checkpoint Manager | model、optimizer、RNG、manifest | immutable artifact、pointer | 覆寫已核准的父版本 |
| Experience Store | experiments、result、context | 可查詢歷史與規則統計 | 將單次成功當作普遍真理 |
| Dashboard / API | telemetry、events、registry | 人類可讀狀態、控制請求 | 越過 policy 任意執行 shell |

## 3. 狀態機與事件流程

```mermaid
stateDiagram-v2
    [*] --> PRECHECK
    PRECHECK --> BASELINE: 完整性通過
    PRECHECK --> HALTED: 不合法配置
    BASELINE --> TRAINING
    TRAINING --> DIAGNOSING: 週期或異常觸發
    TRAINING --> HALTED: 硬性資源或安全失敗
    DIAGNOSING --> TRAINING: 無需干預
    DIAGNOSING --> PLANNING: 有待測假設
    PLANNING --> EXPERIMENTING: 預算與政策允許
    PLANNING --> HALTED: 預算耗盡或無可行方案
    EXPERIMENTING --> VERIFYING
    EXPERIMENTING --> REJECTED: 候選失敗
    VERIFYING --> COMMITTED: Gate 通過且接受政策成立
    VERIFYING --> REJECTED: 未通過
    REJECTED --> PLANNING: 尚有合法候選與預算
    REJECTED --> TRAINING: 恢復父版本
    COMMITTED --> TRAINING: 下一訓練階段
    COMMITTED --> COMPLETED: 目標完成
    HALTED --> [*]
    COMPLETED --> [*]
```

### 3.1 事件規格

事件具唯一 `event_id`，以 `run_id / trial_id / checkpoint_id` 關聯。消費者以事件 ID 去重；狀態寫入需交易化，防止重複 commit。時間戳使用 UTC，顯示時可轉為本地時區。

| 事件 | 觸發 | 行動 |
|---|---|---|
| run.started | 配置與資料通過 preflight | 建立基準 |
| train.step | optimizer 更新完成 | 記錄指標與資源 |
| numeric.nonfinite | loss、梯度、權重或關鍵 activation 非有限 | 阻止更新或中止候選；保存診斷 |
| diagnostic.triggered | 規則命中或定期評估 | 產生候選假設 |
| experiment.planned | 實驗定義完成 | 檢查預算、資源與 policy |
| experiment.completed | 結果持久化 | 進入驗證 |
| gate.completed | 評估完成 | 接受政策判定 |
| checkpoint.committed | 原子更新 champion pointer | 記錄譜系 |
| checkpoint.rejected | 驗收失敗 | 保留父版本，記錄原因 |
| budget.exhausted | 限額耗盡 | 停止新 trial，保存可恢復狀態 |
| run.interrupted | 使用者或系統中斷 | 在安全邊界保存；不承諾位元級等效 |

## 4. 模型抽象層與形狀規格

禁止僅修改 config 而忽略權重形狀。Adapter 必須明確聲明架構、參數共享、支援操作及版本。

```yaml
# 假設情境：小型 Dense Transformer 初始配置，非最低需求
architecture:
  family: dense_decoder
  adapter_version: '1.0'
  layers: 8
  hidden_size: 512
  attention_heads: 8
  kv_heads: 8
  intermediate_size: 1536
  vocab_size: 256
  max_sequence_length: 1024
  activation: swiglu
  normalization: rmsnorm
  norm_position: pre
  position_encoding: rope
  tie_embeddings: true
  loop:
    enabled: false
    shared_blocks: []
    train_counts: []
    inference_count: null
  supported_operations: [depth_identity, ffn_expand, block_prune, ffn_prune]
```

Dense 標準 MHA + SwiGLU + tied embedding 下近似參數量：

`P ≈ L × (4d² + 3dm) + Vd`。

不適用於所有 GQA、MoE、共享層、未共享 embedding 等情況；實際計數以唯一 parameter storage 及模型實例為準，另報 trainable parameters 與 active parameters。

### 4.1 Adapter 合約

```python
# 介面示意，非可獨立執行程式
class ModelAdapter:
    def validate_spec(self, spec): ...
    def build(self, spec): ...
    def load(self, checkpoint): ...
    def describe(self, model): ...
    def forward(self, model, batch): ...
    def attach_probes(self, model, probe_spec): ...
    def available_morphisms(self, spec): ...
    def morph(self, parent, operation, target_spec): ...
    def apply_ablation(self, model, mask): ...
    def measure_cost(self, model, workload): ...
```

形狀檢查須包含 hidden/head 可整除性、GQA 分組、RoPE 維度、殘差及 norm 形狀、embedding/head 共享、FFN 三個投影的配對、tensor dtype/device 及 checkpoint schema 相容性。對 unsupported operation 必須回報不支援，而不是嘗試任意 reshape。

## 5. Telemetry：模型監控與量測

| 類別 | 量測 | 用途 |
|---|---|---|
| 全局 | train loss、dev loss、exact match、token accuracy、LR | 收斂與能力 |
| 梯度 | per-layer grad norm、global norm、pre-clip norm、clip rate、nonfinite | 最佳化穩定 |
| 權重 | parameter norm、relative update、zero fraction、trainable flag | 更新與冗餘線索 |
| Activation | RMS、quantiles、zero fraction、effective rank、outliers | 表徵與尺度 |
| Attention | entropy、head output norm、抽樣 map、mask 檢查 | 注意力行為線索 |
| FFN | 通道 activation、消融 delta、輸出相關性 | 寬度診斷 |
| Loop | 每次 loop loss/state delta/成本、選定狀態梯度 | 運算深度 |
| 資料 | source、split、重複率、長度、任務比例、label error | 資料品質 |
| 硬體 | peak allocated/reserved VRAM、CPU RAM、tokens/s、GPU hours、同步與 I/O | 資源效率 |
| 驗證 | 逐任務分數、長度 buckets、邊界案例、置信區間 | 泛化與回歸 |

梯度與權重更新比率：`||Δθ|| / (||θ|| + ε)`；單位與 epsilon 應版本化。梯度 AMP 下須在 unscale 後比較，並分辨 grad=None、grad=0、凍結與未參與計算。不要跨不同參數量直接用絕對 norm 作唯一判準。

### 5.1 採樣策略（示例，須調整）

- 每 optimizer step：loss、LR、global norm、nonfinite flag、更新是否跳過。
- 每 100 optimizer steps：抽樣逐層權重、梯度、activation 統計。
- 每 1000 steps 或階段邊界：dev gate、資源評估、診斷。
- Attention map / SVD / per-task gradient：按需採樣，避免額外 VRAM 與同步拖慢訓練。
- 全量中間張量默認不保存，保留統計與可重現的抽樣 ID。

### 5.2 Metric Event JSON（示例）

```json
{
  "schema_version": 1,
  "run_id": "run-001",
  "trial_id": "trial-003",
  "checkpoint_id": "ckpt-parent",
  "step": 1000,
  "split": "train",
  "task": "multiply",
  "metric": "gradient_norm_preclip",
  "scope": "block.2",
  "value": 0.42,
  "unit": "l2_norm",
  "sample_count": 1,
  "timestamp_utc": "2026-12-10T00:00:00Z"
}
```

數值為格式示例而非量測。非有限值用獨立狀態欄位表示，避免非法 JSON NaN。

## 6. Diagnostic Engine 與知識庫

知識庫的 HTML 是人類查閱版本；正式引擎應將規則整理成版本化 YAML/JSON，將「文字規則」與「已實作觸發器」分開。175 條規則不是 175 個已完成的自動偵測器。

| ID 前綴 | 分類 | 主要訊號 |
|---|---|---|
| 01 | Loss | 收斂、過擬合、停滯 |
| 02 | Gradient | 梯度消失、爆炸、衝突 |
| 03 | Weight | 凍結、尺度、更新 |
| 04 | Activation | 坍縮、冗餘、離群 |
| 05 | Attention | head、mask、位置 |
| 06 | Architecture | 深度、寬度、FFN |
| 07 | Loop | 循環穩定性、運算預算 |
| 08 | Dataset | 品質、分布、洩漏 |
| 09 | Generalization | 背誦、外推、邊界 |
| 10 | Continual Learning | 遺忘、梯度衝突 |
| 11 | Growth | 權重映射、初始等效 |
| 12 | Pruning | 消融、恢復、效率 |
| 13 | Hyperparameter | LR、batch、optimizer |
| 14 | Numerical / Hardware | AMP、VRAM、通訊 |
| 15 | Mathematical Models | exact match、進位、長度 |

### 6.1 規則合約與示例

```yaml
schema_version: 1
rule_id: '01-07'
revision: 1
name: 訓練停滯
category: loss
status: proposed   # proposed | validated_in_scope | deprecated
applicable_to: [dense_decoder, looped_transformer]
priority: P1
trigger:
  metric: smoothed_training_loss
  relative_improvement_below: 0.001
  window_steps: 1000
  consecutive_windows: 2
  min_samples: 100
  cooldown_steps: 500
  require_finite: true
hypotheses:
  - learning_rate_mismatch
  - gradient_or_update_problem
  - data_or_objective_problem
  - insufficient_capacity
probes:
  - inspect_update_ratio
  - single_batch_overfit
  - lr_sweep
  - capacity_probe
allowed_actions: [tune_lr, tune_optimizer, extend_training, propose_growth]
preconditions: [valid_data, valid_checkpoint]
verification:
  require_all_mandatory_gates: true
  compare_control: true
  measure_total_compute: true
rollback: reject_candidate_keep_parent
confidence: null  # 未取得資料前為 unknown，不是假造機率
```

trigger 值僅為示範。平滑 loss、相對改善率與基準 epsilon 應有明確函數；缺資料時回傳 `unknown`，不能當作未觸發或零值。所有規則需含版本、適用範圍、證據、資源代價、回滾策略；多規則同時觸發時安全優先。

### 6.2 診斷優先級

| Priority | 操作 | 必要證據 |
|---|---|---|
| P0 | 中止非法更新、檢查資料與程式 | 非有限值、形狀錯誤、完整性錯誤 |
| P1 | 最佳化與梯度檢查 | 更新比例、單 batch fit、LR sweep |
| P2 | 資料診斷 | 分布、去重、標註與 split 檢查 |
| P3 | Loss/任務目標 | 指標不一致、任務衝突或捷徑證據 |
| P4 | 架構 probe | 受控深度、寬度、loop 或消融 |
| P5 | 變更實體架構 | 受控候選優於基準且通過 preflight |
| P6 | 架構重新設計 | 既有方案無效、有新假設與明確資源上限 |

單 batch 無法過擬合時先檢查實作，但成功也不代表整體可泛化。Attention entropy、activation 低、權重接近零均非獨立的剪枝依據。

## 7. Experiment Planner：實驗設計與搜尋

每個 trial 自同一父 checkpoint 分支。預先指定唯一主要變因、對照組、預算、主要指標、舊能力保留條件及停止條件。若需交互作用，另設 factorial 實驗，不把多個變因一起變更後的改善歸因給單一變因。

```yaml
trial_id: trial-003
parent_checkpoint: ckpt-parent
hypothesis: insufficient_depth
control: continue_parent_same_token_budget
candidate:
  operation: depth_identity
  target_layers: 10
  unchanged: [hidden_size, tokenizer, dataset_manifest]
comparison:
  primary_metric: dev_exact_match
  fairness: matched_total_compute
  seeds: [17, 23, 41]
  mandatory_regression: true
budget:
  max_optimizer_steps: 2000
  max_gpu_hours: 2.0
  max_trials: 3
stop_conditions: [nonfinite, budget_exhausted, user_stop]
```

示例配置不是實測最佳設定。若選擇等 token 而非等 FLOPs 比較，應同時報告另一個成本指標；多 seed 不能只選最好的結果。可採 successive halving 節省預算，但短期勝者不保證長期較佳，需在相同最終條件複驗。

### 7.1 決策骨架

```python
# 偽代碼：依賴本系統尚待實作的服務
while budget.remaining() and not stop_requested():
    parent = registry.champion()
    observations = trainer.run_bounded_segment(parent)
    if observations.hard_failure:
        halt_with_report(observations)
        break
    hypotheses = diagnostics.evaluate(observations)
    if not hypotheses:
        continue
    plan = planner.propose(hypotheses, history, budget, policy)
    if plan is None:
        break
    for trial in plan.allowed_trials:
        child = sandbox.fork(parent)
        result = executor.run_bounded(child, trial)
        report = verifier.evaluate(result, parent, gate_policy)
        history.append(trial, result, report)
        if policy.accept(report):
            registry.compare_and_swap(parent.id, result.checkpoint_id)
            break
        else:
            registry.reject(result.checkpoint_id)
```

正式程式應處理例外、父版本競爭、重啟、預算預留及交易邊界。這段偽代碼不是可執行引擎。

## 8. Growth Engine：成長與權重轉換

| 算子 | 變更 | 初始函數保持 | 風險 |
|---|---|---|---|
| Depth identity | 插入殘差 identity block | 適用 pre-norm 且殘差分支初始為零時可成立 | 新分支梯度、位置與共享狀態 |
| Layer stacking | 複製既有 block | 一般不保證 | 原函數改變 |
| FFN expansion | 複製或新增 FFN 通道 | 正確成對映射時可成立 | SwiGLU gate/up/down、對稱性 |
| Hidden width expansion | 擴張整個 hidden space | 依架構專用映射 | norm、attention、embedding 耦合 |
| Head expansion | 改變 head/KV 配置 | 不普遍成立 | head dim、GQA、RoPE |
| Loop expansion | 增加共享 block 運算次數 | 不保證，參數可不變 | 過度迭代、長度分布外 |
| Learned morphism | LiGO 類可學習算子 | 依方法 | 訓練算子本身的成本 |

### 8.1 Depth identity（MVP）

對 pre-norm 殘差 block：`x' = x + F(norm(x))`。使新增 attention output projection 與 FFN down projection（含適用 bias）為零，其他內部矩陣正常初始化，初始 block 可為 identity。若存在 post-norm、共享特殊狀態或其他非殘差運算，不可直接假定成立。初期內部矩陣梯度可能為零，輸出投影先更新屬合理現象；應觀察數個更新後是否開始學習。

### 8.2 FFN widening（下一階段）

對簡單 FFN 通道複製輸入權重，對應輸出權重按複製次數分攤。對 SwiGLU 必須同步映射 gate/up 的配對通道與 down 的對應輸入欄；若使用零輸出欄的新通道，應使用能使該欄獲得梯度的初始化。打破對稱時需分辨嚴格初始等效與允許小擾動兩種模式，不能兩者都聲稱完全等效。

### 8.3 成長交易步驟

1. 保存 parent 完整 checkpoint、spec、測試輸出與資源基準。
2. 產生 target spec，adapter 校驗形狀與資源。
3. 建立 child，寫入 mapping manifest（tensor 名稱、slice、operation、dtype）。
4. 驗證 shapes、有限值、共享權重、mask、position 與 state dict。
5. 若算子宣稱初始等效，在 eval mode 比較固定 probe 的 logits，依 dtype 設 `atol/rtol`；對多長度、多 mask、不同 batch 測試。這是有限樣本檢查，不是形式證明。
6. 重新建立 optimizer param groups。未變形參數可依穩定映射遷移 state；新增參數 state 初始化。變形參數採 operator-specific mapping 或重置，不可直接載入錯形狀 state。將策略記入 manifest。
7. 比較輸出與初始 dev gate；依算子允許的初始退化執行 recovery/warmup。
8. 進入正式候選訓練及獨立驗證，未通過則拒絕候選。

## 9. Pruning Engine：結構化剪枝

### 9.1 候選分數與消融

Magnitude `|w|`、Taylor `|w × ∂L/∂w|`、activation-aware、Hessian 近似、單組與聯合消融均可供候選排序。分數不可直接宣稱為因果重要性。消融暫時關閉 block、head 或通道並重新評估；只在 architecture adapter 支援的群組上實體剪除。

### 9.2 剪枝流程

```mermaid
flowchart LR
    A[父模型] --> B[校準資料與重要性]
    B --> C[單組消融]
    C --> D[聯合消融與長尾回歸]
    D --> E[小比例實體剪枝]
    E --> F[恢復訓練 / 蒸餾]
    F --> G[獨立 Gate + 實際效能]
    G -->|通過| H[新版本]
    G -->|失敗| I[回滾 / 降低比例]
```

建議先支援完整 block 與 FFN 結構剪枝。Head/hidden/expert 剪枝需要處理跨矩陣耦合。對 unstructured mask，矩陣形狀不變，不應承諾模型檔案、VRAM 或延遲降低；2:4 等稀疏方式需實際硬體/kernel 支援。每次接受都比較相同 workload 的 latency、throughput、peak VRAM、品質與 recovery 成本。對多個剪枝群組應重新計算重要性，避免累積破壞。

## 10. Distillation、Continual Learning 與課程

蒸餾建議使用正確標籤及凍結 teacher 的分布：

`L = α × L_task + β × T² × KL(p_teacher(T) || p_student(T)) + γ × L_replay`。

此式只是候選 objective；需固定溫度、mask、tokenizer 對齊及 loss 正規化。不同詞彙表不能直接逐 token KL，需明確對齊或改用 sequence-level 方法。教師可能有錯，確定性標籤優先。teacher 在 eval/no-grad 下執行，logits 可在授權訓練集上快取，記錄版本、溫度與資料 hash，禁止由封存測試產生蒸餾資料。

| 問題 | 方案 | 驗證 |
|---|---|---|
| 學 B 忘 A | Replay、蒸餾、分層 LR | A/B 分開回歸 |
| 任務梯度衝突 | 任務取樣、loss 權重、PCGrad 試驗 | 同預算與單任務對照 |
| 新任務不學 | 解凍、適配器或成長 | 可訓練容量與單任務 probe |
| 難度跳升 | Curriculum、混合難度、逐階 Gate | 未見長度、邊界與舊階段 |
| Loop 過多或不足 | 訓練多種 loop count、提前停止研究 | 精度–成本曲線，固定停止上限 |

## 11. 資料治理與驗證隔離

| Split | 使用目的 | 可否供 planner 反覆看結果 |
|---|---|---|
| train | 權重訓練、replay、教師蒸餾 | 是 |
| calibration | activation/pruning probe、數值校準 | 是；不得與封存測試交集 |
| dev | 診斷、超參數及架構選擇 | 是，需監控過度搜尋 |
| regression | 舊能力保留與版本接受 | 可依政策回報；長期輪換與隔離 |
| sealed test | 最終獨立品質報告 | 否；限制評估次數及揭露 |
| OOD test | 新長度、結構與邊界 | 依用途分 dev-OOD 與 sealed-OOD |

所有 split 需資料生成器版本、seed、canonical sample hash、group ID、任務 ID、難度、來源、標註驗證結果及 manifest hash。數學問題須依語義去重，例如 `A×B` 與 `B×A` 可共享 group。動態生成 dev 不能與訓練 seed 共用；封存 test 的 seed 與答案由獨立評估程序保護。若自動系統持續根據某測驗成績改模型，那個測驗已成為開發集，而非獨立最終測試。

## 12. Gate Verifier 與接受政策

### 12.1 Gate 層級

| Gate | 檢查 | 失敗處置 |
|---|---|---|
| G0 Integrity | spec、hash、shape、checkpoint 可載入 | 直接拒絕 |
| G1 Numerical | 有限值、可完成 forward/backward、資源限制 | 中止候選 |
| G2 Equivalence | 宣稱無損成長時的固定 logits probes | 不等效則拒絕該算子模式 |
| G3 Task | 指定任務指標、獨立 dev | 回復訓練或拒絕 |
| G4 Regression | 每個歷史必要任務及長度 | 不允許平均值掩蓋退步 |
| G5 Generalization | dev-OOD、長度、邊界、格式、分組 | 重新診斷 |
| G6 Cost | 目標 workload 的實測成本及總訓練消耗 | 超限拒絕或人工審議 |
| G7 Final | 封存 test、固定評估政策 | 只報告；若失敗則啟動新研究週期並保留新封存集 |

### 12.2 Gate 設定（示例）

```yaml
policy_version: '1.0'
mandatory_gates:
  - task: arithmetic_carry
    split: regression
    metric: exact_match
    threshold: 1.0
    minimum_examples: 300
  - task: target_task
    split: dev
    metric: exact_match
    threshold: 0.95
    minimum_examples: 300
  - task: previous_task
    split: regression
    max_absolute_drop: 0.0
cost:
  max_gpu_hours_per_trial: 2.0
  max_peak_vram_gib_per_device: null # 由實機 preflight 決定
acceptance:
  require_integrity: true
  require_all_mandatory_gates: true
  require_control_comparison: true
  improvement_or_cost_reduction: true
```

門檻與數量只用於說明政策結構，須依風險、任務難度與統計需求校準。`null` 表示尚未設定，正式 run 需填入資源上限。成長接受條件可為品質顯著改善且成本不超預算；剪枝則可為必要能力保留且實測成本下降。不能以同一個 score 抵銷強制 Gate 失敗。

### 12.3 三題全對的盲點

如果題目獨立且代表同一分布、沒有適應性挑選，連續 n 題零失敗時，一側 95% Clopper–Pearson 成功率下界為 `0.05^(1/n)`：3 題約 36.8%，300 題約 99.0%。這是統計示例而非模型保證；相關、重複、分布偏差或搜尋後挑選都會破壞解讀。三題可作 smoke gate，不能替代完整 regression 或 sealed test。

## 13. Checkpoint 與回滾

```text
checkpoint/<content_id>/
  model.safetensors              # 模型權重；格式依 adapter
  architecture.yaml
  optimizer_state.*             # 僅可信來源，安全載入策略
  scheduler_state.json
  scaler_state.json
  rng_state.*
  sampler_state.json            # 資料位置與 epoch 等
  training_state.json           # step、累積狀態、precision 等
  dataset_manifest.json
  morphism_manifest.json        # 若有架構變更
  gate_report.json
  manifest.json                 # 檔案 hash、父 ID、環境與版本
```

正式 checkpoint 盡量在 optimizer step 邊界寫入；若 mid-accumulation 保存，還需梯度累積及資料狀態，否則明確標示不能精確續跑。完整 checkpoint 保存 Python、NumPy、PyTorch CPU/CUDA RNG 與分散式 rank/sampler 狀態。不同硬體、非確定性 kernel 或 world size 變更可能無法位元等效。

原子提交：寫入暫存位置 → 驗證 hash/完整性 → 封存不可變 artifact → DB 交易更新 champion pointer（CAS 檢查父 ID）→ 發出事件。失敗候選不得覆寫 champion；回滾以重新載入父版本為主。未通過的候選可依儲存政策清理，但其 metadata、結果、原因及資源成本保留。

## 14. 本地多 GPU 與資源策略

以目前研究情境的兩台各 128 GB RAM、每台雙 GPU 共 32 GB VRAM 作為可選部署假設；實際可用容量、驅動與卡型由 preflight 讀取。兩張卡的記憶體不是任意合併的單一裝置。跨主機也不是透明的 64 GB VRAM；需分散式方案與網路測試。

| 策略 | 場景 | 限制 |
|---|---|---|
| 單 GPU | MVP、小模型、可重現基準 | 受單卡 VRAM 限制 |
| 獨立 trial / GPU | 不同候選與 seed | 可提高搜尋吞吐，不提高單模型容量 |
| DDP | 每卡容納完整模型與狀態、資料平行 | 梯度同步，模型通常複製 |
| FSDP / ZeRO 類 | 單卡放不下模型及狀態 | 版本、後端、通訊與 CPU offload 成本需驗證 |
| Tensor / Pipeline parallel | 特定大模型與拓撲 | 對架構、kernel 與通訊要求較高 |
| 跨主機 worker pool | 每台獨立完成試驗 | 避免高頻跨機梯度同步；共用版本化 artifacts |

優先使用單卡 MVP，之後以各 GPU 執行獨立 trial 作為容易實作的擴充。若模型本身必須分片，先在相同 workload 實測多卡效率。Windows 原生及 WSL2/Linux 的分散式後端、FlashAttention 支援與套件版本可能不同，未實測前不承諾可用；以 Adapter capability detection 為準。

資源估算需區分權重、梯度、optimizer state、activation、臨時 workspace、allocator reserved 及 teacher。BF16 權重約 2 bytes/參數不等於完整訓練用量。使用 profile 預估後再分配資源；GPU-hours、wall time、token/step 及實際峰值均記錄。

## 15. Experience Store：系統如何累積經驗

經驗是有上下文的實驗證據，不是將規則自動改成真理。以 `(rule_revision, architecture_family, task_family, scale_bucket, optimizer, dataset_hash, action, seed)` 記錄，避免跨不同條件直接合併。

```json
{
  "rule_id": "01-07",
  "rule_revision": 1,
  "hypothesis": "learning_rate_mismatch",
  "experiment_id": "trial-003",
  "parent_checkpoint": "ckpt-parent",
  "action": "lr_sweep",
  "outcome": "inconclusive",
  "gate_report_id": "gate-003",
  "context_hash": "example-context",
  "evidence_ids": ["metric-001", "profile-001"]
}
```

成功率統計需分母、拒絕原因、成本及置信範圍；只在相關適用條件排序候選。若樣本少，標記 insufficient evidence；不能讓某個 LLM 自行編造信心值。新的規則 revision 先在 shadow mode 試驗，經驗收才進 active policy；安全規則與最終 Gate 只允許人工核准修改。以明確的版本差異與回歸測試避免系統逐步偏離目標。

## 16. 專案結構

```text
adaptive-training-system/
├─ configs/
│  ├─ runs/               # 基準與候選訓練配置
│  ├─ architectures/      # 架構 spec
│  ├─ policies/            # 預算與執行權限
│  └─ gates/               # 固定驗收門檻
├─ knowledge_base/
│  ├─ rules/               # 版本化 YAML 規則
│  ├─ schema.json
│  └─ docs/                # HTML 知識庫
├─ src/
│  ├─ orchestrator/
│  ├─ adapters/            # dense / looped
│  ├─ trainer/
│  ├─ telemetry/
│  ├─ diagnostics/
│  ├─ planner/
│  ├─ growth/
│  ├─ pruning/
│  ├─ distillation/
│  ├─ datasets/
│  ├─ verifier/
│  ├─ checkpoint/
│  ├─ resources/
│  ├─ experience/
│  └─ api/
├─ tests/                 # unit, integration, e2e
├─ artifacts/             # immutable checkpoints / reports
├─ runs/                  # logs / metrics / profiling
├─ scripts/               # smoke, benchmark, export
├─ docs/
├─ pyproject.toml
└─ README.md
```

建議使用 SQLite 保存 run/trial/registry/rules/experiences metadata，JSONL 保存 append-only metric events，權重與大型 profile 存檔案系統。多人多機併發時可升級中央 DB 與物件儲存，但應先驗證單機交易與復原。

### 16.1 資料庫核心表

| 表 | 主鍵 | 關鍵欄位 |
|---|---|---|
| runs | run_id | config_hash, policy_version, status, budget |
| trials | trial_id | run_id, parent_id, hypothesis, action, seed, status |
| checkpoints | checkpoint_id | parent_id, arch_hash, artifact_uri, manifest_hash |
| registry | model_id | champion_id, revision |
| metrics | event_id | trial_id, step, metric, scope, value, timestamp |
| gate_reports | report_id | trial_id, checkpoint_id, policy_hash, split_hash, pass |
| rules | rule_id + revision | trigger, scope, status, definition_hash |
| experiences | experience_id | trial_id, rule revision, outcome, context_hash |
| datasets | dataset_id | split, manifest_hash, source, generator_version |
| budgets | budget_id | run_id, allocated, consumed, reserved, unit |

重要索引：trial_id+step、metric+scope、parent_id、run_id+status。不得讓不同版本的 gate report 用於其他 checkpoint。

## 17. API / CLI / Dashboard 合約

以下是預定介面，不代表現在已存在。

| CLI | 功能 |
|---|---|
| `ats preflight --config config.yaml` | 環境、資料、模型、預算檢查 |
| `ats train --config config.yaml` | 啟動有界 run |
| `ats diagnose --run RUN_ID` | 只讀診斷及假設列表 |
| `ats plan --run RUN_ID` | 產生候選與資源估算 |
| `ats evaluate --checkpoint ID --gate dev` | 評估非封存 Gate |
| `ats compare --baseline A --candidate B` | 品質、成本、架構差異 |
| `ats resume --run RUN_ID` | 從合法 checkpoint 續跑 |
| `ats stop --run RUN_ID` | 安全中斷 |
| `ats rollback --model ID --checkpoint ID` | 依權限更新 pointer |
| `ats export --run RUN_ID` | 匯出實驗報告 |

API：`GET /runs/{id}`, `GET /runs/{id}/metrics`, `GET /runs/{id}/diagnostics`, `GET /trials/{id}`, `GET /checkpoints/{id}`, `POST /runs`, `POST /runs/{id}/stop`, `POST /trials/{id}/approve`。寫操作須有授權、idempotency key 與 audit log；封存 test 不提供一般 API。

Dashboard 顯示：run 狀態、Loss/Accuracy、每層梯度、VRAM/速度、架構版本樹、觸發規則及證據、實驗對照、每任務 Gate、累積成本、停止與回滾。若資料不足必須顯示 unknown，不可畫假實測數據。

## 18. 自動化政策與安全護欄

- `observe_only`：只收集與診斷；`suggest`：產生計畫；`auto_bounded`：執行允許的有界試驗；`manual_approve`：高成本或未驗證算子需核准。
- 預先限制 run/trial 的 GPU-hours、步數、記憶體、磁碟、最大試驗數、最大連續失敗數及階段時限，避免無限擴張或訓練。
- 不允許 LLM 產生任意 shell command 並直接執行；動作透過 typed allowlist、validated config、sandbox worker。
- 模型 checkpoint 載入僅使用可信格式與來源；避免不可信 pickle 任意執行。對 optimizer 等必要狀態限制來源。
- Worker 原則上無需網路、個人檔案及任意目錄寫入權；限制到實驗 workspace，輸入唯讀，輸出分支獨立。
- 使用者可停止，系統保留最後有效 checkpoint。預算耗盡不擅自提高上限。
- 每個候選只能根據批准的 gate policy 判定，不能自行修改評估程式、資料分割或標註。
- 若發現資料洩漏、完整性錯誤或非有限數值，先隔離並定位問題，不以跳過所有問題樣本冒充訓練成功。

## 19. NeuroRSA 與其他演算法任務的套用示例

這是研究範例，不是已確認可破解 RSA 的方案。數學任務的關鍵是把正向運算、逆運算、質數驗證及因數分解分開。對 RSA 模數，不能要求 C 為質數；在採用兩個不同質數的簡化規格時，C=pq 本身為合數。若使用 `not RSA`，應明確定義它指不符合資料集的模數形式，還是完整 RSA 公私鑰規格；僅給 C 不足以驗證完整金鑰的全部條件。另應區分 `unknown`（求解失敗）與 `not RSA`（證明或確認不合規）。

| 階段 | 能力 | 必要驗證 |
|---|---|---|
| A0 | 二進位表示、進位、借位 | 合成運算與邊界案例 |
| A1 | 加減乘除 | 整數精確答案、除法餘數與除零規則 |
| A2 | 長度泛化 | 未見長度、合法格式及對稱性 |
| B0 | 質數/合數分類 | 確定性或明確誤差界的驗證器 |
| B1 | 小型因數分解 | 因數乘積、合法範圍、質數條件 |
| B2 | 更大整數的研究 | 成功率與運算成本曲線，對照傳統演算法 |

數學資料需採 canonical encoding，避免重複與等價輸入洩漏。`p,q` 可按排序 canonicalize 以免交換次序誤判。質數判定的可信程度應依驗證器（證書或具明確條件的概率測試）記錄。不得把「沒有在預算內找到因數」等同「不是兩質數乘積」。

沿用研究中的 progressive curriculum 思路，但原先每階段三題只能作煙霧測試。各階段需獨立大樣本測驗、邊界與 OOD、舊階段回歸。128/256/512/1024/2048/3072/4096 位元可作資料分桶，是否推進由研究結果與預算決定，不承諾全部可達 100%。不以無限訓練作停止政策。

### 19.1 公平實驗

| 組別 | 策略 | 目的 |
|---|---|---|
| A | 固定 100M 從零開始 | 基準 |
| B | 10M → 30M → 100M | 測漸進成長 |
| C | 300M → 100M 剪枝及恢復 | 測大模型壓縮 |
| D | 10M → 300M → 100M | 測 grow-and-prune |

參數量為假設起點；對比相同最終參數量、相同資料規則、多 seed、匹配總 FLOPs 或完整報告不同成本。另做固定算力與固定最終架構兩種比較；若無法等成本，不應宣稱某策略效率較高。評估完全正確率、分布外、成本、峰值 VRAM、失敗率及舊能力。

## 20. 開發路線圖與驗收

| Phase | 實作範圍 | 驗收條件 |
|---|---|---|
| 0 | Dataset、Trainer、基準、checkpoint | 單 batch fit、已知小任務、完整 resume 測試 |
| 1 | Telemetry、Dashboard、P0/P1 診斷 | 可注入 NaN、optimizer 漏參數、LR 異常並記錄；未確定原因回 unknown |
| 2 | Planner、budget、control、Gate | 同父版本分支、硬門檻拒絕、超預算停止、實驗紀錄完整 |
| 3 | Identity depth growth | 適用架構初始 logits probes 通過，新層可更新，失敗不覆寫父模型 |
| 4 | FFN expand / structured prune | 對應矩陣正確、聯合消融、實體參數計數下降、實測效能與能力報告 |
| 5 | Distillation、replay、continual | 舊任務回歸與 teacher/ground-truth 對照 |
| 6 | Loop / width / head 搜尋 | 架構專用測試、等算力基準、長度外推 |
| 7 | Experience Store 與多 worker | 可重現決策、併發安全、歷史排序不跨適用範圍濫用 |
| 8 | 高階成長算子與自動 NAS | 經驗證的搜索空間、成本控制、封存最終評估 |

MVP 不應一次實作 175 條自動觸發器。建議先落地非有限值、梯度/更新異常、單 batch fit、過擬合、停滯、舊任務回歸、深度等效性及 block 消融這些可直接量測的規則，再擴大。

### 20.1 測試矩陣

| 測試類型 | 案例 | 通過標準 |
|---|---|---|
| Unit | spec 不合法、rule 缺資料、metric finite | 拒絕或 unknown，無例外狀態漏出 |
| Unit | FFN gate/up/down 對齊、identity block | 形狀合法、有限 logits probes 等效 |
| Unit | Gate 邊界、數學輸出解析 | exact match 與 verifier 正確 |
| Integration | optimizer param group 遷移 | 新參數可更新、舊狀態策略可查 |
| Integration | Dataloader/RNG/checkpoint resume | 在指定環境與容差下相符 |
| Integration | dataset leakage/group split | 交集時 preflight 阻擋 |
| Integration | NaN、OOM、I/O failure | 拒絕候選，champion 保持不變 |
| Integration | 兩 worker 競爭 commit | CAS 保證單一合法 champion |
| E2E | 基準→診斷→成長→Gate→commit | 完整 lineage、metrics、成本、證據 |
| E2E | 剪枝→能力下降→rollback | 不覆寫父模型、失敗原因可查 |
| E2E | 預算耗盡/使用者停止 | 不新增 trial、保存合法狀態 |
| E2E | sealed test 隔離 | 訓練及 planner 無題目/答案存取權 |
| Performance | 單/多卡與各 workload | 報告實測，不以參數量推測加速 |

### 20.2 Definition of Done

- [ ] 每次訓練都有完整配置、seed、資料版本與可追溯 checkpoint。
- [ ] 自動決策附觸發規則、觀察數值、假設、對照與驗收結果。
- [ ] 每個成長/剪枝操作有 adapter 白名單、mapping manifest、失敗回滾。
- [ ] 每個強制 Gate 個別通過，不以總平均掩蓋回歸。
- [ ] 評估資料隔離、封存評估無權限外洩漏。
- [ ] 失敗實驗計入成本且可重現；不以挑選最佳 seed 冒充穩定提升。
- [ ] 中斷、超限、非有限數值不會破壞正式版本。
- [ ] 報告清楚區分觀測事實、工程假設、推論與未驗證事項。

## 21. 研究參考與待驗證事項

以下沿用前文提到的研究方向與公開參考，未在本次文件製作中逐篇重新查證或重現實驗。正式開發應鎖定依賴版本、確認論文及程式碼適用條件。

- [Google Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) — 訓練調參與實驗流程。
- [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) — 訓練排查與小規模驗證。
- [Net2Net](https://arxiv.org/abs/1511.05641) — 函數保持擴張。
- [LiGO](https://arxiv.org/abs/2303.00980) — 可學習成長算子。
- [LEMON](https://arxiv.org/abs/2310.07999) — Transformer 無損擴張研究。
- [LLM-Pruner](https://arxiv.org/abs/2305.11627) — 結構化剪枝。
- [SliceGPT](https://arxiv.org/abs/2401.15024) — 表徵維度壓縮。
- [NVIDIA Minitron](https://github.com/NVlabs/Minitron) — 剪枝與蒸餾。
- [Grokking](https://arxiv.org/abs/2201.02177) — 延遲泛化研究。
- [PCGrad](https://arxiv.org/abs/2001.06782) — 多任務梯度衝突。
- [PyTorch AMP](https://pytorch.org/docs/stable/amp.html) — 混合精度訓練。

**下一步：** 以 Phase 0–3 為 MVP，先完成固定架構的可信基準、診斷、獨立 Gate 及可回滾深度成長，再測試剪枝和經驗自適應。整個系統的價值取決於是否能在相同研究資源下，穩定且可重現地優於人工或固定訓練基準，而非自主修改架構的次數。
