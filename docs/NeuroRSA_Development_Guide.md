# NeuroRSA — 完整開發指南

> 文件版本：v0.1.0-design  
> 專案類型：本地端數學神經網路研究平台  
> 文件狀態：開發規格與驗收指南；尚未完成實作或硬體效能測試  
> 適用對象：專案開發者、研究人員、Coding Agent

---

## 0. 文件使用方式

本文件整合 NeuroRSA 已確定的研究目的、數學定義、訓練資料、模型架構、推論引擎、API、雙機多 GPU 管理、實驗方法與開發驗收規格。已實作功能與實測證據以 [SDD](NeuroRSA_SDD.md) 為準；新課程以 [七級 Checkpoint 規格](NeuroRSA_Curriculum_Checkpoint_Spec.md) 為準，優先於本文早期的研究階段或週期存檔提案。

- **已確定需求**：NeuroRSA 從零訓練；使用自有推論引擎；支援正向乘法、反向分解、未知欄位補全及非法關係辨識；推論不使用 Temperature 或隨機抽樣；可透過本地 API 使用。
- **設計決策**：以下的模型寬度、層數、迴圈次數、資料比例、API 欄位與工程方案是起始規格，可透過版本控制與對照實驗調整。
- **研究假設**：神經網路可能學到有利於數論運算的高維表徵；尚無本專案的實驗證據證明此假設，更不能保證能有效分解 RSA-2048。
- **範圍限制**：第一階段僅使用自行生成的小整數及受控的數學研究資料。不得以輸入容量、訓練 Loss、模型信心或小整數成功率宣稱具備大整數求解能力。

---

## 1. 專案宗旨與不可違反的原則

NeuroRSA 的核心研究問題是：能否透過表徵學習，使神經網路自主形成某種有利於精確整數運算的內部數學結構，而不是由人類預先指定所有運算步驟？

研究靈感來自傅立葉變換改變訊號表徵，以及神經網路語音合成自主學習複雜特徵的能力。但語音可以接受近似，精確整數運算不能；高維表徵也不必然降低計算複雜度。

### 1.1 強制原則

1. 從隨機初始化權重開始，不微調現成 LLM。
2. 基準組只使用原始數字、任務欄位、位元位置及正確答案，不把 Log、FFT、餘數、候選質數表等數學特徵預先塞入模型輸入。
3. 神經網路學習與確定性驗證分離。資料生成可使用傳統整數運算；驗證器只能驗證，不得替模型補出未知答案。
4. 正向、反向、補全與分類共用同一套模型權重；另設單任務對照組。
5. 推論採確定性解碼，不提供 Temperature、Top-k sampling 或 Top-p sampling。
6. 無法求解不是非法輸入。必須區分 `not RSA`、`not_solved` 與 `unsupported`。
7. 所有實驗必須可追溯：資料版本、模型設定、隨機種子、Checkpoint、軟硬體環境及評測結果都要保存。
8. 不得把未實測的模擬數據、預期成功率或模型容量展示成已完成成果。
9. 不得把高維視覺化的群集或相關性直接解釋成新的數學演算法，必須另做因果干預及泛化驗證。

---

## 2. 硬體與運行環境

### 2.1 已知硬體

| 資源 | Node A | Node B | 合計 |
|---|---:|---:|---:|
| RAM | 128 GB | 128 GB | 256 GB |
| GPU 數量 | 2 | 2 | 4 |
| VRAM | 32 GB | 32 GB | 64 GB |
| 單卡 VRAM | 暫按 16 GB × 2 | 暫按 16 GB × 2 | 四個獨立記憶體空間 |

64 GB VRAM 不能直接視為單張 64 GB 顯卡。CPU 型號、GPU 實際型號、PCIe 拓撲、LAN 頻寬及磁碟速度尚未確認；不得預先承諾訓練時間或加速倍數。

### 2.2 軟體堆疊

| 功能 | 技術選型 |
|---|---|
| 作業環境 | Windows 11；需要 Linux CUDA 生態時採 WSL2 |
| 開發語言 | Python |
| 訓練、推論運算 | PyTorch / CUDA |
| 精確整數 | Python int；必要時 GMP / gmpy2 |
| 權重格式 | SafeTensors |
| 資料處理 | NumPy、分片資料檔或記憶體映射 |
| API | FastAPI / Uvicorn |
| 實驗管理 | SQLite、JSONL、TensorBoard（選配） |
| 分析 | NumPy、SciPy、scikit-learn、PyTorch hooks |
| 管理介面 | HTML、JavaScript、Plotly、WebSocket |
| GPU 監控 | NVML |
| 多 GPU | 獨立 Worker；後續視需求加入 PyTorch DDP |
| 原生運算最佳化 | 後續評估 torch.compile、C++、CUDA、Triton |

版本策略：建立第一台可運作環境後，鎖定 Python、PyTorch、CUDA 相容組合及相依套件，產生 lockfile。兩台機器使用相同專案 commit 及環境設定。實際相容版本須於部署時確認。

---

## 3. 整體系統設計

```mermaid
flowchart TD
    UI[NeuroRSA Studio / CLI / API Client] --> O[Orchestrator]
    O --> T[NeuroRSA Trainer]
    O --> R[NeuroRSA Runtime]
    D[Data Engine] --> S[Dataset Split and Task Generator]
    S --> E[Shared Numerical Encoder]
    E --> T
    T --> M[NeuroRSA Model Core]
    M --> L[Loss and Optimizer]
    L --> T
    T --> CK[Training Checkpoint]
    T --> P[Model Exporter: .nrsa]
    P --> R
    R --> E2[Shared Numerical Encoder]
    E2 --> M2[Loaded Model Core]
    M2 --> DE[Deterministic Decoder]
    DE --> V[Independent Verifier]
    V --> OUT[API Response]
    M --> I[Neural Inspector]
    M2 --> I
    V --> B[Benchmark Engine]
    I --> LOG[Experiment Repository]
    B --> LOG
    LOG --> UI
```

Trainer 和 Runtime 共用模型類別、編碼器、解碼器及規格版本，但 Runtime 不依賴訓練資料庫、Optimizer 或 Trainer 程序。

| 模組 | 職責 |
|---|---|
| NeuroRSA DataEngine | 生成標註資料、任務遮罩、資料隔離 |
| NeuroRSA Trainer | 訓練、損失、優化、Checkpoint、匯出 |
| NeuroRSA Runtime | 載入權重、執行模型、循環控制、狀態管理 |
| NeuroRSA Verifier | 檢查模型提供的候選答案與可證實的非法條件 |
| NeuroRSA Inspector | 探測神經元、隱藏狀態與模型運算 |
| NeuroRSA Benchmark | 正確率、泛化、效能與資源評測 |
| NeuroRSA Orchestrator | 雙機與 GPU Worker 調度 |
| NeuroRSA Server | 本地 REST API、模型管理 |
| NeuroRSA Studio | 訓練、推論、監控及實驗比較 |

---

## 4. 數學定義與輸入輸出契約

### 4.1 合法關係

NeuroRSA V0.1 定義：

$$A\times B=C,\quad A,B\in\mathbb P,\quad A\neq B.$$

A、B 必須為兩個不同的正質數；C 必須是兩者的乘積，因此 C 不是質數。本規格中的 `RSA` 是簡化的數學關係類別，不等同於完整 RSA 公私鑰、安全性判定或實際密碼標準合規性。

反向輸出時規範 A < B，以消除排列歧義；使用者已指定 A、B 欄位時保留欄位順序，不因順序不同判為非法。第一版不額外排除質數 2；若日後研究範圍限定奇質數，須以明確的模型 policy 宣告，而非暗中改標籤。

### 4.2 任務定義

| 任務 | 已知欄位 | 未知欄位 | 預期功能 |
|---|---|---|---|
| `multiply` | A、B | C | 正向乘法 |
| `factor` | C | A、B | 反向分解 |
| `complete_a` | B、C | A | 補全 A |
| `complete_b` | A、C | B | 補全 B |
| `validate` | A、B、C | 無 | 驗證完整關係 |
| `classify` | C | 不要求數值輸出 | 辨識是否符合合法形式 |

同一模型支援上述任務。`factor` 與 `classify` 的可見欄位相同，可共用一次模型前向；API 任務決定是否回傳候選數字。其他遮罩組合（例如僅提供 A 或完全無輸入）不在 V0.1 支援範圍。

### 4.3 使用範例（預期行為，非實測）

| 輸入 | 結果 |
|---|---|
| `11*13` | `143` |
| `143` | `11*13` |
| A=11, C=143 | B=13 |
| `13*11` | `143` |
| `12*13` | `not RSA` |
| `11*11` | `not RSA` |
| `17` | `not RSA` |
| `30` | `not RSA`（含三個質因數） |
| `121` | `not RSA`（重複質因數） |
| A=11, B=13, C=145 | `not RSA` |
| `145` | `5*29`（與上一行不同任務） |
| 合法關係但模型答錯或沒有可靠證明 | `not_solved` |
| 輸入超過模型容量 | `unsupported` |

### 4.4 對外狀態碼

| status | 意義 |
|---|---|
| `RSA` | 合法性已經驗證；數值任務的完整答案也已驗證 |
| `not RSA` | 有獨立、可靠的數學依據證明無合法補全 |
| `not_solved` | 模型未能提出可驗證答案，或分類未獲獨立證實 |
| `unsupported` | 超出模型支援的位元容量或任務範圍 |
| `invalid_request` | JSON 格式、輸入型別、任務欄位不合法 |
| `error` | 模型載入、運算或系統故障 |

非正整數若能明確判定其數學非法性，回傳 `not RSA`；不能解析的文字、浮點數等是 `invalid_request`。範圍外的合法數字不能標記為 `not RSA`。

---

## 5. 訓練資料引擎（Data Engine）

### 5.1 資料來源

第一版不依賴外部下載的大型 RSA 資料表。CPU 產生受控小整數資料；GPU 專注模型運算。所有樣本以精確整數表示，資料生成端可以使用質數判斷及精確乘法建立真值。

資料分為：合法完整關係、可證明的非法關係、每個任務的遮罩後標註資料。

```json
{
  "schema_version": 1,
  "sample_id": "toy-000001",
  "task": "factor",
  "input": {"a": null, "b": null, "c": "143"},
  "target": {"a": "11", "b": "13", "c": "143"},
  "label": "RSA",
  "split": "train",
  "width": {"a": 4, "b": 4, "c": 8}
}
```

負樣本例：

```json
{
  "schema_version": 1,
  "sample_id": "toy-000002",
  "task": "multiply",
  "input": {"a": "12", "b": "13", "c": null},
  "target": null,
  "label": "not RSA",
  "negative_reason": "composite_operand",
  "split": "train",
  "width": {"a": 4, "b": 4, "c": 8}
}
```

`target`、`label`、`negative_reason`、資料來源、質數生成器 ID 等均為監督或分析資訊，不得意外進入模型輸入。對外 JSON 整數一律用十進位字串或 `null`，不可依賴 JavaScript Number 儲存大整數。

### 5.2 樣本類別與初始比例

| 類別 | 建議比例 |
|---|---:|
| 合法質數乘積 | 50% |
| 非質數因數 | 15% |
| 錯誤乘積關係 | 15% |
| C 本身為質數 | 10% |
| 含多個質因數 | 5% |
| 其他非法情形（含重複質因數） | 5% |

比例是待測超參數，並非真實數字分布。必須分任務統計正負樣本，控制位元容量、奇偶性、數值範圍與資料來源的偏差。不得讓模型僅利用 padding 或 generator ID 就能猜出類別。

### 5.3 遮罩後重新定義真值

**完整資料的標籤不能直接複製到遮罩後的資料。**

例如 11×13=145 是非法關係，但只給 C=145 則存在合法解 5×29；同樣，如果遮掉錯誤的 C，已知 11、13 本身也有合法解。因此正確標籤必須依可見欄位是否存在合法補全重新產生。

V0.1 優先使用依任務生成的資料，避免任意遮罩造成錯標。對小整數可使用離線完整枚舉或獨立真值程序驗證每個樣本；此程序只能存在於資料生成及離線評測，不得成為推論答案來源。

### 5.4 資料集切分

先決定 split，再生成相關資料與所有衍生任務。禁止先混合所有任務再隨機切分。

| 評測集 | 隔離條件 | 目的 |
|---|---|---|
| Train | 訓練專用質數與組合 | 學習 |
| Validation | 獨立樣本或獨立質數集合 | 超參數及模型選擇 |
| Test A | 未見過的 C | 基本泛化 |
| Test B | A、B 均未出現在訓練資料中 | 排除質數記憶 |
| Test C | 未訓練過的位元長度 | 長度泛化 |
| Test D | 分布、任務及負樣本對照 | 排除資料捷徑 |

資料隔離規則：

- 使用 canonical `(min(a,b), max(a,b), c)` 和 task-aware input key 去重；相同完整數學關係的衍生任務不跨 split。
- Test B 的相關因數也不得透過負樣本、輔助任務或資料預處理洩漏至訓練。
- Test A、B、C 各自保留固定 manifest 與 checksum。測試集不得參與選模或調參。
- 小位元範圍的唯一樣本數有限，記錄 unique_count、重複次數、各質數使用頻率；不能把重複取樣當作新的數學資訊。
- 不透過觀察最終測試結果反覆修改訓練集；應另設 development test 或重新建立封存的最終測試集。

### 5.5 資料儲存與吞吐

```text
CPU generators -> bounded RAM queue -> collator -> pinned memory (optional) -> GPU batch
                      |
                      +-> fixed dataset shards / manifest / checksum
```

固定測試集應儲存；訓練集可按 seed 即時產生，或以分片快取避免 CPU 供料不及。記錄 queue wait、生成速度與 GPU utilization。Checkpoint 保存 sampler/seed/資料游標，必要時保存分片版本，以便恢復訓練。

---

## 6. 數字編碼與張量規格

### 6.1 Token 定義

| ID | Token |
|---:|---|
| 0 | BIT_0 |
| 1 | BIT_1 |
| 2 | MASK |
| 3 | PAD |
| 4 | CLS |

V0.1 使用 binary、固定欄位容量、MSB first（最高有效位在前）。已知數字左側補真實的 0；`PAD` 僅用於 batch 中超出該樣本欄位容量的位置。`MASK` 是待預測的未知有效位元，必須參與雙向 Attention。

例如 11×13=143：

```text
完整:    [CLS] 1011 1101 10001111
正向:    [CLS] 1011 1101 MMMMMMMM
反向:    [CLS] MMMM MMMM 10001111
補全 B:  [CLS] 1011 MMMM 10001111
```

### 6.2 Embedding

$$E=E_{bit}+E_{position}+E_{field}+E_{width}.$$

- Bit embedding：token ID。
- Position：欄位內位元權重（以最低有效位為 index 0 計算，不受左側補零影響）。
- Field：CLS、A、B、C。
- Width：公開的欄位容量，不可提供未知答案的真實位元長度，避免標籤洩漏。

位置採可延伸的編碼方式，例如固定 sinusoidal position embedding；RoPE 可做對照。若使用有限的 learned position table 或 width table，超出已建表容量的推論不得宣稱長度泛化。所有編碼方式與上限寫入模型 manifest。

### 6.3 張量契約

| Tensor | Shape | 說明 |
|---|---|---|
| input_ids | `[B,S]` | 整數 token ID |
| field_ids | `[B,S]` | 欄位 ID |
| bit_positions | `[B,S]` | 位元位置 |
| width_ids / width_features | 規格化後的 `[B,S]` 或 `[B,S,d]` | 公開欄位容量資訊 |
| attention_mask | `[B,S]` | 非 PAD 的有效位置 |
| target_bits | `[B,S]` | 0/1；無監督位置忽略 |
| numeric_loss_mask | `[B,S]` | 合法樣本的未知位元 |
| class_target | `[B]` | 0=not RSA、1=RSA |
| hidden_state | `[B,S,d]` | 浮點高維狀態 |
| bit_logits | `[B,S,2]` | 位元輸出分數 |
| class_logits | `[B,2]` | 分類輸出分數 |

`B` 表示 batch size，與數學欄位 B 不同。`S=1+w_A+w_B+w_C`。

### 6.4 容量與實際能力分離

等長欄位容量示意（A、B 各為 C 欄位的一半）：

| C 欄位容量 | A / B 欄位容量 | S |
|---:|---:|---:|
| 16 | 8 / 8 | 33 |
| 32 | 16 / 16 | 65 |
| 64 | 32 / 32 | 129 |
| 128 | 64 / 64 | 257 |
| 512 | 256 / 256 | 1025 |
| 2048 | 1024 / 1024 | 4097 |

此表只是介面容量計算，不是訓練階段承諾。V0.1 實驗使用小整數欄位容量；支援不等長因數時應透過 manifest 宣告不同欄位寬度，或擴充編碼規格。對僅有 C 的請求，如果模型欄位容納不了其因數且未取得證明，不能將它判成 `not RSA`。

數值絕不可先轉成單一 FP32/BF16 scalar：原始整數資訊會因有限精度而遺失。模型內部 embedding 使用浮點數不影響輸入序列對整數的精確表示。

---

## 7. 神經網路核心（Neural Core）

### 7.1 主力架構

NeuroRSA-Base 採用 Masked Numerical Bidirectional Looped Transformer，從隨機權重開始。

```mermaid
flowchart TD
    X[CLS plus A B C bit tokens] --> EMB[Bit / Position / Field / Width Embedding]
    EMB --> H0[Initial state H0]
    H0 --> F[Shared recurrent core: K blocks]
    H0 --> F
    F --> HT[Updated hidden state Ht]
    HT -->|next loop| F
    HT --> CH[CLS classification head]
    HT --> NH[Per-position bit prediction head]
    CH --> CL[2 class logits]
    NH --> NL[S x 2 bit logits]
```

$$H_0=\operatorname{Encode}(X),\qquad H_{t+1}=F_\theta(H_t,H_0).$$

$$Y_t=\operatorname{Decode}(H_t).$$

每一輪接續上一輪的隱藏狀態，不能重置為原始輸入。原始輸入表徵 H0 保留在 Runtime，避免已知條件因循環被完全覆寫。

### 7.2 具體運算規格（起始提案）

使用 Pre-Norm Transformer Block：

$$U=X+\operatorname{Attention}(\operatorname{RMSNorm}(X))$$
$$Y=U+\operatorname{FFN}(\operatorname{RMSNorm}(U)).$$

雙向 Attention 可關注所有非 PAD 位置；遮罩未知值不是 causal mask。FFN 採用兩個 Linear layer 與 GELU。每個共享迴圈由 K 個不同實體 Block 組成，跨迴圈重用同一組 Block 權重。

H0 注入採可替換模組。初始工程提案：第一輪從 H0 開始；後續使用 `x = h + alpha * h0` 進入共享核心，其中 alpha 是配置的純量（例如 0.1），另設 alpha=0 的對照組。是否有助於穩定性與學習須實驗驗證。最終以實際模型 class 為準，訓練與推論不得使用不同注入規則。

### 7.3 NeuroRSA-Base 初始設定

| 參數 | 起始值 |
|---|---|
| hidden_size | 512 |
| attention_heads | 8 |
| head_dimension | 64 |
| physical_blocks | 4 |
| ffn_size | 2048 |
| train_loops | 4 |
| effective_depth | 16 |
| activation | GELU |
| normalization | RMSNorm |
| dropout | 0.0（另做對照） |
| precision | BF16 autocast；若不支援則 FP32 或合適的 FP16 設定 |
| optimizer | AdamW |
| learning_rate | 3e-4 |
| micro_batch_size | 32 起步，依實際 VRAM 調整 |
| gradient_clip_norm | 1.0 |

核心參數量估算：標準多頭 Attention 加 4 倍 FFN 約為 `12*K*d²`，以 d=512、K=4 計算約 12.6M；不含 embedding、輸出頭、norm 和其他參數。

以 BF16 權重估算約 25.2 MB；若採每參數 16 bytes 的簡化訓練狀態估算約 202 MB。不含 activation、CUDA 工作區、注意力暫存、梯度累積額外配置等。實際峰值顯存必須由 profiler 測得。

### 7.4 對照模型

| Model | 用途 |
|---|---|
| MLP Baseline | 基本非線性映射對照 |
| Standard Transformer | 無迴圈共享，與主模型比較 |
| Looped Transformer | 主研究模型 |
| Latent Architecture | 後續可替換的高維架構研究組 |

參數量相同與運算量相同是兩種不同的公平比較，應各自安排；不能只比較物理層數。

---

## 8. 損失函數與訓練流程

### 8.1 雙輸出頭

分類頭讀取 CLS 隱藏向量，產生 `RSA / not RSA` 兩個 logits。數值頭從各位置隱藏向量產生 `0 / 1` 兩個 logits。保留原始 logits，不需要在模型 forward 內手工套 Softmax 才能使用 Cross Entropy。

$$L=\lambda_c L_{class}+\lambda_n L_{numeric}.$$

- `L_class`：所有有效樣本的 class cross entropy。
- `L_numeric`：只針對合法樣本且被遮罩的有效位元計算 cross entropy；先依樣本正規化，再依任務平均，避免長序列與反向任務不合理地支配 Loss。
- 沒有數值監督的 batch，numeric loss 為 0（不可對空 Tensor 取平均造成 NaN）。
- 初始 `lambda_c=lambda_n=1.0`，依獨立評測調整；分類與數值各自記錄 Loss。
- 完整 `validate` 樣本無未知位元，只計算分類 Loss。
- 第一版不加入額外的乘積一致性 Loss；若後續使用必須標示為新的數學先驗對照組。

### 8.2 概念訓練迴圈（通用／單容量示意）

以下示意的週期存檔不適用於七級課程。七級課程不得在最終門檻前寫任何可續訓狀態。

```python
# Pseudocode: interface specification, not a runnable implementation.
for batch in loader:
    model.train()
    with autocast_if_supported():
        output = model(batch.inputs, loops=config.train_loops)
        class_loss = classification_ce(output.class_logits, batch.class_target)
        numeric_loss = masked_numeric_ce(
            output.bit_logits, batch.target_bits, batch.numeric_loss_mask
        )
        loss = config.lambda_c * class_loss + config.lambda_n * numeric_loss
    backward_and_accumulate(loss)
    if accumulation_boundary():
        unscale_gradients_if_required()
        clip_grad_norm(config.gradient_clip_norm)
        optimizer_step()
        zero_grad()
    log_metrics()
    if evaluation_boundary():
        evaluate_on_validation_split()
        save_checkpoint_at_optimizer_boundary()
```

上述為行為規格，並非已完成程式碼。實際 FP16 GradScaler、梯度累積的 Loss normalization、DDP reduction 與 optimizer skip 邏輯必須單元測試。

### 8.3 Checkpoint（通用／單容量）

必須保存：模型權重、Optimizer state、LR scheduler（若啟用）、GradScaler（若啟用）、全域 step、epoch、資料版本及 sampler cursor、Python/NumPy/PyTorch CPU/CUDA RNG states、設定 hash、程式 commit、環境資訊與最新驗證結果。

優先在 optimizer step 邊界保存；若要支援在梯度累積中途保存，必須另存未提交梯度與累積計數。採暫存檔寫入、校驗後原子替換；不得讓訓練中斷破壞最後有效 Checkpoint。

### 8.4 歷史原型研究階段與停止條件

下列小整數是早期獨立原型範例，不是七級課程的前置關卡；16 bit 資料僅歸檔，不參與新課程。

| 階段 | 工作內容 | 進階條件 |
|---|---|---|
| P0 | 小型模加法、精確乘法等校正任務 | 資料、Loss、編解碼與評測工具正確 |
| P1 | 自行生成的小型整數關係學習（例如 12–16 bit） | 記錄獨立測試表現，排除洩漏 |
| P2 | 小整數範圍擴展（例如 18–24 bit） | 能評估未見質數，而非只記憶資料 |
| P3 | 受控長度泛化與架構對照（例如 26–32 bit） | 固定預算比較，確認結果可重現 |
| P4 | 機制解釋與研究結論 | 建立可支持或推翻研究假設的證據 |

每一階段在開始前設定 max_steps、GPU-hour budget、validation interval、patience、最低樣本數及測試方法。若獨立泛化停滯，不可只因訓練 Loss 下降就判為成功。研究預算用盡可停止並報告負結果。更大的欄位容量屬後續研究，不以 RSA-2048 求解作為 V0.1 驗收門檻。

---

### 8.5 七級課程與驗收（尚未實作）

- 同一模型與 optimizer 按 128 → 256 → 512 → 1024 → 2048 → 3072 → 4096 bit 前進；16 bit 不納入訓練、存檔驗收或盲測。現行單容量模式不變。
- 成功輪次累加 A、B、C、D、E。每個新題組每級 3 題；七級合計依序為 21／42／63／84／105 題。失敗重試沿用已鎖定的清單，不得換題或推進題組。
- 逐級全對才能升階，最後須以同一份候選權重重驗七級，每級分解完整配對 100% 才能提交。中途只能記錄非權重的進度與指標；不准落盤 checkpoint、optimizer、RNG 恢復狀態或模型匯出。
- 每級至少 540 組不重複正關係指訓練分割，不含衍生題或負例。訓練集、獨立驗收題庫、正式盲測保持分離；正式盲測 4,480 題，不作為存檔門檻。見 [v3 資料指南](evaluation/DATASETS_V3.md) 與 [驗收規格](NeuroRSA_Curriculum_Checkpoint_Spec.md)。

## 9. 確定性推論：Temperature 與機率問題

### 9.1 原則

NeuroRSA 是數學關係預測器，不是以隨機取樣生成文字的 LLM。

| 機制 | V0.1 規格 |
|---|---|
| Temperature | 不提供 |
| Top-k / Top-p sampling | 不使用 |
| 隨機輸出 sampling | 不使用 |
| Argmax | 固定解碼策略 |
| Softmax | 分析機率時可使用；解碼非必需 |
| Cross Entropy | 基準訓練採用 |
| 隨機初始化與資料取樣 | 訓練使用，需記錄 seed |
| Dropout | 基準組 0；推論一律 eval mode |

給定一個未知位元的 logits `(z0,z1)`，直接選擇最大分數索引。如果兩者完全相等，固定選擇較小 token ID。正溫度縮放不改變 logits 排序，故不需要該控制參數。

**確定性不等於正確性。** 相同輸入得到同一個答案，仍可能每次都答錯。模型的 Softmax 分數也不等於經校準的實際正確率。

假設每一位元的正確率均為 99%，且錯誤相互獨立，n 個位元全部正確的機率為 `0.99^n`。這是說明 Exact Match 重要性的假設模型，不是 NeuroRSA 的實測成功率。

### 9.2 可重現推論要求

- `model.eval()` 與 `torch.inference_mode()`。
- 固定 model checksum、runtime version、loop count、編碼規格、運算精度與 backend。
- 禁用 dropout、sampling、隨機狀態修改及未宣告的運算分支。
- 提供 deterministic mode，使用支援的確定性運算設定，對不支援的算子明確報錯或標記限制。
- 固定環境反覆執行的 decoded output 應一致。跨 GPU、驅動、不同精度或 batch shape 的 bitwise 一致性不能未經測試就保證。
- logits 的細微數值差異與 decoded output 的差異必須分開量測。

---

## 10. NeuroRSA Runtime 推論引擎

### 10.1 執行流程

```mermaid
flowchart TD
    IN[Request] --> PA[Parse and validate schema]
    PA --> CAP{Supported input and task?}
    CAP -->|No| UNS[invalid_request or unsupported]
    CAP -->|Yes| EN[Numerical Encoder]
    EN --> LOAD[Loaded model on assigned GPU]
    LOAD --> ST[Initialize hidden state]
    ST --> LOOP[Execute shared blocks for configured loops]
    LOOP --> DEC[Argmax and exact integer decode]
    DEC --> VE[Independent verifier]
    VE --> OK{Proof available?}
    OK -->|Valid| RSA[RSA]
    OK -->|Invalid relation proven| NR[not RSA]
    OK -->|Unknown or incorrect candidate| NS[not_solved]
```

第一版固定迴圈次數，不使用自行宣稱的高維「收斂」作為答對的依據。研究模式可逐輪輸出預測與 state trace；正常推論模式不保存所有 Activation。超出訓練迴圈數的運行能力須另行測試，不能假設更多迴圈必然更好。

### 10.2 模組介面

| 元件 | 主要責任 |
|---|---|
| ModelLoader | 驗證 manifest、hash、架構版本；strict 載入權重 |
| ModelRegistry | 註冊受信任的模型類別與算子 |
| NumericalEncoder | 將整數及未知欄位轉換成 Tensor |
| GraphExecutor | 執行受支援的神經網路運算 |
| LoopController | 執行配置的迴圈數、停止及資源限制 |
| StateManager | H0/Ht 保存、還原、trace、debug fork |
| OutputDecoder | Argmax、位元轉整數、保留已知欄位 |
| Verifier | 獨立驗證候選結果，不替模型求解 |
| GPUManager | GPU 配置、記憶體管理、Worker 生命週期 |
| RuntimeService | request queue、timeout、錯誤處理及回應 |

V0.1 建議用 Python + PyTorch 執行已註冊的架構，不先實作一套任意圖 DSL 或 CUDA 函式庫。後續確認瓶頸後再加入 graph compiler 或自訂算子。

### 10.3 State Manager

正常模式保留 H0、目前 Ht、必要的 tensor metadata；除錯模式允許 snapshot、restore、trace、compare、ablation。Snapshot 至少包含 model checksum、request fingerprint、loop index、encoder/architecture version、shape、dtype、device-independent tensor data。

不允許將不同模型、不同輸入或不同規格的 snapshot 混用。循環雙向 Attention 會更新所有位置的隱藏狀態，不能直接套用一般自回歸 LLM 的 KV cache 假設。

### 10.4 Verifier 規格（不可替代模型求解）

驗證器只檢查模型或請求已提供的值：正整數、相異性、質數條件及乘積等式。正向候選 C、補全候選 A/B、反向候選 A/B 均由模型提供。

- 小整數研究使用可確定的質數判定及精確整數乘法。
- 若未來擴充大數範圍，probable-prime 檢查不能冒充確定性質數證明；應區分 `exact`、`probable`、`unknown` 等證據等級。未達 API 宣告證據要求時不能回傳 `verified: true`。
- 對只有 C 的請求，錯誤的候選分解、分類頭信心高、逾時或搜尋不到答案，都不能證明 C 非法。
- 合法候選可由驗證器確認，不應被錯誤的分類頭否決；需記錄 classification/numerical disagreement。
- 對明顯非法的已知條件可直接回傳 `not RSA`，但記錄判斷來源為 verifier，而不是模型學會分類。
- 分類評測應保存 raw model prediction；正式 API 的 verified status 另行評測，避免把 verifier 的能力計入模型。
- 不得在 Runtime 內悄悄呼叫傳統因數分解器、查答案表或將乘除法算出的未知欄位冒充神經網路輸出。

### 10.5 推論引擎效能演進

| 階段 | 後端 | 目標 |
|---|---|---|
| V0.1 | PyTorch eager / CUDA | 正確、可觀測、可重現 |
| V0.2 | 依實測評估 torch.compile | 降低運算調度開銷 |
| V0.3 | 特定 C++ / CUDA / Triton 算子 | 最佳化已測得的熱點 |
| 後續 | Native Runtime（若必要） | 降低部署相依與提升效率 |

---

## 11. 自訂模型套件與版本管理

`NeuroRSA-Base-v0.1.nrsa` 第一版可為目錄套件；後續可使用 ZIP 封裝。不要在早期自行實作類似 GGUF 的二進位權重格式。

```text
NeuroRSA-Base-v0.1.nrsa/
├── manifest.json
├── architecture.json
├── weights.safetensors
├── encoder.json
├── decoder.json
├── runtime.json
├── training_info.json
└── benchmark.json
```

manifest 至少包括：format_version、model_id、architecture_id、architecture_version、encoder_version、decoder_version、policy_version、supported_tasks、width_limits、tested_widths、default_loops、trained_loops、dtype、weights_sha256、training_run_id、benchmark status。

`width_limits` 表示可接受的格式容量；`tested_widths` 表示實際測試過的範圍，兩者必須分開。benchmark 若尚未完成則明確寫入 `not_evaluated`，不可填入虛構成功率。

模型套件不應包含任意可執行 Python 或 pickle 權重；載入器只接受註冊架構及已驗證的 Tensor 格式。拒絕不相容、hash 不符、權重 shape 不符的套件。若接受 ZIP 應限制解壓大小及路徑，防止越界寫檔。

---

## 12. 本地 API 與 CLI

### 12.1 使用方式

服務預設只監聽 `127.0.0.1:8088`。若需要 Node B 或區域網路其他程式存取，再開啟 LAN 監聽，限制來源及使用 API key。不得預設暴露至網際網路。

```bash
# 預定 CLI 語法；尚未實作
neurorsa list
neurorsa load ./models/NeuroRSA-Base-v0.1.nrsa
neurorsa serve --host 127.0.0.1 --port 8088
neurorsa run NeuroRSA-Base "11*13"
neurorsa run NeuroRSA-Base "143"
```

CLI 解析 `11*13` 為 A/B 已知；單一整數解析為 C 已知。禁止使用 `eval()` 解析輸入，只接受明確的整數與有限運算符文法。

### 12.2 Endpoint 規格

| Method | Path | 用途 |
|---|---|---|
| GET | `/v1/models` | 列出模型與能力 |
| POST | `/v1/models/load` | 從受信任模型目錄載入 |
| POST | `/v1/models/unload` | 釋放模型 |
| POST | `/v1/solve` | 正向、反向、補全、完整關係驗證 |
| POST | `/v1/classify` | 只回傳分類及驗證資訊 |
| POST | `/v1/inspect` | 除錯模式內部狀態探測 |
| GET | `/v1/status` | Worker、GPU、Runtime 狀態 |
| GET | `/health` | 健康檢查 |
| POST | `/v1/chat/completions` | 後續選配的 OpenAI 風格 adapter |

OpenAI 風格 adapter 不等於通用聊天模型；只解析支援的數學關係。建議正式程式直接呼叫 `/v1/solve`，或將其封裝成 Agent 工具，而非把 NeuroRSA 當一般語言模型。

### 12.3 Request schema

```json
{
  "model": "NeuroRSA-Base",
  "a": null,
  "b": null,
  "c": "143"
}
```

`a/b/c` 必須明確提供，未知用 `null`。可選 `task`，若提供必須與欄位組合一致。`loops` 僅在受控研究模式可調，正式服務使用模型預設值。不得接受 Temperature 等抽樣參數並假裝它們有效。

正向請求：

```json
{"model":"NeuroRSA-Base","a":"11","b":"13","c":null}
```

### 12.4 Response schema

以下都是預期回應範例，不代表模型已完成訓練。

```json
{
  "model": "NeuroRSA-Base",
  "task": "factor",
  "status": "RSA",
  "a": "11",
  "b": "13",
  "c": "143",
  "verified": true,
  "verification_level": "exact",
  "model_prediction": "RSA",
  "answer_source": "neural_model",
  "reason": null,
  "loops_executed": 4
}
```

非法輸入：

```json
{
  "model": "NeuroRSA-Base",
  "task": "multiply",
  "status": "not RSA",
  "a": "12",
  "b": "13",
  "c": null,
  "verified": true,
  "verification_level": "exact",
  "model_prediction": null,
  "answer_source": "verifier",
  "reason": "composite_operand"
}
```

無法求解：

```json
{
  "model": "NeuroRSA-Base",
  "task": "factor",
  "status": "not_solved",
  "a": null,
  "b": null,
  "c": "143",
  "verified": false,
  "verification_level": "unknown",
  "model_prediction": "RSA",
  "answer_source": null,
  "reason": "candidate_not_verified"
}
```

正式回應不將錯誤候選填入已驗證答案欄位；可在隔離的 debug endpoint 提供候選與 logits。`model_prediction` 可為 null，表示在 preflight 已完成非法判定而未執行模型。所有模型答對率應以真的執行模型的離線評測為準。

HTTP：合法但 `not_solved`、`not RSA` 為正常業務結果；格式錯誤使用 4xx；模型不可用、Worker timeout 或系統故障使用相應錯誤碼，不能回傳假的數學結論。設定 request size、佇列、迴圈上限、timeout 與存取權限。

---

## 13. 雙機四 GPU Orchestrator

```mermaid
flowchart TD
    O[Node A: Central Orchestrator] --> A0[Node A GPU0: Worker 0]
    O --> A1[Node A GPU1: Worker 1]
    O --> B0[Node B GPU0: Worker 2]
    O --> B1[Node B GPU1: Worker 3]
    A0 --> REP[Experiment Repository]
    A1 --> REP
    B0 --> REP
    B1 --> REP
    REP --> S[Studio Dashboard]
```

### 13.1 運行模式

| 模式 | 說明 |
|---|---|
| Independent（預設） | 每張 GPU 獨立跑一個架構、seed 或參數組合 |
| Dual GPU DDP | 同一台兩張卡訓練同一模型；兩台可跑兩種實驗 |
| Four GPU DDP | 跨機同步梯度；僅在 backend 相容及網路效能實測後啟用 |
| Inference Pool | 每張 GPU 可載入模型副本，並行處理獨立請求 |

DDP 為資料平行，每張卡仍需放得下自己的模型與訓練狀態；若模型本身放不下單卡才另評估模型切分。初期不引入跨機模型平行。

### 13.2 Worker 契約

Worker 必須回報 worker_id、node_id、GPU ID、VRAM total/free、heartbeat、run_id、status、steps、samples/sec、memory peak、最後 checkpoint 及錯誤訊息。

狀態機：`idle -> reserved -> running -> pausing -> paused / completed / failed / cancelled`。任務分配使用唯一 run_id、lease 與心跳；Worker 斷線不可被默認為任務成功。重試應從有效 Checkpoint 啟動並避免兩個 Worker 同時寫同一 run 目錄。

第一階段不用複雜叢集框架；在兩台本地機器各啟動一組 GPU Worker，透過 LAN API 交換小量設定與狀態，訓練資料盡量由本地 CPU 產生，模型產物附 checksum 同步。

---

## 14. Neural Inspector 與科學評測

### 14.1 內部探測功能

| 工具 | 目的 |
|---|---|
| Activation heatmap | 逐層逐輪記錄神經元活動 |
| PCA / UMAP | 探索高維向量在低維投影的結構 |
| SVD / FFT | 探索有效秩、頻譜；FFT 軸須明確定義 |
| Attention map | 觀察不同位元與欄位的資訊交互 |
| Linear probe | 測量隱藏狀態是否含可解碼的數學特徵 |
| Activation patching | 替換或干預內部狀態，量測因果影響 |
| Layer / head ablation | 評估特定模組對輸出的必要性 |
| Loop trace | 比較每一輪輸出、state norm、delta norm、cosine similarity |

先在小型已知規律的模加法等研究任務校正工具。PCA 群集不證明因果；Attention 權重不等於完整推理過程；隱藏狀態收斂不等於答案正確；FFT 峰值不代表發現了傅立葉分解演算法。所有這些都需要對照及干預實驗。

### 14.2 指標定義

| 指標 | 定義 |
|---|---|
| Bit Accuracy | 合法數值任務的未知有效位元預測正確比例 |
| Exact Match | 所有要求的未知數字完全正確的樣本比例 |
| Verified Answer Rate | 模型候選經獨立驗證通過的樣本比例 |
| Classification Accuracy | raw classification head 的正確比例 |
| False Acceptance / Rejection | 非法被判合法 / 合法被判非法的比例，分別報告分母 |
| Coverage | 有已驗證結論的請求占比 |
| not_solved Rate | 未能驗證的請求占比 |
| Unseen Number / Prime Accuracy | 各獨立 split 的 Exact Match |
| Length Generalization | 未訓練長度的評測結果 |
| Loop Effectiveness | 在指定迴圈配置下正確率與資源差異 |
| Throughput | samples/sec 或 requests/sec |
| Latency | p50/p95；分別記錄模型與驗證時間 |
| Memory Peak | CPU RAM / GPU VRAM 峰值 |
| Compute Cost | GPU 時間、實測或明確估算的運算量 |

分類與求解不能互相替代。報告每一任務、長度、split、負樣本種類的樣本數、成功數、錯誤數及未解數。對二元成功率可附 Wilson 信賴區間；小樣本或零成功均不得擴大解釋。

### 14.3 對照實驗與假設

| 假設 | 評估方法 |
|---|---|
| H1：模型形成有用的數學表徵 | Probe + 因果干預 + 未見資料 |
| H2：共享迴圈改善學習 | 標準 Transformer 與 Looped 的參數/運算預算對照 |
| H3：多任務學習具有價值 | 多任務與單任務模型對照 |
| H4：模型具有真正的數值泛化 | 未見質數、未見長度、資料捷徑對照 |
| H5：更高維度不只是增加記憶能力 | 比較 width、模型大小與訓練/驗證差距 |

每種主要配置盡可能使用多個固定 seed；明確列出預算限制。可在相同的小整數研究資料上比較簡單統計基準、記憶表與傳統精確方法的成本，但不得把這些方法的輸出混入模型推論。若主張計算複雜度改善，還需計入訓練、編碼、模型大小、推論、驗證與資料成本，不能由少量實驗直接推論漸近複雜度。

---

## 15. NeuroRSA Studio

### 15.1 頁面設計

| 頁面 | 功能 |
|---|---|
| Overview | 雙機狀態、GPU 溫度、VRAM、RAM、當前任務 |
| Training | 建立 run、超參數、啟動、暫停、恢復、終止 |
| Inference | Model selector、A/B/C 輸入、狀態、驗證證據 |
| Inspector | 逐層與逐輪探測、熱力圖、SVD/PCA 等 |
| Models | 模型版本、hash、能力範圍、載入與卸載 |
| Datasets | split、唯一樣本、資料分布、資料洩漏檢查 |
| Experiments | Loss、Exact Match、seed、配置與對照比較 |
| Logs | 錯誤、事件、Worker 心跳與 Checkpoint |

Dashboard 不使用假數據作為預設實績。空白狀態顯示 `not evaluated`；若提供 demo 模式，畫面明確標示「模擬」。UI 不得直接呼叫任意 shell；所有操作透過驗證過的 API。

### 15.2 重要 UI 區分

推論頁分開顯示 Model prediction（神經網路原始判斷）、Verified result（獨立驗證）、Execution time 與 Evidence level。不能讓 `not_solved` 看起來像 `not RSA`。訓練頁分開顯示 forward/reverse/complete/classification loss 及各自的驗證成功率，不只展示總 Loss。

---

## 16. 專案目錄規格

```text
NeuroRSA/
├── README.md
├── DEVELOPMENT_GUIDE.md
├── pyproject.toml
├── requirements.lock
├── configs/
│   ├── model.yaml
│   ├── training.yaml
│   ├── inference.yaml
│   └── cluster.yaml
├── neurorsa/
│   ├── core/
│   │   ├── model.py
│   │   ├── embedding.py
│   │   ├── attention.py
│   │   ├── recurrent.py
│   │   ├── output_heads.py
│   │   └── registry.py
│   ├── data/
│   │   ├── generator.py
│   │   ├── encoder.py
│   │   ├── tasks.py
│   │   ├── dataset.py
│   │   └── split_manager.py
│   ├── training/
│   │   ├── trainer.py
│   │   ├── loss.py
│   │   ├── checkpoint.py
│   │   └── exporter.py
│   ├── runtime/
│   │   ├── engine.py
│   │   ├── model_loader.py
│   │   ├── executor.py
│   │   ├── state_manager.py
│   │   ├── loop_controller.py
│   │   ├── decoder.py
│   │   └── gpu_manager.py
│   ├── verifier/
│   │   ├── arithmetic.py
│   │   ├── primality.py
│   │   └── validation.py
│   ├── inspector/
│   │   ├── activation.py
│   │   ├── spectral.py
│   │   ├── latent_space.py
│   │   ├── ablation.py
│   │   └── debugger.py
│   ├── evaluation/
│   │   ├── benchmark.py
│   │   ├── metrics.py
│   │   └── generalization.py
│   ├── distributed/
│   │   ├── orchestrator.py
│   │   ├── scheduler.py
│   │   └── worker.py
│   ├── api/
│   │   ├── server.py
│   │   ├── routes.py
│   │   └── schemas.py
│   └── cli.py
├── studio/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── tests/
│   ├── unit/
│   ├── integration/
│   └── regression/
├── models/
├── datasets/
├── checkpoints/
├── experiments/
└── logs/
```

實驗產物依 `run_id` 存放，不能覆寫其他實驗。Git 管理原始碼、設定與文件；大型模型、資料集、Checkpoint 和敏感 API key 不提交至 Git。

### 16.1 起始設定範例

```yaml
# configs/model.yaml — proposed schema
schema_version: 1
model_id: NeuroRSA-Base
architecture: bidirectional_looped_transformer
width:
  a: 8
  b: 8
  c: 16
hidden_size: 512
attention_heads: 8
physical_blocks: 4
ffn_size: 2048
position_encoding: sinusoidal
activation: gelu
norm: rmsnorm
h0_injection_alpha: 0.1
train_loops: 4
default_inference_loops: 4
dropout: 0.0
```

```yaml
# configs/training.yaml — proposed schema
seed: 42
optimizer: adamw
learning_rate: 0.0003
micro_batch_size: 32
gradient_accumulation_steps: 1
gradient_clip_norm: 1.0
precision: bf16_if_supported
lambda_class: 1.0
lambda_numeric: 1.0
# Budget, evaluation cadence and sampling quotas must be set per run.
```

```yaml
# configs/inference.yaml — proposed schema
host: 127.0.0.1
port: 8088
decoder: argmax
tie_break: lowest_token_id
deterministic: true
allow_sampling: false
allow_solver_fallback: false
verify_candidates: true
required_verification_level: exact
trace_activations: false
```

以上 YAML 為設定契約草案，開發時須實作 schema validation 並將實際可用欄位寫入文件；不能把它們當作已驗證的執行設定。

---

## 17. 開發階段與驗收清單

### Phase 1 — Numerical Foundation

- [ ] 實作輸入解析、任務規格、數學合法性及狀態碼。
- [ ] 實作整數編解碼；所有支援範圍 round-trip 完全一致。
- [ ] 實作受控正負樣本及 task-aware 標籤生成。
- [ ] 驗證遮罩後重新標註（145 回歸案例）。
- [ ] 驗證資料隔離及唯一樣本數；沒有 train/test leakage。
- [ ] 建立獨立驗證器；確認不會產生模型未知答案。

### Phase 2 — Neural Core

- [ ] MLP 與 Standard Transformer 基準模型可運行。
- [ ] Looped Transformer 可執行 K 個共享 Block 與多輪狀態更新。
- [ ] CLS 分類及 per-bit 數值輸出 shape 正確。
- [ ] PAD 與 MASK 行為正確，已知欄位不被錯誤覆寫。
- [ ] 確認迴圈重用同一組權重，不意外複製參數。
- [ ] 小型 batch 可正常 forward/backward，Loss 有限且無 NaN。

### Phase 3 — Trainer

- [ ] 訓練可啟動、停止、保存及恢復。
- [ ] Loss 只監督正確位置，空 mask 情形處理正確。
- [ ] 固定資料與 seed 的 smoke test 可重現。
- [ ] 匯出 `.nrsa` 並成功 strict reload。
- [ ] 保存各任務獨立 metrics 與資料 manifest。

### Phase 4 — Runtime / API

- [ ] Runtime 在不啟動 Trainer 的情況下載入模型。
- [ ] 訓練端 eval 與 Runtime 在相同配置下 logits/decoded output 一致（浮點比較允許明確容差）。
- [ ] 同一輸入重複推論，正式輸出可重現。
- [ ] 正向、反向、補全、分類、驗證 endpoints 正常回傳。
- [ ] 錯誤候選、非法資料、未解、超出容量、模型故障互相區分。
- [ ] 無 Temperature/sampling，無傳統 solver fallback。
- [ ] CLI 及 HTTP 接口可用；超大整數字串不失真。

### Phase 5 — Studio / Inspector

- [ ] Dashboard 能反映實際 run、GPU 與 metrics。
- [ ] 可檢視固定樣本的每輪 hidden state 與模型預測。
- [ ] 可保存與恢復合法 state snapshot。
- [ ] Debug 模式不影響正常 Runtime 的權重或未經授權的請求。

### Phase 6 — Dual-node GPU Workers

- [ ] 兩台機器各可識別兩張 GPU。
- [ ] 四個 Worker 可獨立執行不同 run。
- [ ] Worker 中斷、恢復及 Checkpoint 衝突測試通過。
- [ ] 若啟用 DDP，先量測單卡、同機雙卡及跨機效能，並驗證梯度同步正確。

### Phase 7 — Research Evaluation

- [ ] 完成單任務、多任務、無迴圈、共享迴圈的對照。
- [ ] 測量未見數字、未見質數、未見長度的表現。
- [ ] 進行表徵探測與必要的因果驗證。
- [ ] 保存實驗正負結果、資源成本及不確定性。
- [ ] 清楚區分「平台已可用」與「模型學會某項能力」。

V0.1 工程驗收以端到端資料、訓練、模型匯出、推論、驗證與實驗可追溯為準，不要求神經網路一定能學會新的數學演算法。研究結果應由評測決定，而不是將成功寫死在驗收條件中。

---

## 18. 必要回歸測試

| Test ID | 測試內容 | 預期 |
|---|---|---|
| ENC-001 | 0/1/最大支援整數編解碼 | 精確 round-trip |
| ENC-002 | MASK 與 PAD | MASK 可參與運算，PAD 不參與監督 |
| ENC-003 | 未知欄位 embedding | 不洩漏真實答案長度 |
| DATA-001 | 11×13=145 遮罩後只給 145 | 合法真值，不沿用非法標籤 |
| DATA-002 | 正負樣本的衍生資料跨 split 檢查 | 無不允許的重疊 |
| DATA-003 | 固定資料 manifest 重新載入 | hash 相符 |
| LOSS-001 | 所有樣本均非法或沒有未知欄位 | numeric loss=0，無 NaN |
| CORE-001 | 多輪共享運算 | 參數數量不因迴圈增加 |
| CORE-002 | 上一輪 hidden state | 下一輪確實接續而非重置 |
| VERIFY-001 | 提供 11、13、143 的候選 | 通過 |
| VERIFY-002 | 12、13 或 11、11 | 可證明非法 |
| VERIFY-003 | 給 C=143，模型提出 11、17 | not_solved；不可代解 |
| VERIFY-004 | C=143，模型分類 not RSA 但無非法證據 | not_solved，不能誤拒 |
| VERIFY-005 | 模型分類錯誤但候選 11、13 正確 | RSA，記錄 head disagreement |
| VERIFY-006 | 只有 C=145 | 不因另一個錯誤完整關係而判非法 |
| API-001 | 超出模型容量 | unsupported |
| API-002 | 無效 JSON 或不支援的欄位 | invalid_request |
| API-003 | 模型逾時或未載入 | error；不可回傳 not RSA |
| DET-001 | 固定模型、輸入及環境重複執行 | 解碼一致 |
| CKPT-001 | 保存後恢復訓練 | step、資料與 optimizer 狀態正確 |
| MODEL-001 | 錯誤 hash / shape / architecture version | 拒絕載入 |
| WORKER-001 | Worker crash / stale heartbeat | 任務可追蹤且不誤標完成 |

Verifier 回歸測試可使用人工注入候選答案，不必等待神經網路訓練成功；但這些測試不得列入模型求解成功率。

---

## 19. Coding Agent 開發規範

本文件可作為 Coding Agent 的專案開發依據。Agent 必須遵守以下工程要求：

1. 先讀取本指南及現有程式，再提出最小實作範圍；按 Phase 推進，不直接跳到四卡分散式與原生 CUDA。
2. 每次修改先確認 data/model/runtime 的介面契約；不得自行變更數學合法性與 status 語意。
3. 每項功能必須配套測試，先跑單元測試再跑 integration；未執行的測試標示未執行，不能宣稱 PASS。
4. 模型訓練成功、API 正常與數學求解成功是三個不同結果。不得用 mock 或傳統求解器隱藏模型失敗。
5. 權重、資料、配置、Checkpoint 與執行環境使用可追蹤版本，保留變更紀錄。不得覆寫有效模型或原始資料集。
6. 正式服務預設本地監聽，權限最小化。涉及遠端服務或外部資源的額外操作需先取得明確授權。
7. 不在未經同意的情況下引入付費服務或外部 AI API。訓練、推論與主要分析均以本地 GPU 為目標。
8. 遇到阻礙應回報具體錯誤、測試證據、可能原因及下一步，不捏造效能、樣本或研究結果。

每個開發階段應輸出：變更檔案、執行過的測試、測試結果、已知限制、待確認決策與下一個 milestone。對設計規格的變更應建立決策紀錄（ADR）。

---

## 20. 研究結論與未決事項

### 已確認需求

- 專案名稱 NeuroRSA。
- 雙桌機各 128 GB RAM、32 GB VRAM；共四張 GPU（單卡 16 GB 為目前硬體規劃假設）。
- 自有數學神經網路與獨立推論引擎。
- 同一模型支援 `A×B→C`、`C→A,B`、補全與分類。
- 非法數學關係可回傳 `not RSA`；未證實時保留 `not_solved`。
- 不使用 Temperature 及隨機抽樣，保留 logits 作為分析資料。
- 提供本地 API、模型管理、訓練與推論監控。

### 待實測或確認

- 四張 GPU 的實際型號、BF16 支援、PCIe 與跨機 LAN 效能。
- 模型尺寸、迴圈次數、資料比例、Loss 權重是否適合研究。
- 實際 VRAM、訓練速度、吞吐量、模型延遲與耗電成本。
- 是否存在有用的自主高維數學表徵；是否具有真正的未見資料泛化能力。
- 是否有必要從 PyTorch 遷移到自訂原生 Runtime。

### 最終判斷標準

NeuroRSA 可以成功成為一套可重現的數學神經網路研究平台，即使實驗未發現新的求解機制。若最終僅觀察到記憶、近似或泛化失敗，也應保存為有效的負面結果。

本專案的真正價值不是預設神經網路能突破既有密碼學，而是以透明、精確、可重現的實驗，確認它在什麼條件下學到數學結構、什麼條件下失敗，以及其計算成本是否具有研究意義。

---

## 附錄：開發參考入口

以下為建議查閱的技術文件與背景研究入口，並非本指南已完成最新版本相容性查證或獨立重現的聲明。

- PyTorch documentation：<https://docs.pytorch.org/>
- FastAPI：<https://fastapi.tiangolo.com/>
- SafeTensors：<https://huggingface.co/docs/safetensors/>
- Python integer types：<https://docs.python.org/3/library/stdtypes.html#numeric-types-int-float-complex>
- Progress Measures for Grokking via Mechanistic Interpretability：<https://arxiv.org/abs/2301.05217>（模加法表徵研究，不代表 RSA 分解已被解決。）
- Integer Factorization with Compositional Distributed Representations：<https://arxiv.org/abs/2203.00920>（高維表徵研究背景；並非 NeuroRSA 的指定模型實作。）

