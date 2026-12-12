# NeuroRSA v0.1

NeuroRSA 是整數關係（RSA 分解／乘法）的神經網路研究平台：模型從隨機權重開始，使用二進位輸入，所有答案都要通過獨立整數驗證。平台提供五個執行面——**正式七級課程**、**三層自適應訓練迴圈**、**自主調參研究迴路**、**Studio 工作檯與 Agent API**、**跨機叢集**。

本文件描述**目前程式實際提供的架構與用法**（2026-12-11 依程式碼、`--help` 與實測整理；舊版「七級課程尚未實作」的說法已過時）。

- 設計規格：[完整自適應訓練系統架構](docs/Adaptive_Training_System_Architecture.md) · [SDD](docs/NeuroRSA_SDD.md) · [開發指南](docs/NeuroRSA_Development_Guide.md) · [模型參數導覽](docs/NeuroRSA_Model_Parameters_Guide.md)
- 正式課程：[七級 Checkpoint 規格](docs/NeuroRSA_Curriculum_Checkpoint_Spec.md) · [資料集 v3](evaluation/DATASETS_V3.md) · [驗收與盲測](evaluation/CURRICULUM_DATA_README.md)
- 自主研究：[研究契約 `program.md`](docs/program.md) · [LLM 提案器架構](docs/llm-proposer-architecture.md)
- Agent 操作：[docs/AGENTS.md](docs/AGENTS.md)

## 現況速覽（實測）

| 項目 | 狀態 | 證據 |
| --- | --- | --- |
| 七級正式課程（128→4096 bit） | **已實作** | `neurorsa course` 子命令、`neurorsa/curriculum.py`（733 行）、`tests/test_curriculum.py` 15 passed、`tests/test_course_studio.py` |
| 自適應迴圈 V0.1（控制器研究軌） | 已實作，**不落盤權重** | `neurorsa/adaptive.py`（1,005 行）；`run_plan.json` 自寫 `"persistence": "no weights…"` |
| 自適應研究 V1.0（會變強的這條） | 已實作：逐輪落盤＋incumbent＋rollback＋可無限輪＋`--resume` | `neurorsa/adaptive_v1.py`（1,490 行） |
| 自主調參演化迴路 | 已實作（含 LLM／hybrid 提案器） | `tools/autoresearch.py`（1,134 行）＋ `tools/autoresearch_core/`（14 模組） |
| Studio 工作檯 | 已實作，預設訓練模式為 `evolving` | `neurorsa/studio.py`（2,239 行） |
| 跨機叢集 | 已實作 | `neurorsa/cluster.py`、`neurorsa/worker.py`、CLI `orchestrator/worker/cluster-*` |

## 安裝與兩個環境

需要 Python 3.11 以上。預設本機服務位於 [127.0.0.1:8088](http://127.0.0.1:8088/)。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e '.[dev]'
.\.venv\Scripts\neurorsa studio
```

- **CPU 重現環境**：[requirements.lock](requirements.lock)（基準 Windows 11、Python 3.14.7、PyTorch CPU）。
- **CUDA 環境**（訓練用）：[requirements-cuda.lock](requirements-cuda.lock)（基準 Windows 11、Python 3.12.13、PyTorch CUDA 12.8）。用 uv 重建：

```powershell
uv venv .venv-cuda --python 3.12.13
uv pip install --python .\.venv-cuda\Scripts\python.exe -r requirements-cuda.lock -e .
```

- Windows 可雙擊 `STRAT_UI.bat` 開 Studio（自動挑 CUDA 環境並重用已運行中的服務）；`STOP_UI.bat` 停止 8088，`STOP_UI.bat 18089` 指定連接埠。若 Studio 正在訓練／研究／保存／匯出，停止腳本會拒絕並要求先暫停。
- Studio 與獨立推論 API 預設共用連接埠，`--port` 可指定其他連接埠。

> **從自動化環境（排程、CI、agent terminal）啟動必帶 `env -u PYTHONPATH`**：父行程 export 的 `PYTHONPATH` 會蓋掉 venv 自己的 site-packages，症狀是 `No module named 'numpy._core._multiarray_umath'`。範例：`env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe -m neurorsa.cli course …`。`tools/autoresearch.py` 對子程式已自帶 `sanitized_env()`，其他入口要自行消毒。

## 程式架構

架構圖與資料流（可重繪）：[`docs/architecture/architecture.png`](docs/architecture/architecture.png)，改內容跑 `docs\architecture\render_flow.py`（只動檔案開頭的 DATA BLOCK）。

`neurorsa/` 約 11.7k 行（行數為 2026-12-11 實測）：

| 模組 | 行數 | 職責 |
| --- | --- | --- |
| `studio.py` | 2,384 | Studio 工作檯與 Agent API：訓練／研究監控、自適應研究、匯出、維護（含實驗紀錄刪除） |
| `adaptive_v1.py` | 1,490 | **自適應研究 V1.0**：隔離合成算術切分上的可續跑課程研究；分支、評選、回滾、成長／剪枝 |
| `adaptive.py` | 1,005 | **自適應迴圈 V0.1**：觀察→診斷→決策→改下一輪混合→再評（控制器研究軌，不寫權重） |
| `training.py` | 770 | 單容量訓練：多卡／CPU 混合、OOM 接手、Checkpoint、控制檔、環境快照 |
| `curriculum.py` | 733 | **七級正式課程**：一模型一 optimizer，最終提交前不落盤權重 |
| `model_growth.py` | 509 | 成長／剪枝算子：identity 區塊、Net2Net 式複製、寬度／FFN／注意力變形、MoE 專家 |
| `primality.py` | 464 | 獨立質數辨認研究軌（`task=prime`，不屬 RSA 七級） |
| `cli.py` | 437 | 22 個子命令的入口 |
| `arithmetic.py` | 377 | 四則運算資料族（add／sub／mul／div） |
| `model.py` | 366 | 模型本體（Standard／Looped Transformer、MLP Mixer）與 `ModelConfig` |
| `diagnostics.py` | 353 | ANLS V0.2 診斷：梯度分層、單批擬合探測、錯誤分類、遺忘率 |
| `artifact.py` | 343 | `.nrsa` 套件格式：format 2、SHA-256、架構與 tensor shape 驗證 |
| `external_data.py` | 265 | 外部 ABC 資料匯入（ZIP／CSV／JSONL、去重、切分隔離） |
| `cluster.py` | 260 | 叢集協調器：lease／心跳、每 run 單一訓練寫入者 |
| `server.py` | 249 | 正式推論 HTTP API |
| `runtime.py` | 225 | 執行期環境：執行緒數、決定性演算、裝置解析、環境快照 |
| `data.py` · `dataset_store.py` | 201 · 166 | 資料載入與封存（含跨 split 重疊檢查） |
| `benchmark.py` | 184 | 評測統計：完全正確率、Wilson CI、逐任務分解 |
| `worker.py` | 155 | 叢集 Worker：執行派工、上傳產物雜湊 |
| `research.py` | 144 | 固定 split 的模型對照與表徵干預 |
| `telemetry.py` | 139 | 遙測事件與 GPU／VRAM 量測 |
| `domain.py` · `encoding.py` · `quantization.py` | 108 · 43 · 55 | 數學域（質數、因數）、二進位編碼、QAT 精度表 |
| `learned_growth.py` | 101 | 學習式成長策略（LiGO 式通道映射） |
| `adaptive_sampling.py` · `adaptive_factor.py` | 69 · 60 | `train --sampling adaptive` 的取樣策略、16 位元因數資料目錄 |

工具面 `tools/`：`autoresearch.py`＋`autoresearch_core/`（自主調參迴路）、`sweep.py`（形狀掃描）、`generate_dataset.py`／`generate_primes.py`／`check_dataset.py`（資料與質數產製、驗證）、`gpu_bench.py`／`cpu_bench.py`、`anls_compare.py`、`overfit_probe.py`、`studio_alias.py`。

### 三層自適應，要分清楚

1. **`train --sampling adaptive`（訓練內自適應取樣）**：每次定期驗證後，提高表現較弱或較歷史最佳退步之任務的抽樣比例（數值任務依完全正確率、關係驗證依分類準確率；每任務至少 4 筆驗證樣本才參與調整，原比例至少保留一半）。比例與歷史最佳寫進 Checkpoint，續訓沿用。最輕，適用於所有單容量訓練，可與 QAT、多卡、外部資料併用。
2. **`neurorsa adaptive`（V0.1 控制器研究軌）**：完整閉環 `plan_data → MixSampler → gate_metrics → diagnose → decide → advance`，**只寫 `run_plan.json`／`events.jsonl`／`run_report.json`，不落盤任何權重**，預設 `max_steps` 很小。用途是驗證控制器行為，**不會產出越來越強的模型**。
3. **`neurorsa adaptive-v1`（V1.0，會變強的那條）**：逐輪開分支、以開發集評選 incumbent、退步就回滾、每輪保存 `checkpoints/*.pt`，可 `--resume`；`rounds` 設 `null` 即無限輪。長期自主訓練走這條。

### CLI 介面（22 個子命令）

| 群 | 子命令 |
| --- | --- |
| 訓練 | `train`（單容量）、`course`（七級正式）、`prime`（質數研究軌）、`adaptive`（V0.1）、`adaptive-v1`（V1.0） |
| 資料 | `dataset-check`、`arithmetic-dataset` |
| 推論 | `run`、`serve`、`list`、`load`、`unload` |
| 評測 | `research` |
| 介面 | `studio` |
| 叢集 | `orchestrator`、`worker`、`cluster-status`、`cluster-submit`、`cluster-control` |

## 七級正式課程

同一輪使用同一個模型與 optimizer，容量階梯 **128 → 256 → 512 → 1024 → 2048 → 3072 → 4096 bit**；逐級通過後要以同一份最終權重重驗七級，**每級分解完全正確率都達 100% 才提交 checkpoint**，中途不落盤。每成功一輪每級加 3 題並保留舊題，A→A–E 累計 **21／42／63／84／105** 題。16 bit 僅供既有資料與工具相容，不參與新課程的訓練、驗收或盲測。

```powershell
mkdir -p runs/course-v1-<date>
env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe -u -m neurorsa.cli course `
  --output runs/course-v1-<date> --datasets dataset/dataset_v3 `
  --gate-pool evaluation/gate_pool_v1 --gate-block A --device cuda:1 `
  --gpu-data-cache --cache-workers 12
```

引數（`neurorsa course --help` 實測）：`--stages`（可只跑部分容量）、`--datasets`（v3 manifest）、`--gate-pool`／`--gate-block {A,B,C,D,E}`（要通過的累計 gate 版本）、`--gate-every`（兩次 gate 嘗試間的 optimizer 步數）、`--replay-ratio`（舊級回放比例）、`--validation-every`、`--eval-relations`、`--report-every`、`--batch-size`、`--learning-rate`、`--seed`／`--data-seed`、`--accumulation-steps`、`--precision {fp32,bf16,q1…q8}`、`--device`、`--control`、架構群 `--kind {looped,standard} --hidden --heads --blocks --loops --h0-alpha --state-slots`、`--gpu-data-cache --cache-workers`（大位元快取加速）。

- **無步數上限**是 course 的設計：停止由控制檔決定（見〈控制檔慣例〉）。
- gate 題目只供評分：`evaluation/gate_pool_v1/manifest.json` 逐 block 記錄 questions／answers 的 SHA-256；一個 run 只用 `--gate-block` 指定的那一 block。`evaluation/blind_eval_v1` 只供外部評分，**不得混入訓練**。
- **不得用單容量 `train` 代跑七級**，也不得據此宣稱課程通過。

## 訓練與資料

```powershell
.\.venv\Scripts\neurorsa train --device cpu --steps 1000 --output runs/local
.\.venv\Scripts\neurorsa train --device cpu --steps 1200 --output runs/local --resume
.\.venv-cuda\Scripts\neurorsa train --output runs/baseline-1024-3gpu --steps 1000 `
  --device cuda:1,cuda:2,cuda:3 --blocks-per-device 48,40,40 `
  --kind looped --hidden 1024 --heads 128 --blocks 128 --loops 8 --batch-size 16 --precision q4
```

`--steps` 是 optimizer 總步數；`--unlimited` 持續訓練。`--validation-every`、`--accumulation-steps` 控制節奏；`--seed`（模型／訓練）與 `--data-seed`（資料）可分開指定；原生支援 BF16 時可加 `--precision bf16`。

單容量 `train` 可把同一個模型的區塊分配到多張 CUDA 卡，使用單一程序與 optimizer。指定 `--device cuda:1,cuda:2,cuda:3` 即啟用多卡，可加 `--blocks-per-device 48,40,40` 依裝置順序分配 128 個區塊，留空則平均分配。同時勾選 CPU 和 CUDA 或使用 `--device cuda:0,cpu` 可在同一個訓練工作使用 RAM 和 VRAM：區塊數留空依起始可用 VRAM 估算（保留訓練運算空間，剩餘放 CPU），`--offload-activations` 把反向傳播所需暫存移到 RAM。多卡會重算區塊中間激活值以省顯存；`--batch-size` 仍是整個模型每個 microbatch 的樣本數，順序執行的區塊會在卡間傳送激活值。每張卡峰值顯存查 `metrics.json` 的 `run.peak_vram_by_device_mib`。

CUDA 訓練遇到 OOM 會從最近 Checkpoint 自動以混合配置重試，必要時改由 CPU 訓練（BF16 轉 FP32，Q4 維持精度）；尚未有 Checkpoint 則從原來源重算。自適應研究以候選分支為單位從父 Checkpoint 重試。系統 RAM 仍須能容納接手的模型與訓練狀態。

模型寬度是每個 token 的隱藏維度。Standard Transformer 設定寬度、獨立區塊數與注意力頭數（`hidden` 須能被 `heads` 整除）。Looped Transformer 另有循環輪數 `--loops` 及 H0 注入係數 `--h0-alpha`，每輪重用原有區塊：留空會在每輪加入 H0 的可學習投影，`0` 關閉額外注入，其他固定值從第二輪起加回該倍數的初始輸入表示。Looped 另可設 `--state-slots K`（預設 0＝關閉、需 looped）：在循環序列附加 K 個明確工作記憶槽，每輪由專屬 state_head 讀槽預測、經殘差增量以可學習純量 sigmoid gate 回寫（gate 初始 +2.0、sigmoid≈0.88 讓回授結構性作用）；Transformer 區塊本身不變，讓模型在輪間保存並更新明確運算狀態。MLP Mixer 使用寬度與獨立區塊數、`heads: 1`，適用 16 位元模數。

`--precision q1|q2|q3|q4|q5|q6|q8` 啟用對應位元數的權重量化感知訓練，可用 CPU 或 CUDA。前向使用量化後的線性層及嵌入層權重，Checkpoint 保留 FP32 主權重與最佳化器。Q4 的 `.nrsa` 每個位元組儲存兩個權重代碼，並保存每列的量化範圍及縮放係數；其他 Q 精度以 FP32 張量保存量化後的值；目前的推論執行器會將權重載入為 FP32。 [PyTorch QAT 說明](https://docs.pytorch.org/ao/stable/workflows/qat.html)

容量遷移：`--initial-checkpoint <checkpoint.pt>` 或 `--initial-package <model.nrsa>`，並用 `--modulus-bits` 與 `--dataset` 指定目標。新實驗沿用相容權重，擴大時初始化新嵌入列；來源是 Checkpoint 時 AdamW 沿用相容動量，新增列動量從零開始。新實驗重新切分所選資料、介面步數從 0 起算，其餘架構參數需對應來源。大於 16 位元須選外部資料。

run 目錄保存逐切分 JSONL、`dataset/manifest.json`、`checkpoint.pt`、`validation.json`、`metrics.json` 及 `.nrsa`。續訓驗證封存資料和設定；新一輪匯出保留舊模型，`metrics.json` 記錄目前套件。資料 v2 檢查跨 split 的輸入／關係重疊，並排除負樣本中其他切分保留質數的倍數；舊 Checkpoint 續訓沿用原本的 v1 資料政策。

### 自適應學習（層 1）

在 `train` 加 `--sampling adaptive`，或在 Studio 的「任務抽樣」選「自適應學習」。Studio 和 `validation.json` 會顯示驗證後的抽樣比例，Checkpoint 保存目前比例與歷史最佳分數，CLI 續訓時沿用 `--sampling adaptive`。七級課程仍使用自己的提交門檻。

### 自適應研究 V1.0

```powershell
neurorsa adaptive-v1 --config configs/anls-v1.json --output runs/anls-q4 --devices cuda:1,cuda:3
neurorsa adaptive-v1 --config configs/anls-v1.json --output runs/anls-compare --compare --seeds 42 43
neurorsa adaptive-v1 --config configs/anls-v1.json --output runs/anls-shape --compare-shapes
neurorsa adaptive-v1 --config configs/anls-v1.json --output runs/anls-q4 --resume
```

引數（實測）：`--config`（研究 JSON）、`--output`、`--devices`（`cpu`、`cuda:<i>` 或逗號清單）、`--control`（預設 `<output>/adaptive-v1.control`）、`--resume`、`--compare`、`--compare-shapes`、`--seeds`。

- **評選**：以開發集各難度等權平均的完全正確率選候選；每個難度相對歷史最佳與延續對照的退步幅度必須在 `gate_tolerance` 內，且須優於同預算的延續對照；若無分支通過就保留父權重（回滾）。訓練分支只接收訓練集與開發集，保留集在選定權重後評分。
- **每輪結構**：保留一個同預算的延續分支；其他分支個別試驗學習率、複習比例、數值 Loss 權重，或在停滯時嘗試增加寬度、區塊或循環。成長分支先檢查繼承後的輸出並重新初始化 optimizer，一般分支繼承 optimizer。
- **產物**：`plan.json`（組態與資料指紋）、`registry.json`（分支譜系、門檻判斷、預算和回滾）、`live-round.json`（本輪即時進度）、`checkpoints/*.pt`（可續跑的研究權重）、`report.json`（最終評測），完成後匯出選定的 `.nrsa`（A／B／C／D 比較匯出 D 組）。Q4 研究 Checkpoint 保留 FP32 主權重及最佳化器狀態。
- **預算**：`learning.max_seconds` 依輪檢查時間上限；`rounds` 與總步數可為 `null`（無上限）。總步數合計所有分支的權重更新，每分支使用自己的每輪預算。多張 CUDA 卡並行執行候選，單卡或 CPU 依序執行。
- **評測來源**：「目標驗證集」供每輪比較候選，「最終測試集」在權重選定後評分。乘法可沿用內建資料或 `dataset/` 下的 16 位元 ABC CSV／JSONL／ZIP（自訂驗證集的每個有題難度至少 16 題）；「分解題庫」可選 RSA-16／32／64，兩質因數都正確才得分、順序不限，合成分解訓練集排除驗證及測試質因數。Studio 保存評測資料副本供續跑。
- **訓練來源**：可續跑原研究，也能用與評測容量相符的訓練 Checkpoint、研究 Checkpoint 或 `.nrsa` 初始化新研究（optimizer 與步數重新起算；A／B／C／D 研究作為權重來源時使用 D 組現任 Checkpoint）。

#### 校準式成長與剪枝

研究設定選「自適應課程與模型調整」＋「校準式成長與剪枝」，CLI 用 `advanced_shape_search: true`。從已選模型或 Checkpoint 啟動時沿用其寬度、注意力及 FFN 形狀。

- 擴大分支可插入 identity 區塊、複製已訓練區塊、擴大寬度、FFN、注意力頭或循環次數。identity 與 Net2Net 式複製會先驗證兩個輸出頭的 logits；`lossless_expansion` 比較 LEMON 式非整倍數移植。轉換同時處理 RMSNorm、殘差嵌入、FFN 與注意力，移植後須通過 logits 門檻。 [Net2Net](https://research.google/pubs/net2net-accelerating-learning-via-knowledge-transfer/) · [LEMON](https://arxiv.org/abs/2310.07999)
- `operator_steps` 先在校準訓練題上擬合權重映射；`operator_mode: "ligo"` 學習分解的輸入／輸出通道映射與區塊混合，預設 FFN 模式只學習前饋通道。 [LiGO](https://arxiv.org/abs/2303.00980)
- `max_experts` 大於 1 時可比較稠密 FFN 轉 MoE 或新增專家；每 token 路由到一個專家，新增時繼承既有專家權重；剪枝逐一停用路由候選並整體校準及蒸餾。 [Switch Transformers](https://arxiv.org/abs/2101.03961)
- 剪除區塊前逐一停用各區塊，依校準題完全正確題數與 Loss 排序；殘差寬度、FFN 與完整注意力頭依啟動值和輸出權重貢獻排序。剪枝和複製區塊可用凍結的父 Checkpoint 蒸餾。 [Minitron](https://arxiv.org/abs/2407.14679)
- 成長判斷使用停滯輪數、訓練與驗證的 Loss、完全正確率落差及梯度異常；各分支先通過驗證門檻，再依完全正確率、參數量及估計前向 MAC 選擇。分支剖析含權重範數、最後一步梯度範數、校準 Activation RMS 与各專家處理的 token 數。
- **A／B／C／D FFN 階段比較**（`--compare-shapes`，至少五輪，`learning.model.ffn_hidden` 須可被 4 整除）：A 固定 FFN、B 從四分之一增至最終、C 從雙倍剪到最終、D 從四分之一增到雙倍再剪回；報表保留測試完全正確率、參數量、訓練資料曝光、估計訓練 FLOPs、CUDA 工時、每題推論 MAC 與最終評測時間；逐分支實際更新步數、診斷探測、資料曝光與時間記錄在 `comparison.json`。

Studio 的研究紀錄位於 `runs/adaptive-v1/`。

### 自適應 V0.1（控制器研究軌）

```powershell
neurorsa adaptive --config configs/anls-starter-v1.json --output runs/anls-starter --device cpu
```

16 位元乘法研究：按乘積位元長度調整難度配比並保存研究報告。**這個路徑刻意不寫權重**（`run_plan.json` 的 `persistence` 欄位明文），只能用來觀察控制器決策，不能當長期訓練。輸出目錄必須是新的，已存在或非空一律拒跑。

### 控制檔慣例

| 目標 | 控制檔 | 寫入內容 |
| --- | --- | --- |
| `train`／`course` | `<run>/training.control`（`--control` 可改路徑） | `stop`＝停止、保存、匯出；手動保存＝同路徑加 `.save` |
| `adaptive` V0.1 | `<output>/adaptive.control` | `pause`／`stop` |
| `adaptive-v1` | `<output>/adaptive-v1.control` | `pause`（等當輪落盤後退出），之後以同組態＋`--resume` 續跑 |
| autoresearch | `runs/autoresearch/run.control` | `stop` |

CLI 可用 `train --unlimited --output <run>` 持續訓練；不限步數的 Checkpoint 與匯出紀錄保留最近 10,000 筆 loss 與 256 次驗證。

### 外部 ABC 資料

Studio 的「資料集與測試集 → 資料集」列出 `dataset` 下的 ZIP、CSV 與 JSONL。外部資料按共享因數分組，切出訓練集、驗證集和獨立測試集。「模型規格 → 模數容量」提供 16、128、256、512、1024、2048、3072、4096 位元；新版資料可依 [v3 指南](evaluation/DATASETS_V3.md) 指定 `--datasets dataset/dataset_v3`。A、B 欄位各使用模數容量的一半，C 使用完整容量。大位元模型使用 Transformer 並在新 run 訓練；選外部資料時 Studio 預設批次大小為 1。

```powershell
.\.venv\Scripts\neurorsa dataset-check dataset/OpenSSL_1-0-2g_2048.zip --modulus-bits 2048
.\.venv\Scripts\neurorsa train --dataset dataset/OpenSSL_1-0-2g_2048.zip --modulus-bits 2048 --device cpu --batch-size 1 --output runs/openssl-2048
```

- 一般 CSV 與 JSONL 使用十進位 `a/b/c`；CRoCS ZIP 的 CSV 使用十六進位 `p/q/n`。匯入去重、核對乘積與位元容量，再把共享因數的關係留在同一切分。
- 各 run 封存原始關係與 SHA-256；訓練取樣時才將關係編碼成各任務輸入，並加入可由整數規則證明的合成負例。`--eval-relations` 設定每個切分的固定評測關係數（預設 16）。
- 大整數驗證採精確乘積比對與可能質數檢驗；已完成訓練的模型仍需以保留測試集衡量完全正確率。

## Studio 與 Agent API

`neurorsa studio [--runs 目錄] [--datasets 目錄] [--models 目錄] [--port PORT] [--cluster-url http://127.0.0.1:8089] [--device …]`

訓練在 optimizer 步驟邊界暫停或取消，可由同一 run 的 Checkpoint 恢復。「保存 Checkpoint 與模型」在邊界保存後繼續；停止拆成三種：「停止（不保存）」在邊界立即離場、不寫任何 Checkpoint；「停止並保存 Checkpoint」停在邊界、只保存可續訓的 Checkpoint；「停止＋跑測驗集＋保存」停在邊界、保存 Checkpoint 並完成最終評測後匯出新版本。步數上限留空＝持續訓練。監控台顯示逐任務 Loss、週期驗證、GPU 遙測、資料集統計與「最終評測作答」（目前題目、最近五筆模型作答與標準答案、各資料集累計分類準確率與數值完全正確率）。模型測試頁分欄顯示模型預測、數學證據與耗時，可下載指定輪次的狀態快照（還原須使用相同模型和輸入）。「已儲存模型」可選每次匯出的 `.nrsa`（含同一實驗續訓前後版本），複製其他 `.nrsa` 到 `models/` 即可選用，`studio --models <目錄>` 可換目錄。Studio 啟動的實驗把完整輸出存進各自的 `progress.log`；程序失敗時直接顯示原因並展開日誌。

自適應研究在左側「自適應學習」，可設定研究策略、CUDA 裝置、種子，以及訓練精度、起始學習率、驗證間隔、梯度累積與批次大小；**預設訓練模式就是 `evolving`**。「本輪後停止並匯出」會在當輪評選後執行最終測試並匯出採用權重；暫停會等到當輪結果保存，續跑沿用採用權重與抽樣狀態。

Agent 端點（`neurorsa/studio.py` 實測路由，前綴 `/studio/api`）：

| 端點 | 用途 |
| --- | --- |
| `GET /session` | `runs`、`active_run`、`active_adaptive`、`active_exports`、`gpus`、`devices`、`models`、`defaults`、`dataset_files`、`precisions`、`modulus_profiles`、`capabilities` |
| `GET /runs/{id}`、`GET /runs/{id}/checkpoint` | 單容量 run 狀態／可續訓資訊（後者會讀 Checkpoint，通常只在診斷或續訓時使用） |
| `POST /runs`、`POST /runs/{id}/resume`、`POST /runs/{id}/{action}` | 提交訓練、續訓、`save`／`stop` |
| `POST /runs/{id}/solve`、`POST /runs/{id}/inspect` | 以該 run 目前權重解題、逐輪探測 |
| `GET /adaptive`、`GET /adaptive/{id}`、`GET /adaptive/{id}/package` | 自適應研究清單、明細（含 `live-round`、決策歷史、匯出進度）、匯出套件 |
| `POST /adaptive`、`POST /adaptive/{id}/export`、`POST /adaptive/{id}/{action}` | 建立研究、手動匯出、控制（pause／resume／stop） |

`capabilities` 回報本版能力（例：`training_control`、`checkpoint_resume`、`snapshot`、`external_dataset`、`manual_save_stop`、`adaptive_v1`、`adaptive_weight_sources`、`adaptive_capacity_transfer`、`adaptive_preserve_source_weights`、`adaptive_throughput_tuning`、`adaptive_manual_shape`、`adaptive_export`、`adaptive_evaluation_sources`、`adaptive_shape_search`、`adaptive_advanced_shapes`、`adaptive_sparse_experts`、`adaptive_lossless_expansion`、`adaptive_ligo`、`capacity_transfer`、`hybrid_training`、`training_manual_shape`、`maintenance`、`chart_ranges`、`save_progress`、`run_activity`）。**Agent 應依 `capabilities` 判斷可用功能，不要憑舊文件猜。** 操作細節見 [docs/AGENTS.md](docs/AGENTS.md)。

## 本機推論

```powershell
.\.venv\Scripts\neurorsa run runs/local '11*13'
.\.venv\Scripts\neurorsa run runs/local --values _ _ 143
.\.venv\Scripts\neurorsa serve runs/local
```

`POST /v1/solve` 的 `a`、`b`、`c` 都要列出（已知值使用十進位字串，未知用 `null`）。可選 `task` 必須符合欄位組合，支援 `multiply`、`factor`、`complete_a`、`complete_b`、`validate`。`POST /v1/classify` 只收 C。正式推論固定 argmax，已有答案欄位只輸出已通過獨立驗證的候選。

```powershell
Invoke-RestMethod http://127.0.0.1:8088/v1/solve -Method Post -ContentType 'application/json' -Body '{"a":null,"b":null,"c":"143","task":"factor"}'
```

| 狀態 | 判定依據 |
| --- | --- |
| `RSA` | 完整關係或模型候選通過乘積與因數檢查。大整數的驗證層級回傳 `probable_prime`。 |
| `not RSA` | 已知條件有可靠的非法數學證據。 |
| `not_solved` | 沒有可驗證的模型候選或可證明結論。 |
| `unsupported` | 輸入超出模型接受的範圍。 |
| `invalid_request` | JSON、型別、欄位或任務格式不符。 |
| `error` | 模型未載入、執行失敗或逾時。 |

`GET /health` 回報模型是否就緒；`GET /v1/models` 與 `GET /v1/status` 整理套件和裝置資訊。用 `serve --models <目錄>` 設定受信任的模型目錄，再用 `neurorsa load <相對路徑>`、`neurorsa list`、`neurorsa unload` 管理已載入模型。正式載入檢查 format 2、SHA-256、架構及 tensor shape；舊 format 1 仍可透過 `run` 和 Studio 本機使用，作啟動模型需明確加 `serve --allow-legacy-model`。可用 `NEURORSA_ADMIN_KEY` 為模型管理和 Inspector 設定 API key，`--enable-inspect` 開啟正式 API 的逐輪探測；預設推論和排隊時限為 15 秒，可用 `--timeout` 調整。

## 獨立 GPU Worker 與跨機叢集

每台機器將同一個共享 run 目錄掛載到本機可存取路徑，協調器的 `--state` 放在協調器本機。協調器和各 Worker 使用相同版本並設定相同的 `NEURORSA_CLUSTER_KEY`。雙機時 Worker 的 `--url` 為協調器的 LAN 位址，協調器以 `--host` 指定 LAN 介面。經過非信任網路時需要 HTTPS 或受保護的隧道。

```powershell
.\.venv-cuda\Scripts\neurorsa orchestrator --host $nodeAIp --port 8089 --shared-runs $shared --state runs/orchestrator/state.json
.\.venv-cuda\Scripts\neurorsa worker --url "http://$($nodeAIp):8089" --id $workerId --device cuda:0 --shared-runs $shared
.\.venv-cuda\Scripts\neurorsa cluster-submit 設定.json
.\.venv-cuda\Scripts\neurorsa cluster-status --url "http://$($nodeAIp):8089"
.\.venv-cuda\Scripts\neurorsa cluster-control <run-id> pause|resume|cancel
```

用 `cluster-submit <設定.json>` 提交訓練（欄位沿用 Studio），`cluster-control <run-id> pause|resume|cancel` 操作訓練。各 Worker 以 lease／心跳協調，**每個 run 只有一個訓練寫入者**；租約過期後由其他 Worker 從保存步數接手。共享目錄存放 Checkpoint、模型、評測和雜湊，完成前由協調器比對。Studio 加 `--cluster-url http://127.0.0.1:8089` 可顯示節點、Worker 狀態及進度。雙機驗收四步（GPU UUID 比對、跨機檔案鎖、四 seed 並行、租約接手與產物 SHA-256 核對）見 [開發指南](docs/NeuroRSA_Development_Guide.md)。

## 科學評測與測試

```powershell
.\.venv\Scripts\neurorsa research --device cpu --output runs/research --steps 100 --seeds 42 43
.\.venv-cuda\Scripts\python.exe -m pytest -q
env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe -m pytest tests/test_curriculum.py -q   # 15 passed
```

全量測試基準（2026-12-11 實測，`.venv-cuda`）：**380 passed, 5 skipped（163.31 s）**。改動 `neurorsa/` 之後要維持此基準：只准增加測試，不准減少、不准改成 skip。

`research` 保存固定 Test A–D、MLP／Standard Transformer／Looped、H0 注入及單任務對照，輸出含逐任務 Exact Match、已驗證候選、分類錯誤分母、資源與表徵干預結果。長度測試使用固定欄位容量內訓練未出現的 C 位元長度。報告中的短程結果只適用於封存資料及實際訓練預算。

`tests/` 有 31 個測試檔（另含 `_llm_fake.py` 假服務與 `conftest.py`），涵蓋：七級契约（`test_curriculum.py`、`test_course_studio.py`）、自適應三層（`test_adaptive*.py`）、自主調參迴路（`test_autoresearch*.py`、`test_proposer_*.py`、`test_llm_*.py`）、叢集（`test_cluster.py`）、多卡訓練（`test_multi_gpu_training.py`）、量化模型（`test_quantized_models.py`）、套件與 API（`test_api_packages.py`）、診斷（`test_diagnostics.py`）、外部資料（`test_external_data.py`）、Studio 訓練上限（`test_studio_training_limits.py`）。

比較實驗紀律：固定資料、`data_seed`、評測樣本數及同一訓練預算，記錄每次改動，**一次只改一個鍵**；**不同 manifest 的兩輪結果不得放在同一張表**；驗收要用實跑與評測量測——訓練 CE 與 config 註解都不算證據。優先以各任務驗證集 `exact_match` 與已驗證候選率比較，並記錄 `dataset_sha256`、`evaluation_scope`（外部資料）及資源用量。

## 自主調參迴路（autoresearch）

方法移植自 [karpathy/autoresearch](https://github.com/karpathy/autoresearch)：agent 照 [`docs/program.md`](docs/program.md)（人類維護的研究契約，**不要重推導／修改**）一輪一輪提案，只動第 2 節允許的 CLI 鍵、跑固定 wall-clock 預算（預設 600 秒）、以驗證集 `exact_match`＋已驗證候選率評分（loss 只當診斷），贏過 baseline 才進 block B 確認並升格，輸贏都留帳本。

```powershell
# 於 repo 根、乾淨環境執行；run 內含 lock，狀態在 runs\autoresearch\
.\.venv-cuda\Scripts\python.exe tools\autoresearch.py init
.\.venv-cuda\Scripts\python.exe tools\autoresearch.py run --cycles 2 --device cuda:1
.\.venv-cuda\Scripts\python.exe tools\autoresearch.py status
.\.venv-cuda\Scripts\python.exe tools\autoresearch.py propose | confirm | validate
```

- 全域引數（`--help` 實測）：`--repo-root`、`--root`、`--budget`（每輪 wall-clock 秒數）、`--device`、`--python-executable`、`--dataset-manifest`、`--gate-pool`、`--proposal-seed`、`--epsilon-primary`、`--epsilon-gate`、`--poll-interval`；提案器 `--proposer grid|llm|hybrid`（預設 grid，LLM 走本機 :8081，見 [LLM 提案器架構](docs/llm-proposer-architecture.md)）。
- 循環優先序＝pending 確認輪（gate block B）→ baseline bootstrap（填 seeds 42/43 的 seed_metrics）→ 網格提案 ×2 seeds。帳本：`runs\autoresearch\results.tsv`（逐 trial 一行）＋ `history.jsonl`；候選狀態在 `best_trial.json`／`pending_promotions.json`。失敗的 trial 一律留檔，不刪。
- 停止：寫 `runs\autoresearch\run.control` 內容 `stop`。細則與紅線全部以 [`docs/program.md`](docs/program.md) 為準。

## 診斷知識庫（175 條規則，離線）

來源是 Jack 提供的《Neural Network Diagnostic Knowledge Base》v1.0 單檔 HTML（`sha256 74d8cd3589c69983…`，15 分類／175 規則）。規則本體在該檔的 `<script>` 內（`const groups=[…]`）；本倉庫把它正規化成可查詢的正典，並接進兩條自轉，作為**自動化診斷的依據**而不是聊天建議。

- 正典：[`knowledge/diagnostic_kb_v1.json`](knowledge/diagnostic_kb_v1.json)（**由 `tools/build_diagnostic_kb.py` 產生，勿手改**；重產生：`python tools\build_diagnostic_kb.py "F:\Downloads\Neural_Network_Diagnostic_Knowledge_Base.html"`）。
- 查詢／比對：`tools\diagnostic_kb.py`（標準函式庫、決定性、離線）

```powershell
.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py stats
.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py list --group 15
.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py show 01-07
.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py search 進位
.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py match --run runs\adaptive-v1\evolve-v1
.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py signals --run runs\run-20261210-093239-e726ca
.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py --selftest
```

- `match --run` 吃得下四種真實格式：NeuroRSA 訓練 run（`metrics.json`／`final-evaluation.json`／`studio.json`）、adaptive-v1 演化 run（`registry.json`／`live-round.json`）、autoresearch 帳本（`results.tsv`）、autoloop 狀態（`autoloop_state.json`）。偵測到的訊號會附**實測依據**（數值與來源檔），再對應到規則的「現象→待檢驗假設→診斷實驗→處置」與優先序 P0–P6。
- 已接進自轉：①autoloop 看門狗的每則推播附 `KB[P#] …` 行（崩潰→查程式、停滯→LR sweep／更新比例、閘門阻擋→查資料取樣）；②LLM 提案器的 prompt constraints 附加區（`tools\autoresearch_core\llm_prompt.py:kb_hint_lines`，走附加區所以不佔 §3.3 的 20 條上限）。
- 人讀版：[`docs/diagnostic-kb.md`](docs/diagnostic-kb.md)（由 `tools\diagnostic_kb.py render --out docs\diagnostic-kb.md` 產生）。
- **使用紀律（來源聲明，四條）**：所有 cause 均為**待檢驗假設**，處置不是固定因果法則；尚無實測模型或統一門檻，表格是工程建議；**不得只以 Loss 停滯判定容量不足**；**封存測驗集不能被自動搜尋反覆利用**。
- selftest：`tools\diagnostic_kb.py --selftest`（70 項釘死：15/175 計數、id 唯一、五欄飽滿、每個訊號至少對應一條真實規則、代表規則 01-01…01-12、渲染含全 id）。

## 無人值守須知（本機事實）

- **CUDA 裝置編號有兩套**：PyTorch 的 `cuda:N` 與 `nvidia-smi`／工作管理員的序號**排序不同**（兩套編號透過 GPU 的 PCI 位置對應）。開跑前兩邊都查並用 **GPU UUID** 對照：
  `nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv` 與
  `python -c "import torch;[print(i,torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"`
  不要假設 `cuda:3` 就是 nvidia-smi 的 3 號卡。
- **長期 run 要用會落盤的路徑**：`train --resume`、`adaptive-v1 --resume`。`adaptive` V0.1 與提交前的 `course` 刻意不落盤權重，不能當可續跑的長期訓練。
- **輸出目錄已有 `checkpoint.pt`（或已匯出套件）一律拒跑**：續跑要沿用同一組態並加 `--resume`；改組態就開新 run 目錄。
- **本專案非 git 版控**：改 `neurorsa/` 任何檔案前先逐檔 `cp` 備份。`runs/` 位於外接 HDD，曾發生整包被清空且資源回收桶一併清空 → 重要產物要另存副本，長期 run 前先確認剩餘容量。
- **決定性**：`neurorsa/runtime.py` 設定執行緒上限並啟用 `use_deterministic_algorithms(True)`；跨機／跨環境重現需要相同 Python 與 PyTorch 版本（見兩個 lock 檔基準）並固定 `PYTHONHASHSEED`。
