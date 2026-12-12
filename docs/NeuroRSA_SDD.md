# NeuroRSA 軟體設計說明書

| 欄位 | 內容 |
| --- | --- |
| 文件版本 | v0.2（Studio 功能盤點） |
| 更新日期 | 2026-12-09（Asia/Taipei） |
| 規格基準 | [NeuroRSA 開發指南](NeuroRSA_Development_Guide.md) v0.1.0-design；[七級 Checkpoint 規格](NeuroRSA_Curriculum_Checkpoint_Spec.md) |
| 範圍 | 本機 API、模型套件、資料與訓練溯源、Studio、獨立 GPU Worker、固定資料的研究評測。 |

## 1. 驗收結論

本機工程流程已完成實作，包含六種狀態、權重驗證、可續訓的封存資料、Studio 訓練控制及 Inspector 快照。獨立 Worker 已通過四個 CPU 子程序與同一台 Windows 主機上四張 CUDA GPU 的訓練驗收，並在同一台實體主機測試從一張 GPU 的 Checkpoint 由另一張 GPU 接手。Node B 暫時無法使用，雙機驗收依使用者指示暫緩。

CUDA 科學評測已執行 2 個種子 × 6 種配置，每個 run 100 個 optimizer steps。各配置在 Test A–D 的分解 Exact Match 皆為 0。原始分類、其他數值任務、區間、資源與表徵干預另存於研究報告。 [CUDA 研究報告](runs/research-v01-cuda-20261207/research.json) · [四張 GPU 驗收](runs/cluster-v01-local-cuda-20261207/acceptance.json)

Studio 目前提供訓練工作台、自適應學習 V1.0、模型測試和維護四頁。現行操作、可用能力和本次查核範圍見 [第 5 節](#5-studio快照與-worker-狀態)及[第 6.3 節](#63-studio-介面盤點)。

## 2. 元件設計

```mermaid
flowchart LR
    Source["受控小整數生成"] --> Dataset["資料封存與隔離稽核"]
    Dataset --> Trainer["Trainer"]
    Trainer --> Model["共享 Encoder 與 Neural Core"]
    Trainer --> Records["Checkpoint、metrics、.nrsa"]
    Records --> Runtime["Runtime"]
    Runtime --> Model
    Runtime --> Verifier["獨立整數驗證"]
    Verifier --> API["CLI、REST 和 Studio"]
    Runtime --> Inspector["逐輪 trace 與快照"]
    Coordinator["Orchestrator"] --> Workers["獨立 GPU Worker"]
    Workers --> Trainer
    Records --> Shared["共享 run 目錄"]
    Shared --> Coordinator
```

| 元件 | 介面與設計 |
| --- | --- |
| Domain／Encoder | `Values = (a,b,c)`，未知為 `None`。使用精確 Python 整數。單容量訓練的合成資料為 8／8／16 位元，另可用外部資料訓練 RSA-128、256、512、1024、2048、3072、4096。自適應分解評測另有 RSA-16、32、64。A/B 欄位各為模數容量的一半，加上 CLS 後使用兩倍模數位元數加一個 token。已知位元保留，MASK 參與雙向運算，PAD 從注意力及數值監督排除。 [Domain](neurorsa/domain.py) · [Encoder](neurorsa/encoding.py) |
| 模型 | 從隨機權重初始化。Looped Transformer 循環重用權重並延續 Ht，分類與位元 logits 為 `[B,2]`、`[B,2×模數容量+1,2]`。H0 留空時每輪加入可學習投影，固定值從第二輪起加回該倍數的初始輸入表示。另支援 Standard Transformer、MLP Mixer 及單任務訓練。 [模型](neurorsa/model.py) · [Trainer](neurorsa/training.py) |
| Trainer | AdamW、梯度裁剪，分類 CE 加合法未知位元的樣本平均、再按任務平均。支援梯度累積、FP32、原生 CUDA BF16，以及 Q1、Q2、Q3、Q4、Q5、Q6、Q8 權重量化感知訓練。定期驗證並在 optimizer 邊界保存可校驗 Checkpoint。 [Trainer](neurorsa/training.py) |
| Runtime | 明確區分數學預檢、模型 argmax、候選驗證。驗證器只檢查候選或已提供的值。合法反向結果排序 A < B；已知因數保留原欄位順序。完整 validate 可由整數驗證器直接完成。 [Runtime](neurorsa/runtime.py) |
| Studio／Inspector | HTTP 輪詢讀取實際進度和遙測。訓練支援暫停、恢復、取消，推論分開顯示原始預測、驗證來源和耗時。Inspector 提供分類／位元 logits、逐輪 RMS、候選與快照。 [Studio](neurorsa/studio.py) · [Runtime](neurorsa/runtime.py) |
| Orchestrator／Worker | 以 API key 驗證請求、用 lease 和心跳分配訓練。Worker 啟動固定的 Trainer CLI，回報進度、VRAM、最後 Checkpoint 和錯誤。共享 run 目錄提供資料與產物；單一 run 受訓練檔案鎖保護，完成時由協調器核對 SHA-256。 [協調器](neurorsa/cluster.py) · [Worker](neurorsa/worker.py) |

## 3. API 與套件契約

`POST /v1/solve` 明確要求 `a/b/c`，已知值為十進位字串，未知值為 `null`。選填 `task` 必須匹配可見欄位。A、B 為 `multiply`；C 為 `factor`；B、C 為 `complete_a`；A、C 為 `complete_b`；完整關係為 `validate`。`POST /v1/classify` 以 C 作為輸入，與 factor 共用前向及候選驗證，輸出隱藏 A、B。

| 狀態 | HTTP | 條件 |
| --- | --- | --- |
| `RSA` | 200 | 完整關係或模型候選通過乘積與因數檢查。大整數的驗證層級回傳 `probable_prime`。 |
| `not RSA` | 200 | 獨立數學依據已證明非法，包含合法格式的非正整數。 |
| `not_solved` | 200 | 無可靠的可驗證候選或結論。 |
| `unsupported` | 200 | 已知輸入超出模型容量。 |
| `invalid_request` | 4xx | JSON、型別、明確欄位、任務組合或請求大小不符。 |
| `error` | 5xx | 模型未載入、佇列已滿、執行失敗或逾時。 |

回應包含數值、證據等級、原始分類、答案來源、執行輪數及模型／驗證耗時；錯誤分類頭不會否決合法候選，並記錄 disagreement。`/health` 顯示模型是否就緒，`/v1/models`、`/v1/status` 提供能力與 Runtime 資訊。管理端點從可信目錄驗證套件後才替換，失敗保留既有模型。本機預設 loopback，限制請求大小、佇列及單次請求期限。已開始的計算保留其執行名額直到結束，以免逾時後累積額外負載。 [API](neurorsa/server.py)

Format 2 的 ZIP 套件只接受固定條目，校驗項目大小、架構與編解碼版本、SafeTensors shape／dtype、權重 SHA-256 和實際迴圈配置。Manifest 記錄模型、支援任務、容量、已測範圍、權重雜湊、訓練 run ID 和評測狀態。本機保留舊 format 1 讀取，正式管理端點要求 format 2。續訓時較新的套件用獨立檔名，既有模型與其評測會留存。 [套件](neurorsa/artifact.py) · [使用說明](README.md)

Studio 模型清單列出各 run 的 `.nrsa` 版本及受信任模型目錄的 `.nrsa`。模型 ID 對應個別檔案，選取舊版會載入該版權重。推論前會完整驗證套件。量化 manifest 記錄位元數及方法。Q4 匯出將支援量化的權重以兩個 4-bit code 封裝進一個位元組，另存每列下界與尺度，載入後還原為 FP32 tensor。其他量化精度匯出已投影的 FP32 權重，QAT Checkpoint 保存可續訓的權重及 optimizer 狀態。 [Studio](neurorsa/studio.py) · [套件](neurorsa/artifact.py)

## 4. 資料與訓練可重現性

外部資料模式接收 ABC JSONL、CSV 或 CRoCS ZIP，以標準化的模數去重，核對乘積與欄位容量，再把共享因數的關係留在同一切分。外部資料的正例標籤來自資料來源。每個 run 保存原始關係、生成規則版本及 SHA-256；Trainer 抽樣時才編碼遮罩任務與合成反例。各切分的評測採固定種子選取指定數量的關係，報告同時列出實際評測數及可用總數。大位元模型的因數驗證標記可能質數層級。 [外部資料](neurorsa/external_data.py) · [部署與操作](README.md#外部-abc-資料)

生成器先選定各 split，再建立任務與標註。資料 v2 使用 canonical 正關係和可見欄位去重，排除其他切分保留質數出現在負樣本因數中。封存的 JSONL 逐筆記錄輸入、標註、任務、split、負樣本種類和容量。Manifest 含版本、種子、分布、唯一數、質數使用頻率及每個檔案 SHA-256。續訓重讀已封存資料與比對雜湊，舊 Checkpoint 使用相同的 v1 資料政策重建。 [生成器](neurorsa/data.py) · [封存與稽核](neurorsa/dataset_store.py)

Checkpoint 保存模型、optimizer、step、epoch 等價的取樣進度、sampler、Python／NumPy／Torch CPU／所選 CUDA 裝置 RNG、資料與設定 SHA-256、程式及環境指紋、驗證歷史。每次寫入先在暫存檔 strict 讀回主要 metadata，再原子替換。CPU 版相依版本見 [requirements.lock](requirements.lock)。

量化感知訓練按線性層與嵌入層的每列權重做偽量化。Q1 使用帶符號的每列平均絕對值，其他選項在每列範圍使用均勻量化格點。前向與評測採用量化值，反向用直通估計更新 FP32 主權重。續訓固定使用 Checkpoint 記錄的精度設定。 [量化](neurorsa/quantization.py) · [PyTorch QAT](https://docs.pytorch.org/ao/stable/workflows/qat.html)

Test A 使用同一質數池的未見乘積。Test B 完整保留測試因數。Test C 保留實際 C 位元長度，使用相同 16 位元欄位表示。Test D 使用未見乘積與 C-only 負樣本種類偏移。訓練與選模依據與封存測試結果隔離。 [研究設定](neurorsa/research.py)

### 4.1 七級課程與提交門檻（設計需求，未實作）

| 項目 | 最新要求 |
| --- | --- |
| 階段順序 | 128 → 256 → 512 → 1024 → 2048 → 3072 → 4096 bit；16 bit 排除於課程、驗收與盲測。 |
| 執行狀態 | 一輪共用同一模型與 optimizer；只從當前課程允許的訓練集取樣。資料集、驗收題與獨立盲測分開唯讀。 |
| 驗收 | 每級先通過才升階；當輪開始前凍結累積題組和指紋；A 到 A–E 每級 3／6／9／12／15 題，七級合計 21／42／63／84／105 題。兩因數順序不限，完全相符才計對。 |
| 提交 | 同一份最終權重重驗七級；每級 100% 才能寫 checkpoint 並匯出。任一級失敗或缺失均不提交；重試不換題、不推進。中途不得落盤可恢復狀態。 |
| 獨立盲測 | 4,480 題（每級 640 題，含正負例）；不供梯度更新、調參或決定是否存檔。 |

現行 Studio／CLI 的單容量模式仍用原有的週期、暫停與取消 checkpoint 行為。下列驗收證據亦是既有流程，並非七級門檻已通過；現有 16 bit 與其他歷史產物原樣保留。128／256 專用階段與可變長度課程模型仍待實作。

## 5. Studio、快照與 Worker 狀態

### 5.1 工作台共用行為

Studio 預設在 `127.0.0.1:8088`。Windows 以 `STRAT_UI.bat` 啟動或開啟既有服務，新啟動時優先選擇能偵測 GPU 的 `.venv-cuda`，否則使用 `.venv`。`STOP_UI.bat [port]` 核對連接埠的 NeuroRSA Studio 程序和工作狀態後停止服務，預設 8088。訓練、研究、保存或匯出進行中時應先在 Studio 等作業完成或暫停保存。 [啟動](STRAT_UI.bat) · [停止](STOP_UI.bat)

面板的收合與展開保留當前設定。模型名稱顯示參數量前綴，單位 `B` 為十億個參數。選單先選名稱，再以 Checkpoint 或匯出版本縮小範圍。同名版本大小不同時，名稱層顯示大小範圍，版本層顯示個別大小；請求送出完整 ID。GPU 選取器顯示 CUDA 編號、型號及即時已用／總 VRAM。在 Windows 可對應的裝置依工作管理員 GPU 編號排序。訓練與研究監控使用同一份裝置清單；遙測更新保留仍可用的勾選。 [Studio UI](neurorsa/static/index.html) · [互動](neurorsa/static/studio.js) · [遙測](neurorsa/telemetry.py)

### 5.2 訓練工作台

- 設定 Looped Transformer、Standard Transformer 或 MLP Mixer，選擇訓練資料、模數容量與精度。模型形狀顯示實際參數量、寬度、頭數、區塊、循環與 CTX；Looped Transformer 的 SVG 顯示重用區塊的回箭頭。一般訓練可選 CPU、單張 CUDA 或多張 CUDA，並可配置同一模型的區塊分配順序。
- 一般訓練可混合勾選 CPU 與 CUDA。自動配置依即時可用 VRAM 估算區塊容量並保留運算空間，剩餘區塊由 CPU 執行。明確指定各裝置區塊數時先採用該配置。CUDA OOM 時保留同一 run，從最近原子保存的 Checkpoint 以 RAM 和 VRAM 重試，必要時改用 CPU。監控顯示恢復步數、區塊分配和實際精度。
- 可建立新模型、從匯出權重開始新訓練、從 Checkpoint 續訓同一 run，或以相容的 Checkpoint 權重和可沿用的 optimizer 狀態開始新實驗。新實驗可依資料調整模數容量及相容形狀。切換「自適應研究」流程時，工作台直接使用同一份研究設定表單。 [訓練與續訓](README.md#安裝與-studio)
- 監控區顯示更新步數、分類與數值 Loss、評測指標、對照實驗、GPU 狀態和失敗原因／日誌。Loss 支援歷史、最近 2,000 步、自訂最近步數及起迄步數四種顯示；自訂模式同步更新橫軸，分開標示步數範圍和可繪製紀錄數。
- 步數留空時持續訓練。Trainer 在 optimizer 步驟邊界處理保存、停止、暫停和取消。手動保存發布 Checkpoint 與當步 `.nrsa` 後繼續，停止則保存、完成最終評測及匯出後結束。監控依程序回報顯示寫入、驗證、評測、量化、封裝等階段，百分比可計算時才顯示。暫停或取消時保存 Checkpoint。Windows 的短暫檔案存取衝突會有限次重試。 [訓練程式](neurorsa/training.py) · [Studio API](neurorsa/studio.py)
- 七級課程 run（含 autoresearch 探測輪）由 CLI 啟動、提交前不落盤，因此只能暫停、存檔停止與放棄，手動保存一律拒絕；控制檔是 `<run>/course.control`。探測輪另可在監控台一鍵停止整個研究迴路（寫 `runs/autoresearch/run.control`，下一輪邊界生效），按鈕只在地端使用。沒有 Checkpoint 或匯出模型可用的實驗，監控台明確說明為什麼沒有控制動作，不留空白。 [探索迴路](neurorsa/studio.py) · [探測輪控制測試](tests/test_course_studio.py)

### 5.3 自適應學習 V1.0

- 可使用新模型、訓練 Checkpoint、匯出模型、已完成或暫停研究的權重建立研究，也可從有可用 Checkpoint 的研究續跑。設定顯示來源形狀與參數量。依來源和研究策略，可手動調整起始形狀，或選擇保留來源權重。可設定輪數、分支數、每分支步數、種子、精度和裝置。多張 CUDA 卡可分跑候選；CPU 是獨立選項。
- 候選遇到 CUDA OOM 時會從父 Checkpoint 重試，先轉移反向暫存到 RAM，必要時在 CPU 完成候選。起始評測和最終評測遇到 CUDA OOM 也會改在 CPU 執行。分支結果記錄接手裝置。
- 「目標驗證集」用於每輪候選比較，「最終測試集」在選定權重後評分。內建集為 16 位元正向乘法，也可選擇外部 ABC 資料，或選 RSA-16／32／64 的 C-only 分解驗證與測試配對。兩個選單各有任務說明及附註。 [評測讀取](neurorsa/adaptive_factor.py) · [研究 API](neurorsa/studio.py)
- 可啟用擴大、剪枝、候選策略篩選、策略圖解和小模型吞吐調優。現行策略目錄包含六組擴大方法，共 11 個擴大策略 ID，及 6 個剪枝策略 ID；候選適用性依架構、研究模式及開關評估。另有自適應課程、固定課程／隨機及 A／B／C／D 比較，進階能力可用時提供 FFN 階段比較及校準等設定。 [策略目錄](neurorsa/adaptive_v1.py) · [形狀轉換](neurorsa/model_growth.py)
- 研究監控顯示目前、開始和經過時間、輪數、已結束分支、更新步數、GPU 分工、採用權重的實際形狀、各難度驗證長條圖及各輪分支結果。研究紀錄選單顯示短 ID、開始時間及累計採納筆數。採納決策依完整歷程累計。可在輪次邊界暫停、續跑，或把可用 Checkpoint 匯出為模型測試可選的 `.nrsa`。 [研究監控](neurorsa/static/index.html) · [研究狀態](neurorsa/studio.py)

### 5.4 模型測試與維護

- **模型測試**支援乘法、分解、補全 A／B 和完整關係驗證。結果分欄顯示模型原始預測、獨立整數驗證證據及時間。Inspector 顯示逐輪 RMS、候選與快照，快照以 JSON 傳遞 SafeTensors 隱藏狀態，綁定模型 SHA-256、請求指紋、版本、loop、shape、dtype 及 tensor SHA-256。還原從指定輪次重跑診斷。 [Runtime](neurorsa/runtime.py) · [測試頁](neurorsa/static/index.html)
- **維護**依類型列出模型、實驗紀錄、訓練 Checkpoint、研究 Checkpoint 和研究紀錄，每列可勾選。可重新命名單一模型或複選刪除。刪除模型與刪除實驗紀錄都先由伺服器預覽確定關聯範圍：模型帶出各版本、衍生訓練 Checkpoint 和研究；實驗紀錄（run 目錄）整包移入回收區，並連同該實驗的模型、Checkpoint、以它為起點的衍生訓練 Checkpoint 與衍生研究（研究含其 Checkpoint）。autoresearch 探測輪與正在執行中的實驗列為唯讀，不出現在實驗紀錄清單，後端也拒絕刪除。以來源 ID 和已記錄的檔案關聯追溯，確認後將項目移到 `.studio-trash`。若預覽後範圍改變，服務要求再確認；搬移失敗時會嘗試放回已搬移的項目。 [維護 API](neurorsa/studio.py) · [保存與維護測試](tests/test_adaptive_v1.py)

| Studio API（前綴 `/studio/api`） | 介面用途 |
| --- | --- |
| `GET /session`、`GET /runs/{id}`、`GET /runs/{id}/checkpoint` | 能力、裝置、模型、背景工作、圖表區間及可續訓資訊。 |
| `POST /runs`、`POST /runs/{id}/{action}` | 新建及保存、停止、暫停、續訓、取消。 |
| `GET /adaptive`、`GET /adaptive/{id}`、`POST /adaptive`、`POST /adaptive/{id}/{action}` | 研究清單、監控、啟動、暫停、續跑及模型匯出。 |
| `POST /models/{id}/solve`、`POST /models/{id}/inspect` | 選定匯出版本的推論與診斷。 |
| `GET /maintenance`、`POST /maintenance/{action}`、`POST /maintenance/models/{action}` | 維護清單、重新命名、刪除及模型關聯刪除預覽。 |
| `POST /maintenance/family/{action}` | 以模型、實驗紀錄或研究紀錄為種子的關聯刪除預覽與執行（實驗紀錄整包進回收區）。 |
| `GET /autoresearch`、`POST /autoresearch/{action}` | 研究迴路狀態（run.control、trial 數、有無在跑）與停止／解除停止要求。 |

### 5.5 Worker 狀態

Worker 在 idle 時取得預約，開始回報後進入 running，依訓練命令轉成 pausing、paused、completed、failed 或 cancelled。協調器取得狀態檔的獨占鎖後重讀最新狀態，運行時將狀態原子寫入磁碟。過期的租約可重新分派，舊租約的完成回報會被拒絕。新 Worker 使用同一共享 run 的 Checkpoint 續跑。手動恢復會重設可重試次數，租約序號持續遞增以保存各次嘗試的日誌。若訓練寫入者仍在，檔案鎖會阻止第二個寫入者。實體部署需兩台主機共用同一 run 目錄，協調器狀態寫在本機。 [CLI 與部署](README.md)

## 6. 驗收證據

| 驗收 | 已查核 |
| --- | --- |
| Phase 1 | 固定容量編解碼、驗證器及遮罩後 145 回歸。資料 manifest 重新讀取可重現，變更封存檔案會因雜湊不符被拒絕。 |
| Phase 2 | 雙輸出、共享迴圈、有限梯度及無數值樣本的 Loss；MLP、Standard、Looped 等實際完成對照。 |
| Phase 3 | 固定種子的 CPU 續訓和不中斷執行產生相同 logits。原生 CUDA BF16 完成四個獨立 run。 |
| Phase 4 | 驗證超容量、格式錯誤、無模型、逾時、佇列、權重 hash、架構版本、shape、載入失敗保留舊模型及完整模型生命週期。 |
| Phase 5 | ASGI 工作台啟動真實 Trainer 子程序，驗證暫停、恢復、取消。快照可還原相同 logits，拒絕不匹配或損壞的快照。 |
| Phase 6 | CPU 四 Worker 整合測試涵蓋過期租約、重分派和寫入鎖。CUDA 四卡獨立作業成功，另測得同機不同 GPU 跨 Worker 續訓。 |
| Phase 7 | 六個架構／訓練配置 × 兩個 seed。每個 100 步，保存 Test A–D、置信區間、候選驗證、吞吐和延遲，以及 probe、activation patching、Block ablation、PCA／SVD／FFT、首層 attention。 |

[API 套件測試](tests/test_api_packages.py) · [資料與 Studio 測試](tests/test_data_studio.py) · [Worker 測試](tests/test_cluster.py) · [核心回歸](tests/test_neurorsa.py)

CPU 測試共 25 項通過，涵蓋 Windows 暫時性檔案衝突、協調器重啟後讀取最新狀態，以及續訓的租約編號與重試次數。Studio JavaScript 語法檢查通過。實際瀏覽器驗證工作台列出 CUDA 研究模型、可執行推論、顯示原始預測與驗證證據，並提供指定輪次的快照下載。

### 6.1 CUDA 四卡

Windows 11 主機使用 Python 3.12.13、PyTorch 2.10.0+cu128。兩張 RTX 5060 Ti 及兩張 RTX 5070 Ti 各由一個 Worker 執行一次 BF16 訓練，每個 run 皆在第一次租約完成並通過模型、metrics 和 Checkpoint SHA-256 核對。 [四卡驗收紀錄](runs/cluster-v01-local-cuda-20261207/acceptance.json) · [CUDA 相依版本](requirements-cuda.lock)

同機接手測試在 `cuda:2` 保存第 5 步後終止 Trainer 並模擬 Worker 連線中斷。原租約逾期後 `cuda:3` 取得第二次租約，使用同一份 Checkpoint 完成第 60 步。驗證訓練歷史連續、三份產物 SHA-256 相符，以及成功 Worker 的錯誤欄位為空。初次四卡紀錄的 Worker `error` 有顯示多行 JSON 結尾的問題，已在後續測試驗證修正。 [CUDA 接手驗收紀錄](runs/cluster-v01-cuda-failover-20261207/acceptance.json)

另一次同機測試透過協調器在 `cuda:2` 暫停作業並保存第 1 步，接著由 `cuda:3` 在第二次租約續訓至第 20 步。兩次嘗試保留獨立日誌，最終訓練步數連續且三份產物通過 SHA-256 核對。 [CUDA 暫停與恢復紀錄](runs/cluster-v01-cuda-pause-resume-20261207/acceptance.json)

### 6.2 CUDA 研究結果

兩組 seed（42、43）和六種配置均使用同一資料封存版本。每組的分解 Exact Match 為 Test A **0/79**、B **0/28**、C **0/78**、D **0/78**。保留零成功結果及其信賴區間。Test C 驗證的是固定容量內未見的 C 位元長度。 [CUDA 研究報告](runs/research-v01-cuda-20261207/research.json)

### 6.3 Studio 介面盤點

2026-12-09 以瀏覽器核對四頁導航、訓練設定收合、四種 Loss 視窗與自訂橫軸、四張 CUDA 卡與 VRAM、自適應評測集及策略清單、模型與匯出版本選擇，以及維護核取方塊和刪除預覽。模型測試的結果標題與證據欄使用測試回應核對。 [Studio UI](neurorsa/static/studio.js)

Studio／自適應相關測試本次執行 22 項通過，包含暫停續跑、模型匯出、關聯刪除、過期預覽與搬移失敗後的復原。`STOP_UI.bat` 另在獨立 Studio 驗證停止及重複執行，並用其他程序的監聽連接埠驗證拒絕條件。 [Studio 測試](tests/test_data_studio.py) · [自適應與維護測試](tests/test_adaptive_v1.py) · [停止腳本](STOP_UI.bat)

## 7. 暫緩的雙機驗收

待 Node B 可用後，確認兩台主機可讀寫的共享路徑，將同一原始碼與相容 CUDA 配置佈署至兩台。每台以兩張卡配置 Worker，驗證 LAN 連線、四個 run 同步進行、共享檔案鎖、跨機故障接手及產物 SHA-256。一旦啟用 DDP，另行驗證跨機網路、效能與梯度同步。 [雙機驗收步驟](README.md#雙機驗收)

## 8. 指南回歸需求追蹤

| 指南 §18 | 驗收證據 |
| --- | --- |
| ENC-001 | A、B、C 逐欄遍歷固定容量，精確 round-trip。 |
| ENC-002 | MASK 參與運算、PAD 不影響有效位元與分類、空標註不進數值 Loss。 |
| ENC-003 | 位置、欄位及寬度由公開容量建立；未知欄位以 MASK 表示。 |
| DATA-001 | 145 的完整錯誤關係及只給 C 時的合法候選各自驗證。 |
| DATA-002 | 跨 split 任務輸入與 canonical 關係、保留因數及 C 位元長度的稽核。 |
| DATA-003 | 重讀封存資料驗證 SHA-256；變動檔案會被拒絕。 |
| LOSS-001 | 無數值標註時 Loss=0；逐樣本、逐任務權重另有測試。 |
| CORE-001 | 多輪共用相同 Block，參數量不隨輪數增加。 |
| CORE-002 | 下一輪以先前 Ht 和 H0 注入繼續運算。 |
| VERIFY-001 | 模型候選 11、13、143 驗證通過。 |
| VERIFY-002 | 已知因數 12、13 或 11、11 取得非法證據。 |
| VERIFY-003 | C=143 的錯誤候選回 `not_solved`。 |
| VERIFY-004 | 分類頭偏向非法時，缺證據仍維持 `not_solved`。 |
| VERIFY-005 | 合法候選覆蓋錯誤分類頭並標記 disagreement。 |
| VERIFY-006 | C=145 的合法候選通過獨立驗證。 |
| API-001 | 超過容量回 `unsupported`，含 600 位十進位字串回應不失真。 |
| API-002 | 錯 JSON、欄位、任務、型別回 `invalid_request`。 |
| API-003 | 逾時、佇列已滿與未載入回 `error`。 |
| DET-001 | 真實 CPU 套件重複推論及還原快照後 logits 一致。 |
| CKPT-001 | CPU 中斷續跑與連續跑一致，舊 schema 兼容，配置被改寫時拒絕。 |
| MODEL-001 | 權重 SHA-256、架構版本及權重 shape 不符時拒絕。 |
| WORKER-001 | 測試租約過期、協調器重啟、既有 run 寫入鎖及舊租約回報。單台實體主機上由第二張 GPU 從第 5 步接手至第 60 步。跨機驗收暫緩。 |
