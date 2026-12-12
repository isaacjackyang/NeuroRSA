# NeuroRSA Agent 操作指南

從專案根目錄 `F:/Documents/GitHub/NeuroRSA` 操作。安裝步驟、完整架構與用法見 [README](../README.md)；設計契約見 [SDD](NeuroRSA_SDD.md) 與 [七級 Checkpoint 規格](NeuroRSA_Curriculum_Checkpoint_Spec.md)。本文件只寫 **Agent 如何操作與如何判斷結果**（2026-12-11 依程式碼與 `--help` 實測更新）。

## 0. 開工前的硬性紀律

1. **環境消毒**：從 Hermes／排程／CI 起的任何 `.venv-cuda` 程式都要 `env -u PYTHONPATH` 前綴。父行程 export 的 `PYTHONPATH` 會蓋進 venv，症狀是 `No module named 'numpy._core._multiarray_umath'`（`sys.path` 一查就穿）。
2. **裝置編號有兩套**：PyTorch 的 `cuda:N` 與 `nvidia-smi`／工作管理員序號**排序不同**。開跑前兩邊都查，用 **GPU UUID** 對照，不要假設 `cuda:3` 是 nvidia-smi 的 3 號卡，也不要假設空卡就是某號卡：
   ```
   nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv
   env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe -c "import torch;[print(i,torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
   ```
3. **非 git 版控**：改 `neurorsa/` 任何檔案前逐檔 `cp` 備份（例：`_backup_pre_harvest_20261211/`）。`runs/` 在外接 HDD，曾發生整包被清空且資源回收桶一併清空 → 重要產物要另存副本；長期 run 前先確認剩餘容量。
4. **紅線清單**（違反即為無效工作）：
   - `evaluation/blind_eval_v1`／`blind_eval_16_v1` 只供外部評分，**不得進訓練、不得給模型**。
   - `dataset_v3/manifest.json` 是凍結資料源；換 manifest 就是不同實驗，**不同 manifest 的結果不得放同一張表**。
   - `docs/program.md` 是人類維護的研究契約，**不得重推導或修改**；調參只准動它第 2 節允許的 CLI 鍵，一次一鍵。
   - **不得用單容量 `train` 代跑七級課程**，也不得據此宣稱七級通過。
   - 七級 gate 只用 `--gate-block` 指定的那一 block（A–E 是累計版本，`manifest.json` 逐 block 記 questions／answers SHA-256）。

## 1. 七級課程：已實作

`neurorsa.cli course` 已實作（`neurorsa/curriculum.py`；契约測試 `tests/test_curriculum.py` 15 passed）。規則：同一模型同一 optimizer 走 128→256→512→1024→2048→3072→4096 bit；每級通過後以同一份最終權重重驗，**每級分解完全正確率 100% 才提交 checkpoint，中途不落盤**。每成功一輪每級加 3 題並保留舊題，A→A–E 共 21／42／63／84／105 題。

```
env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe -u -m neurorsa.cli course \
  --output runs/course-v1-<date> --datasets dataset/dataset_v3 \
  --gate-pool evaluation/gate_pool_v1 --gate-block A --device cuda:1 \
  --gpu-data-cache --cache-workers 12
```

**course 沒有步數上限**（設計如此，`steps_limit` 為 `null`）：停止要用控制檔，不是等它自己停。要跨 session 存活就用受管理的背景程序啟動，並監聽 `promoted`／`committed`／`final_review`／`failed`／`Traceback`／`OutOfMemory` 等事件字串。

## 2. 監控單容量 run

Studio 預設在 `http://127.0.0.1:8088`。先用 `/session` 確認使用者指定的 `run_id`、`active_run`、裝置與 GPU 遙測，再查該實驗。

| 讀取介面 | 使用時機 |
| --- | --- |
| `GET /studio/api/session` | 找 `runs`、`active_run`、`active_adaptive`、`active_exports`、`gpus`、`devices`、`models`、`defaults`、`precisions`、`modulus_profiles`、`dataset_files`、`capabilities` |
| `GET /studio/api/runs/{run_id}` | `status`、目前 `step`、`training.steps`、分類與數值 loss、`validation_history`、`benchmark`、失敗訊息 |
| `GET /studio/api/runs/{run_id}/checkpoint` | 可續訓步數、架構、原訓練設定與裝置（會讀 Checkpoint，只在診斷／續訓時用） |
| `runs/<run_id>/validation.json`、`metrics.json`、`dataset/manifest.json` | 直接從 CLI 跑的實驗，或要完整評測與資料封存紀錄（Studio 歷史回應會抽樣） |

```powershell
$studio = 'http://127.0.0.1:8088/studio/api'
$session = Invoke-RestMethod "$studio/session"
$session.runs | Select-Object id, name, status, package_ready, can_resume
if ($session.active_run) {
    $run = Invoke-RestMethod "$studio/runs/$($session.active_run)"
    $run | Select-Object id, status, step, @{Name='target'; Expression={$_.training.steps}}, error
    $run.loss | Select-Object -Last 1
    $run.validation_history | Select-Object -Last 1
}
```

- `completed`＝達成步數目標並匯出；`stopped`＝手動停止後已保存及匯出；`training.steps` 為 `null`＝持續訓練。達到目標步數後仍可能在評測或匯出。
- `paused`、`cancelled`、`failed`、`disconnected` 要各自回報；失敗時保留錯誤訊息，必要時查 `progress.log` 與 `can_resume`。
- **API 連線失敗先查 run 檔案**，避免把服務暫時離線誤報成訓練失敗（曾有把「啟動失敗」報成「無數據」的教訓：先確認輸出目錄與控制檔真的存在）。
- 訓練速度看 `loss` 裡的 `samples_per_second`，峰值記憶體查 `metrics.json` 的 `run.peak_vram_mib`／`run.peak_vram_by_device_mib`。

## 3. 監控自適應研究（V1.0）

| 讀取介面 | 使用時機 |
| --- | --- |
| `GET /studio/api/adaptive` | 研究清單（含執行中項目） |
| `GET /studio/api/adaptive/{run_id}` | 明細：分支、當輪、門檻判斷、匯出進度（`manual_export_percent`）、決策歷史 |
| `GET /studio/api/adaptive/{run_id}/package` | 匯出套件（`.nrsa`） |
| `runs/adaptive-v1/<run_id>/plan.json` | 組態與資料指紋 |
| `runs/adaptive-v1/<run_id>/registry.json` | **分支譜系、門檻判斷、預算、incumbent、回滾計數**（判讀演化成效的主檔） |
| `runs/adaptive-v1/<run_id>/live-round.json` | 本輪即時進度（`phase`: running／selecting／saving） |
| `runs/adaptive-v1/<run_id>/report.json`、`comparison.json` | 最終評測；A／B／C／D 配對實驗的步數、曝光與時間 |

判讀要點：每輪必有「同預算延續對照分支」；候選必須勝過它且退步在 `gate_tolerance` 內，否則該輪回滾保留父權重。**只看 loss 曲線不能宣稱在學**——要看開發集各難度完全正確率、incumbent 變化與回滾計數。

控制：`POST /studio/api/adaptive`（建立）、`POST /studio/api/adaptive/{id}/export`（手動匯出）、`POST /studio/api/adaptive/{id}/{action}`（`pause`／`resume`／`stop`）。CLI 端控制檔是 `<output>/adaptive-v1.control`，寫 `pause` 會等當輪落盤後退出，之後以**同組態＋同輸出目錄＋`--resume`** 續跑。

## 4. 提交、續訓與控制

| 動作 | 介面／方式 |
| --- | --- |
| 新訓練 | `POST /studio/api/runs`（`steps: null`＝不限步數） |
| 續訓 | `POST /studio/api/runs/{run_id}/resume`（可指定較高總步數） |
| 邊界保存 | `POST /studio/api/runs/{run_id}/save`（保存後繼續） |
| 停止（不保存）／停止並存 Checkpoint／停止＋跑測驗集＋保存 | `POST /studio/api/runs/{run_id}/halt`、`.../save_stop`、`.../stop` |
| 解題／逐輪探測 | `POST /studio/api/runs/{run_id}/solve`、`.../inspect` |
| CLI 控制檔 | `<run>/training.control` 寫 `stop`／`halt`／`save_stop`；手動保存＝同路徑加 `.save`；`--control` 可改路徑 |
| CLI 續跑 | 同組態＋同輸出目錄＋`--resume`；輸出目錄已有 `checkpoint.pt` 且未給 `--resume` 時一律拒跑 |

調參建議：從 `/session` 的 `defaults`、`devices`、`precisions`、`modulus_profiles`、`dataset_files` 取本機可用設定再產建議。`hidden` 須能被 `heads` 整除；Standard／MLP Mixer 的 `loops` 設 1；MLP Mixer 用 `heads: 1` 且適用 16 位元；`h0_alpha` 只適用 Looped；`state_slots`（循環狀態槽）只適用 Looped、預設 0（小模型 16-bit 短任務無幫助；大模型 hidden≥128×長訓練 6000 步實測 3 seeds 同向有效——complete 任務 0→0.05–0.10、late numeric −0.044，見 `.hermes/plans/2026-12-12_100740-recurrent-state-feedback.md` §9）；大於 16 位元須外部資料。比較候選時固定資料、`data_seed`、評測樣本數與同一預算，**一次只改一個鍵**，並記錄每次改動。要 Agent 代跑：新設定用 `POST /runs`，同 run 續訓用 `POST /runs/{id}/resume`；不同架構／精度／學習率各自建立新 run。選用已匯出模型以 `/session` 的 `models[].id` 為準，續訓要用 run ID 與該 run 的 Checkpoint。

**依 `capabilities` 判斷功能**（`/session` 回報，例：`adaptive_v1`、`adaptive_shape_search`、`adaptive_lossless_expansion`、`adaptive_ligo`、`adaptive_sparse_experts`、`adaptive_throughput_tuning`、`hybrid_training`、`capacity_transfer`、`maintenance`、`maintenance_family`、`trial_training_control`、`autoresearch_control`）。本檔若與 `capabilities` 衝突，以 `capabilities` 為準並回報文件過時。

## 5. 自主演化迴路（autoresearch）的運作與判讀

```
env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe tools/autoresearch.py init
env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe tools/autoresearch.py run --cycles 2 --device cuda:1
env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe tools/autoresearch.py status
```

- 帳本在 `runs/autoresearch/`：`results.tsv`（逐 trial）、`history.jsonl`、`best_trial.json`、`pending_promotions.json`，執行期自帶鎖（並行會直接退出）。停止＝寫 `runs/autoresearch/run.control` 內容 `stop`（新版 Studio 監控台的「停止研究迴路」按鈕會寫同一個檔，`GET /studio/api/autoresearch` 可讀 `control`／`running`／`trial_count`）。中斷單輪探測＝寫 `<trial>/course/course.control`（Studio 的「停止這輪」按鈕走這條，capability `trial_training_control`）；該輪會被記為失敗，迴路繼續下一輪。
- 評分口徑：驗證集 `exact_match`＋已驗證候選率；**loss 只當診斷**。贏過 baseline 才進 block B 確認，確認通過才升格。
- 提案器：`grid`（預設，純規則）／`llm`／`hybrid`（LLM 端點預設 :8081）。用 LLM 提案時，**帳本要能追出每筆提案的來源與參數**，不得讓模型自報信心值。
- 無人值守的推播原則：只在**升格、回滾、崩潰、卡住**（帳本無新 trial、`live-round.json` 久未更新、控制檔被寫 `stop`）時通知；其餘靜默。

## 6. 報告規格（不得偷工）

回報訓練／研究結果時要附：run ID、步數（目前／目標）、評測指標（`exact_match` 與 per-task／per-difficulty 分解、已驗證候選率）、資源實測（wall time、RSS／峰值 VRAM、samples per second）、產物路徑與 SHA-256（`checkpoint.pt`／`.nrsa`／`report.json`）。

- **訓練 CE 與 config 註解都不算證據**；宣稱「學起來了」要有評測集數字與分母（樣本數）。
- 註明 manifest 與 `dataset_sha256`、`evaluation_scope`；不同 manifest 的兩輪結果不得放在一起比較。
- 宣稱「可續跑」要有 `--resume` 實測；宣稱「七級通過」要有 gate block 的逐級 100% 紀錄。

## 7. 診斷知識庫（自動化診斷的依據）

判讀 run 用工具，不憑印象：`.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py match --run <run 目錄>`。吃得下四種真實格式：NeuroRSA 訓練 run（`metrics.json`／`final-evaluation.json`／`studio.json`）、adaptive-v1 演化 run（`registry.json`／`live-round.json`）、autoresearch 帳本（`results.tsv`）、autoloop 狀態（`autoloop_state.json`）。正典在 `knowledge\diagnostic_kb_v1.json`（15 分類／175 規則，由 `tools\build_diagnostic_kb.py` 產生，**勿手改**）；`docs\diagnostic-kb.md` 也是產生物，不要手寫。

- 規則形狀＝現象 → **待檢驗假設** → 診斷實驗 → 處置，並服從優先序 P0（安全與正確性，例：非有限數值）→ P1（訓練與最佳化）→ P2（資料）→ P3（目標與評估）→ P4（架構診斷）→ P5（成長／剪枝）→ P6（架構重設）。
- 紅線：cause 是假設，**不得**在報告裡寫成結論；**不得只以 Loss 停滯判定容量不足**（先做 LR sweep、更新比例、單批次過擬合等診斷實驗）；**封存測驗集（`evaluation/blind_eval_v1`）不得被自動搜尋反覆利用**。
- 兩條自轉都已接線：看門狗推播附 `KB[P#] …` 行；LLM 提案器的 prompt 有 KB 附加區（`tools\autoresearch_core\llm_prompt.py:kb_hint_lines`，不佔 §3.3 的 20 條 constraints 上限）。因此 prompt 內容變 → `prompt_hash` 跟著變，這是預期的，不是 bug。
- 動過 KB 相關程式就跑 `.\.venv-cuda\Scripts\python.exe tools\diagnostic_kb.py --selftest`（70 項釘死）。

## 8. 何時使用 MCP

能讀取工作區與本機 Studio 的 Agent 可直接使用上面的操作。若要讓只透過 MCP 呼叫工具的客戶端使用 NeuroRSA，可先把「列出實驗」、「讀取單一實驗狀態」、「查最新模型」包成唯讀工具，重用現有 API；提交訓練、續訓與暂停可依需要沿用現有操作介面。 [MCP 工具文件](https://modelcontextprotocol.io/docs/develop/build-server)
