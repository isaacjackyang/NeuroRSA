# NeuroRSA Autoresearch 計畫（program.md）

把 [karpathy/autoresearch](https://github.com/karpathy/autoresearch) 的方法搬到本專案：agent 不直接改研究程式碼，而是照本檔一轮一轮地提案、跑固定預算的訓練、評分、決定保留或丟棄，輸贏都留紀錄。本檔與評測面由人類維護，**agent 不得修改**。

方法文件與執行端都已落地。2026-12-08 起 `tools/autoresearch_core/`（9 模組：paths／json_hash／lock／schema／proposal／scoring／decision／report／baseline）＋ `tools/autoresearch.py`（子命令 `init／status／propose／run／confirm／validate`）實作完成，測試 `tests/test_autoresearch_*.py` 共 91 項全過。退出碼：0 成功、2 參數錯、6 取不到 lock、10 schema 失敗、3 validate 不合格、4 有 trial 失敗。

```bash
# 於 repo 根、乾淨環境（PYTHONPATH 清空；runner 對子程式已自帶消毒）
./.venv-cuda/Scripts/python.exe tools/autoresearch.py init
./.venv-cuda/Scripts/python.exe tools/autoresearch.py run --cycles 1 --device cuda:1
./.venv-cuda/Scripts/python.exe tools/autoresearch.py status
```

## 0. 現有零件與缺口

| 已有 | 用途 | 對應 autoresearch |
| --- | --- | --- |
| `evaluation/gate_pool_v1/`（A–E 五 block × 每級 3 題，sha256 封存） | 凍結驗收題組 | 固定評測面 |
| `dataset/<manifest>.json` ＋ `research.py` 的 `dataset_sha256` 核對 | 資料封存與跨 run 一致性 | `prepare.py`（不改） |
| `tools/sweep.py` | 模型形狀篩選（不寫權重） | 批次提案的执行端 |
| `neurorsa/research.py` | 凍結 Test A–D 的 arms 對照（looped／standard／mlp／H0／單任務） | 對照組設計 |
| 七級 course ＋ gate lock | 正規收斂路徑與提交閘門 | 最終驗收，不是調參指標 |

缺的是：提案 → 跑固定預算 → 評分 → 留／丟 → 換 baseline 的自動決策，以及逐輪 `trial_report.json` 與 `DONE` 標記。——2026-12-08 已由 `tools/autoresearch.py` 補齊：GridProposer（v1 網格提案，一輪一鍵）→ 固定 wall-clock 跑 course → `scoring.score_trial` 評分 → `_improvement_decision` 留／丟 → `runs/autoresearch/{best_trial.json, pending_promotions.json, history.jsonl, results.tsv, trials/<id>/{trial_plan,trial_report}.json, DONE}` 帳本。對照 karpathy 原 repo：`prepare.py`＝第 1 節凍結面、`train.py`＝第 2 節 trial config、`program.md`＝本檔、`results.tsv`＝同名帳本。

## 1. 不可動的評測面（= `prepare.py`）

一輪 trial 進行中不得修改；要改就先結束該組比較並重設 baseline：

- 編碼與資料規則：`neurorsa/encoding.py`、`data.py`、`dataset_store.py`、`external_data.py`
- 題目與答案：`evaluation/gate_pool_v1/**`、`evaluation/blind_eval*/**`（答案只供評分，不進模型）
- loss 定義、gate 判定與提交邏輯：`neurorsa/training.py`、`curriculum.py`
- 匯出與推論：`artifact.py`、`quantization.py`、`runtime.py`、`server.py`
- 選定的 dataset manifest 即刻凍結；不同 trial 要放在一起比較，`dataset_sha256` 必須相同，否則該組結果無效

## 2. 唯一可改的候選面（= `train.py`）

一輪只准寫一份 trial config，且只准動這些鍵（CLI 名稱照 `neurorsa.cli course`）：

`kind`、`hidden`、`heads`（須整除 `hidden`）、`blocks`（CLI 上限 8192）、`loops`、`learning-rate`、`batch-size`、`accumulation-steps`、`precision`、`seed`、`stages` 子集、`gate-every`、`validation-every`、`eval-relations`、`--gpu-data-cache`／`--cache-workers`

禁止：動 loss 權重或任務配比、換 gate 題組或 block 順序、把答案餵回模型、改 answer key、動 `.venv*` 依賴版本。

## 3. 固定預算（本方法的關鍵設計）

每輪 wall-clock **600 秒**，不含 import、CUDA 初始化與 int8 資料 cache 建立。原生 `--max-seconds` 尚未實作，`tools/autoresearch.py` 以控制檔準時結束（偵測到第一筆訓練紀錄才起算預算；預設路徑 `<output>/course.control`）：

```bash
sleep 600; printf 'stop\n' > runs/autoresearch/<trial>/course.control
```

每輪必須記錄實際 `optimizer_updates`、`samples_per_second`、`memory_peak_mib` 與使用卡別。只在同 wall-clock 下的 run 互相比較；不得用「多跑一小時」的結果宣稱某形狀或某個 lr 比較好。

## 4. 評分：絕不只看 loss

- 主指標：驗證集 `exact_match`（factor 任務，`validation-every` 對齊預算邊界）＋ 已驗證候選率（由 `product_ok` 與 `candidate_verified` 欄位計算）
- 次指標：`numeric_loss`、`classification_loss`，只作診斷，不用來判定進步
- 成本必須列出入報告，不得藏：optimizer updates、samples/s、peak VRAM、GPU 卡別

實測告誡（取自本專案現況）：`runs/course-v1-20261207` 在 step 905,200 時 `classification_loss`≈7e-4，但同一步的 gate 仍是 `correct 0/3`、`product_ok=false`。只追 loss 會把沒在學誤判成快會了。

## 5. 一輪的循環

1. 讀 `runs/autoresearch/best_trial.json`；不存在時以現行 mainline 預設值作為 baseline
2. 相對 baseline **只改一個鍵**，先寫 `trials/<id>/trial_plan.json`（改動、假設、預期影響）
3. 跑滿 600 秒並停止，權重不落盤
4. 寫 `trials/<id>/trial_report.json`：plan、`dataset_sha256`、主／次指標、成本、對 baseline 的 delta
5. 報告與預期產物齊備才寫 `DONE`；缺任何一個就該 trial 無效，不得進入比較
6. 贏過 baseline 才更新 `best_trial.json`（升級條件見第 7 節）；輸的 trial 一律保留紀錄，禁止刪除失敗實驗
7. 每輪結束主動回報：改什麼、結果如何、下一輪建議

## 6. 對照與種子

- 每個入選假設至少 2 個 seeds 同向才算數；單 seed 的進步只能列為待驗證
- gate block **A** 是調參用的 dev 面。候選要升 baseline，必須另在 **B**（必要時再加 **C**）跑一次確認不劣化
- **E** block 只用於最終報告，任何時候不得參與調參；`blind_eval*` 只在選定最終設定後拆封

## 7. 不得繞過既有硬規則

- trial 屬探測，一律不落盤權重（course 路徑在七級全過前本來就不寫權重、optimizer、RNG 與快照）
- 不得以單容量 API 或 trial 結果宣稱七級課程已通過；提交依 `NeuroRSA_Curriculum_Checkpoint_Spec.md`
- trial 勝出只更新 `runs/autoresearch/best_trial.json`。要變成 mainline 預設值需 Jack 明確批准，再由人類改 `README.md`／`AGENTS.md` 的建議調參節與 Studio defaults

## 8. 本機先例（同一方法已改寫過的兩處）

- `F:\Documents\GitHub\Study_AI\Agent_Eval_Lab`：唯一已實作的同款循環——`evolution/mutator.py` 產候選、`evolution/nightly_evaluator.py` 評分、`scripts/run_nightly.py` 的 `_improvement_decision()` 決定留或丟（含 regression pass-rate gate 與 paired delta）、`rollback/baseline_manager.py` 寫新 baseline。`reports/heat_map_history.json` 留有 `status: rejected` 紀錄（`best_delta_suite_score: -0.0001`），是「失敗也要留檔」的現成例子
- `F:\Documents\GitHub\Study_AI\LLM Fine-Tuning\autoresearch\{program.md,README.md}`：StraTA → LR-QAT → GGUF 管線版 contract，規則相通（DONE marker 才收、只准動 bounded trial surface、套回主線需批准、「Never optimize only loss」）
