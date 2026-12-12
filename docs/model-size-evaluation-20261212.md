# 模型尺寸評估（2026-12-12 實測版）

委托：Jack 暫停autoloop省卡後指定「開始評估模型尺寸」。所有數字为本機實測或真實模型構建計數，標註「推算」者除外。口徑遵守 skill §5：分類與 numeric loss 分開報、gate 0/3 直接講、不用參數規模暗示會跑通。

## 0. 結論（TL;DR）

1. **參數規模不是已被證實的瓶頸。** 106K → 398M 參數各級實驗的 numeric_loss 全部滯留在 ln2（0.693）附近、gate 全 0/3；512 級 144× 資料擴充毫無改善；過擬合探針（106K 參數、8 組訓練）4,000 步全解 8/8 → 編碼／解碼／gate 判定機制可用，壞的是**泛化／任務表示**，不是容量。
2. **在跑的 0.4B run（`course-0.4B-20261212`，h1536/b14）有配置缺陷**：512 級（1025-token）batch 16 實測 OOM（step 2 需 >15.2 GiB，16 GB 卡裝不下）；batch 8 可跑（峰值 11.4 GiB、0.81 s/step）。course 模式不能中途改 batch，且提交前不落盤——若 128 級 gate 通過後進入 512 級，有 OOM 斃掉整輪（11+ 小時進度全失）的風險。
3. **吞吐代價實測**：0.4B 每步比 450K 主線慢 19.5×、每樣本慢 78×。複製 450K 達 numeric 0.481 的 616K 步：450K 要 3.7 小時，0.4B 要約 72 小時。
4. **建議**：尺寸賭注暫不加碼（見 §6 三個選項）。調參迴路（autoloop）恢復前**必須先修發車閘门的選卡邏輯**——WDDM 下 `mem_get_info` 虛報空閒 VRAM，閘門會挑到 LLM 飽和卡（§5，今日實測踩中）。

## 1. 證據盤點（全部實測）

| run／探針 | 配置 | 步數 | numeric_loss | cls／其他 | gate | 結論 |
| --- | --- | --- | --- | --- | --- | --- |
| 450K 主線（128 級） | h48/b2 cap4096, batch64, fp32 | 616,525 | **0.481**（跌破 ln2） | cls 4e-05 | 6,157 次全 0/3 | 唯一出現學習訊號的層級；exact_match 仍 0 |
| 450K 主線（中期） | 同上 | 154,400 | 0.607 | cls 0.0、bit_acc 0.534 | — | 步數持續壓低 numeric |
| shape-v1 篩選 | 14 run、106K–13.1M、15K 步 | 15,000 | 0.642–0.671 | 13.1M wide-512x4 最差 | 全 0/3 | 15K 步不足以給形狀結論 |
| 512 級 v4 資料擴充 | 560→80,560 組（144×）、同形狀 | 286,050 | 0.687（＝ln2） | bit_acc 0.523＝硬幣 | 2,857 次 0/3、零次部分命中 | **資料量不是 512 級瓶頸** |
| 過擬合探針 | 106,276 參數、8 組訓練 | 4,000 | 0.601→0.217→解出 | 8/8 全解、products_ok 8/8 | — | **架構／編碼／解碼可用；問題是泛化** |
| 0.4B 主線（進行中） | h1536/h24/b14 bf16, batch16×2 | 94,000（11.3 h） | 0.664–0.676 | cls 0.1–0.5 震盪 | **471 次全 0/3**（step 94,000 標記） | 90K 步未見對 450K 的優勢；38 samples/s、峰值 8.6 GiB @128 級 |
| 512 級 VRAM 探針（今日） | 同 0.4B 配置、--stages 512 | 2／145 步 | — | — | — | **b16 → step 2 OOM**（13.82 GiB allocated＋1.27 reserved 仍缺 146 MiB）；**b8 → 峰值 11,679 MiB、0.81 s/step、9.9 samples/s、145 步穩定** |

## 2. 尺寸梯子（meta-device 真實構建計數，非公式估算）

每 transformer block ≈ 12h²（實測 h1536 per-block delta＝28,328,448 vs 12h²＝28,311,552 ✓）。參數量隨 modulus_bits 成長：cap4096−cap512 ≈ 7168×h×2 張表（實測 delta：h1024＋7.34M、h1536＋11.01M）。

| hidden/heads/blocks | cap512 參數 | cap4096 參數 | bf16 狀態（12 B/param） | 單張 16 GB 卡 |
| --- | ---: | ---: | ---: | --- |
| 48/4/2（主線基準） | 106,276 | ≈450,340（實測） | 0.001 GiB | ✓ |
| 96/4/2 | 323,140 | — | 0.004 GiB | ✓ |
| 96/8/4 | 546,436 | — | 0.006 GiB | ✓ |
| 192/8/2 | 1,088,644 | — | 0.012 GiB | ✓ |
| 192/8/4 | 1,977,604 | — | 0.022 GiB | ✓ |
| 384/8/4 | 7,494,148 | — | 0.084 GiB | ✓ |
| 512/8/4 | 13,137,924 | — | 0.147 GiB | ✓ |
| 768/12/4 | 29,144,068 | — | 0.325 GiB | ✓ |
| 1024/16/4 | 51,441,668 | 58,781,700 | 0.575 GiB | ✓ |
| 1536/24/8 | 228,225,028 | — | 2.55 GiB | ✓ |
| **1536/24/14（現行 0.4B）** | **398,195,716** | 409,205,764 | 4.45 GiB | ✓@128 級（實測峰值 8.6 GiB）；**512 級 b16 OOM／b8 11.4 GiB** |
| 2048/16/4 | 203,546,628 | — | 2.27 GiB | ✓ |
| 2048/32/8 | 404,963,332 | — | 4.52 GiB | ✓（128 級） |
| 3072/24/4 | 456,314,884 | — | 5.10 GiB | ✓（128 級） |
| 4096/32/2 | 407,003,140 | 436,363,268 | 4.55 GiB | ✓（128 級） |
| 8192/32/2 | 1,619,312,644 | ≈1.68B | **18.1 GiB** | ✗ 狀態即爆卡 |

VRAM 判讀口径：bf16 混合訓練約 12 B/param（權重＋grad＋fp32 master＋AdamW m/v）；activation 隨 batch×seq×blocks 線性漲；單卡預算＝狀態＋activation＋約 1 GiB context。**大模型的 batch 必須隨 token_length 調降**（128 級 257-token 與 512 級 1025-token 差 4×），`BATCH_SIZES` 預設值不可直接沿用到大模型。

## 3. 吞吐與 wall-clock 成本（實測錨點）

| 配置 | 步速 | 樣本吞吐 | 備註 |
| --- | --- | --- | --- |
| 450K（h48/b2, batch64, fp32, 5070 Ti） | 46.3 步/s | 2,965 samples/s | bench_stage.py 實測（skill §7c） |
| 0.4B @128 級（batch16×2, bf16, 5060 Ti） | 2.38 步/s（0.42 s） | 38 samples/s | 現行主線實測 |
| 0.4B @512 級（batch8, bf16, 5060 Ti） | 1.24 步/s（0.81 s） | 9.9 samples/s | 今日探針實測 |

- 每步成本：0.4B ≈ 450K 的 **19.5×**；每樣本 ≈ **78×**（batch 也小 4×）。
- 複製 616K 步（450K 達 numeric 0.481 的步數）：450K ≈ **3.7 h**；0.4B@128/b16 ≈ **72 h**；0.4B@512/b8 ≈ **139 h**。
- 中間尺寸（1M–200M）**無吞吐實測**——要形狀結論必須現測，不得線性內插當證據。

## 4. 硬約束（當今代碼實況）

- `hidden` ≤ 8192 且須被 heads 整除；`heads` ≤ 128；`loops` ≤ 16（standard 必須 loops=1）。
- `blocks`：CLI 為 `positive_integer` **無上限**、ModelConfig ≤ 8192、實測 blocks=14 正常（舊筆記「CLI 上限 8」已過時）。
- **SDPA 已接線**（model.py:203/211 `scaled_dot_product_attention`）——model-scaling.md §1「無 flash 時 attention scores 8.6 GB/層」為舊假設；mask 是否走 memory-efficient backend、8193-token（4096 級）實際上限**未實測**，4096 級漲規模前必须先測。
- 無 DDP／FSDP／gradient checkpointing → 只有單卡解；7B 前置條件（§4 下注順序第 4 條）一項都沒滿足。
- 4096 級起點候選：h1024/b4 cap4096＝58.8M 參數是梯子裡最務實的大模型入口（activation 未測）。

## 5. WDDM 選卡地雷（2026-12-12 新發現；autoloop 恢復前必讀）

1. **`torch.cuda.mem_get_info` 在本機虛報空閒 VRAM**：cuda:1（5070 Ti，被 LLM 服務佔到只剩約 1.1 GiB）回報 14.7 GiB free——WDDM 把系統記憶體計入可用。nvidia-smi 的專屬 VRAM 計數才是真相。
2. **torch device 序 ≠ nvidia-smi index**。今日實測映射：torch cuda:0↔nvidia idx2、cuda:1↔idx3（兩張 5070 Ti LLM 卡）、cuda:2↔idx0（0.4B 主線）、cuda:3↔idx1（近空 5060 Ti）。
3. **autoloop 發車閘門用 mem_get_info 挑「free ≥12 GB」的卡 → 會挑到 LLM 飽和卡**。今日兩個探針發車即崩（cuda:1 實為飽和卡）。恢復調参迴路前：閘門改 nvidia-smi 專屬 VRAM 計數、或釘死已驗證空卡、或發車前加配置 canary。
4. **大型 `torch.empty` 配置測試危险**：在 0.4B 主線卡上配置 8 GiB buffer 把 nvidia-smi used 推到 16011/16311 MiB（WDDM overflow 擠相鄰卡）。本次無損（主線回復正常、step 94,000 續跑）但未可重試。
5. **VRAM 耗盡的表現不唯一**：CLI 入口下可表現為 `cudaErrorOperatingSystem`（WDDM fallback 路徑失敗）且 cli.py:438 catch-all 吞掉 traceback；**直接從 Python 呼叫 `run_course` 才拿得到真正的 `OutOfMemoryError`**——診斷技巧。

## 6. 0.4B run 處置選項（Jack 決定）

現況：step 94,000 @128 級、gate 471 次全 0/3、numeric 0.664–0.676（無可見優勢）、每步 19.5× 成本、512 級 b16 配置缺陷、course 不可 checkpoint/resume（死了 11 小時全失）。

- **(a) 停掉騰卡**（提議）：兩張 5060 Ti 跑 ≤25M 形狀篩選（≥50K 步、2 seeds、wall-clock 預算）＋把資源投入任務表示／解碼實驗（512 級 flat 線與過擬合探針共同指向的方向）。
- **(b) 續跑當 128 級長期觀察**：接受它大概率過不了 128 gate（471 次 0/3 的趋势）、若真過了 gate 進入 512 級還有 b16 OOM 風險。
- **(c) 停掉、改用 512 級 batch 8 重啟 0.4B**：若仍要賭尺寸，這是唯一實測可行配置（11.4 GiB 峰值）；代碼是放棄现有 94K 步（無checkpoint 可継）。

提議 (a) 的理由：過擬合探針（機制可用）、144× 資料（512 級無效）、跨尺寸對比（106K–398M 無優勢）三線證據都指向泛化／表示而非容量；此時漲尺寸只会把負結果變貴（model-scaling.md §4 下注順序第 2 條：「只有出現訊號才漲參數階梯」——450K 的 0.481 有訊號但 gate 未過，0.4B 連 numeric 訊號都還沒出現）。

**決議（2026-12-12 13:58，Jack 選 (a)）**：0.4B run 已用控制檔 `stop` 乾淨停止——step 95,188、`stopped_without_weights`、無權重落盤、遙測（progress/gate/validation 471 條）全保留在 `runs/course-0.4B-20261212/`。騰出的兩張 5060 Ti（torch cuda:2/3＝nvidia idx0/1）已發車 **`shape-v2` 形狀篩選**：7 形狀×2 seeds＝14 runs、預算 50,000 步/run、fp32、gate-every 250、`tools/sweep.py` 發車（launcher session proc_5fff0005e0ee）＋孤兒守衛兜底（sweep 父程序若被 6h timeout 砍掉，守衛在每個 run 達預算處補寫 stop，守衛 log＝scratch/shape-v2-guard.log）。發車實測：14 runs 全部起步、兩卡 98%、LLM 卡未受波及。任務表示／解碼實驗為下一條研究線（尚未發車）。

**17:42 用户指示停止所有任務（已執行）**：14 runs 全數以控制檔 `stop` 乾淨退出（`stopped_without_weights`，最終步數 19,333–39,448、合計約 39.2 萬步＝預算的 56%）；sweep 父程序偵測到全部 run 結束而自行收尾，寫出 `runs/shape-v2-summary.json`＋比較表（17:42），守衛同刻正常退出（未觸發任何補停）。GPU 已釋放。**中期結果（未達 50K 預算，僅供方向參考）**：尺寸與 numeric 呈負相關——mid-128x6（1.32M）兩 seed 最佳（num_min 0.6308/0.6310）、base-48x2（106K）次佳（0.6367/0.6464），最大的 wide-512x4（13.1M）最差（0.6632/0.6642）；全部 gate 0/3、無 run 跌破 0.60 訊號線；wide-512x2-s43 分類 loss 0.0058 但 numeric 0.6605，再現「分類收斂≠在學因數」。遙測全保留於 `runs/shape-v2-*`。

## 7. 附註

- 探針產物已清理（`runs/probe-tb-2`、`runs/probe-tb-3` 刪除）；探針全程零權重落盤（course 規格）。
- autoloop 已Pause：控制檔 `runs/autoresearch/run.control`＝pause＋發車 `30c39010d1c3`／看門狗 `514ea466c8e0` 兩個 cron 已 pause（2026-12-12 13:24）。恢復＝刪控制檔＋resume 兩個 job，**但先修 §5 選卡問題**。
- 進化迴路（adaptive-v1）維持 12/11 的人工停止狀態，本次未動。
