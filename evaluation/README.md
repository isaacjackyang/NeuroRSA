# NeuroRSA 資料與盲測架構

現役課程與盲測均為 128／256／512／1024／2048／3072／4096 bit；16 bit 題庫與資料保留作歷史封存，不納入現役計數。 [七級資料與驗收對照](CURRICULUM_DATA_README.md)

## 切開四種責任

    NeuroRSA/
    ├── dataset/                    唯讀：訓練來源、既有開發資料與現役七級來源
    │   ├── TRAINING_INDEX.json      舊版來源、位元與 SHA-256
    │   └── dataset_v3/              唯讀：現役七級來源與切分索引；原樣保留 16-bit 封存
    ├── evaluation/
    │   ├── blind_eval_v1/           唯讀：獨立盲測，不在 Studio 的 dataset 路徑
    │   │   ├── manifest.json        原資料指紋、盲測筆數及內容指紋
    │   │   └── rsa_〈位元〉/
    │   │       ├── questions/       只含 id、位元、任務、輸入
    │   │       └── answer_keys/     分離的標籤、數值答案、負例證據
    │   ├── gate_pool_v1/            唯讀：累積 checkpoint 驗收題；只選現役七級
    │   ├── blind_eval_16_v1/        唯讀：歷史 16-bit 盲測，不列入現役
    │   ├── tools/blind_score.py     唯讀檢查與離線評分；不載入模型、不連網
    │   └── results/                可寫：評分結果，不覆寫同名檔案
    └── runs/                       可寫：既有訓練輸出與 checkpoint

現役課程依 [v3 資料指南](DATASETS_V3.md) 選取各級 train。累積驗收用 `gate_pool_v1` 的七級共 105 題，不與下面 4,480 題盲測混用；兩者都不進訓練。現行 Studio 仍是單容量模式，匯入 128／256 資料須選 512-bit 容量，不代表已有專用容量或七級課程實作。舊 audit 與 toy16 不作為外部 ABC 匯入檔。

原資料內容檔與新盲測檔標了 Windows 的唯讀屬性，防止一般操作誤寫；它不是 NTFS 權限隔離或防竄改保證。不要把整個 evaluation 目錄交給模型。**題目可供模型讀，答案檔只給評分工具**。若要強制隔離，提供給模型的掛載目錄只能有 questions，不能讓它存取 answer_keys 或 manifest。

## 盲測設計

- 128、256、512、1024、2048、3072、4096 位元，每種 5 個任務（factor、multiply、complete_a、complete_b、validate），每任務 64 正＋64 負，共 4,480 題。
- 所有正關係使用新生因數，不跨任務重複使用同一個正關係，且與製作當時 dataset 內完整資料中已知的因數、模數、固定輸入做去重；也比對原生正關係的可生成負例數值。比較範圍列於 manifest，不包含 runs 中未提供的其他訓練來源、未完成的 .part 或任何外部資料。這些都是合成研究題，不用實際部署金鑰。
- 負例有確定反證，含重複因數、三個大於 1 的整數相乘、奇合數輸入、不能整除、乘積不符。C 單獨輸入時配平位元數和奇偶；不把 not_solved 標成 not RSA。固定題庫不代表任意分布，分開看 factor 的正例完全解出率、負例拒答正確率，以及 not_solved 數量。
- 每題使用獨立呼叫，不使用前一題對話。部分正負例共用已知欄位，整批同一上下文會洩漏提示。第一次的盲測分數先存檔；反覆用本題調參後，不再算盲測。

## 驗證及評分

在 NeuroRSA 根目錄執行（純標準函式庫，不會跑訓練）：
~~~powershell
.\.venv\Scripts\python.exe evaluation/tools/blind_score.py verify --check-dataset
.\.venv\Scripts\python.exe evaluation/tools/blind_score.py score --bits 2048 --predictions evaluation/results/predictions.ndjson --save-as run1-2048.json
~~~

預測檔每行以題目 id 對應。例如：
~~~json
{"id":"128-factor-0001","status":"RSA","a":"<十進位因數>","b":"<十進位因數>"}
{"id":"128-factor-0002","status":"not_solved"}
~~~
上面是欄位示意，不是實際答案。factor 的因數順序不影響分數；multiply 要回 c；complete_a／b 要回缺少欄位；validate 只比較狀態。已知非法才回 not RSA；未知、容量不支援與錯誤分開統計。未作答也計入分母。只有指定 --save-as 才寫分數檔，任何同名檔都不覆蓋。

## RSA-32 與 RSA-64 乘法評測

RSA-32 和 RSA-64 各有 256 道驗證題與 256 道測試題。每題提供兩個不同的質數 A、B，請模型回答乘積 C。四份資料的質因數與乘積皆互異。模型只讀各分組的 `questions/multiply.ndjson`，評分時以 `id` 對應 `answer_keys/multiply.ndjson` 的 `target.c`，用完全相等判分。各檔路徑與 SHA-256 見 [評測索引](rsa_32_64_v1/manifest.json)。

這批資料供獨立的離線乘法評測使用，存放於 `evaluation/`。Studio 現行自適應模式的外部驗證與測試欄位使用 16 位元資料。

## RSA-16、RSA-32 與 RSA-64 分解評測

| 模數位寬 | 驗證題 | 測試題 |
|---|---:|---:|
| 16 bit | 6 | 5 |
| 32 bit | 256 | 256 |
| 64 bit | 256 | 256 |

題目只提供 C，要求給出質因數 A、B。模型讀取各分組的 `questions/factor.ndjson`。評分以 `id` 對照 `answer_keys/factor.ndjson`，A、B 兩個因數都要完全正確，交換順序也算正確。各檔路徑與 SHA-256 見 [分解評測索引](rsa_factor_16_32_64_v1/manifest.json)。

RSA-16 沿用 `data_seed=42` 的開發與保留分組。排除歷史題庫和索引記錄的訓練來源後，再從驗證集移除所有共用測試質因數的題目。RSA-32 與 RSA-64 的分解題也排除了前一批乘法題使用的質因數。Studio 的「自適應學習」可從目標驗證集選用這三個分解題庫，測試集依容量配對。啟動時核對題目和答案的 SHA-256 並保存評測副本，訓練取樣器會排除兩份評測中的質因數。

## 更新規則

資料或試題要擴增時，另開 v2 目錄和索引，重新做整庫去重及 SHA-256，不要直接改 v1。`--check-dataset` 比對盲測 manifest 記錄的原始 `dataset/` 指紋，並不自動驗證另一個 `dataset/dataset_v3/` 或後續擴增；更新來源須另行核對重疊。
