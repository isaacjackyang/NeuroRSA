"""診斷知識庫查詢工具（離線、標準函式庫、決定性）。

知識庫：knowledge/diagnostic_kb_v1.json（由 tools/build_diagnostic_kb.py 產生）。
用途：把**我們自己 run 的實測遙測**對應到知識庫的現象→假設→診斷實驗→處置。

    python tools/diagnostic_kb.py stats
    python tools/diagnostic_kb.py list --group 15
    python tools/diagnostic_kb.py show 01-07
    python tools/diagnostic_kb.py search 進位
    python tools/diagnostic_kb.py signals --run runs/run-20261210-093239-e726ca
    python tools/diagnostic_kb.py match --run runs/adaptive-v1/evolve-v1
    python tools/diagnostic_kb.py match --signals loss_stall,val_zero_exact_match
    python tools/diagnostic_kb.py render --out docs/diagnostic-kb.md
    python tools/diagnostic_kb.py --selftest

口徑紀律（來自知識庫本體）：規則的 cause 是**待檢驗假設**，不是因果結論；
處置要經過診斷實驗與驗收才算數；不得只以 Loss 停滯判定容量不足；
封存測驗集不得被自動搜尋反覆利用。
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys

KB_PATH = pathlib.Path(__file__).resolve().parents[1] / "knowledge" / "diagnostic_kb_v1.json"

# 分類 → 來源的優先序（P0 最高）
GROUP_PRIORITY = {
    "01": "P1", "02": "P1", "03": "P1", "04": "P1", "05": "P4", "06": "P4", "07": "P4",
    "08": "P2", "09": "P3", "10": "P3", "11": "P5", "12": "P5", "13": "P1",
    "14": "P0", "15": "P3",
}

# 現象 → 知識庫文字線索（比對 obs/cause，全部由 KB 實際用詞反推，不憑空造規則）
SIGNAL_PATTERNS = {
    "loss_nonfinite": [r"NaN", r"Inf", r"非有限", r"溢位"],
    "loss_stall": [r"長期停滯", r"停滯", r"下降趨緩"],
    "loss_no_descent": [r"從開始就不下降", r"不下降"],
    "loss_oscillation": [r"震盪"],
    "loss_spike": [r"突然暴增"],
    "overfit": [r"過擬合", r"Validation Loss 高"],
    "underfit": [r"欠擬合"],
    "metric_ability_mismatch": [r"Loss 下降但 Accuracy 不變", r"實際能力變差", r"捷徑"],
    "avg_masks_local_error": [r"平均指標掩蓋", r"接近零但答案仍錯"],
    "seed_variance": [r"每次訓練結果差異大", r"不穩定", r"seed"],
    "val_leakage": [r"洩漏", r"Validation Loss 低於"],
    "zero_exact_match": [r"答案全錯", r"完全不會", r"整題"],
    "length_generalization": [r"長度", r"進位", r"借位", r"大數", r"隨機題"],
    "coverage_low": [r"指標不一致", r"信心改變", r"Accuracy 不變"],
    "false_acceptance": [r"平均指標掩蓋", r"局部指標掩蓋", r"整題"],
    "multi_task_interference": [r"多任務", r"任務衝突", r"干擾", r"遺忘"],
    "throughput_degradation": [r"變慢", r"速度", r"吞吐", r"延遲"],
    "memory_pressure": [r"記憶體", r"OOM", r"显存", r"顯存"],
    "data_quality": [r"標註", r"資料品質", r"髒資料", r"非法資料"],
    "lr_problem": [r"學習率", r"LR"],
    "gradient_problem": [r"梯度"],
    "init_problem": [r"初始化"],
    "capacity_shortfall": [r"容量不足", r"容量"],
    "growth_side_effects": [r"成長", r"擴張", r"morphis"],
    "pruning_side_effects": [r"剪枝", r"蒸餾"],
    "numerical_precision": [r"精度", r"混合精度", r"amp", r"bf16", r"fp16", r"量化"],
    "determinism": [r"非確定", r"不可重現", r"重現"],
    "harness_bug": [r"評估程式", r"程式錯誤", r"評測"],
    "looped_model": [r"循環", r"loop", r"迴圈"],
    "attention_problem": [r"注意力", r"attention"],
    "dataset_distribution": [r"分布", r"取樣", r"難度"],
}

# 偵測器釘死的代表規則（實測來源有這些 id；selftest 會驗證存在）
PINNED = {
    "loss_nonfinite": "01-06",
    "loss_stall": "01-07",
    "loss_no_descent": "01-03",
    "loss_oscillation": "01-04",
    "loss_spike": "01-05",
    "overfit": "01-02",
    "underfit": "01-01",
    "seed_variance": "01-11",
    "val_leakage": "01-10",
    "avg_masks_local_error": "01-12",
    "coverage_low": "01-08",
    "false_acceptance": "15-01",
}


def load_kb(path: pathlib.Path = KB_PATH) -> dict:
    kb = json.loads(path.read_text("utf-8"))
    if kb["source"]["counts"]["rules"] != len(kb["rules"]):
        raise ValueError("知識庫計數與規則數不符")
    return kb


def rules_by_id(kb: dict) -> dict:
    return {r["id"]: r for r in kb["rules"]}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _series(items: list, key: str) -> list[float]:
    return [float(x[key]) for x in items if isinstance(x, dict) and _finite(x.get(key))]


def _relative_improvement(values: list[float], window: int) -> float | None:
    """視窗起點→終點的相對改善（知識庫 01-07 的 smoothed_training_loss 口徑）。"""
    if len(values) < 4:
        return None
    tail = values[-window:] if len(values) >= window else values
    first, last = statistics.median(tail[: max(1, len(tail) // 4)]), tail[-1]
    scale = max(abs(first), 1e-9)
    return (first - last) / scale


def _mean_task_metric(records: list[dict], key: str) -> list[float]:
    out = []
    for rec in records:
        tasks = rec.get("tasks") if isinstance(rec, dict) else None
        if not isinstance(tasks, dict):
            continue
        vals = [t[key] for t in tasks.values() if isinstance(t, dict) and _finite(t.get(key))]
        if vals:
            out.append(sum(vals) / len(vals))
    return out


def detect_run(run_dir: pathlib.Path) -> dict:
    """讀一個 run 目錄，回傳 {signal: evidence}。支援四種真實格式：
    NeuroRSA 訓練 run、adaptive-v1 演化 run、autoresearch 帳本、autoloop 狀態。
    讀不到的檔案就跳過（不能假裝偵測到）。"""
    run_dir = pathlib.Path(run_dir)
    signals: dict[str, dict] = {}
    files = {p.name: p for p in run_dir.iterdir() if p.is_file()} if run_dir.is_dir() else {}

    def hit(signal: str, **evidence) -> None:
        signals.setdefault(signal, evidence)

    # --- NeuroRSA 訓練 run：metrics.json / validation.json / final-evaluation.json
    metrics = None
    if "metrics.json" in files:
        metrics = json.loads(files["metrics.json"].read_text("utf-8"))
        loss = metrics.get("loss") or []
        combined = [a + b for a, b in zip(_series(loss, "classification_loss"),
                                          _series(loss, "numeric_loss"))]
        nonfinite = sum(1 for rec in loss
                        if not all(_finite(rec.get(k)) for k in ("classification_loss", "numeric_loss")))
        if nonfinite:
            hit("loss_nonfinite", count=nonfinite, source="metrics.json/loss")
        if combined:
            gain = _relative_improvement(combined, max(20, len(combined) // 5))
            if gain is not None and gain < 0.005:
                hit("loss_stall", relative_improvement=round(gain, 6),
                    samples=len(combined), source="metrics.json/loss")
            first_half = statistics.median(combined[: len(combined) // 2]) if combined else None
            if first_half is not None and combined and combined[-1] > first_half * 1.25:
                hit("loss_spike", latest=round(combined[-1], 4), baseline=round(first_half, 4))
            if combined and combined[0] and combined[-1] / max(combined[0], 1e-9) > 0.92:
                hit("loss_no_descent", ratio=round(combined[-1] / combined[0], 4))
        sps = _series(loss, "samples_per_second")[20:]  # 前 20 筆是暖機
        if len(sps) > 40:
            base = statistics.median(sps[: len(sps) // 2])
            late = statistics.median(sps[-max(5, len(sps) // 10):])
            if base > 0 and late / base < 0.5:
                hit("throughput_degradation", ratio=round(late / base, 3),
                    base=round(base, 1), late=round(late, 1))
        peaks = _series(loss, "memory_peak_mib")
        run_meta = metrics.get("run") or {}
        peak_vram = run_meta.get("peak_vram_mib")
        if peaks and peak_vram and peak_vram > 15000:
            hit("memory_pressure", peak_vram_mib=peak_vram, last_loss_peak=round(peaks[-1], 1))
        validation = metrics.get("validation_history") or []
        em = _mean_task_metric(validation, "exact_match")
        if em and combined:
            train_gain = _relative_improvement(combined, max(20, len(combined) // 3))
            val_gain = _relative_improvement(em, max(3, len(em) // 2))
            if train_gain is not None and val_gain is not None and train_gain > 0.1 and val_gain < 0.01:
                hit("overfit", train_gain=round(train_gain, 4), validation_exact_gain=round(val_gain, 4),
                    note="訓練進步、整題驗證沒進步＝待檢驗假設（需同分布對照）")
        cov = _mean_task_metric(validation, "coverage")
        if cov and cov[-1] < 0.5:
            hit("coverage_low", latest=round(cov[-1], 3))
        fa = []
        for rec in validation[-3:]:
            for task in (rec.get("tasks") or {}).values():
                acc = task.get("false_acceptance") if isinstance(task, dict) else None
                if isinstance(acc, dict) and acc.get("total"):
                    fa.append(acc["count"] / acc["total"])
        if fa and sum(fa) / len(fa) > 0.2:
            hit("false_acceptance", rate=round(sum(fa) / len(fa), 3))

    if "final-evaluation.json" in files:
        ev = json.loads(files["final-evaluation.json"].read_text("utf-8"))
        splits = ev.get("splits") or {}
        rows = {k: v for k, v in splits.items() if isinstance(v, dict)}
        for name, row in rows.items():
            total = row.get("total") or 0
            emn = row.get("exact_matches") or 0
            if total and emn == 0:
                hit("zero_exact_match", split=name, total=total)
            if total and emn / total < 0.05:
                hit("length_generalization", split=name, exact_match_rate=round(emn / total, 4),
                    note="整題成功率極低：需按長度／難分桶對照（知識庫 15 類）")
        if "train" in rows and "test" in rows:
            t, s = rows["train"], rows["test"]
            if t.get("total") and s.get("total"):
                tr = t["exact_matches"] / t["total"]
                te = s["exact_matches"] / s["total"]
                if tr > 0.2 and tr - te > 0.15:
                    hit("overfit", train_exact=round(tr, 4), test_exact=round(te, 4))
                if tr < 0.05 and te < 0.05:
                    hit("underfit", train_exact=round(tr, 4), test_exact=round(te, 4))
        if rows:
            any_row = next(iter(rows.values()))
            if any_row.get("total") and "classification_correct" in any_row:
                cr = any_row["classification_correct"] / any_row["total"]
                er = any_row.get("exact_matches", 0) / any_row["total"]
                if cr > 0.6 and er < 0.15:
                    hit("metric_ability_mismatch", classification_rate=round(cr, 3),
                        exact_match_rate=round(er, 3),
                        note="分類指標漂亮、整題成功率低＝平均指標掩蓋局部錯誤")

    if "studio.json" in files:
        studio = json.loads(files["studio.json"].read_text("utf-8"))
        code = studio.get("exit_code")
        if isinstance(code, int) and code != 0:
            hit("harness_bug", exit_code=code, source="studio.json")

    # --- adaptive-v1 演化 run
    if "registry.json" in files:
        reg = json.loads(files["registry.json"].read_text("utf-8"))
        rounds = [h for h in (reg.get("rounds") or []) if isinstance(h, dict)]
        roll = sum(1 for h in rounds if h.get("action") == "rollback")
        if roll:
            hit("pruning_side_effects", rollbacks=roll,
                note="回滾發生＝結構變更（成長／剪枝）的副作用需逐輪歸因")
        if (reg.get("plateau") or 0) >= 2:
            hit("capacity_shortfall", plateau=reg["plateau"],
                note="平台期：知識庫要求先做診斷實驗，不得只凭停滯判定容量不足")
        best = reg.get("best_dev")
        if isinstance(best, list):
            by = {b.get("bucket"): b.get("exact_match") for b in best if isinstance(b, dict)}
            if by.get("low") and by.get("high") == 0:
                hit("length_generalization", low=by["low"], high=0,
                    note="低難度會、高難度全錯＝長度泛化缺口")
            if all((v == 0) for v in by.values() if v is not None) and by:
                hit("zero_exact_match", buckets=by)
        live = run_dir / "live-round.json"
        if live.is_file():
            import datetime as dt
            age_min = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromtimestamp(
                live.stat().st_mtime, dt.timezone.utc)).total_seconds() / 60
            if age_min > 240:
                hit("loss_stall", live_round_age_minutes=round(age_min, 1),
                    source="live-round.json", note="輪次超過 4 小時未發佈")

    # --- autoresearch 帳本
    if "results.tsv" in files:
        lines = [l for l in files["results.tsv"].read_text("utf-8").splitlines() if l.strip()]
        if len(lines) > 1:
            header = lines[0].split("\t")
            rows = [dict(zip(header, l.split("\t"))) for l in lines[1:]]
            bad = [r for r in rows if str(r.get("gate_delta", "")).startswith("-")]
            if bad:
                hit("dataset_distribution", gate_negative_trials=len(bad),
                    note="閘門進度為負：先查資料／取樣與評選口徑")
            promoted_bad = [r for r in rows
                            if str(r.get("decision", "")).lower() == "promoted"
                            and str(r.get("gate_delta", "")).startswith("-")]
            if promoted_bad:
                hit("harness_bug", promoted_with_negative_gate=len(promoted_bad),
                    note="閘門退步卻被升格＝評選／帳本邏輯必須查")
            prim = [float(r["primary"]) for r in rows if _finite(_to_float(r.get("primary")))]
            if len(prim) >= 3 and statistics.pstdev(prim) > 0.02:
                hit("seed_variance", primary_stdev=round(statistics.pstdev(prim), 4), trials=len(prim))

    # --- autoloop 狀態
    if "autoloop_state.json" in files:
        st = json.loads(files["autoloop_state.json"].read_text("utf-8"))
        if st.get("runner_running") is False and st.get("runner_pid"):
            hit("harness_bug", runner_pid=st["runner_pid"], source="autoloop_state.json",
                note="發車後程序消失＝查崩潰原因，不是調參問題")
    return signals


def _to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def match_signals(kb: dict, signals) -> list[dict]:
    """現象 → 規則候選。每個現象依 KB 實際用詞掃描，依優先序排序。"""
    if isinstance(signals, dict):
        names = list(signals.keys())
    else:
        names = [s.strip() for s in signals if str(s).strip()]
    known = set(SIGNAL_PATTERNS)
    unknown = [s for s in names if s not in known]
    hits: dict[str, dict] = {}
    for name in names:
        if name not in known:
            continue
        patterns = [re.compile(p, re.I) for p in SIGNAL_PATTERNS[name]]
        pinned = PINNED.get(name)
        for rule in kb["rules"]:
            text = f'{rule["obs"]} {rule["cause"]}'
            if any(p.search(text) for p in patterns) or rule["id"] == pinned:
                entry = hits.setdefault(rule["id"], {"rule": rule, "signals": [],
                                                     "priority": GROUP_PRIORITY.get(rule["group"], "P3")})
                entry["signals"].append(name)
    order = {p["priority"]: i for i, p in enumerate(kb["priorities"])}
    return sorted(hits.values(), key=lambda h: (order.get(h["priority"], 9), h["rule"]["id"]))


def format_hits(hits: list[dict], limit: int = 12, signals_evidence: dict | None = None) -> str:
    lines = []
    for hit in hits[:limit]:
        rule = hit["rule"]
        lines.append(f'[{hit["priority"]}] {rule["id"]}（{rule["group_title"]}）← '
                     f'{", ".join(sorted(set(hit["signals"])))}')
        lines.append(f'    現象：{rule["obs"]}')
        lines.append(f'    待檢驗假設：{rule["cause"]}')
        lines.append(f'    診斷實驗：{rule["test"]}')
        lines.append(f'    處置：{rule["act"]}')
    if signals_evidence:
        lines.append("偵測依據：")
        for name, ev in signals_evidence.items():
            lines.append(f'  - {name}: {json.dumps(ev, ensure_ascii=False)}')
    lines.append("※ 以上 cause 均為待檢驗假設；處置要經診斷實驗與驗收才算成立（知識庫紀律）。")
    return "\n".join(lines)


def render_markdown(kb: dict) -> str:
    out = [f'# 神經網路訓練診斷知識庫（{kb["kb_version"]}）', "",
           f'來源：`{kb["source"]["title"]}`（sha256 `{kb["source"]["sha256"][:16]}…`），'
           f'{kb["source"]["counts"]["groups"]} 分類／{kb["source"]["counts"]["rules"]} 規則，'
           f'產生時間 {kb["generated_utc"]}。本檔由 `tools/build_diagnostic_kb.py` 產生，**勿手改**。', "",
           "## 使用紀律（來源聲明，工具使用前提）"]
    out += [f"- {s}" for s in kb["discipline"]]
    out += ["", "## 執行優先序"]
    for p in kb["priorities"]:
        out.append(f'- **{p["priority"]}** {p["domain"]}：{p["action"]}')
    out += ["", "## 規則正式規格欄位（本 v1 實作 obs/cause/test/act，其餘為擴充點）"]
    out += [f"- {s}" for s in kb["rule_spec_fields"]]
    out += ["", "## 診斷規則庫"]
    for group in kb["groups"]:
        out += ["", f'### {group["id"]}　{group["title"]}（{len(group["rules"])} 條）', "",
                "| 規則 | 現象 | 待檢驗假設 | 診斷實驗 | 處置 | 優先序 |",
                "| --- | --- | --- | --- | --- | --- |"]
        for r in group["rules"]:
            cells = [r["id"], r["obs"], r["cause"], r["test"], r["act"],
                     GROUP_PRIORITY.get(group["id"], "P3")]
            out.append("| " + " | ".join(c.replace("|", "／") for c in cells) + " |")
    out += ["", "## 典型 Loss 曲線（假設情境，非實測）"]
    for curve in kb["curves"]:
        if isinstance(curve, list) and len(curve) == 3:
            out.append(f'- {curve[0]}：訓練 {curve[1]}｜驗證 {curve[2]}')
    out += ["", "## 研究領域", "、".join(kb["research_areas"]), "", "## 參考", ]
    out += [f"- {r}" for r in kb["references"]]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", choices=["stats", "list", "show", "search", "signals", "match", "render"])
    ap.add_argument("term", nargs="?", help="show 的規則 id／search 與 render 的關鍵字")
    ap.add_argument("--group")
    ap.add_argument("--run", help="run 目錄（NeuroRSA／adaptive-v1／autoresearch／autoloop）")
    ap.add_argument("--signals", help="逗號分隔的現象名（見 --selftest 清單）")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.mode:
        ap.print_usage(sys.stderr)
        print("需要 mode：stats/list/show/search/signals/match/render（或 --selftest）", file=sys.stderr)
        return 2

    kb = load_kb()
    if args.mode == "stats":
        print("分類", kb["source"]["counts"]["groups"], "規則", kb["source"]["counts"]["rules"],
              "優先序", len(kb["priorities"]), "紀律", len(kb["discipline"]))
        print("來源", kb["source"]["title"], kb["source"]["sha256"][:16])
        print("可偵測現象", len(SIGNAL_PATTERNS), sorted(SIGNAL_PATTERNS))
        return 0
    if args.mode == "list":
        rows = [r for r in kb["rules"] if not args.group or r["group"] == args.group]
        for r in rows:
            print(f'{r["id"]}  {r["obs"]}')
        print(f"共 {len(rows)} 條")
        return 0
    if args.mode == "show":
        rule = rules_by_id(kb).get(args.term or "")
        if not rule:
            print(f"找不到規則 id：{args.term}", file=sys.stderr)
            return 2
        for key in ("id", "group_title", "obs", "cause", "test", "act"):
            print(f"{key}: {rule[key]}")
        print("priority:", GROUP_PRIORITY.get(rule["group"], "P3"))
        return 0
    if args.mode == "search":
        needle = (args.term or "").lower()
        hits = [r for r in kb["rules"] if needle in json.dumps(r, ensure_ascii=False).lower()]
        for r in hits[:200]:
            print(f'{r["id"]}  {r["obs"]} → {r["cause"]}')
        print(f"命中 {len(hits)} 條")
        return 0
    if args.mode == "render":
        text = render_markdown(kb)
        if args.out:
            path = pathlib.Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, "utf-8")
            print("WROTE", path.resolve(), len(text), "chars")
        else:
            print(text)
        return 0

    signals: dict = {}
    if args.run:
        signals.update(detect_run(pathlib.Path(args.run)))
    if args.signals:
        for name in args.signals.split(","):
            signals.setdefault(name.strip(), {"source": "manual"})
    if args.mode == "signals":
        print(json.dumps(signals, ensure_ascii=False, indent=1))
        return 0
    hits = match_signals(kb, signals)
    if args.json:
        print(json.dumps([{"rule_id": h["rule"]["id"], "priority": h["priority"],
                           "signals": sorted(set(h["signals"])), "obs": h["rule"]["obs"],
                           "cause": h["rule"]["cause"], "test": h["rule"]["test"],
                           "act": h["rule"]["act"]} for h in hits], ensure_ascii=False, indent=1))
    else:
        print(format_hits(hits, args.limit, signals))
    return 0


def selftest() -> int:
    kb = load_kb()
    ids = set(rules_by_id(kb))
    checks = []

    def ck(name, cond):
        checks.append((name, cond))

    ck("15 分類 175 規則", kb["source"]["counts"] == {"groups": 15, "rules": 175})
    ck("規則 id 唯一", len(ids) == 175)
    ck("四條使用紀律", len(kb["discipline"]) == 4)
    ck("優先序 P0..P6", [p["priority"] for p in kb["priorities"]] ==
       [f"P{i}" for i in range(7)])
    ck("每條規則五欄飽滿", all(all(str(r.get(k, "")).strip() for k in
                                  ("id", "obs", "cause", "test", "act")) for r in kb["rules"]))
    ck("分類的優先序都有值", set(GROUP_PRIORITY) == {g["id"] for g in kb["groups"]})
    for name, rid in PINNED.items():
        ck(f"釘死規則存在 {name}→{rid}", rid in ids)
        ck(f"釘死規則可被 {name} 命中",
           any(h["rule"]["id"] == rid for h in match_signals(kb, [name])))
    for name in SIGNAL_PATTERNS:
        ck(f"現象 {name} 至少對應一條規則", bool(match_signals(kb, [name])))
    ck("未知現象不炸且不產生規則", match_signals(kb, ["__nope__"]) == [])
    ck("Markdown 渲染含全部規則 id",
       all(rid in render_markdown(kb) for rid in ("01-01", "15-17")))
    ck("渲染含紀律與優先序", "待檢驗假設" in render_markdown(kb) and "P5" in render_markdown(kb))

    # 偵測器：用最小假資料釘住口徑（不讀真實 run，保證 selftest 離線決定性）
    ck("視窗相對改善可計算", _relative_improvement([10.0, 8.0, 6.0, 5.0], 4) is not None)
    ck("非有限值偵測", not _finite(float("nan")) and _finite(1.0))
    ck("_series 略過非數值", _series([{"x": 1}, {"x": "a"}, {}], "x") == [1.0])
    ck("_mean_task_metric 取任務平均",
       _mean_task_metric([{"tasks": {"a": {"exact_match": 1.0}, "b": {"exact_match": 0.0}}}],
                         "exact_match") == [0.5])
    ck("空 run 目錄回空訊號", detect_run(pathlib.Path(__file__).parent / "_不存在的目錄") == {})
    sample = pathlib.Path(__file__).resolve().parents[1] / "runs"
    ck("runs 目錄存在（供 match --run 使用）", sample.is_dir())

    bad = [name for name, ok in checks if not ok]
    print(f"SELFTEST {len(checks)} 項，失敗 {len(bad)} 項")
    for name in bad:
        print("  FAIL:", name)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
