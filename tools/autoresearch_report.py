"""autoresearch 早報：讀迴路帳本產繁體中文日報（純 stdlib，Telegram 友善條列）。

資訊來源（全部唯讀，不得改動）：
- results.tsv：逐輪帳本（欄位見 tools/autoresearch.py 的 LEDGER_COLUMNS；
  此處自带一份副本，避免 import runner 造成耦合）。注意 created_at 欄位
  實際寫入的是 trial 的 started_at。
- history.jsonl：事件流（timestamp／trial_id／reasons／...）。
- best_trial.json：目前 baseline（config、seed_metrics、promotion_history）。
- pending_promotions.json：待確認項。以上檔案可能不存在＝空狀態，須優美處理。

唯一允許寫入的目標檔：<root>/daily_report_latest.md（temp＋os.replace 原子寫）。
本腳本不得 import torch／neurorsa，與 tools/autoresearch_core 同規則（純 stdlib）。
地雷：Windows 主控台可能是 Big5/cp950，print 中文前先 reconfigure stdout 为
UTF-8（errors=replace）；日報檔一律 UTF-8。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = Path("runs") / "autoresearch"
REPORT_FILENAME = "daily_report_latest.md"

# 與 tools/autoresearch.py 的 LEDGER_COLUMNS 保持一致（自帶副本，避免耦合 runner）。
LEDGER_COLUMNS = ("trial_id", "created_at", "role", "changed_key", "after_value", "seed",
                  "gate_block", "status", "primary", "baseline_primary", "delta_primary",
                  "gate_rate", "gate_delta", "samples_per_second", "optimizer_updates",
                  "memory_peak_mib", "device", "decision", "trial_dir")

# §4.2：GATE_BLOCKS = A/B/C/D；E 禁止用於調參（見 tools/autoresearch_core/schema.py）。
ALLOWED_GATE_BLOCKS = ("A", "B", "C", "D")
CONFIRMATION_GATE_BLOCK = "B"

# 失敗 status（results.tsv）以外的都算失敗；completed 為成功。
SUCCESS_STATUS = "completed"


# --- 小工具 ------------------------------------------------------------------


def _to_float(text: Any) -> float | None:
    """帳本欄位字串轉 float；空字串／None／非法值回 None。"""
    if text is None:
        return None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    text = str(text).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_iso(text: Any) -> datetime | None:
    """解析 ISO 時間戳（容忍結尾 Z）；失敗回 None。"""
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def fmt4(value: float | None) -> str:
    """日報數字一律保留 4 位小數。"""
    return f"{value:.4f}" if value is not None else "—"


def _fmt_value(value: Any) -> str:
    """changed_key／after_value 这类调参值的紧凑显示。"""
    if value is None:
        return "（無）"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = f"{value:.4f}"
        try:
            if float(text) != value:  # 4 位小數會失真時退回原值顯示
                return repr(value)
        except (TypeError, ValueError):
            pass
        return text
    return str(value)


def _reconfigure_stdout() -> None:
    """Windows 主控台可能非 UTF-8；設為 UTF-8＋replace 避免 print 中文炸掉。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


# --- 載入（唯讀；缺檔＝空狀態） ------------------------------------------------


def load_ledger(path: Path, warnings: list[str]) -> list[dict[str, str]]:
    """讀 results.tsv（TSV 含表頭）。缺檔回空列表；壞行跳過並記警告。"""
    if not path.is_file():
        warnings.append(f"results.tsv 不存在（空狀態）：{path}")
        return []
    rows: list[dict[str, str]] = []
    bad = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", restval="")
        header = tuple(reader.fieldnames or ())
        if header and header != LEDGER_COLUMNS:
            warnings.append("results.tsv 表頭與 LEDGER_COLUMNS 不一致，仍盡力解讀")
        for raw in reader:
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if not row.get("trial_id"):
                bad += 1
                continue
            rows.append(row)
    if bad:
        warnings.append(f"results.tsv 有 {bad} 行缺 trial_id，已跳過")
    return rows


def load_history(path: Path, warnings: list[str]) -> list[dict[str, Any]]:
    """讀 history.jsonl；缺檔回空列表；壞行跳過並記警告。"""
    if not path.is_file():
        warnings.append(f"history.jsonl 不存在（空狀態）：{path}")
        return []
    events: list[dict[str, Any]] = []
    bad = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(parsed, dict):
                events.append(parsed)
            else:
                bad += 1
    if bad:
        warnings.append(f"history.jsonl 有 {bad} 行無法解析，已跳過")
    return events


def load_json_file(path: Path, warnings: list[str], *, label: str) -> dict[str, Any] | None:
    """讀 JSON 檔；缺檔回 None（空狀態）；壞檔記警告回 None。"""
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        warnings.append(f"{label} 無法解析（{exc}），以空狀態處理")
        return None
    return parsed if isinstance(parsed, dict) else None


# --- 組報告資料 ----------------------------------------------------------------


def _within_since(timestamp: Any, since_dt: datetime | None, unparseable: Counter) -> bool:
    """--since 過濾：時間戳可解析且早於 cutoff 則排除；無法解析者保留。"""
    if since_dt is None:
        return True
    parsed = _parse_iso(timestamp)
    if parsed is None:
        unparseable[str(timestamp) if timestamp else ""] += 1
        return True
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed >= since_dt


def build_report_data(root: Path, *, since: str | None = None,
                      since_dt: datetime | None = None) -> dict[str, Any]:
    """讀 root 下帳本，組出結構化報告資料（--json 與文字版共用）。"""
    warnings: list[str] = []
    rows = load_ledger(root / "results.tsv", warnings)
    events = load_history(root / "history.jsonl", warnings)
    best = load_json_file(root / "best_trial.json", warnings, label="best_trial.json")
    pending_doc = load_json_file(root / "pending_promotions.json", warnings,
                                 label="pending_promotions.json")

    unparseable: Counter = Counter()
    if since_dt is not None:
        rows = [row for row in rows
                if _within_since(row.get("created_at"), since_dt, unparseable)]
        events = [event for event in events
                  if _within_since(event.get("timestamp"), since_dt, unparseable)]
    if unparseable:
        warnings.append(f"有 {sum(unparseable.values())} 筆時間戳無法解析，--since 過濾時保留")

    # 跑動時間窗（history 首末 timestamp）
    stamps = sorted(filter(None, (_parse_iso(event.get("timestamp")) for event in events)))
    window = {
        "first": stamps[0].isoformat() if stamps else None,
        "last": stamps[-1].isoformat() if stamps else None,
        "events": len(events),
    }

    # 各 role 各 status 的 trial 數
    by_role_status: dict[str, dict[str, int]] = {}
    by_status: Counter = Counter()
    for row in rows:
        role = row.get("role") or "（unknown）"
        status = row.get("status") or "（unknown）"
        by_role_status.setdefault(role, Counter())[status] += 1
        by_status[status] += 1
    trials = {
        "total": len(rows),
        "by_role_status": {role: dict(counts) for role, counts in sorted(by_role_status.items())},
        "by_status": dict(sorted(by_status.items())),
    }

    # 目前 baseline
    baseline_data: dict[str, Any] | None = None
    if best is not None:
        config = best.get("config") or {}
        stages = config.get("stages")
        if isinstance(stages, (list, tuple)):
            stages_display = "→".join(str(stage) for stage in stages)
        else:
            stages_display = str(stages) if stages is not None else "（無）"
        seed_metrics = []
        for seed, metric in sorted((best.get("seed_metrics") or {}).items(),
                                   key=lambda item: str(item[0])):
            metric = metric if isinstance(metric, dict) else {}
            seed_metrics.append({
                "seed": str(seed),
                "primary": _to_float(metric.get("primary_score")),
                "gate": _to_float(metric.get("gate_correct_rate")),
                "gate_block": metric.get("gate_block"),
            })
        history_entries = []
        best_changed_key = best.get("changed_key")
        for entry in best.get("promotion_history") or []:
            if not isinstance(entry, dict):
                continue
            before = entry.get("before_value")
            if before is None and best_changed_key is not None \
                    and entry.get("changed_key") == best_changed_key:
                before = best.get("before_value")  # 最新一次 promotion 的原值記在 best 上層
            history_entries.append({
                "timestamp": entry.get("timestamp"),
                "trial_id": entry.get("trial_id"),
                "changed_key": entry.get("changed_key"),
                "before": before,
                "after": entry.get("after_value"),
            })
        baseline_data = {
            "baseline_id": best.get("baseline_id"),
            "status": best.get("status"),
            "config": {
                "stages": stages_display,
                "hidden": config.get("hidden"),
                "learning_rate": config.get("learning-rate"),
                "batch_size": config.get("batch-size"),
            },
            "seed_metrics": seed_metrics,
            "promotion_count": len(history_entries),
            "promotion_history": history_entries,
        }
    else:
        warnings.append("best_trial.json 不存在（空狀態）")

    # pending 項
    pending_items = []
    for item in (pending_doc or {}).get("items") or []:
        if not isinstance(item, dict):
            continue
        pending_items.append({
            "candidate_trial_id": item.get("candidate_trial_id"),
            "changed_key": item.get("changed_key"),
            "after_value": item.get("after_value"),
            "status": item.get("status"),
            "reasons": list(item.get("reasons") or []),
        })

    # top5 依 delta_primary
    deltas = []
    for row in rows:
        delta = _to_float(row.get("delta_primary"))
        if delta is None:
            continue
        deltas.append({
            "trial_id": row.get("trial_id"),
            "role": row.get("role"),
            "delta": delta,
            "primary": _to_float(row.get("primary")),
            "baseline_primary": _to_float(row.get("baseline_primary")),
            "created_at": row.get("created_at"),
        })
    deltas.sort(key=lambda item: (-item["delta"], str(item["trial_id"])))
    top5 = deltas[:5]

    # promoted 清單（帳本 decision 欄）
    promoted = [{
        "trial_id": row.get("trial_id"),
        "role": row.get("role"),
        "changed_key": row.get("changed_key") or None,
        "after_value": row.get("after_value") or None,
        "created_at": row.get("created_at"),
    } for row in rows if (row.get("decision") or "").strip() == "promoted"]

    # 成本地板：samples_per_second／optimizer_updates 中位數（優先取 completed）
    scope_rows = [row for row in rows if row.get("status") == SUCCESS_STATUS]
    scope = "completed"
    if not scope_rows:
        scope_rows = rows
        scope = "all" if rows else "none"
    sps_values = [value for value in (_to_float(row.get("samples_per_second"))
                                      for row in scope_rows) if value is not None]
    updates_values = [value for value in (_to_float(row.get("optimizer_updates"))
                                          for row in scope_rows) if value is not None]
    cost_floor = {
        "scope": scope,
        "n": len(scope_rows),
        "samples_per_second_median": statistics.median(sps_values) if sps_values else None,
        "optimizer_updates_median": statistics.median(updates_values) if updates_values else None,
    }

    # 失敗分類：results.tsv status（非 completed）＋ history reasons
    failed_ids = {row.get("trial_id") for row in rows
                  if row.get("status") and row.get("status") != SUCCESS_STATUS}
    by_status_failures: dict[str, list[str]] = {}
    for row in rows:
        status = row.get("status") or "（unknown）"
        if status != SUCCESS_STATUS:
            by_status_failures.setdefault(status, []).append(str(row.get("trial_id")))
    reasons_counter: Counter = Counter()
    for event in events:
        if event.get("trial_id") in failed_ids:
            for reason in event.get("reasons") or []:
                reasons_counter[str(reason)] += 1
    failures = {
        "total": len(failed_ids),
        "by_status": {status: sorted(ids) for status, ids in sorted(by_status_failures.items())},
        "reasons": dict(reasons_counter.most_common()),
    }

    # gate block 稽核：A 幾輪、B 確認幾輪；B 以外的確認 block 或 E 要明列警告
    block_counts = Counter((row.get("gate_block") or "").strip() for row in rows)
    gate_warnings: list[str] = []
    e_rows = [str(row.get("trial_id")) for row in rows
              if (row.get("gate_block") or "").strip() == "E"]
    if e_rows:
        gate_warnings.append(
            f"⚠️ 警告：帳本出現 gate_block=E（§4.2 禁止用於調參）：{'、'.join(e_rows)}")
    confirm_others = [f"{row.get('trial_id')}（{row.get('gate_block') or '空'}）"
                      for row in rows
                      if (row.get("role") or "").strip() == "confirmation"
                      and (row.get("gate_block") or "").strip() != CONFIRMATION_GATE_BLOCK]
    if confirm_others:
        gate_warnings.append(
            f"⚠️ 警告：確認輪出現在 {CONFIRMATION_GATE_BLOCK} 以外的 block：{'、'.join(confirm_others)}")
    empty_block = [str(row.get("trial_id")) for row in rows
                   if not (row.get("gate_block") or "").strip()]
    if empty_block:
        gate_warnings.append(f"⚠️ 警告：帳本有缺 gate_block 的列：{'、'.join(empty_block)}")
    other_invalid = sorted(block for block in block_counts
                           if block and block not in ALLOWED_GATE_BLOCKS and block != "E")
    if other_invalid:
        gate_warnings.append(
            f"⚠️ 警告：帳本出現非法 gate_block 值：{'、'.join(other_invalid)}")
    gate_audit = {
        "counts": {block or "（空）": count for block, count in sorted(block_counts.items())},
        "a_rounds": block_counts.get("A", 0),
        "b_rounds": block_counts.get(CONFIRMATION_GATE_BLOCK, 0),
        "warnings": gate_warnings,
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(root),
        "since": since,
        "window": window,
        "trials": trials,
        "baseline": baseline_data,
        "pending": pending_items,
        "top5": top5,
        "promoted": promoted,
        "cost_floor": cost_floor,
        "failures": failures,
        "gate_block_audit": gate_audit,
        "warnings": warnings,
    }


# --- 文字版日報 -----------------------------------------------------------------


def render_text(data: dict[str, Any]) -> str:
    """把結構化資料渲染成繁體中文純文字日報（條列、不用表格）。"""
    lines: list[str] = []
    lines.append("📰 NeuroRSA autoresearch 日報")
    lines.append(f"產生時間：{data['generated_at']}（UTC）")
    lines.append(f"資料根目錄：{data['root']}")
    since = data.get("since")
    lines.append(f"時間過濾（--since）：{since}" if since else "時間過濾（--since）：無")
    lines.append("")

    window = data["window"]
    lines.append("【跑動時間窗】")
    if window["events"]:
        lines.append(f"- 首筆事件：{window['first']}")
        lines.append(f"- 末筆事件：{window['last']}")
        lines.append(f"- 事件數：{window['events']}")
    else:
        lines.append("- （尚無 history 事件）")
    lines.append("")

    trials = data["trials"]
    lines.append("【Trial 統計】（role × status）")
    if trials["total"]:
        for role, counts in trials["by_role_status"].items():
            detail = "、".join(f"{status} {count}" for status, count in sorted(counts.items()))
            lines.append(f"- {role}：{detail}")
        lines.append(f"- 總計：{trials['total']} 輪")
    else:
        lines.append("- （尚無 trial）")
    lines.append("")

    lines.append("【目前 baseline】")
    baseline = data.get("baseline")
    if baseline is None:
        lines.append("- （空狀態：尚無 best_trial.json）")
    else:
        config = baseline["config"]
        lines.append(f"- baseline_id：{baseline['baseline_id']}")
        lines.append(f"- status：{baseline['status']}")
        lines.append(f"- config 重點：stages={config['stages']}、hidden={config['hidden']}、"
                     f"learning-rate={_fmt_value(config['learning_rate'])}、"
                     f"batch-size={config['batch_size']}")
        if baseline["seed_metrics"]:
            lines.append("- seed metrics：")
            for metric in baseline["seed_metrics"]:
                lines.append(f"  - seed {metric['seed']}：primary={fmt4(metric['primary'])}、"
                             f"gate={fmt4(metric['gate'])}（block {metric['gate_block'] or '—'}）")
        else:
            lines.append("- seed metrics：（尚無）")
        lines.append(f"- promotions：{baseline['promotion_count']} 次")
        if baseline["promotion_history"]:
            lines.append("- promotion_history：")
            for entry in baseline["promotion_history"]:
                before = "未記錄" if entry["before"] is None else _fmt_value(entry["before"])
                lines.append(f"  - {entry['changed_key']}：{before}→{_fmt_value(entry['after'])}"
                             f"（trial {entry['trial_id']}、{entry['timestamp'] or '時間未記錄'}）")
        else:
            lines.append("- promotion_history：（無）")
    lines.append("")

    lines.append("【Pending 項】")
    pending = data["pending"]
    if pending:
        for item in pending:
            lines.append(f"- {item['candidate_trial_id']}：changed_key={item['changed_key']}、"
                         f"after_value={_fmt_value(item['after_value'])}、status={item['status']}")
            reasons = "；".join(item["reasons"]) if item["reasons"] else "（無）"
            lines.append(f"  - reasons：{reasons}")
    else:
        lines.append("- （無）")
    lines.append("")

    lines.append("【Top 5 候選（依 delta_primary）】")
    if data["top5"]:
        for index, item in enumerate(data["top5"], start=1):
            lines.append(f"{index}. {item['trial_id']}：delta={item['delta']:+.4f}"
                         f"（primary={fmt4(item['primary'])}、"
                         f"baseline={fmt4(item['baseline_primary'])}、{item['created_at']}）")
    else:
        lines.append("- （尚無可比的 delta_primary）")
    lines.append("")

    lines.append("【Promoted 清單】")
    if data["promoted"]:
        for item in data["promoted"]:
            key = item["changed_key"] or "—"
            lines.append(f"- {item['trial_id']}：{key}={_fmt_value(item['after_value'])}"
                         f"（{item['created_at']}）")
    else:
        lines.append("- （無）")
    lines.append("")

    lines.append("【成本地板】")
    cost = data["cost_floor"]
    if cost["n"]:
        scope_label = "completed trial" if cost["scope"] == "completed" else "全部 trial"
        lines.append(f"- 統計範圍：{scope_label}（n={cost['n']}）")
        lines.append(f"- samples_per_second 中位數：{fmt4(cost['samples_per_second_median'])}")
        lines.append(f"- optimizer_updates 中位數：{fmt4(cost['optimizer_updates_median'])}")
    else:
        lines.append("- （尚無資料）")
    lines.append("")

    lines.append("【失敗分類】")
    failures = data["failures"]
    if failures["total"]:
        for status, ids in failures["by_status"].items():
            lines.append(f"- {status}：{len(ids)} 輪（{'、'.join(ids)}）")
        if failures["reasons"]:
            lines.append("- history reasons 彙總：")
            for reason, count in failures["reasons"].items():
                lines.append(f"  - {reason} ×{count}")
    else:
        lines.append("- （無失敗 trial）")
    lines.append("")

    lines.append("【Gate block 稽核】")
    audit = data["gate_block_audit"]
    counts_text = "、".join(f"{block}×{count}" for block, count in audit["counts"].items())
    lines.append(f"- 分佈：{counts_text or '（無）'}")
    lines.append(f"- A 輪：{audit['a_rounds']}、B 確認輪：{audit['b_rounds']}")
    for warning in audit["warnings"]:
        lines.append(f"- {warning}")
    if not audit["warnings"]:
        lines.append("- 稽核通過：未出現 B 以外的確認 block 或 E")
    lines.append("")

    lines.append("【資料警告】")
    if data["warnings"]:
        for warning in data["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("- （無）")
    lines.append("")
    return "\n".join(lines)


def render_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def atomic_write_text(path: Path, text: str) -> None:
    """temp＋os.replace 原子寫（UTF-8）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# --- CLI ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="autoresearch 早報：讀 runs/autoresearch 帳本產繁體中文日報，"
                    "並原子寫入 <root>/daily_report_latest.md")
    parser.add_argument("--root", default=str(DEFAULT_ROOT),
                        help=f"迴路根目錄（預設 {DEFAULT_ROOT}，相對路徑以 repo 根解析）")
    parser.add_argument("--since", default=None,
                        help="ISO 時間戳（例 2026-12-01T00:00:00Z），過濾 started_at/timestamp")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="stdout 輸出 JSON 而非文字日報")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _reconfigure_stdout()

    root = Path(args.root)
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()

    since_dt = None
    if args.since:
        since_dt = _parse_iso(args.since)
        if since_dt is None:
            print(f"錯誤：--since 無法解析為 ISO 時間戳：{args.since}", file=sys.stderr)
            return 2

    data = build_report_data(root, since=args.since, since_dt=since_dt)
    text = render_text(data)

    report_path = root / REPORT_FILENAME
    if root.is_dir():
        atomic_write_text(report_path, text)
    else:
        print(f"警告：--root 目錄不存在，跳過日報寫入：{root}", file=sys.stderr)

    print(render_json(data) if args.as_json else text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())