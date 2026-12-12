"""autoresearch 執行端：提案→固定預算→評分→留／丟→ledger 的自主研究迴路。

karpathy/autoresearch 的 NeuroRSA 對應（契約見 repo 根 program.md，人類維護）：
  prepare.py（凍結評測面） → gate_pool／encoding／training／curriculum，本工具不碰
  train.py（agent 唯一可改面） → 一份 trial config（program.md §2 的 CLI 鍵）
  program.md（人類維護）       → repo 根 program.md
  results.tsv（逐輪帳本）      → runs/autoresearch/results.tsv ＋ history.jsonl
  固定 5 分鐘                  → 固定 wall-clock（預設 600 秒），靠 course.control 停
  keep／discard                → _improvement_decision：贏上 pending（block B 確認後升
                                 baseline），輸留檔不刪

子命令：
  init      建立 runs/autoresearch/ 與 provisional best_trial.json（冪等）
  status    印出現況 JSON（baseline、pending、lock、近期 trial／history）
  propose   只產生並保存下一個提案（不訓練）
  run       跑 N 個循環：補 baseline → 確認 pending → 提案×2 seeds → 決策
  confirm   只處理 pending 的 block B 確認輪
  validate  驗證產物 JSON（trial_plan／trial_report／best_trial／pending_promotions／DONE）

退出碼：0 成功；2 參數錯；6 取不到 lock；10 schema 失敗；3 validate 語意不合格；
        4 有 trial 失敗（run 結束時回報）。

地雷與 ARCH DECISION：
- 子程式環境一律 pop PYTHONPATH：Hermes 進程的 PYTHONPATH 指向自帶 site-packages，
  會蓋掉 .venv-cuda 的 numpy/torch（實測 ImportError: numpy._core._multiarray_umath）。
- training_started_at：progress/validation/gate 紀錄沒有 timestamp欄位，計時起點取
  「runner 輪詢到第一筆 step>=1 的訓練紀錄」的牆鐘（data_cache 與 started 事件不計），
  這與 program.md §3「預算不含 import／CUDA init／cache 建立」一致。
- DONE 的 report_sha256 取 done_written=False 版本的 trial_report.json（先寫報告、
  再寫 DONE、最後把 done_written 翻 True 重寫報告）；驗證 DONE 內容時以此為準。
- 確認輪跨 block（候選在 B、baseline 記在 A）：decision 純函數要求兩側 gate_block
  一致，runner 把 baseline 側的 gate_block 正規化為確認 block（理由寫進 report.notes）。
- trial 一律走 course 路徑：七級未全過前零權重落盤；runner 事後掃
  FORBIDDEN_WEIGHT_GLOBS，發現權重檔＝規格違規，DONE 被擋、trial 標記 weights_saved。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from autoresearch_core import baseline as bl, decision as dec, json_hash as jh  # noqa: E402
from autoresearch_core import lock as lockmod, paths as p, proposal as prop, report as rep  # noqa: E402
from autoresearch_core import scoring, schema  # noqa: E402

EXIT_OK, EXIT_USAGE, EXIT_LOCK, EXIT_SCHEMA, EXIT_INVALID, EXIT_TRIAL_FAILED = 0, 2, 6, 10, 3, 4

RUN_CONTROL_NAME = "run.control"
RESULTS_TSV_NAME = "results.tsv"
LEDGER_COLUMNS = ("trial_id", "created_at", "role", "changed_key", "after_value", "seed",
                  "gate_block", "status", "primary", "baseline_primary", "delta_primary",
                  "gate_rate", "gate_delta", "samples_per_second", "optimizer_updates",
                  "memory_peak_mib", "device", "decision", "trial_dir")

DEFAULT_CONFIG = {
    "kind": "standard", "hidden": 48, "heads": 4, "blocks": 2, "loops": 1,
    "learning-rate": 0.0003, "batch-size": 64, "accumulation-steps": 1, "precision": "fp32",
    "seed": 42, "stages": ["128", "512"], "gate-every": 200, "validation-every": 200,
    "eval-relations": 8, "gpu-data-cache": False, "cache-workers": 8,
}
DEFAULT_SEEDS = [42, 43]
DATA_SEED_FROZEN = 42  # 見 course_command：所有 trial 凍結資料切分

FLOAT_KEYS = ("learning-rate",)
INT_KEYS = ("hidden", "heads", "blocks", "loops", "batch-size", "accumulation-steps",
            "seed", "gate-every", "validation-every", "eval-relations", "cache-workers")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp() -> str:
    return utc_now().strftime("%Y%m%dT%H%M%S")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else None


def rel(repo: Path, target: Path) -> str:
    try:
        return str(Path(target).resolve().relative_to(repo.resolve()))
    except ValueError:
        return str(target)


# --- 狀態與 baseline -------------------------------------------------------


def make_initial_best(args) -> dict:
    config = dict(DEFAULT_CONFIG)
    config["seed"] = DEFAULT_SEEDS[0]
    return {
        "schema_version": schema.SCHEMA_VERSION,
        "baseline_id": jh.baseline_id(config),
        "status": "provisional",
        "created_at": utc_iso(), "updated_at": utc_iso(),
        "source_trial_id": "mainline-defaults",
        "config": config,
        "changed_key": None, "before_value": None, "after_value": None,
        "seeds": list(DEFAULT_SEEDS),
        "seed_metrics": {},
        "gate_block": "A",
        "dataset_manifest": args.dataset_manifest,
        "dataset_sha256": "",
        "gate_pool": args.gate_pool,
        "device": args.device,
        "python_executable": args.python_executable,
        "budget_seconds": args.budget,
        "promotion_history": [],
        "notes": "bootstrap from mainline defaults; seed_metrics filled by baseline trials",
    }


def load_best(paths: p.AutoresearchPaths):
    best = bl.load_best_trial(paths.best_trial_path)
    if best is None:
        return None
    _raise_schema("best_trial", schema.validate_best_trial(best))
    return best


def _raise_schema(kind: str, errors: list[str]) -> None:
    if errors:
        raise schema.SchemaError(kind, errors)


def used_proposal_ids(paths: p.AutoresearchPaths) -> set[str]:
    ids: set[str] = set()
    if paths.proposals_dir.is_dir():
        for file in paths.proposals_dir.glob("prop-*.json"):
            ids.add(file.stem)
    if paths.trials_dir.is_dir():
        for plan_file in paths.trials_dir.glob(f"*/{p.PLAN_NAME}"):
            plan = load_json(plan_file)
            if isinstance(plan, dict) and plan.get("proposal_id"):
                ids.add(plan["proposal_id"])
    return ids


# --- 命令組裝 --------------------------------------------------------------


def course_command(repo: Path, plan: dict) -> list[str]:
    config = plan["config_snapshot"]
    # 配對比較的地雷：course 的 data_seed 預設跟 --seed，會連動換掉資料切分
    # → fingerprint 不同 → dataset_sha256_mismatch。全 trial 釘死 data_seed，
    # seed 只動初始化／雜訊，切分凍結。
    command = [plan["python_executable"], "-u", "-m", "neurorsa.cli", "course",
               "--output", str(plan["course_dir_abs"]),
               "--control", str(plan["control_path_abs"]),
               "--device", plan["device"],
               "--datasets", str(repo / plan["dataset_manifest"]),
               "--gate-pool", str(repo / plan["gate_pool"]),
               "--gate-block", plan["gate_block"],
               "--kind", str(config["kind"]),
               "--hidden", str(int(config["hidden"])),
               "--heads", str(int(config["heads"])),
               "--blocks", str(int(config["blocks"])),
               "--loops", str(int(config["loops"])),
               "--learning-rate", repr(float(config["learning-rate"])),
               "--batch-size", str(int(config["batch-size"])),
               "--accumulation-steps", str(int(config["accumulation-steps"])),
               "--precision", str(config["precision"]),
               "--seed", str(int(config["seed"])),
               "--data-seed", str(plan.get("data_seed", DATA_SEED_FROZEN)),
               "--stages", *[str(int(s)) for s in config["stages"]],
               "--gate-every", str(int(config["gate-every"])),
               "--validation-every", str(int(config["validation-every"])),
               "--eval-relations", str(int(config["eval-relations"])),
               "--report-every", "50"]
    if config.get("gpu-data-cache"):
        command += ["--gpu-data-cache", "--cache-workers", str(int(config.get("cache-workers", 8)))]
    return command


def sanitized_env() -> dict:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)  # 見模組 docstring：hermes site-packages 會污染 venv
    return env


# --- trial plan ------------------------------------------------------------


def make_plan(paths: p.AutoresearchPaths, repo: Path, *, best: dict, role: str, seed: int,
              seeds: list[int], changed_key, before, after, hypothesis: str,
              expected_effect: str, gate_block: str, notes: str,
              confirmation_of: str | None = None, proposal_id: str = "manual") -> dict:
    config = dict(best["config"])
    config["seed"] = seed
    if changed_key is not None and role in ("candidate", "confirmation"):
        config[changed_key] = after
    trial_id = p.make_trial_id(utc_stamp(), seed, changed_key or "_bootstrap",
                               after if changed_key is not None else seed)
    # 同 proposal 的多個 seed trial 共用秒級時間戳也不會相撞：id 內含 seed。
    trial_dir = paths.trial_dir(trial_id)
    plan = {
        "schema_version": schema.SCHEMA_VERSION,
        "trial_id": trial_id, "proposal_id": proposal_id, "baseline_id": best["baseline_id"],
        "role": role, "changed_key": changed_key, "before_value": before, "after_value": after,
        "hypothesis": hypothesis, "expected_effect": expected_effect,
        "seeds": list(seeds), "seed": seed, "gate_block": gate_block,
        "budget_seconds": int(best["budget_seconds"]),
        "setup_timeout_seconds": 900, "stop_grace_seconds": 180, "kill_grace_seconds": 30,
        "dataset_manifest": best["dataset_manifest"], "dataset_sha256": best.get("dataset_sha256", ""),
        "gate_pool": best["gate_pool"], "device": best["device"],
        "python_executable": best["python_executable"],
        "course_output": rel(repo, trial_dir / p.COURSE_DIRNAME),
        "control_path": rel(repo, trial_dir / p.COURSE_DIRNAME / p.CONTROL_NAME),
        "course_args": [], "created_at": utc_iso(),
        "parent_trial_id": best.get("source_trial_id"), "confirmation_of_trial_id": confirmation_of,
        "notes": notes,
        # runner 內部欄位（驗證後才加入，不進 plan 檔）
        "config_snapshot": config,
        "course_dir_abs": str(trial_dir / p.COURSE_DIRNAME),
        "control_path_abs": str(trial_dir / p.COURSE_DIRNAME / p.CONTROL_NAME),
    }
    plan["course_args"] = course_command(repo, plan)[4:]  # 去掉 python -u -m 之前的部分
    errors = schema.validate_trial_plan({k: v for k, v in plan.items() if k in
                                         schema._PLAN_FIELDS})
    _raise_schema("trial_plan", errors)
    (trial_dir).mkdir(parents=True, exist_ok=True)
    rep.write_json_atomic(paths.trial_plan_path(trial_id), {k: v for k, v in plan.items()
                                                             if k in schema._PLAN_FIELDS})
    return plan


# --- 執行一個 trial --------------------------------------------------------


def _progress_has_training(course_dir: Path) -> bool:
    records = scoring.parse_jsonl(course_dir / "progress.jsonl")
    for record in records:
        if record.get("event") in ("data_cache", "started"):
            continue
        step = record.get("step")
        if isinstance(step, int) and step >= 1 and ("numeric_loss" in record
                                                    or record.get("event") == "promoted"):
            return True
    return False


def run_trial(paths: p.AutoresearchPaths, repo: Path, plan: dict, *,
              poll_interval: float = 0.5) -> dict:
    course_dir = Path(plan["course_dir_abs"])
    course_dir.mkdir(parents=True, exist_ok=True)
    control = Path(plan["control_path_abs"])
    command = course_command(repo, plan)
    started_at = utc_iso()
    t0 = time.monotonic()
    training_started_at: str | None = None
    t_training: float | None = None
    stopped_at: str | None = None
    control_written = False
    termination = "normal"
    failure_code: str | None = None
    failure_reason = ""

    process = subprocess.Popen(command, cwd=str(repo), env=sanitized_env(),
                               stdout=(paths.stdout_log_path(plan["trial_id"])).open("ab"),
                               stderr=(paths.stderr_log_path(plan["trial_id"])).open("ab"))
    stop_deadline: float | None = None
    phase = "setup"
    try:
        while process.poll() is None:
            elapsed = time.monotonic() - t0
            if training_started_at is None:
                if _progress_has_training(course_dir):
                    training_started_at, t_training = utc_iso(), time.monotonic()
                    phase = "train"
                elif elapsed > plan["setup_timeout_seconds"]:
                    termination, failure_code = "timeout", "setup_timeout"
                    failure_reason = f"no training record within {plan['setup_timeout_seconds']}s"
                    process.terminate()
                    stop_deadline = time.monotonic() + plan["kill_grace_seconds"]
            elif not control_written and time.monotonic() - t_training >= plan["budget_seconds"]:
                control.parent.mkdir(parents=True, exist_ok=True)
                control.write_text("stop\n", encoding="utf-8")
                control_written, stopped_at = True, utc_iso()
                stop_deadline = time.monotonic() + plan["stop_grace_seconds"]
            time.sleep(poll_interval)
            if stop_deadline is not None and time.monotonic() > stop_deadline:
                if process.poll() is None:
                    process.kill()
                    termination = "kill"
                    while process.poll() is None:
                        time.sleep(poll_interval)
                break
    finally:
        for log in (paths.stdout_log_path(plan["trial_id"]), paths.stderr_log_path(plan["trial_id"])):
            pass  # 檔案句柄由 Popen 持有，进程結束即由 OS 回收（append 模式，重試可續寫）
    exit_code = process.returncode if process.returncode is not None else -1
    if termination == "kill":
        termination = "killed"
    elif exit_code != 0 and termination == "normal":
        termination = "crash"
        failure_code, failure_reason = "exit_nonzero", f"course exited with code {exit_code}"
    ended_at, wall = utc_iso(), time.monotonic() - t0
    setup_seconds = (t_training - t0) if t_training is not None else wall

    forbidden = sorted(str(f.name) for f in course_dir.rglob("*")
                       if f.is_file() and any(f.match(glob) for glob in p.FORBIDDEN_WEIGHT_GLOBS))
    weights_saved = bool(forbidden)
    stderr_tail = ""
    stderr_path = paths.stderr_log_path(plan["trial_id"])
    if stderr_path.is_file():
        stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    return {"started_at": started_at, "training_started_at": training_started_at,
            "stopped_at": stopped_at, "ended_at": ended_at,
            "wall_clock_seconds": round(wall, 3), "setup_seconds": round(setup_seconds, 3),
            "exit_code": int(exit_code), "termination": termination,
            "control_written": control_written, "forbidden_files": forbidden,
            "weights_saved": weights_saved, "failure_code": failure_code,
            "failure_reason": failure_reason, "stderr_tail": stderr_tail}


def summarize_summaries(score: "scoring.TrialScore") -> dict:
    def dump(obj):
        return asdict(obj) if obj is not None else None
    validation = dump(score.validation_summary)
    gate = dump(score.gate_summary)
    progress = dump(score.progress_summary)
    course_report = dump(score.course_report_summary)
    validation = validation or {"records": 0, "exact_match_rate": 0.0,
                                "verified_candidate_rate": 0.0, "last_step": 0,
                                "last_timestamp": "", "numeric_loss": 0.0,
                                "classification_loss": 0.0}
    gate = gate or {"block": "A", "records": 0, "correct": 0, "total": 0, "correct_rate": 0.0}
    progress = progress or {"final_step": 0, "samples_per_second": 0.0, "memory_peak_mib": 0.0,
                            "optimizer_updates": 0, "device": "unknown"}
    course_report = course_report or {"final_step": 0, "dataset_sha256": "",
                                      "gate_correct_rate": 0.0, "weights_saved": False}
    return {"validation_summary": validation, "gate_summary": gate,
            "progress_summary": progress, "course_report_summary": course_report}


def baseline_metrics_for(paths: p.AutoresearchPaths, best: dict, seed: int, gate_block: str,
                         budget: int):
    metric = bl.get_seed_metric(best, seed)
    if metric is None:
        return None
    source = load_json(paths.trial_dir(metric.get("source_trial_id", "")) / p.REPORT_NAME)
    validation = (source or {}).get("validation_summary") or {}
    progress = (source or {}).get("progress_summary") or {}
    return dec.TrialMetrics(
        seed=seed, gate_block=gate_block, dataset_sha256=str(metric.get("dataset_sha256", "")),
        budget_seconds=budget, primary_score=float(metric.get("primary_score", 0.0)),
        gate_correct_rate=float(metric.get("gate_correct_rate", 0.0)),
        samples_per_second=float(progress.get("samples_per_second", 0.0)),
        optimizer_updates=int(progress.get("optimizer_updates", 0)),
        memory_peak_mib=float(progress.get("memory_peak_mib", 0.0)),
        numeric_loss=float(validation.get("numeric_loss", 0.0)),
        classification_loss=float(validation.get("classification_loss", 0.0)),
    )


def candidate_metrics_for(plan: dict, trial: dict, score: "scoring.TrialScore") -> dec.TrialMetrics:
    validation = score.validation_summary
    progress = score.progress_summary
    return dec.TrialMetrics(
        seed=plan["seed"], gate_block=plan["gate_block"],
        dataset_sha256=str(score.dataset_sha256 or plan["dataset_sha256"]),
        budget_seconds=int(plan["budget_seconds"]),
        primary_score=float(score.primary_score or 0.0),
        gate_correct_rate=float(score.gate_correct_rate or 0.0),
        samples_per_second=float(progress.samples_per_second if progress else 0.0),
        optimizer_updates=int(progress.optimizer_updates if progress else 0),
        memory_peak_mib=float(progress.memory_peak_mib if progress else 0.0),
        numeric_loss=float(validation.numeric_loss if validation else 0.0),
        classification_loss=float(validation.classification_loss if validation else 0.0),
    )


def write_trial_artifacts(paths: p.AutoresearchPaths, repo: Path, plan: dict, trial: dict,
                          score: "scoring.TrialScore", *, baseline_seed_metric: dict | None,
                          decision_obj: dec.Decision | None, promoted: bool,
                          pending_confirmation: bool, extra_notes: str = "") -> dict:
    trial_dir = paths.trial_dir(plan["trial_id"])
    artifacts = {key: (Path(plan["course_dir_abs"]) / name).is_file()
                 for key, name in p.ARTIFACT_NAMES.items()}
    summaries = summarize_summaries(score)
    base_primary = float(baseline_seed_metric["primary_score"]) if baseline_seed_metric else None
    base_gate = float(baseline_seed_metric["gate_correct_rate"]) if baseline_seed_metric else None
    status = "completed"
    if trial["termination"] == "timeout":
        status = "timeout"
    elif trial["termination"] == "killed":
        status = "killed"
    elif trial["exit_code"] != 0:
        status = "crashed"
    elif not score.valid:
        status = "invalid"
    valid = status == "completed" and score.valid
    code = trial["failure_code"] or (score.reasons[0] if score.reasons else None)
    failure = None if valid else {
        "code": code or "invalid_trial", "reason": trial["failure_reason"] or "scoring invalid",
        "message": trial["failure_reason"] or "; ".join(score.reasons),
        "stderr_tail": trial["stderr_tail"],
    }
    decision_dict = {
        "improved": bool(decision_obj.improved) if decision_obj else False,
        "promoted": bool(promoted), "pending_confirmation": bool(pending_confirmation),
        "reasons": list(decision_obj.reasons) if decision_obj else [],
        "paired_deltas": {str(s): d for s, d in (decision_obj.paired_deltas.items()
                                                 if decision_obj else {})},
        "gate_delta": decision_obj.gate_delta if decision_obj else None,
        "tie_break": decision_obj.tie_break if decision_obj else None,
    }
    notes = plan["notes"] + (f"; {extra_notes}" if extra_notes else "")
    if trial["forbidden_files"]:
        notes += f"; forbidden_weight_files={','.join(trial['forbidden_files'])}"
    report = {
        "schema_version": schema.SCHEMA_VERSION,
        "trial_id": plan["trial_id"], "role": plan["role"], "status": status, "valid": valid,
        "done_written": False,
        "plan_path": rel(repo, paths.trial_plan_path(plan["trial_id"])),
        "course_dir": rel(repo, Path(plan["course_dir_abs"])),
        "control_path": rel(repo, Path(plan["control_path_abs"])),
        "started_at": trial["started_at"], "training_started_at": trial["training_started_at"],
        "stopped_at": trial["stopped_at"], "ended_at": trial["ended_at"],
        "wall_clock_seconds": trial["wall_clock_seconds"], "setup_seconds": trial["setup_seconds"],
        "exit_code": trial["exit_code"], "termination": trial["termination"],
        "control_written": trial["control_written"], "artifacts": artifacts,
        "dataset_sha256": score.dataset_sha256, "baseline_dataset_sha256": plan["dataset_sha256"] or None,
        "primary_score": score.primary_score, "baseline_primary_score": base_primary,
        "delta_primary": (score.primary_score - base_primary
                          if score.primary_score is not None and base_primary is not None else None),
        "gate_correct_rate": score.gate_correct_rate, "baseline_gate_correct_rate": base_gate,
        "gate_delta": (score.gate_correct_rate - base_gate
                       if score.gate_correct_rate is not None and base_gate is not None else None),
        "gate_block": plan["gate_block"],
        **summaries,
        "metrics": score.metrics or {"optimizer_updates": 0, "samples_per_second": 0.0,
                                     "memory_peak_mib": 0.0, "device": "unknown"},
        "decision": decision_dict, "failure": failure, "notes": notes,
    }
    rep.write_trial_report(trial_dir, report)  # 驗證通过才落盤
    done_reasons = rep.evaluate_done_conditions(
        report, artifacts=artifacts, control_written_ok=trial["control_written"],
        baseline_dataset_sha256=plan["dataset_sha256"] or None,
        weights_saved=trial["weights_saved"], forbidden_files=tuple(trial["forbidden_files"]))
    if valid and not done_reasons:
        rep.write_done(trial_dir, trial_id=plan["trial_id"],
                       plan_path=paths.trial_plan_path(plan["trial_id"]),
                       report_path=trial_dir / p.REPORT_NAME,
                       course_dir=Path(plan["course_dir_abs"]),
                       dataset_sha256=str(score.dataset_sha256 or ""))
        report["done_written"] = True
        rep.write_trial_report(trial_dir, report)
    append_ledger(paths, report, plan)
    return report


def append_ledger(paths: p.AutoresearchPaths, report: dict, plan: dict) -> None:
    file = paths.root / RESULTS_TSV_NAME
    header_needed = not file.is_file()
    row = [str(report["trial_id"]), str(report["started_at"]), str(report["role"]),
           str(plan["changed_key"]), str(plan["after_value"]), str(report["gate_block"])]
    row = [row[0], row[1], row[2], row[3], row[4], str(plan["seed"]), row[5]]
    metrics = report["metrics"]
    row += [report["status"],
            _fmt(report["primary_score"]), _fmt(report["baseline_primary_score"]),
            _fmt(report["delta_primary"]), _fmt(report["gate_correct_rate"]),
            _fmt(report["gate_delta"]),
            _fmt(metrics.get("samples_per_second")), str(metrics.get("optimizer_updates")),
            _fmt(metrics.get("memory_peak_mib")), str(metrics.get("device")),
            "baseline" if report["role"] == "baseline" else
            ("promoted" if report["decision"]["promoted"] else
             ("pending_B" if report["decision"]["pending_confirmation"] else
              ("improved" if report["decision"]["improved"] else "rejected"))),
            report["course_dir"]]
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf-8") as handle:
        if header_needed:
            handle.write("\t".join(LEDGER_COLUMNS) + "\n")
        handle.write("\t".join(row) + "\n")


def _fmt(value) -> str:
    return f"{value:.6f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else ""


def history_event(paths: p.AutoresearchPaths, event: str, report: dict | None = None, *,
                  trial_id: str = "", role: str = "", status: str = "", valid: bool = False,
                  decision: str | None = None, reasons: list[str] | None = None) -> None:
    if report is not None:
        trial_id, role, status, valid = (report["trial_id"], report["role"],
                                         report["status"], report["valid"])
        decision = ("promoted" if report["decision"]["promoted"] else
                    ("pending_B" if report["decision"]["pending_confirmation"] else
                     ("improved" if report["decision"]["improved"] else "rejected")))
        reasons = report["decision"]["reasons"]
        payload = (report["primary_score"], report["baseline_primary_score"],
                   report["delta_primary"], report["gate_correct_rate"], report["gate_delta"])
    else:
        payload = (None, None, None, None, None)
    rep.append_history(paths.history_path, rep.make_history_event(
        event, trial_id, role, status, valid, decision,
        payload[0], payload[1], payload[2], payload[3], payload[4], list(reasons or [])))


# --- 循環 -------------------------------------------------------------------


def run_one_trial(paths: p.AutoresearchPaths, repo: Path, plan: dict, best: dict,
                  *, poll_interval: float) -> dict:
    trial = run_trial(paths, repo, plan, poll_interval=poll_interval)
    baseline_sha = plan["dataset_sha256"] or None
    score = scoring.score_trial(
        Path(plan["course_dir_abs"]),
        training_started_at=trial["training_started_at"] or trial["started_at"],
        budget_seconds=int(plan["budget_seconds"]),
        baseline_dataset_sha256=baseline_sha if best.get("dataset_sha256") else None,
        gate_block=plan["gate_block"])
    return {"trial": trial, "score": score}


def cycle_baseline(paths: p.AutoresearchPaths, repo: Path, args, best: dict,
                   *, poll_interval: float) -> tuple[dict, bool]:
    seeds = [s for s in best["seeds"] if bl.get_seed_metric(best, s) is None]
    seed = seeds[0]
    plan = make_plan(paths, repo, best=best, role="baseline", seed=seed, seeds=[seed],
                     changed_key=None, before=None, after=None,
                     hypothesis=f"bootstrap baseline metric for seed {seed} on block A",
                     expected_effect="fills best_trial.seed_metrics entry",
                     gate_block="A", notes=f"baseline bootstrap seed {seed}", proposal_id="baseline")
    result = run_one_trial(paths, repo, plan, best, poll_interval=poll_interval)
    report = write_trial_artifacts(paths, repo, plan, result["trial"], result["score"],
                                   baseline_seed_metric=None, decision_obj=None,
                                   promoted=False, pending_confirmation=False)
    if report["valid"] and result["score"].primary_score is not None:
        bl.set_seed_metric(best, seed, bl.make_seed_metric(
            primary_score=float(result["score"].primary_score),
            gate_correct_rate=float(result["score"].gate_correct_rate or 0.0),
            gate_block="A", dataset_sha256=str(result["score"].dataset_sha256 or ""),
            source_trial_id=plan["trial_id"]))
        best["updated_at"] = utc_iso()
        if not best.get("dataset_sha256"):
            best["dataset_sha256"] = str(result["score"].dataset_sha256 or "")
        bl.save_best_trial(paths.best_trial_path, best)
        history_event(paths, "baseline_recorded", report, reasons=report["decision"]["reasons"])
        return report, True
    history_event(paths, "baseline_failed", report)
    return report, False


def _usage_error(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(EXIT_USAGE)


def proposer_mode(args) -> str:
    """§5.1 優先序：CLI --proposer > env NEURORSA_PROPOSER > 程式預設 grid。"""
    mode = getattr(args, "proposer", None)
    if mode is None:
        mode = os.environ.get("NEURORSA_PROPOSER", "grid")
    if mode not in ("grid", "llm", "hybrid"):
        _usage_error(f"--proposer must be grid|llm|hybrid (got {mode!r})")
    return str(mode)


# §5.1：env 變數名與程式預設值表（CLI 值已由 argparse 型別化；env 值字串需 cast）。
_PROPOSER_ENV_DEFAULTS: dict[str, tuple[str, object]] = {
    "llm_base_url": ("NEURORSA_LLM_BASE_URL", "http://127.0.0.1:8081/v1"),
    "llm_model": ("NEURORSA_LLM_MODEL", "Qwen4-35B-A3B"),
    "llm_timeout": ("NEURORSA_LLM_TIMEOUT", 60.0),
    "llm_temperature": ("NEURORSA_LLM_TEMPERATURE", 0.2),
    "llm_max_tokens": ("NEURORSA_LLM_MAX_TOKENS", 256),
    "ledger_tail_n": ("NEURORSA_LEDGER_TAIL_N", 40),
    "history_tail_m": ("NEURORSA_HISTORY_TAIL_M", 20),
    "null_policy": ("NEURORSA_NULL_POLICY", "fallback"),
}


def proposer_settings(args) -> dict:
    """§5.1：解析並驗證 --llm-*/--*-tail-*/--null-policy/--allow-key（CLI > env > 預設）。

    僅在 --proposer 為 llm/hybrid 時呼叫；grid 模式這些旗標被解析但忽略（§5.3④），
    不做任何驗證。驗證失敗 -> SystemExit(2)，訊息含旗標名。
    """
    def resolved(name: str, cast):
        env_name, default = _PROPOSER_ENV_DEFAULTS[name]
        value = getattr(args, name, None)
        if value is None:
            raw = os.environ.get(env_name)
            if raw is None:
                value = default
            else:
                try:
                    value = cast(raw)
                except (TypeError, ValueError):
                    _usage_error(f"env {env_name} invalid value: {raw!r}")
        return value

    base_url = str(resolved("llm_base_url", str))
    model_id = str(resolved("llm_model", str))
    timeout_s = float(resolved("llm_timeout", float))
    temperature = float(resolved("llm_temperature", float))
    max_tokens = int(resolved("llm_max_tokens", int))
    ledger_tail_n = int(resolved("ledger_tail_n", int))
    history_tail_m = int(resolved("history_tail_m", int))
    null_policy = str(resolved("null_policy", str))
    allow_keys = tuple(getattr(args, "allow_key", None) or ())
    if not base_url.startswith(("http://", "https://")):
        _usage_error("--llm-base-url must start with http:// or https://")
    if timeout_s <= 0:
        _usage_error("--llm-timeout must be > 0")
    if not 0.0 <= temperature <= 2.0:
        _usage_error("--llm-temperature must be within 0.0-2.0")
    if max_tokens < 64:
        _usage_error("--llm-max-tokens must be >= 64")
    if ledger_tail_n < 0:
        _usage_error("--ledger-tail-n must be >= 0")
    if history_tail_m < 0:
        _usage_error("--history-tail-m must be >= 0")
    if null_policy not in ("fallback", "skip"):
        _usage_error("--null-policy must be fallback or skip")
    for key in allow_keys:
        if key != "stages":
            _usage_error(f"--allow-key only supports stages (got {key!r})")
    return {
        "base_url": base_url,
        "model_id": model_id,
        "timeout_s": timeout_s,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "ledger_tail_n": ledger_tail_n,
        "history_tail_m": history_tail_m,
        "null_policy": null_policy,
        "allow_keys": allow_keys,
        "prompt_trace": bool(getattr(args, "prompt_trace", False)),
    }


def next_proposal(paths: p.AutoresearchPaths, best: dict, args) -> tuple[prop.Proposal | None, dict | None]:
    """回傳 (proposal, source_meta)。grid 路徑 source_meta 恒為 None（§5.3 零副作用）。

    §1.3/§5.2：proposer 組裝走 prop.build_proposer（延遲 import）；grid 分支绝不
    import llm 模組。llm/hybrid 傳 dict ctx（§1.4 LLMProposer.propose(ctx) 簽名）。
    """
    ctx = prop.ProposalContext(
        baseline_id=best["baseline_id"], baseline_config=best["config"],
        baseline_seeds=list(best["seeds"]), proposal_seed=args.proposal_seed,
        gate_block="A", budget_seconds=int(best["budget_seconds"]),
        dataset_sha256=str(best.get("dataset_sha256", "")), gate_pool=best["gate_pool"],
        device=best["device"], python_executable=best["python_executable"],
        used_proposal_ids=used_proposal_ids(paths))
    mode = proposer_mode(args)
    if mode == "grid":
        return prop.GridProposer().propose(ctx), None
    settings = proposer_settings(args)
    proposer = prop.build_proposer(mode, proposals_dir=str(paths.proposals_dir), **settings)
    llm_ctx = {
        "proposal_ctx": ctx,
        "best_config": best["config"],
        "baseline_id": best["baseline_id"],
        "ledger_path": paths.root / RESULTS_TSV_NAME,
        "history_path": paths.history_path,
        "proposals_dir": paths.proposals_dir,
        "prompts_dir": paths.root / "prompts",
    }
    proposal = proposer.propose(llm_ctx)
    return proposal, getattr(proposer, "last_source_meta", None)


def cycle_candidate(paths: p.AutoresearchPaths, repo: Path, args, best: dict,
                    *, poll_interval: float) -> tuple[list[dict], bool]:
    proposal, source_meta = next_proposal(paths, best, args)
    if proposal is None:
        reason = "grid exhausted"
        if source_meta and source_meta.get("reason"):
            reason = f"llm {source_meta['reason']} (null_policy=skip)"
        history_event(paths, "no_legal_proposal", reasons=[reason])
        return [], False
    paths.proposals_dir.mkdir(parents=True, exist_ok=True)
    prop.write_proposal(paths, proposal, baseline_id=best["baseline_id"],
                        created_at=utc_iso(), source_meta=source_meta)
    results = []
    for seed in best["seeds"]:
        plan = make_plan(paths, repo, best=best, role="candidate", seed=seed,
                         seeds=list(best["seeds"]), changed_key=proposal.changed_key,
                         before=proposal.before_value, after=proposal.after_value,
                         hypothesis=proposal.hypothesis, expected_effect=proposal.expected_effect,
                         gate_block="A", notes=proposal.proposal_source,
                         proposal_id=proposal.proposal_id)
        results.append((plan, run_one_trial(paths, repo, plan, best, poll_interval=poll_interval)))
    metrics, base_metrics = [], []
    all_valid = True
    for plan, result in results:
        score = result["score"]
        base = baseline_metrics_for(paths, best, plan["seed"], plan["gate_block"],
                                    int(plan["budget_seconds"]))
        if not score.valid or base is None:
            all_valid = False
            continue
        metrics.append(candidate_metrics_for(plan, result["trial"], score))
        base_metrics.append(base)
    decision_obj = None
    pending = False
    if all_valid and len(metrics) >= 2:
        decision_obj = dec._improvement_decision(
            metrics, {m.seed: b for m, b in zip(metrics, base_metrics)},
            epsilon_primary=args.epsilon_primary, epsilon_gate=args.epsilon_gate,
            role="candidate")
        pending = bool(decision_obj.improved)
    reports = []
    for plan, result in results:
        report = write_trial_artifacts(paths, repo, plan, result["trial"], result["score"],
                                       baseline_seed_metric=bl.get_seed_metric(best, plan["seed"]),
                                       decision_obj=decision_obj, promoted=False,
                                       pending_confirmation=pending)
        reports.append(report)
    representative = reports[0]
    if pending and all_valid:
        item = bl.make_pending_item(representative["trial_id"], proposal.proposal_id,
                                    proposal.changed_key, proposal.after_value,
                                    list(best["seeds"]), dev_gate_block="A",
                                    required_confirmation_blocks=("B",),
                                    reasons=list(decision_obj.reasons))
        pending_state = bl.load_pending(paths.pending_path)
        bl.upsert_pending_item(pending_state, item)
        bl.save_pending(paths.pending_path, pending_state)
        history_event(paths, "promotion_pending", representative)
    elif all_valid:
        history_event(paths, "rejected", representative)
    else:
        history_event(paths, "invalid_trial", representative,
                      reasons=["one_or_more_seed_trials_invalid"])
    return reports, all_valid


def cycle_confirmation(paths: p.AutoresearchPaths, repo: Path, args, best: dict, item: dict,
                       *, poll_interval: float) -> tuple[list[dict], bool]:
    config_before = dict(best["config"])
    results = []
    for seed in item["seeds"]:
        plan = make_plan(paths, repo, best=best, role="confirmation", seed=seed,
                         seeds=[seed], changed_key=item["changed_key"],
                         before=config_before.get(item["changed_key"]),
                         after=item["after_value"],
                         hypothesis=f"block B confirmation for {item['changed_key']}={item['after_value']}",
                         expected_effect="paired delta >= 0 and gate no regression on block B",
                         gate_block="B", notes=f"confirmation_of {item['candidate_trial_id']}",
                         confirmation_of=item["candidate_trial_id"],
                         proposal_id=item["proposal_id"])
        results.append((plan, run_one_trial(paths, repo, plan, best, poll_interval=poll_interval)))
    metrics, base_metrics, all_valid = [], [], True
    for plan, result in results:
        score = result["score"]
        base = baseline_metrics_for(paths, best, plan["seed"], gate_block="B",
                                    budget=int(plan["budget_seconds"]))
        if not score.valid or base is None:
            all_valid = False
            continue
        metrics.append(candidate_metrics_for(plan, result["trial"], score))
        base_metrics.append(base)
    decision_obj = None
    if all_valid and metrics:
        decision_obj = dec._improvement_decision(
            metrics, {m.seed: b for m, b in zip(metrics, base_metrics)},
            epsilon_primary=args.epsilon_primary, epsilon_gate=args.epsilon_gate,
            role="confirmation")
    promoted = bool(decision_obj and decision_obj.improved and all_valid)
    reports = []
    for plan, result in results:
        report = write_trial_artifacts(paths, repo, plan, result["trial"], result["score"],
                                       baseline_seed_metric=bl.get_seed_metric(best, plan["seed"]),
                                       decision_obj=decision_obj, promoted=promoted,
                                       pending_confirmation=False,
                                       extra_notes="baseline gate_block normalized A->B for "
                                                   "cross-block confirmation decision")
        reports.append(report)
    pending_state = bl.load_pending(paths.pending_path)
    representative = reports[0]["trial_id"] if reports else ""
    item = bl.find_pending_item(pending_state, item["candidate_trial_id"])
    if item is None:
        return reports, all_valid
    item["confirmation_trials"] = {str(r["gate_block"]): r["trial_id"] for r in reports}
    if not all_valid:
        bl.update_pending_status(pending_state, item["candidate_trial_id"],
                                 "confirmation_failed", ["confirmation_trial_invalid"])
        history_event(paths, "confirmation_invalid", reports[0] if reports else None,
                      trial_id=representative, reasons=["confirmation_trial_invalid"])
    elif promoted:
        new_config = dict(best["config"])
        new_config[item["changed_key"]] = item["after_value"]
        old_baseline_id = best["baseline_id"]
        best.update({
            "baseline_id": jh.baseline_id(new_config), "status": "confirmed",
            "updated_at": utc_iso(), "source_trial_id": representative,
            "config": new_config, "changed_key": item["changed_key"],
            "before_value": config_before.get(item["changed_key"]),
            "after_value": item["after_value"],
            "notes": f"promoted via block B confirmation of {item['candidate_trial_id']}",
        })
        best["promotion_history"].append(bl.make_promotion_history_entry(
            representative, item["changed_key"], item["after_value"],
            old_baseline_id, best["baseline_id"], list(decision_obj.reasons)))
        bl.save_best_trial(paths.best_trial_path, best)
        bl.update_pending_status(pending_state, item["candidate_trial_id"],
                                 "confirmation_passed", list(decision_obj.reasons))
        history_event(paths, "promoted", reports[0] if reports else None,
                      trial_id=representative, reasons=list(decision_obj.reasons))
    else:
        bl.update_pending_status(pending_state, item["candidate_trial_id"],
                                 "confirmation_failed",
                                 list(decision_obj.reasons) if decision_obj else ["no_valid_run"])
        history_event(paths, "confirmation_failed", reports[0] if reports else None,
                      trial_id=representative,
                      reasons=list(decision_obj.reasons) if decision_obj else [])
    bl.save_pending(paths.pending_path, pending_state)
    return reports, promoted


# --- 子命令 ------------------------------------------------------------------


def add_proposer_flags(sp: argparse.ArgumentParser) -> None:
    """§5.1 LLM 提案器旗標（propose/run/status 共用）。

    default=None＝「未指定」→ proposer_settings/proposer_mode 走 env > 程式預設；
    grid 模式下這些旗標被解析但忽略、不驗證（§5.3④）。
    """
    sp.add_argument("--proposer", choices=["grid", "llm", "hybrid"], default=None,
                    help="提案來源（預設 grid；env NEURORSA_PROPOSER）")
    sp.add_argument("--llm-base-url", default=None, help="env NEURORSA_LLM_BASE_URL")
    sp.add_argument("--llm-model", default=None, help="env NEURORSA_LLM_MODEL")
    sp.add_argument("--llm-timeout", type=float, default=None,
                    help="秒，>0（預設 60；env NEURORSA_LLM_TIMEOUT）")
    sp.add_argument("--llm-temperature", type=float, default=None,
                    help="0.0-2.0（預設 0.2；env NEURORSA_LLM_TEMPERATURE）")
    sp.add_argument("--llm-max-tokens", type=int, default=None,
                    help=">=64（預設 256；env NEURORSA_LLM_MAX_TOKENS）")
    sp.add_argument("--ledger-tail-n", type=int, default=None,
                    help=">=0（預設 40；env NEURORSA_LEDGER_TAIL_N）")
    sp.add_argument("--history-tail-m", type=int, default=None,
                    help=">=0（預設 20；env NEURORSA_HISTORY_TAIL_M）")
    sp.add_argument("--null-policy", choices=["fallback", "skip"], default=None,
                    help="LLM 棄權時政策（預設 fallback；env NEURORSA_NULL_POLICY）")
    sp.add_argument("--prompt-trace", action="store_true", default=None,
                    help="落盤 prompts/cycle_<i>.txt 與 gate_detail")
    sp.add_argument("--allow-key", action="append", default=None,
                    help="黑名單解禁（僅 stages；可重複）")


def build_parser() -> argparse.ArgumentParser:
    # 全域選項走 parents：讓 `autoresearch --budget 600 run` 與 `autoresearch run --budget 600` 都合法。
    # 地雷：subparser 自帶 defaults 會蓋掉主層已解析值 → 子層一律 default=SUPPRESS。
    def add_common(sp: argparse.ArgumentParser, *, suppress: bool) -> None:
        def default(value):
            return argparse.SUPPRESS if suppress else value

        sp.add_argument("--repo-root", type=Path, default=default(Path.cwd()))
        sp.add_argument("--root", type=str, default=default(str(p.DEFAULT_ROOT)))
        sp.add_argument("--budget", type=int, default=default(600), help="每輪 wall-clock 秒數")
        sp.add_argument("--device", default=default("cuda:1"))
        sp.add_argument("--python-executable", default=default(str(
            Path("F:/Documents/GitHub/NeuroRSA/.venv-cuda/Scripts/python.exe"))))
        sp.add_argument("--dataset-manifest", default=default("dataset/dataset_v3/manifest.json"))
        sp.add_argument("--gate-pool", default=default("evaluation/gate_pool_v1"))
        sp.add_argument("--proposal-seed", type=int, default=default(17))
        sp.add_argument("--epsilon-primary", type=float, default=default(0.01))
        sp.add_argument("--epsilon-gate", type=float, default=default(0.0))
        sp.add_argument("--poll-interval", type=float, default=default(0.5))

    parser = argparse.ArgumentParser(prog="autoresearch", description=__doc__.splitlines()[0])
    add_common(parser, suppress=False)
    sub = parser.add_subparsers(dest="command", required=True)

    def subparser(name: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name)
        add_common(sp, suppress=True)
        return sp

    subparser("init")
    add_proposer_flags(subparser("status"))
    add_proposer_flags(subparser("propose"))
    runp = subparser("run")
    runp.add_argument("--cycles", type=int, default=1)
    runp.add_argument("--max-minutes", type=int, default=0, help="0＝不限")
    add_proposer_flags(runp)
    subparser("confirm")
    vp = subparser("validate")
    vp.add_argument("path", type=Path)
    vp.add_argument("--kind", choices=sorted(schema._VALIDATORS))
    return parser


def resolve_paths(args) -> tuple[Path, p.AutoresearchPaths]:
    repo = p.repo_root(args.repo_root)
    return repo, p.AutoresearchPaths(root=p.resolve_root(repo, args.root))


def infer_kind(path: Path) -> str:
    name = Path(path).name
    if name == p.PLAN_NAME:
        return "trial_plan"
    if name == p.REPORT_NAME:
        return "trial_report"
    if name == p.BEST_TRIAL_NAME:
        return "best_trial"
    if name == p.PENDING_NAME:
        return "pending_promotions"
    if name == p.DONE_NAME:
        return "done"
    raise SystemExit(EXIT_USAGE)


def proposer_summary(args, paths: p.AutoresearchPaths) -> dict:
    """§1.3：status 增印 proposer 模式／最近一次 fallback／LLM 端點可達性（唯讀探測）。

    grid 模式不 import llm 模組、不探測端點（§5.3①）→ llm_endpoint 為 None。
    """
    mode = proposer_mode(args)
    info: dict = {"mode": mode, "last_fallback": None, "llm_endpoint": None}
    if paths.history_path.is_file():
        for event in reversed(scoring.parse_jsonl(paths.history_path)):
            if isinstance(event, dict) and event.get("event") == "proposer_fallback":
                info["last_fallback"] = {
                    "reason_code": event.get("reason_code"),
                    "source_attempt": event.get("source_attempt"),
                    "executed_source": event.get("executed_source"),
                    "duration_ms": event.get("duration_ms"),
                    "ts": event.get("ts"),
                }
                break
    if mode in ("llm", "hybrid"):
        # 延遲 import（§5.3①）：grid 路徑绝不觸及 llm 模組與網路。
        from autoresearch_core import llm_client

        base_url = (getattr(args, "llm_base_url", None)
                    or os.environ.get("NEURORSA_LLM_BASE_URL")
                    or "http://127.0.0.1:8081/v1")
        info["llm_endpoint"] = llm_client.probe_endpoint(str(base_url))
    return info


def cmd_status(repo: Path, paths: p.AutoresearchPaths, args=None) -> int:
    best = load_json(paths.best_trial_path)
    pending = load_json(paths.pending_path)
    lock = lockmod.FileLock(paths.lock_path)
    trials = []
    if paths.trials_dir.is_dir():
        for report_file in sorted(paths.trials_dir.glob(f"*/{p.REPORT_NAME}")):
            report = load_json(report_file)
            if isinstance(report, dict):
                trials.append({
                    "trial_id": report["trial_id"], "role": report["role"],
                    "status": report["status"], "valid": report["valid"],
                    "done_written": report["done_written"],
                    "primary": report["primary_score"], "delta": report["delta_primary"],
                    "decision": report["decision"]["improved"],
                })
    events = []
    if paths.history_path.is_file():
        events = scoring.parse_jsonl(paths.history_path)[-10:]
    summary = {
        "root": str(paths.root), "lock_held": lock.held,
        "baseline": None if best is None else {
            "baseline_id": best["baseline_id"], "status": best["status"],
            "config": best["config"], "seeds": best["seeds"],
            "seed_metrics": best["seed_metrics"], "promotions": len(best["promotion_history"]),
        },
        "pending": (pending or {}).get("items", []),
        "trials": {"total": len(trials), "recent": trials[-8:]},
        "recent_events": [{"event": e.get("event"), "trial_id": e.get("trial_id"),
                           "decision": e.get("decision"), "reasons": e.get("reasons")}
                          for e in events],
    }
    summary["proposer"] = proposer_summary(args, paths)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return EXIT_OK


def cmd_propose(repo: Path, paths: p.AutoresearchPaths, args) -> int:
    best = load_best(paths)
    if best is None:
        best = make_initial_best(args)
        bl.save_best_trial(paths.best_trial_path, best)
    proposal, source_meta = next_proposal(paths, best, args)
    if proposal is None:
        reason = "grid exhausted"
        if source_meta and source_meta.get("reason"):
            reason = f"llm {source_meta['reason']} (null_policy=skip)"
        print(json.dumps({"proposal": None, "reason": reason}, ensure_ascii=False))
        return EXIT_OK
    paths.proposals_dir.mkdir(parents=True, exist_ok=True)
    target = prop.write_proposal(paths, proposal, baseline_id=best["baseline_id"],
                                 created_at=utc_iso(), source_meta=source_meta)
    # grid 路徑 source_meta 恒 None -> 輸出與修改前位元組級一致（§5.3）。
    payload = asdict(proposal) | {"path": rel(repo, target)}
    if source_meta is not None:
        payload["source_meta"] = source_meta
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return EXIT_OK


def control_stop_requested(paths: p.AutoresearchPaths) -> bool:
    file = paths.root / RUN_CONTROL_NAME
    return file.is_file() and file.read_text(encoding="utf-8").strip() == "stop"


def cmd_run(repo: Path, paths: p.AutoresearchPaths, args, *, confirm_only: bool = False) -> int:
    lock = lockmod.FileLock(paths.lock_path)
    try:
        lock.acquire()
    except lockmod.LockError as error:
        print(f"lock failure: {error}", file=sys.stderr)
        return EXIT_LOCK
    failures = 0
    try:
        best = load_best(paths)
        if best is None:
            best = make_initial_best(args)
            bl.save_best_trial(paths.best_trial_path, best)
            print(f"[init] provisional baseline {best['baseline_id']}")
        started = time.monotonic()
        for cycle in range(1, args.cycles + 1):
            if control_stop_requested(paths):
                print(f"[stop] run.control at cycle {cycle}")
                history_event(paths, "stopped", reasons=[f"cycle {cycle}"])
                break
            if args.max_minutes and (time.monotonic() - started) / 60 >= args.max_minutes:
                print(f"[stop] max-minutes reached at cycle {cycle}")
                break
            best = load_best(paths)
            pending_state = bl.load_pending(paths.pending_path)
            active = [i for i in pending_state["items"] if i["status"] == "pending"]
            missing = [s for s in best["seeds"] if bl.get_seed_metric(best, s) is None]
            if active:
                print(f"[cycle {cycle}] confirmation block B: {active[0]['changed_key']}"
                      f"={active[0]['after_value']}")
                reports, ok = cycle_confirmation(paths, repo, args, best, active[0],
                                                 poll_interval=args.poll_interval)
            elif confirm_only:
                print(f"[cycle {cycle}] nothing to confirm")
                break
            elif missing:
                print(f"[cycle {cycle}] baseline bootstrap seed {missing[0]}")
                report, ok = cycle_baseline(paths, repo, args, best,
                                            poll_interval=args.poll_interval)
                reports = [report]
            else:
                print(f"[cycle {cycle}] candidate proposal ({proposer_mode(args)})")
                reports, ok = cycle_candidate(paths, repo, args, best,
                                              poll_interval=args.poll_interval)
            for report in reports:
                print(f"  [{report['trial_id']}] {report['role']} block={report['gate_block']}"
                      f" status={report['status']} primary={_fmt(report['primary_score'])}"
                      f" delta={_fmt(report['delta_primary'])}"
                      f" done={report['done_written']}")
            failures += sum(1 for report in reports if not report["valid"])
        return EXIT_TRIAL_FAILED if failures else EXIT_OK
    finally:
        lock.release()


def cmd_validate(paths: p.AutoresearchPaths, target: Path, kind: str | None) -> int:
    kind = kind or infer_kind(target)
    try:
        obj = load_json(Path(target))
    except FileNotFoundError:
        print(f"file not found: {target}", file=sys.stderr)
        return EXIT_USAGE
    if obj is None:
        print(f"file not found: {target}", file=sys.stderr)
        return EXIT_USAGE
    errors = schema.validate(kind, obj)
    if errors:
        print(json.dumps({"kind": kind, "valid": False, "reasons": errors},
                         ensure_ascii=False, indent=2))
        return EXIT_SCHEMA
    print(json.dumps({"kind": kind, "valid": True, "path": str(target)}, ensure_ascii=False))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo, paths = resolve_paths(args)
    try:
        if args.command == "init":
            paths.root.mkdir(parents=True, exist_ok=True)
            best = load_best(paths)
            if best is None:
                best = make_initial_best(args)
                bl.save_best_trial(paths.best_trial_path, best)
            print(json.dumps({"baseline_id": best["baseline_id"], "status": best["status"],
                              "root": str(paths.root)}, ensure_ascii=False))
            return EXIT_OK
        if args.command == "status":
            return cmd_status(repo, paths, args)
        if args.command == "propose":
            lock = lockmod.FileLock(paths.lock_path)
            try:
                lock.acquire()
            except lockmod.LockError as error:
                print(f"lock failure: {error}", file=sys.stderr)
                return EXIT_LOCK
            try:
                return cmd_propose(repo, paths, args)
            finally:
                lock.release()
        if args.command == "run":
            return cmd_run(repo, paths, args)
        if args.command == "confirm":
            args.cycles = 10 ** 6
            args.max_minutes = 0
            return cmd_run(repo, paths, args, confirm_only=True)
        if args.command == "validate":
            return cmd_validate(paths, args.path, args.kind)
    except schema.SchemaError as error:
        print(f"schema failure: {error}", file=sys.stderr)
        return EXIT_SCHEMA
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
