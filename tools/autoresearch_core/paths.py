"""autoresearch 所有路徑解析（架構書 §2.2／§4.1）。

只用 pathlib；相對路徑以 repo root 為基準解析為絕對路徑。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --- 固定名稱（§4.1 目錄佈局） ---
DEFAULT_ROOT = Path("runs") / "autoresearch"
LOCK_NAME = ".autoresearch.lock"
LOCK_FAILURE_NAME = "lock_failure.json"
BEST_TRIAL_NAME = "best_trial.json"
PENDING_NAME = "pending_promotions.json"
HISTORY_NAME = "history.jsonl"
PROPOSALS_DIRNAME = "proposals"
TRIALS_DIRNAME = "trials"
COURSE_DIRNAME = "course"
CONTROL_NAME = "course.control"
DONE_NAME = "DONE"
PLAN_NAME = "trial_plan.json"
REPORT_NAME = "trial_report.json"
STDOUT_NAME = "stdout.log"
STDERR_NAME = "stderr.log"

# 產物檔名（§4.1；key 與 §4.4 artifacts 欄位一致）
ARTIFACT_NAMES: dict[str, str] = {
    "course_plan": "course_plan.json",
    "progress": "progress.jsonl",
    "validation": "validation.jsonl",
    "gate": "gate.jsonl",
    "course_report": "course_report.json",
    "metrics": "metrics.json",
    "control": CONTROL_NAME,
}

# 禁止落盤的權重檔 pattern（§4.1 規則 8；掃描邏輯在批次 3 的 runner）
FORBIDDEN_WEIGHT_GLOBS: tuple[str, ...] = (
    "*.pt", "*.safetensors", "*.bin", "*.ckpt", "optimizer*", "rng*", "snapshot*",
)

# <UTC timestamp>Z_seed<seed>_<key>_<value>（§4.1 規則 1）
TRIAL_ID_RE = re.compile(r"^\d{8}T\d{6}Z_seed\d+_.+$")


def repo_root(start: Path | None = None) -> Path:
    """repo 根目錄；預設 cwd（CLI --repo-root 的預設值）。"""
    return (start or Path.cwd()).resolve()


def resolve_root(repo: Path, root: Path | str | None = None) -> Path:
    """把 --root 解析為絕對路徑；相對路徑以 repo root 為基準。"""
    path = Path(root) if root is not None else DEFAULT_ROOT
    return path if path.is_absolute() else (repo / path).resolve()


def _sanitize(text: str) -> str:
    # ARCH DECISION: key/value 只保留安全字元，其餘換成 "_"，避免 trial id 含路徑分隔字元。
    return re.sub(r"[^0-9A-Za-z._+-]", "_", text)


def format_value(value: Any) -> str:
    """trial id 用的值字串。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def make_trial_id(timestamp: str, seed: int, key: str, value: Any) -> str:
    """組出 <UTC timestamp>Z_seed<seed>_<key>_<value>。

    timestamp 不含結尾 Z，例如 "20261207T120000"。
    ARCH DECISION: 架構書 §4.1 格式寫 <key>_<value>，但範例用縮寫 "lr0.001"；
    此處照格式用完整 key，縮寫屬範例筆誤（見自我檢查清單）。
    """
    return f"{timestamp}Z_seed{seed}_{_sanitize(key)}_{_sanitize(format_value(value))}"


@dataclass(frozen=True)
class AutoresearchPaths:
    """runs/autoresearch/ 佈局（§4.1）。"""

    root: Path

    @property
    def lock_path(self) -> Path:
        return self.root / LOCK_NAME

    @property
    def lock_failure_path(self) -> Path:
        return self.root / LOCK_FAILURE_NAME

    @property
    def best_trial_path(self) -> Path:
        return self.root / BEST_TRIAL_NAME

    @property
    def pending_path(self) -> Path:
        return self.root / PENDING_NAME

    @property
    def history_path(self) -> Path:
        return self.root / HISTORY_NAME

    @property
    def proposals_dir(self) -> Path:
        return self.root / PROPOSALS_DIRNAME

    @property
    def trials_dir(self) -> Path:
        return self.root / TRIALS_DIRNAME

    def proposal_path(self, proposal_id: str) -> Path:
        return self.proposals_dir / f"{proposal_id}.json"

    def trial_dir(self, trial_id: str) -> Path:
        return self.trials_dir / trial_id

    def trial_plan_path(self, trial_id: str) -> Path:
        return self.trial_dir(trial_id) / PLAN_NAME

    def trial_report_path(self, trial_id: str) -> Path:
        return self.trial_dir(trial_id) / REPORT_NAME

    def done_path(self, trial_id: str) -> Path:
        return self.trial_dir(trial_id) / DONE_NAME

    def stdout_log_path(self, trial_id: str) -> Path:
        return self.trial_dir(trial_id) / STDOUT_NAME

    def stderr_log_path(self, trial_id: str) -> Path:
        return self.trial_dir(trial_id) / STDERR_NAME

    def course_dir(self, trial_id: str) -> Path:
        return self.trial_dir(trial_id) / COURSE_DIRNAME

    def control_path(self, trial_id: str) -> Path:
        return self.course_dir(trial_id) / CONTROL_NAME

    def artifact_path(self, trial_id: str, key: str) -> Path:
        """依 §4.4 artifacts key（course_plan/progress/.../control）取產物路徑。"""
        return self.course_dir(trial_id) / ARTIFACT_NAMES[key]
