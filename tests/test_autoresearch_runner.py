"""批次 3 測試：tools/autoresearch.py 執行端（提案→預算→評分→留／丟→ledger）。

用假 course 程序（不 import torch）走完整四循環：
baseline seed42 → baseline seed43 → 候選提案（2 seeds）→ block B 確認 → promote。
同時驗證：PYTHONPATH 消毒、lock 互斥（exit 6）、validate 退出碼、DONE／ledger／history。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import autoresearch as ar  # noqa: E402
from autoresearch_core import paths as p, schema  # noqa: E402

BASELINE_LR = 0.0003


class FakePopen:
    """模仿 course 產物與 stop 行為的假進程。"""

    seen_envs: list[dict] = []

    def __init__(self, command, cwd=None, env=None, stdout=None, stderr=None):
        self.command = [str(item) for item in command]
        FakePopen.seen_envs.append(dict(env or {}))
        self.returncode = None
        self._killed = False

        def flag(name: str) -> str | None:
            return self.command[self.command.index(name) + 1] if name in self.command else None

        self.output = Path(flag("--output"))
        self.control = Path(flag("--control"))
        self.block = flag("--gate-block")
        lr = flag("--learning-rate")
        self.good = lr is None or abs(float(lr) - BASELINE_LR) > 1e-12
        self._write_artifacts()

    def _write_artifacts(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        plan = {"schema_version": 1, "dataset_fingerprints": {"128": {"sha256": "cafe0000"}}}
        (self.output / "course_plan.json").write_text(json.dumps(plan), encoding="utf-8")
        progress = [
            {"event": "started", "step": 0, "stage": 128},
            {"step": 100, "stage": 128, "numeric_loss": 0.69, "classification_loss": 0.01,
             "seconds": 0.2, "samples_per_second": 3000.0, "memory_peak_mib": 140.0,
             "optimizer_updates": 100, "device": "cuda:1"},
        ]
        (self.output / "progress.jsonl").write_text(
            "\n".join(json.dumps(rec) for rec in progress) + "\n", encoding="utf-8")
        exact = self.good
        validation = [{"step": 100, "stage": 128, "exact_match": exact, "exact_matches": 0,
                       "numeric_examples": 8, "verified_candidates": 0, "bit_accuracy": 0.5}]
        (self.output / "validation.jsonl").write_text(
            "\n".join(json.dumps(rec) for rec in validation) + "\n", encoding="utf-8")
        gate = [{"step": 100, "block": self.block, "stage": 128,
                 "correct": 1 if self.good else 0, "required": 3, "passed": False}]
        (self.output / "gate.jsonl").write_text(
            "\n".join(json.dumps(rec) for rec in gate) + "\n", encoding="utf-8")
        report = {"final_step": 100, "dataset_sha256": "cafe0000", "gate_correct_rate": 0.0,
                  "weights_saved": False, "status": "stopped_without_weights"}
        (self.output / "course_report.json").write_text(json.dumps(report), encoding="utf-8")
        metrics = {"optimizer_updates": 100, "samples_per_second": 3000.0,
                   "memory_peak_mib": 140.0, "device": "cuda:1"}
        (self.output / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    def poll(self):
        if self._killed:
            self.returncode = -9
        elif self.returncode is None and self.control.is_file():
            self.returncode = 0
        return self.returncode

    def terminate(self):
        if self.returncode is None:
            self.returncode = 0

    def kill(self):
        self._killed = True


class FakeSubprocess:
    Popen = FakePopen


@pytest.fixture()
def fake_course(monkeypatch):
    FakePopen.seen_envs = []
    monkeypatch.setenv("PYTHONPATH", str(ROOT / ".venv-cuda" / "Lib" / "site-packages"))
    monkeypatch.setattr(ar, "subprocess", FakeSubprocess)
    return FakePopen


def cli(tmp_path: Path, *sub: str) -> int:
    return ar.main(["--repo-root", str(tmp_path), "--root", "runs/autoresearch",
                    "--budget", "1", "--poll-interval", "0.05", *sub])


def test_full_loop_promotes_baseline(tmp_path, fake_course, capsys):
    root = tmp_path / "runs" / "autoresearch"
    assert cli(tmp_path, "init") == ar.EXIT_OK
    assert (root / p.BEST_TRIAL_NAME).is_file()

    # 循環 1／2：baseline bootstrap（primary=0、gate=0 的 stub 指標）
    assert cli(tmp_path, "run", "--cycles", "1") == ar.EXIT_OK
    assert cli(tmp_path, "run", "--cycles", "1") == ar.EXIT_OK
    best = json.loads((root / p.BEST_TRIAL_NAME).read_text(encoding="utf-8"))
    assert set(best["seed_metrics"]) == {"42", "43"}
    assert best["seed_metrics"]["42"]["primary_score"] == 0.0
    assert best["status"] == "provisional"

    # 循環 3：候選提案（learning-rate 相鄰值，stub 給出 0.5 > baseline 0.0）
    assert cli(tmp_path, "run", "--cycles", "1") == ar.EXIT_OK
    pending = json.loads((root / p.PENDING_NAME).read_text(encoding="utf-8"))
    assert len(pending["items"]) == 1
    item = pending["items"][0]
    assert item["status"] == "pending"
    assert item["changed_key"] == "learning-rate"
    assert item["required_confirmation_blocks"] == ["B"]
    assert item["seeds"] == [42, 43]

    # 循環 4：block B 確認 → promote
    assert cli(tmp_path, "run", "--cycles", "1") == ar.EXIT_OK
    best = json.loads((root / p.BEST_TRIAL_NAME).read_text(encoding="utf-8"))
    assert best["status"] == "confirmed"
    assert best["config"]["learning-rate"] in (0.0001, 0.001)
    assert len(best["promotion_history"]) == 1
    entry = best["promotion_history"][0]
    assert entry["changed_key"] == "learning-rate"
    assert entry["from_baseline_id"] != entry["to_baseline_id"]
    pending = json.loads((root / p.PENDING_NAME).read_text(encoding="utf-8"))
    assert pending["items"][0]["status"] == "confirmation_passed"

    # 六個 trial：plan＋report＋DONE 齊備且通過 schema
    trials = sorted(root.glob(f"{p.TRIALS_DIRNAME}/*"))
    assert len(trials) == 6
    for trial in trials:
        schema.load_and_validate(trial / p.PLAN_NAME, "trial_plan")
        schema.load_and_validate(trial / p.REPORT_NAME, "trial_report")
        done = schema.load_and_validate(trial / p.DONE_NAME, "done")
        assert done["valid"] is True
        assert not list(trial.glob("*.pt"))

    # ledger 與 history
    lines = (root / ar.RESULTS_TSV_NAME).read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == list(ar.LEDGER_COLUMNS)
    assert len(lines) == 7
    events = [json.loads(line)["event"]
              for line in (root / p.HISTORY_NAME).read_text(encoding="utf-8").splitlines()]
    assert events.count("baseline_recorded") == 2
    assert "promotion_pending" in events and "promoted" in events

    # 子程式環境已消毒：PYTHONPATH 不得洩漏進 course
    assert FakePopen.seen_envs and all("PYTHONPATH" not in env for env in FakePopen.seen_envs)

    # lock 已釋放
    assert not (root / p.LOCK_NAME).exists()

    # status 子命令可用且報 confirmed
    capsys.readouterr()
    assert cli(tmp_path, "status") == ar.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"]["status"] == "confirmed"


def test_lock_conflict_exits_6(tmp_path, fake_course, capsys):
    root = tmp_path / "runs" / "autoresearch"
    assert cli(tmp_path, "init") == ar.EXIT_OK
    (root / p.LOCK_NAME).write_text("{}", encoding="utf-8")
    assert cli(tmp_path, "run", "--cycles", "1") == ar.EXIT_LOCK
    # 手動留的 lock 不被自動清掉
    assert (root / p.LOCK_NAME).is_file()


def test_validate_exit_codes(tmp_path, fake_course, capsys):
    root = tmp_path / "runs" / "autoresearch"
    broken = root / "trial_report.json"
    root.mkdir(parents=True, exist_ok=True)
    broken.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    assert cli(tmp_path, "validate", str(broken), "--kind", "trial_report") == ar.EXIT_SCHEMA
    reasons = json.loads(capsys.readouterr().out)
    assert any(reason.startswith("trial_report.trial_id") for reason in reasons["reasons"])
