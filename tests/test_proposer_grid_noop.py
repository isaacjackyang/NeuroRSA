"""grid 零副作用測試（架構書 §6.1：5 案例；§5.3 五條保證）。

§5.3① grid 路徑不 import llm 模組（sys.modules 斷言，含子程序Fresh process）
§5.3② 不建 LlmClient、不觸及網路
§5.3③ 不寫 proposer 事件（history 不得出現 source_attempt）
§5.3④ --llm-* 被解析但忽略（不驗證）
§5.3⑤ proposal_source 恒為 grid 實值（"v1_grid"，GridProposer.source）
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = str(ROOT / "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import autoresearch as ar  # noqa: E402

pytestmark = pytest.mark.usefixtures("no_network")


def run_cli(tmp_path: Path, *sub: str) -> int:
    """與 test_autoresearch_runner.cli() 同款：repo-root=tmp、root=runs/autoresearch。"""
    return ar.main(["--repo-root", str(tmp_path), "--root", "runs/autoresearch",
                    "--budget", "1", "--poll-interval", "0.05", *sub])


def test_grid_does_not_import_llm_modules(tmp_path):
    """§5.3①：子程序跑完整 grid CLI 後，sys.modules 不得含任何 llm 模組。"""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {TOOLS!r})\n"
        "import autoresearch\n"
        f"assert autoresearch.main(['--repo-root', {str(tmp_path)!r},"
        f" '--root', 'runs/autoresearch', 'init']) == 0\n"
        f"assert autoresearch.main(['--repo-root', {str(tmp_path)!r},"
        f" '--root', 'runs/autoresearch', 'propose']) == 0\n"
        "llm_mods = [m for m in sys.modules"
        " if 'llm' in m or 'proposer' in m]\n"
        "assert not llm_mods, llm_mods\n"
        "print('OK')\n"
    )
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-c", script], env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "OK" in done.stdout


def test_grid_propose_no_network(tmp_path, monkeypatch):
    """§5.3②：grid 路徑完全不出現網路呼叫（urlopen/socket.connect 禁連仍正常）。"""
    def _ban(*args, **kwargs):
        raise AssertionError("grid path must not touch the network (§5.3②)")

    monkeypatch.setattr(urllib.request, "urlopen", _ban)
    monkeypatch.setattr(socket.socket, "connect", _ban)
    assert run_cli(tmp_path, "init") == ar.EXIT_OK
    assert run_cli(tmp_path, "propose") == ar.EXIT_OK
    proposals = list((tmp_path / "runs" / "autoresearch" / "proposals").glob("*.json"))
    assert len(proposals) == 1


def test_grid_history_no_source_attempt(tmp_path):
    """§5.3③：grid 路徑不寫 proposer_fallback／proposer_abstain 事件。"""
    assert run_cli(tmp_path, "init") == ar.EXIT_OK
    assert run_cli(tmp_path, "propose") == ar.EXIT_OK
    history = tmp_path / "runs" / "autoresearch" / "history.jsonl"
    if history.is_file():
        events = [json.loads(line) for line in
                  history.read_text(encoding="utf-8").splitlines() if line.strip()]
        for event in events:
            assert "source_attempt" not in event
            assert event.get("event") not in ("proposer_fallback", "proposer_abstain")


def test_invalid_llm_flags_ignored_with_grid(tmp_path):
    """§5.3④：--proposer grid 時 --llm-* 被解析但忽略、不驗證（不 SystemExit(2)）。"""
    assert run_cli(tmp_path, "init") == ar.EXIT_OK
    code = run_cli(tmp_path, "propose", "--proposer", "grid",
                   "--llm-timeout", "-1", "--llm-temperature", "5.0",
                   "--llm-max-tokens", "1", "--null-policy", "fallback")
    assert code == ar.EXIT_OK


def test_grid_proposal_source_constant(tmp_path):
    """§5.3⑤：proposal_source 恒為 grid 實值 "v1_grid"（GridProposer.source）。"""
    assert run_cli(tmp_path, "init") == ar.EXIT_OK
    assert run_cli(tmp_path, "propose") == ar.EXIT_OK
    proposals = list((tmp_path / "runs" / "autoresearch" / "proposals").glob("*.json"))
    data = json.loads(proposals[0].read_text(encoding="utf-8"))
    assert data["proposal_source"] == "v1_grid"