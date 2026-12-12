"""共享測試 fixture：LLM 提案器測試（架構書 §6.1 tests/conftest.py）。

裁量（地雷）：socket 禁連「不是」全域 autouse——既有 tests/test_cluster.py
用真實 socket／uvicorn／執行緒服务器。禁連採「模組級 autouse」：各 llm/proposer
測試檔以 pytestmark = pytest.mark.usefixtures("no_network") 套用，效果相同
（§6.3 總則：任何案例不得產生真實網路連線），但不破壞 test_cluster。
"""
from __future__ import annotations

import socket
import urllib.request

import pytest


@pytest.fixture
def no_network(monkeypatch):
    """urllib.request.urlopen 與 socket.socket.connect 一律禁連（§6.3 總則）。

    任何測試（含 helper）若嘗試真實網路连线即 AssertionError。
    monkeypatch 於測試結束自動還原。
    """
    def _ban(*args, **kwargs):
        raise AssertionError("network access is forbidden in tests (§6.3)")

    monkeypatch.setattr(urllib.request, "urlopen", _ban)
    monkeypatch.setattr(socket.socket, "connect", _ban)
    return _ban