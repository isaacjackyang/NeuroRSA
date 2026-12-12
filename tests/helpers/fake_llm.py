"""假 urlopen 工具（架構書 §6.1 tests/helpers/fake_llm.py）。

FakeUrlopen：context manager，把 urllib.request.urlopen 換成腳本化回應器，
記錄每次呼叫（§6.3 總則：測試結束須斷言 urlopen 呼叫次數與重試次數）。
測試永不自動連線：未套 FakeUrlopen 時由 conftest 的 no_network 禁連兜底。
"""
from __future__ import annotations

import io
import json
import urllib.error
import urllib.request


class FakeResponse:
    """最小 http.client 樣板：read()/getcode()/status＋context manager。"""

    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_response(content, *, finish_reason: str | None = "stop",
                  usage: dict | None = None) -> dict:
    """組 OpenAI 相容 /chat/completions 成功回應 body（dict；FakeUrlopen 会 encode）。"""
    body: dict = {
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason,
        }],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def make_http_error(status: int = 500,
                    body: bytes = b'{"error": "internal server error"}') -> urllib.error.HTTPError:
    """組 HTTPError（urlopen 對非 2xx 抛出的型別）。"""
    return urllib.error.HTTPError(
        url="http://127.0.0.1:8081/v1/chat/completions",
        code=status, msg=f"HTTP {status}", hdrs=None, fp=io.BytesIO(body),
    )


def make_url_error(reason: BaseException | None = None) -> urllib.error.URLError:
    """組連線失敗（拒連／DNS）。"""
    return urllib.error.URLError(reason or ConnectionRefusedError("connection refused"))


class FakeUrlopen:
    """脈絡管理員：以腳本化回應器取代 urllib.request.urlopen。

    script 元素（依呼叫順序取用；耗盡後重複最後一個）：
      - bytes  → 200 回應 body
      - dict   → JSON encode 後当 200 回應 body
      - Exception 實例 → 抛出
      - callable(request, *args, **kwargs) → 回傳以上任何一種
    呼叫記錄：.calls 為 [(request, args, kwargs), ...]；.call_count 為次數。
    """

    def __init__(self, script):
        self.script = list(script)
        if not self.script:
            raise ValueError("FakeUrlopen 需要至少一個腳本元素")
        self.calls: list[tuple] = []
        self._saved = None

    def _respond(self, request, *args, **kwargs):
        self.calls.append((request, args, kwargs))
        item = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        if callable(item):
            item = item(request, *args, **kwargs)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            item = json.dumps(item, ensure_ascii=False).encode("utf-8")
        return FakeResponse(item)

    def __enter__(self):
        self._saved = urllib.request.urlopen
        urllib.request.urlopen = self._respond
        return self

    def __exit__(self, *exc):
        urllib.request.urlopen = self._saved
        return False

    @property
    def call_count(self) -> int:
        return len(self.calls)