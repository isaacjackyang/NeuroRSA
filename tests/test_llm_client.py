"""LLM transport client 測試（架構書 §6.1：7 案例；§6.3 C19）。

全程 FakeUrlopen＋no_network 禁連；斷言 urlopen 呼叫次數與重試次數（§6.3 總則）。
"""
from __future__ import annotations

import json
import sys
import time as time_module
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT / "tools"), str(ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers.fake_llm import (  # noqa: E402
    FakeUrlopen, make_http_error, make_response, make_url_error,
)
from autoresearch_core.llm_client import (  # noqa: E402
    LlmClient, LlmConnectionError, LlmHttpError, LlmProtocolError, LlmTimeoutError,
)

pytestmark = pytest.mark.usefixtures("no_network")


def test_chat_request_shape_and_response():
    """請求 URL／payload 欄位（model/messages/temperature/max_tokens/stream）＋回應解析。"""
    client = LlmClient(base_url="http://127.0.0.1:8081/v1", model_id="Qwen4-35B-A3B")
    with FakeUrlopen([make_response("hello", usage={"prompt_tokens": 10,
                                                    "completion_tokens": 3})]) as fake:
        result = client.chat("sys", "usr", temperature=0.3, max_tokens=128)
    assert result.content == "hello"
    assert result.finish_reason == "stop"
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 3}
    assert result.latency_ms >= 0.0
    request, _args, kwargs = fake.calls[0]
    assert request.full_url == "http://127.0.0.1:8081/v1/chat/completions"
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["model"] == "Qwen4-35B-A3B"
    assert payload["messages"] == [{"role": "system", "content": "sys"},
                                   {"role": "user", "content": "usr"}]
    assert payload["temperature"] == 0.3
    assert payload["max_tokens"] == 128
    assert payload["stream"] is False
    assert kwargs.get("timeout") == 60.0
    assert fake.call_count == 1  # §6.3：urlopen 呼叫次數符合預期


def test_http_error_no_retry_by_default():
    """HTTP 500＋retries=0（§1.4 預設）→ 單次嘗試即抛 LlmHttpError。"""
    client = LlmClient()
    with FakeUrlopen([make_http_error(500)]) as fake:
        with pytest.raises(LlmHttpError) as excinfo:
            client.chat("s", "u")
    assert excinfo.value.status == 500
    assert excinfo.value.reason_code == "http_error"
    assert fake.call_count == 1


def test_timeout_maps_to_timeout_reason():
    """逾時（裸 TimeoutError 與 URLError 包 TimeoutError）→ reason_code=timeout。"""
    client = LlmClient(timeout_s=7.0)
    with FakeUrlopen([TimeoutError("timed out")]):
        with pytest.raises(LlmTimeoutError) as excinfo:
            client.chat("s", "u")
    assert excinfo.value.reason_code == "timeout"
    with FakeUrlopen([urllib.error.URLError(reason=TimeoutError())]):
        with pytest.raises(LlmTimeoutError):
            client.chat("s", "u")


def test_connection_error_maps_to_http_error_family():
    """連線失敗（拒連）→ LlmConnectionError；reason_code 歸 http_error 家族。"""
    client = LlmClient()
    with FakeUrlopen([make_url_error()]):
        with pytest.raises(LlmConnectionError) as excinfo:
            client.chat("s", "u")
    assert excinfo.value.reason_code == "http_error"
    assert excinfo.value.detail.get("kind") == "connection"


def test_retries_exponential_backoff_c19(monkeypatch):
    """C19：HTTP 500＋retries=2 → 共 3 次嘗試（重試 ≤2）、指數退避 [0.5, 1.0]。"""
    sleeps: list[float] = []
    monkeypatch.setattr(time_module, "sleep", lambda seconds: sleeps.append(seconds))
    client = LlmClient(retries=2)
    with FakeUrlopen([make_http_error(503)]) as fake:
        with pytest.raises(LlmHttpError):
            client.chat("s", "u")
    assert fake.call_count == 3  # 初始＋2 次重試
    assert sleeps == [0.5, 1.0]  # 指數退避


def test_protocol_errors_empty_or_malformed():
    """§4.1 #3：空 body／非 JSON／choices 空／content 缺失或非字串 → empty_response。"""
    client = LlmClient()
    cases = [
        b"",
        b"not json",
        json.dumps({"choices": []}).encode("utf-8"),
        json.dumps({"choices": [{"message": {}, "finish_reason": "stop"}]}).encode("utf-8"),
        json.dumps({"choices": [{"message": {"content": 42}}]}).encode("utf-8"),
    ]
    for body in cases:
        with FakeUrlopen([body]):
            with pytest.raises(LlmProtocolError) as excinfo:
                client.chat("s", "u")
        assert excinfo.value.reason_code == "empty_response"


def test_seed_and_json_mode_payload():
    """seed 給定時入 payload；json_mode=True 時加 response_format。"""
    client = LlmClient(json_mode=True)
    with FakeUrlopen([make_response("ok")]) as fake:
        client.chat("s", "u", seed=42)
    payload = json.loads(fake.calls[0][0].data.decode("utf-8"))
    assert payload["seed"] == 42
    assert payload["response_format"] == {"type": "json_object"}