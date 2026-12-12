"""LLM transport client（架構書 §1.4 / §4.1 #1–#4）。

零新依賴：只用 stdlib（urllib.request / json / time / socket）。
任何非 200／超時／連線失敗／結構不符一律拋 LlmError 子類別，
由呼叫端（proposer_llm.LLMProposer）轉成降級，絕不讓例外逃進主迴路（I5）。

reason_code 對應 §4.1 檢查順序表：
  http_error            HTTP 非 200（含 4xx/5xx）與連線失敗（detail 区分）
  timeout               逾時（--llm-timeout）
  empty_response        body 非 JSON／choices 空／content 缺失或非字串
retries 預設 0（§1.4：「預設不重試：失敗即降級，避免拖慢迴路」）；
retries>0 時只对 connection/timeout/5xx/429 做指數退避重試（C19：重試 ≤2 次）。
"""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any, NamedTuple


class LlmResponse(NamedTuple):
    """§1.4：chat() 的成功回應。latency_ms 計於 propose 階段，不佔 trial 預算（I2）。"""

    content: str  # choices[0].message.content 原文
    finish_reason: str | None
    latency_ms: float
    usage: dict | None


class LlmError(RuntimeError):
    """所有 transport／protocol 失敗的基底。reason_code 供 history 事件與統計。"""

    reason_code: str = "http_error"

    def __init__(self, message: str, *, detail: dict | None = None) -> None:
        super().__init__(message)
        self.detail: dict = detail or {}


class LlmHttpError(LlmError):
    """HTTP 非 200。status 供上層判斷是否可重試（5xx/429 可）。"""

    reason_code = "http_error"

    def __init__(self, message: str, *, status: int | None = None,
                 detail: dict | None = None) -> None:
        merged = {"status": status, **(detail or {})}
        super().__init__(message, detail=merged)
        self.status = status


class LlmTimeoutError(LlmError):
    reason_code = "timeout"


class LlmConnectionError(LlmError):
    """連線失敗（拒連／DNS／URLError）。reason_code 歸 http_error 家族（§4.1 代碼表封閉），
    detail['kind']='connection' 供診斷。"""

    reason_code = "http_error"

    def __init__(self, message: str, *, detail: dict | None = None) -> None:
        merged = {"kind": "connection", **(detail or {})}
        super().__init__(message, detail=merged)


class LlmProtocolError(LlmError):
    """回應結構不符（非 JSON／choices 空／content 缺失）。對應 §4.1 #3。"""

    reason_code = "empty_response"


def _is_timeout_error(error: BaseException) -> bool:
    # Python 3.10+ socket.timeout is TimeoutError；urllib 可能包一層 URLError(reason=...)
    if isinstance(error, TimeoutError):
        return True
    reason = getattr(error, "reason", None)
    return isinstance(reason, TimeoutError)


def _parse_response(raw: bytes, latency_ms: float) -> LlmResponse:
    """§4.1 #3：body 非空且 choices 為非空陣列，否则 LlmProtocolError。"""
    if not raw:
        raise LlmProtocolError("empty response body", detail={"stage": "body"})
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LlmProtocolError(
            f"response body is not valid JSON: {error}", detail={"stage": "decode"}
        ) from error
    if not isinstance(data, dict):
        raise LlmProtocolError(
            "response body is not a JSON object", detail={"stage": "structure"}
        )
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlmProtocolError(
            "response choices is empty or not a list", detail={"stage": "choices"}
        )
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    if content is None:
        raise LlmProtocolError(
            "response message.content is missing", detail={"stage": "content"}
        )
    if not isinstance(content, str):
        raise LlmProtocolError(
            "response message.content is not a string", detail={"stage": "content"}
        )
    finish_reason = first.get("finish_reason")
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = None
    return LlmResponse(
        content=content,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        latency_ms=latency_ms,
        usage=usage,
    )


class LlmClient:
    """OpenAI 相容 /chat/completions 薄 client（§1.4 簽名）。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081/v1",
        model_id: str = "Qwen4-35B-A3B",
        timeout_s: float = 60.0,
        retries: int = 0,  # 預設不重試：失敗即降級，避免拖慢迴路
        json_mode: bool = False,
    ) -> None:
        self.base_url = base_url
        self.model_id = model_id  # 原字樣寫入 proposal_source，不做正規化（§8-R4）
        self.timeout_s = timeout_s
        self.retries = max(0, int(retries))
        self.json_mode = json_mode

    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 256,
        seed: int | None = None,
    ) -> LlmResponse:
        """POST {base_url}/chat/completions。失敗拋 LlmError 子類別。"""
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = seed
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = self.base_url.rstrip("/") + "/chat/completions"

        attempts = 1 + self.retries
        last_error: LlmError | None = None
        for attempt in range(attempts):
            if attempt:
                # 指數退避（C19：重試 ≤2 次時最多等 0.5s + 1.0s）
                time.sleep(min(0.5 * (2 ** (attempt - 1)), 4.0))
            try:
                return self._chat_once(url, body)
            except LlmError as error:
                status = getattr(error, "status", None)
                retryable = isinstance(
                    error, (LlmConnectionError, LlmTimeoutError)
                ) or (isinstance(status, int) and (status >= 500 or status == 429))
                if not retryable:
                    raise
                last_error = error
        assert last_error is not None
        raise last_error

    def _chat_once(self, url: str, body: bytes) -> LlmResponse:
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            # HTTPError 是 URLError 的子類別，必须先攔。
            raise LlmHttpError(
                f"HTTP {error.code} from {url}", status=error.code
            ) from error
        except (urllib.error.URLError, OSError) as error:
            if _is_timeout_error(error):
                raise LlmTimeoutError(
                    f"timeout after {self.timeout_s}s calling {url}"
                ) from error
            raise LlmConnectionError(
                f"connection error calling {url}: {error}"
            ) from error
        latency_ms = (time.monotonic() - started) * 1000.0
        return _parse_response(raw, latency_ms)


def probe_endpoint(base_url: str, timeout_s: float = 2.0) -> dict:
    """唯讀探測（cmd_status 用）：GET 根路徑 /health。任何 HTTP 回應都算可達。

    不發提案、不改任何狀態；連線失敗／逾時回 reachable=False。
    grid 模式不得呼叫本函數（延遲 import 規則，§5.3①）。
    """
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    url = root.rstrip("/") + "/health"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = getattr(response, "status", None) or response.getcode()
            return {"reachable": True, "status": status, "url": url}
    except urllib.error.HTTPError as error:
        # 有回應＝服務活著（即使 404）。
        return {"reachable": True, "status": error.code, "url": url}
    except (urllib.error.URLError, OSError, ValueError) as error:
        return {"reachable": False, "error": str(error), "url": url}