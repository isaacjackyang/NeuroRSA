"""架構書 §1.2 tests/_llm_fake.py：FakeTransport＋load_fixture。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT / "tools"), str(ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers.fake_llm import FakeUrlopen  # noqa: E402

#: §1.2 名稱別名（規格用 FakeTransport；實作為 helpers.fake_llm.FakeUrlopen）。
FakeTransport = FakeUrlopen

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "llm"


def load_fixture(name: str) -> dict:
    """讀 tests/fixtures/llm/<name>.json。

    兩種形態：
    - envelope：{"content": str, "finish_reason": str|null, "http_status": int}
    - 原始物件（LLM 直接輸出的提案 JSON，如 forbidden_key_variants 的
      {"variants": [...], "hypothesis": ...}）→ 整個 dict 当 content 字串。

    回傳一律 {"content": str, "finish_reason": str|None, "http_status": int}。
    """
    path = FIXTURES_DIR / (name if name.endswith(".json") else f"{name}.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("content"), str):
        return {
            "content": data["content"],
            "finish_reason": data.get("finish_reason"),
            "http_status": int(data.get("http_status", 200)),
        }
    return {
        "content": json.dumps(data, ensure_ascii=False),
        "finish_reason": None,
        "http_status": 200,
    }