"""canonical JSON SHA256。

與 neurorsa/dataset_store.py 的 json_bytes/json_hash 完全一致：
json.dumps(sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",",":")) + "\\n" 再 sha256。

工具本身不 import neurorsa（會拖進 torch），因此这里是「實作同款」；
相容性由 tests/test_autoresearch.py 的相容測試保證（測試跑在 .venv-cuda）。
"""
from __future__ import annotations

import json
from hashlib import sha256
from typing import Any


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def json_hash(value: Any) -> str:
    return sha256(json_bytes(value)).hexdigest()


def proposal_id(value: Any) -> str:
    """proposal_id = prop-<canonical_sha256[:12]>（§4.1 規則 2）。"""
    return "prop-" + json_hash(value)[:12]


def baseline_id(value: Any) -> str:
    """baseline_id = baseline-<canonical_sha256[:12]>（§4.1 規則 3）。"""
    return "baseline-" + json_hash(value)[:12]
