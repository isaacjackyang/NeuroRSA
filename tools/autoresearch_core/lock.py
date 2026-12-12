"""Windows 相容的檔案鎖（架構書 §10：runs/autoresearch/.autoresearch.lock）。

取捨（ARCH DECISION）：
- 用 os.open(O_CREAT | O_EXCL) 建立 lock 檔：在 Windows 與 POSIX 皆為原子操作，
  不需要 msvcrt、第三方 filelock 或 rename 技巧，且純 stdlib、可測試。
- 預設非阻塞（timeout=0 只嘗試一次）；timeout>0 時以 0.1s 輪詢等待。
- 不做 stale lock 自動清除：無法區分「活著的持鎖程序」與殘留檔，
  自動清除可能讓兩個迴路同時寫 state；殘留 lock 需人工刪除。
- lock 檔內容寫 pid 與取得時間，僅供除錯，不參與判定。
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def utc_now_iso() -> str:
    """ISO 8601 UTC，結尾 Z（§4.1 規則 5）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LockError(RuntimeError):
    """無法取得 autoresearch lock（exit code 6）。"""


class FileLock:
    """O_EXCL 檔案鎖；支援 context manager。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._acquired = False

    def acquire(self, timeout: float = 0.0) -> None:
        deadline = time.monotonic() + max(timeout, 0.0)
        while True:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise LockError(f"lock held: {self.path}")
                time.sleep(0.1)
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"pid": os.getpid(), "acquired_at": utc_now_iso()}))
            self._acquired = True
            return

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        self._acquired = False

    @property
    def held(self) -> bool:
        """lock 檔是否存在（供 status 子命令回報，不做持有者判定）。"""
        return self.path.exists()

    def __enter__(self) -> "FileLock":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> bool:
        self.release()
        return False
