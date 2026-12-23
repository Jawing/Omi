"""Thread-safe JSONL event trace logger for Omi Chat."""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

_CLAIM_LOCK = threading.Lock()
_CLAIMED_PATHS: set[str] = set()


class TraceLogger:
    """Appends structured JSONL records for every communication, silence, consolidation, and RL event."""

    def __init__(self, log_dir: str | None = None, *, run_name: str = "omi_chat") -> None:
        self._lock = threading.Lock()
        self.path: str | None = None
        self.recent: list[dict[str, Any]] = []
        self._max_recent = 200
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            stem = os.path.join(log_dir, f"{run_name}_{ts}_{os.getpid()}")
            with _CLAIM_LOCK:
                cand = f"{stem}.jsonl"
                idx = 1
                while os.path.exists(cand) or cand in _CLAIMED_PATHS:
                    idx += 1
                    cand = f"{stem}_{idx}.jsonl"
                _CLAIMED_PATHS.add(cand)
            self.path = cand

    def log(self, event: str, payload: dict[str, Any]) -> None:
        rec = {
            "ts": round(time.time(), 4),
            "event": str(event),
            **payload,
        }
        with self._lock:
            self.recent.append(rec)
            if len(self.recent) > self._max_recent:
                self.recent = self.recent[-self._max_recent :]
            if self.path:
                try:
                    with open(self.path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except OSError:
                    pass

    def tail(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.recent[-max(1, int(limit)) :])
