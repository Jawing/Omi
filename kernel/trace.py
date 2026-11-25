"""Structured Python logging (runs/debug.log) and append-only JSONL event traces."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import numpy as np


def to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy and Path objects to strict JSON primitives."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else str(val)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def make_session_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{uuid.uuid4().hex[:6]}"


def get_logger(name: str = "omi") -> logging.Logger:
    return logging.getLogger(name if name.startswith("omi") else f"omi.{name}")


def setup_logging(
    *,
    debug: bool = False,
    log_file: str | Path | None = "runs/debug.log",
    console_level: int | None = None,
) -> logging.Logger:
    """Configure Omi's stdlib logger cleanly (quiet console unless --debug)."""
    env_debug = os.environ.get("OMI_DEBUG", "").strip().lower() in ("1", "true", "yes")
    is_debug = bool(debug or env_debug)

    logger = logging.getLogger("omi")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler()
    sh.setLevel(
        console_level if console_level is not None else (logging.DEBUG if is_debug else logging.WARNING)
    )
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setLevel(logging.DEBUG if is_debug else logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


class EventLogger:
    """Thread-safe append-only structured JSONL trace for every tick, probability vector, and message."""

    def __init__(
        self,
        path: str | Path | None,
        *,
        session_id: str | None = None,
        memory_limit: int = 250,
    ) -> None:
        self.session_id = session_id or make_session_id()
        self.path: Path | None = Path(path) if path is not None else None
        self.count: int = 0
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=memory_limit)

        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event_type: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            record = {
                "ts": round(time.time(), 4),
                "iso": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "session_id": self.session_id,
                "seq": self.count,
                "event": event_type,
                **to_jsonable(payload),
            }
            self.count += 1
            self._recent.append(record)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            return record

    def tail(self, n: int = 25) -> list[dict[str, Any]]:
        if n <= 0:
            return []
        with self._lock:
            return list(self._recent)[-n:]
