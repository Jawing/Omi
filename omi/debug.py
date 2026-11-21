"""Lightweight structured logging and JSONL event tracing for debugging Omi."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any
import uuid

import numpy as np


def to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/Path objects into clean JSON-serializable primitives."""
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
    """Create a sortable UTC timestamp + short random suffix session ID."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{uuid.uuid4().hex[:6]}"


def get_logger(name: str = "omi") -> logging.Logger:
    """Return a namespaced logger under ``omi``."""
    return logging.getLogger(name if name.startswith("omi") else f"omi.{name}")


def setup_logging(
    *,
    debug: bool = False,
    log_file: str | Path | None = "runs/debug.log",
    console_level: int | None = None,
) -> logging.Logger:
    """Configure Omi's stdlib logger (file + clean stderr handler).

    Always writes INFO+ (or DEBUG+ with ``debug=True`` / ``OMI_DEBUG=1``) to
    ``log_file`` while keeping interactive terminal output quiet (WARNING+)
    unless debug mode is requested.
    """
    env_debug = os.environ.get("OMI_DEBUG", "").strip().lower() in ("1", "true", "yes")
    is_debug = bool(debug or env_debug)

    logger = logging.getLogger("omi")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Clear existing handlers cleanly so repeated calls stay idempotent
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

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(
        console_level if console_level is not None else (logging.DEBUG if is_debug else logging.WARNING)
    )
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG if is_debug else logging.INFO)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


class EventLogger:
    """Append-only structured JSONL recorder for full session/debug trajectories."""

    def __init__(
        self,
        path: str | Path | None,
        *,
        session_id: str | None = None,
        memory_limit: int = 200,
    ) -> None:
        self.session_id = session_id or make_session_id()
        self.path: Path | None = Path(path) if path is not None else None
        self.count: int = 0
        self._recent: deque[dict[str, Any]] = deque(maxlen=memory_limit)

        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event_type: str, **payload: Any) -> dict[str, Any]:
        """Record one timestamped structured event to memory and JSONL disk."""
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
                f.write(json.dumps(record) + "\n")
        return record

    def tail(self, n: int = 25) -> list[dict[str, Any]]:
        """Return the most recent ``n`` recorded events."""
        if n <= 0:
            return []
        items = list(self._recent)
        return items[-n:]
