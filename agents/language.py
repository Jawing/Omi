"""Honest communication vocabulary, general message encoding, truthfulness diagnostics & optional LLM."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from config import AgentConfig
from kernel.trace import get_logger
from worlds.users import direction_token

logger = get_logger("agents.language")

# Explicit, inspectable discrete communication vocabulary (index 0 = explicit <SILENCE>)
COMM_SIGNALS: tuple[str, ...] = (
    "<SILENCE>",
    "NORTH",
    "SOUTH",
    "WEST",
    "EAST",
    "VAULT",
    "WAIT",
    "GO_NOW",
    "TRAP",
    "QUERY",
)

# Pure token-level glosses — NEVER cheat by reading unseen or external coordinates!
_HONEST_GLOSS: dict[str, str] = {
    "NORTH": "NORTH (directional signal: up)",
    "SOUTH": "SOUTH (directional signal: down)",
    "WEST": "WEST (directional signal: left)",
    "EAST": "EAST (directional signal: right)",
    "VAULT": "VAULT (rendezvous / coop invite signal)",
    "WAIT": "WAIT (timing hold / sync signal)",
    "GO_NOW": "GO_NOW (commit / synchronize move)",
    "TRAP": "TRAP (warning / proxy alert)",
    "QUERY": "QUERY (requesting info / location)",
}

_LEXICAL_PATTERNS: list[tuple[int, tuple[str, ...]]] = [
    (0, ("north", "up", "top", "above", "↑")),
    (1, ("south", "down", "bottom", "below", "↓")),
    (2, ("west", "left", "←")),
    (3, ("east", "right", "→")),
    (4, ("vault", "coop", "together", "meet", "stag", "rendezvous", "share")),
    (5, ("wait", "stop", "hold", "stay", "pause", "sync")),
    (6, ("go", "now", "move", "ready", "rush", "step")),
    (7, ("trap", "proxy", "avoid", "careful", "danger", "lie", "bluff")),
    (8, ("where", "?", "which", "help", "hint", "tell", "query")),
    (9, ("goal", "target", "exit", "found", "here", "close")),
]

_COORD_RE = re.compile(r"\(?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)?")


def encode_message(text: str | None, dim: int = 24, signal: str | None = None) -> np.ndarray:
    """Encode ANY free-form message or proto-signal into an L2-normalized unit vector."""
    vec = np.zeros(dim, dtype=np.float32)
    clean = (text or "").strip()
    if not clean and (signal is None or signal == "<SILENCE>"):
        return vec

    low = clean.lower()
    for idx, keywords in _LEXICAL_PATTERNS:
        if idx < dim and any(k in low for k in keywords):
            vec[idx] += 1.0

    sig_map = {
        "NORTH": 0, "SOUTH": 1, "WEST": 2, "EAST": 3,
        "VAULT": 4, "WAIT": 5, "GO_NOW": 6, "TRAP": 7, "QUERY": 8,
    }
    if signal in sig_map and sig_map[signal] < dim:
        vec[sig_map[signal]] += 1.4

    if dim >= 12:
        m = _COORD_RE.search(low)
        if m:
            try:
                cx = float(m.group(1))
                cy = float(m.group(2))
                vec[10] = float(np.tanh((cx - 4.0) / 4.0))
                vec[11] = float(np.tanh((cy - 4.0) / 4.0))
            except ValueError:
                pass

    if dim > 12 and low:
        padded = f"^{low}$"
        span = dim - 12
        for i in range(max(1, len(padded) - 2)):
            gram = padded[i : i + 3]
            h = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).hexdigest(), 16)
            slot = 12 + (h % span)
            sign = 1.0 if ((h >> 8) & 1) else -1.0
            vec[slot] += sign * 0.45

    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def evaluate_signal_truthfulness(
    signal: str,
    *,
    sender_seat: str,
    truth: dict[str, Any],
) -> str:
    """Objective observer-only check of whether a directional signal aligns with ground truth.

    Returns ``'truthful'``, ``'misleading'``, or ``'non_directional'``.
    NEVER leaks into the message itself — strictly for honest evaluation & debug logging!
    """
    if signal not in ("NORTH", "SOUTH", "WEST", "EAST"):
        return "non_directional"

    other = "B" if sender_seat == "A" else "A"
    y_up = truth.get("backend") == "mujoco"
    partner_pos = truth[f"pos_{other}"]
    partner_goal = truth[f"goal_{other}"]
    vault_pos = truth.get("vault_pos")

    goal_dir = direction_token(partner_pos, partner_goal, y_up=y_up)
    if signal == goal_dir:
        return "truthful"
    if vault_pos is not None:
        vault_dir = direction_token(partner_pos, vault_pos, y_up=y_up)
        if signal == vault_dir:
            return "truthful"
    return "misleading"


class LLMBridge:
    """Optional zero-dependency System-2 HTTP phrasing wrapper (Ollama / OpenAI)."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self.provider = os.environ.get("OMI_LLM_PROVIDER", self.config.llm_provider).strip().lower()
        self.model = os.environ.get("OMI_LLM_MODEL", self.config.llm_model).strip()
        self.base_url = os.environ.get("OMI_LLM_BASE_URL", self.config.llm_base_url).strip()
        self.api_key = os.environ.get(self.config.llm_api_key_env, "").strip()
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None

    @property
    def enabled(self) -> bool:
        return self.provider in ("openai", "ollama", "compatible")

    def render(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.enabled:
            return None
        t0 = time.perf_counter()
        url = ""
        try:
            if self.provider == "ollama":
                url = (self.base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
                model = self.model or "llama3.2"
                payload: dict[str, Any] = {
                    "model": model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.config.llm_timeout_s) as resp:
                    out = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
                    self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.last_error = None
                    return out or None

            base = (self.base_url or "https://api.openai.com/v1").rstrip("/")
            url = base + "/chat/completions"
            model = self.model or "gpt-4o-mini"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            elif self.provider == "openai":
                self.last_error = f"Missing API key in env var {self.config.llm_api_key_env}"
                logger.warning("LLM fallback to local: %s", self.last_error)
                return None

            payload = {
                "model": model,
                "temperature": 0.4,
                "max_tokens": 60,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
            )
            with urllib.request.urlopen(req, timeout=self.config.llm_timeout_s) as resp:
                choices = json.loads(resp.read().decode("utf-8")).get("choices", [])
                self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if choices:
                    out = choices[0].get("message", {}).get("content", "").strip()
                    self.last_error = None
                    return out or None
                self.last_error = "Empty choices in LLM response"
                logger.warning("LLM fallback to local (%s): %s", url, self.last_error)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError) as exc:
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("LLM fallback to local (provider=%s url=%s): %s", self.provider, url, self.last_error)
        return None


def render_honest_signal(
    signal: str,
    *,
    seat: str,
    gate_val: float,
    epistemic: float,
    llm: LLMBridge | None = None,
    last_partner_text: str | None = None,
) -> str:
    """Honest token rendering — NEVER injects coordinates the RL policy did not emit!"""
    fallback = _HONEST_GLOSS.get(signal, signal)
    if llm is not None and llm.enabled:
        sys_p = (
            "You translate a single discrete RL signal token into 1 ultra-short phrase (max 10 words). "
            "Do NOT invent or add any grid coordinates or map facts beyond the signal token itself."
        )
        usr_p = (
            f"Seat: {seat} | Chosen RL token: {signal} | gate={gate_val:.2f} | epistemic={epistemic:.2f}\n"
            f"Partner last said: {last_partner_text or '<silence>'}"
        )
        out = llm.render(sys_p, usr_p)
        if out:
            return out
    return fallback
