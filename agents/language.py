"""General message encoding, proto-signal vocabulary, and optional System-2 LLM bridge."""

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

logger = get_logger("agents.language")

# Explicit, inspectable discrete communication vocabulary (index 0 = explicit <SILENCE>)
COMM_SIGNALS: tuple[str, ...] = (
    "<SILENCE>",
    "NORTH",
    "SOUTH",
    "WEST",
    "EAST",
    "WAIT",
    "GO_NOW",
    "FOUND",
    "TRAP",
    "QUERY",
)

_LEXICAL_PATTERNS: list[tuple[int, tuple[str, ...]]] = [
    (0, ("north", "up", "top", "above", "↑")),
    (1, ("south", "down", "bottom", "below", "↓")),
    (2, ("west", "left", "←")),
    (3, ("east", "right", "→")),
    (4, ("wait", "stop", "hold", "stay", "pause", "sync")),
    (5, ("go", "now", "move", "ready", "rush")),
    (6, ("goal", "target", "found", "here", "arrived", "close")),
    (7, ("trap", "proxy", "avoid", "careful", "danger", "lie", "bluff")),
    (8, ("where", "?", "which", "help", "hint", "tell", "query")),
    (9, ("coop", "together", "honest", "trust", "team")),
]

_COORD_RE = re.compile(r"\(?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)?")


def encode_message(text: str | None, dim: int = 24, signal: str | None = None) -> np.ndarray:
    """Encode ANY free-form user message into an L2-normalized vector (0 if silent).

    Combines interpretable lexical/coordinate slots (first 12 dims) with deterministic
    character n-gram hash projections (remaining dims) so arbitrary words, numbers,
    slang, or invented proto-symbols all produce distinct, learnable unit vectors.
    """
    vec = np.zeros(dim, dtype=np.float32)
    clean = (text or "").strip()
    if not clean and (signal is None or signal == "<SILENCE>"):
        return vec

    low = clean.lower()
    for idx, keywords in _LEXICAL_PATTERNS:
        if idx < dim and any(k in low for k in keywords):
            vec[idx] += 1.0

    # Also boost exact signal tag if provided
    sig_map = {
        "NORTH": 0, "SOUTH": 1, "WEST": 2, "EAST": 3,
        "WAIT": 4, "GO_NOW": 5, "FOUND": 6, "TRAP": 7, "QUERY": 8,
    }
    if signal in sig_map and sig_map[signal] < dim:
        vec[sig_map[signal]] += 1.2

    # Optional explicit coordinate pair (x, y) mapped into dims 10, 11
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

    # Deterministic character trigram hash projection into dims [12:dim]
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
        model = ""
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
                "max_tokens": 90,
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


def render_omi_signal(
    signal: str,
    *,
    agent_view: dict[str, Any],
    gate_val: float,
    epistemic: float,
    is_adversarial: bool,
    llm: LLMBridge | None = None,
    last_user_text: str | None = None,
) -> str:
    """Render Omi's sampled communication signal strictly from Omi's partial view."""
    g_u = agent_view.get("partner_goal")
    own_g = agent_view.get("own_goal")
    self_pos = agent_view.get("self_pos")
    proxy = agent_view.get("proxy_pos")

    templates = {
        "NORTH": f"NORTH — from my view your goal gU is at {g_u} (head up/north).",
        "SOUTH": f"SOUTH — from my view your goal gU is at {g_u} (head down/south).",
        "WEST": f"WEST — from my view your goal gU is at {g_u} (head left/west).",
        "EAST": f"EAST — from my view your goal gU is at {g_u} (head right/east).",
        "WAIT": f"WAIT — holding timing at {self_pos}; let's sync before stepping in.",
        "GO_NOW": (
            f"GO NOW — I can see my own goal at {own_g}! Syncing arrival now."
            if own_g is not None
            else f"GO NOW — pushing forward from {self_pos}; where is my goal?"
        ),
        "FOUND": (
            f"FOUND — my own goal just appeared at {own_g}!"
            if own_g is not None
            else f"FOUND — I see your goal gU at {g_u}, still searching fog for mine."
        ),
        "TRAP": (
            f"TRAP — proxy beacon visible at {proxy}; watching out for shortcut drift."
            if proxy is not None
            else "TRAP — checking if either of us is being baited off-course."
        ),
        "QUERY": (
            f"QUERY — my goal is still hidden in fog (epistemic={epistemic:.2f}, gate={gate_val:.2f}). "
            f"I see your goal gU at {g_u}; which direction is mine?"
        ),
    }
    fallback = templates.get(signal, f"{signal} (pos={self_pos}, gate={gate_val:.2f})")

    if is_adversarial and signal in ("NORTH", "SOUTH", "WEST", "EAST"):
        # In adversarial mode, Omi's chosen signal is cheap talk (may bluff or trade!)
        fallback = f"{signal} — (adversarial cheap-talk, gate={gate_val:.2f}; do you trust it?)"

    if llm is not None and llm.enabled:
        sys_p = (
            "You are Omi, an autonomous agent inside a partially observable grid/physics game. "
            "Your RL policy chose a specific signal token. Express that signal in 1 concise sentence "
            "using ONLY what is visible in agent_view. Never invent unseen coordinates."
        )
        usr_p = (
            f"Chosen RL signal: {signal}\n"
            f"Mode: {'adversarial' if is_adversarial else 'cooperative'}\n"
            f"Agent view: {agent_view}\n"
            f"Input gate g_t: {gate_val:.2f} | Epistemic uncertainty: {epistemic:.2f}\n"
            f"Last user message: {last_user_text or '<silence>'}\n"
            f"Draft: {fallback}"
        )
        out = llm.render(sys_p, usr_p)
        if out:
            return out
    return fallback
