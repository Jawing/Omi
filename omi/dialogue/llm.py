"""Zero-dependency optional LLM client (Ollama / OpenAI / compatible HTTP APIs).

Defaults cleanly to ``local`` mode with zero API keys required. When configured via
CLI flags or environment variables (``OMI_LLM_PROVIDER``, ``OMI_LLM_MODEL``,
``OMI_LLM_BASE_URL``), routes reflective phrasing through the chosen LLM and logs
any fallback reason cleanly instead of failing silently.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
import urllib.error
import urllib.request

from omi.config import DialogueConfig
from omi.debug import get_logger

logger = get_logger("dialogue.llm")


class LLMAdapter:
    """Minimal stdlib HTTP wrapper for optional LLM-backed dialogue phrasing."""

    def __init__(self, config: DialogueConfig | None = None) -> None:
        self.config = config or DialogueConfig()
        self.provider = os.environ.get("OMI_LLM_PROVIDER", self.config.llm_provider).strip().lower()
        self.model = os.environ.get("OMI_LLM_MODEL", self.config.llm_model).strip()
        self.base_url = os.environ.get("OMI_LLM_BASE_URL", self.config.llm_base_url).strip()
        self.api_key = os.environ.get(self.config.llm_api_key_env, "").strip()
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None

    @property
    def enabled(self) -> bool:
        return self.provider in ("openai", "ollama", "compatible")

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        """Return LLM text or ``None`` (logging why) to fall back to the local engine."""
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
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.config.llm_timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    content = data.get("message", {}).get("content", "").strip()
                    self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.last_error = None
                    logger.debug("LLM ok provider=%s model=%s latency_ms=%.1f", self.provider, model, self.last_latency_ms)
                    return content or None

            # OpenAI or OpenAI-compatible endpoint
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
                "max_tokens": 140,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.llm_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices", [])
                self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if choices:
                    content = choices[0].get("message", {}).get("content", "").strip()
                    self.last_error = None
                    logger.debug("LLM ok provider=%s model=%s latency_ms=%.1f", self.provider, model, self.last_latency_ms)
                    return content or None
                self.last_error = "Empty choices in LLM response"
                logger.warning("LLM fallback to local (%s %s): %s", self.provider, url, self.last_error)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError) as exc:
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "LLM fallback to local (provider=%s model=%s url=%s latency_ms=%.1f): %s",
                self.provider,
                model,
                url,
                self.last_latency_ms,
                self.last_error,
            )
            return None
        return None
