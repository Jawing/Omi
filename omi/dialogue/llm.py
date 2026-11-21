"""Zero-dependency optional LLM client (Ollama / OpenAI / compatible HTTP APIs).

Defaults cleanly to ``local`` mode with zero API keys required. When configured via
CLI flags or environment variables (``OMI_LLM_PROVIDER``, ``OMI_LLM_MODEL``,
``OMI_LLM_BASE_URL``), routes reflective phrasing through the chosen LLM and falls
back gracefully to the local engine on any network or auth error.
"""

from __future__ import annotations

import json
import os
from typing import Any
import urllib.error
import urllib.request

from omi.config import DialogueConfig


class LLMAdapter:
    """Minimal stdlib HTTP wrapper for optional LLM-backed dialogue phrasing."""

    def __init__(self, config: DialogueConfig | None = None) -> None:
        self.config = config or DialogueConfig()
        self.provider = os.environ.get("OMI_LLM_PROVIDER", self.config.llm_provider).strip().lower()
        self.model = os.environ.get("OMI_LLM_MODEL", self.config.llm_model).strip()
        self.base_url = os.environ.get("OMI_LLM_BASE_URL", self.config.llm_base_url).strip()
        self.api_key = os.environ.get(self.config.llm_api_key_env, "").strip()

    @property
    def enabled(self) -> bool:
        return self.provider in ("openai", "ollama", "compatible")

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        """Return LLM text or ``None`` to fall back to the local reflective engine."""
        if not self.enabled:
            return None

        try:
            if self.provider == "ollama":
                url = (self.base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
                payload: dict[str, Any] = {
                    "model": self.model or "llama3.2",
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
                    return content or None

            # OpenAI or OpenAI-compatible endpoint
            base = (self.base_url or "https://api.openai.com/v1").rstrip("/")
            url = base + "/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            elif self.provider == "openai":
                return None

            payload = {
                "model": self.model or "gpt-4o-mini",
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
                if choices:
                    content = choices[0].get("message", {}).get("content", "").strip()
                    return content or None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError):
            return None
        return None
