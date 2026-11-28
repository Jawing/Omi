"""Zero-dependency HTTP World Norm Substrate for Ollama, OpenAI-compatible, Gemini & Anthropic APIs.

Strict Tier-1 Honesty Rule:
  - ZERO hidden persona adjectives or character scripts injected into prompts.
  - Unlabeled z_act maps strictly to physical substrate parameters (temperature, top_p, max_tokens, memory gate)
    PLUS Best-of-K latent selection (sampling K raw World Norm continuations and letting Omi's RL core select!).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np

from substrates.base import MetabolicCost, WorldNormSubstrate


def hash_semantic_32d(text: str, latent_dim: int = 32) -> np.ndarray:
    """Deterministic bag-of-word + char-trigram random projection into unit-norm 32d vector (zero external API needed)."""
    vec = np.zeros(latent_dim, dtype=np.float32)
    low = (text or "").lower().strip()
    if not low:
        return vec
    tokens = [w for w in low.replace("\n", " ").split(" ") if w]
    feats: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in tokens]
    for i in range(len(tokens) - 1):
        feats.append((f"b:{tokens[i]}_{tokens[i+1]}", 0.7))
    padded = f" {low[:240]} "
    for i in range(max(0, len(padded) - 2)):
        feats.append((f"c:{padded[i:i+3]}", 0.25))
    for feat, wt in feats:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % latent_dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * wt
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


class HTTPSubstrate(WorldNormSubstrate):
    """Pluggable black-box HTTP substrate (Ollama / OpenAI / Gemini / Anthropic) with strict Tier-1 Best-of-K selection."""

    def __init__(
        self,
        *,
        name: str = "ollama",
        provider: str = "ollama",  # "ollama" | "openai" | "gemini" | "anthropic"
        model_id: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        api_key: str = "",
        latent_dim: int = 32,
        best_of_k: int = 3,
        timeout_sec: float = 25.0,
    ) -> None:
        self.name = name
        self.tier = "blackbox"
        self.provider = provider.strip().lower()
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.latent_dim = int(latent_dim)
        self.best_of_k = max(1, int(best_of_k))
        self.timeout_sec = float(timeout_sec)
        self.nominal_cost = 0.28 if self.provider == "ollama" else 0.55

    def encode(self, text: str, context: list[dict[str, Any]] | None = None) -> np.ndarray:
        _ = context
        return hash_semantic_32d(text, self.latent_dim)

    def world_log_prob(self, text: str, context: list[dict[str, Any]]) -> tuple[float, np.ndarray, MetabolicCost]:
        """Surrogate World Norm surprise for black-box APIs (honestly labeled surrogate — closed APIs hide prompt logprobs)."""
        t0 = time.perf_counter()
        emb = self.encode(text, context)
        toks = [w for w in (text or "").lower().split() if w]
        n_toks = max(1, len(toks))
        uniq_ratio = len(set(toks)) / float(n_toks)
        # Surrogate: short generic acknowledgments have high world-norm probability (~ -1.1), rich specific phrasing has higher entropy (~ -3.5..-5.5)
        generic = {"ok", "okay", "k", "yes", "no", "yeah", "sure", "thanks", "hi", "hey", "hello", "cool", "nice"}
        if n_toks <= 2 and all(w.strip(".,!?") in generic for w in toks):
            mean_lp = -1.05
        else:
            len_term = min(2.2, 0.42 * math.log1p(n_toks))
            # Compare novelty against recent visible context
            ctx_words = set()
            for tr in context[-6:]:
                ctx_words.update(str(tr.get("text", "")).lower().split())
            novel = sum(1 for w in toks if w not in ctx_words) / float(n_toks)
            mean_lp = -(1.4 + len_term + 1.5 * uniq_ratio * (0.4 + 0.6 * novel))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cost = MetabolicCost(substrate=self.name, latency_ms=dt_ms, tokens_in=n_toks, tokens_out=0, c_scalar=0.01)
        return float(mean_lp), emb, cost

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _call_once(self, messages: list[dict[str, str]], temp: float, top_p: float, max_tokens: int) -> tuple[str, int, int]:
        if self.provider == "ollama":
            url = f"{self.base_url}/api/chat"
            data = self._post_json(
                url,
                {
                    "model": self.model_id,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": temp, "top_p": top_p, "num_predict": max_tokens},
                },
                {},
            )
            txt = str((data.get("message") or {}).get("content", "")).strip()
            return txt, int(data.get("prompt_eval_count", 20)), int(data.get("eval_count", max(1, len(txt.split()))))

        if self.provider == "anthropic":
            url = self.base_url or "https://api.anthropic.com/v1/messages"
            data = self._post_json(
                url,
                {
                    "model": self.model_id or "claude-3-5-haiku-latest",
                    "max_tokens": max_tokens,
                    "temperature": min(1.0, temp),
                    "messages": messages,
                },
                {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            )
            parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
            txt = " ".join(parts).strip()
            u = data.get("usage") or {}
            return txt, int(u.get("input_tokens", 20)), int(u.get("output_tokens", max(1, len(txt.split()))))

        if self.provider == "gemini":
            model = self.model_id or "gemini-2.0-flash"
            base = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
            url = f"{base}/models/{model}:generateContent?key={self.api_key}"
            contents = [
                {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in messages
            ]
            data = self._post_json(
                url,
                {
                    "contents": contents,
                    "generationConfig": {"temperature": temp, "topP": top_p, "maxOutputTokens": max_tokens},
                },
                {},
            )
            cands = data.get("candidates") or []
            parts = (((cands[0].get("content") or {}).get("parts")) or []) if cands else []
            txt = " ".join(str(p.get("text", "")) for p in parts).strip()
            um = data.get("usageMetadata") or {}
            return txt, int(um.get("promptTokenCount", 20)), int(um.get("candidatesTokenCount", max(1, len(txt.split()))))

        # Default: OpenAI-compatible (/v1/chat/completions)
        url = self.base_url or "https://api.openai.com/v1/chat/completions"
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = self._post_json(
            url,
            {
                "model": self.model_id or "gpt-4o-mini",
                "messages": messages,
                "temperature": temp,
                "top_p": top_p,
                "max_tokens": max_tokens,
            },
            headers,
        )
        choices = data.get("choices") or []
        txt = str(((choices[0].get("message") or {}).get("content", "")) if choices else "").strip()
        u = data.get("usage") or {}
        return txt, int(u.get("prompt_tokens", 20)), int(u.get("completion_tokens", max(1, len(txt.split()))))

    def generate(
        self,
        context: list[dict[str, Any]],
        z_act: np.ndarray,
        *,
        gate_val: float = 0.5,
        max_new_tokens: int = 48,
        scorer_fn: Callable[[str, np.ndarray], float] | None = None,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        t0 = time.perf_counter()
        z = np.asarray(z_act, dtype=np.float32).reshape(-1)
        z0 = float(z[0]) if z.size > 0 else 0.0
        z1 = float(z[1]) if z.size > 1 else 0.0
        z2 = float(z[2]) if z.size > 2 else 0.0

        # Strict Tier-1 substrate mapping (ZERO persona prompts!)
        temp = float(np.clip(0.85 + 0.35 * math.tanh(z0), 0.35, 1.45))
        top_p = float(np.clip(0.90 + 0.08 * math.tanh(z1), 0.72, 0.99))
        tok_cap = int(np.clip(round(max_new_tokens * (0.55 + 0.45 * (0.5 + 0.5 * math.tanh(z2)))), 12, max_new_tokens))

        k_keep = max(2, int(round(2 + float(np.clip(gate_val, 0.0, 1.0)) * max(1, len(context) - 2))))
        used_ctx = context[-k_keep:] if context else []
        messages: list[dict[str, str]] = []
        for turn in used_ctx:
            role = "assistant" if turn.get("sender") == "omi" else "user"
            txt = str(turn.get("text", "")).strip()
            if txt:
                messages.append({"role": role, "content": txt})
        if not messages:
            messages = [{"role": "user", "content": "..."}]

        k_samples = self.best_of_k if scorer_fn is not None else 1
        candidates: list[tuple[str, np.ndarray, float]] = []
        tot_in, tot_out = 0, 0
        for _ in range(k_samples):
            txt, ni, no = self._call_once(messages, temp, top_p, tok_cap)
            tot_in += ni
            tot_out += no
            if not txt:
                txt = "..."
            emb = self.encode(txt, used_ctx)
            sc = float(scorer_fn(txt, emb)) if scorer_fn is not None else 0.0
            candidates.append((txt, emb, sc))

        best_txt, best_emb, best_sc = max(candidates, key=lambda c: c[2])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        usd = (0.0 if self.provider == "ollama" else (tot_in * 0.15e-6 + tot_out * 0.60e-6))
        c_scalar = (0.18 if self.provider == "ollama" else 0.38) * k_samples + 0.002 * tot_out + 0.00005 * dt_ms
        cost = MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=tot_in,
            tokens_out=tot_out,
            flops_m=0.0,
            cost_usd=usd,
            c_scalar=float(c_scalar),
        )
        meta = {
            "mode": "blackbox_tier1_best_of_k",
            "provider": self.provider,
            "k_samples": k_samples,
            "selected_score": round(best_sc, 4),
            "temperature": round(temp, 3),
            "top_p": round(top_p, 3),
            "context_turns": len(used_ctx),
        }
        return best_txt, best_emb, meta, cost
