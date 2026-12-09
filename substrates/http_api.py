"""HTTP API substrate for Ollama, OpenAI-compatible, Gemini, and Anthropic endpoints.

Runs remote generation without persona system prompts alongside local empirical token-level scoring.
Weight-level adaptation (Q_omi = P_world + Delta_psi) requires local open weights via HFOpenSubstrate.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any
import urllib.request

import numpy as np

from substrates.base import MetabolicCost, TurnScore, WorldNormSubstrate


def hash_semantic_vec(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic bag-of-word + bigram + char-trigram projection into unit-norm vector (zero external API)."""
    vec = np.zeros(int(dim), dtype=np.float32)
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
        idx = int.from_bytes(h[:4], "little") % int(dim)
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * wt
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def empirical_world_token_lps(text: str, context: list[dict[str, Any]]) -> tuple[list[str], list[float]]:
    """Per-token context-conditioned empirical World Norm log-probabilities log P_world(w_t | c_k, w_<t).

    Zero hardcoded word lists! Spamming any repeated utterance ("l", "ok", "123") drives P_world -> 0.995
    so -log P_world -> 0 automatically.
    """
    norm_txt = " ".join((text or "").lower().strip().split())
    if not norm_txt:
        return [], []
    toks = [w.strip(".,!?;:\"'()[]{}") for w in norm_txt.split() if w.strip(".,!?;:\"'()[]{}")]
    if not toks:
        toks = [norm_txt]

    recent = context[-12:] if context else []
    recent_norm = [
        " ".join(str(tr.get("text", "")).lower().strip().split())
        for tr in recent
        if str(tr.get("text", "")).strip()
    ]

    exact_repeats = sum(1 for r in recent_norm if r == norm_txt)
    if exact_repeats > 0:
        p_rep = float(exact_repeats) / (float(exact_repeats) + 0.5)
        tail_same = 0
        for r in reversed(recent_norm):
            if r == norm_txt:
                tail_same += 1
            else:
                break
        if tail_same >= 2:
            p_rep = max(p_rep, float(tail_same + 1) / (float(tail_same) + 1.15))
        lp_rep = float(math.log(min(0.995, max(1e-4, p_rep))))
        return toks, [lp_rep for _ in toks]

    unigram_counts: dict[str, int] = {}
    bigram_counts: dict[tuple[str, str], int] = {}
    total_ctx_toks = 0
    for r in recent_norm:
        rtoks = [w.strip(".,!?;:\"'()[]{}") for w in r.split() if w.strip(".,!?;:\"'()[]{}")]
        for idx, w in enumerate(rtoks):
            unigram_counts[w] = unigram_counts.get(w, 0) + 1
            total_ctx_toks += 1
            if idx + 1 < len(rtoks):
                bg = (w, rtoks[idx + 1])
                bigram_counts[bg] = bigram_counts.get(bg, 0) + 1

    n_toks = len(toks)
    uniq_ratio = float(len(set(toks))) / float(max(1, n_toks))
    mean_word_len = float(sum(len(w) for w in toks)) / float(max(1, n_toks))
    char_counts: dict[str, int] = {}
    for ch in norm_txt:
        char_counts[ch] = char_counts.get(ch, 0) + 1
    n_ch = float(len(norm_txt))
    char_ent = -sum((c / n_ch) * math.log(c / n_ch) for c in char_counts.values())

    prior_vocab = 2.0 + 4.0 * max(0.0, mean_word_len - 1.5) * (0.4 + 0.6 * uniq_ratio)
    complexity_scale = min(1.0, (char_ent / 1.4) * (0.35 + 0.65 * uniq_ratio))
    if n_toks == 1 and len(toks[0]) <= 2:
        complexity_scale *= 0.45
    scale = max(0.05, complexity_scale)

    token_lps: list[float] = []
    for i, w in enumerate(toks):
        c_w = unigram_counts.get(w, 0)
        p_uni = (c_w + 0.35) / (total_ctx_toks + prior_vocab)
        if i > 0:
            prev_w = toks[i - 1]
            c_prev = unigram_counts.get(prev_w, 0)
            c_bg = bigram_counts.get((prev_w, w), 0)
            p_bi = (c_bg + 0.5 * p_uni) / (c_prev + 0.5)
            p_tok = 0.6 * p_bi + 0.4 * p_uni
        else:
            p_tok = p_uni
        token_lps.append(float(math.log(max(1e-5, min(0.99, p_tok))) * scale))
    return toks, token_lps


def empirical_world_log_prob(text: str, context: list[dict[str, Any]]) -> float:
    """Mean empirical context-conditioned World Norm log-probability log P_world(x_k | c_k)."""
    _, lps = empirical_world_token_lps(text, context)
    return float(sum(lps) / len(lps)) if lps else 0.0


class HTTPSubstrate(WorldNormSubstrate):
    """Pluggable black-box HTTP proxy substrate (Ollama / OpenAI / Gemini / Anthropic), zero persona prompts."""

    def __init__(
        self,
        *,
        name: str = "ollama",
        provider: str = "ollama",
        model_id: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        api_key: str = "",
        hidden_dim: int = 64,
        timeout_sec: float = 25.0,
    ) -> None:
        self.name = name
        self.tier = "blackbox"
        self.provider = provider.strip().lower()
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._hidden_size = int(hidden_dim)
        self.timeout_sec = float(timeout_sec)
        self.nominal_cost = 0.25 if self.provider == "ollama" else 0.50

        from substrates.micro import MicroStatisticalSubstrate

        self._proxy_scorer = MicroStatisticalSubstrate(
            name=f"{name}_proxy", model_id=f"proxy:{model_id}", hidden_dim=self._hidden_size
        )

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    def score_turn(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
        sender: str = "You",
    ) -> TurnScore:
        ts = self._proxy_scorer.score_turn(
            text,
            context,
            dt_peer_sec=dt_peer_sec,
            dt_omi_sec=dt_omi_sec,
            node_id=node_id,
            retrieved_memories=retrieved_memories,
            sender=sender,
        )
        ts.cost.substrate = self.name
        return ts

    def learn_read_step(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        steps: int = 1,
        ema_dt_sec: float | None = None,
        sender: str = "You",
    ) -> dict[str, float]:
        return self._proxy_scorer.learn_read_step(
            text,
            context,
            dt_peer_sec=dt_peer_sec,
            dt_omi_sec=dt_omi_sec,
            node_id=node_id,
            steps=steps,
            ema_dt_sec=ema_dt_sec,
            sender=sender,
        )

    def encode_context(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
    ) -> np.ndarray:
        return self._proxy_scorer.encode_context(
            context,
            dt_peer_sec=dt_peer_sec,
            dt_omi_sec=dt_omi_sec,
            node_id=node_id,
            retrieved_memories=retrieved_memories,
        )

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
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        max_new_tokens: int = 64,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        _ = (dt_peer_sec, dt_omi_sec, node_id)
        t0 = time.perf_counter()
        messages: list[dict[str, str]] = []
        if retrieved_memories:
            mem_block = "\n".join(m.strip() for m in retrieved_memories if m and m.strip())
            if mem_block:
                messages.append({"role": "user", "content": mem_block})
        for turn in context[-12:]:
            sender = str(turn.get("sender", "You")).strip() or "You"
            role = "assistant" if sender == "omi" else "user"
            txt = str(turn.get("text", "")).strip()
            if not txt:
                continue
            content = txt if sender in ("omi", "You", "User") else f"[{sender}]: {txt}"
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] += "\n" + content
            else:
                messages.append({"role": role, "content": content})
        if not messages:
            messages = [{"role": "user", "content": "..."}]

        txt, tin, tout = self._call_once(messages, temp=0.80, top_p=0.92, max_tokens=max(8, int(max_new_tokens)))
        reply = txt.strip()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cost_usd = 0.0 if self.provider == "ollama" else ((tin * 0.15 + tout * 0.60) / 1e6)
        c_scalar = 0.00012 * float(tin) + 0.0012 * float(tout) + 0.0005 * (dt_ms / 1000.0) + 10.0 * cost_usd
        cost = MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=tin,
            tokens_out=tout,
            cost_usd=cost_usd,
            c_scalar=float(max(0.005, c_scalar)),
        )
        h_ctx = hash_semantic_vec(reply, self._hidden_size)
        meta = {"mode": "proxy_http_zero_persona", "provider": self.provider, "model_id": self.model_id}
        return reply, h_ctx, meta, cost

    def adapter_compatibility(self, node_a: str, node_b: str) -> float:
        return self._proxy_scorer.adapter_compatibility(node_a, node_b)

    def adapter_stats(self, node_id: str = "default") -> dict[str, float]:
        return self._proxy_scorer.adapter_stats(node_id)

    def reset_adapter(self, node_id: str = "default") -> None:
        self._proxy_scorer.reset_adapter(node_id)

    def export_adapter(self, node_id: str = "default") -> dict[str, Any]:
        return self._proxy_scorer.export_adapter(node_id)

    def load_adapter(self, node_id: str, state: dict[str, Any]) -> bool:
        return self._proxy_scorer.load_adapter(node_id, state)
