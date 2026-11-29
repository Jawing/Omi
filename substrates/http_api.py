"""Zero-dependency HTTP World Norm Substrate for Ollama, OpenAI-compatible, Gemini & Anthropic APIs.

Strict Tier-1 Honesty Rule:
  - ZERO hidden persona adjectives or character scripts injected into prompts.
  - ZERO hardcoded English word blacklists: surrogate world_log_prob uses pure online empirical
    context-conditioned unigram/bigram surprisal so ANY repeated message ("l", "ok", "123")
    naturally converges to -log P_world -> 0.
  - Unlabeled z_act maps strictly to physical sampling controls + Best-of-K latent selection.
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


def empirical_world_log_prob(text: str, context: list[dict[str, Any]]) -> float:
    """Pure context-conditioned empirical World Norm log-probability log P_world(x_k | c_k).

    Zero hardcoded word lists! Combines:
      1. Exact/near-exact utterance repetition predictor over visible recent context c_k
         (spamming "l", "l", "l" drives P_world(x_k | c_k) -> 1 => -log P_world -> 0.0!).
      2. Online Laplace-smoothed unigram + bigram model over visible context tokens + character entropy
         (short low-complexity tokens have higher world probability; novel structured sentences have higher surprisal).
    """
    norm_txt = " ".join((text or "").lower().strip().split())
    if not norm_txt:
        return 0.0
    toks = [w.strip(".,!?;:\"'()[]{}") for w in norm_txt.split() if w.strip(".,!?;:\"'()[]{}")]
    if not toks:
        toks = [norm_txt]

    recent = context[-12:] if context else []
    recent_norm = [" ".join(str(tr.get("text", "")).lower().strip().split()) for tr in recent if str(tr.get("text", "")).strip()]

    # 1. Exact utterance repetition check in visible transcript c_k (closes single-token "l" spam completely!)
    exact_repeats = sum(1 for r in recent_norm if r == norm_txt)
    if exact_repeats > 0:
        # Bayesian Dirichlet-multinomial predictive prob of repeating an already-seen utterance:
        # 1 repeat -> p ~ 0.67 (-lp ~ 0.40), 2 repeats -> p ~ 0.80 (-lp ~ 0.22), 5+ -> -lp < 0.09
        p_rep = float(exact_repeats) / (float(exact_repeats) + 0.5)
        # If the last 2+ messages are ALL identical, conditional repeat probability approaches 1.0
        tail_same = 0
        for r in reversed(recent_norm):
            if r == norm_txt:
                tail_same += 1
            else:
                break
        if tail_same >= 2:
            p_rep = max(p_rep, float(tail_same + 1) / (float(tail_same) + 1.15))
        return float(math.log(min(0.995, max(1e-4, p_rep))))

    # 2. Online context-conditioned unigram + bigram probability (zero hardcoded dictionaries!)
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

    # Vocabulary prior mass scales smoothly with message lexical specificity (word length & character diversity)
    n_toks = len(toks)
    uniq_toks = len(set(toks))
    uniq_ratio = float(uniq_toks) / float(max(1, n_toks))
    mean_word_len = float(sum(len(w) for w in toks)) / float(max(1, n_toks))
    # Character-level entropy within the message (repetitive chars like "llllll" have H_char = 0!)
    char_counts: dict[str, int] = {}
    for ch in norm_txt:
        char_counts[ch] = char_counts.get(ch, 0) + 1
    n_ch = float(len(norm_txt))
    char_ent = -sum((c / n_ch) * math.log(c / n_ch) for c in char_counts.values())

    # Prior vocabulary mass per token: short 1-2 char tokens live in a tiny symbol space; rich multi-char words live in a larger space
    prior_vocab = 2.0 + 4.0 * max(0.0, mean_word_len - 1.5) * (0.4 + 0.6 * uniq_ratio)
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
        token_lps.append(math.log(max(1e-5, min(0.99, p_tok))))

    mean_tok_lp = float(sum(token_lps) / max(1, len(token_lps)))
    # Combine per-token surprisal with internal structural complexity (utterances with char_ent -> 0 like "lll" have near-zero surprisal)
    complexity_scale = min(1.0, (char_ent / 1.4) * (0.35 + 0.65 * uniq_ratio))
    if n_toks == 1 and len(toks[0]) <= 2:
        complexity_scale *= 0.45
    return float(mean_tok_lp * max(0.05, complexity_scale))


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
        """Pure empirical context-conditioned World Norm surprise for black-box APIs (zero hardcoded word lists)."""
        t0 = time.perf_counter()
        emb = self.encode(text, context)
        mean_lp = empirical_world_log_prob(text, context)
        n_toks = max(1, len((text or "").split()))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Pure measured token + wall-clock compute cost (zero additive magic offset)
        c_scalar = 0.0004 * n_toks + 0.001 * (dt_ms / 1000.0)
        cost = MetabolicCost(substrate=self.name, latency_ms=dt_ms, tokens_in=n_toks, tokens_out=0, c_scalar=max(1e-4, c_scalar))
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
        max_new_tokens: int = 48,
        scorer_fn: Callable[[str, np.ndarray], float] | None = None,
        node_id: str = "default",
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        _ = node_id
        t0 = time.perf_counter()
        z = np.asarray(z_act, dtype=np.float32).reshape(-1)
        z0 = float(z[0]) if z.size > 0 else 0.0
        z1 = float(z[1]) if z.size > 1 else 0.0
        z2 = float(z[2]) if z.size > 2 else 0.0

        # Strict Tier-1 substrate mapping (ZERO persona prompts!)
        temp = float(np.clip(0.85 + 0.35 * math.tanh(z0), 0.35, 1.45))
        top_p = float(np.clip(0.90 + 0.08 * math.tanh(z1), 0.72, 0.99))
        tok_cap = int(np.clip(round(max_new_tokens * (0.55 + 0.45 * (0.5 + 0.5 * math.tanh(z2)))), 12, max_new_tokens))

        used_ctx = list(context) if context else []
        messages: list[dict[str, str]] = []
        for turn in used_ctx:
            sender = str(turn.get("sender", "You")).strip() or "You"
            role = "assistant" if sender == "omi" else "user"
            txt = str(turn.get("text", "")).strip()
            if not txt:
                continue
            content = txt if sender in ("omi", "You", "User") else f"[{sender}]: {txt}"
            messages.append({"role": role, "content": content})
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
        usd = 0.0 if self.provider == "ollama" else (tot_in * 0.15e-6 + tot_out * 0.60e-6)
        # Pure measured token + latency cost proportional to real compute/API usage (zero flat additive hack)
        tok_weight = 0.002 if self.provider == "ollama" else 0.0045
        c_scalar = tok_weight * (tot_in + 3.0 * tot_out) + 0.05 * (dt_ms / 1000.0)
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
