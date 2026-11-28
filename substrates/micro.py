"""Ultra-fast (< 1 ms) transparent micro statistical World-Norm substrate for instant tests, offline CI & rapid MARL stress tests."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from substrates.base import MetabolicCost, WorldNormSubstrate
from substrates.http_api import hash_semantic_32d

# Minimal unlabeled natural-language continuation fragments (zero persona scripts; steered purely by z_act similarity!)
_NEUTRAL_FRAGMENTS: tuple[str, ...] = (
    "I hear that.",
    "Take your time.",
    "What shifted?",
    "Stay with that thought.",
    "That feels different from before.",
    "I am still here.",
    "Say more if you want.",
    "Let's pause and look closely.",
    "Something doesn't line up yet.",
    "Tell me what matters most right now.",
    "I noticed the quiet.",
    "We don't have to rush this.",
    "Where does that lead?",
    "That's clearer now.",
    "I'm uncertain too.",
    "Wait — hold on to that.",
)


class MicroStatisticalSubstrate(WorldNormSubstrate):
    """Zero-download transparent micro substrate with exact bigram log-probabilities & unlabeled latent selection."""

    def __init__(self, *, name: str = "micro", latent_dim: int = 32, seed: int = 7) -> None:
        self.name = name
        self.tier = "micro"
        self.model_id = "micro-bigram-32d"
        self.latent_dim = int(latent_dim)
        self.nominal_cost = 0.03
        self.rng = np.random.default_rng(seed)
        self._frag_embs = np.stack([hash_semantic_32d(f, self.latent_dim) for f in _NEUTRAL_FRAGMENTS], axis=0)
        # Fixed orthogonal map from 8d z_act -> 32d latent steering direction (plastic via distill_step!)
        raw = self.rng.standard_normal((self.latent_dim, 8)).astype(np.float32)
        q, _ = np.linalg.qr(raw)
        self.w_steer = q[:, :8].copy()

    def encode(self, text: str, context: list[dict[str, Any]] | None = None) -> np.ndarray:
        _ = context
        return hash_semantic_32d(text, self.latent_dim)

    def world_log_prob(self, text: str, context: list[dict[str, Any]]) -> tuple[float, np.ndarray, MetabolicCost]:
        t0 = time.perf_counter()
        emb = self.encode(text, context)
        toks = [w.strip(".,!?;:\"'") for w in (text or "").lower().split() if w.strip(".,!?;:\"'")]
        n_toks = max(1, len(toks))
        generic = {"ok", "okay", "k", "yes", "no", "yeah", "sure", "hi", "hey", "hello", "thanks", "lol"}

        # Check repetition against visible transcript c_k (kills echo-chamber code-word loops!)
        ctx_tokens: list[str] = []
        for tr in context[-6:]:
            ctx_tokens.extend(w.strip(".,!?;:\"'") for w in str(tr.get("text", "")).lower().split())
        ctx_set = set(ctx_tokens)
        overlap = sum(1 for w in toks if w in ctx_set) / float(n_toks)
        uniq = len(set(toks)) / float(n_toks)

        if n_toks <= 2 and all(w in generic for w in toks):
            mean_lp = -0.95
        elif overlap > 0.85 and len(ctx_tokens) >= 2:
            # Repeated verbatim phrase already predicted by visible transcript c_k -> low World Norm surprise!
            mean_lp = -1.10
        else:
            # High-entropy or novel specific content has lower P_world (higher surprise -log P_world)
            alpha_ratio = sum(1 for ch in text if ch.isalpha() or ch.isspace()) / max(1.0, float(len(text)))
            noise_boost = 1.6 * (1.0 - alpha_ratio)
            mean_lp = -(1.5 + 0.45 * math.log1p(n_toks) + 1.65 * uniq * (1.0 - 0.55 * overlap) + noise_boost)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        cost = MetabolicCost(substrate=self.name, latency_ms=dt_ms, tokens_in=n_toks, tokens_out=0, c_scalar=0.008)
        return float(mean_lp), emb, cost

    def generate(
        self,
        context: list[dict[str, Any]],
        z_act: np.ndarray,
        *,
        gate_val: float = 0.5,
        max_new_tokens: int = 48,
        scorer_fn: Callable[[str, np.ndarray], float] | None = None,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        _ = (gate_val, max_new_tokens)
        t0 = time.perf_counter()
        z = np.asarray(z_act, dtype=np.float32).reshape(-1)
        if z.size < 8:
            z = np.pad(z, (0, 8 - z.size))
        steer_dir = self.w_steer @ z[:8]
        sn = float(np.linalg.norm(steer_dir))
        if sn > 1e-6:
            steer_dir = steer_dir / sn

        # Combine context embedding + unlabeled steering direction to sample organically
        ctx_txt = " ".join(str(t.get("text", "")) for t in context[-3:])
        ctx_emb = self.encode(ctx_txt)
        query = 0.55 * ctx_emb + 0.45 * steer_dir
        scores = self._frag_embs @ query
        if scorer_fn is not None:
            for i, f in enumerate(_NEUTRAL_FRAGMENTS):
                scores[i] += 0.35 * float(scorer_fn(f, self._frag_embs[i]))
        temp = float(np.clip(0.45 + 0.25 * math.tanh(float(z[0])), 0.2, 1.0))
        logits = (scores - float(np.max(scores))) / temp
        probs = np.exp(logits)
        probs /= probs.sum()
        idx = int(self.rng.choice(len(_NEUTRAL_FRAGMENTS), p=probs))
        reply = _NEUTRAL_FRAGMENTS[idx]
        emb = self._frag_embs[idx].copy()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        cost = MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=max(1, len(ctx_txt.split())),
            tokens_out=max(1, len(reply.split())),
            c_scalar=0.03,
        )
        return reply, emb, {"mode": "micro_latent_steered", "steer_norm": round(sn, 4)}, cost

    def distill_step(self, z_act: np.ndarray, target_emb: np.ndarray, lr: float = 0.02) -> float:
        z = np.asarray(z_act[:8], dtype=np.float32)
        zn2 = float(np.dot(z, z))
        if zn2 < 1e-4:
            return 0.0
        err = np.asarray(target_emb[: self.latent_dim], dtype=np.float32) - (self.w_steer @ z)
        self.w_steer = self.w_steer + (float(lr) / (1.0 + zn2)) * np.outer(err, z)
        return float(np.linalg.norm(err))
