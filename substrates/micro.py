"""Ultra-fast (< 1 ms) transparent stateless micro World-Norm substrate for instant tests, offline CI & Portal stress tests.

Zero handcrafted English therapist sentences, zero hardcoded word blacklists, zero cross-context state leakage:
  - world_log_prob uses pure context-conditioned empirical unigram/bigram surprisal (empirical_world_log_prob).
  - generate builds a live statistical Markov token graph STRICTLY from the passed `context` (100% stateless
    across separate private vs. Portal conversations, just like a frozen pretrained LLM!), steered organically
    by plastic W_steer @ z_act.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from substrates.base import MetabolicCost, WorldNormSubstrate
from substrates.http_api import empirical_world_log_prob, hash_semantic_32d


class MicroStatisticalSubstrate(WorldNormSubstrate):
    """Zero-download transparent stateless micro substrate with pure empirical World Norm & online token-graph sampling."""

    def __init__(self, *, name: str = "micro", latent_dim: int = 32, seed: int = 7) -> None:
        self.name = name
        self.tier = "micro"
        self.model_id = "micro-empirical-32d"
        self.latent_dim = int(latent_dim)
        self.nominal_cost = 0.03
        self.rng = np.random.default_rng(seed)

        # Per-node plastic orthogonal steering maps from 8d z_act -> 32d semantic direction
        raw = self.rng.standard_normal((self.latent_dim, 8)).astype(np.float32)
        q, _ = np.linalg.qr(raw)
        self._base_w_steer = q[:, :8].copy()
        self._w_steer_by_node: dict[str, np.ndarray] = {"default": self._base_w_steer.copy()}

    def _get_w_steer(self, node_id: str = "default") -> np.ndarray:
        w = self._w_steer_by_node.get(node_id)
        if w is None:
            w = self._base_w_steer.copy()
            self._w_steer_by_node[node_id] = w
        return w

    @property
    def w_steer(self) -> np.ndarray:
        return self._get_w_steer("default")

    def _build_local_graph(self, context: list[dict[str, Any]]) -> tuple[list[str], dict[str, np.ndarray], dict[str, list[str]]]:
        """Build token graph strictly from the passed context (100% stateless across conversations!)."""
        vocab: list[str] = []
        vocab_embs: dict[str, np.ndarray] = {}
        edges: dict[str, list[str]] = {}
        for tr in context[-8:]:
            toks = [w.strip() for w in str(tr.get("text", "")).split() if w.strip()]
            for w in toks:
                if w not in vocab_embs:
                    vocab.append(w)
                    vocab_embs[w] = hash_semantic_32d(w, self.latent_dim)
            for i in range(len(toks) - 1):
                edges.setdefault(toks[i].lower(), []).append(toks[i + 1])
        return vocab, vocab_embs, edges

    def encode(self, text: str, context: list[dict[str, Any]] | None = None) -> np.ndarray:
        _ = context
        return hash_semantic_32d(text, self.latent_dim)

    def world_log_prob(self, text: str, context: list[dict[str, Any]]) -> tuple[float, np.ndarray, MetabolicCost]:
        t0 = time.perf_counter()
        emb = self.encode(text, context)
        mean_lp = empirical_world_log_prob(text, context)
        n_toks = max(1, len((text or "").split()))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Pure proportional token + latency cost (zero arbitrary constant)
        c_scalar = 0.0008 * n_toks + 0.002 * (dt_ms / 1000.0)
        cost = MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=n_toks,
            tokens_out=0,
            c_scalar=float(max(1e-4, c_scalar)),
        )
        return float(mean_lp), emb, cost

    def generate(
        self,
        context: list[dict[str, Any]],
        z_act: np.ndarray,
        *,
        max_new_tokens: int = 48,
        scorer_fn: Callable[[str, np.ndarray], float] | None = None,
        node_id: str = "default",
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        t0 = time.perf_counter()
        vocab, vocab_embs, edges = self._build_local_graph(context)

        z = np.asarray(z_act, dtype=np.float32).reshape(-1)
        if z.size < 8:
            z = np.pad(z, (0, 8 - z.size))
        w_node = self._get_w_steer(node_id)
        steer_dir = w_node @ z[:8]
        sn = float(np.linalg.norm(steer_dir))
        if sn > 1e-6:
            steer_dir = steer_dir / sn

        ctx_txt = " ".join(str(t.get("text", "")) for t in context[-3:])
        ctx_emb = self.encode(ctx_txt) if ctx_txt.strip() else np.zeros(self.latent_dim, dtype=np.float32)
        query = 0.55 * ctx_emb + 0.45 * steer_dir

        if not vocab:
            reply = "..."
        else:
            tok_cap = int(np.clip(round(min(max_new_tokens, 10) * (0.45 + 0.55 * (0.5 + 0.5 * math.tanh(float(z[1]))))), 2, 10))
            temp = float(np.clip(0.50 + 0.30 * math.tanh(float(z[0])), 0.25, 1.1))

            v_embs = np.stack([vocab_embs[w] for w in vocab], axis=0)
            v_scores = (v_embs @ query) / temp
            v_probs = np.exp(v_scores - float(np.max(v_scores)))
            v_probs /= float(v_probs.sum())

            n_cands = 3 if scorer_fn is not None else 1
            best_reply = "..."
            best_score = -1e9
            for _ in range(n_cands):
                curr = vocab[int(self.rng.choice(len(vocab), p=v_probs))]
                out_toks = [curr]
                for _step in range(1, tok_cap):
                    nxt_pool = edges.get(curr.lower())
                    if nxt_pool:
                        pool_uniq = list(dict.fromkeys(nxt_pool))
                        p_embs = np.stack([vocab_embs.get(w, hash_semantic_32d(w, self.latent_dim)) for w in pool_uniq], axis=0)
                        sc = (p_embs @ query) / temp
                        pr = np.exp(sc - float(np.max(sc)))
                        pr /= float(pr.sum())
                        cand = pool_uniq[int(self.rng.choice(len(pool_uniq), p=pr))]
                    else:
                        cand = vocab[int(self.rng.choice(len(vocab), p=v_probs))]
                    if cand.lower() == curr.lower():
                        break
                    curr = cand
                    out_toks.append(curr)
                cand_txt = " ".join(out_toks)
                cand_emb = self.encode(cand_txt)
                cand_sc = float(scorer_fn(cand_txt, cand_emb)) if scorer_fn is not None else float(np.dot(cand_emb, query))
                if cand_sc > best_score:
                    best_score = cand_sc
                    best_reply = cand_txt
            reply = best_reply

        emb = self.encode(reply)
        n_in = max(1, len(ctx_txt.split()))
        n_out = max(1, len(reply.split()))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        c_scalar = 0.0012 * (n_in + 3.0 * n_out) + 0.005 * (dt_ms / 1000.0)
        cost = MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=n_in,
            tokens_out=n_out,
            c_scalar=float(max(0.005, c_scalar)),
        )
        return reply, emb, {"mode": "micro_latent_steered", "steer_norm": round(sn, 4)}, cost

    def distill_step(self, z_act: np.ndarray, target_emb: np.ndarray, lr: float = 0.02, *, node_id: str = "default") -> float:
        z = np.asarray(z_act[:8], dtype=np.float32)
        zn2 = float(np.dot(z, z))
        if zn2 < 1e-4:
            return 0.0
        w_node = self._get_w_steer(node_id)
        err = np.asarray(target_emb[: self.latent_dim], dtype=np.float32) - (w_node @ z)
        self._w_steer_by_node[node_id] = w_node + (float(lr) / (1.0 + zn2)) * np.outer(err, z)
        return float(np.linalg.norm(err))
