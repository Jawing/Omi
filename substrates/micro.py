"""Ultra-fast (< 1 ms) token-level test/CI substrate implementing the exact Omi v14 Q_omi = P_world + Delta_psi contract.

Intended strictly for automated CI unit tests, offline invariant verification, and multi-agent stress tests —
retired from interactive Studio chat UI so users always talk to a real pretrained World Model.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np

from substrates.base import MetabolicCost, TurnScore, WorldNormSubstrate
from substrates.http_api import empirical_world_log_prob, empirical_world_token_lps, hash_semantic_vec


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def _logit(p: float) -> float:
    pc = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _tokenize_clean(text: str) -> list[str]:
    norm = " ".join((text or "").lower().strip().split())
    if not norm:
        return []
    toks = [w.strip(".,!?;:\"'()[]{}") for w in norm.split() if w.strip(".,!?;:\"'()[]{}")]
    return toks if toks else [norm]


class _MicroTokenAdapter:
    """Per-Omi zero-initialized token-level log-odds residual Delta_psi over P_world."""

    def __init__(self, kl_init_gamma: float = 0.25) -> None:
        self.uni: dict[str, float] = {}
        self.bi: dict[tuple[str, str], float] = {}
        self.kl_gamma: float = float(kl_init_gamma)
        self.kl_last: float = 0.0
        self.updates: int = 0

    def norm(self) -> float:
        s = sum(v * v for v in self.uni.values()) + sum(v * v for v in self.bi.values())
        return math.sqrt(s)

    def export_state(self) -> dict[str, Any]:
        return {
            "uni": dict(self.uni),
            "bi": {f"{a}\t{b}": v for (a, b), v in self.bi.items()},
            "kl_gamma": self.kl_gamma,
            "kl_last": self.kl_last,
            "updates": self.updates,
        }

    def load_state(self, st: dict[str, Any]) -> None:
        self.uni = {str(k): float(v) for k, v in (st.get("uni") or {}).items()}
        self.bi = {}
        for k, v in (st.get("bi") or {}).items():
            parts = str(k).split("\t", 1)
            if len(parts) == 2:
                self.bi[(parts[0], parts[1])] = float(v)
        self.kl_gamma = float(st.get("kl_gamma", 0.25))
        self.kl_last = float(st.get("kl_last", 0.0))
        self.updates = int(st.get("updates", 0))


class MicroStatisticalSubstrate(WorldNormSubstrate):
    """Sub-millisecond CI/test mock implementing exact token-level Q_omi = P_world + Delta_psi."""

    def __init__(self, *, name: str = "micro", hidden_dim: int = 64, seed: int = 7) -> None:
        self.name = name
        self.tier = "micro"
        self.model_id = "micro-token-ci"
        self._hidden_size = int(hidden_dim)
        self.nominal_cost = 0.03
        self.rng = np.random.default_rng(seed)
        self._adapters: dict[str, _MicroTokenAdapter] = {}

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    def _get_adapter(self, node_id: str = "default") -> _MicroTokenAdapter:
        key = str(node_id or "default")
        ad = self._adapters.get(key)
        if ad is None:
            ad = _MicroTokenAdapter()
            self._adapters[key] = ad
        return ad

    def _encode_ctx(self, text: str, context: list[dict[str, Any]], thought_text: str = "") -> np.ndarray:
        parts = [str(t.get("text", "")) for t in (context or [])[-3:]]
        if text:
            parts.append(text)
        if thought_text:
            parts.append(thought_text)
        joined = " | ".join(p for p in parts if p.strip())
        if not joined:
            return np.zeros(self._hidden_size, dtype=np.float32)
        # Weight the latest turn more strongly so temporal cues ("back in 3 days" vs "right now") stand out sharply
        v_all = hash_semantic_vec(joined, self._hidden_size)
        if text:
            v_cur = hash_semantic_vec(text, self._hidden_size)
            v = 0.72 * v_cur + 0.28 * v_all
            n = float(np.linalg.norm(v))
            return (v / n).astype(np.float32) if n > 1e-6 else v_cur
        return v_all

    def _score_tokens_with_adapter(
        self,
        toks: list[str],
        tok_lps_p: list[float],
        ad: _MicroTokenAdapter,
        *,
        thought_bonus: float = 0.0,
    ) -> tuple[float, float, float]:
        """Exact Bernoulli-token log-odds residual: log Q_omi <= 0 automatically => I_space <= -log P_world."""
        if not toks:
            return 0.0, 0.0, 0.0
        lp_p_mean = float(sum(tok_lps_p) / len(tok_lps_p))
        lp_q_list: list[float] = []
        kl_list: list[float] = []
        for i, w in enumerate(toks):
            pw = min(0.995, max(1e-5, math.exp(tok_lps_p[i])))
            delta = ad.uni.get(w, 0.0) + thought_bonus
            if i > 0:
                delta += 0.75 * ad.bi.get((toks[i - 1], w), 0.0)
            pq = _sigmoid(_logit(pw) + delta)
            pq = min(0.999, max(1e-6, pq))
            lp_q_list.append(math.log(pq))
            # Binary symmetric KL on token occurrence probability
            kl_qp = pq * math.log(pq / pw) + (1.0 - pq) * math.log((1.0 - pq) / (1.0 - pw))
            kl_pq = pw * math.log(pw / pq) + (1.0 - pw) * math.log((1.0 - pw) / (1.0 - pq))
            kl_list.append(max(0.0, 0.5 * (kl_qp + kl_pq)))
        lp_q_mean = float(sum(lp_q_list) / len(lp_q_list))
        kl_mean = float(sum(kl_list) / len(kl_list))
        return lp_p_mean, lp_q_mean, kl_mean

    def score_turn(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        thought_text: str = "",
    ) -> TurnScore:
        _ = (dt_peer_sec, dt_omi_sec)
        t0 = time.perf_counter()
        ad = self._get_adapter(node_id)
        toks, tok_lps_p = empirical_world_token_lps(text, context)
        thought_toks = set(_tokenize_clean(thought_text)) if thought_text else set()
        overlap = (sum(1 for w in toks if w in thought_toks) / max(1, len(toks))) if thought_toks else 0.0
        lp_p, lp_q, kl_val = self._score_tokens_with_adapter(toks, tok_lps_p, ad, thought_bonus=0.25 * overlap)

        # Ensure exact neutral birth: if adapter is empty and no thought, lp_q == lp_p identically
        if ad.updates == 0 and not thought_toks:
            lp_q = lp_p
            kl_val = 0.0

        i_space = float(np.clip(lp_q - lp_p, -3.0, 3.0))
        h_ctx = self._encode_ctx(text, context, thought_text=thought_text)
        n_toks = max(1, len(toks))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        c_scalar = 0.0008 * n_toks + 0.002 * (dt_ms / 1000.0)
        cost = MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=n_toks,
            tokens_out=0,
            c_scalar=float(max(1e-4, c_scalar)),
        )
        return TurnScore(
            world_log_prob=lp_p,
            omi_log_prob=lp_q,
            i_space=i_space,
            kl_div=kl_val,
            h_ctx=h_ctx,
            world_entropy_cap=max(0.0, -lp_p),
            n_target_tokens=len(toks),
            cost=cost,
        )

    def learn_read_step(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        steps: int = 1,
    ) -> dict[str, float]:
        _ = (dt_peer_sec, dt_omi_sec)
        ad = self._get_adapter(node_id)
        toks, tok_lps_p = empirical_world_token_lps(text, context)
        if not toks:
            return {"loss": 0.0, "kl": ad.kl_last, "gamma": ad.kl_gamma, "delta_norm": ad.norm(), "mflops": 0.0}

        lr = 0.35
        wd = 0.03  # Nuclear-norm / L2 shrinkage on log-odds deltas
        loss_val = 0.0
        kl_val = 0.0
        for _ in range(max(1, int(steps))):
            # Apply gentle decay across existing table (keeps old topics from dominating forever)
            for k in list(ad.uni.keys()):
                ad.uni[k] *= (1.0 - wd)
            for k in list(ad.bi.keys()):
                ad.bi[k] *= (1.0 - wd)

            for i, w in enumerate(toks):
                pw = min(0.995, max(1e-5, math.exp(tok_lps_p[i])))
                # On low-surprisal repeated tokens ("l"), pw -> 0.995 => grad (1 - pq) -> 0 automatically!
                cur = ad.uni.get(w, 0.0) + (0.75 * ad.bi.get((toks[i - 1], w), 0.0) if i > 0 else 0.0)
                pq = min(0.999, max(1e-6, _sigmoid(_logit(pw) + cur)))
                # Exact gradient of (-log pq + gamma * 0.5 * KL) wrt delta
                grad_nll = -(1.0 - pq)
                grad_kl = ad.kl_gamma * (pq - pw)
                step_delta = -lr * (grad_nll + grad_kl)
                ad.uni[w] = float(np.clip(ad.uni.get(w, 0.0) + step_delta, -2.5, 2.5))
                if i > 0:
                    bg = (toks[i - 1], w)
                    ad.bi[bg] = float(np.clip(ad.bi.get(bg, 0.0) + 0.75 * step_delta, -2.5, 2.5))
            _, lp_q, kl_val = self._score_tokens_with_adapter(toks, tok_lps_p, ad)
            loss_val = -lp_q + ad.kl_gamma * kl_val
            ad.kl_last = kl_val
            ad.updates += 1
            if kl_val > 0.12:
                ad.kl_gamma = min(2.0, ad.kl_gamma * 1.2)
            elif kl_val < 0.02:
                ad.kl_gamma = max(0.05, ad.kl_gamma * 0.92)

        return {
            "loss": loss_val,
            "kl": kl_val,
            "gamma": ad.kl_gamma,
            "delta_norm": ad.norm(),
            "mflops": 0.05 * float(max(1, int(steps))),
        }

    def compute_forward_ci(
        self,
        text: str,
        ctx_with_omi: list[dict[str, Any]],
        ctx_without_omi: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
    ) -> float:
        if len(ctx_with_omi) == len(ctx_without_omi):
            return 0.0
        s_w = self.score_turn(text, ctx_with_omi, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, node_id=node_id)
        s_wo = self.score_turn(text, ctx_without_omi, dt_peer_sec=dt_peer_sec, dt_omi_sec=dt_omi_sec, node_id=node_id)
        return float(np.clip(abs(s_w.omi_log_prob - s_wo.omi_log_prob), 0.0, 4.0))

    def encode_context(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        thought_text: str = "",
    ) -> np.ndarray:
        _ = (dt_peer_sec, dt_omi_sec, node_id)
        return self._encode_ctx("", context, thought_text=thought_text)

    def generate(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        max_new_tokens: int = 48,
        node_id: str = "default",
        thought_text: str = "",
        is_reflection: bool = False,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        _ = (dt_peer_sec, dt_omi_sec, thought_text)
        t0 = time.perf_counter()
        ad = self._get_adapter(node_id)
        vocab: list[str] = []
        edges: dict[str, list[str]] = {}
        for tr in (context or [])[-8:]:
            toks = [w.strip() for w in str(tr.get("text", "")).split() if w.strip()]
            for w in toks:
                if w not in vocab:
                    vocab.append(w)
            for i in range(len(toks) - 1):
                edges.setdefault(toks[i].lower(), []).append(toks[i + 1])

        if not vocab:
            # Minimal CI mock seed when room is empty
            reply = "noting quiet state" if is_reflection else "listening quietly"
        else:
            scores = np.array([ad.uni.get(w.lower().strip(".,!?;:"), 0.0) for w in vocab], dtype=np.float64)
            probs = np.exp(scores - np.max(scores))
            probs /= probs.sum()
            tok_cap = min(max(3, int(max_new_tokens)), 8)
            curr = vocab[int(self.rng.choice(len(vocab), p=probs))]
            out = [curr]
            for _ in range(1, tok_cap):
                nxts = edges.get(curr.lower())
                if nxts:
                    cand = nxts[int(self.rng.integers(0, len(nxts)))]
                else:
                    cand = vocab[int(self.rng.choice(len(vocab), p=probs))]
                if cand.lower() == curr.lower():
                    break
                curr = cand
                out.append(curr)
            reply = " ".join(out)

        h_ctx = self._encode_ctx(reply, context)
        n_in = max(1, sum(len(str(t.get("text", "")).split()) for t in (context or [])[-3:]))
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
        return reply, h_ctx, {"mode": "micro_ci_mock", "delta_norm": round(ad.norm(), 4)}, cost

    def adapter_compatibility(self, node_a: str, node_b: str) -> float:
        ad_a = self._adapters.get(node_a)
        ad_b = self._adapters.get(node_b)
        if ad_a is None or ad_b is None:
            return 0.5
        na, nb = ad_a.norm(), ad_b.norm()
        if na < 1e-6 or nb < 1e-6:
            return 0.5
        dot = sum(ad_a.uni.get(k, 0.0) * v for k, v in ad_b.uni.items())
        dot += sum(ad_a.bi.get(k, 0.0) * v for k, v in ad_b.bi.items())
        cos = dot / max(1e-12, na * nb)
        return float(np.clip(0.5 * (cos + 1.0), 0.0, 1.0))

    def adapter_stats(self, node_id: str = "default") -> dict[str, float]:
        ad = self._adapters.get(node_id)
        if ad is None:
            return {"delta_norm": 0.0, "kl_last": 0.0, "kl_gamma": 0.25, "updates": 0.0, "n_params": 0.0}
        return {
            "delta_norm": round(ad.norm(), 5),
            "kl_last": round(ad.kl_last, 5),
            "kl_gamma": round(ad.kl_gamma, 4),
            "updates": float(ad.updates),
            "n_params": float(len(ad.uni) + len(ad.bi)),
        }

    def reset_adapter(self, node_id: str = "default") -> None:
        self._adapters.pop(node_id, None)

    def export_adapter(self, node_id: str = "default") -> dict[str, Any]:
        ad = self._adapters.get(node_id)
        return ad.export_state() if ad is not None else {}

    def load_adapter(self, node_id: str, state: dict[str, Any]) -> None:
        if state:
            self._get_adapter(node_id).load_state(state)
