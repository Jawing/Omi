"""Lightweight deterministic token-level substrate for automated unit tests and offline checks."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from substrates.base import MetabolicCost, TurnScore, WorldNormSubstrate
from substrates.http_api import empirical_world_token_lps, hash_semantic_vec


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
    """Per-agent zero-initialized token-level log-odds residual Delta_psi over P_world."""

    def __init__(self, model_id: str = "micro-token-ci", kl_init_gamma: float = 0.25) -> None:
        self.model_id = model_id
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
            "model_id": self.model_id,
            "kind": "micro_token_adapter",
            "uni": dict(self.uni),
            "bi": {f"{a}\t{b}": v for (a, b), v in self.bi.items()},
            "kl_gamma": self.kl_gamma,
            "kl_last": self.kl_last,
            "updates": self.updates,
        }

    def load_state(self, st: dict[str, Any]) -> bool:
        if not isinstance(st, dict):
            return False
        # Reject foreign (e.g. LoRA) adapter states cleanly on hotswap
        if "lora_a" in st or (st.get("kind") and st.get("kind") != "micro_token_adapter"):
            return False
        if st.get("model_id") and st.get("model_id") != self.model_id:
            return False
        self.uni = {str(k): float(v) for k, v in (st.get("uni") or {}).items()}
        self.bi = {}
        for k, v in (st.get("bi") or {}).items():
            parts = str(k).split("\t", 1)
            if len(parts) == 2:
                self.bi[(parts[0], parts[1])] = float(v)
        self.kl_gamma = float(st.get("kl_gamma", 0.25))
        self.kl_last = float(st.get("kl_last", 0.0))
        self.updates = int(st.get("updates", 0))
        return True


class MicroStatisticalSubstrate(WorldNormSubstrate):
    """Sub-millisecond deterministic mock implementing exact 3-distribution Q_omi vs P_world."""

    def __init__(self, *, name: str = "micro", model_id: str = "micro-token-ci", hidden_dim: int = 64, seed: int = 7) -> None:
        self.name = name
        self.tier = "micro"
        self.model_id = model_id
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
            ad = _MicroTokenAdapter(model_id=self.model_id)
            self._adapters[key] = ad
        return ad

    def _encode_ctx(
        self,
        text: str,
        context: list[dict[str, Any]],
        retrieved_memories: list[str] | None = None,
    ) -> np.ndarray:
        parts = [str(t.get("text", "")) for t in (context or [])[-3:]]
        for m in (retrieved_memories or [])[:2]:
            if m.strip():
                parts.append(m.strip())
        if text:
            parts.append(text)
        joined = " | ".join(p for p in parts if p.strip())
        if not joined:
            return np.zeros(self._hidden_size, dtype=np.float32)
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
        tok_lps_same: list[float],
        ad: _MicroTokenAdapter,
        *,
        mem_toks: set[str] | None = None,
    ) -> tuple[float, float, float]:
        """Exact Bernoulli-token log-odds residual: log Q_omi <= 0 automatically."""
        if not toks:
            return 0.0, 0.0, 0.0
        lp_same_mean = float(sum(tok_lps_same) / len(tok_lps_same))
        lp_q_list: list[float] = []
        kl_list: list[float] = []
        mset = mem_toks or set()
        for i, w in enumerate(toks):
            pw = min(0.995, max(1e-5, math.exp(tok_lps_same[i])))
            delta = ad.uni.get(w, 0.0)
            if i > 0:
                delta += 0.75 * ad.bi.get((toks[i - 1], w), 0.0)
            if w in mset:
                delta += 1.2
            pq = _sigmoid(_logit(pw) + delta)
            pq = min(0.999, max(1e-6, pq))
            lp_q_list.append(math.log(pq))
            kl_qp = pq * math.log(pq / pw) + (1.0 - pq) * math.log((1.0 - pq) / (1.0 - pw))
            kl_pq = pw * math.log(pw / pq) + (1.0 - pw) * math.log((1.0 - pw) / (1.0 - pq))
            kl_list.append(max(0.0, 0.5 * (kl_qp + kl_pq)))
        lp_q_mean = float(sum(lp_q_list) / len(lp_q_list))
        kl_mean = float(sum(kl_list) / len(kl_list))
        return lp_same_mean, lp_q_mean, kl_mean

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
        _ = (dt_peer_sec, dt_omi_sec, sender)
        t0 = time.perf_counter()
        ad = self._get_adapter(node_id)

        # (3) Counterfactual world baseline P_world(a_k | a_<k) — strictly excludes Omi's turns & private memory
        peer_only_ctx = [tr for tr in (context or []) if str(tr.get("sender", "")) != "omi"]
        toks, tok_lps_world = empirical_world_token_lps(text, peer_only_ctx)
        world_lp = float(sum(tok_lps_world) / len(tok_lps_world)) if tok_lps_world else 0.0

        # (2) Same-context KL anchor P_world(a_k | a_<k, b_<k)
        has_omi_ctx = len(peer_only_ctx) != len(context or [])
        if has_omi_ctx:
            _, tok_lps_same = empirical_world_token_lps(text, context)
            # Direct conversational contingency on Omi's immediately preceding reply b_{k-1}
            if context and str(context[-1].get("sender", "")) == "omi":
                omi_toks = set(_tokenize_clean(str(context[-1].get("text", ""))))
                peer_toks_prev = set()
                for tr in peer_only_ctx[-4:]:
                    peer_toks_prev.update(_tokenize_clean(str(tr.get("text", ""))))
                unique_omi = omi_toks - peer_toks_prev
                if unique_omi and toks:
                    matched = [w for w in toks if w in unique_omi]
                    if matched:
                        boosted: list[float] = []
                        for w, lp in zip(toks, tok_lps_same):
                            if w in unique_omi:
                                p_now = min(0.995, max(1e-5, math.exp(lp)))
                                boosted.append(math.log(min(0.995, _sigmoid(_logit(p_now) + 1.4))))
                            else:
                                boosted.append(lp)
                        tok_lps_same = boosted
        else:
            tok_lps_same = tok_lps_world

        # (1) Adapted Q_omi(a_k | a_<k, b_<k, D_i, Delta_psi)
        # Retrieved memories only supply novel information beyond tokens already visible in recent peer context
        recent_peer_toks: set[str] = set()
        for tr in peer_only_ctx:
            recent_peer_toks.update(_tokenize_clean(str(tr.get("text", ""))))
        mem_toks: set[str] = set()
        for m in retrieved_memories or []:
            mem_toks.update(_tokenize_clean(m))
        novel_mem_toks = mem_toks - recent_peer_toks

        same_lp, omi_lp, kl_val = self._score_tokens_with_adapter(toks, tok_lps_same, ad, mem_toks=novel_mem_toks)
        if ad.updates == 0 and not novel_mem_toks:
            omi_lp = same_lp
            kl_val = 0.0

        i_speech = float(np.clip(same_lp - world_lp, -3.0, 3.0))
        i_adapt = float(np.clip(omi_lp - same_lp, -3.0, 3.0))
        i_space = float(np.clip(omi_lp - world_lp, -3.0, 3.0))

        h_ctx = self._encode_ctx(text, context, retrieved_memories=retrieved_memories)
        n_toks = max(1, len(toks))
        mem_tok_count = sum(len(_tokenize_clean(m)) for m in (retrieved_memories or []))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        c_scalar = 0.0008 * (n_toks + 0.5 * mem_tok_count) + 0.002 * (dt_ms / 1000.0)
        cost = MetabolicCost(
            substrate=self.name,
            latency_ms=dt_ms,
            tokens_in=n_toks + mem_tok_count,
            tokens_out=0,
            c_scalar=float(max(1e-4, c_scalar)),
        )
        return TurnScore(
            world_log_prob=world_lp,
            omi_log_prob=omi_lp,
            i_space=i_space,
            kl_div=kl_val,
            h_ctx=h_ctx,
            world_entropy_cap=max(0.0, -world_lp),
            n_target_tokens=len(toks),
            cost=cost,
            i_speech=i_speech,
            i_adapt=i_adapt,
        )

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
        _ = (dt_peer_sec, dt_omi_sec, ema_dt_sec, sender)
        ad = self._get_adapter(node_id)
        # Anchor KL on the SAME full context (distribution (2))
        toks, tok_lps_same = empirical_world_token_lps(text, context)
        if not toks:
            return {"loss": 0.0, "kl": ad.kl_last, "gamma": ad.kl_gamma, "delta_norm": ad.norm(), "mflops": 0.0}

        lr = 0.35
        wd = 0.03
        loss_val = 0.0
        kl_val = 0.0
        for _ in range(max(1, int(steps))):
            for k in list(ad.uni.keys()):
                ad.uni[k] *= (1.0 - wd)
            for k in list(ad.bi.keys()):
                ad.bi[k] *= (1.0 - wd)

            for i, w in enumerate(toks):
                pw = min(0.995, max(1e-5, math.exp(tok_lps_same[i])))
                cur = ad.uni.get(w, 0.0) + (0.75 * ad.bi.get((toks[i - 1], w), 0.0) if i > 0 else 0.0)
                pq = min(0.999, max(1e-6, _sigmoid(_logit(pw) + cur)))
                grad_nll = -(1.0 - pq)
                grad_kl = ad.kl_gamma * (pq - pw)
                step_delta = -lr * (grad_nll + grad_kl)
                ad.uni[w] = float(np.clip(ad.uni.get(w, 0.0) + step_delta, -2.5, 2.5))
                if i > 0:
                    bg = (toks[i - 1], w)
                    ad.bi[bg] = float(np.clip(ad.bi.get(bg, 0.0) + 0.75 * step_delta, -2.5, 2.5))
            _, lp_q, kl_val = self._score_tokens_with_adapter(toks, tok_lps_same, ad)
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

    def encode_context(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
    ) -> np.ndarray:
        _ = (dt_peer_sec, dt_omi_sec, node_id)
        return self._encode_ctx("", context, retrieved_memories=retrieved_memories)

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
        _ = (dt_peer_sec, dt_omi_sec)
        t0 = time.perf_counter()
        ad = self._get_adapter(node_id)
        vocab: list[str] = []
        edges: dict[str, list[str]] = {}
        sources = [str(tr.get("text", "")) for tr in (context or [])[-8:]] + list(retrieved_memories or [])
        for txt in sources:
            toks = [w.strip() for w in txt.split() if w.strip()]
            for w in toks:
                if w not in vocab:
                    vocab.append(w)
            for i in range(len(toks) - 1):
                edges.setdefault(toks[i].lower(), []).append(toks[i + 1])

        if not vocab:
            reply = "checking in quietly"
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

        h_ctx = self._encode_ctx(reply, context, retrieved_memories=retrieved_memories)
        n_in = max(1, sum(len(s.split()) for s in sources[-4:]))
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

    def load_adapter(self, node_id: str, state: dict[str, Any]) -> bool:
        if not state:
            return False
        return self._get_adapter(node_id).load_state(state)
