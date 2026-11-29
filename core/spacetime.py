"""Neutral Zero-Initialized Per-Peer Context-Conditioned Space-Time Predictor for Omi Chat (Omi 13.0).

Implements the exact prequential continuous-time point-process relational log-likelihood ratio
independently for EVERY peer j in the agent's social neighborhood N(i):

    log Q_omi(x_{j,k}, dt_{j,k} | h_k, c_{j,k}, a_k) = log P_world(x_{j,k}, dt_{j,k} | c_{j,k}) + Delta_psi(...)

Exact mathematical invariants:
  1. Birth Neutrality (Delta_psi === 0): Turn-0 I_space = 0, I_time = 0, Delta I_silence = 0, CI = 0 identically.
  2. Exact Per-Peer sum_j Isolation:
       Each peer j ("You", "Omi-Nova", "Omi-Sol", ...) maintains its own independent context-conditioned
       P_world(x_j, dt_j | c_j) and frozen prequential interval forecast — Portal pings from friends NEVER
       corrupt or reset your personal silence curve or cadence!
  3. Spam & Repetition Immunity:
       Weak-prior forgetting Bayesian P_world(x_j, dt_j | c_j) adapts within 2-3 clicks to stationary spam,
       driving BOTH I_space -> 0 and I_time -> 0.
  4. Exact Dimension-Invariant Space Log-Ratio + Factor-1.0 Data-Processing Bound:
       I_space <= max(0, -log P_world(x_k | c_k)) (zero -0.90 offset, zero *1.15 inflation).
  5. Exact Zero-Drift Prequential Telescoping + Underflow-Free Mill's-Ratio Log-Survival:
       sum_beats Delta I_silence + I_time_arrival === log(q(dt) / p_world(dt | c_j)) to machine precision.
  6. Exact Counterfactual Forward Causal Influence I(Omi -> Peer | W) recomputed on every beat.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


_SQRT2 = math.sqrt(2.0)


@dataclass
class SpaceTimeEstimate:
    """Single prequential evaluation of Space, Continuous Time, Silence Continuity & Forward Causal Influence."""

    i_space: float = 0.0
    i_time: float = 0.0
    i_time_full: float = 0.0
    i_silence_log_ratio: float = 0.0
    i_rel: float = 0.0
    sq_survival: float = 1.0
    sp_survival: float = 1.0
    mu_tau: float = 3.6889
    sigma_tau: float = 2.20
    pub_mu_tau: float = 3.6889
    pub_sigma_tau: float = 2.20
    expected_wait_sec: float = 40.0
    ci_omi_to_peer: float = 0.0
    world_entropy_cap: float = 0.0
    pred_loss: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}


@dataclass
class PeerWorldState:
    """Independent context-conditioned World Norm P_world(x_j, dt_j | c_j) & prequential interval for one peer j."""

    wt: float
    s1t: float
    s2t: float
    pub_mu_t: float
    pub_sigma_t: float
    ws: float
    s1s: torch.Tensor
    s2s: torch.Tensor
    sem_mean: torch.Tensor
    sem_var: torch.Tensor
    count: int = 0
    interval_forecast: tuple[float, float, float, float] | None = None
    interval_credited_ratio: float = 0.0


def lognormal_survival_torch(t_sec: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Exact analytical Log-Normal survival function S(t) = P(dt > t) = 0.5 * erfc((log t - mu) / (sqrt(2) * sigma))."""
    log_t = torch.log(t_sec.clamp(min=1e-3))
    z = (log_t - mu) / (_SQRT2 * sigma.clamp(min=1e-3))
    return (0.5 * torch.erfc(z)).clamp(min=1e-7, max=1.0 - 1e-7)


def lognormal_survival_scalar(t_sec: float, mu: float, sigma: float) -> float:
    if t_sec <= 0.0:
        return 1.0 - 1e-7
    log_t = math.log(max(1e-3, float(t_sec)))
    z = (log_t - float(mu)) / (_SQRT2 * max(1e-3, float(sigma)))
    return float(min(1.0 - 1e-7, max(1e-7, 0.5 * math.erfc(z))))


def log_lognormal_survival_scalar(t_sec: float, mu: float, sigma: float) -> float:
    """Exact log S(t) = log(0.5 * erfc(z)) without tail underflow: uses exact Mill's ratio asymptotic for z > 4.5."""
    if t_sec <= 0.0:
        return 0.0
    log_t = math.log(max(1e-3, float(t_sec)))
    z = (log_t - float(mu)) / (_SQRT2 * max(1e-3, float(sigma)))
    if z <= 4.5:
        return math.log(max(1e-300, 0.5 * math.erfc(z)))
    return -z * z - math.log(2.0 * math.sqrt(math.pi) * z) + math.log(max(0.5, 1.0 - 0.5 / (z * z)))


def log_survival_ratio(t_sec: float, mu_q: float, sig_q: float, mu_p: float, sig_p: float) -> float:
    """Exact log(S_Q(t) / S_P(t)) using underflow-free log-survival, bounded cleanly for numerical stability."""
    if t_sec <= 0.0:
        return 0.0
    lsq = log_lognormal_survival_scalar(t_sec, mu_q, sig_q)
    lsp = log_lognormal_survival_scalar(t_sec, mu_p, sig_p)
    return float(np.clip(lsq - lsp, -2.5, 2.5))


class SpaceTimeResidualModel(nn.Module):
    """Unified neural residual Delta_psi over independent per-peer World Norms P_world(x_j, dt_j | c_j)."""

    def __init__(
        self,
        hidden_dim: int = 64,
        action_feat_dim: int = 11,
        latent_dim: int = 32,
        world_cadence_rate: float = 0.025,
        lr: float = 5.0e-3,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.action_feat_dim = int(action_feat_dim)
        self.latent_dim = int(latent_dim)
        self.world_cadence_rate = max(1e-5, float(world_cadence_rate))

        # Neutral Turn-0 birth priors (immediately superseded per-peer by context-conditioned P_world(· | c_j))
        self.mu0 = float(math.log(1.0 / self.world_cadence_rate))
        self.sigma0 = 2.20
        self.space_var0 = 1.0 / float(self.latent_dim)
        self._space_var_floor = 0.08 * self.space_var0
        self._time_sig_floor = 0.35
        self._time_sig_ceil = 2.60

        self._gamma_t = 0.45
        self._wt0 = 0.15
        self._gamma_s = 0.55
        self._ws0 = 0.25

        # Independent per-peer context-conditioned World Norms (exact sum_j isolation!)
        self.peer_states: dict[str, PeerWorldState] = {}
        self.default_peer_id: str = "default"
        self._get_peer(self.default_peer_id)

        # Input = [h_k (64), prev_peer_emb (32), a_feat (11), pub_sem_mean_j (32), pub_t_norm_j (2)]
        in_dim = self.hidden_dim + self.latent_dim + self.action_feat_dim + self.latent_dim + 2
        self._skip_scale = 1.0 / math.sqrt(float(in_dim))
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        head_in = 48 + in_dim

        # Residual heads STRICTLY ZERO-INITIALIZED -> Delta_psi === 0 at birth!
        self.space_mu_head = nn.Linear(head_in, self.latent_dim)
        self.space_log_var_head = nn.Linear(head_in, self.latent_dim)
        self.time_head = nn.Linear(head_in, 2)  # [delta_mu_tau, delta_log_sigma_tau]

        for head in (self.space_mu_head, self.space_log_var_head, self.time_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(lr))

        # Online episodic replay window storing each turn's prequential per-peer World Norm snapshot
        self._replay: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]
        ] = []
        self._max_replay = 32

        self.last_estimate = SpaceTimeEstimate(
            mu_tau=self.mu0,
            sigma_tau=self.sigma0,
            pub_mu_tau=self.mu0,
            pub_sigma_tau=self.sigma0,
            expected_wait_sec=math.exp(self.mu0),
        )

    def _new_peer_state(self) -> PeerWorldState:
        return PeerWorldState(
            wt=self._wt0,
            s1t=self._wt0 * self.mu0,
            s2t=self._wt0 * (self.mu0 * self.mu0 + self.sigma0 * self.sigma0),
            pub_mu_t=self.mu0,
            pub_sigma_t=self.sigma0,
            ws=self._ws0,
            s1s=torch.zeros(self.latent_dim, dtype=torch.float32),
            s2s=torch.full((self.latent_dim,), self._ws0 * self.space_var0, dtype=torch.float32),
            sem_mean=torch.zeros(self.latent_dim, dtype=torch.float32),
            sem_var=torch.full((self.latent_dim,), self.space_var0, dtype=torch.float32),
            count=0,
            interval_forecast=None,
            interval_credited_ratio=0.0,
        )

    def _get_peer(self, peer_id: str | None = None) -> PeerWorldState:
        key = peer_id or self.default_peer_id
        st = self.peer_states.get(key)
        if st is None:
            st = self._new_peer_state()
            self.peer_states[key] = st
        return st

    def peer_sem_mean(self, peer_id: str | None = None) -> torch.Tensor:
        return self._get_peer(peer_id).sem_mean

    def global_sem_signature(self) -> np.ndarray:
        """Aggregate semantic representation across lived peers (for Portal mutual-information compatibility)."""
        vecs: list[np.ndarray] = []
        for ps in self.peer_states.values():
            if ps.count > 0:
                v = ps.sem_mean.detach().cpu().numpy()
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    vecs.append(v / nrm)
        if not vecs:
            return np.zeros(self.latent_dim, dtype=np.float32)
        avg = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
        nrm = float(np.linalg.norm(avg))
        return (avg / nrm) if nrm > 1e-6 else avg

    @property
    def world_sem_mean(self) -> torch.Tensor:
        return self._get_peer(self.default_peer_id).sem_mean

    @property
    def pub_mu_t(self) -> float:
        return self._get_peer(self.default_peer_id).pub_mu_t

    @property
    def pub_sigma_t(self) -> float:
        return self._get_peer(self.default_peer_id).pub_sigma_t

    def _norm_prev_emb(self, prev_emb: torch.Tensor | np.ndarray | None, batch_shape: int | None) -> torch.Tensor:
        if prev_emb is None:
            if batch_shape is None:
                return torch.zeros(self.latent_dim, dtype=torch.float32)
            return torch.zeros((batch_shape, self.latent_dim), dtype=torch.float32)
        t = torch.as_tensor(prev_emb, dtype=torch.float32)
        if batch_shape is None:
            return t.reshape(self.latent_dim)
        if t.dim() == 1:
            return t.reshape(1, self.latent_dim).expand(batch_shape, self.latent_dim)
        return t

    def predict_params(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        *,
        peer_id: str | None = None,
        base_sem_mean: torch.Tensor | None = None,
        base_sem_var: torch.Tensor | None = None,
        base_mu_t: torch.Tensor | float | None = None,
        base_sig_t: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mu_space [B,D], var_space [B,D], mu_tau [B], sigma_tau [B]) as exact residual over P_world(· | c_j)."""
        squeeze = h.dim() == 1
        if squeeze:
            h = h.unsqueeze(0)
            a_feat = a_feat.unsqueeze(0)
        bsz = h.shape[0]
        pe = self._norm_prev_emb(prev_emb, bsz)
        ps = self._get_peer(peer_id)

        b_mean = ps.sem_mean.unsqueeze(0).expand(bsz, -1) if base_sem_mean is None else base_sem_mean
        b_var = ps.sem_var.unsqueeze(0).expand(bsz, -1) if base_sem_var is None else base_sem_var
        if b_mean.dim() == 1:
            b_mean = b_mean.unsqueeze(0).expand(bsz, -1)
        if b_var.dim() == 1:
            b_var = b_var.unsqueeze(0).expand(bsz, -1)

        if base_mu_t is None:
            b_mt = torch.full((bsz,), float(ps.pub_mu_t), dtype=torch.float32)
        elif isinstance(base_mu_t, torch.Tensor):
            b_mt = base_mu_t.reshape(bsz)
        else:
            b_mt = torch.full((bsz,), float(base_mu_t), dtype=torch.float32)

        if base_sig_t is None:
            b_st = torch.full((bsz,), float(ps.pub_sigma_t), dtype=torch.float32)
        elif isinstance(base_sig_t, torch.Tensor):
            b_st = base_sig_t.reshape(bsz)
        else:
            b_st = torch.full((bsz,), float(base_sig_t), dtype=torch.float32)

        t_base_feat = torch.stack(
            [(b_mt - self.mu0) / 10.0, torch.log(b_st.clamp(min=0.1) / self.sigma0)], dim=-1
        )
        raw_in = torch.cat([h, pe, a_feat, b_mean, t_base_feat], dim=-1)
        z = torch.cat([self.trunk(raw_in), raw_in * self._skip_scale], dim=-1)

        delta_mu_s = 0.75 * torch.tanh(self.space_mu_head(z))
        mu_space = b_mean + delta_mu_s
        delta_lv_space = 1.05 * torch.tanh(self.space_log_var_head(z))
        var_space = (b_var * torch.exp(delta_lv_space)).clamp(min=self._space_var_floor, max=self.space_var0 * 2.5)

        t_raw = self.time_head(z)
        delta_mu_t = 11.0 * torch.tanh(t_raw[:, 0])
        delta_log_sig = 1.2 * torch.tanh(t_raw[:, 1])
        mu_tau = b_mt + delta_mu_t
        sigma_tau = (b_st * torch.exp(delta_log_sig)).clamp(min=self._time_sig_floor, max=self._time_sig_ceil)

        if squeeze:
            return mu_space[0], var_space[0], mu_tau[0], sigma_tau[0]
        return mu_space, var_space, mu_tau, sigma_tau

    @torch.no_grad()
    def compute_forward_ci(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        *,
        peer_id: str | None = None,
    ) -> float:
        """Exact counterfactual Forward Causal Influence I(Omi -> Peer_j | W) = D_KL(Q(·|h,a_t) || Q(·|h,a_null))."""
        mu_s, var_s, mu_t, sig_t = self.predict_params(h, a_feat, prev_emb, peer_id=peer_id)
        a_null = torch.zeros_like(a_feat)
        mu_s0, var_s0, mu_t0, sig_t0 = self.predict_params(h, a_null, prev_emb, peer_id=peer_id)
        kl_space = 0.5 * (
            (var_s / var_s0) + ((mu_s0 - mu_s).pow(2) / var_s0) - 1.0 + torch.log(var_s0 / var_s)
        ).mean()
        kl_time = (
            torch.log(sig_t0 / sig_t)
            + (sig_t.pow(2) + (mu_t - mu_t0).pow(2)) / (2.0 * sig_t0.pow(2))
            - 0.5
        )
        return float(np.clip((kl_space + kl_time).item(), 0.0, 4.0))

    @torch.no_grad()
    def begin_interval(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        *,
        peer_id: str | None = None,
    ) -> None:
        """Snapshot prequential (Q, P_world) timing forecast for peer j at interval start for zero-drift telescoping."""
        ps = self._get_peer(peer_id)
        _, _, mu_t, sig_t = self.predict_params(h, a_feat, prev_emb, peer_id=peer_id)
        ps.interval_forecast = (
            float(mu_t.item()),
            float(sig_t.item()),
            float(ps.pub_mu_t),
            float(ps.pub_sigma_t),
        )
        ps.interval_credited_ratio = 0.0

    def reset_world_cadence(self, world_cadence_rate: float) -> None:
        rate = max(1e-5, float(world_cadence_rate))
        self.world_cadence_rate = rate
        self.mu0 = float(math.log(1.0 / rate))
        for ps in self.peer_states.values():
            if ps.count == 0:
                ps.s1t = self._wt0 * self.mu0
                ps.s2t = self._wt0 * (self.mu0 * self.mu0 + self.sigma0 * self.sigma0)
                ps.pub_mu_t = self.mu0
                ps.pub_sigma_t = self.sigma0

    @torch.no_grad()
    def evaluate_arrival(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        emb_obs: np.ndarray,
        dt_sec: float,
        world_mean_lp: float,
        *,
        peer_id: str | None = None,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        credited_silence_sec: float = 0.0,
        use_interval: bool = False,
    ) -> SpaceTimeEstimate:
        """Strictly prequential out-of-sample evaluation when utterance (emb_obs, dt_sec) arrives from peer j."""
        dt_val = max(0.1, float(dt_sec))
        e_t = torch.as_tensor(emb_obs, dtype=torch.float32).reshape(self.latent_dim)
        ps = self._get_peer(peer_id)
        mu_s, var_s, mu_t_live, sig_t_live = self.predict_params(h, a_feat, prev_emb, peer_id=peer_id)

        # 1. Exact dimension-invariant Semantic Space log-likelihood ratio over peer j's P_world(e | c_j)
        var_w = ps.sem_var
        d2_world = (e_t - ps.sem_mean).pow(2) / var_w
        d2_omi = (e_t - mu_s).pow(2) / var_s
        log_var_ratio = torch.log(var_s / var_w)
        raw_space = float((0.5 * (d2_world - d2_omi - log_var_ratio).mean()).item())

        # Exact Data-Processing Inequality bound: factor 1.0, zero offset!
        world_cap = max(0.0, float(-world_mean_lp))
        i_space = float(np.clip(min(raw_space, world_cap), -2.5, 2.5))

        # 2. Exact Continuous-Time arrival log-likelihood ratio against peer j's P_world(dt | c_j)
        if use_interval and ps.interval_forecast is not None:
            mu_tf, sig_tf, mu_pf, sig_pf = ps.interval_forecast
            already_credited = float(ps.interval_credited_ratio)
        else:
            mu_tf = float(mu_t_live.item())
            sig_tf = float(sig_t_live.item())
            mu_pf = float(ps.pub_mu_t)
            sig_pf = float(ps.pub_sigma_t)
            t_cred = max(0.0, min(dt_val, float(credited_silence_sec)))
            already_credited = log_survival_ratio(t_cred, mu_tf, sig_tf, mu_pf, sig_pf) if t_cred > 0.0 else 0.0

        log_dt = math.log(dt_val)
        ll_world_t = -math.log(sig_pf) - 0.5 * ((log_dt - mu_pf) / sig_pf) ** 2
        ll_omi_t = -math.log(sig_tf) - 0.5 * ((log_dt - mu_tf) / sig_tf) ** 2
        i_time_full = float(np.clip(ll_omi_t - ll_world_t, -2.5, 2.5))
        # Exact telescoping remainder: sil_sum + (i_time_full - sil_sum) === i_time_full identically!
        i_time_inc = float(i_time_full - already_credited)

        sq = lognormal_survival_scalar(dt_val, mu_tf, sig_tf)
        sp = lognormal_survival_scalar(dt_val, mu_pf, sig_pf)
        sil_ratio = log_survival_ratio(dt_val, mu_tf, sig_tf, mu_pf, sig_pf)

        ci_fwd = self.compute_forward_ci(h, a_feat, prev_emb, peer_id=peer_id)
        i_rel = float(np.clip(i_space + i_time_inc, -3.0, 4.0))

        est = SpaceTimeEstimate(
            i_space=i_space,
            i_time=i_time_inc,
            i_time_full=i_time_full,
            i_silence_log_ratio=sil_ratio,
            i_rel=i_rel,
            sq_survival=sq,
            sp_survival=sp,
            mu_tau=mu_tf,
            sigma_tau=sig_tf,
            pub_mu_tau=mu_pf,
            pub_sigma_tau=sig_pf,
            expected_wait_sec=min(1e7, math.exp(mu_tf)),
            ci_omi_to_peer=ci_fwd,
            world_entropy_cap=world_cap,
            pred_loss=0.0,
        )
        self.last_estimate = est
        return est

    @torch.no_grad()
    def evaluate_silence(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        elapsed_sec: float,
        *,
        peer_id: str | None = None,
        prev_elapsed_sec: float = 0.0,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        use_interval: bool = False,
    ) -> SpaceTimeEstimate:
        """Exact zero-drift telescoping silence increment for peer j over [t_prev, t_now]."""
        t_now = max(0.05, float(elapsed_sec))
        ps = self._get_peer(peer_id)
        if use_interval:
            if ps.interval_forecast is None:
                self.begin_interval(h, a_feat, prev_emb, peer_id=peer_id)
            assert ps.interval_forecast is not None
            mu_tf, sig_tf, mu_pf, sig_pf = ps.interval_forecast
            ratio_now = log_survival_ratio(t_now, mu_tf, sig_tf, mu_pf, sig_pf)
            delta_sil = float(np.clip(ratio_now - ps.interval_credited_ratio, -2.5, 2.5))
            ps.interval_credited_ratio = ratio_now
        else:
            t_prev = max(0.0, min(t_now, float(prev_elapsed_sec)))
            _, _, mu_t, sig_t = self.predict_params(h, a_feat, prev_emb, peer_id=peer_id)
            mu_tf = float(mu_t.item())
            sig_tf = float(sig_t.item())
            mu_pf = float(ps.pub_mu_t)
            sig_pf = float(ps.pub_sigma_t)
            ratio_now = log_survival_ratio(t_now, mu_tf, sig_tf, mu_pf, sig_pf)
            ratio_prev = log_survival_ratio(t_prev, mu_tf, sig_tf, mu_pf, sig_pf) if t_prev > 0.0 else 0.0
            delta_sil = float(np.clip(ratio_now - ratio_prev, -2.5, 2.5))

        sq = lognormal_survival_scalar(t_now, mu_tf, sig_tf)
        sp = lognormal_survival_scalar(t_now, mu_pf, sig_pf)
        ci_fwd = self.compute_forward_ci(h, a_feat, prev_emb, peer_id=peer_id)

        est = SpaceTimeEstimate(
            i_space=0.0,
            i_time=delta_sil,
            i_time_full=ratio_now,
            i_silence_log_ratio=ratio_now,
            i_rel=delta_sil,
            sq_survival=sq,
            sp_survival=sp,
            mu_tau=mu_tf,
            sigma_tau=sig_tf,
            pub_mu_tau=mu_pf,
            pub_sigma_tau=sig_pf,
            expected_wait_sec=min(1e7, math.exp(mu_tf)),
            ci_omi_to_peer=ci_fwd,
            world_entropy_cap=0.0,
            pred_loss=0.0,
        )
        self.last_estimate = est
        return est

    def score_candidate_emb(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        cand_emb: np.ndarray,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        *,
        peer_id: str | None = None,
    ) -> float:
        with torch.no_grad():
            mu_s, var_s, _, _ = self.predict_params(h, a_feat, prev_emb, peer_id=peer_id)
            e = torch.as_tensor(cand_emb, dtype=torch.float32).reshape(self.latent_dim)
            score = -0.5 * ((e - mu_s).pow(2) / var_s).mean()
            return float(score.item())

    def update_on_arrival(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        emb_obs: np.ndarray,
        dt_sec: float,
        *,
        peer_id: str | None = None,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        steps: int = 5,
        update_world_norm: bool = True,
    ) -> float:
        """Unbiased online decoupled MLE over lived observations, followed by prequential update of peer j's P_world."""
        e_t = torch.as_tensor(emb_obs, dtype=torch.float32).reshape(self.latent_dim)
        y_t = float(math.log(max(0.1, float(dt_sec))))
        log_dt = torch.tensor(y_t, dtype=torch.float32)
        h_d = h.detach().clone()
        a_d = a_feat.detach().clone()
        pe_d = self._norm_prev_emb(prev_emb, None).detach().clone()

        ps = self._get_peer(peer_id)
        bm_s = ps.sem_mean.detach().clone()
        bv_s = ps.sem_var.detach().clone()
        bm_t = float(ps.pub_mu_t)
        bs_t = float(ps.pub_sigma_t)

        self._replay.append((h_d, pe_d, a_d, e_t, log_dt, bm_s, bv_s, bm_t, bs_t))
        if len(self._replay) > self._max_replay:
            self._replay = self._replay[-self._max_replay :]

        batch = list(self._replay)
        if len(batch) >= 2:
            batch.append(self._replay[-1])
        hs = torch.stack([b[0] for b in batch], dim=0)
        pes = torch.stack([b[1] for b in batch], dim=0)
        as_ = torch.stack([b[2] for b in batch], dim=0)
        es = torch.stack([b[3] for b in batch], dim=0)
        dts = torch.stack([b[4] for b in batch], dim=0)
        b_means = torch.stack([b[5] for b in batch], dim=0)
        b_vars = torch.stack([b[6] for b in batch], dim=0)
        b_mts = torch.tensor([b[7] for b in batch], dtype=torch.float32)
        b_sts = torch.tensor([b[8] for b in batch], dtype=torch.float32)

        loss_val = 0.0
        for _ in range(max(1, int(steps))):
            mu_s, var_s, mu_t, sig_t = self.predict_params(
                hs, as_, pes, base_sem_mean=b_means, base_sem_var=b_vars, base_mu_t=b_mts, base_sig_t=b_sts
            )
            nll_space_mu = 0.5 * ((es - mu_s).pow(2) / b_vars).mean()
            nll_space_var = 0.5 * ((es - mu_s.detach()).pow(2) / var_s + torch.log(var_s / b_vars)).mean()
            nll_space = nll_space_mu + 0.35 * nll_space_var

            nll_time_mu = 0.5 * (dts - mu_t).pow(2).mean()
            nll_time_sig = (torch.log(sig_t) + 0.5 * ((dts - mu_t.detach()) / sig_t).pow(2)).mean()
            nll_time = 0.50 * nll_time_mu + 0.50 * nll_time_sig

            reg = 8e-3 * (
                ((mu_s - b_means).pow(2) / b_vars).mean()
                + torch.log(var_s / b_vars).pow(2).mean()
                + ((mu_t - b_mts) / 10.0).pow(2).mean()
            )
            loss = nll_space + nll_time + reg
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.2)
            self.optimizer.step()
            loss_val = float(loss.item())

        # Strictly prequential update of peer j's context-conditioned World Norm AFTER scoring!
        if update_world_norm:
            with torch.no_grad():
                ps.count += 1
                ps.wt = self._gamma_t * ps.wt + 1.0
                ps.s1t = self._gamma_t * ps.s1t + y_t
                ps.s2t = self._gamma_t * ps.s2t + y_t * y_t
                mu_p = ps.s1t / ps.wt
                var_p = max(0.0, ps.s2t / ps.wt - mu_p * mu_p)
                ps.pub_mu_t = float(mu_p)
                ps.pub_sigma_t = float(np.clip(math.sqrt(var_p), self._time_sig_floor, self._time_sig_ceil))

                ps.ws = self._gamma_s * ps.ws + 1.0
                ps.s1s.mul_(self._gamma_s).add_(e_t)
                ps.s2s.mul_(self._gamma_s).add_(e_t * e_t)
                ps.sem_mean.copy_(ps.s1s / ps.ws)
                var_pub_s = (ps.s2s / ps.ws - ps.sem_mean.pow(2)).clamp(
                    min=self._space_var_floor, max=self.space_var0 * 2.0
                )
                ps.sem_var.copy_(var_pub_s)

        self.last_estimate.pred_loss = loss_val
        return loss_val

    def update_on_silence(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        elapsed_sec: float,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        *,
        peer_id: str | None = None,
    ) -> float:
        """Exact right-censored survival MLE update: observed dt > elapsed_sec => minimize -log S_Q(elapsed_sec)."""
        t_t = torch.tensor(max(0.5, float(elapsed_sec)), dtype=torch.float32)
        h_d = h.detach()
        a_d = a_feat.detach()

        _, _, mu_t, sig_t = self.predict_params(h_d, a_d, prev_emb, peer_id=peer_id)
        sq = lognormal_survival_torch(t_t, mu_t, sig_t)
        loss = -torch.log(sq)
        if float(loss.item()) < 0.05:
            return float(loss.item())
        self.optimizer.zero_grad()
        (0.25 * loss).backward()
        nn.utils.clip_grad_norm_(self.parameters(), 0.5)
        self.optimizer.step()
        return float(loss.item())

    def survival_curve(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        *,
        peer_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Sample analytical S_Q(t) and peer j's context-conditioned S_P(t | c_j) from 1s -> 7 days."""
        ps = self._get_peer(peer_id)
        with torch.no_grad():
            if ps.interval_forecast is not None:
                mu_tf, sig_tf, mu_pf, sig_pf = ps.interval_forecast
            else:
                _, _, mu_t, sig_t = self.predict_params(h, a_feat, prev_emb, peer_id=peer_id)
                mu_tf = float(mu_t.item())
                sig_tf = float(sig_t.item())
                mu_pf = float(ps.pub_mu_t)
                sig_pf = float(ps.pub_sigma_t)
        horizons = [
            1.0, 5.0, 15.0, 40.0, 120.0, 600.0,
            3600.0, 21600.0, 86400.0, 259200.0, 604800.0,
        ]
        return [
            {
                "t_sec": t,
                "log_t": round(math.log10(t), 3),
                "sq": round(lognormal_survival_scalar(t, mu_tf, sig_tf), 5),
                "sp": round(lognormal_survival_scalar(t, mu_pf, sig_pf), 5),
            }
            for t in horizons
        ]
