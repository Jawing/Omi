"""Continuous-time 3-component Log-Normal mixture timing model over model hidden states.

Models per-peer inter-arrival times as a zero-initialized residual over each peer's empirical baseline:
  q(dt | h_ctx, mode) = sum_m pi_m * LogNormal(dt; mu_m, sigma_m).
Supports underflow-safe Mill's-ratio survival, prequential interval telescoping, and per-peer isolation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SQRT2 = math.sqrt(2.0)


@dataclass
class SpaceTimeEstimate:
    """Single prequential Space + Continuous-Time evaluation (I_space from token Q_omi/P_world + I_time from mixture)."""

    i_space: float = 0.0
    i_speech: float = 0.0
    i_adapt: float = 0.0
    i_time: float = 0.0
    i_time_full: float = 0.0
    i_silence_log_ratio: float = 0.0
    i_rel: float = 0.0
    sq_survival: float = 1.0
    sp_survival: float = 1.0
    mu_tau: float = 2.9957
    sigma_tau: float = 2.20
    pub_mu_tau: float = 2.9957
    pub_sigma_tau: float = 2.20
    expected_wait_sec: float = 20.0
    ci_omi_to_peer: float = 0.0
    world_entropy_cap: float = 0.0
    kl_space: float = 0.0
    pred_loss: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}


@dataclass
class PeerWorldState:
    """Independent context-conditioned temporal World Norm P_world(dt_j | c_j) & frozen prequential forecast."""

    wt: float
    s1t: float
    s2t: float
    pub_mu_t: float
    pub_sigma_t: float
    count: int = 0
    # Frozen forecast: (pis_q, mus_q, sigs_q, mu_p, sig_p)
    interval_forecast: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float, float] | None = None
    interval_credited_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wt": float(self.wt),
            "s1t": float(self.s1t),
            "s2t": float(self.s2t),
            "pub_mu_t": float(self.pub_mu_t),
            "pub_sigma_t": float(self.pub_sigma_t),
            "count": int(self.count),
            "interval_forecast": (
                [list(self.interval_forecast[0]), list(self.interval_forecast[1]), list(self.interval_forecast[2]), self.interval_forecast[3], self.interval_forecast[4]]
                if self.interval_forecast is not None
                else None
            ),
            "interval_credited_ratio": float(self.interval_credited_ratio),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PeerWorldState:
        fc = d.get("interval_forecast")
        parsed_fc = None
        if isinstance(fc, list) and len(fc) == 5:
            parsed_fc = (
                tuple(float(x) for x in fc[0]),
                tuple(float(x) for x in fc[1]),
                tuple(float(x) for x in fc[2]),
                float(fc[3]),
                float(fc[4]),
            )
        return cls(
            wt=float(d["wt"]),
            s1t=float(d["s1t"]),
            s2t=float(d["s2t"]),
            pub_mu_t=float(d["pub_mu_t"]),
            pub_sigma_t=float(d["pub_sigma_t"]),
            count=int(d.get("count", 0)),
            interval_forecast=parsed_fc,
            interval_credited_ratio=float(d.get("interval_credited_ratio", 0.0)),
        )


def lognormal_survival_scalar(t_sec: float, mu: float, sigma: float) -> float:
    if t_sec <= 0.0:
        return 1.0 - 1e-7
    log_t = math.log(max(1e-3, float(t_sec)))
    z = (log_t - float(mu)) / (_SQRT2 * max(1e-3, float(sigma)))
    return float(min(1.0 - 1e-7, max(1e-7, 0.5 * math.erfc(z))))


def log_lognormal_survival_scalar(t_sec: float, mu: float, sigma: float) -> float:
    """Exact log S(t) = log(0.5 * erfc(z)) without tail underflow: exact Mill's ratio asymptotic for z > 4.5."""
    if t_sec <= 0.0:
        return 0.0
    log_t = math.log(max(1e-3, float(t_sec)))
    z = (log_t - float(mu)) / (_SQRT2 * max(1e-3, float(sigma)))
    if z <= 4.5:
        return math.log(max(1e-300, 0.5 * math.erfc(z)))
    return -z * z - math.log(2.0 * math.sqrt(math.pi) * z) + math.log(max(0.5, 1.0 - 0.5 / (z * z)))


def _logsumexp_list(vals: list[float]) -> float:
    m = max(vals)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))


def mixture_survival_scalar(t_sec: float, pis: tuple[float, ...], mus: tuple[float, ...], sigs: tuple[float, ...]) -> float:
    if t_sec <= 0.0:
        return 1.0 - 1e-7
    val = sum(p * lognormal_survival_scalar(t_sec, mu, sg) for p, mu, sg in zip(pis, mus, sigs))
    return float(min(1.0 - 1e-7, max(1e-7, val)))


def mixture_log_survival_scalar(t_sec: float, pis: tuple[float, ...], mus: tuple[float, ...], sigs: tuple[float, ...]) -> float:
    if t_sec <= 0.0:
        return 0.0
    terms = [math.log(max(1e-12, p)) + log_lognormal_survival_scalar(t_sec, mu, sg) for p, mu, sg in zip(pis, mus, sigs)]
    return _logsumexp_list(terms)


def mixture_log_density_core_scalar(dt_sec: float, pis: tuple[float, ...], mus: tuple[float, ...], sigs: tuple[float, ...]) -> float:
    """Exact log-density up to shared additive constant (-log(dt) - 0.5*log(2*pi)) that cancels in log(q/p)."""
    log_dt = math.log(max(0.1, float(dt_sec)))
    terms = [
        math.log(max(1e-12, p)) - math.log(max(1e-3, sg)) - 0.5 * ((log_dt - mu) / max(1e-3, sg)) ** 2
        for p, mu, sg in zip(pis, mus, sigs)
    ]
    return _logsumexp_list(terms)


def mixture_log_survival_ratio(
    t_sec: float,
    pis_q: tuple[float, ...],
    mus_q: tuple[float, ...],
    sigs_q: tuple[float, ...],
    mu_p: float,
    sig_p: float,
) -> float:
    if t_sec <= 0.0:
        return 0.0
    lsq = mixture_log_survival_scalar(t_sec, pis_q, mus_q, sigs_q)
    lsp = log_lognormal_survival_scalar(t_sec, mu_p, sig_p)
    return float(np.clip(lsq - lsp, -2.5, 2.5))


def lognormal_survival_torch(t_sec: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    log_t = torch.log(t_sec.clamp(min=1e-3))
    z = (log_t - mu) / (_SQRT2 * sigma.clamp(min=1e-3))
    return (0.5 * torch.erfc(z)).clamp(min=1e-7, max=1.0 - 1e-7)


class ContinuousTimeModel(nn.Module):
    """Per-peer 3-Component Log-Normal Mixture conditioned directly on real LLM hidden state h_ctx."""

    def __init__(
        self,
        ctx_dim: int = 576,
        num_modes: int = 2,
        n_components: int = 3,
        hidden_dim: int = 48,
        world_cadence_rate: float = 0.05,
        lr: float = 5.0e-3,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.num_modes = int(num_modes)
        self.n_components = max(1, int(n_components))
        self.hidden_dim = int(hidden_dim)
        self.world_cadence_rate = max(1e-5, float(world_cadence_rate))
        self.lr = float(lr)

        self.mu0 = float(math.log(1.0 / self.world_cadence_rate))
        self.sigma0 = 2.20
        self._time_sig_floor = 0.35
        self._time_sig_ceil = 2.60
        self._gamma_t = 0.62
        self._wt0 = 0.12

        self.peer_states: dict[str, PeerWorldState] = {}
        self.default_peer_id: str = "default"
        self._get_peer(self.default_peer_id)

        torch.manual_seed(int(seed))
        self._build_net()

        self._replay: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = []
        self._max_replay = 24
        self.last_estimate = SpaceTimeEstimate(
            mu_tau=self.mu0,
            sigma_tau=self.sigma0,
            pub_mu_tau=self.mu0,
            pub_sigma_tau=self.sigma0,
            expected_wait_sec=math.exp(self.mu0),
        )

    def _build_net(self) -> None:
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, self.hidden_dim),
            nn.SiLU(),
        )
        # Input to component branches: [proj(h_ctx) (H), mode_onehot (num_modes), pub_t_norm (2)]
        branch_in = self.hidden_dim + self.num_modes + 2
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(branch_in, 24),
                    nn.SiLU(),
                )
                for _ in range(self.n_components)
            ]
        )
        # Strictly zero-initialized residual heads -> EXACT neutral birth (q === p_world at step 0!)
        # Distinct random hidden branches break symmetry immediately on step-1 backprop!
        self.out_heads = nn.ModuleList([nn.Linear(24, 3) for _ in range(self.n_components)])
        for head in self.out_heads:
            assert isinstance(head, nn.Linear)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.optimizer = self._make_optimizer()

    def _make_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            [
                {"params": list(self.ctx_proj.parameters()), "weight_decay": 5e-2},
                {"params": list(self.branches.parameters()), "weight_decay": 2e-2},
                {"params": list(self.out_heads.parameters()), "weight_decay": 5e-2},
            ],
            lr=self.lr,
        )

    def resize_ctx_dim(self, new_ctx_dim: int, *, force: bool = False) -> None:
        if int(new_ctx_dim) == self.ctx_dim and not force:
            return
        self.ctx_dim = int(new_ctx_dim)
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self._replay.clear()
        self.optimizer = self._make_optimizer()

    def _fit_ctx(self, h_ctx: torch.Tensor | np.ndarray | None, batch_shape: int | None) -> torch.Tensor:
        if h_ctx is None:
            return torch.zeros((batch_shape, self.ctx_dim), dtype=torch.float32) if batch_shape is not None else torch.zeros(self.ctx_dim, dtype=torch.float32)
        t = torch.as_tensor(h_ctx, dtype=torch.float32)
        if t.dim() == 1:
            if t.numel() < self.ctx_dim:
                t = F.pad(t, (0, self.ctx_dim - t.numel()))
            elif t.numel() > self.ctx_dim:
                t = t[: self.ctx_dim]
            return t.unsqueeze(0).expand(batch_shape, -1) if batch_shape is not None else t
        if t.shape[-1] < self.ctx_dim:
            t = F.pad(t, (0, self.ctx_dim - t.shape[-1]))
        elif t.shape[-1] > self.ctx_dim:
            t = t[..., : self.ctx_dim]
        return t

    def _fit_mode(self, mode_oh: torch.Tensor | np.ndarray | int | None, batch_shape: int | None) -> torch.Tensor:
        if isinstance(mode_oh, int):
            v = torch.zeros(self.num_modes, dtype=torch.float32)
            v[int(np.clip(mode_oh, 0, self.num_modes - 1))] = 1.0
            return v.unsqueeze(0).expand(batch_shape, -1) if batch_shape is not None else v
        if mode_oh is None:
            v = torch.zeros(self.num_modes, dtype=torch.float32)
            return v.unsqueeze(0).expand(batch_shape, -1) if batch_shape is not None else v
        t = torch.as_tensor(mode_oh, dtype=torch.float32)
        if t.dim() == 1:
            t = F.pad(t, (0, self.num_modes - t.numel())) if t.numel() < self.num_modes else t[: self.num_modes]
            return t.unsqueeze(0).expand(batch_shape, -1) if batch_shape is not None else t
        return t[..., : self.num_modes]

    def _new_peer_state(self) -> PeerWorldState:
        return PeerWorldState(
            wt=self._wt0,
            s1t=self._wt0 * self.mu0,
            s2t=self._wt0 * (self.mu0 * self.mu0 + self.sigma0 * self.sigma0),
            pub_mu_t=self.mu0,
            pub_sigma_t=self.sigma0,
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

    @property
    def pub_mu_t(self) -> float:
        return self._get_peer(self.default_peer_id).pub_mu_t

    @property
    def pub_sigma_t(self) -> float:
        return self._get_peer(self.default_peer_id).pub_sigma_t

    def _predict_mixture_core(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        *,
        peer_id: str | None = None,
        base_mu_t: torch.Tensor | float | None = None,
        base_sig_t: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pis, mus, sigmas, raw_l2_mean) as exact zero-init residual over peer j's P_world(dt)."""
        h_raw = torch.as_tensor(h_ctx, dtype=torch.float32)
        squeeze = h_raw.dim() == 1
        bsz = 1 if squeeze else int(h_raw.shape[0])
        hc = self._fit_ctx(h_raw, bsz)
        mo = self._fit_mode(mode_oh, bsz)
        ps = self._get_peer(peer_id)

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

        t_base = torch.stack([(b_mt - self.mu0) / 10.0, torch.log(b_st.clamp(min=0.1) / self.sigma0)], dim=-1)
        feat = torch.cat([self.ctx_proj(hc), mo, t_base], dim=-1)

        logits_list: list[torch.Tensor] = []
        mu_list: list[torch.Tensor] = []
        sig_list: list[torch.Tensor] = []
        raw_sq_terms: list[torch.Tensor] = []
        for br, hd in zip(self.branches, self.out_heads):
            raw = hd(br(feat))  # [B, 3]
            raw_sq_terms.append(raw.pow(2).mean())
            logits_list.append(3.0 * torch.tanh(0.60 * raw[:, 0]))
            x_mu = 0.28 * raw[:, 1]
            # Exact neutral birth at x_mu=0 (mu == b_mt), smoothly transitioning to absolute log-duration as |x_mu| grows
            mu_comp = self.mu0 + (b_mt - self.mu0) / (1.0 + 2.0 * x_mu * x_mu) + 12.0 * (x_mu / torch.sqrt(1.0 + x_mu * x_mu))
            mu_list.append(mu_comp)
            sig_list.append((b_st * torch.exp(1.2 * torch.tanh(0.45 * raw[:, 2]))).clamp(min=self._time_sig_floor, max=self._time_sig_ceil))

        pis = F.softmax(torch.stack(logits_list, dim=-1), dim=-1)
        mus = torch.stack(mu_list, dim=-1)
        sigs = torch.stack(sig_list, dim=-1)
        raw_reg = torch.stack(raw_sq_terms).mean()
        if squeeze:
            return pis[0], mus[0], sigs[0], raw_reg
        return pis, mus, sigs, raw_reg

    def predict_mixture(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        *,
        peer_id: str | None = None,
        base_mu_t: torch.Tensor | float | None = None,
        base_sig_t: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pis [B, M], mus [B, M], sigmas [B, M]) as exact zero-init residual over peer j's P_world(dt)."""
        pis, mus, sigs, _ = self._predict_mixture_core(
            h_ctx, mode_oh, peer_id=peer_id, base_mu_t=base_mu_t, base_sig_t=base_sig_t
        )
        return pis, mus, sigs

    @staticmethod
    def _summary_mu_sig(pis: tuple[float, ...], mus: tuple[float, ...], sigs: tuple[float, ...]) -> tuple[float, float]:
        mu_bar = sum(p * m for p, m in zip(pis, mus))
        var_bar = sum(p * (s * s + (m - mu_bar) ** 2) for p, m, s in zip(pis, mus, sigs))
        return float(mu_bar), float(math.sqrt(max(1e-4, var_bar)))

    @torch.no_grad()
    def begin_interval(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        *,
        peer_id: str | None = None,
    ) -> None:
        """Freeze prequential mixture forecast for peer j at interval start (guarantees exact zero-drift telescoping)."""
        ps = self._get_peer(peer_id)
        pis, mus, sigs = self.predict_mixture(h_ctx, mode_oh, peer_id=peer_id)
        ps.interval_forecast = (
            tuple(float(x) for x in pis.tolist()),
            tuple(float(x) for x in mus.tolist()),
            tuple(float(x) for x in sigs.tolist()),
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

    def peer_cadence_rate(self, peer_id: str | None = None) -> float:
        """Adaptive baseline cadence rate lambda_j = exp(-pub_mu_t) in Hz for peer j."""
        ps = self._get_peer(peer_id)
        return float(np.clip(math.exp(-float(ps.pub_mu_t)), 1.0 / (7.0 * 86400.0), 0.5))

    @torch.no_grad()
    def evaluate_arrival(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        dt_sec: float,
        *,
        i_space: float = 0.0,
        i_speech: float = 0.0,
        i_adapt: float = 0.0,
        world_entropy_cap: float = 0.0,
        kl_space: float = 0.0,
        peer_id: str | None = None,
        credited_silence_sec: float = 0.0,
        use_interval: bool = False,
    ) -> SpaceTimeEstimate:
        """Combine exact uncancelled token-level I_space with exact prequential continuous-time mixture I_time."""
        dt_val = max(0.1, float(dt_sec))
        ps = self._get_peer(peer_id)

        if use_interval and ps.interval_forecast is not None:
            pis_q, mus_q, sigs_q, mu_pf, sig_pf = ps.interval_forecast
            already_credited = float(ps.interval_credited_ratio)
        else:
            pis_t, mus_t, sigs_t = self.predict_mixture(h_ctx, mode_oh, peer_id=peer_id)
            pis_q = tuple(float(x) for x in pis_t.tolist())
            mus_q = tuple(float(x) for x in mus_t.tolist())
            sigs_q = tuple(float(x) for x in sigs_t.tolist())
            mu_pf = float(ps.pub_mu_t)
            sig_pf = float(ps.pub_sigma_t)
            t_cred = max(0.0, min(dt_val, float(credited_silence_sec)))
            already_credited = (
                mixture_log_survival_ratio(t_cred, pis_q, mus_q, sigs_q, mu_pf, sig_pf) if t_cred > 0.0 else 0.0
            )

        log_dt = math.log(dt_val)
        ll_world_t = -math.log(sig_pf) - 0.5 * ((log_dt - mu_pf) / sig_pf) ** 2
        ll_omi_t = mixture_log_density_core_scalar(dt_val, pis_q, mus_q, sigs_q)
        i_time_full = float(np.clip(ll_omi_t - ll_world_t, -2.5, 2.5))
        i_time_inc = float(i_time_full - already_credited)

        sq = mixture_survival_scalar(dt_val, pis_q, mus_q, sigs_q)
        sp = lognormal_survival_scalar(dt_val, mu_pf, sig_pf)
        sil_ratio = mixture_log_survival_ratio(dt_val, pis_q, mus_q, sigs_q, mu_pf, sig_pf)
        mu_bar, sig_bar = self._summary_mu_sig(pis_q, mus_q, sigs_q)

        # Causal diagnostic: forward speech influence (already inside i_space) + timing mode sensitivity
        ci_time = self.compute_timing_forward_ci(h_ctx, mode_oh, peer_id=peer_id)
        ci_total = float(np.clip(max(0.0, float(i_speech)) + ci_time, 0.0, 4.0))
        i_rel = float(np.clip(float(i_space) + i_time_inc, -3.5, 4.5))

        est = SpaceTimeEstimate(
            i_space=float(i_space),
            i_speech=float(i_speech),
            i_adapt=float(i_adapt),
            i_time=i_time_inc,
            i_time_full=i_time_full,
            i_silence_log_ratio=sil_ratio,
            i_rel=i_rel,
            sq_survival=sq,
            sp_survival=sp,
            mu_tau=mu_bar,
            sigma_tau=sig_bar,
            pub_mu_tau=mu_pf,
            pub_sigma_tau=sig_pf,
            expected_wait_sec=min(1e7, math.exp(mu_bar)),
            ci_omi_to_peer=ci_total,
            world_entropy_cap=float(world_entropy_cap),
            kl_space=float(kl_space),
            pred_loss=0.0,
        )
        self.last_estimate = est
        return est

    @torch.no_grad()
    def evaluate_silence(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        elapsed_sec: float,
        *,
        peer_id: str | None = None,
        prev_elapsed_sec: float = 0.0,
        use_interval: bool = False,
    ) -> SpaceTimeEstimate:
        """Exact zero-drift telescoping silence survival increment for peer j over [t_prev, t_now]."""
        t_now = max(0.05, float(elapsed_sec))
        ps = self._get_peer(peer_id)
        if use_interval:
            if ps.interval_forecast is None:
                self.begin_interval(h_ctx, mode_oh, peer_id=peer_id)
            assert ps.interval_forecast is not None
            pis_q, mus_q, sigs_q, mu_pf, sig_pf = ps.interval_forecast
            ratio_now = mixture_log_survival_ratio(t_now, pis_q, mus_q, sigs_q, mu_pf, sig_pf)
            delta_sil = float(np.clip(ratio_now - ps.interval_credited_ratio, -2.5, 2.5))
            ps.interval_credited_ratio = ratio_now
        else:
            t_prev = max(0.0, min(t_now, float(prev_elapsed_sec)))
            pis_t, mus_t, sigs_t = self.predict_mixture(h_ctx, mode_oh, peer_id=peer_id)
            pis_q = tuple(float(x) for x in pis_t.tolist())
            mus_q = tuple(float(x) for x in mus_t.tolist())
            sigs_q = tuple(float(x) for x in sigs_t.tolist())
            mu_pf = float(ps.pub_mu_t)
            sig_pf = float(ps.pub_sigma_t)
            ratio_now = mixture_log_survival_ratio(t_now, pis_q, mus_q, sigs_q, mu_pf, sig_pf)
            ratio_prev = mixture_log_survival_ratio(t_prev, pis_q, mus_q, sigs_q, mu_pf, sig_pf) if t_prev > 0.0 else 0.0
            delta_sil = float(np.clip(ratio_now - ratio_prev, -2.5, 2.5))

        sq = mixture_survival_scalar(t_now, pis_q, mus_q, sigs_q)
        sp = lognormal_survival_scalar(t_now, mu_pf, sig_pf)
        mu_bar, sig_bar = self._summary_mu_sig(pis_q, mus_q, sigs_q)
        ci_time = self.compute_timing_forward_ci(h_ctx, mode_oh, peer_id=peer_id)

        est = SpaceTimeEstimate(
            i_space=0.0,
            i_time=delta_sil,
            i_time_full=ratio_now,
            i_silence_log_ratio=ratio_now,
            i_rel=delta_sil,
            sq_survival=sq,
            sp_survival=sp,
            mu_tau=mu_bar,
            sigma_tau=sig_bar,
            pub_mu_tau=mu_pf,
            pub_sigma_tau=sig_pf,
            expected_wait_sec=min(1e7, math.exp(mu_bar)),
            ci_omi_to_peer=ci_time,
            world_entropy_cap=0.0,
            kl_space=0.0,
            pred_loss=0.0,
        )
        self.last_estimate = est
        return est

    @torch.no_grad()
    def compute_timing_forward_ci(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        *,
        peer_id: str | None = None,
    ) -> float:
        pis1, mus1, sigs1 = self.predict_mixture(h_ctx, mode_oh, peer_id=peer_id)
        pis0, mus0, sigs0 = self.predict_mixture(h_ctx, torch.zeros(self.num_modes, dtype=torch.float32), peer_id=peer_id)
        mu1, s1 = self._summary_mu_sig(tuple(pis1.tolist()), tuple(mus1.tolist()), tuple(sigs1.tolist()))
        mu0, s0 = self._summary_mu_sig(tuple(pis0.tolist()), tuple(mus0.tolist()), tuple(sigs0.tolist()))
        kl = math.log(max(1e-4, s0) / max(1e-4, s1)) + (s1 * s1 + (mu1 - mu0) ** 2) / (2.0 * max(1e-4, s0) ** 2) - 0.5
        return float(np.clip(max(0.0, kl), 0.0, 4.0))

    def update_on_arrival(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        dt_sec: float,
        *,
        peer_id: str | None = None,
        steps: int = 5,
        update_world_norm: bool = True,
        update_residual: bool = True,
    ) -> float:
        """Update the timing mixture over replay and update peer baseline moments."""
        y_t = float(math.log(max(0.1, float(dt_sec))))
        log_dt = torch.tensor(y_t, dtype=torch.float32)
        hc_d = self._fit_ctx(h_ctx, None).detach().clone()
        mo_d = self._fit_mode(mode_oh, None).detach().clone()

        ps = self._get_peer(peer_id)
        bm_t = float(ps.pub_mu_t)
        bs_t = float(ps.pub_sigma_t)

        loss_val = 0.0
        if update_residual:
            if update_world_norm:
                self._replay.append((hc_d, mo_d, log_dt, bm_t, bs_t))
                if len(self._replay) > self._max_replay:
                    self._replay = self._replay[-self._max_replay :]
                batch = list(self._replay)
                if len(batch) >= 2:
                    batch.append(self._replay[-1])
            else:
                batch = [(hc_d, mo_d, log_dt, bm_t, bs_t)]

            hcs = torch.stack([b[0] for b in batch], dim=0)
            mos = torch.stack([b[1] for b in batch], dim=0)
            dts = torch.stack([b[2] for b in batch], dim=0)
            b_mts = torch.tensor([b[3] for b in batch], dtype=torch.float32)
            b_sts = torch.tensor([b[4] for b in batch], dtype=torch.float32)

            for _ in range(max(1, int(steps))):
                pis, mus, sigs, raw_reg = self._predict_mixture_core(hcs, mos, base_mu_t=b_mts, base_sig_t=b_sts)
                comp_ll = (
                    torch.log(pis.clamp(min=1e-7))
                    - torch.log(sigs)
                    - 0.5 * ((dts.unsqueeze(-1) - mus) / sigs).pow(2)
                )
                nll_mix = -torch.logsumexp(comp_ll, dim=-1).mean()
                loss = nll_mix + 0.03 * raw_reg
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                self.optimizer.step()
                loss_val = float(loss.item())

        if update_world_norm:
            ps.count += 1
            ps.wt = self._gamma_t * ps.wt + 1.0
            ps.s1t = self._gamma_t * ps.s1t + y_t
            ps.s2t = self._gamma_t * ps.s2t + y_t * y_t
            mu_p = ps.s1t / ps.wt
            var_p = max(0.0, ps.s2t / ps.wt - mu_p * mu_p)
            ps.pub_mu_t = float(mu_p)
            ps.pub_sigma_t = float(np.clip(math.sqrt(var_p), self._time_sig_floor, self._time_sig_ceil))

        self.last_estimate.pred_loss = loss_val
        return loss_val

    def update_on_silence(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        elapsed_sec: float,
        *,
        peer_id: str | None = None,
    ) -> float:
        """Exact right-censored mixture survival MLE anchored by arrival replay to prevent catastrophic forgetting."""
        t_t = torch.tensor(max(0.5, float(elapsed_sec)), dtype=torch.float32)
        pis, mus, sigs = self.predict_mixture(self._fit_ctx(h_ctx, None).detach(), self._fit_mode(mode_oh, None).detach(), peer_id=peer_id)
        s_comps = lognormal_survival_torch(t_t, mus, sigs)
        sq = (pis * s_comps).sum().clamp(min=1e-7)
        surv_loss = -torch.log(sq)
        if float(surv_loss.item()) < 0.05:
            return float(surv_loss.item())
        total_loss = 0.25 * surv_loss
        if self._replay:
            hcs = torch.stack([b[0] for b in self._replay], dim=0)
            mos = torch.stack([b[1] for b in self._replay], dim=0)
            dts = torch.stack([b[2] for b in self._replay], dim=0)
            b_mts = torch.tensor([b[3] for b in self._replay], dtype=torch.float32)
            b_sts = torch.tensor([b[4] for b in self._replay], dtype=torch.float32)
            r_pis, r_mus, r_sigs = self.predict_mixture(hcs, mos, base_mu_t=b_mts, base_sig_t=b_sts)
            comp_ll = (
                torch.log(r_pis.clamp(min=1e-7))
                - torch.log(r_sigs)
                - 0.5 * ((dts.unsqueeze(-1) - r_mus) / r_sigs).pow(2)
            )
            total_loss = total_loss + 0.5 * (-torch.logsumexp(comp_ll, dim=-1).mean())
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 0.5)
        self.optimizer.step()
        return float(surv_loss.item())

    def survival_curve(
        self,
        h_ctx: torch.Tensor | np.ndarray,
        mode_oh: torch.Tensor | np.ndarray | int,
        *,
        peer_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Sample exact analytical 3-component mixture S_Q(t) vs peer j's S_P(t | c_j) from 1s -> 7 days."""
        ps = self._get_peer(peer_id)
        with torch.no_grad():
            if ps.interval_forecast is not None:
                pis_q, mus_q, sigs_q, mu_pf, sig_pf = ps.interval_forecast
            else:
                pis_t, mus_t, sigs_t = self.predict_mixture(h_ctx, mode_oh, peer_id=peer_id)
                pis_q = tuple(float(x) for x in pis_t.tolist())
                mus_q = tuple(float(x) for x in mus_t.tolist())
                sigs_q = tuple(float(x) for x in sigs_t.tolist())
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
                "sq": round(mixture_survival_scalar(t, pis_q, mus_q, sigs_q), 5),
                "sp": round(lognormal_survival_scalar(t, mu_pf, sig_pf), 5),
            }
            for t in horizons
        ]

    def export_state(self) -> dict[str, Any]:
        return {
            "ctx_dim": self.ctx_dim,
            "num_modes": self.num_modes,
            "model_state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "peer_states": {k: ps.to_dict() for k, ps in self.peer_states.items()},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self._replay.clear()
        saved_dim = int(state.get("ctx_dim", self.ctx_dim))
        if saved_dim != self.ctx_dim:
            self.resize_ctx_dim(saved_dim)
        ms = state.get("model_state") or {}
        if ms:
            cur = self.state_dict()
            compatible = {k: v for k, v in ms.items() if k in cur and tuple(v.shape) == tuple(cur[k].shape)}
            if compatible:
                self.load_state_dict(compatible, strict=False)
        if state.get("peer_states"):
            self.peer_states = {k: PeerWorldState.from_dict(v) for k, v in state["peer_states"].items()}
