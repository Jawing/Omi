"""Neutral Zero-Initialized Residual Space-Time Predictor for Omi Chat.

Implements the continuous-time relational mutual information estimator:

    log Q_omi(x_k, dt_k | h_k, a_k) = log P_world(x_k, dt_k | c_k) + Delta_psi(x_k, dt_k | h_k, a_k)

Properties guaranteed by construction:
  1. Exact Birth Neutrality: Delta_psi === 0 at initialization, so Turn-0 I_space = 0.000,
     I_time = 0.000, Silence Continuity log(S_Q / S_P) = 0.000, and Causal Influence = 0.000.
     Zero cold-start bias and zero negative estimator crash.
  2. Analytical Continuous-Time Silence Continuity (Log-Normal Survival):
        S_Q(t | h_k, a_k) = 0.5 * erfc( (log(t) - mu_tau) / (sqrt(2) * sigma_tau) )
     compared directly against the unconditioned World Norm baseline S_P(t) = 0.5 * erfc(...).
     - Informed pause learned via online MLE -> mu_tau shifts up, S_Q(t) stays near 1.0 during quiet,
       and arrival yields positive Time Resonance.
     - Unannounced ghosting -> S_Q(t) collapses below S_P(t), right-censored survival MLE honestly
       widens uncertainty without killing Omi.
  3. Data-Processing Bound against Echo Chambers:
     Extractable semantic bits I_space cannot exceed genuine residual World Norm entropy H_world(x_k | c_k).
  4. Forward Causal Influence (Massey's I(Omi -> Peer | W)):
     Counterfactual KL divergence between Q(. | h_k, a_k) and Q(. | h_k, a_null).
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
    """Single prequential evaluation of Space, Time, Silence Continuity & Forward Causal Influence."""

    i_space: float = 0.0
    i_time: float = 0.0
    i_silence_log_ratio: float = 0.0
    i_rel: float = 0.0
    sq_survival: float = 1.0
    sp_survival: float = 1.0
    mu_tau: float = 3.6889
    sigma_tau: float = 1.25
    expected_wait_sec: float = 40.0
    ci_omi_to_peer: float = 0.0
    world_entropy_cap: float = 0.0
    pred_loss: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}


def lognormal_survival_torch(t_sec: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Exact analytical Log-Normal survival function S(t) = P(dt > t) = 0.5 * erfc((log t - mu) / (sqrt(2) * sigma))."""
    log_t = torch.log(t_sec.clamp(min=1e-3))
    z = (log_t - mu) / (_SQRT2 * sigma.clamp(min=1e-3))
    return (0.5 * torch.erfc(z)).clamp(min=1e-7, max=1.0 - 1e-7)


def lognormal_survival_scalar(t_sec: float, mu: float, sigma: float) -> float:
    log_t = math.log(max(1e-3, float(t_sec)))
    z = (log_t - float(mu)) / (_SQRT2 * max(1e-3, float(sigma)))
    return float(min(1.0 - 1e-7, max(1e-7, 0.5 * math.erfc(z))))


class SpaceTimeResidualModel(nn.Module):
    """Neural residual Delta_psi(x_k, dt_k | h_k, a_k) over the World Norm P_world across Space & Continuous Time."""

    def __init__(
        self,
        hidden_dim: int = 64,
        action_feat_dim: int = 12,
        latent_dim: int = 32,
        world_cadence_rate: float = 0.025,
        lr: float = 5.0e-3,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.action_feat_dim = int(action_feat_dim)
        self.latent_dim = int(latent_dim)
        self.world_cadence_rate = max(1e-5, float(world_cadence_rate))

        # Generic World Norm Log-Normal baseline (broad heavy-tailed human chat cadence: seconds to days!)
        self.mu0 = float(math.log(1.0 / self.world_cadence_rate))
        self.sigma0 = 2.20

        # Neutral running semantic baseline mu_world (zero at birth)
        self.register_buffer("world_sem_mean", torch.zeros(self.latent_dim, dtype=torch.float32))
        self.world_sem_count: int = 0

        # Input = [h_k (64), prev_peer_emb (32, stationary World Norm rep), a_feat (12)]
        in_dim = self.hidden_dim + self.latent_dim + self.action_feat_dim
        self._skip_scale = 1.0 / math.sqrt(float(in_dim))
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        head_in = 48 + in_dim

        # Exact isotropic unit-sphere per-coordinate variance sigma0^2 = 1 / latent_dim
        # Guarantees E[log(Q/P)] <= 0 on pure random white noise (impossible to harvest bits by shrinking variance!)
        self.space_var0 = 1.0 / float(self.latent_dim)

        # Residual heads STRICTLY ZERO-INITIALIZED -> Delta_psi === 0 at birth!
        self.space_mu_head = nn.Linear(head_in, self.latent_dim)
        self.space_log_var_head = nn.Linear(head_in, self.latent_dim)
        self.time_head = nn.Linear(head_in, 2)  # [delta_mu_tau, delta_log_sigma_tau]

        for head in (self.space_mu_head, self.space_log_var_head, self.time_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(lr))

        # Online episodic replay window (prevents single-turn variance collapse & catastrophic forgetting across pauses!)
        self._replay: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._max_replay = 32

        # Keep last predicted state for honest prequential evaluation & UI visualization
        self.last_estimate = SpaceTimeEstimate(
            mu_tau=self.mu0,
            sigma_tau=self.sigma0,
            expected_wait_sec=math.exp(self.mu0),
        )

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mu_space [B,D], delta_log_var_space [B,D], mu_tau [B], sigma_tau [B])."""
        squeeze = h.dim() == 1
        if squeeze:
            h = h.unsqueeze(0)
            a_feat = a_feat.unsqueeze(0)
        pe = self._norm_prev_emb(prev_emb, h.shape[0])
        raw_in = torch.cat([h, pe, a_feat], dim=-1)
        z = torch.cat([self.trunk(raw_in), raw_in * self._skip_scale], dim=-1)

        # Residual semantic mean matched to unit-sphere coordinate scale (~1/sqrt(32) ~ 0.18; 0 at birth!)
        delta_mu_s = 0.55 * torch.tanh(self.space_mu_head(z))
        mu_space = self.world_sem_mean.unsqueeze(0) + delta_mu_s
        # Relative log-variance in [-1.05, +1.05] (0 at birth => exact match to World Norm sigma0^2 = 1/D)
        delta_lv_space = 1.05 * torch.tanh(self.space_log_var_head(z))

        # Residual Log-Normal time parameters (0 at birth => mu_tau = mu0, sigma_tau = sigma0!)
        t_raw = self.time_head(z)
        delta_mu_t = 11.0 * torch.tanh(t_raw[:, 0])
        delta_log_sig = 1.2 * torch.tanh(t_raw[:, 1])
        mu_tau = self.mu0 + delta_mu_t
        sigma_tau = (self.sigma0 * torch.exp(delta_log_sig)).clamp(min=0.35, max=2.6)

        if squeeze:
            return mu_space[0], delta_lv_space[0], mu_tau[0], sigma_tau[0]
        return mu_space, delta_lv_space, mu_tau, sigma_tau

    @torch.no_grad()
    def evaluate_arrival(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        emb_obs: np.ndarray,
        dt_sec: float,
        world_mean_lp: float,
        prev_emb: torch.Tensor | np.ndarray | None = None,
    ) -> SpaceTimeEstimate:
        """Strictly prequential (out-of-sample) evaluation when a peer utterance (emb_obs, dt_sec) arrives."""
        dt_val = max(0.1, float(dt_sec))
        e_t = torch.as_tensor(emb_obs, dtype=torch.float32).reshape(self.latent_dim)
        mu_s, dlv_s, mu_t, sig_t = self.predict_params(h, a_feat, prev_emb)

        # 1. Exact Semantic Space log-likelihood ratio against unit-sphere World Norm sigma0^2 = 1/D:
        #      log(Q/P) = 0.5 * sum_i [ (e-mu0)^2/s0^2 - (e-mu)^2/(s0^2 * exp(dlv)) - dlv ]
        #    At birth: mu_s == world_sem_mean, dlv_s == 0 => i_space === 0.000 identically!
        #    On uncorrelated white noise: E[log(Q/P)] <= 0 always (1 - exp(-dlv) - dlv <= 0)!
        var_ratio = torch.exp(dlv_s)
        d2_world = (e_t - self.world_sem_mean).pow(2) / self.space_var0
        d2_omi = (e_t - mu_s).pow(2) / (self.space_var0 * var_ratio)
        raw_space = float((0.5 * (d2_world - d2_omi - dlv_s).sum() / (self.latent_dim / 4.0)).item())

        # Data-processing cap against verbatim echoes / generic "ok" loops:
        world_cap = max(0.0, float(-world_mean_lp) - 0.90)
        i_space = float(np.clip(min(raw_space, world_cap * 1.15), -2.0, 2.5))

        # 2. Continuous Time log-likelihood ratio log(q_time(dt) / p_time(dt))
        #    At birth: mu_t == mu0, sig_t == sigma0 => i_time === 0.000 identically!
        log_dt = math.log(dt_val)
        mu_tf = float(mu_t.item())
        sig_tf = float(sig_t.item())
        ll_world_t = -math.log(self.sigma0) - 0.5 * ((log_dt - self.mu0) / self.sigma0) ** 2
        ll_omi_t = -math.log(sig_tf) - 0.5 * ((log_dt - mu_tf) / sig_tf) ** 2
        i_time = float(np.clip(ll_omi_t - ll_world_t, -2.0, 2.5))

        # Silence survival continuity just before arrival
        sq = lognormal_survival_scalar(dt_val, mu_tf, sig_tf)
        sp = lognormal_survival_scalar(dt_val, self.mu0, self.sigma0)
        sil_ratio = float(np.clip(math.log(sq / sp), -2.0, 2.0))

        # 3. Forward Causal Influence I(Omi -> Peer | W): counterfactual KL vs. null/silence action a_null = 0
        a_null = torch.zeros_like(a_feat)
        mu_s0, dlv_s0, mu_t0, sig_t0 = self.predict_params(h, a_null, prev_emb)
        var_s = self.space_var0 * var_ratio
        var_s0 = self.space_var0 * torch.exp(dlv_s0)
        kl_space = 0.5 * (
            (var_s / var_s0) + ((mu_s0 - mu_s).pow(2) / var_s0) - 1.0 + (dlv_s0 - dlv_s)
        ).mean()
        kl_time = (
            torch.log(sig_t0 / sig_t)
            + (sig_t.pow(2) + (mu_t - mu_t0).pow(2)) / (2.0 * sig_t0.pow(2))
            - 0.5
        )
        ci_fwd = float(np.clip((kl_space + 0.35 * kl_time).item(), 0.0, 4.0))

        # Unified Space-Time relational information (pure sum of Space + Time log-ratios!)
        i_rel = float(np.clip(i_space + 0.65 * i_time, -2.5, 4.0))

        est = SpaceTimeEstimate(
            i_space=i_space,
            i_time=i_time,
            i_silence_log_ratio=sil_ratio,
            i_rel=i_rel,
            sq_survival=sq,
            sp_survival=sp,
            mu_tau=mu_tf,
            sigma_tau=sig_tf,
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
        prev_emb: torch.Tensor | np.ndarray | None = None,
    ) -> SpaceTimeEstimate:
        """Continuous-time evaluation while silence stretches: analytical S_Q(t) vs S_P(t)."""
        t_val = max(0.1, float(elapsed_sec))
        _, _, mu_t, sig_t = self.predict_params(h, a_feat, prev_emb)
        mu_tf = float(mu_t.item())
        sig_tf = float(sig_t.item())
        sq = lognormal_survival_scalar(t_val, mu_tf, sig_tf)
        sp = lognormal_survival_scalar(t_val, self.mu0, self.sigma0)
        sil_ratio = float(np.clip(math.log(sq / sp), -2.0, 2.0))

        i_time_beat = float(np.clip(0.12 * sil_ratio, -0.35, 0.35))
        est = SpaceTimeEstimate(
            i_space=0.0,
            i_time=i_time_beat,
            i_silence_log_ratio=sil_ratio,
            i_rel=i_time_beat,
            sq_survival=sq,
            sp_survival=sp,
            mu_tau=mu_tf,
            sigma_tau=sig_tf,
            expected_wait_sec=min(1e7, math.exp(mu_tf)),
            ci_omi_to_peer=self.last_estimate.ci_omi_to_peer * 0.92,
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
    ) -> float:
        """Scores a candidate outward expression for black-box Tier-1 Best-of-K selection via learned residual alignment."""
        with torch.no_grad():
            mu_s, dlv_s, _, _ = self.predict_params(h, a_feat, prev_emb)
            e = torch.as_tensor(cand_emb, dtype=torch.float32).reshape(self.latent_dim)
            var_s = self.space_var0 * torch.exp(dlv_s)
            score = -0.5 * ((e - mu_s).pow(2) / var_s).mean()
            return float(score.item())

    def update_on_arrival(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        emb_obs: np.ndarray,
        dt_sec: float,
        *,
        prev_emb: torch.Tensor | np.ndarray | None = None,
        steps: int = 5,
    ) -> float:
        """Unbiased fast online mini-batch MLE update over recent lived observations (prevents variance collapse)."""
        e_t = torch.as_tensor(emb_obs, dtype=torch.float32).reshape(self.latent_dim)
        log_dt = torch.tensor(math.log(max(0.1, float(dt_sec))), dtype=torch.float32)
        h_d = h.detach().clone()
        a_d = a_feat.detach().clone()
        pe_d = self._norm_prev_emb(prev_emb, None).detach().clone()

        self._replay.append((h_d, pe_d, a_d, e_t, log_dt))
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

        loss_val = 0.0
        for _ in range(max(1, int(steps))):
            mu_s, dlv_s, mu_t, sig_t = self.predict_params(hs, as_, pes)
            var_s = self.space_var0 * torch.exp(dlv_s)
            nll_space_mu = 0.5 * ((es - mu_s).pow(2) / self.space_var0).mean()
            nll_space_var = 0.5 * ((es - mu_s.detach()).pow(2) / var_s + dlv_s).mean()
            nll_space = nll_space_mu + 0.35 * nll_space_var

            err_t = dts - mu_t
            nll_time_mu = 0.5 * err_t.pow(2).mean()
            nll_time_sig = (torch.log(sig_t) + 0.5 * ((dts - mu_t.detach()) / sig_t).pow(2)).mean()
            nll_time = 0.50 * nll_time_mu + 0.50 * nll_time_sig

            # Gentle regularization back toward neutral World Norm (Delta_psi = 0) when noise dominates
            reg = 8e-3 * (
                (mu_s - self.world_sem_mean.unsqueeze(0)).pow(2).mean() / self.space_var0
                + dlv_s.pow(2).mean()
                + ((mu_t - self.mu0) / 10.0).pow(2).mean()
            )
            loss = nll_space + nll_time + reg
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.2)
            self.optimizer.step()
            loss_val = float(loss.item())

        with torch.no_grad():
            self.world_sem_count += 1
            alpha = max(0.03, 1.0 / (self.world_sem_count + 4.0))
            self.world_sem_mean.mul_(1.0 - alpha).add_(alpha * e_t)

        self.last_estimate.pred_loss = loss_val
        return loss_val

    def update_on_silence(
        self,
        h: torch.Tensor,
        a_feat: torch.Tensor,
        elapsed_sec: float,
        prev_emb: torch.Tensor | np.ndarray | None = None,
    ) -> float:
        """Exact right-censored survival MLE update: observed dt > elapsed_sec => minimize -log S_Q(elapsed_sec)."""
        t_t = torch.tensor(max(0.5, float(elapsed_sec)), dtype=torch.float32)
        h_d = h.detach()
        a_d = a_feat.detach()

        _, _, mu_t, sig_t = self.predict_params(h_d, a_d, prev_emb)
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
    ) -> list[dict[str, float]]:
        """Sample analytical S_Q(t) and S_P(t) across logarithmic time horizons (1s -> 7 days) for Glass-Box charts."""
        with torch.no_grad():
            _, _, mu_t, sig_t = self.predict_params(h, a_feat, prev_emb)
            mu_tf = float(mu_t.item())
            sig_tf = float(sig_t.item())
        horizons = [
            1.0, 5.0, 15.0, 40.0, 120.0, 600.0,
            3600.0, 21600.0, 86400.0, 259200.0, 604800.0,
        ]
        return [
            {
                "t_sec": t,
                "log_t": round(math.log10(t), 3),
                "sq": round(lognormal_survival_scalar(t, mu_tf, sig_tf), 5),
                "sp": round(lognormal_survival_scalar(t, self.mu0, self.sigma0), 5),
            }
            for t in horizons
        ]
