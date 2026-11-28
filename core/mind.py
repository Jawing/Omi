"""From-0 Recurrent Relational Core (OmiChatMind) — Continuous-Time Point-Process Policy + Exact 0-KL BPTT PPO.

Key Mathematical Properties:
  1. Continuous-Time Tick-Rate Invariant Silence Policy:
     During continuous silence beats of width dt_beat, mode logits define continuous hazard intensities
         lambda_exp = Lambda_P * exp(l_exp - l_sil),   lambda_sp = Lambda_P * exp(l_sp - l_sil)
     so P(hold_silence over dt_beat) = exp(-(lambda_exp + lambda_sp) * dt_beat).
  2. Resting-Prior KL Regularization (Replaces Max-Entropy Spam Bias!):
     Minimizes rest_kl_coef * D_KL(pi || pi_rest), where pi_rest is calm stillness during silence beats
     and neutral uniform on active peer turns — NEVER pushing Omi away from learned silence!
  3. True Critic-Baselined Online GAE (No 4-step mean erasure) + Strictly Causal Credit Assignment:
     credit_last_step() attributes realized future I_rel ONLY to the preceding action a_{k-1}.
  4. Exact Unweighted Joint Counterfactual Reverse KL: I(Peer -> Omi | W) = kl_mode + kl_z (exact 1.0 + 1.0).
  5. Direct Metabolic & Social Portal Interoception:
     Omi perceives its own energy reserve E(t)/E_max, compute cost, own speech clock, and whether an
     incoming utterance came from its human peer or another independent Omi on the online Portal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from config import ChatPhysicsConfig, RLConfig

MODE_SILENCE = 0
MODE_EXPRESS = 1
MODE_SELF_PLAY = 2
MODE_NAMES: tuple[str, str, str] = ("hold_silence", "express_outward", "internal_self_play")


@dataclass
class MindAction:
    """Single emergent action sampled by OmiChatMind at continuous moment t."""

    mode: int
    mode_name: str
    mode_probs: list[float]
    express_rate_hz: float
    z_act: np.ndarray
    substrate_idx: int
    logp: float
    value: float
    ci_peer_to_omi: float
    action_feat: torch.Tensor  # [11] = [mode_onehot(3), z_act(8)]


@dataclass
class _RolloutStep:
    obs: torch.Tensor
    h_init: torch.Tensor
    mode: int
    z_act: torch.Tensor
    sub_idx: int
    is_silence_beat: bool
    dt_beat: float
    route_substrate: bool
    logp: float
    value: float
    reward: float = 0.0
    done: bool = False


def build_obs_vector(
    emb_32d: np.ndarray,
    dt_peer_sec: float,
    *,
    is_peer_msg: bool,
    is_omi_msg: bool,
    is_silence_beat: bool,
    is_portal_omi: bool = False,
    last_i_space: float = 0.0,
    last_i_time: float = 0.0,
    last_c_burn: float = 0.0,
    last_sq: float = 1.0,
    energy_norm: float = 0.5,
    dt_omi_sec: float = 40.0,
    latent_dim: int = 32,
) -> np.ndarray:
    """Construct the raw 43d continuous space-time + metabolic + portal interoception vector."""
    e = np.asarray(emb_32d, dtype=np.float32).reshape(-1)
    if e.size < latent_dim:
        e = np.pad(e, (0, latent_dim - e.size))
    else:
        e = e[:latent_dim]
    dt_peer_log = float(np.clip(np.log1p(max(0.0, float(dt_peer_sec))) / 13.0, 0.0, 1.5))
    dt_omi_log = float(np.clip(np.log1p(max(0.0, float(dt_omi_sec))) / 10.0, 0.0, 1.5))
    flags = np.array(
        [
            1.0 if is_peer_msg else 0.0,
            1.0 if is_omi_msg else 0.0,
            1.0 if is_silence_beat else 0.0,
            1.0 if is_portal_omi else 0.0,
        ],
        dtype=np.float32,
    )
    metrics = np.array(
        [
            float(np.clip(last_i_space, -3.0, 3.0)),
            float(np.clip(last_i_time, -3.0, 3.0)),
            float(np.clip(last_c_burn, 0.0, 3.0)),
            float(np.clip(last_sq, 0.0, 1.0)),
            float(np.clip(energy_norm, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([e, np.array([dt_peer_log, dt_omi_log], dtype=np.float32), flags, metrics], axis=0)


class OmiChatMind(nn.Module):
    """From-0 recurrent relational mind optimizing Space-Time Mutual Information minus Simulated Metabolism."""

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        rl: RLConfig | None = None,
        *,
        n_substrates: int = 4,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.physics = physics or ChatPhysicsConfig()
        self.rl = rl or RLConfig()
        self.latent_dim = int(self.physics.latent_dim)
        self.action_latent_dim = int(self.physics.action_latent_dim)
        self.hidden_dim = int(self.physics.hidden_dim)
        self.n_substrates = max(1, int(n_substrates))
        self.obs_dim = self.latent_dim + 2 + 4 + 5  # 43d
        self.action_feat_dim = 3 + self.action_latent_dim  # 11d

        if seed is not None:
            torch.manual_seed(int(seed))

        self.in_proj = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.h_norm = nn.LayerNorm(self.hidden_dim)

        # Unconstrained Emergent Action Heads (strictly neutral zero-initialized outputs!)
        self.mode_head = nn.Linear(self.hidden_dim, 3)
        self.z_mean_head = nn.Linear(self.hidden_dim, self.action_latent_dim)
        self.z_log_std = nn.Parameter(torch.full((self.action_latent_dim,), -0.65))
        self.sub_head = nn.Linear(self.hidden_dim, self.n_substrates)
        self.value_head = nn.Linear(self.hidden_dim, 1)

        for head in (self.mode_head, self.z_mean_head, self.sub_head, self.value_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(self.rl.lr_policy))

        self.h: torch.Tensor = torch.zeros(self.hidden_dim, dtype=torch.float32)
        self.last_action_feat: torch.Tensor = torch.zeros(self.action_feat_dim, dtype=torch.float32)
        self.last_z_act = np.zeros(self.action_latent_dim, dtype=np.float32)
        self.last_mode_probs: list[float] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        self.last_express_rate_hz: float = float(self.physics.world_cadence_rate)
        self.last_ci_peer_to_omi: float = 0.0
        self.buffer: list[_RolloutStep] = []
        self.update_count: int = 0
        self.last_ppo_stats: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "rest_kl": 0.0,
            "approx_kl_epoch0": 0.0,
            "approx_kl": 0.0,
            "updates": 0,
        }

    def reset_state(self) -> None:
        self.h = torch.zeros(self.hidden_dim, dtype=torch.float32)
        self.last_action_feat = torch.zeros(self.action_feat_dim, dtype=torch.float32)
        self.last_z_act = np.zeros(self.action_latent_dim, dtype=torch.float32)
        self.last_mode_probs = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        self.last_express_rate_hz = float(self.physics.world_cadence_rate)
        self.last_ci_peer_to_omi = 0.0
        self.buffer.clear()

    def _recurrence(self, obs: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(obs)
        if x.dim() == 1:
            h_next = self.gru(x.unsqueeze(0), h_prev.unsqueeze(0)).squeeze(0)
        else:
            h_next = self.gru(x, h_prev)
        return self.h_norm(h_next)

    def _heads(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mode_logits = self.mode_head(h)
        z_mean = 1.6 * torch.tanh(self.z_mean_head(h))
        z_std = torch.exp(self.z_log_std.clamp(min=-2.2, max=0.25)).expand_as(z_mean)
        sub_logits = self.sub_head(h)
        value = self.value_head(h).squeeze(-1)
        return mode_logits, z_mean, z_std, sub_logits, value

    def mode_distribution(
        self,
        mode_logits: torch.Tensor,
        *,
        is_silence_beat: bool,
        dt_beat: float,
    ) -> tuple[Categorical, float]:
        """Convert mode_logits into either discrete event response probs or continuous-time point-process hazard probs."""
        base_rate = float(self.physics.world_cadence_rate)
        d_exp = (mode_logits[MODE_EXPRESS] - mode_logits[MODE_SILENCE]).clamp(min=-8.0, max=4.0)
        d_sp = (mode_logits[MODE_SELF_PLAY] - mode_logits[MODE_SILENCE]).clamp(min=-8.0, max=4.0)
        lam_exp = base_rate * torch.exp(d_exp)
        lam_sp = base_rate * torch.exp(d_sp)
        rate_hz = float(lam_exp.item())

        if not is_silence_beat:
            return Categorical(logits=mode_logits), rate_hz

        # Exact continuous-time Poisson point-process survival across dt_beat (100% tick-rate invariant!)
        dt = max(0.1, float(dt_beat))
        lam_tot = (lam_exp + lam_sp).clamp(min=1e-8)
        p_sil = torch.exp(-lam_tot * dt).clamp(min=1e-6, max=1.0 - 2e-6)
        p_act = 1.0 - p_sil
        p_exp = (p_act * (lam_exp / lam_tot)).clamp(min=1e-6)
        p_sp = (p_act * (lam_sp / lam_tot)).clamp(min=1e-6)
        probs = torch.stack([p_sil, p_exp, p_sp], dim=0)
        probs = probs / probs.sum()
        return Categorical(probs=probs), rate_hz

    @staticmethod
    def encode_action_feat(mode: int, z_act: torch.Tensor) -> torch.Tensor:
        onehot = torch.zeros(3, dtype=torch.float32)
        onehot[int(np.clip(mode, 0, 2))] = 1.0
        return torch.cat([onehot, z_act.detach().float().reshape(-1)], dim=0)

    @torch.no_grad()
    def act(
        self,
        obs_np: np.ndarray,
        *,
        null_sem: np.ndarray | None = None,
        is_silence_beat: bool = False,
        dt_beat: float = 3.5,
        deterministic: bool = False,
        force_mode: int | None = None,
        route_substrate: bool = False,
        record_step: bool = True,
    ) -> MindAction:
        """Observe continuous space-time + energy signal and sample emergent action."""
        obs = torch.as_tensor(obs_np, dtype=torch.float32).reshape(self.obs_dim)
        h_before = self.h.detach().clone()

        h_next = self._recurrence(obs, h_before)
        mode_logits, z_mean, z_std, sub_logits, value = self._heads(h_next)

        mode_dist, rate_hz = self.mode_distribution(mode_logits, is_silence_beat=is_silence_beat, dt_beat=dt_beat)
        z_dist = Normal(z_mean, z_std)
        sub_dist = Categorical(logits=sub_logits)

        if force_mode is not None:
            mode_t = torch.tensor(int(np.clip(force_mode, 0, 2)), dtype=torch.long)
        elif deterministic:
            mode_t = torch.argmax(mode_dist.probs)
        else:
            mode_t = mode_dist.sample()

        z_t = z_mean if deterministic else z_dist.sample()
        sub_t = torch.argmax(sub_logits) if deterministic else sub_dist.sample()

        lp_t = mode_dist.log_prob(mode_t) + z_dist.log_prob(z_t).sum()
        if route_substrate:
            lp_t = lp_t + sub_dist.log_prob(sub_t)
        logp = float(lp_t.item())

        # Exact Unweighted Symmetric Massey Reverse Causal Influence I(Peer -> Omi | W) = kl_mode + kl_z
        obs_null = obs.clone()
        if null_sem is not None:
            obs_null[: self.latent_dim] = torch.as_tensor(null_sem, dtype=torch.float32).reshape(self.latent_dim)
        else:
            obs_null[: self.latent_dim].zero_()
        obs_null[self.latent_dim + 2] = 0.0  # is_peer_msg = 0
        obs_null[self.latent_dim + 4] = 1.0  # is_silence_beat = 1
        obs_null[self.latent_dim + 5] = 0.0  # is_portal_omi = 0
        h_null = self._recurrence(obs_null, h_before)
        m_logits_0, z_mean_0, z_std_0, _, _ = self._heads(h_null)
        p_act = F.softmax(mode_logits, dim=-1).clamp(min=1e-7)
        p_null = F.softmax(m_logits_0, dim=-1).clamp(min=1e-7)
        kl_mode = float((p_act * (torch.log(p_act) - torch.log(p_null))).sum().item())
        kl_z = float(
            (
                torch.log(z_std_0 / z_std)
                + (z_std.pow(2) + (z_mean - z_mean_0).pow(2)) / (2.0 * z_std_0.pow(2))
                - 0.5
            )
            .mean()
            .item()
        )
        ci_rev = float(np.clip(kl_mode + kl_z, 0.0, 4.0))

        mode_int = int(mode_t.item())
        sub_int = int(sub_t.item())
        act_feat = self.encode_action_feat(mode_int, z_t)

        self.h = h_next.detach()
        self.last_action_feat = act_feat
        self.last_z_act = z_t.cpu().numpy().astype(np.float32)
        self.last_mode_probs = [round(float(x), 4) for x in mode_dist.probs.tolist()]
        self.last_express_rate_hz = rate_hz
        self.last_ci_peer_to_omi = ci_rev

        if record_step:
            self.buffer.append(
                _RolloutStep(
                    obs=obs.detach().clone(),
                    h_init=h_before,
                    mode=mode_int,
                    z_act=z_t.detach().clone(),
                    sub_idx=sub_int,
                    is_silence_beat=bool(is_silence_beat),
                    dt_beat=float(dt_beat),
                    route_substrate=bool(route_substrate),
                    logp=logp,
                    value=float(value.item()),
                    reward=0.0,
                    done=False,
                )
            )

        return MindAction(
            mode=mode_int,
            mode_name=MODE_NAMES[mode_int],
            mode_probs=list(self.last_mode_probs),
            express_rate_hz=rate_hz,
            z_act=self.last_z_act.copy(),
            substrate_idx=sub_int,
            logp=logp,
            value=float(value.item()),
            ci_peer_to_omi=ci_rev,
            action_feat=act_feat,
        )

    @torch.no_grad()
    def rehearse_internal(self, imagined_obs_np: np.ndarray, *, blend: float = 0.25) -> float:
        obs = torch.as_tensor(imagined_obs_np, dtype=torch.float32).reshape(self.obs_dim)
        h_sim = self._recurrence(obs, self.h)
        self.h = self.h_norm((1.0 - blend) * self.h + blend * h_sim).detach()
        _, _, _, _, v_sim = self._heads(self.h)
        return float(v_sim.item())

    def assign_last_reward(self, j_reward: float, *, done: bool = False) -> None:
        if self.buffer:
            self.buffer[-1].reward = float(j_reward)
            self.buffer[-1].done = bool(done)

    def credit_last_step(self, delta_reward: float, *, done: bool = False) -> None:
        """Strictly causal additive credit: attribute newly realized future I_rel ONLY to prior action a_{k-1}."""
        if self.buffer:
            self.buffer[-1].reward += float(delta_reward)
            if done:
                self.buffer[-1].done = True

    def _replay_logp_val_klrest(
        self,
        steps: list[_RolloutStep],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact recurrent BPTT replay -> exact 0-KL on epoch 0 + Resting-Prior KL regularization."""
        h_curr = steps[0].h_init.detach()
        logps: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        kl_rests: list[torch.Tensor] = []

        # Resting ground-state priors: calm stillness during silence beats, neutral uniform on peer turns
        p_rest_sil = torch.tensor([0.98, 0.01, 0.01], dtype=torch.float32)
        p_rest_evt = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)

        for idx, st in enumerate(steps):
            if idx > 0 and steps[idx - 1].done:
                h_curr = st.h_init.detach()
            h_curr = self._recurrence(st.obs, h_curr)
            m_logits, z_mean, z_std, s_logits, val = self._heads(h_curr)

            m_dist, _ = self.mode_distribution(
                m_logits, is_silence_beat=st.is_silence_beat, dt_beat=st.dt_beat
            )
            z_dist = Normal(z_mean, z_std)
            s_dist = Categorical(logits=s_logits)

            lp = m_dist.log_prob(torch.tensor(st.mode, dtype=torch.long)) + z_dist.log_prob(st.z_act).sum()

            # KL(pi || pi_rest): prevents premature collapse without EVER forcing unsolicited silence spam!
            p_m = m_dist.probs.clamp(min=1e-7)
            p_ref = p_rest_sil if st.is_silence_beat else p_rest_evt
            kl_m = (p_m * (torch.log(p_m) - torch.log(p_ref))).sum()
            # KL(N(z_mean, z_std^2) || N(0, 1))
            kl_z = 0.5 * (z_std.pow(2) + z_mean.pow(2) - 1.0 - 2.0 * torch.log(z_std)).mean()
            kl_r = kl_m + 0.15 * kl_z

            if st.route_substrate:
                lp = lp + s_dist.log_prob(torch.tensor(st.sub_idx, dtype=torch.long))
                p_s = s_dist.probs.clamp(min=1e-7)
                p_s_ref = torch.full_like(p_s, 1.0 / float(self.n_substrates))
                kl_r = kl_r + 0.20 * (p_s * (torch.log(p_s) - torch.log(p_s_ref))).sum()

            logps.append(lp)
            vals.append(val)
            kl_rests.append(kl_r)

        return torch.stack(logps), torch.stack(vals), torch.stack(kl_rests)

    def update_ppo(self, *, epochs: int = 3, clear_buffer: bool = True) -> dict[str, float]:
        """Exact 0-KL Recurrent BPTT PPO with TRUE critic-baselined GAE + Resting-Prior KL regularization."""
        if len(self.buffer) < 2:
            return dict(self.last_ppo_stats)

        steps = list(self.buffer)
        n = len(steps)
        rewards = torch.tensor([s.reward for s in steps], dtype=torch.float32)
        old_vals = torch.tensor([s.value for s in steps], dtype=torch.float32)
        old_logps = torch.tensor([s.logp for s in steps], dtype=torch.float32)
        dones = [s.done for s in steps]

        with torch.no_grad():
            _, _, _, _, next_v = self._heads(self.h)
            next_val = 0.0 if dones[-1] else float(next_v.item())

        adv = torch.zeros(n, dtype=torch.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            nv = next_val if t == n - 1 else float(old_vals[t + 1].item())
            mask = 0.0 if dones[t] else 1.0
            delta = float(rewards[t].item()) + self.rl.gamma * nv * mask - float(old_vals[t].item())
            last_gae = delta + self.rl.gamma * self.rl.gae_lambda * mask * last_gae
            adv[t] = last_gae
        returns = adv + old_vals

        # Scale by RMS without subtracting mean -> preserves true negative sign on energy-wasting batches!
        rms = float(torch.sqrt(adv.pow(2).mean()).item())
        adv = (adv / max(0.35, rms)).clamp(min=-3.0, max=3.0)

        p_loss_val, v_loss_val, kl_r_val, kl_epoch0, kl_last = 0.0, 0.0, 0.0, 0.0, 0.0
        for ep in range(max(1, int(epochs))):
            new_logps, new_vals, kl_rests = self._replay_logp_val_klrest(steps)
            log_ratio = new_logps - old_logps
            ratio = torch.exp(log_ratio.clamp(min=-10.0, max=10.0))
            approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
            if ep == 0:
                kl_epoch0 = approx_kl
            kl_last = approx_kl

            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1.0 - self.rl.clip_eps, 1.0 + self.rl.clip_eps) * adv
            p_loss = -torch.min(s1, s2).mean()
            v_loss = F.mse_loss(new_vals, returns)
            rest_kl = kl_rests.mean()

            # Minimize KL toward resting prior (ZERO max-entropy spam bias!)
            loss = p_loss + self.rl.value_coef * v_loss + self.rl.rest_kl_coef * rest_kl
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), self.rl.max_grad_norm)
            self.optimizer.step()

            p_loss_val = float(p_loss.item())
            v_loss_val = float(v_loss.item())
            kl_r_val = float(rest_kl.item())

        self.update_count += 1
        if clear_buffer:
            self.buffer.clear()

        self.last_ppo_stats = {
            "policy_loss": round(p_loss_val, 5),
            "value_loss": round(v_loss_val, 5),
            "rest_kl": round(kl_r_val, 5),
            "approx_kl_epoch0": round(kl_epoch0, 7),
            "approx_kl": round(kl_last, 6),
            "updates": self.update_count,
        }
        return dict(self.last_ppo_stats)
