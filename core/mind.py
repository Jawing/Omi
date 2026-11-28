"""From-0 Recurrent Relational Core (OmiChatMind) with Plastic Sensory Gate & Exact 0-KL BPTT PPO.

Zero Predefinition:
  - Action modes: {0: hold_silence, 1: express_outward, 2: internal_self_play}.
  - Continuous unlabeled expressive latent z_act in R^8 (zero personality labels, zero-initialized mean!).
  - Metabolic substrate choice over registered World Norm substrates.
  - Plastic Beta sensory gate g_peer in (0, 1): naturally closes toward noise/contradictions and stays
    stochastically openable so sandboxed branches can organically un-wirehead without hardcoded bandaids.
  - Exact 0-KL recurrent BPTT PPO optimizing J_t = I_rel - beta * c(a_t).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical, Normal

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
    z_act: np.ndarray
    substrate_idx: int
    gate_val: float
    gate_mean: float
    logp: float
    value: float
    ci_peer_to_omi: float
    action_feat: torch.Tensor  # [12] = [mode_onehot(3), z_act(8), gate_val(1)]


@dataclass
class _RolloutStep:
    obs: torch.Tensor
    h_init: torch.Tensor
    mode: int
    z_act: torch.Tensor
    sub_idx: int
    gate: float
    logp: float
    value: float
    reward: float = 0.0
    done: bool = False


def build_obs_vector(
    emb_32d: np.ndarray,
    dt_sec: float,
    *,
    is_peer_msg: bool,
    is_omi_msg: bool,
    is_silence_beat: bool,
    is_peer2: bool,
    last_i_space: float,
    last_i_time: float,
    last_c_burn: float,
    last_sq: float,
    latent_dim: int = 32,
) -> np.ndarray:
    """Construct the raw 41d continuous space-time + real-metabolism observation vector."""
    e = np.asarray(emb_32d, dtype=np.float32).reshape(-1)
    if e.size < latent_dim:
        e = np.pad(e, (0, latent_dim - e.size))
    else:
        e = e[:latent_dim]
    dt_log = float(np.clip(np.log1p(max(0.0, float(dt_sec))) / 13.0, 0.0, 1.5))
    flags = np.array(
        [
            1.0 if is_peer_msg else 0.0,
            1.0 if is_omi_msg else 0.0,
            1.0 if is_silence_beat else 0.0,
            1.0 if is_peer2 else 0.0,
        ],
        dtype=np.float32,
    )
    metrics = np.array(
        [
            float(np.clip(last_i_space, -3.0, 3.0)),
            float(np.clip(last_i_time, -3.0, 3.0)),
            float(np.clip(last_c_burn, 0.0, 3.0)),
            float(np.clip(last_sq, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([e, np.array([dt_log], dtype=np.float32), flags, metrics], axis=0)


class OmiChatMind(nn.Module):
    """From-0 recurrent relational mind optimizing Space-Time Mutual Information minus Real Metabolism."""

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
        self.obs_dim = self.latent_dim + 1 + 4 + 4  # 41d
        self.action_feat_dim = 3 + self.action_latent_dim + 1  # 12d

        if seed is not None:
            torch.manual_seed(int(seed))

        # 1. Plastic Sensory Gate g_peer ~ Beta(alpha, beta), initialized neutrally around 0.5
        self.gate_net = nn.Sequential(
            nn.Linear(self.hidden_dim + self.obs_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)  # softplus(0)+1.31 ~ 2.0 -> symmetric Beta(2, 2) mean 0.5!

        # 2. Recurrent Relational Core
        self.in_proj = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.h_norm = nn.LayerNorm(self.hidden_dim)

        # 3. Unconstrained Emergent Action Heads (strictly neutral zero-initialized outputs!)
        self.mode_head = nn.Linear(self.hidden_dim, 3)
        self.z_mean_head = nn.Linear(self.hidden_dim, self.action_latent_dim)
        self.z_log_std = nn.Parameter(torch.full((self.action_latent_dim,), -0.65))  # std ~ 0.52
        self.sub_head = nn.Linear(self.hidden_dim, self.n_substrates)
        self.value_head = nn.Linear(self.hidden_dim, 1)

        for head in (self.mode_head, self.z_mean_head, self.sub_head, self.value_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(self.rl.lr_policy))

        # Live recurrent state & rollout buffer
        self.h: torch.Tensor = torch.zeros(self.hidden_dim, dtype=torch.float32)
        self.last_action_feat: torch.Tensor = torch.zeros(self.action_feat_dim, dtype=torch.float32)
        self.last_gate_val: float = 0.5
        self.last_z_act: np.ndarray = np.zeros(self.action_latent_dim, dtype=np.float32)
        self.last_mode_probs: list[float] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        self.last_ci_peer_to_omi: float = 0.0
        self.buffer: list[_RolloutStep] = []
        self.update_count: int = 0
        self.last_ppo_stats: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "updates": 0,
        }

    def reset_state(self) -> None:
        self.h = torch.zeros(self.hidden_dim, dtype=torch.float32)
        self.last_action_feat = torch.zeros(self.action_feat_dim, dtype=torch.float32)
        self.last_gate_val = 0.5
        self.last_z_act = np.zeros(self.action_latent_dim, dtype=np.float32)
        self.last_mode_probs = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        self.last_ci_peer_to_omi = 0.0
        self.buffer.clear()

    def _gate_dist(self, h_prev: torch.Tensor, obs: torch.Tensor) -> Beta:
        raw = self.gate_net(torch.cat([h_prev, obs], dim=-1))
        # Shift softplus so zero-init yields Beta(2.0, 2.0) -> clean neutral mean 0.50
        alpha = F.softplus(raw[..., 0]) + 1.30685
        beta = F.softplus(raw[..., 1]) + 1.30685
        return Beta(alpha, beta)

    def _recurrence(self, obs: torch.Tensor, gate: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        # Gate smoothly modulates incoming semantic embedding (first latent_dim dims)
        sem = obs[..., : self.latent_dim] * gate.unsqueeze(-1)
        rest = obs[..., self.latent_dim :]
        gated_obs = torch.cat([sem, rest], dim=-1)
        x = self.in_proj(gated_obs)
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

    @staticmethod
    def encode_action_feat(mode: int, z_act: torch.Tensor, gate_val: float) -> torch.Tensor:
        onehot = torch.zeros(3, dtype=torch.float32)
        onehot[int(np.clip(mode, 0, 2))] = 1.0
        g_t = torch.tensor([float(gate_val)], dtype=torch.float32)
        return torch.cat([onehot, z_act.detach().float().reshape(-1), g_t], dim=0)

    @torch.no_grad()
    def act(
        self,
        obs_np: np.ndarray,
        *,
        null_sem: np.ndarray | None = None,
        deterministic: bool = False,
        force_mode: int | None = None,
        record_step: bool = True,
    ) -> MindAction:
        """Observe continuous space-time signal, modulate plastic sensory gate, and sample emergent action."""
        obs = torch.as_tensor(obs_np, dtype=torch.float32).reshape(self.obs_dim)
        h_before = self.h.detach().clone()

        gate_dist = self._gate_dist(h_before, obs)
        gate_mean = float(gate_dist.mean.item())
        if deterministic:
            gate_t = gate_dist.mean.clamp(1e-4, 1.0 - 1e-4)
        else:
            gate_t = gate_dist.sample().clamp(1e-4, 1.0 - 1e-4)
        gate_val = float(gate_t.item())

        h_next = self._recurrence(obs, gate_t, h_before)
        mode_logits, z_mean, z_std, sub_logits, value = self._heads(h_next)

        mode_dist = Categorical(logits=mode_logits)
        z_dist = Normal(z_mean, z_std)
        sub_dist = Categorical(logits=sub_logits)

        if force_mode is not None:
            mode_t = torch.tensor(int(np.clip(force_mode, 0, 2)), dtype=torch.long)
        elif deterministic:
            mode_t = torch.argmax(mode_logits)
        else:
            mode_t = mode_dist.sample()

        z_t = z_mean if deterministic else z_dist.sample()
        sub_t = torch.argmax(sub_logits) if deterministic else sub_dist.sample()

        logp = float(
            (
                gate_dist.log_prob(gate_t)
                + mode_dist.log_prob(mode_t)
                + z_dist.log_prob(z_t).sum()
                + sub_dist.log_prob(sub_t)
            ).item()
        )

        # Symmetric Reverse Causal Influence I(Peer -> Omi | W): counterfactual KL vs. neutral/null peer input
        obs_null = obs.clone()
        if null_sem is not None:
            obs_null[: self.latent_dim] = torch.as_tensor(null_sem, dtype=torch.float32).reshape(self.latent_dim)
        else:
            obs_null[: self.latent_dim].zero_()
        obs_null[self.latent_dim + 1] = 0.0  # is_peer_msg = 0
        obs_null[self.latent_dim + 3] = 1.0  # is_silence_beat = 1
        h_null = self._recurrence(obs_null, gate_t, h_before)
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
        ci_rev = float(np.clip(kl_mode + 0.35 * kl_z, 0.0, 4.0))

        mode_int = int(mode_t.item())
        sub_int = int(sub_t.item())
        act_feat = self.encode_action_feat(mode_int, z_t, gate_val)

        # Advance live recurrent state
        self.h = h_next.detach()
        self.last_action_feat = act_feat
        self.last_gate_val = gate_val
        self.last_z_act = z_t.cpu().numpy().astype(np.float32)
        self.last_mode_probs = [round(float(x), 4) for x in p_act.tolist()]
        self.last_ci_peer_to_omi = ci_rev

        if record_step:
            self.buffer.append(
                _RolloutStep(
                    obs=obs.detach().clone(),
                    h_init=h_before,
                    mode=mode_int,
                    z_act=z_t.detach().clone(),
                    sub_idx=sub_int,
                    gate=gate_val,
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
            z_act=self.last_z_act.copy(),
            substrate_idx=sub_int,
            gate_val=gate_val,
            gate_mean=gate_mean,
            logp=logp,
            value=float(value.item()),
            ci_peer_to_omi=ci_rev,
            action_feat=act_feat,
        )

    def assign_last_reward(self, j_reward: float, *, done: bool = False) -> None:
        if self.buffer:
            self.buffer[-1].reward = float(j_reward)
            self.buffer[-1].done = bool(done)

    def _replay_logp_val_ent(
        self,
        steps: list[_RolloutStep],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact recurrent BPTT replay from stored h_init[0], feeding stored gates -> exact 0-KL at epoch 0!"""
        h_curr = steps[0].h_init.detach()
        logps: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        ents: list[torch.Tensor] = []
        g_ents: list[torch.Tensor] = []

        for idx, st in enumerate(steps):
            if idx > 0 and steps[idx - 1].done:
                h_curr = st.h_init.detach()
            gate_dist = self._gate_dist(h_curr, st.obs)
            gate_t = torch.tensor(st.gate, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
            h_curr = self._recurrence(st.obs, gate_t, h_curr)
            m_logits, z_mean, z_std, s_logits, val = self._heads(h_curr)

            m_dist = Categorical(logits=m_logits)
            z_dist = Normal(z_mean, z_std)
            s_dist = Categorical(logits=s_logits)

            lp = (
                gate_dist.log_prob(gate_t)
                + m_dist.log_prob(torch.tensor(st.mode, dtype=torch.long))
                + z_dist.log_prob(st.z_act).sum()
                + s_dist.log_prob(torch.tensor(st.sub_idx, dtype=torch.long))
            )
            ent = m_dist.entropy() + 0.15 * z_dist.entropy().mean() + 0.25 * s_dist.entropy()
            logps.append(lp)
            vals.append(val)
            ents.append(ent)
            g_ents.append(gate_dist.entropy())

        return torch.stack(logps), torch.stack(vals), torch.stack(ents), torch.stack(g_ents)

    def update_ppo(self, *, epochs: int = 3, clear_buffer: bool = True) -> dict[str, float]:
        """Exact 0-KL Recurrent BPTT PPO update optimizing J_t = I_rel - beta * c(a_t)."""
        if len(self.buffer) < 2:
            return dict(self.last_ppo_stats)

        steps = list(self.buffer)
        n = len(steps)
        rewards = torch.tensor([s.reward for s in steps], dtype=torch.float32)
        old_vals = torch.tensor([s.value for s in steps], dtype=torch.float32)
        old_logps = torch.tensor([s.logp for s in steps], dtype=torch.float32)
        dones = [s.done for s in steps]

        # Bootstrap GAE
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
        if adv.std() > 1e-6:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        p_loss_val, v_loss_val, ent_val, kl_epoch0, kl_last = 0.0, 0.0, 0.0, 0.0, 0.0
        for ep in range(max(1, int(epochs))):
            new_logps, new_vals, ents, g_ents = self._replay_logp_val_ent(steps)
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
            ent_bonus = ents.mean()
            g_ent_bonus = g_ents.mean()

            loss = (
                p_loss
                + self.rl.value_coef * v_loss
                - self.rl.entropy_coef * ent_bonus
                - self.rl.gate_entropy_coef * g_ent_bonus
            )
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), self.rl.max_grad_norm)
            self.optimizer.step()

            p_loss_val = float(p_loss.item())
            v_loss_val = float(v_loss.item())
            ent_val = float(ent_bonus.item())

        self.update_count += 1
        if clear_buffer:
            self.buffer.clear()

        self.last_ppo_stats = {
            "policy_loss": round(p_loss_val, 5),
            "value_loss": round(v_loss_val, 5),
            "entropy": round(ent_val, 5),
            "approx_kl_epoch0": round(kl_epoch0, 7),
            "approx_kl": round(kl_last, 6),
            "updates": self.update_count,
        }
        return dict(self.last_ppo_stats)
