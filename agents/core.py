"""Recurrent agentic neural core: InputGate g_t, GRU h_t, LatentThought z_t, EnsemblePredictor.

Every action head exposes exact analytical probabilities/distributions so the user
and test suite can inspect P(move), P(speak/signal), and P(listen gate g_t) at every tick.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical, Normal


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class RecurrentOmiCore(nn.Module):
    """Stateful recurrent policy with learnable continuous input gate and private latent loop.

    Tick flow:
      1. ``gate_dist = Beta(alpha, beta)`` from ``(h_{t-1}, msg_present, energy, silent_ticks)``.
      2. Sample ``g_t in (0, 1)`` and gate incoming message: ``e_perceived = g_t * e_t``.
      3. Sample private latent thought ``z_t ~ N(mu_z(h_{t-1}), sigma_z(h_{t-1}))`` (runs even in silence!).
      4. Update recurrent core: ``h_t = LayerNorm(GRU([obs_t, e_perceived, z_t, scalars], h_{t-1}))``.
      5. Output factorized heads:
         - motor head (Discrete Categorical or Continuous Normal)
         - communication head (Categorical over ``<SILENCE>`` + proto-signals)
         - state value ``V(h_t)``
    """

    def __init__(
        self,
        obs_dim: int,
        msg_dim: int,
        motor_dim: int,
        comm_dim: int,
        is_continuous_motor: bool = False,
        hidden_dim: int = 64,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.msg_dim = msg_dim
        self.motor_dim = motor_dim
        self.comm_dim = comm_dim
        self.is_continuous_motor = is_continuous_motor
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # 1. Input gate head (depends on previous hidden state + signal presence + energy + silence duration)
        self.gate_net = nn.Sequential(
            _ortho(nn.Linear(hidden_dim + 3, hidden_dim // 2)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden_dim // 2, 2), std=0.2),
        )

        # 2. Private latent thought z_t (evolves privately even when g_t -> 0 or bus is silent)
        self.thought_net = nn.Sequential(
            _ortho(nn.Linear(hidden_dim + 2, hidden_dim // 2)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden_dim // 2, 2 * latent_dim), std=0.2),
        )

        # 3. Recurrent core h_t (GRU + LayerNorm for stability across silent streaks)
        in_dim = obs_dim + msg_dim + latent_dim + 3
        self.input_proj = nn.Sequential(_ortho(nn.Linear(in_dim, hidden_dim)), nn.Tanh())
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.h_norm = nn.LayerNorm(hidden_dim)

        # 4. Factorized policy & value heads
        self.motor_head = _ortho(nn.Linear(hidden_dim, motor_dim), std=0.05)
        if is_continuous_motor:
            self.motor_log_std = nn.Parameter(torch.full((motor_dim,), -0.3))
        else:
            self.register_parameter("motor_log_std", None)

        self.comm_head = _ortho(nn.Linear(hidden_dim, comm_dim), std=0.05)
        # Slight initial bias toward <SILENCE> so untrained agent doesn't spam every tick
        with torch.no_grad():
            self.comm_head.bias[0] = 0.65

        self.value_head = _ortho(nn.Linear(hidden_dim, 1), std=1.0)

    def init_hidden(self, batch_size: int = 1, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    def forward_tick(
        self,
        obs: torch.Tensor,
        msg: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        energy: torch.Tensor,
        silent_norm: torch.Tensor,
        can_speak: torch.Tensor | None = None,
        motor_action: torch.Tensor | None = None,
        comm_action: torch.Tensor | None = None,
        gate_action: torch.Tensor | None = None,
        z_override: torch.Tensor | None = None,
        z_eps: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        """Execute one recurrent tick and return actions, exact distributions, and new h_t."""
        msg_present = (msg.norm(dim=-1, keepdim=True) > 1e-4).float()
        scalars = torch.cat([energy, silent_norm, msg_present], dim=-1)  # (B, 3)

        # Input Gate g_t ~ Beta(alpha, beta) in (0, 1)
        gate_raw = self.gate_net(torch.cat([h_prev, scalars], dim=-1))
        alpha = 1.2 + F.softplus(gate_raw[..., 0:1])
        beta = 1.2 + F.softplus(gate_raw[..., 1:2])
        gate_dist = Beta(alpha, beta)
        if gate_action is None:
            g_t = gate_dist.mean if deterministic else gate_dist.sample()
        else:
            g_t = torch.clamp(gate_action, 1e-4, 1.0 - 1e-4)
        gate_lp = gate_dist.log_prob(torch.clamp(g_t, 1e-4, 1.0 - 1e-4)).squeeze(-1)
        gate_ent = gate_dist.entropy().squeeze(-1)

        # Perceived message strictly gated by g_t, with straight-through mean path for BPTT into gate_net!
        g_perceived = gate_dist.mean + (g_t - gate_dist.mean).detach()
        perceived_msg = g_perceived * msg

        # Private latent thought z_t
        thought_raw = self.thought_net(torch.cat([h_prev, energy, silent_norm], dim=-1))
        z_mu, z_logstd = torch.chunk(thought_raw, 2, dim=-1)
        z_std = torch.exp(torch.clamp(z_logstd, -3.0, 0.5))
        if z_override is not None:
            z_t = z_override
            eps_used = torch.zeros_like(z_std)
        elif z_eps is not None:
            eps_used = z_eps
            z_t = z_mu + z_std * eps_used
        elif deterministic:
            eps_used = torch.zeros_like(z_std)
            z_t = z_mu
        else:
            eps_used = torch.randn_like(z_std)
            z_t = z_mu + z_std * eps_used

        # Recurrent state update
        core_in = self.input_proj(torch.cat([obs, perceived_msg, z_t, scalars], dim=-1))
        h_next = self.h_norm(self.gru(core_in, h_prev))

        # Motor distribution
        if self.is_continuous_motor:
            m_mean = torch.tanh(self.motor_head(h_next))
            m_std = torch.exp(torch.clamp(self.motor_log_std, -2.5, 0.4)).expand_as(m_mean)
            motor_dist: Any = Normal(m_mean, m_std)
            if motor_action is None:
                m_act = m_mean if deterministic else torch.clamp(motor_dist.sample(), -1.0, 1.0)
            else:
                m_act = motor_action
            motor_lp = motor_dist.log_prob(m_act).sum(-1)
            motor_ent = motor_dist.entropy().sum(-1)
        else:
            m_logits = self.motor_head(h_next)
            motor_dist = Categorical(logits=m_logits)
            if motor_action is None:
                m_act = torch.argmax(m_logits, dim=-1) if deterministic else motor_dist.sample()
            else:
                m_act = motor_action.long()
            motor_lp = motor_dist.log_prob(m_act)
            motor_ent = motor_dist.entropy()

        # Communication distribution (<SILENCE> + proto-signals), masked if energy too low
        c_logits = self.comm_head(h_next)
        if can_speak is not None:
            # When cannot speak, mask non-silence logits to -1e9 so P(<SILENCE>) = 1.0 cleanly
            mask = can_speak.view(-1, 1) > 0.5
            forced_silence = torch.full_like(c_logits, -1e9)
            forced_silence[:, 0] = 0.0
            c_logits = torch.where(mask, c_logits, forced_silence)

        comm_dist = Categorical(logits=c_logits)
        if comm_action is None:
            c_act = torch.argmax(c_logits, dim=-1) if deterministic else comm_dist.sample()
        else:
            c_act = comm_action.long()
        comm_lp = comm_dist.log_prob(c_act)
        comm_ent = comm_dist.entropy()

        value = self.value_head(h_next).squeeze(-1)

        return {
            "h_next": h_next,
            "z_t": z_t,
            "z_eps": eps_used,
            "gate_action": g_t,
            "gate_alpha": alpha,
            "gate_beta": beta,
            "gate_mean": gate_dist.mean,
            "gate_log_prob": gate_lp,
            "gate_entropy": gate_ent,
            "motor_action": m_act,
            "motor_dist": motor_dist,
            "motor_log_prob": motor_lp,
            "motor_entropy": motor_ent,
            "comm_action": c_act,
            "comm_dist": comm_dist,
            "comm_log_prob": comm_lp,
            "comm_entropy": comm_ent,
            "value": value,
        }


class EnsembleWorldPredictor(nn.Module):
    """M-head ensemble predictor separating epistemic uncertainty from raw noise.

    Predicts the next L2-normalized joint target ``y_{t+1} = L2([obs_{t+1}, msg_{t+1}])``
    from ``(h_t, a_move, a_comm)`` using cosine distance:
      - High ensemble disagreement => *learnable unknown* (information attractor).
      - High error with low disagreement => *irreducible noise* (agent can close g_t).
    """

    def __init__(
        self,
        hidden_dim: int,
        motor_dim: int,
        comm_dim: int,
        target_dim: int,
        is_continuous_motor: bool = False,
        ensemble_size: int = 3,
    ) -> None:
        super().__init__()
        self.motor_dim = motor_dim
        self.comm_dim = comm_dim
        self.target_dim = target_dim
        self.is_continuous_motor = is_continuous_motor
        self.ensemble_size = max(2, int(ensemble_size))

        in_dim = hidden_dim + motor_dim + comm_dim
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, target_dim),
                )
                for _ in range(self.ensemble_size)
            ]
        )

    def encode_actions(self, motor_act: torch.Tensor, comm_act: torch.Tensor) -> torch.Tensor:
        m = motor_act.float() if self.is_continuous_motor else F.one_hot(motor_act.long(), self.motor_dim).float()
        c = F.one_hot(comm_act.long(), self.comm_dim).float()
        return torch.cat([m, c], dim=-1)

    def forward_metrics(
        self,
        h_t: torch.Tensor,
        motor_act: torch.Tensor,
        comm_act: torch.Tensor,
        target_next: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([h_t.detach(), self.encode_actions(motor_act, comm_act)], dim=-1)
        y_unit = F.normalize(target_next, p=2, dim=-1, eps=1e-6)

        preds = torch.stack([F.normalize(head(x), p=2, dim=-1, eps=1e-6) for head in self.heads], dim=0)
        # Cosine distance per head: 1 - cos(pred, target) in [0, 2]
        cos_dist = 1.0 - (preds * y_unit.unsqueeze(0)).sum(dim=-1)  # (M, B)
        mean_error = cos_dist.mean(dim=0)  # (B,)
        # Epistemic disagreement: mean variance across ensemble predictions on unit sphere
        disagreement = preds.var(dim=0, unbiased=False).mean(dim=-1) * self.target_dim  # (B,)
        return {
            "loss": cos_dist.mean(),
            "pred_error": mean_error,
            "epistemic_disagreement": disagreement,
        }
