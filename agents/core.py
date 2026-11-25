"""Symmetric vocal-tract recurrent core: 2-ch Per-Peer Attention Gate g_t + GRU + Pointing/Loudness heads."""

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
    """Recurrent policy with 2-channel per-peer Beta attention gate and symmetric physical vocal tract.

    Tick flow:
      1. Compute 2-channel per-peer attention gate ``g_t = (g_0, g_1) ~ Beta(alpha, beta)``
         from ``(h_{t-1}, energy, silent_norm, slot0_present, slot1_present)``.
      2. Scale each peer's 8-dim acoustic slot independently using straight-through mean path
         ``g_perceived = mean + (g_t - mean).detach()`` for exact 0-KL BPTT gradients into ``gate_net``.
      3. Update recurrent core: ``h_t = LayerNorm(GRU([obs_t, gated_slots, scalars], h_{t-1}))``.
      4. Output exact factorized heads:
         - Motor head (Discrete Categorical or Continuous Normal)
         - Vocal symbol head (``<SILENCE>``, ``○``, ``△``, ``□``, ``◇`` with calm silence prior)
         - Vocal pointing head (Continuous 2D Normal ray ``point_vec in [-1, 1]^2``)
         - Vocal loudness head (Continuous Beta ``a_t in (0, 1)``: private whisper <-> map-wide shout)
         - Value estimate ``V(h_t)``
    """

    def __init__(
        self,
        obs_dim: int,
        slot_dim: int = 8,
        peer_slots: int = 2,
        motor_dim: int = 5,
        comm_dim: int = 5,
        is_continuous_motor: bool = False,
        hidden_dim: int = 64,
        silence_init_bias: float = 2.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.slot_dim = slot_dim
        self.peer_slots = peer_slots
        self.msg_dim = slot_dim * peer_slots
        self.motor_dim = motor_dim
        self.comm_dim = comm_dim
        self.is_continuous_motor = is_continuous_motor
        self.hidden_dim = hidden_dim

        # 1. Per-peer Beta attention gate head -> 2 channels x (alpha, beta)
        self.gate_net = nn.Sequential(
            _ortho(nn.Linear(hidden_dim + 2 + peer_slots, hidden_dim // 2)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden_dim // 2, peer_slots * 2), std=0.2),
        )

        # 2. Recurrent core h_t (GRU + LayerNorm)
        in_dim = obs_dim + self.msg_dim + 2 + peer_slots
        self.input_proj = nn.Sequential(_ortho(nn.Linear(in_dim, hidden_dim)), nn.Tanh())
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.h_norm = nn.LayerNorm(hidden_dim)

        # 3. Motor head
        self.motor_head = _ortho(nn.Linear(hidden_dim, motor_dim), std=0.05)
        if is_continuous_motor:
            self.motor_log_std = nn.Parameter(torch.full((motor_dim,), -0.3))
        else:
            self.register_parameter("motor_log_std", None)

        # 4. Symmetric physical vocal tract heads (symbol + continuous point_vec + continuous loudness)
        self.comm_head = _ortho(nn.Linear(hidden_dim, comm_dim), std=0.05)
        with torch.no_grad():
            self.comm_head.bias[0] = float(silence_init_bias)

        self.point_head = _ortho(nn.Linear(hidden_dim, 2), std=0.1)
        self.point_log_std = nn.Parameter(torch.full((2,), -0.5))

        self.loudness_head = _ortho(nn.Linear(hidden_dim, 2), std=0.15)

        # 5. Value head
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
        point_action: torch.Tensor | None = None,
        loudness_action: torch.Tensor | None = None,
        gate_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        """Execute one recurrent tick and return exact factorized distributions and ``h_next``."""
        B = obs.shape[0]
        msg_slots = msg.view(B, self.peer_slots, self.slot_dim)
        slot_present = (msg_slots.norm(dim=-1) > 1e-4).float()  # (B, peer_slots)
        scalars = torch.cat([energy, silent_norm, slot_present], dim=-1)  # (B, 2 + peer_slots)

        # 1. Per-peer Beta attention gate g_t in (0, 1)^peer_slots
        gate_raw = self.gate_net(torch.cat([h_prev, scalars], dim=-1)).view(B, self.peer_slots, 2)
        alpha = 1.2 + F.softplus(gate_raw[..., 0])
        beta = 1.2 + F.softplus(gate_raw[..., 1])
        gate_dist = Beta(alpha, beta)
        if gate_action is None:
            g_t = gate_dist.mean if deterministic else gate_dist.sample()
        else:
            g_t = torch.clamp(gate_action, 1e-4, 1.0 - 1e-4)
        gate_lp = gate_dist.log_prob(torch.clamp(g_t, 1e-4, 1.0 - 1e-4)).sum(-1)
        gate_ent = gate_dist.entropy().sum(-1)

        # Straight-through mean path routes BPTT gradients independently into each peer gate!
        g_perceived = gate_dist.mean + (g_t - gate_dist.mean).detach()
        perceived_msg = (msg_slots * g_perceived.unsqueeze(-1)).reshape(B, self.msg_dim)

        # 2. Recurrent state update
        core_in = self.input_proj(torch.cat([obs, perceived_msg, scalars], dim=-1))
        h_next = self.h_norm(self.gru(core_in, h_prev))

        # 3. Motor distribution
        if self.is_continuous_motor:
            m_mean = torch.tanh(self.motor_head(h_next))
            m_std = torch.exp(torch.clamp(self.motor_log_std, -2.5, 0.4)).expand_as(m_mean)
            motor_dist: Any = Normal(m_mean, m_std)
            m_act = (m_mean if deterministic else torch.clamp(motor_dist.sample(), -1.0, 1.0)) if motor_action is None else motor_action
            motor_lp = motor_dist.log_prob(m_act).sum(-1)
            motor_ent = motor_dist.entropy().sum(-1)
        else:
            m_logits = self.motor_head(h_next)
            motor_dist = Categorical(logits=m_logits)
            m_act = (torch.argmax(m_logits, dim=-1) if deterministic else motor_dist.sample()) if motor_action is None else motor_action.long()
            motor_lp = motor_dist.log_prob(m_act)
            motor_ent = motor_dist.entropy()

        # 4. Vocal symbol head (energy-masked when below whisper cost)
        c_logits = self.comm_head(h_next)
        if can_speak is not None:
            mask = can_speak.view(-1, 1) > 0.5
            forced_silence = torch.full_like(c_logits, -1e9)
            forced_silence[:, 0] = 0.0
            c_logits = torch.where(mask, c_logits, forced_silence)
        comm_dist = Categorical(logits=c_logits)
        c_act = (torch.argmax(c_logits, dim=-1) if deterministic else comm_dist.sample()) if comm_action is None else comm_action.long()
        comm_lp = comm_dist.log_prob(c_act)
        comm_ent = comm_dist.entropy()

        # 5. Continuous pointing ray & whisper->shout loudness (credit assigned ONLY when speaking!)
        spoke_mask = (c_act != 0).float()
        p_mean = torch.tanh(self.point_head(h_next))
        p_std = torch.exp(torch.clamp(self.point_log_std, -2.0, 0.2)).expand_as(p_mean)
        point_dist = Normal(p_mean, p_std)
        p_act = (p_mean if deterministic else torch.clamp(point_dist.sample(), -1.0, 1.0)) if point_action is None else point_action
        point_lp = point_dist.log_prob(p_act).sum(-1) * spoke_mask
        point_ent = point_dist.entropy().sum(-1) * spoke_mask

        l_raw = self.loudness_head(h_next)
        l_alpha = 1.3 + F.softplus(l_raw[..., 0])
        l_beta = 1.3 + F.softplus(l_raw[..., 1])
        loud_dist = Beta(l_alpha, l_beta)
        l_act = (loud_dist.mean if deterministic else loud_dist.sample()) if loudness_action is None else torch.clamp(loudness_action, 1e-4, 1.0 - 1e-4)
        loud_lp = loud_dist.log_prob(torch.clamp(l_act, 1e-4, 1.0 - 1e-4)) * spoke_mask
        loud_ent = loud_dist.entropy() * spoke_mask

        value = self.value_head(h_next).squeeze(-1)

        return {
            "h_next": h_next,
            "gate_action": g_t,
            "gate_alpha": alpha,
            "gate_beta": beta,
            "gate_mean": gate_dist.mean,
            "gate_log_prob": gate_lp,
            "gate_entropy": gate_ent,
            "slot_present": slot_present,
            "motor_action": m_act,
            "motor_dist": motor_dist,
            "motor_log_prob": motor_lp,
            "motor_entropy": motor_ent,
            "comm_action": c_act,
            "comm_dist": comm_dist,
            "comm_log_prob": comm_lp,
            "comm_entropy": comm_ent,
            "point_action": p_act,
            "point_mean": p_mean,
            "point_log_prob": point_lp,
            "point_entropy": point_ent,
            "loudness_action": l_act,
            "loudness_mean": loud_dist.mean,
            "loudness_log_prob": loud_lp,
            "loudness_entropy": loud_ent,
            "value": value,
        }


class EnsembleWorldPredictor(nn.Module):
    """3-head cosine-distance ensemble predictor separating epistemic novelty from noise."""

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

        # motor + comm_onehot + (point_x, point_y, loudness)
        in_dim = hidden_dim + motor_dim + comm_dim + 3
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

    def encode_actions(
        self,
        motor_act: torch.Tensor,
        comm_act: torch.Tensor,
        point_act: torch.Tensor,
        loud_act: torch.Tensor,
    ) -> torch.Tensor:
        m = motor_act.float() if self.is_continuous_motor else F.one_hot(motor_act.long(), self.motor_dim).float()
        c = F.one_hot(comm_act.long(), self.comm_dim).float()
        spoke = (comm_act != 0).float().unsqueeze(-1)
        return torch.cat([m, c, point_act * spoke, loud_act.unsqueeze(-1) * spoke], dim=-1)

    def forward_metrics(
        self,
        h_t: torch.Tensor,
        motor_act: torch.Tensor,
        comm_act: torch.Tensor,
        point_act: torch.Tensor,
        loud_act: torch.Tensor,
        target_next: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([h_t.detach(), self.encode_actions(motor_act, comm_act, point_act, loud_act)], dim=-1)
        y_unit = F.normalize(target_next, p=2, dim=-1, eps=1e-6)
        preds = torch.stack([F.normalize(head(x), p=2, dim=-1, eps=1e-6) for head in self.heads], dim=0)
        cos_dist = 1.0 - (preds * y_unit.unsqueeze(0)).sum(dim=-1)
        mean_error = cos_dist.mean(dim=0)
        disagreement = preds.var(dim=0, unbiased=False).mean(dim=-1) * self.target_dim
        return {
            "loss": cos_dist.mean(),
            "pred_error": mean_error,
            "epistemic_disagreement": disagreement,
        }
