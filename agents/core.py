"""Lean recurrent meta-RL core for Omi 6.0: 1D Peer Trust Gate + GRU + 5D Actions (move, emit, 2D tone) + World Predictor."""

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
    """Minimal, zero-bloat recurrent mind for procedural mystery rooms (Grid & MuJoCo Twin).

    Every input and output carries real physical meaning:
      - Inputs: 32d natural ego-sight + proprioception/felt-ΔE + 4d heard peer ping [dx, dy, tone_0, tone_1].
      - Peer Trust Gate `g_peer ~ Beta(a, b)` modulates strictly the 4d incoming peer ping (never blinds sight!).
      - Recurrent GRU `h_t` tracks in-room glyph discovery, shift polarity, and partner reliability in-context.
      - Outputs: `move [-1,1]^2`, `emit {0,1}`, `tone [-1,1]^2`, `g_peer (0,1)`, `value`.
    """

    def __init__(
        self,
        obs_dim: int = 32,
        msg_dim: int = 4,
        tone_dim: int = 2,
        hidden_dim: int = 64,
        silence_init_bias: float = 1.15,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.msg_dim = int(msg_dim)
        self.tone_dim = int(tone_dim)
        self.hidden_dim = int(hidden_dim)

        # 1. Single clean Peer Trust/Attention Gate g_peer in (0, 1)
        self.gate_net = nn.Sequential(
            _ortho(nn.Linear(hidden_dim + 3, hidden_dim // 2)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden_dim // 2, 2), std=0.2),
        )

        # 2. Recurrent working memory h_t (learns in-context room discovery & shift adaptation!)
        in_dim = self.obs_dim + self.msg_dim + 3
        self.input_proj = nn.Sequential(_ortho(nn.Linear(in_dim, hidden_dim)), nn.Tanh())
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.h_norm = nn.LayerNorm(hidden_dim)

        # 3. Movement head (works identically for Discrete Grid steps & MuJoCo continuous motor force!)
        self.force_head = _ortho(nn.Linear(hidden_dim, 2), std=0.1)
        self.force_log_std = nn.Parameter(torch.full((2,), -0.60))

        # 4. Stillness vs. Ping toggle + compact 2D unlabeled tone
        self.emit_head = _ortho(nn.Linear(hidden_dim, 2), std=0.05)
        with torch.no_grad():
            self.emit_head.bias[0] = float(silence_init_bias)

        self.tone_head = _ortho(nn.Linear(hidden_dim, self.tone_dim), std=0.12)
        self.tone_log_std = nn.Parameter(torch.full((self.tone_dim,), -0.50))

        # 5. Critic value estimate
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
        still_norm: torch.Tensor,
        can_emit: torch.Tensor | None = None,
        force_action: torch.Tensor | None = None,
        emit_action: torch.Tensor | None = None,
        tone_action: torch.Tensor | None = None,
        gate_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        ping_present = (msg.norm(dim=-1, keepdim=True) > 1e-4).float()
        scalars = torch.cat([energy, still_norm, ping_present], dim=-1)

        # 1. Peer Trust Gate g_peer in (0, 1) with straight-through exact 0-KL BPTT
        g_raw = self.gate_net(torch.cat([h_prev, scalars], dim=-1))
        alpha = 1.2 + F.softplus(g_raw[:, 0:1])
        beta = 1.2 + F.softplus(g_raw[:, 1:2])
        gate_dist = Beta(alpha, beta)
        g_t = (gate_dist.mean if deterministic else gate_dist.sample()) if gate_action is None else torch.clamp(gate_action, 1e-4, 1.0 - 1e-4)
        gate_lp = gate_dist.log_prob(torch.clamp(g_t, 1e-4, 1.0 - 1e-4)).sum(-1)
        gate_ent = gate_dist.entropy().sum(-1)

        g_st = gate_dist.mean + (g_t - gate_dist.mean).detach()
        gated_msg = msg * g_st

        # 2. Recurrent memory step
        core_in = self.input_proj(torch.cat([obs, gated_msg, scalars], dim=-1))
        h_next = self.h_norm(self.gru(core_in, h_prev))

        # 3. Movement vector [-1, 1]^2
        f_mean = torch.tanh(self.force_head(h_next))
        f_std = torch.exp(torch.clamp(self.force_log_std, -2.2, -0.05)).expand_as(f_mean)
        force_dist = Normal(f_mean, f_std)
        f_act = (f_mean if deterministic else torch.clamp(force_dist.sample(), -1.0, 1.0)) if force_action is None else force_action
        force_lp = force_dist.log_prob(f_act).sum(-1)
        force_ent = force_dist.entropy().sum(-1)

        # 4. Quiet vs. Ping toggle (energy-masked when vitality critically low)
        e_logits = self.emit_head(h_next)
        if can_emit is not None:
            mask = can_emit.view(-1, 1) > 0.5
            forced = torch.full_like(e_logits, -1e9)
            forced[:, 0] = 0.0
            e_logits = torch.where(mask, e_logits, forced)
        emit_dist = Categorical(logits=e_logits)
        e_act = (torch.argmax(e_logits, dim=-1) if deterministic else emit_dist.sample()) if emit_action is None else emit_action.long()
        emit_lp = emit_dist.log_prob(e_act)
        emit_ent = emit_dist.entropy()
        emitted_mask = (e_act == 1).float()

        # 5. Compact 2D signal tone (credited strictly when emitting)
        t_mean = torch.tanh(self.tone_head(h_next))
        t_std = torch.exp(torch.clamp(self.tone_log_std, -2.0, -0.05)).expand_as(t_mean)
        tone_dist = Normal(t_mean, t_std)
        t_act = (t_mean if deterministic else torch.clamp(tone_dist.sample(), -1.0, 1.0)) if tone_action is None else tone_action
        tone_lp = tone_dist.log_prob(t_act).sum(-1) * emitted_mask
        tone_ent = tone_dist.entropy().sum(-1) * emitted_mask

        value = self.value_head(h_next).squeeze(-1)
        return {
            "h_next": h_next,
            "gate_action": g_t,
            "gate_mean": gate_dist.mean,
            "gate_log_prob": gate_lp,
            "gate_entropy": gate_ent,
            "force_action": f_act,
            "force_dist": force_dist,
            "force_log_prob": force_lp,
            "force_entropy": force_ent,
            "emit_action": e_act,
            "emit_dist": emit_dist,
            "emit_log_prob": emit_lp,
            "emit_entropy": emit_ent,
            "tone_action": t_act,
            "tone_mean": t_mean,
            "tone_log_prob": tone_lp,
            "tone_entropy": tone_ent,
            "value": value,
        }


class EnsembleWorldPredictor(nn.Module):
    """Lightweight forward-dynamics ensemble measuring genuine world surprise & epistemic novelty."""

    def __init__(self, hidden_dim: int = 64, tone_dim: int = 2, target_dim: int = 36, ensemble_size: int = 3) -> None:
        super().__init__()
        self.ensemble_size = max(2, int(ensemble_size))
        in_dim = hidden_dim + 2 + 1 + tone_dim
        self.members = nn.ModuleList(
            [
                nn.Sequential(
                    _ortho(nn.Linear(in_dim, hidden_dim)),
                    nn.Tanh(),
                    _ortho(nn.Linear(hidden_dim, target_dim), std=0.25),
                )
                for _ in range(self.ensemble_size)
            ]
        )

    def forward(
        self,
        h: torch.Tensor,
        force: torch.Tensor,
        emitted: torch.Tensor,
        tone: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([h, force, emitted, tone], dim=-1)
        return torch.stack([m(x) for m in self.members], dim=0)

    def predict_stats(
        self,
        h: torch.Tensor,
        force: torch.Tensor,
        emitted: torch.Tensor,
        tone: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        preds = self.forward(h, force, emitted, tone)
        mean_pred = preds.mean(dim=0)
        loss = F.mse_loss(preds, target.unsqueeze(0).expand_as(preds))
        pred_error = float(F.mse_loss(mean_pred, target).item())
        epistemic = float(preds.var(dim=0, unbiased=False).mean().item())
        return loss, pred_error, epistemic
