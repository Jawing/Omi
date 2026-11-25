"""Unboxed recurrent core: 3-ch Sensory Permeability Gate (peer0, peer1, field) + GRU + Continuous Wave."""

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
    """Unlabeled continuous-expression mind: strictly separated Peer0 / Peer1 / Field permeability.

    Tick flow:
      1. Compute 3-channel sensory permeability ``g_t = (g_peer0, g_peer1, g_field) ~ Beta``
         from ``(h_{t-1}, energy, still_norm, slot0_present, slot1_present, slot2_present)``.
      2. Cleanly modulate each incoming channel with straight-through exact 0-KL BPTT:
         - Slot 0 (Peer 0 waves) & peer acoustic gradient ``obs[32..34]`` -> gated by ``g_peer0`` (or max peer gate).
         - Slot 1 (Peer 1 / crowd waves) -> gated by ``g_peer1``.
         - Slot 2 (Field resonance pulses), external radial rings ``obs[4..28]``, & field gradient ``obs[34..36]``
           -> gated strictly by ``g_field`` (closing a peer gate NEVER blocks the physical world!).
      3. Update recurrent memory ``h_t = LayerNorm(GRU([gated_obs, gated_waves, scalars], h_{t-1}))``.
      4. Emit completely unlabeled continuous actions: force ``[-1,1]^2``, stillness/emit gate, ``amp``, ``wave[-1,1]^4``.
    """

    def __init__(
        self,
        obs_dim: int = 36,
        wave_dim: int = 4,
        peer_slots: int = 2,
        field_slots: int = 1,
        hidden_dim: int = 64,
        silence_init_bias: float = 1.6,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.wave_dim = wave_dim
        self.slot_dim = wave_dim + 2
        self.peer_slots = peer_slots
        self.field_slots = field_slots
        self.total_slots = peer_slots + field_slots  # 3 slots: [peer0, peer1, field]
        self.msg_dim = self.slot_dim * self.total_slots  # 18 dims
        self.gate_channels = self.total_slots            # 3 channels: (peer0, peer1, field)
        self.hidden_dim = hidden_dim

        # 1. 3-channel sensory permeability gate g_t in (0, 1)^3
        self.gate_net = nn.Sequential(
            _ortho(nn.Linear(hidden_dim + 2 + self.total_slots, hidden_dim // 2)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden_dim // 2, self.gate_channels * 2), std=0.2),
        )

        # 2. Recurrent core h_t (Past -> Present -> Future)
        in_dim = obs_dim + self.msg_dim + 2 + self.total_slots
        self.input_proj = nn.Sequential(_ortho(nn.Linear(in_dim, hidden_dim)), nn.Tanh())
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.h_norm = nn.LayerNorm(hidden_dim)

        # 3. Continuous physical motion head v_t in [-1, 1]^2
        self.force_head = _ortho(nn.Linear(hidden_dim, 2), std=0.1)
        self.force_log_std = nn.Parameter(torch.full((2,), -0.4))

        # 4. Unlabeled wave heads: stillness/emit gate + continuous amplitude + continuous wave w_t
        self.emit_head = _ortho(nn.Linear(hidden_dim, 2), std=0.05)
        with torch.no_grad():
            self.emit_head.bias[0] = float(silence_init_bias)

        self.amp_head = _ortho(nn.Linear(hidden_dim, 2), std=0.15)
        self.wave_head = _ortho(nn.Linear(hidden_dim, wave_dim), std=0.12)
        self.wave_log_std = nn.Parameter(torch.full((wave_dim,), -0.45))

        # 5. Value estimate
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
        amp_action: torch.Tensor | None = None,
        wave_action: torch.Tensor | None = None,
        gate_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        B = obs.shape[0]
        msg_slots = msg.view(B, self.total_slots, self.slot_dim)
        slot_present = (msg_slots.norm(dim=-1) > 1e-4).float()
        scalars = torch.cat([energy, still_norm, slot_present], dim=-1)

        # 1. Sensory permeability gate g_t = (g_peer0, g_peer1, g_field)
        g_raw = self.gate_net(torch.cat([h_prev, scalars], dim=-1)).view(B, self.gate_channels, 2)
        alpha = 1.2 + F.softplus(g_raw[..., 0])
        beta = 1.2 + F.softplus(g_raw[..., 1])
        gate_dist = Beta(alpha, beta)
        g_t = (gate_dist.mean if deterministic else gate_dist.sample()) if gate_action is None else torch.clamp(gate_action, 1e-4, 1.0 - 1e-4)
        gate_lp = gate_dist.log_prob(torch.clamp(g_t, 1e-4, 1.0 - 1e-4)).sum(-1)
        gate_ent = gate_dist.entropy().sum(-1)

        # Exact straight-through gating: each wave slot is modulated strictly by its own channel!
        g_st = gate_dist.mean + (g_t - gate_dist.mean).detach()
        gated_waves = (msg_slots * g_st.unsqueeze(-1)).reshape(B, self.msg_dim)
        g_peer_mean = g_st[:, : self.peer_slots].mean(dim=-1, keepdim=True)
        g_field_rad = 0.25 + 0.75 * g_st[:, self.peer_slots : self.peer_slots + 1]
        g_field_wave = g_st[:, self.peer_slots : self.peer_slots + 1]
        # obs layout (36d): [0..4] proprio | [4..28] radial matter/well/peer | [28..32] walls | [32..34] peer_dir | [34..36] field_dir
        gated_obs = torch.cat(
            [
                obs[:, :4],
                obs[:, 4:28] * g_field_rad,
                obs[:, 28:32],
                obs[:, 32:34] * g_peer_mean,
                obs[:, 34:36] * g_field_wave,
            ],
            dim=-1,
        )

        # 2. Recurrent state update
        core_in = self.input_proj(torch.cat([gated_obs, gated_waves, scalars], dim=-1))
        h_next = self.h_norm(self.gru(core_in, h_prev))

        # 3. Continuous physical motion force
        f_mean = torch.tanh(self.force_head(h_next))
        f_std = torch.exp(torch.clamp(self.force_log_std, -2.2, 0.0)).expand_as(f_mean)
        force_dist = Normal(f_mean, f_std)
        f_act = (f_mean if deterministic else torch.clamp(force_dist.sample(), -1.0, 1.0)) if force_action is None else force_action
        force_lp = force_dist.log_prob(f_act).sum(-1)
        force_ent = force_dist.entropy().sum(-1)

        # 4. Stillness vs. Emit gate (energy-masked when low)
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

        # 5. Unlabeled wave intensity & 4D harmonic signature (credited strictly when emitting)
        a_raw = self.amp_head(h_next)
        amp_dist = Beta(1.3 + F.softplus(a_raw[..., 0]), 1.3 + F.softplus(a_raw[..., 1]))
        a_act = (amp_dist.mean if deterministic else amp_dist.sample()) if amp_action is None else torch.clamp(amp_action, 1e-4, 1.0 - 1e-4)
        amp_lp = amp_dist.log_prob(torch.clamp(a_act, 1e-4, 1.0 - 1e-4)) * emitted_mask
        amp_ent = amp_dist.entropy() * emitted_mask

        w_mean = torch.tanh(self.wave_head(h_next))
        w_std = torch.exp(torch.clamp(self.wave_log_std, -2.0, 0.0)).expand_as(w_mean)
        wave_dist = Normal(w_mean, w_std)
        w_act = (w_mean if deterministic else torch.clamp(wave_dist.sample(), -1.0, 1.0)) if wave_action is None else wave_action
        wave_lp = wave_dist.log_prob(w_act).sum(-1) * emitted_mask
        wave_ent = wave_dist.entropy().sum(-1) * emitted_mask

        value = self.value_head(h_next).squeeze(-1)
        return {
            "h_next": h_next,
            "gate_action": g_t,
            "gate_mean": gate_dist.mean,
            "gate_alpha": alpha,
            "gate_beta": beta,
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
            "amp_action": a_act,
            "amp_mean": amp_dist.mean,
            "amp_log_prob": amp_lp,
            "amp_entropy": amp_ent,
            "wave_action": w_act,
            "wave_mean": w_mean,
            "wave_log_prob": wave_lp,
            "wave_entropy": wave_ent,
            "value": value,
        }


class EnsembleWorldPredictor(nn.Module):
    """3-head cosine-distance predictor aligning Past -> Present -> Future across (obs, waves)."""

    def __init__(self, hidden_dim: int, wave_dim: int, target_dim: int, ensemble_size: int = 3) -> None:
        super().__init__()
        self.target_dim = target_dim
        in_dim = hidden_dim + 2 + 1 + 1 + wave_dim
        self.heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, target_dim))
                for _ in range(max(2, int(ensemble_size)))
            ]
        )

    def forward_metrics(
        self,
        h_t: torch.Tensor,
        force: torch.Tensor,
        emit: torch.Tensor,
        amp: torch.Tensor,
        wave: torch.Tensor,
        target_next: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        em = emit.float().unsqueeze(-1)
        x = torch.cat([h_t.detach(), force.float(), em, amp.unsqueeze(-1) * em, wave.float() * em], dim=-1)
        y_unit = F.normalize(target_next, p=2, dim=-1, eps=1e-6)
        preds = torch.stack([F.normalize(head(x), p=2, dim=-1, eps=1e-6) for head in self.heads], dim=0)
        cos_dist = 1.0 - (preds * y_unit.unsqueeze(0)).sum(dim=-1)
        return {
            "loss": cos_dist.mean(),
            "pred_error": cos_dist.mean(dim=0),
            "epistemic_disagreement": preds.var(dim=0, unbiased=False).mean(dim=-1) * self.target_dim,
        }
