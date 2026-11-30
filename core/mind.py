"""Unified Nonlinear Cached-h_ctx 4-Mode Policy & Critic Head phi (Omi v14.0).

Replaces the legacy separate 64d GRU + 8d z_act sidecar with ONE minimal zero-initialized readout phi (~15 KB)
sitting directly on top of the World Model's real contextual hidden state h_ctx + [log dt, E/E_max]:

  4 Universal Physical Modes (always active on every model — the Free-Energy law decides organically!):
    0: hold_silence    — idle listening (basal fuel only)
    1: express_outward — speak directly from unified Q_omi = P_world + Delta_psi (c_speak)
    2: consolidate     — episodic replay consolidation gradient step into Delta_psi (c_think, 0 external I_rel)
    3: reflect         — ephemeral private thought tokens in working memory (c_think, 0 external I_rel)

Key Mathematical Invariants:
  1. Continuous-Time Tick-Rate Invariant 3-Way Silence Hazards:
       lambda_m = Lambda_P * exp(l_m - l_sil) for m in {express, consolidate, reflect},
       P(hold_silence over dt_beat) = exp(-(lambda_exp + lambda_con + lambda_ref) * dt_beat).
  2. Exact Neutral Birth (zero-init output heads):
       Turn-0 incoming turn probs = [0.25, 0.25, 0.25, 0.25], V(h) = 0, reverse CI = 0 identically.
  3. Nonlinear Interaction of Cached h_ctx with Ticking Elapsed Time log(dt) & Fuel E/E_max (<0.1ms per quiet tick).
  4. Exact 0-KL PPO (epoch-0 approx_kl === 0) + Resting-Prior KL regularization + strictly causal credit assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from config import ChatPhysicsConfig, RLConfig

MODE_SILENCE = 0
MODE_EXPRESS = 1
MODE_CONSOLIDATE = 2
MODE_REFLECT = 3
# Backward alias for clarity in tests/scripts referencing internal self-play
MODE_SELF_PLAY = MODE_CONSOLIDATE
NUM_MODES = 4
MODE_NAMES: tuple[str, str, str, str] = ("hold_silence", "express_outward", "consolidate", "reflect")


@dataclass
class MindAction:
    """Single emergent action chosen by policy head phi at continuous moment t."""

    mode: int
    mode_name: str
    mode_probs: list[float]
    express_rate_hz: float
    consolidate_rate_hz: float
    reflect_rate_hz: float
    logp: float
    value: float
    ci_peer_to_omi: float
    mode_onehot: torch.Tensor  # [4]


@dataclass
class _RolloutStep:
    h_ctx: torch.Tensor
    scalars: torch.Tensor
    mode: int
    is_silence_beat: bool
    dt_beat: float
    logp: float
    value: float
    reward: float = 0.0
    done: bool = False


def build_policy_scalars(
    dt_peer_sec: float,
    *,
    dt_omi_sec: float = 40.0,
    energy_norm: float = 0.5,
    last_i_space: float = 0.0,
    last_i_time: float = 0.0,
    last_c_burn: float = 0.0,
    last_sq: float = 1.0,
    is_peer_msg: bool = False,
    is_portal_omi: bool = False,
    has_thought: bool = False,
) -> np.ndarray:
    """Compact 10d continuous temporal + metabolic + event interoception vector paired with real h_ctx."""
    return np.array(
        [
            float(np.clip(np.log1p(max(0.0, float(dt_peer_sec))) / 13.0, 0.0, 1.5)),
            float(np.clip(np.log1p(max(0.0, float(dt_omi_sec))) / 10.0, 0.0, 1.5)),
            float(np.clip(energy_norm, 0.0, 1.0)),
            float(np.clip(last_i_space, -3.0, 3.0)),
            float(np.clip(last_i_time, -3.0, 3.0)),
            float(np.clip(last_c_burn, 0.0, 3.0)),
            float(np.clip(last_sq, 0.0, 1.0)),
            1.0 if is_peer_msg else 0.0,
            1.0 if is_portal_omi else 0.0,
            1.0 if has_thought else 0.0,
        ],
        dtype=np.float32,
    )


class OmiChatMind(nn.Module):
    """Minimal nonlinear 4-mode policy & critic head phi over cached LLM hidden state h_ctx + continuous scalars."""

    SCALAR_DIM = 10

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        rl: RLConfig | None = None,
        *,
        ctx_dim: int = 576,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.physics = physics or ChatPhysicsConfig()
        self.rl = rl or RLConfig()
        self.ctx_dim = int(ctx_dim)
        self.hidden_dim = int(self.physics.temporal_hidden_dim)

        if seed is not None:
            torch.manual_seed(int(seed))

        self._build_net()

        self.last_mode_onehot: torch.Tensor = torch.zeros(NUM_MODES, dtype=torch.float32)
        self.last_mode_probs: list[float] = [0.25, 0.25, 0.25, 0.25]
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

    def _build_net(self) -> None:
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, self.hidden_dim),
            nn.SiLU(),
        )
        # Nonlinear fusion of cached h_ctx with continuously ticking [log dt, E/E_max, flags]
        self.trunk = nn.Sequential(
            nn.Linear(self.hidden_dim + self.SCALAR_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.mode_head = nn.Linear(self.hidden_dim, NUM_MODES)
        self.value_head = nn.Linear(self.hidden_dim, 1)
        for head in (self.mode_head, self.value_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(self.rl.lr_policy))

    def resize_ctx_dim(self, new_ctx_dim: int) -> None:
        if int(new_ctx_dim) == self.ctx_dim:
            return
        self.ctx_dim = int(new_ctx_dim)
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.buffer.clear()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(self.rl.lr_policy))

    def _fit_ctx(self, h_ctx: torch.Tensor | np.ndarray | None) -> torch.Tensor:
        if h_ctx is None:
            return torch.zeros(self.ctx_dim, dtype=torch.float32)
        t = torch.as_tensor(h_ctx, dtype=torch.float32)
        if t.dim() == 1:
            if t.numel() < self.ctx_dim:
                return F.pad(t, (0, self.ctx_dim - t.numel()))
            return t[: self.ctx_dim]
        if t.shape[-1] < self.ctx_dim:
            return F.pad(t, (0, self.ctx_dim - t.shape[-1]))
        return t[..., : self.ctx_dim]

    def forward_heads(self, h_ctx: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hc = self._fit_ctx(h_ctx)
        z = self.trunk(torch.cat([self.ctx_proj(hc), scalars], dim=-1))
        return self.mode_head(z), self.value_head(z).squeeze(-1)

    def reset_state(self) -> None:
        self.last_mode_onehot = torch.zeros(NUM_MODES, dtype=torch.float32)
        self.last_mode_probs = [0.25, 0.25, 0.25, 0.25]
        self.last_express_rate_hz = float(self.physics.world_cadence_rate)
        self.last_ci_peer_to_omi = 0.0
        self.buffer.clear()

    def _hazards_from_logits(self, mode_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Scale base per-mode hazard rate so total quiet action hazard matches natural cadence
        base_rate = float(self.physics.world_cadence_rate) * 0.6
        d_exp = (mode_logits[MODE_EXPRESS] - mode_logits[MODE_SILENCE]).clamp(min=-8.0, max=4.0)
        d_con = (mode_logits[MODE_CONSOLIDATE] - mode_logits[MODE_SILENCE]).clamp(min=-8.0, max=4.0)
        d_ref = (mode_logits[MODE_REFLECT] - mode_logits[MODE_SILENCE]).clamp(min=-8.0, max=4.0)
        return base_rate * torch.exp(d_exp), base_rate * torch.exp(d_con), base_rate * torch.exp(d_ref)

    def mode_distribution(
        self,
        mode_logits: torch.Tensor,
        *,
        is_silence_beat: bool,
        dt_beat: float,
    ) -> tuple[Categorical, tuple[float, float, float]]:
        lam_exp, lam_con, lam_ref = self._hazards_from_logits(mode_logits)
        rates = (float(lam_exp.item()), float(lam_con.item()), float(lam_ref.item()))

        if not is_silence_beat:
            return Categorical(logits=mode_logits), rates

        dt = max(0.1, float(dt_beat))
        lam_tot = (lam_exp + lam_con + lam_ref).clamp(min=1e-8)
        p_sil = torch.exp(-lam_tot * dt).clamp(min=1e-6, max=1.0 - 3e-6)
        p_act = 1.0 - p_sil
        p_exp = (p_act * (lam_exp / lam_tot)).clamp(min=1e-6)
        p_con = (p_act * (lam_con / lam_tot)).clamp(min=1e-6)
        p_ref = (p_act * (lam_ref / lam_tot)).clamp(min=1e-6)
        probs = torch.stack([p_sil, p_exp, p_con, p_ref], dim=0)
        probs = probs / probs.sum()
        return Categorical(probs=probs), rates

    @torch.no_grad()
    def silence_hazard_rates(self, h_ctx: np.ndarray | torch.Tensor, scalars: np.ndarray | torch.Tensor) -> tuple[float, float, float]:
        """Exact continuous-time Poisson hazard rates (lambda_exp, lambda_con, lambda_ref) in Hz without mutating state."""
        hc = self._fit_ctx(h_ctx)
        sc = torch.as_tensor(scalars, dtype=torch.float32).reshape(self.SCALAR_DIM)
        logits, _ = self.forward_heads(hc, sc)
        le, lc, lr = self._hazards_from_logits(logits)
        return float(le.item()), float(lc.item()), float(lr.item())

    @staticmethod
    def encode_mode_onehot(mode: int) -> torch.Tensor:
        v = torch.zeros(NUM_MODES, dtype=torch.float32)
        v[int(np.clip(mode, 0, NUM_MODES - 1))] = 1.0
        return v

    @torch.no_grad()
    def act(
        self,
        h_ctx: np.ndarray | torch.Tensor,
        scalars: np.ndarray | torch.Tensor,
        *,
        is_silence_beat: bool = False,
        dt_beat: float = 3.5,
        deterministic: bool = False,
        force_mode: int | None = None,
        record_step: bool = True,
    ) -> MindAction:
        """Evaluate cached h_ctx + live continuous scalars and choose among the 4 universal physical modes."""
        hc = self._fit_ctx(h_ctx)
        sc = torch.as_tensor(scalars, dtype=torch.float32).reshape(self.SCALAR_DIM)
        mode_logits, value = self.forward_heads(hc, sc)
        mode_dist, (r_exp, r_con, r_ref) = self.mode_distribution(
            mode_logits, is_silence_beat=is_silence_beat, dt_beat=dt_beat
        )

        if force_mode is not None:
            mode_t = torch.tensor(int(np.clip(force_mode, 0, NUM_MODES - 1)), dtype=torch.long)
        elif deterministic:
            mode_t = torch.argmax(mode_dist.probs)
        else:
            mode_t = mode_dist.sample()
        logp = float(mode_dist.log_prob(mode_t).item())

        # Exact Counterfactual Reverse Causal Influence I(Peer -> Omi | W) = D_KL(pi(. | h_ctx) || pi(. | 0))
        sc_null = sc.clone()
        sc_null[7] = 0.0  # is_peer_msg = 0
        sc_null[8] = 0.0  # is_portal_omi = 0
        logits_null, _ = self.forward_heads(torch.zeros_like(hc), sc_null)
        p_act = F.softmax(mode_logits, dim=-1).clamp(min=1e-7)
        p_null = F.softmax(logits_null, dim=-1).clamp(min=1e-7)
        ci_rev = float(np.clip((p_act * (torch.log(p_act) - torch.log(p_null))).sum().item(), 0.0, 4.0))

        mode_int = int(mode_t.item())
        oh = self.encode_mode_onehot(mode_int)
        self.last_mode_onehot = oh
        self.last_mode_probs = [round(float(x), 4) for x in mode_dist.probs.tolist()]
        self.last_express_rate_hz = r_exp
        self.last_ci_peer_to_omi = ci_rev

        if record_step:
            self.buffer.append(
                _RolloutStep(
                    h_ctx=hc.detach().clone(),
                    scalars=sc.detach().clone(),
                    mode=mode_int,
                    is_silence_beat=bool(is_silence_beat),
                    dt_beat=float(dt_beat),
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
            express_rate_hz=r_exp,
            consolidate_rate_hz=r_con,
            reflect_rate_hz=r_ref,
            logp=logp,
            value=float(value.item()),
            ci_peer_to_omi=ci_rev,
            mode_onehot=oh,
        )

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

    def _eval_buffer(self, steps: list[_RolloutStep]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logps: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        kl_rests: list[torch.Tensor] = []

        p_rest_sil = torch.tensor([0.97, 0.01, 0.01, 0.01], dtype=torch.float32)
        p_rest_evt = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)

        for st in steps:
            logits, val = self.forward_heads(st.h_ctx, st.scalars)
            m_dist, _ = self.mode_distribution(logits, is_silence_beat=st.is_silence_beat, dt_beat=st.dt_beat)
            lp = m_dist.log_prob(torch.tensor(st.mode, dtype=torch.long))
            p_m = m_dist.probs.clamp(min=1e-7)
            p_ref = p_rest_sil if st.is_silence_beat else p_rest_evt
            kl_m = (p_m * (torch.log(p_m) - torch.log(p_ref))).sum()
            logps.append(lp)
            vals.append(val)
            kl_rests.append(kl_m)

        return torch.stack(logps), torch.stack(vals), torch.stack(kl_rests)

    def update_ppo(
        self,
        *,
        last_h_ctx: np.ndarray | torch.Tensor | None = None,
        last_scalars: np.ndarray | torch.Tensor | None = None,
        epochs: int = 3,
        clear_buffer: bool = True,
    ) -> dict[str, float]:
        """Exact 0-KL PPO with critic-baselined GAE + Resting-Prior KL over all 4 universal modes."""
        if len(self.buffer) < 2:
            return dict(self.last_ppo_stats)

        steps = list(self.buffer)
        n = len(steps)
        rewards = torch.tensor([s.reward for s in steps], dtype=torch.float32)
        old_vals = torch.tensor([s.value for s in steps], dtype=torch.float32)
        old_logps = torch.tensor([s.logp for s in steps], dtype=torch.float32)
        dones = [s.done for s in steps]

        with torch.no_grad():
            if dones[-1]:
                next_val = 0.0
            else:
                hc_n = self._fit_ctx(last_h_ctx if last_h_ctx is not None else steps[-1].h_ctx)
                sc_n = (
                    torch.as_tensor(last_scalars, dtype=torch.float32).reshape(self.SCALAR_DIM)
                    if last_scalars is not None
                    else steps[-1].scalars
                )
                _, nv = self.forward_heads(hc_n, sc_n)
                next_val = float(nv.item())

        adv = torch.zeros(n, dtype=torch.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            nv = next_val if t == n - 1 else float(old_vals[t + 1].item())
            mask = 0.0 if dones[t] else 1.0
            delta = float(rewards[t].item()) + self.rl.gamma * nv * mask - float(old_vals[t].item())
            last_gae = delta + self.rl.gamma * self.rl.gae_lambda * mask * last_gae
            adv[t] = last_gae
        returns = adv + old_vals

        rms = float(torch.sqrt(adv.pow(2).mean()).item())
        adv = (adv / max(0.35, rms)).clamp(min=-3.0, max=3.0)

        p_loss_val, v_loss_val, kl_r_val, kl_epoch0, kl_last = 0.0, 0.0, 0.0, 0.0, 0.0
        for ep in range(max(1, int(epochs))):
            new_logps, new_vals, kl_rests = self._eval_buffer(steps)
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

    def export_state(self) -> dict[str, Any]:
        return {
            "ctx_dim": self.ctx_dim,
            "model_state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "update_count": int(self.update_count),
            "last_mode_onehot": self.last_mode_onehot.detach().cpu(),
            "last_mode_probs": list(self.last_mode_probs),
            "last_express_rate_hz": float(self.last_express_rate_hz),
            "last_ci_peer_to_omi": float(self.last_ci_peer_to_omi),
            "last_ppo_stats": dict(self.last_ppo_stats),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        saved_dim = int(state.get("ctx_dim", self.ctx_dim))
        if saved_dim != self.ctx_dim:
            self.resize_ctx_dim(saved_dim)
        if state.get("model_state"):
            self.load_state_dict(state["model_state"])
        self.update_count = int(state.get("update_count", 0))
        if state.get("last_mode_onehot") is not None:
            self.last_mode_onehot = torch.as_tensor(state["last_mode_onehot"], dtype=torch.float32)
        self.last_mode_probs = list(state.get("last_mode_probs", [0.25, 0.25, 0.25, 0.25]))
        self.last_express_rate_hz = float(state.get("last_express_rate_hz", self.physics.world_cadence_rate))
        self.last_ci_peer_to_omi = float(state.get("last_ci_peer_to_omi", 0.0))
        self.last_ppo_stats = dict(state.get("last_ppo_stats", self.last_ppo_stats))
