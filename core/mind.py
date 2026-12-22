"""Two-mode continuous-time Semi-Markov policy and value head over cached h_ctx and live scalars.

Outward modes (symmetric):
  0: hold_silence    - do not speak outward (quiet rest or idle consolidation on own time)
  1: express_outward - generate a message from Q_omi = P_world + Delta_psi

- On incoming turns: symmetric 50/50 zero-initialized birth policy over {hold_silence, express_outward}.
- On silence beats of duration dt: peer-adaptive continuous-time Poisson hazard
    lambda_exp = base_rate_hz * exp(clamp(l_exp - l_sil, -8, 1)),
    P(hold_silence) = exp(-lambda_exp * dt),  P(express_outward) = 1 - exp(-lambda_exp * dt).
- Optimization: continuous-time Semi-Markov differential TD (tick-rate invariant):
    delta_k = r_k - J_bar * dt_k + exp(-rho * dt_k) * V(s_{k+1}) - V(s_k).
"""

from __future__ import annotations

import math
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
NUM_MODES = 2
MODE_NAMES: tuple[str, str] = ("hold_silence", "express_outward")


@dataclass
class MindAction:
    """Single outward action chosen by policy head phi at continuous moment t."""

    mode: int
    mode_name: str
    mode_probs: list[float]
    express_rate_hz: float
    logp: float
    value: float
    ci_peer_to_omi: float
    mode_onehot: torch.Tensor  # [2]


@dataclass
class _RolloutStep:
    h_ctx: torch.Tensor
    scalars: torch.Tensor
    mode: int
    is_silence_beat: bool
    dt_beat: float  # Sampling window used for Poisson silence hazard in act() (immutable)
    dt_sec: float   # Semi-Markov sojourn interval [t_k, t_{k+1}] for differential TD
    base_rate_hz: float
    logp: float
    value: float
    reward: float = 0.0
    done: bool = False


def build_policy_scalars(
    dt_peer_sec: float,
    *,
    dt_omi_sec: float = 20.0,
    energy_norm: float = 0.5,
    last_i_space: float = 0.0,
    last_i_time: float = 0.0,
    last_c_burn: float = 0.0,
    last_sq: float = 1.0,
    is_peer_msg: bool = False,
    is_portal_omi: bool = False,
) -> np.ndarray:
    """Compact 9d continuous temporal + metabolic + event interoception vector paired with h_ctx."""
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
        ],
        dtype=np.float32,
    )


class OmiChatMind(nn.Module):
    """Symmetric 2-mode Semi-Markov policy & differential critic head over h_ctx + continuous scalars."""

    SCALAR_DIM = 9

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
        self.last_mode_probs: list[float] = [0.5, 0.5]
        self.last_incoming_speak_prob: float = 0.5
        self.last_express_rate_hz: float = float(self.physics.world_cadence_rate)
        self.last_ci_peer_to_omi: float = 0.0
        self.avg_j_num: float = 0.0
        self.avg_j_den: float = 0.0
        self.avg_j_rate: float = 0.0
        self.buffer: list[_RolloutStep] = []
        self.update_count: int = 0
        self.last_ppo_stats: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "avg_j_rate": 0.0,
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
        self.trunk = nn.Sequential(
            nn.Linear(self.hidden_dim + self.SCALAR_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.reply_head = nn.Linear(self.hidden_dim, NUM_MODES)
        self.init_head = nn.Linear(self.hidden_dim, NUM_MODES)
        self.value_head = nn.Linear(self.hidden_dim, 1)
        for head in (self.reply_head, self.init_head, self.value_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self._build_optimizer()

    def _build_optimizer(self) -> None:
        lr = float(self.rl.lr_policy)
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": (
                        list(self.ctx_proj.parameters())
                        + list(self.trunk.parameters())
                        + list(self.reply_head.parameters())
                        + list(self.init_head.parameters())
                    ),
                    "lr": lr,
                },
                {"params": list(self.value_head.parameters()), "lr": lr * 0.5},
            ],
            eps=1e-3,
        )

    def resize_ctx_dim(self, new_ctx_dim: int, *, force: bool = False) -> None:
        """Re-initialize only ctx_proj when switching world models or hidden sizes; preserve trunk, heads, and J_bar."""
        if int(new_ctx_dim) == self.ctx_dim and not force:
            return
        self.ctx_dim = int(new_ctx_dim)
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.buffer.clear()
        self._build_optimizer()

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

    def forward_heads(
        self,
        h_ctx: torch.Tensor,
        scalars: torch.Tensor,
        *,
        is_silence_beat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hc = self._fit_ctx(h_ctx)
        z = self.trunk(torch.cat([self.ctx_proj(hc), scalars], dim=-1))
        logits = self.init_head(z) if is_silence_beat else self.reply_head(z)
        return logits, self.value_head(z).squeeze(-1)

    @torch.no_grad()
    def value_estimate(self, h_ctx: np.ndarray | torch.Tensor, scalars: np.ndarray | torch.Tensor) -> float:
        """Evaluate differential state value V(s) without mutating rollout state."""
        hc = self._fit_ctx(h_ctx)
        sc = torch.as_tensor(scalars, dtype=torch.float32).reshape(self.SCALAR_DIM)
        _, val = self.forward_heads(hc, sc, is_silence_beat=False)
        return float(val.item())

    def reset_state(self) -> None:
        self.last_mode_onehot = torch.zeros(NUM_MODES, dtype=torch.float32)
        self.last_mode_probs = [0.5, 0.5]
        self.last_incoming_speak_prob = 0.5
        self.last_express_rate_hz = float(self.physics.world_cadence_rate)
        self.last_ci_peer_to_omi = 0.0
        self.avg_j_num = 0.0
        self.avg_j_den = 0.0
        self.avg_j_rate = 0.0
        self.buffer.clear()

    def _hazard_from_logits(self, mode_logits: torch.Tensor, *, base_rate_hz: float | None = None) -> torch.Tensor:
        base = float(base_rate_hz) if base_rate_hz is not None else float(self.physics.world_cadence_rate)
        base = float(np.clip(base, 1.0 / (7.0 * 86400.0), 0.5))
        delta = (mode_logits[MODE_EXPRESS] - mode_logits[MODE_SILENCE]).clamp(min=-8.0, max=1.0)
        return base * torch.exp(delta)

    def mode_distribution(
        self,
        mode_logits: torch.Tensor,
        *,
        is_silence_beat: bool,
        dt_beat: float,
        base_rate_hz: float | None = None,
    ) -> tuple[Categorical, float]:
        lam_exp = self._hazard_from_logits(mode_logits, base_rate_hz=base_rate_hz)
        rate = float(lam_exp.item())

        if not is_silence_beat:
            margin = 3.2 * torch.tanh((mode_logits[MODE_EXPRESS] - mode_logits[MODE_SILENCE]) / 3.2)
            bounded_logits = torch.stack([torch.zeros_like(margin), margin], dim=0)
            return Categorical(logits=bounded_logits), rate

        dt = max(0.05, float(dt_beat))
        p_sil = torch.exp(-lam_exp * dt).clamp(min=1e-6, max=1.0 - 1e-6)
        p_exp = 1.0 - p_sil
        probs = torch.stack([p_sil, p_exp], dim=0)
        return Categorical(probs=probs), rate

    @torch.no_grad()
    def silence_hazard_rate(
        self,
        h_ctx: np.ndarray | torch.Tensor,
        scalars: np.ndarray | torch.Tensor,
        *,
        base_rate_hz: float | None = None,
    ) -> float:
        """Exact continuous-time Poisson express hazard rate lambda_exp in Hz without mutating state."""
        hc = self._fit_ctx(h_ctx)
        sc = torch.as_tensor(scalars, dtype=torch.float32).reshape(self.SCALAR_DIM)
        logits, _ = self.forward_heads(hc, sc, is_silence_beat=True)
        return float(self._hazard_from_logits(logits, base_rate_hz=base_rate_hz).item())

    @torch.no_grad()
    def incoming_speak_prob(self, h_ctx: np.ndarray | torch.Tensor, scalars: np.ndarray | torch.Tensor) -> float:
        """Counterfactual P(express_outward | addressed right now) without mutating state."""
        hc = self._fit_ctx(h_ctx)
        sc = torch.as_tensor(scalars, dtype=torch.float32).reshape(self.SCALAR_DIM).clone()
        sc[7] = 1.0  # is_peer_msg = 1
        sc[8] = 0.0
        logits, _ = self.forward_heads(hc, sc, is_silence_beat=False)
        dist, _ = self.mode_distribution(logits, is_silence_beat=False, dt_beat=1.0)
        probs = dist.probs
        assert isinstance(probs, torch.Tensor)
        return float(probs[MODE_EXPRESS].item())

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
        dt_elapsed_sec: float | None = None,
        base_rate_hz: float | None = None,
        deterministic: bool = False,
        force_mode: int | None = None,
        record_step: bool = True,
    ) -> MindAction:
        """Evaluate cached h_ctx + live scalars and choose between hold_silence and express_outward."""
        hc = self._fit_ctx(h_ctx)
        sc = torch.as_tensor(scalars, dtype=torch.float32).reshape(self.SCALAR_DIM)
        eff_base = float(base_rate_hz) if base_rate_hz is not None else float(self.physics.world_cadence_rate)
        dt_window = max(0.05, float(dt_beat))
        mode_logits, value = self.forward_heads(hc, sc, is_silence_beat=is_silence_beat)
        mode_dist, _ = self.mode_distribution(
            mode_logits, is_silence_beat=is_silence_beat, dt_beat=dt_window, base_rate_hz=eff_base
        )
        # Always report the true silence initiation hazard from init_head
        if is_silence_beat:
            r_exp = float(self._hazard_from_logits(mode_logits, base_rate_hz=eff_base).item())
        else:
            init_logits, _ = self.forward_heads(hc, sc, is_silence_beat=True)
            r_exp = float(self._hazard_from_logits(init_logits, base_rate_hz=eff_base).item())

        probs = mode_dist.probs
        assert isinstance(probs, torch.Tensor)
        if force_mode is not None:
            mode_t = torch.tensor(int(np.clip(force_mode, 0, NUM_MODES - 1)), dtype=torch.long)
        elif deterministic:
            mode_t = torch.argmax(probs)
        else:
            mode_t = mode_dist.sample()
        logp = float(mode_dist.log_prob(mode_t).item())

        # Reverse responsiveness diagnostic D_KL(pi(. | h_ctx) || pi(. | 0))
        sc_null = sc.clone()
        sc_null[7] = 0.0
        sc_null[8] = 0.0
        logits_null, _ = self.forward_heads(torch.zeros_like(hc), sc_null, is_silence_beat=is_silence_beat)
        p_act = F.softmax(mode_logits, dim=-1).clamp(min=1e-7)
        p_null = F.softmax(logits_null, dim=-1).clamp(min=1e-7)
        ci_rev = float(np.clip((p_act * (torch.log(p_act) - torch.log(p_null))).sum().item(), 0.0, 4.0))

        mode_int = int(mode_t.item())
        oh = self.encode_mode_onehot(mode_int)
        self.last_mode_onehot = oh
        self.last_mode_probs = [round(float(x), 4) for x in probs.tolist()]
        if not is_silence_beat:
            self.last_incoming_speak_prob = float(probs[MODE_EXPRESS].item())
        else:
            self.last_incoming_speak_prob = self.incoming_speak_prob(hc, sc)
        self.last_express_rate_hz = r_exp
        self.last_ci_peer_to_omi = ci_rev

        dt_step = float(dt_elapsed_sec) if dt_elapsed_sec is not None else dt_window
        if record_step:
            self.buffer.append(
                _RolloutStep(
                    h_ctx=hc.detach().clone(),
                    scalars=sc.detach().clone(),
                    mode=mode_int,
                    is_silence_beat=bool(is_silence_beat),
                    dt_beat=dt_window,
                    dt_sec=max(0.05, dt_step),
                    base_rate_hz=eff_base,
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
            logp=logp,
            value=float(value.item()),
            ci_peer_to_omi=ci_rev,
            mode_onehot=oh,
        )

    def assign_last_reward(self, reward: float, *, done: bool = False, dt_sec: float | None = None) -> None:
        if self.buffer:
            self.buffer[-1].reward = float(reward)
            self.buffer[-1].done = bool(done)
            if dt_sec is not None:
                self.buffer[-1].dt_sec = max(0.05, float(dt_sec))

    def credit_last_step(
        self,
        delta_reward: float,
        *,
        done: bool = False,
        dt_sec: float | None = None,
        add_dt_sec: float | None = None,
    ) -> None:
        """Strictly causal credit: attribute newly realized arrival MI or accumulated silence cost back to a_{k-1}."""
        if self.buffer:
            self.buffer[-1].reward += float(delta_reward)
            if done:
                self.buffer[-1].done = True
            if dt_sec is not None:
                self.buffer[-1].dt_sec = max(0.05, float(dt_sec))
            elif add_dt_sec is not None and float(add_dt_sec) > 0.0:
                self.buffer[-1].dt_sec = max(0.05, float(self.buffer[-1].dt_sec) + float(add_dt_sec))

    def _eval_buffer(self, steps: list[_RolloutStep]) -> tuple[torch.Tensor, torch.Tensor]:
        logps: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        for st in steps:
            logits, val = self.forward_heads(st.h_ctx, st.scalars, is_silence_beat=st.is_silence_beat)
            m_dist, _ = self.mode_distribution(
                logits, is_silence_beat=st.is_silence_beat, dt_beat=st.dt_beat, base_rate_hz=st.base_rate_hz
            )
            lp = m_dist.log_prob(torch.tensor(st.mode, dtype=torch.long))
            logps.append(lp)
            vals.append(val)
        return torch.stack(logps), torch.stack(vals)

    def compute_differential_returns(
        self,
        rewards: list[float],
        dts: list[float],
        values: list[float],
        dones: list[bool],
        next_val: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact tick-rate-invariant Semi-Markov continuous-time differential advantages & returns.

        delta_k = r_k - J_bar * dt_k + exp(-rho * dt_k) * V(s_{k+1}) * mask_k - V(s_k)
        A_k     = delta_k + exp(-rho * dt_k) * mask_k * A_{k+1}
        """
        n = len(rewards)
        rho = max(0.0, float(self.rl.td_rho_per_sec))
        j_bar = float(self.avg_j_rate)
        adv = torch.zeros(n, dtype=torch.float32)
        acc = 0.0
        for t in reversed(range(n)):
            dt_t = max(0.05, float(dts[t]))
            gamma_t = math.exp(-rho * dt_t)
            nv = next_val if t == n - 1 else float(values[t + 1])
            mask = 0.0 if dones[t] else 1.0
            delta = float(rewards[t]) - j_bar * dt_t + gamma_t * nv * mask - float(values[t])
            acc = delta + gamma_t * mask * acc
            adv[t] = acc
        vals_t = torch.tensor(values, dtype=torch.float32)
        return adv, adv + vals_t

    def update_ppo(
        self,
        *,
        last_h_ctx: np.ndarray | torch.Tensor | None = None,
        last_scalars: np.ndarray | torch.Tensor | None = None,
        epochs: int = 3,
        clear_buffer: bool = True,
        flush_pending: bool = True,
    ) -> dict[str, float]:
        """Continuous-time Semi-Markov differential PPO over completed credited transitions (exact 0-KL at epoch 0)."""
        if flush_pending:
            if len(self.buffer) < 2:
                return dict(self.last_ppo_stats)
            steps = list(self.buffer)
            pending_tail: list[_RolloutStep] = []
        else:
            if len(self.buffer) < 3:
                return dict(self.last_ppo_stats)
            steps = list(self.buffer[:-1])
            pending_tail = [self.buffer[-1]]

        rewards = [float(s.reward) for s in steps]
        dts = [max(0.05, float(s.dt_sec)) for s in steps]
        old_vals = [float(s.value) for s in steps]
        old_logps = torch.tensor([s.logp for s in steps], dtype=torch.float32)
        dones = [bool(s.done) for s in steps]

        with torch.no_grad():
            if dones[-1]:
                next_val = 0.0
            elif pending_tail:
                next_val = float(pending_tail[0].value)
            else:
                hc_n = self._fit_ctx(last_h_ctx if last_h_ctx is not None else steps[-1].h_ctx)
                sc_n = (
                    torch.as_tensor(last_scalars, dtype=torch.float32).reshape(self.SCALAR_DIM)
                    if last_scalars is not None
                    else steps[-1].scalars
                )
                _, nv = self.forward_heads(hc_n, sc_n)
                next_val = float(nv.item())

        # Unbiased continuous-time exponentially-decayed running net-rate J_bar (nats/sec)
        total_dt = float(sum(dts))
        total_r = float(sum(rewards))
        tau_j = max(10.0, float(self.rl.avg_j_tau_sec))
        decay_j = math.exp(-total_dt / tau_j)
        self.avg_j_num = float(decay_j * self.avg_j_num + total_r)
        self.avg_j_den = float(decay_j * self.avg_j_den + total_dt)
        self.avg_j_rate = float(np.clip(self.avg_j_num / max(1e-3, self.avg_j_den), -0.25, 0.25))

        adv, returns = self.compute_differential_returns(rewards, dts, old_vals, dones, next_val)
        # Preserve physical nat scale (no batch-RMS distortion); only cap extreme outlier gradients
        adv = adv.clamp(min=-4.0, max=4.0)

        p_loss_val, v_loss_val, kl_epoch0, kl_last = 0.0, 0.0, 0.0, 0.0
        zero_ctx = torch.zeros(self.ctx_dim, dtype=torch.float32)
        zero_sc = torch.zeros(self.SCALAR_DIM, dtype=torch.float32)
        for ep in range(max(1, int(epochs))):
            new_logps, new_vals = self._eval_buffer(steps)
            log_ratio = new_logps - old_logps
            ratio = torch.exp(log_ratio.clamp(min=-10.0, max=10.0))
            approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
            if ep == 0:
                kl_epoch0 = approx_kl
            kl_last = approx_kl

            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1.0 - self.rl.clip_eps, 1.0 + self.rl.clip_eps) * adv
            p_loss = -torch.min(s1, s2).mean()
            # Soft RVI reference anchor V(0) ~= 0 eliminates shift gauge drift in average-reward SMDPs
            _, v_ref = self.forward_heads(zero_ctx, zero_sc, is_silence_beat=False)
            v_loss = F.mse_loss(new_vals, returns) + 0.02 * v_ref.pow(2)

            loss = p_loss + self.rl.value_coef * v_loss
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), self.rl.max_grad_norm)
            self.optimizer.step()

            p_loss_val = float(p_loss.item())
            v_loss_val = float(v_loss.item())

        self.update_count += 1
        if clear_buffer:
            self.buffer = pending_tail

        self.last_ppo_stats = {
            "policy_loss": round(p_loss_val, 5),
            "value_loss": round(v_loss_val, 5),
            "avg_j_rate": round(self.avg_j_rate, 6),
            "approx_kl_epoch0": round(kl_epoch0, 7),
            "approx_kl": round(kl_last, 6),
            "updates": self.update_count,
        }
        return dict(self.last_ppo_stats)

    def export_state(self) -> dict[str, Any]:
        return {
            "ctx_dim": self.ctx_dim,
            "num_modes": NUM_MODES,
            "scalar_dim": self.SCALAR_DIM,
            "model_state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "update_count": int(self.update_count),
            "avg_j_rate": float(self.avg_j_rate),
            "avg_j_num": float(self.avg_j_num),
            "avg_j_den": float(self.avg_j_den),
            "last_mode_onehot": self.last_mode_onehot.detach().cpu(),
            "last_mode_probs": list(self.last_mode_probs),
            "last_incoming_speak_prob": float(self.last_incoming_speak_prob),
            "last_express_rate_hz": float(self.last_express_rate_hz),
            "last_ci_peer_to_omi": float(self.last_ci_peer_to_omi),
            "last_ppo_stats": dict(self.last_ppo_stats),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Shape- and version-safe restore (backward-compatible with legacy single/4-mode checkpoints)."""
        if not state:
            return
        saved_dim = int(state.get("ctx_dim", self.ctx_dim))
        if saved_dim != self.ctx_dim:
            self.resize_ctx_dim(saved_dim)
        ms = state.get("model_state") or {}
        if ms:
            cur = self.state_dict()
            compatible = {}
            for k, v in ms.items():
                if k in cur and tuple(v.shape) == tuple(cur[k].shape):
                    compatible[k] = v
                elif k == "mode_head.weight" and v.ndim == 2 and v.shape[0] >= NUM_MODES:
                    for dst in ("reply_head.weight", "init_head.weight"):
                        if dst in cur and dst not in ms and v.shape[1] == cur[dst].shape[1]:
                            compatible[dst] = v[:NUM_MODES].clone()
                elif k == "mode_head.bias" and v.ndim == 1 and v.shape[0] >= NUM_MODES:
                    for dst in ("reply_head.bias", "init_head.bias"):
                        if dst in cur and dst not in ms:
                            compatible[dst] = v[:NUM_MODES].clone()
            if compatible:
                self.load_state_dict(compatible, strict=False)
        self.update_count = int(state.get("update_count", 0))
        self.avg_j_rate = float(state.get("avg_j_rate", 0.0))
        default_den = 0.0 if abs(self.avg_j_rate) < 1e-9 else 5.0
        self.avg_j_den = float(state.get("avg_j_den", default_den))
        self.avg_j_num = float(state.get("avg_j_num", self.avg_j_rate * self.avg_j_den))
        if state.get("last_mode_onehot") is not None:
            oh = torch.as_tensor(state["last_mode_onehot"], dtype=torch.float32)
            if oh.numel() >= NUM_MODES:
                self.last_mode_onehot = oh[:NUM_MODES].clone()
        probs = list(state.get("last_mode_probs") or [0.5, 0.5])
        if len(probs) >= NUM_MODES:
            p2 = probs[:NUM_MODES]
            s = sum(p2)
            self.last_mode_probs = [round(x / s, 4) for x in p2] if s > 1e-6 else [0.5, 0.5]
        self.last_incoming_speak_prob = float(state.get("last_incoming_speak_prob", self.last_mode_probs[MODE_EXPRESS]))
        self.last_express_rate_hz = float(state.get("last_express_rate_hz", self.physics.world_cadence_rate))
        self.last_ci_peer_to_omi = float(state.get("last_ci_peer_to_omi", 0.0))
        self.last_ppo_stats = dict(state.get("last_ppo_stats", self.last_ppo_stats))
