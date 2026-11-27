"""Omi 10.0 AgenticOmi: Agent-internal Homeostatic RL, stone shaping, latent JEPA surprise, counterfactual Causal Influence D_KL & 0-KL BPTT PPO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn

from agents.core import EnsembleWorldPredictor, RecurrentOmiCore
from config import AgentConfig, KernelConfig
from kernel.budget import EnergyBudget
from kernel.trace import get_logger

logger = get_logger("agents.policy")


def homeostatic_drive(energy_norm: float, setpoint: float = 0.85) -> float:
    """Convex physiological drive potential D(E) minimized at healthy set-point E* (Keramati & Gutkin 2014 / HRRL 2025)."""
    e = float(np.clip(energy_norm, 0.0, 1.0))
    diff = float(setpoint) - e
    return float(diff * diff) if diff >= 0.0 else float(0.15 * diff * diff)


def homeostatic_reward(
    prev_energy: float,
    new_energy: float,
    *,
    alive_after: bool = True,
    setpoint: float = 0.85,
    scale: float = 4.0,
) -> float:
    """Pure agent-internal drive reduction r_t = scale * (D(E_t) - D(E_{t+1})) - I[dissolved]. Zero predefined event weights."""
    d_prev = homeostatic_drive(prev_energy, setpoint=setpoint)
    d_new = homeostatic_drive(new_energy, setpoint=setpoint)
    r = float(scale) * (d_prev - d_new)
    if (not alive_after) or float(new_energy) <= 1e-6:
        r -= 1.0
    return float(r)


class RunningNormalizer:
    def __init__(self, eps: float = 1e-4) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x: float) -> float:
        delta = x - self.mean
        self.count += 1.0
        self.mean += delta / self.count
        self.var += delta * (x - self.mean)
        std = float(np.sqrt(max(self.var / max(self.count, 1.0), 1e-5)))
        return float(np.clip((x - self.mean) / max(std, 0.05), -3.0, 3.0))


class AgenticOmi:
    """Minimally general recurrent mind: internal Homeostatic RL + stone shaping + latent JEPA + Causal Influence D_KL + 0-KL BPTT PPO."""

    def __init__(
        self,
        obs_space: spaces.Box,
        action_space: spaces.Box,
        agent_cfg: AgentConfig | None = None,
        kernel_cfg: KernelConfig | None = None,
        device: str = "cpu",
        label: str = "from-0",
    ) -> None:
        self.config = agent_cfg or AgentConfig()
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.device = torch.device(device)

        self.obs_dim = int(obs_space.shape[0])
        self.tone_dim = int(self.config.tone_dim)
        self.msg_dim = int(self.config.msg_dim)
        self.is_continuous = True

        self.core = RecurrentOmiCore(
            obs_dim=self.obs_dim,
            msg_dim=self.msg_dim,
            tone_dim=self.tone_dim,
            hidden_dim=self.config.hidden_dim,
            silence_init_bias=self.config.silence_init_bias,
        ).to(self.device)

        self.predictor = EnsembleWorldPredictor(
            hidden_dim=self.config.hidden_dim,
            tone_dim=self.tone_dim,
            target_dim=self.config.hidden_dim,
            ensemble_size=self.config.ensemble_size,
        ).to(self.device)

        self.policy_opt = torch.optim.Adam(self.core.parameters(), lr=self.config.lr, eps=1e-5)
        self.pred_opt = torch.optim.Adam(self.predictor.parameters(), lr=self.config.predictor_lr)

        self.budget = EnergyBudget.from_config(self.kernel_cfg)
        self.h = self.core.init_hidden(1, self.device)
        self.epistemic_norm = RunningNormalizer()
        self.lp_norm = RunningNormalizer()

        self.err_fast_ema: float = 0.4
        self.err_slow_ema: float = 0.4
        self.last_epistemic: float = 0.0
        self.last_pred_error: float = 0.0
        self.last_learning_progress: float = 0.0
        self.last_causal_kl: float = 0.0
        self.last_jepa_drop: float = 0.0
        self.last_decision: dict[str, Any] = {}
        self.last_ppo_stats: dict[str, float] = {}
        self.total_ticks: int = 0
        self.generation: int = 0
        self.checkpoint_label: str = label
        self._online_buf: list[dict[str, Any]] = []

    def reset_episode(
        self,
        *,
        carry_memory: bool = False,
        decay: float = 0.85,
        energy: float | None = None,
        alive: bool = True,
    ) -> None:
        if carry_memory and alive:
            self.h = (self.h.detach() * float(decay)).clone()
        else:
            self.h = self.core.init_hidden(1, self.device)
        self.budget.reset(initial=energy, alive=alive)

    def sync_vitality(self, energy: float, alive: bool, generation: int | None = None) -> None:
        self.budget.sync_from(energy=energy, alive=alive)
        if not alive:
            self.h = self.core.init_hidden(1, self.device)
        if generation is not None:
            self.generation = int(generation)

    def clone_weights_from(self, other: AgenticOmi, label: str | None = None) -> None:
        self.core.load_state_dict({k: v.detach().clone() for k, v in other.core.state_dict().items()})
        self.predictor.load_state_dict({k: v.detach().clone() for k, v in other.predictor.state_dict().items()})
        if label is not None:
            self.checkpoint_label = label

    def export_state_dict(self) -> dict[str, Any]:
        return {
            "core": {k: v.detach().cpu().clone() for k, v in self.core.state_dict().items()},
            "pred": {k: v.detach().cpu().clone() for k, v in self.predictor.state_dict().items()},
        }

    def load_state_bundle(self, bundle: dict[str, Any], label: str | None = None) -> None:
        self.core.load_state_dict(bundle["core"])
        if "pred" in bundle:
            self.predictor.load_state_dict(bundle["pred"])
        if label is not None:
            self.checkpoint_label = label

    def inherit_weights_from(
        self,
        parents: list[AgenticOmi],
        *,
        mutation_std: float = 0.015,
        generation: int = 1,
        label: str | None = None,
    ) -> None:
        if not parents:
            return
        with torch.no_grad():
            for name, param in self.core.named_parameters():
                avg = sum(p.core.state_dict()[name].detach().float() for p in parents) / float(len(parents))
                noise = torch.randn_like(avg) * float(mutation_std) if mutation_std > 0 else 0.0
                param.copy_((avg + noise).to(param.device, dtype=param.dtype))
            for name, param in self.predictor.named_parameters():
                avg = sum(p.predictor.state_dict()[name].detach().float() for p in parents) / float(len(parents))
                param.copy_(avg.to(param.device, dtype=param.dtype))
        self.generation = int(generation)
        if label is not None:
            self.checkpoint_label = label

    @torch.no_grad()
    def act_and_inspect(
        self,
        obs: np.ndarray,
        msg_vec: np.ndarray | None = None,
        *,
        silent_ticks: int = 0,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        h_in = self.h.detach().clone()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        msg_arr = np.zeros(self.msg_dim, dtype=np.float32) if msg_vec is None else np.asarray(msg_vec, dtype=np.float32)
        msg_t = torch.as_tensor(msg_arr, dtype=torch.float32, device=self.device).unsqueeze(0)

        e_norm = float(np.clip(self.budget.energy / max(1e-6, self.budget.max_energy), 0.0, 1.0))
        still_norm = float(min(1.0, silent_ticks / 10.0))
        can_emit_flag = bool(self.budget.can_emit())
        can_shape_flag = bool(e_norm > 0.07)

        e_t = torch.tensor([[e_norm]], dtype=torch.float32, device=self.device)
        st_t = torch.tensor([[still_norm]], dtype=torch.float32, device=self.device)

        out = self.core.forward_tick(
            obs_t,
            msg_t,
            h_in,
            energy=e_t,
            still_norm=st_t,
            can_emit=torch.tensor([1.0 if can_emit_flag else 0.0], dtype=torch.float32, device=self.device),
            can_shape=torch.tensor([1.0 if can_shape_flag else 0.0], dtype=torch.float32, device=self.device),
            deterministic=deterministic,
        )
        self.h = out["h_next"].detach()

        force_np = out["force_action"].squeeze(0).cpu().numpy().astype(np.float32)
        shape_idx = int(out["shape_action"].item())
        shaped = bool(shape_idx == 1 and can_shape_flag)
        emit_idx = int(out["emit_action"].item())
        emitted = bool(emit_idx == 1 and can_emit_flag)
        tone_np = out["tone_action"].squeeze(0).cpu().numpy().astype(np.float32)
        gate_val = float(out["gate_action"].item())
        gate_mean = float(out["gate_mean"].item())
        shape_probs = torch.softmax(out["shape_dist"].logits, dim=-1).squeeze(0).cpu().numpy()
        emit_probs = torch.softmax(out["emit_dist"].logits, dim=-1).squeeze(0).cpu().numpy()

        # Exact Counterfactual Causal Influence D_KL(P(a|h,m) || P(a|h,0)) + JEPA uncertainty shift
        ci = self.core.compute_causal_influence(obs_t, msg_t, h_in, energy=e_t, still_norm=st_t)
        causal_kl = float(ci["total_kl"])
        jepa_drop = 0.0
        if causal_kl > 0.0 or float(np.linalg.norm(msg_arr)) > 1e-4:
            f_t = out["force_action"].detach()
            sh_t = torch.tensor([[1.0 if shaped else 0.0]], dtype=torch.float32, device=self.device)
            em_t = torch.tensor([[1.0 if emitted else 0.0]], dtype=torch.float32, device=self.device)
            tn_t = out["tone_action"].detach()
            ep_h = self.predictor.epistemic_uncertainty(ci["h_heard"], f_t, em_t, tn_t, shaped=sh_t)
            ep_s = self.predictor.epistemic_uncertainty(ci["h_silent"], f_t, em_t, tn_t, shaped=sh_t)
            jepa_drop = float(ep_s - ep_h)
        self.last_causal_kl = causal_kl
        self.last_jepa_drop = jepa_drop

        total_lp = float(
            (
                out["force_log_prob"]
                + out["shape_log_prob"]
                + out["emit_log_prob"]
                + out["tone_log_prob"]
                + out["gate_log_prob"]
            ).item()
        )
        value = float(out["value"].item())

        decision: dict[str, Any] = {
            "force_action": force_np,
            "shape_idx": shape_idx,
            "shaped": shaped,
            "emit_idx": emit_idx,
            "emitted": emitted,
            "tone": tone_np.tolist(),
            "gate_val": gate_val,
            "causal_kl": causal_kl,
            "jepa_drop": jepa_drop,
            "log_prob": total_lp,
            "value": value,
            "energy_norm": e_norm,
            "still_norm": still_norm,
            "can_emit": 1.0 if can_emit_flag else 0.0,
            "can_shape": 1.0 if can_shape_flag else 0.0,
            "h_in": h_in.squeeze(0).cpu().numpy().astype(np.float32),
            "h_out": self.h.squeeze(0).cpu().numpy().astype(np.float32),
            "probabilities": {
                "move": {"mean": [round(float(x), 3) for x in out["force_dist"].mean.squeeze(0).tolist()]},
                "shape": {
                    "idle_prob": round(float(shape_probs[0]), 4),
                    "shape_prob": round(float(shape_probs[1]), 4),
                    "shaped": shaped,
                    "energy_masked": not can_shape_flag,
                },
                "ping": {
                    "still_prob": round(float(emit_probs[0]), 4),
                    "emit_prob": round(float(emit_probs[1]), 4),
                    "emitted": emitted,
                    "tone": [round(float(x), 3) for x in tone_np.tolist()],
                    "energy_masked": not can_emit_flag,
                },
                "gate_peer": round(gate_mean, 4),
                "causal_kl": round(causal_kl, 4),
                "jepa_drop": round(jepa_drop, 4),
                "value": round(value, 4),
            },
        }
        self.last_decision = decision
        return decision

    def make_transition(
        self,
        *,
        obs: np.ndarray,
        msg_vec: np.ndarray,
        decision: dict[str, Any],
        reward: float,
        done: bool,
        room_done: bool = False,
    ) -> dict[str, Any]:
        return {
            "obs": np.asarray(obs, dtype=np.float32).copy(),
            "msg": np.asarray(msg_vec, dtype=np.float32).copy(),
            "h_in": np.asarray(decision["h_in"], dtype=np.float32).copy(),
            "energy_norm": float(decision["energy_norm"]),
            "still_norm": float(decision["still_norm"]),
            "can_emit": float(decision["can_emit"]),
            "can_shape": float(decision.get("can_shape", 1.0)),
            "force_action": np.asarray(decision["force_action"], dtype=np.float32).copy(),
            "shape_idx": int(decision.get("shape_idx", 0)),
            "emit_idx": int(decision["emit_idx"]),
            "tone_action": np.asarray(decision["tone"], dtype=np.float32).copy(),
            "gate_action": float(decision["gate_val"]),
            "old_log_prob": float(decision["log_prob"]),
            "value": float(decision["value"]),
            "reward": float(reward),
            "done": bool(done),
            "room_done": bool(room_done or done),
        }

    def compute_homeostatic_reward(self, prev_energy: float, new_energy: float, *, alive_after: bool = True) -> float:
        return homeostatic_reward(
            prev_energy,
            new_energy,
            alive_after=alive_after,
            setpoint=self.config.homeo_setpoint,
            scale=self.config.homeo_scale,
        )

    def learn_from_transition(
        self,
        *,
        obs: np.ndarray,
        msg_vec: np.ndarray,
        decision: dict[str, Any],
        next_obs: np.ndarray,
        next_msg_vec: np.ndarray,
        new_energy: float,
        alive_after: bool,
        done: bool,
        room_done: bool = False,
        ext_reward: float | None = None,
        online_learn: bool = True,
    ) -> dict[str, float]:
        prev_energy = float(decision["energy_norm"])
        self.budget.sync_from(energy=new_energy, alive=alive_after)
        self.total_ticks += 1

        # 1. Agent-internal Homeostatic Drive Reduction (purely interoceptive; ext_reward defaults to None/0!)
        r_homeo = self.compute_homeostatic_reward(prev_energy, new_energy, alive_after=alive_after)
        base_r = r_homeo if ext_reward is None else (r_homeo + float(ext_reward))

        # 2. Latent JEPA-style Forward Dynamics Predictor: predict stop-gradient sg(h_{t+1})!
        h_t = torch.as_tensor(decision["h_out"], dtype=torch.float32, device=self.device).unsqueeze(0)
        f_t = torch.as_tensor(decision["force_action"], dtype=torch.float32, device=self.device).unsqueeze(0)
        sh_t = torch.tensor([[1.0 if decision.get("shaped", False) else 0.0]], dtype=torch.float32, device=self.device)
        em_t = torch.tensor([[1.0 if decision["emitted"] else 0.0]], dtype=torch.float32, device=self.device)
        tn_t = torch.as_tensor(decision["tone"], dtype=torch.float32, device=self.device).unsqueeze(0)

        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_msg_t = torch.as_tensor(next_msg_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_e_t = torch.tensor([[float(np.clip(new_energy, 0.0, 1.0))]], dtype=torch.float32, device=self.device)
        next_still_t = torch.tensor([[float(decision["still_norm"])]], dtype=torch.float32, device=self.device)
        target_h_next = self.core.encode_latent(next_obs_t, next_msg_t, h_t, energy=next_e_t, still_norm=next_still_t)

        pred_loss, pred_error, epistemic = self.predictor.predict_stats(h_t, f_t, em_t, tn_t, target_h_next, shaped=sh_t)
        self.pred_opt.zero_grad()
        pred_loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), self.config.max_grad_norm)
        self.pred_opt.step()

        self.err_fast_ema = 0.80 * self.err_fast_ema + 0.20 * pred_error
        self.err_slow_ema = 0.95 * self.err_slow_ema + 0.05 * pred_error
        lp = max(0.0, self.err_slow_ema - self.err_fast_ema)

        ep_z = max(0.0, self.epistemic_norm.update(epistemic))
        lp_z = max(0.0, self.lp_norm.update(lp))
        raw_int = self.config.curiosity_coef * ep_z + self.config.learning_progress_coef * lp_z
        intrinsic = float(np.clip(raw_int, 0.0, self.config.max_intrinsic_per_tick))

        self.last_pred_error = pred_error
        self.last_epistemic = epistemic
        self.last_learning_progress = lp
        total_r = base_r + intrinsic

        if online_learn:
            self._online_buf.append(
                self.make_transition(obs=obs, msg_vec=msg_vec, decision=decision, reward=total_r, done=done, room_done=room_done)
            )
            if len(self._online_buf) >= self.config.online_update_every or (done and len(self._online_buf) >= 4):
                self.ppo_update(self._online_buf, next_value=0.0, epochs=2, seq_len=min(8, len(self._online_buf)))
                self._online_buf.clear()

        return {
            "pred_error": pred_error,
            "epistemic": epistemic,
            "learning_progress": lp,
            "homeostatic_reward": r_homeo,
            "intrinsic_reward": intrinsic,
            "total_reward": total_r,
            "causal_kl": float(decision.get("causal_kl", 0.0)),
        }

    def _compute_gae(self, rollout: list[dict[str, Any]], next_value: float) -> tuple[np.ndarray, np.ndarray]:
        n = len(rollout)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            done_mask = 0.0 if rollout[t]["done"] else 1.0
            nv = next_value if t == n - 1 else rollout[t + 1]["value"]
            delta = rollout[t]["reward"] + self.config.gamma * nv * done_mask - rollout[t]["value"]
            gae = delta + self.config.gamma * self.config.gae_lambda * done_mask * gae
            adv[t] = gae
        returns = adv + np.array([r["value"] for r in rollout], dtype=np.float32)
        return adv, returns

    def _eval_chunks_bptt(self, chunks: list[list[dict[str, Any]]]) -> dict[str, torch.Tensor]:
        lps: list[torch.Tensor] = []
        ents: list[torch.Tensor] = []
        g_ents: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []

        for chunk in chunks:
            h = torch.as_tensor(chunk[0]["h_in"], dtype=torch.float32, device=self.device).unsqueeze(0)
            for tr in chunk:
                obs_t = torch.as_tensor(tr["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
                msg_t = torch.as_tensor(tr["msg"], dtype=torch.float32, device=self.device).unsqueeze(0)
                out = self.core.forward_tick(
                    obs_t,
                    msg_t,
                    h,
                    energy=torch.tensor([[tr["energy_norm"]]], dtype=torch.float32, device=self.device),
                    still_norm=torch.tensor([[tr["still_norm"]]], dtype=torch.float32, device=self.device),
                    can_emit=torch.tensor([tr["can_emit"]], dtype=torch.float32, device=self.device),
                    can_shape=torch.tensor([tr.get("can_shape", 1.0)], dtype=torch.float32, device=self.device),
                    force_action=torch.as_tensor(tr["force_action"], dtype=torch.float32, device=self.device).unsqueeze(0),
                    shape_action=torch.tensor([tr.get("shape_idx", 0)], dtype=torch.long, device=self.device),
                    emit_action=torch.tensor([tr["emit_idx"]], dtype=torch.long, device=self.device),
                    tone_action=torch.as_tensor(tr["tone_action"], dtype=torch.float32, device=self.device).unsqueeze(0),
                    gate_action=torch.tensor([[tr["gate_action"]]], dtype=torch.float32, device=self.device),
                    deterministic=False,
                )
                lp = (
                    out["force_log_prob"]
                    + out["shape_log_prob"]
                    + out["emit_log_prob"]
                    + out["tone_log_prob"]
                    + out["gate_log_prob"]
                )
                ent = out["force_entropy"] + out["shape_entropy"] + out["emit_entropy"] + out["tone_entropy"]
                lps.append(lp.squeeze(0))
                ents.append(ent.squeeze(0))
                g_ents.append(out["gate_entropy"].squeeze(0))
                vals.append(out["value"].squeeze(0))
                h = self.core.init_hidden(1, self.device) if tr["done"] else out["h_next"]

        return {
            "log_prob": torch.stack(lps),
            "entropy": torch.stack(ents),
            "gate_entropy": torch.stack(g_ents),
            "value": torch.stack(vals),
        }

    def ppo_update(
        self,
        rollout: list[dict[str, Any]],
        *,
        next_value: float = 0.0,
        epochs: int | None = None,
        seq_len: int | None = None,
    ) -> dict[str, float]:
        if not rollout:
            return {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "bptt_seq_len": 0.0}

        L = max(1, int(seq_len or self.config.seq_len))
        n_ep = int(epochs or self.config.update_epochs)
        adv_np, ret_np = self._compute_gae(rollout, next_value)
        if adv_np.size > 1:
            adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

        chunks: list[list[dict[str, Any]]] = []
        chunk_idx: list[list[int]] = []
        cur_c: list[dict[str, Any]] = []
        cur_i: list[int] = []
        for idx, tr in enumerate(rollout):
            cur_c.append(tr)
            cur_i.append(idx)
            if len(cur_c) >= L or tr["done"] or tr.get("room_done", False):
                chunks.append(cur_c)
                chunk_idx.append(cur_i)
                cur_c, cur_i = [], []
        if cur_c:
            chunks.append(cur_c)
            chunk_idx.append(cur_i)

        old_lp_all = torch.tensor([r["old_log_prob"] for r in rollout], dtype=torch.float32, device=self.device)
        adv_all = torch.tensor(adv_np, dtype=torch.float32, device=self.device)
        ret_all = torch.tensor(ret_np, dtype=torch.float32, device=self.device)

        p_losses, v_losses, kls = [], [], []
        mb_size = max(1, int(self.config.minibatch_chunks))

        for _ in range(n_ep):
            perm = np.random.permutation(len(chunks))
            for start in range(0, len(chunks), mb_size):
                sel = perm[start : start + mb_size]
                sub_chunks = [chunks[int(k)] for k in sel]
                flat_i = [idx for k in sel for idx in chunk_idx[int(k)]]
                idx_t = torch.tensor(flat_i, dtype=torch.long, device=self.device)

                ev = self._eval_chunks_bptt(sub_chunks)
                log_ratio = ev["log_prob"] - old_lp_all[idx_t]
                ratio = torch.exp(torch.clamp(log_ratio, -8.0, 8.0))
                adv_b = adv_all[idx_t]
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv_b

                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * ((ev["value"] - ret_all[idx_t]) ** 2).mean()
                ent_bonus = self.config.entropy_coef * ev["entropy"].mean() + self.config.gate_entropy_coef * ev["gate_entropy"].mean()
                loss = p_loss + self.config.value_coef * v_loss - ent_bonus

                self.policy_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.core.parameters(), self.config.max_grad_norm)
                self.policy_opt.step()

                p_losses.append(float(p_loss.item()))
                v_losses.append(float(v_loss.item()))
                kls.append(float(((ratio - 1.0) - log_ratio).mean().item()))

        stats = {
            "policy_loss": float(np.mean(p_losses)) if p_losses else 0.0,
            "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "bptt_seq_len": float(L),
        }
        self.last_ppo_stats = stats
        return stats

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_dim": self.obs_dim,
            "msg_dim": self.msg_dim,
            "tone_dim": self.tone_dim,
            "hidden_dim": self.config.hidden_dim,
            "core_state": self.core.state_dict(),
            "predictor_state": self.predictor.state_dict(),
            "label": self.checkpoint_label,
            "metadata": metadata or {},
        }
        torch.save(payload, p)
        return p

    def load(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.core.load_state_dict(payload["core_state"])
        if "predictor_state" in payload:
            self.predictor.load_state_dict(payload["predictor_state"])
        self.checkpoint_label = str(payload.get("label", Path(path).stem))
        return dict(payload.get("metadata") or {})
