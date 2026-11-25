"""Omi v5 Sequence-Chunk BPTT Recurrent PPO with 2-ch peer gate, symmetric vocal tract & capped curiosity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn

from agents.core import EnsembleWorldPredictor, RecurrentOmiCore
from agents.language import COMM_SIGNALS
from config import AgentConfig, KernelConfig
from kernel.budget import EnergyBudget
from kernel.trace import get_logger
from worlds.grid import ACTION_NAMES

logger = get_logger("agents.policy")


class RunningNormalizer:
    """Welford running mean/std normalizer for intrinsic curiosity & learning progress."""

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
    """Recurrent multi-action agent with 2-channel peer attention gate, vocal tract & exact 0-KL BPTT PPO."""

    def __init__(
        self,
        obs_space: spaces.Box,
        action_space: spaces.Space,
        agent_cfg: AgentConfig | None = None,
        kernel_cfg: KernelConfig | None = None,
        device: str = "cpu",
        label: str = "from-0",
    ) -> None:
        self.config = agent_cfg or AgentConfig()
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.device = torch.device(device)

        self.obs_dim = int(obs_space.shape[0])
        self.slot_dim = int(self.config.msg_slot_dim)
        self.peer_slots = int(self.config.peer_slots)
        self.msg_dim = int(self.config.msg_dim)
        self.comm_dim = len(COMM_SIGNALS)
        self.is_continuous = isinstance(action_space, spaces.Box)
        self.motor_dim = int(action_space.shape[0]) if self.is_continuous else int(action_space.n)

        self.core = RecurrentOmiCore(
            obs_dim=self.obs_dim,
            slot_dim=self.slot_dim,
            peer_slots=self.peer_slots,
            motor_dim=self.motor_dim,
            comm_dim=self.comm_dim,
            is_continuous_motor=self.is_continuous,
            hidden_dim=self.config.hidden_dim,
            silence_init_bias=self.config.silence_init_bias,
        ).to(self.device)

        self.predictor = EnsembleWorldPredictor(
            hidden_dim=self.config.hidden_dim,
            motor_dim=self.motor_dim,
            comm_dim=self.comm_dim,
            target_dim=self.obs_dim + self.msg_dim,
            is_continuous_motor=self.is_continuous,
            ensemble_size=self.config.ensemble_size,
        ).to(self.device)

        self.policy_opt = torch.optim.Adam(self.core.parameters(), lr=self.config.lr, eps=1e-5)
        self.pred_opt = torch.optim.Adam(self.predictor.parameters(), lr=self.config.predictor_lr)

        self.budget = EnergyBudget.from_config(self.kernel_cfg)
        self.h = self.core.init_hidden(1, self.device)
        self.epistemic_norm = RunningNormalizer()
        self.lp_norm = RunningNormalizer()

        self.err_fast_ema: float = 0.5
        self.err_slow_ema: float = 0.5
        self.last_epistemic: float = 0.0
        self.last_pred_error: float = 0.0
        self.last_learning_progress: float = 0.0
        self.last_listening_shift: float = 0.0
        self.last_decision: dict[str, Any] = {}
        self.last_ppo_stats: dict[str, float] = {}
        self.total_ticks: int = 0
        self.checkpoint_label: str = label
        self._online_buf: list[dict[str, Any]] = []

    def reset_episode(self, *, carry_memory: bool = False, decay: float = 0.55) -> None:
        if carry_memory:
            self.h = (self.h.detach() * float(decay)).clone()
        else:
            self.h = self.core.init_hidden(1, self.device)
        self.budget.reset()
        self.last_listening_shift = 0.0

    def clone_weights_from(self, other: AgenticOmi, label: str | None = None) -> None:
        self.core.load_state_dict({k: v.detach().clone() for k, v in other.core.state_dict().items()})
        self.predictor.load_state_dict({k: v.detach().clone() for k, v in other.predictor.state_dict().items()})
        if label is not None:
            self.checkpoint_label = label

    def act_and_inspect(
        self,
        obs: np.ndarray,
        msg_vec: np.ndarray,
        *,
        silent_ticks: int = 0,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        """Run one recurrent tick and return sampled actions + exact probability breakdown."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        msg_t = torch.as_tensor(msg_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        energy_ratio = self.budget.energy / max(self.budget.max_energy, 1e-6)
        energy_t = torch.tensor([[energy_ratio]], dtype=torch.float32, device=self.device)
        silent_t = torch.tensor([[min(1.0, silent_ticks / 10.0)]], dtype=torch.float32, device=self.device)
        can_speak_flag = self.budget.can_speak(0.0)
        can_speak_t = torch.tensor([1.0 if can_speak_flag else 0.0], dtype=torch.float32, device=self.device)

        h_prev = self.h.detach()
        with torch.no_grad():
            out = self.core.forward_tick(
                obs_t,
                msg_t,
                h_prev,
                energy=energy_t,
                silent_norm=silent_t,
                can_speak=can_speak_t,
                deterministic=deterministic,
            )

            msg_present = float(np.linalg.norm(msg_vec)) > 1e-4
            listening_shift = 0.0
            if msg_present:
                zero_msg = torch.zeros_like(msg_t)
                cf = self.core.forward_tick(
                    obs_t,
                    zero_msg,
                    h_prev,
                    energy=energy_t,
                    silent_norm=silent_t,
                    can_speak=can_speak_t,
                    gate_action=out["gate_action"],
                    deterministic=True,
                )
                if self.is_continuous:
                    listening_shift = float(torch.norm(out["motor_dist"].mean - cf["motor_dist"].mean, dim=-1).item())
                else:
                    p1 = out["motor_dist"].probs.squeeze(0)
                    p0 = cf["motor_dist"].probs.squeeze(0)
                    listening_shift = float(0.5 * torch.abs(p1 - p0).sum().item())

        self.h = out["h_next"].detach()
        self.last_listening_shift = listening_shift

        if self.is_continuous:
            motor_action: int | np.ndarray = out["motor_action"].squeeze(0).cpu().numpy().astype(np.float32)
            motor_info: dict[str, Any] = {
                "type": "continuous",
                "mean": [round(float(v), 4) for v in out["motor_dist"].mean.squeeze(0).tolist()],
                "std": [round(float(v), 4) for v in out["motor_dist"].stddev.squeeze(0).tolist()],
                "chosen": [round(float(v), 4) for v in motor_action.tolist()],
                "entropy": round(float(out["motor_entropy"].item()), 4),
                "log_prob": round(float(out["motor_log_prob"].item()), 4),
            }
        else:
            motor_idx = int(out["motor_action"].item())
            motor_action = motor_idx
            m_probs = out["motor_dist"].probs.squeeze(0).cpu().numpy()
            motor_info = {
                "type": "discrete",
                "probs": {ACTION_NAMES[i]: round(float(m_probs[i]), 4) for i in range(len(ACTION_NAMES))},
                "chosen_idx": motor_idx,
                "chosen_name": ACTION_NAMES[motor_idx],
                "entropy": round(float(out["motor_entropy"].item()), 4),
                "log_prob": round(float(out["motor_log_prob"].item()), 4),
            }

        comm_idx = int(out["comm_action"].item())
        c_probs = out["comm_dist"].probs.squeeze(0).cpu().numpy()
        point_raw = out["point_action"].squeeze(0).cpu().numpy().astype(np.float32)
        loud_raw = float(out["loudness_action"].item())
        loud_eff = min(loud_raw, self.budget.max_affordable_loudness()) if comm_idx != 0 else 0.0

        comm_info = {
            "probs": {COMM_SIGNALS[i]: round(float(c_probs[i]), 4) for i in range(len(COMM_SIGNALS))},
            "silence_prob": round(float(c_probs[0]), 4),
            "speak_prob": round(float(1.0 - c_probs[0]), 4),
            "chosen_idx": comm_idx,
            "chosen_signal": COMM_SIGNALS[comm_idx],
            "point_vec": [round(float(point_raw[0]), 3), round(float(point_raw[1]), 3)],
            "loudness": round(loud_eff, 3),
            "energy_masked": not can_speak_flag,
            "entropy": round(float(out["comm_entropy"].item()), 4),
            "log_prob": round(float(out["comm_log_prob"].item()), 4),
        }

        g_raw = out["gate_action"].squeeze(0).cpu().numpy().astype(np.float32)
        g_vec = [round(float(v), 4) for v in g_raw.tolist()]
        g_means = [round(float(v), 4) for v in out["gate_mean"].squeeze(0).tolist()]
        gate_val = float(np.mean(g_raw))
        gate_info = {
            "value": round(gate_val, 4),
            "channels": g_vec,
            "mean": round(float(np.mean(g_means)), 4),
            "channel_means": g_means,
            "alpha": [round(float(v), 3) for v in out["gate_alpha"].squeeze(0).tolist()],
            "beta": [round(float(v), 3) for v in out["gate_beta"].squeeze(0).tolist()],
            "entropy": round(float(out["gate_entropy"].item()), 4),
            "incoming_present": msg_present,
        }

        joint_lp = float(
            out["motor_log_prob"].item()
            + out["comm_log_prob"].item()
            + out["point_log_prob"].item()
            + out["loudness_log_prob"].item()
            + out["gate_log_prob"].item()
        )
        decision = {
            "motor_action": motor_action,
            "comm_idx": comm_idx,
            "comm_signal": COMM_SIGNALS[comm_idx],
            "point_vec": point_raw,
            "loudness": loud_eff,
            "loudness_raw": loud_raw,
            "gate_val": gate_val,
            "gate_vec": g_raw,
            "joint_log_prob": joint_lp,
            "value": float(out["value"].item()),
            "h_prev": h_prev.squeeze(0).cpu().numpy().astype(np.float32),
            "h_next": self.h.squeeze(0).cpu().numpy().astype(np.float32),
            "energy_ratio": energy_ratio,
            "silent_norm": float(min(1.0, silent_ticks / 10.0)),
            "can_speak": can_speak_flag,
            "probabilities": {
                "motor": motor_info,
                "comm": comm_info,
                "gate": gate_info,
                "value_estimate": round(float(out["value"].item()), 4),
                "counterfactual_listening_shift": round(listening_shift, 4),
            },
        }
        self.last_decision = decision["probabilities"]
        return decision

    def make_transition(
        self,
        *,
        obs: np.ndarray,
        msg_vec: np.ndarray,
        decision: dict[str, Any],
        reward: float,
        done: bool,
    ) -> dict[str, Any]:
        return {
            "obs": np.asarray(obs, dtype=np.float32),
            "msg": np.asarray(msg_vec, dtype=np.float32),
            "h_prev": decision["h_prev"],
            "energy_ratio": decision["energy_ratio"],
            "silent_norm": decision["silent_norm"],
            "can_speak": float(decision["can_speak"]),
            "motor_action": decision["motor_action"],
            "comm_action": decision["comm_idx"],
            "point_action": np.asarray(decision["point_vec"], dtype=np.float32),
            "loudness_action": float(decision["loudness_raw"]),
            "gate_action": np.asarray(decision["gate_vec"], dtype=np.float32),
            "old_log_prob": decision["joint_log_prob"],
            "value": decision["value"],
            "reward": float(reward),
            "done": float(done),
        }

    def learn_from_transition(
        self,
        *,
        obs: np.ndarray,
        msg_vec: np.ndarray,
        decision: dict[str, Any],
        next_obs: np.ndarray,
        next_msg_vec: np.ndarray,
        ext_reward: float,
        done: bool,
        online_learn: bool = True,
        update_predictor: bool | None = None,
    ) -> dict[str, Any]:
        """Update ensemble world predictor, deduct balanced energy, cap intrinsic strictly < |step_cost|."""
        do_pred = online_learn if update_predictor is None else update_predictor
        h_t = torch.as_tensor(decision["h_next"], dtype=torch.float32, device=self.device).unsqueeze(0)
        m_act_t = (
            torch.as_tensor(decision["motor_action"], dtype=torch.float32, device=self.device).reshape(1, -1)
            if self.is_continuous
            else torch.as_tensor([int(decision["motor_action"])], dtype=torch.long, device=self.device)
        )
        c_act_t = torch.as_tensor([int(decision["comm_idx"])], dtype=torch.long, device=self.device)
        p_act_t = torch.as_tensor(decision["point_vec"], dtype=torch.float32, device=self.device).reshape(1, 2)
        l_act_t = torch.tensor([float(decision["loudness"])], dtype=torch.float32, device=self.device)
        target_t = torch.as_tensor(
            np.concatenate([next_obs, next_msg_vec], axis=0), dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        if do_pred:
            pred_out = self.predictor.forward_metrics(h_t, m_act_t, c_act_t, p_act_t, l_act_t, target_t)
            self.pred_opt.zero_grad()
            pred_out["loss"].backward()
            nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0)
            self.pred_opt.step()
        else:
            with torch.no_grad():
                pred_out = self.predictor.forward_metrics(h_t, m_act_t, c_act_t, p_act_t, l_act_t, target_t)

        pred_err = float(pred_out["pred_error"].item())
        epistemic = float(pred_out["epistemic_disagreement"].item())

        self.err_fast_ema = 0.75 * self.err_fast_ema + 0.25 * pred_err
        self.err_slow_ema = 0.94 * self.err_slow_ema + 0.06 * pred_err
        learning_progress = float(self.err_slow_ema - self.err_fast_ema)

        epistemic_normed = max(0.0, self.epistemic_norm.update(epistemic))
        lp_normed = max(0.0, self.lp_norm.update(learning_progress))

        moved = (
            float(np.linalg.norm(decision["motor_action"])) > 0.08
            if self.is_continuous
            else int(decision["motor_action"]) != 0
        )
        spoke = decision["comm_signal"] != "<SILENCE>"
        energy_stats = self.budget.step(
            spoke=spoke,
            gate=decision["gate_val"],
            moved=moved,
            loudness=float(decision["loudness"]),
        )

        # Strictly capped below |step_cost| so stalling or bump-farming NEVER yields net positive reward!
        raw_intrinsic = self.config.curiosity_coef * epistemic_normed + self.config.learning_progress_coef * lp_normed
        intrinsic = float(min(self.config.max_intrinsic_per_tick, max(0.0, raw_intrinsic)))
        total_reward = float(ext_reward) + intrinsic

        self.last_pred_error = pred_err
        self.last_epistemic = epistemic
        self.last_learning_progress = learning_progress
        self.total_ticks += 1

        stats: dict[str, Any] = {
            "pred_error": round(pred_err, 4),
            "epistemic_disagreement": round(epistemic, 4),
            "learning_progress": round(learning_progress, 5),
            "intrinsic_reward": round(intrinsic, 4),
            "energy": energy_stats,
            "online_ppo_updated": False,
        }

        if online_learn:
            self._online_buf.append(
                self.make_transition(obs=obs, msg_vec=msg_vec, decision=decision, reward=total_reward, done=done)
            )
            if len(self._online_buf) >= self.config.online_update_every or (done and len(self._online_buf) >= 4):
                ppo_stats = self.ppo_update(
                    self._online_buf,
                    next_value=0.0 if done else decision["value"],
                    epochs=2,
                    seq_len=min(self.config.seq_len, len(self._online_buf)),
                )
                stats["online_ppo_updated"] = True
                stats["online_ppo_stats"] = ppo_stats
                self._online_buf.clear()

        return stats

    def _eval_chunks_bptt(self, chunks: list[list[dict[str, Any]]]) -> dict[str, torch.Tensor]:
        """Vectorized truncated-BPTT unroll across equal-length chunks ``[B, T, ...]``."""
        B, T = len(chunks), len(chunks[0])
        h = torch.as_tensor(np.stack([c[0]["h_prev"] for c in chunks]), dtype=torch.float32, device=self.device)

        obs_bt = torch.as_tensor(np.stack([[c[t]["obs"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        msg_bt = torch.as_tensor(np.stack([[c[t]["msg"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        en_bt = torch.as_tensor([[[c[t]["energy_ratio"]] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        sil_bt = torch.as_tensor([[[c[t]["silent_norm"]] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        spk_bt = torch.as_tensor([[c[t]["can_speak"] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        m_bt = (
            torch.as_tensor(np.stack([[c[t]["motor_action"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
            if self.is_continuous
            else torch.as_tensor([[int(c[t]["motor_action"]) for t in range(T)] for c in chunks], dtype=torch.long, device=self.device)
        )
        c_bt = torch.as_tensor([[int(c[t]["comm_action"]) for t in range(T)] for c in chunks], dtype=torch.long, device=self.device)
        p_bt = torch.as_tensor(np.stack([[c[t]["point_action"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        l_bt = torch.as_tensor([[float(c[t]["loudness_action"]) for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        g_bt = torch.as_tensor(np.stack([[c[t]["gate_action"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        done_bt = torch.as_tensor([[c[t]["done"] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)

        lps, vals, m_ents, c_ents, g_ents = [], [], [], [], []
        for t in range(T):
            if t > 0:
                keep = (1.0 - done_bt[:, t - 1]).unsqueeze(-1)
                h = h * keep
            out = self.core.forward_tick(
                obs_bt[:, t],
                msg_bt[:, t],
                h,
                energy=en_bt[:, t],
                silent_norm=sil_bt[:, t],
                can_speak=spk_bt[:, t],
                motor_action=m_bt[:, t],
                comm_action=c_bt[:, t],
                point_action=p_bt[:, t],
                loudness_action=l_bt[:, t],
                gate_action=g_bt[:, t],
                deterministic=False,
            )
            h = out["h_next"]
            lps.append(
                out["motor_log_prob"]
                + out["comm_log_prob"]
                + out["point_log_prob"]
                + out["loudness_log_prob"]
                + out["gate_log_prob"]
            )
            vals.append(out["value"])
            m_ents.append(out["motor_entropy"])
            c_ents.append(out["comm_entropy"] + 0.15 * out["point_entropy"] + 0.1 * out["loudness_entropy"])
            g_ents.append(out["gate_entropy"])

        return {
            "log_prob": torch.stack(lps, dim=1).reshape(B * T),
            "value": torch.stack(vals, dim=1).reshape(B * T),
            "motor_entropy": torch.stack(m_ents, dim=1).reshape(B * T),
            "comm_entropy": torch.stack(c_ents, dim=1).reshape(B * T),
            "gate_entropy": torch.stack(g_ents, dim=1).reshape(B * T),
        }

    def ppo_update(
        self,
        rollout: list[dict[str, Any]],
        *,
        next_value: float = 0.0,
        epochs: int | None = None,
        seq_len: int | None = None,
    ) -> dict[str, float]:
        """Truncated-BPTT PPO over contiguous sequence chunks."""
        n = len(rollout)
        if n < 2:
            return {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0}

        rewards = np.array([r["reward"] for r in rollout], dtype=np.float32)
        values = np.array([r["value"] for r in rollout], dtype=np.float32)
        dones = np.array([r["done"] for r in rollout], dtype=np.float32)

        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            nxt_v = next_value if t == n - 1 else values[t + 1]
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.config.gamma * nxt_v * mask - values[t]
            last_gae = delta + self.config.gamma * self.config.gae_lambda * mask * last_gae
            adv[t] = last_gae
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        chunk_len = max(2, min(int(seq_len or self.config.seq_len), n))
        chunks: list[list[dict[str, Any]]] = []
        chunk_meta: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for start in range(0, n, chunk_len):
            end = start + chunk_len
            if end > n:
                if start == 0:
                    end = n
                else:
                    break
            chunks.append(rollout[start:end])
            chunk_meta.append(
                (
                    np.array([r["old_log_prob"] for r in rollout[start:end]], dtype=np.float32),
                    adv[start:end],
                    returns[start:end],
                )
            )
        if not chunks:
            chunks = [rollout]
            chunk_meta = [(np.array([r["old_log_prob"] for r in rollout], dtype=np.float32), adv, returns)]

        n_epochs = epochs if epochs is not None else self.config.update_epochs
        mb_size = max(1, min(self.config.minibatch_chunks, len(chunks)))
        p_losses, v_losses, m_ents, c_ents, g_ents, kls, clips, gnorms = [], [], [], [], [], [], [], []
        all_v_pred: list[np.ndarray] = []
        all_ret: list[np.ndarray] = []

        for _ in range(n_epochs):
            order = np.random.permutation(len(chunks))
            for i in range(0, len(chunks), mb_size):
                idxs = order[i : i + mb_size]
                mb_chunks = [chunks[j] for j in idxs]
                old_lp_t = torch.as_tensor(np.concatenate([chunk_meta[j][0] for j in idxs]), dtype=torch.float32, device=self.device)
                adv_t = torch.as_tensor(np.concatenate([chunk_meta[j][1] for j in idxs]), dtype=torch.float32, device=self.device)
                ret_t = torch.as_tensor(np.concatenate([chunk_meta[j][2] for j in idxs]), dtype=torch.float32, device=self.device)

                ev = self._eval_chunks_bptt(mb_chunks)
                log_ratio = torch.clamp(ev["log_prob"] - old_lp_t, -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv_t
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * ((ev["value"] - ret_t) ** 2).mean()
                m_ent = ev["motor_entropy"].mean()
                c_ent = ev["comm_entropy"].mean()
                g_ent = ev["gate_entropy"].mean()

                loss = (
                    p_loss
                    + self.config.value_coef * v_loss
                    - self.config.entropy_coef * (m_ent + 0.5 * c_ent)
                    - self.config.gate_entropy_coef * g_ent
                )

                self.policy_opt.zero_grad()
                loss.backward()
                gn = float(nn.utils.clip_grad_norm_(self.core.parameters(), self.config.max_grad_norm).item())
                self.policy_opt.step()

                with torch.no_grad():
                    kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > self.config.clip_eps).float().mean().item())

                p_losses.append(float(p_loss.item()))
                v_losses.append(float(v_loss.item()))
                m_ents.append(float(m_ent.item()))
                c_ents.append(float(c_ent.item()))
                g_ents.append(float(g_ent.item()))
                kls.append(kl)
                clips.append(clip_frac)
                gnorms.append(gn)
                all_v_pred.append(ev["value"].detach().cpu().numpy())
                all_ret.append(ret_t.detach().cpu().numpy())

        vp = np.concatenate(all_v_pred)
        rt = np.concatenate(all_ret)
        rt_var = float(np.var(rt))
        ev_score = float(1.0 - np.var(rt - vp) / rt_var) if rt_var > 1e-8 else 0.0

        stats = {
            "policy_loss": round(float(np.mean(p_losses)), 5),
            "value_loss": round(float(np.mean(v_losses)), 5),
            "motor_entropy": round(float(np.mean(m_ents)), 4),
            "comm_entropy": round(float(np.mean(c_ents)), 4),
            "gate_entropy": round(float(np.mean(g_ents)), 4),
            "approx_kl": round(float(np.mean(kls)), 5),
            "clip_fraction": round(float(np.mean(clips)), 4),
            "grad_norm": round(float(np.mean(gnorms)), 4),
            "explained_variance": round(ev_score, 4),
            "bptt_seq_len": float(chunk_len),
        }
        self.last_ppo_stats = stats
        return stats

    def telemetry(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint_label,
            "total_ticks": self.total_ticks,
            "energy": round(self.budget.energy, 3),
            "energy_max": self.budget.max_energy,
            "can_speak": self.budget.can_speak(0.0),
            "epistemic_disagreement": round(self.last_epistemic, 4),
            "pred_error": round(self.last_pred_error, 4),
            "learning_progress": round(self.last_learning_progress, 5),
            "listening_shift": round(self.last_listening_shift, 4),
            "probabilities": self.last_decision,
            "last_ppo_stats": dict(self.last_ppo_stats),
        }

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "core_state": self.core.state_dict(),
                "predictor_state": self.predictor.state_dict(),
                "config": self.config.to_dict(),
                "kernel_config": self.kernel_cfg.to_dict(),
                "obs_dim": self.obs_dim,
                "motor_dim": self.motor_dim,
                "is_continuous": self.is_continuous,
                "metadata": metadata or {},
            },
            p,
        )
        return p

    def load(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        payload = torch.load(p, map_location=self.device, weights_only=False)
        self.core.load_state_dict(payload["core_state"])
        if "predictor_state" in payload:
            self.predictor.load_state_dict(payload["predictor_state"])
        self.checkpoint_label = p.name
        return dict(payload.get("metadata", {}))
