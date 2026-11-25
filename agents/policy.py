"""Sequence-Chunk BPTT Recurrent PPO, full action probability transparency & diagnostics."""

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
    """Recurrent multi-action agent trained with contiguous sequence-chunk BPTT PPO.

    Exposes on every tick:
      - Exact motor distribution: ``P(stay/up/down/left/right)`` or continuous ``Normal(mu, sigma)``
      - Exact communication distribution: ``P(<SILENCE>)`` and ``P(signal_k)``
      - Exact Beta input gate distribution: ``g_t in (0, 1)`` with ``(alpha, beta)``
      - Counterfactual **Positive Listening** shift: ``TV(pi(a | h, msg), pi(a | h, 0))``
      - 3-head ensemble **Epistemic Disagreement** & **Learning Progress**
      - Real truncated **BPTT** across contiguous ``seq_len`` chunks so downstream outcomes
        backpropagate directly into earlier ticks' ``gate_net`` and message embeddings!
    """

    def __init__(
        self,
        obs_space: spaces.Box,
        action_space: spaces.Space,
        agent_cfg: AgentConfig | None = None,
        kernel_cfg: KernelConfig | None = None,
        device: str = "cpu",
        label: str = "from-0 (fresh)",
    ) -> None:
        self.config = agent_cfg or AgentConfig()
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.device = torch.device(device)

        self.obs_dim = int(obs_space.shape[0])
        self.msg_dim = int(self.config.msg_dim)
        self.comm_dim = len(COMM_SIGNALS)
        self.is_continuous = isinstance(action_space, spaces.Box)
        self.motor_dim = int(action_space.shape[0]) if self.is_continuous else int(action_space.n)

        self.core = RecurrentOmiCore(
            obs_dim=self.obs_dim,
            msg_dim=self.msg_dim,
            motor_dim=self.motor_dim,
            comm_dim=self.comm_dim,
            is_continuous_motor=self.is_continuous,
            hidden_dim=self.config.hidden_dim,
            latent_dim=self.config.latent_dim,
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

    def reset_episode(self) -> None:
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
        can_speak_flag = self.budget.can_speak()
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

            # Counterfactual Positive Listening check: compare pi(. | h, msg) vs pi(. | h, 0)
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
                    z_override=out["z_t"],
                    deterministic=True,
                )
                if self.is_continuous:
                    listening_shift = float(
                        torch.norm(out["motor_dist"].mean - cf["motor_dist"].mean, dim=-1).item()
                    )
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
        comm_info = {
            "probs": {COMM_SIGNALS[i]: round(float(c_probs[i]), 4) for i in range(len(COMM_SIGNALS))},
            "silence_prob": round(float(c_probs[0]), 4),
            "speak_prob": round(float(1.0 - c_probs[0]), 4),
            "chosen_idx": comm_idx,
            "chosen_signal": COMM_SIGNALS[comm_idx],
            "energy_masked": not can_speak_flag,
            "entropy": round(float(out["comm_entropy"].item()), 4),
            "log_prob": round(float(out["comm_log_prob"].item()), 4),
        }

        gate_val = float(out["gate_action"].item())
        gate_info = {
            "value": round(gate_val, 4),
            "mean": round(float(out["gate_mean"].item()), 4),
            "alpha": round(float(out["gate_alpha"].item()), 3),
            "beta": round(float(out["gate_beta"].item()), 3),
            "entropy": round(float(out["gate_entropy"].item()), 4),
            "log_prob": round(float(out["gate_log_prob"].item()), 4),
            "incoming_present": msg_present,
        }

        joint_lp = float(
            out["motor_log_prob"].item()
            + out["comm_log_prob"].item()
            + out["gate_log_prob"].item()
        )
        decision = {
            "motor_action": motor_action,
            "comm_idx": comm_idx,
            "comm_signal": COMM_SIGNALS[comm_idx],
            "gate_val": gate_val,
            "joint_log_prob": joint_lp,
            "value": float(out["value"].item()),
            "h_prev": h_prev.squeeze(0).cpu().numpy().astype(np.float32),
            "h_next": self.h.squeeze(0).cpu().numpy().astype(np.float32),
            "z_eps": out["z_eps"].squeeze(0).cpu().numpy().astype(np.float32),
            "energy_ratio": energy_ratio,
            "silent_norm": float(min(1.0, silent_ticks / 10.0)),
            "can_speak": can_speak_flag,
            "probabilities": {
                "motor": motor_info,
                "comm": comm_info,
                "gate": gate_info,
                "value_estimate": round(float(out["value"].item()), 4),
                "counterfactual_listening_shift": round(listening_shift, 4),
                "latent_thought_norm": round(float(out["z_t"].norm().item()), 4),
                "hidden_state_norm": round(float(self.h.norm().item()), 4),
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
            "z_eps": decision["z_eps"],
            "energy_ratio": decision["energy_ratio"],
            "silent_norm": decision["silent_norm"],
            "can_speak": float(decision["can_speak"]),
            "motor_action": decision["motor_action"],
            "comm_action": decision["comm_idx"],
            "gate_action": decision["gate_val"],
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
        """Update ensemble world predictor, energy budget, and online BPTT PPO."""
        do_pred = online_learn if update_predictor is None else update_predictor
        h_t = torch.as_tensor(decision["h_next"], dtype=torch.float32, device=self.device).unsqueeze(0)
        m_act_t = (
            torch.as_tensor(decision["motor_action"], dtype=torch.float32, device=self.device).reshape(1, -1)
            if self.is_continuous
            else torch.as_tensor([int(decision["motor_action"])], dtype=torch.long, device=self.device)
        )
        c_act_t = torch.as_tensor([int(decision["comm_idx"])], dtype=torch.long, device=self.device)
        target_t = torch.as_tensor(
            np.concatenate([next_obs, next_msg_vec], axis=0), dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        pred_grad_norm = 0.0
        if do_pred:
            pred_out = self.predictor.forward_metrics(h_t, m_act_t, c_act_t, target_t)
            self.pred_opt.zero_grad()
            pred_out["loss"].backward()
            pred_grad_norm = float(nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0).item())
            self.pred_opt.step()
        else:
            with torch.no_grad():
                pred_out = self.predictor.forward_metrics(h_t, m_act_t, c_act_t, target_t)

        pred_err = float(pred_out["pred_error"].item())
        epistemic = float(pred_out["epistemic_disagreement"].item())

        self.err_fast_ema = 0.75 * self.err_fast_ema + 0.25 * pred_err
        self.err_slow_ema = 0.94 * self.err_slow_ema + 0.06 * pred_err
        learning_progress = float(self.err_slow_ema - self.err_fast_ema)

        epistemic_normed = max(0.0, self.epistemic_norm.update(epistemic))
        lp_normed = self.lp_norm.update(learning_progress)

        moved = (
            float(np.linalg.norm(decision["motor_action"])) > 0.08
            if self.is_continuous
            else int(decision["motor_action"]) != 0
        )
        spoke = decision["comm_signal"] != "<SILENCE>"
        energy_stats = self.budget.step(spoke=spoke, gate=decision["gate_val"], moved=moved)

        intrinsic = (
            self.config.curiosity_coef * epistemic_normed
            + self.config.learning_progress_coef * max(-0.5, lp_normed)
        )
        total_reward = float(ext_reward) + float(intrinsic)

        self.last_pred_error = pred_err
        self.last_epistemic = epistemic
        self.last_learning_progress = learning_progress
        self.total_ticks += 1

        stats: dict[str, Any] = {
            "pred_error": round(pred_err, 4),
            "epistemic_disagreement": round(epistemic, 4),
            "learning_progress": round(learning_progress, 5),
            "intrinsic_reward": round(float(intrinsic), 4),
            "pred_grad_norm": round(pred_grad_norm, 4),
            "energy": energy_stats,
            "online_ppo_updated": False,
        }

        if online_learn:
            self._online_buf.append(
                self.make_transition(
                    obs=obs,
                    msg_vec=msg_vec,
                    decision=decision,
                    reward=total_reward,
                    done=done,
                )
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

    def _eval_chunks_bptt(
        self,
        chunks: list[list[dict[str, Any]]],
    ) -> dict[str, torch.Tensor]:
        """Vectorized truncated-BPTT unroll across a batch of equal-length chunks ``[B, T, ...]``."""
        B = len(chunks)
        T = len(chunks[0])
        h = torch.as_tensor(np.stack([c[0]["h_prev"] for c in chunks]), dtype=torch.float32, device=self.device)
        has_zeps = "z_eps" in chunks[0][0]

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
        g_bt = torch.as_tensor([[[c[t]["gate_action"]] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        done_bt = torch.as_tensor([[c[t]["done"] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        zeps_bt = (
            torch.as_tensor(np.stack([[c[t]["z_eps"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
            if has_zeps
            else None
        )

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
                gate_action=g_bt[:, t],
                z_eps=zeps_bt[:, t] if zeps_bt is not None else None,
                deterministic=not has_zeps,
            )
            h = out["h_next"]  # Attached to autograd graph for true multi-step BPTT!
            lps.append(out["motor_log_prob"] + out["comm_log_prob"] + out["gate_log_prob"])
            vals.append(out["value"])
            m_ents.append(out["motor_entropy"])
            c_ents.append(out["comm_entropy"])
            g_ents.append(out["gate_entropy"])

        # Stack [B, T] and flatten cleanly to [B * T]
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
        next_value: float,
        epochs: int | None = None,
        seq_len: int | None = None,
    ) -> dict[str, float]:
        """Truncated-BPTT recurrent PPO over contiguous temporal chunks.

        Preserves temporal order inside each chunk so policy & value gradients flow
        back through ``GRU`` into earlier ticks' ``gate_net`` and message embeddings.
        """
        n = len(rollout)
        if n == 0:
            return {}

        rewards = np.array([b["reward"] for b in rollout], dtype=np.float32)
        values = np.array([b["value"] for b in rollout], dtype=np.float32)
        dones = np.array([b["done"] for b in rollout], dtype=np.float32)

        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            non_term = 1.0 - float(dones[t])
            nxt_v = next_value if t == n - 1 else float(values[t + 1])
            delta = float(rewards[t]) + self.config.gamma * nxt_v * non_term - float(values[t])
            last_gae = delta + self.config.gamma * self.config.gae_lambda * non_term * last_gae
            advantages[t] = last_gae
        returns = advantages + values

        var_ret = float(np.var(returns))
        explained_var = float(1.0 - np.var(returns - values) / var_ret) if var_ret > 1e-8 else 0.0
        if n > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        chunk_len = max(2, int(seq_len or self.config.seq_len))
        full_chunks: list[tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]] = []
        tail_chunk: tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        for s0 in range(0, n, chunk_len):
            s1 = min(n, s0 + chunk_len)
            sub = rollout[s0:s1]
            c_old = torch.as_tensor([tr["old_log_prob"] for tr in sub], dtype=torch.float32, device=self.device)
            c_adv = torch.as_tensor(advantages[s0:s1], dtype=torch.float32, device=self.device)
            c_ret = torch.as_tensor(returns[s0:s1], dtype=torch.float32, device=self.device)
            if len(sub) == chunk_len:
                full_chunks.append((sub, c_old, c_adv, c_ret))
            else:
                tail_chunk = (sub, c_old, c_adv, c_ret)

        n_epochs = epochs or self.config.update_epochs
        mb_chunks = max(1, min(max(1, len(full_chunks)), self.config.minibatch_chunks))

        pg_l, v_l, m_ent, c_ent, g_ent, kls, clips, gnorms = [], [], [], [], [], [], [], []
        for _ in range(n_epochs):
            groups: list[list[tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]]] = []
            if full_chunks:
                order = np.random.permutation(len(full_chunks))
                for start in range(0, len(full_chunks), mb_chunks):
                    groups.append([full_chunks[int(i)] for i in order[start : start + mb_chunks]])
            if tail_chunk is not None:
                groups.append([tail_chunk])

            for grp in groups:
                ev = self._eval_chunks_bptt([g[0] for g in grp])
                new_lp = ev["log_prob"]
                old_lp = torch.cat([g[1] for g in grp], dim=0)
                adv = torch.cat([g[2] for g in grp], dim=0)
                ret = torch.cat([g[3] for g in grp], dim=0)
                val = ev["value"]
                ent_motor = ev["motor_entropy"].mean()
                ent_comm = ev["comm_entropy"].mean()
                ent_gate = ev["gate_entropy"].mean()

                log_ratio = new_lp - old_lp
                ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.config.clip_eps).float().mean()

                pg1 = -adv * ratio
                pg2 = -adv * torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((val - ret) ** 2).mean()

                loss = (
                    pg_loss
                    + self.config.value_coef * v_loss
                    - self.config.entropy_coef * (ent_motor + 0.5 * ent_comm)
                    - self.config.gate_entropy_coef * ent_gate
                )
                if not torch.isfinite(loss):
                    logger.warning("Skipping non-finite BPTT PPO loss at tick=%d", self.total_ticks)
                    continue

                self.policy_opt.zero_grad()
                loss.backward()
                gn = float(nn.utils.clip_grad_norm_(self.core.parameters(), self.config.max_grad_norm).item())
                self.policy_opt.step()

                pg_l.append(float(pg_loss.item()))
                v_l.append(float(v_loss.item()))
                m_ent.append(float(ent_motor.item()))
                c_ent.append(float(ent_comm.item()))
                g_ent.append(float(ent_gate.item()))
                kls.append(float(approx_kl.item()))
                clips.append(float(clip_frac.item()))
                gnorms.append(gn)

        stats = {
            "policy_loss": round(float(np.mean(pg_l)) if pg_l else 0.0, 5),
            "value_loss": round(float(np.mean(v_l)) if v_l else 0.0, 5),
            "motor_entropy": round(float(np.mean(m_ent)) if m_ent else 0.0, 4),
            "comm_entropy": round(float(np.mean(c_ent)) if c_ent else 0.0, 4),
            "gate_entropy": round(float(np.mean(g_ent)) if g_ent else 0.0, 4),
            "approx_kl": round(float(np.mean(kls)) if kls else 0.0, 5),
            "clip_fraction": round(float(np.mean(clips)) if clips else 0.0, 4),
            "grad_norm": round(float(np.mean(gnorms)) if gnorms else 0.0, 4),
            "explained_variance": round(float(explained_var), 4),
            "bptt_seq_len": float(chunk_len),
        }
        self.last_ppo_stats = stats
        if stats["approx_kl"] > 0.2:
            logger.warning("High BPTT PPO approx_kl=%.4f at tick=%d", stats["approx_kl"], self.total_ticks)
        return stats

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "msg_dim": self.msg_dim,
                "motor_dim": self.motor_dim,
                "comm_dim": self.comm_dim,
                "is_continuous": self.is_continuous,
                "config": self.config.to_dict(),
                "core_state": self.core.state_dict(),
                "predictor_state": self.predictor.state_dict(),
                "total_ticks": self.total_ticks,
                "metadata": metadata or {},
            },
            out,
        )
        logger.info("Saved checkpoint %s (ticks=%d)", out, self.total_ticks)
        return out

    def load(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        if (
            ckpt["obs_dim"] != self.obs_dim
            or ckpt["motor_dim"] != self.motor_dim
            or ckpt["is_continuous"] != self.is_continuous
        ):
            raise ValueError(
                f"Checkpoint mismatch: ckpt=({ckpt['obs_dim']}, {ckpt['motor_dim']}, cont={ckpt['is_continuous']}) "
                f"vs env=({self.obs_dim}, {self.motor_dim}, cont={self.is_continuous})."
            )
        self.core.load_state_dict(ckpt["core_state"])
        self.predictor.load_state_dict(ckpt["predictor_state"])
        self.total_ticks = int(ckpt.get("total_ticks", 0))
        self.checkpoint_label = Path(path).name
        logger.info("Loaded checkpoint %s (ticks=%d)", path, self.total_ticks)
        return dict(ckpt.get("metadata", {}))

    def telemetry(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint_label,
            "total_ticks": self.total_ticks,
            "energy": round(self.budget.energy, 4),
            "can_speak": self.budget.can_speak(),
            "pred_error": round(self.last_pred_error, 4),
            "epistemic_disagreement": round(self.last_epistemic, 4),
            "learning_progress": round(self.last_learning_progress, 5),
            "counterfactual_listening_shift": round(self.last_listening_shift, 4),
            "probabilities": self.last_decision,
            "last_ppo": dict(self.last_ppo_stats),
        }
