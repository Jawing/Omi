"""Continual & self-play BPTT PPO policy for Omi (exact 0-KL, ensemble dynamics predictor & conserved vitality sync)."""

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
    """Living recurrent presence: 3-ch permeability gate, unlabeled wave emission, conserved vitality & lineage."""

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
        self.wave_dim = int(self.config.wave_dim)
        self.peer_slots = int(self.config.peer_slots)
        self.field_slots = int(self.config.field_slots)
        self.msg_dim = int(self.config.msg_dim)
        self.is_continuous = True

        self.core = RecurrentOmiCore(
            obs_dim=self.obs_dim,
            wave_dim=self.wave_dim,
            peer_slots=self.peer_slots,
            field_slots=self.field_slots,
            hidden_dim=self.config.hidden_dim,
            silence_init_bias=self.config.silence_init_bias,
        ).to(self.device)

        self.predictor = EnsembleWorldPredictor(
            hidden_dim=self.config.hidden_dim,
            wave_dim=self.wave_dim,
            target_dim=self.obs_dim + self.msg_dim,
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
        self.last_listening_shift = 0.0

    def sync_vitality(self, energy: float, alive: bool, generation: int | None = None) -> None:
        """Mirror exact conserved vitality & embodiment state from the universe."""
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

    def inherit_weights_from(
        self,
        parents: list[AgenticOmi],
        *,
        mutation_std: float = 0.015,
        generation: int = 1,
        label: str | None = None,
    ) -> None:
        """Inherit & blend neural weights from 1 (mitosis) or 2 (co-birth) living parents with subtle variation."""
        if not parents:
            return
        with torch.no_grad():
            core_sd: dict[str, torch.Tensor] = {}
            for k in self.core.state_dict():
                stacked = torch.stack([p.core.state_dict()[k].detach().float() for p in parents], dim=0).mean(dim=0)
                if mutation_std > 0.0 and stacked.is_floating_point():
                    stacked = stacked + torch.randn_like(stacked) * float(mutation_std)
                core_sd[k] = stacked.to(self.device)
            self.core.load_state_dict(core_sd)

            pred_sd: dict[str, torch.Tensor] = {}
            for k in self.predictor.state_dict():
                stacked = torch.stack([p.predictor.state_dict()[k].detach().float() for p in parents], dim=0).mean(dim=0)
                if mutation_std > 0.0 and stacked.is_floating_point():
                    stacked = stacked + torch.randn_like(stacked) * (float(mutation_std) * 0.5)
                pred_sd[k] = stacked.to(self.device)
            self.predictor.load_state_dict(pred_sd)

        self.h = self.core.init_hidden(1, self.device)
        self._online_buf.clear()
        self.generation = int(generation)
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
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        msg_t = torch.as_tensor(msg_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        energy_ratio = self.budget.energy / max(self.budget.max_energy, 1e-6)
        energy_t = torch.tensor([[energy_ratio]], dtype=torch.float32, device=self.device)
        still_t = torch.tensor([[min(1.0, silent_ticks / 12.0)]], dtype=torch.float32, device=self.device)
        can_emit_flag = self.budget.can_emit(0.0)
        can_emit_t = torch.tensor([1.0 if can_emit_flag else 0.0], dtype=torch.float32, device=self.device)

        h_prev = self.h.detach()
        with torch.no_grad():
            out = self.core.forward_tick(
                obs_t,
                msg_t,
                h_prev,
                energy=energy_t,
                still_norm=still_t,
                can_emit=can_emit_t,
                deterministic=deterministic,
            )

            msg_present = float(np.linalg.norm(msg_vec)) > 1e-4
            listening_shift = 0.0
            if msg_present:
                cf = self.core.forward_tick(
                    obs_t,
                    torch.zeros_like(msg_t),
                    h_prev,
                    energy=energy_t,
                    still_norm=still_t,
                    can_emit=can_emit_t,
                    gate_action=out["gate_action"],
                    deterministic=True,
                )
                listening_shift = float(torch.norm(out["force_dist"].mean - cf["force_dist"].mean, dim=-1).item())

        self.h = out["h_next"].detach()
        self.last_listening_shift = listening_shift

        force_raw = out["force_action"].squeeze(0).cpu().numpy().astype(np.float32)
        emit_idx = int(out["emit_action"].item())
        emit_probs = out["emit_dist"].probs.squeeze(0).cpu().numpy()
        amp_raw = float(out["amp_action"].item())
        amp_eff = min(amp_raw, self.budget.max_affordable_amp()) if emit_idx == 1 else 0.0
        wave_energy = self.budget.cost_for_amp(amp_eff) if (emit_idx == 1 and amp_eff >= 0.05) else 0.0
        wave_raw = out["wave_action"].squeeze(0).cpu().numpy().astype(np.float32)
        g_raw = out["gate_action"].squeeze(0).cpu().numpy().astype(np.float32)
        g_means = [round(float(v), 4) for v in out["gate_mean"].squeeze(0).tolist()]

        joint_lp = float(
            out["force_log_prob"].item()
            + out["emit_log_prob"].item()
            + out["amp_log_prob"].item()
            + out["wave_log_prob"].item()
            + out["gate_log_prob"].item()
        )
        probs_block = {
            "force": {
                "mean": [round(float(v), 4) for v in out["force_dist"].mean.squeeze(0).tolist()],
                "std": [round(float(v), 4) for v in out["force_dist"].stddev.squeeze(0).tolist()],
                "chosen": [round(float(v), 3) for v in force_raw.tolist()],
                "entropy": round(float(out["force_entropy"].item()), 4),
            },
            "wave": {
                "still_prob": round(float(emit_probs[0]), 4),
                "emit_prob": round(float(emit_probs[1]), 4),
                "emitted": bool(emit_idx == 1 and amp_eff >= 0.05),
                "amp": round(amp_eff, 3),
                "energy": round(wave_energy, 4),
                "signature": [round(float(v), 3) for v in wave_raw.tolist()],
                "energy_masked": not can_emit_flag,
            },
            "gate": {
                "value": round(float(np.mean(g_raw)), 4),
                "channels": [round(float(v), 4) for v in g_raw.tolist()],  # [peer0, peer1, field]
                "mean": round(float(np.mean(g_means)), 4),
                "channel_means": g_means,
                "incoming_present": msg_present,
            },
            "value_estimate": round(float(out["value"].item()), 4),
            "counterfactual_listening_shift": round(listening_shift, 4),
        }
        decision = {
            "force_action": force_raw,
            "emit_idx": emit_idx,
            "emitted": bool(emit_idx == 1 and amp_eff >= 0.05),
            "amp": amp_eff,
            "amp_raw": amp_raw,
            "wave_energy": wave_energy,
            "wave": wave_raw,
            "gate_val": float(np.mean(g_raw)),
            "gate_peer_mean": float(np.mean(g_raw[: self.peer_slots])),
            "gate_vec": g_raw,  # exact unrounded float32 for exact 0-KL BPTT!
            "joint_log_prob": joint_lp,
            "value": float(out["value"].item()),
            "h_prev": h_prev.squeeze(0).cpu().numpy().astype(np.float32),
            "h_next": self.h.squeeze(0).cpu().numpy().astype(np.float32),
            "energy_ratio": energy_ratio,
            "still_norm": float(min(1.0, silent_ticks / 12.0)),
            "can_emit": can_emit_flag,
            "probabilities": probs_block,
        }
        self.last_decision = probs_block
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
            "still_norm": decision["still_norm"],
            "can_emit": float(decision["can_emit"]),
            "force_action": decision["force_action"],
            "emit_action": decision["emit_idx"],
            "amp_action": float(decision["amp_raw"]),
            "wave_action": decision["wave"],
            "gate_action": decision["gate_vec"],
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
        new_energy: float | None = None,
        alive_after: bool = True,
        done: bool = False,
        online_learn: bool = True,
        update_predictor: bool | None = None,
    ) -> dict[str, Any]:
        do_pred = online_learn if update_predictor is None else update_predictor
        h_t = torch.as_tensor(decision["h_next"], dtype=torch.float32, device=self.device).unsqueeze(0)
        f_t = torch.as_tensor(decision["force_action"], dtype=torch.float32, device=self.device).reshape(1, 2)
        e_t = torch.tensor([int(decision["emit_idx"])], dtype=torch.long, device=self.device)
        a_t = torch.tensor([float(decision["amp"])], dtype=torch.float32, device=self.device)
        w_t = torch.as_tensor(decision["wave"], dtype=torch.float32, device=self.device).reshape(1, self.wave_dim)
        target_t = torch.as_tensor(np.concatenate([next_obs, next_msg_vec], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0)

        if do_pred:
            pred_out = self.predictor.forward_metrics(h_t, f_t, e_t, a_t, w_t, target_t)
            self.pred_opt.zero_grad()
            pred_out["loss"].backward()
            nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0)
            self.pred_opt.step()
        else:
            with torch.no_grad():
                pred_out = self.predictor.forward_metrics(h_t, f_t, e_t, a_t, w_t, target_t)

        pred_err = float(pred_out["pred_error"].item())
        epistemic = float(pred_out["epistemic_disagreement"].item())
        self.err_fast_ema = 0.75 * self.err_fast_ema + 0.25 * pred_err
        self.err_slow_ema = 0.94 * self.err_slow_ema + 0.06 * pred_err
        lp = float(self.err_slow_ema - self.err_fast_ema)

        ep_n = max(0.0, self.epistemic_norm.update(epistemic))
        lp_n = max(0.0, self.lp_norm.update(lp))

        before_e = self.budget.energy
        if new_energy is not None:
            self.sync_vitality(new_energy, alive_after)
        energy_stats = {
            "before": round(before_e, 4),
            "after": round(self.budget.energy, 4),
            "ratio": round(self.budget.energy / max(self.budget.max_energy, 1e-6), 4),
            "alive": self.budget.alive,
        }

        raw_intr = self.config.curiosity_coef * ep_n + self.config.learning_progress_coef * lp_n
        in_contact = len(next_obs) > 2 and float(next_obs[2]) > 0.5
        intrinsic = 0.0 if (in_contact or not alive_after) else float(min(self.config.max_intrinsic_per_tick, max(0.0, raw_intr)))
        total_reward = float(ext_reward) + intrinsic

        self.last_pred_error = pred_err
        self.last_epistemic = epistemic
        self.last_learning_progress = lp
        self.total_ticks += 1

        stats: dict[str, Any] = {
            "pred_error": round(pred_err, 4),
            "epistemic_disagreement": round(epistemic, 4),
            "learning_progress": round(lp, 5),
            "intrinsic_reward": round(intrinsic, 4),
            "energy": energy_stats,
            "online_ppo_updated": False,
        }

        if online_learn:
            self._online_buf.append(
                self.make_transition(obs=obs, msg_vec=msg_vec, decision=decision, reward=total_reward, done=(done or not alive_after))
            )
            if len(self._online_buf) >= self.config.online_update_every or ((done or not alive_after) and len(self._online_buf) >= 4):
                ppo_stats = self.ppo_update(
                    self._online_buf,
                    next_value=0.0 if (done or not alive_after) else decision["value"],
                    epochs=2,
                    seq_len=min(self.config.seq_len, len(self._online_buf)),
                )
                stats["online_ppo_updated"] = True
                stats["online_ppo_stats"] = ppo_stats
                self._online_buf.clear()

        return stats

    def _eval_chunks_bptt(self, chunks: list[list[dict[str, Any]]]) -> dict[str, torch.Tensor]:
        B, T = len(chunks), len(chunks[0])
        h = torch.as_tensor(np.stack([c[0]["h_prev"] for c in chunks]), dtype=torch.float32, device=self.device)
        obs_bt = torch.as_tensor(np.stack([[c[t]["obs"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        msg_bt = torch.as_tensor(np.stack([[c[t]["msg"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        en_bt = torch.as_tensor([[[c[t]["energy_ratio"]] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        st_bt = torch.as_tensor([[[c[t]["still_norm"]] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        ce_bt = torch.as_tensor([[c[t]["can_emit"] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        f_bt = torch.as_tensor(np.stack([[c[t]["force_action"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        e_bt = torch.as_tensor([[int(c[t]["emit_action"]) for t in range(T)] for c in chunks], dtype=torch.long, device=self.device)
        a_bt = torch.as_tensor([[float(c[t]["amp_action"]) for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)
        w_bt = torch.as_tensor(np.stack([[c[t]["wave_action"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        g_bt = torch.as_tensor(np.stack([[c[t]["gate_action"] for t in range(T)] for c in chunks]), dtype=torch.float32, device=self.device)
        done_bt = torch.as_tensor([[c[t]["done"] for t in range(T)] for c in chunks], dtype=torch.float32, device=self.device)

        lps, vals, f_ents, w_ents, g_ents = [], [], [], [], []
        for t in range(T):
            if t > 0:
                h = h * (1.0 - done_bt[:, t - 1]).unsqueeze(-1)
            out = self.core.forward_tick(
                obs_bt[:, t],
                msg_bt[:, t],
                h,
                energy=en_bt[:, t],
                still_norm=st_bt[:, t],
                can_emit=ce_bt[:, t],
                force_action=f_bt[:, t],
                emit_action=e_bt[:, t],
                amp_action=a_bt[:, t],
                wave_action=w_bt[:, t],
                gate_action=g_bt[:, t],
                deterministic=False,
            )
            h = out["h_next"]
            lps.append(out["force_log_prob"] + out["emit_log_prob"] + out["amp_log_prob"] + out["wave_log_prob"] + out["gate_log_prob"])
            vals.append(out["value"])
            f_ents.append(out["force_entropy"])
            w_ents.append(out["emit_entropy"] + 0.12 * out["wave_entropy"] + 0.10 * out["amp_entropy"])
            g_ents.append(out["gate_entropy"])

        return {
            "log_prob": torch.stack(lps, dim=1).reshape(B * T),
            "value": torch.stack(vals, dim=1).reshape(B * T),
            "force_entropy": torch.stack(f_ents, dim=1).reshape(B * T),
            "wave_entropy": torch.stack(w_ents, dim=1).reshape(B * T),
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
        chunks, meta = [], []
        for start in range(0, n, chunk_len):
            end = start + chunk_len
            if end > n:
                if start == 0:
                    end = n
                else:
                    break
            chunks.append(rollout[start:end])
            meta.append((np.array([r["old_log_prob"] for r in rollout[start:end]], dtype=np.float32), adv[start:end], returns[start:end]))
        if not chunks:
            chunks = [rollout]
            meta = [(np.array([r["old_log_prob"] for r in rollout], dtype=np.float32), adv, returns)]

        n_epochs = epochs if epochs is not None else self.config.update_epochs
        mb_size = max(1, min(self.config.minibatch_chunks, len(chunks)))
        p_losses, v_losses, f_ents, w_ents, g_ents, kls, clips, gnorms = [], [], [], [], [], [], [], []
        all_vp, all_rt = [], []

        for _ in range(n_epochs):
            order = np.random.permutation(len(chunks))
            for i in range(0, len(chunks), mb_size):
                idxs = order[i : i + mb_size]
                mb_chunks = [chunks[j] for j in idxs]
                old_lp_t = torch.as_tensor(np.concatenate([meta[j][0] for j in idxs]), dtype=torch.float32, device=self.device)
                adv_t = torch.as_tensor(np.concatenate([meta[j][1] for j in idxs]), dtype=torch.float32, device=self.device)
                ret_t = torch.as_tensor(np.concatenate([meta[j][2] for j in idxs]), dtype=torch.float32, device=self.device)

                ev = self._eval_chunks_bptt(mb_chunks)
                log_ratio = torch.clamp(ev["log_prob"] - old_lp_t, -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                p_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv_t).mean()
                v_loss = 0.5 * ((ev["value"] - ret_t) ** 2).mean()
                f_ent, w_ent, g_ent = ev["force_entropy"].mean(), ev["wave_entropy"].mean(), ev["gate_entropy"].mean()
                loss = p_loss + self.config.value_coef * v_loss - self.config.entropy_coef * (f_ent + 0.5 * w_ent) - self.config.gate_entropy_coef * g_ent

                self.policy_opt.zero_grad()
                loss.backward()
                gn = float(nn.utils.clip_grad_norm_(self.core.parameters(), self.config.max_grad_norm).item())
                self.policy_opt.step()

                with torch.no_grad():
                    kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    cf = float(((ratio - 1.0).abs() > self.config.clip_eps).float().mean().item())
                p_losses.append(float(p_loss.item())); v_losses.append(float(v_loss.item()))
                f_ents.append(float(f_ent.item())); w_ents.append(float(w_ent.item())); g_ents.append(float(g_ent.item()))
                kls.append(kl); clips.append(cf); gnorms.append(gn)
                all_vp.append(ev["value"].detach().cpu().numpy()); all_rt.append(ret_t.detach().cpu().numpy())

        vp, rt = np.concatenate(all_vp), np.concatenate(all_rt)
        rt_var = float(np.var(rt))
        stats = {
            "policy_loss": round(float(np.mean(p_losses)), 5),
            "value_loss": round(float(np.mean(v_losses)), 5),
            "force_entropy": round(float(np.mean(f_ents)), 4),
            "wave_entropy": round(float(np.mean(w_ents)), 4),
            "gate_entropy": round(float(np.mean(g_ents)), 4),
            "approx_kl": round(float(np.mean(kls)), 5),
            "clip_fraction": round(float(np.mean(clips)), 4),
            "grad_norm": round(float(np.mean(gnorms)), 4),
            "explained_variance": round(float(1.0 - np.var(rt - vp) / rt_var) if rt_var > 1e-8 else 0.0, 4),
            "bptt_seq_len": float(chunk_len),
        }
        self.last_ppo_stats = stats
        return stats

    def telemetry(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint_label,
            "alive": self.budget.alive,
            "generation": self.generation,
            "total_ticks": self.total_ticks,
            "energy": round(self.budget.energy, 3),
            "energy_max": self.budget.max_energy,
            "can_emit": self.budget.can_emit(0.0),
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
