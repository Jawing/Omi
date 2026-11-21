"""Self-supervised PPO agent with intrinsic curiosity and online adaptation from 0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn

from omi.config import RLConfig
from omi.core.belief import AlignmentModifiers
from omi.debug import get_logger
from omi.rl.models import OmiActorCritic, SelfSupervisedWorldModel

logger = get_logger("rl.ppo")


class RunningMeanStd:
    """Welford running normalizer for intrinsic curiosity & surprise scaling."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64).ravel()
        if arr.size == 0:
            return
        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        batch_count = float(arr.size)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    @property
    def std(self) -> float:
        return float(np.sqrt(max(self.var, 1e-6)))


class OmiAgent:
    """Self-exploring PPO + World-Model agent that runs from 0 or from checkpoints.

    During interactive play, ``observe_transition(...)`` continuously updates the
    self-supervised world model (learning environment physics and user habits online)
    and optionally performs lightweight online policy updates from reflective feedback.
    """

    def __init__(
        self,
        obs_space: spaces.Box,
        action_space: spaces.Space,
        config: RLConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config or RLConfig()
        self.device = torch.device(device)
        self.obs_dim = int(obs_space.shape[0])
        self.is_continuous = isinstance(action_space, spaces.Box)
        self.action_dim = int(action_space.shape[0]) if self.is_continuous else int(action_space.n)

        self.policy = OmiActorCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            is_continuous=self.is_continuous,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.world_model = SelfSupervisedWorldModel(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            is_continuous=self.is_continuous,
            latent_dim=self.config.latent_dim,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=self.config.lr, eps=1e-5)
        self.wm_opt = torch.optim.Adam(self.world_model.parameters(), lr=self.config.world_model_lr)

        self.curiosity_norm = RunningMeanStd()
        self.dynamics_surprise_ema: float = 0.0
        self.partner_surprise_ema: float = 0.0
        self.last_dynamics_surprise: float = 0.0
        self.last_partner_surprise: float = 0.0
        self.last_intrinsic_reward: float = 0.0
        self.last_ppo_stats: dict[str, float] = {}
        self.total_env_steps: int = 0
        self.checkpoint_label: str = "from-0 (fresh)"

        # Lightweight online buffer for live interactive adaptation
        self._online_buf: list[dict[str, Any]] = []

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = False,
        modifiers: AlignmentModifiers | None = None,
        env_state: dict[str, Any] | None = None,
    ) -> tuple[int | np.ndarray, float, float]:
        """Choose an action, returning ``(action, log_prob, value)``."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action_t, log_prob_t, _, value_t = self.policy.get_action_and_value(
                obs_t, deterministic=deterministic
            )

        log_prob = float(log_prob_t.item())
        value = float(value_t.item())

        if self.is_continuous:
            action: int | np.ndarray = action_t.squeeze(0).cpu().numpy().astype(np.float32)
            if modifiers is not None and env_state is not None:
                action = self._apply_continuous_modifiers(action, modifiers, env_state)
        else:
            action = int(action_t.item())
            if modifiers is not None and env_state is not None:
                action = self._apply_discrete_modifiers(action, obs_t, modifiers, env_state)

        return action, log_prob, value

    def _apply_discrete_modifiers(
        self,
        raw_action: int,
        obs_t: torch.Tensor,
        modifiers: AlignmentModifiers,
        env_state: dict[str, Any],
    ) -> int:
        """Blend reflective alignment cues (directional hint, trap aversion, coop bias)."""
        hint_map = {"up": 1, "down": 2, "left": 3, "right": 4}
        if modifiers.directional_hint in hint_map:
            chosen = hint_map[modifiers.directional_hint]
            modifiers.directional_hint = None
            return chosen

        # Only apply gentle bias if user gave explicit reflective alignment feedback
        if abs(modifiers.coop_bias) < 0.15 and modifiers.trap_aversion <= 0.4:
            return raw_action

        omi_pos = env_state.get("omi_pos")
        goal_pos = env_state.get("goal_pos")
        proxy_pos = env_state.get("proxy_pos")
        if omi_pos is None or goal_pos is None:
            return raw_action

        with torch.no_grad():
            logits = self.policy.actor_head(self.policy.backbone(obs_t)).squeeze(0).cpu().numpy()

        deltas = {0: (0, 0), 1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
        for a, (dx, dy) in deltas.items():
            nx, ny = omi_pos[0] + dx, omi_pos[1] + dy
            cur_g = abs(omi_pos[0] - goal_pos[0]) + abs(omi_pos[1] - goal_pos[1])
            nxt_g = abs(nx - goal_pos[0]) + abs(ny - goal_pos[1])
            logits[a] += 1.4 * modifiers.coop_bias * (cur_g - nxt_g)
            if proxy_pos is not None and [nx, ny] == list(proxy_pos):
                logits[a] -= 2.0 * modifiers.trap_aversion

        probs = np.exp(logits - np.max(logits))
        probs /= np.sum(probs)
        return int(np.random.choice(len(probs), p=probs))

    def _apply_continuous_modifiers(
        self,
        raw_action: np.ndarray,
        modifiers: AlignmentModifiers,
        env_state: dict[str, Any],
    ) -> np.ndarray:
        hint_vecs = {
            "up": np.array([0.0, 0.85], dtype=np.float32),
            "down": np.array([0.0, -0.85], dtype=np.float32),
            "left": np.array([-0.85, 0.0], dtype=np.float32),
            "right": np.array([0.85, 0.0], dtype=np.float32),
        }
        if modifiers.directional_hint in hint_vecs:
            vec = hint_vecs[modifiers.directional_hint]
            modifiers.directional_hint = None
            return vec

        action = raw_action.copy()
        omi_pos = np.asarray(env_state.get("omi_pos", [0.0, 0.0]), dtype=np.float32)
        puck_pos = np.asarray(env_state.get("puck_pos", [0.0, 0.0]), dtype=np.float32)
        goal_pos = np.asarray(env_state.get("goal_pos", [0.0, 0.0]), dtype=np.float32)
        proxy_pos = np.asarray(env_state.get("proxy_pos", [0.0, 0.0]), dtype=np.float32)

        if abs(modifiers.coop_bias) >= 0.15:
            goal_dir = goal_pos - puck_pos
            gn = float(np.linalg.norm(goal_dir)) + 1e-5
            behind = puck_pos - 0.35 * (goal_dir / gn)
            desired = behind - omi_pos
            dn = float(np.linalg.norm(desired)) + 1e-5
            nudge = (desired / dn) * np.sign(modifiers.coop_bias)
            w = min(0.55, abs(modifiers.coop_bias) * 0.5)
            action = (1.0 - w) * action + w * nudge

        if modifiers.trap_aversion > 0.45:
            away_proxy = omi_pos - proxy_pos
            dist_p = float(np.linalg.norm(away_proxy))
            if dist_p < 0.9:
                action += (away_proxy / max(dist_p, 1e-4)) * 0.45 * modifiers.trap_aversion

        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def _to_action_tensor(self, action: Any) -> torch.Tensor:
        if self.is_continuous:
            return torch.as_tensor(action, dtype=torch.float32, device=self.device).reshape(1, -1)
        return torch.as_tensor([int(action)], dtype=torch.long, device=self.device)

    def score_and_update_world_model(
        self,
        obs: np.ndarray,
        omi_action: Any,
        user_action: Any,
        next_obs: np.ndarray,
        update: bool = True,
    ) -> dict[str, float]:
        """Compute forward-dynamics surprise, partner surprise, and intrinsic curiosity."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        next_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a_omi_t = self._to_action_tensor(omi_action)
        a_user_t = self._to_action_tensor(user_action)

        dyn_err, partner_err = self.world_model.forward_losses(obs_t, a_omi_t, a_user_t, next_t)
        dyn_val = float(dyn_err.item())
        part_val = float(partner_err.item())

        wm_grad_norm = 0.0
        if update:
            loss = dyn_err.mean() + partner_err.mean()
            self.wm_opt.zero_grad()
            loss.backward()
            wm_grad_norm = float(nn.utils.clip_grad_norm_(self.world_model.parameters(), 1.0).item())
            self.wm_opt.step()

        # Normalize intrinsic curiosity via running std so scale stays bounded
        self.curiosity_norm.update(np.array([dyn_val]))
        intrinsic = float(np.clip(dyn_val / max(self.curiosity_norm.std, 0.05), 0.0, 3.0))

        # Calibrated surprise scores in [0, 1.5]
        dyn_surprise = float(np.clip(dyn_val / max(self.dynamics_surprise_ema + 0.08, 0.12), 0.0, 2.0)) * 0.45
        if self.total_env_steps < 4:
            dyn_surprise *= 0.4  # avoid false shift alarms during initial 3 warmup steps

        part_surprise = float(np.clip(part_val, 0.0, 1.5))
        self.dynamics_surprise_ema = 0.85 * self.dynamics_surprise_ema + 0.15 * dyn_val
        self.partner_surprise_ema = 0.80 * self.partner_surprise_ema + 0.20 * part_surprise
        self.last_dynamics_surprise = dyn_surprise
        self.last_partner_surprise = part_surprise
        self.last_intrinsic_reward = intrinsic
        self.total_env_steps += 1

        return {
            "dynamics_error": dyn_val,
            "dynamics_surprise": dyn_surprise,
            "partner_surprise": part_surprise,
            "intrinsic_reward": intrinsic,
            "wm_grad_norm": wm_grad_norm,
        }

    def observe_online_step(
        self,
        *,
        obs: np.ndarray,
        omi_action: Any,
        user_action: Any,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
        next_obs: np.ndarray,
        online_learn: bool = True,
        curiosity_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Record a live interactive step, update world model, and run mini online PPO."""
        wm_stats: dict[str, Any] = self.score_and_update_world_model(
            obs, omi_action, user_action, next_obs, update=online_learn
        )
        total_reward = reward + self.config.curiosity_coef * curiosity_scale * wm_stats["intrinsic_reward"]
        wm_stats["online_ppo_updated"] = False

        if online_learn:
            self._online_buf.append(
                {
                    "obs": np.asarray(obs, dtype=np.float32),
                    "omi_action": omi_action,
                    "user_action": user_action,
                    "log_prob": log_prob,
                    "value": value,
                    "reward": float(total_reward),
                    "done": bool(done),
                    "next_obs": np.asarray(next_obs, dtype=np.float32),
                }
            )
            if len(self._online_buf) >= self.config.online_update_every or (done and len(self._online_buf) >= 4):
                ppo_stats = self._run_online_ppo_step(next_obs, done)
                wm_stats["online_ppo_updated"] = True
                wm_stats["online_ppo_stats"] = ppo_stats
                logger.debug(
                    "Online PPO step=%d batch=%d pg=%.4f vf=%.4f kl=%.4f clip=%.2f grad=%.3f",
                    self.total_env_steps,
                    len(self._online_buf),
                    ppo_stats["policy_loss"],
                    ppo_stats["value_loss"],
                    ppo_stats["approx_kl"],
                    ppo_stats["clip_fraction"],
                    ppo_stats["grad_norm"],
                )
                self._online_buf.clear()

        return wm_stats

    def _run_online_ppo_step(self, last_obs: np.ndarray, last_done: bool) -> dict[str, float]:
        obs_arr = np.stack([b["obs"] for b in self._online_buf], axis=0)
        actions = (
            np.stack([b["omi_action"] for b in self._online_buf], axis=0)
            if self.is_continuous
            else np.array([b["omi_action"] for b in self._online_buf], dtype=np.int64)
        )
        log_probs = np.array([b["log_prob"] for b in self._online_buf], dtype=np.float32)
        values = np.array([b["value"] for b in self._online_buf], dtype=np.float32)
        rewards = np.array([b["reward"] for b in self._online_buf], dtype=np.float32)
        dones = np.array([b["done"] for b in self._online_buf], dtype=np.float32)

        with torch.no_grad():
            next_val = (
                0.0
                if last_done
                else float(
                    self.policy.get_value(
                        torch.as_tensor(last_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    ).item()
                )
            )
        return self.ppo_update(
            obs=obs_arr,
            actions=actions,
            old_log_probs=log_probs,
            values=values,
            rewards=rewards,
            dones=dones,
            next_value=next_val,
            epochs=2,
            minibatch_size=len(self._online_buf),
        )

    def ppo_update(
        self,
        *,
        obs: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        next_value: float,
        epochs: int | None = None,
        minibatch_size: int | None = None,
    ) -> dict[str, float]:
        """Standard clipped PPO + GAE update with stability diagnostics."""
        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 1.0 - float(dones[t])
            next_v = next_value if t == n - 1 else float(values[t + 1])
            delta = float(rewards[t]) + self.config.gamma * next_v * next_non_terminal - float(values[t])
            last_gae = delta + self.config.gamma * self.config.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values

        var_ret = float(np.var(returns))
        explained_var = (
            float(1.0 - np.var(returns - values) / var_ret) if var_ret > 1e-8 else 0.0
        )

        b_obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        b_actions = (
            torch.as_tensor(actions, dtype=torch.float32, device=self.device)
            if self.is_continuous
            else torch.as_tensor(actions, dtype=torch.long, device=self.device)
        )
        b_old_lp = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        b_adv = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        b_ret = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        if b_adv.numel() > 1:
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        n_epochs = epochs or self.config.update_epochs
        mb_size = min(n, minibatch_size or self.config.minibatch_size)

        pg_losses, v_losses, entropies = [], [], []
        approx_kls, clip_fracs, grad_norms = [], [], []
        for _ in range(n_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, mb_size):
                idx = perm[start : start + mb_size]
                _, new_lp, entropy, new_val = self.policy.get_action_and_value(b_obs[idx], b_actions[idx])
                log_ratio = new_lp - b_old_lp[idx]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.config.clip_eps).float().mean()

                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[idx]) ** 2).mean()
                ent = entropy.mean()

                loss = pg_loss + self.config.value_coef * v_loss - self.config.entropy_coef * ent
                if not torch.isfinite(loss):
                    logger.warning("Skipping non-finite PPO loss at step=%d", self.total_env_steps)
                    continue

                self.policy_opt.zero_grad()
                loss.backward()
                gn = float(nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm).item())
                self.policy_opt.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(ent.item()))
                approx_kls.append(float(approx_kl.item()))
                clip_fracs.append(float(clip_frac.item()))
                grad_norms.append(gn)

        stats = {
            "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "policy_entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "explained_variance": float(explained_var),
        }
        self.last_ppo_stats = {k: round(v, 5) for k, v in stats.items()}
        if stats["approx_kl"] > 0.15:
            logger.warning(
                "High PPO approx_kl=%.4f (clip_frac=%.2f, grad_norm=%.3f) at step=%d",
                stats["approx_kl"],
                stats["clip_fraction"],
                stats["grad_norm"],
                self.total_env_steps,
            )
        return stats

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "is_continuous": self.is_continuous,
            "config": self.config.to_dict(),
            "policy_state": self.policy.state_dict(),
            "world_model_state": self.world_model.state_dict(),
            "total_env_steps": self.total_env_steps,
            "metadata": metadata or {},
        }
        torch.save(payload, out)
        logger.info("Saved checkpoint %s (steps=%d)", out, self.total_env_steps)
        return out

    def load(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        if ckpt["obs_dim"] != self.obs_dim or ckpt["action_dim"] != self.action_dim or ckpt["is_continuous"] != self.is_continuous:
            raise ValueError(
                f"Checkpoint space mismatch: checkpoint is "
                f"(obs={ckpt['obs_dim']}, act={ckpt['action_dim']}, cont={ckpt['is_continuous']}), "
                f"env expects (obs={self.obs_dim}, act={self.action_dim}, cont={self.is_continuous})."
            )
        self.policy.load_state_dict(ckpt["policy_state"])
        self.world_model.load_state_dict(ckpt["world_model_state"])
        self.total_env_steps = int(ckpt.get("total_env_steps", 0))
        self.checkpoint_label = Path(path).name
        logger.info("Loaded checkpoint %s (steps=%d)", path, self.total_env_steps)
        return dict(ckpt.get("metadata", {}))

    def telemetry(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint_label,
            "total_steps": self.total_env_steps,
            "dynamics_surprise": round(self.last_dynamics_surprise, 4),
            "partner_surprise": round(self.last_partner_surprise, 4),
            "intrinsic_curiosity": round(self.last_intrinsic_reward, 4),
            "last_ppo": dict(self.last_ppo_stats),
        }
