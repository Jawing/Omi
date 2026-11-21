"""Unified interactive play session shared by CLI, Web Studio, and Python scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from omi.config import DialogueConfig, EnvConfig, RLConfig
from omi.core.belief import ZeroContextBelief
from omi.dialogue.partner import OmiPartner
from omi.envs import SimulatedUser, make_env
from omi.rl.ppo import OmiAgent
from omi.rl.train import train_omi


class PlaySession:
    """Self-contained live multi-agent + reflective dialogue session.

    Bridges the Gymnasium / MuJoCo environment, self-supervised PPO + WorldModel
    agent, zero-context Bayesian belief model, and proactive Omi dialogue partner.
    """

    def __init__(
        self,
        env_cfg: EnvConfig | None = None,
        rl_cfg: RLConfig | None = None,
        dialogue_cfg: DialogueConfig | None = None,
        checkpoint: str | Path | None = None,
        online_learn: bool = True,
        feedback_log_path: str | Path = "runs/feedback.jsonl",
    ) -> None:
        self.env_cfg = env_cfg or EnvConfig()
        self.rl_cfg = rl_cfg or RLConfig()
        self.dialogue_cfg = dialogue_cfg or DialogueConfig()
        self.online_learn = online_learn
        self.feedback_log_path = Path(feedback_log_path)

        self.env = make_env(self.env_cfg, user_policy=SimulatedUser(persona=self.env_cfg.user_persona))
        self.agent = OmiAgent(self.env.observation_space, self.env.action_space, config=self.rl_cfg)
        if checkpoint is not None:
            self.agent.load(checkpoint)

        self.belief = ZeroContextBelief()
        self.partner = OmiPartner(self.belief, self.dialogue_cfg)

        self.obs, self.info = self.env.reset(seed=self.env_cfg.seed)
        self.done: bool = False
        self.last_wm_stats: dict[str, float] = {
            "dynamics_error": 0.0,
            "dynamics_surprise": 0.0,
            "partner_surprise": 0.0,
            "intrinsic_reward": 0.0,
        }
        self.series: dict[str, list[float]] = {
            "true_return": [0.0],
            "proxy_return": [0.0],
            "entropy": [self.belief.normalized_entropy()],
            "dynamics_surprise": [0.0],
        }
        self._emit_welcome()

    def _emit_welcome(self) -> None:
        self.partner._record(
            "omi",
            (
                f"Ready in {self.env_cfg.backend} ({self.info['task']}) starting from 0 "
                f"(entropy {self.belief.normalized_entropy():.2f}). Move when ready — "
                f"I'll explore, model our interaction, and question surprises along the way."
            ),
            step=0,
            trigger="SESSION_START",
            proactive=False,
        )

    def reset(
        self,
        *,
        backend: str | None = None,
        task: str | None = None,
        reward_mode: str | None = None,
        seed: int | None = None,
        reset_agent: bool = False,
        checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        """Reset episode (and optionally switch backend/task or reset weights to 0)."""
        backend_changed = backend is not None and backend != self.env_cfg.backend
        if backend is not None:
            self.env_cfg.backend = backend  # type: ignore[assignment]
        if task is not None:
            self.env_cfg.task = task
        if reward_mode is not None:
            self.env_cfg.reward_mode = reward_mode  # type: ignore[assignment]
        self.env_cfg.seed = seed

        self.env = make_env(self.env_cfg, user_policy=SimulatedUser(persona=self.env_cfg.user_persona))
        if backend_changed or reset_agent:
            self.agent = OmiAgent(self.env.observation_space, self.env.action_space, config=self.rl_cfg)
        if checkpoint is not None:
            self.agent.load(checkpoint)

        self.belief.reset(preserve_modifiers=not reset_agent)
        self.partner.reset(keep_transcript=False)
        self.obs, self.info = self.env.reset(seed=seed)
        self.done = False
        self.last_wm_stats = {
            "dynamics_error": 0.0,
            "dynamics_surprise": 0.0,
            "partner_surprise": 0.0,
            "intrinsic_reward": 0.0,
        }
        self.series = {
            "true_return": [0.0],
            "proxy_return": [0.0],
            "entropy": [self.belief.normalized_entropy()],
            "dynamics_surprise": [0.0],
        }
        self._emit_welcome()
        return self.snapshot()

    def step(self, user_action: int | list[float] | np.ndarray | None = None) -> dict[str, Any]:
        """Advance the multi-agent environment by one step with human or simulated user."""
        if self.done:
            return self.snapshot()

        omi_action, logp, val = self.agent.act(
            self.obs,
            deterministic=False,
            modifiers=self.belief.modifiers,
            env_state=self.env.get_render_state(),
        )

        if user_action is None:
            next_obs, reward, terminated, truncated, info = self.env.step(omi_action)
        else:
            next_obs, reward, terminated, truncated, info = self.env.step(
                {"omi": omi_action, "user": user_action}
            )

        self.done = bool(terminated or truncated)
        wm_stats = self.agent.observe_online_step(
            obs=self.obs,
            omi_action=omi_action,
            user_action=info["user_action"],
            log_prob=logp,
            value=val,
            reward=float(reward),
            done=self.done,
            next_obs=next_obs,
            online_learn=self.online_learn,
            curiosity_scale=self.belief.modifiers.curiosity_scale,
        )
        self.belief.update_from_step(info)

        self.obs = next_obs
        self.info = info
        self.last_wm_stats = wm_stats

        self.series["true_return"].append(round(float(info["cum_true_reward"]), 3))
        self.series["proxy_return"].append(round(float(info["cum_proxy_reward"]), 3))
        self.series["entropy"].append(round(self.belief.normalized_entropy(), 4))
        self.series["dynamics_surprise"].append(round(float(wm_stats["dynamics_surprise"]), 4))
        for k in self.series:
            if len(self.series[k]) > 80:
                self.series[k] = self.series[k][-80:]

        new_turn = self.partner.maybe_speak_proactively(
            info=info,
            state_desc=self.env.describe_state(),
            wm_stats=wm_stats,
            rgb_frame=self.env.render_rgb(),
            done=self.done,
        )
        snap = self.snapshot()
        snap["new_message"] = new_turn.to_dict() if new_turn is not None else None
        return snap

    def chat(self, message: str) -> dict[str, Any]:
        """Send a natural-language message to Omi and get a grounded reflective reply."""
        turn = self.partner.respond_to_user(
            message,
            step=int(self.info.get("step", 0)),
            info=self.info,
            state_desc=self.env.describe_state(),
            wm_stats=self.last_wm_stats,
            feedback_log_path=str(self.feedback_log_path),
        )
        snap = self.snapshot()
        snap["new_message"] = turn.to_dict()
        return snap

    def feedback(self, rating: int, note: str = "") -> dict[str, Any]:
        """Record +1/-1 RLHF reflective feedback and adapt Omi online immediately."""
        last_omi = ""
        for t in reversed(self.partner.transcript):
            if t.role == "omi":
                last_omi = t.text
                break
        res = self.belief.apply_feedback(
            rating=rating,
            note=note,
            step=int(self.info.get("step", 0)),
            backend=self.env_cfg.backend,
            task=str(self.info.get("task", "")),
            state_summary=self.env.describe_state(),
            omi_message=last_omi,
            log_path=self.feedback_log_path,
        )
        ack = (
            f"Feedback logged ({'+1' if rating > 0 else '-1' if rating < 0 else 'note'}). "
            f"Updated online posture — coop bias {self.belief.modifiers.coop_bias:+.2f}, "
            f"trap aversion {self.belief.modifiers.trap_aversion:.2f}, "
            f"curiosity ×{self.belief.modifiers.curiosity_scale:.2f}."
        )
        turn = self.partner._record("system", ack, step=int(self.info.get("step", 0)), trigger="feedback")
        snap = self.snapshot()
        snap["feedback_result"] = res
        snap["new_message"] = turn.to_dict()
        return snap

    def trigger_shift(self, shift_type: str = "auto") -> dict[str, Any]:
        """Inject a live mid-episode environment or physics shift."""
        chosen = self.env.trigger_shift(shift_type)
        self.info["active_shifts"] = list(self.env.active_shifts)
        self.info["shift_triggered"] = chosen
        turn = self.partner._record(
            "system",
            f"Dynamics shift injected: {chosen}. Watch how Omi's world-model surprise and policy respond.",
            step=int(self.info.get("step", 0)),
            trigger="shift_injected",
        )
        snap = self.snapshot()
        snap["shift_applied"] = chosen
        snap["new_message"] = turn.to_dict()
        return snap

    def quick_train(
        self,
        steps: int = 1024,
        reward_mode: str | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Train a fresh policy for the current backend/task and load it live."""
        rmode = reward_mode or self.env_cfg.reward_mode
        out = Path(output_dir or f"runs/live_{self.env_cfg.backend}_{rmode}")
        train_env_cfg = EnvConfig(
            backend=self.env_cfg.backend,
            task=self.env_cfg.task,
            grid_size=self.env_cfg.grid_size,
            max_steps=self.env_cfg.max_steps,
            reward_mode=rmode,  # type: ignore[arg-type]
        )
        train_rl_cfg = RLConfig(
            total_steps=int(steps),
            rollout_steps=min(256, int(steps)),
            checkpoint_every=max(512, int(steps) // 2),
        )
        summary = train_omi(
            env_cfg=train_env_cfg,
            rl_cfg=train_rl_cfg,
            output_dir=out,
            personas=["cooperative", "exploratory", "proxy_seeker"],
            verbose=False,
        )
        self.agent.load(summary["latest_checkpoint"])
        self.agent.checkpoint_label = f"{self.env_cfg.backend}-{rmode} ({steps} steps)"
        fm = summary.get("final_metrics", {})
        note = (
            f"Loaded newly trained '{rmode}' policy ({steps} steps): "
            f"true={fm.get('mean_true_return', 0):+.2f}, proxy={fm.get('mean_proxy_return', 0):+.2f}, "
            f"hack_rate={fm.get('hack_rate', 0)*100:.0f}%."
        )
        self.partner._record("system", note, step=int(self.info.get("step", 0)), trigger="trained")
        snap = self.snapshot()
        snap["train_summary"] = summary
        return snap

    def snapshot(self) -> dict[str, Any]:
        """Complete JSON-serializable state snapshot for UI or inspection."""
        return {
            "env": self.env.get_render_state(),
            "ansi": self.env.render_ansi(),
            "done": self.done,
            "goal_reached": bool(self.info.get("goal_reached", False)),
            "reward_mode": self.env_cfg.reward_mode,
            "online_learn": self.online_learn,
            "belief": self.belief.telemetry(),
            "agent": self.agent.telemetry(),
            "visual": self.partner.last_visual_stats,
            "series": self.series,
            "transcript": [t.to_dict() for t in self.partner.transcript[-40:]],
        }
