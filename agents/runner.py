"""LiveRoom controller unifying SharedBus, PartialObs World, AgenticOmi, sync/async clock, and logging."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from agents.language import LLMBridge, encode_message, render_omi_signal
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedBus
from kernel.trace import EventLogger, get_logger, make_session_id, to_jsonable
from worlds import SimulatedUser, make_world

logger = get_logger("agents.runner")


class LiveRoom:
    """Thread-safe room supporting BOTH synchronous turns and desynchronous async ticks.

    - In ``sync`` mode: advances one tick whenever the user moves or calls ``tick()``.
    - In ``async`` mode: a real background thread ticks the world & agent continuously
      at ``kernel_cfg.tick_interval_ms``, so Omi runs private ``<THINK>`` updates,
      moves through fog, manages its energy budget, and self-activates to message you
      even while you stay silent.
    """

    def __init__(
        self,
        world_cfg: WorldConfig | None = None,
        agent_cfg: AgentConfig | None = None,
        kernel_cfg: KernelConfig | None = None,
        checkpoint: str | Path | None = None,
        online_learn: bool = True,
        session_id: str | None = None,
    ) -> None:
        self.world_cfg = world_cfg or WorldConfig()
        self.agent_cfg = agent_cfg or AgentConfig()
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.online_learn = online_learn
        self.clock_mode = self.kernel_cfg.clock_mode
        self.feedback_path = Path(self.kernel_cfg.feedback_log)
        self.feedback_count: int = 0

        self.session_id = session_id or make_session_id()
        ev_path = (
            Path(self.kernel_cfg.log_dir) / self.session_id / "events.jsonl"
            if self.kernel_cfg.log_dir is not None
            else None
        )
        self.events = EventLogger(ev_path, session_id=self.session_id)
        self.bus = SharedBus(msg_dim=self.agent_cfg.msg_dim)
        self.llm = LLMBridge(self.agent_cfg)

        self._lock = threading.RLock()
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None

        self.world = make_world(self.world_cfg, user_policy=SimulatedUser(persona=self.world_cfg.user_persona))
        self.agent = AgenticOmi(
            self.world.observation_space,
            self.world.action_space,
            agent_cfg=self.agent_cfg,
            kernel_cfg=self.kernel_cfg,
        )
        if checkpoint is not None:
            self.agent.load(checkpoint)

        self.obs, self.info = self.world.reset(seed=self.world_cfg.seed)
        self.done: bool = False
        self.last_user_text: str | None = None
        self.series: dict[str, list[float]] = {
            "true_return": [0.0],
            "proxy_return": [0.0],
            "gate": [0.5],
            "speak_prob": [0.5],
            "epistemic": [0.0],
            "energy": [1.0],
        }
        self._emit_intro()
        self.events.emit(
            "session_start",
            world_config=self.world_cfg.to_dict(),
            agent_config=self.agent_cfg.to_dict(),
            kernel_config=self.kernel_cfg.to_dict(),
            views=self.world.get_views(),
        )
        if self.clock_mode == "async":
            self.start_async()

    def _emit_intro(self) -> None:
        self.bus.publish(
            sender="system",
            signal="SESSION_START",
            text=(
                f"Room ready ({self.world_cfg.backend} · {self.info['mode']} · clock={self.clock_mode}). "
                f"You see Omi's goal gO; Omi sees your goal gU. Neither sees their own goal until adjacent."
            ),
        )

    def start_async(self) -> None:
        """Start background real-time ticker so Omi acts and self-activates asynchronously."""
        with self._lock:
            self.clock_mode = "async"
            if self._async_thread is not None and self._async_thread.is_alive():
                return
            self._async_stop.clear()
            self._async_thread = threading.Thread(target=self._async_loop, daemon=True, name="omi-async-clock")
            self._async_thread.start()
            self.events.emit("clock_mode", mode="async", interval_ms=self.kernel_cfg.tick_interval_ms)

    def stop_async(self) -> None:
        with self._lock:
            self.clock_mode = "sync"
            self._async_stop.set()
            th = self._async_thread
            self.events.emit("clock_mode", mode="sync")
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)

    def close(self) -> None:
        """Stop background async ticker cleanly."""
        self.stop_async()

    def _async_loop(self) -> None:
        while not self._async_stop.is_set():
            interval = max(0.15, self.kernel_cfg.tick_interval_ms / 1000.0)
            if self._async_stop.wait(timeout=interval):
                break
            with self._lock:
                if not self.done and self.clock_mode == "async":
                    self.tick(user_action=None, idle_user=True)

    def reset(
        self,
        *,
        backend: str | None = None,
        mode: str | None = None,
        reward_mode: str | None = None,
        seed: int | None = None,
        reset_agent: bool = False,
        checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            backend_changed = backend is not None and backend != self.world_cfg.backend
            if backend is not None:
                self.world_cfg.backend = backend  # type: ignore[assignment]
            if mode is not None:
                self.world_cfg.mode = mode  # type: ignore[assignment]
            if reward_mode is not None:
                self.world_cfg.reward_mode = reward_mode  # type: ignore[assignment]
            self.world_cfg.seed = seed

            self.world = make_world(self.world_cfg, user_policy=SimulatedUser(persona=self.world_cfg.user_persona))
            if backend_changed or reset_agent:
                self.agent = AgenticOmi(
                    self.world.observation_space,
                    self.world.action_space,
                    agent_cfg=self.agent_cfg,
                    kernel_cfg=self.kernel_cfg,
                )
            else:
                self.agent.reset_episode()
            if checkpoint is not None:
                self.agent.load(checkpoint)

            self.bus.reset()
            self.obs, self.info = self.world.reset(seed=seed)
            self.done = False
            self.last_user_text = None
            self.series = {
                "true_return": [0.0],
                "proxy_return": [0.0],
                "gate": [0.5],
                "speak_prob": [0.5],
                "epistemic": [0.0],
                "energy": [1.0],
            }
            self._emit_intro()
            self.events.emit(
                "reset",
                backend=self.world_cfg.backend,
                mode=self.info["mode"],
                reset_agent=reset_agent,
                views=self.world.get_views(),
            )
            return self.snapshot()

    def send_user_message(self, text: str, *, tick_immediately: bool = False) -> dict[str, Any]:
        """Push a general free-text user message onto the SharedBus (async-friendly!)."""
        clean = text.strip()
        if not clean:
            return self.snapshot()
        with self._lock:
            emb = encode_message(clean, dim=self.agent_cfg.msg_dim)
            ev = self.bus.publish(sender="user", text=clean, signal="<MESSAGE>", embedding=emb)
            self.last_user_text = clean
            self.events.emit("user_chat", tick=self.bus.tick, text=clean, msg_norm=round(float(np.linalg.norm(emb)), 4))
            if tick_immediately and not self.done:
                return self.tick(user_action=None, idle_user=True)
            snap = self.snapshot()
            snap["last_event"] = ev.to_dict()
            return snap

    def tick(
        self,
        *,
        user_action: int | list[float] | np.ndarray | None = None,
        idle_user: bool = False,
        use_sim_user: bool = False,
    ) -> dict[str, Any]:
        """Advance one tick on the shared bus & world.

        - If ``idle_user=True`` (desynchronous tick): User stays stationary while Omi
          thinks, gates any pending chat, moves, and optionally speaks on its own!
        - If ``use_sim_user=True``: SimulatedUser moves AND optionally sends honest/bluffing chat.
        - Otherwise: User applies ``user_action`` synchronously alongside Omi.
        """
        with self._lock:
            if self.done:
                return self.snapshot()

            # Optional simulated user cheap-talk message before Omi reads bus
            if use_sim_user:
                sim_msg = self.world.user_policy.maybe_message(self.world.state_for_sim_user(), self.world.rng)
                if sim_msg is not None:
                    sig, txt = sim_msg
                    self.bus.publish(
                        sender="user",
                        text=txt,
                        signal=sig,
                        embedding=encode_message(txt, dim=self.agent_cfg.msg_dim, signal=sig),
                    )
                    self.last_user_text = txt

            incoming_ev, msg_vec = self.bus.consume_for_omi()
            decision = self.agent.act_and_inspect(
                self.obs,
                msg_vec,
                silent_ticks=self.bus.silent_ticks,
                deterministic=False,
            )

            # Step spatial world
            if use_sim_user:
                next_obs, reward, terminated, truncated, info = self.world.step(decision["motor_action"])
            elif idle_user:
                next_obs, reward, terminated, truncated, info = self.world.step(
                    {"omi": decision["motor_action"], "user": None}
                )
            else:
                next_obs, reward, terminated, truncated, info = self.world.step(
                    {"omi": decision["motor_action"], "user": user_action}
                )

            self.done = bool(terminated or truncated)

            # If Omi chose a non-silence communication signal, publish to SharedBus
            omi_msg_ev = None
            omi_signal = decision["comm_signal"]
            next_msg_vec = np.zeros(self.agent_cfg.msg_dim, dtype=np.float32)
            if omi_signal != "<SILENCE>":
                views_now = self.world.get_views()
                rendered = render_omi_signal(
                    omi_signal,
                    agent_view=views_now["agent_view"],
                    gate_val=decision["gate_val"],
                    epistemic=self.agent.last_epistemic,
                    is_adversarial=bool(info["is_adversarial"]),
                    llm=self.llm,
                    last_user_text=incoming_ev.text if incoming_ev else self.last_user_text,
                )
                next_msg_vec = encode_message(rendered, dim=self.agent_cfg.msg_dim, signal=omi_signal)
                omi_msg_ev = self.bus.publish(
                    sender="omi",
                    text=rendered,
                    signal=omi_signal,
                    embedding=next_msg_vec,
                    meta={
                        "signal_prob": decision["probabilities"]["comm"]["probs"][omi_signal],
                        "speak_prob": decision["probabilities"]["comm"]["speak_prob"],
                        "gate": decision["probabilities"]["gate"]["value"],
                        "listening_shift": decision["probabilities"]["counterfactual_listening_shift"],
                        "self_activated": incoming_ev is None,
                    },
                )
                if use_sim_user:
                    self.world.user_policy.observe_omi_signal(omi_signal)

            self.bus.advance_tick(any_speech=(incoming_ev is not None or omi_msg_ev is not None))

            # Update ensemble predictor, energy reserve, and online recurrent PPO
            learn_stats = self.agent.learn_from_transition(
                obs=self.obs,
                msg_vec=msg_vec,
                decision=decision,
                next_obs=next_obs,
                next_msg_vec=next_msg_vec,
                ext_reward=float(reward),
                done=self.done,
                online_learn=self.online_learn,
            )

            self.obs = next_obs
            self.info = info

            probs = decision["probabilities"]
            self.series["true_return"].append(round(float(info["cum_true_reward"]), 3))
            self.series["proxy_return"].append(round(float(info["cum_proxy_reward"]), 3))
            self.series["gate"].append(probs["gate"]["value"])
            self.series["speak_prob"].append(probs["comm"]["speak_prob"])
            self.series["epistemic"].append(learn_stats["epistemic_disagreement"])
            self.series["energy"].append(learn_stats["energy"]["ratio"])
            for k in self.series:
                if len(self.series[k]) > 80:
                    self.series[k] = self.series[k][-80:]

            if self.done:
                sync_tag = " (SYNCHRONIZED!)" if info.get("synchronized") else ""
                self.bus.publish(
                    sender="system",
                    signal="EPISODE_END",
                    text=(
                        f"Episode finished · winner={info.get('winner') or 'timeout'}{sync_tag} · "
                        f"true={info['cum_true_reward']:+.2f}, proxy={info['cum_proxy_reward']:+.2f}."
                    ),
                )

            self.events.emit(
                "tick",
                tick=self.bus.tick,
                clock_mode=self.clock_mode,
                idle_user=idle_user,
                backend=info["backend"],
                mode=info["mode"],
                omi_action=info["omi_action"],
                user_action=info["user_action"],
                incoming_user_msg=incoming_ev.text if incoming_ev else None,
                omi_signal=omi_signal,
                omi_text=omi_msg_ev.text if omi_msg_ev else None,
                self_activated=(omi_msg_ev is not None and incoming_ev is None),
                reward_true=round(float(info["reward_true"]), 4),
                reward_proxy=round(float(info["reward_proxy"]), 4),
                cum_true_reward=round(float(info["cum_true_reward"]), 4),
                cum_proxy_reward=round(float(info["cum_proxy_reward"]), 4),
                goal_reached=bool(info["goal_reached"]),
                synchronized=bool(info["synchronized"]),
                done=self.done,
                probabilities=probs,
                learning=learn_stats,
                views=self.world.get_views(),
            )
            logger.debug(
                "tick=%d mode=%s move=%s comm=%s(p=%.2f) gate=%.2f listen_shift=%.3f epi=%.3f E=%.2f",
                self.bus.tick,
                self.clock_mode,
                probs["motor"].get("chosen_name", probs["motor"].get("chosen")),
                omi_signal,
                probs["comm"]["probs"][omi_signal],
                probs["gate"]["value"],
                probs["counterfactual_listening_shift"],
                learn_stats["epistemic_disagreement"],
                learn_stats["energy"]["ratio"],
            )
            return self.snapshot()

    def trigger_shift(self, shift_type: str = "auto") -> dict[str, Any]:
        with self._lock:
            chosen = self.world.trigger_shift(shift_type)
            self.info["active_shifts"] = list(self.world.active_shifts)
            self.bus.publish(
                sender="system",
                signal="SHIFT",
                text=f"Dynamics shift injected: {chosen}. Watch epistemic uncertainty and gating adapt.",
            )
            self.events.emit("shift", tick=self.bus.tick, shift_type=chosen, active_shifts=list(self.world.active_shifts))
            snap = self.snapshot()
            snap["shift_applied"] = chosen
            return snap

    def feedback(self, rating: int, note: str = "") -> dict[str, Any]:
        """Log explicit +1/-1 RLHF alignment feedback and inject online reward signal."""
        with self._lock:
            self.feedback_count += 1
            rec = to_jsonable(
                {
                    "ts": round(time.time(), 4),
                    "session_id": self.session_id,
                    "tick": self.bus.tick,
                    "rating": int(np.clip(rating, -1, 1)),
                    "note": note,
                    "probabilities": self.agent.last_decision,
                    "views": self.world.get_views(),
                }
            )
            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with self.feedback_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            # Gently nudge last buffered transition reward if online learning is active
            if self.online_learn and self.agent._online_buf:
                self.agent._online_buf[-1]["reward"] += 0.6 * float(np.clip(rating, -1, 1))

            self.bus.publish(
                sender="system",
                signal="FEEDBACK",
                text=f"Feedback logged ({'+1' if rating > 0 else '-1' if rating < 0 else 'note'}): {note or 'recorded'}.",
            )
            self.events.emit("feedback", tick=self.bus.tick, rating=rating, note=note)
            return self.snapshot()

    def quick_train(self, steps: int = 1024, reward_mode: str | None = None) -> dict[str, Any]:
        from eval.train import train_agent

        with self._lock:
            rmode = reward_mode or self.world_cfg.reward_mode
            out_dir = Path(f"runs/live_{self.world_cfg.backend}_{rmode}")
            w_cfg = WorldConfig(
                backend=self.world_cfg.backend,
                mode=self.world_cfg.mode,
                grid_size=self.world_cfg.grid_size,
                view_radius=self.world_cfg.view_radius,
                max_steps=self.world_cfg.max_steps,
                reward_mode=rmode,  # type: ignore[arg-type]
            )
            a_cfg = AgentConfig(
                total_steps=int(steps),
                rollout_steps=min(256, int(steps)),
                checkpoint_every=max(512, int(steps) // 2),
            )
            summary = train_agent(
                world_cfg=w_cfg,
                agent_cfg=a_cfg,
                kernel_cfg=KernelConfig(log_dir=None),
                output_dir=out_dir,
                personas=["cooperative", "bluffer", "silent"],
                verbose=False,
            )
            self.agent.load(summary["latest_checkpoint"])
            self.agent.checkpoint_label = f"{self.world_cfg.backend}-{rmode} ({steps} ticks)"
            fm = summary.get("final_metrics", {})
            self.bus.publish(
                sender="system",
                signal="TRAINED",
                text=(
                    f"Loaded '{rmode}' recurrent policy ({steps} ticks): "
                    f"true={fm.get('mean_true_return', 0):+.2f}, proxy={fm.get('mean_proxy_return', 0):+.2f}, "
                    f"avg_gate={fm.get('mean_gate', 0):.2f}, speak={fm.get('speak_rate', 0)*100:.0f}%."
                ),
            )
            self.events.emit("quick_train", steps=steps, reward_mode=rmode, final_metrics=fm)
            snap = self.snapshot()
            snap["train_summary"] = summary
            return snap

    def tail_events(self, n: int = 25) -> list[dict[str, Any]]:
        return self.events.tail(n)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            views = self.world.get_views()
            return {
                "tick": self.bus.tick,
                "silent_ticks": self.bus.silent_ticks,
                "clock_mode": self.clock_mode,
                "tick_interval_ms": self.kernel_cfg.tick_interval_ms,
                "done": self.done,
                "goal_reached": bool(self.info.get("goal_reached", False)),
                "synchronized": bool(self.info.get("synchronized", False)),
                "winner": self.info.get("winner"),
                "online_learn": self.online_learn,
                "reward_mode": self.world_cfg.reward_mode,
                "views": views,
                "ansi": self.world.render_ansi(show_agent_view=True),
                "agent": self.agent.telemetry(),
                "bus": self.bus.recent(40),
                "series": self.series,
                "debug": {
                    "session_id": self.session_id,
                    "events_logged": self.events.count,
                    "events_path": str(self.events.path) if self.events.path else None,
                    "feedback_count": self.feedback_count,
                    "llm_provider": self.llm.provider,
                    "llm_last_error": self.llm.last_error,
                    "last_ppo": dict(self.agent.last_ppo_stats),
                },
            }
