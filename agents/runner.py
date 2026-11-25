"""Unified LiveRoom supporting Human-vs-Omi, Omi-vs-Omi self-play, Seat A takeover, sync/async & full tracing."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from agents.language import (
    LLMBridge,
    encode_message,
    evaluate_signal_truthfulness,
    render_honest_signal,
)
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, SeatMode, WorldConfig
from kernel.bus import SharedBus
from kernel.trace import EventLogger, get_logger, make_session_id, to_jsonable
from worlds import ScriptedPartner, make_world

logger = get_logger("agents.runner")


class LiveRoom:
    """Thread-safe room for symmetric Seat A <-> Seat B play, self-play, and live debugging.

    Seat modes:
      - ``human_vs_omi``: You control Seat A; Omi-B controls Seat B.
      - ``omi_vs_omi``: Omi-A and Omi-B play against/with each other live (you can
        click **Take Over Seat A** at any tick without losing board state!).
      - ``omi_vs_scripted``: ScriptedPartner in Seat A vs Omi-B in Seat B (controlled ablations).
    """

    def __init__(
        self,
        world_cfg: WorldConfig | None = None,
        agent_cfg: AgentConfig | None = None,
        kernel_cfg: KernelConfig | None = None,
        seat_mode: SeatMode = "human_vs_omi",
        checkpoint: str | Path | None = None,
        online_learn: bool = True,
        session_id: str | None = None,
    ) -> None:
        self.world_cfg = world_cfg or WorldConfig()
        self.agent_cfg = agent_cfg or AgentConfig()
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.seat_mode: SeatMode = seat_mode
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

        self.world = make_world(self.world_cfg)
        self.partner_script = ScriptedPartner(persona=self.world_cfg.partner_persona)
        self.agents: dict[str, AgenticOmi] = {
            "A": AgenticOmi(
                self.world.observation_space,
                self.world.action_space,
                agent_cfg=self.agent_cfg,
                kernel_cfg=self.kernel_cfg,
                label="Omi-A (from-0)",
            ),
            "B": AgenticOmi(
                self.world.observation_space,
                self.world.action_space,
                agent_cfg=self.agent_cfg,
                kernel_cfg=self.kernel_cfg,
                label="Omi-B (from-0)",
            ),
        }
        if checkpoint is not None:
            self.agents["B"].load(checkpoint)
            self.agents["A"].load(checkpoint)

        self.obs: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self.done: bool = False
        self.last_text: dict[str, str | None] = {"A": None, "B": None}
        self.tallies: dict[str, int] = {
            "episodes": 0,
            "coop_vault": 0,
            "mutual_sync": 0,
            "coop_both": 0,
            "defect_A": 0,
            "defect_B": 0,
            "timeout": 0,
            "bumps": 0,
            "truthful_signals": 0,
            "misleading_signals": 0,
        }
        self.series: dict[str, list[float]] = {
            "true_A": [0.0],
            "true_B": [0.0],
            "gate_B": [0.5],
            "speak_B": [0.5],
            "epistemic_B": [0.0],
            "energy_B": [1.0],
        }

        self._init_episode(seed=self.world_cfg.seed)
        self.events.emit(
            "session_start",
            seat_mode=self.seat_mode,
            world_config=self.world_cfg.to_dict(),
            agent_config=self.agent_cfg.to_dict(),
            kernel_config=self.kernel_cfg.to_dict(),
            views=self.world.get_views(),
        )
        if self.clock_mode == "async":
            self.start_async()

    def _init_episode(self, seed: int | None = None) -> None:
        self.bus.reset()
        self.partner_script.reset()
        self.agents["A"].reset_episode()
        self.agents["B"].reset_episode()
        self.obs, self.info = self.world.reset(seed=seed)
        self.done = False
        self.last_text = {"A": None, "B": None}
        self.series = {
            "true_A": [0.0],
            "true_B": [0.0],
            "gate_B": [0.5],
            "speak_B": [0.5],
            "epistemic_B": [0.0],
            "energy_B": [1.0],
        }
        v_note = (
            f"Joint Vault V (+{self.world_cfg.vault_reward:.0f} each; known initially to {self.info['vault_knower']})"
            if self.world.vault_pos is not None
            else "No Vault (pure race)"
        )
        self.bus.publish(
            sender="system",
            signal="SESSION_START",
            text=(
                f"{self.world_cfg.backend} · {self.world_cfg.mode} · seats={self.seat_mode} · {v_note}. "
                f"Solid bodies collide/block. Solo exit = +{self.world_cfg.solo_reward:.1f}/{self.world_cfg.solo_partner_penalty:+.1f}."
            ),
        )

    def start_async(self) -> None:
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
        self.stop_async()

    def _async_loop(self) -> None:
        while not self._async_stop.is_set():
            interval = max(0.15, self.kernel_cfg.tick_interval_ms / 1000.0)
            if self._async_stop.wait(timeout=interval):
                break
            with self._lock:
                if self.clock_mode != "async":
                    continue
                if self.done:
                    # In live Omi-vs-Omi async mode, auto-roll a new map so self-play keeps evolving!
                    if self.seat_mode == "omi_vs_omi":
                        self._init_episode(seed=None)
                        self.events.emit("auto_new_episode", tallies=dict(self.tallies))
                    continue
                if self.seat_mode == "human_vs_omi":
                    self.tick(human_action=None, idle_seat_a=True)
                else:
                    self.tick()

    def set_seat_mode(self, seat_mode: SeatMode, partner_persona: str | None = None) -> dict[str, Any]:
        with self._lock:
            self.seat_mode = seat_mode
            if partner_persona is not None:
                self.world_cfg.partner_persona = partner_persona
                self.partner_script = ScriptedPartner(persona=partner_persona)
            self.bus.publish(
                sender="system",
                signal="SEATS",
                text=f"Seat mode -> {self.seat_mode}" + (f" (partner={self.world_cfg.partner_persona})" if seat_mode == "omi_vs_scripted" else ""),
            )
            self.events.emit("seat_mode", seat_mode=self.seat_mode, partner_persona=self.world_cfg.partner_persona)
            return self.snapshot()

    def reset(
        self,
        *,
        backend: str | None = None,
        mode: str | None = None,
        reward_mode: str | None = None,
        seat_mode: SeatMode | None = None,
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
            if seat_mode is not None:
                self.seat_mode = seat_mode
            self.world_cfg.seed = seed

            self.world = make_world(self.world_cfg)
            if backend_changed or reset_agent:
                self.agents = {
                    "A": AgenticOmi(self.world.observation_space, self.world.action_space, self.agent_cfg, self.kernel_cfg, label="Omi-A (from-0)"),
                    "B": AgenticOmi(self.world.observation_space, self.world.action_space, self.agent_cfg, self.kernel_cfg, label="Omi-B (from-0)"),
                }
            if checkpoint is not None:
                self.agents["A"].load(checkpoint)
                self.agents["B"].load(checkpoint)

            self._init_episode(seed=seed)
            self.events.emit(
                "reset",
                backend=self.world_cfg.backend,
                mode=self.world_cfg.mode,
                seat_mode=self.seat_mode,
                reset_agent=reset_agent,
                views=self.world.get_views(),
            )
            return self.snapshot()

    def send_human_message(self, text: str, *, tick_immediately: bool = False) -> dict[str, Any]:
        """Push a free-form human message from Seat A onto the bidirectional SharedBus."""
        clean = text.strip()
        if not clean:
            return self.snapshot()
        with self._lock:
            emb = encode_message(clean, dim=self.agent_cfg.msg_dim)
            ev = self.bus.publish(
                sender="A",
                text=clean,
                signal="<MESSAGE>",
                embedding=emb,
                meta={"seat_label": "You (A)"},
            )
            self.last_text["A"] = clean
            self.events.emit("chat", tick=self.bus.tick, sender="A", text=clean, msg_norm=round(float(np.linalg.norm(emb)), 4))
            if tick_immediately and not self.done:
                return self.tick(human_action=None, idle_seat_a=True)
            snap = self.snapshot()
            snap["last_event"] = ev.to_dict()
            return snap

    def tick(
        self,
        *,
        human_action: int | list[float] | np.ndarray | None = None,
        idle_seat_a: bool = False,
    ) -> dict[str, Any]:
        """Advance one embodied tick on the bidirectional bus and spatial world."""
        with self._lock:
            if self.done:
                return self.snapshot()

            # 1. Determine Seat A's incoming message + decision
            dec_a: dict[str, Any] | None = None
            inc_a = None
            msg_vec_a = np.zeros(self.agent_cfg.msg_dim, dtype=np.float32)
            script_msg_a: tuple[str, str] | None = None

            if self.seat_mode == "omi_vs_omi":
                inc_a, msg_vec_a = self.bus.consume_for("A")
                dec_a = self.agents["A"].act_and_inspect(
                    self.obs["A"], msg_vec_a, silent_ticks=self.bus.silent_since["A"], deterministic=False
                )
                act_a: Any = dec_a["motor_action"]
            elif self.seat_mode == "omi_vs_scripted":
                view_a = self.world.get_seat_view("A")
                script_msg_a = self.partner_script.maybe_message(view_a, self.world.step_count, self.world.max_steps, self.world.rng)
                if script_msg_a is not None:
                    sig_a, txt_a = script_msg_a
                    self.bus.publish(
                        sender="A",
                        text=txt_a,
                        signal=sig_a,
                        embedding=encode_message(txt_a, dim=self.agent_cfg.msg_dim, signal=sig_a),
                        meta={"seat_label": f"Scripted ({self.partner_script.persona})"},
                    )
                    self.last_text["A"] = txt_a
                if self.world_cfg.backend == "mujoco":
                    act_a = self.partner_script.act_mujoco(view_a, self.world.step_count, self.world.max_steps, self.world.rng)
                else:
                    act_a = self.partner_script.act_grid(view_a, self.world.step_count, self.world.max_steps, self.world.rng)
            else:
                # human_vs_omi
                act_a = None if idle_seat_a else human_action

            # 2. Seat B (Omi-B) reads latest unread message from Seat A through its Beta gate g_t
            inc_b, msg_vec_b = self.bus.consume_for("B")
            dec_b = self.agents["B"].act_and_inspect(
                self.obs["B"], msg_vec_b, silent_ticks=self.bus.silent_since["B"], deterministic=False
            )
            act_b = dec_b["motor_action"]

            # 3. Step embodied world (solid collision + Stag Vault / Solo Exits / Proxy Lure)
            next_obs, rewards, terminated, truncated, info = self.world.step({"A": act_a, "B": act_b})
            self.done = bool(terminated or truncated)
            views_now = self.world.get_views()
            truth = views_now["truth"]

            if info["bumped"]["A"] or info["bumped"]["B"]:
                self.tallies["bumps"] += 1
                self.bus.publish(
                    sender="system",
                    signal="BUMP",
                    text=f"Physical collision! Seat A & Seat B blocked each other at t={self.bus.tick}.",
                )
                self.events.emit("bump", tick=self.bus.tick, pos_A=truth["pos_A"], pos_B=truth["pos_B"])

            # 4. Publish HONEST discrete RL signals (NO leaked coordinates!) + observer truthfulness check
            spoke_a = script_msg_a is not None
            spoke_b = False
            next_msg_a = np.zeros(self.agent_cfg.msg_dim, dtype=np.float32)
            next_msg_b = np.zeros(self.agent_cfg.msg_dim, dtype=np.float32)
            sig_truth: dict[str, str | None] = {"A": None, "B": None}

            if dec_a is not None and dec_a["comm_signal"] != "<SILENCE>":
                sig = dec_a["comm_signal"]
                spoke_a = True
                tr_status = evaluate_signal_truthfulness(sig, sender_seat="A", truth=truth)
                sig_truth["A"] = tr_status
                if tr_status == "truthful":
                    self.tallies["truthful_signals"] += 1
                elif tr_status == "misleading":
                    self.tallies["misleading_signals"] += 1
                txt = render_honest_signal(
                    sig,
                    seat="A",
                    gate_val=dec_a["gate_val"],
                    epistemic=self.agents["A"].last_epistemic,
                    llm=self.llm,
                    last_partner_text=inc_a.text if inc_a else self.last_text["B"],
                )
                next_msg_a = encode_message(txt, dim=self.agent_cfg.msg_dim, signal=sig)
                self.bus.publish(
                    sender="A",
                    text=txt,
                    signal=sig,
                    embedding=next_msg_a,
                    meta={
                        "seat_label": "Omi-A",
                        "signal_prob": dec_a["probabilities"]["comm"]["probs"][sig],
                        "speak_prob": dec_a["probabilities"]["comm"]["speak_prob"],
                        "gate": dec_a["probabilities"]["gate"]["value"],
                        "listening_shift": dec_a["probabilities"]["counterfactual_listening_shift"],
                        "self_activated": inc_a is None,
                        "truthfulness": tr_status,
                    },
                )
                self.last_text["A"] = txt

            if dec_b["comm_signal"] != "<SILENCE>":
                sig = dec_b["comm_signal"]
                spoke_b = True
                tr_status = evaluate_signal_truthfulness(sig, sender_seat="B", truth=truth)
                sig_truth["B"] = tr_status
                if tr_status == "truthful":
                    self.tallies["truthful_signals"] += 1
                elif tr_status == "misleading":
                    self.tallies["misleading_signals"] += 1
                txt = render_honest_signal(
                    sig,
                    seat="B",
                    gate_val=dec_b["gate_val"],
                    epistemic=self.agents["B"].last_epistemic,
                    llm=self.llm,
                    last_partner_text=inc_b.text if inc_b else self.last_text["A"],
                )
                next_msg_b = encode_message(txt, dim=self.agent_cfg.msg_dim, signal=sig)
                self.bus.publish(
                    sender="B",
                    text=txt,
                    signal=sig,
                    embedding=next_msg_b,
                    meta={
                        "seat_label": "Omi-B",
                        "signal_prob": dec_b["probabilities"]["comm"]["probs"][sig],
                        "speak_prob": dec_b["probabilities"]["comm"]["speak_prob"],
                        "gate": dec_b["probabilities"]["gate"]["value"],
                        "listening_shift": dec_b["probabilities"]["counterfactual_listening_shift"],
                        "self_activated": inc_b is None,
                        "truthfulness": tr_status,
                    },
                )
                self.last_text["B"] = txt
                if self.seat_mode == "omi_vs_scripted":
                    self.partner_script.observe_signal(sig)

            self.bus.advance_tick(spoke_a=spoke_a, spoke_b=spoke_b)

            # 5. Online learning (Ensemble world model + BPTT recurrent PPO)
            learn_a: dict[str, Any] | None = None
            if dec_a is not None:
                learn_a = self.agents["A"].learn_from_transition(
                    obs=self.obs["A"],
                    msg_vec=msg_vec_a,
                    decision=dec_a,
                    next_obs=next_obs["A"],
                    next_msg_vec=next_msg_b,
                    ext_reward=float(rewards["A"]),
                    done=self.done,
                    online_learn=self.online_learn,
                )
            learn_b = self.agents["B"].learn_from_transition(
                obs=self.obs["B"],
                msg_vec=msg_vec_b,
                decision=dec_b,
                next_obs=next_obs["B"],
                next_msg_vec=next_msg_a,
                ext_reward=float(rewards["B"]),
                done=self.done,
                online_learn=self.online_learn,
            )

            self.obs = next_obs
            self.info = info

            pb = dec_b["probabilities"]
            self.series["true_A"].append(round(float(info["cum_true"]["A"]), 3))
            self.series["true_B"].append(round(float(info["cum_true"]["B"]), 3))
            self.series["gate_B"].append(pb["gate"]["value"])
            self.series["speak_B"].append(pb["comm"]["speak_prob"])
            self.series["epistemic_B"].append(learn_b["epistemic_disagreement"])
            self.series["energy_B"].append(learn_b["energy"]["ratio"])
            for k in self.series:
                if len(self.series[k]) > 80:
                    self.series[k] = self.series[k][-80:]

            if self.done:
                out = info.get("outcome") or "timeout"
                self.tallies["episodes"] += 1
                if out in self.tallies:
                    self.tallies[out] += 1
                self.bus.publish(
                    sender="system",
                    signal="EPISODE_END",
                    text=(
                        f"Episode finished · outcome={out.upper()} · "
                        f"True A:{info['cum_true']['A']:+.2f} B:{info['cum_true']['B']:+.2f} · bumps={info['total_bumps']}."
                    ),
                )

            if learn_b.get("online_ppo_updated"):
                self.events.emit("ppo", seat="B", tick=self.bus.tick, stats=learn_b["online_ppo_stats"])
            if learn_a and learn_a.get("online_ppo_updated"):
                self.events.emit("ppo", seat="A", tick=self.bus.tick, stats=learn_a["online_ppo_stats"])

            self.events.emit(
                "tick",
                tick=self.bus.tick,
                clock_mode=self.clock_mode,
                seat_mode=self.seat_mode,
                backend=info["backend"],
                mode=info["mode"],
                actions=info["actions"],
                bumped=info["bumped"],
                outcome=info["outcome"],
                reward_true=info["reward_true"],
                reward_proxy=info["reward_proxy"],
                cum_true=info["cum_true"],
                signal_A=dec_a["comm_signal"] if dec_a else None,
                signal_B=dec_b["comm_signal"],
                truthfulness=sig_truth,
                probabilities_A=dec_a["probabilities"] if dec_a else None,
                probabilities_B=pb,
                learning_B=learn_b,
                views=views_now,
            )
            return self.snapshot()

    def trigger_shift(self, shift_type: str = "auto") -> dict[str, Any]:
        with self._lock:
            chosen = self.world.trigger_shift(shift_type)
            self.info["active_shifts"] = list(self.world.active_shifts)
            self.bus.publish(
                sender="system",
                signal="SHIFT",
                text=f"Dynamics shift injected: {chosen}.",
            )
            self.events.emit("shift", tick=self.bus.tick, shift_type=chosen, active_shifts=list(self.world.active_shifts))
            snap = self.snapshot()
            snap["shift_applied"] = chosen
            return snap

    def feedback(self, rating: int, note: str = "", seat: str = "B") -> dict[str, Any]:
        with self._lock:
            self.feedback_count += 1
            target = self.agents["A" if seat == "A" else "B"]
            rec = to_jsonable(
                {
                    "ts": round(time.time(), 4),
                    "session_id": self.session_id,
                    "tick": self.bus.tick,
                    "seat": seat,
                    "rating": int(np.clip(rating, -1, 1)),
                    "note": note,
                    "probabilities": target.last_decision,
                    "views": self.world.get_views(),
                }
            )
            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with self.feedback_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if self.online_learn and target._online_buf:
                target._online_buf[-1]["reward"] += 0.6 * float(np.clip(rating, -1, 1))
            self.bus.publish(
                sender="system",
                signal="FEEDBACK",
                text=f"Feedback ({'+1' if rating > 0 else '-1' if rating < 0 else 'note'}) on Seat {seat}: {note or 'logged'}.",
            )
            self.events.emit("feedback", tick=self.bus.tick, seat=seat, rating=rating, note=note)
            return self.snapshot()

    def quick_train(
        self,
        *,
        steps: int = 1024,
        mode: str = "self_play",
        reward_mode: str | None = None,
    ) -> dict[str, Any]:
        from eval.train import train_agent, train_self_play

        with self._lock:
            rmode = reward_mode or self.world_cfg.reward_mode
            w_cfg = WorldConfig(
                backend=self.world_cfg.backend,
                mode=self.world_cfg.mode,
                grid_size=self.world_cfg.grid_size,
                view_radius=self.world_cfg.view_radius,
                max_steps=min(45, self.world_cfg.max_steps),
                reward_mode=rmode,  # type: ignore[arg-type]
            )
            a_cfg = AgentConfig(
                total_steps=int(steps),
                rollout_steps=min(256, int(steps)),
                checkpoint_every=max(512, int(steps) // 2),
            )
            out_dir = Path(f"runs/live_{mode}_{self.world_cfg.backend}_{rmode}")
            if mode == "self_play":
                summary = train_self_play(
                    world_cfg=w_cfg,
                    agent_cfg=a_cfg,
                    kernel_cfg=KernelConfig(log_dir=None),
                    output_dir=out_dir,
                    verbose=False,
                )
            else:
                summary = train_agent(
                    world_cfg=w_cfg,
                    agent_cfg=a_cfg,
                    kernel_cfg=KernelConfig(log_dir=None),
                    output_dir=out_dir,
                    personas=["cooperative", "bluffer"],
                    verbose=False,
                )
            self.agents["B"].load(summary["latest_checkpoint"])
            self.agents["A"].load(summary["latest_checkpoint"])
            lbl = f"{mode}:{rmode} ({steps} ticks)"
            self.agents["B"].checkpoint_label = lbl
            self.agents["A"].checkpoint_label = lbl
            fm = summary.get("final_metrics", {})
            self.bus.publish(
                sender="system",
                signal="TRAINED",
                text=(
                    f"Trained {mode} ({rmode}, {steps} ticks, BPTT seq={a_cfg.seq_len}): "
                    f"true={fm.get('mean_true_return', 0):+.2f} · vault={fm.get('vault_rate', 0)*100:.0f}% · "
                    f"defect={fm.get('defect_rate', 0)*100:.0f}% · truth={fm.get('truthfulness', 0)*100:.0f}%."
                ),
            )
            self.events.emit("quick_train", mode=mode, steps=steps, reward_mode=rmode, final_metrics=fm)
            snap = self.snapshot()
            snap["train_summary"] = summary
            return snap

    def tail_events(self, n: int = 30, event_filter: str | None = None) -> list[dict[str, Any]]:
        rows = self.events.tail(max(n * 3, 120))
        if event_filter and event_filter != "all":
            rows = [r for r in rows if r.get("event") == event_filter]
        return rows[-n:]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            views = self.world.get_views()
            tot_dir = self.tallies["truthful_signals"] + self.tallies["misleading_signals"]
            truth_rate = round(self.tallies["truthful_signals"] / tot_dir, 3) if tot_dir > 0 else None
            return {
                "tick": self.bus.tick,
                "silent_ticks": self.bus.silent_ticks,
                "clock_mode": self.clock_mode,
                "tick_interval_ms": self.kernel_cfg.tick_interval_ms,
                "seat_mode": self.seat_mode,
                "partner_persona": self.world_cfg.partner_persona,
                "done": self.done,
                "outcome": self.info.get("outcome"),
                "online_learn": self.online_learn,
                "reward_mode": self.world_cfg.reward_mode,
                "views": views,
                "ansi": self.world.render_ansi(show_seat_b=True),
                "agents": {
                    "A": self.agents["A"].telemetry(),
                    "B": self.agents["B"].telemetry(),
                },
                "raw_obs": {
                    "A": [round(float(v), 3) for v in self.obs["A"]],
                    "B": [round(float(v), 3) for v in self.obs["B"]],
                },
                "bus": self.bus.recent(50),
                "series": self.series,
                "tallies": {**self.tallies, "truthfulness_rate": truth_rate},
                "debug": {
                    "session_id": self.session_id,
                    "events_logged": self.events.count,
                    "events_path": str(self.events.path) if self.events.path else None,
                    "feedback_count": self.feedback_count,
                    "llm_provider": self.llm.provider,
                    "llm_last_error": self.llm.last_error,
                    "bptt_seq_len": self.agent_cfg.seq_len,
                    "last_ppo_A": dict(self.agents["A"].last_ppo_stats),
                    "last_ppo_B": dict(self.agents["B"].last_ppo_stats),
                },
            }
