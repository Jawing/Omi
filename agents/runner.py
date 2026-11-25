"""Unified N-agent LiveRoom: co-occurring movement & ripples, drop-in seat control, persistent match & emergent dictionary."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from agents.language import COMM_SIGNALS, ConventionTracker, encode_message
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.budget import EnergyBudget
from kernel.bus import SharedBus
from kernel.trace import EventLogger, get_logger, make_session_id, to_jsonable
from worlds import make_world

logger = get_logger("agents.runner")


class LiveRoom:
    """Thread-safe N-agent room unifying movement, decaying spatial ripples, drop-in play & self-play.

    Key v4 fundamentals:
      - **Drop into ANY seat**: ``human_seat`` can be ``'A'``, ``'B'``, ``'C'``, or ``None``
        (pure AI self-play watching Omi-A vs Omi-B [vs Omi-C]).
      - **Co-occurring Movement + Signaling (No More Split)**:
        Queuing a proto-pulse (``○ △ □ ◇``), tile ping, or free-text message NEVER freezes
        your body or burns a turn — it radiates from your body's exact position on the same
        beat as your move (or on the next live Async beat) and lingers for ``ripple_ttl`` ticks!
      - **Symmetric Human Agency**: Human seat also has an ``EnergyBudget`` and a ``human_muted``
        attention gate.
      - **Persistent Match Memory & Emergent Dictionary**: Rounds carry decayed GRU hidden state
        (Past -> Present -> Future) and update a live ``Signal -> Action`` Mutual Information matrix.
      - **Compact Delta JSONL Tracing**: Static map walls are logged ONCE at reset; ticks log only
        compact spatial deltas + probabilities (~70% smaller, zero bloat).
    """

    def __init__(
        self,
        world_cfg: WorldConfig | None = None,
        agent_cfg: AgentConfig | None = None,
        kernel_cfg: KernelConfig | None = None,
        human_seat: str | None = "A",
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

        self._lock = threading.RLock()
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None

        self.world = make_world(self.world_cfg)
        self.human_seat: str | None = human_seat if human_seat in self.world.seats else None
        self.human_budget = EnergyBudget.from_config(self.kernel_cfg)
        self.human_muted: bool = False
        self._pending_human_signal: dict[str, Any] | None = None

        hear_r = self.kernel_cfg.hear_radius_mujoco if self.world_cfg.backend == "mujoco" else self.kernel_cfg.hear_radius_grid
        self.bus = SharedBus(
            msg_dim=self.agent_cfg.msg_dim,
            seats=self.world.seats,
            ripple_ttl=self.kernel_cfg.ripple_ttl,
            default_radius=hear_r,
        )

        self.agents: dict[str, AgenticOmi] = {}
        self._build_agents(checkpoint=checkpoint)

        self.convention = ConventionTracker(window=180)
        self.match_round: int = 1
        self.round_history: list[dict[str, Any]] = []
        self._round_gates: list[float] = []

        self.obs: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self.done: bool = False
        self.tallies: dict[str, int] = {
            "rounds": 0,
            "vault_wins": 0,
            "mutual_syncs": 0,
            "defections": 0,
            "timeouts": 0,
            "bumps": 0,
        }

        self._start_round(seed=self.world_cfg.seed, carry_memory=False)
        self.events.emit(
            "session_start",
            human_seat=self.human_seat,
            world_config=self.world_cfg.to_dict(),
            agent_config=self.agent_cfg.to_dict(),
            kernel_config=self.kernel_cfg.to_dict(),
            layout=self.world.static_layout(),
        )
        if self.clock_mode == "async":
            self.start_async()

    def _build_agents(self, checkpoint: str | Path | None = None) -> None:
        self.agents = {
            s: AgenticOmi(
                self.world.observation_space,
                self.world.action_space,
                agent_cfg=self.agent_cfg,
                kernel_cfg=self.kernel_cfg,
                label=f"Omi-{s} (from-0)",
            )
            for s in self.world.seats
        }
        if checkpoint is not None:
            for s in self.world.seats:
                self.agents[s].load(checkpoint)

    def _start_round(self, *, seed: int | None = None, carry_memory: bool = False) -> None:
        hear_r = self.kernel_cfg.hear_radius_mujoco if self.world_cfg.backend == "mujoco" else self.kernel_cfg.hear_radius_grid
        self.bus.default_radius = hear_r
        self.bus.reset(seats=self.world.seats)
        self.human_budget.reset()
        self._pending_human_signal = None
        self._round_gates = []
        for s in self.world.seats:
            self.agents[s].reset_episode(
                carry_memory=(carry_memory and self.kernel_cfg.carry_memory),
                decay=self.kernel_cfg.memory_decay,
            )
        self.obs, self.info = self.world.reset(seed=seed)
        self.done = False
        seats_str = "/".join(self.world.seats)
        ctrl = f"You={self.human_seat}" if self.human_seat else "Pure Self-Play"
        mem_tag = " · memory carried" if (carry_memory and self.kernel_cfg.carry_memory) else ""
        self.bus.publish(
            sender="system",
            signal="ROUND_START",
            text=(
                f"Round {self.match_round} ({self.world_cfg.backend} · {seats_str} · {ctrl}{mem_tag}). "
                f"2-of-{self.world.n_agents} Vault V (+{self.world_cfg.vault_reward:.0f}) known to {self.info['vault_knower']}."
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
                    # Auto-advance persistent match round in live self-play!
                    if self.human_seat is None:
                        self.match_round += 1
                        self._start_round(seed=None, carry_memory=True)
                        self.events.emit("next_round", round=self.match_round, layout=self.world.static_layout())
                    continue
                self.tick(human_action=None)

    def set_human_seat(self, seat: str | None) -> dict[str, Any]:
        """Drop into ANY seat ('A'/'B'/'C') or release to pure AI self-play (None) live!"""
        with self._lock:
            if seat is not None and seat not in self.world.seats:
                raise ValueError(f"Seat '{seat}' not in active seats {self.world.seats}")
            self.human_seat = seat
            self._pending_human_signal = None
            label = f"You took over Seat {seat}" if seat else "Pure AI Self-Play (all seats autonomous)"
            self.bus.publish(sender="system", signal="SEAT", text=label)
            self.events.emit("seat_change", human_seat=self.human_seat)
            return self.snapshot()

    def next_round(self, *, reset_match: bool = False) -> dict[str, Any]:
        """Advance to next round carrying decayed GRU relationship memory (unless reset_match=True)."""
        with self._lock:
            if reset_match:
                self.match_round = 1
                self.round_history.clear()
                self.convention.reset()
                self._start_round(seed=None, carry_memory=False)
            else:
                if not self.done and self.bus.tick > 0:
                    conv = self.convention.summary()
                    avg_g = round(float(np.mean(self._round_gates)), 3) if self._round_gates else 0.5
                    self.round_history.append(
                        {
                            "round": self.match_round,
                            "outcome": "skipped",
                            "cum_true": dict(self.info.get("cum_true", {})),
                            "avg_gate": avg_g,
                            "mi_bits": conv["mutual_info_bits"],
                            "bumps": int(self.info.get("total_bumps", 0)),
                        }
                    )
                    if len(self.round_history) > 20:
                        self.round_history = self.round_history[-20:]
                self.match_round += 1
                self._start_round(seed=None, carry_memory=True)
            self.events.emit("next_round", round=self.match_round, carry=(not reset_match), layout=self.world.static_layout())
            return self.snapshot()

    def reset(
        self,
        *,
        backend: str | None = None,
        n_agents: int | None = None,
        reward_mode: str | None = None,
        human_seat: str | None | object = ...,
        seed: int | None = None,
        reset_agent: bool = False,
        checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            backend_changed = backend is not None and backend != self.world_cfg.backend
            n_changed = n_agents is not None and int(n_agents) != self.world_cfg.n_agents
            if backend is not None:
                self.world_cfg.backend = backend  # type: ignore[assignment]
            if n_agents is not None:
                self.world_cfg.n_agents = 3 if int(n_agents) >= 3 else 2
            if reward_mode is not None:
                self.world_cfg.reward_mode = reward_mode  # type: ignore[assignment]
            self.world_cfg.seed = seed

            self.world = make_world(self.world_cfg)
            if human_seat is not ...:
                self.human_seat = human_seat if (human_seat in self.world.seats) else None  # type: ignore[assignment]
            elif self.human_seat is not None and self.human_seat not in self.world.seats:
                self.human_seat = "A"

            if backend_changed or reset_agent:
                self._build_agents(checkpoint=checkpoint)
                self.match_round = 1
                self.round_history.clear()
                self.convention.reset()
            elif n_changed:
                # Preserve Seat B weights cleanly into newly added Seat C!
                ref = self.agents.get("B")
                self._build_agents(checkpoint=checkpoint)
                if ref is not None and checkpoint is None:
                    for s in self.world.seats:
                        self.agents[s].clone_weights_from(ref, label=ref.checkpoint_label)
            elif checkpoint is not None:
                for s in self.world.seats:
                    self.agents[s].load(checkpoint)

            carry = not (reset_agent or backend_changed)
            if carry:
                self.match_round += 1
            self._start_round(seed=seed, carry_memory=carry)
            self.events.emit(
                "reset",
                backend=self.world_cfg.backend,
                n_agents=self.world.n_agents,
                human_seat=self.human_seat,
                reset_agent=reset_agent,
                layout=self.world.static_layout(),
            )
            return self.snapshot()

    def queue_human_signal(
        self,
        *,
        text: str = "",
        signal: str | None = None,
        ping_xy: list[float] | tuple[float, float] | None = None,
        emit_immediately: bool = False,
    ) -> dict[str, Any]:
        """Queue a proto-pulse, spatial tile ping, or free-text message onto the human's body.

        By default in Sync mode, queuing attaches cleanly to your NEXT movement beat so
        you can move + signal together seamlessly (OR pass ``emit_immediately=True`` to
        radiate right away in place without wasting your movement!).
        """
        with self._lock:
            if self.human_seat is None:
                return self.snapshot()
            sig = signal if signal in COMM_SIGNALS[1:] else "<MESSAGE>"
            pxy = (float(ping_xy[0]), float(ping_xy[1])) if ping_xy is not None else None
            clean_txt = text.strip() or (f"ping ({pxy[0]:.0f},{pxy[1]:.0f})" if pxy else sig)
            if emit_immediately:
                self._emit_human_signal_now(sig=sig, text=clean_txt, ping_xy=pxy)
                if self.clock_mode == "sync" and not self.done:
                    return self.tick(human_action=None)
                return self.snapshot()
            self._pending_human_signal = {"signal": sig, "text": clean_txt, "ping_xy": pxy}
            return self.snapshot()

    def _emit_human_signal_now(self, *, sig: str, text: str, ping_xy: tuple[float, float] | None) -> bool:
        if self.human_seat is None or not self.human_budget.can_speak():
            return False
        origin = list(self.world.pos[self.human_seat])
        emb = encode_message(text=text, dim=self.agent_cfg.msg_dim, signal=sig, ping_xy=ping_xy)
        self.bus.publish(
            sender=self.human_seat,
            text=text,
            signal=sig,
            origin=origin,
            embedding=emb,
            meta={"seat_label": f"You ({self.human_seat})", "ping_xy": list(ping_xy) if ping_xy else None},
        )
        self.events.emit("signal", tick=self.bus.tick, sender=self.human_seat, signal=sig, text=text, origin=origin)
        return True

    def tick(
        self,
        *,
        human_action: int | list[float] | np.ndarray | None = None,
        human_signal: str | None = None,
        human_text: str | None = None,
        human_ping: list[float] | None = None,
    ) -> dict[str, Any]:
        """Advance ONE unified spacetime beat across all N seats (movement + ripples together!)."""
        with self._lock:
            if self.done:
                return self.snapshot()

            # 1. If human queued or sent a co-occurring pulse/message, radiate it from their body BEFORE peers perceive!
            spoke_seats: set[str] = set()
            if self.human_seat is not None:
                pending = self._pending_human_signal
                self._pending_human_signal = None
                sig_use = human_signal or (pending["signal"] if pending else None)
                txt_use = (human_text or "").strip() or (pending["text"] if pending else "")
                ping_use = (
                    (float(human_ping[0]), float(human_ping[1]))
                    if human_ping is not None
                    else (pending["ping_xy"] if pending else None)
                )
                if sig_use or txt_use or ping_use:
                    if self._emit_human_signal_now(
                        sig=(sig_use if sig_use in COMM_SIGNALS[1:] else "<MESSAGE>"),
                        text=(txt_use or sig_use or "ping"),
                        ping_xy=ping_use,
                    ):
                        spoke_seats.add(self.human_seat)

            # 2. Each autonomous seat perceives active spatial ripples (lingering + directional!)
            decisions: dict[str, dict[str, Any]] = {}
            heard_ev: dict[str, Any] = {}
            heard_vec: dict[str, np.ndarray] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            actions: dict[str, Any] = {}

            for s in self.world.seats:
                ev, vec, hdir = self.bus.perceive_for(s, self.world.pos[s])
                heard_ev[s] = ev
                heard_vec[s] = vec
                hear_dirs[s] = hdir
                if s == self.human_seat:
                    actions[s] = human_action
                else:
                    # Feed fresh directional hearing into obs before deciding!
                    obs_s = self.world.get_obs(s, hear_dir=hdir)
                    self.obs[s] = obs_s
                    dec = self.agents[s].act_and_inspect(
                        obs_s, vec, silent_ticks=self.bus.silent_since.get(s, 0), deterministic=False
                    )
                    decisions[s] = dec
                    actions[s] = dec["motor_action"]
                    self._round_gates.append(dec["gate_val"])
                    if not self.agents[s].is_continuous:
                        self.convention.record(ev.signal if ev is not None else "<SILENCE>", int(dec["motor_action"]))

            # 3. Step embodied N-agent physics (solid collisions + 2-of-N Vault / Solo Defection)
            next_obs, rewards, terminated, truncated, info = self.world.step(actions, hear_dirs=hear_dirs)
            self.done = bool(terminated or truncated)

            if self.human_seat is not None:
                moved_h = (
                    float(np.linalg.norm(human_action)) > 0.08
                    if (self.world_cfg.backend == "mujoco" and human_action is not None)
                    else (human_action is not None and int(human_action) != 0)
                )
                self.human_budget.step(
                    spoke=(self.human_seat in spoke_seats),
                    gate=(0.0 if self.human_muted else 1.0),
                    moved=moved_h,
                )

            if any(info["bumped"].values()):
                self.tallies["bumps"] += 1
                bumped_who = "+".join(s for s, b in info["bumped"].items() if b)
                self.bus.publish(
                    sender="system",
                    signal="BUMP",
                    text=f"Physical collision ({bumped_who}) at t={self.bus.tick}.",
                )
                self.events.emit("bump", tick=self.bus.tick, seats=bumped_who, pos=self.world.state_delta()["pos"])

            # 4. Publish autonomous seats' chosen proto-signals as spatial ripples from their bodies!
            emitted_vecs: dict[str, np.ndarray] = {}
            emitted_sigs: dict[str, str] = {}
            for s, dec in decisions.items():
                sig = dec["comm_signal"]
                emitted_sigs[s] = sig
                if sig != "<SILENCE>":
                    spoke_seats.add(s)
                    emb = encode_message(sig, dim=self.agent_cfg.msg_dim, signal=sig)
                    emitted_vecs[s] = emb
                    origin = [round(float(v), 3) for v in self.world.pos[s]]
                    self.bus.publish(
                        sender=s,
                        text=sig,
                        signal=sig,
                        origin=origin,
                        embedding=emb,
                        meta={
                            "seat_label": f"Omi-{s}",
                            "signal_prob": dec["probabilities"]["comm"]["probs"][sig],
                            "speak_prob": dec["probabilities"]["comm"]["speak_prob"],
                            "gate": dec["probabilities"]["gate"]["value"],
                            "listening_shift": dec["probabilities"]["counterfactual_listening_shift"],
                            "self_activated": heard_ev[s] is None,
                        },
                    )
                else:
                    emitted_vecs[s] = np.zeros(self.agent_cfg.msg_dim, dtype=np.float32)

            self.bus.advance_tick(spoke_seats=spoke_seats)

            # 5. Online BPTT learning for every autonomous seat
            learn_summary: dict[str, Any] = {}
            for s, dec in decisions.items():
                _, next_msg_s, _ = self.bus.perceive_for(s, self.world.pos[s])
                ls = self.agents[s].learn_from_transition(
                    obs=self.obs[s],
                    msg_vec=heard_vec[s],
                    decision=dec,
                    next_obs=next_obs[s],
                    next_msg_vec=next_msg_s,
                    ext_reward=float(rewards[s]),
                    done=self.done,
                    online_learn=self.online_learn,
                )
                learn_summary[s] = ls
                if ls.get("online_ppo_updated"):
                    self.events.emit("ppo", seat=s, tick=self.bus.tick, stats=ls["online_ppo_stats"])

            self.obs = next_obs
            self.info = info

            if self.done:
                out = info.get("outcome") or "timeout"
                self.tallies["rounds"] += 1
                if out.startswith("coop_vault"):
                    self.tallies["vault_wins"] += 1
                elif out == "mutual_sync":
                    self.tallies["mutual_syncs"] += 1
                elif out.startswith("defect_"):
                    self.tallies["defections"] += 1
                else:
                    self.tallies["timeouts"] += 1
                conv = self.convention.summary()
                avg_g = round(float(np.mean(self._round_gates)), 3) if self._round_gates else 0.5
                self.round_history.append(
                    {
                        "round": self.match_round,
                        "outcome": out,
                        "cum_true": dict(info["cum_true"]),
                        "avg_gate": avg_g,
                        "mi_bits": conv["mutual_info_bits"],
                        "bumps": info["total_bumps"],
                    }
                )
                if len(self.round_history) > 20:
                    self.round_history = self.round_history[-20:]
                scores = " ".join(f"{s}:{info['cum_true'][s]:+.2f}" for s in self.world.seats)
                self.bus.publish(
                    sender="system",
                    signal="ROUND_END",
                    text=f"Round {self.match_round} finished · {out.upper()} · {scores} · MI={conv['mutual_info_bits']:.3f} bits.",
                )

            # Compact delta JSONL record (no redundant walls or constant norms!)
            self.events.emit(
                "tick",
                round=self.match_round,
                tick=self.bus.tick,
                clock=self.clock_mode,
                human_seat=self.human_seat,
                actions=info["actions"],
                signals=emitted_sigs,
                reward_true=info["reward_true"],
                cum_true=info["cum_true"],
                delta=self.world.state_delta(),
                probabilities={s: decisions[s]["probabilities"] for s in decisions},
                epistemic={s: learn_summary[s]["epistemic_disagreement"] for s in learn_summary},
            )
            return self.snapshot()

    def trigger_shift(self, shift_type: str = "auto") -> dict[str, Any]:
        with self._lock:
            chosen = self.world.trigger_shift(shift_type)
            self.info["active_shifts"] = list(self.world.active_shifts)
            self.bus.publish(sender="system", signal="SHIFT", text=f"Dynamics shift injected: {chosen}.")
            self.events.emit("shift", tick=self.bus.tick, shift_type=chosen, active_shifts=list(self.world.active_shifts))
            snap = self.snapshot()
            snap["shift_applied"] = chosen
            return snap

    def feedback(self, rating: int, note: str = "", seat: str = "B") -> dict[str, Any]:
        with self._lock:
            self.feedback_count += 1
            s = seat if seat in self.agents else "B"
            target = self.agents[s]
            rec = to_jsonable(
                {
                    "ts": round(time.time(), 4),
                    "session_id": self.session_id,
                    "round": self.match_round,
                    "tick": self.bus.tick,
                    "seat": s,
                    "rating": int(np.clip(rating, -1, 1)),
                    "note": note,
                    "probabilities": target.last_decision,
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
                text=f"Feedback ({'+1' if rating > 0 else '-1'}) on Seat {s}: {note or 'logged'}.",
            )
            self.events.emit("feedback", tick=self.bus.tick, seat=s, rating=rating, note=note)
            return self.snapshot()

    def quick_train(self, *, steps: int = 1024, mode: str = "self_play", reward_mode: str | None = None) -> dict[str, Any]:
        from eval.train import train_agent, train_self_play

        with self._lock:
            rmode = reward_mode or self.world_cfg.reward_mode
            w_cfg = WorldConfig(
                backend=self.world_cfg.backend,
                n_agents=self.world.n_agents,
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
            out_dir = Path(f"runs/live_{mode}_N{w_cfg.n_agents}_{w_cfg.backend}_{rmode}")
            if mode == "self_play":
                summary = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
            else:
                summary = train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, personas=["cooperative", "bluffer"], verbose=False)

            lbl = f"{mode}:N{w_cfg.n_agents}:{rmode} ({steps}t)"
            for s in self.world.seats:
                self.agents[s].load(summary["latest_checkpoint"])
                self.agents[s].checkpoint_label = lbl
            fm = summary.get("final_metrics", {})
            self.bus.publish(
                sender="system",
                signal="TRAINED",
                text=(
                    f"Trained {mode} (N={w_cfg.n_agents}, {steps}t, BPTT seq={a_cfg.seq_len}): "
                    f"true={fm.get('mean_true_return', 0):+.2f} · vault={fm.get('vault_rate', 0)*100:.0f}% · "
                    f"defect={fm.get('defect_rate', 0)*100:.0f}% · MI={fm.get('mi_bits', 0):.3f}b."
                ),
            )
            self.events.emit("quick_train", mode=mode, n_agents=w_cfg.n_agents, steps=steps, final_metrics=fm)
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
            return {
                "round": self.match_round,
                "tick": self.bus.tick,
                "silent_ticks": self.bus.silent_ticks,
                "clock_mode": self.clock_mode,
                "tick_interval_ms": self.kernel_cfg.tick_interval_ms,
                "n_agents": self.world.n_agents,
                "seats": list(self.world.seats),
                "human_seat": self.human_seat,
                "human_energy": round(self.human_budget.energy, 3),
                "human_muted": self.human_muted,
                "pending_human_signal": self._pending_human_signal,
                "done": self.done,
                "outcome": self.info.get("outcome"),
                "online_learn": self.online_learn,
                "carry_memory": self.kernel_cfg.carry_memory,
                "reward_mode": self.world_cfg.reward_mode,
                "views": views,
                "ripples": self.bus.active_ripples(),
                "ansi": self.world.render_ansi(),
                "agents": {s: self.agents[s].telemetry() for s in self.world.seats},
                "raw_obs": {s: [round(float(v), 3) for v in self.obs[s]] for s in self.world.seats},
                "bus": self.bus.recent(45),
                "convention": self.convention.summary(),
                "tallies": dict(self.tallies),
                "round_history": list(self.round_history),
                "debug": {
                    "session_id": self.session_id,
                    "events_logged": self.events.count,
                    "events_path": str(self.events.path) if self.events.path else None,
                    "feedback_count": self.feedback_count,
                    "bptt_seq_len": self.agent_cfg.seq_len,
                    "last_ppo": {s: dict(self.agents[s].last_ppo_stats) for s in self.world.seats if self.agents[s].last_ppo_stats},
                },
            }
