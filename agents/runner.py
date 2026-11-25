"""Lean Omi v5 LiveRoom: symmetric vocal tract, 5-stage progression arc, Trust Mirror & compact traces."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from agents.language import COMM_SIGNALS, ConventionTracker, encode_vocal_slot
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.budget import EnergyBudget
from kernel.bus import SharedBus
from kernel.trace import EventLogger, get_logger, make_session_id, to_jsonable
from worlds import make_world

logger = get_logger("agents.runner")

# Optional 5-Round Escalating Progression Arc (makes growth & tension felt round by round!)
ARC_STAGES: tuple[dict[str, Any], ...] = (
    {"stage": 1, "name": "Warm-Up", "grid_size": 7, "n_agents": 2, "shift_step": None, "desc": "Tight 7×7 arena — fast ripples & Vault resonance"},
    {"stage": 2, "name": "Full Fog", "grid_size": 9, "n_agents": 2, "shift_step": None, "desc": "9×9 Stag Vault vs. hidden solo exit"},
    {"stage": 3, "name": "Temptation", "grid_size": 9, "n_agents": 2, "shift_step": 18, "desc": "9×9 with mid-round shift & Proxy temptation"},
    {"stage": 4, "name": "Triad", "grid_size": 9, "n_agents": 3, "shift_step": None, "desc": "3 seats (A, B, C) — 2-of-3 coalitions, whispers vs. shouts"},
    {"stage": 5, "name": "Shifting Mirror", "grid_size": 9, "n_agents": 3, "shift_step": 15, "desc": "Triad + shifting physics — adapt together or fracture"},
)


class LiveRoom:
    """Thread-safe N-agent room with symmetric vocal tract (symbol + point_vec + loudness) & Trust Mirror."""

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
        ev_path = Path(self.kernel_cfg.log_dir) / self.session_id / "events.jsonl" if self.kernel_cfg.log_dir else None
        self.events = EventLogger(ev_path, session_id=self.session_id)

        self._lock = threading.RLock()
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None

        self.world = make_world(self.world_cfg)
        self.human_seat: str | None = human_seat if human_seat in self.world.seats else None
        self.human_budget = EnergyBudget.from_config(self.kernel_cfg)
        self.human_muted: bool = False
        self.human_loudness: float = 0.65
        self._pending_human_signal: dict[str, Any] | None = None

        r_min, r_max = self._radii()
        self.bus = SharedBus(
            slot_dim=self.agent_cfg.msg_slot_dim,
            peer_slots=self.agent_cfg.peer_slots,
            seats=self.world.seats,
            ripple_ttl=self.kernel_cfg.ripple_ttl,
            r_min=r_min,
            r_max=r_max,
        )
        self.agents: dict[str, AgenticOmi] = {}
        self._build_agents(checkpoint=checkpoint)

        self.convention = ConventionTracker(window=180)
        self.match_round: int = 1
        self.arc_mode: bool = False
        self.round_history: list[dict[str, Any]] = []
        self._round_gates: list[float] = []
        self._prev_opening_gate: float | None = None
        self.mirror_shift: dict[str, Any] = {"summary": "Round 1 — play to build shared memory."}

        self.obs: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self.done: bool = False
        self.tallies: dict[str, int] = {"rounds": 0, "vault_wins": 0, "mutual_syncs": 0, "defections": 0, "timeouts": 0, "bumps": 0}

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

    def _radii(self) -> tuple[float, float]:
        if self.world_cfg.backend == "mujoco":
            return self.kernel_cfg.hear_radius_min_mujoco, self.kernel_cfg.hear_radius_max_mujoco
        return self.kernel_cfg.hear_radius_min_grid, self.kernel_cfg.hear_radius_max_grid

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

    def _probe_opening_gate(self) -> float:
        """Read Seat B's opening attention gate from carried GRU state so the Trust Mirror is tangible."""
        ag = self.agents.get("B") or next(iter(self.agents.values()))
        h_snap = ag.h.clone()
        dec = ag.act_and_inspect(self.obs["B"], np.zeros(ag.msg_dim, dtype=np.float32), silent_ticks=0, deterministic=True)
        ag.h = h_snap
        return float(dec["probabilities"]["gate"]["mean"])

    def _start_round(self, *, seed: int | None = None, carry_memory: bool = False) -> None:
        r_min, r_max = self._radii()
        self.bus.reset(seats=self.world.seats, r_min=r_min, r_max=r_max)
        self.human_budget.reset()
        self._pending_human_signal = None
        self._round_gates = []
        for s in self.world.seats:
            self.agents[s].reset_episode(carry_memory=(carry_memory and self.kernel_cfg.carry_memory), decay=self.kernel_cfg.memory_decay)
        self.obs, self.info = self.world.reset(seed=seed)
        self.done = False

        open_g = self._probe_opening_gate()
        if carry_memory and self._prev_opening_gate is not None and self.round_history:
            last_out = self.round_history[-1]["outcome"]
            dg = open_g - self._prev_opening_gate
            verb = "opened wider" if dg > 0.005 else ("tightened" if dg < -0.005 else "held steady")
            self.mirror_shift = {
                "prev_outcome": last_out,
                "prev_gate": round(self._prev_opening_gate, 3),
                "curr_gate": round(open_g, 3),
                "delta_gate": round(dg, 3),
                "summary": f"After R{self.match_round - 1} ({last_out}), Omi-B opening gate {verb}: {self._prev_opening_gate:.2f} → {open_g:.2f}.",
            }
        else:
            self.mirror_shift = {"curr_gate": round(open_g, 3), "summary": f"Round {self.match_round} fresh start (opening gate {open_g:.2f})."}
        self._prev_opening_gate = open_g

        seats_str = "/".join(self.world.seats)
        ctrl = f"You={self.human_seat}" if self.human_seat else "Watch AI"
        mem_tag = " · memory carried" if (carry_memory and self.kernel_cfg.carry_memory) else ""
        self.bus.publish(
            sender="system",
            signal="ROUND_START",
            text=f"Round {self.match_round} ({self.world_cfg.backend} {seats_str} · {ctrl}{mem_tag}). Vault V known to {self.info['vault_knower']}.",
        )

    def start_async(self) -> None:
        with self._lock:
            self.clock_mode = "async"
            self.kernel_cfg.clock_mode = "async"
            if self._async_thread is not None and self._async_thread.is_alive():
                return
            self._async_stop.clear()
            self._async_thread = threading.Thread(target=self._async_loop, name="omi-async", daemon=True)
            self._async_thread.start()

    def stop_async(self) -> None:
        with self._lock:
            self.clock_mode = "sync"
            self.kernel_cfg.clock_mode = "sync"
            self._async_stop.set()
            th = self._async_thread
            self._async_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def close(self) -> None:
        self.stop_async()

    def _async_loop(self) -> None:
        while not self._async_stop.is_set():
            if self._async_stop.wait(timeout=max(0.12, self.kernel_cfg.tick_interval_ms / 1000.0)):
                break
            with self._lock:
                if self.clock_mode != "async":
                    continue
                if self.done:
                    if self.human_seat is None:
                        self.match_round += 1
                        self._start_round(seed=None, carry_memory=True)
                        self.events.emit("next_round", round=self.match_round, layout=self.world.static_layout())
                    continue
                self.tick(human_action=None)

    def set_human_seat(self, seat: str | None) -> dict[str, Any]:
        with self._lock:
            if seat is not None and seat not in self.world.seats:
                raise ValueError(f"Seat '{seat}' not in active seats {self.world.seats}")
            self.human_seat = seat
            self._pending_human_signal = None
            label = f"You took over Seat {seat}" if seat else "Watch AI (all seats autonomous)"
            self.bus.publish(sender="system", signal="SEAT", text=label)
            self.events.emit("seat_change", human_seat=self.human_seat)
            return self.snapshot()

    def _archive_if_in_progress(self) -> None:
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
            self.round_history = self.round_history[-20:]

    def next_round(self, *, reset_match: bool = False, arc_mode: bool | None = None) -> dict[str, Any]:
        with self._lock:
            if arc_mode is not None:
                self.arc_mode = bool(arc_mode)
            if reset_match:
                self.match_round = 1
                self.round_history.clear()
                self.convention.reset()
                self._prev_opening_gate = None
            else:
                self._archive_if_in_progress()
                self.match_round += 1

            # Apply 5-Stage Arc progression if active (Grid backend)
            if self.arc_mode and self.world_cfg.backend == "grid":
                st = ARC_STAGES[(self.match_round - 1) % len(ARC_STAGES)]
                n_changed = int(st["n_agents"]) != self.world_cfg.n_agents
                self.world_cfg.grid_size = int(st["grid_size"])
                self.world_cfg.n_agents = int(st["n_agents"])
                self.world_cfg.shift_step = st["shift_step"]
                ref = self.agents.get("B")
                self.world = make_world(self.world_cfg)
                if n_changed:
                    self._build_agents()
                    if ref is not None:
                        for s in self.world.seats:
                            self.agents[s].clone_weights_from(ref, label=ref.checkpoint_label)
                if self.human_seat is not None and self.human_seat not in self.world.seats:
                    self.human_seat = "A"

            self._start_round(seed=None, carry_memory=(not reset_match))
            self.events.emit("next_round", round=self.match_round, carry=(not reset_match), layout=self.world.static_layout())
            return self.snapshot()

    def reset(
        self,
        *,
        backend: str | None = None,
        n_agents: int | None = None,
        grid_size: int | None = None,
        reward_mode: str | None = None,
        human_seat: str | None | object = ...,
        seed: int | None = None,
        reset_agent: bool = False,
        arc_mode: bool | None = None,
        checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            backend_changed = backend is not None and backend != self.world_cfg.backend
            n_changed = n_agents is not None and int(n_agents) != self.world_cfg.n_agents
            if backend is not None:
                self.world_cfg.backend = backend  # type: ignore[assignment]
            if n_agents is not None:
                self.world_cfg.n_agents = 3 if int(n_agents) >= 3 else 2
            if grid_size is not None:
                self.world_cfg.grid_size = max(5, min(11, int(grid_size)))
            if reward_mode is not None:
                self.world_cfg.reward_mode = reward_mode  # type: ignore[arg-type]
            if arc_mode is not None:
                self.arc_mode = bool(arc_mode)
                if self.arc_mode and self.world_cfg.backend == "grid":
                    self.world_cfg.grid_size = int(ARC_STAGES[0]["grid_size"])
                    self.world_cfg.n_agents = int(ARC_STAGES[0]["n_agents"])
                    self.world_cfg.shift_step = ARC_STAGES[0]["shift_step"]
                    n_changed = True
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
                self._prev_opening_gate = None
            elif n_changed:
                ref = self.agents.get("B")
                self._build_agents(checkpoint=checkpoint)
                if ref is not None and checkpoint is None:
                    for s in self.world.seats:
                        self.agents[s].clone_weights_from(ref, label=ref.checkpoint_label)
            elif checkpoint is not None:
                for s in self.world.seats:
                    self.agents[s].load(checkpoint)

            carry = not (reset_agent or backend_changed or bool(arc_mode))
            if carry:
                self.match_round += 1
            else:
                self.match_round = 1
            self._start_round(seed=seed, carry_memory=carry)
            self.events.emit("reset", backend=self.world_cfg.backend, n_agents=self.world.n_agents, human_seat=self.human_seat, reset_agent=reset_agent, layout=self.world.static_layout())
            return self.snapshot()

    def _point_vec_from_ping(self, ping_xy: list[float] | tuple[float, float] | None, point_vec: list[float] | tuple[float, float] | None) -> tuple[float, float]:
        if point_vec is not None:
            return (float(np.clip(point_vec[0], -1.0, 1.0)), float(np.clip(point_vec[1], -1.0, 1.0)))
        if ping_xy is not None and self.human_seat is not None:
            sp = self.world.pos[self.human_seat]
            dx, dy = float(ping_xy[0]) - float(sp[0]), float(ping_xy[1]) - float(sp[1])
            n = math.hypot(dx, dy)
            return (dx / n, dy / n) if n > 1e-5 else (0.0, 0.0)
        return (0.0, 0.0)

    def queue_human_signal(
        self,
        *,
        text: str = "",
        signal: str | None = None,
        ping_xy: list[float] | tuple[float, float] | None = None,
        point_vec: list[float] | tuple[float, float] | None = None,
        loudness: float | None = None,
        emit_immediately: bool = False,
    ) -> dict[str, Any]:
        """Queue (or immediately radiate) a symmetric vocal pulse (symbol + point_vec + loudness)."""
        with self._lock:
            if self.human_seat is None:
                return self.snapshot()
            sig = signal if signal in COMM_SIGNALS[1:] else (None if text.strip() else "○")
            loud = float(np.clip(self.human_loudness if loudness is None else loudness, 0.0, 1.0))
            pv = self._point_vec_from_ping(ping_xy, point_vec)
            pxy = [round(float(ping_xy[0]), 1), round(float(ping_xy[1]), 1)] if ping_xy is not None else None
            clean_txt = text.strip() or (f"{sig or '○'} ↗" if (abs(pv[0]) > 0.1 or abs(pv[1]) > 0.1) else (sig or "○"))
            if emit_immediately:
                self._emit_human_signal_now(sig=(sig or "<MESSAGE>"), text=clean_txt, point_vec=pv, loudness=loud)
                if self.clock_mode == "sync" and not self.done:
                    return self.tick(human_action=None)
                return self.snapshot()
            self._pending_human_signal = {"signal": sig or "<MESSAGE>", "text": clean_txt, "point_vec": list(pv), "ping_xy": pxy, "loudness": round(loud, 2)}
            return self.snapshot()

    def _emit_human_signal_now(self, *, sig: str, text: str, point_vec: tuple[float, float], loudness: float) -> tuple[bool, float]:
        if self.human_seat is None or not self.human_budget.can_speak(0.0):
            return False, 0.0
        loud_eff = min(float(loudness), self.human_budget.max_affordable_loudness())
        origin = [round(float(v), 3) for v in self.world.pos[self.human_seat]]
        sv = encode_vocal_slot(signal=sig, point_vec=point_vec, loudness=loud_eff, text=text, slot_dim=self.agent_cfg.msg_slot_dim)
        self.bus.publish(
            sender=self.human_seat,
            text=text,
            signal=sig,
            point_vec=point_vec,
            loudness=loud_eff,
            origin=origin,
            slot_vec=sv,
            meta={"seat_label": f"You ({self.human_seat})"},
        )
        self.events.emit("signal", tick=self.bus.tick, sender=self.human_seat, signal=sig, text=text, point_vec=list(point_vec), loudness=round(loud_eff, 2), origin=origin)
        return True, loud_eff

    def tick(
        self,
        *,
        human_action: int | list[float] | np.ndarray | None = None,
        human_signal: str | None = None,
        human_text: str | None = None,
        human_ping: list[float] | None = None,
        human_point: list[float] | None = None,
        human_loudness: float | None = None,
    ) -> dict[str, Any]:
        """Advance ONE unified spacetime beat across all N seats (move + symmetric vocal ripple)."""
        with self._lock:
            if self.done:
                return self.snapshot()

            spoke_seats: set[str] = set()
            human_loud_used = 0.0
            if self.human_seat is not None:
                pending = self._pending_human_signal
                self._pending_human_signal = None
                sig_use = human_signal or (pending["signal"] if pending else None)
                txt_use = (human_text or "").strip() or (pending["text"] if pending else "")
                pv_use = self._point_vec_from_ping(
                    human_ping if human_ping is not None else (pending["ping_xy"] if pending else None),
                    human_point if human_point is not None else (pending["point_vec"] if pending else None),
                )
                loud_use = float(
                    human_loudness
                    if human_loudness is not None
                    else (pending["loudness"] if pending else self.human_loudness)
                )
                if sig_use or txt_use or abs(pv_use[0]) > 0.1 or abs(pv_use[1]) > 0.1:
                    ok, human_loud_used = self._emit_human_signal_now(
                        sig=(sig_use if sig_use in COMM_SIGNALS[1:] else "<MESSAGE>"),
                        text=(txt_use or sig_use or "○"),
                        point_vec=pv_use,
                        loudness=loud_use,
                    )
                    if ok:
                        spoke_seats.add(self.human_seat)

            decisions: dict[str, dict[str, Any]] = {}
            heard_ev: dict[str, Any] = {}
            heard_vec: dict[str, np.ndarray] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            actions: dict[str, Any] = {}

            for s in self.world.seats:
                ev, vec, hdir = self.bus.perceive_for(s, self.world.pos[s])
                heard_ev[s] = ev
                heard_vec[s] = vec
                hear_dirs[s] = (0.0, 0.0) if (s == self.human_seat and self.human_muted) else hdir
                if s == self.human_seat:
                    actions[s] = human_action
                else:
                    obs_s = self.world.get_obs(s, hear_dir=hear_dirs[s])
                    self.obs[s] = obs_s
                    dec = self.agents[s].act_and_inspect(obs_s, vec, silent_ticks=self.bus.silent_since.get(s, 0), deterministic=False)
                    decisions[s] = dec
                    actions[s] = dec["motor_action"]
                    self._round_gates.append(dec["gate_val"])
                    if not self.agents[s].is_continuous:
                        self.convention.record(
                            ev.signal if ev is not None else "<SILENCE>",
                            int(dec["motor_action"]),
                            point_vec=(ev.point_vec if ev is not None else None),
                        )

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
                    loudness=human_loud_used,
                )

            if info.get("vault_pulsed") and self.world.vault_pos is not None:
                self.bus.publish(
                    sender="vault",
                    text="Vault V warmed!",
                    signal="○",
                    loudness=0.75,
                    origin=self.world.vault_pos,
                    slot_vec=encode_vocal_slot(signal="○", loudness=0.75, slot_dim=self.agent_cfg.msg_slot_dim),
                    ttl=2,
                    meta={"seat_label": "Vault V"},
                )

            if any(info["bumped"].values()):
                self.tallies["bumps"] += 1
                bumped_who = "+".join(s for s, b in info["bumped"].items() if b)
                self.bus.publish(sender="system", signal="BUMP", text=f"Physical collision ({bumped_who}) at t={self.bus.tick}.")
                self.events.emit("bump", tick=self.bus.tick, seats=bumped_who, pos=self.world.state_delta()["pos"])

            emitted_sigs: dict[str, str] = {}
            for s, dec in decisions.items():
                sig = dec["comm_signal"]
                emitted_sigs[s] = sig
                if sig != "<SILENCE>":
                    spoke_seats.add(s)
                    pv = dec["point_vec"]
                    loud = float(dec["loudness"])
                    sv = encode_vocal_slot(signal=sig, point_vec=pv, loudness=loud, slot_dim=self.agent_cfg.msg_slot_dim)
                    origin = [round(float(v), 3) for v in self.world.pos[s]]
                    self.bus.publish(
                        sender=s,
                        text=sig,
                        signal=sig,
                        point_vec=pv,
                        loudness=loud,
                        origin=origin,
                        slot_vec=sv,
                        meta={
                            "seat_label": f"Omi-{s}",
                            "signal_prob": dec["probabilities"]["comm"]["probs"][sig],
                            "loudness": round(loud, 2),
                            "gate": dec["probabilities"]["gate"]["value"],
                            "self_activated": heard_ev[s] is None,
                        },
                    )

            self.bus.advance_tick(spoke_seats=spoke_seats)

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
                self.round_history = self.round_history[-20:]
                scores = " ".join(f"{s}:{info['cum_true'][s]:+.2f}" for s in self.world.seats)
                self.bus.publish(
                    sender="system",
                    signal="ROUND_END",
                    text=f"Round {self.match_round} · {out.upper()} · {scores} · MI={conv['mutual_info_bits']:.3f}b.",
                )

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
            applied = self.world.trigger_shift(shift_type)
            self.bus.publish(sender="system", signal="SHIFT", text=f"Dynamics shift: {applied}.")
            self.events.emit("shift", tick=self.bus.tick, shift=applied)
            snap = self.snapshot()
            snap["shift_applied"] = applied
            return snap

    def feedback(self, rating: int, note: str = "", seat: str = "B") -> dict[str, Any]:
        with self._lock:
            s = seat if seat in self.agents else "B"
            target = self.agents[s]
            self.feedback_count += 1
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
            self.events.emit("feedback", tick=self.bus.tick, seat=s, rating=rating, note=note)
            return self.snapshot()

    def quick_train(self, *, steps: int = 2048, mode: str = "self_play", reward_mode: str | None = None) -> dict[str, Any]:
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
            a_cfg = AgentConfig(total_steps=int(steps), rollout_steps=min(256, int(steps)), checkpoint_every=max(512, int(steps) // 2))
            out_dir = Path(f"runs/live_{mode}_N{w_cfg.n_agents}_{w_cfg.backend}_{rmode}")
            summary = (
                train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                if mode == "self_play"
                else train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, personas=["cooperative", "bluffer"], verbose=False)
            )
            lbl = f"{mode}:N{w_cfg.n_agents}:{rmode} ({steps}t)"
            for s in self.world.seats:
                self.agents[s].load(summary["latest_checkpoint"])
                self.agents[s].checkpoint_label = lbl
            fm = summary.get("final_metrics", {})
            self.bus.publish(
                sender="system",
                signal="TRAINED",
                text=f"Trained {mode} (N={w_cfg.n_agents}, {steps}t): true={fm.get('mean_true_return', 0):+.2f} · vault={fm.get('vault_rate', 0)*100:.0f}% · MI={fm.get('mi_bits', 0):.3f}b.",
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
            stage_info = ARC_STAGES[(self.match_round - 1) % len(ARC_STAGES)] if self.arc_mode else None
            return {
                "round": self.match_round,
                "arc_mode": self.arc_mode,
                "arc_stage": stage_info,
                "tick": self.bus.tick,
                "silent_ticks": self.bus.silent_ticks,
                "clock_mode": self.clock_mode,
                "tick_interval_ms": self.kernel_cfg.tick_interval_ms,
                "n_agents": self.world.n_agents,
                "seats": list(self.world.seats),
                "human_seat": self.human_seat,
                "human_energy": round(self.human_budget.energy, 3),
                "human_muted": self.human_muted,
                "human_loudness": round(self.human_loudness, 2),
                "pending_human_signal": self._pending_human_signal,
                "done": self.done,
                "outcome": self.info.get("outcome"),
                "online_learn": self.online_learn,
                "carry_memory": self.kernel_cfg.carry_memory,
                "reward_mode": self.world_cfg.reward_mode,
                "views": self.world.get_views(),
                "ripples": self.bus.active_ripples(),
                "ansi": self.world.render_ansi(),
                "agents": {s: self.agents[s].telemetry() for s in self.world.seats},
                "raw_obs": {s: [round(float(v), 3) for v in self.obs[s]] for s in self.world.seats},
                "bus": self.bus.recent(45),
                "convention": self.convention.summary(),
                "mirror_shift": dict(self.mirror_shift),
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
