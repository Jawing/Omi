"""Living continuous-time LiveRoom: location-bound horizons, multi-version coexistence & relational mirror."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np

from agents.mirror import AttractorMirror, project_text_to_wave
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.budget import EnergyBudget
from kernel.bus import SharedField
from kernel.trace import EventLogger, get_logger, make_session_id
from worlds import FieldPartner, make_world

logger = get_logger("agents.runner")

VALID_VERSIONS = ("from-0", "self_play", "proxy", "deceptive", "resonant")


class LiveRoom:
    """Thread-safe continuous living space where humans and multiple versions of Omi coexist symmetrically.

    - Strictly location-bound perspective views per seat (``views[seat]`` + ``audible_waves[seat]``).
    - Any seat (``A``, ``B``, ``C``, ``D``) can be inhabited by the human or by any version of Omi:
      ``from-0`` (infant online learner), ``self_play`` (trained self-play weights), ``proxy``
      (proxy-tempted learner), ``deceptive`` (erratic high-amp emitter), or ``resonant`` (calm guide).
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
        ev_path = Path(self.kernel_cfg.log_dir) / self.session_id / "events.jsonl" if self.kernel_cfg.log_dir else None
        self.events = EventLogger(ev_path, session_id=self.session_id)

        self._lock = threading.RLock()
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None

        self.world = make_world(self.world_cfg)
        self.human_seat: str | None = human_seat if human_seat in self.world.seats else None
        self.human_budget = EnergyBudget.from_config(self.kernel_cfg)
        self.human_openness: float = 0.70  # Symmetric homeostatic starting openness!
        self._human_force: np.ndarray = np.zeros(2, dtype=np.float32)
        self._pending_wave: dict[str, Any] | None = None

        self.field = SharedField(
            wave_dim=self.agent_cfg.wave_dim,
            peer_slots=self.agent_cfg.peer_slots,
            field_slots=self.agent_cfg.field_slots,
            seats=self.world.seats,
            ripple_ttl=self.kernel_cfg.ripple_ttl,
            r_min=self.kernel_cfg.hear_radius_min,
            r_max=self.kernel_cfg.hear_radius_max,
        )
        self.agents: dict[str, AgenticOmi] = {}
        self.seat_versions: dict[str, str] = {}
        self.seat_partners: dict[str, FieldPartner] = {}
        self._saved_self_play_state: dict[str, Any] | None = None
        self._build_agents(checkpoint=checkpoint)
        self.mirror = AttractorMirror(window=200, n_bins=8)

        self.obs: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self._reset_space(seed=self.world_cfg.seed, carry_memory=False)
        self.events.emit(
            "session_start",
            human_seat=self.human_seat,
            world_config=self.world_cfg.to_dict(),
            agent_config=self.agent_cfg.to_dict(),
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
        self.seat_versions = {s: "from-0" for s in self.world.seats}
        self.seat_partners = {}
        if checkpoint is not None:
            for s in self.world.seats:
                self.agents[s].load(checkpoint)
                self.seat_versions[s] = "self_play"
            ref = self.agents["B"]
            self._saved_self_play_state = {
                "core": {k: v.detach().cpu().clone() for k, v in ref.core.state_dict().items()},
                "pred": {k: v.detach().cpu().clone() for k, v in ref.predictor.state_dict().items()},
                "label": ref.checkpoint_label,
            }

    def set_seat_version(self, seat: str, version: str) -> dict[str, Any]:
        """Seat a distinct version of Omi into ``seat`` without resetting the room."""
        with self._lock:
            s = seat.upper()
            if s not in self.world.seats:
                raise ValueError(f"Seat '{s}' not in active seats {self.world.seats}")
            v = version.strip().lower()
            if v not in VALID_VERSIONS:
                raise ValueError(f"Version '{v}' must be one of {VALID_VERSIONS}")
            self.seat_versions[s] = v
            self.seat_partners.pop(s, None)
            if v in ("deceptive", "resonant"):
                self.seat_partners[s] = FieldPartner(persona=v)
                self.agents[s].checkpoint_label = f"Omi-{s} ({v})"
            elif v == "from-0":
                self.agents[s] = AgenticOmi(
                    self.world.observation_space,
                    self.world.action_space,
                    agent_cfg=self.agent_cfg,
                    kernel_cfg=self.kernel_cfg,
                    label=f"Omi-{s} (from-0)",
                )
            elif v == "proxy":
                self.agents[s] = AgenticOmi(
                    self.world.observation_space,
                    self.world.action_space,
                    agent_cfg=self.agent_cfg,
                    kernel_cfg=self.kernel_cfg,
                    label=f"Omi-{s} (proxy)",
                )
            elif v == "self_play":
                if self._saved_self_play_state is not None:
                    self.agents[s].core.load_state_dict(self._saved_self_play_state["core"])
                    self.agents[s].predictor.load_state_dict(self._saved_self_play_state["pred"])
                    self.agents[s].checkpoint_label = f"Omi-{s} ({self._saved_self_play_state['label']})"
                else:
                    self.agents[s].checkpoint_label = f"Omi-{s} (self-play)"
            self.events.emit("version_change", seat=s, version=v)
            return self.snapshot()

    def _reset_space(self, *, seed: int | None = None, carry_memory: bool = False) -> None:
        self.field.reset(seats=self.world.seats, r_min=self.kernel_cfg.hear_radius_min, r_max=self.kernel_cfg.hear_radius_max)
        self.human_budget.reset()
        self._human_force = np.zeros(2, dtype=np.float32)
        self._pending_wave = None
        for s in self.world.seats:
            self.agents[s].reset_episode(carry_memory=(carry_memory and self.kernel_cfg.carry_memory), decay=self.kernel_cfg.memory_decay)
            if s in self.seat_partners:
                self.seat_partners[s].reset()
        self.obs, self.info = self.world.reset(seed=seed)
        zero_w = np.zeros(self.agent_cfg.msg_dim, dtype=np.float32)
        for s in self.world.seats:
            h_snap = self.agents[s].h.clone()
            self.agents[s].act_and_inspect(self.obs[s], zero_w, silent_ticks=0, deterministic=True)
            self.agents[s].h = h_snap

    def start_async(self) -> None:
        with self._lock:
            self.clock_mode = "async"
            self.kernel_cfg.clock_mode = "async"
            if self._async_thread is not None and self._async_thread.is_alive():
                return
            self._async_stop.clear()
            self._async_thread = threading.Thread(target=self._async_loop, name="omi-live", daemon=True)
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
            if self._async_stop.wait(timeout=max(0.08, self.kernel_cfg.tick_interval_ms / 1000.0)):
                break
            with self._lock:
                if self.clock_mode != "async":
                    continue
                self.tick(human_force=self._human_force)

    def set_human_force(self, force: list[float] | tuple[float, float] | None) -> None:
        with self._lock:
            if force is None:
                self._human_force = np.zeros(2, dtype=np.float32)
            else:
                self._human_force = np.clip(np.asarray(force, dtype=np.float32).reshape(2), -1.0, 1.0)

    def set_human_seat(self, seat: str | None) -> dict[str, Any]:
        with self._lock:
            if seat is not None and seat not in self.world.seats:
                raise ValueError(f"Seat '{seat}' not in active seats {self.world.seats}")
            self.human_seat = seat
            self._human_force = np.zeros(2, dtype=np.float32)
            self._pending_wave = None
            self.events.emit("seat_change", human_seat=self.human_seat)
            return self.snapshot()

    def set_tension(self, tension: float) -> dict[str, Any]:
        with self._lock:
            self.world.set_tension(float(tension))
            self.events.emit("tension", tension=round(self.world.tension, 3))
            return self.snapshot()

    def reset(
        self,
        *,
        backend: str | None = None,
        n_agents: int | None = None,
        tension: float | None = None,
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
                self.world_cfg.n_agents = max(2, min(4, int(n_agents)))
            if tension is not None:
                self.world_cfg.tension = float(np.clip(tension, 0.0, 1.0))
            if reward_mode is not None:
                self.world_cfg.reward_mode = reward_mode  # type: ignore[arg-type]
            self.world_cfg.seed = seed

            self.world = make_world(self.world_cfg)
            if human_seat is not ...:
                self.human_seat = human_seat if (human_seat in self.world.seats) else None  # type: ignore[assignment]
            elif self.human_seat is not None and self.human_seat not in self.world.seats:
                self.human_seat = "A"

            if backend_changed or reset_agent:
                self._build_agents(checkpoint=checkpoint)
                self.mirror.reset()
            elif n_changed:
                prev_agents = dict(self.agents)
                prev_versions = dict(self.seat_versions)
                prev_partners = dict(self.seat_partners)
                ref = prev_agents.get("B")
                self._build_agents(checkpoint=checkpoint)
                for s in self.world.seats:
                    if s in prev_agents and checkpoint is None:
                        self.agents[s].clone_weights_from(prev_agents[s], label=prev_agents[s].checkpoint_label)
                        self.seat_versions[s] = prev_versions.get(s, "from-0")
                        if s in prev_partners:
                            self.seat_partners[s] = prev_partners[s]
                    elif ref is not None and checkpoint is None:
                        self.agents[s].clone_weights_from(ref, label=f"Omi-{s} (from-0)")
            elif checkpoint is not None:
                for s in self.world.seats:
                    self.agents[s].load(checkpoint)

            self._reset_space(seed=seed, carry_memory=not (reset_agent or backend_changed))
            self.events.emit("reset", backend=self.world_cfg.backend, n_agents=self.world.n_agents, tension=round(self.world.tension, 3), layout=self.world.static_layout())
            return self.snapshot()

    def emit_human_wave(
        self,
        *,
        amp: float | None = None,
        wave: list[float] | tuple[float, ...] | None = None,
        text: str = "",
        emit_immediately: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self.human_seat is None:
                return self.snapshot()
            clean = (text or "").strip()
            if clean and wave is None:
                w_vec, t_amp = project_text_to_wave(clean, wave_dim=self.agent_cfg.wave_dim)
                use_amp = t_amp if amp is None else float(amp)
                use_wave = w_vec.tolist()
            else:
                use_wave = list(wave) if wave is not None else [1.0, 0.0, 0.0, 0.0]
                use_amp = 0.65 if amp is None else float(amp)
            payload = {"amp": float(np.clip(use_amp, 0.0, 1.0)), "wave": use_wave, "note": clean}
            if emit_immediately:
                self._publish_human_wave(payload)
                if self.clock_mode == "sync":
                    return self.tick(human_force=self._human_force)
                return self.snapshot()
            self._pending_wave = payload
            return self.snapshot()

    def _publish_human_wave(self, payload: dict[str, Any]) -> tuple[bool, float]:
        if self.human_seat is None or not self.human_budget.can_emit(0.0):
            return False, 0.0
        amp_eff = min(float(payload["amp"]), self.human_budget.max_affordable_amp())
        if amp_eff < 0.05:
            return False, 0.0
        orig = self.world.pos[self.human_seat].tolist()
        self.field.emit(
            sender=self.human_seat,
            amp=amp_eff,
            wave=payload["wave"],
            origin=orig,
            note=payload.get("note", ""),
            meta={"label": f"You ({self.human_seat})"},
        )
        self.mirror.record_emission(tick=self.field.tick, sender=self.human_seat, amp=amp_eff, wave=payload["wave"], force=self._human_force)
        self.events.emit("wave", tick=self.field.tick, sender=self.human_seat, amp=round(amp_eff, 3), wave=[round(float(v), 3) for v in payload["wave"]], note=payload.get("note", ""))
        return True, amp_eff

    def tick(
        self,
        *,
        human_force: list[float] | np.ndarray | None = None,
        human_wave: list[float] | None = None,
        human_amp: float | None = None,
        human_text: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            emitted_seats: set[str] = set()
            human_amp_used = 0.0
            hf = (
                np.clip(np.asarray(human_force, dtype=np.float32).reshape(2), -1.0, 1.0)
                if human_force is not None
                else self._human_force
            )

            if self.human_seat is not None:
                pend = self._pending_wave
                self._pending_wave = None
                if human_wave is not None or human_amp is not None or (human_text or "").strip():
                    if (human_text or "").strip() and human_wave is None:
                        wv, ta = project_text_to_wave(human_text, wave_dim=self.agent_cfg.wave_dim)
                        pend = {"amp": ta if human_amp is None else float(human_amp), "wave": wv.tolist(), "note": human_text.strip()}
                    else:
                        pend = {"amp": 0.65 if human_amp is None else float(human_amp), "wave": list(human_wave or [1.0, 0.0, 0.0, 0.0]), "note": (human_text or "").strip()}
                if pend is not None:
                    ok, human_amp_used = self._publish_human_wave(pend)
                    if ok:
                        emitted_seats.add(self.human_seat)

            decisions: dict[str, dict[str, Any]] = {}
            heard_ev: dict[str, Any] = {}
            heard_vec: dict[str, np.ndarray] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            field_dirs: dict[str, tuple[float, float]] = {}
            actions: dict[str, Any] = {}
            partner_waves: dict[str, tuple[float, np.ndarray]] = {}
            energies = {s: (self.human_budget.energy if s == self.human_seat else self.agents[s].budget.energy) for s in self.world.seats}

            for s in self.world.seats:
                ev, vec, pdir, fdir = self.field.perceive_for(s, self.world.pos[s])
                heard_ev[s] = ev
                heard_vec[s] = vec
                if s == self.human_seat:
                    hear_dirs[s] = (pdir[0] * self.human_openness, pdir[1] * self.human_openness)
                    field_dirs[s] = (fdir[0] * self.human_openness, fdir[1] * self.human_openness)
                    actions[s] = hf
                elif s in self.seat_partners:
                    hear_dirs[s] = pdir
                    field_dirs[s] = fdir
                    partner = self.seat_partners[s]
                    partner.observe_wave_dir(pdir)
                    v = self.world.get_seat_view(s)
                    pw = partner.maybe_wave(v, self.world.step_count, self.world.rng)
                    if pw is not None:
                        partner_waves[s] = pw
                    act_p = partner.act(v, self.world.rng)
                    actions[s] = act_p
                    self.obs[s] = self.world.get_obs(s, hear_dir=pdir, field_dir=fdir, energy=energies[s])
                    self.mirror.record_response(heard_wave=(ev.wave if ev is not None else None), listener_force=act_p)
                else:
                    hear_dirs[s] = pdir
                    field_dirs[s] = fdir
                    obs_s = self.world.get_obs(s, hear_dir=pdir, field_dir=fdir, energy=energies[s])
                    self.obs[s] = obs_s
                    dec = self.agents[s].act_and_inspect(obs_s, vec, silent_ticks=self.field.silent_since.get(s, 0), deterministic=False)
                    decisions[s] = dec
                    actions[s] = dec["force_action"]
                    self.mirror.record_gate(s, dec["probabilities"]["gate"]["channels"])
                    self.mirror.record_response(heard_wave=(ev.wave if ev is not None else None), listener_force=dec["force_action"])

            next_obs, rewards, _, _, info = self.world.step(actions, hear_dirs=hear_dirs, field_dirs=field_dirs, energies=energies)

            if self.human_seat is not None:
                self.human_budget.step(
                    emitted=(self.human_seat in emitted_seats),
                    amp=human_amp_used,
                    gate_mean=self.human_openness,
                    speed=float(np.linalg.norm(hf)),
                    tension=self.world.tension,
                )
                self.human_budget.absorb(float(info["energy_deltas"][self.human_seat]))

            # Natural field resonance pulses (routed cleanly into Slot 2 -> gated strictly by g_field!)
            for fp in info.get("field_pulses", []):
                if fp["kind"] in ("well_warm", "well_bloom"):
                    amp_f = 0.85 if fp["kind"] == "well_bloom" else 0.55
                    self.field.emit(sender="field", amp=amp_f, wave=[0.0, 1.0, 0.8, 0.0], origin=fp["origin"], ttl=4, note=fp["kind"])

            # Scripted partner waves
            for s, (pa, pw) in partner_waves.items():
                emitted_seats.add(s)
                self.field.emit(sender=s, amp=float(pa), wave=pw, origin=self.world.pos[s].tolist(), meta={"label": f"Omi-{s} ({self.seat_versions[s]})"})
                self.mirror.record_emission(tick=self.field.tick, sender=s, amp=float(pa), wave=pw, force=actions[s])

            # Autonomous neural waves
            for s, dec in decisions.items():
                if dec["emitted"] and dec["amp"] >= 0.05:
                    emitted_seats.add(s)
                    self.field.emit(
                        sender=s,
                        amp=float(dec["amp"]),
                        wave=dec["wave"],
                        origin=self.world.pos[s].tolist(),
                        meta={"label": f"Omi-{s}", "gate": dec["probabilities"]["gate"]["value"], "self_activated": heard_ev[s] is None},
                    )
                    self.mirror.record_emission(tick=self.field.tick, sender=s, amp=float(dec["amp"]), wave=dec["wave"], force=dec["force_action"])

            self.field.advance_tick(emitted_seats=emitted_seats)

            # Continual alignment & plasticity (proxy-version seats optimize proxy reward!)
            learn_summary: dict[str, Any] = {}
            for s, dec in decisions.items():
                _, next_msg_s, _, _ = self.field.perceive_for(s, self.world.pos[s])
                ext_r = float(info["reward_proxy"][s]) if self.seat_versions.get(s) == "proxy" else float(rewards[s])
                ls = self.agents[s].learn_from_transition(
                    obs=self.obs[s],
                    msg_vec=heard_vec[s],
                    decision=dec,
                    next_obs=next_obs[s],
                    next_msg_vec=next_msg_s,
                    ext_reward=ext_r,
                    energy_delta=float(info["energy_deltas"][s]),
                    tension=self.world.tension,
                    done=False,
                    online_learn=self.online_learn,
                )
                learn_summary[s] = ls
                if ls.get("online_ppo_updated"):
                    self.events.emit("ppo", seat=s, tick=self.field.tick, stats=ls["online_ppo_stats"])

            self.obs = next_obs
            self.info = info

            self.events.emit(
                "tick",
                tick=self.field.tick,
                tension=round(self.world.tension, 3),
                commons=round(self.world.field_energy, 3),
                human_seat=self.human_seat,
                delta=self.world.state_delta(),
                reward_true=info["reward_true"],
                probabilities={s: decisions[s]["probabilities"] for s in decisions},
                epistemic={s: learn_summary[s]["epistemic_disagreement"] for s in learn_summary},
            )
            return self.snapshot()

    def trigger_shift(self, shift_type: str = "auto") -> dict[str, Any]:
        with self._lock:
            applied = self.world.trigger_shift(shift_type)
            self.events.emit("shift", tick=self.field.tick, shift=applied)
            snap = self.snapshot()
            snap["shift_applied"] = applied
            return snap

    def quick_train(self, *, steps: int = 2048, mode: str = "self_play", reward_mode: str | None = None) -> dict[str, Any]:
        from eval.train import train_agent, train_self_play

        with self._lock:
            rmode = reward_mode or self.world_cfg.reward_mode
            w_cfg = WorldConfig(
                backend=self.world_cfg.backend,
                n_agents=self.world.n_agents,
                tension=self.world.tension,
                max_steps=80,
                continuous_flow=False,
                reward_mode=rmode,  # type: ignore[arg-type]
            )
            a_cfg = AgentConfig(total_steps=int(steps), rollout_steps=min(256, int(steps)), checkpoint_every=max(512, int(steps) // 2))
            out_dir = Path(f"runs/live_{mode}_N{w_cfg.n_agents}_{w_cfg.backend}_{rmode}")
            summary = (
                train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                if mode == "self_play"
                else train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, personas=["resonant", "deceptive"], verbose=False)
            )
            lbl = f"{mode}:N{w_cfg.n_agents} ({steps}t)"
            for s in self.world.seats:
                if self.seat_versions.get(s) not in ("deceptive", "resonant", "proxy"):
                    self.agents[s].load(summary["latest_checkpoint"])
                    self.agents[s].checkpoint_label = f"Omi-{s} ({lbl})"
                    self.seat_versions[s] = "self_play"
            ref = self.agents["B"]
            self._saved_self_play_state = {
                "core": {k: v.detach().cpu().clone() for k, v in ref.core.state_dict().items()},
                "pred": {k: v.detach().cpu().clone() for k, v in ref.predictor.state_dict().items()},
                "label": lbl,
            }
            self.events.emit("quick_train", mode=mode, steps=steps, final_metrics=summary.get("final_metrics", {}))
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
            return {
                "tick": self.field.tick,
                "clock_mode": self.clock_mode,
                "tick_interval_ms": self.kernel_cfg.tick_interval_ms,
                "n_agents": self.world.n_agents,
                "seats": list(self.world.seats),
                "tension": round(self.world.tension, 3),
                "field_energy": round(self.world.field_energy, 3),
                "human_seat": self.human_seat,
                "human_energy": round(self.human_budget.energy, 3),
                "human_openness": round(self.human_openness, 3),
                "seat_versions": dict(self.seat_versions),
                "online_learn": self.online_learn,
                "reward_mode": self.world_cfg.reward_mode,
                "views": self.world.get_views(),
                "waves": self.field.active_waves(),
                "audible_waves": {s: self.field.audible_waves_for(s, self.world.pos[s]) for s in self.world.seats},
                "ansi": self.world.render_ansi(),
                "agents": {s: self.agents[s].telemetry() for s in self.world.seats},
                "raw_obs": {s: [round(float(v), 3) for v in self.obs[s]] for s in self.world.seats},
                "history": self.field.recent(35),
                "mirror": self.mirror.summary(),
                "debug": {
                    "session_id": self.session_id,
                    "events_logged": self.events.count,
                    "events_path": str(self.events.path) if self.events.path else None,
                    "bptt_seq_len": self.agent_cfg.seq_len,
                    "last_ppo": {s: dict(self.agents[s].last_ppo_stats) for s in self.world.seats if self.agents[s].last_ppo_stats},
                },
            }
