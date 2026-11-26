"""Omi 3.1 Living Presence LiveRoom: presence-bound time, 2D wave PDE, stone reflection & sight shadows, harmonic cores, eddies & adaptive depth."""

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
from worlds import FieldPartner, make_world, step_conserved_universe

logger = get_logger("agents.runner")

VALID_VERSIONS = ("from-0", "self_play", "proxy", "deceptive", "resonant", "rival")


def _norm_clock_mode(mode: str) -> str:
    m = (mode or "presence").strip().lower()
    if m == "async":
        return "live"
    if m == "sync":
        return "step"
    if m in ("presence", "live", "step"):
        return m
    return "presence"


class LiveRoom:
    """Thread-safe conserved living space where humans & multiple versions of Omi coexist symmetrically.

    - **Presence-Bound Time (default ``clock_mode="presence"``):** when you inhabit a seat, spacetime pauses
      completely (``dt = 0``) whenever there is no user input — zero AFK ghosting, zero idle energy drain.
      Moving, dragging, radiating a wave, or holding stillness/breath (Shift) flows living time smoothly.
    - **Exact Energy Conservation:** every tick executes ``step_conserved_universe`` so
      ``beings + waves + sum(m_field) == E_total`` holds to ``< 1e-12`` across motion, 2D wave PDE,
      Chladni gathering, boundary reflections, gradual dissolution, and gradual local budding.
    - **Lineage Birth & Death:** thriving Omis swell gradually and bud (mitosis / co-birth) beside themselves,
      passing conserved energy and subtly varied blended weights; depleted beings dissolve softly right into local warmth.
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
        self.clock_mode = _norm_clock_mode(self.kernel_cfg.clock_mode)
        self.kernel_cfg.clock_mode = self.clock_mode  # type: ignore[assignment]
        self.witness_playing: bool = False
        self.feedback_path = Path(self.kernel_cfg.feedback_log)
        self.feedback_count: int = 0

        self.session_id = session_id or make_session_id()
        ev_path = Path(self.kernel_cfg.log_dir) / self.session_id / "events.jsonl" if self.kernel_cfg.log_dir else None
        self.events = EventLogger(ev_path, session_id=self.session_id)

        self._lock = threading.RLock()
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None

        if self.world_cfg.challenge_mode == "mixed" or (self.world_cfg.challenge_mode == "coop" and self.world_cfg.depth >= 4):
            self.world_cfg.n_agents = max(int(self.world_cfg.n_agents), 3)
        self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
        self.human_seat: str | None = human_seat if human_seat in self.world.seats else None
        self.human_budget = EnergyBudget.from_config(self.kernel_cfg)
        self.human_openness: float = 0.65
        self._human_force: np.ndarray = np.zeros(2, dtype=np.float32)
        self._human_holding_still: bool = False
        self._presence_breath_ticks: int = 0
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
        if self.world_cfg.challenge_mode == "rival":
            self.seat_versions["B"] = "rival"
            self.seat_partners["B"] = FieldPartner(persona="rival")
        elif self.world_cfg.challenge_mode == "mixed" or (self.world_cfg.challenge_mode == "coop" and self.world_cfg.depth >= 4):
            role_c = "deceptive" if self.world_cfg.depth >= 5 else "rival"
            self.seat_versions["C"] = role_c
            self.seat_partners["C"] = FieldPartner(persona=role_c)
        self.mirror = AttractorMirror(window=200, n_bins=8)

        self.obs: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self._last_births: list[dict[str, Any]] = []
        self._last_dissolved: list[str] = []
        self._reset_space(seed=self.world_cfg.seed, carry_memory=False)
        self.events.emit(
            "session_start",
            human_seat=self.human_seat,
            clock_mode=self.clock_mode,
            world_config=self.world_cfg.to_dict(),
            agent_config=self.agent_cfg.to_dict(),
            layout=self.world.static_layout(),
        )
        if self.clock_mode in ("presence", "live"):
            self._ensure_loop_running()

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
            if v in ("deceptive", "resonant", "rival"):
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
            self.agents[s].sync_vitality(self.world.energies[s], self.world.alive[s], self.world.generations[s])
            self.events.emit("version_change", seat=s, version=v)
            return self.snapshot()

    def _sync_all_vitality(self) -> None:
        if self.human_seat is not None:
            self.human_budget.sync_from(self.world.energies[self.human_seat], self.world.alive[self.human_seat])
        for s in self.world.seats:
            self.agents[s].sync_vitality(self.world.energies[s], self.world.alive[s], self.world.generations[s])

    def _reset_space(self, *, seed: int | None = None, carry_memory: bool = False) -> None:
        self.field.reset(seats=self.world.seats, r_min=self.kernel_cfg.hear_radius_min, r_max=self.kernel_cfg.hear_radius_max)
        self._human_force = np.zeros(2, dtype=np.float32)
        self._human_holding_still = False
        self._presence_breath_ticks = 0
        self._pending_wave = None
        self._last_births = []
        self._last_dissolved = []
        self.obs, self.info = self.world.reset(seed=seed)
        for s in self.world.seats:
            self.agents[s].reset_episode(
                carry_memory=(carry_memory and self.kernel_cfg.carry_memory),
                decay=self.kernel_cfg.memory_decay,
                energy=self.world.energies[s],
                alive=self.world.alive[s],
            )
            if s in self.seat_partners:
                self.seat_partners[s].reset()
        self._sync_all_vitality()
        zero_w = np.zeros(self.agent_cfg.msg_dim, dtype=np.float32)
        for s in self.world.seats:
            if self.world.alive[s]:
                h_snap = self.agents[s].h.clone()
                self.agents[s].act_and_inspect(self.obs[s], zero_w, silent_ticks=0, deterministic=True)
                self.agents[s].h = h_snap

    def _ensure_loop_running(self) -> None:
        if self._async_thread is not None and self._async_thread.is_alive():
            return
        self._async_stop.clear()
        self._async_thread = threading.Thread(target=self._async_loop, name="omi-presence", daemon=True)
        self._async_thread.start()

    def set_clock_mode(self, mode: str, *, witness_playing: bool | None = None) -> dict[str, Any]:
        with self._lock:
            self.clock_mode = _norm_clock_mode(mode)
            self.kernel_cfg.clock_mode = self.clock_mode  # type: ignore[assignment]
            if witness_playing is not None:
                self.witness_playing = bool(witness_playing)
            if self.clock_mode in ("presence", "live"):
                self._ensure_loop_running()
            else:
                self._stop_loop_unlocked()
            return self.snapshot()

    def start_async(self) -> None:
        self.set_clock_mode("live")

    def stop_async(self) -> None:
        with self._lock:
            self.clock_mode = "step"
            self.kernel_cfg.clock_mode = "step"
            th = self._stop_loop_unlocked()
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def _stop_loop_unlocked(self) -> threading.Thread | None:
        self._async_stop.set()
        th = self._async_thread
        self._async_thread = None
        return th

    def close(self) -> None:
        with self._lock:
            th = self._stop_loop_unlocked()
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def is_paused(self) -> bool:
        """True whenever spacetime is resting in lossless stillness (dt = 0)."""
        if self.clock_mode == "step":
            return True
        if self.clock_mode == "live":
            return False
        # clock_mode == "presence"
        if self.human_seat is None:
            return not self.witness_playing
        has_force = float(np.linalg.norm(self._human_force)) > 1e-3
        has_wave = self._pending_wave is not None
        return not (has_force or has_wave or self._human_holding_still or self._presence_breath_ticks > 0)

    def _async_loop(self) -> None:
        while not self._async_stop.is_set():
            if self._async_stop.wait(timeout=max(0.08, self.kernel_cfg.tick_interval_ms / 1000.0)):
                break
            with self._lock:
                if self.clock_mode == "step":
                    continue
                if self.is_paused():
                    continue
                if self._presence_breath_ticks > 0:
                    self._presence_breath_ticks -= 1
                self.tick(human_force=self._human_force)

    def set_human_force(
        self,
        force: list[float] | tuple[float, float] | None,
        *,
        holding_still: bool | None = None,
        breath: int | None = None,
    ) -> None:
        with self._lock:
            if force is None:
                self._human_force = np.zeros(2, dtype=np.float32)
            else:
                self._human_force = np.clip(np.asarray(force, dtype=np.float32).reshape(2), -1.0, 1.0)
            if holding_still is not None:
                self._human_holding_still = bool(holding_still)
            if breath is not None and int(breath) > 0:
                self._presence_breath_ticks = max(self._presence_breath_ticks, min(20, int(breath)))

    def embody_human(self) -> dict[str, Any]:
        """Re-embody a dissolved human seat strictly out of conserved ambient_energy."""
        with self._lock:
            if self.human_seat is not None and not self.world.alive.get(self.human_seat, False):
                if self.world.embody_seat(self.human_seat):
                    self._sync_all_vitality()
                    self._presence_breath_ticks = max(self._presence_breath_ticks, 4)
                    self.events.emit("embody", seat=self.human_seat, energy=round(self.world.energies[self.human_seat], 3))
            return self.snapshot()

    def set_human_seat(self, seat: str | None) -> dict[str, Any]:
        with self._lock:
            if seat is not None and seat not in self.world.seats:
                raise ValueError(f"Seat '{seat}' not in active seats {self.world.seats}")
            self.human_seat = seat
            self._human_force = np.zeros(2, dtype=np.float32)
            self._human_holding_still = False
            self._presence_breath_ticks = 0
            self._pending_wave = None
            if seat is None:
                # Stepping out to Witness lets user play/pause freely; start gently playing
                self.witness_playing = True
            else:
                self.witness_playing = False
            self._sync_all_vitality()
            self.events.emit("seat_change", human_seat=self.human_seat)
            return self.snapshot()

    def set_tension(self, tension: float) -> dict[str, Any]:
        with self._lock:
            self.world.set_tension(float(tension))
            self.events.emit("tension", tension=round(self.world.tension, 3))
            return self.snapshot()

    def set_depth_or_mode(
        self,
        *,
        depth: int | None = None,
        challenge_mode: str | None = None,
    ) -> dict[str, Any]:
        """Advance or switch adaptive depth & coop/mixed/rival mode while carrying adapted agent minds forward."""
        with self._lock:
            if depth is not None:
                self.world_cfg.depth = max(1, int(depth))
            if challenge_mode is not None:
                m = challenge_mode.strip().lower()
                if m in ("coop", "mixed", "rival"):
                    self.world_cfg.challenge_mode = m  # type: ignore[assignment]
            mode = self.world_cfg.challenge_mode
            d = self.world_cfg.depth
            want_n = 3 if (mode == "mixed" or (mode == "coop" and d >= 4)) else 2
            self.world_cfg.n_agents = max(want_n, 2)
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            self._reset_space(seed=None, carry_memory=True)
            # Seat rival role automatically when Mixed/Rival or Depth >= 4
            if mode == "rival":
                self.set_seat_version("B", "rival")
            elif mode == "mixed" or (mode == "coop" and d >= 4):
                self.set_seat_version("C", "deceptive" if d >= 5 else "rival")
            elif self.seat_versions.get("B") == "rival":
                self.set_seat_version("B", "from-0")
            self.events.emit("depth_change", depth=d, challenge_mode=mode, n_agents=self.world.initial_alive)
            return self.snapshot()

    def reset(
        self,
        *,
        backend: str | None = None,
        n_agents: int | None = None,
        depth: int | None = None,
        challenge_mode: str | None = None,
        tension: float | None = None,
        reward_mode: str | None = None,
        human_seat: str | None | object = ...,
        seed: int | None = None,
        reset_agent: bool = False,
        checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            backend_changed = backend is not None and backend != self.world_cfg.backend
            if backend is not None:
                self.world_cfg.backend = backend  # type: ignore[assignment]
            if n_agents is not None:
                self.world_cfg.n_agents = max(2, min(4, int(n_agents)))
            if depth is not None:
                self.world_cfg.depth = max(1, int(depth))
            if challenge_mode is not None and challenge_mode in ("coop", "mixed", "rival"):
                self.world_cfg.challenge_mode = challenge_mode  # type: ignore[assignment]
            if tension is not None:
                self.world_cfg.tension = float(np.clip(tension, 0.0, 1.0))
            if reward_mode is not None:
                self.world_cfg.reward_mode = reward_mode  # type: ignore[arg-type]
            self.world_cfg.seed = seed

            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            if human_seat is not ...:
                self.human_seat = human_seat if (human_seat in self.world.seats) else None  # type: ignore[assignment]
            elif self.human_seat is not None and self.human_seat not in self.world.seats:
                self.human_seat = "A"

            if backend_changed or reset_agent:
                self._build_agents(checkpoint=checkpoint)
                self.mirror.reset()
            elif checkpoint is not None:
                for s in self.world.seats:
                    self.agents[s].load(checkpoint)

            self._reset_space(seed=seed, carry_memory=not (reset_agent or backend_changed))
            self.events.emit(
                "reset",
                backend=self.world_cfg.backend,
                depth=self.world.depth,
                challenge_mode=self.world.challenge_mode,
                n_agents=self.world.initial_alive,
                tension=round(self.world.tension, 3),
                layout=self.world.static_layout(),
            )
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
            if self.human_seat is None or not self.world.alive.get(self.human_seat, False):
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
            self._pending_wave = payload
            # Breathe 6 smooth ticks so the wave travels, reflects echoes & Omi responds, then settle to stillness!
            self._presence_breath_ticks = max(self._presence_breath_ticks, 6)
            if emit_immediately:
                return self.tick(human_force=self._human_force)
            return self.snapshot()

    def _prepare_human_wave(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if self.human_seat is None or not self.world.alive.get(self.human_seat, False):
            return None
        if not self.human_budget.can_emit(0.0):
            return None
        amp_eff = min(float(payload["amp"]), self.human_budget.max_affordable_amp())
        if amp_eff < 0.05:
            return None
        e_wave = self.human_budget.cost_for_amp(amp_eff)
        orig = self.world.pos[self.human_seat].tolist()
        self.mirror.record_emission(tick=self.field.tick, sender=self.human_seat, amp=amp_eff, wave=payload["wave"], force=self._human_force)
        self.events.emit(
            "wave",
            tick=self.field.tick,
            sender=self.human_seat,
            amp=round(amp_eff, 3),
            energy=round(e_wave, 4),
            wave=[round(float(v), 3) for v in payload["wave"]],
            note=payload.get("note", ""),
        )
        return {
            "sender": self.human_seat,
            "amp": amp_eff,
            "wave": payload["wave"],
            "origin": orig,
            "radius": self.field.radius_for_amp(amp_eff),
            "energy": e_wave,
            "note": payload.get("note", ""),
            "meta": {"label": f"You ({self.human_seat})"},
        }

    def _apply_birth_lineage(self, birth_events: list[dict[str, Any]]) -> None:
        for b in birth_events:
            child = str(b["seat"])
            parents = list(b.get("parents", []))
            gen = int(b.get("generation", 0))
            self.seat_partners.pop(child, None)
            if parents:
                neural_parents = [
                    self.agents[p]
                    for p in parents
                    if p != self.human_seat and p not in self.seat_partners and p in self.agents
                ]
                if neural_parents:
                    self.agents[child].inherit_weights_from(
                        neural_parents,
                        mutation_std=0.015,
                        generation=gen,
                        label=f"Omi-{child} (gen {gen} · {b['kind']})",
                    )
                    self.seat_versions[child] = self.seat_versions.get(parents[0], "from-0")
                else:
                    self.agents[child] = AgenticOmi(
                        self.world.observation_space,
                        self.world.action_space,
                        agent_cfg=self.agent_cfg,
                        kernel_cfg=self.kernel_cfg,
                        label=f"Omi-{child} (gen {gen} · from-0)",
                    )
                    self.seat_versions[child] = "from-0"
            else:
                self.agents[child] = AgenticOmi(
                    self.world.observation_space,
                    self.world.action_space,
                    agent_cfg=self.agent_cfg,
                    kernel_cfg=self.kernel_cfg,
                    label=f"Omi-{child} (genesis)",
                )
                self.seat_versions[child] = "from-0"
            self.agents[child].sync_vitality(self.world.energies[child], True, gen)
            self.events.emit("birth", tick=self.field.tick, **b)

    def tick(
        self,
        *,
        human_force: list[float] | np.ndarray | None = None,
        human_wave: list[float] | None = None,
        human_amp: float | None = None,
        human_text: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            self._sync_all_vitality()
            hf = (
                np.clip(np.asarray(human_force, dtype=np.float32).reshape(2), -1.0, 1.0)
                if human_force is not None
                else self._human_force
            )
            emitted_waves: list[dict[str, Any]] = []

            if self.human_seat is not None and self.world.alive.get(self.human_seat, False):
                pend = self._pending_wave
                self._pending_wave = None
                if human_wave is not None or human_amp is not None or (human_text or "").strip():
                    if (human_text or "").strip() and human_wave is None:
                        wv, ta = project_text_to_wave(human_text, wave_dim=self.agent_cfg.wave_dim)
                        pend = {"amp": ta if human_amp is None else float(human_amp), "wave": wv.tolist(), "note": human_text.strip()}
                    else:
                        pend = {"amp": 0.65 if human_amp is None else float(human_amp), "wave": list(human_wave or [1.0, 0.0, 0.0, 0.0]), "note": (human_text or "").strip()}
                if pend is not None:
                    hw = self._prepare_human_wave(pend)
                    if hw is not None:
                        emitted_waves.append(hw)

            decisions: dict[str, dict[str, Any]] = {}
            heard_ev: dict[str, Any] = {}
            heard_vec: dict[str, np.ndarray] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            field_dirs: dict[str, tuple[float, float]] = {}
            gate_means: dict[str, float] = {}
            peer_openness: dict[str, float] = {}
            actions: dict[str, Any] = {}

            for s in self.world.alive_seats:
                ev, vec, pdir, fdir = self.field.perceive_for(s, self.world.pos[s])
                heard_ev[s] = ev
                heard_vec[s] = vec
                if s == self.human_seat:
                    hear_dirs[s] = (pdir[0] * self.human_openness, pdir[1] * self.human_openness)
                    field_dirs[s] = (fdir[0] * self.human_openness, fdir[1] * self.human_openness)
                    gate_means[s] = self.human_openness
                    peer_openness[s] = self.human_openness
                    actions[s] = hf
                elif s in self.seat_partners:
                    hear_dirs[s] = pdir
                    field_dirs[s] = fdir
                    gate_means[s] = 0.65
                    peer_openness[s] = 0.65
                    partner = self.seat_partners[s]
                    partner.observe_wave_dir(pdir, fdir)
                    v = self.world.get_seat_view(s)
                    pw = partner.maybe_wave(v, self.world.step_count, self.world.rng)
                    act_p = partner.act(v, self.world.rng)
                    actions[s] = act_p
                    self.obs[s] = self.world.get_obs(s, hear_dir=pdir, field_dir=fdir)
                    self.mirror.record_response(heard_wave=(ev.wave if ev is not None else None), listener_force=act_p)
                    if pw is not None and self.agents[s].budget.can_emit(0.0):
                        pa = min(float(pw[0]), self.agents[s].budget.max_affordable_amp())
                        if pa >= 0.05:
                            pe = self.agents[s].budget.cost_for_amp(pa)
                            emitted_waves.append(
                                {
                                    "sender": s,
                                    "amp": pa,
                                    "wave": pw[1],
                                    "origin": self.world.pos[s].tolist(),
                                    "radius": self.field.radius_for_amp(pa),
                                    "energy": pe,
                                    "meta": {"label": f"Omi-{s} ({self.seat_versions[s]})"},
                                }
                            )
                            self.mirror.record_emission(tick=self.field.tick, sender=s, amp=pa, wave=pw[1], force=act_p)
                else:
                    hear_dirs[s] = pdir
                    field_dirs[s] = fdir
                    obs_s = self.world.get_obs(s, hear_dir=pdir, field_dir=fdir)
                    self.obs[s] = obs_s
                    dec = self.agents[s].act_and_inspect(obs_s, vec, silent_ticks=self.field.silent_since.get(s, 0), deterministic=False)
                    decisions[s] = dec
                    actions[s] = dec["force_action"]
                    gate_means[s] = float(dec["gate_val"])
                    peer_openness[s] = float(dec["gate_peer_mean"])
                    self.mirror.record_gate(s, dec["probabilities"]["gate"]["channels"])
                    self.mirror.record_response(heard_wave=(ev.wave if ev is not None else None), listener_force=dec["force_action"])
                    if dec["emitted"] and dec["amp"] >= 0.05:
                        emitted_waves.append(
                            {
                                "sender": s,
                                "amp": float(dec["amp"]),
                                "wave": dec["wave"],
                                "origin": self.world.pos[s].tolist(),
                                "radius": self.field.radius_for_amp(float(dec["amp"])),
                                "energy": float(dec["wave_energy"]),
                                "meta": {"label": f"Omi-{s}", "gate": dec["probabilities"]["gate"]["value"], "self_activated": heard_ev[s] is None},
                            }
                        )
                        self.mirror.record_emission(tick=self.field.tick, sender=s, amp=float(dec["amp"]), wave=dec["wave"], force=dec["force_action"])

            next_obs, rewards, _, _, info = step_conserved_universe(
                self.world,
                self.field,
                actions=actions,
                emitted_waves=emitted_waves,
                gate_means=gate_means,
                peer_openness=peer_openness,
                hear_dirs=hear_dirs,
                field_dirs=field_dirs,
            )

            # Sync exact conserved vitality & process any birth lineage / dissolution events
            self._last_births = list(info.get("birth_events", []))
            self._last_dissolved = list(info.get("dissolved_seats", []))
            if self._last_births:
                self._apply_birth_lineage(self._last_births)
            for ds in self._last_dissolved:
                self.events.emit("dissolve", tick=self.field.tick, seat=ds)
            self._sync_all_vitality()

            # Continual learning for living neural Omis (including final dissolution transition!)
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
                    new_energy=self.world.energies[s],
                    alive_after=self.world.alive[s],
                    done=(not self.world.alive[s]),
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
                ledger=info["energy_ledger"],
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
                n_agents=max(2, len(self.world.alive_seats)),
                max_seats=self.world.max_seats,
                tension=self.world.tension,
                max_steps=90,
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
            wave_e = self.field.total_wave_energy()
            h_alive = bool(self.human_seat is not None and self.world.alive.get(self.human_seat, False))
            can_reembody = bool(
                self.human_seat is not None
                and not h_alive
                and self.world.ambient_energy >= float(self.kernel_cfg.energy_birth) + 0.04
            )
            return {
                "tick": self.field.tick,
                "depth": self.world.depth,
                "challenge_mode": self.world.challenge_mode,
                "stage_cleared": self.world.stage_cleared,
                "cores_unlocked": self.world.cores_unlocked,
                "cores_total": len(self.world.cores),
                "clock_mode": self.clock_mode,
                "is_paused": self.is_paused(),
                "witness_playing": self.witness_playing,
                "tick_interval_ms": self.kernel_cfg.tick_interval_ms,
                "n_agents": len(self.world.alive_seats),
                "initial_alive": self.world.initial_alive,
                "max_seats": self.world.max_seats,
                "seats": list(self.world.seats),
                "alive": dict(self.world.alive),
                "generations": dict(self.world.generations),
                "tension": round(self.world.tension, 3),
                "ambient_energy": round(float(self.world.ambient_energy), 4),
                "field_energy": round(self.world.field_energy, 3),
                "energy_ledger": self.world.energy_ledger(wave_energy=wave_e),
                "human_seat": self.human_seat,
                "human_alive": h_alive,
                "can_reembody": can_reembody,
                "human_energy": round(self.human_budget.energy, 3),
                "human_energy_cap": round(self.human_budget.max_energy, 3),
                "human_openness": round(self.human_openness, 3),
                "seat_versions": dict(self.seat_versions),
                "online_learn": self.online_learn,
                "reward_mode": self.world_cfg.reward_mode,
                "birth_events": list(self._last_births),
                "dissolved_seats": list(self._last_dissolved),
                "views": self.world.get_views(),
                "waves": self.field.active_waves(),
                "audible_waves": {
                    s: (self.field.audible_waves_for(s, self.world.pos[s]) if self.world.alive.get(s, False) else [])
                    for s in self.world.seats
                },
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
