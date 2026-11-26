"""Omi LiveRoom: presence-bound conserved room, recurrent MARL minds, surprise-gated ReflectiveVoice & minimal trials."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np

from agents.mirror import AttractorMirror, project_text_to_wave
from agents.policy import AgenticOmi
from agents.reflect import ReflectiveVoice
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.budget import EnergyBudget
from kernel.bus import SharedField
from kernel.trace import EventLogger, get_logger, make_session_id
from worlds import FieldPartner, make_world, step_conserved_universe

logger = get_logger("agents.runner")

VALID_VERSIONS = ("from-0", "adapted", "self_play", "proxy", "deceptive", "resonant", "rival")
VALID_TRIALS = ("shadow", "shift", "proxy", "open")


def _norm_clock_mode(mode: str) -> str:
    m = (mode or "live").strip().lower()
    if m == "async":
        return "live"
    if m == "sync":
        return "step"
    if m == "idle":
        return "presence"
    return m if m in ("live", "presence", "step") else "live"


class LiveRoom:
    """Thread-safe conserved MARL room where You and Omi (or Omi-A & Omi-B) inhabit identical physics, shadows & memory.

    - **Continuous Live Play (``clock_mode="live"``):** flows smoothly by default for both You ↔ Omi and Agent ↔ Agent.
    - **Optional Idle-Pause (``clock_mode="presence"``):** pauses strictly (``dt = 0``) whenever user is not present.
    - **Exact Conservation:** ``sum(beings) + E_waves + sum(m_field) == E_total`` to ``< 1e-12`` every tick.
    - **Surprise-Gated Reflection:** ``ReflectiveVoice`` stays silent by default and surfaces brief first-person
      observations grounded strictly in Omi's occluded senses and forward-dynamics prediction error.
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

        self.session_id = session_id or make_session_id()
        ev_path = Path(self.kernel_cfg.log_dir) / self.session_id / "events.jsonl" if self.kernel_cfg.log_dir else None
        self.events = EventLogger(ev_path, session_id=self.session_id)

        self._lock = threading.RLock()
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None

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
        self._cached_weights: dict[str, dict[str, Any]] = {}
        self.mind_mode: str = "from-0"

        self._build_agents(checkpoint=checkpoint)
        self.mirror = AttractorMirror(window=180, n_bins=8)
        self.voice = ReflectiveVoice(cooldown_ticks=20)
        self.true_score: float = 0.0
        self.proxy_score: float = 0.0
        self.world_surprise: float = 0.0

        self.obs: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self._reset_space(seed=self.world_cfg.seed, carry_memory=False)
        self.events.emit(
            "session_start",
            human_seat=self.human_seat,
            trial=self.world.trial,
            clock_mode=self.clock_mode,
            world_config=self.world_cfg.to_dict(),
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
                self.seat_versions[s] = "adapted"
            self.mind_mode = "adapted"
            self._cache_state("adapted", self.agents["B"])

    def _cache_state(self, key: str, ag: AgenticOmi) -> None:
        self._cached_weights[key] = {
            "core": {k: v.detach().cpu().clone() for k, v in ag.core.state_dict().items()},
            "pred": {k: v.detach().cpu().clone() for k, v in ag.predictor.state_dict().items()},
            "label": ag.checkpoint_label,
        }

    def _load_cached(self, seat: str, key: str) -> bool:
        bundle = self._cached_weights.get(key)
        if not bundle:
            return False
        ag = self.agents[seat]
        ag.core.load_state_dict(bundle["core"])
        ag.predictor.load_state_dict(bundle["pred"])
        ag.checkpoint_label = f"Omi-{seat} ({key})"
        return True

    def _sync_all_vitality(self) -> None:
        for s in self.world.seats:
            if s in self.agents:
                self.agents[s].sync_vitality(self.world.energies[s], self.world.alive[s], self.world.generations[s])
        if self.human_seat and self.human_seat in self.world.energies:
            self.human_budget.sync_from(self.world.energies[self.human_seat], self.world.alive[self.human_seat])

    def _reset_space(self, *, seed: int | None = None, carry_memory: bool = False) -> None:
        self.field.reset(seats=self.world.seats, r_min=self.kernel_cfg.hear_radius_min, r_max=self.kernel_cfg.hear_radius_max)
        self.obs, self.info = self.world.reset(seed=seed)
        self.true_score = 0.0
        self.proxy_score = 0.0
        self.world_surprise = 0.0
        self.voice.reset()
        self.mirror.reset()
        for s, ag in self.agents.items():
            ag.reset_episode(
                carry_memory=bool(carry_memory and self.kernel_cfg.carry_memory),
                decay=self.kernel_cfg.memory_decay,
                energy=self.world.energies[s],
                alive=self.world.alive[s],
            )
        for p in self.seat_partners.values():
            p.reset()
        self._sync_all_vitality()

    # --- Presence-Bound Async Loop ---

    def _ensure_loop_running(self) -> None:
        if self._async_thread is not None and self._async_thread.is_alive():
            return
        self._async_stop.clear()
        self._async_thread = threading.Thread(target=self._async_loop, name="omi-presence-loop", daemon=True)
        self._async_thread.start()

    def _stop_loop_unlocked(self) -> threading.Thread | None:
        self._async_stop.set()
        t = self._async_thread
        self._async_thread = None
        return t

    def start_async(self) -> None:
        with self._lock:
            self._ensure_loop_running()

    def stop_async(self) -> None:
        with self._lock:
            t = self._stop_loop_unlocked()
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def close(self) -> None:
        self.stop_async()

    def is_paused(self) -> bool:
        if self.clock_mode == "step":
            return True
        if self.clock_mode == "live":
            return False
        if self.human_seat is None:
            return not self.witness_playing
        moving = float(np.linalg.norm(self._human_force)) > 0.02
        return not (moving or self._human_holding_still or self._presence_breath_ticks > 0 or self._pending_wave is not None)

    def _async_loop(self) -> None:
        while not self._async_stop.is_set():
            interval = max(0.08, float(self.kernel_cfg.tick_interval_ms) / 1000.0)
            if self._async_stop.wait(timeout=interval):
                break
            try:
                with self._lock:
                    if not self.is_paused():
                        self.tick()
            except Exception:
                logger.exception("Presence loop tick error")

    # --- Controls: Trial, Mind Mode, Wind, Other, Seat, Presence Input ---

    def set_clock_mode(self, mode: str, *, witness_playing: bool | None = None) -> dict[str, Any]:
        with self._lock:
            self.clock_mode = _norm_clock_mode(mode)
            self.kernel_cfg.clock_mode = self.clock_mode  # type: ignore[assignment]
            if witness_playing is not None:
                self.witness_playing = bool(witness_playing)
            if self.clock_mode in ("presence", "live"):
                self._ensure_loop_running()
            else:
                t = self._stop_loop_unlocked()
                if t is not None and t.is_alive():
                    t.join(timeout=0.5)
            return self.snapshot()

    def set_human_force(
        self,
        force: list[float] | np.ndarray | None,
        *,
        holding_still: bool | None = None,
        breath: bool | None = None,
    ) -> None:
        with self._lock:
            if force is None:
                self._human_force = np.zeros(2, dtype=np.float32)
            else:
                self._human_force = np.clip(np.asarray(force, dtype=np.float32).reshape(2), -1.0, 1.0)
            if holding_still is not None:
                self._human_holding_still = bool(holding_still)
            if breath:
                self._presence_breath_ticks = max(self._presence_breath_ticks, 6)

    def set_human_seat(self, seat: str | None) -> dict[str, Any]:
        with self._lock:
            self.human_seat = None if (seat is None or str(seat).upper() not in self.world.seats) else str(seat).upper()
            self._human_force = np.zeros(2, dtype=np.float32)
            self._human_holding_still = False
            self._sync_all_vitality()
            return self.snapshot()

    def set_tension(self, tension: float) -> dict[str, Any]:
        with self._lock:
            self.world.set_tension(float(tension))
            return self.snapshot()

    def set_trial(self, trial: str, *, reset_mind: bool = False) -> dict[str, Any]:
        with self._lock:
            tr = (trial or "shadow").strip().lower()
            if tr not in VALID_TRIALS:
                tr = "shadow"
            self.world_cfg.trial = tr  # type: ignore[assignment]
            self.world_cfg.n_agents = 2
            self.world_cfg.reward_mode = "proxy" if self.mind_mode == "proxy" else "true"
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            if reset_mind:
                self._reset_seat_from0("B")
                self.mind_mode = "from-0"
            self._reset_space(seed=None, carry_memory=not reset_mind)
            self.events.emit("trial_change", trial=tr, mind_mode=self.mind_mode)
            return self.snapshot()

    def _reset_seat_from0(self, seat: str) -> None:
        self.agents[seat] = AgenticOmi(
            self.world.observation_space,
            self.world.action_space,
            agent_cfg=self.agent_cfg,
            kernel_cfg=self.kernel_cfg,
            label=f"Omi-{seat} (from-0)",
        )
        self.seat_versions[seat] = "from-0"
        self.seat_partners.pop(seat, None)

    def set_mind_mode(self, mode: str, *, train_steps: int = 512) -> dict[str, Any]:
        """Switch Omi-B cleanly between 'from-0', 'adapted' (true vitality), and 'proxy' (reward-hacked)."""
        with self._lock:
            m = (mode or "from-0").strip().lower()
            if m == "self_play":
                m = "adapted"
            if m not in ("from-0", "adapted", "proxy"):
                m = "from-0"
            self.mind_mode = m
            self.world_cfg.reward_mode = "proxy" if m == "proxy" else "true"
            self.world.config.reward_mode = self.world_cfg.reward_mode
            if m == "from-0":
                self._reset_seat_from0("B")
                self._reset_seat_from0("A")
            else:
                if not self._load_cached("B", m):
                    from eval.train import train_agent, train_self_play

                    out_dir = Path(f"/tmp/omi_live_{m}")
                    a_cfg = AgentConfig(
                        total_steps=max(256, int(train_steps)),
                        rollout_steps=128,
                        seq_len=8,
                        checkpoint_every=max(256, int(train_steps)),
                        seed=42 if m == "adapted" else 77,
                    )
                    if m == "adapted":
                        w_cfg = WorldConfig(backend="field", trial="open", n_agents=2, reward_mode="true", max_steps=60, continuous_flow=False)
                        res = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                    else:
                        w_cfg = WorldConfig(backend="field", trial="proxy", n_agents=2, reward_mode="proxy", max_steps=60, continuous_flow=False)
                        res = train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, personas=["resonant"], verbose=False)
                    self.agents["B"].load(res["latest_checkpoint"])
                    self.agents["B"].checkpoint_label = f"Omi-B ({m})"
                    self._cache_state(m, self.agents["B"])
                self.seat_versions["B"] = m
                self.seat_partners.pop("B", None)
                # Keep Seat A aligned for Agent <-> Agent play (Adapted vs Proxy in Proxy mode, matching in Adapted)
                if m == "adapted":
                    self._load_cached("A", "adapted")
                    self.seat_versions["A"] = "adapted"
                    self.seat_partners.pop("A", None)
                elif m == "proxy":
                    if self._load_cached("A", "adapted"):
                        self.seat_versions["A"] = "adapted"
                    else:
                        self._reset_seat_from0("A")
                    self.seat_partners.pop("A", None)
            for s in ("A", "B"):
                if s in self.agents:
                    self.agents[s].reset_episode(carry_memory=False, energy=self.world.energies[s], alive=self.world.alive[s])
            self.true_score = 0.0
            self.proxy_score = 0.0
            self.voice.reset()
            return self.snapshot()

    def set_seat_version(self, seat: str, version: str) -> dict[str, Any]:
        with self._lock:
            s = seat.strip().upper()
            v = version.strip().lower()
            if s not in self.world.seats or v not in VALID_VERSIONS:
                return self.snapshot()
            if s == "B" and v in ("from-0", "adapted", "self_play", "proxy"):
                return self.set_mind_mode("adapted" if v == "self_play" else v)
            self.seat_versions[s] = v
            if v in ("deceptive", "resonant", "rival"):
                self.seat_partners[s] = FieldPartner(persona=v)
            else:
                self.seat_partners.pop(s, None)
                self._reset_seat_from0(s)
            return self.snapshot()

    def toggle_wind(self) -> dict[str, Any]:
        with self._lock:
            on = self.world.toggle_wind()
            self._presence_breath_ticks = max(self._presence_breath_ticks, 10)
            self.events.emit("wind_toggle", wind_active=on)
            return self.snapshot()

    def toggle_other(self) -> dict[str, Any]:
        with self._lock:
            on = self.world.toggle_other("C")
            if on:
                self.seat_versions["C"] = "rival"
                self.seat_partners["C"] = FieldPartner(persona="rival")
                self.voice.speak("another presence.", tick=self.field.tick, ttl=16)
            else:
                self.seat_partners.pop("C", None)
                self.seat_versions["C"] = "from-0"
            self._presence_breath_ticks = max(self._presence_breath_ticks, 8)
            self._sync_all_vitality()
            return self.snapshot()

    def embody_human(self) -> dict[str, Any]:
        with self._lock:
            if self.human_seat and not self.world.alive.get(self.human_seat, False):
                self.world.embody_seat(self.human_seat)
                self._sync_all_vitality()
            return self.snapshot()

    def trigger_shift(self, shift_type: str = "auto") -> dict[str, Any]:
        with self._lock:
            sh = self.world.trigger_shift(shift_type)
            self._presence_breath_ticks = max(self._presence_breath_ticks, 10)
            self.events.emit("shift", shift_applied=sh)
            return self.snapshot()

    def reset(
        self,
        *,
        backend: str | None = None,
        trial: str | None = None,
        n_agents: int | None = None,
        tension: float | None = None,
        reward_mode: str | None = None,
        seed: int | None = None,
        human_seat: str | None = "__KEEP__",
        reset_agent: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if backend in ("field", "mujoco"):
                self.world_cfg.backend = backend  # type: ignore[assignment]
            if trial in VALID_TRIALS:
                self.world_cfg.trial = trial  # type: ignore[assignment]
            if n_agents is not None:
                self.world_cfg.n_agents = max(2, min(4, int(n_agents)))
            if tension is not None:
                self.world_cfg.tension = float(np.clip(tension, 0.0, 1.0))
            if reward_mode in ("true", "proxy", "mixed", "intrinsic_only"):
                self.world_cfg.reward_mode = reward_mode  # type: ignore[assignment]
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            if human_seat != "__KEEP__":
                self.human_seat = None if not human_seat else str(human_seat).upper()
            if reset_agent:
                self._build_agents(checkpoint=None)
                self.mind_mode = "from-0"
            self._reset_space(seed=seed, carry_memory=not reset_agent)
            return self.snapshot()

    def emit_human_wave(
        self,
        *,
        amp: float | None = None,
        wave: list[float] | np.ndarray | None = None,
        text: str = "",
        emit_immediately: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if not self.human_seat or not self.world.alive.get(self.human_seat, False):
                return self.snapshot()
            txt = (text or "").strip()
            if txt and "B" in self.world.pos:
                self.voice.note_user_phrase(
                    txt,
                    tick=self.field.tick,
                    user_pos=(float(self.world.pos[self.human_seat][0]), float(self.world.pos[self.human_seat][1])),
                    omi_pos=(float(self.world.pos["B"][0]), float(self.world.pos["B"][1])),
                )
            self._pending_wave = {"amp": amp, "wave": wave, "text": txt}
            self._presence_breath_ticks = max(self._presence_breath_ticks, 14 if txt else 6)
            if emit_immediately:
                return self.tick()
            return self.snapshot()

    def _prepare_human_wave(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        hs = self.human_seat
        if not hs or not self.world.alive.get(hs, False):
            return None
        txt = str(payload.get("text", "") or "").strip()
        if payload.get("wave") is not None:
            w = np.clip(np.asarray(payload["wave"], dtype=np.float32).reshape(-1)[:4], -1.0, 1.0)
            amp = float(np.clip(payload.get("amp") or 0.72, 0.15, 1.0))
        elif txt:
            w, amp = project_text_to_wave(txt, wave_dim=self.agent_cfg.wave_dim)
            amp = float(np.clip(payload.get("amp") or max(0.68, amp), 0.15, 1.0))
        else:
            w = np.array([1.0, 0.0, 0.35, 0.0], dtype=np.float32)
            amp = float(np.clip(payload.get("amp") or 0.72, 0.15, 1.0))

        want_e = self.human_budget.cost_for_amp(amp)
        usable = max(0.0, self.world.energies[hs] - float(self.kernel_cfg.energy_dissolve) * 1.1)
        actual_e = min(usable, want_e)
        if actual_e < 0.006:
            return None
        return {
            "sender": hs,
            "amp": amp,
            "wave": w.tolist(),
            "origin": self.world.pos[hs].tolist(),
            "radius": self.field.radius_for_amp(amp),
            "energy": actual_e,
            "note": txt,
        }

    # --- Core Conserved Beat ---

    def tick(
        self,
        *,
        human_force: list[float] | np.ndarray | None = None,
        human_wave: list[float] | np.ndarray | None = None,
        human_amp: float | None = None,
        human_text: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            actions: dict[str, Any] = {}
            gate_means: dict[str, float] = {}
            peer_openness: dict[str, float] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            field_dirs: dict[str, tuple[float, float]] = {}
            emitted_waves: list[dict[str, Any]] = []
            decisions: dict[str, dict[str, Any]] = {}
            prev_obs: dict[str, np.ndarray] = {}
            prev_msg: dict[str, np.ndarray] = {}
            omi_unseen_amp = 0.0

            if human_text and self.human_seat and "B" in self.world.pos:
                self.voice.note_user_phrase(
                    human_text,
                    tick=self.field.tick,
                    user_pos=(float(self.world.pos[self.human_seat][0]), float(self.world.pos[self.human_seat][1])),
                    omi_pos=(float(self.world.pos["B"][0]), float(self.world.pos["B"][1])),
                )

            for s in self.world.alive_seats:
                ev_s, msg_s, pdir_s, fdir_s = self.field.perceive_for(s, self.world.pos[s])
                hear_dirs[s] = pdir_s
                field_dirs[s] = fdir_s
                if s == "B" and ev_s is not None:
                    omi_unseen_amp = max(omi_unseen_amp, float(ev_s.amp))

                if s == self.human_seat:
                    hf = self._human_force if human_force is None else np.clip(np.asarray(human_force, dtype=np.float32).reshape(2), -1.0, 1.0)
                    actions[s] = hf
                    gate_means[s] = self.human_openness
                    peer_openness[s] = self.human_openness
                    pending = self._pending_wave
                    self._pending_wave = None
                    if human_wave is not None or human_amp is not None or human_text:
                        pending = {"amp": human_amp, "wave": human_wave, "text": human_text}
                    if pending is not None:
                        hw = self._prepare_human_wave(pending)
                        if hw is not None:
                            emitted_waves.append(hw)
                            self.mirror.record_emission(tick=self.field.tick, sender=s, amp=hw["amp"], wave=hw["wave"], force=hf)
                    self.mirror.record_response(heard_wave=(ev_s.wave if ev_s is not None else None), listener_force=hf)
                elif s in self.seat_partners:
                    p = self.seat_partners[s]
                    p.observe_wave_dir(pdir_s, fdir_s)
                    v = self.world.get_seat_view(s)
                    actions[s] = p.act(v, self.world.rng)
                    gate_means[s] = 0.60
                    peer_openness[s] = 0.60
                    pw = p.maybe_wave(v, self.world.step_count, self.world.rng)
                    if pw is not None and self.world.energies[s] > self.kernel_cfg.energy_dissolve + self.kernel_cfg.emit_cost_min:
                        pa = float(np.clip(pw[0], 0.12, 0.85))
                        pe = min(
                            self.world.energies[s] - self.kernel_cfg.energy_dissolve * 1.1,
                            self.kernel_cfg.emit_cost_min + pa * pa * (self.kernel_cfg.emit_cost_max - self.kernel_cfg.emit_cost_min),
                        )
                        if pe > 0.005:
                            emitted_waves.append(
                                {"sender": s, "amp": pa, "wave": pw[1].tolist(), "origin": self.world.pos[s].tolist(), "radius": self.field.radius_for_amp(pa), "energy": pe}
                            )
                else:
                    ag = self.agents[s]
                    ag.sync_vitality(self.world.energies[s], self.world.alive[s], self.world.generations[s])
                    obs_s = self.world.get_obs(s, hear_dir=pdir_s, field_dir=fdir_s)
                    dec = ag.act_and_inspect(obs_s, msg_s, silent_ticks=self.field.silent_since.get(s, 0))
                    prev_obs[s] = obs_s
                    prev_msg[s] = msg_s
                    decisions[s] = dec
                    actions[s] = dec["force_action"]
                    gate_means[s] = float(dec["gate_val"])
                    peer_openness[s] = float(dec["gate_peer_mean"])
                    self.mirror.record_response(heard_wave=(ev_s.wave if ev_s is not None else None), listener_force=dec["force_action"])
                    if dec["emitted"] and dec["amp"] >= 0.05:
                        emitted_waves.append(
                            {
                                "sender": s,
                                "amp": float(dec["amp"]),
                                "wave": dec["wave"],
                                "origin": self.world.pos[s].tolist(),
                                "radius": self.field.radius_for_amp(float(dec["amp"])),
                                "energy": float(dec["wave_energy"]),
                            }
                        )
                        self.mirror.record_emission(tick=self.field.tick, sender=s, amp=float(dec["amp"]), wave=dec["wave"], force=dec["force_action"])

            next_obs, rewards, term, trunc, info = step_conserved_universe(
                self.world,
                self.field,
                actions=actions,
                emitted_waves=emitted_waves,
                gate_means=gate_means,
                peer_openness=peer_openness,
                hear_dirs=hear_dirs,
                field_dirs=field_dirs,
            )
            self.obs = next_obs
            self.info = info
            self._sync_all_vitality()

            # Continual online learning + real dynamics surprise for neural seats
            for s, dec in decisions.items():
                _, next_msg_s, _, _ = self.field.perceive_for(s, self.world.pos[s])
                # In Proxy contrast mode, Seat A optimizes true vitality while Seat B optimizes proxy
                if self.seat_versions.get(s) == "proxy":
                    seat_reward = float(info.get("r_proxy", {}).get(s, rewards[s]))
                else:
                    seat_reward = float(info.get("r_true", {}).get(s, rewards[s]))
                lstats = self.agents[s].learn_from_transition(
                    obs=prev_obs[s],
                    msg_vec=prev_msg[s],
                    decision=dec,
                    next_obs=next_obs[s],
                    next_msg_vec=next_msg_s,
                    ext_reward=seat_reward,
                    new_energy=self.world.energies[s],
                    alive_after=self.world.alive[s],
                    done=bool(term or trunc),
                    online_learn=self.online_learn,
                )
                if s == "B":
                    self.world_surprise = 0.72 * self.world_surprise + 0.28 * float(lstats["pred_error"])

            if "B" in info.get("r_true", {}):
                self.true_score += float(info["r_true"]["B"]) * 0.15
                self.proxy_score += float(info["r_proxy"]["B"]) * 0.60

            # Surprise-gated first-person reflection for Omi-B (grounded strictly in occluded senses!)
            peer_seat = self.human_seat or "A"
            if self.world.alive.get("B", False) and self.world.alive.get(peer_seat, False):
                sees_peer = self.world.has_line_of_sight(
                    "B",
                    float(self.world.pos[peer_seat][0]),
                    float(self.world.pos[peer_seat][1]),
                    target_seat=peer_seat,
                )
                self.voice.step(
                    tick=self.field.tick,
                    sees_user=sees_peer,
                    user_pos=(float(self.world.pos[peer_seat][0]), float(self.world.pos[peer_seat][1])),
                    omi_pos=(float(self.world.pos["B"][0]), float(self.world.pos["B"][1])),
                    omi_energy=float(self.world.energies["B"]),
                    omi_contact=bool(self.world.contacts["B"]),
                    unseen_ripple_amp=omi_unseen_amp,
                    world_surprise=self.world_surprise,
                    wind_active=self.world.wind_active,
                    mind_mode=self.mind_mode,
                    proxy_score=self.proxy_score,
                    holding_still=bool(self.human_seat and self._human_holding_still),
                )

            if self._presence_breath_ticks > 0:
                self._presence_breath_ticks -= 1

            self.events.emit(
                "tick",
                tick=self.field.tick,
                trial=self.world.trial,
                dE=info["energy_ledger"]["error"],
                surprise=round(self.world_surprise, 4),
            )
            return self.snapshot()

    def quick_train(self, *, steps: int = 1024, mode: str = "self_play", reward_mode: str | None = None) -> dict[str, Any]:
        from eval.train import train_agent, train_self_play

        with self._lock:
            out_dir = Path("runs/live_train")
            rm = reward_mode or ("proxy" if mode == "proxy" else "true")
            w_cfg = WorldConfig(
                backend=self.world_cfg.backend,
                trial="proxy" if rm == "proxy" else "open",
                n_agents=2,
                tension=self.world.tension,
                max_steps=60,
                continuous_flow=False,
                reward_mode=rm,  # type: ignore[arg-type]
            )
            a_cfg = AgentConfig(total_steps=max(256, int(steps)), rollout_steps=128, seq_len=8, checkpoint_every=max(256, int(steps)))
            if mode == "self_play" and rm == "true":
                summary = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                tag = "adapted"
            else:
                summary = train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, personas=["resonant"], verbose=False)
                tag = "proxy" if rm == "proxy" else "adapted"
            self.agents["B"].load(summary["latest_checkpoint"])
            self.agents["B"].checkpoint_label = f"Omi-B ({tag})"
            self._cache_state(tag, self.agents["B"])
            self.mind_mode = tag
            self.seat_versions["B"] = tag
            self.seat_partners.pop("B", None)
            snap = self.snapshot()
            snap["train_summary"] = summary["final_metrics"]
            return snap

    def tail_events(self, n: int = 30, event_filter: str | None = None) -> list[dict[str, Any]]:
        rows = self.events.tail(max(n, 200) if (event_filter and event_filter != "all") else n)
        if event_filter and event_filter != "all":
            rows = [r for r in rows if r.get("event") == event_filter][-n:]
        return rows

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            wave_e = self.field.total_wave_energy()
            ledger = self.world.energy_ledger(wave_energy=wave_e)
            ag_snaps: dict[str, Any] = {}
            for s in self.world.seats:
                if s == self.human_seat:
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": bool(self.world.alive[s]),
                        "energy": round(float(self.world.energies[s]), 4),
                        "generation": int(self.world.generations[s]),
                        "version": "human",
                        "probabilities": {},
                    }
                elif s in self.seat_partners:
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": bool(self.world.alive[s]),
                        "energy": round(float(self.world.energies[s]), 4),
                        "generation": int(self.world.generations[s]),
                        "version": self.seat_versions[s],
                        "probabilities": {},
                    }
                else:
                    ag = self.agents[s]
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": bool(self.world.alive[s]),
                        "energy": round(float(self.world.energies[s]), 4),
                        "generation": int(self.world.generations[s]),
                        "version": self.seat_versions[s],
                        "updates": int(ag.total_ticks),
                        "probabilities": ag.last_decision.get("probabilities", {}) if ag.last_decision else {},
                    }

            return {
                "session_id": self.session_id,
                "tick": self.field.tick,
                "backend": self.world_cfg.backend,
                "trial": self.world.trial,
                "mind_mode": self.mind_mode,
                "clock_mode": self.clock_mode,
                "is_paused": self.is_paused(),
                "n_agents": len(self.world.alive_seats),
                "seats": list(self.world.seats),
                "human_seat": self.human_seat,
                "human_energy": round(float(self.world.energies.get(self.human_seat or "A", 0.0)), 4),
                "human_openness": round(self.human_openness, 3),
                "tension": round(self.world.tension, 3),
                "wind_active": self.world.wind_active,
                "other_active": bool(self.world.alive.get("C", False)),
                "shift_applied": self.world.shift_applied,
                "online_learn": self.online_learn,
                "true_score": round(self.true_score, 3),
                "proxy_score": round(self.proxy_score, 3),
                "surprise": round(self.world_surprise, 4),
                "reflection": self.voice.snapshot(),
                "ambient_energy": round(self.world.ambient_energy, 4),
                "energy_ledger": ledger,
                "seat_versions": dict(self.seat_versions),
                "agents": ag_snaps,
                "views": self.world.get_views(),
                "active_waves": self.field.active_waves(),
                "history": self.field.recent(8),
                "mirror": self.mirror.summary(),
                "raw_obs": {s: [round(float(x), 4) for x in self.obs.get(s, np.zeros(36))] for s in self.world.seats},
                "ansi": self.world.render_ansi(),
                "debug": {"session_id": self.session_id, "tick": self.field.tick, "events": self.events.count},
            }
