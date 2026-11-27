"""Omi 10.0 LiveRoom: transformable loose stones, 1 Energy Well, real neural weights, counterfactual Causal Influence D_KL & Interactive Glass-Box."""

from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any

import numpy as np

from agents.export_js import DEFAULT_EXPORT_PATH, load_exported_weights
from agents.mirror import AttractorMirror, project_text_to_wave
from agents.policy import AgenticOmi
from agents.reflect import PRESET_TONES, ReciprocalExpression
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from kernel.trace import EventLogger, get_logger, make_session_id
from worlds import MysteryPartner, make_world, step_room

logger = get_logger("agents.runner")

VALID_VERSIONS = ("from-0", "trained", "pool", "coop", "rival", "deceptive", "silent")


def _norm_clock_mode(mode: str) -> str:
    m = (mode or "live").strip().lower()
    if m == "async":
        return "live"
    if m == "sync":
        return "step"
    if m == "idle":
        return "presence"
    return m if m in ("live", "presence", "step") else "live"


def _norm_mind_mode(mode: str) -> str:
    m = (mode or "from-0").strip().lower()
    if m in ("from0", "from-0", "0"):
        return "from-0"
    if m in ("trained", "pool", "adapted", "self_play", "partner"):
        return "trained"
    return "from-0"


class LiveRoom:
    """Thread-safe Omi 10.0 pure-physics transformable room (Grid + exact MuJoCo twin).

    - Zero world reward tables, zero handcrafted doors/switches, zero scripted bots in play.
    - Transformable loose stone matter (slide, solidify -6, carve -4, gentle weathering) + fading warmth trails.
    - Exact counterfactual Causal Influence D_KL + JEPA latent surprise + live interactive physics Glass-Box.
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
        self._human_force: np.ndarray = np.zeros(2, dtype=np.float32)
        self._human_holding_still: bool = False
        self._presence_breath_ticks: int = 0
        self._pending_ping: dict[str, Any] | None = None

        self.field = SharedField(
            tone_dim=self.agent_cfg.tone_dim,
            seats=self.world.seats,
            ripple_ttl=self.kernel_cfg.ripple_ttl,
            r_min=self.kernel_cfg.hear_radius_min,
            r_max=self.kernel_cfg.hear_radius_max,
        )
        self.agents: dict[str, AgenticOmi] = {}
        self.seat_versions: dict[str, str] = {}
        self.seat_partners: dict[str, MysteryPartner] = {}
        self._cached_weights: dict[str, dict[str, Any]] = {}
        self.mind_mode: str = "from-0"

        self._build_agents(checkpoint=checkpoint)
        self.mirror = AttractorMirror(window=180, n_bins=8)
        self.expression = ReciprocalExpression(seats=self.world.seats, tone_ttl=10)
        self.world_surprise: float = 0.0
        self.fx: list[dict[str, Any]] = []

        self.obs: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self._reset_space(seed=self.world_cfg.seed, carry_memory=False)
        self.events.emit(
            "session_start",
            backend=self.world_cfg.backend,
            depth=self.world.depth,
            room_seed=self.world.room_seed,
            human_seat=self.human_seat,
            clock_mode=self.clock_mode,
        )
        if self.clock_mode in ("presence", "live"):
            self._ensure_loop_running()

    def _make_agent(self, seat: str, tag: str = "from-0") -> AgenticOmi:
        return AgenticOmi(
            self.world.observation_space,
            self.world.action_space,
            agent_cfg=self.agent_cfg,
            kernel_cfg=self.kernel_cfg,
            label=f"Omi-{seat} ({tag})",
        )

    def _build_agents(self, checkpoint: str | Path | None = None) -> None:
        self.agents = {s: self._make_agent(s, "from-0") for s in ("A", "B", "C")}
        self.seat_versions = {s: "from-0" for s in ("A", "B", "C")}
        self.seat_partners = {}
        if checkpoint is not None:
            cp = Path(checkpoint)
            for s in ("A", "B", "C"):
                if cp.suffix == ".json":
                    load_exported_weights(self.agents[s], cp)
                else:
                    self.agents[s].load(cp)
                self.agents[s].checkpoint_label = f"Omi-{s} (trained)"
                self.seat_versions[s] = "trained"
            self.mind_mode = "trained"
            self._cache_state("trained", self.agents["B"])

    def _cache_state(self, key: str, ag: AgenticOmi) -> None:
        self._cached_weights[key] = ag.export_state_dict()

    def _load_cached(self, seat: str, key: str) -> bool:
        bundle = self._cached_weights.get(key)
        if not bundle or seat not in self.agents:
            return False
        self.agents[seat].load_state_bundle(bundle, label=f"Omi-{seat} ({key})")
        return True

    def _reset_seat_from0(self, seat: str) -> None:
        self.agents[seat] = self._make_agent(seat, "from-0")
        self.seat_versions[seat] = "from-0"
        self.seat_partners.pop(seat, None)

    def _reset_space(self, *, seed: int | None = None, carry_memory: bool = False) -> None:
        self.obs, self.info = self.world.reset(seed=seed)
        self.field.reset(seats=self.world.seats, r_min=self.kernel_cfg.hear_radius_min, r_max=self.kernel_cfg.hear_radius_max)
        self.world_surprise = 0.0
        self.fx = []
        self.expression.reset(seats=self.world.seats)
        self.mirror.reset()
        for s in self.world.seats:
            self.agents[s].reset_episode(
                carry_memory=bool(carry_memory and self.kernel_cfg.carry_memory),
                decay=self.kernel_cfg.memory_decay,
                energy=self.world.energies[s],
                alive=True,
            )
        for p in self.seat_partners.values():
            p.reset()

    def _ensure_loop_running(self) -> None:
        if self._async_thread is not None and self._async_thread.is_alive():
            return
        self._async_stop.clear()
        self._async_thread = threading.Thread(target=self._async_loop, name="omi-live-loop", daemon=True)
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
        return not (moving or self._human_holding_still or self._presence_breath_ticks > 0 or self._pending_ping is not None)

    def _current_interval_sec(self) -> float:
        ms = self.kernel_cfg.tick_interval_ms if self.human_seat is not None else self.kernel_cfg.auto_tick_interval_ms
        return max(0.08, float(ms) / 1000.0)

    def _async_loop(self) -> None:
        while not self._async_stop.is_set():
            if self._async_stop.wait(timeout=self._current_interval_sec()):
                break
            try:
                with self._lock:
                    if not self.is_paused():
                        self.tick()
            except Exception:
                logger.exception("Live loop tick error")

    # --- Controls ---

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
                self._presence_breath_ticks = max(self._presence_breath_ticks, 5)

    def set_human_seat(self, seat: str | None) -> dict[str, Any]:
        with self._lock:
            self.human_seat = None if (seat is None or str(seat).upper() not in self.world.seats) else str(seat).upper()
            self._human_force = np.zeros(2, dtype=np.float32)
            self._human_holding_still = False
            return self.snapshot()

    def set_depth(self, depth: int, *, seed: int | None = None, reset_mind: bool = False) -> dict[str, Any]:
        with self._lock:
            d = max(1, int(depth))
            self.world_cfg.depth = d
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            if reset_mind:
                for s in ("A", "B", "C"):
                    self._reset_seat_from0(s)
                self.mind_mode = "from-0"
            self._reset_space(seed=seed, carry_memory=not reset_mind)
            self.events.emit("depth_change", depth=d, room_seed=self.world.room_seed, backend=self.world_cfg.backend)
            return self.snapshot()

    def set_n_agents(self, n_agents: int) -> dict[str, Any]:
        with self._lock:
            n = int(np.clip(int(n_agents), 2, 3))
            self.world_cfg.n_agents = n
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            self._reset_space(seed=None, carry_memory=True)
            self.events.emit("bodies_change", n_agents=n, depth=self.world.depth, room_seed=self.world.room_seed)
            return self.snapshot()

    def new_room(self, *, seed: int | None = None) -> dict[str, Any]:
        with self._lock:
            self._reset_space(seed=seed, carry_memory=True)
            self.events.emit("new_room", depth=self.world.depth, room_seed=self.world.room_seed)
            return self.snapshot()

    def set_backend(self, backend: str) -> dict[str, Any]:
        with self._lock:
            bk = "mujoco" if (backend or "").strip().lower() == "mujoco" else "grid"
            cur_seed = self.world.room_seed
            self.world_cfg.backend = bk  # type: ignore[assignment]
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            self._reset_space(seed=cur_seed, carry_memory=True)
            self.events.emit("backend_change", backend=bk, depth=self.world.depth, room_seed=cur_seed)
            return self.snapshot()

    def update_physics(self, params: dict[str, Any]) -> dict[str, Any]:
        """Mutate live physics constants transparently from the Glass-Box Inspector."""
        with self._lock:
            updated = self.world.update_physics(params)
            self.events.emit("physics_update", physics=updated)
            return self.snapshot()

    def set_mind_mode(self, mode: str, *, train_steps: int = 1024) -> dict[str, Any]:
        with self._lock:
            m = _norm_mind_mode(mode)
            self.mind_mode = m

            if m == "from-0":
                for s in ("A", "B", "C"):
                    self._reset_seat_from0(s)
            else:
                if not self._load_cached("B", "trained"):
                    if DEFAULT_EXPORT_PATH.exists():
                        load_exported_weights(self.agents["B"], DEFAULT_EXPORT_PATH)
                        self.agents["B"].checkpoint_label = "Omi-B (trained)"
                        self._cache_state("trained", self.agents["B"])
                    else:
                        from eval.train import train_self_play

                        steps = max(256, int(train_steps))
                        out_dir = Path("/tmp/omi_live_pool")
                        a_cfg = AgentConfig(total_steps=steps, rollout_steps=128, seq_len=12, checkpoint_every=steps, seed=42)
                        w_cfg = WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False)
                        res = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                        self.agents["B"].load(res["latest_checkpoint"])
                        self.agents["B"].checkpoint_label = "Omi-B (trained)"
                        self._cache_state("trained", self.agents["B"])

                for s in ("A", "B", "C"):
                    self._load_cached(s, "trained")
                    self.seat_versions[s] = "trained"
                    self.seat_partners.pop(s, None)

            for s in self.world.seats:
                self.agents[s].reset_episode(carry_memory=False, energy=self.world.energies[s], alive=True)
            self.expression.reset(seats=self.world.seats)
            return self.snapshot()

    def set_seat_version(self, seat: str, version: str) -> dict[str, Any]:
        with self._lock:
            s = seat.strip().upper()
            v = version.strip().lower()
            if s not in self.world.seats or v not in VALID_VERSIONS:
                return self.snapshot()
            if s == "B" and v in ("from-0", "trained", "pool"):
                return self.set_mind_mode(v)
            self.seat_versions[s] = "trained" if v == "pool" else v
            if v in ("coop", "rival", "deceptive", "silent"):
                self.seat_partners[s] = MysteryPartner(persona=v)
            else:
                self.seat_partners.pop(s, None)
                self._reset_seat_from0(s)
            return self.snapshot()

    def reset(
        self,
        *,
        backend: str | None = None,
        depth: int | None = None,
        n_agents: int | None = None,
        seed: int | None = None,
        human_seat: str | None = "__KEEP__",
        reset_agent: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if backend in ("grid", "mujoco"):
                self.world_cfg.backend = backend  # type: ignore[assignment]
            if depth is not None:
                self.world_cfg.depth = max(1, int(depth))
            if n_agents is not None:
                self.world_cfg.n_agents = int(np.clip(int(n_agents), 2, 3))
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            if human_seat != "__KEEP__":
                self.human_seat = None if (not human_seat or str(human_seat).upper() not in self.world.seats) else str(human_seat).upper()
            if reset_agent:
                self._build_agents(checkpoint=None)
                self.mind_mode = "from-0"
            self._reset_space(seed=seed, carry_memory=False)
            return self.snapshot()

    def shape_human_tile(self, force: list[float] | np.ndarray) -> dict[str, Any]:
        """Single-hand stone shape beat: Solidify empty adjacent tile (-6) or Carve stone (-4, 0 refund)."""
        with self._lock:
            if not self.human_seat or not self.world.alive.get(self.human_seat, False):
                return self.snapshot()
            vec = np.clip(np.asarray(force, dtype=np.float32).reshape(-1)[:2], -1.0, 1.0)
            return self.tick(human_force=vec, human_shape=True)

    def emit_human_ping(
        self,
        *,
        tone: list[float] | np.ndarray | None = None,
        intensity: float | None = None,
        timbre: float | None = None,
        preset: str = "",
        text: str = "",
        emit_immediately: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if not self.human_seat or not self.world.alive.get(self.human_seat, False):
                return self.snapshot()
            self._pending_ping = {
                "tone": tone,
                "intensity": intensity,
                "timbre": timbre,
                "preset": (preset or "").strip().lower(),
                "text": (text or "").strip(),
            }
            self._presence_breath_ticks = max(self._presence_breath_ticks, 5)
            if emit_immediately:
                return self.tick()
            return self.snapshot()

    emit_human_wave = emit_human_ping

    def _prepare_human_ping(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        hs = self.human_seat
        if not hs or not self.world.alive.get(hs, False):
            return None
        txt = str(payload.get("text", "") or "").strip()
        preset = str(payload.get("preset", "") or "").strip().lower()
        raw_intensity = payload.get("intensity")
        raw_timbre = payload.get("timbre")
        if payload.get("tone") is not None:
            t = np.clip(np.asarray(payload["tone"], dtype=np.float32).reshape(-1)[:2], -1.0, 1.0)
            inten = float(np.clip(float(raw_intensity) if raw_intensity is not None else float(np.linalg.norm(t)) / math.sqrt(2.0), 0.15, 1.0))
        elif raw_intensity is not None:
            inten = float(np.clip(float(raw_intensity), 0.15, 1.0))
            phi = float(np.clip(float(raw_timbre) if raw_timbre is not None else 0.25, -1.0, 1.0)) * (math.pi * 0.45)
            mag = inten * math.sqrt(2.0)
            t = np.clip(np.array([math.cos(phi) * mag, math.sin(phi) * mag], dtype=np.float32), -1.0, 1.0)
        elif preset == "echo":
            peer_tone = self.expression.last_active_tone("B" if hs != "B" else "A")
            t = np.asarray(peer_tone if peer_tone is not None else PRESET_TONES["warm"], dtype=np.float32)
            inten = float(np.clip(float(np.linalg.norm(t)) / math.sqrt(2.0), 0.15, 1.0))
        elif preset in PRESET_TONES:
            t = np.asarray(PRESET_TONES[preset], dtype=np.float32)
            inten = float(np.clip(float(np.linalg.norm(t)) / math.sqrt(2.0), 0.15, 1.0))
        elif txt:
            w, _ = project_text_to_wave(txt, wave_dim=self.agent_cfg.tone_dim)
            t = w[:2]
            inten = float(np.clip(float(np.linalg.norm(t)) / math.sqrt(2.0), 0.25, 1.0))
        else:
            t = np.asarray(PRESET_TONES["call"], dtype=np.float32)
            inten = 0.65
        return {
            "sender": hs,
            "tone": t.tolist(),
            "intensity": inten,
            "origin": self.world.pos[hs].tolist(),
            "note": txt,
        }

    # --- Core Beat ---

    def tick(
        self,
        *,
        human_force: list[float] | np.ndarray | None = None,
        human_shape: bool = False,
        human_tone: list[float] | np.ndarray | None = None,
        human_preset: str = "",
        human_text: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            prev_seed = self.world.room_seed
            actions: dict[str, Any] = {}
            shape_actions: dict[str, bool] = {}
            emitted_pings: list[dict[str, Any]] = []
            decisions: dict[str, dict[str, Any]] = {}
            prev_obs: dict[str, np.ndarray] = {}
            prev_msg: dict[str, np.ndarray] = {}

            for s in self.world.alive_seats:
                ev_s, msg_s, pdir_s = self.field.perceive_for(s, self.world.pos[s])

                if s == self.human_seat:
                    hf = self._human_force if human_force is None else np.clip(np.asarray(human_force, dtype=np.float32).reshape(2), -1.0, 1.0)
                    actions[s] = hf
                    shape_actions[s] = bool(human_shape)
                    pending = self._pending_ping
                    self._pending_ping = None
                    if human_tone is not None or human_preset or human_text:
                        pending = {"tone": human_tone, "preset": human_preset, "text": human_text}
                    if pending is not None:
                        hp = self._prepare_human_ping(pending)
                        if hp is not None:
                            emitted_pings.append(hp)
                            w4 = [hp["tone"][0], hp["tone"][1], 0.0, 0.0]
                            self.mirror.record_emission(tick=self.field.tick, sender=s, amp=hp.get("intensity", 0.65), wave=w4, force=hf)
                elif s in self.seat_partners:
                    p = self.seat_partners[s]
                    p.observe_ping(pdir_s, tone=ev_s.tone if ev_s is not None else None)
                    v = self.world.get_seat_view(s)
                    actions[s] = p.act(v, self.world.rng)
                    shape_actions[s] = False
                    pt = p.maybe_ping(v, self.world.step_count, self.world.rng)
                    if pt is not None:
                        emitted_pings.append(
                            {"sender": s, "tone": pt.tolist(), "origin": self.world.pos[s].tolist()}
                        )
                else:
                    ag = self.agents[s]
                    ag.sync_vitality(self.world.energies[s], True, self.world.generations[s])
                    obs_s = self.world.get_obs(s)
                    dec = ag.act_and_inspect(obs_s, msg_s, silent_ticks=self.field.silent_since.get(s, 0))
                    prev_obs[s] = obs_s
                    prev_msg[s] = msg_s
                    decisions[s] = dec
                    actions[s] = dec["force_action"]
                    shape_actions[s] = bool(dec.get("shaped", False))
                    self.mirror.record_gate(s, [float(dec["gate_val"]), float(dec["gate_val"]), 1.0])
                    if dec["emitted"]:
                        emitted_pings.append(
                            {"sender": s, "tone": dec["tone"], "origin": self.world.pos[s].tolist()}
                        )
                        w4 = [dec["tone"][0], dec["tone"][1], 0.0, 0.0]
                        self.mirror.record_emission(tick=self.field.tick, sender=s, amp=0.72, wave=w4, force=dec["force_action"])

            next_obs, _, term, trunc, info = step_room(
                self.world,
                self.field,
                actions=actions,
                emitted_pings=emitted_pings,
                shape_actions=shape_actions,
            )
            self.obs = next_obs
            self.info = info

            room_changed = (self.world.room_seed != prev_seed)
            if room_changed:
                self.field.reset(seats=self.world.seats, r_min=self.kernel_cfg.hear_radius_min, r_max=self.kernel_cfg.hear_radius_max)
                self.fx = []
                self.expression.reset(seats=self.world.seats)
                for s in self.world.seats:
                    self.agents[s].reset_episode(
                        carry_memory=bool(self.kernel_cfg.carry_memory),
                        decay=self.kernel_cfg.memory_decay,
                        energy=self.world.energies[s],
                        alive=True,
                    )
                for p in self.seat_partners.values():
                    p.reset()
                if self.human_seat and self.human_seat not in self.world.seats:
                    self.human_seat = "A"

            self.fx = [{**e, "ttl": e["ttl"] - 1} for e in self.fx if e.get("ttl", 0) > 1]
            for e in info.get("fx", []):
                self.fx.append({**e, "ttl": 5})

            if not room_changed:
                for s, dec in decisions.items():
                    if s not in next_obs:
                        continue
                    _, next_msg_s, _ = self.field.perceive_for(s, self.world.pos[s])
                    new_e = self.world.energies[s]
                    lstats = self.agents[s].learn_from_transition(
                        obs=prev_obs[s],
                        msg_vec=prev_msg[s],
                        decision=dec,
                        next_obs=next_obs[s],
                        next_msg_vec=next_msg_s,
                        new_energy=new_e,
                        alive_after=new_e > 1e-6,
                        done=False,
                        room_done=bool(term or trunc or info.get("ended")),
                        ext_reward=None,
                        online_learn=self.online_learn,
                    )
                    if s == "B":
                        self.world_surprise = 0.68 * self.world_surprise + 0.32 * float(lstats["pred_error"])

            g_peer_b = 0.5
            if "B" in decisions:
                g_peer_b = float(decisions["B"].get("probabilities", {}).get("gate_peer", decisions["B"].get("gate_val", 0.5)))
            elif "B" in self.agents and self.agents["B"].last_decision:
                g_peer_b = float(self.agents["B"].last_decision.get("probabilities", {}).get("gate_peer", 0.5))

            self.expression.step(
                tick=self.field.tick,
                seats=self.world.seats,
                emitted_pings=emitted_pings,
                braced=info.get("braced", {}),
                contact=info.get("contact", {}),
                delta_energies=info.get("delta_energies", {}),
                shared_holder=info.get("shared_holder"),
                shared_warmth=int(info.get("shared_warmth", 0)),
                gate_peer=g_peer_b,
                surprise=self.world_surprise,
                outcome=info.get("outcome"),
            )

            if self._presence_breath_ticks > 0:
                self._presence_breath_ticks -= 1

            self.events.emit(
                "tick",
                tick=self.field.tick,
                depth=self.world.depth,
                room_seed=self.world.room_seed,
                backend=self.world_cfg.backend,
                surprise=round(self.world_surprise, 4),
            )
            return self.snapshot()

    def quick_train(self, *, steps: int = 1024) -> dict[str, Any]:
        from eval.train import train_self_play

        with self._lock:
            out_dir = Path("runs/live_pool")
            w_cfg = WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False)
            a_cfg = AgentConfig(total_steps=max(256, int(steps)), rollout_steps=128, seq_len=12, checkpoint_every=max(256, int(steps)))
            summary = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
            self.agents["B"].load(summary["latest_checkpoint"])
            self.agents["B"].checkpoint_label = "Omi-B (trained)"
            self._cache_state("trained", self.agents["B"])
            self.mind_mode = "trained"
            for s in ("A", "B", "C"):
                self._load_cached(s, "trained")
                self.seat_versions[s] = "trained"
                self.seat_partners.pop(s, None)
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
            ag_snaps: dict[str, Any] = {}
            for s in self.world.seats:
                e_val = round(float(self.world.rules.energies.get(s, 0.0)), 1)
                br = bool(self.world.rules.braced.get(s, False))
                ct = float(self.world.rules.last_contact.get(s, 0.0))
                bd = dict(self.world.rules.delta_breakdown.get(s, {}))
                if s == self.human_seat:
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": True,
                        "version": "human",
                        "mind_source": "human",
                        "energy": e_val,
                        "delta_breakdown": bd,
                        "braced": br,
                        "contact": ct,
                        "causal_kl": 0.0,
                        "jepa_surprise": 0.0,
                        "jepa_drop": 0.0,
                        "probabilities": {},
                    }
                elif s in self.seat_partners:
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": True,
                        "version": self.seat_versions[s],
                        "mind_source": f"eval-probe ({self.seat_versions[s]})",
                        "energy": e_val,
                        "delta_breakdown": bd,
                        "braced": br,
                        "contact": ct,
                        "causal_kl": 0.0,
                        "jepa_surprise": 0.0,
                        "jepa_drop": 0.0,
                        "probabilities": {},
                    }
                else:
                    ag = self.agents[s]
                    ver = self.seat_versions[s]
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": True,
                        "version": ver,
                        "mind_source": f"neural ({ver})",
                        "updates": int(ag.total_ticks),
                        "energy": e_val,
                        "delta_breakdown": bd,
                        "braced": br,
                        "contact": ct,
                        "causal_kl": round(float(ag.last_causal_kl), 4),
                        "jepa_surprise": round(float(ag.last_pred_error), 4),
                        "jepa_drop": round(float(ag.last_jepa_drop), 4),
                        "probabilities": ag.last_decision.get("probabilities", {}) if ag.last_decision else {},
                    }

            return {
                "session_id": self.session_id,
                "tick": self.field.tick,
                "backend": self.world_cfg.backend,
                "depth": self.world.depth,
                "room_seed": self.world.room_seed,
                "size": self.world.size,
                "mind_mode": self.mind_mode,
                "clock_mode": self.clock_mode,
                "is_paused": self.is_paused(),
                "n_agents": len(self.world.alive_seats),
                "seats": list(self.world.seats),
                "human_seat": self.human_seat,
                "gates_closed": False,
                "challenge_kind": self.world.challenge_kind,
                "passage_pos": list(self.world.passage_pos),
                "passage_open": self.world.rules.passage_open,
                "threshold_pos": list(self.world.passage_pos),
                "threshold_open": self.world.rules.passage_open,
                "ready_seats": sorted(self.world.rules.ready_seats),
                "blooms_completed": int(self.world.rules.blooms_completed),
                "joints_completed": int(self.world.rules.blooms_completed),
                "well_solo_ticks": int(self.world.rules.well_solo_ticks),
                "well_solo_holder": self.world.rules.well_solo_holder,
                "dormant": {s: bool(self.world.rules.dormant.get(s, False)) for s in self.world.seats},
                "online_learn": self.online_learn,
                "round_count": self.world.round_count,
                "rooms_cleared": self.world.rooms_cleared,
                "shared_warmth": self.world.rules.shared_warmth,
                "shared_holder": self.world.rules.shared_holder,
                "outcome": self.world.rules.outcome,
                "energies": {s: round(float(self.world.rules.energies.get(s, 0.0)), 1) for s in self.world.seats},
                "delta_energies": {s: round(float(self.world.rules.delta_energies.get(s, 0.0)), 2) for s in self.world.seats},
                "delta_breakdown": {s: dict(self.world.rules.delta_breakdown.get(s, {})) for s in self.world.seats},
                "braced": {s: bool(self.world.rules.braced.get(s, False)) for s in self.world.seats},
                "contact": {s: float(self.world.rules.last_contact.get(s, 0.0)) for s in self.world.seats},
                "clashes": {s: int(self.world.rules.clashes.get(s, 0)) for s in self.world.seats},
                "shares": {s: int(self.world.rules.shares.get(s, 0)) for s in self.world.seats},
                "stones_slid": {s: int(self.world.rules.stones_slid.get(s, 0)) for s in self.world.seats},
                "stones_solidified": {s: int(self.world.rules.stones_solidified.get(s, 0)) for s in self.world.seats},
                "stones_carved": {s: int(self.world.rules.stones_carved.get(s, 0)) for s in self.world.seats},
                "stone_count": len(self.world.stones),
                "gate_toggles": 0,
                "physics": self.world.get_physics_dict(),
                "fx": list(self.fx),
                "surprise": round(self.world_surprise, 4),
                "expression": self.expression.snapshot(),
                "seat_versions": {s: self.seat_versions[s] for s in self.world.seats},
                "agents": ag_snaps,
                "views": self.world.get_views(),
                "active_waves": self.field.active_waves(),
                "history": self.field.recent(8),
                "mirror": self.mirror.summary(),
                "raw_obs": {s: [round(float(x), 4) for x in self.obs.get(s, np.zeros(32))] for s in self.world.seats},
                "ansi": self.world.render_ansi(),
                "debug": {"session_id": self.session_id, "tick": self.field.tick, "events": self.events.count},
            }
