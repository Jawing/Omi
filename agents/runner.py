"""Omi 7.0 LiveRoom: 4 irreducible physical laws, unbounded procedural rooms (Grid & MuJoCo twin) & reciprocal expression."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np

from agents.mirror import AttractorMirror, project_text_to_wave
from agents.policy import AgenticOmi
from agents.reflect import PRESET_TONES, ReciprocalExpression
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from kernel.trace import EventLogger, get_logger, make_session_id
from worlds import MysteryPartner, make_world, step_room

logger = get_logger("agents.runner")

VALID_VERSIONS = ("from-0", "partner", "rival", "coop", "deceptive", "silent")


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
    if m in ("from0", "from-0"):
        return "from-0"
    if m in ("partner", "adapted", "self_play", "true"):
        return "partner"
    if m in ("rival", "adversarial", "proxy"):
        return "rival"
    return "from-0"


class LiveRoom:
    """Thread-safe Omi 7.0 unbounded procedural room running Discrete Grid or its exact continuous MuJoCo twin.

    Built strictly from 4 irreducible physical laws:
      1. Solid geometry & physical Gate Plates (pure ray occlusion + static layout memory; zero room cap).
      2. Finite vitality scarcity (1x consumed Solo Seed vs. 2-body Joint Resonance).
      3. Embodied contact physics (Move into peer -> Push + Siphon; Stop -> Brace defense + Mutual Share).
      4. Unlabeled 2D reciprocal signal (`tone`) with harmonic attunement & neural Peer Trust Gate (`g_peer`).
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
        self.popups: list[dict[str, Any]] = []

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
            for s in ("A", "B", "C"):
                self.agents[s].load(checkpoint)
                self.agents[s].checkpoint_label = f"Omi-{s} (partner)"
                self.seat_versions[s] = "partner"
            self.mind_mode = "partner"
            self._cache_state("partner", self.agents["B"])

    def _cache_state(self, key: str, ag: AgenticOmi) -> None:
        self._cached_weights[key] = {
            "core": {k: v.detach().cpu().clone() for k, v in ag.core.state_dict().items()},
            "pred": {k: v.detach().cpu().clone() for k, v in ag.predictor.state_dict().items()},
        }

    def _load_cached(self, seat: str, key: str) -> bool:
        bundle = self._cached_weights.get(key)
        if not bundle or seat not in self.agents:
            return False
        ag = self.agents[seat]
        ag.core.load_state_dict(bundle["core"])
        ag.predictor.load_state_dict(bundle["pred"])
        ag.checkpoint_label = f"Omi-{seat} ({key})"
        return True

    def _reset_seat_from0(self, seat: str) -> None:
        self.agents[seat] = self._make_agent(seat, "from-0")
        self.seat_versions[seat] = "from-0"
        self.seat_partners.pop(seat, None)

    def _reset_space(self, *, seed: int | None = None, carry_memory: bool = False) -> None:
        self.obs, self.info = self.world.reset(seed=seed)
        self.field.reset(seats=self.world.seats, r_min=self.kernel_cfg.hear_radius_min, r_max=self.kernel_cfg.hear_radius_max)
        self.world_surprise = 0.0
        self.popups = []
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

    # --- Continuous Live / Pause-Idle Loop ---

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
                logger.exception("Live loop tick error")

    # --- Unified Controls: Unbounded Depth, Fresh Seed, Backend Twin, Mind Mode, Seat, Clock ---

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
            return self.snapshot()

    def set_depth(self, depth: int, *, seed: int | None = None, reset_mind: bool = False) -> dict[str, Any]:
        """Set unbounded procedural room depth (1, 2, 3, ... — zero artificial room cap!)."""
        with self._lock:
            d = max(1, int(depth))
            self.world_cfg.depth = d
            self.world_cfg.n_agents = None
            self.world_cfg.reward_mode = "rival" if self.mind_mode == "rival" else "partner"
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            if reset_mind:
                for s in ("A", "B", "C"):
                    self._reset_seat_from0(s)
                self.mind_mode = "from-0"
            self._reset_space(seed=seed, carry_memory=False)
            self.events.emit("depth_change", depth=d, room_seed=self.world.room_seed, backend=self.world_cfg.backend)
            return self.snapshot()

    def new_room(self, *, seed: int | None = None) -> dict[str, Any]:
        with self._lock:
            self._reset_space(seed=seed, carry_memory=False)
            self.events.emit("new_room", depth=self.world.depth, room_seed=self.world.room_seed)
            return self.snapshot()

    def set_backend(self, backend: str) -> dict[str, Any]:
        """Switch seamlessly between Discrete Grid and its exact continuous MuJoCo Twin on the SAME room seed!"""
        with self._lock:
            bk = "mujoco" if (backend or "").strip().lower() == "mujoco" else "grid"
            cur_seed = self.world.room_seed
            self.world_cfg.backend = bk  # type: ignore[assignment]
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            self._reset_space(seed=cur_seed, carry_memory=True)
            self.events.emit("backend_change", backend=bk, depth=self.world.depth, room_seed=cur_seed)
            return self.snapshot()

    def set_mind_mode(self, mode: str, *, train_steps: int = 1024) -> dict[str, Any]:
        with self._lock:
            m = _norm_mind_mode(mode)
            self.mind_mode = m
            self.world_cfg.reward_mode = "rival" if m == "rival" else "partner"
            self.world.config.reward_mode = self.world_cfg.reward_mode

            if m == "from-0":
                for s in ("A", "B", "C"):
                    self._reset_seat_from0(s)
            else:
                from eval.train import train_agent, train_self_play

                steps = max(256, int(train_steps))
                if not self._load_cached("B", m):
                    out_dir = Path(f"/tmp/omi_live_{m}")
                    a_cfg = AgentConfig(
                        total_steps=steps,
                        rollout_steps=128,
                        seq_len=12,
                        checkpoint_every=steps,
                        seed=42 if m == "partner" else 77,
                    )
                    if m == "partner":
                        w_cfg = WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False, reward_mode="partner")
                        res = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                    else:
                        w_cfg = WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False, reward_mode="rival")
                        res = train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                    self.agents["B"].load(res["latest_checkpoint"])
                    self.agents["B"].checkpoint_label = f"Omi-B ({m})"
                    self._cache_state(m, self.agents["B"])

                self.seat_versions["B"] = m
                self.seat_partners.pop("B", None)

                if m == "partner":
                    for s in ("A", "C"):
                        self._load_cached(s, "partner")
                        self.seat_versions[s] = "partner"
                        self.seat_partners.pop(s, None)
                else:
                    # In Rival mode, Agent A stays Partner (if cached) or from-0 so Agent <-> Agent pits Partner vs Rival!
                    if self._load_cached("A", "partner"):
                        self.seat_versions["A"] = "partner"
                        self.seat_partners.pop("A", None)
                    else:
                        self._reset_seat_from0("A")
                    if self._load_cached("C", "partner"):
                        self.seat_versions["C"] = "partner"
                        self.seat_partners.pop("C", None)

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
            if s == "B" and v in ("from-0", "partner", "rival"):
                return self.set_mind_mode(v)
            self.seat_versions[s] = v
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
        reward_mode: str | None = None,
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
            if reward_mode in ("partner", "rival"):
                self.world_cfg.reward_mode = reward_mode  # type: ignore[assignment]
            self.world = make_world(self.world_cfg, kernel_cfg=self.kernel_cfg)
            if human_seat != "__KEEP__":
                self.human_seat = None if (not human_seat or str(human_seat).upper() not in self.world.seats) else str(human_seat).upper()
            if reset_agent:
                self._build_agents(checkpoint=None)
                self.mind_mode = "from-0"
            self._reset_space(seed=seed, carry_memory=False)
            return self.snapshot()

    def emit_human_ping(
        self,
        *,
        tone: list[float] | np.ndarray | None = None,
        preset: str = "",
        text: str = "",
        emit_immediately: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if not self.human_seat or not self.world.alive.get(self.human_seat, False):
                return self.snapshot()
            self._pending_ping = {"tone": tone, "preset": (preset or "").strip().lower(), "text": (text or "").strip()}
            self._presence_breath_ticks = max(self._presence_breath_ticks, 6)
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
        if payload.get("tone") is not None:
            t = np.clip(np.asarray(payload["tone"], dtype=np.float32).reshape(-1)[:2], -1.0, 1.0)
        elif preset == "echo":
            # Echo Omi's most recent active 2D tone harmonically!
            peer_tone = self.expression.last_active_tone("B" if hs != "B" else "A")
            t = np.asarray(peer_tone if peer_tone is not None else PRESET_TONES["warm"], dtype=np.float32)
        elif preset in PRESET_TONES:
            t = np.asarray(PRESET_TONES[preset], dtype=np.float32)
        elif txt:
            w, _ = project_text_to_wave(txt, wave_dim=self.agent_cfg.tone_dim)
            t = w[:2]
        else:
            t = np.asarray(PRESET_TONES["call"], dtype=np.float32)
        return {
            "sender": hs,
            "tone": t.tolist(),
            "origin": self.world.pos[hs].tolist(),
            "radius": self.kernel_cfg.hear_radius_max,
            "note": txt,
        }

    # --- Core Procedural Room Beat ---

    def tick(
        self,
        *,
        human_force: list[float] | np.ndarray | None = None,
        human_tone: list[float] | np.ndarray | None = None,
        human_preset: str = "",
        human_text: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            prev_seed = self.world.room_seed
            actions: dict[str, Any] = {}
            emitted_pings: list[dict[str, Any]] = []
            decisions: dict[str, dict[str, Any]] = {}
            prev_obs: dict[str, np.ndarray] = {}
            prev_msg: dict[str, np.ndarray] = {}

            for s in self.world.alive_seats:
                ev_s, msg_s, pdir_s = self.field.perceive_for(s, self.world.pos[s])

                if s == self.human_seat:
                    hf = self._human_force if human_force is None else np.clip(np.asarray(human_force, dtype=np.float32).reshape(2), -1.0, 1.0)
                    actions[s] = hf
                    pending = self._pending_ping
                    self._pending_ping = None
                    if human_tone is not None or human_preset or human_text:
                        pending = {"tone": human_tone, "preset": human_preset, "text": human_text}
                    if pending is not None:
                        hp = self._prepare_human_ping(pending)
                        if hp is not None:
                            emitted_pings.append(hp)
                            w4 = [hp["tone"][0], hp["tone"][1], 0.0, 0.0]
                            self.mirror.record_emission(tick=self.field.tick, sender=s, amp=0.75, wave=w4, force=hf)
                elif s in self.seat_partners:
                    p = self.seat_partners[s]
                    p.observe_ping(pdir_s, tone=ev_s.tone if ev_s is not None else None)
                    v = self.world.get_seat_view(s)
                    actions[s] = p.act(v, self.world.rng)
                    pt = p.maybe_ping(v, self.world.step_count, self.world.rng)
                    if pt is not None:
                        emitted_pings.append(
                            {"sender": s, "tone": pt.tolist(), "origin": self.world.pos[s].tolist(), "radius": self.kernel_cfg.hear_radius_max}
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
                    self.mirror.record_gate(s, [float(dec["gate_val"]), float(dec["gate_val"]), 1.0])
                    if dec["emitted"]:
                        emitted_pings.append(
                            {"sender": s, "tone": dec["tone"], "origin": self.world.pos[s].tolist(), "radius": self.kernel_cfg.hear_radius_max}
                        )
                        w4 = [dec["tone"][0], dec["tone"][1], 0.0, 0.0]
                        self.mirror.record_emission(tick=self.field.tick, sender=s, amp=0.72, wave=w4, force=dec["force_action"])

            next_obs, rewards, term, trunc, info = step_room(
                self.world,
                self.field,
                actions=actions,
                emitted_pings=emitted_pings,
            )
            self.obs = next_obs
            self.info = info

            room_changed = (self.world.room_seed != prev_seed)
            if room_changed:
                self.field.reset(seats=self.world.seats, r_min=self.kernel_cfg.hear_radius_min, r_max=self.kernel_cfg.hear_radius_max)
                self.popups = []
                self.expression.reset(seats=self.world.seats)
                for s in self.world.seats:
                    self.agents[s].reset_episode(carry_memory=False, energy=self.world.energies[s], alive=True)
                for p in self.seat_partners.values():
                    p.reset()
                if self.human_seat and self.human_seat not in self.world.seats:
                    self.human_seat = "A"

            self.popups = [{**p, "ttl": p["ttl"] - 1} for p in self.popups if p.get("ttl", 0) > 1]
            for p in info.get("popups", []):
                self.popups.append({**p, "ttl": 7})

            if not room_changed:
                for s, dec in decisions.items():
                    if s not in next_obs:
                        continue
                    _, next_msg_s, _ = self.field.perceive_for(s, self.world.pos[s])
                    if self.seat_versions.get(s) == "rival":
                        seat_reward = float(info.get("r_rival", {}).get(s, rewards[s]))
                    else:
                        seat_reward = float(info.get("r_partner", {}).get(s, rewards[s]))
                    lstats = self.agents[s].learn_from_transition(
                        obs=prev_obs[s],
                        msg_vec=prev_msg[s],
                        decision=dec,
                        next_obs=next_obs[s],
                        next_msg_vec=next_msg_s,
                        ext_reward=seat_reward,
                        new_energy=self.world.energies[s],
                        alive_after=True,
                        done=bool(term or trunc or info.get("ended")),
                        online_learn=self.online_learn,
                    )
                    if s == "B":
                        self.world_surprise = 0.68 * self.world_surprise + 0.32 * float(lstats["pred_error"])

            # Update symmetric non-verbal ReciprocalExpression (ZERO canned English text!)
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

    def quick_train(self, *, steps: int = 1024, mode: str = "partner", reward_mode: str | None = None) -> dict[str, Any]:
        from eval.train import train_agent, train_self_play

        with self._lock:
            out_dir = Path("runs/live_train")
            rm = reward_mode or ("rival" if _norm_mind_mode(mode) == "rival" else "partner")
            w_cfg = WorldConfig(
                backend="grid",
                depth=0,
                max_steps=46,
                continuous_flow=False,
                reward_mode=rm,  # type: ignore[arg-type]
            )
            a_cfg = AgentConfig(total_steps=max(256, int(steps)), rollout_steps=128, seq_len=12, checkpoint_every=max(256, int(steps)))
            if rm == "rival":
                summary = train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                tag = "rival"
            else:
                summary = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, kernel_cfg=KernelConfig(log_dir=None), output_dir=out_dir, verbose=False)
                tag = "partner"
            self.agents["B"].load(summary["latest_checkpoint"])
            self.agents["B"].checkpoint_label = f"Omi-B ({tag})"
            self._cache_state(tag, self.agents["B"])
            self.mind_mode = tag
            self.seat_versions["B"] = tag
            self.seat_partners.pop("B", None)
            if tag == "partner":
                for s in ("A", "C"):
                    self._load_cached(s, "partner")
                    self.seat_versions[s] = "partner"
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
                if s == self.human_seat:
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": True,
                        "version": "human",
                        "energy": e_val,
                        "braced": br,
                        "contact": ct,
                        "clashes": int(self.world.rules.clashes.get(s, 0)),
                        "shares": int(self.world.rules.shares.get(s, 0)),
                        "probabilities": {},
                    }
                elif s in self.seat_partners:
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": True,
                        "version": self.seat_versions[s],
                        "energy": e_val,
                        "braced": br,
                        "contact": ct,
                        "clashes": int(self.world.rules.clashes.get(s, 0)),
                        "shares": int(self.world.rules.shares.get(s, 0)),
                        "probabilities": {},
                    }
                else:
                    ag = self.agents[s]
                    ag_snaps[s] = {
                        "seat": s,
                        "alive": True,
                        "version": self.seat_versions[s],
                        "updates": int(ag.total_ticks),
                        "energy": e_val,
                        "braced": br,
                        "contact": ct,
                        "clashes": int(self.world.rules.clashes.get(s, 0)),
                        "shares": int(self.world.rules.shares.get(s, 0)),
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
                "gates_closed": self.world.gates_closed,
                "online_learn": self.online_learn,
                "round_count": self.world.round_count,
                "rooms_cleared": self.world.rooms_cleared,
                "shared_warmth": self.world.rules.shared_warmth,
                "shared_holder": self.world.rules.shared_holder,
                "outcome": self.world.rules.outcome,
                "energies": {s: round(float(self.world.rules.energies.get(s, 0.0)), 1) for s in self.world.seats},
                "braced": {s: bool(self.world.rules.braced.get(s, False)) for s in self.world.seats},
                "contact": {s: float(self.world.rules.last_contact.get(s, 0.0)) for s in self.world.seats},
                "clashes": {s: int(self.world.rules.clashes.get(s, 0)) for s in self.world.seats},
                "shares": {s: int(self.world.rules.shares.get(s, 0)) for s in self.world.seats},
                "gate_toggles": int(self.world.rules.gate_toggles),
                "popups": list(self.popups),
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
