"""Continuous-time conversational agent node (OmiChatRoom).

Implements one agent instance with:
  - Unified token-level model Q_omi = P_world + Delta_psi (per-agent low-rank adapter + time embedding)
  - Model-agnostic persistent episodic Information Bank (D_i) with retrieval and unbiased consolidation
  - Continuous-time 3-component Log-Normal mixture timing model with peer-adaptive cadence
  - Two symmetric outward modes (hold_silence, express_outward) with Semi-Markov differential TD
  - Quiet idle consolidation inside hold_silence when energy and unprocessed memories permit
  - Safe world-model hotswapping (adapters keyed by model_id) and warm re-adaptation from D_i
  - Finite energy reservoir E(t) depleted by real compute, update, and idle costs: dE/dt = r(t) - c(t)
"""

from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import torch

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.energy import EnergyReservoir
from core.memory import InformationBank
from core.mind import (
    MODE_EXPRESS,
    MODE_SILENCE,
    NUM_MODES,
    MindAction,
    OmiChatMind,
    build_policy_scalars,
)
from core.spacetime import (
    ContinuousTimeModel,
    SpaceTimeEstimate,
    lognormal_survival_scalar,
    mixture_survival_scalar,
)
from core.trace import TraceLogger
from substrates.base import MetabolicCost, TurnScore
from substrates.router import SubstrateRouter


def format_duration(sec: float) -> str:
    s = max(0.0, float(sec))
    if s < 60.0:
        return f"{s:.0f}s"
    if s < 3600.0:
        return f"{s / 60.0:.1f}m"
    if s < 86400.0:
        return f"{s / 3600.0:.1f}h"
    return f"{s / 86400.0:.1f}d"


@dataclass
class ChatMessage:
    """Single message in the user-agent conversation stream."""

    id: int
    kind: str  # "peer" | "omi"
    sender: str
    text: str
    t_rel: float
    dt_prev: float
    substrate: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    ts_wall: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "sender": self.sender,
            "text": self.text,
            "t_rel": round(float(self.t_rel), 3),
            "t_label": format_duration(self.t_rel),
            "dt_prev": round(float(self.dt_prev), 3),
            "dt_label": format_duration(self.dt_prev),
            "ts_wall": round(float(self.ts_wall), 3),
            "substrate": self.substrate,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ChatMessage:
        return cls(
            id=int(d["id"]),
            kind=str(d["kind"]),
            sender=str(d["sender"]),
            text=str(d["text"]),
            t_rel=float(d["t_rel"]),
            dt_prev=float(d["dt_prev"]),
            substrate=str(d.get("substrate", "")),
            meta=dict(d.get("meta") or {}),
            ts_wall=float(d.get("ts_wall", time.time())),
        )


class OmiChatRoom:
    """Independent conversational agent node with unified Q_omi = P_world + Delta_psi, InformationBank, and bounded energy."""

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        substrate_cfg: SubstrateConfig | None = None,
        rl_cfg: RLConfig | None = None,
        *,
        node_id: str = "local",
        owner_name: str = "You",
        router: SubstrateRouter | None = None,
        enable_heartbeat: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.node_id = str(node_id)
        self.owner_name = str(owner_name)
        self.physics = copy.deepcopy(physics) if physics is not None else ChatPhysicsConfig()
        self.substrate_cfg = copy.deepcopy(substrate_cfg) if substrate_cfg is not None else SubstrateConfig()
        self.rl_cfg = copy.deepcopy(rl_cfg) if rl_cfg is not None else RLConfig()

        self.router = router or SubstrateRouter(self.substrate_cfg)
        self.logger = TraceLogger(self.physics.log_dir, run_name=self.node_id.lower())

        self._stop_evt = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._init_state()

        if enable_heartbeat:
            self.start_heartbeat()

    def _init_state(self) -> None:
        for sub in self.router.substrates.values():
            sub.reset_adapter(self.node_id)

        ctx_dim = int(self.router.get().hidden_size)
        self.mind = OmiChatMind(self.physics, self.rl_cfg, ctx_dim=ctx_dim, seed=int(self.rl_cfg.seed))
        self.spacetime = ContinuousTimeModel(
            ctx_dim=ctx_dim,
            num_modes=NUM_MODES,
            n_components=int(self.physics.time_mixture_components),
            hidden_dim=int(self.physics.temporal_hidden_dim),
            world_cadence_rate=self.physics.world_cadence_rate,
            lr=self.rl_cfg.lr_predictor,
            seed=int(self.rl_cfg.seed),
        )
        self.spacetime.default_peer_id = self.owner_name
        self._n_params_mind = sum(p.numel() for p in self.mind.parameters())
        self._n_params_st = sum(p.numel() for p in self.spacetime.parameters())
        self._sim_rng = np.random.default_rng(int(self.rl_cfg.seed) + 7919)

        self.memory = InformationBank(max_records=int(self.physics.memory_max_records))
        self._adapters_by_model: dict[str, dict[str, Any]] = {}
        active_sub = self.router.get()
        self._ctx_model_id: str = str(getattr(active_sub, "model_id", active_sub.name) or active_sub.name)
        self._ctx_substrate_name: str = str(active_sub.name)
        self.cached_h_ctx = np.zeros(ctx_dim, dtype=np.float32)

        self._start_mono = time.monotonic()
        self.time_offset_sec = 0.0

        self.last_event_t = 0.0
        self.last_omi_speak_t = -60.0
        self.last_beat_t = 0.0
        self._last_gen_dt = 0.0
        self._last_consolidate_t = -60.0

        self.peer_last_t: dict[str, float] = {self.owner_name: 0.0}
        self.peer_msg_count: dict[str, int] = {self.owner_name: 0}
        self.peer_last_h_ctx: dict[str, np.ndarray] = {self.owner_name: self.cached_h_ctx.copy()}
        self.peer_last_mode_oh: dict[str, torch.Tensor] = {self.owner_name: self.mind.last_mode_onehot.clone()}

        self.reservoir = EnergyReservoir(self.physics)
        self.consolidate_steps: int = 0
        self.portal_turns: int = 0
        self.last_mode: str = "hold_silence"
        self.last_sq: float = 1.0
        self._live_activity: str = ""

        self._next_id = 1
        self._next_notice_id = 1
        self.messages: list[ChatMessage] = []
        self.notices: list[dict[str, Any]] = []
        self.context: list[dict[str, Any]] = []
        self._pending_speech: dict[str, dict[str, Any]] = {}
        self.telemetry: list[dict[str, Any]] = []

        self.step_count = 0
        self.cum_i_rel = 0.0
        self.cum_cost = 0.0
        self.cum_j = 0.0
        self.last_cost = MetabolicCost(substrate=self.router.active_name)
        self._world_entropies: list[float] = []
        self.last_turn_metrics: dict[str, Any] = {
            "i_space": 0.0,
            "i_speech": 0.0,
            "i_adapt": 0.0,
            "i_time": 0.0,
            "i_rel": 0.0,
            "c_burn": 0.0,
            "j_net": 0.0,
            "beta": round(float(self.physics.metabolic_beta), 4),
            "step": 0,
        }

        self.spacetime.begin_interval(self.cached_h_ctx, self.mind.last_mode_onehot, peer_id=self.owner_name)
        idle_p_sil = round(math.exp(-float(self.physics.world_cadence_rate) * float(self.physics.heartbeat_sec)), 4)
        self.last_metrics: dict[str, Any] = {
            "i_space": 0.0,
            "i_speech": 0.0,
            "i_adapt": 0.0,
            "i_time": 0.0,
            "i_silence_log_ratio": 0.0,
            "i_rel": 0.0,
            "c_burn": 0.0,
            "j_net": 0.0,
            "energy": round(self.energy, 4),
            "energy_max": round(float(self.physics.energy_max), 4),
            "energy_regen_per_sec": round(float(self.physics.energy_regen_per_sec), 6),
            "beta": round(float(self.physics.metabolic_beta), 4),
            "active": True,
            "manual_paused": False,
            "inactive": False,
            "sq_survival": 1.0,
            "sp_survival": 1.0,
            "mu_tau": round(self.spacetime.mu0, 4),
            "sigma_tau": round(self.spacetime.sigma0, 4),
            "pub_mu_tau": round(self.spacetime.pub_mu_t, 4),
            "pub_sigma_tau": round(self.spacetime.pub_sigma_t, 4),
            "expected_wait_sec": round(math.exp(self.spacetime.mu0), 2),
            "express_rate_hz": round(float(self.physics.world_cadence_rate), 5),
            "ci_omi_to_peer": 0.0,
            "ci_peer_to_omi": 0.0,
            "mode": "hold_silence",
            "mode_probs": [0.5, 0.5],
            "incoming_speak_prob": 0.5,
            "idle_quiet_prob": idle_p_sil,
            "kl_space": 0.0,
            "retrieved_count": 0,
            "cost_breakdown": dict(self.cost_breakdown_last),
        }

    def _sync_ctx_dim(self, new_dim: int, *, model_id: str | None = None, force: bool = False) -> None:
        d = int(new_dim)
        mid = str(model_id) if model_id is not None else self._ctx_model_id
        model_changed = bool(mid and self._ctx_model_id and mid != self._ctx_model_id)
        reset = bool(force or model_changed)
        if mid:
            self._ctx_model_id = mid
        if reset or d != self.mind.ctx_dim:
            self.mind.resize_ctx_dim(d, force=reset)
            self._n_params_mind = sum(p.numel() for p in self.mind.parameters())
        if reset or d != self.spacetime.ctx_dim:
            self.spacetime.resize_ctx_dim(d, force=reset)
            self._n_params_st = sum(p.numel() for p in self.spacetime.parameters())
        if reset or self.cached_h_ctx.shape[0] != d:
            self.cached_h_ctx = np.zeros(d, dtype=np.float32)
        for pid, vec in list(self.peer_last_h_ctx.items()):
            if reset or vec.shape[0] != d:
                self.peer_last_h_ctx[pid] = np.zeros(d, dtype=np.float32)

    @property
    def is_active(self) -> bool:
        return self.reservoir.is_active

    @property
    def energy(self) -> float:
        return self.reservoir.energy

    @property
    def energy_debt(self) -> float:
        return self.reservoir.energy_debt

    @property
    def total_energy_granted(self) -> float:
        return self.reservoir.total_energy_granted

    @property
    def total_energy_regen(self) -> float:
        return self.reservoir.total_energy_regen

    @property
    def total_energy_user_granted(self) -> float:
        return self.reservoir.total_energy_user_granted

    @property
    def manual_paused(self) -> bool:
        return self.reservoir.manual_paused

    @property
    def inactive(self) -> bool:
        return self.reservoir.inactive

    @property
    def status(self) -> str:
        return self.reservoir.status

    @property
    def live_activity(self) -> str:
        """Lock-free current physical action for live UI/CLI status while GPU work holds _lock."""
        act = self._live_activity
        if act:
            return act
        st = self.reservoir.status
        return "hold_silence" if st == "active" else st

    @property
    def cost_breakdown_cum(self) -> dict[str, float]:
        return self.reservoir.cost_breakdown_cum

    @property
    def cost_breakdown_last(self) -> dict[str, float]:
        return self.reservoir.cost_breakdown_last

    def start_heartbeat(self) -> None:
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._stop_evt.clear()
        self._hb_thread = threading.Thread(
            target=self._heartbeat_loop, name=f"omi-hb-{self.node_id}", daemon=True
        )
        self._hb_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_evt.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=2.0)

    def _heartbeat_loop(self) -> None:
        while not self._stop_evt.wait(timeout=max(0.5, float(self.physics.heartbeat_sec))):
            try:
                self.tick_continuous()
            except Exception as exc:
                self.logger.log("heartbeat_error", {"node_id": self.node_id, "error": f"{type(exc).__name__}: {exc}"})

    def now(self) -> float:
        return (time.monotonic() - self._start_mono) + self.time_offset_sec

    def peer_silence_elapsed(self, peer_id: str | None = None) -> float:
        pid = peer_id or self.owner_name
        last_t = self.peer_last_t.get(pid, 0.0)
        return max(0.0, self.now() - last_t)

    def drop_peer(self, peer_id: str) -> None:
        """Evict a disconnected peer edge from active silence tracking and pending speech credit."""
        pid = str(peer_id or "").strip()
        if not pid or pid == self.owner_name:
            return
        with self._lock:
            self.peer_last_t.pop(pid, None)
            self.peer_last_h_ctx.pop(pid, None)
            self.peer_last_mode_oh.pop(pid, None)
            self._pending_speech.pop(pid, None)
            ps = self.spacetime.peer_states.get(pid)
            if ps is not None:
                ps.interval_forecast = None
                ps.interval_credited_ratio = 0.0

    def _sync_energy_metrics(self, *, woke: bool = False) -> None:
        self.last_metrics["energy"] = round(self.energy, 4)
        self.last_metrics["energy_regen_per_sec"] = round(max(0.0, float(self.physics.energy_regen_per_sec)), 6)
        self.last_metrics["active"] = bool(self.is_active)
        self.last_metrics["manual_paused"] = bool(self.manual_paused)
        self.last_metrics["inactive"] = bool(self.inactive)
        if self.manual_paused:
            self.last_metrics["mode"] = "paused"
        elif self.inactive:
            self.last_metrics["mode"] = "inactive"
        elif (woke or self.is_active) and self.last_metrics.get("mode") in ("inactive", "paused"):
            self.last_metrics["mode"] = "hold_silence"

    def _add_notice(self, kind: str, text: str, *, t_rel: float | None = None) -> dict[str, Any]:
        """Record an observational UI/CLI timeline event (never enters LLM context or InformationBank)."""
        rec = {
            "id": int(self._next_notice_id),
            "kind": str(kind),
            "text": str(text),
            "t_rel": round(float(self.now() if t_rel is None else t_rel), 2),
            "ts_wall": round(time.time(), 3),
        }
        self._next_notice_id += 1
        self.notices.append(rec)
        if len(self.notices) > 80:
            self.notices = self.notices[-80:]
        return rec

    def _regen_while_standby(self, dt_sec: float, now_t: float) -> tuple[float, bool]:
        actual_regen, woke = self.reservoir.regen_while_standby(dt_sec)
        if woke:
            self._add_notice("status", "active (regenerated from standby)", t_rel=now_t)
            self.logger.log(
                "auto_wake_regen",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "t_rel": round(now_t, 2),
                    "energy": round(self.energy, 4),
                },
            )
        self._sync_energy_metrics(woke=woke)
        return actual_regen, woke

    def _burn_fuel(
        self,
        breakdown: dict[str, float],
        now_t: float,
        *,
        merge_last: bool = False,
        dt_sec: float = 0.0,
    ) -> tuple[float, bool]:
        c_burned, newly_inactive = self.reservoir.burn(breakdown, merge_last=merge_last, dt_sec=dt_sec)
        if newly_inactive:
            self._add_notice("status", "inactive · E = 0 · 0 W standby", t_rel=now_t)
            self.logger.log(
                "auto_pause_empty",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "t_rel": round(now_t, 2),
                    "cum_cost": round(self.cum_cost + c_burned, 4),
                    "energy_debt": round(self.energy_debt, 4),
                },
            )
        return c_burned, newly_inactive

    def grant_energy(self, amount: float) -> dict[str, Any]:
        """External supporter supplies energy r_user(t) > 0, repaying any debt 1:1 and waking at E > 0."""
        with self._lock:
            actual_added, woke = self.reservoir.grant(amount)
            if woke:
                now_w = self.now()
                self.last_beat_t = now_w
                self._add_notice("status", "active", t_rel=now_w)
            if float(amount) > 0.0:
                self._sync_energy_metrics(woke=woke)
                self.logger.log(
                    "grant_energy",
                    {
                        "node_id": self.node_id,
                        "step": self.step_count,
                        "t_rel": round(self.now(), 2),
                        "amount": round(actual_added, 4),
                        "energy": round(self.energy, 4),
                        "metrics": dict(self.last_metrics),
                    },
                )
            return self.snapshot()

    def set_paused(self, paused: bool) -> dict[str, Any]:
        """Manual Standby Pause / Resume: 0.000 W compute (stops basal drain & reasoning); external r_base continues."""
        with self._lock:
            now_t = self.now()
            changed = bool(paused) != self.manual_paused
            dt_paused = max(0.0, now_t - self.last_beat_t) if self.manual_paused else 0.0
            if changed:
                self.last_beat_t = now_t
            _, woke = self.reservoir.set_paused(paused, dt_paused=dt_paused)
            self._sync_energy_metrics(woke=woke)
            if changed:
                lbl = "paused · 0 W standby" if self.manual_paused else (
                    "inactive · E = 0 · 0 W standby" if self.inactive else "active"
                )
                self._add_notice("status", lbl, t_rel=now_t)
                self.logger.log(
                    "set_paused",
                    {
                        "node_id": self.node_id,
                        "step": self.step_count,
                        "t_rel": round(now_t, 2),
                        "paused": bool(self.manual_paused),
                        "status": self.reservoir.status,
                        "energy": round(self.energy, 4),
                    },
                )
            return self.snapshot()

    def reset(self) -> dict[str, Any]:
        """Explicit user reset / fresh neutral birth."""
        with self._lock:
            self._init_state()
            sub = self.router.get()
            self.logger.log(
                "reset",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "t_rel": round(self.now(), 2),
                    "substrate": self.router.active_name,
                    "model_id": str(getattr(sub, "model_id", sub.name)),
                    "energy": round(self.energy, 4),
                },
            )
            return self.snapshot()

    def _append_unified_context(self, sender: str, text: str, t_rel: float) -> None:
        self.context.append({"sender": sender, "text": text, "t_rel": t_rel})
        if len(self.context) > self.physics.max_context_turns * 2:
            self.context = self.context[-self.physics.max_context_turns * 2 :]

    def _append_personal_message(self, msg: ChatMessage) -> None:
        self.messages.append(msg)
        if len(self.messages) > 160:
            self.messages = self.messages[-160:]
        self._append_unified_context(msg.sender, msg.text, msg.t_rel)

    def _retrieve_memories(self, query: str, recent_ctx: list[dict[str, Any]]) -> list[str]:
        """Retrieve top-k non-recent entries from InformationBank D_i for Q_omi."""
        if len(self.memory) == 0 or int(self.physics.memory_top_k) <= 0:
            return []
        exclude = {str(t.get("text", "")).strip() for t in recent_ctx if str(t.get("text", "")).strip()}
        if query and query.strip():
            exclude.add(query.strip())
        recs = self.memory.retrieve(query, exclude_texts=exclude, top_k=int(self.physics.memory_top_k))
        return [self.memory.format_memory(r) for r in recs]

    def _record_telemetry(self, t_rel: float, mode: str, m: dict[str, Any]) -> None:
        self.telemetry.append(
            {
                "step": self.step_count,
                "t_rel": round(float(t_rel), 2),
                "mode": mode,
                "i_space": round(float(m["i_space"]), 4),
                "i_speech": round(float(m.get("i_speech", 0.0)), 4),
                "i_adapt": round(float(m.get("i_adapt", 0.0)), 4),
                "i_time": round(float(m["i_time"]), 4),
                "i_rel": round(float(m["i_rel"]), 4),
                "c_burn": round(float(m["c_burn"]), 4),
                "j_net": round(float(m["j_net"]), 4),
                "energy": round(float(m["energy"]), 4),
                "beta": round(float(m["beta"]), 4),
                "sq": round(float(m["sq_survival"]), 4),
                "sp": round(float(m["sp_survival"]), 4),
                "ci_fwd": round(float(m["ci_omi_to_peer"]), 4),
                "ci_rev": round(float(m["ci_peer_to_omi"]), 4),
            }
        )
        if len(self.telemetry) > 120:
            self.telemetry = self.telemetry[-120:]

    def _run_consolidate(self, now_t: float, *, ema_dt_override: float | None = None) -> float:
        """Quiet idle consolidation inside hold_silence: replay an episode from D_i into Delta_psi."""
        rec = self.memory.sample_for_consolidation(self._sim_rng)
        if rec is None:
            return 0.0
        prev_act = self._live_activity
        self._live_activity = "consolidating"
        try:
            prev_con_t = self._last_consolidate_t
            idle_dt = (
                float(ema_dt_override)
                if ema_dt_override is not None
                else max(1.0, min(300.0, float(now_t - prev_con_t)))
            )
            self.consolidate_steps += 1
            self._last_consolidate_t = now_t
            sub = self.router.get()
            info = sub.learn_read_step(
                rec.text,
                rec.context_tail,
                dt_peer_sec=rec.dt_peer,
                dt_omi_sec=rec.dt_omi,
                node_id=self.node_id,
                steps=1,
                ema_dt_sec=idle_dt,
                sender=rec.sender,
            )
            self._sync_ctx_dim(sub.hidden_size, model_id=str(getattr(sub, "model_id", sub.name) or sub.name))
            owner = self.owner_name
            self.cached_h_ctx = sub.encode_context(
                self.context[-self.physics.max_context_turns :],
                dt_peer_sec=max(0.5, now_t - self.peer_last_t.get(owner, 0.0)),
                dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                node_id=self.node_id,
            )
            mflops = float(info.get("mflops", 0.0))
            u_cost = float(info.get("update_cost", 0.0004 * (mflops / 1000.0)))
            return max(0.0, u_cost)
        finally:
            self._live_activity = prev_act

    def _express_outward(
        self,
        *,
        dt_peer_sec: float,
        dt_omi_sec: float,
        retrieved_memories: list[str] | None = None,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        sub_gen = self.router.get()
        use_ctx = self.context[-self.physics.max_context_turns :]
        prev_act = self._live_activity
        self._live_activity = "writing"
        try:
            omi_text, h_ctx, gen_meta, gen_cost = sub_gen.generate(
                use_ctx,
                dt_peer_sec=dt_peer_sec,
                dt_omi_sec=dt_omi_sec,
                max_new_tokens=int(self.substrate_cfg.max_new_tokens),
                node_id=self.node_id,
                retrieved_memories=retrieved_memories,
            )
            self._sync_ctx_dim(sub_gen.hidden_size, model_id=str(getattr(sub_gen, "model_id", sub_gen.name) or sub_gen.name))
            self.cached_h_ctx = h_ctx.copy()
            self.router.record_cost(gen_cost)
            return omi_text, h_ctx, {**gen_meta, "substrate": sub_gen.name, "tier": sub_gen.tier}, gen_cost
        except Exception as exc:
            self.logger.log(
                "generate_fallback",
                {"node_id": self.node_id, "substrate": sub_gen.name, "error": f"{type(exc).__name__}: {exc}"},
            )
            fallback = self.router.get("micro")
            omi_text, h_ctx, gen_meta, gen_cost = fallback.generate(
                use_ctx,
                dt_peer_sec=dt_peer_sec,
                dt_omi_sec=dt_omi_sec,
                max_new_tokens=int(self.substrate_cfg.max_new_tokens),
                node_id=self.node_id,
                retrieved_memories=retrieved_memories,
            )
            self.router.record_cost(gen_cost)
            return omi_text, h_ctx, {**gen_meta, "substrate": fallback.name, "fallback_reason": str(exc)[:120]}, gen_cost
        finally:
            self._live_activity = prev_act

    def _maybe_run_pre_act_ppo(
        self,
        *,
        est: SpaceTimeEstimate,
        now_t: float,
        is_incoming: bool,
        next_h_ctx: np.ndarray,
        next_scalars: np.ndarray,
        will_record_step: bool,
    ) -> float:
        """Run on-policy SMDP PPO over completed credited steps BEFORE sampling a_k (0-lag, exact 0-KL)."""
        if not will_record_step:
            return 0.0
        n_completed = len(self.mind.buffer)
        if n_completed < 2:
            return 0.0
        has_pending_event = any(not s.is_silence_beat for s in self.mind.buffer)
        last_partner_t = max(self.peer_last_t.values(), default=0.0)
        elapsed_since_partner = max(0.0, float(now_t - last_partner_t))
        past_reply_horizon = (
            est.sq_survival < 0.10
            and elapsed_since_partner >= max(60.0, 2.0 * min(86400.0, float(est.expected_wait_sec)))
        )
        will_ppo = (
            (is_incoming and n_completed >= self.rl_cfg.online_update_every)
            or ((not is_incoming) and (not has_pending_event) and n_completed >= self.rl_cfg.online_update_every)
            or (has_pending_event and (past_reply_horizon or n_completed >= 256))
        )
        if not will_ppo:
            return 0.0
        ppo_epochs = 3
        self.mind.update_ppo(
            last_h_ctx=next_h_ctx,
            last_scalars=next_scalars,
            epochs=ppo_epochs,
            flush_pending=True,
        )
        ppo_mflops = (6.0 * self._n_params_mind * n_completed * ppo_epochs) / 1e6
        return max(0.0, self.physics.learn_cost_per_mflop * ppo_mflops)

    def _commit_step(
        self,
        *,
        est: SpaceTimeEstimate,
        action: MindAction,
        breakdown: dict[str, float],
        now_t: float,
        omi_sub_name: str,
        omi_cost_obj: MetabolicCost,
        is_incoming: bool,
        mu_display: float,
        sig_display: float,
        pub_mu_display: float,
        pub_sig_display: float,
        last_scalars: np.ndarray,
        retrieved_count: int = 0,
        recorded_step: bool = True,
        dt_step: float = 0.0,
    ) -> dict[str, Any]:
        """Unified step finalizer: exact energy conservation + terminal SMDP PPO flush + telemetry."""
        total_c, newly_paused = self._burn_fuel(breakdown, now_t, merge_last=False, dt_sec=dt_step)
        beta_now = float(self.physics.metabolic_beta)

        if recorded_step:
            self.mind.assign_last_reward(
                -beta_now * total_c, done=newly_paused, dt_sec=(dt_step if dt_step > 0.0 else None)
            )
        else:
            self.mind.credit_last_step(-beta_now * total_c, done=newly_paused, add_dt_sec=dt_step)

        if newly_paused and len(self.mind.buffer) >= 2:
            n_completed = len(self.mind.buffer)
            ppo_epochs = 3
            self.mind.update_ppo(
                last_h_ctx=self.cached_h_ctx,
                last_scalars=last_scalars,
                epochs=ppo_epochs,
                flush_pending=True,
            )
            ppo_mflops = (6.0 * self._n_params_mind * n_completed * ppo_epochs) / 1e6
            ppo_raw = self.physics.learn_cost_per_mflop * ppo_mflops
            if ppo_raw > 0.0:
                ppo_burned, ppo_paused = self._burn_fuel({"update": ppo_raw}, self.now(), merge_last=True)
                total_c += ppo_burned
                newly_paused = newly_paused or ppo_paused

        j_net = est.i_rel - beta_now * total_c

        if is_incoming:
            self.last_turn_metrics = {
                "i_space": round(float(est.i_space), 4),
                "i_speech": round(float(est.i_speech), 4),
                "i_adapt": round(float(est.i_adapt), 4),
                "i_time": round(float(est.i_time), 4),
                "i_rel": round(float(est.i_rel), 4),
                "c_burn": round(float(total_c), 4),
                "j_net": round(float(j_net), 4),
                "beta": round(float(beta_now), 4),
                "step": int(self.step_count + 1),
            }

        self.last_mode = "inactive" if self.inactive else action.mode_name
        self.last_sq = est.sq_survival
        self.step_count += 1
        self.reservoir.update_status()

        self.cum_i_rel += est.i_rel
        self.cum_cost += total_c
        self.cum_j += j_net
        self.last_cost = MetabolicCost(
            substrate=omi_sub_name,
            latency_ms=omi_cost_obj.latency_ms,
            tokens_in=omi_cost_obj.tokens_in,
            tokens_out=omi_cost_obj.tokens_out,
            flops_m=omi_cost_obj.flops_m,
            c_scalar=total_c,
        )

        hb = max(0.5, float(self.physics.heartbeat_sec))
        idle_p_sil = float(np.clip(math.exp(-action.express_rate_hz * hb), 0.0, 1.0))

        metrics = {
            "i_space": round(est.i_space if is_incoming else 0.0, 4),
            "i_speech": round(est.i_speech if is_incoming else 0.0, 4),
            "i_adapt": round(est.i_adapt if is_incoming else 0.0, 4),
            "i_time": round(est.i_time, 4),
            "i_silence_log_ratio": round(est.i_silence_log_ratio, 4),
            "i_rel": round(est.i_rel, 4),
            "c_burn": round(total_c, 4),
            "j_net": round(j_net, 4),
            "energy": round(self.energy, 4),
            "energy_max": round(float(self.physics.energy_max), 4),
            "energy_regen_per_sec": round(float(self.physics.energy_regen_per_sec), 6),
            "beta": round(beta_now, 4),
            "active": bool(self.is_active),
            "manual_paused": bool(self.manual_paused),
            "inactive": bool(self.inactive),
            "sq_survival": round(est.sq_survival, 4),
            "sp_survival": round(est.sp_survival, 4),
            "mu_tau": round(mu_display, 4),
            "sigma_tau": round(sig_display, 4),
            "pub_mu_tau": round(pub_mu_display, 4),
            "pub_sigma_tau": round(pub_sig_display, 4),
            "expected_wait_sec": round(min(1e7, math.exp(mu_display)), 2),
            "express_rate_hz": round(action.express_rate_hz, 5),
            "ci_omi_to_peer": round(est.ci_omi_to_peer, 4),
            "ci_peer_to_omi": round(action.ci_peer_to_omi, 4),
            "mode": self.last_mode,
            "omi_substrate": omi_sub_name,
            "mode_probs": list(action.mode_probs),
            "incoming_speak_prob": round(float(self.mind.last_incoming_speak_prob), 4),
            "idle_quiet_prob": round(idle_p_sil, 4),
            "kl_space": round(est.kl_space, 5),
            "retrieved_count": int(retrieved_count),
            "cost_breakdown": dict(self.cost_breakdown_last),
        }
        self.last_metrics = metrics
        self._record_telemetry(now_t, self.last_mode, metrics)
        return metrics

    def _process_incoming(
        self,
        sender: str,
        text: str,
        *,
        is_portal_omi: bool = False,
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        """Unified incoming turn handler for both user messages and connected peer messages."""
        clean_text = (text or "").strip()
        clean_sender = (sender or self.owner_name).strip() or self.owner_name
        with self._lock:
            if not clean_text or not self.is_active:
                return None, self.snapshot()
            prev_act = self._live_activity
            self._live_activity = "reading"
            try:
                reply_text = self._process_incoming_locked(
                    clean_sender,
                    clean_text,
                    is_portal_omi=is_portal_omi,
                    dt_override=dt_override,
                    force_mode=force_mode,
                )
            finally:
                self._live_activity = prev_act
            return reply_text, self.snapshot()

    def _process_incoming_locked(
        self,
        clean_sender: str,
        clean_text: str,
        *,
        is_portal_omi: bool = False,
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> str | None:
        with self._lock:
            if dt_override is not None and dt_override > 0:
                self.time_offset_sec += float(dt_override)
            now_t = self.now()

            prev_peer_t = self.peer_last_t.get(clean_sender, 0.0)
            is_first_live_turn = (dt_override is None) and (self.peer_msg_count.get(clean_sender, 0) == 0)
            if dt_override is not None:
                dt_sec = max(0.1, float(dt_override))
            elif is_first_live_turn:
                dt_sec = 1.0 / max(1e-5, float(self.physics.world_cadence_rate))
            else:
                dt_sec = max(0.1, now_t - prev_peer_t)

            dt_since_beat = max(0.05, float(dt_override) if dt_override is not None else (now_t - self.last_beat_t))
            dt_prev_event = max(0.05, now_t - self.last_event_t) if self.messages else 0.0
            dt_omi = max(0.5, now_t - self.last_omi_speak_t)

            recent_ctx = list(self.context[-self.physics.max_context_turns :])
            # Strictly prequential memory retrieval for scoring a_k (queries past recent_ctx ONLY, never clean_text!)
            pre_query = " ".join(str(t.get("text", "")) for t in recent_ctx[-3:]).strip()
            score_mems = self._retrieve_memories(pre_query, recent_ctx) if pre_query else []

            if is_portal_omi:
                self.portal_turns += 1
                self._append_unified_context(clean_sender, clean_text, now_t)
            else:
                user_msg = ChatMessage(
                    id=self._next_id,
                    kind="peer",
                    sender=clean_sender,
                    text=clean_text,
                    t_rel=now_t,
                    dt_prev=dt_prev_event,
                    substrate=self.router.active_name,
                )
                self._next_id += 1
                self._append_personal_message(user_msg)

            self.peer_last_t[clean_sender] = now_t
            self.peer_msg_count[clean_sender] = self.peer_msg_count.get(clean_sender, 0) + 1
            self.last_event_t = now_t
            self.last_beat_t = now_t

            # 1. Strictly prequential 3-distribution scoring BEFORE updating Delta_psi
            sub_eval = self.router.get()
            ts: TurnScore = sub_eval.score_turn(
                clean_text,
                recent_ctx,
                dt_peer_sec=dt_sec,
                dt_omi_sec=dt_omi,
                node_id=self.node_id,
                retrieved_memories=score_mems,
                sender=clean_sender,
            )
            self._sync_ctx_dim(sub_eval.hidden_size, model_id=str(getattr(sub_eval, "model_id", sub_eval.name) or sub_eval.name))
            self.router.record_cost(ts.cost)

            prev_h_ctx = self.peer_last_h_ctx.get(
                clean_sender, np.zeros(self.mind.ctx_dim, dtype=np.float32)
            ).copy()
            prev_mode_oh = self.peer_last_mode_oh.get(
                clean_sender, torch.zeros(NUM_MODES, dtype=torch.float32)
            )
            use_interval = (dt_override is None) and (not is_first_live_turn)
            est: SpaceTimeEstimate = self.spacetime.evaluate_arrival(
                prev_h_ctx,
                prev_mode_oh,
                dt_sec,
                i_space=ts.i_space,
                i_speech=ts.i_speech,
                i_adapt=ts.i_adapt,
                world_entropy_cap=ts.world_entropy_cap,
                kl_space=ts.kl_div,
                peer_id=clean_sender,
                use_interval=use_interval,
            )
            if is_first_live_turn:
                # No inter-arrival interval dt_1 = t_1 - t_0 exists on partner j's 1st arrival, even if spacetime trained on other edges
                est.i_time = 0.0
                est.i_time_full = 0.0
                est.i_silence_log_ratio = 0.0
                est.i_rel = float(np.clip(float(ts.i_space), -3.5, 4.5))

            scalars = build_policy_scalars(
                dt_sec,
                dt_omi_sec=dt_omi,
                energy_norm=self.energy / max(1e-6, self.physics.energy_max),
                last_i_space=est.i_space,
                last_i_time=est.i_time,
                last_c_burn=float(ts.cost.c_scalar),
                last_sq=est.sq_survival,
                is_peer_msg=(not is_portal_omi),
                is_portal_omi=is_portal_omi,
            )

            # 2. Strictly causal credit to preceding action a_{k-1} + exact Semi-Markov Speech PG + KL-anchored Read update
            pg_update_cost = 0.0
            pg_res: dict[str, float] = {}
            dt_prev_sojourn = self._last_gen_dt + dt_since_beat
            self._last_gen_dt = 0.0
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel, dt_sec=dt_prev_sojourn)

            ps_info = self._pending_speech.pop(clean_sender, None)
            if ps_info is not None:
                dt_speech = max(0.05, now_t - float(ps_info.get("t_speak", prev_peer_t)))
                rho = max(0.0, float(self.rl_cfg.td_rho_per_sec))
                v_next = self.mind.value_estimate(ts.h_ctx, scalars)
                realized_j = est.i_rel - float(self.physics.metabolic_beta) * float(ps_info["cost"])
                adv_speech = (
                    realized_j
                    - float(self.mind.avg_j_rate) * dt_speech
                    + math.exp(-rho * dt_speech) * v_next
                    - float(ps_info["value"])
                )
                pg_res = sub_eval.learn_speak_pg_step(
                    ps_info["text"],
                    ps_info["context"],
                    adv_speech,
                    dt_peer_sec=float(ps_info.get("dt_peer", dt_sec)),
                    dt_omi_sec=float(ps_info["dt_omi"]),
                    node_id=self.node_id,
                )
                pg_update_cost = float(pg_res.get("update_cost", 0.0004 * (float(pg_res.get("mflops", 0.0)) / 1000.0)))

            read_learn = sub_eval.learn_read_step(
                clean_text,
                recent_ctx,
                dt_peer_sec=dt_sec,
                dt_omi_sec=dt_omi,
                node_id=self.node_id,
                steps=1,
                sender=clean_sender,
            )
            read_update_cost = float(read_learn.get("update_cost", 0.0004 * (float(read_learn.get("mflops", 0.0)) / 1000.0)))

            # Record lived turn into model-agnostic InformationBank D_i with realized I_rel
            self.memory.add(
                t_rel=now_t,
                peer_id=clean_sender,
                sender=clean_sender,
                text=clean_text,
                i_rel=float(est.i_rel),
                dt_peer=dt_sec,
                dt_omi=dt_omi,
                context_tail=recent_ctx[-8:],
                mark_unconsolidated=True,
            )

            st_steps = 5
            has_prior_ctx = float(np.linalg.norm(prev_h_ctx)) > 1e-6
            if is_first_live_turn:
                # First live arrival anchors t_1: no prior arrival t_0 exists to form an inter-arrival interval dt_1
                st_loss = 0.0
                st_batch = 0
            else:
                st_loss = self.spacetime.update_on_arrival(
                    prev_h_ctx,
                    prev_mode_oh,
                    dt_sec,
                    peer_id=clean_sender,
                    steps=st_steps,
                    update_residual=has_prior_ctx,
                )
                st_batch = max(1, len(self.spacetime._replay)) if has_prior_ctx else 0
            st_mflops = (6.0 * self._n_params_st * st_batch * st_steps) / 1e6
            lora_learn_cost = read_update_cost + pg_update_cost
            learn_cost_total = self.physics.learn_cost_per_mflop * st_mflops + lora_learn_cost

            self._world_entropies.append(float(ts.world_entropy_cap))
            if len(self._world_entropies) > 24:
                self._world_entropies = self._world_entropies[-24:]

            self.cached_h_ctx = ts.h_ctx.copy()

            # 3. Update policy on completed credited transitions BEFORE sampling a_k, then choose outward mode
            ppo_pre_cost = self._maybe_run_pre_act_ppo(
                est=est,
                now_t=now_t,
                is_incoming=True,
                next_h_ctx=self.cached_h_ctx,
                next_scalars=scalars,
                will_record_step=True,
            )
            base_rate = self.spacetime.peer_cadence_rate(clean_sender)
            action = self.mind.act(
                self.cached_h_ctx,
                scalars,
                is_silence_beat=False,
                dt_elapsed_sec=dt_since_beat,
                base_rate_hz=base_rate,
                force_mode=force_mode,
            )

            # 4. Execute chosen outward mode and meter real energy cost c(t)
            dt_step_eff = dt_since_beat
            c_idle = self.physics.basal_cost_per_sec * dt_since_beat
            c_compute = float(ts.cost.c_scalar) + (self.physics.net_cost_per_msg if is_portal_omi else 0.0)
            c_update = learn_cost_total + ppo_pre_cost
            reply_text: str | None = None
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")
            omi_meta: dict[str, Any] = {}
            reply_mems: list[str] = []

            if action.mode == MODE_EXPRESS:
                # Causal retrieval for generating Omi's reply AFTER a_k has arrived
                reply_mems = self._retrieve_memories(clean_text, recent_ctx)
                for m in score_mems:
                    if len(reply_mems) >= int(self.physics.memory_top_k):
                        break
                    if m not in reply_mems:
                        reply_mems.append(m)
                ctx_before_reply = list(self.context[-self.physics.max_context_turns :])
                omi_text, _h_reply, omi_meta, gen_cost = self._express_outward(
                    dt_peer_sec=dt_sec,
                    dt_omi_sec=dt_omi,
                    retrieved_memories=reply_mems,
                )
                c_speak = float(gen_cost.c_scalar)
                c_compute += c_speak
                omi_sub_name = gen_cost.substrate
                omi_cost_obj = gen_cost
                now_after = self.now()
                if dt_override is None:
                    dt_gen = max(0.0, now_after - now_t)
                    dt_step_eff += dt_gen
                    c_idle += self.physics.basal_cost_per_sec * dt_gen
                    self.last_beat_t = now_after
                    self._last_gen_dt = dt_gen
                if omi_text.strip():
                    reply_text = omi_text
                    if is_portal_omi:
                        c_compute += self.physics.net_cost_per_msg
                    if is_portal_omi:
                        self._append_unified_context("omi", omi_text, now_after)
                    else:
                        omi_msg = ChatMessage(
                            id=self._next_id,
                            kind="omi",
                            sender="omi",
                            text=omi_text,
                            t_rel=now_after,
                            dt_prev=max(0.05, now_after - self.last_event_t),
                            substrate=gen_cost.substrate,
                            meta=omi_meta,
                        )
                        self._next_id += 1
                        self._append_personal_message(omi_msg)
                    self.last_event_t = now_after
                    self.last_omi_speak_t = now_after
                    self._pending_speech[clean_sender] = {
                        "text": omi_text,
                        "context": ctx_before_reply,
                        "value": float(action.value),
                        "cost": float(c_idle + c_compute + c_update),
                        "t_speak": now_after,
                        "dt_peer": dt_sec,
                        "dt_omi": dt_omi,
                    }
            elif not is_portal_omi:
                self._add_notice("held_silence", "Omi held silence", t_rel=now_t)

            breakdown = {
                "idle": c_idle,
                "compute": c_compute,
                "update": c_update,
            }

            self.peer_last_h_ctx[clean_sender] = self.cached_h_ctx.copy()
            self.peer_last_mode_oh[clean_sender] = action.mode_onehot.detach().clone()
            self.spacetime.begin_interval(self.cached_h_ctx, action.mode_onehot, peer_id=clean_sender)
            owner_ps = self.spacetime._get_peer(self.owner_name)
            owner_h = self.peer_last_h_ctx.get(self.owner_name, self.cached_h_ctx)
            owner_m = self.peer_last_mode_oh.get(self.owner_name, action.mode_onehot)
            with torch.no_grad():
                pis_p, mus_p, sigs_p = self.spacetime.predict_mixture(
                    owner_h, owner_m, peer_id=self.owner_name
                )
                mu_post_f, sig_post_f = self.spacetime._summary_mu_sig(
                    tuple(pis_p.tolist()), tuple(mus_p.tolist()), tuple(sigs_p.tolist())
                )

            metrics = self._commit_step(
                est=est,
                action=action,
                breakdown=breakdown,
                now_t=self.now(),
                omi_sub_name=omi_sub_name,
                omi_cost_obj=omi_cost_obj,
                is_incoming=True,
                mu_display=mu_post_f,
                sig_display=sig_post_f,
                pub_mu_display=owner_ps.pub_mu_t,
                pub_sig_display=owner_ps.pub_sigma_t,
                last_scalars=scalars,
                retrieved_count=len(reply_mems) if action.mode == MODE_EXPRESS else len(score_mems),
                dt_step=dt_step_eff,
            )

            ad_now = sub_eval.adapter_stats(self.node_id)
            ppo_now = self.mind.last_ppo_stats
            self.logger.log(
                "turn",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "t_rel": round(now_t, 2),
                    "model_id": str(getattr(sub_eval, "model_id", sub_eval.name)),
                    "sender": clean_sender,
                    "is_portal_omi": is_portal_omi,
                    "first_arrival": bool(is_first_live_turn),
                    "dt_sec": 0.0 if is_first_live_turn else round(dt_sec, 3),
                    "omi_mode": metrics["mode"],
                    "text": clean_text,
                    "reply": reply_text or "",
                    "retrieved_memories": list(reply_mems if action.mode == MODE_EXPRESS else score_mems),
                    "tokens_in": int(omi_cost_obj.tokens_in),
                    "tokens_out": int(omi_cost_obj.tokens_out),
                    "latency_ms": round(float(omi_cost_obj.latency_ms), 1),
                    "prompt_truncated": bool(omi_meta.get("prompt_truncated", False)),
                    "hit_token_cap": bool(omi_meta.get("hit_token_cap", False)),
                    "world_nll": round(max(0.0, -float(ts.world_log_prob)), 5),
                    "omi_nll": round(max(0.0, -float(ts.omi_log_prob)), 5),
                    "delta_norm": round(float(ad_now.get("delta_norm", 0.0)), 5),
                    "eff_lr": round(float(ad_now.get("eff_lr", 0.0)), 6),
                    "read_loss": round(float(read_learn.get("loss", 0.0)), 5),
                    "read_kl": round(float(read_learn.get("kl", ad_now.get("kl_last", 0.0))), 5),
                    "kl_gamma": round(float(ad_now.get("kl_gamma", 0.0)), 4),
                    "pg_loss": round(float(pg_res.get("loss", 0.0)), 5),
                    "pg_kl": round(float(pg_res.get("kl", 0.0)), 5),
                    "st_loss": round(float(st_loss), 5),
                    "policy_loss": round(float(ppo_now.get("policy_loss", 0.0)), 5),
                    "value_loss": round(float(ppo_now.get("value_loss", 0.0)), 5),
                    "ppo_updates": int(self.mind.update_count),
                    "ppo_buffer_len": int(len(self.mind.buffer)),
                    "avg_j_rate": round(float(self.mind.avg_j_rate), 6),
                    "cost_breakdown_cum": {k: round(float(v), 5) for k, v in self.cost_breakdown_cum.items()},
                    "metrics": metrics,
                },
            )
            return reply_text

    def send_message(
        self,
        sender: str,
        text: str,
        *,
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> dict[str, Any]:
        _, snap = self._process_incoming(
            sender, text, is_portal_omi=False, dt_override=dt_override, force_mode=force_mode
        )
        return snap

    def receive_portal_message(
        self,
        from_omi_id: str,
        text: str,
        *,
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        return self._process_incoming(
            from_omi_id, text, is_portal_omi=True, dt_override=dt_override, force_mode=force_mode
        )

    def tick_continuous(
        self,
        *,
        dt_beat_override: float | None = None,
        force_mode: int | None = None,
        allow_spontaneous_express: bool = True,
        allow_idle_consolidate: bool = True,
        record_rl: bool | None = None,
    ) -> dict[str, Any]:
        """Autonomous continuous-time heartbeat using cached h_ctx (<0.5ms on passive rest; 0 W on standby)."""
        with self._lock:
            if not self.is_active:
                if dt_beat_override is not None and dt_beat_override > 0:
                    self.time_offset_sec += float(dt_beat_override)
                now_t = self.now()
                dt_off = float(dt_beat_override) if dt_beat_override is not None else max(0.0, now_t - self.last_beat_t)
                self.last_beat_t = now_t
                self._regen_while_standby(dt_off, now_t)
                return self.snapshot()

            if dt_beat_override is not None and dt_beat_override > 0:
                self.time_offset_sec += float(dt_beat_override)
            now_t = self.now()
            dt_beat = float(dt_beat_override) if dt_beat_override is not None else max(0.5, now_t - self.last_beat_t)
            self.last_beat_t = now_t

            owner = self.owner_name
            elapsed_owner = max(0.5, now_t - self.peer_last_t.get(owner, 0.0))
            dt_omi = max(0.5, now_t - self.last_omi_speak_t)

            # Symmetric silence survival across connected edges j in N(i) with an open inter-arrival interval (count > 0)
            active_peers = [p for p in self.peer_last_t if p != owner and self.peer_msg_count.get(p, 0) > 0]
            if self.peer_msg_count.get(owner, 0) > 0:
                active_peers.append(owner)
            total_sil_i_time = 0.0
            sil_mflops = 0.0
            owner_ps = self.spacetime._get_peer(owner)
            est = SpaceTimeEstimate(
                mu_tau=owner_ps.pub_mu_t,
                sigma_tau=owner_ps.pub_sigma_t,
                pub_mu_tau=owner_ps.pub_mu_t,
                pub_sigma_tau=owner_ps.pub_sigma_t,
                expected_wait_sec=math.exp(owner_ps.pub_mu_t),
            )
            for pid in active_peers:
                elapsed_p = max(0.5, now_t - self.peer_last_t.get(pid, 0.0))
                h_p = self.peer_last_h_ctx.get(pid, self.cached_h_ctx)
                m_p = self.peer_last_mode_oh.get(pid, self.mind.last_mode_onehot)
                est_p = self.spacetime.evaluate_silence(
                    h_p, m_p, elapsed_p, peer_id=pid, use_interval=True
                )
                sil_loss_p = self.spacetime.update_on_silence(h_p, m_p, elapsed_p, peer_id=pid)
                total_sil_i_time += float(est_p.i_time)
                sil_mflops += (
                    (6.0 * self._n_params_st) / 1e6 if sil_loss_p >= 0.05 else (2.0 * self._n_params_st) / 1e6
                )
                if pid == owner:
                    est = est_p
            if len(active_peers) > 1 or (active_peers and active_peers[-1] != owner):
                est.i_time = float(np.clip(total_sil_i_time, -2.5, 2.5))
                est.i_rel = est.i_time

            net_basal = max(0.0, float(self.physics.basal_cost_per_sec) - max(0.0, float(self.physics.energy_regen_per_sec)))
            est_speak_cost = float(self.router.ema_cost.get(self.router.active_name, self.router.get().nominal_cost))
            can_afford_spontaneous = (force_mode is not None) or (self.energy >= est_speak_cost)
            effective_allow_spont = bool(allow_spontaneous_express and can_afford_spontaneous)

            record_step = (
                bool(record_rl)
                if record_rl is not None
                else (force_mode is None and effective_allow_spont)
            )
            if self.mind.buffer:
                if record_step:
                    dt_prev_sojourn = self._last_gen_dt + dt_beat
                    self._last_gen_dt = 0.0
                    self.mind.credit_last_step(est.i_rel, dt_sec=dt_prev_sojourn)
                else:
                    self.mind.credit_last_step(est.i_rel)

            c_basal = self.physics.basal_cost_per_sec * dt_beat
            base_rate = self.spacetime.peer_cadence_rate(owner)
            scalars = build_policy_scalars(
                elapsed_owner,
                dt_omi_sec=dt_omi,
                energy_norm=self.energy / max(1e-6, self.physics.energy_max),
                last_i_space=0.0,
                last_i_time=est.i_time,
                last_c_burn=c_basal,
                last_sq=est.sq_survival,
                is_peer_msg=False,
                is_portal_omi=False,
            )
            ppo_pre_cost = self._maybe_run_pre_act_ppo(
                est=est,
                now_t=now_t,
                is_incoming=False,
                next_h_ctx=self.cached_h_ctx,
                next_scalars=scalars,
                will_record_step=record_step,
            )
            effective_force_mode = force_mode
            if (not effective_allow_spont) and effective_force_mode is None:
                effective_force_mode = MODE_SILENCE

            act = self.mind.act(
                self.cached_h_ctx,
                scalars,
                is_silence_beat=True,
                dt_beat=dt_beat,
                dt_elapsed_sec=dt_beat,
                base_rate_hz=base_rate,
                force_mode=effective_force_mode,
                record_step=record_step,
            )

            dt_step_eff = dt_beat
            c_compute = 0.0
            c_update = self.physics.learn_cost_per_mflop * sil_mflops + ppo_pre_cost
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")
            omi_meta: dict[str, Any] = {}
            ret_mems: list[str] = []
            spont_text = ""

            if act.mode == MODE_EXPRESS and effective_allow_spont:
                ctx_before_reply = list(self.context[-self.physics.max_context_turns :])
                last_q = str(ctx_before_reply[-1].get("text", "")) if ctx_before_reply else ""
                ret_mems = self._retrieve_memories(last_q, ctx_before_reply)
                omi_text, _h_reply, omi_meta, gen_cost = self._express_outward(
                    dt_peer_sec=elapsed_owner,
                    dt_omi_sec=dt_omi,
                    retrieved_memories=ret_mems,
                )
                c_speak = float(gen_cost.c_scalar)
                c_compute += c_speak
                omi_sub_name = gen_cost.substrate
                omi_cost_obj = gen_cost
                now_after = self.now()
                if dt_beat_override is None:
                    dt_gen = max(0.0, now_after - now_t)
                    dt_step_eff += dt_gen
                    c_basal += self.physics.basal_cost_per_sec * dt_gen
                    self.last_beat_t = now_after
                    self._last_gen_dt = dt_gen
                if omi_text.strip():
                    spont_text = omi_text
                    omi_msg = ChatMessage(
                        id=self._next_id,
                        kind="omi",
                        sender="omi",
                        text=omi_text,
                        t_rel=now_after,
                        dt_prev=max(0.05, now_after - self.last_event_t),
                        substrate=gen_cost.substrate,
                        meta={**omi_meta, "spontaneous": True},
                    )
                    self._next_id += 1
                    self._append_personal_message(omi_msg)
                    self.last_event_t = now_after
                    self.last_omi_speak_t = now_after
                    self._pending_speech[owner] = {
                        "text": omi_text,
                        "context": ctx_before_reply,
                        "value": float(act.value),
                        "cost": float(c_speak + c_basal),
                        "t_speak": now_after,
                        "dt_peer": elapsed_owner,
                        "dt_omi": dt_omi,
                    }
            elif (
                allow_idle_consolidate
                and self.memory.unconsolidated_count > 0
                and self.energy > (net_basal * min(86400.0, float(est.expected_wait_sec)) + float(self.physics.consolidate_cost))
                and (now_t - self._last_consolidate_t) >= float(self.physics.idle_consolidate_interval_sec)
            ):
                # Quiet internal consolidation inside hold_silence when spare energy exceeds net-drain wait reserve
                c_update += self._run_consolidate(now_t)
                omi_sub_name = "consolidate"

            breakdown = {
                "idle": c_basal,
                "compute": c_compute,
                "update": c_update,
            }
            metrics = self._commit_step(
                est=est,
                action=act,
                breakdown=breakdown,
                now_t=self.now() if dt_beat_override is None else now_t,
                omi_sub_name=omi_sub_name,
                omi_cost_obj=omi_cost_obj,
                is_incoming=False,
                mu_display=est.mu_tau,
                sig_display=est.sigma_tau,
                pub_mu_display=est.pub_mu_tau,
                pub_sig_display=est.pub_sigma_tau,
                last_scalars=scalars,
                retrieved_count=len(ret_mems),
                recorded_step=record_step,
                dt_step=dt_step_eff,
            )
            if spont_text or omi_sub_name == "consolidate":
                sub_now = self.router.get()
                ad_now = sub_now.adapter_stats(self.node_id)
                if omi_sub_name == "consolidate":
                    self._add_notice("consolidate", "consolidated quietly", t_rel=now_t)
                ppo_now = self.mind.last_ppo_stats
                evt_name = "spontaneous" if spont_text else "consolidate"
                self.logger.log(
                    evt_name,
                    {
                        "node_id": self.node_id,
                        "step": self.step_count,
                        "t_rel": round(now_t, 2),
                        "dt_beat": round(dt_step_eff, 3),
                        "model_id": str(getattr(sub_now, "model_id", sub_now.name)),
                        "reply": spont_text,
                        "retrieved_memories": list(ret_mems),
                        "tokens_in": int(omi_cost_obj.tokens_in),
                        "tokens_out": int(omi_cost_obj.tokens_out),
                        "latency_ms": round(float(omi_cost_obj.latency_ms), 1),
                        "prompt_truncated": bool(omi_meta.get("prompt_truncated", False)),
                        "hit_token_cap": bool(omi_meta.get("hit_token_cap", False)),
                        "delta_norm": round(float(ad_now.get("delta_norm", 0.0)), 5),
                        "eff_lr": round(float(ad_now.get("eff_lr", 0.0)), 6),
                        "read_kl": round(float(ad_now.get("kl_last", 0.0)), 5),
                        "kl_gamma": round(float(ad_now.get("kl_gamma", 0.0)), 4),
                        "policy_loss": round(float(ppo_now.get("policy_loss", 0.0)), 5),
                        "value_loss": round(float(ppo_now.get("value_loss", 0.0)), 5),
                        "ppo_updates": int(self.mind.update_count),
                        "ppo_buffer_len": int(len(self.mind.buffer)),
                        "avg_j_rate": round(float(self.mind.avg_j_rate), 6),
                        "cost_breakdown_cum": {k: round(float(v), 5) for k, v in self.cost_breakdown_cum.items()},
                        "metrics": metrics,
                    },
                )
            return self.snapshot()

    def _current_silence_hazard(self) -> float:
        """Query exact peer-adaptive continuous-time Poisson express hazard lambda_exp in Hz."""
        now_t = self.now()
        owner = self.owner_name
        elapsed_owner = max(0.5, now_t - self.peer_last_t.get(owner, 0.0))
        scalars = build_policy_scalars(
            elapsed_owner,
            dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
            energy_norm=self.energy / max(1e-6, self.physics.energy_max),
            last_i_space=0.0,
            last_i_time=float(self.last_metrics.get("i_time", 0.0)),
            last_c_burn=float(self.last_metrics.get("c_burn", 0.0)),
            last_sq=float(self.last_sq),
            is_peer_msg=False,
            is_portal_omi=False,
        )
        return self.mind.silence_hazard_rate(
            self.cached_h_ctx, scalars, base_rate_hz=self.spacetime.peer_cadence_rate(owner)
        )

    def _advance_standby_until_wake(self, remaining: float) -> float:
        """Advance clock through 0 W inactive standby until r_base wakes the node or `remaining` ends."""
        dt_wake = self.reservoir.standby_wake_delay()
        if dt_wake is None:
            self.time_offset_sec += remaining
            self.last_beat_t = self.now()
            return 0.0
        if remaining < dt_wake - 1e-6:
            self.time_offset_sec += remaining
            now_t = self.now()
            self.last_beat_t = now_t
            self._regen_while_standby(remaining, now_t)
            return 0.0
        step_wake = dt_wake if dt_wake > 0.0 else 1e-6
        self.time_offset_sec += step_wake
        now_t = self.now()
        self.last_beat_t = now_t
        self._regen_while_standby(step_wake, now_t)
        return max(0.0, remaining - dt_wake)

    def _log_advance_clock(self, seconds: float, *, simulate: bool, n_exp: int = 0) -> None:
        self.logger.log(
            "advance_clock",
            {
                "node_id": self.node_id,
                "step": self.step_count,
                "t_rel": round(self.now(), 2),
                "seconds": round(float(seconds), 3),
                "simulate": bool(simulate),
                "spontaneous_count": int(n_exp),
                "status": self.reservoir.status,
                "energy": round(self.energy, 4),
            },
        )

    def advance_clock(
        self,
        seconds: float,
        *,
        simulate: bool = True,
        max_express: int | None = None,
    ) -> dict[str, Any]:
        """Exact inhomogeneous Gillespie + log-checkpoint continuous-time fast-forward (+1m..+3d)."""
        total_sec = max(1.0, float(seconds))
        with self._lock:
            if self.manual_paused:
                self.time_offset_sec += total_sec
                now_t = self.now()
                self.last_beat_t = now_t
                self._regen_while_standby(total_sec, now_t)
                self._log_advance_clock(total_sec, simulate=simulate, n_exp=0)
                return self.snapshot()

            remaining = total_sec
            r_base = max(0.0, float(self.physics.energy_regen_per_sec))
            if self.inactive:
                remaining = self._advance_standby_until_wake(remaining)
                if remaining <= 1e-3 or not self.is_active:
                    self._log_advance_clock(total_sec, simulate=simulate, n_exp=0)
                    return self.snapshot()

            if not simulate:
                snap = self.tick_continuous(
                    dt_beat_override=remaining,
                    force_mode=MODE_SILENCE,
                    allow_spontaneous_express=False,
                    allow_idle_consolidate=False,
                    record_rl=False,
                )
                self._log_advance_clock(total_sec, simulate=False, n_exp=0)
                return snap

            sub_tier = self.router.get().tier
            is_fast = (sub_tier == "micro")
            express_cap = int(max_express) if max_express is not None else (6 if is_fast else 2)

            checkpoints = (15.0, 60.0, 300.0, 900.0, 3600.0, 21600.0, 86400.0, 259200.0)
            n_exp = 0
            max_iters = 48
            net_drain = float(self.physics.basal_cost_per_sec) - r_base

            for _ in range(max_iters):
                if remaining <= 1e-3 or self.manual_paused:
                    break
                if self.inactive:
                    remaining = self._advance_standby_until_wake(remaining)
                    if remaining <= 1e-3 or not self.is_active:
                        break
                    continue

                elapsed_owner = max(0.0, self.now() - self.peer_last_t.get(self.owner_name, 0.0))
                est_speak_cost = float(self.router.ema_cost.get(self.router.active_name, self.router.get().nominal_cost))
                lam_exp = self._current_silence_hazard()
                on_policy = (n_exp < express_cap)
                can_afford = (self.energy >= est_speak_cost)
                le = lam_exp if (on_policy and can_afford) else 0.0

                if le > 1e-9:
                    u = max(1e-12, float(self._sim_rng.random()))
                    tau_event = -math.log(u) / le
                else:
                    tau_event = float("inf")

                dt_cp = float("inf")
                for cp in checkpoints:
                    if cp > elapsed_owner + 0.5:
                        dt_cp = cp - elapsed_owner
                        break

                if self.physics.allow_auto_pause and net_drain > 1e-12:
                    dt_empty = (self.energy / net_drain) + 0.05
                else:
                    dt_empty = float("inf")

                if (not can_afford) and on_policy and net_drain < -1e-12:
                    n_act = max(1, sum(1 for c in self.peer_msg_count.values() if c > 0))
                    c_sil_step = self.physics.learn_cost_per_mflop * (6.0 * self._n_params_st * n_act / 1e6)
                    dt_afford = ((est_speak_cost + c_sil_step - self.energy) / (-net_drain)) + 0.5
                else:
                    dt_afford = float("inf")

                dt_step = min(remaining, tau_event, dt_cp, dt_empty, dt_afford)
                if dt_step <= 1e-3:
                    dt_step = min(remaining, 0.25)

                if tau_event <= min(remaining, dt_cp, dt_empty, dt_afford) and le > 1e-9:
                    n_exp += 1
                    self.tick_continuous(
                        dt_beat_override=dt_step,
                        force_mode=MODE_EXPRESS,
                        allow_spontaneous_express=True,
                        allow_idle_consolidate=False,
                        record_rl=True,
                    )
                else:
                    self.tick_continuous(
                        dt_beat_override=dt_step,
                        force_mode=MODE_SILENCE,
                        allow_spontaneous_express=False,
                        allow_idle_consolidate=True,
                        record_rl=(on_policy and can_afford),
                    )
                remaining -= dt_step

            if remaining > 1e-3:
                if self.inactive:
                    remaining = self._advance_standby_until_wake(remaining)
                if remaining > 1e-3 and self.is_active:
                    self.tick_continuous(
                        dt_beat_override=remaining,
                        force_mode=MODE_SILENCE,
                        allow_spontaneous_express=False,
                        allow_idle_consolidate=False,
                        record_rl=False,
                    )
            self._log_advance_clock(total_sec, simulate=True, n_exp=n_exp)
            return self.snapshot()

    def _stash_active_adapter(self) -> None:
        """Persist current world model's adapter under _adapters_by_model[model_id] before switching."""
        sub = self.router.get()
        mid = str(getattr(sub, "model_id", sub.name) or sub.name)
        exported = sub.export_adapter(self.node_id)
        if exported:
            self._adapters_by_model[mid] = exported

    def readapt_to_substrate(self, *, steps: int = 4) -> dict[str, Any]:
        """Energy-metered warm re-adaptation of active world model's Delta_psi from persistent InformationBank D_i."""
        with self._lock:
            if not self.is_active:
                return self.snapshot()
            sub = self.router.get()
            target_mid = str(getattr(sub, "model_id", sub.name) or sub.name)
            if bool(getattr(sub, "_loaded", True)) or target_mid != self._ctx_model_id:
                self._sync_ctx_dim(sub.hidden_size, model_id=target_mid)
            n_run = min(max(0, int(steps)), len(self.memory))
            now_t = self.now()
            owner = self.owner_name
            total_upd = 0.0
            prev_act = self._live_activity
            self._live_activity = "consolidating"
            try:
                for _ in range(n_run):
                    if not self.is_active:
                        break
                    c_u = self._run_consolidate(now_t, ema_dt_override=float(self.substrate_cfg.ema_tau_sec))
                    if c_u > 0.0:
                        burned, _ = self._burn_fuel({"update": c_u}, now_t, merge_last=(total_upd > 0.0))
                        total_upd += burned
                        self.cum_cost += burned
                        self.cum_j -= float(self.physics.metabolic_beta) * burned
            finally:
                self._live_activity = prev_act
            if n_run > 0:
                self.peer_last_h_ctx[owner] = self.cached_h_ctx.copy()
            elif self.context:
                h_enc = sub.encode_context(
                    self.context[-self.physics.max_context_turns :],
                    dt_peer_sec=max(0.5, now_t - self.peer_last_t.get(owner, 0.0)),
                    dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                    node_id=self.node_id,
                )
                self._sync_ctx_dim(sub.hidden_size, model_id=target_mid)
                self.cached_h_ctx = h_enc
                self.peer_last_h_ctx[owner] = h_enc.copy()
            self._stash_active_adapter()
            self._sync_energy_metrics()
            ad_now = sub.adapter_stats(self.node_id)
            self.logger.log(
                "readapt",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "t_rel": round(self.now(), 2),
                    "model_id": target_mid,
                    "steps": n_run,
                    "update_cost": round(total_upd, 5),
                    "delta_norm": round(float(ad_now.get("delta_norm", 0.0)), 5),
                    "read_kl": round(float(ad_now.get("kl_last", 0.0)), 5),
                    "energy": round(self.energy, 4),
                },
            )
            return self.snapshot()

    def set_substrate(self, name: str, *, readapt_steps: int = 0) -> dict[str, Any]:
        """Hotswap world model cleanly: stash outgoing adapter, restore target adapter if stored, and optionally re-adapt."""
        with self._lock:
            switched = self.router.active_name != name
            if switched:
                self._stash_active_adapter()
                self.router.set_active(name)
            sub = self.router.get()
            target_mid = str(getattr(sub, "model_id", sub.name) or sub.name)
            model_switched = switched or (target_mid != self._ctx_model_id) or (sub.name != self._ctx_substrate_name)
            self._ctx_substrate_name = str(sub.name)
            if model_switched or bool(getattr(sub, "_loaded", True)):
                self._sync_ctx_dim(sub.hidden_size, model_id=target_mid)

            if model_switched:
                saved = self._adapters_by_model.get(target_mid)
                if saved:
                    sub.load_adapter(self.node_id, saved)
                else:
                    sub.reset_adapter(self.node_id)
            if self.context and self.is_active:
                now_t = self.now()
                owner = self.owner_name
                h_enc = sub.encode_context(
                    self.context[-self.physics.max_context_turns :],
                    dt_peer_sec=max(0.5, now_t - self.peer_last_t.get(owner, 0.0)),
                    dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                    node_id=self.node_id,
                )
                self._sync_ctx_dim(sub.hidden_size, model_id=target_mid)
                self.cached_h_ctx = h_enc
                self.peer_last_h_ctx[owner] = h_enc.copy()
            if readapt_steps > 0 and len(self.memory) > 0:
                self.readapt_to_substrate(steps=readapt_steps)
            ad_now = sub.adapter_stats(self.node_id)
            self.logger.log(
                "substrate_switch",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "t_rel": round(self.now(), 2),
                    "active": self.router.active_name,
                    "model_id": target_mid,
                    "delta_norm": round(float(ad_now.get("delta_norm", 0.0)), 5),
                    "energy": round(self.energy, 4),
                },
            )
            return self.snapshot()

    def update_physics(
        self,
        *,
        metabolic_beta: float | None = None,
        world_cadence_rate: float | None = None,
        energy_regen_per_sec: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if metabolic_beta is not None:
                self.physics.metabolic_beta = float(
                    np.clip(metabolic_beta, self.physics.beta_min, self.physics.beta_max)
                )
            if world_cadence_rate is not None:
                rate = float(np.clip(world_cadence_rate, 1e-4, 1.0))
                self.physics.world_cadence_rate = rate
                self.spacetime.reset_world_cadence(rate)
            if energy_regen_per_sec is not None:
                self.physics.energy_regen_per_sec = float(max(0.0, min(1.0, energy_regen_per_sec)))
            self.last_metrics["beta"] = round(float(self.physics.metabolic_beta), 4)
            self.last_metrics["energy_regen_per_sec"] = round(float(self.physics.energy_regen_per_sec), 6)
            self.logger.log(
                "set_physics",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "t_rel": round(self.now(), 2),
                    "beta": round(float(self.physics.metabolic_beta), 4),
                    "world_cadence_rate": round(float(self.physics.world_cadence_rate), 6),
                    "energy_regen_per_sec": round(float(self.physics.energy_regen_per_sec), 6),
                    "energy": round(self.energy, 4),
                },
            )
            return self.snapshot()

    def export_state(self) -> dict[str, Any]:
        """Serialize model-agnostic Layer 1 (InformationBank, timing, energy, settings) + model-keyed Layer 2."""
        with self._lock:
            self._stash_active_adapter()
            sub = self.router.get()
            active_mid = str(getattr(sub, "model_id", sub.name) or sub.name)
            return {
                "node_id": self.node_id,
                "owner_name": self.owner_name,
                "substrate_active": self.router.active_name,
                "active_model_id": active_mid,
                "physics_cfg": self.physics.to_dict(),
                "substrate_cfg": self.substrate_cfg.to_dict(),
                "rl_cfg": self.rl_cfg.to_dict(),
                "adapters_by_model": dict(self._adapters_by_model),
                "memory_bank": self.memory.export_state(),
                "mind_state": self.mind.export_state(),
                "spacetime_state": self.spacetime.export_state(),
                "cached_h_ctx": self.cached_h_ctx.copy(),
                "t_rel_saved": self.now(),
                "last_event_t": self.last_event_t,
                "last_omi_speak_t": self.last_omi_speak_t,
                "last_beat_t": self.last_beat_t,
                "last_consolidate_t": self._last_consolidate_t,
                "peer_last_t": dict(self.peer_last_t),
                "peer_msg_count": dict(self.peer_msg_count),
                **self.reservoir.export_state(),
                "metabolic_beta": self.physics.metabolic_beta,
                "consolidate_steps": self.consolidate_steps,
                "portal_turns": self.portal_turns,
                "last_mode": self.last_mode,
                "last_sq": self.last_sq,
                "next_id": self._next_id,
                "next_notice_id": self._next_notice_id,
                "messages": [m.to_dict() for m in self.messages],
                "notices": list(self.notices),
                "context": list(self.context),
                "telemetry": list(self.telemetry),
                "step_count": self.step_count,
                "cum_i_rel": self.cum_i_rel,
                "cum_cost": self.cum_cost,
                "cum_j": self.cum_j,
                "world_entropies": list(self._world_entropies),
                "last_turn_metrics": dict(self.last_turn_metrics),
                "last_metrics": dict(self.last_metrics),
            }

    def load_state(self, st: dict[str, Any]) -> None:
        """Restore a v3 agent checkpoint safely across same or upgraded world models."""
        if not st:
            return
        with self._lock:
            sub = self.router.get()
            active_mid = str(getattr(sub, "model_id", sub.name) or sub.name)

            # 0. Restore saved physics & RL settings (dataclass-driven; skip runtime paths and fixed layer widths)
            saved_phy = st.get("physics_cfg")
            if isinstance(saved_phy, dict):
                skip_phy = {"log_dir", "state_path", "temporal_hidden_dim", "time_mixture_components"}
                for f in fields(self.physics):
                    if f.name not in skip_phy and f.name in saved_phy:
                        setattr(self.physics, f.name, saved_phy[f.name])
            saved_rl = st.get("rl_cfg")
            if isinstance(saved_rl, dict):
                for f in fields(self.rl_cfg):
                    if f.name != "seed" and f.name in saved_rl:
                        setattr(self.rl_cfg, f.name, saved_rl[f.name])

            # 1. Restore model-keyed adapter table and load matching adapter for current active substrate
            self._adapters_by_model = {}
            for mid, ad_st in (st.get("adapters_by_model") or {}).items():
                if isinstance(ad_st, dict) and ad_st:
                    self._adapters_by_model[str(mid)] = ad_st

            candidate_ad = self._adapters_by_model.get(active_mid)
            if candidate_ad:
                loaded_ok = sub.load_adapter(self.node_id, candidate_ad)
                if not loaded_ok:
                    sub.reset_adapter(self.node_id)
            else:
                sub.reset_adapter(self.node_id)
            self._ctx_substrate_name = str(sub.name)

            # 2. Restore policy & timing heads safely, keyed by model_id (preserving lazy unloaded checkpoints)
            if st.get("mind_state"):
                self.mind.load_state(st["mind_state"])
            if st.get("spacetime_state"):
                self.spacetime.load_state(st["spacetime_state"])
            saved_mid = str(st.get("active_model_id") or "")
            sub_loaded = bool(getattr(sub, "_loaded", True))
            same_model = (not saved_mid) or (saved_mid == active_mid)
            if same_model and st.get("cached_h_ctx") is not None:
                arr = np.asarray(st["cached_h_ctx"], dtype=np.float32)
                if (not sub_loaded) or (arr.shape[0] == sub.hidden_size):
                    self._ctx_model_id = active_mid
                    self._sync_ctx_dim(arr.shape[0], model_id=active_mid)
                    self.cached_h_ctx = arr.copy()
                else:
                    self._sync_ctx_dim(sub.hidden_size, model_id=active_mid, force=True)
            elif same_model:
                target_dim = self.mind.ctx_dim if not sub_loaded else sub.hidden_size
                self._ctx_model_id = active_mid
                self._sync_ctx_dim(target_dim, model_id=active_mid)
            else:
                self._sync_ctx_dim(sub.hidden_size, model_id=active_mid, force=True)

            # 3. Restore model-agnostic Layer 1: clocks, energy, messages, context, and InformationBank
            self._start_mono = time.monotonic()
            self.time_offset_sec = float(st.get("t_rel_saved", 0.0))
            self.last_event_t = float(st.get("last_event_t", 0.0))
            self.last_omi_speak_t = float(st.get("last_omi_speak_t", -60.0))
            self.last_beat_t = float(st.get("last_beat_t", 0.0))
            self._last_gen_dt = 0.0
            self._last_consolidate_t = float(st.get("last_consolidate_t", -60.0))
            self.peer_last_t = {str(k): float(v) for k, v in (st.get("peer_last_t") or {self.owner_name: 0.0}).items()}
            self.peer_msg_count = {str(k): int(v) for k, v in (st.get("peer_msg_count") or {self.owner_name: 0.0}).items()}
            self.peer_last_h_ctx = {pid: self.cached_h_ctx.copy() for pid in self.peer_last_t}
            self.peer_last_mode_oh = {pid: self.mind.last_mode_onehot.clone() for pid in self.peer_last_t}
            self._pending_speech = {}

            self.reservoir.load_state(st)
            self.physics.metabolic_beta = float(st.get("metabolic_beta", self.physics.metabolic_beta))
            self.consolidate_steps = int(st.get("consolidate_steps", 0))
            self.portal_turns = int(st.get("portal_turns", 0))
            self.last_mode = str(st.get("last_mode", "hold_silence"))
            self.last_sq = float(st.get("last_sq", 1.0))
            self._next_id = int(st.get("next_id", 1))
            self._next_notice_id = int(st.get("next_notice_id", 1))
            self.messages = [ChatMessage.from_dict(m) for m in (st.get("messages") or [])]
            self.notices = [dict(n) for n in (st.get("notices") or []) if isinstance(n, dict)][-80:]
            self.context = list(st.get("context") or [])
            if st.get("memory_bank"):
                self.memory.load_state(st["memory_bank"])
            else:
                self.memory.reset()

            self.telemetry = list(st.get("telemetry") or [])
            self.step_count = int(st.get("step_count", 0))
            self.cum_i_rel = float(st.get("cum_i_rel", 0.0))
            self.cum_cost = float(st.get("cum_cost", 0.0))
            self.cum_j = float(st.get("cum_j", 0.0))
            self._world_entropies = [float(x) for x in (st.get("world_entropies") or [])]
            if st.get("last_turn_metrics"):
                self.last_turn_metrics = dict(st["last_turn_metrics"])
            if st.get("last_metrics"):
                self.last_metrics.update(dict(st["last_metrics"]))
                self.last_metrics["incoming_speak_prob"] = round(float(self.mind.last_incoming_speak_prob), 4)
            self._sync_energy_metrics()

    def node_summary(self) -> dict[str, Any]:
        with self._lock:
            sub = self.router.get()
            return {
                "node_id": self.node_id,
                "owner": self.owner_name,
                "model_id": str(getattr(sub, "model_id", sub.name)),
                "device": str(getattr(sub, "device", "cpu")),
                "active": bool(self.is_active),
                "manual_paused": bool(self.manual_paused),
                "inactive": bool(self.inactive),
                "energy": round(float(self.energy), 4),
                "energy_max": round(float(self.physics.energy_max), 4),
                "energy_pct": round(100.0 * self.energy / max(1e-6, float(self.physics.energy_max)), 1),
                "beta": round(float(self.physics.metabolic_beta), 4),
                "step": int(self.step_count),
                "portal_turns": int(self.portal_turns),
                "memory_count": len(self.memory),
                "last_mode": self.last_mode,
                "last_sq": round(float(self.last_sq), 4),
                "status": self.status,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            owner = self.owner_name
            elapsed_owner = self.peer_silence_elapsed(owner)
            owner_ps = self.spacetime._get_peer(owner)
            owner_h = self.peer_last_h_ctx.get(owner, self.cached_h_ctx)
            owner_m = self.peer_last_mode_oh.get(owner, self.mind.last_mode_onehot)
            curve = self.spacetime.survival_curve(owner_h, owner_m, peer_id=owner)
            if owner_ps.interval_forecast is not None:
                pis_q, mus_q, sigs_q, mu_p, sig_p = owner_ps.interval_forecast
            else:
                with torch.no_grad():
                    pis_t, mus_t, sigs_t = self.spacetime.predict_mixture(
                        owner_h, owner_m, peer_id=owner
                    )
                    pis_q = tuple(float(x) for x in pis_t.tolist())
                    mus_q = tuple(float(x) for x in mus_t.tolist())
                    sigs_q = tuple(float(x) for x in sigs_t.tolist())
                mu_p = float(owner_ps.pub_mu_t)
                sig_p = float(owner_ps.pub_sigma_t)

            t_q = max(1.0, elapsed_owner)
            live_sq_val = mixture_survival_scalar(t_q, pis_q, mus_q, sigs_q)
            live_sp_val = lognormal_survival_scalar(t_q, mu_p, sig_p)
            mean_h_world = float(np.mean(self._world_entropies)) if self._world_entropies else 0.0
            sub = self.router.get()
            ad_stats = sub.adapter_stats(self.node_id)
            model_info = {
                "substrate": sub.name,
                "model_id": str(getattr(sub, "model_id", sub.name)),
                "device": str(getattr(sub, "device", "cpu")),
                "tier": sub.tier,
                "loaded": bool(getattr(sub, "_loaded", True)),
                "n_params": int(getattr(sub, "n_params", 0)),
            }

            return {
                "app": "Omi Chat",
                "node_id": self.node_id,
                "owner": self.owner_name,
                "step": self.step_count,
                "t_rel": round(self.now(), 2),
                "active": bool(self.is_active),
                "manual_paused": bool(self.manual_paused),
                "inactive": bool(self.inactive),
                "status": self.status,
                "live_activity": self.live_activity,
                "energy": round(self.energy, 4),
                "energy_debt": round(self.energy_debt, 4),
                "energy_max": round(float(self.physics.energy_max), 4),
                "energy_pct": round(100.0 * self.energy / max(1e-6, float(self.physics.energy_max)), 1),
                "energy_regen_per_sec": round(float(self.physics.energy_regen_per_sec), 6),
                "total_energy_granted": round(self.total_energy_granted, 4),
                "total_energy_regen": round(self.total_energy_regen, 4),
                "total_energy_user_granted": round(self.total_energy_user_granted, 4),
                "silence_elapsed_sec": round(elapsed_owner, 2),
                "silence_elapsed_label": format_duration(elapsed_owner),
                "live_sq": round(live_sq_val, 4),
                "live_sp": round(live_sp_val, 4),
                "heartbeat_active": bool(self._hb_thread is not None and self._hb_thread.is_alive()),
                "model": model_info,
                "metrics": dict(self.last_metrics),
                "last_turn_metrics": dict(self.last_turn_metrics),
                "adapter": {
                    **ad_stats,
                    "consolidate_steps": int(self.consolidate_steps),
                    "memory_count": len(self.memory),
                    "unconsolidated_count": self.memory.unconsolidated_count,
                    "stored_models": sorted(self._adapters_by_model.keys()),
                },
                "cost_breakdown_cum": {k: round(v, 5) for k, v in self.cost_breakdown_cum.items()},
                "cost_breakdown_last": dict(self.cost_breakdown_last),
                "totals": {
                    "cum_i_rel": round(self.cum_i_rel, 4),
                    "cum_cost": round(self.cum_cost, 4),
                    "cum_j": round(self.cum_j, 4),
                    "mean_j": round(self.cum_j / max(1, self.step_count), 4),
                    "adapter_updates": int(ad_stats.get("updates", 0)),
                    "consolidate_steps": int(self.consolidate_steps),
                    "memory_count": len(self.memory),
                    "mean_world_entropy": round(mean_h_world, 4),
                },
                "ppo": dict(self.mind.last_ppo_stats),
                "physics": self.physics.to_dict(),
                "substrate_active": self.router.active_name,
                "substrates": self.router.list_info(),
                "last_cost": self.last_cost.to_dict(),
                "survival_curve": curve,
                "messages": [m.to_dict() for m in self.messages[-80:]],
                "notices": list(self.notices[-80:]),
                "telemetry": list(self.telemetry[-80:]),
            }
