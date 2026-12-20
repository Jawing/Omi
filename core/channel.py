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
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "sender": self.sender,
            "text": self.text,
            "t_rel": round(float(self.t_rel), 3),
            "dt_prev": round(float(self.dt_prev), 3),
            "dt_label": format_duration(self.dt_prev),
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
        self.cached_h_ctx = np.zeros(ctx_dim, dtype=np.float32)

        self._start_mono = time.monotonic()
        self.time_offset_sec = 0.0
        self.manual_paused: bool = False

        self.last_event_t = 0.0
        self.last_omi_speak_t = -60.0
        self.last_beat_t = 0.0
        self._last_consolidate_t = -60.0

        self.peer_last_t: dict[str, float] = {self.owner_name: 0.0}
        self.peer_msg_count: dict[str, int] = {self.owner_name: 0}
        self.peer_last_h_ctx: dict[str, np.ndarray] = {self.owner_name: self.cached_h_ctx.copy()}
        self.peer_last_mode_oh: dict[str, torch.Tensor] = {self.owner_name: self.mind.last_mode_onehot.clone()}

        self.energy = float(self.physics.energy_init)
        self.energy_debt = 0.0
        self.total_energy_granted = float(self.physics.energy_init)
        self.total_energy_regen = 0.0
        self.total_energy_user_granted = 0.0
        self.auto_paused: bool = False
        self.pause_reason: str = ""
        self.ema_external_mi: float = 0.0
        self.ema_cost: float = 0.0
        self.consolidate_steps: int = 0
        self.portal_turns: int = 0
        self.last_retrieved_count: int = 0
        self.last_mode: str = "hold_silence"
        self.last_ci_rev: float = 0.0
        self.last_sq: float = 1.0
        self.status: str = "active"

        self.cost_breakdown_cum: dict[str, float] = {
            "idle": 0.0,
            "compute": 0.0,
            "update": 0.0,
        }
        self.cost_breakdown_last: dict[str, float] = dict(self.cost_breakdown_cum)

        self._next_id = 1
        self.messages: list[ChatMessage] = []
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
            "auto_paused": False,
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

    def _sync_ctx_dim(self, new_dim: int) -> None:
        d = int(new_dim)
        if d != self.mind.ctx_dim:
            self.mind.resize_ctx_dim(d)
            self._n_params_mind = sum(p.numel() for p in self.mind.parameters())
        if d != self.spacetime.ctx_dim:
            self.spacetime.resize_ctx_dim(d)
            self._n_params_st = sum(p.numel() for p in self.spacetime.parameters())
        if self.cached_h_ctx.shape[0] != d:
            self.cached_h_ctx = np.zeros(d, dtype=np.float32)
        for pid, vec in list(self.peer_last_h_ctx.items()):
            if vec.shape[0] != d:
                self.peer_last_h_ctx[pid] = np.zeros(d, dtype=np.float32)

    @property
    def is_active(self) -> bool:
        return (not self.manual_paused) and (not self.auto_paused)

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
            with suppress(Exception):
                self.tick_continuous()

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

    def _regen_while_standby(self, dt_sec: float, now_t: float) -> tuple[float, bool]:
        """Apply external baseline energy supply r_base at 0 W compute (manual pause or E=0 inactive).

        Repays any unpaid impulse energy_debt 1:1 before raising E(t) above 0, then wakes naturally
        at E > 0 whenever r_base > basal (or once tank refills to E_max if 0 < r_base <= basal).
        """
        dt = max(0.0, float(dt_sec))
        r_base = max(0.0, float(self.physics.energy_regen_per_sec))
        c_basal = max(0.0, float(self.physics.basal_cost_per_sec))
        e_max = max(1e-6, float(self.physics.energy_max))
        actual_regen = 0.0
        woke = False

        if dt > 0.0 and r_base > 0.0:
            avail = r_base * dt
            paid = min(avail, self.energy_debt)
            self.energy_debt = max(0.0, self.energy_debt - paid)
            rem = avail - paid
            before = self.energy
            self.energy = float(min(e_max, self.energy + rem))
            actual_regen = paid + max(0.0, self.energy - before)
            self.total_energy_granted += actual_regen
            self.total_energy_regen += actual_regen

        if self.auto_paused and (not self.manual_paused) and self.energy_debt <= 1e-9:
            self.energy_debt = 0.0
            can_sustain = r_base > c_basal
            should_wake = (can_sustain and (self.energy > 1e-9 or (dt > 0.0 and r_base > 0.0))) or (
                (not can_sustain) and r_base > 0.0 and self.energy >= e_max - 1e-9
            )
            if should_wake:
                self.auto_paused = False
                self.pause_reason = ""
                self._update_status()
                woke = True
                self.logger.log(
                    "auto_wake_regen",
                    {
                        "node_id": self.node_id,
                        "step": self.step_count,
                        "t_rel": round(now_t, 2),
                        "energy": round(self.energy, 4),
                    },
                )

        self.last_metrics["energy"] = round(self.energy, 4)
        self.last_metrics["energy_regen_per_sec"] = round(r_base, 6)
        self.last_metrics["active"] = bool(self.is_active)
        self.last_metrics["manual_paused"] = bool(self.manual_paused)
        self.last_metrics["auto_paused"] = bool(self.auto_paused)
        if woke and self.last_metrics.get("mode") in ("inactive", "auto_paused"):
            self.last_metrics["mode"] = "hold_silence"
        return actual_regen, woke

    def _burn_fuel(
        self,
        breakdown: dict[str, float],
        now_t: float,
        *,
        merge_last: bool = False,
        dt_sec: float = 0.0,
    ) -> tuple[float, bool]:
        """Exact 1:1 physical energy conservation: dE/dt = r_base - c_basal over dt_sec, then impulse compute/update."""
        c_idle = max(0.0, float(breakdown.get("idle", 0.0)))
        c_comp = max(0.0, float(breakdown.get("compute", 0.0)))
        c_upd = max(0.0, float(breakdown.get("update", 0.0)))

        if self.manual_paused or self.auto_paused:
            if not merge_last:
                for k in ("idle", "compute", "update"):
                    self.cost_breakdown_last[k] = 0.0
            return 0.0, False

        r_base = max(0.0, float(self.physics.energy_regen_per_sec))
        e_max = max(1e-6, float(self.physics.energy_max))
        dt = max(0.0, float(dt_sec))

        idle_burned = 0.0
        comp_burned = 0.0
        upd_burned = 0.0
        newly_auto_paused = False

        # Phase 1: Simultaneous continuous baseline supply r_base and basal cost over [0, dt]
        regen_raw = r_base * dt if dt > 0.0 else 0.0
        net_cont = regen_raw - c_idle
        if net_cont >= 0.0:
            e_next = float(min(e_max, self.energy + net_cont))
            idle_burned = c_idle
            actual_regen = max(0.0, (e_next - self.energy) + idle_burned)
            self.energy = e_next
            self.total_energy_granted += actual_regen
            self.total_energy_regen += actual_regen
        else:
            drain_cont = c_idle - regen_raw
            if self.physics.allow_auto_pause and drain_cont >= max(0.0, self.energy - 1e-9):
                frac = (self.energy / drain_cont) if drain_cont > 1e-12 else 0.0
                actual_regen = regen_raw * frac
                idle_burned = c_idle * frac
                self.total_energy_granted += actual_regen
                self.total_energy_regen += actual_regen
                self.energy = 0.0
                self.auto_paused = True
                self.pause_reason = "energy_depleted"
                self.status = "inactive"
                newly_auto_paused = True
            else:
                actual_regen = regen_raw
                idle_burned = c_idle
                self.total_energy_granted += actual_regen
                self.total_energy_regen += actual_regen
                self.energy = float(max(0.0, self.energy - drain_cont))

        # Phase 2: Instantaneous compute + update impulse (100% honest 1:1 accounting; any overshoot becomes energy_debt)
        c_imp = c_comp + c_upd
        if (not newly_auto_paused) and c_imp > 0.0:
            comp_burned = c_comp
            upd_burned = c_upd
            if self.physics.allow_auto_pause and c_imp >= max(0.0, self.energy - 1e-9):
                self.energy_debt += max(0.0, c_imp - self.energy)
                self.energy = 0.0
                self.auto_paused = True
                self.pause_reason = "energy_depleted"
                self.status = "inactive"
                newly_auto_paused = True
            else:
                self.energy = float(max(0.0, self.energy - c_imp))

        burned_map = {"idle": idle_burned, "compute": comp_burned, "update": upd_burned}
        c_burned = idle_burned + comp_burned + upd_burned
        for k, vb in burned_map.items():
            if merge_last:
                self.cost_breakdown_last[k] = round(self.cost_breakdown_last.get(k, 0.0) + vb, 5)
            else:
                self.cost_breakdown_last[k] = round(vb, 5)
            self.cost_breakdown_cum[k] += vb

        if newly_auto_paused:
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
        return c_burned, newly_auto_paused

    def grant_energy(self, amount: float) -> dict[str, Any]:
        """External supporter supplies energy r_user(t) > 0, repaying any debt 1:1 and waking at E > 0."""
        with self._lock:
            add = max(0.0, float(amount))
            if add > 0.0:
                paid = min(add, self.energy_debt)
                self.energy_debt = max(0.0, self.energy_debt - paid)
                rem = add - paid
                before = self.energy
                self.energy = float(min(float(self.physics.energy_max), self.energy + rem))
                actual_added = paid + max(0.0, self.energy - before)
                self.total_energy_granted += actual_added
                self.total_energy_user_granted += actual_added
                if self.auto_paused and self.energy_debt <= 1e-9 and self.energy > 1e-9:
                    self.energy_debt = 0.0
                    self.auto_paused = False
                    self.pause_reason = ""
                    self.last_beat_t = self.now()
                self._update_status()
                self.last_metrics["energy"] = round(self.energy, 4)
                self.last_metrics["active"] = bool(self.is_active)
                self.last_metrics["auto_paused"] = bool(self.auto_paused)
                if self.is_active and self.last_metrics.get("mode") in ("inactive", "auto_paused"):
                    self.last_metrics["mode"] = "hold_silence"
                self.logger.log(
                    "grant_energy",
                    {"node_id": self.node_id, "amount": round(actual_added, 4), "energy": round(self.energy, 4)},
                )
            return self.snapshot()

    def set_paused(self, paused: bool) -> dict[str, Any]:
        """Manual Standby Pause / Resume: 0.000 W compute (stops basal drain & reasoning); external r_base continues."""
        with self._lock:
            want = bool(paused)
            now_t = self.now()
            if want and not self.manual_paused:
                self.manual_paused = True
                self.last_beat_t = now_t
                self.pause_reason = "manual_pause"
                self.status = "paused"
            elif (not want) and self.manual_paused:
                dt_paused = max(0.0, now_t - self.last_beat_t)
                self.last_beat_t = now_t
                self._regen_while_standby(dt_paused, now_t)
                self.manual_paused = False
                if self.auto_paused and self.energy_debt <= 1e-9 and self.energy > 1e-9:
                    self.energy_debt = 0.0
                    self.auto_paused = False
                self.pause_reason = "energy_depleted" if self.auto_paused else ""
                self._update_status()
            self.last_metrics["energy"] = round(self.energy, 4)
            self.last_metrics["active"] = bool(self.is_active)
            self.last_metrics["manual_paused"] = bool(self.manual_paused)
            self.last_metrics["auto_paused"] = bool(self.auto_paused)
            if self.manual_paused:
                self.last_metrics["mode"] = "paused"
            elif not self.auto_paused and self.last_metrics.get("mode") == "paused":
                self.last_metrics["mode"] = "hold_silence"
            return self.snapshot()

    def _update_status(self) -> None:
        if self.manual_paused:
            self.status = "paused"
        elif self.auto_paused:
            self.status = "inactive"
        else:
            self.status = "active"

    def reset(self) -> dict[str, Any]:
        """Explicit user reset / fresh neutral birth."""
        with self._lock:
            self._init_state()
            self.logger.log("reset", {"node_id": self.node_id, "substrate": self.router.active_name})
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
        self._sync_ctx_dim(sub.hidden_size)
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

    def consolidate_step(self) -> dict[str, Any]:
        """Run one explicit energy-metered consolidation step from InformationBank D_i (zero fake external MI)."""
        with self._lock:
            if not self.is_active or len(self.memory) == 0:
                return self.snapshot()
            now_t = self.now()
            c_upd = self._run_consolidate(now_t, ema_dt_override=float(self.substrate_cfg.ema_tau_sec))
            if c_upd > 0.0:
                self._burn_fuel({"update": c_upd}, now_t, merge_last=False)
                self.cum_cost += c_upd
                self.cum_j -= float(self.physics.metabolic_beta) * c_upd
            self.last_metrics["energy"] = round(self.energy, 4)
            return self.snapshot()

    def _express_outward(
        self,
        *,
        dt_peer_sec: float,
        dt_omi_sec: float,
        retrieved_memories: list[str] | None = None,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        sub_gen = self.router.get()
        use_ctx = self.context[-self.physics.max_context_turns :]
        try:
            omi_text, h_ctx, gen_meta, gen_cost = sub_gen.generate(
                use_ctx,
                dt_peer_sec=dt_peer_sec,
                dt_omi_sec=dt_omi_sec,
                max_new_tokens=int(self.substrate_cfg.max_new_tokens),
                node_id=self.node_id,
                retrieved_memories=retrieved_memories,
            )
            self._sync_ctx_dim(sub_gen.hidden_size)
            self.cached_h_ctx = h_ctx.copy()
            self.router.record_cost(gen_cost)
            return omi_text, h_ctx, {**gen_meta, "substrate": sub_gen.name, "tier": sub_gen.tier}, gen_cost
        except Exception as exc:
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
        """Unified step finalizer: exact energy conservation + Semi-Markov differential PPO + telemetry."""
        total_c, newly_paused = self._burn_fuel(breakdown, now_t, merge_last=False, dt_sec=dt_step)
        beta_now = float(self.physics.metabolic_beta)

        if recorded_step:
            self.mind.assign_last_reward(-beta_now * total_c, done=newly_paused)
        else:
            self.mind.credit_last_step(-beta_now * total_c, done=newly_paused, add_dt_sec=dt_step)

        n_completed = len(self.mind.buffer) if newly_paused else max(0, len(self.mind.buffer) - 1)
        has_pending_event = any(not s.is_silence_beat for s in self.mind.buffer[:-1])
        elapsed_since_event = max(0.0, float(now_t - self.last_event_t))
        past_reply_horizon = (
            est.sq_survival < 0.10
            and elapsed_since_event >= max(60.0, 2.0 * min(86400.0, float(est.expected_wait_sec)))
        )
        if recorded_step:
            will_ppo = (
                newly_paused
                or (is_incoming and n_completed >= self.rl_cfg.online_update_every)
                or ((not is_incoming) and (not has_pending_event) and n_completed >= self.rl_cfg.online_update_every)
                or (has_pending_event and (past_reply_horizon or n_completed >= 256))
            )
        else:
            will_ppo = bool(newly_paused)

        if will_ppo and n_completed >= 2:
            ppo_epochs = 3
            self.mind.update_ppo(
                last_h_ctx=self.cached_h_ctx,
                last_scalars=last_scalars,
                epochs=ppo_epochs,
                flush_pending=newly_paused,
            )
            ppo_mflops = (6.0 * self._n_params_mind * n_completed * ppo_epochs) / 1e6
            ppo_raw = self.physics.learn_cost_per_mflop * ppo_mflops
            if ppo_raw > 0.0:
                ppo_burned, ppo_paused = self._burn_fuel({"update": ppo_raw}, self.now(), merge_last=True)
                total_c += ppo_burned
                newly_paused = newly_paused or ppo_paused

        j_net = est.i_rel - beta_now * total_c

        if is_incoming:
            self.ema_external_mi = 0.72 * self.ema_external_mi + 0.28 * est.i_rel
            self.ema_cost = 0.75 * self.ema_cost + 0.25 * total_c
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
        else:
            self.ema_cost = 0.80 * self.ema_cost + 0.20 * total_c

        self.last_mode = "inactive" if self.auto_paused else action.mode_name
        self.last_ci_rev = action.ci_peer_to_omi
        self.last_sq = est.sq_survival
        self.last_retrieved_count = int(retrieved_count)
        self.step_count += 1
        self._update_status()

        self.cum_i_rel += est.i_rel
        self.cum_cost += total_c
        self.cum_j += j_net
        self.last_cost = MetabolicCost(
            substrate=omi_sub_name,
            latency_ms=omi_cost_obj.latency_ms,
            tokens_in=omi_cost_obj.tokens_in,
            tokens_out=omi_cost_obj.tokens_out,
            flops_m=omi_cost_obj.flops_m,
            cost_usd=omi_cost_obj.cost_usd,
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
            "auto_paused": bool(self.auto_paused),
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
            self._sync_ctx_dim(sub_eval.hidden_size)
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
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel, dt_sec=dt_since_beat)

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
            self.spacetime.update_on_arrival(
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

            # 3. Choose between symmetric outward modes: hold_silence vs express_outward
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
            c_idle = self.physics.basal_cost_per_sec * dt_since_beat
            c_compute = float(ts.cost.c_scalar) + (self.physics.net_cost_per_msg if is_portal_omi else 0.0)
            c_update = learn_cost_total
            reply_text: str | None = None
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")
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
                if omi_text.strip():
                    reply_text = omi_text
                    if is_portal_omi:
                        c_compute += self.physics.net_cost_per_msg
                    now_after = self.now()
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
                dt_step=dt_since_beat,
            )

            self.logger.log(
                "turn",
                {
                    "node_id": self.node_id,
                    "step": self.step_count,
                    "sender": clean_sender,
                    "is_portal_omi": is_portal_omi,
                    "dt_sec": round(dt_sec, 3),
                    "omi_mode": metrics["mode"],
                    "metrics": metrics,
                },
            )
            return reply_text, self.snapshot()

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

            # Symmetric silence survival across all active connected edges j in N(i) (evaluate owner last for display anchor)
            active_peers = [p for p in self.peer_last_t if p != owner] + [owner]
            total_sil_i_time = 0.0
            sil_mflops = 0.0
            est = self.spacetime.last_estimate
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
            if len(active_peers) > 1:
                est.i_time = float(np.clip(total_sil_i_time, -2.5, 2.5))
                est.i_rel = est.i_time

            record_step = (
                bool(record_rl)
                if record_rl is not None
                else (force_mode is None and allow_spontaneous_express)
            )
            if self.mind.buffer:
                if record_step:
                    self.mind.credit_last_step(est.i_rel, dt_sec=dt_beat)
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
            effective_force_mode = force_mode
            if (not allow_spontaneous_express) and effective_force_mode is None:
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

            c_compute = 0.0
            c_update = self.physics.learn_cost_per_mflop * sil_mflops
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")
            ret_mems: list[str] = []

            net_basal = max(0.0, float(self.physics.basal_cost_per_sec) - max(0.0, float(self.physics.energy_regen_per_sec)))
            est_speak_cost = float(self.router.ema_cost.get(self.router.active_name, self.router.get().nominal_cost))
            can_afford_spontaneous = (force_mode is not None) or (self.energy >= est_speak_cost)
            if act.mode == MODE_EXPRESS and allow_spontaneous_express and can_afford_spontaneous:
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
                if omi_text.strip():
                    now_after = self.now()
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
            self._commit_step(
                est=est,
                action=act,
                breakdown=breakdown,
                now_t=now_t,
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
                dt_step=dt_beat,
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
                return self.snapshot()

            remaining = total_sec
            r_base = max(0.0, float(self.physics.energy_regen_per_sec))
            c_basal = max(0.0, float(self.physics.basal_cost_per_sec))
            e_max = max(1e-6, float(self.physics.energy_max))
            if self.auto_paused:
                if r_base <= 0.0:
                    self.time_offset_sec += remaining
                    self.last_beat_t = self.now()
                    return self.snapshot()
                # Repay exact turn debt at 0 W (or refill to E_max if 0 < r_base <= basal so active keepalive won't chatter)
                target_need = self.energy_debt if (r_base > c_basal) else (self.energy_debt + max(0.0, e_max - self.energy))
                dt_wake = max(0.0, target_need / r_base)
                if remaining < dt_wake - 1e-6:
                    self.time_offset_sec += remaining
                    now_t = self.now()
                    self.last_beat_t = now_t
                    self._regen_while_standby(remaining, now_t)
                    return self.snapshot()
                if dt_wake > 0.0:
                    self.time_offset_sec += dt_wake
                    now_t = self.now()
                    self.last_beat_t = now_t
                    self._regen_while_standby(dt_wake, now_t)
                    remaining -= dt_wake
                else:
                    self._regen_while_standby(1e-6, self.now())
                if remaining <= 1e-3:
                    return self.snapshot()

            if not simulate:
                return self.tick_continuous(
                    dt_beat_override=remaining,
                    force_mode=MODE_SILENCE,
                    allow_spontaneous_express=False,
                    allow_idle_consolidate=False,
                    record_rl=False,
                )

            sub_tier = self.router.get().tier
            is_fast = (sub_tier == "micro")
            express_cap = int(max_express) if max_express is not None else (6 if is_fast else 2)

            checkpoints = (15.0, 60.0, 300.0, 900.0, 3600.0, 21600.0, 86400.0, 259200.0)
            n_exp = 0
            max_iters = 48
            net_drain = float(self.physics.basal_cost_per_sec) - r_base

            for _ in range(max_iters):
                if remaining <= 1e-3 or not self.is_active:
                    break

                elapsed_owner = max(0.0, self.now() - self.peer_last_t.get(self.owner_name, 0.0))
                lam_exp = self._current_silence_hazard()
                on_policy = (n_exp < express_cap)
                le = lam_exp if on_policy else 0.0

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

                dt_step = min(remaining, tau_event, dt_cp, dt_empty)
                if dt_step <= 1e-3:
                    dt_step = min(remaining, 0.25)

                if tau_event <= min(remaining, dt_cp, dt_empty) and le > 1e-9:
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
                        record_rl=on_policy,
                    )
                remaining -= dt_step

            if remaining > 1e-3:
                if self.is_active:
                    self.tick_continuous(
                        dt_beat_override=remaining,
                        force_mode=MODE_SILENCE,
                        allow_spontaneous_express=False,
                        allow_idle_consolidate=False,
                        record_rl=False,
                    )
                elif self.auto_paused:
                    self.time_offset_sec += remaining
                    now_t = self.now()
                    self.last_beat_t = now_t
                    self._regen_while_standby(remaining, now_t)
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
            self._sync_ctx_dim(sub.hidden_size)
            n_run = min(max(0, int(steps)), len(self.memory))
            now_t = self.now()
            total_upd = 0.0
            for _ in range(n_run):
                if not self.is_active:
                    break
                c_u = self._run_consolidate(now_t, ema_dt_override=float(self.substrate_cfg.ema_tau_sec))
                if c_u > 0.0:
                    burned, _ = self._burn_fuel({"update": c_u}, now_t, merge_last=(total_upd > 0.0))
                    total_upd += burned
                    self.cum_cost += burned
                    self.cum_j -= float(self.physics.metabolic_beta) * burned
            if n_run == 0 and self.context:
                owner = self.owner_name
                self.cached_h_ctx = sub.encode_context(
                    self.context[-self.physics.max_context_turns :],
                    dt_peer_sec=max(0.5, now_t - self.peer_last_t.get(owner, 0.0)),
                    dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                    node_id=self.node_id,
                )
            self._stash_active_adapter()
            self.last_metrics["energy"] = round(self.energy, 4)
            self.logger.log("readapt", {"node_id": self.node_id, "model_id": sub.model_id, "steps": n_run})
            return self.snapshot()

    def set_substrate(self, name: str, *, readapt_steps: int = 0) -> dict[str, Any]:
        """Hotswap world model cleanly: stash outgoing adapter, restore target adapter if stored, and optionally re-adapt."""
        with self._lock:
            if self.router.active_name != name:
                self._stash_active_adapter()
                self.router.set_active(name)
            sub = self.router.get()
            self._sync_ctx_dim(sub.hidden_size)

            target_mid = str(getattr(sub, "model_id", sub.name) or sub.name)
            saved = self._adapters_by_model.get(target_mid)
            if saved:
                sub.load_adapter(self.node_id, saved)
            if self.context and self.is_active:
                now_t = self.now()
                owner = self.owner_name
                self.cached_h_ctx = sub.encode_context(
                    self.context[-self.physics.max_context_turns :],
                    dt_peer_sec=max(0.5, now_t - self.peer_last_t.get(owner, 0.0)),
                    dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                    node_id=self.node_id,
                )
            if readapt_steps > 0 and len(self.memory) > 0:
                self.readapt_to_substrate(steps=readapt_steps)
            self.logger.log("substrate_switch", {"active": self.router.active_name, "model_id": target_mid})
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
                "adapter_state": self._adapters_by_model.get(active_mid, {}),
                "adapters_by_model": dict(self._adapters_by_model),
                "memory_bank": self.memory.export_state(),
                "mind_state": self.mind.export_state(),
                "spacetime_state": self.spacetime.export_state(),
                "cached_h_ctx": self.cached_h_ctx.copy(),
                "t_rel_saved": self.now(),
                "manual_paused": self.manual_paused,
                "auto_paused": self.auto_paused,
                "pause_reason": self.pause_reason,
                "last_event_t": self.last_event_t,
                "last_omi_speak_t": self.last_omi_speak_t,
                "last_beat_t": self.last_beat_t,
                "last_consolidate_t": self._last_consolidate_t,
                "peer_last_t": dict(self.peer_last_t),
                "peer_msg_count": dict(self.peer_msg_count),
                "energy": self.energy,
                "energy_debt": self.energy_debt,
                "total_energy_granted": self.total_energy_granted,
                "total_energy_regen": self.total_energy_regen,
                "total_energy_user_granted": self.total_energy_user_granted,
                "metabolic_beta": self.physics.metabolic_beta,
                "ema_external_mi": self.ema_external_mi,
                "ema_cost": self.ema_cost,
                "consolidate_steps": self.consolidate_steps,
                "portal_turns": self.portal_turns,
                "last_mode": self.last_mode,
                "last_ci_rev": self.last_ci_rev,
                "last_sq": self.last_sq,
                "status": self.status,
                "cost_breakdown_cum": dict(self.cost_breakdown_cum),
                "cost_breakdown_last": dict(self.cost_breakdown_last),
                "next_id": self._next_id,
                "messages": [m.to_dict() for m in self.messages],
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
        """Backward-compatible restore across model swaps and v1/v2/v3 checkpoints (never crashes on shape mismatch)."""
        if not st:
            return
        with self._lock:
            sub = self.router.get()
            active_mid = str(getattr(sub, "model_id", sub.name) or sub.name)

            # 0. Restore saved physics & RL settings (preserving current runtime paths and active model selection)
            saved_phy = st.get("physics_cfg")
            if isinstance(saved_phy, dict):
                for key in (
                    "metabolic_beta",
                    "beta_min",
                    "beta_max",
                    "basal_cost_per_sec",
                    "consolidate_cost",
                    "learn_cost_per_mflop",
                    "net_cost_per_msg",
                    "energy_init",
                    "energy_max",
                    "energy_regen_per_sec",
                    "allow_auto_pause",
                    "world_cadence_rate",
                    "heartbeat_sec",
                    "max_context_turns",
                    "memory_max_records",
                    "memory_top_k",
                    "idle_consolidate_interval_sec",
                ):
                    if key in saved_phy and hasattr(self.physics, key):
                        setattr(self.physics, key, saved_phy[key])
            saved_rl = st.get("rl_cfg")
            if isinstance(saved_rl, dict):
                for key in (
                    "lr_policy",
                    "lr_predictor",
                    "td_rho_per_sec",
                    "avg_j_tau_sec",
                    "clip_eps",
                    "value_coef",
                    "max_grad_norm",
                    "online_update_every",
                ):
                    if key in saved_rl and hasattr(self.rl_cfg, key):
                        setattr(self.rl_cfg, key, saved_rl[key])

            # 1. Restore model-keyed adapter table (with v1 single adapter_state migration)
            self._adapters_by_model = {}
            for mid, ad_st in (st.get("adapters_by_model") or {}).items():
                if isinstance(ad_st, dict) and ad_st:
                    self._adapters_by_model[str(mid)] = ad_st
            legacy_ad = st.get("adapter_state")
            if isinstance(legacy_ad, dict) and legacy_ad:
                leg_mid = str(legacy_ad.get("model_id") or st.get("active_model_id") or active_mid)
                self._adapters_by_model.setdefault(leg_mid, legacy_ad)

            # Load matching adapter for the CURRENT active substrate (gracefully skip foreign shapes)
            candidate_ad = self._adapters_by_model.get(active_mid) or (legacy_ad if isinstance(legacy_ad, dict) else None)
            if candidate_ad:
                loaded_ok = sub.load_adapter(self.node_id, candidate_ad)
                if not loaded_ok:
                    sub.reset_adapter(self.node_id)

            # 2. Restore policy & timing heads safely, then sync ctx_dim to the active substrate
            if st.get("mind_state"):
                self.mind.load_state(st["mind_state"])
            if st.get("spacetime_state"):
                self.spacetime.load_state(st["spacetime_state"])
            if st.get("cached_h_ctx") is not None:
                arr = np.asarray(st["cached_h_ctx"], dtype=np.float32)
                if arr.shape[0] == sub.hidden_size:
                    self._sync_ctx_dim(arr.shape[0])
                    self.cached_h_ctx = arr.copy()
                else:
                    self._sync_ctx_dim(sub.hidden_size)
            else:
                self._sync_ctx_dim(sub.hidden_size)

            # 3. Restore model-agnostic Layer 1: clocks, energy, messages, context, and InformationBank
            self._start_mono = time.monotonic()
            self.time_offset_sec = float(st.get("t_rel_saved", 0.0))
            self.manual_paused = bool(st.get("manual_paused", False))
            self.auto_paused = bool(st.get("auto_paused", False))
            self.pause_reason = str(st.get("pause_reason", ""))
            self.last_event_t = float(st.get("last_event_t", 0.0))
            self.last_omi_speak_t = float(st.get("last_omi_speak_t", -60.0))
            self.last_beat_t = float(st.get("last_beat_t", 0.0))
            self._last_consolidate_t = float(st.get("last_consolidate_t", -60.0))
            self.peer_last_t = {str(k): float(v) for k, v in (st.get("peer_last_t") or {self.owner_name: 0.0}).items()}
            self.peer_msg_count = {str(k): int(v) for k, v in (st.get("peer_msg_count") or {self.owner_name: 0.0}).items()}
            self.peer_last_h_ctx = {pid: self.cached_h_ctx.copy() for pid in self.peer_last_t}
            self.peer_last_mode_oh = {pid: self.mind.last_mode_onehot.clone() for pid in self.peer_last_t}
            self._pending_speech = {}

            self.energy = float(st.get("energy", self.physics.energy_init))
            self.energy_debt = max(0.0, float(st.get("energy_debt", 0.0)))
            self.total_energy_granted = float(st.get("total_energy_granted", self.energy))
            self.total_energy_regen = float(st.get("total_energy_regen", 0.0))
            self.total_energy_user_granted = float(st.get("total_energy_user_granted", 0.0))
            self.physics.metabolic_beta = float(st.get("metabolic_beta", self.physics.metabolic_beta))
            self.ema_external_mi = float(st.get("ema_external_mi", 0.0))
            self.ema_cost = float(st.get("ema_cost", 0.0))
            self.consolidate_steps = int(st.get("consolidate_steps", 0))
            self.portal_turns = int(st.get("portal_turns", 0))
            self.last_mode = str(st.get("last_mode", "hold_silence"))
            if self.last_mode in ("consolidate", "reflect"):
                self.last_mode = "hold_silence"
            self.last_ci_rev = float(st.get("last_ci_rev", 0.0))
            self.last_sq = float(st.get("last_sq", 1.0))
            self.status = str(st.get("status", "active"))
            self.cost_breakdown_cum = {
                k: float((st.get("cost_breakdown_cum") or {}).get(k, 0.0)) for k in ("idle", "compute", "update")
            }
            self.cost_breakdown_last = {
                k: float((st.get("cost_breakdown_last") or {}).get(k, 0.0)) for k in ("idle", "compute", "update")
            }
            self._next_id = int(st.get("next_id", 1))
            self.messages = [ChatMessage.from_dict(m) for m in (st.get("messages") or [])]
            self.context = list(st.get("context") or [])
            if st.get("memory_bank"):
                self.memory.load_state(st["memory_bank"])
            else:
                self.memory.reset()
                self.memory.migrate_legacy(
                    episodic_replay=st.get("episodic_replay"),
                    messages=st.get("messages"),
                    owner_name=self.owner_name,
                )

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
            self.last_metrics["energy_regen_per_sec"] = round(float(self.physics.energy_regen_per_sec), 6)
            self._update_status()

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
                "auto_paused": bool(self.auto_paused),
                "energy": round(float(self.energy), 4),
                "energy_max": round(float(self.physics.energy_max), 4),
                "energy_pct": round(100.0 * self.energy / max(1e-6, float(self.physics.energy_max)), 1),
                "beta": round(float(self.physics.metabolic_beta), 4),
                "ema_external_mi": round(float(self.ema_external_mi), 4),
                "ema_cost": round(float(self.ema_cost), 4),
                "step": int(self.step_count),
                "portal_turns": int(self.portal_turns),
                "memory_count": len(self.memory),
                "last_mode": self.last_mode,
                "last_sq": round(float(self.last_sq), 4),
                "pause_reason": self.pause_reason,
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
                "auto_paused": bool(self.auto_paused),
                "pause_reason": self.pause_reason,
                "status": self.status,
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
                "substrate_resolved": self.router.active_name,
                "substrates": self.router.list_info(),
                "last_cost": self.last_cost.to_dict(),
                "survival_curve": curve,
                "messages": [m.to_dict() for m in self.messages[-80:]],
                "telemetry": list(self.telemetry[-80:]),
            }
