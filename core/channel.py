"""Continuous-time conversational agent node (OmiChatRoom).

Implements one agent instance with:
  - Unified token-level model Q_omi = P_world + Delta_psi (per-agent low-rank adapter + time embedding)
  - Continuous-time 3-component Log-Normal mixture timing model
  - Four action modes (hold_silence, express_outward, consolidate, reflect)
  - Finite energy reservoir E(t) depleted by real compute, update, and idle costs: dE/dt = r(t) - c(t)
"""

from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.mind import (
    MODE_CONSOLIDATE,
    MODE_EXPRESS,
    MODE_REFLECT,
    MODE_SILENCE,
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
    def from_dict(cls, d: dict[str, Any]) -> "ChatMessage":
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
    """Independent conversational agent node with unified Q_omi = P_world + Delta_psi and bounded energy."""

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
            num_modes=4,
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

        self.cached_h_ctx = np.zeros(ctx_dim, dtype=np.float32)
        self.ephemeral_thought: str = ""

        self._start_mono = time.monotonic()
        self.time_offset_sec = 0.0
        self.manual_paused: bool = False
        self._pause_mono: float | None = None

        self.last_event_t = 0.0
        self.last_omi_speak_t = -60.0
        self.last_beat_t = 0.0

        self.peer_last_t: dict[str, float] = {self.owner_name: 0.0}
        self.peer_msg_count: dict[str, int] = {self.owner_name: 0}

        self.energy = float(self.physics.energy_init)
        self.total_energy_granted = float(self.physics.energy_init)
        self.auto_paused: bool = False
        self.pause_reason: str = ""
        self.ema_external_mi: float = 0.0
        self.ema_cost: float = 0.0
        self.consolidate_steps: int = 0
        self.reflect_steps: int = 0
        self.portal_turns: int = 0
        self.last_mode: str = "hold_silence"
        self.last_ci_rev: float = 0.0
        self.last_sq: float = 1.0
        self.status: str = "neutral"

        # Physical energy accounting: idle keepalive, forward compute/transfer, and parameter updates
        self.cost_breakdown_cum: dict[str, float] = {
            "idle": 0.0,
            "compute": 0.0,
            "update": 0.0,
        }
        self.cost_breakdown_last: dict[str, float] = dict(self.cost_breakdown_cum)

        self._next_id = 1
        self.messages: list[ChatMessage] = []
        self.context: list[dict[str, Any]] = []
        self._episodic_replay: list[dict[str, Any]] = []
        self._pending_speech: dict[str, Any] | None = None
        self.telemetry: list[dict[str, Any]] = []

        self.step_count = 0
        self.cum_i_rel = 0.0
        self.cum_cost = 0.0
        self.cum_j = 0.0
        self.last_cost = MetabolicCost(substrate=self.router.active_name)
        self._world_entropies: list[float] = []
        self.last_turn_metrics: dict[str, Any] = {
            "i_space": 0.0,
            "i_time": 0.0,
            "i_rel": 0.0,
            "step": 0,
        }

        self.spacetime.begin_interval(self.cached_h_ctx, self.mind.last_mode_onehot, peer_id=self.owner_name)
        self.last_metrics: dict[str, Any] = {
            "i_space": 0.0,
            "i_time": 0.0,
            "i_silence_log_ratio": 0.0,
            "i_rel": 0.0,
            "c_burn": 0.0,
            "j_net": 0.0,
            "energy": round(self.energy, 4),
            "energy_max": round(float(self.physics.energy_max), 4),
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
            "express_rate_hz": round(float(self.physics.world_cadence_rate) * 0.6, 5),
            "ci_omi_to_peer": 0.0,
            "ci_peer_to_omi": 0.0,
            "mode": "hold_silence",
            "mode_probs": [0.85, 0.05, 0.05, 0.05],
            "kl_space": 0.0,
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

    @property
    def is_active(self) -> bool:
        return (not self.manual_paused) and (not self.auto_paused)

    @property
    def self_play_steps(self) -> int:
        return int(self.consolidate_steps + self.reflect_steps)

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
            except Exception:
                pass

    def now(self) -> float:
        ref = self._pause_mono if (self.manual_paused and self._pause_mono is not None) else time.monotonic()
        return (ref - self._start_mono) + self.time_offset_sec

    def peer_silence_elapsed(self, peer_id: str | None = None) -> float:
        pid = peer_id or self.owner_name
        last_t = self.peer_last_t.get(pid, 0.0)
        return max(0.0, self.now() - last_t)

    def _burn_fuel(self, breakdown: dict[str, float], now_t: float, *, merge_last: bool = False) -> tuple[float, bool]:
        """Exact 1:1 physical energy conservation: dE = -1.0 * (idle + compute + update)."""
        raw: dict[str, float] = {
            k: max(0.0, float(breakdown.get(k, 0.0)))
            for k in ("idle", "compute", "update")
        }
        c_raw = sum(raw.values())

        if self.manual_paused or self.auto_paused:
            if not merge_last:
                for k in raw:
                    self.cost_breakdown_last[k] = 0.0
            return 0.0, False

        scale = 1.0
        newly_auto_paused = False
        if self.physics.allow_auto_pause and c_raw >= max(0.0, self.energy - 1e-6):
            scale = (self.energy / c_raw) if c_raw > 1e-12 else 0.0
            c_burned = float(self.energy)
            self.energy = 0.0
            self.auto_paused = True
            self.pause_reason = "energy_depleted"
            self.status = "auto_paused"
            newly_auto_paused = True
        else:
            c_burned = c_raw
            self.energy = float(max(0.0, self.energy - c_burned))

        for k, v in raw.items():
            vb = v * scale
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
                },
            )
        return c_burned, newly_auto_paused

    def grant_energy(self, amount: float) -> dict[str, Any]:
        """Human supporter supplies real physical fuel r_supporter > 0. Wakes an auto-paused Omi with memory intact!"""
        with self._lock:
            add = max(0.0, float(amount))
            if add > 0.0:
                before = self.energy
                self.energy = float(min(float(self.physics.energy_max), self.energy + add))
                actual_added = self.energy - before
                self.total_energy_granted += actual_added
                if self.auto_paused and self.energy > 1e-6:
                    self.auto_paused = False
                    self.pause_reason = ""
                    self.last_beat_t = self.now()
                self._update_status()
                self.last_metrics["energy"] = round(self.energy, 4)
                self.last_metrics["active"] = bool(self.is_active)
                self.last_metrics["auto_paused"] = bool(self.auto_paused)
                if self.is_active and self.last_metrics.get("mode") == "auto_paused":
                    self.last_metrics["mode"] = "hold_silence"
                self.logger.log(
                    "grant_energy",
                    {"node_id": self.node_id, "amount": round(actual_added, 4), "energy": round(self.energy, 4)},
                )
            return self.snapshot()

    def set_paused(self, paused: bool) -> dict[str, Any]:
        """Human manual Pause / Resume: literally 0.000 watts, clock frozen, preserving remaining E(t) untouched!"""
        with self._lock:
            want = bool(paused)
            if want and not self.manual_paused:
                self.manual_paused = True
                self._pause_mono = time.monotonic()
                self.pause_reason = "manual_pause"
                self.status = "paused"
            elif (not want) and self.manual_paused:
                if self._pause_mono is not None:
                    frozen_sec = max(0.0, time.monotonic() - self._pause_mono)
                    self._start_mono += frozen_sec
                self._pause_mono = None
                self.manual_paused = False
                self.pause_reason = "energy_depleted" if self.auto_paused else ""
                self.last_beat_t = self.now()
                self._update_status()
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
            self.status = "auto_paused"
        elif self.step_count < 2:
            self.status = "neutral"
        elif self.ema_external_mi > 0.05:
            self.status = "coherent"
        elif self.ema_external_mi < -0.15:
            self.status = "drifting"
        else:
            self.status = "neutral"

    def reset(self) -> dict[str, Any]:
        """Explicit user reset / fresh neutral birth (true wipe including Delta_psi)."""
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

    def _record_telemetry(self, t_rel: float, mode: str, m: dict[str, Any]) -> None:
        self.telemetry.append(
            {
                "step": self.step_count,
                "t_rel": round(float(t_rel), 2),
                "mode": mode,
                "i_space": round(float(m["i_space"]), 4),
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

    def _run_consolidate(self, now_t: float) -> float:
        """MODE_CONSOLIDATE: real KL + nuclear-norm episodic replay step into Delta_psi (burns c_think, 0 external I_rel)."""
        self.consolidate_steps += 1
        sub = self.router.get()
        if not self._episodic_replay:
            return float(self.physics.self_play_cost * 0.5)

        # Prioritize highest-surprise recent real lived turn for long-term consolidation into Delta_psi
        weights = np.array([0.2 + float(ep.get("surprise", 0.5)) for ep in self._episodic_replay], dtype=np.float64)
        weights /= weights.sum()
        idx = int(self._sim_rng.choice(len(self._episodic_replay), p=weights))
        ep = self._episodic_replay[idx]

        info = sub.learn_read_step(
            ep["text"],
            ep["context"],
            dt_peer_sec=float(ep.get("dt_peer", 40.0)),
            dt_omi_sec=float(ep.get("dt_omi", 40.0)),
            node_id=self.node_id,
            steps=1,
        )
        # Invalidate & refresh cached h_ctx immediately because Delta_psi weights just changed!
        self._sync_ctx_dim(sub.hidden_size)
        owner = self.owner_name
        self.cached_h_ctx = sub.encode_context(
            self.context[-self.physics.max_context_turns :],
            dt_peer_sec=max(0.5, now_t - self.peer_last_t.get(owner, 0.0)),
            dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
            node_id=self.node_id,
            thought_text=self.ephemeral_thought,
        )
        mflops = float(info.get("mflops", 0.0))
        return float(self.physics.self_play_cost + 0.0004 * (mflops / 1000.0))

    def _run_reflect(self, now_t: float) -> tuple[float, MetabolicCost]:
        """MODE_REFLECT: ephemeral private working-memory reflection via Q_omi (burns c_think, 0 external I_rel)."""
        self.reflect_steps += 1
        sub = self.router.get()
        use_ctx = self.context[-self.physics.max_context_turns :]
        owner = self.owner_name
        dt_peer = max(0.5, now_t - self.peer_last_t.get(owner, 0.0))
        dt_omi = max(0.5, now_t - self.last_omi_speak_t)
        try:
            thought, h_ctx, _meta, gen_cost = sub.generate(
                use_ctx,
                dt_peer_sec=dt_peer,
                dt_omi_sec=dt_omi,
                max_new_tokens=int(self.substrate_cfg.reflect_max_tokens),
                node_id=self.node_id,
                thought_text="",
                is_reflection=True,
            )
            self._sync_ctx_dim(sub.hidden_size)
            self.ephemeral_thought = thought.strip()[:220]
            self.cached_h_ctx = h_ctx.copy()
            self.router.record_cost(gen_cost)
            return float(self.physics.self_play_cost * 0.5 + gen_cost.c_scalar), gen_cost
        except Exception:
            return float(self.physics.self_play_cost), MetabolicCost(substrate=sub.name)

    def _express_outward(
        self,
        *,
        dt_peer_sec: float,
        dt_omi_sec: float,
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
                thought_text=self.ephemeral_thought,
                is_reflection=False,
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
                is_reflection=False,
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
    ) -> dict[str, Any]:
        """Single unified step finalizer: exact 6-term fuel burn + exact PPO fuel metering + telemetry."""
        total_c, newly_paused = self._burn_fuel(breakdown, now_t, merge_last=False)
        beta_now = float(self.physics.metabolic_beta)

        n_ppo_steps = len(self.mind.buffer)
        has_pending_event = any(not s.is_silence_beat for s in self.mind.buffer)
        silence_flush_cap = max(16, 4 * self.rl_cfg.online_update_every)
        will_ppo = (
            newly_paused
            or (is_incoming and n_ppo_steps >= self.rl_cfg.online_update_every)
            or ((not is_incoming) and (not has_pending_event) and n_ppo_steps >= self.rl_cfg.online_update_every)
            or n_ppo_steps >= silence_flush_cap
        )
        self.mind.assign_last_reward(-beta_now * total_c, done=newly_paused)
        if will_ppo and n_ppo_steps >= 2:
            ppo_epochs = 3
            self.mind.update_ppo(
                last_h_ctx=self.cached_h_ctx,
                last_scalars=last_scalars,
                epochs=ppo_epochs,
            )
            ppo_mflops = (6.0 * self._n_params_mind * n_ppo_steps * ppo_epochs) / 1e6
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
                "i_time": round(float(est.i_time), 4),
                "i_rel": round(float(est.i_rel), 4),
                "step": int(self.step_count + 1),
            }
        else:
            self.ema_cost = 0.80 * self.ema_cost + 0.20 * total_c

        self.last_mode = "auto_paused" if self.auto_paused else action.mode_name
        self.last_ci_rev = action.ci_peer_to_omi
        self.last_sq = est.sq_survival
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

        metrics = {
            "i_space": round(est.i_space if is_incoming else 0.0, 4),
            "i_time": round(est.i_time, 4),
            "i_silence_log_ratio": round(est.i_silence_log_ratio, 4),
            "i_rel": round(est.i_rel, 4),
            "c_burn": round(total_c, 4),
            "j_net": round(j_net, 4),
            "energy": round(self.energy, 4),
            "energy_max": round(float(self.physics.energy_max), 4),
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
            "mode_probs": action.mode_probs,
            "kl_space": round(est.kl_space, 5),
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
        """Unified incoming turn handler for both user messages and peer portal messages."""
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

            # Snapshot visible context BEFORE appending incoming turn, and pop ephemeral working-memory thought
            recent_ctx = list(self.context[-self.physics.max_context_turns :])
            active_thought = self.ephemeral_thought
            self.ephemeral_thought = ""  # Strictly ephemeral: cleared on every external arrival!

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

            # 1. Exact strictly prequential token-level evaluation: log Q_omi - log P_world BEFORE updating Delta_psi!
            sub_eval = self.router.get()
            ts: TurnScore = sub_eval.score_turn(
                clean_text,
                recent_ctx,
                dt_peer_sec=dt_sec,
                dt_omi_sec=dt_omi,
                node_id=self.node_id,
                thought_text=active_thought,
            )
            self._sync_ctx_dim(sub_eval.hidden_size)
            self.router.record_cost(ts.cost)

            # Exact counterfactual token-level Forward CI when Omi spoke immediately before this reply
            ci_tok = 0.0
            if recent_ctx and recent_ctx[-1].get("sender") == "omi":
                ci_tok = sub_eval.compute_forward_ci(
                    clean_text,
                    recent_ctx,
                    recent_ctx[:-1],
                    dt_peer_sec=dt_sec,
                    dt_omi_sec=dt_omi,
                    node_id=self.node_id,
                )

            prev_h_ctx = self.cached_h_ctx.copy()
            use_interval = (dt_override is None) and (not is_first_live_turn)
            est: SpaceTimeEstimate = self.spacetime.evaluate_arrival(
                prev_h_ctx,
                self.mind.last_mode_onehot,
                dt_sec,
                i_space=ts.i_space,
                world_entropy_cap=ts.world_entropy_cap,
                kl_space=ts.kl_div,
                ci_omi_to_peer=ci_tok,
                peer_id=clean_sender,
                use_interval=use_interval,
            )

            # 2. Strictly causal credit to preceding action a_{k-1} + Speech PG + Variational Bayes Read update!
            pg_mflops = 0.0
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel)

            if self._pending_speech is not None:
                ps_info = self._pending_speech
                self._pending_speech = None
                realized_j = est.i_rel - float(self.physics.metabolic_beta) * float(ps_info["cost"])
                adv_speech = realized_j - float(ps_info["value"])
                pg_res = sub_eval.learn_speak_pg_step(
                    ps_info["text"],
                    ps_info["context"],
                    adv_speech,
                    dt_peer_sec=float(ps_info["dt_peer"]),
                    dt_omi_sec=float(ps_info["dt_omi"]),
                    node_id=self.node_id,
                )
                pg_mflops = float(pg_res.get("mflops", 0.0))

            read_learn = sub_eval.learn_read_step(
                clean_text,
                recent_ctx,
                dt_peer_sec=dt_sec,
                dt_omi_sec=dt_omi,
                node_id=self.node_id,
                steps=1,
            )
            read_mflops = float(read_learn.get("mflops", 0.0))

            # Store lived turn into episodic replay buffer for MODE_CONSOLIDATE
            self._episodic_replay.append(
                {
                    "context": recent_ctx[-8:],
                    "text": clean_text,
                    "dt_peer": dt_sec,
                    "dt_omi": dt_omi,
                    "surprise": float(max(0.0, ts.world_entropy_cap)),
                }
            )
            if len(self._episodic_replay) > 32:
                self._episodic_replay = self._episodic_replay[-32:]

            st_steps = 5
            has_prior_ctx = float(np.linalg.norm(prev_h_ctx)) > 1e-6
            self.spacetime.update_on_arrival(
                prev_h_ctx,
                self.mind.last_mode_onehot,
                dt_sec,
                peer_id=clean_sender,
                steps=st_steps,
                update_residual=has_prior_ctx,
            )
            st_batch = max(1, len(self.spacetime._replay)) if has_prior_ctx else 0
            st_mflops = (6.0 * self._n_params_st * st_batch * st_steps) / 1e6
            lora_learn_cost = 0.0004 * ((read_mflops + pg_mflops) / 1000.0)
            learn_cost_total = self.physics.learn_cost_per_mflop * st_mflops + lora_learn_cost

            self._world_entropies.append(float(ts.world_entropy_cap))
            if len(self._world_entropies) > 24:
                self._world_entropies = self._world_entropies[-24:]

            self.cached_h_ctx = ts.h_ctx.copy()

            # 3. Choose among the 4 action modes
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
                has_thought=bool(self.ephemeral_thought),
            )
            action = self.mind.act(
                self.cached_h_ctx,
                scalars,
                is_silence_beat=False,
                force_mode=force_mode,
            )

            # 4. Execute chosen mode and meter real energy cost c(t)
            c_idle = self.physics.basal_cost_per_sec * dt_since_beat
            c_compute = float(ts.cost.c_scalar) + (self.physics.net_cost_per_msg if is_portal_omi else 0.0)
            c_update = learn_cost_total
            reply_text: str | None = None
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")

            if action.mode == MODE_EXPRESS:
                ctx_before_reply = list(self.context[-self.physics.max_context_turns :])
                omi_text, _h_reply, omi_meta, gen_cost = self._express_outward(
                    dt_peer_sec=dt_sec, dt_omi_sec=dt_omi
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
                    self._pending_speech = {
                        "text": omi_text,
                        "context": ctx_before_reply,
                        "value": float(action.value),
                        "cost": float(c_idle + c_compute + c_update),
                        "dt_peer": dt_sec,
                        "dt_omi": dt_omi,
                    }
            elif action.mode == MODE_CONSOLIDATE:
                c_update += self._run_consolidate(now_t)
                omi_sub_name = "consolidate"
            elif action.mode == MODE_REFLECT:
                c_ref, omi_cost_obj = self._run_reflect(now_t)
                c_compute += c_ref
                omi_sub_name = "reflect"

            breakdown = {
                "idle": c_idle,
                "compute": c_compute,
                "update": c_update,
            }

            # Freeze prequential mixture forecast for this peer's next silence interval
            self.spacetime.begin_interval(self.cached_h_ctx, action.mode_onehot, peer_id=clean_sender)
            owner_ps = self.spacetime._get_peer(self.owner_name)
            with torch.no_grad():
                pis_p, mus_p, sigs_p = self.spacetime.predict_mixture(
                    self.cached_h_ctx, action.mode_onehot, peer_id=self.owner_name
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
    ) -> dict[str, Any]:
        """Autonomous continuous-time heartbeat using cached h_ctx (<0.5ms on quiet silence; zero wasted LLM calls!)."""
        with self._lock:
            if not self.is_active:
                return self.snapshot()

            if dt_beat_override is not None and dt_beat_override > 0:
                self.time_offset_sec += float(dt_beat_override)
            now_t = self.now()
            dt_beat = float(dt_beat_override) if dt_beat_override is not None else max(0.5, now_t - self.last_beat_t)
            self.last_beat_t = now_t

            owner = self.owner_name
            elapsed_owner = max(0.5, now_t - self.peer_last_t.get(owner, 0.0))
            dt_omi = max(0.5, now_t - self.last_omi_speak_t)

            # 1. Exact zero-drift telescoping silence increment for primary human channel
            est = self.spacetime.evaluate_silence(
                self.cached_h_ctx,
                self.mind.last_mode_onehot,
                elapsed_owner,
                peer_id=owner,
                use_interval=True,
            )

            # 2. Strictly causal credit to preceding action + right-censored mixture survival MLE
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel)
            sil_loss = self.spacetime.update_on_silence(
                self.cached_h_ctx, self.mind.last_mode_onehot, elapsed_owner, peer_id=owner
            )
            sil_mflops = (6.0 * self._n_params_st) / 1e6 if sil_loss >= 0.05 else (2.0 * self._n_params_st) / 1e6

            c_basal = self.physics.basal_cost_per_sec * dt_beat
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
                has_thought=bool(self.ephemeral_thought),
            )
            effective_force_mode = force_mode
            if (not allow_spontaneous_express) and effective_force_mode is None:
                effective_force_mode = MODE_SILENCE

            act = self.mind.act(
                self.cached_h_ctx,
                scalars,
                is_silence_beat=True,
                dt_beat=dt_beat,
                force_mode=effective_force_mode,
            )

            c_compute = 0.0
            c_update = self.physics.learn_cost_per_mflop * sil_mflops
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")

            if act.mode == MODE_EXPRESS and allow_spontaneous_express:
                ctx_before_reply = list(self.context[-self.physics.max_context_turns :])
                omi_text, _h_reply, omi_meta, gen_cost = self._express_outward(
                    dt_peer_sec=elapsed_owner, dt_omi_sec=dt_omi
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
                    self._pending_speech = {
                        "text": omi_text,
                        "context": ctx_before_reply,
                        "value": float(act.value),
                        "cost": float(c_speak + c_basal),
                        "dt_peer": elapsed_owner,
                        "dt_omi": dt_omi,
                    }
            elif act.mode == MODE_CONSOLIDATE:
                c_update += self._run_consolidate(now_t)
                omi_sub_name = "consolidate"
            elif act.mode == MODE_REFLECT:
                c_ref, omi_cost_obj = self._run_reflect(now_t)
                c_compute += c_ref
                omi_sub_name = "reflect"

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
            )
            return self.snapshot()

    def _current_silence_hazards(self) -> tuple[float, float, float]:
        """Query exact 3-way continuous-time Poisson hazards (lambda_exp, lambda_con, lambda_ref) in Hz."""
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
            has_thought=bool(self.ephemeral_thought),
        )
        return self.mind.silence_hazard_rates(self.cached_h_ctx, scalars)

    def advance_clock(
        self,
        seconds: float,
        *,
        simulate: bool = True,
        max_express: int | None = None,
    ) -> dict[str, Any]:
        """Exact inhomogeneous Gillespie + log-checkpoint continuous-time fast-forward across all 4 modes."""
        total_sec = max(1.0, float(seconds))
        with self._lock:
            if self.manual_paused:
                return self.snapshot()
            if self.auto_paused:
                self.time_offset_sec += total_sec
                return self.snapshot()
            if not simulate:
                return self.tick_continuous(
                    dt_beat_override=total_sec,
                    force_mode=MODE_SILENCE,
                    allow_spontaneous_express=False,
                )

            sub_tier = self.router.get().tier
            is_fast = (sub_tier == "micro")
            express_cap = int(max_express) if max_express is not None else (6 if is_fast else 2)
            consolidate_cap = 6 if is_fast else 2
            reflect_cap = 4 if is_fast else 1

            checkpoints = (15.0, 60.0, 300.0, 900.0, 3600.0, 21600.0, 86400.0, 259200.0)
            remaining = total_sec
            n_exp = 0
            n_con = 0
            n_ref = 0
            max_iters = 48

            for _ in range(max_iters):
                if remaining <= 1e-3 or not self.is_active:
                    break

                elapsed_owner = max(0.0, self.now() - self.peer_last_t.get(self.owner_name, 0.0))
                lam_exp, lam_con, lam_ref = self._current_silence_hazards()
                le = lam_exp if n_exp < express_cap else 0.0
                lc = lam_con if (n_con < consolidate_cap and bool(self._episodic_replay)) else 0.0
                lr = lam_ref if n_ref < reflect_cap else 0.0
                lam_tot = le + lc + lr

                if lam_tot > 1e-9:
                    u = max(1e-12, float(self._sim_rng.random()))
                    tau_event = -math.log(u) / lam_tot
                else:
                    tau_event = float("inf")

                dt_cp = float("inf")
                for cp in checkpoints:
                    if cp > elapsed_owner + 0.5:
                        dt_cp = cp - elapsed_owner
                        break

                if self.physics.allow_auto_pause and self.physics.basal_cost_per_sec > 0.0:
                    dt_empty = (self.energy / self.physics.basal_cost_per_sec) + 0.05
                else:
                    dt_empty = float("inf")

                dt_step = min(remaining, tau_event, dt_cp, dt_empty)
                if dt_step <= 1e-3:
                    dt_step = min(remaining, 0.25)

                if tau_event <= min(remaining, dt_cp, dt_empty) and lam_tot > 1e-9:
                    r_draw = float(self._sim_rng.random()) * lam_tot
                    if r_draw < le:
                        ev_mode = MODE_EXPRESS
                        n_exp += 1
                    elif r_draw < le + lc:
                        ev_mode = MODE_CONSOLIDATE
                        n_con += 1
                    else:
                        ev_mode = MODE_REFLECT
                        n_ref += 1
                    self.tick_continuous(
                        dt_beat_override=dt_step,
                        force_mode=ev_mode,
                        allow_spontaneous_express=(ev_mode == MODE_EXPRESS),
                    )
                else:
                    self.tick_continuous(
                        dt_beat_override=dt_step,
                        force_mode=MODE_SILENCE,
                        allow_spontaneous_express=False,
                    )
                remaining -= dt_step

            if remaining > 1e-3:
                if self.is_active:
                    self.tick_continuous(
                        dt_beat_override=remaining,
                        force_mode=MODE_SILENCE,
                        allow_spontaneous_express=False,
                    )
                elif self.auto_paused:
                    self.time_offset_sec += remaining
            return self.snapshot()

    def set_substrate(self, name: str) -> dict[str, Any]:
        with self._lock:
            self.router.set_active(name)
            self._sync_ctx_dim(self.router.get().hidden_size)
            self.logger.log("substrate_switch", {"active": self.router.active_name})
            return self.snapshot()

    def configure_api(
        self, *, provider: str, model_id: str, base_url: str = "", api_key: str = "", activate: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            name = self.router.register_api(provider=provider, model_id=model_id, base_url=base_url, api_key=api_key)
            if activate:
                self.router.set_active(name)
                self._sync_ctx_dim(self.router.get().hidden_size)
            return self.snapshot()

    def update_physics(
        self,
        *,
        metabolic_beta: float | None = None,
        world_cadence_rate: float | None = None,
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
            self.last_metrics["beta"] = round(float(self.physics.metabolic_beta), 4)
            return self.snapshot()

    def export_state(self) -> dict[str, Any]:
        """Serialize this Omi's complete lived mind, Delta_psi adapter, phi heads, memory & exact fuel ledger."""
        with self._lock:
            sub = self.router.get()
            return {
                "node_id": self.node_id,
                "owner_name": self.owner_name,
                "substrate_active": self.router.active_name,
                "adapter_state": sub.export_adapter(self.node_id),
                "mind_state": self.mind.export_state(),
                "spacetime_state": self.spacetime.export_state(),
                "cached_h_ctx": self.cached_h_ctx.copy(),
                "ephemeral_thought": self.ephemeral_thought,
                "t_rel_saved": self.now(),
                "manual_paused": self.manual_paused,
                "auto_paused": self.auto_paused,
                "pause_reason": self.pause_reason,
                "last_event_t": self.last_event_t,
                "last_omi_speak_t": self.last_omi_speak_t,
                "last_beat_t": self.last_beat_t,
                "peer_last_t": dict(self.peer_last_t),
                "peer_msg_count": dict(self.peer_msg_count),
                "energy": self.energy,
                "total_energy_granted": self.total_energy_granted,
                "metabolic_beta": self.physics.metabolic_beta,
                "ema_external_mi": self.ema_external_mi,
                "ema_cost": self.ema_cost,
                "consolidate_steps": self.consolidate_steps,
                "reflect_steps": self.reflect_steps,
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
                "episodic_replay": list(self._episodic_replay),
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
        """Restore node adapter, heads, memory, and energy state."""
        if not st:
            return
        with self._lock:
            sub = self.router.get()
            if st.get("adapter_state"):
                sub.load_adapter(self.node_id, st["adapter_state"])
            if st.get("mind_state"):
                self.mind.load_state(st["mind_state"])
            if st.get("spacetime_state"):
                self.spacetime.load_state(st["spacetime_state"])
            if st.get("cached_h_ctx") is not None:
                arr = np.asarray(st["cached_h_ctx"], dtype=np.float32)
                self._sync_ctx_dim(arr.shape[0])
                self.cached_h_ctx = arr.copy()
            self.ephemeral_thought = str(st.get("ephemeral_thought", ""))

            self._start_mono = time.monotonic()
            self.time_offset_sec = float(st.get("t_rel_saved", 0.0))
            self.manual_paused = bool(st.get("manual_paused", False))
            self._pause_mono = self._start_mono if self.manual_paused else None
            self.auto_paused = bool(st.get("auto_paused", False))
            self.pause_reason = str(st.get("pause_reason", ""))
            self.last_event_t = float(st.get("last_event_t", 0.0))
            self.last_omi_speak_t = float(st.get("last_omi_speak_t", -60.0))
            self.last_beat_t = float(st.get("last_beat_t", 0.0))
            self.peer_last_t = {str(k): float(v) for k, v in (st.get("peer_last_t") or {self.owner_name: 0.0}).items()}
            self.peer_msg_count = {str(k): int(v) for k, v in (st.get("peer_msg_count") or {self.owner_name: 0}).items()}

            self.energy = float(st.get("energy", self.physics.energy_init))
            self.total_energy_granted = float(st.get("total_energy_granted", self.energy))
            self.physics.metabolic_beta = float(st.get("metabolic_beta", self.physics.metabolic_beta))
            self.ema_external_mi = float(st.get("ema_external_mi", 0.0))
            self.ema_cost = float(st.get("ema_cost", 0.0))
            self.consolidate_steps = int(st.get("consolidate_steps", 0))
            self.reflect_steps = int(st.get("reflect_steps", 0))
            self.portal_turns = int(st.get("portal_turns", 0))
            self.last_mode = str(st.get("last_mode", "hold_silence"))
            self.last_ci_rev = float(st.get("last_ci_rev", 0.0))
            self.last_sq = float(st.get("last_sq", 1.0))
            self.status = str(st.get("status", "neutral"))
            self.cost_breakdown_cum = {str(k): float(v) for k, v in (st.get("cost_breakdown_cum") or self.cost_breakdown_cum).items()}
            self.cost_breakdown_last = {str(k): float(v) for k, v in (st.get("cost_breakdown_last") or self.cost_breakdown_last).items()}
            self._next_id = int(st.get("next_id", 1))
            self.messages = [ChatMessage.from_dict(m) for m in (st.get("messages") or [])]
            self.context = list(st.get("context") or [])
            self._episodic_replay = list(st.get("episodic_replay") or [])
            self.telemetry = list(st.get("telemetry") or [])
            self.step_count = int(st.get("step_count", 0))
            self.cum_i_rel = float(st.get("cum_i_rel", 0.0))
            self.cum_cost = float(st.get("cum_cost", 0.0))
            self.cum_j = float(st.get("cum_j", 0.0))
            self._world_entropies = [float(x) for x in (st.get("world_entropies") or [])]
            if st.get("last_turn_metrics"):
                self.last_turn_metrics = dict(st["last_turn_metrics"])
            if st.get("last_metrics"):
                self.last_metrics = dict(st["last_metrics"])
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
            curve = self.spacetime.survival_curve(self.cached_h_ctx, self.mind.last_mode_onehot, peer_id=owner)
            if owner_ps.interval_forecast is not None:
                pis_q, mus_q, sigs_q, mu_p, sig_p = owner_ps.interval_forecast
            else:
                with torch.no_grad():
                    pis_t, mus_t, sigs_t = self.spacetime.predict_mixture(
                        self.cached_h_ctx, self.mind.last_mode_onehot, peer_id=owner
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
                "energy": round(self.energy, 4),
                "energy_max": round(float(self.physics.energy_max), 4),
                "energy_pct": round(100.0 * self.energy / max(1e-6, float(self.physics.energy_max)), 1),
                "total_energy_granted": round(self.total_energy_granted, 4),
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
                    "reflect_steps": int(self.reflect_steps),
                    "has_ephemeral_thought": bool(self.ephemeral_thought),
                    "ephemeral_thought": self.ephemeral_thought,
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
                    "reflect_steps": int(self.reflect_steps),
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
