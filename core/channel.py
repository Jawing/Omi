"""Continuous-Time Autonomous Omi Node (OmiChatRoom) — Omi 13.1.

Pure First-Principles Physics:
  (1) Objective:
        J = lim_{T->inf} (1/T) * E[ sum_{j in N(i)} I(A_j ; B_i | W)|_{[0,T]} - beta * integral_0^T c_total(a_t) dt ]
      Steady physical exchange rate beta (Pareto slope dI*/dc: low = expressive/social, high = quiet/thrifty).
  (2) Exact 1:1 Physical Fuel Conservation (ZERO fake I_rel electricity, ZERO beta*c battery bug):
        dE / dt = r_supporter(t) - 1.0 * (c_basal + c_read + c_think + c_speak + c_learn + c_net)
      E(t) <= 0 => Auto-Pause (0.000 W, memory preserved until human grants energy or resets).
      Manual Pause => 0.000 W immediately, clock frozen until resumed.
  (3) Unified Speaker-Tagged Lived Memory (zero artificial privacy firewall; speaker tags preserved).
  (4) Exact Per-Peer sum_j Clocks & Context-Conditioned World Norms (Portal pings never clobber You's timer).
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
from core.mind import MODE_EXPRESS, MODE_SELF_PLAY, MODE_SILENCE, MindAction, OmiChatMind, build_obs_vector
from core.spacetime import SpaceTimeEstimate, SpaceTimeResidualModel, lognormal_survival_scalar
from core.trace import TraceLogger
from substrates.base import MetabolicCost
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
    """Single outward spoken utterance in the clean personal You <-> Omi stream."""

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


class OmiChatRoom:
    """One independent (User, Omi) node with honest 6-term fuel, auto-pause, unified memory & per-peer sum_j."""

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        substrate_cfg: SubstrateConfig | None = None,
        rl_cfg: RLConfig | None = None,
        *,
        node_id: str = "Omi-You",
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

        self.router = router or SubstrateRouter(
            self.substrate_cfg,
            latent_dim=self.physics.latent_dim,
            action_latent_dim=self.physics.action_latent_dim,
        )
        self.logger = TraceLogger(self.physics.log_dir, run_name=self.node_id.lower())

        self._stop_evt = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._init_state()

        if enable_heartbeat:
            self.start_heartbeat()

    def _init_state(self) -> None:
        self.mind = OmiChatMind(self.physics, self.rl_cfg, seed=int(self.rl_cfg.seed))
        self.spacetime = SpaceTimeResidualModel(
            hidden_dim=self.physics.hidden_dim,
            action_feat_dim=self.mind.action_feat_dim,
            latent_dim=self.physics.latent_dim,
            world_cadence_rate=self.physics.world_cadence_rate,
            lr=self.rl_cfg.lr_predictor,
        )
        self.spacetime.default_peer_id = self.owner_name
        self._n_params_mind = sum(p.numel() for p in self.mind.parameters())
        self._n_params_st = sum(p.numel() for p in self.spacetime.parameters())
        self._sim_rng = np.random.default_rng(int(self.rl_cfg.seed) + 7919)

        # Continuous virtual + wall clock with 0-watt manual-pause freezing
        self._start_mono = time.monotonic()
        self.time_offset_sec = 0.0
        self.manual_paused: bool = False
        self._pause_mono: float | None = None

        self.last_event_t = 0.0
        self.last_omi_speak_t = -60.0
        self.last_beat_t = 0.0

        # Independent per-peer arrival clocks, message counts & last embeddings (exact sum_j isolation!)
        self.peer_last_t: dict[str, float] = {self.owner_name: 0.0}
        self.peer_msg_count: dict[str, int] = {self.owner_name: 0}
        self.peer_last_emb: dict[str, np.ndarray] = {
            self.owner_name: np.zeros(self.physics.latent_dim, dtype=np.float32)
        }

        # Honest physical fuel tank (dE = r_supporter - 1.0 * c_total; E=0 => Auto-Pause, memory preserved!)
        self.energy = float(self.physics.energy_init)
        self.total_energy_granted = float(self.physics.energy_init)
        self.auto_paused: bool = False
        self.pause_reason: str = ""
        self.ema_external_mi: float = 0.0
        self.ema_cost: float = 0.0
        self.self_play_steps: int = 0
        self.portal_turns: int = 0
        self.last_mode: str = "hold_silence"
        self.last_ci_rev: float = 0.0
        self.last_sq: float = 1.0
        self.status: str = "neutral"  # "neutral" | "coherent" | "drifting" | "paused" | "auto_paused"

        # Complete 6-term cumulative & last-step physical energy breakdown
        self.cost_breakdown_cum: dict[str, float] = {
            "basal": 0.0,
            "read": 0.0,
            "think": 0.0,
            "speak": 0.0,
            "learn": 0.0,
            "net": 0.0,
        }
        self.cost_breakdown_last: dict[str, float] = dict(self.cost_breakdown_cum)

        self._next_id = 1
        self.messages: list[ChatMessage] = []  # Clean personal You <-> Omi visual stream
        self.context: list[dict[str, Any]] = []  # ONE unified speaker-tagged lived memory stream
        self.telemetry: list[dict[str, Any]] = []

        self.step_count = 0
        self.cum_i_rel = 0.0
        self.cum_cost = 0.0
        self.cum_j = 0.0
        self.distill_updates = 0
        self.last_distill_err = 0.0
        self.last_omi_emb = np.zeros(self.physics.latent_dim, dtype=np.float32)
        self.last_omi_z = np.zeros(self.physics.action_latent_dim, dtype=np.float32)
        self.last_cost = MetabolicCost(substrate=self.router.active_name)
        self._world_entropies: list[float] = []

        self.spacetime.begin_interval(
            self.mind.h, self.mind.last_action_feat, self.peer_last_emb[self.owner_name], peer_id=self.owner_name
        )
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
            "express_rate_hz": round(float(self.physics.world_cadence_rate), 5),
            "ci_omi_to_peer": 0.0,
            "ci_peer_to_omi": 0.0,
            "mode": "hold_silence",
            "mode_probs": [0.84, 0.08, 0.08],
            "z_act": [0.0] * self.physics.action_latent_dim,
            "cost_breakdown": dict(self.cost_breakdown_last),
        }

    @property
    def is_active(self) -> bool:
        """True iff this Omi is neither manually paused nor auto-paused at E = 0."""
        return (not self.manual_paused) and (not self.auto_paused)

    @property
    def last_peer_emb(self) -> np.ndarray:
        return self.peer_last_emb[self.owner_name]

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
        """Exact elapsed silence since peer j last spoke (independent per peer; never reset by other peers!)."""
        pid = peer_id or self.owner_name
        last_t = self.peer_last_t.get(pid, 0.0)
        return max(0.0, self.now() - last_t)

    def _burn_fuel(self, breakdown: dict[str, float], now_t: float, *, merge_last: bool = False) -> tuple[float, bool]:
        """Exact 1:1 physical fuel conservation: dE = -1.0 * (basal + read + think + speak + learn + net).

        When the fuel tank reaches E = 0, compute halts instantaneously at auto-pause — Omi never
        burns more energy than physically existed in its tank (exact conservation of energy).
        """
        raw: dict[str, float] = {
            k: max(0.0, float(breakdown.get(k, 0.0)))
            for k in ("basal", "read", "think", "speak", "learn", "net")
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
        """Explicit user reset / fresh neutral birth (true wipe)."""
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

    def _run_internal_rehearsal(self, now_t: float, peer_id: str) -> float:
        """Genuine internal mental rehearsal: burns c_think, mints strictly 0.0 external I_rel."""
        self.self_play_steps += 1
        prev_e = self.peer_last_emb.get(peer_id, self.peer_last_emb[self.owner_name])
        with torch.no_grad():
            mu_s, _, mu_t, _ = self.spacetime.predict_params(
                self.mind.h, self.mind.last_action_feat, prev_emb=prev_e, peer_id=peer_id
            )
            synth_emb = mu_s.cpu().numpy()
            synth_dt = float(min(3600.0, max(1.0, math.exp(float(mu_t.item())))))
        obs_sim = build_obs_vector(
            synth_emb,
            synth_dt,
            is_peer_msg=False,
            is_omi_msg=True,
            is_silence_beat=False,
            is_portal_omi=False,
            last_i_space=0.0,
            last_i_time=0.0,
            last_c_burn=self.physics.self_play_cost,
            last_sq=self.last_sq,
            energy_norm=self.energy / max(1e-6, self.physics.energy_max),
            dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
            latent_dim=self.physics.latent_dim,
        )
        self.mind.rehearse_internal(obs_sim, blend=0.22)
        mflops = (2.0 * self._n_params_mind) / 1e6
        return float(self.physics.self_play_cost + self.physics.learn_cost_per_mflop * mflops)

    def _express_outward(
        self,
        action_z: np.ndarray,
        action_feat: torch.Tensor,
        *,
        peer_id: str,
    ) -> tuple[str, dict[str, Any], MetabolicCost]:
        sub_gen = self.router.get()
        use_ctx = self.context[-self.physics.max_context_turns :]
        prev_e = self.peer_last_emb.get(peer_id, self.peer_last_emb[self.owner_name])
        scorer = (
            (lambda _txt, c_emb: self.spacetime.score_candidate_emb(self.mind.h, action_feat, c_emb, prev_emb=prev_e, peer_id=peer_id))
            if sub_gen.tier == "blackbox"
            else None
        )
        try:
            omi_text, omi_emb, gen_meta, gen_cost = sub_gen.generate(
                use_ctx,
                action_z,
                max_new_tokens=self.substrate_cfg.max_new_tokens,
                scorer_fn=scorer,
                node_id=self.node_id,
            )
            self.last_omi_emb = omi_emb
            self.last_omi_z = action_z.copy()
            self.router.record_cost(gen_cost)
            return omi_text, {**gen_meta, "substrate": sub_gen.name, "tier": sub_gen.tier}, gen_cost
        except Exception as exc:
            fallback = self.router.get("micro")
            omi_text, omi_emb, gen_meta, gen_cost = fallback.generate(use_ctx, action_z, node_id=self.node_id)
            self.last_omi_emb = omi_emb
            self.last_omi_z = action_z.copy()
            self.router.record_cost(gen_cost)
            return omi_text, {**gen_meta, "substrate": fallback.name, "fallback_reason": str(exc)[:120]}, gen_cost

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
    ) -> dict[str, Any]:
        """Single unified step finalizer: exact 6-term fuel burn + exact PPO fuel metering + telemetry."""
        total_c, newly_paused = self._burn_fuel(breakdown, now_t, merge_last=False)
        beta_now = float(self.physics.metabolic_beta)

        # Brand-new action a_k receives ONLY its realized metabolic cost -beta * c_total (strictly causal!)
        n_ppo_steps = len(self.mind.buffer)
        will_ppo = n_ppo_steps >= self.rl_cfg.online_update_every or newly_paused
        self.mind.assign_last_reward(-beta_now * total_c, done=newly_paused)
        if will_ppo and n_ppo_steps >= 2:
            ppo_epochs = 3
            self.mind.update_ppo(epochs=ppo_epochs)
            ppo_mflops = (6.0 * self._n_params_mind * n_ppo_steps * ppo_epochs) / 1e6
            ppo_raw = self.physics.learn_cost_per_mflop * ppo_mflops
            if ppo_raw > 0.0:
                ppo_burned, ppo_paused = self._burn_fuel({"learn": ppo_raw}, self.now(), merge_last=True)
                total_c += ppo_burned
                newly_paused = newly_paused or ppo_paused

        # Compute J_net AFTER all real fuel (including PPO plasticity) is accounted for!
        j_net = est.i_rel - beta_now * total_c

        if is_incoming:
            self.ema_external_mi = 0.72 * self.ema_external_mi + 0.28 * est.i_rel
            self.ema_cost = 0.75 * self.ema_cost + 0.25 * total_c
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
            "z_act": [round(float(v), 4) for v in action.z_act.tolist()],
            "cost_breakdown": dict(self.cost_breakdown_last),
        }
        self.last_metrics = metrics
        self._record_telemetry(self.now(), metrics["mode"], metrics)
        return metrics

    def _process_incoming(
        self,
        sender: str,
        text: str,
        *,
        is_portal_omi: bool,
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        """Unified strictly causal processing for both private You <-> Omi messages and Friend-Circle Portal messages."""
        clean_text = (text or "").strip()
        if not clean_text:
            return None, self.snapshot()

        clean_sender = (sender or self.owner_name).strip() or self.owner_name

        with self._lock:
            if not self.is_active:
                return None, self.snapshot()

            now_t = self.now()
            dt_since_beat = max(0.25, now_t - self.last_beat_t)
            prev_t_peer = self.peer_last_t.get(clean_sender, 0.0)
            is_first_live_turn = (dt_override is None) and (self.peer_msg_count.get(clean_sender, 0) == 0)

            if dt_override is not None:
                dt_sec = max(0.25, float(dt_override))
                if dt_override > 0:
                    advance = max(0.0, dt_override - max(0.0, now_t - prev_t_peer))
                    self.time_offset_sec += advance
                    now_t = self.now()
                    dt_since_beat = float(dt_override)
            elif is_first_live_turn:
                # Turn 1 has no prior inter-message gap yet — use neutral prior cadence so page-load delay never distorts E[dt]!
                dt_sec = 1.0 / max(1e-4, float(self.physics.world_cadence_rate))
            else:
                dt_sec = max(0.25, now_t - prev_t_peer)

            recent_ctx = list(self.context[-self.physics.max_context_turns :])
            if is_portal_omi:
                self._append_unified_context(clean_sender, clean_text, now_t)
                self.portal_turns += 1
            else:
                dt_visual = max(0.25, now_t - self.last_event_t) if self.messages else 0.0
                peer_msg = ChatMessage(
                    id=self._next_id,
                    kind="peer",
                    sender=clean_sender,
                    text=clean_text,
                    t_rel=now_t,
                    dt_prev=float(dt_override) if dt_override is not None else dt_visual,
                    substrate=self.router.active_name,
                )
                self._next_id += 1
                self._append_personal_message(peer_msg)

            # Update ONLY this peer's clock & count (never clobbering other peers!)
            self.peer_last_t[clean_sender] = now_t
            self.peer_msg_count[clean_sender] = self.peer_msg_count.get(clean_sender, 0) + 1
            self.last_event_t = now_t
            self.last_beat_t = now_t

            # 1. Read cost (c_read): World Norm logprob + semantic embedding
            sub_eval = self.router.get()
            world_lp, emb_obs, eval_cost = sub_eval.world_log_prob(clean_text, recent_ctx)
            self.router.record_cost(eval_cost)

            prev_peer_emb = self.peer_last_emb.get(
                clean_sender, np.zeros(self.physics.latent_dim, dtype=np.float32)
            ).copy()
            use_interval = (dt_override is None) and (not is_first_live_turn)
            est: SpaceTimeEstimate = self.spacetime.evaluate_arrival(
                self.mind.h,
                self.mind.last_action_feat,
                emb_obs,
                dt_sec,
                world_lp,
                peer_id=clean_sender,
                prev_emb=prev_peer_emb,
                use_interval=use_interval,
            )

            # 2. Strictly causal credit to preceding action a_{k-1} + online learning (exact FLOPs metered!)
            distill_mflops = 0.0
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel)
                prev_j = est.i_rel - self.physics.metabolic_beta * float(self.last_cost.c_scalar)
                if prev_j > 0.05 and float(np.linalg.norm(self.last_omi_z)) > 1e-3:
                    # Distill ONLY into the active substrate's matching embedding space, isolated per node_id!
                    err = sub_eval.distill_step(self.last_omi_z, emb_obs, lr=0.02, node_id=self.node_id)
                    if err > 0.0:
                        self.distill_updates += 1
                        self.last_distill_err = err
                        distill_mflops = 0.05

            st_steps = 5
            self.spacetime.update_on_arrival(
                self.mind.h,
                self.mind.last_action_feat,
                emb_obs,
                dt_sec,
                peer_id=clean_sender,
                prev_emb=prev_peer_emb,
                steps=st_steps,
            )
            st_batch = max(1, len(self.spacetime._replay))
            learn_mflops = (6.0 * self._n_params_st * st_batch * st_steps) / 1e6 + distill_mflops

            self._world_entropies.append(float(est.world_entropy_cap))
            if len(self._world_entropies) > 24:
                self._world_entropies = self._world_entropies[-24:]
            self.peer_last_emb[clean_sender] = emb_obs.copy()

            # 3. Observe new incoming turn & sample brand-new action a_k
            obs_vec = build_obs_vector(
                emb_obs,
                dt_sec,
                is_peer_msg=(not is_portal_omi),
                is_omi_msg=False,
                is_silence_beat=False,
                is_portal_omi=is_portal_omi,
                last_i_space=est.i_space,
                last_i_time=est.i_time,
                last_c_burn=float(eval_cost.c_scalar),
                last_sq=est.sq_survival,
                energy_norm=self.energy / max(1e-6, self.physics.energy_max),
                dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                latent_dim=self.physics.latent_dim,
            )
            action = self.mind.act(
                obs_vec,
                null_sem=self.spacetime.peer_sem_mean(clean_sender).cpu().numpy(),
                is_silence_beat=False,
                force_mode=force_mode,
            )

            # 4. Execute chosen action & tally all 6 physical cost terms
            c_basal = self.physics.basal_cost_per_sec * dt_since_beat
            c_read = float(eval_cost.c_scalar)
            c_think = 0.0
            c_speak = 0.0
            c_net = self.physics.net_cost_per_msg if is_portal_omi else 0.0
            reply_text: str | None = None
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")

            if action.mode == MODE_EXPRESS:
                omi_text, omi_meta, gen_cost = self._express_outward(
                    action.z_act, action.action_feat, peer_id=clean_sender
                )
                reply_text = omi_text
                c_speak = float(gen_cost.c_scalar)
                if is_portal_omi:
                    c_net += self.physics.net_cost_per_msg
                omi_sub_name = gen_cost.substrate
                omi_cost_obj = gen_cost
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
            elif action.mode == MODE_SELF_PLAY:
                c_think = self._run_internal_rehearsal(now_t, clean_sender)
                omi_sub_name = "internal_rehearsal"

            breakdown = {
                "basal": c_basal,
                "read": c_read,
                "think": c_think,
                "speak": c_speak,
                "learn": self.physics.learn_cost_per_mflop * learn_mflops,
                "net": c_net,
            }

            # Snapshot frozen prequential forecast for this peer's next silence interval
            self.spacetime.begin_interval(
                self.mind.h, action.action_feat, self.peer_last_emb[clean_sender], peer_id=clean_sender
            )
            owner_ps = self.spacetime._get_peer(self.owner_name)
            with torch.no_grad():
                _, _, mu_t_post, sig_t_post = self.spacetime.predict_params(
                    self.mind.h, action.action_feat, prev_emb=self.peer_last_emb[self.owner_name], peer_id=self.owner_name
                )
                mu_post_f = float(mu_t_post.item())
                sig_post_f = float(sig_t_post.item())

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
        """Process a direct message from this Omi's human owner ('You')."""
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
        """Process a Friend-Circle Portal message into this Omi's unified lived memory & per-peer sum_j channel."""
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
        """Autonomous continuous-time heartbeat: exact point-process hazard, zero-drift silence & honest 6-term burn."""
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
            owner_emb = self.peer_last_emb[owner]

            # 1. Exact zero-drift telescoping silence increment for primary human channel
            est = self.spacetime.evaluate_silence(
                self.mind.h,
                self.mind.last_action_feat,
                elapsed_owner,
                peer_id=owner,
                prev_emb=owner_emb,
                use_interval=True,
            )

            # 2. Strictly causal credit to preceding action a_{k-1} + right-censored survival MLE
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel)
            sil_loss = self.spacetime.update_on_silence(
                self.mind.h, self.mind.last_action_feat, elapsed_owner, prev_emb=owner_emb, peer_id=owner
            )
            sil_mflops = (6.0 * self._n_params_st) / 1e6 if sil_loss >= 0.05 else (2.0 * self._n_params_st) / 1e6

            c_basal = self.physics.basal_cost_per_sec * dt_beat
            obs = build_obs_vector(
                np.zeros(self.physics.latent_dim, dtype=np.float32),
                elapsed_owner,
                is_peer_msg=False,
                is_omi_msg=False,
                is_silence_beat=True,
                is_portal_omi=False,
                last_i_space=0.0,
                last_i_time=est.i_time,
                last_c_burn=c_basal,
                last_sq=est.sq_survival,
                energy_norm=self.energy / max(1e-6, self.physics.energy_max),
                dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                latent_dim=self.physics.latent_dim,
            )
            effective_force_mode = force_mode
            if (not allow_spontaneous_express) and effective_force_mode is None:
                effective_force_mode = MODE_SILENCE
            act = self.mind.act(
                obs,
                null_sem=self.spacetime.peer_sem_mean(owner).cpu().numpy(),
                is_silence_beat=True,
                dt_beat=dt_beat,
                force_mode=effective_force_mode,
            )

            c_think = 0.0
            c_speak = 0.0
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")

            if act.mode == MODE_EXPRESS and allow_spontaneous_express:
                omi_text, omi_meta, gen_cost = self._express_outward(act.z_act, act.action_feat, peer_id=owner)
                c_speak = float(gen_cost.c_scalar)
                omi_sub_name = gen_cost.substrate
                omi_cost_obj = gen_cost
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
            elif act.mode == MODE_SELF_PLAY:
                c_think = self._run_internal_rehearsal(now_t, owner)
                omi_sub_name = "internal_rehearsal"

            breakdown = {
                "basal": c_basal,
                "read": 0.0,
                "think": c_think,
                "speak": c_speak,
                "learn": self.physics.learn_cost_per_mflop * sil_mflops,
                "net": 0.0,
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
            )
            return self.snapshot()

    def _current_silence_hazards(self) -> tuple[float, float]:
        """Query Omi's current continuous-time hazard intensities (lambda_exp, lambda_sp) in Hz."""
        now_t = self.now()
        owner = self.owner_name
        elapsed_owner = max(0.5, now_t - self.peer_last_t.get(owner, 0.0))
        obs = build_obs_vector(
            np.zeros(self.physics.latent_dim, dtype=np.float32),
            elapsed_owner,
            is_peer_msg=False,
            is_omi_msg=False,
            is_silence_beat=True,
            is_portal_omi=False,
            last_i_space=0.0,
            last_i_time=float(self.last_metrics.get("i_time", 0.0)),
            last_c_burn=float(self.last_metrics.get("c_burn", 0.0)),
            last_sq=float(self.last_sq),
            energy_norm=self.energy / max(1e-6, self.physics.energy_max),
            dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
            latent_dim=self.physics.latent_dim,
        )
        return self.mind.silence_hazard_rates(obs)

    def advance_clock(
        self,
        seconds: float,
        *,
        simulate: bool = True,
        max_express: int | None = None,
    ) -> dict[str, Any]:
        """Exact inhomogeneous Gillespie + log-checkpoint continuous-time fast-forward simulation.

        Draws real next-event wait times tau ~ Exp(lambda_exp + lambda_sp) alongside logarithmic silence
        checkpoints and exact fuel-empty horizon E / P_basal:
          - Emits genuine spontaneous Omi messages (shown in chat with exact time dividers!) & internal thinking.
          - Runs real online PPO & survival MLE updates so Omi organically quiets down during long silence.
          - Auto-pauses cleanly at the exact instant E hits 0.000 (then glides remaining world time at 0.000 W).
          - Manual Pause stays completely frozen (0.000 W, clock untouched).
        """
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
            express_cap = (
                int(max_express)
                if max_express is not None
                else (6 if sub_tier == "micro" else 2)
            )
            checkpoints = (15.0, 60.0, 300.0, 900.0, 3600.0, 21600.0, 86400.0, 259200.0)
            remaining = total_sec
            express_emitted = 0
            max_iters = 48

            for _ in range(max_iters):
                if remaining <= 1e-3 or not self.is_active:
                    break

                elapsed_owner = max(0.0, self.now() - self.peer_last_t.get(self.owner_name, 0.0))
                lam_exp, lam_sp = self._current_silence_hazards()
                lam_exp_eff = lam_exp if express_emitted < express_cap else 0.0
                lam_tot = lam_exp_eff + lam_sp

                if lam_tot > 1e-9:
                    u = max(1e-12, float(self._sim_rng.random()))
                    tau_event = -math.log(u) / lam_tot
                else:
                    tau_event = float("inf")

                # Next logarithmic silence checkpoint so h(t) & S_Q(t) track hours/days smoothly
                dt_cp = float("inf")
                for cp in checkpoints:
                    if cp > elapsed_owner + 0.5:
                        dt_cp = cp - elapsed_owner
                        break

                # Exact fuel-empty horizon under basal metabolism
                if self.physics.allow_auto_pause and self.physics.basal_cost_per_sec > 0.0:
                    dt_empty = (self.energy / self.physics.basal_cost_per_sec) + 0.05
                else:
                    dt_empty = float("inf")

                dt_step = min(remaining, tau_event, dt_cp, dt_empty)
                if dt_step <= 1e-3:
                    dt_step = min(remaining, 0.25)

                if tau_event <= min(remaining, dt_cp, dt_empty) and lam_tot > 1e-9:
                    p_exp = lam_exp_eff / lam_tot
                    ev_mode = MODE_EXPRESS if float(self._sim_rng.random()) < p_exp else MODE_SELF_PLAY
                    self.tick_continuous(
                        dt_beat_override=dt_step,
                        force_mode=ev_mode,
                        allow_spontaneous_express=(ev_mode == MODE_EXPRESS),
                    )
                    if ev_mode == MODE_EXPRESS:
                        express_emitted += 1
                else:
                    self.tick_continuous(
                        dt_beat_override=dt_step,
                        force_mode=MODE_SILENCE,
                        allow_spontaneous_express=False,
                    )
                remaining -= dt_step

            # Finish any leftover time (e.g. after auto-pausing at E = 0 -> 0.000 W world glide, or if max_iters hit)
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
            self.logger.log("substrate_switch", {"active": self.router.active_name})
            return self.snapshot()

    def configure_api(
        self, *, provider: str, model_id: str, base_url: str = "", api_key: str = "", activate: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            name = self.router.register_api(provider=provider, model_id=model_id, base_url=base_url, api_key=api_key)
            if activate:
                self.router.set_active(name)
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

    def node_summary(self) -> dict[str, Any]:
        """Compact live status summary for the Social Network of Omi Portal."""
        with self._lock:
            return {
                "node_id": self.node_id,
                "owner": self.owner_name,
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
            owner_emb = self.peer_last_emb[owner]
            owner_ps = self.spacetime._get_peer(owner)
            curve = self.spacetime.survival_curve(
                self.mind.h, self.mind.last_action_feat, prev_emb=owner_emb, peer_id=owner
            )
            if owner_ps.interval_forecast is not None:
                mu_f, sig_f, mu_p, sig_p = owner_ps.interval_forecast
            else:
                with torch.no_grad():
                    _, _, mu_t, sig_t = self.spacetime.predict_params(
                        self.mind.h, self.mind.last_action_feat, prev_emb=owner_emb, peer_id=owner
                    )
                    mu_f = float(mu_t.item())
                    sig_f = float(sig_t.item())
                mu_p = float(owner_ps.pub_mu_t)
                sig_p = float(owner_ps.pub_sigma_t)

            t_q = max(1.0, elapsed_owner)
            live_sq_val = lognormal_survival_scalar(t_q, mu_f, sig_f)
            live_sp_val = lognormal_survival_scalar(t_q, mu_p, sig_p)
            mean_h_world = float(np.mean(self._world_entropies)) if self._world_entropies else 0.0

            return {
                "app": "Omi Chat",
                "version": "13.1.0",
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
                "metrics": dict(self.last_metrics),
                "cost_breakdown_cum": {k: round(v, 5) for k, v in self.cost_breakdown_cum.items()},
                "cost_breakdown_last": dict(self.cost_breakdown_last),
                "totals": {
                    "cum_i_rel": round(self.cum_i_rel, 4),
                    "cum_cost": round(self.cum_cost, 4),
                    "cum_j": round(self.cum_j, 4),
                    "mean_j": round(self.cum_j / max(1, self.step_count), 4),
                    "distill_updates": self.distill_updates,
                    "last_distill_err": round(self.last_distill_err, 4),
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
