"""Continuous-Time Autonomous Mortal Omi Node (OmiChatRoom) — Omi 13.0.

Pure First-Principles Physics:
  (1) Objective:
        J = lim_{T->inf} (1/T) * E[ sum_{j in N(i)} I(A_j ; B_i | W)|_{[0,T]} - beta * integral_0^T c_total(a_t) dt ]
      Steady physical exchange rate beta (Pareto slope dI*/dc: low = expressive/social, high = quiet/thrifty).
  (2) Honest Physical Fuel Tank (ZERO fake I_rel electricity, ZERO beta*c battery bug!):
        dE / dt = r_supporter(t) - 1.0 * (c_basal + c_read + c_think + c_speak + c_learn + c_net)
      E(t) <= 0 => Auto-Pause (0 watts, memory preserved until human grants energy or resets).
      Manual Pause => 0.000 watts immediately, clock frozen until resumed.
  (3) Unified Speaker-Tagged Lived Memory (ZERO artificial context vs. portal_context safety firewall).
  (4) Exact Per-Peer sum_j Clocks & Context-Conditioned World Norms:
      Portal exchanges with friends NEVER overwrite or reset your personal silence timer or rhythm.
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
from core.mind import MODE_EXPRESS, MODE_NAMES, MODE_SELF_PLAY, MODE_SILENCE, OmiChatMind, build_obs_vector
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
    """One independent (User, Omi) node with honest 6-term physical fuel, auto-pause, unified memory & per-peer sum_j."""

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        substrate_cfg: SubstrateConfig | None = None,
        rl_cfg: RLConfig | None = None,
        *,
        node_id: str = "Omi-You",
        owner_name: str = "You",
        router: SubstrateRouter | None = None,
        auto_route_substrate: bool = False,
        enable_heartbeat: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.node_id = str(node_id)
        self.owner_name = str(owner_name)
        self.physics = copy.deepcopy(physics) if physics is not None else ChatPhysicsConfig()
        self.substrate_cfg = copy.deepcopy(substrate_cfg) if substrate_cfg is not None else SubstrateConfig()
        self.rl_cfg = copy.deepcopy(rl_cfg) if rl_cfg is not None else RLConfig()
        self.auto_route_substrate = bool(auto_route_substrate)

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
        n_subs = max(1, len(self.router.substrates))
        self.mind = OmiChatMind(self.physics, self.rl_cfg, n_substrates=n_subs, seed=int(self.rl_cfg.seed))
        self.spacetime = SpaceTimeResidualModel(
            hidden_dim=self.physics.hidden_dim,
            action_feat_dim=self.mind.action_feat_dim,
            latent_dim=self.physics.latent_dim,
            world_cadence_rate=self.physics.world_cadence_rate,
            lr=self.rl_cfg.lr_predictor,
        )
        self.spacetime.default_peer_id = self.owner_name

        # Continuous virtual + wall clock with clean manual-pause freezing (0 watts, 0 time drift when manually paused!)
        self._start_mono = time.monotonic()
        self.time_offset_sec = 0.0
        self.manual_paused: bool = False
        self._pause_mono: float | None = None

        self.last_event_t = 0.0
        self.last_omi_speak_t = -60.0
        self.last_beat_t = 0.0

        # Independent per-peer arrival clocks & last embeddings (exact sum_j isolation!)
        self.peer_last_t: dict[str, float] = {self.owner_name: 0.0}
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

        # Complete 6-term cumulative & last-step energy breakdown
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
        # Clean personal You <-> Omi visual stream
        self.messages: list[ChatMessage] = []
        # ONE unified speaker-tagged lived memory stream (ZERO artificial context vs. portal_context firewall!)
        self.context: list[dict[str, Any]] = []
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
        """Exact elapsed silence since peer j last spoke (independent per peer; NEVER reset by Omi or other peers!)."""
        pid = peer_id or self.owner_name
        last_t = self.peer_last_t.get(pid, 0.0)
        return max(0.0, self.now() - last_t)

    def _burn_fuel(self, breakdown: dict[str, float], now_t: float) -> tuple[float, bool]:
        """Exact 1:1 physical fuel conservation: dE = -1.0 * (basal + read + think + speak + learn + net).

        ZERO fake I_rel calories! ZERO beta*c battery bug!
        When the fuel tank reaches E = 0, compute halts instantaneously at auto-pause — Omi never
        burns more energy than physically existed in its tank (exact conservation of energy).
        Returns (c_burned, newly_auto_paused).
        """
        raw: dict[str, float] = {
            k: max(0.0, float(breakdown.get(k, 0.0)))
            for k in ("basal", "read", "think", "speak", "learn", "net")
        }
        c_raw = sum(raw.values())

        if self.manual_paused or self.auto_paused:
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
                self.energy = float(min(float(self.physics.energy_max), self.energy + add))
                self.total_energy_granted += add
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
                self.logger.log("grant_energy", {"node_id": self.node_id, "amount": round(add, 4), "energy": round(self.energy, 4)})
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

    def _pick_substrate_name(self, sub_idx: int) -> str:
        if not self.auto_route_substrate:
            return self.router.active_name
        candidates = ["micro", "hf_instruct"]
        if self.router.active_name not in candidates:
            candidates.append(self.router.active_name)
        return candidates[int(sub_idx) % len(candidates)]

    def _append_unified_context(self, sender: str, text: str, t_rel: float) -> None:
        """Append to ONE unified speaker-tagged lived memory stream (no artificial privacy firewall!)."""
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
        t0 = time.perf_counter()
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
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return float(self.physics.self_play_cost + self.physics.learn_cost_per_ms * dt_ms)

    def _express_outward(
        self,
        action_z: np.ndarray,
        sub_idx: int,
        action_feat: torch.Tensor,
        *,
        peer_id: str,
    ) -> tuple[str, dict[str, Any], MetabolicCost]:
        chosen_name = self._pick_substrate_name(sub_idx)
        sub_gen = self.router.get(chosen_name)
        # ONE unified lived memory stream — Omi genuinely carries shared understanding onto your Friend Circle!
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
            )
            self.last_omi_emb = omi_emb
            self.last_omi_z = action_z.copy()
            self.router.record_cost(gen_cost)
            return omi_text, {**gen_meta, "substrate": sub_gen.name, "tier": sub_gen.tier}, gen_cost
        except Exception as exc:
            fallback = self.router.get("micro")
            omi_text, omi_emb, gen_meta, gen_cost = fallback.generate(use_ctx, action_z)
            self.last_omi_emb = omi_emb
            self.last_omi_z = action_z.copy()
            self.router.record_cost(gen_cost)
            return omi_text, {**gen_meta, "substrate": fallback.name, "fallback_reason": str(exc)[:120]}, gen_cost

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
            # If manually paused or auto-paused (E == 0), zero compute & zero response!
            if not self.is_active:
                return None, self.snapshot()

            now_t = self.now()
            dt_since_beat = max(0.25, now_t - self.last_beat_t)
            prev_t_peer = self.peer_last_t.get(clean_sender, 0.0)
            dt_sec = float(dt_override) if dt_override is not None else max(0.25, now_t - prev_t_peer)
            if dt_override is not None and dt_override > 0:
                advance = max(0.0, dt_override - max(0.0, now_t - prev_t_peer))
                self.time_offset_sec += advance
                now_t = self.now()
                dt_since_beat = float(dt_override)

            # Snapshot unified context prior to appending this incoming turn
            recent_ctx = list(self.context[-self.physics.max_context_turns :])
            if is_portal_omi:
                self._append_unified_context(clean_sender, clean_text, now_t)
                self.portal_turns += 1
            else:
                peer_msg = ChatMessage(
                    id=self._next_id,
                    kind="peer",
                    sender=clean_sender,
                    text=clean_text,
                    t_rel=now_t,
                    dt_prev=dt_sec,
                    substrate=self.router.active_name,
                )
                self._next_id += 1
                self._append_personal_message(peer_msg)

            # Update ONLY this specific peer's arrival clock (never clobbering other peers!)
            self.peer_last_t[clean_sender] = now_t
            self.last_event_t = now_t
            self.last_beat_t = now_t

            # 1. Read cost (c_read): World Norm logprob + semantic embedding
            sub_eval = self.router.get()
            world_lp, emb_obs, eval_cost = sub_eval.world_log_prob(clean_text, recent_ctx)
            self.router.record_cost(eval_cost)

            prev_peer_emb = self.peer_last_emb.get(
                clean_sender, np.zeros(self.physics.latent_dim, dtype=np.float32)
            ).copy()
            use_interval = dt_override is None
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

            # 2. Strictly causal credit to preceding action a_{k-1} + online learning (metered into c_learn!)
            t_learn0 = time.perf_counter()
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel)
                prev_j = est.i_rel - self.physics.metabolic_beta * float(self.last_cost.c_scalar)
                if prev_j > 0.05 and float(np.linalg.norm(self.last_omi_z)) > 1e-3:
                    for local_name in ("hf_instruct", "micro"):
                        if local_name in self.router.substrates:
                            err = self.router.substrates[local_name].distill_step(self.last_omi_z, emb_obs, lr=0.02)
                            if err > 0.0:
                                self.distill_updates += 1
                                self.last_distill_err = err

            self.spacetime.update_on_arrival(
                self.mind.h,
                self.mind.last_action_feat,
                emb_obs,
                dt_sec,
                peer_id=clean_sender,
                prev_emb=prev_peer_emb,
                steps=5,
            )
            learn_ms = (time.perf_counter() - t_learn0) * 1000.0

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
                route_substrate=self.auto_route_substrate,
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
                    action.z_act, action.substrate_idx, action.action_feat, peer_id=clean_sender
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

            # Optional PPO step (also metered into c_learn!)
            will_ppo = len(self.mind.buffer) >= self.rl_cfg.online_update_every
            c_learn = self.physics.learn_cost_per_ms * learn_ms

            breakdown = {
                "basal": c_basal,
                "read": c_read,
                "think": c_think,
                "speak": c_speak,
                "learn": c_learn,
                "net": c_net,
            }
            total_c, newly_paused = self._burn_fuel(breakdown, self.now())

            beta_now = float(self.physics.metabolic_beta)
            j_net = est.i_rel - beta_now * total_c

            # Brand-new action a_k receives ONLY its immediate metabolic cost -beta * c_total!
            self.mind.assign_last_reward(-beta_now * total_c, done=newly_paused)
            if will_ppo or newly_paused:
                t_ppo0 = time.perf_counter()
                self.mind.update_ppo(epochs=3)
                ppo_c = self.physics.learn_cost_per_ms * ((time.perf_counter() - t_ppo0) * 1000.0)
                if ppo_c > 0.0 and self.is_active:
                    self.cost_breakdown_last["learn"] = round(self.cost_breakdown_last["learn"] + ppo_c, 5)
                    self.cost_breakdown_cum["learn"] += ppo_c
                    self.energy = float(max(0.0, self.energy - ppo_c))
                    total_c += ppo_c

            # Snapshot frozen prequential forecast for this peer's next silence interval
            self.spacetime.begin_interval(
                self.mind.h, action.action_feat, self.peer_last_emb[clean_sender], peer_id=clean_sender
            )

            self.ema_external_mi = 0.72 * self.ema_external_mi + 0.28 * est.i_rel
            self.ema_cost = 0.75 * self.ema_cost + 0.25 * total_c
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

            # Read primary owner's curve stats for clean dashboard continuity
            owner_ps = self.spacetime._get_peer(self.owner_name)
            with torch.no_grad():
                _, _, mu_t_post, sig_t_post = self.spacetime.predict_params(
                    self.mind.h, action.action_feat, prev_emb=self.peer_last_emb[self.owner_name], peer_id=self.owner_name
                )
                mu_post_f = float(mu_t_post.item())
                sig_post_f = float(sig_t_post.item())

            metrics = {
                "i_space": round(est.i_space, 4),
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
                "mu_tau": round(mu_post_f, 4),
                "sigma_tau": round(sig_post_f, 4),
                "pub_mu_tau": round(owner_ps.pub_mu_t, 4),
                "pub_sigma_tau": round(owner_ps.pub_sigma_t, 4),
                "expected_wait_sec": round(min(1e7, math.exp(mu_post_f)), 2),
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
        """Autonomous continuous-time heartbeat: exact point-process hazard, zero-drift silence & honest 6-term fuel burn."""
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

            # 2. Strictly causal credit to preceding action a_{k-1} + right-censored survival MLE (metered!)
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel)
            t_l0 = time.perf_counter()
            self.spacetime.update_on_silence(
                self.mind.h, self.mind.last_action_feat, elapsed_owner, prev_emb=owner_emb, peer_id=owner
            )
            learn_ms = (time.perf_counter() - t_l0) * 1000.0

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
            act = self.mind.act(
                obs,
                null_sem=self.spacetime.peer_sem_mean(owner).cpu().numpy(),
                is_silence_beat=True,
                dt_beat=dt_beat,
                force_mode=force_mode,
                route_substrate=self.auto_route_substrate,
            )

            c_think = 0.0
            c_speak = 0.0
            omi_sub_name = "idle"
            omi_cost_obj = MetabolicCost(substrate="idle")

            if act.mode == MODE_EXPRESS and allow_spontaneous_express:
                omi_text, omi_meta, gen_cost = self._express_outward(
                    act.z_act, act.substrate_idx, act.action_feat, peer_id=owner
                )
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

            c_learn = self.physics.learn_cost_per_ms * learn_ms
            breakdown = {
                "basal": c_basal,
                "read": 0.0,
                "think": c_think,
                "speak": c_speak,
                "learn": c_learn,
                "net": 0.0,
            }
            total_c, newly_paused = self._burn_fuel(breakdown, now_t)

            beta_now = float(self.physics.metabolic_beta)
            j_net = est.i_rel - beta_now * total_c

            self.mind.assign_last_reward(-beta_now * total_c, done=newly_paused)
            if len(self.mind.buffer) >= self.rl_cfg.online_update_every or newly_paused:
                t_ppo0 = time.perf_counter()
                self.mind.update_ppo(epochs=3)
                ppo_c = self.physics.learn_cost_per_ms * ((time.perf_counter() - t_ppo0) * 1000.0)
                if ppo_c > 0.0 and self.is_active:
                    self.cost_breakdown_last["learn"] = round(self.cost_breakdown_last["learn"] + ppo_c, 5)
                    self.cost_breakdown_cum["learn"] += ppo_c
                    self.energy = float(max(0.0, self.energy - ppo_c))
                    total_c += ppo_c

            self.ema_cost = 0.80 * self.ema_cost + 0.20 * total_c
            self.last_mode = "auto_paused" if self.auto_paused else act.mode_name
            self.last_ci_rev = act.ci_peer_to_omi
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
                "i_space": 0.0,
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
                "mu_tau": round(est.mu_tau, 4),
                "sigma_tau": round(est.sigma_tau, 4),
                "pub_mu_tau": round(est.pub_mu_tau, 4),
                "pub_sigma_tau": round(est.pub_sigma_tau, 4),
                "expected_wait_sec": round(est.expected_wait_sec, 2),
                "express_rate_hz": round(act.express_rate_hz, 5),
                "ci_omi_to_peer": round(est.ci_omi_to_peer, 4),
                "ci_peer_to_omi": round(act.ci_peer_to_omi, 4),
                "mode": self.last_mode,
                "mode_probs": act.mode_probs,
                "z_act": [round(float(v), 4) for v in act.z_act.tolist()],
                "cost_breakdown": dict(self.cost_breakdown_last),
            }
            self.last_metrics = metrics
            self._record_telemetry(now_t, metrics["mode"], metrics)
            return self.snapshot()

    def advance_clock(self, seconds: float) -> dict[str, Any]:
        """Advance continuous silence clock cleanly (exact telescoping + exact linear basal burn!)."""
        return self.tick_continuous(dt_beat_override=max(1.0, float(seconds)), allow_spontaneous_express=False)

    def set_substrate(self, name: str) -> dict[str, Any]:
        with self._lock:
            if name == "auto":
                self.auto_route_substrate = True
            else:
                self.auto_route_substrate = False
                self.router.set_active(name)
            self.logger.log("substrate_switch", {"active": self.router.active_name, "auto": self.auto_route_substrate})
            return self.snapshot()

    def configure_api(
        self, *, provider: str, model_id: str, base_url: str = "", api_key: str = "", activate: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            name = self.router.register_api(provider=provider, model_id=model_id, base_url=base_url, api_key=api_key)
            if activate:
                self.auto_route_substrate = False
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
                "version": "13.0.0",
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
                "substrate_active": "auto" if self.auto_route_substrate else self.router.active_name,
                "substrate_resolved": self.router.active_name,
                "substrates": self.router.list_info(),
                "last_cost": self.last_cost.to_dict(),
                "survival_curve": curve,
                "messages": [m.to_dict() for m in self.messages[-80:]],
                "telemetry": list(self.telemetry[-80:]),
            }
