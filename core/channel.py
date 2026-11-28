"""Continuous-Time Autonomous Mortal Omi Node (OmiChatRoom) — Omi 12.0.

Pure First-Principles Physics (100% derived from our unified equation):
  - Strictly causal credit assignment: realized I_rel(x_k, dt_k) credits ONLY the preceding action a_{k-1};
    each newly chosen action a_k immediately receives ONLY its realized metabolic burn -beta * c(a_k).
  - Exact zero-drift prequential telescoping silence continuity & context-conditioned P_world(x_k, dt_k | c_k).
  - Exact linear continuous-time basal metabolism: basal_cost_per_sec * dt (ZERO artificial min(60, dt) cap!).
  - Self-adapting Lagrangian multiplier beta driven by homeostatic physical compute budget B_eff(E).
  - One exchange rate beta: dE = max(0, I_rel_ext) - beta * c(a_t), E <= 0 => irreversible death (alive = False).
  - Strict privacy boundary: private You <-> Your Omi chat context is separate from online Portal Omi <-> Omi context.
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
    """Single outward spoken utterance in the continuous Space-Time conversation stream."""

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
    """One independent, mortal (User, Omi) node optimizing Space-Time Mutual Information minus Metabolism."""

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

        # Continuous virtual + wall clock (peer silence tracked strictly independently of Omi speech!)
        self._start_mono = time.monotonic()
        self.time_offset_sec = 0.0
        self.last_event_t = 0.0
        self.last_peer_t = 0.0
        self.last_omi_speak_t = -60.0
        self.last_beat_t = 0.0

        # Simulated finite metabolic energy reservoir + adaptive Lagrangian beta
        self.energy = float(self.physics.energy_init)
        self.alive = True
        self.death_reason = ""
        self.death_t: float | None = None
        self.ema_cost_rate: float = float(self.physics.basal_cost_per_sec)
        self.ema_external_mi: float = 0.0
        self.ema_cost: float = 0.0
        self.self_play_steps: int = 0
        self.portal_turns: int = 0
        self.last_mode: str = "hold_silence"
        self.last_ci_rev: float = 0.0
        self.last_sq: float = 1.0
        self.status: str = "neutral"  # "neutral" | "coherent" | "drifting" | "dead"

        self._next_id = 1
        # Private You <-> Your Omi stream & context
        self.messages: list[ChatMessage] = []
        self.context: list[dict[str, Any]] = []
        # Separate online Portal Omi <-> Omi context (preserves natural privacy!)
        self.portal_context: list[dict[str, Any]] = []
        self.telemetry: list[dict[str, Any]] = []

        self.step_count = 0
        self.cum_i_rel = 0.0
        self.cum_cost = 0.0
        self.cum_j = 0.0
        self.distill_updates = 0
        self.last_distill_err = 0.0
        self.last_peer_emb = np.zeros(self.physics.latent_dim, dtype=np.float32)
        self.last_omi_emb = np.zeros(self.physics.latent_dim, dtype=np.float32)
        self.last_omi_z = np.zeros(self.physics.action_latent_dim, dtype=np.float32)
        self.last_cost = MetabolicCost(substrate=self.router.active_name)

        self.peer_embs: dict[str, list[np.ndarray]] = {}
        self._world_entropies: list[float] = []

        self.spacetime.begin_interval(self.mind.h, self.mind.last_action_feat, self.last_peer_emb)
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
            "beta_auto": bool(self.physics.beta_auto),
            "cost_rate": round(self.ema_cost_rate, 5),
            "power_budget": round(float(self.physics.power_budget_rate), 5),
            "alive": True,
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
        }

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
        return (time.monotonic() - self._start_mono) + self.time_offset_sec

    def peer_silence_elapsed(self) -> float:
        """Exact elapsed silence since an external peer/portal message last arrived (NEVER reset by Omi's own speech!)."""
        return max(0.0, self.now() - self.last_peer_t)

    def _update_lagrangian_beta(self, c_burn: float, dt_sec: float) -> None:
        """Self-adapting Lagrangian dual ascent for physical power budget B_eff(E):
            beta <- clip(beta + lr * (c_rate - B_eff(E)), beta_min, beta_max).
        """
        dt = max(0.5, float(dt_sec))
        inst_rate = max(0.0, float(c_burn)) / dt
        self.ema_cost_rate = 0.78 * self.ema_cost_rate + 0.22 * inst_rate
        if not self.physics.beta_auto:
            return
        # Homeostatic sustainable compute budget scales gently with remaining energy fraction
        e_ratio = self.energy / max(1e-6, float(self.physics.energy_init))
        b_eff = float(self.physics.power_budget_rate) * float(np.clip(e_ratio, 0.15, 1.5))
        step = float(self.physics.beta_lr) * (self.ema_cost_rate - b_eff) * min(5.0, dt / 3.5)
        self.physics.metabolic_beta = float(
            np.clip(self.physics.metabolic_beta + step, self.physics.beta_min, self.physics.beta_max)
        )

    def _apply_energy_delta(self, external_i_rel: float, c_burn: float, now_t: float) -> bool:
        """Exact single-exchange-rate thermodynamic energy update:
            dE = 1.0 * max(0, I_rel_ext) - beta * c(a_t).
        Returns True if this step triggered irreversible simulated metabolic death (E <= 0).
        """
        if not self.alive:
            return False
        inflow = max(0.0, float(external_i_rel))
        outflow = float(self.physics.metabolic_beta) * max(0.0, float(c_burn))
        self.energy = float(np.clip(self.energy + inflow - outflow, 0.0, float(self.physics.energy_max)))
        died = False
        if self.physics.allow_death and self.energy <= 1e-6:
            self.energy = 0.0
            self.alive = False
            self.status = "dead"
            self.death_reason = "metabolic_exhaustion"
            self.death_t = now_t
            died = True
            self.logger.log(
                "metabolic_death",
                {"node_id": self.node_id, "step": self.step_count, "t_rel": round(now_t, 2), "cum_cost": round(self.cum_cost, 4)},
            )
        return died

    def _update_status(self) -> None:
        if not self.alive:
            self.status = "dead"
        elif self.step_count < 2:
            self.status = "neutral"
        elif self.ema_external_mi > 0.05:
            self.status = "coherent"
        elif self.ema_external_mi < -0.15:
            self.status = "drifting"
        else:
            self.status = "neutral"

    def reset(self) -> dict[str, Any]:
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

    def _append_private_message(self, msg: ChatMessage) -> None:
        self.messages.append(msg)
        if len(self.messages) > 160:
            self.messages = self.messages[-160:]
        self.context.append({"sender": msg.sender, "text": msg.text, "t_rel": msg.t_rel})
        if len(self.context) > self.physics.max_context_turns * 2:
            self.context = self.context[-self.physics.max_context_turns * 2 :]

    def _append_portal_context(self, sender: str, text: str, t_rel: float) -> None:
        self.portal_context.append({"sender": sender, "text": text, "t_rel": t_rel})
        if len(self.portal_context) > self.physics.max_context_turns * 2:
            self.portal_context = self.portal_context[-self.physics.max_context_turns * 2 :]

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

    def _record_peer_signal(self, sender: str, emb: np.ndarray, world_entropy_cap: float) -> None:
        hist = self.peer_embs.setdefault(sender, [])
        hist.append(emb.copy())
        if len(hist) > 16:
            hist[:] = hist[-16:]
        self._world_entropies.append(float(world_entropy_cap))
        if len(self._world_entropies) > 24:
            self._world_entropies = self._world_entropies[-24:]

    def _run_internal_rehearsal(self, now_t: float) -> float:
        """Genuine internal mental rehearsal: burns simulated self_play_cost, mints strictly 0.0 external I_rel."""
        t0 = time.perf_counter()
        self.self_play_steps += 1
        with torch.no_grad():
            mu_s, _, mu_t, _ = self.spacetime.predict_params(
                self.mind.h, self.mind.last_action_feat, prev_emb=self.last_peer_emb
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
        return float(self.physics.self_play_cost + 0.0005 * dt_ms)

    def _express_outward(
        self,
        action_z: np.ndarray,
        sub_idx: int,
        action_feat: torch.Tensor,
        *,
        ctx_override: list[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, Any], MetabolicCost]:
        chosen_name = self._pick_substrate_name(sub_idx)
        sub_gen = self.router.get(chosen_name)
        use_ctx = (ctx_override if ctx_override is not None else self.context)[-self.physics.max_context_turns :]
        scorer = (
            (lambda _txt, c_emb: self.spacetime.score_candidate_emb(self.mind.h, action_feat, c_emb, prev_emb=self.last_peer_emb))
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
        """Unified strictly causal processing for both private human messages and online Portal Omi messages."""
        clean_text = (text or "").strip()
        if not clean_text:
            return None, self.snapshot()

        clean_sender = (sender or self.owner_name).strip() or self.owner_name

        with self._lock:
            now_t = self.now()
            dt_since_beat = max(0.25, now_t - self.last_beat_t)
            dt_sec = float(dt_override) if dt_override is not None else max(0.25, now_t - self.last_peer_t)
            if dt_override is not None and dt_override > 0:
                advance = max(0.0, dt_override - max(0.0, now_t - self.last_peer_t))
                self.time_offset_sec += advance
                now_t = self.now()
                dt_since_beat = float(dt_override)

            # Record incoming utterance in the appropriate privacy-separated stream
            if is_portal_omi:
                recent_ctx = list(self.portal_context[-self.physics.max_context_turns :])
                self._append_portal_context(clean_sender, clean_text, now_t)
                self.portal_turns += 1
            else:
                recent_ctx = list(self.context[-self.physics.max_context_turns :])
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
                self._append_private_message(peer_msg)

            self.last_event_t = now_t
            self.last_peer_t = now_t
            self.last_beat_t = now_t

            # If this Omi suffered metabolic death, zero compute / zero response!
            if not self.alive:
                return None, self.snapshot()

            sub_eval = self.router.get()
            world_lp, emb_obs, eval_cost = sub_eval.world_log_prob(clean_text, recent_ctx)
            self.router.record_cost(eval_cost)

            prev_peer_emb = self.last_peer_emb.copy()
            use_interval = dt_override is None
            est: SpaceTimeEstimate = self.spacetime.evaluate_arrival(
                self.mind.h,
                self.mind.last_action_feat,
                emb_obs,
                dt_sec,
                world_lp,
                prev_emb=prev_peer_emb,
                use_interval=use_interval,
            )

            # 1. STRICTLY CAUSAL CREDIT: est.i_rel belongs ONLY to the preceding action a_{k-1}!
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

            # 2. Prequential predictor + context-conditioned World Norm update AFTER scoring
            self.spacetime.update_on_arrival(
                self.mind.h, self.mind.last_action_feat, emb_obs, dt_sec, prev_emb=prev_peer_emb, steps=5
            )
            self._record_peer_signal(clean_sender, emb_obs, est.world_entropy_cap)
            self.last_peer_emb = emb_obs.copy()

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
                null_sem=self.spacetime.world_sem_mean.cpu().numpy(),
                is_silence_beat=False,
                force_mode=force_mode,
                route_substrate=self.auto_route_substrate,
            )

            # Exact linear basal burn since last beat (ZERO artificial min(10, dt) cap!)
            basal_turn = self.physics.basal_cost_per_sec * dt_since_beat
            omi_cost = MetabolicCost(substrate="idle", c_scalar=basal_turn)
            reply_text: str | None = None

            if action.mode == MODE_EXPRESS:
                ctx_for_gen = self.portal_context if is_portal_omi else self.context
                omi_text, omi_meta, gen_cost = self._express_outward(
                    action.z_act, action.substrate_idx, action.action_feat, ctx_override=ctx_for_gen
                )
                reply_text = omi_text
                omi_cost = MetabolicCost(
                    substrate=gen_cost.substrate,
                    latency_ms=gen_cost.latency_ms,
                    tokens_in=gen_cost.tokens_in,
                    tokens_out=gen_cost.tokens_out,
                    flops_m=gen_cost.flops_m,
                    cost_usd=gen_cost.cost_usd,
                    c_scalar=float(basal_turn + gen_cost.c_scalar),
                )
                now_after = self.now()
                if is_portal_omi:
                    self._append_portal_context("omi", omi_text, now_after)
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
                    self._append_private_message(omi_msg)
                self.last_event_t = now_after
                self.last_omi_speak_t = now_after
            elif action.mode == MODE_SELF_PLAY:
                c_self = self._run_internal_rehearsal(now_t)
                omi_cost = MetabolicCost(substrate="internal_rehearsal", c_scalar=float(basal_turn + c_self))

            total_c = float(eval_cost.c_scalar + omi_cost.c_scalar)
            beta_now = float(self.physics.metabolic_beta)
            j_net = est.i_rel - beta_now * total_c
            # Energy inflow uses full realized arrival MI (i_space + i_time_full) — 100% invariant to mid-gap heartbeats!
            energy_mi = float(np.clip(est.i_space + est.i_time_full, -3.0, 4.0))
            died = self._apply_energy_delta(energy_mi, total_c, self.now())

            # 4. Brand-new action a_k starts with ONLY its own immediate metabolic burn -beta * c(a_k)!
            #    (Future external I_rel will be credited causally on the next silence beat or arrival.)
            self.mind.assign_last_reward(-beta_now * total_c, done=died)
            self._update_lagrangian_beta(total_c, dt_since_beat)

            # 5. Snapshot prequential forecast for the new silence interval after action a_k
            self.spacetime.begin_interval(self.mind.h, action.action_feat, self.last_peer_emb)

            self.ema_external_mi = 0.72 * self.ema_external_mi + 0.28 * est.i_rel
            self.ema_cost = 0.75 * self.ema_cost + 0.25 * total_c
            self.last_mode = "dead" if died else action.mode_name
            self.last_ci_rev = action.ci_peer_to_omi
            self.last_sq = est.sq_survival
            self.step_count += 1
            self._update_status()

            self.cum_i_rel += est.i_rel
            self.cum_cost += total_c
            self.cum_j += j_net
            self.last_cost = omi_cost

            with torch.no_grad():
                _, _, mu_t_post, sig_t_post = self.spacetime.predict_params(
                    self.mind.h, action.action_feat, prev_emb=self.last_peer_emb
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
                "beta": round(float(self.physics.metabolic_beta), 4),
                "beta_auto": bool(self.physics.beta_auto),
                "cost_rate": round(self.ema_cost_rate, 5),
                "power_budget": round(float(self.physics.power_budget_rate), 5),
                "alive": bool(self.alive),
                "sq_survival": round(est.sq_survival, 4),
                "sp_survival": round(est.sp_survival, 4),
                "mu_tau": round(mu_post_f, 4),
                "sigma_tau": round(sig_post_f, 4),
                "pub_mu_tau": round(self.spacetime.pub_mu_t, 4),
                "pub_sigma_tau": round(self.spacetime.pub_sigma_t, 4),
                "expected_wait_sec": round(min(1e7, math.exp(mu_post_f)), 2),
                "express_rate_hz": round(action.express_rate_hz, 5),
                "ci_omi_to_peer": round(est.ci_omi_to_peer, 4),
                "ci_peer_to_omi": round(action.ci_peer_to_omi, 4),
                "mode": self.last_mode,
                "mode_probs": action.mode_probs,
                "z_act": [round(float(v), 4) for v in action.z_act.tolist()],
            }
            self.last_metrics = metrics
            self._record_telemetry(self.now(), metrics["mode"], metrics)

            if len(self.mind.buffer) >= self.rl_cfg.online_update_every or died:
                self.mind.update_ppo(epochs=3)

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
                    "cost": omi_cost.to_dict(),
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
        """Process a private message from this Omi's human owner ('You'). If dead, stays permanently halted."""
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
        """Process an online Portal message from another independent Omi (strictly privacy-separated from private chat!)."""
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
        """Autonomous continuous-time heartbeat: exact point-process hazard, zero-drift telescoping silence & linear basal burn."""
        with self._lock:
            if not self.alive:
                return self.snapshot()

            if dt_beat_override is not None and dt_beat_override > 0:
                self.time_offset_sec += float(dt_beat_override)
            now_t = self.now()
            dt_beat = float(dt_beat_override) if dt_beat_override is not None else max(0.5, now_t - self.last_beat_t)
            self.last_beat_t = now_t

            elapsed_peer = max(0.5, now_t - self.last_peer_t)

            # 1. Exact zero-drift telescoping silence increment (frozen interval forecast!)
            est = self.spacetime.evaluate_silence(
                self.mind.h,
                self.mind.last_action_feat,
                elapsed_peer,
                prev_emb=self.last_peer_emb,
                use_interval=True,
            )

            # 2. Strictly causal credit: Delta I_silence credits ONLY the preceding action a_{k-1}!
            if self.mind.buffer:
                self.mind.credit_last_step(est.i_rel)

            # Right-censored survival MLE updates weights for future intervals without breaking current telescoping!
            self.spacetime.update_on_silence(
                self.mind.h, self.mind.last_action_feat, elapsed_peer, prev_emb=self.last_peer_emb
            )

            # Exact linear basal burn over dt_beat — ZERO artificial min(60, dt_beat) cap!
            basal_c = self.physics.basal_cost_per_sec * dt_beat
            obs = build_obs_vector(
                np.zeros(self.physics.latent_dim, dtype=np.float32),
                elapsed_peer,
                is_peer_msg=False,
                is_omi_msg=False,
                is_silence_beat=True,
                is_portal_omi=False,
                last_i_space=0.0,
                last_i_time=est.i_time,
                last_c_burn=basal_c,
                last_sq=est.sq_survival,
                energy_norm=self.energy / max(1e-6, self.physics.energy_max),
                dt_omi_sec=max(0.5, now_t - self.last_omi_speak_t),
                latent_dim=self.physics.latent_dim,
            )
            act = self.mind.act(
                obs,
                null_sem=self.spacetime.world_sem_mean.cpu().numpy(),
                is_silence_beat=True,
                dt_beat=dt_beat,
                force_mode=force_mode,
                route_substrate=self.auto_route_substrate,
            )

            omi_cost = MetabolicCost(substrate="idle", c_scalar=basal_c)
            if act.mode == MODE_EXPRESS and allow_spontaneous_express:
                omi_text, omi_meta, gen_cost = self._express_outward(
                    act.z_act, act.substrate_idx, act.action_feat
                )
                omi_cost = MetabolicCost(
                    substrate=gen_cost.substrate,
                    latency_ms=gen_cost.latency_ms,
                    tokens_in=gen_cost.tokens_in,
                    tokens_out=gen_cost.tokens_out,
                    flops_m=gen_cost.flops_m,
                    cost_usd=gen_cost.cost_usd,
                    c_scalar=float(basal_c + gen_cost.c_scalar),
                )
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
                self._append_private_message(omi_msg)
                self.last_event_t = now_after
                self.last_omi_speak_t = now_after
            elif act.mode == MODE_SELF_PLAY:
                c_self = self._run_internal_rehearsal(now_t)
                omi_cost = MetabolicCost(substrate="internal_rehearsal", c_scalar=float(basal_c + c_self))

            beta_now = float(self.physics.metabolic_beta)
            # Solitude NEVER mints free metabolic calories (energy inflow = 0.0)
            died = self._apply_energy_delta(0.0, float(omi_cost.c_scalar), now_t)

            # New action a_k receives ONLY its immediate metabolic burn -beta * c(a_k)
            self.mind.assign_last_reward(-beta_now * float(omi_cost.c_scalar), done=died)
            self._update_lagrangian_beta(float(omi_cost.c_scalar), dt_beat)

            j_net = est.i_rel - beta_now * float(omi_cost.c_scalar)
            self.ema_cost = 0.80 * self.ema_cost + 0.20 * float(omi_cost.c_scalar)
            self.last_mode = "dead" if died else act.mode_name
            self.last_ci_rev = act.ci_peer_to_omi
            self.last_sq = est.sq_survival
            self.step_count += 1
            self._update_status()

            self.cum_i_rel += est.i_rel
            self.cum_cost += float(omi_cost.c_scalar)
            self.cum_j += j_net
            self.last_cost = omi_cost

            metrics = {
                "i_space": 0.0,
                "i_time": round(est.i_time, 4),
                "i_silence_log_ratio": round(est.i_silence_log_ratio, 4),
                "i_rel": round(est.i_rel, 4),
                "c_burn": round(float(omi_cost.c_scalar), 4),
                "j_net": round(j_net, 4),
                "energy": round(self.energy, 4),
                "energy_max": round(float(self.physics.energy_max), 4),
                "beta": round(float(self.physics.metabolic_beta), 4),
                "beta_auto": bool(self.physics.beta_auto),
                "cost_rate": round(self.ema_cost_rate, 5),
                "power_budget": round(float(self.physics.power_budget_rate), 5),
                "alive": bool(self.alive),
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
            }
            self.last_metrics = metrics
            self._record_telemetry(now_t, metrics["mode"], metrics)
            if len(self.mind.buffer) >= self.rl_cfg.online_update_every or died:
                self.mind.update_ppo(epochs=3)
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
        beta_auto: bool | None = None,
        power_budget_rate: float | None = None,
        world_cadence_rate: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if beta_auto is not None:
                self.physics.beta_auto = bool(beta_auto)
            if metabolic_beta is not None:
                self.physics.metabolic_beta = float(
                    np.clip(metabolic_beta, self.physics.beta_min, self.physics.beta_max)
                )
                if beta_auto is None:
                    self.physics.beta_auto = False
            if power_budget_rate is not None:
                self.physics.power_budget_rate = float(np.clip(power_budget_rate, 0.001, 0.5))
            if world_cadence_rate is not None:
                rate = float(np.clip(world_cadence_rate, 1e-4, 1.0))
                self.physics.world_cadence_rate = rate
                self.spacetime.reset_world_cadence(rate)
            self.last_metrics["beta"] = round(float(self.physics.metabolic_beta), 4)
            self.last_metrics["beta_auto"] = bool(self.physics.beta_auto)
            self.last_metrics["power_budget"] = round(float(self.physics.power_budget_rate), 5)
            return self.snapshot()

    def node_summary(self) -> dict[str, Any]:
        """Compact live status summary for the Social Network of Omi Portal."""
        with self._lock:
            return {
                "node_id": self.node_id,
                "owner": self.owner_name,
                "alive": bool(self.alive),
                "energy": round(float(self.energy), 4),
                "energy_max": round(float(self.physics.energy_max), 4),
                "energy_pct": round(100.0 * self.energy / max(1e-6, float(self.physics.energy_max)), 1),
                "beta": round(float(self.physics.metabolic_beta), 4),
                "beta_auto": bool(self.physics.beta_auto),
                "ema_external_mi": round(float(self.ema_external_mi), 4),
                "ema_cost": round(float(self.ema_cost), 4),
                "step": int(self.step_count),
                "portal_turns": int(self.portal_turns),
                "last_mode": self.last_mode,
                "last_sq": round(float(self.last_sq), 4),
                "death_reason": self.death_reason,
                "status": self.status,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed_peer = self.peer_silence_elapsed()
            curve = self.spacetime.survival_curve(
                self.mind.h, self.mind.last_action_feat, prev_emb=self.last_peer_emb
            )
            if self.spacetime._interval_forecast is not None:
                mu_f, sig_f, mu_p, sig_p = self.spacetime._interval_forecast
            else:
                with torch.no_grad():
                    _, _, mu_t, sig_t = self.spacetime.predict_params(
                        self.mind.h, self.mind.last_action_feat, prev_emb=self.last_peer_emb
                    )
                    mu_f = float(mu_t.item())
                    sig_f = float(sig_t.item())
                mu_p = float(self.spacetime.pub_mu_t)
                sig_p = float(self.spacetime.pub_sigma_t)

            t_q = max(1.0, elapsed_peer)
            live_sq_val = lognormal_survival_scalar(t_q, mu_f, sig_f)
            live_sp_val = lognormal_survival_scalar(t_q, mu_p, sig_p)
            mean_h_world = float(np.mean(self._world_entropies)) if self._world_entropies else 0.0

            return {
                "app": "Omi Chat",
                "version": "12.0.0",
                "node_id": self.node_id,
                "owner": self.owner_name,
                "step": self.step_count,
                "t_rel": round(self.now(), 2),
                "alive": bool(self.alive),
                "energy": round(self.energy, 4),
                "energy_max": round(float(self.physics.energy_max), 4),
                "energy_pct": round(100.0 * self.energy / max(1e-6, float(self.physics.energy_max)), 1),
                "death_reason": self.death_reason,
                "silence_elapsed_sec": round(elapsed_peer, 2),
                "silence_elapsed_label": format_duration(elapsed_peer),
                "live_sq": round(live_sq_val, 4),
                "live_sp": round(live_sp_val, 4),
                "heartbeat_active": bool(self._hb_thread is not None and self._hb_thread.is_alive()),
                "metrics": dict(self.last_metrics),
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
