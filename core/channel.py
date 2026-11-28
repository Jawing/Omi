"""Continuous-Time Multi-User & Multi-Branch Autonomous Communication Channel (OmiChatRoom).

Pure First-Principles Design:
  - Genuine autonomous continuous-time heartbeat thread: time flows continuously, silence accumulates
    via the exact telescoping point-process integral Delta I_silence = log(S_Q(t)/S_P(t)) - log(S_Q(t_prev)/S_P(t_prev)),
    and Omi autonomously self-activates (hold_silence | express_outward | internal_self_play).
  - Clean conversation stream: ONLY real speech ('peer' | 'omi') appears as chat bubbles. Quiet silence
    and internal self-play stay truly silent in the conversation and observable only in the Glass Box.
  - Zero artificial g_peer head, zero hardcoded echo heuristics, zero manual puppet controls.
"""

from __future__ import annotations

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
class SiblingBranch:
    """One parallel version of Omi in the sandboxed lineage (Omi-0, Omi-1, Omi-2)."""

    branch_id: str
    mind: OmiChatMind
    spacetime: SpaceTimeResidualModel
    is_primary: bool = False
    ema_external_mi: float = 0.0
    ema_cost: float = 0.0
    self_play_steps: int = 0
    last_mode: str = "hold_silence"
    last_ci_rev: float = 0.0
    last_sq: float = 1.0
    status: str = "neutral"  # "neutral" | "coherent" | "drifting"

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "is_primary": self.is_primary,
            "ema_external_mi": round(float(self.ema_external_mi), 4),
            "ema_cost": round(float(self.ema_cost), 4),
            "self_play_steps": int(self.self_play_steps),
            "last_mode": self.last_mode,
            "last_ci_rev": round(float(self.last_ci_rev), 4),
            "last_sq": round(float(self.last_sq), 4),
            "mu_tau": round(float(self.spacetime.last_estimate.mu_tau), 3),
            "sigma_tau": round(float(self.spacetime.last_estimate.sigma_tau), 3),
            "status": self.status,
        }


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
    """Live continuous-time Omi Chat room with autonomous background heartbeat, multi-user MARL & parallel branches."""

    def __init__(
        self,
        physics: ChatPhysicsConfig | None = None,
        substrate_cfg: SubstrateConfig | None = None,
        rl_cfg: RLConfig | None = None,
        *,
        auto_route_substrate: bool = False,
        enable_heartbeat: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.physics = physics or ChatPhysicsConfig()
        self.substrate_cfg = substrate_cfg or SubstrateConfig()
        self.rl_cfg = rl_cfg or RLConfig()
        self.auto_route_substrate = bool(auto_route_substrate)

        self.router = SubstrateRouter(
            self.substrate_cfg,
            latent_dim=self.physics.latent_dim,
            action_latent_dim=self.physics.action_latent_dim,
        )
        self.logger = TraceLogger(self.physics.log_dir, run_name="omi_chat")

        self._stop_evt = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._init_lineage_and_state()

        if enable_heartbeat:
            self.start_heartbeat()

    def _init_lineage_and_state(self) -> None:
        n_subs = max(1, len(self.router.substrates))
        n_branches = max(1, int(self.physics.n_sandboxes))
        self.branches: list[SiblingBranch] = []
        for idx in range(n_branches):
            seed = int(self.rl_cfg.seed) + idx * 101
            mind = OmiChatMind(self.physics, self.rl_cfg, n_substrates=n_subs, seed=seed)
            st = SpaceTimeResidualModel(
                hidden_dim=self.physics.hidden_dim,
                action_feat_dim=mind.action_feat_dim,
                latent_dim=self.physics.latent_dim,
                world_cadence_rate=self.physics.world_cadence_rate,
                lr=self.rl_cfg.lr_predictor,
            )
            self.branches.append(
                SiblingBranch(
                    branch_id=f"Omi-{idx}",
                    mind=mind,
                    spacetime=st,
                    is_primary=(idx == 0),
                )
            )
        self.primary: SiblingBranch = self.branches[0]

        # Continuous virtual + wall clock & exact telescoping silence accumulator
        self._start_mono = time.monotonic()
        self.time_offset_sec = 0.0
        self.last_event_t = 0.0
        self.last_peer_t = 0.0
        self.credited_silence_sec = 0.0
        self.last_omi_speak_t = -1e9

        # Conversation stream (ONLY actual spoken messages!) & Glass-Box telemetry
        self._next_id = 1
        self.messages: list[ChatMessage] = []
        self.context: list[dict[str, Any]] = []
        self.telemetry: list[dict[str, Any]] = []

        # Cumulative physics totals (exact unbiased Turn-0 birth state)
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
        self.last_metrics: dict[str, Any] = {
            "i_space": 0.0,
            "i_time": 0.0,
            "i_silence_log_ratio": 0.0,
            "i_rel": 0.0,
            "c_burn": 0.0,
            "j_net": 0.0,
            "sq_survival": 1.0,
            "sp_survival": 1.0,
            "mu_tau": round(self.primary.spacetime.mu0, 4),
            "sigma_tau": round(self.primary.spacetime.sigma0, 4),
            "expected_wait_sec": round(math.exp(self.primary.spacetime.mu0), 2),
            "ci_omi_to_peer": 0.0,
            "ci_peer_to_omi": 0.0,
            "mode": "hold_silence",
            "mode_probs": [0.3333, 0.3333, 0.3333],
            "z_act": [0.0] * self.physics.action_latent_dim,
        }

        # Pure empirical Multi-User MARL tracking (no handcrafted echo heuristics!)
        self.peer_embs: dict[str, list[np.ndarray]] = {}
        self._world_entropies: list[float] = []
        self.marl_stats: dict[str, Any] = {
            "active_peers": [],
            "peer_counts": {},
            "cross_peer_alignment": 0.0,
            "mean_world_entropy": 0.0,
        }

    def start_heartbeat(self) -> None:
        """Start the autonomous continuous-time background heartbeat thread."""
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._stop_evt.clear()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="omi-heartbeat", daemon=True)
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

    def silence_elapsed(self) -> float:
        return max(0.0, self.now() - self.last_event_t)

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._init_lineage_and_state()
            self.logger.log("reset", {"substrate": self.router.active_name})
            return self.snapshot()

    def _pick_substrate_name(self, sub_idx: int) -> str:
        if not self.auto_route_substrate:
            return self.router.active_name
        candidates = ["micro", "hf_instruct"]
        if self.router.active_name not in candidates:
            candidates.append(self.router.active_name)
        return candidates[int(sub_idx) % len(candidates)]

    def _append_message(self, msg: ChatMessage) -> None:
        self.messages.append(msg)
        if len(self.messages) > 160:
            self.messages = self.messages[-160:]
        self.context.append({"sender": msg.sender, "text": msg.text, "t_rel": msg.t_rel})
        if len(self.context) > self.physics.max_context_turns * 2:
            self.context = self.context[-self.physics.max_context_turns * 2 :]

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
                "sq": round(float(m["sq_survival"]), 4),
                "sp": round(float(m["sp_survival"]), 4),
                "ci_fwd": round(float(m["ci_omi_to_peer"]), 4),
                "ci_rev": round(float(m["ci_peer_to_omi"]), 4),
            }
        )
        if len(self.telemetry) > 120:
            self.telemetry = self.telemetry[-120:]

    def _update_marl_stats(self, sender: str, emb: np.ndarray, world_entropy_cap: float) -> None:
        hist = self.peer_embs.setdefault(sender, [])
        hist.append(emb.copy())
        if len(hist) > 16:
            hist[:] = hist[-16:]
        self._world_entropies.append(float(world_entropy_cap))
        if len(self._world_entropies) > 24:
            self._world_entropies = self._world_entropies[-24:]

        peers = list(self.peer_embs.keys())
        counts = {p: len(v) for p, v in self.peer_embs.items()}
        cross_align = 0.0
        if len(peers) >= 2:
            means = [np.mean(np.stack(self.peer_embs[p][-6:], axis=0), axis=0) for p in peers]
            sims: list[float] = []
            for i in range(len(means)):
                for j in range(i + 1, len(means)):
                    n1 = float(np.linalg.norm(means[i]))
                    n2 = float(np.linalg.norm(means[j]))
                    if n1 > 1e-6 and n2 > 1e-6:
                        sims.append(float(np.dot(means[i], means[j]) / (n1 * n2)))
            cross_align = float(np.mean(sims)) if sims else 0.0

        self.marl_stats = {
            "active_peers": peers,
            "peer_counts": counts,
            "cross_peer_alignment": round(cross_align, 4),
            "mean_world_entropy": round(float(np.mean(self._world_entropies)), 4),
        }

    def _update_branch_status(self, br: SiblingBranch) -> None:
        if self.step_count < 2:
            br.status = "neutral"
        elif br.ema_external_mi > 0.05:
            br.status = "coherent"
        elif br.ema_external_mi < -0.15:
            br.status = "drifting"
        else:
            br.status = "neutral"

    def _sync_siblings_on_peer(
        self,
        emb: np.ndarray,
        dt_sec: float,
        world_lp: float,
        is_peer2: bool,
        prev_emb: np.ndarray,
        credited_sil: float,
    ) -> None:
        for br in self.branches[1:]:
            est = br.spacetime.evaluate_arrival(
                br.mind.h,
                br.mind.last_action_feat,
                emb,
                dt_sec,
                world_lp,
                prev_emb=prev_emb,
                credited_silence_sec=credited_sil,
            )
            br.ema_external_mi = 0.70 * br.ema_external_mi + 0.30 * est.i_rel
            br.last_sq = est.sq_survival
            br.spacetime.update_on_arrival(
                br.mind.h, br.mind.last_action_feat, emb, dt_sec, prev_emb=prev_emb, steps=4
            )
            obs = build_obs_vector(
                emb,
                dt_sec,
                is_peer_msg=True,
                is_omi_msg=False,
                is_silence_beat=False,
                is_peer2=is_peer2,
                last_i_space=est.i_space,
                last_i_time=est.i_time,
                last_c_burn=br.ema_cost,
                last_sq=est.sq_survival,
                latent_dim=self.physics.latent_dim,
            )
            act = br.mind.act(obs, null_sem=br.spacetime.world_sem_mean.cpu().numpy())
            c_br = self.physics.idle_cost_per_beat if act.mode == MODE_SILENCE else 0.05
            br.ema_cost = 0.8 * br.ema_cost + 0.2 * c_br
            br.last_mode = act.mode_name
            br.last_ci_rev = act.ci_peer_to_omi
            br.mind.assign_last_reward(est.i_rel - self.physics.metabolic_beta * c_br)
            if len(br.mind.buffer) >= self.rl_cfg.online_update_every:
                br.mind.update_ppo(epochs=2)
            self._update_branch_status(br)

    def _run_internal_rehearsal(self) -> float:
        """Genuine internal mental rehearsal across Omi-0 & parallel branches.

        Anti-Wireheading Law:
          - Burns REAL physical compute cost c_self > 0 (J_self = -beta * c_self < 0 immediately).
          - NEVER mints external I_rel (strictly 0.0).
          - Updates internal recurrent foresight via predicted Space-Time continuations.
        """
        t0 = time.perf_counter()
        for br in self.branches:
            br.self_play_steps += 1
            with torch.no_grad():
                mu_s, _, mu_t, _ = br.spacetime.predict_params(
                    br.mind.h, br.mind.last_action_feat, prev_emb=self.last_peer_emb
                )
                synth_emb = mu_s.cpu().numpy()
                synth_dt = float(min(3600.0, max(1.0, math.exp(float(mu_t.item())))))
            obs_sim = build_obs_vector(
                synth_emb,
                synth_dt,
                is_peer_msg=False,
                is_omi_msg=True,
                is_silence_beat=False,
                is_peer2=False,
                last_i_space=0.0,
                last_i_time=0.0,
                last_c_burn=0.04,
                last_sq=br.last_sq,
                latent_dim=self.physics.latent_dim,
            )
            br.mind.rehearse_internal(obs_sim, blend=0.22)
            br.ema_cost = 0.8 * br.ema_cost + 0.2 * 0.04
            if not br.is_primary:
                br.last_mode = "internal_self_play"
                self._update_branch_status(br)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return float(0.045 + 0.0005 * dt_ms)

    def _express_outward(self, action_z: np.ndarray, sub_idx: int, action_feat: torch.Tensor) -> tuple[str, dict[str, Any], MetabolicCost]:
        br0 = self.primary
        chosen_name = self._pick_substrate_name(sub_idx)
        sub_gen = self.router.get(chosen_name)
        scorer = (
            (lambda _txt, c_emb: br0.spacetime.score_candidate_emb(br0.mind.h, action_feat, c_emb, prev_emb=self.last_peer_emb))
            if sub_gen.tier == "blackbox"
            else None
        )
        try:
            omi_text, omi_emb, gen_meta, gen_cost = sub_gen.generate(
                self.context[-self.physics.max_context_turns :],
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
            omi_text, omi_emb, gen_meta, gen_cost = fallback.generate(
                self.context[-self.physics.max_context_turns :],
                action_z,
            )
            self.last_omi_emb = omi_emb
            self.last_omi_z = action_z.copy()
            self.router.record_cost(gen_cost)
            return omi_text, {**gen_meta, "substrate": fallback.name, "fallback_reason": str(exc)[:120]}, gen_cost

    def send_message(
        self,
        sender: str,
        text: str,
        *,
        dt_override: float | None = None,
        force_mode: int | None = None,
    ) -> dict[str, Any]:
        """Process an incoming utterance from any peer ('You', 'Peer 2', ...) and let Omi act autonomously."""
        clean_text = (text or "").strip()
        if not clean_text:
            return self.snapshot()

        clean_sender = (sender or "You").strip() or "You"
        is_peer2 = clean_sender.lower() not in ("you", "user", "peer 1")

        with self._lock:
            now_t = self.now()
            dt_sec = float(dt_override) if dt_override is not None else max(0.25, now_t - self.last_peer_t)
            if dt_override is not None and dt_override > 0:
                self.time_offset_sec += max(0.0, dt_override - max(0.0, now_t - self.last_peer_t))
                now_t = self.now()

            sub_eval = self.router.get()
            recent_ctx = self.context[-self.physics.max_context_turns :]
            world_lp, emb_obs, eval_cost = sub_eval.world_log_prob(clean_text, recent_ctx)
            self.router.record_cost(eval_cost)

            br0 = self.primary
            prev_peer_emb = self.last_peer_emb.copy()
            cred_sil = self.credited_silence_sec if dt_override is None else 0.0

            # 1. Strictly prequential (out-of-sample) Space-Time evaluation BEFORE updating Delta_psi!
            est: SpaceTimeEstimate = br0.spacetime.evaluate_arrival(
                br0.mind.h,
                br0.mind.last_action_feat,
                emb_obs,
                dt_sec,
                world_lp,
                prev_emb=prev_peer_emb,
                credited_silence_sec=cred_sil,
            )

            # Credit the previous Omi action with newly realized Space-Time MI & distill if positive
            if br0.mind.buffer:
                prev_j = est.i_rel - self.physics.metabolic_beta * float(self.last_cost.c_scalar)
                br0.mind.assign_last_reward(prev_j)
                if prev_j > 0.05 and float(np.linalg.norm(self.last_omi_z)) > 1e-3:
                    for local_name in ("hf_instruct", "micro"):
                        if local_name in self.router.substrates:
                            err = self.router.substrates[local_name].distill_step(self.last_omi_z, emb_obs, lr=0.02)
                            if err > 0.0:
                                self.distill_updates += 1
                                self.last_distill_err = err

            # 2. Fast unbiased online MLE update on SpaceTimeResidualModel
            br0.spacetime.update_on_arrival(
                br0.mind.h, br0.mind.last_action_feat, emb_obs, dt_sec, prev_emb=prev_peer_emb, steps=5
            )
            self._update_marl_stats(clean_sender, emb_obs, est.world_entropy_cap)

            # Append ONLY real peer speech to conversation stream
            peer_msg = ChatMessage(
                id=self._next_id,
                kind="peer",
                sender=clean_sender,
                text=clean_text,
                t_rel=now_t,
                dt_prev=dt_sec,
                substrate=sub_eval.name,
            )
            self._next_id += 1
            self._append_message(peer_msg)
            self.last_event_t = now_t
            self.last_peer_t = now_t
            self.credited_silence_sec = 0.0
            self.last_peer_emb = emb_obs.copy()

            self._sync_siblings_on_peer(
                emb_obs, dt_sec, world_lp, is_peer2=is_peer2, prev_emb=prev_peer_emb, credited_sil=cred_sil
            )

            # 3. Step Omi-0's unconstrained recurrent core on the peer observation
            obs_vec = build_obs_vector(
                emb_obs,
                dt_sec,
                is_peer_msg=True,
                is_omi_msg=False,
                is_silence_beat=False,
                is_peer2=is_peer2,
                last_i_space=est.i_space,
                last_i_time=est.i_time,
                last_c_burn=float(eval_cost.c_scalar),
                last_sq=est.sq_survival,
                latent_dim=self.physics.latent_dim,
            )
            action = br0.mind.act(
                obs_vec,
                null_sem=br0.spacetime.world_sem_mean.cpu().numpy(),
                force_mode=force_mode,
                route_substrate=self.auto_route_substrate,
            )

            # 4. Execute Omi's emergent choice: {hold_silence | express_outward | internal_self_play}
            omi_cost = MetabolicCost(substrate="idle", c_scalar=self.physics.idle_cost_per_beat)
            if action.mode == MODE_EXPRESS:
                omi_text, omi_meta, omi_cost = self._express_outward(
                    action.z_act, action.substrate_idx, action.action_feat
                )
                now_after = self.now()
                omi_msg = ChatMessage(
                    id=self._next_id,
                    kind="omi",
                    sender="omi",
                    text=omi_text,
                    t_rel=now_after,
                    dt_prev=max(0.05, now_after - self.last_event_t),
                    substrate=omi_cost.substrate,
                    meta=omi_meta,
                )
                self._next_id += 1
                self._append_message(omi_msg)
                self.last_event_t = now_after
                self.last_omi_speak_t = now_after
            elif action.mode == MODE_SELF_PLAY:
                c_self = self._run_internal_rehearsal()
                omi_cost = MetabolicCost(substrate="internal_rehearsal", c_scalar=c_self)
            # else MODE_SILENCE: true quiet stillness — nothing appended to conversation stream!

            total_c = float(eval_cost.c_scalar + omi_cost.c_scalar)
            j_net = est.i_rel - self.physics.metabolic_beta * total_c

            br0.mind.assign_last_reward(j_net)
            br0.ema_external_mi = 0.72 * br0.ema_external_mi + 0.28 * est.i_rel
            br0.ema_cost = 0.75 * br0.ema_cost + 0.25 * total_c
            br0.last_mode = action.mode_name
            br0.last_ci_rev = action.ci_peer_to_omi
            br0.last_sq = est.sq_survival
            self._update_branch_status(br0)

            self.step_count += 1
            self.cum_i_rel += est.i_rel
            self.cum_cost += total_c
            self.cum_j += j_net
            self.last_cost = omi_cost

            with torch.no_grad():
                _, _, mu_t_post, sig_t_post = br0.spacetime.predict_params(
                    br0.mind.h, action.action_feat, prev_emb=self.last_peer_emb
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
                "sq_survival": round(est.sq_survival, 4),
                "sp_survival": round(est.sp_survival, 4),
                "mu_tau": round(mu_post_f, 4),
                "sigma_tau": round(sig_post_f, 4),
                "expected_wait_sec": round(min(1e7, math.exp(mu_post_f)), 2),
                "ci_omi_to_peer": round(est.ci_omi_to_peer, 4),
                "ci_peer_to_omi": round(action.ci_peer_to_omi, 4),
                "mode": action.mode_name,
                "mode_probs": action.mode_probs,
                "z_act": [round(float(v), 4) for v in action.z_act.tolist()],
            }
            self.last_metrics = metrics
            self._record_telemetry(self.now(), action.mode_name, metrics)

            if len(br0.mind.buffer) >= self.rl_cfg.online_update_every:
                br0.mind.update_ppo(epochs=3)

            self.logger.log(
                "turn",
                {
                    "step": self.step_count,
                    "sender": clean_sender,
                    "dt_sec": round(dt_sec, 3),
                    "omi_mode": action.mode_name,
                    "metrics": metrics,
                    "cost": omi_cost.to_dict(),
                },
            )
            return self.snapshot()

    def tick_continuous(self, *, force_mode: int | None = None, allow_spontaneous_express: bool = True) -> dict[str, Any]:
        """Autonomous continuous-time heartbeat: exact telescoping silence integral + free self-activation."""
        with self._lock:
            br0 = self.primary
            now_t = self.now()
            elapsed = max(0.5, now_t - self.last_peer_t)
            prev_cred = self.credited_silence_sec

            est = br0.spacetime.evaluate_silence(
                br0.mind.h,
                br0.mind.last_action_feat,
                elapsed,
                prev_elapsed_sec=prev_cred,
                prev_emb=self.last_peer_emb,
            )
            self.credited_silence_sec = elapsed

            # Right-censored survival update only nudges when silence exceeds expectation
            br0.spacetime.update_on_silence(
                br0.mind.h, br0.mind.last_action_feat, elapsed, prev_emb=self.last_peer_emb
            )

            obs = build_obs_vector(
                np.zeros(self.physics.latent_dim, dtype=np.float32),
                elapsed,
                is_peer_msg=False,
                is_omi_msg=False,
                is_silence_beat=True,
                is_peer2=False,
                last_i_space=0.0,
                last_i_time=est.i_time,
                last_c_burn=self.physics.idle_cost_per_beat,
                last_sq=est.sq_survival,
                latent_dim=self.physics.latent_dim,
            )
            act = br0.mind.act(
                obs,
                null_sem=br0.spacetime.world_sem_mean.cpu().numpy(),
                force_mode=force_mode,
                route_substrate=self.auto_route_substrate,
            )

            omi_cost = MetabolicCost(substrate="idle", c_scalar=self.physics.idle_cost_per_beat)
            if act.mode == MODE_EXPRESS and allow_spontaneous_express:
                # Autonomous self-activation across silence (even in an initially quiet room!)
                omi_text, omi_meta, omi_cost = self._express_outward(
                    act.z_act, act.substrate_idx, act.action_feat
                )
                now_after = self.now()
                omi_msg = ChatMessage(
                    id=self._next_id,
                    kind="omi",
                    sender="omi",
                    text=omi_text,
                    t_rel=now_after,
                    dt_prev=max(0.05, now_after - self.last_event_t),
                    substrate=omi_cost.substrate,
                    meta={**omi_meta, "spontaneous": True},
                )
                self._next_id += 1
                self._append_message(omi_msg)
                self.last_event_t = now_after
                self.last_omi_speak_t = now_after
            elif act.mode == MODE_SELF_PLAY:
                c_self = self._run_internal_rehearsal()
                omi_cost = MetabolicCost(substrate="internal_rehearsal", c_scalar=c_self)

            # Anti-wireheading: internal self-play mints strictly 0.0 external I_rel!
            i_eff = 0.0 if act.mode == MODE_SELF_PLAY else est.i_rel
            j_net = i_eff - self.physics.metabolic_beta * float(omi_cost.c_scalar)
            br0.mind.assign_last_reward(j_net)
            br0.last_mode = act.mode_name
            br0.last_ci_rev = act.ci_peer_to_omi
            br0.last_sq = est.sq_survival
            self._update_branch_status(br0)

            self.step_count += 1
            self.cum_i_rel += i_eff
            self.cum_cost += float(omi_cost.c_scalar)
            self.cum_j += j_net
            self.last_cost = omi_cost

            metrics = {
                "i_space": 0.0,
                "i_time": round(est.i_time, 4),
                "i_silence_log_ratio": round(est.i_silence_log_ratio, 4),
                "i_rel": round(i_eff, 4),
                "c_burn": round(float(omi_cost.c_scalar), 4),
                "j_net": round(j_net, 4),
                "sq_survival": round(est.sq_survival, 4),
                "sp_survival": round(est.sp_survival, 4),
                "mu_tau": round(est.mu_tau, 4),
                "sigma_tau": round(est.sigma_tau, 4),
                "expected_wait_sec": round(est.expected_wait_sec, 2),
                "ci_omi_to_peer": round(est.ci_omi_to_peer, 4),
                "ci_peer_to_omi": round(act.ci_peer_to_omi, 4),
                "mode": act.mode_name,
                "mode_probs": act.mode_probs,
                "z_act": [round(float(v), 4) for v in act.z_act.tolist()],
            }
            self.last_metrics = metrics
            self._record_telemetry(now_t, act.mode_name, metrics)
            if len(br0.mind.buffer) >= self.rl_cfg.online_update_every:
                br0.mind.update_ppo(epochs=2)
            return self.snapshot()

    def advance_clock(self, seconds: float) -> dict[str, Any]:
        """Lab helper for programmatic tests/evals to advance virtual continuous time without sleeping."""
        dt = max(1.0, float(seconds))
        with self._lock:
            self.time_offset_sec += dt
            return self.tick_continuous(allow_spontaneous_express=False)

    def set_substrate(self, name: str) -> dict[str, Any]:
        with self._lock:
            if name == "auto":
                self.auto_route_substrate = True
            else:
                self.auto_route_substrate = False
                self.router.set_active(name)
            self.logger.log("substrate_switch", {"active": self.router.active_name, "auto": self.auto_route_substrate})
            return self.snapshot()

    def configure_api(self, *, provider: str, model_id: str, base_url: str = "", api_key: str = "", activate: bool = True) -> dict[str, Any]:
        with self._lock:
            name = self.router.register_api(provider=provider, model_id=model_id, base_url=base_url, api_key=api_key)
            if activate:
                self.auto_route_substrate = False
                self.router.set_active(name)
            return self.snapshot()

    def update_physics(self, *, metabolic_beta: float | None = None, world_cadence_rate: float | None = None) -> dict[str, Any]:
        with self._lock:
            if metabolic_beta is not None:
                self.physics.metabolic_beta = float(np.clip(metabolic_beta, 0.0, 2.0))
            if world_cadence_rate is not None:
                rate = float(np.clip(world_cadence_rate, 1e-4, 1.0))
                self.physics.world_cadence_rate = rate
                for br in self.branches:
                    br.spacetime.world_cadence_rate = rate
                    br.spacetime.mu0 = float(math.log(1.0 / rate))
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            br0 = self.primary
            elapsed_sil = self.silence_elapsed()
            curve = br0.spacetime.survival_curve(
                br0.mind.h, br0.mind.last_action_feat, prev_emb=self.last_peer_emb
            )
            with torch.no_grad():
                _, _, mu_t, sig_t = br0.spacetime.predict_params(
                    br0.mind.h, br0.mind.last_action_feat, prev_emb=self.last_peer_emb
                )
                mu_f = float(mu_t.item())
                sig_f = float(sig_t.item())
            t_q = max(1.0, elapsed_sil)
            live_sq_val = lognormal_survival_scalar(t_q, mu_f, sig_f)
            live_sp_val = lognormal_survival_scalar(t_q, br0.spacetime.mu0, br0.spacetime.sigma0)
            return {
                "app": "Omi Chat",
                "version": "11.0.0",
                "step": self.step_count,
                "t_rel": round(self.now(), 2),
                "silence_elapsed_sec": round(elapsed_sil, 2),
                "silence_elapsed_label": format_duration(elapsed_sil),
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
                },
                "ppo": dict(br0.mind.last_ppo_stats),
                "physics": self.physics.to_dict(),
                "substrate_active": "auto" if self.auto_route_substrate else self.router.active_name,
                "substrate_resolved": self.router.active_name,
                "substrates": self.router.list_info(),
                "last_cost": self.last_cost.to_dict(),
                "branches": [b.to_dict() for b in self.branches],
                "marl": dict(self.marl_stats),
                "survival_curve": curve,
                "messages": [m.to_dict() for m in self.messages[-80:]],
                "telemetry": list(self.telemetry[-80:]),
            }
