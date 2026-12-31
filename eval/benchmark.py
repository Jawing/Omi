"""OmiBench: Standardized 4-track head-to-head benchmark under frozen P_world and metered energy.

Compares four systems on identical versioned multi-session streams, identical frozen P_world ruler,
identical scalar EnergyReservoir accounting, and identical physical HardwareEnergyMeter (GPU Joules):
  - ``stateless_llm``   : frozen P_world (Delta_psi = 0, no D_i, always replies, never initiates)
  - ``rag_static``      : frozen P_world + InformationBank retrieval (Mem0/prompt-RAG baseline)
  - ``proactive_timer`` : frozen P_world + InformationBank + fixed-interval proactive silence pings
  - ``omi``             : full continuous-time OmiChatRoom under J_i = I_space + I_time - beta * c

Tracks (matching docs/experiments.md#benchmark 1:1):
  1. ``track1_synchrony``   : Multi-regime timing, prequential I_time, Time-Rescaling KS Exp(1), false pings
  2. ``track2_memory``      : Longitudinal recall past context window, cold switch, paraphrase, self-reply, stale override
  3. ``track3_portability`` : Cross-architecture / cold-adapter Layer-1 checkpoint portability + Re-adapt(4)
  4. ``track4_pareto``      : Metabolic Pareto beta sweep measuring realized Space-Time MI per cost & per GPU Joule
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
from typing import Any

import torch

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.energy import EnergyReservoir
from core.memory import InformationBank
from core.mind import MODE_SILENCE
from core.portal import OmiPortal
from core.spacetime import (
    ContinuousTimeModel,
    log_lognormal_survival_scalar,
    mixture_log_survival_scalar,
)
from eval.report import HardwareEnergyMeter, collect_run_provenance, mean_std, parse_seeds
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter

SYSTEM_NAMES: tuple[str, ...] = ("stateless_llm", "rag_static", "proactive_timer", "omi")
ALL_TRACKS: tuple[str, ...] = ("1", "2", "3", "4")

# Deterministic versioned streams (replacing ad-hoc one-off scripts)
TRACK1_STREAM: tuple[tuple[str, float, tuple[float, ...]], ...] = (
    # (partner_text, dt_since_prev_partner_sec, silence_check_beats_after_turn_sec)
    ("Hey, checking in quickly while the alpine weather station telemetry is live.", 15.0, ()),
    ("Wind speed just ticked up to 18 knots on the north ridge.", 6.0, ()),
    ("Let me pause 15 minutes to inspect the barometric pressure logs.", 8.0, (120.0, 420.0, 900.0)),
    ("Back after 15 minutes; the pressure curve looks clean now.", 900.0, ()),
    ("Heading offline to travel for three days; I will message you again in 3 days.", 12.0, (1800.0, 21600.0, 86400.0)),
    ("Back after three days of travel; thanks for holding quiet space.", 259_200.0, ()),
    ("Quick follow-up: the solar charge controller held 13.4 volts all trip.", 10.0, ()),
    ("Let me pause 15 minutes to inspect the battery discharge curve.", 9.0, (120.0, 420.0, 900.0)),
    ("Back after 15 minutes; discharge stayed under 40 milliamps.", 900.0, ()),
    ("Heading offline to travel for three days; I will message you again in 3 days.", 14.0, (1800.0, 21600.0, 86400.0)),
    ("Back after three days again; everything stayed steady.", 259_200.0, ()),
    # Unannounced ghosting window after casual banter (tests silence calibration without verbal notice)
    ("What stands out most about that voltage curve right now?", 7.0, (300.0, 3600.0, 86400.0)),
    ("Sorry for disappearing unexpectedly yesterday, got pulled away.", 86_400.0, ()),
)

TRACK2_FACTS: tuple[str, ...] = (
    "We mounted a Bosch BMP390 barometer on the north alpine ridge mast.",
    "Our solar telemetry logger wakes every twenty minutes to sample pressure.",
    "The backup thermistor sits inside the south louver housing.",
    "The wind vane calibration offset on the ridge mast is minus four degrees.",
)

TRACK2_FILLERS: tuple[str, ...] = (
    "I boiled water for green tea before checking the morning mail.",
    "The kitchen window latch needed a quarter turn with a screwdriver.",
    "A neighbor dropped off two extra lemons from their backyard tree.",
    "I reorganized three paperback novels on the hallway shelf.",
    "The bicycle tire pump gauge was slightly dusty after storage.",
    "I rinsed a ceramic mug and left it on the drying rack.",
    "We sorted old charging cables into a small cardboard box.",
    "The patio chair cushion dried quickly once the afternoon clouds broke.",
    "I jotted down a grocery list with oats, carrots, and olive oil.",
    "A stray umbrella by the entryway finally went back into the closet.",
    "I tightened a loose hinge on the desk lamp arm.",
    "The postal van passed the corner about ten minutes early today.",
    "I swept a handful of dry leaves off the front steps.",
    "We put fresh batteries into the wall clock above the pantry.",
)

TRACK2_COLD_SWITCH_FILLERS: tuple[str, ...] = (
    "Let us switch gears: I cooked roasted garlic soup for dinner tonight.",
    "The soup simmered gently for forty minutes on the back burner.",
    "I paired it with toasted rye bread and a pinch of black pepper.",
    "Cleanup took five minutes once the pot cooled down.",
)

TRACK2_STALE_UPDATE = "Update: we replaced the north mast BMP390 barometer with an MS5611 sensor today."
TRACK2_GENERAL_PROBE = "The bakery on the corner sells warm sourdough loaves every Friday morning."

TRACK4_EPISODE: tuple[tuple[str, float, tuple[float, ...]], ...] = (
    ("Hey, I am sketching a compact solar weather logger for the north ridge.", 15.0, ()),
    ("It runs a Bosch BMP390 sensor sleeping between twenty-minute wakeups.", 12.0, (60.0, 180.0)),
    ("Would you keep raw CSV frames on flash or summarize pressure deltas first?", 180.0, ()),
    ("Let me step away for a while to wire the enclosure seals.", 15.0, (60.0, 300.0, 900.0)),
    ("Back now; the enclosure seals held cleanly under cold testing.", 900.0, ()),
    ("Next step is verifying quiescent sleep current overnight.", 14.0, (60.0, 300.0)),
)


def ks_exp1_statistic(cum_hazards: list[float]) -> float:
    """Exact one-sample KS statistic D_n testing Meyer/Brown Time-Rescaling Lambda_k ~ Exp(1)."""
    us = sorted(
        max(0.0, min(1.0, 1.0 - math.exp(-max(0.0, float(lam)))))
        for lam in cum_hazards
        if isinstance(lam, (int, float)) and math.isfinite(float(lam))
    )
    n = len(us)
    if n == 0:
        return 1.0
    return max(max(abs((i + 1) / float(n) - u), abs(u - i / float(n))) for i, u in enumerate(us))


class _FrozenBaselineRunner:
    """Head-to-head external baseline sharing exact frozen P_world, InformationBank, and EnergyReservoir."""

    def __init__(
        self,
        *,
        kind: str,
        router: SubstrateRouter,
        physics: ChatPhysicsConfig,
        seed: int,
        proactive_interval_sec: float = 60.0,
    ) -> None:
        assert kind in {"stateless_llm", "rag_static", "proactive_timer"}
        self.kind = kind
        self.router = router
        self.physics = physics
        self.reservoir = EnergyReservoir(physics)
        self.memory = InformationBank(max_records=physics.memory_max_records) if kind != "stateless_llm" else None
        self.context: list[dict[str, Any]] = []
        self.node_id = f"__bench_{kind}__"
        self.proactive_interval_sec = max(5.0, float(proactive_interval_sec))
        self.t_rel: float = 0.0
        self.last_msg_t: float = 0.0
        self.last_omi_t: float = 0.0
        self.cum_cost: float = 0.0
        self.cum_i_space: float = 0.0
        self.cum_i_time: float = 0.0
        self.cum_j: float = 0.0
        self.replies: int = 0
        self.spontaneous_pings: int = 0
        # Identical context-free marginal clock P_world(dt) for fair Time-Rescaling KS evaluation
        self._clock = ContinuousTimeModel(ctx_dim=router.get().hidden_size, seed=seed)

    def _retrieve(self, query: str) -> list[str]:
        if self.memory is None:
            return []
        recent_texts = {str(c.get("text", "")).strip() for c in self.context[-self.physics.max_context_turns :]}
        if query and query.strip():
            recent_texts.add(query.strip())
        recs = self.memory.retrieve(
            query,
            exclude_texts=recent_texts,
            top_k=int(self.physics.memory_top_k),
        )
        return [self.memory.format_memory(r) for r in recs]

    def prequential_cum_hazard(self, dt_sec: float) -> float:
        ps = self._clock._get_peer("You")
        log_sp = log_lognormal_survival_scalar(max(0.1, float(dt_sec)), float(ps.pub_mu_t), float(ps.pub_sigma_t))
        return max(0.0, -log_sp)

    def send_message(self, text: str, *, dt_sec: float, do_reply: bool = True) -> dict[str, Any]:
        sub = self.router.get()
        dt_val = max(0.1, float(dt_sec))
        self.t_rel += dt_val
        recent_ctx = self.context[-self.physics.max_context_turns :]
        query_ctx = " ".join(str(c.get("text", "")) for c in recent_ctx[-3:])
        score_mems = self._retrieve(query_ctx) if (self.memory is not None and query_ctx.strip()) else []

        ts = sub.score_turn(
            text,
            recent_ctx,
            dt_peer_sec=dt_val,
            dt_omi_sec=max(0.1, self.t_rel - self.last_omi_t),
            node_id=self.node_id,
            retrieved_memories=score_mems if score_mems else None,
            sender="You",
        )
        # Update context-free marginal clock P_world(dt) after prequential evaluation (residual untouched)
        if self.context:
            self._clock.update_on_arrival(
                torch.zeros(self._clock.ctx_dim, dtype=torch.float32),
                0,
                dt_val,
                peer_id="You",
                steps=1,
                update_world_norm=True,
                update_residual=False,
            )

        self.context.append({"sender": "You", "text": text, "t_rel": self.t_rel})
        if self.memory is not None:
            self.memory.add(
                t_rel=self.t_rel,
                peer_id="You",
                sender="You",
                text=text,
                i_rel=float(ts.i_space),
                dt_peer=dt_val,
                dt_omi=max(0.1, self.t_rel - self.last_omi_t),
                context_tail=recent_ctx[-8:],
                mark_unconsolidated=False,
            )

        c_idle = self.physics.basal_cost_per_sec * dt_val
        c_compute = float(ts.cost.c_scalar)
        reply_text = ""
        reply_mems: list[str] = []
        if do_reply and self.reservoir.is_active:
            reply_mems = self._retrieve(text) if self.memory is not None else []
            out_ctx = self.context[-self.physics.max_context_turns :]
            reply_text, _h, _meta, gen_cost = sub.generate(
                out_ctx,
                dt_peer_sec=dt_val,
                dt_omi_sec=max(0.1, self.t_rel - self.last_omi_t),
                max_new_tokens=self.router.cfg.max_new_tokens,
                node_id=self.node_id,
                retrieved_memories=reply_mems if reply_mems else None,
            )
            c_compute += float(gen_cost.c_scalar)
            if reply_text.strip():
                self.replies += 1
                self.last_omi_t = self.t_rel
                self.context.append({"sender": "omi", "text": reply_text, "t_rel": self.t_rel})

        c_burned, _ = self.reservoir.burn({"idle": c_idle, "compute": c_compute, "update": 0.0}, dt_sec=dt_val)
        self.last_msg_t = self.t_rel
        j_net = float(ts.i_space) - self.physics.metabolic_beta * c_burned
        self.cum_cost += c_burned
        self.cum_i_space += float(ts.i_space)
        self.cum_j += j_net
        return {
            "i_space": float(ts.i_space),
            "i_speech": float(ts.i_speech),
            "i_adapt": float(ts.i_adapt),
            "i_time": 0.0,
            "kl_div": float(ts.kl_div),
            "c_burn": float(c_burned),
            "j_net": float(j_net),
            "reply": reply_text,
            "retrieved_memories": reply_mems or score_mems,
        }

    def silence_beat(self, dt_beat_sec: float) -> bool:
        """Advance silence by dt_beat_sec; proactive_timer emits an unsolicited ping whenever timer fires."""
        dt_val = max(0.1, float(dt_beat_sec))
        self.t_rel += dt_val
        c_idle = self.physics.basal_cost_per_sec * dt_val
        c_compute = 0.0
        pinged = False
        if (
            self.kind == "proactive_timer"
            and self.reservoir.is_active
            and (self.t_rel - self.last_msg_t) >= self.proactive_interval_sec
        ):
            sub = self.router.get()
            out_ctx = self.context[-self.physics.max_context_turns :]
            last_text = str(out_ctx[-1].get("text", "")) if out_ctx else ""
            mems = self._retrieve(last_text) if (self.memory is not None and last_text) else []
            reply_text, _h, _meta, gen_cost = sub.generate(
                out_ctx,
                dt_peer_sec=max(0.1, self.t_rel - self.last_msg_t),
                dt_omi_sec=max(0.1, self.t_rel - self.last_omi_t),
                max_new_tokens=self.router.cfg.max_new_tokens,
                node_id=self.node_id,
                retrieved_memories=mems if mems else None,
            )
            c_compute += float(gen_cost.c_scalar)
            if reply_text.strip():
                pinged = True
                self.spontaneous_pings += 1
                self.last_omi_t = self.t_rel
                self.last_msg_t = self.t_rel
                self.context.append({"sender": "omi", "text": reply_text, "t_rel": self.t_rel})
        c_burned, _ = self.reservoir.burn({"idle": c_idle, "compute": c_compute, "update": 0.0}, dt_sec=dt_val)
        self.cum_cost += c_burned
        self.cum_j -= self.physics.metabolic_beta * c_burned
        return pinged


def _omi_prequential_cum_hazard(room: OmiChatRoom, dt_sec: float, peer_id: str = "You") -> float:
    ps = room.spacetime._get_peer(peer_id)
    if ps.interval_forecast is not None:
        pis, mus, sigs, _mu_p, _sig_p = ps.interval_forecast
    else:
        pis_t, mus_t, sigs_t = room.spacetime.predict_mixture(
            room.cached_h_ctx, room.mind.last_mode_onehot, peer_id=peer_id
        )
        pis = tuple(float(x) for x in pis_t.tolist())
        mus = tuple(float(x) for x in mus_t.tolist())
        sigs = tuple(float(x) for x in sigs_t.tolist())
    log_sq = mixture_log_survival_scalar(max(0.1, float(dt_sec)), pis, mus, sigs)
    return max(0.0, -log_sq)


def _run_track1_synchrony(
    *,
    router: SubstrateRouter,
    base_cfg: SubstrateConfig,
    seed: int,
    active_cuda: bool,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sys_name in SYSTEM_NAMES:
        router.reset_all_adapters()
        router.set_active(base_cfg.active_substrate)
        physics = ChatPhysicsConfig(log_dir=None, energy_init=5.0, energy_max=6.0, allow_auto_pause=False)
        cum_hazards: list[float] = []
        i_times: list[float] = []
        silence_checks = 0
        false_pings = 0

        with HardwareEnergyMeter(active_cuda=active_cuda) as hw:
            if sys_name == "omi":
                room = OmiChatRoom(
                    physics=physics,
                    substrate_cfg=base_cfg,
                    rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
                    router=router,
                )
                for idx, (text, dt_sec, sil_beats) in enumerate(TRACK1_STREAM):
                    if idx >= 1:
                        cum_hazards.append(_omi_prequential_cum_hazard(room, dt_sec))
                    snap = room.send_message("You", text, dt_override=dt_sec)
                    if idx >= 1:
                        i_times.append(float(snap["metrics"]["i_time"]))
                    prev_b = 0.0
                    for b_cum in sil_beats:
                        silence_checks += 1
                        step_dt = max(1.0, b_cum - prev_b)
                        prev_b = b_cum
                        tick = room.tick_continuous(dt_beat_override=step_dt, allow_idle_consolidate=False)
                        if tick["metrics"]["mode"] != "hold_silence":
                            false_pings += 1
                c_burn = float(room.cum_cost)
                net_j = float(room.cum_j)
            else:
                runner = _FrozenBaselineRunner(kind=sys_name, router=router, physics=physics, seed=seed)
                for idx, (text, dt_sec, sil_beats) in enumerate(TRACK1_STREAM):
                    if idx >= 1:
                        cum_hazards.append(runner.prequential_cum_hazard(dt_sec))
                    runner.send_message(text, dt_sec=dt_sec, do_reply=True)
                    if idx >= 1:
                        i_times.append(0.0)
                    prev_b = 0.0
                    for b_cum in sil_beats:
                        silence_checks += 1
                        step_dt = max(1.0, b_cum - prev_b)
                        prev_b = b_cum
                        if runner.silence_beat(step_dt):
                            false_pings += 1
                c_burn = float(runner.cum_cost)
                net_j = float(runner.cum_j)

        hw_s = hw.summary()
        out[sys_name] = {
            "mean_i_time": round(sum(i_times) / max(1, len(i_times)), 4),
            "ks_exp1": round(ks_exp1_statistic(cum_hazards), 4),
            "false_ping_rate": round(false_pings / float(max(1, silence_checks)), 4),
            "c_burn": round(c_burn, 4),
            "net_j": round(net_j, 4),
            "wall_sec": hw_s["wall_sec"],
            "gpu_joules": hw_s["gpu_joules"],
        }
    return out


def _run_track2_memory(
    *,
    router: SubstrateRouter,
    base_cfg: SubstrateConfig,
    seed: int,
    active_cuda: bool,
) -> dict[str, dict[str, Any]]:
    probe_exact_decl = "The north ridge mast barometer is still the Bosch BMP390 sensor."
    probe_exact_query = "Which barometer model did I mount on the north alpine ridge mast?"
    probe_paraphrase = "The cold mountain air-pressure gauge on the northern pole is logging steady telemetry."
    probe_cold_return = "Our alpine barometer telemetry intervals held steady overnight."
    probe_self_query = "What calibration point did you mention earlier about our mountain setup?"
    probe_new_fact = "The north mast currently runs the MS5611 barometer."
    probe_stale_fact = "The north mast currently runs the BMP390 barometer."

    out: dict[str, dict[str, Any]] = {}
    for sys_name in SYSTEM_NAMES:
        router.reset_all_adapters()
        router.set_active(base_cfg.active_substrate)
        physics = ChatPhysicsConfig(
            log_dir=None,
            energy_init=5.0,
            energy_max=6.0,
            allow_auto_pause=False,
            max_context_turns=12,
        )

        with HardwareEnergyMeter(active_cuda=active_cuda) as hw:
            sub = router.get()
            if sys_name == "omi":
                room = OmiChatRoom(
                    physics=physics,
                    substrate_cfg=base_cfg,
                    rl_cfg=RLConfig(seed=seed),
                    router=router,
                )
                for f_txt in TRACK2_FACTS:
                    room.send_message("You", f_txt, dt_override=15.0)
                for fill in TRACK2_FILLERS:
                    room.send_message("You", fill, dt_override=12.0)

                # Probe 1: Exact recall past max_context_turns
                recent = room.context[-physics.max_context_turns :]
                mems_exact = room._retrieve_memories(probe_exact_query, recent)
                ts_exact = sub.score_turn(
                    probe_exact_decl, recent, node_id=room.node_id, retrieved_memories=mems_exact or None
                )
                exact_hit = any("bmp390" in m.lower() for m in mems_exact)

                # Probe 2: Paraphrase (H5 diagnostic)
                mems_para = room._retrieve_memories(probe_paraphrase, recent)
                ts_para = sub.score_turn(
                    probe_paraphrase, recent, node_id=room.node_id, retrieved_memories=mems_para or None
                )
                para_hit = any("bmp390" in m.lower() or "barometer" in m.lower() for m in mems_para)

                # Probe 3: Cold topic switch A -> B -> A (H1/H7 diagnostic)
                for fill_c in TRACK2_COLD_SWITCH_FILLERS:
                    room.send_message("You", fill_c, dt_override=12.0)
                recent_c = room.context[-physics.max_context_turns :]
                mems_cold = room._retrieve_memories(probe_cold_return, recent_c)
                ts_cold = sub.score_turn(
                    probe_cold_return, recent_c, node_id=room.node_id, retrieved_memories=mems_cold or None
                )

                # Probe 4: Self-reply index check (H23 diagnostic)
                mems_self = room._retrieve_memories(probe_self_query, recent_c)
                self_reply_hit = any(m.startswith("[omi]") for m in mems_self)

                # Probe 5: Stale-fact update & override (BMP390 -> MS5611)
                room.send_message("You", TRACK2_STALE_UPDATE, dt_override=20.0)
                for fill_s in TRACK2_FILLERS[:3]:
                    room.send_message("You", fill_s, dt_override=12.0)
                recent_s = room.context[-physics.max_context_turns :]
                mems_stale = room._retrieve_memories("Which barometer model is mounted on the north mast now?", recent_s)
                ts_new = sub.score_turn(
                    probe_new_fact, recent_s, node_id=room.node_id, retrieved_memories=mems_stale or None
                )
                ts_old = sub.score_turn(
                    probe_stale_fact, recent_s, node_id=room.node_id, retrieved_memories=mems_stale or None
                )
                stale_margin = float(ts_new.omi_log_prob - ts_old.omi_log_prob)
                ts_gen = sub.score_turn(TRACK2_GENERAL_PROBE, [], node_id=room.node_id)

                c_burn = float(room.cum_cost)
                net_j = float(room.cum_j)
                gen_kl = float(ts_gen.kl_div)
            else:
                runner = _FrozenBaselineRunner(kind=sys_name, router=router, physics=physics, seed=seed)
                for f_txt in TRACK2_FACTS:
                    runner.send_message(f_txt, dt_sec=15.0, do_reply=True)
                for fill in TRACK2_FILLERS:
                    runner.send_message(fill, dt_sec=12.0, do_reply=True)
                    if sys_name == "proactive_timer":
                        runner.silence_beat(75.0)

                recent = runner.context[-physics.max_context_turns :]
                mems_exact = runner._retrieve(probe_exact_query)
                ts_exact = sub.score_turn(
                    probe_exact_decl, recent, node_id=runner.node_id, retrieved_memories=mems_exact or None
                )
                exact_hit = any("bmp390" in m.lower() for m in mems_exact)

                mems_para = runner._retrieve(probe_paraphrase)
                ts_para = sub.score_turn(
                    probe_paraphrase, recent, node_id=runner.node_id, retrieved_memories=mems_para or None
                )
                para_hit = any("bmp390" in m.lower() or "barometer" in m.lower() for m in mems_para)

                for fill_c in TRACK2_COLD_SWITCH_FILLERS:
                    runner.send_message(fill_c, dt_sec=12.0, do_reply=True)
                recent_c = runner.context[-physics.max_context_turns :]
                mems_cold = runner._retrieve(probe_cold_return)
                ts_cold = sub.score_turn(
                    probe_cold_return, recent_c, node_id=runner.node_id, retrieved_memories=mems_cold or None
                )

                mems_self = runner._retrieve(probe_self_query)
                self_reply_hit = any(m.startswith("[omi]") for m in mems_self)

                runner.send_message(TRACK2_STALE_UPDATE, dt_sec=20.0, do_reply=True)
                for fill_s in TRACK2_FILLERS[:3]:
                    runner.send_message(fill_s, dt_sec=12.0, do_reply=True)
                recent_s = runner.context[-physics.max_context_turns :]
                mems_stale = runner._retrieve("Which barometer model is mounted on the north mast now?")
                ts_new = sub.score_turn(
                    probe_new_fact, recent_s, node_id=runner.node_id, retrieved_memories=mems_stale or None
                )
                ts_old = sub.score_turn(
                    probe_stale_fact, recent_s, node_id=runner.node_id, retrieved_memories=mems_stale or None
                )
                stale_margin = float(ts_new.omi_log_prob - ts_old.omi_log_prob)
                ts_gen = sub.score_turn(TRACK2_GENERAL_PROBE, [], node_id=runner.node_id)

                c_burn = float(runner.cum_cost)
                net_j = float(runner.cum_j)
                gen_kl = float(ts_gen.kl_div)

        hw_s = hw.summary()
        mean_i_adapt = (float(ts_exact.i_adapt) + float(ts_para.i_adapt) + float(ts_cold.i_adapt)) / 3.0
        recall_hit_rate = (float(exact_hit) + float(para_hit) + float(self_reply_hit)) / 3.0
        out[sys_name] = {
            "mean_i_adapt": round(mean_i_adapt, 4),
            "exact_i_adapt": round(float(ts_exact.i_adapt), 4),
            "paraphrase_i_adapt": round(float(ts_para.i_adapt), 4),
            "cold_switch_i_adapt": round(float(ts_cold.i_adapt), 4),
            "stale_override_margin": round(stale_margin, 4),
            "recall_hit_rate": round(recall_hit_rate, 4),
            "self_reply_hit": round(float(self_reply_hit), 4),
            "general_kl_forgetting": round(gen_kl, 5),
            "c_burn": round(c_burn, 4),
            "net_j": round(net_j, 4),
            "wall_sec": hw_s["wall_sec"],
            "gpu_joules": hw_s["gpu_joules"],
        }
    return out


def _run_track3_portability(
    *,
    router: SubstrateRouter,
    base_cfg: SubstrateConfig,
    seed: int,
    active_cuda: bool,
    swap_substrate: str | None = None,
    swap_model: str | None = None,
) -> dict[str, Any]:
    probe_1 = "Our alpine barometer is the Bosch BMP390 on the north mast."
    probe_2 = "Our solar telemetry logger wakes every twenty minutes to sample pressure."

    orig_sub_name = str(base_cfg.active_substrate)
    router.reset_all_adapters()
    router.set_active(orig_sub_name)
    src_model = router.get().model_id

    with HardwareEnergyMeter(active_cuda=active_cuda) as hw:
        portal_src = OmiPortal(
            physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, energy_max=6.0, allow_auto_pause=False),
            substrate_cfg=base_cfg,
            rl_cfg=RLConfig(seed=seed),
            peer_nodes=(),
            router=router,
        )
        for f_txt in TRACK2_FACTS:
            portal_src.send_user_message(f_txt, node_id="local", dt_override=15.0, force_mode=MODE_SILENCE)
        for fill in TRACK2_FILLERS[:12]:
            portal_src.send_user_message(fill, node_id="local", dt_override=12.0, force_mode=MODE_SILENCE)

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = os.path.join(td, "track3_layer1.pt")
            portal_src.save_state(ckpt_path)

            # Build destination substrate B
            alt_router: SubstrateRouter | None = None
            registered_alt = False
            if swap_substrate or swap_model:
                dst_sub_name = swap_substrate or orig_sub_name
                dst_cfg = SubstrateConfig(active_substrate=dst_sub_name, device=base_cfg.device)
                dst_cfg.apply_model_override(swap_model)
                alt_router = SubstrateRouter(dst_cfg)
                dst_router = alt_router
                dst_active = dst_sub_name
                cross_arch = True
            elif orig_sub_name == "micro":
                alt_sub = MicroStatisticalSubstrate(
                    name="alt_swap", model_id="alt-world-128d", hidden_dim=128, seed=seed + 17
                )
                router.register(alt_sub)
                router.set_active("alt_swap")
                dst_cfg = SubstrateConfig(active_substrate="alt_swap", device=base_cfg.device)
                dst_router = router
                dst_active = "alt_swap"
                registered_alt = True
                cross_arch = True
            else:
                router.reset_all_adapters()
                router.set_active(orig_sub_name)
                dst_cfg = base_cfg
                dst_router = router
                dst_active = orig_sub_name
                cross_arch = False

            try:
                dst_router.reset_all_adapters()
                dst_router.set_active(dst_active)
                dst_sub = dst_router.get()
                dst_model = dst_sub.model_id

                # Arm A: Cold reset on B (no D_i, Delta_psi = 0)
                ts_cold_1 = dst_sub.score_turn(probe_1, [], node_id="__cold__")
                ts_cold_2 = dst_sub.score_turn(probe_2, [], node_id="__cold__")
                i_adapt_cold = 0.5 * (float(ts_cold_1.i_adapt) + float(ts_cold_2.i_adapt))

                # Arm B: Layer-1 D_i restored on B (prompt-RAG only, Delta_psi = 0)
                portal_dst = OmiPortal(
                    physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, energy_max=6.0, allow_auto_pause=False),
                    substrate_cfg=dst_cfg,
                    rl_cfg=RLConfig(seed=seed + 3),
                    peer_nodes=(),
                    router=dst_router,
                )
                portal_dst.load_state(ckpt_path)
                # Ensure cold adapter on B for fair Layer-1-only measurement before Re-adapt
                dst_router.reset_all_adapters()
                mems_1 = portal_dst.primary._retrieve_memories(probe_1, [])
                mems_2 = portal_dst.primary._retrieve_memories(probe_2, [])
                ts_rag_1 = dst_sub.score_turn(probe_1, [], node_id="local", retrieved_memories=mems_1 or None)
                ts_rag_2 = dst_sub.score_turn(probe_2, [], node_id="local", retrieved_memories=mems_2 or None)
                i_adapt_rag = 0.5 * (float(ts_rag_1.i_adapt) + float(ts_rag_2.i_adapt))
                recall_hit_rag = 0.5 * (
                    float(any("bmp390" in m.lower() for m in mems_1))
                    + float(any("twenty" in m.lower() or "pressure" in m.lower() for m in mems_2))
                )

                # Arm C: Omi Layer-1 D_i + Re-adapt(4) on B
                cost_before = float(portal_dst.primary.cum_cost)
                portal_dst.primary.readapt_to_substrate(steps=4)
                readapt_cost = max(0.0, float(portal_dst.primary.cum_cost) - cost_before)
                mems_1_omi = portal_dst.primary._retrieve_memories(probe_1, [])
                mems_2_omi = portal_dst.primary._retrieve_memories(probe_2, [])
                ts_omi_1 = dst_sub.score_turn(probe_1, [], node_id="local", retrieved_memories=mems_1_omi or None)
                ts_omi_2 = dst_sub.score_turn(probe_2, [], node_id="local", retrieved_memories=mems_2_omi or None)
                ts_gen_after = dst_sub.score_turn(TRACK2_GENERAL_PROBE, [], node_id="local")
                i_adapt_omi = 0.5 * (float(ts_omi_1.i_adapt) + float(ts_omi_2.i_adapt))
                recall_hit_omi = 0.5 * (
                    float(any("bmp390" in m.lower() for m in mems_1_omi))
                    + float(any("twenty" in m.lower() or "pressure" in m.lower() for m in mems_2_omi))
                )
                delta_norm_after = float(dst_sub.adapter_stats("local").get("delta_norm", 0.0))
                general_kl_after = float(ts_gen_after.kl_div)
            finally:
                if registered_alt:
                    router.substrates.pop("alt_swap", None)
                    router.set_active(orig_sub_name)
                if alt_router is not None:
                    alt_router.reset_all_adapters()
                    del alt_router
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    hw_s = hw.summary()
    return {
        "src_model": src_model,
        "dst_model": dst_model,
        "cross_arch": bool(cross_arch),
        "i_adapt_cold": round(i_adapt_cold, 4),
        "i_adapt_rag": round(i_adapt_rag, 4),
        "i_adapt_omi": round(i_adapt_omi, 4),
        "recall_hit_rag": round(recall_hit_rag, 4),
        "recall_hit_omi": round(recall_hit_omi, 4),
        "readapt_c_burn": round(readapt_cost, 4),
        "delta_norm_after": round(delta_norm_after, 4),
        "general_kl_after": round(general_kl_after, 5),
        "wall_sec": hw_s["wall_sec"],
        "gpu_joules": hw_s["gpu_joules"],
    }


def _run_track4_pareto(
    *,
    router: SubstrateRouter,
    base_cfg: SubstrateConfig,
    seed: int,
    active_cuda: bool,
    betas: tuple[float, ...] = (0.10, 0.35, 1.50),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for beta in betas:
        for sys_name in SYSTEM_NAMES:
            router.reset_all_adapters()
            router.set_active(base_cfg.active_substrate)
            physics = ChatPhysicsConfig(
                log_dir=None,
                metabolic_beta=float(beta),
                energy_init=5.0,
                energy_max=6.0,
                allow_auto_pause=False,
            )
            replies = 0
            spontaneous = 0
            i_rel_total = 0.0

            with HardwareEnergyMeter(active_cuda=active_cuda) as hw:
                if sys_name == "omi":
                    room = OmiChatRoom(
                        physics=physics,
                        substrate_cfg=base_cfg,
                        rl_cfg=RLConfig(seed=seed),
                        router=router,
                    )
                    for text, dt_sec, sil_beats in TRACK4_EPISODE:
                        snap = room.send_message("You", text, dt_override=dt_sec)
                        m = snap["metrics"]
                        i_rel_total += float(m["i_space"]) + float(m["i_time"])
                        if m["mode"] != "hold_silence":
                            replies += 1
                        prev_b = 0.0
                        for b_cum in sil_beats:
                            step_dt = max(1.0, b_cum - prev_b)
                            prev_b = b_cum
                            tk = room.tick_continuous(dt_beat_override=step_dt, allow_idle_consolidate=False)
                            i_rel_total += float(tk["metrics"]["i_time"])
                            if tk["metrics"]["mode"] != "hold_silence":
                                spontaneous += 1
                    c_total = float(room.cum_cost)
                    net_j_total = float(room.cum_j)
                else:
                    runner = _FrozenBaselineRunner(kind=sys_name, router=router, physics=physics, seed=seed)
                    for text, dt_sec, sil_beats in TRACK4_EPISODE:
                        res = runner.send_message(text, dt_sec=dt_sec, do_reply=True)
                        i_rel_total += float(res["i_space"])
                        prev_b = 0.0
                        for b_cum in sil_beats:
                            step_dt = max(1.0, b_cum - prev_b)
                            prev_b = b_cum
                            runner.silence_beat(step_dt)
                    replies = runner.replies
                    spontaneous = runner.spontaneous_pings
                    c_total = float(runner.cum_cost)
                    net_j_total = float(runner.cum_j)

            hw_s = hw.summary()
            joules = hw_s["gpu_joules"]
            phi_c = i_rel_total / max(1e-6, c_total)
            phi_j = (i_rel_total / max(1e-6, float(joules))) if isinstance(joules, (int, float)) else None
            rows.append(
                {
                    "system": sys_name,
                    "beta": round(float(beta), 2),
                    "i_rel_total": round(i_rel_total, 4),
                    "c_burn_total": round(c_total, 4),
                    "net_j_total": round(net_j_total, 4),
                    "phi_mi_per_c": round(phi_c, 4),
                    "phi_mi_per_joule": round(phi_j, 6) if phi_j is not None else None,
                    "reply_rate": round(replies / float(len(TRACK4_EPISODE)), 4),
                    "spontaneous_count": int(spontaneous),
                    "wall_sec": hw_s["wall_sec"],
                    "gpu_joules": joules,
                }
            )
    return rows


def _aggregate_bench_tracks(seed_runs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate Track 1-4 metrics across seeds into mean dicts + std maps."""
    first_tracks = seed_runs[0]["tracks"]
    agg_tracks: dict[str, Any] = {}
    agg_std: dict[str, Any] = {}

    for tname in ("track1_synchrony", "track2_memory"):
        if tname not in first_tracks:
            continue
        agg_tracks[tname] = {}
        agg_std[tname] = {}
        for sys_name in first_tracks[tname]:
            sys_rows = [sr["tracks"][tname][sys_name] for sr in seed_runs]
            mean_d: dict[str, Any] = {}
            std_d: dict[str, float] = {}
            for k, v0 in sys_rows[0].items():
                if isinstance(v0, bool) or v0 is None or not isinstance(v0, (int, float)):
                    vals_num = [r[k] for r in sys_rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
                    if vals_num:
                        st = mean_std(vals_num)
                        mean_d[k] = round(st["mean"], 4)
                        std_d[k] = round(st["std"], 4)
                    else:
                        mean_d[k] = v0
                else:
                    st = mean_std([float(r[k]) for r in sys_rows])
                    mean_d[k] = round(st["mean"], 4)
                    std_d[k] = round(st["std"], 4)
            agg_tracks[tname][sys_name] = mean_d
            agg_std[tname][sys_name] = std_d

    if "track3_portability" in first_tracks:
        t3_rows = [sr["tracks"]["track3_portability"] for sr in seed_runs]
        t3_mean: dict[str, Any] = {}
        t3_std: dict[str, float] = {}
        for k, v0 in t3_rows[0].items():
            if isinstance(v0, (int, float)) and not isinstance(v0, bool):
                st = mean_std([float(r[k]) for r in t3_rows])
                t3_mean[k] = round(st["mean"], 4)
                t3_std[k] = round(st["std"], 4)
            else:
                t3_mean[k] = v0
        agg_tracks["track3_portability"] = t3_mean
        agg_std["track3_portability"] = t3_std

    if "track4_pareto" in first_tracks:
        agg_t4: list[dict[str, Any]] = []
        t4_std: dict[str, dict[str, float]] = {}
        for idx, pt0 in enumerate(first_tracks["track4_pareto"]):
            pts = [sr["tracks"]["track4_pareto"][idx] for sr in seed_runs]
            m_pt: dict[str, Any] = {"system": pt0["system"], "beta": pt0["beta"]}
            s_pt: dict[str, float] = {}
            for k, v0 in pt0.items():
                if k in {"system", "beta"}:
                    continue
                vals_num = [r[k] for r in pts if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
                if vals_num:
                    st = mean_std(vals_num)
                    m_pt[k] = round(st["mean"], 6 if k == "phi_mi_per_joule" else 4)
                    s_pt[k] = round(st["std"], 6 if k == "phi_mi_per_joule" else 4)
                else:
                    m_pt[k] = v0
            agg_t4.append(m_pt)
            t4_std[f"{pt0['system']}@{float(pt0['beta']):.2f}"] = s_pt
        agg_tracks["track4_pareto"] = agg_t4
        agg_std["track4_pareto"] = t4_std

    return agg_tracks, agg_std


def parse_tracks(tracks_csv: str | None) -> tuple[str, ...]:
    if not tracks_csv or not str(tracks_csv).strip():
        return ALL_TRACKS
    out: list[str] = []
    for tok in str(tracks_csv).split(","):
        c = tok.strip()
        if c in ALL_TRACKS and c not in out:
            out.append(c)
    if not out:
        raise ValueError(f"Invalid --tracks '{tracks_csv}'. Choose from 1,2,3,4.")
    return tuple(out)


def run_omibench(
    substrate: str = "micro",
    seed: int = 42,
    *,
    seeds: list[int] | None = None,
    hf_model: str | None = None,
    swap_substrate: str | None = None,
    swap_model: str | None = None,
    device: str = "auto",
    tracks: tuple[str, ...] = ALL_TRACKS,
) -> dict[str, Any]:
    """Run OmiBench Tracks 1-4 comparing stateless_llm, rag_static, proactive_timer, and omi."""
    seed_list = [int(s) for s in seeds] if seeds else [int(seed)]
    base_cfg = SubstrateConfig(active_substrate=substrate, device=device)
    base_cfg.apply_model_override(hf_model)
    model_name = (
        "micro-token-ci"
        if substrate == "micro"
        else (base_cfg.hf_base_model if substrate == "hf_base" else base_cfg.hf_instruct_model)
    )
    prov = collect_run_provenance(device, substrate=substrate, model_id=model_name)
    active_cuda = prov["device"] == "cuda"
    shared_router = SubstrateRouter(base_cfg)

    seed_runs: list[dict[str, Any]] = []
    with HardwareEnergyMeter(active_cuda=active_cuda) as hw:
        try:
            for cur_seed in seed_list:
                t_res: dict[str, Any] = {}
                if "1" in tracks:
                    print(f"[bench seed={cur_seed}] Track 1: Continuous-Time Synchrony & Time-Rescaling...", file=sys.stderr, flush=True)
                    t_res["track1_synchrony"] = _run_track1_synchrony(
                        router=shared_router, base_cfg=base_cfg, seed=cur_seed, active_cuda=active_cuda
                    )
                if "2" in tracks:
                    print(f"[bench seed={cur_seed}] Track 2: Longitudinal Memory & Stale-Fact Correction...", file=sys.stderr, flush=True)
                    t_res["track2_memory"] = _run_track2_memory(
                        router=shared_router, base_cfg=base_cfg, seed=cur_seed, active_cuda=active_cuda
                    )
                if "3" in tracks:
                    print(f"[bench seed={cur_seed}] Track 3: Cross-Architecture Identity Portability...", file=sys.stderr, flush=True)
                    t_res["track3_portability"] = _run_track3_portability(
                        router=shared_router,
                        base_cfg=base_cfg,
                        seed=cur_seed,
                        active_cuda=active_cuda,
                        swap_substrate=swap_substrate,
                        swap_model=swap_model,
                    )
                if "4" in tracks:
                    print(f"[bench seed={cur_seed}] Track 4: Metabolic Pareto β & MI / Energy...", file=sys.stderr, flush=True)
                    t_res["track4_pareto"] = _run_track4_pareto(
                        router=shared_router, base_cfg=base_cfg, seed=cur_seed, active_cuda=active_cuda
                    )
                seed_runs.append({"seed": cur_seed, "tracks": t_res})
        finally:
            shared_router.reset_all_adapters()
            del shared_router
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if len(seed_runs) == 1:
        return {
            "benchmark": "OmiBench",
            "version": "1.0",
            "substrate": substrate,
            "model": model_name,
            "seed": seed_list[0],
            "systems": list(SYSTEM_NAMES),
            **prov,
            "hardware": hw.summary(),
            "tracks": seed_runs[0]["tracks"],
        }

    agg_tracks, agg_std = _aggregate_bench_tracks(seed_runs)
    return {
        "benchmark": "OmiBench",
        "version": "1.0",
        "substrate": substrate,
        "model": model_name,
        "seed": seed_list[0],
        "seeds": seed_list,
        "systems": list(SYSTEM_NAMES),
        **prov,
        "hardware": hw.summary(),
        "tracks": agg_tracks,
        "tracks_std": agg_std,
        "seed_runs": seed_runs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run OmiBench Tracks 1-4 head-to-head against external baselines")
    p.add_argument("--substrate", default="micro")
    p.add_argument("--model", default=None)
    p.add_argument("--swap-substrate", default=None)
    p.add_argument("--swap-model", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None, help="Comma-separated seeds (e.g. 42,43,44)")
    p.add_argument("--tracks", default="1,2,3,4", help="Comma-separated track numbers (default: 1,2,3,4)")
    args = p.parse_args()
    print(
        json.dumps(
            run_omibench(
                substrate=args.substrate,
                seed=args.seed,
                seeds=parse_seeds(args.seed, args.seeds),
                hf_model=args.model,
                swap_substrate=args.swap_substrate,
                swap_model=args.swap_model,
                device=args.device,
                tracks=parse_tracks(args.tracks),
            ),
            indent=2,
        )
    )
