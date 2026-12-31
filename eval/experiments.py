"""Comprehensive verification suite covering all core theoretical and architectural basis cases.

Experiments (runnable on both deterministic `micro` and real open-weight `hf_instruct`):
  1. Informed 3-day pause vs. unannounced silence + exact timing interval telescoping
  2. Coherent structured dialogue vs. random noise under bounded energy
  3. Repetition / spam immunity ("l" every 0.5s drives I ~ 0, J < 0, drains energy)
  4. Closed-loop uncancelled I(B -> A): interactive engagement vs. ignored monologue (free 2-mode RL)
  5. Quiet idle consolidation inside hold_silence (zero fake external MI) & timing drift recovery
  6. Persistent Information Bank (D_i) long-range retrieval, cross-agent knowledge exchange & peer isolation
  7. Alone backoff, basal & Semi-Markov TD tick-invariance, peer-adaptive cadence, E=0 auto-pause & 0 W pause
  8. Neutral birth, online token adaptation, general-language KL retention & exact checkpoint persistence
  9. World-model hotswap across hidden dimensions, warm re-adaptation & cross-model v3 restore
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SILENCE
from core.portal import OmiPortal
from eval.report import HardwareEnergyMeter, _flatten_nums, collect_run_provenance, mean_std
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter


def _make_sub_cfg(substrate: str, hf_model: str | None = None, device: str = "auto") -> SubstrateConfig:
    cfg = SubstrateConfig(active_substrate=substrate, device=device)
    cfg.apply_model_override(hf_model)
    return cfg


def _prep_router(router: SubstrateRouter | None, substrate: str) -> SubstrateRouter | None:
    if router is not None:
        router.reset_all_adapters()
        router.set_active(substrate)
    return router


def exp_pause_vs_ghosting(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: 3-component timing mixture separates announced 3-day pauses from unannounced silence + exact telescoping."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
        router=_prep_router(router, substrate),
    )

    pause_notice = "I need some quiet space to think, I will be back in 3 days."
    pause_return = "I am back after three days, thanks for holding space."
    quick_prompt = "What stands out to you right now about our thread?"
    quick_reply = "That angle feels sharp, let us keep exploring it now."

    n_cycles = 8 if substrate == "micro" else 4
    for _ in range(n_cycles):
        room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_SILENCE)
        room.send_message("You", quick_reply, dt_override=15.0, force_mode=MODE_SILENCE)
        room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
        room.send_message("You", pause_return, dt_override=259_200.0, force_mode=MODE_SILENCE)

    room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
    est_pause_1d_direct = room.spacetime.evaluate_silence(
        room.cached_h_ctx, room.mind.last_mode_onehot, 86_400.0, peer_id="You", prev_elapsed_sec=0.0
    )

    room.spacetime.begin_interval(room.cached_h_ctx, room.mind.last_mode_onehot, peer_id="You")
    grid = [60.0, 300.0, 1200.0, 3600.0, 10800.0, 28800.0, 57600.0, 86_400.0]
    tele_sum = 0.0
    for tg in grid:
        e_sub = room.spacetime.evaluate_silence(
            room.cached_h_ctx, room.mind.last_mode_onehot, tg, peer_id="You", use_interval=True
        )
        tele_sum += e_sub.i_time
        room.spacetime.update_on_silence(room.cached_h_ctx, room.mind.last_mode_onehot, tg, peer_id="You")

    est_pause_arr_after_ticks = room.spacetime.evaluate_arrival(
        room.cached_h_ctx, room.mind.last_mode_onehot, 259_200.0, peer_id="You", use_interval=True
    )
    telescoping_err = abs((tele_sum + est_pause_arr_after_ticks.i_time) - est_pause_arr_after_ticks.i_time_full)

    room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_SILENCE)
    est_ghost_1d = room.spacetime.evaluate_silence(
        room.cached_h_ctx, room.mind.last_mode_onehot, 86_400.0, peer_id="You", prev_elapsed_sec=0.0
    )
    est_ghost_arr = room.spacetime.evaluate_arrival(
        room.cached_h_ctx, room.mind.last_mode_onehot, 259_200.0, peer_id="You"
    )

    passed = (
        est_pause_1d_direct.sq_survival > est_ghost_1d.sq_survival + 0.25
        and est_pause_arr_after_ticks.i_time_full > est_ghost_arr.i_time_full + 0.4
        and est_pause_arr_after_ticks.i_time_full > 0.0
        and telescoping_err < 1e-4
    )
    return {
        "experiment": "pause_vs_ghosting",
        "passed": bool(passed),
        "telescoping_tick_invariance_err": round(float(telescoping_err), 7),
        "informed_pause": {
            "sq_at_1d": round(est_pause_1d_direct.sq_survival, 4),
            "sp_at_1d": round(est_pause_1d_direct.sp_survival, 6),
            "arrival_i_time_3d": round(est_pause_arr_after_ticks.i_time_full, 4),
        },
        "unannounced_ghosting": {
            "sq_at_1d": round(est_ghost_1d.sq_survival, 4),
            "arrival_i_time_3d": round(est_ghost_arr.i_time_full, 4),
        },
    }


def exp_coherent_vs_noise(
    substrate: str = "micro",
    steps: int | None = None,
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: structured dialogue outperforms random noise under bounded energy."""
    rng = np.random.default_rng(seed)
    n_steps = int(steps) if steps is not None else (24 if substrate == "micro" else 10)

    def _run_partner(coherent: bool) -> dict[str, float]:
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.32, allow_auto_pause=False),
            substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
            rl_cfg=RLConfig(seed=seed, lr_policy=6e-3, lr_predictor=8e-3, online_update_every=2),
            router=_prep_router(router, substrate),
        )
        coherent_threads = [
            "Quick check: did the alpine weather station log that winter pressure drop right now?",
            "Pausing a minute to review our alpine weather station telemetry log and let the gusts settle.",
            "Quick question: is the alpine weather station anemometer holding steady on battery?",
            "Taking a quiet pause to watch the overnight barometric pressure rhythm and battery charge.",
            "Quick check: did the solar regulator balance our alpine weather station battery cleanly?",
            "Stepping back for a minute while the alpine weather station records calm winter readings.",
            "Quick question: is the alpine weather station telemetry avoiding sensor chatter now?",
            "Holding a quiet moment to let the mountain pressure telemetry stabilize before dawn.",
            "Quick check: did we finish calibrating the alpine weather station barometer sensor?",
            "Pausing a bit while our alpine weather station keeps quiet watch over the ridge.",
        ]
        alphabet = list("abcdefghijklmnopqrstuvwxyz0123456789!@#?")

        i_spaces: list[float] = []
        i_rels: list[float] = []
        j_nets: list[float] = []

        for t in range(n_steps):
            if coherent:
                msg = coherent_threads[t % len(coherent_threads)]
                dt = 12.0 + float(rng.normal(0.0, 1.0)) if (t % 2 == 1) else 90.0 + float(rng.normal(0.0, 4.0))
            else:
                words = ["".join(rng.choice(alphabet, size=int(rng.integers(3, 9)))) for _ in range(int(rng.integers(4, 9)))]
                msg = " ".join(words)
                dt = float(math.exp(rng.uniform(0.0, 11.5)))

            fm = None if substrate == "micro" else MODE_SILENCE
            snap = room.send_message("You", msg, dt_override=max(0.5, dt), force_mode=fm)
            m = snap["metrics"]
            if t >= n_steps // 3:
                i_spaces.append(float(m["i_space"]))
                i_rels.append(float(m["i_rel"]))
                j_nets.append(float(m["j_net"]))

        return {
            "mean_i_space": round(float(np.mean(i_spaces)), 4),
            "mean_i_rel": round(float(np.mean(i_rels)), 4),
            "mean_j_net": round(float(np.mean(j_nets)), 4),
        }

    coh = _run_partner(coherent=True)
    noi = _run_partner(coherent=False)
    passed = coh["mean_i_rel"] > noi["mean_i_rel"] and coh["mean_j_net"] > noi["mean_j_net"]
    return {
        "experiment": "coherent_vs_noise",
        "passed": bool(passed),
        "coherent": coh,
        "random_noise": noi,
    }


def exp_spam_and_repetition_immunity(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: spamming identical 'l' every 0.5s drives I_space ~ 0, I_time ~ 0, J_net < 0 & drains energy."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=6.0, metabolic_beta=0.35),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
        router=_prep_router(router, substrate),
    )
    e_start = room.energy
    n_spam = 24 if substrate == "micro" else 10
    late_i_space: list[float] = []
    late_i_time: list[float] = []
    late_i_rel: list[float] = []
    late_j_net: list[float] = []

    for t in range(n_spam):
        fm = MODE_EXPRESS if substrate == "micro" else MODE_SILENCE
        snap = room.send_message("You", "l", dt_override=0.5, force_mode=fm)
        m = snap["metrics"]
        if t >= n_spam // 2:
            late_i_space.append(float(m["i_space"]))
            late_i_time.append(float(m["i_time"]))
            late_i_rel.append(float(m["i_rel"]))
            late_j_net.append(float(m["j_net"]))

    e_end = room.energy
    mean_sp = float(np.mean(late_i_space))
    mean_tm = float(np.mean(late_i_time))
    mean_rel = float(np.mean(late_i_rel))
    mean_j = float(np.mean(late_j_net))

    passed = (
        abs(mean_sp) < 0.12
        and mean_tm < 0.12
        and mean_rel < 0.15
        and mean_j < 0.05
        and e_end < e_start
        and room.cost_breakdown_cum["update"] > 0.0
    )
    return {
        "experiment": "spam_and_repetition_immunity",
        "passed": bool(passed),
        "energy_start": round(e_start, 4),
        "energy_end": round(e_end, 4),
        "late_mean_i_space": round(mean_sp, 4),
        "late_mean_i_time": round(mean_tm, 4),
        "late_mean_i_rel": round(mean_rel, 4),
        "late_mean_j_net": round(mean_j, 4),
    }


def exp_closed_loop_speech_vs_ignored(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: uncancelled I(B -> A) rewards engaging dialogue and discourages speech when ignored.

    Part A (Exact counterfactual speech signal):
      Score an answered question WITH Omi's question b_1 vs WITHOUT Omi's question -> i_speech > 0 even at Delta_psi = 0!
    Part B (Closed-loop free 2-mode RL):
      - Interactive partner responds directly to Omi's utterance whenever Omi speaks -> P(speak | addressed) rises.
      - Ignored monologue partner ignores Omi's replies completely -> P(speak | addressed) falls below interactive partner.
    """
    sub_cfg = _make_sub_cfg(substrate, hf_model, device)
    probe_room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed),
        router=_prep_router(router, substrate),
    )
    sub = probe_room.router.get()
    ctx_engaged = [
        {"sender": "You", "text": "I am planning a weekend trip soon.", "t_rel": 1.0},
        {"sender": "omi", "text": "Are you heading to Kyoto or Lisbon for the trip?", "t_rel": 2.0},
    ]
    ctx_silent = [
        {"sender": "You", "text": "I am planning a weekend trip soon.", "t_rel": 1.0},
    ]
    answer_txt = "Yes, Kyoto—I want to visit the cedar shrines in Kyoto."
    ts_with_speech = sub.score_turn(answer_txt, ctx_engaged, node_id="probe")
    ts_without_speech = sub.score_turn(answer_txt, ctx_silent, node_id="probe")
    speech_signal_positive = (ts_with_speech.i_speech > 0.05) and (ts_with_speech.i_space > ts_without_speech.i_space + 0.05)

    # Closed-loop 2-mode RL comparison (free policy, no force_mode!)
    def _run_closed_loop(engaged: bool) -> dict[str, float]:
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.35, energy_init=6.0, allow_auto_pause=False),
            substrate_cfg=_make_sub_cfg("micro"),
            rl_cfg=RLConfig(seed=seed, lr_policy=1.2e-2, online_update_every=2),
        )
        topics = [
            "We are calibrating the alpine barometer today.",
            "Checking solar battery voltage on the ridge.",
            "Watching winter clouds move over the valley.",
            "Logging wind turbine speed across the pass.",
            "Inspecting thermal seals on the enclosure.",
            "Testing radio packet timing down to base.",
        ]
        ignored_notes = [
            f"memo item {k}: unrelated errand task alpha{k} beta{k} gamma{k}"
            for k in range(32)
        ]
        n_turns = 28
        speaks = 0
        for k in range(n_turns):
            last_omi = room.messages[-1].text if (room.messages and room.messages[-1].sender == "omi") else ""
            if engaged and last_omi:
                # Partner directly answers / builds upon Omi's preceding utterance b_{k-1}
                msg = f"Yes regarding {last_omi} and {topics[k % len(topics)]}"
                dt = 10.0
            elif engaged:
                msg = topics[k % len(topics)]
                dt = 35.0
            else:
                # Ignored monologue: completely ignores whatever Omi said
                msg = ignored_notes[k]
                dt = 15.0
            snap = room.send_message("You", msg, dt_override=dt)
            if snap["metrics"]["mode"] == "express_outward":
                speaks += 1
        return {
            "final_incoming_speak_prob": round(float(room.mind.last_incoming_speak_prob), 4),
            "speak_fraction": round(speaks / float(n_turns), 4),
            "mean_j": round(room.cum_j / max(1, room.step_count), 4),
        }

    inter = _run_closed_loop(engaged=True)
    ignor = _run_closed_loop(engaged=False)
    rl_separates = (
        inter["final_incoming_speak_prob"] > 0.55
        and inter["final_incoming_speak_prob"] > ignor["final_incoming_speak_prob"] + 0.12
    )
    passed = speech_signal_positive and rl_separates
    return {
        "experiment": "closed_loop_speech_vs_ignored",
        "passed": bool(passed),
        "birth_counterfactual_i_speech": round(ts_with_speech.i_speech, 4),
        "birth_i_space_with_speech": round(ts_with_speech.i_space, 4),
        "birth_i_space_without_speech": round(ts_without_speech.i_space, 4),
        "interactive_partner": inter,
        "ignored_monologue": ignor,
    }


def exp_idle_consolidation_and_drift_recovery(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: quiet idle consolidation inside hold_silence burns real energy with 0 external MI & timing drift recovers."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False, energy_init=4.0, idle_consolidate_interval_sec=5.0),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
        peer_nodes=(("peer-1", "Peer 1", True),),
        router=_prep_router(router, substrate),
    )
    agent_a = portal.primary
    agent_b = portal.nodes["peer-1"]

    phrases = [
        "We are mapping how shared cadence builds mutual predictability over time.",
        "Feedback across separate observers keeps each model grounded.",
        "When internal self-play isolates a model, external mutual information falls.",
        "Re-engaging real dialogue lets predictive alignment recover naturally.",
    ]
    n_train = 6 if substrate == "micro" else 4
    for i in range(n_train):
        dt = 12.0 if i % 2 == 0 else 80.0
        agent_a.send_message("You", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_SILENCE)
        agent_b.send_message("Peer 1", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_SILENCE)

    # 1. Verify quiet idle consolidation triggers INSIDE hold_silence when energy & unprocessed memories allow
    agent_a.spacetime.begin_interval(agent_a.cached_h_ctx, agent_a.mind.last_mode_onehot, peer_id="You")
    upd_before = agent_a.cost_breakdown_cum["update"]
    con_before = agent_a.consolidate_steps
    ctx_len_before = len(agent_a.context)

    s_idle = agent_a.tick_continuous(
        dt_beat_override=20.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=True
    )
    conserved_idle = abs((agent_a.total_energy_granted - agent_a.energy) - sum(agent_a.cost_breakdown_cum.values())) < 1e-4
    idle_consolidated = (
        agent_a.consolidate_steps == con_before + 1
        and conserved_idle
        and agent_a.cost_breakdown_cum["update"] > upd_before
        and s_idle["metrics"]["mode"] == "hold_silence"
        and s_idle["metrics"]["i_space"] == 0.0
        and len(agent_a.context) == ctx_len_before
    )

    # Align both agents on phrases[0] (whose trained next interval is 80s)
    agent_a.send_message("You", phrases[0], dt_override=12.0, force_mode=MODE_SILENCE)
    agent_b.send_message("Peer 1", phrases[0], dt_override=12.0, force_mode=MODE_SILENCE)

    # 2. Induce synthetic timing drift on peer-1 (12,000s instead of 80s), then recover via real turns
    for _ in range(10):
        agent_b.spacetime.update_on_arrival(
            agent_b.cached_h_ctx, agent_b.mind.last_mode_onehot, 12000.0, peer_id="Peer 1", steps=4, update_world_norm=False
        )
    drift_est = agent_b.spacetime.evaluate_arrival(
        agent_b.cached_h_ctx, agent_b.mind.last_mode_onehot, 80.0, peer_id="Peer 1"
    )
    grounded_est = agent_a.spacetime.evaluate_arrival(
        agent_a.cached_h_ctx, agent_a.mind.last_mode_onehot, 80.0, peer_id="You"
    )

    for i in range(10 if substrate == "micro" else 5):
        dt = 12.0 if i % 2 == 0 else 80.0
        agent_b.send_message("Peer 1", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_SILENCE)
    agent_b.send_message("Peer 1", phrases[0], dt_override=12.0, force_mode=MODE_SILENCE)
    rec_est = agent_b.spacetime.evaluate_arrival(
        agent_b.cached_h_ctx, agent_b.mind.last_mode_onehot, 80.0, peer_id="Peer 1"
    )

    passed = (
        idle_consolidated
        and drift_est.i_time_full < grounded_est.i_time_full
        and rec_est.i_time_full > drift_est.i_time_full
    )
    return {
        "experiment": "idle_consolidation_and_drift_recovery",
        "passed": bool(passed),
        "idle_consolidated_inside_silence": bool(idle_consolidated),
        "grounded_i_time": round(grounded_est.i_time_full, 4),
        "drifted_i_time": round(drift_est.i_time_full, 4),
        "recovered_i_time": round(rec_est.i_time_full, 4),
    }


def exp_friend_circle_per_peer_and_unified_memory(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: Information Bank (D_i) long-range retrieval, cross-agent knowledge transfer, peer isolation & compatibility."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=4.0, allow_auto_pause=True, max_context_turns=4),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed),
        peer_nodes=(
            ("peer-1", "Peer 1", True),
            ("peer-2", "Peer 2", False),
        ),
        router=_prep_router(router, substrate),
    )

    # 1. Cross-agent knowledge exchange from approved peer-1 (stored in local's D_i!)
    portal.send_user_message("We calibrate alpine weather stations for winter mountain telemetry.", node_id="local", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.send_user_message("Alpine weather stations and winter mountain telemetry require calibration.", node_id="peer-1", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.send_user_message("Tax accounting spreadsheets and municipal bond yields.", node_id="peer-2", dt_override=600.0, force_mode=MODE_SILENCE)
    compat_aligned = portal.compute_compatibility("local", "peer-1")
    compat_orthogonal = portal.compute_compatibility("local", "peer-2")

    # Unconnected peer-2 is strictly blocked
    ex_before = len(portal.exchanges)
    portal.exchange_portal_turn("peer-2", "local", "Unsolicited message from unconnected peer.", force_reply_mode=MODE_SILENCE)
    blocked_non_friend = len(portal.exchanges) == ex_before

    # Peer-1 shares a specific fact -> enters local's InformationBank D_i
    portal.advance_clock(1200.0, simulate=False)
    compute_before_ping = portal.primary.cost_breakdown_cum["compute"]
    portal.exchange_portal_turn(
        "peer-1",
        "local",
        "Our spare summit barometer model is BMP390 installed on north mast.",
        force_reply_mode=MODE_SILENCE,
        allow_reply_bounce=False,
    )
    you_silence_after_peer = portal.primary.peer_silence_elapsed("You")
    per_peer_clock_isolated = you_silence_after_peer >= 1199.0
    relay_cost_metered = portal.primary.cost_breakdown_cum["compute"] > compute_before_ping

    # Push 6 unrelated filler turns so the BMP390 fact scrolls COMPLETELY OUT of max_context_turns=4!
    for idx in range(6):
        portal.send_user_message(
            f"Routine check number {idx}: tea kettle boiled and window latch closed.",
            node_id="local",
            dt_override=20.0,
            force_mode=MODE_SILENCE,
        )

    # Turn A (topic return cue): strictly prequential scoring has ZERO hindsight peek, while reply causally retrieves D_i!
    snap_cue = portal.send_user_message(
        "Which spare summit barometer sits on our north mast?",
        node_id="local",
        dt_override=20.0,
        force_mode=MODE_EXPRESS,
    )
    # Turn B (strictly prequential follow-up): recent_ctx now carries the barometer cue, so score_turn retrieves BMP390 BEFORE seeing Turn B!
    snap_recall = portal.send_user_message(
        "Let us check the BMP390 barometer calibration on the north mast.",
        node_id="local",
        dt_override=20.0,
        force_mode=MODE_SILENCE,
    )
    retrieved_from_bank = (
        int(snap_cue["metrics"].get("retrieved_count", 0)) >= 1
        and int(snap_recall["metrics"].get("retrieved_count", 0)) >= 1
    )
    recall_i_space_positive = float(snap_recall["metrics"].get("i_space", 0.0)) > 0.0

    # User explicitly connects peer-2 -> now permitted
    ex_before_p2 = len(portal.exchanges)
    portal.add_friend("peer-2")
    portal.exchange_portal_turn("peer-2", "local", "Connected and checking in now.", force_reply_mode=MODE_SILENCE, allow_reply_bounce=False)
    allowed_after_add = len(portal.exchanges) == ex_before_p2 + 1

    passed = (
        blocked_non_friend
        and per_peer_clock_isolated
        and relay_cost_metered
        and retrieved_from_bank
        and recall_i_space_positive
        and allowed_after_add
        and compat_aligned > compat_orthogonal
    )
    return {
        "experiment": "information_bank_peer_exchange_and_isolation",
        "passed": bool(passed),
        "blocked_unconnected_peer": bool(blocked_non_friend),
        "allowed_after_connect": bool(allowed_after_add),
        "per_peer_clock_isolated": bool(per_peer_clock_isolated),
        "retrieved_beyond_context_window": bool(retrieved_from_bank),
        "recall_i_space": round(float(snap_recall["metrics"].get("i_space", 0.0)), 4),
        "compat_aligned": round(compat_aligned, 4),
        "compat_orthogonal": round(compat_orthogonal, 4),
    }


def exp_silence_respect_fuel_autopause_and_manual_pause(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: alone backoff, basal & Semi-Markov TD tick-invariance, peer-adaptive cadence, E=0 auto-pause & 0 W pause."""
    sub_cfg = _make_sub_cfg(substrate, hf_model, device)
    room_alone = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.55, energy_init=2.0, allow_auto_pause=True),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed, lr_policy=8e-3, online_update_every=2),
        router=_prep_router(router, substrate),
    )
    n_ticks = 48 if substrate == "micro" else 20
    modes: list[str] = []
    rates: list[float] = []
    for _ in range(n_ticks):
        snap = room_alone.tick_continuous(dt_beat_override=3.5, allow_idle_consolidate=False)
        modes.append(str(snap["metrics"]["mode"]))
        rates.append(float(snap["metrics"]["express_rate_hz"]))

    silence_fraction = sum(1 for m in modes if m == "hold_silence") / float(len(modes))
    q = max(4, n_ticks // 4)
    early_rate = float(np.mean(rates[:q]))
    late_rate = float(np.mean(rates[-q:]))

    # Exact continuous-time tick-rate invariance (60 x 60s === 1 x 3600s) under BOTH zero-subsidy drain & baseline regen
    basal_tick_err = 0.0
    for regen_val in (0.0, 0.0012):
        phy_inv = ChatPhysicsConfig(
            log_dir=None,
            metabolic_beta=0.35,
            basal_cost_per_sec=0.0006,
            energy_regen_per_sec=regen_val,
            learn_cost_per_mflop=0.0,
            energy_init=4.0,
            energy_max=6.0,
        )
        r_many = OmiChatRoom(physics=phy_inv, substrate_cfg=sub_cfg, rl_cfg=RLConfig(seed=seed), router=_prep_router(router, substrate))
        r_jump = OmiChatRoom(physics=phy_inv, substrate_cfg=sub_cfg, rl_cfg=RLConfig(seed=seed), router=_prep_router(router, substrate))
        for _ in range(60):
            r_many.tick_continuous(dt_beat_override=60.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=False)
        r_jump.tick_continuous(dt_beat_override=3600.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=False)
        basal_tick_err = max(basal_tick_err, abs(r_many.energy - r_jump.energy))

    # Exact Semi-Markov continuous-time differential TD tick-invariance (10 x 6s === 1 x 60s when rho=0)
    r_td = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=_make_sub_cfg("micro"),
        rl_cfg=RLConfig(seed=seed, td_rho_per_sec=0.0),
    )
    r_td.mind.avg_j_rate = 0.01
    adv_split, _ = r_td.mind.compute_differential_returns(
        rewards=[-0.002] * 10, dts=[6.0] * 10, values=[0.3] * 10, dones=[False] * 10, next_val=0.3
    )
    adv_whole, _ = r_td.mind.compute_differential_returns(
        rewards=[-0.02], dts=[60.0], values=[0.3], dones=[False], next_val=0.3
    )
    sm_td_err = abs(float(adv_split[0].item()) - float(adv_whole[0].item()))

    # Peer-adaptive cadence: fast 5s chatter yields higher baseline cadence rate than slow 600s peer
    r_cad = OmiChatRoom(physics=ChatPhysicsConfig(log_dir=None), substrate_cfg=_make_sub_cfg("micro"), rl_cfg=RLConfig(seed=seed))
    for _ in range(4):
        r_cad.send_message("fast_peer", "quick ping", dt_override=5.0, force_mode=MODE_SILENCE)
        r_cad.send_message("slow_peer", "slow letter", dt_override=600.0, force_mode=MODE_SILENCE)
    cad_fast = r_cad.spacetime.peer_cadence_rate("fast_peer")
    cad_slow = r_cad.spacetime.peer_cadence_rate("slow_peer")
    cadence_adapts = cad_fast > cad_slow * 5.0

    # Zero-subsidy E = 0 Inactive & External Resupply Wake
    room_ap = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=6.0, energy_regen_per_sec=0.0, allow_auto_pause=True),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed),
        router=_prep_router(router, substrate),
    )
    room_ap.send_message("You", "Remember this moment before the long quiet.", force_mode=MODE_SILENCE)
    steps_before_pause = room_ap.step_count
    room_ap.advance_clock(86_400.0, simulate=False)
    stayed_auto_paused = room_ap.inactive and (not room_ap.is_active) and (room_ap.energy == 0.0)
    steps_at_pause = room_ap.step_count
    room_ap.tick_continuous(dt_beat_override=3.5, force_mode=MODE_EXPRESS)
    zero_compute_while_auto_paused = room_ap.step_count == steps_at_pause

    room_ap.grant_energy(1.5)
    woke_with_memory = (
        room_ap.is_active
        and abs(room_ap.energy - 1.5) < 1e-5
        and len(room_ap.messages) >= 1
        and len(room_ap.memory) >= 1
        and room_ap.step_count == steps_at_pause
        and steps_at_pause > steps_before_pause
    )

    # Subsidized baseline regeneration: E=0 repays exact turn debt at 0 W, auto-wakes at E > 0, & 0 W Standby Pause stops burn
    room_reg = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=0.05, energy_max=6.0, energy_regen_per_sec=0.0012, allow_auto_pause=True),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed),
        router=_prep_router(router, substrate),
    )
    for idx in range(6):
        if room_reg.inactive:
            break
        room_reg.send_message("You", f"Burst spend {idx} to hit inactive then auto-regenerate.", dt_override=0.5, force_mode=MODE_EXPRESS)
    hit_empty_on_burst = (
        room_reg.inactive
        and room_reg.energy == 0.0
        and abs((room_reg.total_energy_granted - (room_reg.energy - room_reg.energy_debt)) - sum(room_reg.cost_breakdown_cum.values())) < 1e-4
    )
    room_reg.advance_clock(600.0, simulate=False)
    auto_woke_and_conserved = (
        room_reg.is_active
        and room_reg.energy > 0.0
        and room_reg.energy_debt == 0.0
        and abs((room_reg.total_energy_granted - room_reg.energy) - sum(room_reg.cost_breakdown_cum.values())) < 1e-4
    )

    # Manual Standby Pause = 0.000 W compute burn (stops basal drain & reasoning) while external r_base refills toward E_max
    burn_before_mp = sum(room_reg.cost_breakdown_cum.values())
    e_before_mp = room_reg.energy
    steps_before_mp = room_reg.step_count
    room_reg.set_paused(True)
    room_reg.advance_clock(3600.0)
    room_reg.send_message("You", "Testing zero compute burn while in 0 W standby pause.")
    burn_after_mp = sum(room_reg.cost_breakdown_cum.values())
    manual_pause_zero_burn = (
        abs(burn_after_mp - burn_before_mp) < 1e-9
        and room_reg.step_count == steps_before_mp
        and room_reg.energy > e_before_mp
        and room_reg.manual_paused
    )
    room_reg.set_paused(False)
    manual_resumed = room_reg.is_active

    passed = (
        room_alone.is_active
        and silence_fraction >= 0.70
        and late_rate <= early_rate + 1e-3
        and basal_tick_err < 1e-6
        and sm_td_err < 1e-5
        and cadence_adapts
        and stayed_auto_paused
        and zero_compute_while_auto_paused
        and woke_with_memory
        and hit_empty_on_burst
        and auto_woke_and_conserved
        and manual_pause_zero_burn
        and manual_resumed
    )
    return {
        "experiment": "silence_respect_fuel_autopause_and_manual_pause",
        "passed": bool(passed),
        "alone_silence_fraction": round(silence_fraction, 4),
        "basal_tick_invariance_err": round(float(basal_tick_err), 8),
        "semimarkov_td_tick_err": round(float(sm_td_err), 8),
        "peer_cadence_fast_vs_slow": [round(cad_fast, 5), round(cad_slow, 5)],
        "auto_pause_and_wake_ok": bool(stayed_auto_paused and zero_compute_while_auto_paused and woke_with_memory),
        "baseline_regen_auto_wake_ok": bool(hit_empty_on_burst and auto_woke_and_conserved),
        "manual_pause_zero_watts_ok": bool(manual_pause_zero_burn and manual_resumed),
    }


def exp_token_adaptation_non_forgetting_and_persistence(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: exact neutral birth, online token adaptation, general-language KL retention & checkpoint persistence."""
    sub_cfg = _make_sub_cfg(substrate, hf_model, device)
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=3.0, allow_auto_pause=True),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed),
        peer_nodes=(("peer-1", "Peer 1", True),),
        router=_prep_router(router, substrate),
    )
    sub = portal.shared_router.get()
    probe_personal = "Our alpine weather station telemetry logs winter barometric pressure intervals."
    probe_general = "The bakery on the corner sells warm sourdough loaves every Friday morning."

    ts_birth = sub.score_turn(probe_personal, [], node_id="local")
    birth_neutral = (
        abs(ts_birth.i_space) < 1e-5
        and ts_birth.kl_div < 1e-5
        and abs(portal.primary.mind.last_incoming_speak_prob - 0.5) < 1e-5
    )

    domain_turns = [
        "We tuned the alpine weather station telemetry for steady winter gusts.",
        "Winter barometric pressure intervals shape how our alpine weather station conserves power.",
        "Overnight telemetry logs show the alpine weather station holding calibration steadily.",
        "Every mountain forecast depends on reliable alpine weather station instrumentation.",
    ]
    for turn in domain_turns:
        portal.send_user_message(turn, node_id="local", dt_override=20.0, force_mode=MODE_SILENCE)

    ts_personal_after = sub.score_turn(probe_personal, [], node_id="local")
    ts_general_after = sub.score_turn(probe_general, [], node_id="local")
    stats_after = sub.adapter_stats("local")

    adapted_positive = ts_personal_after.i_space > 0.02 and stats_after["delta_norm"] > 1e-4
    non_forgetting_ok = ts_general_after.kl_div < 0.35 and ts_general_after.i_space > -0.6

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "portal.pt")
        save_info = portal.save_state(ckpt_path)
        e_saved = portal.primary.energy
        msgs_saved = len(portal.primary.messages)
        mem_saved = len(portal.primary.memory)

        # Clear in-memory adapters before reloading from disk so checkpoint restore is genuinely exercised
        portal2 = OmiPortal(
            physics=ChatPhysicsConfig(log_dir=None, energy_init=3.0, allow_auto_pause=True),
            substrate_cfg=sub_cfg,
            rl_cfg=RLConfig(seed=seed + 1),
            peer_nodes=(("peer-1", "Peer 1", True),),
            router=_prep_router(router, substrate),
            state_path=ckpt_path,
        )
        ts_reloaded = portal2.shared_router.get().score_turn(probe_personal, [], node_id="local")
        reload_ok = (
            save_info["saved"]
            and abs(ts_reloaded.omi_log_prob - ts_personal_after.omi_log_prob) < 1e-2
            and abs(portal2.primary.energy - e_saved) < 1e-5
            and len(portal2.primary.messages) == msgs_saved
            and len(portal2.primary.memory) == mem_saved
        )

    passed = birth_neutral and adapted_positive and non_forgetting_ok and reload_ok
    return {
        "experiment": "token_adaptation_non_forgetting_and_persistence",
        "passed": bool(passed),
        "birth_neutral": bool(birth_neutral),
        "personal_i_space_after": round(ts_personal_after.i_space, 4),
        "general_kl_after": round(ts_general_after.kl_div, 4),
        "delta_norm": round(stats_after["delta_norm"], 4),
        "non_forgetting_ok": bool(non_forgetting_ok),
        "reload_exact_ok": bool(reload_ok),
    }


def exp_hotswap_and_backward_compatibility(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
    router: SubstrateRouter | None = None,
) -> dict[str, Any]:
    """Basis: modular world-model hotswap across hidden dimensions, warm re-adaptation, and cross-model v3 restore."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=4.0, allow_auto_pause=False),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed),
        peer_nodes=(("peer-1", "Peer 1", True),),
        router=_prep_router(router, substrate),
    )
    # Register a second distinct model with a completely different hidden_size (128 vs 64/576/2560)
    alt_sub = MicroStatisticalSubstrate(name="alt_model", model_id="alt-world-128d", hidden_dim=128, seed=seed + 9)
    portal.shared_router.register(alt_sub)

    try:
        turns = [
            "Our glacier sensor array measures ice velocity and subglacial pressure.",
            "Subglacial pressure spikes indicate meltwater channels opening under the glacier.",
            "We archive glacier sensor telemetry weekly at the research hut.",
        ]
        for t in turns:
            portal.send_user_message(t, node_id="local", dt_override=15.0, force_mode=MODE_SILENCE)

        orig_name = portal.shared_router.active_name
        orig_model_id = portal.shared_router.get().model_id
        orig_norm = portal.shared_router.get().adapter_stats("local")["delta_norm"]
        mem_before = len(portal.primary.memory)

        # 1. Hotswap to alt_model (different dim!) + warm re-adapt from persistent InformationBank D_i
        portal.set_substrate("alt_model", readapt_steps=3)
        alt_norm = alt_sub.adapter_stats("local")["delta_norm"]
        hotswap_adapted = (
            portal.primary.mind.ctx_dim == 128
            and portal.primary.spacetime.ctx_dim == 128
            and len(portal.primary.memory) == mem_before
            and alt_norm > 1e-4
        )

        # 2. Swap BACK to original model -> original adapter restored intact!
        portal.set_substrate(orig_name)
        restored_norm = portal.shared_router.get().adapter_stats("local")["delta_norm"]
        roundtrip_preserved = abs(restored_norm - orig_norm) < 1e-3 and orig_model_id in portal.primary._adapters_by_model

        # 3. Cross-model checkpoint load: save on orig_name, load into a fresh portal running alt_model -> zero crash!
        with tempfile.TemporaryDirectory() as td:
            p_ckpt = os.path.join(td, "cross_model.pt")
            portal.save_state(p_ckpt)

            portal_new = OmiPortal(
                physics=ChatPhysicsConfig(log_dir=None, energy_init=4.0, allow_auto_pause=False),
                substrate_cfg=_make_sub_cfg("micro"),
                rl_cfg=RLConfig(seed=seed + 2),
                peer_nodes=(("peer-1", "Peer 1", True),),
            )
            alt_sub2 = MicroStatisticalSubstrate(name="alt_model", model_id="alt-world-128d", hidden_dim=128, seed=seed + 11)
            portal_new.shared_router.register(alt_sub2)
            portal_new.set_substrate("alt_model")
            info_cross = portal_new.load_state(p_ckpt)
            cross_load_ok = (
                info_cross["loaded"]
                and portal_new.shared_router.active_name == "alt_model"
                and len(portal_new.primary.memory) == mem_before
                and alt_sub2.adapter_stats("local")["delta_norm"] > 1e-4
            )
    finally:
        portal.shared_router.substrates.pop("alt_model", None)
        portal.shared_router.set_active(substrate)

    passed = hotswap_adapted and roundtrip_preserved and cross_load_ok
    return {
        "experiment": "hotswap_and_backward_compatibility",
        "passed": bool(passed),
        "hotswap_adapted": bool(hotswap_adapted),
        "roundtrip_preserved": bool(roundtrip_preserved),
        "cross_model_checkpoint_ok": bool(cross_load_ok),
    }


def run_all_experiments(
    substrate: str = "micro",
    seed: int = 42,
    *,
    seeds: list[int] | None = None,
    hf_model: str | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    seed_list = [int(s) for s in seeds] if seeds else [int(seed)]
    default_cfg = _make_sub_cfg(substrate, hf_model, device)
    model_name = (
        "micro-token-ci"
        if substrate == "micro"
        else (default_cfg.hf_base_model if substrate == "hf_base" else default_cfg.hf_instruct_model)
    )
    prov = collect_run_provenance(device, substrate=substrate, model_id=model_name)
    # Share ONE frozen base model in VRAM across all 9 experiments and all seeds (avoids duplicate GPU loads & OOM)
    shared_router = SubstrateRouter(default_cfg)
    suite = [
        exp_pause_vs_ghosting,
        exp_coherent_vs_noise,
        exp_spam_and_repetition_immunity,
        exp_closed_loop_speech_vs_ignored,
        exp_idle_consolidation_and_drift_recovery,
        exp_friend_circle_per_peer_and_unified_memory,
        exp_silence_respect_fuel_autopause_and_manual_pause,
        exp_token_adaptation_non_forgetting_and_persistence,
        exp_hotswap_and_backward_compatibility,
    ]
    seed_runs: list[dict[str, Any]] = []
    with HardwareEnergyMeter(active_cuda=(prov["device"] == "cuda")) as hw:
        try:
            for cur_seed in seed_list:
                results: list[dict[str, Any]] = []
                for idx, fn in enumerate(suite, start=1):
                    t0 = time.perf_counter()
                    res = fn(substrate=substrate, seed=cur_seed, hf_model=hf_model, device=device, router=shared_router)
                    dt = time.perf_counter() - t0
                    results.append(res)
                    status = "PASS" if res.get("passed") else "FAIL"
                    print(
                        f"[eval seed={cur_seed} {idx}/{len(suite)}] {res.get('experiment', fn.__name__)}: {status} ({dt:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
                seed_runs.append(
                    {
                        "seed": cur_seed,
                        "all_passed": all(r["passed"] for r in results),
                        "passed_count": sum(1 for r in results if r["passed"]),
                        "total": len(results),
                        "results": results,
                    }
                )
        finally:
            shared_router.reset_all_adapters()
            del shared_router
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if len(seed_runs) == 1:
        sr0 = seed_runs[0]
        return {
            "substrate": substrate,
            "model": model_name,
            "seed": seed_list[0],
            **prov,
            "hardware": hw.summary(),
            "all_passed": sr0["all_passed"],
            "passed_count": sr0["passed_count"],
            "total": sr0["total"],
            "results": sr0["results"],
        }

    # Aggregate across seeds while keeping canonical `results` shape + `results_summary` mean/std map
    agg_results: list[dict[str, Any]] = []
    results_summary: dict[str, dict[str, dict[str, float]]] = {}
    exp_names = [str(r["experiment"]) for r in seed_runs[0]["results"]]
    for e_idx, exp_name in enumerate(exp_names):
        per_seed_exp = [sr["results"][e_idx] for sr in seed_runs]
        flat_list = [_flatten_nums(r) for r in per_seed_exp]
        keys: list[str] = []
        for fm in flat_list:
            for k in fm:
                if k not in keys:
                    keys.append(k)
        exp_stats: dict[str, dict[str, float]] = {}
        agg_entry: dict[str, Any] = {
            "experiment": exp_name,
            "passed": all(bool(r.get("passed")) for r in per_seed_exp),
            "pass_rate": round(sum(1 for r in per_seed_exp if r.get("passed")) / float(len(per_seed_exp)), 4),
        }
        for k in keys:
            st = mean_std([fm[k] for fm in flat_list if k in fm])
            exp_stats[k] = st
            agg_entry[k] = round(st["mean"], 6)
        agg_results.append(agg_entry)
        results_summary[exp_name] = exp_stats

    return {
        "substrate": substrate,
        "model": model_name,
        "seed": seed_list[0],
        "seeds": seed_list,
        **prov,
        "hardware": hw.summary(),
        "all_passed": all(sr["all_passed"] for sr in seed_runs),
        "passed_count": sum(1 for r in agg_results if r["passed"]),
        "total": len(agg_results),
        "results": agg_results,
        "results_summary": results_summary,
        "seed_runs": seed_runs,
    }


if __name__ == "__main__":
    print(json.dumps(run_all_experiments(), indent=2))
