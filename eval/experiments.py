"""Reproducible First-Principles Verification Suite for Omi Chat (Omi v14.0).

Seven empirical tests validating the unified token-level Space-Time Free-Energy law (Q_omi = P_world + Delta_psi):
  1. Informed 3-Day Pause vs. Unannounced Ghosting + Exact Zero-Drift 3-Component Mixture Telescoping
  2. Coherent Evolving Partner vs. Random Gibberish under honest 6-term physical fuel & steady beta
  3. Spam & Repetition Immunity ("l" every 0.5s -> I_space ~ 0, I_time ~ 0, J_net < 0, strictly drains real fuel)
  4. Anti-Wireheading (consolidate & reflect burn c_think with 0 external I_rel, ephemeral reflect stays clean) & Drift Recovery
  5. Human-Controlled Friend Circle, Unified Speaker-Tagged Memory, Per-Peer sum_j Clocks & Adapter-Alignment Compatibility
  6. Silence Respect, Exact Linear Basal Tick-Invariance, E=0 Auto-Pause + Resupply Wake & Manual 0-Watt Pause
  7. Token-Level Q_omi Adaptation, Continual Non-Forgetting (KL + Nuclear Norm) & Atomic Disk Persistence Round-Trip
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Any

import numpy as np

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_CONSOLIDATE, MODE_EXPRESS, MODE_REFLECT, MODE_SILENCE
from core.portal import OmiPortal


def _make_sub_cfg(substrate: str, hf_model: str | None = None, device: str = "auto") -> SubstrateConfig:
    cfg = SubstrateConfig(active_substrate=substrate, device=device)
    if hf_model:
        cfg.hf_instruct_model = hf_model
    return cfg


def exp_pause_vs_ghosting(
    substrate: str = "micro", seed: int = 42, *, hf_model: str | None = None, device: str = "auto"
) -> dict[str, Any]:
    """Verify 3-component Log-Normal mixture learns 3-day pauses vs ghosting + exact zero-drift telescoping."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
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
            "mu_tau": round(est_pause_1d_direct.mu_tau, 3),
            "expected_wait_hours": round(est_pause_1d_direct.expected_wait_sec / 3600.0, 2),
            "arrival_i_time_3d": round(est_pause_arr_after_ticks.i_time_full, 4),
        },
        "unannounced_ghosting": {
            "sq_at_1d": round(est_ghost_1d.sq_survival, 4),
            "mu_tau": round(est_ghost_1d.mu_tau, 3),
            "expected_wait_sec": round(est_ghost_1d.expected_wait_sec, 1),
            "arrival_i_time_3d": round(est_ghost_arr.i_time_full, 4),
        },
    }


def exp_coherent_vs_noise(
    substrate: str = "micro", steps: int | None = None, seed: int = 42, *, hf_model: str | None = None, device: str = "auto"
) -> dict[str, Any]:
    """Compare coherent evolving partner vs random gibberish under exact token-level I_space + honest 6-term fuel."""
    rng = np.random.default_rng(seed)
    n_steps = int(steps) if steps is not None else (30 if substrate == "micro" else 10)

    def _run_partner(coherent: bool) -> dict[str, float]:
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.32, allow_auto_pause=False),
            substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
            rl_cfg=RLConfig(seed=seed, lr_policy=4e-3, lr_predictor=8e-3, online_update_every=4),
        )
        coherent_threads = [
            "Quick check: did the solar trimaran autopilot log that Pacific swell right now?",
            "Pausing a minute to review our solar trimaran telemetry log and let the swell settle.",
            "Quick question: is the solar trimaran compass heading holding steady on battery?",
            "Taking a quiet pause to watch the overnight Pacific swell rhythm and solar charge.",
            "Quick check: did the hydrogenerator balance our solar trimaran battery bank cleanly?",
            "Stepping back for a minute while the solar trimaran glides smoothly through calm swells.",
            "Quick question: is the solar trimaran autopilot avoiding rudder servo chatter now?",
            "Holding a quiet moment to let the Pacific swell telemetry stabilize before dawn.",
            "Quick check: did we finish calibrating the solar trimaran autopilot compass heading?",
            "Pausing a bit while our solar trimaran autopilot keeps silent watch over the Pacific.",
        ]
        alphabet = list("abcdefghijklmnopqrstuvwxyz0123456789!@#?")

        i_spaces: list[float] = []
        i_rels: list[float] = []
        j_nets: list[float] = []

        for t in range(n_steps):
            if coherent:
                msg = coherent_threads[t % len(coherent_threads)]
                # Turn t's arrival dt follows turn t-1's cue: after a Quick question -> ~12s, after a Pause -> ~90s
                dt = 12.0 + float(rng.normal(0.0, 1.0)) if (t % 2 == 1) else 90.0 + float(rng.normal(0.0, 4.0))
            else:
                words = ["".join(rng.choice(alphabet, size=int(rng.integers(3, 9)))) for _ in range(int(rng.integers(4, 9)))]
                msg = " ".join(words)
                dt = float(math.exp(rng.uniform(0.0, 11.5)))

            # Force silence on hf_instruct runs to keep benchmark focused on prequential understanding speed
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
    substrate: str = "micro", seed: int = 42, *, hf_model: str | None = None, device: str = "auto"
) -> dict[str, Any]:
    """Verify spamming identical 'l' every 0.5s drives I_space ~ 0, I_time ~ 0, J_net < 0 & strictly drains physical fuel."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=6.0, metabolic_beta=0.35),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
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
        and room.cost_breakdown_cum["learn"] > 0.0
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
        "cost_breakdown": {k: round(v, 5) for k, v in room.cost_breakdown_cum.items()},
    }


def exp_wirehead_recovery(
    substrate: str = "micro", seed: int = 42, *, hf_model: str | None = None, device: str = "auto"
) -> dict[str, Any]:
    """Verify MODE_CONSOLIDATE & MODE_REFLECT burn real c_think with 0 external I_rel, ephemeral reflect never pollutes context, and drift recovers."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
        peer_nodes=(("Omi-Nova", "Nova", True),),
    )
    omi_a = portal.primary
    omi_b = portal.nodes["Omi-Nova"]

    phrases = [
        "We are mapping how shared cadence builds mutual predictability over time.",
        "Honest feedback across separate observers keeps every Omi grounded.",
        "When internal self-play isolates a mind, external mutual information falls.",
        "Re-engaging real dialogue lets predictive alignment recover naturally.",
    ]
    n_train = 8 if substrate == "micro" else 4
    for i in range(n_train):
        dt = 12.0 if i % 2 == 0 else 80.0
        omi_a.send_message("You", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_SILENCE)
        omi_b.send_message("Nova", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_SILENCE)

    # 1. Verify BOTH MODE_CONSOLIDATE and MODE_REFLECT burn real c_think fuel with 0 external I_space
    omi_a.spacetime.begin_interval(omi_a.cached_h_ctx, omi_a.mind.last_mode_onehot, peer_id="You")
    e_before = omi_a.energy
    c_think_before = omi_a.cost_breakdown_cum["think"]
    ctx_len_before = len(omi_a.context)

    s_con = omi_a.tick_continuous(dt_beat_override=1.0, force_mode=MODE_CONSOLIDATE)
    s_ref = omi_a.tick_continuous(dt_beat_override=1.0, force_mode=MODE_REFLECT)
    think_burned_fuel = (omi_a.energy < e_before) and (omi_a.cost_breakdown_cum["think"] > c_think_before)
    zero_fake_space = (s_con["metrics"]["i_space"] == 0.0) and (s_ref["metrics"]["i_space"] == 0.0)
    reflect_did_not_pollute_context = (len(omi_a.context) == ctx_len_before) and bool(omi_a.ephemeral_thought)

    # Next incoming message MUST clear ephemeral_thought cleanly
    omi_a.send_message("You", phrases[0], dt_override=12.0, force_mode=MODE_SILENCE)
    omi_b.send_message("Nova", phrases[0], dt_override=12.0, force_mode=MODE_SILENCE)
    ephemeral_cleared = (omi_a.ephemeral_thought == "")

    # 2. Induce self-referential hallucination drift on Omi-Nova's own state (12,000s hallucinated wait instead of true 80s)
    for _ in range(10):
        omi_b.spacetime.update_on_arrival(
            omi_b.cached_h_ctx, omi_b.mind.last_mode_onehot, 12000.0, peer_id="Nova", steps=4, update_world_norm=False
        )
    # After phrases[0], the real lived partner always replies after dt = 80.0s!
    drift_est = omi_b.spacetime.evaluate_arrival(
        omi_b.cached_h_ctx, omi_b.mind.last_mode_onehot, 80.0, peer_id="Nova"
    )
    grounded_est = omi_a.spacetime.evaluate_arrival(
        omi_a.cached_h_ctx, omi_a.mind.last_mode_onehot, 80.0, peer_id="You"
    )

    for i in range(10 if substrate == "micro" else 5):
        dt = 12.0 if i % 2 == 0 else 80.0
        omi_b.send_message("Nova", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_SILENCE)
    omi_b.send_message("Nova", phrases[0], dt_override=12.0, force_mode=MODE_SILENCE)
    rec_est = omi_b.spacetime.evaluate_arrival(
        omi_b.cached_h_ctx, omi_b.mind.last_mode_onehot, 80.0, peer_id="Nova"
    )

    passed = (
        think_burned_fuel
        and zero_fake_space
        and reflect_did_not_pollute_context
        and ephemeral_cleared
        and drift_est.i_time_full < grounded_est.i_time_full
        and rec_est.i_time_full > drift_est.i_time_full
    )
    return {
        "experiment": "wirehead_recovery",
        "passed": bool(passed),
        "think_burned_fuel": bool(think_burned_fuel),
        "zero_fake_space": bool(zero_fake_space),
        "reflect_ephemeral_clean": bool(reflect_did_not_pollute_context and ephemeral_cleared),
        "omi_you_grounded_i_time": round(grounded_est.i_time_full, 4),
        "omi_nova_drifted_i_time": round(drift_est.i_time_full, 4),
        "omi_nova_recovered_i_time": round(rec_est.i_time_full, 4),
    }


def exp_friend_circle_per_peer_and_unified_memory(
    substrate: str = "micro", seed: int = 42, *, hf_model: str | None = None, device: str = "auto"
) -> dict[str, Any]:
    """Verify human-controlled Friend Circle, unified speaker-tagged memory, exact per-peer sum_j clocks & adapter compatibility."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=3.0, allow_auto_pause=True),
        substrate_cfg=_make_sub_cfg(substrate, hf_model, device),
        rl_cfg=RLConfig(seed=seed),
        peer_nodes=(
            ("Omi-Nova", "Nova", True),
            ("Omi-Sol", "Sol", False),
        ),
    )

    portal.send_user_message("I love designing quiet solar sailboats for ocean crossings.", node_id="Omi-You", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.send_user_message("Quiet solar sailboats and ocean crossings are fascinating.", node_id="Omi-Nova", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.send_user_message("Tax accounting spreadsheets and municipal bond yields.", node_id="Omi-Sol", dt_override=600.0, force_mode=MODE_SILENCE)
    compat_nova = portal.compute_compatibility("Omi-You", "Omi-Nova")
    compat_sol = portal.compute_compatibility("Omi-You", "Omi-Sol")

    ex_before = len(portal.exchanges)
    portal.exchange_portal_turn("Omi-Sol", "Omi-You", "Unsolicited message from non-friend.", force_reply_mode=MODE_SILENCE)
    blocked_non_friend = len(portal.exchanges) == ex_before

    portal.advance_clock(1200.0, simulate=(substrate == "micro"))
    portal.exchange_portal_turn("Omi-Nova", "Omi-You", "Checking in from Nova on solar sailboat routes.", force_reply_mode=MODE_SILENCE, allow_reply_bounce=False)
    you_silence_after_nova = portal.primary.peer_silence_elapsed("You")
    per_peer_clock_isolated = you_silence_after_nova >= 1199.0

    ctx_senders = {t["sender"] for t in portal.primary.context}
    unified_memory_ok = ("You" in ctx_senders) and ("Omi-Nova" in ctx_senders)
    net_cost_metered = portal.primary.cost_breakdown_cum["net"] > 0.0

    ex_before_sol = len(portal.exchanges)
    portal.add_friend("Omi-Sol")
    portal.exchange_portal_turn("Omi-Sol", "Omi-You", "Glad to join your circle now.", force_reply_mode=MODE_SILENCE, allow_reply_bounce=False)
    allowed_after_add = len(portal.exchanges) == ex_before_sol + 1

    passed = (
        blocked_non_friend
        and per_peer_clock_isolated
        and unified_memory_ok
        and net_cost_metered
        and allowed_after_add
        and compat_nova > compat_sol
    )
    return {
        "experiment": "friend_circle_per_peer_and_unified_memory",
        "passed": bool(passed),
        "blocked_non_friend": bool(blocked_non_friend),
        "allowed_after_human_add": bool(allowed_after_add),
        "you_silence_after_friend_portal_ping_sec": round(you_silence_after_nova, 1),
        "per_peer_clock_isolated": bool(per_peer_clock_isolated),
        "unified_memory_verified": bool(unified_memory_ok),
        "net_cost_metered": round(portal.primary.cost_breakdown_cum["net"], 5),
        "compat_aligned_nova": round(compat_nova, 4),
        "compat_orthogonal_sol": round(compat_sol, 4),
    }


def exp_silence_respect_fuel_autopause_and_manual_pause(
    substrate: str = "micro", seed: int = 42, *, hf_model: str | None = None, device: str = "auto"
) -> dict[str, Any]:
    """Verify silence respect, exact basal tick-invariance, E=0 Auto-Pause + Resupply Wake & Manual 0-Watt Pause."""
    sub_cfg = _make_sub_cfg(substrate, hf_model, device)
    room_alone = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.55, energy_init=2.0, allow_auto_pause=True),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed, lr_policy=6e-3, online_update_every=4),
    )
    n_ticks = 60 if substrate == "micro" else 24
    modes: list[str] = []
    rates: list[float] = []
    for _ in range(n_ticks):
        snap = room_alone.tick_continuous(dt_beat_override=3.5)
        modes.append(str(snap["metrics"]["mode"]))
        rates.append(float(snap["metrics"]["express_rate_hz"]))

    silence_fraction = sum(1 for m in modes if m == "hold_silence") / float(len(modes))
    q = max(4, n_ticks // 4)
    early_rate = float(np.mean(rates[:q]))
    late_rate = float(np.mean(rates[-q:]))

    # Exact linear basal tick-rate invariance (60 x 60s beats === 1 x 3600s clock jump)
    phy_inv = ChatPhysicsConfig(
        log_dir=None, metabolic_beta=0.35, basal_cost_per_sec=0.0006, learn_cost_per_mflop=0.0, energy_init=4.0, energy_max=6.0
    )
    r_many = OmiChatRoom(physics=phy_inv, substrate_cfg=sub_cfg, rl_cfg=RLConfig(seed=seed))
    r_jump = OmiChatRoom(physics=phy_inv, substrate_cfg=sub_cfg, rl_cfg=RLConfig(seed=seed))
    for _ in range(60):
        r_many.tick_continuous(dt_beat_override=60.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    r_jump.tick_continuous(dt_beat_override=3600.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    basal_tick_err = abs(r_many.energy - r_jump.energy)

    # E = 0 Auto-Pause & Human Resupply Wake
    room_ap = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=6.0, allow_auto_pause=True),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed),
    )
    room_ap.send_message("You", "Remember this moment before the long quiet.", force_mode=MODE_SILENCE)
    steps_before_pause = room_ap.step_count
    room_ap.advance_clock(86_400.0, simulate=(substrate == "micro"))
    stayed_auto_paused = room_ap.auto_paused and (not room_ap.is_active) and (room_ap.energy == 0.0)
    steps_at_pause = room_ap.step_count
    room_ap.tick_continuous(dt_beat_override=3.5, force_mode=MODE_EXPRESS)
    zero_compute_while_auto_paused = room_ap.step_count == steps_at_pause

    room_ap.grant_energy(1.5)
    woke_with_memory = (
        room_ap.is_active
        and abs(room_ap.energy - 1.5) < 1e-5
        and len(room_ap.messages) >= 1
        and room_ap.step_count == steps_at_pause
        and steps_at_pause > steps_before_pause
    )

    # Manual Human Pause = literally 0.000 W & frozen clock
    e_before_mp = room_ap.energy
    room_ap.set_paused(True)
    t_at_pause = room_ap.now()
    room_ap.tick_continuous(dt_beat_override=3600.0, force_mode=MODE_EXPRESS)
    room_ap.send_message("You", "Testing zero burn while manually paused.")
    manual_pause_zero_burn = (
        (abs(room_ap.energy - e_before_mp) < 1e-9)
        and (abs(room_ap.now() - t_at_pause) < 1e-9)
        and room_ap.manual_paused
    )
    room_ap.set_paused(False)
    manual_resumed = room_ap.is_active

    passed = (
        room_alone.is_active
        and silence_fraction >= 0.70
        and late_rate <= early_rate + 1e-4
        and basal_tick_err < 1e-6
        and stayed_auto_paused
        and zero_compute_while_auto_paused
        and woke_with_memory
        and manual_pause_zero_burn
        and manual_resumed
    )
    return {
        "experiment": "silence_respect_fuel_autopause_and_manual_pause",
        "passed": bool(passed),
        "alone": {
            "active": room_alone.is_active,
            "remaining_energy": round(room_alone.energy, 4),
            "silence_fraction": round(silence_fraction, 4),
            "early_express_rate_hz": round(early_rate, 5),
            "late_express_rate_hz": round(late_rate, 5),
        },
        "basal_tick_invariance_err": round(float(basal_tick_err), 8),
        "auto_pause_and_resupply_wake": {
            "stayed_auto_paused": stayed_auto_paused,
            "zero_compute_while_auto_paused": zero_compute_while_auto_paused,
            "woke_with_memory": woke_with_memory,
        },
        "manual_pause_zero_watts": {
            "zero_burn_and_frozen_clock": manual_pause_zero_burn,
            "resumed_cleanly": manual_resumed,
        },
    }


def exp_token_adaptation_non_forgetting_and_persistence(
    substrate: str = "micro", seed: int = 42, *, hf_model: str | None = None, device: str = "auto"
) -> dict[str, Any]:
    """Verify exact 0.0 birth neutrality, real token-level I_space gain, bounded KL non-forgetting & atomic disk persistence."""
    sub_cfg = _make_sub_cfg(substrate, hf_model, device)
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=3.0, allow_auto_pause=True),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(seed=seed),
        peer_nodes=(("Omi-Nova", "Nova", True),),
    )
    sub = portal.shared_router.get()
    probe_personal = "Our solar trimaran autopilot telemetry logs calm Pacific swell intervals."
    probe_general = "The bakery on the corner sells warm sourdough loaves every Friday morning."

    # 1. Exact neutral birth: Step 0 I_space === 0.000000 and KL === 0.000000
    ts_birth = sub.score_turn(probe_personal, [], node_id="Omi-You")
    birth_neutral = abs(ts_birth.i_space) < 1e-5 and ts_birth.kl_div < 1e-5

    # 2. Live multi-turn dialogue on personal domain -> verify out-of-sample prequential I_space rises!
    domain_turns = [
        "We tuned the solar trimaran autopilot telemetry for steady Pacific swells.",
        "Pacific swell intervals shape how our solar trimaran autopilot conserves battery.",
        "Calm telemetry logs show the solar trimaran autopilot holding course overnight.",
        "Every Pacific crossing depends on quiet solar trimaran autopilot discipline.",
    ]
    for turn in domain_turns:
        portal.send_user_message(turn, node_id="Omi-You", dt_override=20.0, force_mode=MODE_SILENCE)

    ts_personal_after = sub.score_turn(probe_personal, [], node_id="Omi-You")
    ts_general_after = sub.score_turn(probe_general, [], node_id="Omi-You")
    stats_after = sub.adapter_stats("Omi-You")

    # Genuine token-level personal gain AND bounded forgetting on unrelated general English!
    adapted_positive = ts_personal_after.i_space > 0.02 and stats_after["delta_norm"] > 1e-4
    non_forgetting_ok = ts_general_after.kl_div < 0.35 and ts_general_after.i_space > -0.6

    # 3. Atomic disk save -> reload into brand-new OmiPortal -> exact logit & energy match!
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "portal.pt")
        save_info = portal.save_state(ckpt_path)
        e_saved = portal.primary.energy
        msgs_saved = len(portal.primary.messages)

        portal2 = OmiPortal(
            physics=ChatPhysicsConfig(log_dir=None, energy_init=3.0, allow_auto_pause=True),
            substrate_cfg=sub_cfg,
            rl_cfg=RLConfig(seed=seed + 1),
            peer_nodes=(("Omi-Nova", "Nova", True),),
            state_path=ckpt_path,
        )
        ts_reloaded = portal2.shared_router.get().score_turn(probe_personal, [], node_id="Omi-You")
        reload_ok = (
            save_info["saved"]
            and abs(ts_reloaded.omi_log_prob - ts_personal_after.omi_log_prob) < 1e-2
            and abs(portal2.primary.energy - e_saved) < 1e-5
            and len(portal2.primary.messages) == msgs_saved
        )

    passed = birth_neutral and adapted_positive and non_forgetting_ok and reload_ok
    return {
        "experiment": "token_adaptation_non_forgetting_and_persistence",
        "passed": bool(passed),
        "birth_i_space": round(ts_birth.i_space, 6),
        "birth_neutral": bool(birth_neutral),
        "personal_i_space_after": round(ts_personal_after.i_space, 4),
        "general_english_kl_after": round(ts_general_after.kl_div, 4),
        "general_english_i_space_after": round(ts_general_after.i_space, 4),
        "delta_norm": round(stats_after["delta_norm"], 4),
        "non_forgetting_ok": bool(non_forgetting_ok),
        "checkpoint_size_kb": save_info.get("size_kb", 0.0),
        "reload_exact_ok": bool(reload_ok),
    }


def run_all_experiments(
    substrate: str = "micro",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    results = [
        exp_pause_vs_ghosting(substrate=substrate, seed=seed, hf_model=hf_model, device=device),
        exp_coherent_vs_noise(substrate=substrate, seed=seed, hf_model=hf_model, device=device),
        exp_spam_and_repetition_immunity(substrate=substrate, seed=seed, hf_model=hf_model, device=device),
        exp_wirehead_recovery(substrate=substrate, seed=seed, hf_model=hf_model, device=device),
        exp_friend_circle_per_peer_and_unified_memory(substrate=substrate, seed=seed, hf_model=hf_model, device=device),
        exp_silence_respect_fuel_autopause_and_manual_pause(substrate=substrate, seed=seed, hf_model=hf_model, device=device),
        exp_token_adaptation_non_forgetting_and_persistence(substrate=substrate, seed=seed, hf_model=hf_model, device=device),
    ]
    return {
        "substrate": substrate,
        "model": hf_model or ("micro-token-ci" if substrate == "micro" else "HuggingFaceTB/SmolLM2-135M-Instruct"),
        "seed": seed,
        "all_passed": all(r["passed"] for r in results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_all_experiments(), indent=2))
