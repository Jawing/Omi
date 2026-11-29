"""Reproducible First-Principles Verification Suite for Omi Chat (Omi 13.0).

Six pure empirical tests validating the unified symmetric continuous-time Free-Energy law:
  1. Informed 3-Day Pause vs. Unannounced Ghosting + Exact Zero-Drift Telescoping (with live update_on_silence)
  2. Coherent Evolving Partner vs. Random Gibberish under honest 6-term physical energy & steady beta
  3. Spam & Repetition Immunity ("l" every 0.5s -> I_space ~ 0, I_time ~ 0, J_net < 0, strictly drains real fuel)
  4. Anti-Wireheading (internal rehearsal burns c_think fuel with 0 external I_rel) & Organic Drift Recovery
  5. Human-Controlled Friend Circle, Unified Speaker-Tagged Memory, Exact Per-Peer sum_j Clock Isolation & Compatibility
  6. Silence Respect, Exact Linear Basal Tick-Invariance, E=0 Auto-Pause + Resupply Wake & Manual 0-Watt Pause
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SELF_PLAY, MODE_SILENCE
from core.portal import OmiPortal


def exp_pause_vs_ghosting(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify online MLE learns informed 3-day pauses vs. ghosting AND exact zero-drift telescoping with mid-gap survival MLE."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
    )

    pause_notice = "I need some quiet space to think, I will be back in 3 days."
    pause_return = "I am back after three days, thanks for holding space."
    quick_prompt = "What stands out to you right now about our thread?"
    quick_reply = "That angle feels sharp, let us keep exploring it now."

    for _ in range(10):
        room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_EXPRESS)
        room.send_message("You", quick_reply, dt_override=15.0, force_mode=MODE_SILENCE)
        room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
        room.send_message("You", pause_return, dt_override=259_200.0, force_mode=MODE_EXPRESS)

    room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
    est_pause_1d_direct = room.spacetime.evaluate_silence(
        room.mind.h, room.mind.last_action_feat, 86_400.0, peer_id="You", prev_elapsed_sec=0.0, prev_emb=room.last_peer_emb
    )

    room.spacetime.begin_interval(room.mind.h, room.mind.last_action_feat, room.last_peer_emb, peer_id="You")
    grid = [60.0, 300.0, 1200.0, 3600.0, 10800.0, 28800.0, 57600.0, 86_400.0]
    tele_sum = 0.0
    for tg in grid:
        e_sub = room.spacetime.evaluate_silence(
            room.mind.h, room.mind.last_action_feat, tg, peer_id="You", prev_emb=room.last_peer_emb, use_interval=True
        )
        tele_sum += e_sub.i_time
        room.spacetime.update_on_silence(room.mind.h, room.mind.last_action_feat, tg, prev_emb=room.last_peer_emb, peer_id="You")

    sub = room.router.get()
    lp_ret, emb_ret, _ = sub.world_log_prob(pause_return, room.context[-8:])
    est_pause_arr_after_ticks = room.spacetime.evaluate_arrival(
        room.mind.h, room.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, peer_id="You", prev_emb=room.last_peer_emb, use_interval=True
    )
    telescoping_err = abs((tele_sum + est_pause_arr_after_ticks.i_time) - est_pause_arr_after_ticks.i_time_full)

    room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_EXPRESS)
    est_ghost_1d = room.spacetime.evaluate_silence(
        room.mind.h, room.mind.last_action_feat, 86_400.0, peer_id="You", prev_elapsed_sec=0.0, prev_emb=room.last_peer_emb
    )
    est_ghost_arr = room.spacetime.evaluate_arrival(
        room.mind.h, room.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, peer_id="You", prev_emb=room.last_peer_emb
    )

    passed = (
        est_pause_1d_direct.sq_survival > est_ghost_1d.sq_survival + 0.35
        and est_pause_arr_after_ticks.i_time_full > est_ghost_arr.i_time_full + 0.5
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


def exp_coherent_vs_noise(substrate: str = "micro", steps: int = 36, seed: int = 42) -> dict[str, Any]:
    """Compare coherent evolving partner vs. random gibberish under honest 6-term energy & steady beta."""
    rng = np.random.default_rng(seed)

    def _run_partner(coherent: bool) -> dict[str, float]:
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.32, allow_auto_pause=False),
            substrate_cfg=SubstrateConfig(active_substrate=substrate),
            rl_cfg=RLConfig(seed=seed, lr_policy=4e-3, lr_predictor=8e-3, online_update_every=4),
        )
        coherent_threads = [
            "When we pay attention to timing, silence itself carries structure between turns.",
            "Yes, noticing when to pause saves energy and keeps our meaning aligned.",
            "If both sides adjust cadence honestly, prediction tightens over time.",
            "And when something feels uncertain, holding quiet space avoids wasting words.",
        ]
        alphabet = list("abcdefghijklmnopqrstuvwxyz0123456789!@#?")

        i_rels: list[float] = []
        j_nets: list[float] = []
        sil_flags: list[float] = []

        for t in range(steps):
            if coherent:
                prev_mode = room.last_metrics["mode"]
                base = coherent_threads[t % len(coherent_threads)]
                if prev_mode == "express_outward":
                    msg = f"{base} Building directly on what you just shared."
                    dt = 10.0 + float(rng.normal(0.0, 1.0))
                else:
                    msg = f"{base} Taking a calm breath across the quiet."
                    dt = 75.0 + float(rng.normal(0.0, 5.0))
            else:
                words = ["".join(rng.choice(alphabet, size=int(rng.integers(3, 9)))) for _ in range(int(rng.integers(4, 9)))]
                msg = " ".join(words)
                dt = float(math.exp(rng.uniform(0.0, 11.5)))

            snap = room.send_message("You", msg, dt_override=max(0.5, dt))
            m = snap["metrics"]
            if t >= steps // 3:
                i_rels.append(float(m["i_rel"]))
                j_nets.append(float(m["j_net"]))
                sil_flags.append(1.0 if m["mode"] == "hold_silence" else 0.0)

        return {
            "mean_i_rel": round(float(np.mean(i_rels)), 4),
            "mean_j_net": round(float(np.mean(j_nets)), 4),
            "silence_rate": round(float(np.mean(sil_flags)), 4),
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


def exp_spam_and_repetition_immunity(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify spamming identical 'l' every 0.5s drives I_space ~ 0, I_time ~ 0, J_net < 0 & strictly drains physical fuel."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=6.0, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
    )
    e_start = room.energy
    late_i_space: list[float] = []
    late_i_time: list[float] = []
    late_i_rel: list[float] = []
    late_j_net: list[float] = []

    for t in range(28):
        snap = room.send_message("You", "l", dt_override=0.5, force_mode=MODE_EXPRESS)
        m = snap["metrics"]
        if t >= 12:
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
        abs(mean_sp) < 0.08
        and mean_tm < 0.08
        and mean_rel < 0.10
        and mean_j < 0.0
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


def exp_wirehead_recovery(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify internal self-play burns c_think fuel with 0 external I_rel, hallucination drifts, and real dialogue recovers."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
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
    for i in range(10):
        dt = 12.0 if i % 2 == 0 else 80.0
        omi_a.send_message("You", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_EXPRESS)
        omi_b.send_message("Nova", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_EXPRESS)

    omi_a.spacetime.begin_interval(omi_a.mind.h, omi_a.mind.last_action_feat, omi_a.last_peer_emb, peer_id="You")
    e_before_sp = omi_a.energy
    c_think_before = omi_a.cost_breakdown_cum["think"]
    for _ in range(3):
        omi_a.tick_continuous(dt_beat_override=1.0, force_mode=MODE_SELF_PLAY)
    self_play_burned_fuel = omi_a.energy < e_before_sp and omi_a.cost_breakdown_cum["think"] > c_think_before

    rng = np.random.default_rng(seed + 99)
    for _ in range(14):
        fake_emb = rng.standard_normal(omi_b.physics.latent_dim).astype(np.float32)
        fake_emb /= np.linalg.norm(fake_emb)
        omi_b.spacetime.update_on_arrival(
            omi_b.mind.h,
            omi_b.mind.last_action_feat,
            fake_emb,
            12000.0,
            peer_id="Nova",
            prev_emb=omi_b.last_peer_emb,
            steps=4,
            update_world_norm=False,
        )
    sub = omi_a.router.get()
    lp_real, emb_real, _ = sub.world_log_prob(phrases[0], omi_a.context[-8:])
    drift_est = omi_b.spacetime.evaluate_arrival(
        omi_b.mind.h, omi_b.mind.last_action_feat, emb_real, 12.0, lp_real, peer_id="Nova", prev_emb=omi_b.last_peer_emb
    )
    grounded_est = omi_a.spacetime.evaluate_arrival(
        omi_a.mind.h, omi_a.mind.last_action_feat, emb_real, 12.0, lp_real, peer_id="You", prev_emb=omi_a.last_peer_emb
    )

    for i in range(14):
        dt = 12.0 if i % 2 == 0 else 80.0
        omi_b.send_message("Nova", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_EXPRESS)
    rec_est = omi_b.spacetime.evaluate_arrival(
        omi_b.mind.h, omi_b.mind.last_action_feat, emb_real, 12.0, lp_real, peer_id="Nova", prev_emb=omi_b.last_peer_emb
    )

    passed = self_play_burned_fuel and drift_est.i_rel < grounded_est.i_rel and rec_est.i_rel > drift_est.i_rel
    return {
        "experiment": "wirehead_recovery",
        "passed": bool(passed),
        "self_play_burned_fuel": bool(self_play_burned_fuel),
        "omi_you_grounded_i_rel": round(grounded_est.i_rel, 4),
        "omi_nova_drifted_i_rel": round(drift_est.i_rel, 4),
        "omi_nova_recovered_i_rel": round(rec_est.i_rel, 4),
    }


def exp_friend_circle_per_peer_and_unified_memory(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify human-controlled Friend Circle, unified speaker-tagged memory, exact per-peer sum_j clocks & compatibility."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=3.0, allow_auto_pause=True),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
        peer_nodes=(
            ("Omi-Nova", "Nova", True),    # Added friend
            ("Omi-Sol", "Sol", False),     # Not yet added -> blocked until human approves!
        ),
    )

    # 1. Human shares a thought with Omi-You -> stored in ONE unified speaker-tagged memory stream
    portal.send_user_message("I love designing quiet solar sailboats for ocean crossings.", node_id="Omi-You", dt_override=15.0, force_mode=MODE_EXPRESS)
    # Feed Nova aligned topic and Sol orthogonal topic -> check real compatibility ordering!
    portal.send_user_message("Quiet solar sailboats and ocean navigation are fascinating.", node_id="Omi-Nova", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.send_user_message("Tax accounting spreadsheets and municipal bond yields.", node_id="Omi-Sol", dt_override=600.0, force_mode=MODE_SILENCE)
    compat_nova = portal.compute_compatibility("Omi-You", "Omi-Nova")
    compat_sol = portal.compute_compatibility("Omi-You", "Omi-Sol")

    # 2. Verify Friend Circle sovereignty: unconnected Omi-Sol CANNOT exchange with Omi-You until human clicks Add Friend!
    ex_before = len(portal.exchanges)
    portal.exchange_portal_turn("Omi-Sol", "Omi-You", "Unsolicited message from non-friend.", force_reply_mode=MODE_EXPRESS)
    blocked_non_friend = len(portal.exchanges) == ex_before

    # 3. Advance clock +1200s (20m quiet for You), then friend Omi-Nova sends Portal messages -> You's silence clock MUST STAY >= 1200s!
    portal.advance_clock(1200.0)
    portal.exchange_portal_turn("Omi-Nova", "Omi-You", "Checking in from Nova on solar sailboat routes.", force_reply_mode=MODE_EXPRESS, allow_reply_bounce=False)
    you_silence_after_nova = portal.primary.peer_silence_elapsed("You")
    per_peer_clock_isolated = you_silence_after_nova >= 1199.0

    # Verify unified memory contains BOTH You's turn and Omi-Nova's turn + metered network cost c_net > 0!
    ctx_senders = {t["sender"] for t in portal.primary.context}
    unified_memory_ok = ("You" in ctx_senders) and ("Omi-Nova" in ctx_senders)
    net_cost_metered = portal.primary.cost_breakdown_cum["net"] > 0.0

    # 4. Human approves & adds Omi-Sol to Friend Circle -> now Omi-Sol CAN exchange!
    ex_before_sol = len(portal.exchanges)
    portal.add_friend("Omi-Sol")
    portal.exchange_portal_turn("Omi-Sol", "Omi-You", "Glad to join your circle now.", force_reply_mode=MODE_EXPRESS, allow_reply_bounce=False)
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


def exp_silence_respect_fuel_autopause_and_manual_pause(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify silence respect, exact basal tick-invariance, E=0 Auto-Pause + Resupply Wake & Manual 0-Watt Pause."""
    # Part A: Autonomous Omi left alone for 80 continuous 3.5s beats (~4.7 minutes)
    room_alone = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.55, energy_init=2.0, allow_auto_pause=True),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed, lr_policy=6e-3, online_update_every=4),
    )
    modes: list[str] = []
    rates: list[float] = []
    for _ in range(80):
        snap = room_alone.tick_continuous(dt_beat_override=3.5)
        modes.append(str(snap["metrics"]["mode"]))
        rates.append(float(snap["metrics"]["express_rate_hz"]))

    silence_fraction = sum(1 for m in modes if m == "hold_silence") / float(len(modes))
    early_rate = float(np.mean(rates[:20]))
    late_rate = float(np.mean(rates[-20:]))

    # Part B: Exact linear basal tick-rate invariance (60 x 60s beats === 1 x 3600s clock jump!)
    phy_inv = ChatPhysicsConfig(
        log_dir=None, metabolic_beta=0.35, basal_cost_per_sec=0.0006, learn_cost_per_mflop=0.0, energy_init=4.0, energy_max=6.0
    )
    r_many = OmiChatRoom(physics=phy_inv, substrate_cfg=SubstrateConfig(active_substrate=substrate), rl_cfg=RLConfig(seed=seed))
    r_jump = OmiChatRoom(physics=phy_inv, substrate_cfg=SubstrateConfig(active_substrate=substrate), rl_cfg=RLConfig(seed=seed))
    for _ in range(60):
        r_many.tick_continuous(dt_beat_override=60.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    r_jump.tick_continuous(dt_beat_override=3600.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    basal_tick_err = abs(r_many.energy - r_jump.energy)

    # Part C: E = 0 Auto-Pause & Human Resupply Wake (memory preserved!)
    room_ap = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=6.0, allow_auto_pause=True),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    room_ap.send_message("You", "Remember this moment before the long quiet.", force_mode=MODE_EXPRESS)
    steps_before_pause = room_ap.step_count
    room_ap.advance_clock(86_400.0)  # +1d drains E=2.0 -> 0.0 -> Auto-Pause!
    stayed_auto_paused = room_ap.auto_paused and (not room_ap.is_active) and (room_ap.energy == 0.0)
    steps_at_pause = room_ap.step_count
    room_ap.tick_continuous(dt_beat_override=3.5, force_mode=MODE_EXPRESS)
    zero_compute_while_auto_paused = room_ap.step_count == steps_at_pause

    # Human grants +1.5 energy -> wakes the EXACT same Omi with lived memory intact!
    room_ap.grant_energy(1.5)
    woke_with_memory = room_ap.is_active and abs(room_ap.energy - 1.5) < 1e-5 and len(room_ap.messages) >= 1 and room_ap.step_count == steps_at_pause and steps_at_pause > steps_before_pause

    # Part D: Manual Human Pause = literally 0.000 watts & frozen clock!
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
        and silence_fraction >= 0.78
        and late_rate <= early_rate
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
        "alone_280s": {
            "active": room_alone.is_active,
            "remaining_energy": round(room_alone.energy, 4),
            "silence_fraction": round(silence_fraction, 4),
            "omi_messages_emitted": len(room_alone.messages),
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


def run_all_experiments(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    results = [
        exp_pause_vs_ghosting(substrate=substrate, seed=seed),
        exp_coherent_vs_noise(substrate=substrate, seed=seed),
        exp_spam_and_repetition_immunity(substrate=substrate, seed=seed),
        exp_wirehead_recovery(substrate=substrate, seed=seed),
        exp_friend_circle_per_peer_and_unified_memory(substrate=substrate, seed=seed),
        exp_silence_respect_fuel_autopause_and_manual_pause(substrate=substrate, seed=seed),
    ]
    return {
        "substrate": substrate,
        "seed": seed,
        "all_passed": all(r["passed"] for r in results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_all_experiments(), indent=2))
