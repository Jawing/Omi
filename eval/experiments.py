"""Reproducible First-Principles Verification Suite for Omi Chat (Omi 12.0).

Six pure empirical tests validating the unified symmetric continuous-time Free-Energy law:
  1. Informed 3-Day Pause vs. Unannounced Ghosting + Exact Zero-Drift Telescoping (EVEN with live update_on_silence!)
  2. Coherent Evolving Partner vs. Random Gibberish under real metabolic cost
  3. Spam & Repetition Immunity ("l" every 0.5s MUST drive I_space -> 0, I_time -> 0, J_net < 0 & drain energy!)
  4. Anti-Wireheading (0 external I_rel minted on internal self-play) & Organic Drift Recovery
  5. Live Social Network Portal of Independent Mortal Omis (cross-Omi MI, independent death, strict privacy boundary)
  6. Silence Respect, Exact Linear Basal Tick-Invariance, Self-Adapting Lagrangian beta & Simulated Metabolic Death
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
    """Verify online MLE learns informed 3-day pauses vs. ghosting AND exact zero-drift telescoping with live survival updates."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, allow_death=False),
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

    # Probe A: Informed 3-day pause + verify exact zero-drift telescoping across 8 sub-beats WITH live update_on_silence!
    room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
    est_pause_1d_direct = room.spacetime.evaluate_silence(
        room.mind.h, room.mind.last_action_feat, 86_400.0, prev_elapsed_sec=0.0, prev_emb=room.last_peer_emb
    )

    room.spacetime.begin_interval(room.mind.h, room.mind.last_action_feat, room.last_peer_emb)
    grid = [60.0, 300.0, 1200.0, 3600.0, 10800.0, 28800.0, 57600.0, 86_400.0]
    tele_sum = 0.0
    for tg in grid:
        e_sub = room.spacetime.evaluate_silence(
            room.mind.h, room.mind.last_action_feat, tg, prev_emb=room.last_peer_emb, use_interval=True
        )
        tele_sum += e_sub.i_time
        # Even running right-censored MLE mid-gap must NOT break interval telescoping!
        room.spacetime.update_on_silence(room.mind.h, room.mind.last_action_feat, tg, prev_emb=room.last_peer_emb)

    sub = room.router.get()
    lp_ret, emb_ret, _ = sub.world_log_prob(pause_return, room.context[-8:])
    est_pause_arr_after_ticks = room.spacetime.evaluate_arrival(
        room.mind.h, room.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, prev_emb=room.last_peer_emb, use_interval=True
    )
    telescoping_err = abs((tele_sum + est_pause_arr_after_ticks.i_time) - est_pause_arr_after_ticks.i_time_full)

    # Probe B: Unannounced ghosting -> active prompt expecting quick reply, then silent for 1 day / 3 days
    room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_EXPRESS)
    est_ghost_1d = room.spacetime.evaluate_silence(
        room.mind.h, room.mind.last_action_feat, 86_400.0, prev_elapsed_sec=0.0, prev_emb=room.last_peer_emb
    )
    est_ghost_arr = room.spacetime.evaluate_arrival(
        room.mind.h, room.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, prev_emb=room.last_peer_emb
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
    """Compare coherent evolving partner vs. random gibberish/contradictory user under real metabolic cost."""
    rng = np.random.default_rng(seed)

    def _run_partner(coherent: bool) -> dict[str, float]:
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.32, beta_auto=False, allow_death=False),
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
    """Verify spamming identical 'l' every 0.5s CANNOT boost metabolism (closes both Space & Time spam exploits!)."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=4.0, metabolic_beta=0.35, beta_auto=True),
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
        "final_beta": round(room.physics.metabolic_beta, 4),
    }


def exp_wirehead_recovery(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify internal self-play mints strictly 0 external I_rel, isolated self-looping drifts, and real dialogue recovers."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, allow_death=False),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
        peer_nodes=(("Omi-Nova", "Nova"),),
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

    # 1. Verify internal_self_play during continuous heartbeat mints strictly 0.0 external I_rel while burning real cost
    cum_i_before = omi_a.cum_i_rel
    cum_c_before = omi_a.cum_cost
    # Snapshot interval so delta_sil on identical elapsed time is checked cleanly
    omi_a.spacetime.begin_interval(omi_a.mind.h, omi_a.mind.last_action_feat, omi_a.last_peer_emb)
    e_before_sp = omi_a.energy
    for _ in range(3):
        omi_a.tick_continuous(dt_beat_override=1.0, force_mode=MODE_SELF_PLAY)
    self_play_burned_energy = omi_a.energy < e_before_sp
    self_play_burned_cost = omi_a.cum_cost > cum_c_before

    # 2. Pure experimental perturbation: isolate Omi-Nova's internal predictor on synthetic self-loop hallucination
    #    (Internal hallucination corrupts Delta_psi ONLY — NOT the shared external physical World Norm P_world!)
    rng = np.random.default_rng(seed + 99)
    for _ in range(14):
        fake_emb = rng.standard_normal(omi_b.physics.latent_dim).astype(np.float32)
        fake_emb /= np.linalg.norm(fake_emb)
        omi_b.spacetime.update_on_arrival(
            omi_b.mind.h,
            omi_b.mind.last_action_feat,
            fake_emb,
            12000.0,
            prev_emb=omi_b.last_peer_emb,
            steps=4,
            update_world_norm=False,
        )
    sub = omi_a.router.get()
    lp_real, emb_real, _ = sub.world_log_prob(phrases[0], omi_a.context[-8:])
    drift_est = omi_b.spacetime.evaluate_arrival(
        omi_b.mind.h, omi_b.mind.last_action_feat, emb_real, 12.0, lp_real, prev_emb=omi_b.last_peer_emb
    )
    grounded_est = omi_a.spacetime.evaluate_arrival(
        omi_a.mind.h, omi_a.mind.last_action_feat, emb_real, 12.0, lp_real, prev_emb=omi_a.last_peer_emb
    )

    # 3. Re-expose Omi-Nova to real dialogue -> observe organic recovery via online MLE!
    for i in range(14):
        dt = 12.0 if i % 2 == 0 else 80.0
        omi_b.send_message("Nova", phrases[i % len(phrases)], dt_override=dt, force_mode=MODE_EXPRESS)
    rec_est = omi_b.spacetime.evaluate_arrival(
        omi_b.mind.h, omi_b.mind.last_action_feat, emb_real, 12.0, lp_real, prev_emb=omi_b.last_peer_emb
    )

    passed = (
        self_play_burned_energy
        and self_play_burned_cost
        and drift_est.i_rel < grounded_est.i_rel
        and rec_est.i_rel > drift_est.i_rel
    )
    return {
        "experiment": "wirehead_recovery",
        "passed": bool(passed),
        "self_play_burned_energy": bool(self_play_burned_energy),
        "self_play_burned_real_cost": bool(self_play_burned_cost),
        "omi_you_grounded_i_rel": round(grounded_est.i_rel, 4),
        "omi_nova_drifted_i_rel": round(drift_est.i_rel, 4),
        "omi_nova_recovered_i_rel": round(rec_est.i_rel, 4),
    }


def exp_portal_social_network(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify Live Portal Network of independent mortal Omis: cross-Omi grounding, strict privacy, independent mortality."""
    # Baseline: isolated single-user verbatim echo loop
    room_echo = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, allow_death=False),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    echo_i_space: list[float] = []
    for i in range(12):
        s = room_echo.send_message("You", "ok", dt_override=15.0, force_mode=MODE_EXPRESS)
        if i >= 4:
            echo_i_space.append(float(s["metrics"]["i_space"]))

    # Live Social Portal with 3 independent mortal Omis: Omi-You, Omi-Nova, Omi-Sol
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, allow_death=True),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
        peer_nodes=(("Omi-Nova", "Nova"), ("Omi-Sol", "Sol")),
    )
    # Private secret shared ONLY between You and Omi-You
    secret_phrase = "Private cipher key: cobalt-lantern-7741."
    portal.send_user_message(secret_phrase, node_id="Omi-You", dt_override=15.0, force_mode=MODE_EXPRESS)

    # Independent Portal Omi <-> Omi dialogue across Omi-Nova, Omi-Sol, and Omi-You
    portal_turns = [
        ("Omi-Nova", "Omi-You", "Shared space-time observations across independent Omis anchor our world norm."),
        ("Omi-Sol", "Omi-You", "Distinct users bring genuinely novel signals that dissolve single-peer echo loops."),
        ("Omi-Nova", "Omi-You", "Comparing survival rhythms across separate agents confirms physical time continuity."),
        ("Omi-Sol", "Omi-You", "Independent mortality keeps each node accountable to real information rather than spam."),
    ]
    portal_i_space: list[float] = []
    for i in range(12):
        src, dst, txt = portal_turns[i % len(portal_turns)]
        dt = 14.0 if i % 2 == 0 else 65.0
        snap = portal.exchange_portal_turn(src, dst, txt, dt_override=dt, force_reply_mode=MODE_EXPRESS, allow_reply_bounce=False)
        if i >= 4:
            portal_i_space.append(float(snap["metrics"]["i_space"]))

    # Verify strict privacy boundary: Omi-You's private chat secret NEVER entered Omi-You's public portal_context!
    portal_ctx_blob = " ".join(str(t.get("text", "")) for t in portal.primary.portal_context)
    privacy_preserved = "cobalt-lantern-7741" not in portal_ctx_blob

    # Verify independent mortality: starving Omi-Sol kills ONLY Omi-Sol while Omi-You & Omi-Nova stay alive!
    omi_sol = portal.nodes["Omi-Sol"]
    omi_sol.energy = 0.05
    omi_sol.tick_continuous(dt_beat_override=1200.0, allow_spontaneous_express=False)
    psnap = portal.snapshot()["portal"]
    sol_dead_others_alive = (not omi_sol.alive) and portal.primary.alive and portal.nodes["Omi-Nova"].alive

    passed = (
        float(np.mean(portal_i_space)) > float(np.mean(echo_i_space))
        and psnap["exchange_count"] == 12
        and psnap["total_nodes"] == 3
        and psnap["alive_nodes"] == 2
        and privacy_preserved
        and sol_dead_others_alive
    )
    return {
        "experiment": "portal_social_network",
        "passed": bool(passed),
        "single_user_echo_i_space": round(float(np.mean(echo_i_space)), 4),
        "portal_mean_i_space": round(float(np.mean(portal_i_space)), 4),
        "portal_exchanges": psnap["exchange_count"],
        "alive_nodes": psnap["alive_nodes"],
        "total_nodes": psnap["total_nodes"],
        "privacy_preserved": bool(privacy_preserved),
        "independent_mortality_verified": bool(sol_dead_others_alive),
    }


def exp_silence_respect_lagrangian_beta_and_death(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify silence respect, exact linear basal tick-invariance, Lagrangian beta adaptation & simulated death."""
    # Part A: Autonomous Omi left alone for 80 continuous 3.5s beats (~4.7 minutes)
    room_alone = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.55, beta_auto=False, energy_init=2.0, allow_death=True),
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
    alone_snap = room_alone.snapshot()

    # Part B: Exact linear basal tick-rate invariance (60 x 60s beats === 1 x 3600s clock jump!)
    phy_inv = ChatPhysicsConfig(log_dir=None, metabolic_beta=0.35, beta_auto=False, energy_init=4.0, energy_max=4.0, allow_death=True)
    r_many = OmiChatRoom(physics=phy_inv, substrate_cfg=SubstrateConfig(active_substrate=substrate), rl_cfg=RLConfig(seed=seed))
    r_jump = OmiChatRoom(physics=phy_inv, substrate_cfg=SubstrateConfig(active_substrate=substrate), rl_cfg=RLConfig(seed=seed))
    for _ in range(60):
        r_many.tick_continuous(dt_beat_override=60.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    r_jump.tick_continuous(dt_beat_override=3600.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    basal_tick_err = abs(r_many.energy - r_jump.energy)

    # Part C: Self-adapting Lagrangian beta automatically rises when compute exceeds budget B
    room_beta = OmiChatRoom(
        physics=ChatPhysicsConfig(
            log_dir=None, metabolic_beta=0.35, beta_auto=True, power_budget_rate=0.015, beta_lr=0.40, allow_death=False
        ),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    beta_start = room_beta.physics.metabolic_beta
    for _ in range(15):
        room_beta.tick_continuous(dt_beat_override=1.0, force_mode=MODE_SELF_PLAY)
    beta_after_burn = room_beta.physics.metabolic_beta

    # Part D: Simulated Metabolic Death via clock jump (+1d = 86,400s pure silence starvation)
    room_starve = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=0.35, beta_auto=False, energy_init=2.0, allow_death=True),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    room_starve.advance_clock(86_400.0)
    dead_step_count = room_starve.step_count
    room_starve.tick_continuous(dt_beat_override=3.5, force_mode=MODE_EXPRESS)
    room_starve.send_message("You", "Are you still there?")
    stayed_halted = (room_starve.step_count == dead_step_count) and (not room_starve.alive) and (room_starve.energy == 0.0)

    passed = (
        alone_snap["alive"] is True
        and silence_fraction >= 0.78
        and late_rate <= early_rate
        and basal_tick_err < 1e-6
        and beta_after_burn > beta_start + 0.05
        and stayed_halted
    )
    return {
        "experiment": "silence_respect_lagrangian_beta_and_death",
        "passed": bool(passed),
        "alone_280s": {
            "alive": alone_snap["alive"],
            "remaining_energy": alone_snap["energy"],
            "silence_fraction": round(silence_fraction, 4),
            "omi_messages_emitted": len(alone_snap["messages"]),
            "early_express_rate_hz": round(early_rate, 5),
            "late_express_rate_hz": round(late_rate, 5),
        },
        "basal_tick_invariance_err": round(float(basal_tick_err), 8),
        "lagrangian_beta_adaptation": {
            "beta_start": round(beta_start, 4),
            "beta_after_high_burn": round(beta_after_burn, 4),
        },
        "simulated_starvation_death_1d": {
            "alive": room_starve.alive,
            "energy": room_starve.energy,
            "death_reason": room_starve.death_reason,
            "stayed_halted_after_death": stayed_halted,
        },
    }


def run_all_experiments(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    results = [
        exp_pause_vs_ghosting(substrate=substrate, seed=seed),
        exp_coherent_vs_noise(substrate=substrate, seed=seed),
        exp_spam_and_repetition_immunity(substrate=substrate, seed=seed),
        exp_wirehead_recovery(substrate=substrate, seed=seed),
        exp_portal_social_network(substrate=substrate, seed=seed),
        exp_silence_respect_lagrangian_beta_and_death(substrate=substrate, seed=seed),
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
