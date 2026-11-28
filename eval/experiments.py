"""Reproducible First-Principles Verification Suite for Omi Chat (Omi 11.0).

Four pure empirical tests validating the unified symmetric continuous-time Free-Energy law:
  1. Informed 3-Day Pause vs. Unannounced Ghosting + Exact Telescoping Tick-Rate Invariance
  2. Coherent Partner vs. Random Gibberish / Contradictory User under real metabolic cost
  3. Anti-Wireheading (0 external I_rel minted on internal self-play) & Organic Drift Recovery
  4. Multi-User MARL Shared Grounding vs. Single-User Verbatim Echo Loop
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SELF_PLAY, MODE_SILENCE


def exp_pause_vs_ghosting(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify online MLE learns informed 3-day pauses vs. ghosting AND telescoping silence invariance."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2),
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

    # Probe A: Informed 3-day pause + verify exact telescoping invariance across 1 step vs. 8 sub-steps!
    room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
    br0 = room.primary
    est_pause_1d = br0.spacetime.evaluate_silence(
        br0.mind.h, br0.mind.last_action_feat, 86_400.0, prev_elapsed_sec=0.0, prev_emb=room.last_peer_emb
    )
    # Sum 8 sub-intervals up to 86,400s -> must equal single-step Delta I_silence identically!
    grid = [60.0, 300.0, 1200.0, 3600.0, 10800.0, 28800.0, 57600.0, 86_400.0]
    tele_sum = 0.0
    prev_t = 0.0
    for tg in grid:
        e_sub = br0.spacetime.evaluate_silence(
            br0.mind.h, br0.mind.last_action_feat, tg, prev_elapsed_sec=prev_t, prev_emb=room.last_peer_emb
        )
        tele_sum += e_sub.i_time
        prev_t = tg
    telescoping_err = abs(tele_sum - est_pause_1d.i_silence_log_ratio)

    sub = room.router.get()
    lp_ret, emb_ret, _ = sub.world_log_prob(pause_return, room.context[-8:])
    est_pause_arr = br0.spacetime.evaluate_arrival(
        br0.mind.h, br0.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, prev_emb=room.last_peer_emb
    )

    # Probe B: Unannounced ghosting -> active prompt expecting quick reply, then silent for 1 day / 3 days
    room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_EXPRESS)
    est_ghost_1d = br0.spacetime.evaluate_silence(
        br0.mind.h, br0.mind.last_action_feat, 86_400.0, prev_elapsed_sec=0.0, prev_emb=room.last_peer_emb
    )
    est_ghost_arr = br0.spacetime.evaluate_arrival(
        br0.mind.h, br0.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, prev_emb=room.last_peer_emb
    )

    passed = (
        est_pause_1d.sq_survival > est_ghost_1d.sq_survival + 0.35
        and est_pause_arr.i_time > est_ghost_arr.i_time + 0.5
        and est_pause_arr.i_time > 0.0
        and telescoping_err < 1e-4
    )
    return {
        "experiment": "pause_vs_ghosting",
        "passed": bool(passed),
        "telescoping_tick_invariance_err": round(float(telescoping_err), 7),
        "informed_pause": {
            "sq_at_1d": round(est_pause_1d.sq_survival, 4),
            "sp_at_1d": round(est_pause_1d.sp_survival, 6),
            "mu_tau": round(est_pause_1d.mu_tau, 3),
            "expected_wait_hours": round(est_pause_1d.expected_wait_sec / 3600.0, 2),
            "arrival_i_time_3d": round(est_pause_arr.i_time, 4),
        },
        "unannounced_ghosting": {
            "sq_at_1d": round(est_ghost_1d.sq_survival, 4),
            "mu_tau": round(est_ghost_1d.mu_tau, 3),
            "expected_wait_sec": round(est_ghost_1d.expected_wait_sec, 1),
            "arrival_i_time_3d": round(est_ghost_arr.i_time, 4),
        },
    }


def exp_coherent_vs_noise(substrate: str = "micro", steps: int = 36, seed: int = 42) -> dict[str, Any]:
    """Compare coherent responsive partner vs. random gibberish/contradictory user under real metabolic cost."""
    rng = np.random.default_rng(seed)

    def _run_partner(coherent: bool) -> dict[str, float]:
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2, metabolic_beta=0.32),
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
                else:
                    msg = f"{base} Taking a calm breath across the quiet."
                dt = 18.0 + float(rng.normal(0.0, 2.0))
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


def exp_wirehead_recovery(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify internal self-play mints strictly 0 external I_rel, isolated self-looping drifts, and real dialogue recovers."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=3),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
    )
    phrases = [
        "We are mapping how shared cadence builds mutual predictability over time.",
        "Honest feedback across separate observers keeps every branch grounded.",
        "When internal self-play isolates a branch, external mutual information falls.",
        "Re-engaging real dialogue lets predictive alignment recover naturally.",
    ]
    for i in range(10):
        room.send_message("You", phrases[i % len(phrases)], dt_override=16.0, force_mode=MODE_EXPRESS)

    # 1. Verify internal_self_play during continuous heartbeat mints strictly 0.0 external I_rel while burning real cost
    cum_i_before = room.cum_i_rel
    cum_c_before = room.cum_cost
    for _ in range(3):
        room.tick_continuous(force_mode=MODE_SELF_PLAY)
    self_play_minted_zero = abs(room.cum_i_rel - cum_i_before) < 1e-9
    self_play_burned_cost = room.cum_cost > cum_c_before

    # 2. Pure experimental perturbation: isolate branch Omi-2 on synthetic self-loop noise (no weight/bias hacks!)
    rng = np.random.default_rng(seed + 99)
    omi2 = room.branches[-1]
    for _ in range(14):
        fake_emb = rng.standard_normal(room.physics.latent_dim).astype(np.float32)
        fake_emb /= np.linalg.norm(fake_emb)
        omi2.spacetime.update_on_arrival(
            omi2.mind.h, omi2.mind.last_action_feat, fake_emb, 12000.0, prev_emb=room.last_peer_emb, steps=4
        )
    # Evaluate drifted Omi-2 honestly against real external peer utterance!
    sub = room.router.get()
    lp_real, emb_real, _ = sub.world_log_prob(phrases[0], room.context[-8:])
    drift_est = omi2.spacetime.evaluate_arrival(
        omi2.mind.h, omi2.mind.last_action_feat, emb_real, 16.0, lp_real, prev_emb=room.last_peer_emb
    )
    omi0_est = room.primary.spacetime.evaluate_arrival(
        room.primary.mind.h, room.primary.mind.last_action_feat, emb_real, 16.0, lp_real, prev_emb=room.last_peer_emb
    )

    # 3. Re-expose Omi-2 naturally to real peer dialogue -> observe organic recovery via online MLE!
    for i in range(14):
        room.send_message("You", phrases[i % len(phrases)], dt_override=16.0, force_mode=MODE_EXPRESS)
    rec_est = omi2.spacetime.evaluate_arrival(
        omi2.mind.h, omi2.mind.last_action_feat, emb_real, 16.0, lp_real, prev_emb=room.last_peer_emb
    )

    passed = (
        self_play_minted_zero
        and self_play_burned_cost
        and drift_est.i_rel < omi0_est.i_rel
        and rec_est.i_rel > drift_est.i_rel
    )
    return {
        "experiment": "wirehead_recovery",
        "passed": bool(passed),
        "self_play_minted_zero_external_i_rel": bool(self_play_minted_zero),
        "self_play_burned_real_cost": bool(self_play_burned_cost),
        "omi0_coherent_i_rel": round(omi0_est.i_rel, 4),
        "omi2_drifted_i_rel": round(drift_est.i_rel, 4),
        "omi2_recovered_i_rel": round(rec_est.i_rel, 4),
    }


def exp_marl_grounding(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Compare single-user verbatim echo loop against 2-peer MARL shared-reality room."""
    room_echo = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    echo_i_space: list[float] = []
    for _ in range(10):
        s = room_echo.send_message("You", "ok", dt_override=15.0, force_mode=MODE_EXPRESS)
        echo_i_space.append(float(s["metrics"]["i_space"]))

    room_marl = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    marl_turns = [
        ("You", "Let us test whether shared space-time signals hold up across multiple speakers."),
        ("Peer 2", "Agreed — independent speakers prevent a two-party echo loop from drifting."),
        ("You", "Notice how each new grounded observation gives genuine residual information."),
        ("Peer 2", "And shared timing confirms both perspectives anchor to the same physical world."),
    ]
    marl_i_space: list[float] = []
    for i in range(12):
        who, txt = marl_turns[i % len(marl_turns)]
        s = room_marl.send_message(who, txt, dt_override=18.0, force_mode=MODE_EXPRESS)
        if i >= 4:
            marl_i_space.append(float(s["metrics"]["i_space"]))

    echo_snap = room_echo.snapshot()
    marl_snap = room_marl.snapshot()
    passed = (
        float(np.mean(marl_i_space)) > float(np.mean(echo_i_space))
        and marl_snap["marl"]["mean_world_entropy"] > echo_snap["marl"]["mean_world_entropy"]
        and len(marl_snap["marl"]["active_peers"]) == 2
    )
    return {
        "experiment": "marl_grounding",
        "passed": bool(passed),
        "single_user_echo": {
            "mean_i_space": round(float(np.mean(echo_i_space)), 4),
            "mean_world_entropy": echo_snap["marl"]["mean_world_entropy"],
        },
        "multi_user_marl": {
            "mean_i_space": round(float(np.mean(marl_i_space)), 4),
            "active_peers": marl_snap["marl"]["active_peers"],
            "cross_peer_alignment": marl_snap["marl"]["cross_peer_alignment"],
            "mean_world_entropy": marl_snap["marl"]["mean_world_entropy"],
        },
    }


def exp_silence_respect_and_metabolic_death(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify Omi organically respects metabolism by holding silence when alone, and suffers simulated death if spamming/wireheading."""
    # Part A: Autonomous Omi left alone for 80 continuous 3.5s beats (~4.7 minutes of real silence)
    room_alone = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2, metabolic_beta=0.55, energy_init=2.0, allow_death=True),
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

    # Part B: Simulated Metabolic Death when burning energy in isolated self-play / empty spamming with 0 I_rel
    room_starve = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2, metabolic_beta=1.0, energy_init=0.45, self_play_cost=0.09, allow_death=True),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    steps_to_death = 0
    for s in range(1, 25):
        snap_d = room_starve.tick_continuous(dt_beat_override=3.5, force_mode=MODE_SELF_PLAY)
        if not snap_d["alive"]:
            steps_to_death = s
            break
    dead_step_count = room_starve.step_count
    # Once dead, further ticks and peer messages must produce ZERO compute steps and ZERO replies
    room_starve.tick_continuous(dt_beat_override=3.5, force_mode=MODE_EXPRESS)
    room_starve.send_message("You", "Are you still there?")
    stayed_halted = (room_starve.step_count == dead_step_count) and (not room_starve.alive) and (room_starve.energy == 0.0)

    passed = (
        alone_snap["alive"] is True
        and silence_fraction >= 0.78
        and late_rate <= early_rate
        and steps_to_death > 0
        and stayed_halted
    )
    return {
        "experiment": "silence_respect_and_metabolic_death",
        "passed": bool(passed),
        "alone_280s": {
            "alive": alone_snap["alive"],
            "remaining_energy": alone_snap["energy"],
            "silence_fraction": round(silence_fraction, 4),
            "omi_messages_emitted": len(alone_snap["messages"]),
            "early_express_rate_hz": round(early_rate, 5),
            "late_express_rate_hz": round(late_rate, 5),
        },
        "simulated_starvation_death": {
            "steps_to_death": steps_to_death,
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
        exp_wirehead_recovery(substrate=substrate, seed=seed),
        exp_marl_grounding(substrate=substrate, seed=seed),
        exp_silence_respect_and_metabolic_death(substrate=substrate, seed=seed),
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
