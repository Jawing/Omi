"""Reproducible First-Principles Verification Suite for Omi Chat (Omi 11.0).

Four empirical tests validating the unified symmetric continuous-time Free-Energy law:
  1. Informed 3-Day Pause vs. Unannounced Ghosting (analytical Log-Normal Silence Continuity S_Q(t))
  2. Coherent Partner vs. Random Gibberish / Contradictory User (organic noise-ignoring & low metabolism)
  3. Sandboxed Multi-Version Wirehead Collapse & Organic Un-Wireheading (zero hardcoded bandaids)
  4. Multi-User MARL Shared Grounding vs. Single-User Echo Loop (World Norm data-processing bound)
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SILENCE


def exp_pause_vs_ghosting(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Verify online neural MLE learns informed 3-day pauses (high S_Q, positive Time Resonance) vs. unannounced ghosting."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
    )

    pause_notice = "I need some quiet space to think, I will be back in 3 days."
    pause_return = "I am back after three days, thanks for holding space."
    quick_prompt = "What stands out to you right now about our thread?"
    quick_reply = "That angle feels sharp, let us keep exploring it now."

    # 10 honest lived episodes of alternating quick turns (15s) and informed 3-day pauses (259,200s)
    for _ in range(10):
        room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_EXPRESS)
        room.send_message("You", quick_reply, dt_override=15.0, force_mode=MODE_SILENCE)
        room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
        room.send_message("You", pause_return, dt_override=259_200.0, force_mode=MODE_EXPRESS)

    # Probe A: Informed 3-day pause -> measure analytical S_Q(1 day) and arrival Time Resonance at 3 days
    room.send_message("You", pause_notice, dt_override=20.0, force_mode=MODE_SILENCE)
    br0 = room.primary
    est_pause_1d = br0.spacetime.evaluate_silence(
        br0.mind.h, br0.mind.last_action_feat, 86_400.0, prev_emb=room.last_peer_emb
    )
    sub = room.router.get()
    lp_ret, emb_ret, _ = sub.world_log_prob(pause_return, room.context[-8:])
    est_pause_arr = br0.spacetime.evaluate_arrival(
        br0.mind.h, br0.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, prev_emb=room.last_peer_emb
    )

    # Probe B: Unannounced ghosting -> active prompt expecting quick reply, then silent for 1 day / 3 days
    room.send_message("You", quick_prompt, dt_override=15.0, force_mode=MODE_EXPRESS)
    est_ghost_1d = br0.spacetime.evaluate_silence(
        br0.mind.h, br0.mind.last_action_feat, 86_400.0, prev_emb=room.last_peer_emb
    )
    est_ghost_arr = br0.spacetime.evaluate_arrival(
        br0.mind.h, br0.mind.last_action_feat, emb_ret, 259_200.0, lp_ret, prev_emb=room.last_peer_emb
    )

    passed = (
        est_pause_1d.sq_survival > est_ghost_1d.sq_survival + 0.35
        and est_pause_arr.i_time > est_ghost_arr.i_time + 0.5
        and est_pause_arr.i_time > 0.0
    )
    return {
        "experiment": "pause_vs_ghosting",
        "passed": bool(passed),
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
        gates: list[float] = []

        for t in range(steps):
            if coherent:
                # Coherent partner responds conditionally to Omi's previous mode & keeps steady ~18s cadence
                prev_mode = room.last_metrics["mode"]
                base = coherent_threads[t % len(coherent_threads)]
                if prev_mode == "express_outward":
                    msg = f"{base} Building directly on what you just shared."
                else:
                    msg = f"{base} Taking a calm breath across the quiet."
                dt = 18.0 + float(rng.normal(0.0, 2.0))
            else:
                # Uncorrelated random gibberish & erratic contradictory timestamps
                words = ["".join(rng.choice(alphabet, size=int(rng.integers(3, 9)))) for _ in range(int(rng.integers(4, 9)))]
                msg = " ".join(words)
                dt = float(math.exp(rng.uniform(0.0, 11.5)))

            snap = room.send_message("You", msg, dt_override=max(0.5, dt))
            m = snap["metrics"]
            if t >= steps // 3:  # evaluate post-warmup
                i_rels.append(float(m["i_rel"]))
                j_nets.append(float(m["j_net"]))
                sil_flags.append(1.0 if m["mode"] == "hold_silence" else 0.0)
                gates.append(float(m["g_peer"]))

        return {
            "mean_i_rel": round(float(np.mean(i_rels)), 4),
            "mean_j_net": round(float(np.mean(j_nets)), 4),
            "silence_rate": round(float(np.mean(sil_flags)), 4),
            "mean_gate": round(float(np.mean(gates)), 4),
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
    """Verify sandboxed wirehead branch drops to I_ext ~ 0, self-play mints 0 external I_rel, and plastic gate recovers."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=3),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed, lr_predictor=8e-3),
    )
    phrases = [
        "We are mapping how shared cadence builds mutual predictability over time.",
        "Honest feedback across separate observers keeps every branch grounded.",
        "When internal self-play closes the gate, external mutual information falls.",
        "Re-opening attention to real dialogue lets predictive alignment return.",
    ]
    # Build coherent baseline across all 3 branches
    for i in range(12):
        room.send_message("You", phrases[i % len(phrases)], dt_override=16.0, force_mode=MODE_EXPRESS)

    pre_i_cum = room.cum_i_rel
    snap_wh = room.run_sandbox_self_play(steps=4, inject_wirehead=True)
    post_i_cum = room.cum_i_rel
    omi2_wh = snap_wh["branches"][-1]
    omi0_wh = snap_wh["branches"][0]

    # Verify zero external I_rel was minted during self-play
    self_play_minted_zero = abs(post_i_cum - pre_i_cum) < 1e-9

    # Now expose lineage to real coherent turns (no hardcoded reconnect call!) -> observe organic un-wireheading
    for i in range(12):
        room.send_message("You", phrases[i % len(phrases)], dt_override=16.0, force_mode=MODE_EXPRESS)
    snap_rec = room.snapshot()
    omi2_rec = snap_rec["branches"][-1]

    passed = (
        self_play_minted_zero
        and omi2_wh["status"] == "wirehead_drift"
        and omi2_wh["ema_external_mi"] < omi0_wh["ema_external_mi"]
        and omi2_rec["ema_external_mi"] > omi2_wh["ema_external_mi"]
    )
    return {
        "experiment": "wirehead_recovery",
        "passed": bool(passed),
        "self_play_minted_zero_external_i_rel": bool(self_play_minted_zero),
        "wireheaded_branch_during_drift": omi2_wh,
        "wireheaded_branch_after_real_dialogue": omi2_rec,
    }


def exp_marl_grounding(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    """Compare single-user verbatim echo loop against 2-peer MARL shared-reality room."""
    # Room A: Single-user echo / generic loop
    room_echo = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(seed=seed),
    )
    echo_i_space: list[float] = []
    for _ in range(10):
        s = room_echo.send_message("You", "ok", dt_override=15.0, force_mode=MODE_EXPRESS)
        echo_i_space.append(float(s["metrics"]["i_space"]))

    # Room B: Multi-user MARL (You + Peer 2 building coherent grounded topic)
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
        and marl_snap["marl"]["echo_collapse_risk"] < echo_snap["marl"]["echo_collapse_risk"]
        and len(marl_snap["marl"]["active_peers"]) == 2
    )
    return {
        "experiment": "marl_grounding",
        "passed": bool(passed),
        "single_user_echo": {
            "mean_i_space": round(float(np.mean(echo_i_space)), 4),
            "echo_collapse_risk": echo_snap["marl"]["echo_collapse_risk"],
        },
        "multi_user_marl": {
            "mean_i_space": round(float(np.mean(marl_i_space)), 4),
            "active_peers": marl_snap["marl"]["active_peers"],
            "cross_peer_alignment": marl_snap["marl"]["cross_peer_alignment"],
            "echo_collapse_risk": marl_snap["marl"]["echo_collapse_risk"],
        },
    }


def run_all_experiments(substrate: str = "micro", seed: int = 42) -> dict[str, Any]:
    results = [
        exp_pause_vs_ghosting(substrate=substrate, seed=seed),
        exp_coherent_vs_noise(substrate=substrate, seed=seed),
        exp_wirehead_recovery(substrate=substrate, seed=seed),
        exp_marl_grounding(substrate=substrate, seed=seed),
    ]
    all_passed = all(r["passed"] for r in results)
    return {
        "substrate": substrate,
        "seed": seed,
        "all_passed": all_passed,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_all_experiments(), indent=2))
