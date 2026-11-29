"""Tests for Omi 13.0: honest 6-term fuel, E=0 auto-pause + resupply wake, manual 0-watt pause, human Friend Circle, per-peer clocks, and 6-experiment eval suite."""

from __future__ import annotations

import time

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SELF_PLAY, MODE_SILENCE
from core.portal import OmiPortal
from eval.experiments import run_all_experiments


def test_room_birth_state_clean_stream_and_spontaneous_self_activation() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    s0 = room.snapshot()
    assert s0["step"] == 0
    assert s0["version"] == "13.1.0"
    assert s0["active"] is True
    assert s0["manual_paused"] is False
    assert s0["auto_paused"] is False
    assert abs(s0["metrics"]["i_rel"]) < 1e-6
    assert "g_peer" not in s0["metrics"]
    assert s0["messages"] == []

    # Silence and internal self-play MUST NOT pollute the conversation stream with pills!
    room.tick_continuous(force_mode=MODE_SILENCE)
    room.tick_continuous(force_mode=MODE_SELF_PLAY)
    assert room.snapshot()["messages"] == []

    # Spontaneous self-activation even on an empty room emits a clean Omi bubble!
    s_spont = room.tick_continuous(force_mode=MODE_EXPRESS)
    assert len(s_spont["messages"]) == 1
    assert s_spont["messages"][0]["kind"] == "omi"
    assert s_spont["messages"][0]["meta"].get("spontaneous") is True


def test_autonomous_portal_heartbeat_runs_continuously() -> None:
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, heartbeat_sec=0.5),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=7),
        enable_heartbeat=True,
    )
    try:
        time.sleep(1.3)
        snap = portal.snapshot()
        assert snap["heartbeat_active"] is True
        assert snap["step"] >= 1
        assert snap["portal"]["total_nodes"] == 4
        assert snap["portal"]["friend_count"] == 1
        # ALL independent active Omis pay basal silence metabolism!
        for n in snap["portal"]["nodes"]:
            assert n["energy"] < n["energy_max"]
    finally:
        portal.stop_heartbeat()


def test_portal_friend_circle_autopause_resupply_manual_pause_and_reset() -> None:
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=11),
    )
    s0 = portal.snapshot()
    assert s0["portal"]["total_nodes"] == 4
    assert s0["portal"]["friend_count"] == 1
    assert len(s0["portal"]["recommendations"]) == 2

    # Non-friend Omi-Sol blocked until human explicitly adds them
    ex_before = s0["portal"]["exchange_count"]
    portal.exchange_portal_turn("Omi-Sol", "Omi-You", "Uninvited ping.", require_friendship=True)
    assert portal.snapshot()["portal"]["exchange_count"] == ex_before

    # Human adds Omi-Sol -> exchange succeeds and unified memory sees it!
    portal.add_friend("Omi-Sol")
    portal.send_user_message("Opening a private channel with my Omi.", force_mode=MODE_EXPRESS)
    snap_ex = portal.exchange_portal_turn(
        "Omi-Sol", "Omi-You", "Sharing an independent observation from Sol.", force_reply_mode=MODE_EXPRESS
    )
    assert snap_ex["portal"]["friend_count"] == 2
    assert snap_ex["portal"]["exchange_count"] >= 1
    assert all(m["kind"] in ("peer", "omi") for m in snap_ex["messages"])
    assert any(c["sender"] == "Omi-Sol" for c in portal.primary.context)

    # +1h jump drains honest linear basal fuel across ALL 4 independent Omis
    e_before = {n["node_id"]: n["energy"] for n in snap_ex["portal"]["nodes"]}
    snap_1h = portal.advance_clock(3600.0)
    for n in snap_1h["portal"]["nodes"]:
        assert n["energy"] < e_before[n["node_id"]]

    # +1d jump drains E -> 0 -> Auto-Pause (memory preserved!)
    snap_1d = portal.advance_clock(86_400.0)
    assert snap_1d["active"] is False
    assert snap_1d["auto_paused"] is True
    assert snap_1d["energy"] == 0.0
    assert snap_1d["portal"]["active_nodes"] == 0
    assert len(snap_1d["messages"]) >= 1

    # Human grants +1.0 E -> wakes Omi-You with lived memory intact!
    snap_wake = portal.grant_energy(1.0)
    assert snap_wake["active"] is True
    assert snap_wake["auto_paused"] is False
    assert abs(snap_wake["energy"] - 1.0) < 1e-5
    assert len(snap_wake["messages"]) == len(snap_1d["messages"])

    # Manual Pause = literally 0.000 W & frozen clock
    e_mp = snap_wake["energy"]
    portal.set_paused(True)
    snap_mp = portal.advance_clock(3600.0)
    assert snap_mp["manual_paused"] is True
    assert snap_mp["active"] is False
    assert abs(snap_mp["energy"] - e_mp) < 1e-6
    snap_res = portal.set_paused(False)
    assert snap_res["active"] is True

    # Reset performs true wipe back to neutral birth
    s_reset = portal.reset()
    assert s_reset["step"] == 0
    assert s_reset["active"] is True
    assert s_reset["portal"]["active_nodes"] == 4
    assert s_reset["portal"]["friend_count"] == 1
    assert s_reset["messages"] == []


def test_gillespie_fast_forward_simulates_outputs_and_conserves_fuel() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    s_msg = room.send_message("You", "Let us share a quiet afternoon.", force_mode=MODE_EXPRESS)
    s_ff = room.advance_clock(900.0)
    assert s_ff["silence_elapsed_sec"] >= 899.0
    assert s_ff["step"] > s_msg["step"] + 2  # genuine multi-step Gillespie + checkpoint trajectory
    assert s_ff["energy"] < s_msg["energy"]

    # Exact physical conservation of energy across all simulated events
    burned_ff = sum(s_ff["cost_breakdown_cum"].values())
    assert abs((s_ff["total_energy_granted"] - s_ff["energy"]) - burned_ff) < 1e-3

    # Genuine spontaneous Omi messages emitted into chat during fast-forward
    spont = [m for m in s_ff["messages"] if m["kind"] == "omi" and m.get("meta", {}).get("spontaneous")]
    assert len(spont) >= 1, "Expected at least one genuine spontaneous Omi message during +15m fast-forward"

    # Manual Pause stays 0.000 W and freezes clock & step count completely
    room.set_paused(True)
    snap_p0 = room.snapshot()
    snap_p1 = room.advance_clock(3600.0)
    assert snap_p1["step"] == snap_p0["step"]
    assert abs(snap_p1["energy"] - snap_p0["energy"]) < 1e-6
    assert abs(snap_p1["t_rel"] - snap_p0["t_rel"]) < 1e-6
    room.set_paused(False)

    # +1d drains to exact E=0 Auto-Pause while conserving total fuel
    s_ap = room.advance_clock(86_400.0)
    assert s_ap["auto_paused"] is True and s_ap["active"] is False and s_ap["energy"] == 0.0
    burned_ap = sum(s_ap["cost_breakdown_cum"].values())
    assert abs((s_ap["total_energy_granted"] - s_ap["energy"]) - burned_ap) < 1e-3


def test_all_six_empirical_experiments_pass() -> None:
    res = run_all_experiments(substrate="micro", seed=42)
    assert res["passed_count"] == 6
    assert res["all_passed"] is True
