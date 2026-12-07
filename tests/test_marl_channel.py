"""Tests for agent runtime, 2 outward modes + idle consolidation, continuous-time simulation, peers, and all 9 basis experiments."""

from __future__ import annotations

import os
import tempfile
import time

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SILENCE
from core.portal import OmiPortal
from eval.experiments import run_all_experiments


def test_room_birth_state_two_modes_and_idle_consolidation() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=4.0, idle_consolidate_interval_sec=5.0),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    s0 = room.snapshot()
    assert s0["step"] == 0
    assert s0["active"] is True
    assert "model" in s0 and s0["model"]["substrate"] == "micro"
    assert abs(s0["metrics"]["i_rel"]) < 1e-6
    assert abs(s0["metrics"]["incoming_speak_prob"] - 0.5) < 1e-4
    assert s0["messages"] == []

    # Quiet tick with empty InformationBank performs passive rest (0 consolidations, 0 messages)
    room.tick_continuous(dt_beat_override=10.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    assert room.snapshot()["messages"] == []
    assert room.consolidate_steps == 0

    # User message enters InformationBank D_i; next quiet tick with sufficient interval consolidates inside hold_silence
    room.send_message("You", "Sharing quiet alpine telemetry presence.", force_mode=MODE_SILENCE)
    assert len(room.memory) == 1
    assert room.memory.unconsolidated_count == 1

    s_idle = room.tick_continuous(
        dt_beat_override=20.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=True
    )
    assert room.consolidate_steps == 1
    assert room.memory.unconsolidated_count == 0
    assert s_idle["metrics"]["mode"] == "hold_silence"
    assert s_idle["metrics"]["i_space"] == 0.0

    # Once caught up, further quiet ticks stay at passive rest (do not burn consolidation energy!)
    room.tick_continuous(
        dt_beat_override=20.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=True
    )
    assert room.consolidate_steps == 1

    # Spontaneous outward activation emits a message bubble
    s_spont = room.tick_continuous(force_mode=MODE_EXPRESS)
    assert len(s_spont["messages"]) == 2
    assert s_spont["messages"][-1]["kind"] == "omi"
    assert s_spont["messages"][-1]["meta"].get("spontaneous") is True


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
        for n in snap["portal"]["nodes"]:
            assert n["energy"] < n["energy_max"]
    finally:
        portal.stop_heartbeat()


def test_portal_peers_autopause_persistence_resupply_pause_and_reset() -> None:
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "portal.pt")
        portal = OmiPortal(
            physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, metabolic_beta=0.35),
            substrate_cfg=SubstrateConfig(active_substrate="micro"),
            rl_cfg=RLConfig(seed=11),
            state_path=ckpt,
        )
        s0 = portal.snapshot()
        assert s0["portal"]["total_nodes"] == 4
        assert s0["portal"]["friend_count"] == 1
        assert len(s0["portal"]["recommendations"]) == 2

        ex_before = s0["portal"]["exchange_count"]
        portal.exchange_portal_turn("peer-2", "local", "Uninvited ping.", require_friendship=True)
        assert portal.snapshot()["portal"]["exchange_count"] == ex_before

        portal.add_friend("peer-2")
        portal.send_user_message("Opening a private channel.", force_mode=MODE_EXPRESS)
        snap_ex = portal.exchange_portal_turn(
            "peer-2", "local", "Sharing an independent observation from peer-2.", force_reply_mode=MODE_EXPRESS
        )
        assert snap_ex["portal"]["friend_count"] == 2
        assert snap_ex["portal"]["exchange_count"] >= 1
        assert any(c["sender"] == "peer-2" for c in portal.primary.context)

        snap_1d = portal.advance_clock(86_400.0)
        assert snap_1d["active"] is False and snap_1d["auto_paused"] is True and snap_1d["energy"] == 0.0
        assert os.path.exists(ckpt)

        portal_reloaded = OmiPortal(
            physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, metabolic_beta=0.35),
            substrate_cfg=SubstrateConfig(active_substrate="micro"),
            rl_cfg=RLConfig(seed=99),
            state_path=ckpt,
        )
        sr_load = portal_reloaded.snapshot()
        assert sr_load["auto_paused"] is True and sr_load["energy"] == 0.0
        assert sr_load["portal"]["friend_count"] == 2
        assert len(sr_load["messages"]) == len(snap_1d["messages"])
        assert len(portal_reloaded.primary.memory) == len(portal.primary.memory)

        snap_wake = portal_reloaded.grant_energy(1.0)
        assert snap_wake["active"] is True and snap_wake["auto_paused"] is False
        assert abs(snap_wake["energy"] - 1.0) < 1e-5
        assert len(snap_wake["messages"]) == len(snap_1d["messages"])

        e_mp = snap_wake["energy"]
        portal_reloaded.set_paused(True)
        snap_mp = portal_reloaded.advance_clock(3600.0)
        assert snap_mp["manual_paused"] is True and abs(snap_mp["energy"] - e_mp) < 1e-6
        assert portal_reloaded.set_paused(False)["active"] is True

        s_reset = portal_reloaded.reset()
        assert s_reset["step"] == 0 and s_reset["active"] is True and s_reset["messages"] == []
        assert len(portal_reloaded.primary.memory) == 0


def test_gillespie_fast_forward_simulates_outputs_and_conserves_fuel() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    s_msg = room.send_message("You", "Let us share a quiet afternoon.", force_mode=MODE_EXPRESS)
    s_ff = room.advance_clock(900.0)
    assert s_ff["silence_elapsed_sec"] >= 899.0
    assert s_ff["step"] > s_msg["step"] + 2
    assert s_ff["energy"] < s_msg["energy"]

    burned_ff = sum(s_ff["cost_breakdown_cum"].values())
    assert abs((s_ff["total_energy_granted"] - s_ff["energy"]) - burned_ff) < 1e-3

    spont = [m for m in s_ff["messages"] if m["kind"] == "omi" and m.get("meta", {}).get("spontaneous")]
    assert len(spont) >= 1

    room.set_paused(True)
    snap_p0 = room.snapshot()
    snap_p1 = room.advance_clock(3600.0)
    assert snap_p1["step"] == snap_p0["step"]
    assert abs(snap_p1["energy"] - snap_p0["energy"]) < 1e-6
    assert abs(snap_p1["t_rel"] - snap_p0["t_rel"]) < 1e-6
    room.set_paused(False)

    s_ap = room.advance_clock(86_400.0)
    assert s_ap["auto_paused"] is True and s_ap["active"] is False and s_ap["energy"] == 0.0
    burned_ap = sum(s_ap["cost_breakdown_cum"].values())
    assert abs((s_ap["total_energy_granted"] - s_ap["energy"]) - burned_ap) < 1e-3


def test_all_nine_basis_experiments_pass() -> None:
    res = run_all_experiments(substrate="micro", seed=42)
    assert res["passed_count"] == 9, [r for r in res["results"] if not r["passed"]]
    assert res["all_passed"] is True
