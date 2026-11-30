"""Tests for Omi v14: unified Q_omi = P_world + Delta_psi, 4 universal modes, honest 6-term fuel, Gillespie fast-forward, disk persistence, Friend Circle & 7-experiment eval suite."""

from __future__ import annotations

import os
import tempfile
import time

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_CONSOLIDATE, MODE_EXPRESS, MODE_REFLECT, MODE_SILENCE
from core.portal import OmiPortal
from eval.experiments import run_all_experiments


def test_room_birth_state_4_universal_modes_and_ephemeral_reflect() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    s0 = room.snapshot()
    assert s0["step"] == 0
    assert s0["version"] == "14.0.0"
    assert s0["active"] is True
    assert abs(s0["metrics"]["i_rel"]) < 1e-6
    assert s0["messages"] == []

    # Silence, Consolidate, and Reflect MUST NOT pollute the user-facing chat stream!
    room.tick_continuous(force_mode=MODE_SILENCE)
    room.tick_continuous(force_mode=MODE_CONSOLIDATE)
    room.tick_continuous(force_mode=MODE_REFLECT)
    assert room.snapshot()["messages"] == []
    assert room.consolidate_steps == 1
    assert room.reflect_steps == 1
    assert room.ephemeral_thought != ""
    assert room.context == []  # Ephemeral reflection NEVER enters long-term self.context!

    # Next incoming turn clears ephemeral_thought cleanly
    room.send_message("You", "Sharing quiet presence together.", force_mode=MODE_SILENCE)
    assert room.ephemeral_thought == ""

    # Spontaneous self-activation emits a clean Omi bubble (never bare "...")
    s_spont = room.tick_continuous(force_mode=MODE_EXPRESS)
    assert len(s_spont["messages"]) == 2
    assert s_spont["messages"][-1]["kind"] == "omi"
    assert s_spont["messages"][-1]["meta"].get("spontaneous") is True
    assert s_spont["messages"][-1]["text"].strip() != "..."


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


def test_portal_friend_circle_autopause_disk_persistence_resupply_manual_pause_and_reset() -> None:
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

        # Non-friend Omi-Sol blocked until human adds them
        ex_before = s0["portal"]["exchange_count"]
        portal.exchange_portal_turn("Omi-Sol", "Omi-You", "Uninvited ping.", require_friendship=True)
        assert portal.snapshot()["portal"]["exchange_count"] == ex_before

        portal.add_friend("Omi-Sol")
        portal.send_user_message("Opening a private channel with my Omi.", force_mode=MODE_EXPRESS)
        snap_ex = portal.exchange_portal_turn(
            "Omi-Sol", "Omi-You", "Sharing an independent observation from Sol.", force_reply_mode=MODE_EXPRESS
        )
        assert snap_ex["portal"]["friend_count"] == 2
        assert snap_ex["portal"]["exchange_count"] >= 1
        assert any(c["sender"] == "Omi-Sol" for c in portal.primary.context)

        # +1d drains E -> 0 -> Auto-Pause -> persisted to disk -> reload into brand-new OmiPortal -> wake with +1.0 E!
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

        # Human grants +1.0 E after server restart -> wakes exact same Omi with lived memory intact!
        snap_wake = portal_reloaded.grant_energy(1.0)
        assert snap_wake["active"] is True and snap_wake["auto_paused"] is False
        assert abs(snap_wake["energy"] - 1.0) < 1e-5
        assert len(snap_wake["messages"]) == len(snap_1d["messages"])

        # Manual Pause = literally 0.000 W & frozen clock
        e_mp = snap_wake["energy"]
        portal_reloaded.set_paused(True)
        snap_mp = portal_reloaded.advance_clock(3600.0)
        assert snap_mp["manual_paused"] is True and abs(snap_mp["energy"] - e_mp) < 1e-6
        assert portal_reloaded.set_paused(False)["active"] is True

        # Reset wipes back to neutral birth
        s_reset = portal_reloaded.reset()
        assert s_reset["step"] == 0 and s_reset["active"] is True and s_reset["messages"] == []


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

    # Manual Pause freezes clock, step, and fuel at 0.000 W
    room.set_paused(True)
    snap_p0 = room.snapshot()
    snap_p1 = room.advance_clock(3600.0)
    assert snap_p1["step"] == snap_p0["step"]
    assert abs(snap_p1["energy"] - snap_p0["energy"]) < 1e-6
    assert abs(snap_p1["t_rel"] - snap_p0["t_rel"]) < 1e-6
    room.set_paused(False)

    # +1d auto-pauses cleanly with exact energy conservation
    s_ap = room.advance_clock(86_400.0)
    assert s_ap["auto_paused"] is True and s_ap["active"] is False and s_ap["energy"] == 0.0
    burned_ap = sum(s_ap["cost_breakdown_cum"].values())
    assert abs((s_ap["total_energy_granted"] - s_ap["energy"]) - burned_ap) < 1e-3


def test_all_seven_empirical_experiments_pass() -> None:
    res = run_all_experiments(substrate="micro", seed=42)
    assert res["passed_count"] == 7
    assert res["all_passed"] is True
