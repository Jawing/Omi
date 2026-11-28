"""Tests for autonomous mortal OmiChatRoom, live OmiPortal network, clock jumping & 6-experiment eval suite."""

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
        assert snap["portal"]["total_nodes"] == 3
        # ALL independent Omis must pay basal silence metabolism!
        for n in snap["portal"]["nodes"]:
            assert n["energy"] < n["energy_max"]
    finally:
        portal.stop_heartbeat()


def test_portal_independent_nodes_clock_jump_and_reset() -> None:
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, metabolic_beta=0.35, beta_auto=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=11),
    )
    portal.send_user_message("Opening a private channel with my Omi.", force_mode=MODE_EXPRESS)
    snap_ex = portal.exchange_portal_turn(
        "Omi-Nova", "Omi-You", "Sharing an independent observation from Nova's world.", force_reply_mode=MODE_EXPRESS
    )
    assert snap_ex["portal"]["exchange_count"] >= 1
    assert all(m["kind"] in ("peer", "omi") for m in snap_ex["messages"])

    # +1h jump drains linear basal energy across ALL 3 independent Omis!
    e_before = {n["node_id"]: n["energy"] for n in snap_ex["portal"]["nodes"]}
    snap_1h = portal.advance_clock(3600.0)
    for n in snap_1h["portal"]["nodes"]:
        assert n["energy"] < e_before[n["node_id"]]

    # +1d jump cleanly starves & halts all nodes under simulated mortality
    snap_1d = portal.advance_clock(86_400.0)
    assert snap_1d["alive"] is False
    assert snap_1d["portal"]["alive_nodes"] == 0

    s_reset = portal.reset()
    assert s_reset["step"] == 0
    assert s_reset["alive"] is True
    assert s_reset["portal"]["alive_nodes"] == 3
    assert s_reset["messages"] == []


def test_all_six_empirical_experiments_pass() -> None:
    res = run_all_experiments(substrate="micro", seed=42)
    assert res["passed_count"] == 6
    assert res["all_passed"] is True
