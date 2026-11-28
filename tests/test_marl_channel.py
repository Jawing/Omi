"""Tests for autonomous continuous-time OmiChatRoom, self-activation heartbeat, clean speech-only stream & eval suite."""

from __future__ import annotations

import time

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SELF_PLAY, MODE_SILENCE
from eval.experiments import run_all_experiments


def test_room_birth_state_clean_stream_and_spontaneous_self_activation() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=3),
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


def test_autonomous_background_heartbeat_thread_runs_continuously() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2, heartbeat_sec=0.5),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=7),
        enable_heartbeat=True,
    )
    try:
        time.sleep(1.3)
        snap = room.snapshot()
        assert snap["heartbeat_active"] is True
        assert snap["step"] >= 1
    finally:
        room.stop_heartbeat()


def test_room_self_play_mints_zero_external_i_rel_and_marl() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=3),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=11),
    )
    room.send_message("You", "Opening a shared continuous channel.", force_mode=MODE_SILENCE)
    cum_i_before = room.cum_i_rel
    cum_c_before = room.cum_cost
    room.tick_continuous(force_mode=MODE_SELF_PLAY)
    assert abs(room.cum_i_rel - cum_i_before) < 1e-9
    assert room.cum_cost > cum_c_before

    snap = room.send_message("Peer 2", "Joining as a second independent speaker.", force_mode=MODE_EXPRESS)
    assert set(snap["marl"]["active_peers"]) == {"You", "Peer 2"}
    assert all(m["kind"] in ("peer", "omi") for m in snap["messages"])

    s_reset = room.reset()
    assert s_reset["step"] == 0
    assert s_reset["messages"] == []


def test_all_four_empirical_experiments_pass() -> None:
    res = run_all_experiments(substrate="micro", seed=42)
    assert res["passed_count"] == 4
    assert res["all_passed"] is True
