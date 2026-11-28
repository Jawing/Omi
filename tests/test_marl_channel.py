"""Tests for OmiChatRoom continuous-time channel, Time-Warp, multi-user MARL, sandboxed lineage & full eval suite."""

from __future__ import annotations

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SELF_PLAY, MODE_SILENCE
from eval.experiments import run_all_experiments


def test_room_birth_state_and_time_warp() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=3),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    s0 = room.snapshot()
    assert s0["step"] == 0
    assert abs(s0["metrics"]["i_rel"]) < 1e-6
    assert abs(s0["metrics"]["i_space"]) < 1e-6
    assert abs(s0["metrics"]["i_time"]) < 1e-6
    assert len(s0["branches"]) == 3
    assert len(s0["survival_curve"]) >= 8

    # Send message + force outward expression, then warp +3 days without sleeping
    s1 = room.send_message("You", "Let us pause for a while and see how silence feels.", force_mode=MODE_EXPRESS)
    assert s1["step"] == 1
    assert any(e["kind"] == "omi" for e in s1["events"])

    s2 = room.warp_time(259_200.0)
    assert s2["t_rel"] >= 259_200.0
    assert any(e["kind"] == "time_warp" for e in s2["events"])
    assert 0.0 <= s2["live_sq"] <= 1.0


def test_room_modes_self_play_mints_zero_external_i_rel() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=3),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=7),
    )
    room.send_message("You", "First grounded message to establish shared context.", force_mode=MODE_SILENCE)
    cum_i_before = room.cum_i_rel
    cum_c_before = room.cum_cost
    snap = room.run_sandbox_self_play(steps=3, inject_wirehead=True)
    assert abs(room.cum_i_rel - cum_i_before) < 1e-9  # ZERO external I_rel minted!
    assert room.cum_cost > cum_c_before               # REAL compute burned!
    assert snap["branches"][-1]["status"] == "wirehead_drift"

    # Also test self-play triggered during silence tick
    cum_i_before2 = room.cum_i_rel
    room.tick_silence(force_mode=MODE_SELF_PLAY)
    assert abs(room.cum_i_rel - cum_i_before2) < 1e-9


def test_room_multi_user_marl_and_physics_controls() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, n_sandboxes=2),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=11),
    )
    room.send_message("You", "Opening a shared physical space with clear cadence.", force_mode=MODE_EXPRESS)
    snap = room.send_message("Peer 2", "Joining as a second independent observer in the same room.", force_mode=MODE_EXPRESS)
    assert set(snap["marl"]["active_peers"]) == {"You", "Peer 2"}

    s_phys = room.update_physics(metabolic_beta=0.45)
    assert abs(s_phys["physics"]["metabolic_beta"] - 0.45) < 1e-5

    s_auto = room.set_substrate("auto")
    assert s_auto["substrate_active"] == "auto"

    s_reset = room.reset()
    assert s_reset["step"] == 0
    assert s_reset["events"] == []


def test_all_four_empirical_experiments_pass() -> None:
    res = run_all_experiments(substrate="micro", seed=42)
    assert res["passed_count"] == 4
    assert res["all_passed"] is True
