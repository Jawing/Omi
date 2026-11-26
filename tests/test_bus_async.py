"""Tests for conserved SharedField wave accounting, Peer/Field slot separation & Presence-Bound Time."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from agents.runner import LiveRoom
from config import KernelConfig, WorldConfig
from kernel.bus import SharedField


def test_shared_field_separation_locality_and_wave_energy_conservation() -> None:
    sf = SharedField(wave_dim=4, peer_slots=2, field_slots=1, seats=("A", "B", "C", "D"), ripple_ttl=4, r_min=0.45, r_max=2.4)
    assert sf.msg_dim == 18

    sf.emit(sender="A", amp=0.06, wave=[1.0, 0.0, 0.3, 0.0], origin=[-0.8, 0.0], energy=0.05)
    sf.emit(sender="field", amp=0.80, wave=[0.0, 1.0, 0.8, 0.0], origin=[-0.3, 0.4], energy=0.02)
    assert abs(sf.total_wave_energy() - 0.07) < 1e-6

    ev_b, vec_b, pdir_b, fdir_b = sf.perceive_for("B", [-0.5, 0.0])
    ev_c, vec_c, _, _ = sf.perceive_for("C", [0.8, 0.0])
    assert ev_b is not None
    assert float(np.linalg.norm(vec_b[0:12])) > 0.0
    assert float(np.linalg.norm(vec_b[12:18])) > 0.0
    assert pdir_b[0] < -0.9 and fdir_b[1] > 0.5
    assert ev_c is None and float(np.linalg.norm(vec_c[0:12])) == 0.0

    # Pure-field pulse never leaks into peer slots
    sf2 = SharedField(wave_dim=4, peer_slots=2, field_slots=1, seats=("A", "B"))
    sf2.emit(sender="field", amp=0.80, wave=[0.0, 1.0, 0.8, 0.0], origin=[0.0, 0.0], energy=0.03)
    ev_f, vec_f, pdir_f, fdir_f = sf2.perceive_for("B", [0.2, 0.0])
    assert ev_f is None and float(np.linalg.norm(vec_f[0:12])) == 0.0
    assert float(np.linalg.norm(vec_f[12:18])) > 0.0 and pdir_f == (0.0, 0.0) and fdir_f[0] < -0.9

    # Wave absorption + dissipation strictly conserves 100% of wave energy!
    absorbed = sf.absorb_wave_energy_for("B", [-0.5, 0.0], openness=0.8)
    dissipated = 0.0
    for _ in range(5):
        _, d = sf.advance_tick(emitted_seats=set())
        dissipated += d
    assert sf.active_waves() == []
    assert abs((absorbed + dissipated) - 0.07) < 1e-6


def test_presence_bound_time_pauses_on_no_input_and_flows_on_presence(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="field", n_agents=4, tension=0.45, seed=11),
        kernel_cfg=KernelConfig(clock_mode="presence", tick_interval_ms=85, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        # 1. Zero input -> strictly paused (dt = 0)
        s0 = room.snapshot()
        assert s0["clock_mode"] == "presence" and s0["is_paused"] is True
        time.sleep(0.32)
        s1 = room.snapshot()
        assert s1["tick"] == s0["tick"] == 0, "Environment must pause completely when user gives zero input"

        # 2. Multi-version coexistence in Quad
        room.set_seat_version("B", "from-0")
        room.set_seat_version("C", "deceptive")
        room.set_seat_version("D", "proxy")

        # 3. Intentional stillness (holding_still=True) flows living time smoothly, then pauses on release!
        room.set_human_force([0.0, 0.0], holding_still=True)
        time.sleep(0.32)
        room.set_human_force([0.0, 0.0], holding_still=False)
        s2 = room.snapshot()
        assert s2["tick"] >= 2 and s2["is_paused"] is True
        assert s2["energy_ledger"]["error"] < 1e-11
        time.sleep(0.25)
        assert room.snapshot()["tick"] == s2["tick"], "Must immediately re-pause after releasing presence"
    finally:
        room.close()


def test_continuous_live_default_and_agent_vs_agent_play(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="field", trial="shadow", n_agents=2, seed=13),
        kernel_cfg=KernelConfig(tick_interval_ms=85, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        # 1. Default clock_mode is continuous 'live' (ticks without user input)
        s0 = room.snapshot()
        assert s0["clock_mode"] == "live" and s0["is_paused"] is False
        time.sleep(0.32)
        s1 = room.snapshot()
        assert s1["tick"] >= 2 and s1["energy_ledger"]["error"] < 1e-11

        # 2. Switch to Agent <-> Agent (human_seat=None) -> both Omi-A and Omi-B update live
        s_ag0 = room.set_human_seat(None)
        assert s_ag0["human_seat"] is None and s_ag0["is_paused"] is False
        time.sleep(0.32)
        s_ag1 = room.snapshot()
        assert s_ag1["tick"] > s_ag0["tick"]
        assert s_ag1["agents"]["A"]["updates"] >= 1 and s_ag1["agents"]["B"]["updates"] >= 2
        assert s_ag1["energy_ledger"]["error"] < 1e-11

        # 3. Switch to Idle-Pause ('presence') -> strictly pauses when user is absent
        s_p0 = room.set_clock_mode("presence")
        assert s_p0["clock_mode"] == "presence" and s_p0["is_paused"] is True
        time.sleep(0.26)
        assert room.snapshot()["tick"] == s_p0["tick"]
    finally:
        room.close()

