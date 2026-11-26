"""Tests for SharedField signal routing, continuous Live default, Pause-idle & Agent-vs-Agent play."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from agents.runner import LiveRoom
from config import KernelConfig, WorldConfig
from kernel.bus import SharedField


def test_shared_field_separation_locality_and_wave_energy_conservation() -> None:
    sf = SharedField(wave_dim=4, peer_slots=2, field_slots=1, seats=("A", "B", "C"), ripple_ttl=4, r_min=0.45, r_max=2.4)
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

    absorbed = sf.absorb_wave_energy_for("B", [-0.5, 0.0], openness=0.8)
    dissipated = 0.0
    for _ in range(5):
        _, d = sf.advance_tick(emitted_seats=set())
        dissipated += d
    assert sf.active_waves() == []
    assert abs((absorbed + dissipated) - 0.07) < 1e-6


def test_presence_idle_pause_and_resume(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", stage=4, seed=11),
        kernel_cfg=KernelConfig(clock_mode="presence", tick_interval_ms=85, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        s0 = room.snapshot()
        assert s0["clock_mode"] == "presence" and s0["is_paused"] is True and s0["n_agents"] == 3
        time.sleep(0.28)
        assert room.snapshot()["tick"] == 0, "Pause-idle mode must stay paused with zero input"

        room.set_seat_version("C", "deceptive")
        room.set_human_force([0.0, 0.0], holding_still=True)
        time.sleep(0.30)
        room.set_human_force([0.0, 0.0], holding_still=False)
        s2 = room.snapshot()
        assert s2["tick"] >= 2 and s2["is_paused"] is True
        time.sleep(0.24)
        assert room.snapshot()["tick"] == s2["tick"]
    finally:
        room.close()


def test_continuous_live_default_and_agent_vs_agent_play(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", stage=2, seed=13),
        kernel_cfg=KernelConfig(tick_interval_ms=85, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        s0 = room.snapshot()
        assert s0["clock_mode"] == "live" and s0["is_paused"] is False
        time.sleep(0.30)
        s1 = room.snapshot()
        assert s1["tick"] >= 2

        s_ag0 = room.set_human_seat(None)
        assert s_ag0["human_seat"] is None and s_ag0["is_paused"] is False
        time.sleep(0.30)
        s_ag1 = room.snapshot()
        assert s_ag1["tick"] > s_ag0["tick"]
        assert s_ag1["agents"]["A"]["updates"] >= 1 and s_ag1["agents"]["B"]["updates"] >= 2

        s_p0 = room.set_clock_mode("presence")
        assert s_p0["clock_mode"] == "presence" and s_p0["is_paused"] is True
        time.sleep(0.24)
        assert room.snapshot()["tick"] == s_p0["tick"]
    finally:
        room.close()
