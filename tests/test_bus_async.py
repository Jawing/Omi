"""Tests for compact 4D PingBus, continuous Live default, Pause-idle & Agent-vs-Agent co-adaptation."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from agents.runner import LiveRoom
from config import KernelConfig, WorldConfig
from kernel.bus import SharedField


def test_compact_4d_ping_bus_routing_and_ttl() -> None:
    bus = SharedField(tone_dim=2, seats=("A", "B", "C"), ripple_ttl=4, r_min=0.85, r_max=2.6)
    assert bus.msg_dim == 4

    bus.emit(sender="A", tone=[0.9, -0.4], origin=[-0.8, 0.0], radius=1.0)
    ev_b, msg_b, dir_b = bus.perceive_for("B", [-0.4, 0.0])
    ev_c, msg_c, _ = bus.perceive_for("C", [0.8, 0.0])
    assert ev_b is not None and msg_b.shape == (4,)
    assert dir_b[0] < -0.9 and msg_b[2] > 0.8 and msg_b[3] < -0.3
    assert ev_c is None and float(np.linalg.norm(msg_c)) == 0.0

    for _ in range(5):
        bus.advance_tick(emitted_seats=set())
    assert bus.active_waves() == []


def test_presence_idle_pause_and_resume(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", depth=4, seed=11),
        kernel_cfg=KernelConfig(clock_mode="presence", tick_interval_ms=85, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        s0 = room.snapshot()
        assert s0["clock_mode"] == "presence" and s0["is_paused"] is True and s0["n_agents"] == 3
        time.sleep(0.26)
        assert room.snapshot()["tick"] == 0

        room.set_seat_version("C", "deceptive")
        room.set_human_force([0.0, 0.0], holding_still=True)
        time.sleep(0.28)
        room.set_human_force([0.0, 0.0], holding_still=False)
        s2 = room.snapshot()
        assert s2["tick"] >= 2 and s2["is_paused"] is True
        time.sleep(0.22)
        assert room.snapshot()["tick"] == s2["tick"]
    finally:
        room.close()


def test_continuous_live_default_and_agent_vs_agent_play(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", depth=2, seed=13),
        kernel_cfg=KernelConfig(tick_interval_ms=85, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        s0 = room.snapshot()
        assert s0["clock_mode"] == "live" and s0["is_paused"] is False
        time.sleep(0.28)
        s1 = room.snapshot()
        assert s1["tick"] >= 2

        s_ag0 = room.set_human_seat(None)
        assert s_ag0["human_seat"] is None and s_ag0["is_paused"] is False
        time.sleep(0.28)
        s_ag1 = room.snapshot()
        assert s_ag1["tick"] > s_ag0["tick"]
        assert s_ag1["agents"]["A"]["updates"] >= 1 and s_ag1["agents"]["B"]["updates"] >= 2

        s_p0 = room.set_clock_mode("presence")
        assert s_p0["clock_mode"] == "presence" and s_p0["is_paused"] is True
        time.sleep(0.22)
        assert room.snapshot()["tick"] == s_p0["tick"]
    finally:
        room.close()
