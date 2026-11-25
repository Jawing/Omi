"""Tests for bidirectional SharedBus, EnergyBudget, async self-play clock & live Seat A takeover."""

from __future__ import annotations

from pathlib import Path
import time

from agents.runner import LiveRoom
from config import AgentConfig, KernelConfig, WorldConfig
from kernel import EnergyBudget, SharedBus


def test_energy_budget_recharge_and_depletion():
    b = EnergyBudget(max_energy=1.0, recharge=0.10, speak_cost=0.40, listen_cost=0.10, move_cost=0.05)
    assert b.can_speak() is True
    for _ in range(4):
        b.step(spoke=True, gate=1.0, moved=True)
    assert b.can_speak() is False
    for _ in range(6):
        b.step(spoke=False, gate=0.0, moved=False)
    assert b.can_speak() is True


def test_bidirectional_bus_async_self_play_and_live_seat_takeover(tmp_path: Path):
    bus = SharedBus(msg_dim=16)
    bus.publish(sender="A", text="go east", signal="EAST", embedding=[1.0] + [0.0] * 15)
    bus.publish(sender="B", text="vault north", signal="VAULT", embedding=[0.0, 1.0] + [0.0] * 14)

    ev_b, vec_b = bus.consume_for("B")
    ev_a, vec_a = bus.consume_for("A")
    assert ev_b is not None and ev_b.sender == "A" and abs(float(vec_b[0]) - 1.0) < 1e-6
    assert ev_a is not None and ev_a.sender == "B" and abs(float(vec_a[1]) - 1.0) < 1e-6

    # Real Omi-vs-Omi async self-play room ticking live!
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", mode="general_sum", seed=4, max_steps=30),
        agent_cfg=AgentConfig(),
        kernel_cfg=KernelConfig(
            clock_mode="async",
            tick_interval_ms=160,
            log_dir=str(tmp_path / "sessions"),
            feedback_log=str(tmp_path / "feedback.jsonl"),
        ),
        seat_mode="omi_vs_omi",
    )
    try:
        time.sleep(0.55)
        snap = room.snapshot()
        assert snap["tick"] >= 2
        assert snap["agents"]["A"]["total_ticks"] >= 2
        assert snap["agents"]["B"]["total_ticks"] >= 2

        # Live Seat A takeover without resetting the map!
        pos_before = snap["views"]["truth"]["pos_A"]
        room.stop_async()
        snap_h = room.set_seat_mode("human_vs_omi")
        assert snap_h["seat_mode"] == "human_vs_omi"
        assert snap_h["views"]["truth"]["pos_A"] == pos_before
    finally:
        room.close()
