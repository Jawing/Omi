"""Tests for synchronous vs desynchronous async ticks, self-activation, energy budget, and SharedBus."""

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


def test_shared_bus_and_async_clock_self_activation(tmp_path: Path):
    bus = SharedBus(msg_dim=16)
    bus.publish(sender="user", text="go east", signal="EAST", embedding=[1.0] + [0.0] * 15)
    ev, vec = bus.consume_for_omi()
    assert ev is not None and ev.text == "go east"
    assert abs(float(vec[0]) - 1.0) < 1e-6
    ev2, vec2 = bus.consume_for_omi()
    assert ev2 is None and float(vec2.sum()) == 0.0

    # Real desynchronous async room ticking while user is completely idle!
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", mode="coop", seed=4, max_steps=30),
        agent_cfg=AgentConfig(),
        kernel_cfg=KernelConfig(
            clock_mode="async",
            tick_interval_ms=160,
            log_dir=str(tmp_path / "sessions"),
            feedback_log=str(tmp_path / "feedback.jsonl"),
        ),
    )
    try:
        time.sleep(0.55)
        snap = room.snapshot()
        assert snap["tick"] >= 2, "Async clock should advance ticks while user is idle!"
        assert snap["agent"]["total_ticks"] >= 2
        # Send user message asynchronously without stopping the clock
        room.send_user_message("your goal is north-east", tick_immediately=False)
        time.sleep(0.25)
        snap2 = room.snapshot()
        assert snap2["tick"] > snap["tick"]
    finally:
        room.stop_async()
