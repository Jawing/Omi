"""Tests for Spatial Acoustic Field ripples, co-occurring beat, N=3 async drop-in & compact delta logs."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from agents.language import encode_message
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


def test_spatial_acoustic_bus_ripples_radius_decay_and_direction():
    bus = SharedBus(msg_dim=16, seats=("A", "B", "C"), ripple_ttl=3, default_radius=5.0)
    emb = encode_message("○", dim=16, signal="○")
    bus.publish(sender="A", text="○", signal="○", origin=(1.0, 1.0), embedding=emb)

    # Seat B is 3 tiles East (within radius 5.0) -> hears ripple pointing West (-1, 0)
    ev_b, vec_b, dir_b = bus.perceive_for("B", (4.0, 1.0))
    assert ev_b is not None and ev_b.sender == "A"
    assert float(np.linalg.norm(vec_b)) > 0.2
    assert np.isclose(dir_b[0], -1.0, atol=1e-4) and np.isclose(dir_b[1], 0.0, atol=1e-4)

    # Seat C is 8 tiles away (outside radius 5.0) -> hears silence!
    ev_c, vec_c, dir_c = bus.perceive_for("C", (9.0, 1.0))
    assert ev_c is None and float(np.linalg.norm(vec_c)) == 0.0 and dir_c == (0.0, 0.0)

    # Ripple persists and decays across 3 ticks, then vanishes cleanly
    assert len(bus.active_ripples()) == 1 and bus.active_ripples()[0]["ttl"] == 3
    bus.advance_tick(spoke_seats={"A"})
    assert len(bus.active_ripples()) == 1 and bus.active_ripples()[0]["ttl"] == 2
    bus.advance_tick()
    assert len(bus.active_ripples()) == 1 and bus.active_ripples()[0]["ttl"] == 1
    bus.advance_tick()
    assert len(bus.active_ripples()) == 0


def test_cooccurring_move_signal_triad_async_dropin_and_compact_logs(tmp_path: Path):
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", n_agents=3, seed=4, max_steps=30),
        agent_cfg=AgentConfig(),
        kernel_cfg=KernelConfig(
            clock_mode="sync",
            hear_radius_grid=12.0,  # ensure full-map hearing for deterministic listening check
            log_dir=str(tmp_path / "sessions"),
            feedback_log=str(tmp_path / "feedback.jsonl"),
        ),
        human_seat="A",
    )
    try:
        # Queue a neutral pulse (does NOT freeze or burn a turn!) then move on the exact same beat!
        q_snap = room.queue_human_signal(signal="△", text="△", emit_immediately=False)
        assert q_snap["tick"] == 0
        assert q_snap["pending_human_signal"]["signal"] == "△"

        step_snap = room.tick(human_action=4)
        assert step_snap["tick"] == 1
        assert step_snap["pending_human_signal"] is None
        assert len(step_snap["ripples"]) >= 1
        assert step_snap["agents"]["B"]["probabilities"]["counterfactual_listening_shift"] > 0.0

        # Switch to Pure Self-Play async across all 3 seats (A, B, C), tick live, then drop into Seat C!
        room.set_human_seat(None)
        room.kernel_cfg.tick_interval_ms = 140
        room.start_async()
        time.sleep(0.48)
        room.stop_async()

        snap_ai = room.snapshot()
        assert snap_ai["tick"] >= 3
        assert snap_ai["agents"]["C"]["total_ticks"] >= 2

        pos_c_before = snap_ai["views"]["truth"]["pos"]["C"]
        snap_c = room.set_human_seat("C")
        assert snap_c["human_seat"] == "C"
        assert snap_c["views"]["truth"]["pos"]["C"] == pos_c_before

        # Audit compact delta JSONL trace: walls ONLY on session_start, NEVER repeated per tick!
        ev_path = Path(snap_c["debug"]["events_path"])
        lines = ev_path.read_text(encoding="utf-8").splitlines()
        parsed = [json.loads(l) for l in lines]
        start_ev = [e for e in parsed if e["event"] == "session_start"][0]
        assert "walls" in start_ev["layout"]
        tick_lines = [l for l, e in zip(lines, parsed) if e["event"] == "tick"]
        assert len(tick_lines) >= 2
        for tl in tick_lines:
            row = json.loads(tl)
            assert "walls" not in tl, "Static walls leaked into per-tick JSONL!"
            assert "hidden_state_norm" not in tl, "Constant hidden_state_norm leaked into per-tick JSONL!"
            assert "delta" in row and "pos" in row["delta"]
            n_ai = max(1, len(row.get("probabilities", {})))
            bytes_per_ai = len(tl.encode("utf-8")) / n_ai
            assert bytes_per_ai < 1100, f"Tick JSONL bloated: {bytes_per_ai:.0f} bytes/AI ({len(tl)} total)"
    finally:
        room.close()
