"""Tests for v5 whisper-vs-shout radius, 2x8 per-peer slots, balanced gate economy & compact delta logs."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from agents.language import encode_vocal_slot
from agents.runner import LiveRoom
from config import AgentConfig, KernelConfig, WorldConfig
from kernel import EnergyBudget, SharedBus


def test_balanced_energy_budget_whisper_vs_shout_and_gate_pressure():
    b = EnergyBudget()
    assert b.cost_for_loudness(0.0) < b.cost_for_loudness(1.0)
    # Wide-open attention gate + movement creates real slight metabolic drain (< 0 net)
    b.step(spoke=False, gate=1.0, moved=True)
    assert b.energy < 1.0
    # Relaxed gate + movement recharges back to 1.0
    b.step(spoke=False, gate=0.2, moved=True)
    assert b.energy == 1.0
    # Loud shouts deplete faster than whispers
    for _ in range(5):
        b.step(spoke=True, gate=1.0, moved=True, loudness=1.0)
    assert b.can_speak(1.0) is False


def test_spatial_bus_whisper_vs_shout_and_independent_per_peer_slots():
    bus = SharedBus(slot_dim=8, peer_slots=2, seats=("A", "B", "C"), ripple_ttl=3, r_min=3.0, r_max=9.5)

    # Seat A WHISPERS (loudness=0.0 -> r=3.0) from (1, 1) with symbol ○
    sv_a = encode_vocal_slot(signal="○", point_vec=(1.0, 0.0), loudness=0.0)
    bus.publish(sender="A", text="○", signal="○", point_vec=(1.0, 0.0), loudness=0.0, origin=(1.0, 1.0), slot_vec=sv_a)

    # Seat C SHOUTS (loudness=1.0 -> r=9.5) from (8, 8) with symbol ◇
    sv_c = encode_vocal_slot(signal="◇", point_vec=(0.0, -1.0), loudness=1.0, text="free text")
    bus.publish(sender="C", text="◇", signal="◇", point_vec=(0.0, -1.0), loudness=1.0, origin=(8.0, 8.0), slot_vec=sv_c)

    # Listener B at (2, 1) hears BOTH: C (cyclic peer 0 of B!) in dims 0..7 AND A (cyclic peer 1 of B!) in dims 8..15!
    ev_b, vec_b, _ = bus.perceive_for("B", (2.0, 1.0))
    assert ev_b is not None and vec_b.shape == (16,)
    assert float(np.linalg.norm(vec_b[:8])) > 0.1, "Expected Peer 0 (C's shout) in slot 0!"
    assert float(np.linalg.norm(vec_b[8:])) > 0.1, "Expected Peer 1 (A's whisper) in slot 1!"

    # Far listener B at (7, 7) is OUTSIDE A's whisper (r=3.0) -> hears ONLY C's shout (slot 0), slot 1 == 0!
    _, vec_far, _ = bus.perceive_for("B", (7.0, 7.0))
    assert float(np.linalg.norm(vec_far[:8])) > 0.1
    assert float(np.linalg.norm(vec_far[8:])) == 0.0


def test_cooccurring_vocal_beat_triad_async_dropin_and_compact_logs(tmp_path: Path):
    room = LiveRoom(
        world_cfg=WorldConfig(backend="grid", n_agents=3, seed=4, max_steps=30),
        agent_cfg=AgentConfig(),
        kernel_cfg=KernelConfig(
            clock_mode="sync",
            hear_radius_min_grid=12.0,
            hear_radius_max_grid=12.0,
            log_dir=str(tmp_path / "sessions"),
            feedback_log=str(tmp_path / "feedback.jsonl"),
        ),
        human_seat="A",
    )
    try:
        q_snap = room.queue_human_signal(signal="△", point_vec=(1.0, 0.0), loudness=0.9, emit_immediately=False)
        assert q_snap["tick"] == 0 and q_snap["pending_human_signal"]["signal"] == "△"

        step_snap = room.tick(human_action=4)
        assert step_snap["tick"] == 1 and len(step_snap["ripples"]) >= 1
        assert step_snap["agents"]["B"]["probabilities"]["counterfactual_listening_shift"] > 0.0

        room.set_human_seat(None)
        room.kernel_cfg.tick_interval_ms = 140
        room.start_async()
        time.sleep(0.45)
        room.stop_async()

        snap_ai = room.snapshot()
        assert snap_ai["tick"] >= 2 and snap_ai["agents"]["C"]["total_ticks"] >= 1

        pos_c_before = snap_ai["views"]["truth"]["pos"]["C"]
        snap_c = room.set_human_seat("C")
        assert snap_c["human_seat"] == "C" and snap_c["views"]["truth"]["pos"]["C"] == pos_c_before

        ev_path = Path(snap_c["debug"]["events_path"])
        lines = ev_path.read_text(encoding="utf-8").splitlines()
        parsed = [json.loads(l) for l in lines]
        start_ev = [e for e in parsed if e["event"] == "session_start"][0]
        assert "walls" in start_ev["layout"]
        tick_lines = [l for l, e in zip(lines, parsed) if e["event"] == "tick"]
        assert len(tick_lines) >= 2
        for tl in tick_lines:
            row = json.loads(tl)
            assert "walls" not in tl and "hidden_state_norm" not in tl
            assert "delta" in row and "pos" in row["delta"]
            n_ai = max(1, len(row.get("probabilities", {})))
            assert len(tl.encode("utf-8")) / n_ai < 1200
    finally:
        room.close()
