"""Tests for SharedField wave superposition, spatial reach, LiveRoom async pulse, seats & openness."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from agents.runner import LiveRoom
from config import KernelConfig, WorldConfig
from kernel.bus import SharedField


def test_shared_field_spatial_reach_and_superposition() -> None:
    sf = SharedField(wave_dim=4, peer_slots=2, seats=("A", "B", "C"), ripple_ttl=4, r_min=0.45, r_max=2.4)
    # Local whisper from A at (-0.8, 0.0) should reach close B (-0.5, 0.0) but NOT far C (+0.8, 0.0)
    sf.emit(sender="A", amp=0.06, wave=[1.0, 0.0, 0.3, 0.0], origin=[-0.8, 0.0])
    ev_b, vec_b, dir_b = sf.perceive_for("B", [-0.5, 0.0])
    ev_c, vec_c, _ = sf.perceive_for("C", [0.8, 0.0])
    assert ev_b is not None and float(np.linalg.norm(vec_b)) > 0.0
    assert dir_b[0] < -0.9  # Wave came from -x
    assert ev_c is None and float(np.linalg.norm(vec_c)) == 0.0

    # Wide wave from C reaches A in slot 1 (A's peer_order is [B, C])
    sf.emit(sender="C", amp=0.95, wave=[0.0, 1.0, -0.4, 0.2], origin=[0.8, 0.0])
    ev_a, vec_a, _ = sf.perceive_for("A", [-0.8, 0.0])
    assert ev_a is not None
    assert float(np.linalg.norm(vec_a[6:12])) > 0.0  # Slot 1 populated by C

    # Waves expire cleanly after ripple_ttl ticks
    for _ in range(5):
        sf.advance_tick(emitted_seats=set())
    assert sf.active_waves() == []


def test_live_room_async_pulse_seats_and_openness(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="field", n_agents=3, tension=0.45, seed=11),
        kernel_cfg=KernelConfig(clock_mode="sync", tick_interval_ms=90, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        snap0 = room.snapshot()
        assert snap0["n_agents"] == 3 and snap0["human_seat"] == "A"

        # Emit open text wave and step
        snap1 = room.emit_human_wave(text="warm resonance", emit_immediately=True)
        assert snap1["tick"] >= 1
        assert len(snap1["history"]) >= 1

        # Adjust human openness and verify seat swap to Watch (None)
        room.human_openness = 0.25
        snap2 = room.set_human_seat(None)
        assert snap2["human_seat"] is None

        # Run async living pulse briefly -> ticks advance autonomously
        t_before = snap2["tick"]
        room.start_async()
        time.sleep(0.35)
        room.stop_async()
        snap3 = room.snapshot()
        assert snap3["tick"] > t_before
        assert snap3["debug"]["events_logged"] > 0
        assert Path(snap3["debug"]["events_path"]).exists()
    finally:
        room.close()
