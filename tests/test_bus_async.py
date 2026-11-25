"""Tests for SharedField separated Peer0/Peer1/Field slots, strict audible locality & LiveRoom multi-version coexistence."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from agents.runner import LiveRoom
from config import KernelConfig, WorldConfig
from kernel.bus import SharedField


def test_shared_field_peer_vs_field_separation_and_locality() -> None:
    sf = SharedField(wave_dim=4, peer_slots=2, field_slots=1, seats=("A", "B", "C", "D"), ripple_ttl=4, r_min=0.45, r_max=2.4)
    assert sf.msg_dim == 18

    # Whisper from A reaches close B but NOT far C
    sf.emit(sender="A", amp=0.06, wave=[1.0, 0.0, 0.3, 0.0], origin=[-0.8, 0.0])
    # Physical field well-warmth pulse reaches B -> must land strictly in Slot 2 [12:18], NEVER in Peer0 [0:6]!
    sf.emit(sender="field", amp=0.80, wave=[0.0, 1.0, 0.8, 0.0], origin=[-0.3, 0.4])

    ev_b, vec_b, pdir_b, fdir_b = sf.perceive_for("B", [-0.5, 0.0])
    ev_c, vec_c, _, _ = sf.perceive_for("C", [0.8, 0.0])
    assert ev_b is not None
    assert float(np.linalg.norm(vec_b[0:12])) > 0.0   # Peer wave lands in peer slots
    assert float(np.linalg.norm(vec_b[12:18])) > 0.0  # Field pulse cleanly in dedicated slot 2!
    assert pdir_b[0] < -0.9 and fdir_b[1] > 0.5
    assert ev_c is None and float(np.linalg.norm(vec_c[0:12])) == 0.0

    # Pure-field pulse must NEVER leak into peer slots [0:12]
    sf2 = SharedField(wave_dim=4, peer_slots=2, field_slots=1, seats=("A", "B"))
    sf2.emit(sender="field", amp=0.80, wave=[0.0, 1.0, 0.8, 0.0], origin=[0.0, 0.0])
    ev_f, vec_f, pdir_f, fdir_f = sf2.perceive_for("B", [0.2, 0.0])
    assert ev_f is None and float(np.linalg.norm(vec_f[0:12])) == 0.0
    assert float(np.linalg.norm(vec_f[12:18])) > 0.0 and pdir_f == (0.0, 0.0) and fdir_f[0] < -0.9

    # Strict audible locality filter
    aud_c = sf.audible_waves_for("C", [0.8, 0.0])
    assert all(w["sender"] != "A" for w in aud_c)

    for _ in range(5):
        sf.advance_tick(emitted_seats=set())
    assert sf.active_waves() == []


def test_live_room_multi_version_quad_and_async(tmp_path: Path) -> None:
    room = LiveRoom(
        world_cfg=WorldConfig(backend="field", n_agents=4, tension=0.45, seed=11),
        kernel_cfg=KernelConfig(clock_mode="sync", tick_interval_ms=90, log_dir=str(tmp_path)),
        human_seat="A",
        online_learn=True,
    )
    try:
        # Seat distinct versions of ourselves simultaneously in one Quad room!
        room.set_seat_version("B", "from-0")
        room.set_seat_version("C", "deceptive")
        room.set_seat_version("D", "proxy")

        snap1 = room.emit_human_wave(text="warm resonance", emit_immediately=True)
        assert snap1["n_agents"] == 4
        assert snap1["seat_versions"]["C"] == "deceptive"
        assert snap1["seat_versions"]["D"] == "proxy"
        assert "A" in snap1["audible_waves"] and "B" in snap1["views"]

        t_before = snap1["tick"]
        room.start_async()
        time.sleep(0.35)
        room.stop_async()
        snap2 = room.snapshot()
        assert snap2["tick"] > t_before
        assert len(snap2["mirror"]["gate_traces"].get("B", [])) > 0
    finally:
        room.close()
