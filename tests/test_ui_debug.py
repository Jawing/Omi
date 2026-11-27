"""Tests for Omi 10.0 Flask Studio API (zero wave bar, stone shaping /api/shape, live Glass-Box /api/physics & Grid <-> MuJoCo)."""

from __future__ import annotations

from pathlib import Path

from config import KernelConfig, WorldConfig
from ui.cli import _fmt_agent
from ui.server import create_app


def test_flask_api_end_to_end(tmp_path: Path) -> None:
    app = create_app(
        world_cfg=WorldConfig(backend="grid", depth=1, seed=5),
        kernel_cfg=KernelConfig(clock_mode="presence", log_dir=str(tmp_path)),
        human_seat="A",
    )
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"roomCanvas" in r_home.data and b"worldSeg" in r_home.data
    assert b"bodiesSeg" in r_home.data and b"soundBtn" in r_home.data and b"glassDrawer" in r_home.data
    # Zero handcrafted doors toggle, zero decorative bottom waveform dock, zero preset buttons!
    assert b"spaceSeg" not in r_home.data
    assert b"breath-dock" not in r_home.data
    assert b"waveA" not in r_home.data
    assert b"callBtn" not in r_home.data

    st = client.get("/api/state").get_json()
    assert st["backend"] == "grid" and st["depth"] == 1 and st["size"] == 7
    assert st["n_agents"] == 2 and st["human_seat"] == "A"
    assert st["clock_mode"] == "presence" and st["is_paused"] is True
    assert "physics" in st and "delta_breakdown" in st
    assert st["agents"]["B"]["mind_source"] == "neural (from-0)"
    assert len(st["raw_obs"]["B"]) == 32
    assert len(st["views"]["A"]["vis"]) == 49 and len(st["views"]["A"]["mem"]) == 49

    # Interactive Glass-Box live physics update
    st_phys = client.post("/api/physics", json={"stone_solidify_cost": 8.0, "step_drain": 1.2}).get_json()
    assert st_phys["physics"]["stone_solidify_cost"] == 8.0
    assert st_phys["physics"]["step_drain"] == 1.2

    # Single-hand stone shaping endpoint (/api/shape)
    st_sh = client.post("/api/shape", json={"force": [1.0, 0.0]}).get_json()
    assert st_sh["tick"] >= 1

    st_live = client.post("/api/clock", json={"clock_mode": "live"}).get_json()
    assert st_live["clock_mode"] == "live" and st_live["is_paused"] is False
    st_ag = client.post("/api/seat", json={"human_seat": None}).get_json()
    assert st_ag["human_seat"] is None
    st_you = client.post("/api/seat", json={"human_seat": "A"}).get_json()
    assert st_you["human_seat"] == "A"
    st_pr = client.post("/api/clock", json={"clock_mode": "presence"}).get_json()
    assert st_pr["clock_mode"] == "presence" and st_pr["is_paused"] is True

    # Continuous Hold-to-Pulse API
    st_p = client.post("/api/ping", json={"intensity": 0.85, "timbre": 0.35, "emit_immediately": True}).get_json()
    assert st_p["tick"] >= 2 and st_p["expression"]["seats"]["A"]["emits"] >= 1

    # Clean 2 / 3 bodies toggle independent of depth
    st_3 = client.post("/api/bodies", json={"n_agents": 3}).get_json()
    assert st_3["n_agents"] == 3 and "C" in st_3["seats"] and st_3["depth"] == 1
    st_2 = client.post("/api/bodies", json={"n_agents": 2}).get_json()
    assert st_2["n_agents"] == 2 and "C" not in st_2["seats"]

    st2 = client.post("/api/depth", json={"depth": 2}).get_json()
    assert st2["depth"] == 2 and st2["size"] == 8 and len(st2["views"]["truth"]["stones"]) > 0
    seed_a = st2["room_seed"]
    st2b = client.post("/api/new_room", json={}).get_json()
    assert st2b["depth"] == 2 and st2b["room_seed"] != seed_a

    st_3d = client.post("/api/bodies", json={"n_agents": 3}).get_json()
    seed3 = st_3d["room_seed"]
    st_mj = client.post("/api/backend", json={"backend": "mujoco"}).get_json()
    assert st_mj["backend"] == "mujoco" and st_mj["n_agents"] == 3 and st_mj["room_seed"] == seed3

    st_tr = client.post("/api/train", json={"steps": 256}).get_json()
    assert "train_summary" in st_tr and st_tr["mind_mode"] == "trained"
    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    logs = client.get("/api/logs?n=10").get_json()
    assert len(logs["events"]) > 0

    line = _fmt_agent("B", st["agents"]["B"])
    assert "Omi-B" in line
