"""Tests for Omi 6.0 unified Flask Studio API (/api/depth, /api/new_room, /api/backend, /api/mind, /api/ping) & CLI."""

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
    assert b"roomCanvas" in r_home.data and b"roomCtrl" in r_home.data and b"worldSeg" in r_home.data
    assert b"clockSeg" in r_home.data and b"playSeg" in r_home.data and b"reflectText" in r_home.data

    st = client.get("/api/state").get_json()
    assert st["backend"] == "grid" and st["depth"] == 1 and st["size"] == 7
    assert st["n_agents"] == 2 and st["human_seat"] == "A"
    assert st["clock_mode"] == "presence" and st["is_paused"] is True
    assert st["reflection"]["text"] == ""
    assert len(st["raw_obs"]["B"]) == 32
    assert len(st["views"]["A"]["vis"]) == 49 and len(st["views"]["A"]["mem"]) == 49

    # Clock mode & Agent <-> Agent switching
    st_live = client.post("/api/clock", json={"clock_mode": "live"}).get_json()
    assert st_live["clock_mode"] == "live" and st_live["is_paused"] is False
    st_ag = client.post("/api/seat", json={"human_seat": None}).get_json()
    assert st_ag["human_seat"] is None
    st_you = client.post("/api/seat", json={"human_seat": "A"}).get_json()
    assert st_you["human_seat"] == "A"
    st_pr = client.post("/api/clock", json={"clock_mode": "presence"}).get_json()
    assert st_pr["clock_mode"] == "presence" and st_pr["is_paused"] is True

    # Ping + text
    st_p = client.post("/api/ping", json={"text": "come test this", "emit_immediately": True}).get_json()
    assert st_p["tick"] >= 1

    # Unified procedural depth scaling & fresh random seed
    st2 = client.post("/api/depth", json={"depth": 2}).get_json()
    assert st2["depth"] == 2 and st2["size"] == 8 and len(st2["views"]["truth"]["walls"]) > 0
    seed_a = st2["room_seed"]
    st2b = client.post("/api/new_room", json={}).get_json()
    assert st2b["depth"] == 2 and st2b["room_seed"] != seed_a

    st4 = client.post("/api/depth", json={"depth": 4}).get_json()
    assert st4["depth"] == 4 and st4["n_agents"] == 3 and "C" in st4["seats"]

    # Seamless zero-shot switch to exact MuJoCo twin on the SAME procedural room seed!
    seed4 = st4["room_seed"]
    st_mj = client.post("/api/backend", json={"backend": "mujoco"}).get_json()
    assert st_mj["backend"] == "mujoco" and st_mj["depth"] == 4 and st_mj["room_seed"] == seed4

    # Quick train + unseen-seed eval + logs
    st_tr = client.post("/api/train", json={"steps": 256, "mode": "self_play"}).get_json()
    assert "train_summary" in st_tr and st_tr["mind_mode"] == "adapted"
    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    logs = client.get("/api/logs?n=10").get_json()
    assert len(logs["events"]) > 0

    line = _fmt_agent("B", st["agents"]["B"])
    assert "Omi-B" in line
