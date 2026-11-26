"""Tests for Omi 5.0 Flask Studio API (/api/stage, /api/backend, /api/shift, /api/mind, /api/ping) & CLI."""

from __future__ import annotations

from pathlib import Path

from config import KernelConfig, WorldConfig
from ui.cli import _fmt_agent
from ui.server import create_app


def test_flask_api_end_to_end(tmp_path: Path) -> None:
    app = create_app(
        world_cfg=WorldConfig(backend="grid", stage=1, seed=5),
        kernel_cfg=KernelConfig(clock_mode="presence", log_dir=str(tmp_path)),
        human_seat="A",
    )
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"roomCanvas" in r_home.data and b"stageSeg" in r_home.data and b"worldSeg" in r_home.data
    assert b"clockSeg" in r_home.data and b"playSeg" in r_home.data and b"reflectText" in r_home.data

    st = client.get("/api/state").get_json()
    assert st["backend"] == "grid" and st["stage"] == 1 and st["size"] == 7
    assert st["n_agents"] == 2 and st["human_seat"] == "A"
    assert st["clock_mode"] == "presence" and st["is_paused"] is True
    assert st["reflection"]["text"] == ""
    assert len(st["raw_obs"]["B"]) == 24
    assert len(st["views"]["A"]["vis"]) == 49 and len(st["views"]["A"]["mem"]) == 49

    # Clock mode (live <-> presence) & Agent <-> Agent seat switching
    st_live = client.post("/api/clock", json={"clock_mode": "live"}).get_json()
    assert st_live["clock_mode"] == "live" and st_live["is_paused"] is False
    st_ag = client.post("/api/seat", json={"human_seat": None}).get_json()
    assert st_ag["human_seat"] is None
    st_you = client.post("/api/seat", json={"human_seat": "A"}).get_json()
    assert st_you["human_seat"] == "A"
    st_pr = client.post("/api/clock", json={"clock_mode": "presence"}).get_json()
    assert st_pr["clock_mode"] == "presence" and st_pr["is_paused"] is True

    # Movement + ping with text
    r_f = client.post("/api/force", json={"force": [1.0, 0.0], "holding_still": True}).get_json()
    assert r_f["ok"] is True and r_f["is_paused"] is False
    client.post("/api/force", json={"force": [0.0, 0.0], "holding_still": False})

    st_p = client.post("/api/ping", json={"amp": 0.78, "text": "meet at the gold star", "emit_immediately": True}).get_json()
    assert st_p["tick"] >= 1

    # Stages 2, 3, 4 + Shift flip
    st2 = client.post("/api/stage", json={"stage": 2}).get_json()
    assert st2["stage"] == 2 and st2["size"] == 9 and len(st2["views"]["truth"]["walls"]) == 6
    st3 = client.post("/api/stage", json={"stage": 3}).get_json()
    assert st3["stage"] == 3 and st3["views"]["truth"]["lure"] == [6, 5]
    st4 = client.post("/api/stage", json={"stage": 4}).get_json()
    assert st4["stage"] == 4 and st4["n_agents"] == 3 and "C" in st4["seats"]
    st_sh = client.post("/api/shift", json={}).get_json()
    assert st_sh["shift_active"] is True

    # Seamless zero-shot switch to exact MuJoCo twin
    st_mj = client.post("/api/backend", json={"backend": "mujoco"}).get_json()
    assert st_mj["backend"] == "mujoco" and st_mj["stage"] == 4 and st_mj["size"] == 9

    # Quick train + 5-suite eval on MuJoCo twin + logs
    st_tr = client.post("/api/train", json={"steps": 256, "mode": "self_play"}).get_json()
    assert "train_summary" in st_tr and st_tr["mind_mode"] == "adapted"
    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    logs = client.get("/api/logs?n=10").get_json()
    assert len(logs["events"]) > 0

    line = _fmt_agent("B", st["agents"]["B"])
    assert "Omi-B" in line
