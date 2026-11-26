"""Tests for Omi minimal Flask Presence Studio API (/api/trial, /api/mind, /api/wind, /api/other, /api/wave) & CLI."""

from __future__ import annotations

from pathlib import Path

from config import KernelConfig, WorldConfig
from ui.cli import _fmt_agent
from ui.server import create_app


def test_flask_api_end_to_end(tmp_path: Path) -> None:
    app = create_app(
        world_cfg=WorldConfig(backend="field", trial="shadow", n_agents=2, seed=5),
        kernel_cfg=KernelConfig(clock_mode="presence", log_dir=str(tmp_path)),
        human_seat="A",
    )
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"fieldCanvas" in r_home.data and b"breatheBtn" in r_home.data and b"reflectText" in r_home.data
    assert b"clockSeg" in r_home.data and b"playSeg" in r_home.data

    st = client.get("/api/state").get_json()
    assert st["trial"] == "shadow" and st["n_agents"] == 2 and st["human_seat"] == "A"
    assert st["clock_mode"] == "presence" and st["is_paused"] is True
    assert st["reflection"]["text"] == ""
    assert st["energy_ledger"]["error"] < 1e-11
    assert len(st["raw_obs"]["B"]) == 36
    surf = st["views"]["truth"]["surface"]
    assert surf["n"] == 32 and len(surf["u"]) == 1024 and len(surf["m"]) == 1024
    mem_a = st["views"]["A"]["memory"]
    assert mem_a["n"] == 32 and len(mem_a["seen"]) == 1024 and sum(mem_a["seen"]) > 100

    # Clock mode (live <-> presence) & Agent <-> Agent seat switching
    st_live = client.post("/api/clock", json={"clock_mode": "live"}).get_json()
    assert st_live["clock_mode"] == "live" and st_live["is_paused"] is False
    st_ag = client.post("/api/seat", json={"human_seat": None}).get_json()
    assert st_ag["human_seat"] is None
    st_you = client.post("/api/seat", json={"human_seat": "A"}).get_json()
    assert st_you["human_seat"] == "A"
    st_pr = client.post("/api/clock", json={"clock_mode": "presence"}).get_json()
    assert st_pr["clock_mode"] == "presence" and st_pr["is_paused"] is True

    # Presence force + holding_still + phrase ripple
    r_f = client.post("/api/force", json={"force": [0.5, -0.4], "holding_still": True}).get_json()
    assert r_f["ok"] is True and r_f["is_paused"] is False
    client.post("/api/force", json={"force": [0.0, 0.0], "holding_still": False})

    st_w = client.post("/api/wave", json={"amp": 0.72, "text": "come here", "emit_immediately": True}).get_json()
    assert st_w["tick"] >= 1 and st_w["energy_ledger"]["error"] < 1e-11

    # Trial switching + Wind shift + Rival condense/remove conservation
    st_sh = client.post("/api/trial", json={"trial": "shift"}).get_json()
    assert st_sh["trial"] == "shift" and st_sh["energy_ledger"]["error"] < 1e-11
    st_wind = client.post("/api/wind", json={}).get_json()
    assert st_wind["wind_active"] is True
    st_oth = client.post("/api/other", json={}).get_json()
    assert st_oth["other_active"] is True and st_oth["n_agents"] == 3 and st_oth["energy_ledger"]["error"] < 1e-11
    st_oth2 = client.post("/api/other", json={}).get_json()
    assert st_oth2["other_active"] is False and st_oth2["n_agents"] == 2 and st_oth2["energy_ledger"]["error"] < 1e-11

    # Trial 3 Proxy + Mind switching + MuJoCo backend
    st_p = client.post("/api/trial", json={"trial": "proxy"}).get_json()
    assert st_p["trial"] == "proxy" and st_p["wind_active"] is True
    st_mj = client.post("/api/reset", json={"backend": "mujoco", "trial": "shadow", "n_agents": 2}).get_json()
    assert st_mj["backend"] == "mujoco" and st_mj["energy_ledger"]["error"] < 1e-11

    st_tr = client.post("/api/train", json={"steps": 256, "mode": "self_play"}).get_json()
    assert "train_summary" in st_tr and st_tr["mind_mode"] == "adapted"
    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    logs = client.get("/api/logs?n=10").get_json()
    assert len(logs["events"]) > 0

    line = _fmt_agent("B", st["agents"]["B"])
    assert "Omi-B" in line
