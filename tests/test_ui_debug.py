"""Tests for Omi 3.1 Flask Presence Studio API (/api/force, /api/embody, /api/clock, /api/depth, /api/version) & CLI formatting."""

from __future__ import annotations

from pathlib import Path

from config import KernelConfig, WorldConfig
from ui.cli import _fmt_agent
from ui.server import create_app


def test_flask_api_end_to_end(tmp_path: Path) -> None:
    app = create_app(
        world_cfg=WorldConfig(backend="field", n_agents=2, tension=0.45, seed=5),
        kernel_cfg=KernelConfig(clock_mode="presence", log_dir=str(tmp_path)),
        human_seat="A",
    )
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"fieldCanvas" in r_home.data and b"breatheBtn" in r_home.data and b"gateTimelineCanvas" in r_home.data

    st = client.get("/api/state").get_json()
    assert st["n_agents"] == 2 and st["human_seat"] == "A"
    assert st["clock_mode"] == "presence" and st["is_paused"] is True
    assert st["energy_ledger"]["error"] < 1e-11
    assert len(st["raw_obs"]["B"]) == 36
    surf = st["views"]["truth"]["surface"]
    assert surf["n"] == 32 and len(surf["u"]) == 1024 and len(surf["m"]) == 1024

    # Presence force + holding_still + wave sculpting + text-to-wave
    r_f = client.post("/api/force", json={"force": [0.5, -0.4], "holding_still": True}).get_json()
    assert r_f["ok"] is True and r_f["is_paused"] is False
    client.post("/api/force", json={"force": [0.0, 0.0], "holding_still": False})

    st_w = client.post("/api/wave", json={"amp": 0.72, "wave": [0.8, 0.6, 0.2, 0.0], "emit_immediately": True}).get_json()
    assert st_w["tick"] >= 1 and st_w["energy_ledger"]["error"] < 1e-11
    st_t = client.post("/api/wave", json={"text": "open presence", "emit_immediately": True}).get_json()
    assert st_t["tick"] > st_w["tick"]

    # Tension + settings + shift + embody endpoint
    st_ten = client.post("/api/tension", json={"tension": 0.8}).get_json()
    assert abs(st_ten["tension"] - 0.8) < 1e-3
    st_set = client.post("/api/settings", json={"human_openness": 0.65, "online_learn": False}).get_json()
    assert abs(st_set["human_openness"] - 0.65) < 1e-3 and st_set["online_learn"] is False
    st_sh = client.post("/api/shift", json={"shift_type": "wind"}).get_json()
    assert st_sh["shift_applied"] == "wind"
    assert client.post("/api/embody", json={}).status_code == 200

    # Adaptive Depth + Mixed/Rival modes (/api/depth) + Quad + multi-version + seat swap + MuJoCo
    st_d2 = client.post("/api/depth", json={"depth": 2, "challenge_mode": "mixed"}).get_json()
    assert st_d2["depth"] == 2 and st_d2["challenge_mode"] == "mixed" and st_d2["n_agents"] == 3
    assert st_d2["seat_versions"]["C"] == "rival" and st_d2["energy_ledger"]["error"] < 1e-11

    st_4 = client.post("/api/reset", json={"n_agents": 4, "backend": "field"}).get_json()
    assert st_4["n_agents"] == 4 and "D" in st_4["seats"]
    st_ver = client.post("/api/version", json={"seat": "C", "version": "deceptive"}).get_json()
    assert st_ver["seat_versions"]["C"] == "deceptive"
    assert client.post("/api/seat", json={"human_seat": "D"}).get_json()["human_seat"] == "D"
    assert client.post("/api/seat", json={"human_seat": None}).get_json()["human_seat"] is None

    st_mj = client.post("/api/reset", json={"backend": "mujoco", "n_agents": 2}).get_json()
    assert st_mj["views"]["truth"]["backend"] == "mujoco"

    st_tr = client.post("/api/train", json={"steps": 256, "mode": "self_play"}).get_json()
    assert "train_summary" in st_tr
    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    logs = client.get("/api/logs?n=10").get_json()
    assert len(logs["events"]) > 0

    line = _fmt_agent("B", st["agents"]["B"])
    assert "Omi-B" in line and "Gate" in line
