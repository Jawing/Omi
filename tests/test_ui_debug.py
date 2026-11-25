"""Tests for Flask Pure-Presence Studio API endpoints and CLI formatting."""

from __future__ import annotations

from pathlib import Path

from config import KernelConfig, WorldConfig
from ui.cli import _fmt_agent
from ui.server import create_app


def test_flask_api_end_to_end(tmp_path: Path) -> None:
    app = create_app(
        world_cfg=WorldConfig(backend="field", n_agents=2, tension=0.45, seed=5),
        kernel_cfg=KernelConfig(clock_mode="sync", log_dir=str(tmp_path)),
        human_seat="A",
    )
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"fieldCanvas" in r_home.data and b"mirrorCanvas" in r_home.data

    st = client.get("/api/state").get_json()
    assert st["n_agents"] == 2 and st["human_seat"] == "A"
    assert len(st["raw_obs"]["B"]) == 28

    # Smooth force + wave sculpting + text-to-wave
    assert client.post("/api/force", json={"force": [0.5, -0.4]}).get_json()["ok"] is True
    st_w = client.post("/api/wave", json={"amp": 0.72, "wave": [0.8, 0.6, 0.2, 0.0], "emit_immediately": True}).get_json()
    assert st_w["tick"] >= 1
    st_t = client.post("/api/wave", json={"text": "open presence", "emit_immediately": True}).get_json()
    assert st_t["tick"] > st_w["tick"]

    # Tension + settings (openness & online_learn) + ecological shift
    st_ten = client.post("/api/tension", json={"tension": 0.8}).get_json()
    assert abs(st_ten["tension"] - 0.8) < 1e-3
    st_set = client.post("/api/settings", json={"human_openness": 0.35, "online_learn": False}).get_json()
    assert abs(st_set["human_openness"] - 0.35) < 1e-3 and st_set["online_learn"] is False
    st_sh = client.post("/api/shift", json={"shift_type": "wind"}).get_json()
    assert st_sh["shift_applied"] == "wind"

    # Triad N=3 + seat swap to C and Watch (None) + MuJoCo reset
    st_3 = client.post("/api/reset", json={"n_agents": 3, "backend": "field"}).get_json()
    assert st_3["n_agents"] == 3 and "C" in st_3["seats"]
    assert client.post("/api/seat", json={"human_seat": "C"}).get_json()["human_seat"] == "C"
    assert client.post("/api/seat", json={"human_seat": None}).get_json()["human_seat"] is None

    st_mj = client.post("/api/reset", json={"backend": "mujoco", "n_agents": 2}).get_json()
    assert st_mj["views"]["truth"]["backend"] == "mujoco"

    # Quick self-play train + 6-suite eval + logs
    st_tr = client.post("/api/train", json={"steps": 256, "mode": "self_play"}).get_json()
    assert "train_summary" in st_tr
    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    logs = client.get("/api/logs?n=10").get_json()
    assert len(logs["events"]) > 0

    # CLI agent formatter smoke
    line = _fmt_agent("B", st["agents"]["B"])
    assert "Omi-B" in line and "Gate" in line
