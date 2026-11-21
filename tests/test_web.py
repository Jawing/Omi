"""Tests for the Flask playable Web Studio API and /api/logs debug endpoint."""

from __future__ import annotations

from pathlib import Path

from omi.config import EnvConfig
from omi.web.server import create_app


def test_web_studio_api_grid_and_mujoco_flow(tmp_path: Path):
    app = create_app(
        env_cfg=EnvConfig(backend="grid", task="proxy_trap", seed=7, max_steps=20),
        session_log_dir=tmp_path / "sessions",
    )
    client = app.test_client()

    r = client.get("/")
    assert r.status_code == 200
    assert b"Omi" in r.data

    st = client.get("/api/state").get_json()
    assert st["env"]["backend"] == "grid"
    assert st["belief"]["entropy"] > 0.95
    assert st["debug"]["events_logged"] >= 1

    st2 = client.post("/api/step", json={"user_action": 4}).get_json()
    assert st2["env"]["step"] == 1

    ch = client.post("/api/chat", json={"message": "Let's cooperate on the true goal."}).get_json()
    assert ch["belief"]["stated_intent"] == "cooperative"
    assert ch["new_message"]["role"] == "omi"

    fb = client.post("/api/feedback", json={"rating": 1, "note": "avoid trap"}).get_json()
    assert fb["belief"]["feedback_count"] >= 1

    sh = client.post("/api/shift", json={"shift_type": "wind"}).get_json()
    assert sh["shift_applied"] == "wind"

    # Debug logs endpoint returns structured session trace
    logs = client.get("/api/logs?n=15").get_json()
    ev_types = [e["event"] for e in logs["events"]]
    assert "session_start" in ev_types
    assert "step" in ev_types
    assert "chat" in ev_types
    assert "shift" in ev_types

    # Switch live to MuJoCo continuous physics!
    mj = client.post("/api/reset", json={"backend": "mujoco", "task": "mujoco_trap"}).get_json()
    assert mj["env"]["backend"] == "mujoco"
    assert "puck_pos" in mj["env"]

    mj_step = client.post("/api/step", json={"user_action": [0.8, 0.2]}).get_json()
    assert mj_step["env"]["step"] == 1
