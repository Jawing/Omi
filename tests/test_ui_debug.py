"""Tests for Flask v5 Studio API: vocal tract, 5-Stage Arc, Trust Mirror, Triad drop-in & filtered logs."""

from __future__ import annotations

import json
from pathlib import Path

from config import KernelConfig, WorldConfig
from kernel.trace import EventLogger, setup_logging
from ui.server import create_app


def test_logging_boolean_fidelity(tmp_path: Path):
    log_file = tmp_path / "debug.log"
    logger = setup_logging(debug=True, log_file=log_file)
    logger.info("omi v5 check")
    for h in logger.handlers:
        h.flush()
    assert "omi v5 check" in log_file.read_text(encoding="utf-8")

    ev_path = tmp_path / "events.jsonl"
    el = EventLogger(ev_path, session_id="s1")
    el.emit("tick", done=False, bumped=True, step=1)
    row = json.loads(ev_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["done"] is False and row["bumped"] is True


def test_web_studio_v5_vocal_tract_arc_mirror_triad_and_eval(tmp_path: Path):
    app = create_app(
        world_cfg=WorldConfig(backend="grid", n_agents=2, seed=7, max_steps=25),
        kernel_cfg=KernelConfig(clock_mode="sync", log_dir=str(tmp_path / "sessions"), feedback_log=str(tmp_path / "fb.jsonl")),
        human_seat="A",
    )
    client = app.test_client()

    assert client.get("/").status_code == 200
    st = client.get("/api/state").get_json()
    assert st["n_agents"] == 2 and st["human_seat"] == "A" and "mirror_shift" in st

    # Adjust human loudness + arm symbol with continuous point_vec -> co-occurring move beat
    ls = client.post("/api/settings", json={"human_loudness": 0.9, "human_muted": False}).get_json()
    assert ls["human_loudness"] == 0.9

    q = client.post("/api/signal", json={"signal": "○", "point_vec": [1.0, 0.0]}).get_json()
    assert q["tick"] == 0 and q["pending_human_signal"]["signal"] == "○"

    s1 = client.post("/api/step", json={"user_action": 4}).get_json()
    assert s1["tick"] == 1 and len(s1["ripples"]) >= 1
    probs_b = s1["agents"]["B"]["probabilities"]
    assert len(probs_b["gate"]["channels"]) == 2
    assert abs(sum(probs_b["motor"]["probs"].values()) - 1.0) < 1e-3

    # Start 5-Stage Arc -> Stage 1 is 7x7 Warm-Up -> Next Round advances to Stage 2 9x9 with Trust Mirror!
    arc1 = client.post("/api/reset", json={"backend": "grid", "arc_mode": True}).get_json()
    assert arc1["arc_mode"] is True and arc1["views"]["truth"]["grid_size"] == 7 and arc1["arc_stage"]["stage"] == 1
    client.post("/api/step", json={"user_action": 4})
    arc2 = client.post("/api/next_round", json={}).get_json()
    assert arc2["round"] == 2 and arc2["views"]["truth"]["grid_size"] == 9 and arc2["arc_stage"]["stage"] == 2
    assert "mirror_shift" in arc2 and "prev_gate" in arc2["mirror_shift"]

    # Triad N=3 + seat drop-in + shift + filtered logs
    tri = client.post("/api/reset", json={"backend": "grid", "n_agents": 3, "arc_mode": False, "human_seat": "C"}).get_json()
    assert tri["n_agents"] == 3 and tri["human_seat"] == "C"
    client.post("/api/step", json={"user_action": 1, "signal": "◇", "ping_xy": [4, 4]})
    sh = client.post("/api/shift", json={"shift_type": "wind"}).get_json()
    assert sh["shift_applied"] == "wind"

    logs_sig = client.get("/api/logs?n=15&filter=signal").get_json()
    assert len(logs_sig["events"]) >= 2 and all(e["event"] == "signal" for e in logs_sig["events"])

    # MuJoCo + 7-suite eval
    mj = client.post("/api/reset", json={"backend": "mujoco", "n_agents": 2, "human_seat": "A"}).get_json()
    assert mj["views"]["truth"]["backend"] == "mujoco"
    mj2 = client.post("/api/step", json={"user_action": [0.7, -0.3]}).get_json()
    assert mj2["agents"]["B"]["probabilities"]["motor"]["type"] == "continuous"

    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "pair_self_play" in ev["backends"]["mujoco"] and "triad_coalition_self_play" in ev["backends"]["mujoco"]
