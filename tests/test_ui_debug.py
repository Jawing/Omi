"""Tests for Flask v4 Studio API, co-occurring signal+step, drop-in seats, persistent rounds & filtered logs."""

from __future__ import annotations

import json
from pathlib import Path

from config import KernelConfig, WorldConfig
from kernel.trace import EventLogger, setup_logging
from ui.server import create_app


def test_logging_boolean_fidelity(tmp_path: Path):
    log_file = tmp_path / "debug.log"
    logger = setup_logging(debug=True, log_file=log_file)
    logger.info("omi v4 spacetime check")
    for h in logger.handlers:
        h.flush()
    assert "omi v4 spacetime check" in log_file.read_text(encoding="utf-8")

    ev_path = tmp_path / "events.jsonl"
    el = EventLogger(ev_path, session_id="s1")
    el.emit("tick", done=False, bumped=True, step=1)
    row = json.loads(ev_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["done"] is False and row["bumped"] is True


def test_web_studio_v4_cooccurring_triad_rounds_mirror_and_eval(tmp_path: Path):
    app = create_app(
        world_cfg=WorldConfig(backend="grid", n_agents=2, seed=7, max_steps=25),
        kernel_cfg=KernelConfig(
            clock_mode="sync",
            log_dir=str(tmp_path / "sessions"),
            feedback_log=str(tmp_path / "feedback.jsonl"),
        ),
        human_seat="A",
    )
    client = app.test_client()

    assert client.get("/").status_code == 200
    st = client.get("/api/state").get_json()
    assert st["n_agents"] == 2 and st["human_seat"] == "A" and st["round"] == 1
    assert st["views"]["A"]["own_goal"] is None and st["views"]["B"]["own_goal"] is None
    assert len(st["raw_obs"]["A"]) == 28 and len(st["raw_obs"]["B"]) == 28
    assert "convention" in st and "mutual_info_bits" in st["convention"]

    # Arm pulse via /api/signal (does not burn turn!), then move via /api/step on same beat!
    q = client.post("/api/signal", json={"signal": "○", "text": "○"}).get_json()
    assert q["tick"] == 0 and q["pending_human_signal"]["signal"] == "○"

    s1 = client.post("/api/step", json={"user_action": 4}).get_json()
    assert s1["tick"] == 1 and len(s1["ripples"]) >= 1
    probs_b = s1["agents"]["B"]["probabilities"]
    assert abs(sum(probs_b["motor"]["probs"].values()) - 1.0) < 1e-3
    assert abs(sum(probs_b["comm"]["probs"].values()) - 1.0) < 1e-3
    assert 0.0 < probs_b["gate"]["value"] < 1.0

    # Drop into Watch AI (pure self-play), step both A & B, then toggle human mute & carry_memory
    ai = client.post("/api/seat", json={"human_seat": None}).get_json()
    assert ai["human_seat"] is None
    ai2 = client.post("/api/step", json={}).get_json()
    assert ai2["tick"] == 2 and ai2["agents"]["A"]["probabilities"]["motor"]["type"] == "discrete"

    set_s = client.post("/api/settings", json={"human_muted": True, "carry_memory": True}).get_json()
    assert set_s["human_muted"] is True and set_s["carry_memory"] is True

    # Persistent next round carries match_round++ and logs round_history
    nr = client.post("/api/next_round", json={}).get_json()
    assert nr["round"] == 2 and len(nr["round_history"]) == 1

    # Switch to Triad (N=3) Grid + drop into Seat C + trigger shift + feedback + filtered logs
    tri = client.post("/api/reset", json={"backend": "grid", "n_agents": 3, "human_seat": "C"}).get_json()
    assert tri["n_agents"] == 3 and tri["seats"] == ["A", "B", "C"] and tri["human_seat"] == "C"
    tri_step = client.post("/api/step", json={"user_action": 1, "signal": "◇", "ping_xy": [4, 4]}).get_json()
    assert tri_step["tick"] == 1 and len(tri_step["ripples"]) >= 1

    sh = client.post("/api/shift", json={"shift_type": "wind"}).get_json()
    assert sh["shift_applied"] == "wind"
    fb = client.post("/api/feedback", json={"rating": 1, "note": "good triad ping", "seat": "B"}).get_json()
    assert fb["debug"]["feedback_count"] == 1

    logs_sig = client.get("/api/logs?n=15&filter=signal").get_json()
    assert len(logs_sig["events"]) >= 2 and all(e["event"] == "signal" for e in logs_sig["events"])

    # Switch to MuJoCo continuous + run live /api/eval (7 suites!)
    mj = client.post("/api/reset", json={"backend": "mujoco", "n_agents": 2, "human_seat": "A"}).get_json()
    assert mj["views"]["truth"]["backend"] == "mujoco"
    mj2 = client.post("/api/step", json={"user_action": [0.7, -0.3]}).get_json()
    assert mj2["agents"]["B"]["probabilities"]["motor"]["type"] == "continuous"

    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    assert "pair_self_play" in ev["backends"]["mujoco"]
    assert "triad_coalition_self_play" in ev["backends"]["mujoco"]
