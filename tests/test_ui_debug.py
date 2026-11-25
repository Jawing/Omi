"""Tests for Flask 3-tab Studio API, SeatMode takeover, filtered debug logs, boolean fidelity & LLM fallback."""

from __future__ import annotations

import json
from pathlib import Path

from agents.language import LLMBridge
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.trace import EventLogger, setup_logging
from ui.server import create_app


def test_logging_boolean_fidelity_and_llm_fallback(tmp_path: Path, monkeypatch):
    log_file = tmp_path / "debug.log"
    logger = setup_logging(debug=True, log_file=log_file)
    logger.info("omi v3 unified check")
    for h in logger.handlers:
        h.flush()
    assert "omi v3 unified check" in log_file.read_text(encoding="utf-8")

    ev_path = tmp_path / "events.jsonl"
    el = EventLogger(ev_path, session_id="s1")
    el.emit("tick", done=False, bumped=True, step=1)
    row = json.loads(ev_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["done"] is False and row["bumped"] is True

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = LLMBridge(AgentConfig(llm_provider="openai"))
    assert llm.render("sys", "usr") is None
    assert llm.last_error is not None and "OPENAI_API_KEY" in llm.last_error


def test_web_studio_unified_seats_probs_filtered_logs_and_eval(tmp_path: Path):
    app = create_app(
        world_cfg=WorldConfig(backend="grid", mode="general_sum", seed=7, max_steps=25),
        kernel_cfg=KernelConfig(
            clock_mode="sync",
            log_dir=str(tmp_path / "sessions"),
            feedback_log=str(tmp_path / "feedback.jsonl"),
        ),
        seat_mode="human_vs_omi",
    )
    client = app.test_client()

    assert client.get("/").status_code == 200
    st = client.get("/api/state").get_json()
    assert st["views"]["A"]["own_goal"] is None and st["views"]["B"]["own_goal"] is None
    assert len(st["raw_obs"]["A"]) == 28 and len(st["raw_obs"]["B"]) == 28

    # Human chat + tick
    ch = client.post("/api/chat", json={"message": "VAULT is north-east!"}).get_json()
    assert ch["tick"] == 1
    probs_b = ch["agents"]["B"]["probabilities"]
    assert abs(sum(probs_b["motor"]["probs"].values()) - 1.0) < 1e-3
    assert abs(sum(probs_b["comm"]["probs"].values()) - 1.0) < 1e-3
    assert 0.0 < probs_b["gate"]["value"] < 1.0

    # Switch seamlessly to Omi-A vs Omi-B self-play and step pair!
    sp = client.post("/api/seats", json={"seat_mode": "omi_vs_omi"}).get_json()
    assert sp["seat_mode"] == "omi_vs_omi"
    sp2 = client.post("/api/step", json={}).get_json()
    assert sp2["tick"] == 2
    assert sp2["agents"]["A"]["probabilities"]["motor"]["type"] == "discrete"

    # Shift + feedback + filtered logs
    sh = client.post("/api/shift", json={"shift_type": "wind"}).get_json()
    assert sh["shift_applied"] == "wind"
    fb = client.post("/api/feedback", json={"rating": 1, "note": "nice", "seat": "B"}).get_json()
    assert fb["debug"]["feedback_count"] == 1

    logs_chat = client.get("/api/logs?n=15&filter=chat").get_json()
    assert all(e["event"] == "chat" for e in logs_chat["events"])
    assert len(logs_chat["events"]) >= 1

    # Switch to MuJoCo continuous + run live /api/eval
    mj = client.post("/api/reset", json={"backend": "mujoco", "mode": "general_sum", "seat_mode": "human_vs_omi"}).get_json()
    assert mj["views"]["truth"]["backend"] == "mujoco"
    mj2 = client.post("/api/step", json={"user_action": [0.7, -0.3]}).get_json()
    assert mj2["agents"]["B"]["probabilities"]["motor"]["type"] == "continuous"

    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    assert "general_sum_self_play" in ev["backends"]["mujoco"]
