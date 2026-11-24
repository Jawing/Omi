"""Tests for Flask dual-view API, sync/async endpoints, probability logs, and LLM fallback logging."""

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
    logger.info("omi restructure check")
    for h in logger.handlers:
        h.flush()
    assert "omi restructure check" in log_file.read_text(encoding="utf-8")

    ev_path = tmp_path / "events.jsonl"
    el = EventLogger(ev_path, session_id="s1")
    el.emit("tick", done=False, self_activated=True, step=1)
    row = json.loads(ev_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["done"] is False and row["self_activated"] is True

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = LLMBridge(AgentConfig(llm_provider="openai"))
    assert llm.render("sys", "usr") is None
    assert llm.last_error is not None and "OPENAI_API_KEY" in llm.last_error


def test_web_studio_dual_views_probs_clock_and_logs(tmp_path: Path):
    app = create_app(
        world_cfg=WorldConfig(backend="grid", mode="coop", seed=7, max_steps=25),
        kernel_cfg=KernelConfig(
            clock_mode="sync",
            log_dir=str(tmp_path / "sessions"),
            feedback_log=str(tmp_path / "feedback.jsonl"),
        ),
    )
    client = app.test_client()

    assert client.get("/").status_code == 200
    st = client.get("/api/state").get_json()
    assert st["views"]["user_view"]["own_goal"] is None
    assert st["views"]["agent_view"]["own_goal"] is None

    # User chat + tick
    ch = client.post("/api/chat", json={"message": "your goal is east"}).get_json()
    assert ch["tick"] == 1
    probs = ch["agent"]["probabilities"]
    assert abs(sum(probs["motor"]["probs"].values()) - 1.0) < 1e-3
    assert abs(sum(probs["comm"]["probs"].values()) - 1.0) < 1e-3
    assert 0.0 < probs["gate"]["value"] < 1.0

    # Desynchronous idle tick (Omi acts alone!)
    tk = client.post("/api/tick", json={}).get_json()
    assert tk["tick"] == 2

    # Shift + feedback + /api/logs
    sh = client.post("/api/shift", json={"shift_type": "wind"}).get_json()
    assert sh["shift_applied"] == "wind"
    fb = client.post("/api/feedback", json={"rating": 1, "note": "good"}).get_json()
    assert fb["debug"]["feedback_count"] == 1

    logs = client.get("/api/logs?n=15").get_json()
    ev_types = [e["event"] for e in logs["events"]]
    assert "session_start" in ev_types and "tick" in ev_types and "user_chat" in ev_types and "shift" in ev_types

    # Switch live to MuJoCo continuous physics + run live /api/eval
    mj = client.post("/api/reset", json={"backend": "mujoco", "mode": "adversarial"}).get_json()
    assert mj["views"]["truth"]["backend"] == "mujoco"
    mj2 = client.post("/api/step", json={"user_action": [0.7, -0.3]}).get_json()
    assert mj2["agent"]["probabilities"]["motor"]["type"] == "continuous"

    ev = client.post("/api/eval", json={"episodes": 2}).get_json()
    assert "mujoco" in ev["backends"]
    cd = ev["backends"]["mujoco"]["communication_diagnostics"]
    assert "gate_mean_on_msg" in cd and "gate_mean_on_silence" in cd
