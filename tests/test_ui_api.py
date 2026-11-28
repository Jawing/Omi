"""Flask Studio API & Light-Only Soft Periwinkle UI contract tests."""

from __future__ import annotations

from ui.server import create_app


def test_flask_api_end_to_end_and_light_only_soft_periwinkle_ui() -> None:
    app = create_app(default_substrate="micro", log_dir=None)
    client = app.test_client()

    # 1. Verify Light-Only Soft Periwinkle UI (no dark mode toggle!)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    html = r_idx.get_data(as_text=True)
    assert "Omi Chat" in html
    assert "#EEF0FA" in html
    assert "#F7F8FD" in html
    assert "#7D8AE0" in html
    assert "dark-mode" not in html.lower() and "toggle-theme" not in html.lower()

    # 2. Health & initial Turn-0 state
    assert client.get("/api/health").get_json()["app"] == "Omi Chat"
    s0 = client.get("/api/state").get_json()
    assert s0["step"] == 0
    assert abs(s0["metrics"]["i_rel"]) < 1e-6

    # 3. Empty message rejected cleanly
    assert client.post("/api/message", json={"text": "   "}).status_code == 400

    # 4. Send You + Peer 2 messages
    s1 = client.post("/api/message", json={"sender": "You", "text": "Hello Omi, testing continuous space-time.", "force_mode": 1}).get_json()
    assert s1["step"] == 1
    s2 = client.post("/api/message", json={"sender": "Peer 2", "text": "Second independent peer entering the room.", "force_mode": 0}).get_json()
    assert set(s2["marl"]["active_peers"]) == {"You", "Peer 2"}

    # 5. Time-Warp +3 days
    sw = client.post("/api/time_warp", json={"seconds": 259200}).get_json()
    assert sw["t_rel"] >= 259200.0

    # 6. Silence beat, self-play, wirehead probe, physics & API config
    st = client.post("/api/tick", json={"allow_spontaneous_express": False}).get_json()
    assert st["step"] > sw["step"]

    sp = client.post("/api/self_play", json={"steps": 2, "inject_wirehead": True}).get_json()
    assert sp["branches"][-1]["status"] == "wirehead_drift"

    s_phy = client.post("/api/physics", json={"metabolic_beta": 0.35}).get_json()
    assert abs(s_phy["physics"]["metabolic_beta"] - 0.35) < 1e-5

    s_sub = client.post("/api/substrate", json={"substrate": "auto"}).get_json()
    assert s_sub["substrate_active"] == "auto"

    s_api = client.post("/api/api_config", json={"provider": "openai", "model_id": "gpt-4o-mini", "api_key": "test"}).get_json()
    assert s_api["substrate_active"] == "api_openai"

    logs = client.get("/api/logs?limit=10").get_json()["logs"]
    assert len(logs) >= 1

    # 7. Reset
    sr = client.post("/api/reset", json={}).get_json()
    assert sr["step"] == 0
    assert sr["events"] == []
