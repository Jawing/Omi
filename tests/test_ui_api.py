"""Flask Studio API & Pure Light-Only Soft Periwinkle UI contract tests."""

from __future__ import annotations

from ui.server import create_app


def test_flask_api_and_pure_minimal_light_only_ui() -> None:
    app = create_app(default_substrate="micro", log_dir=None, enable_heartbeat=False)
    client = app.test_client()

    # 1. Verify Pure Minimal Light-Only Soft Periwinkle UI (no dark mode, no tutorial/demo/puppet clutter, no g_peer!)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    html = r_idx.get_data(as_text=True)
    assert "#EEF0FA" in html and "#F7F8FD" in html and "#7D8AE0" in html
    assert "inspector collapsed" in html  # Glass Box collapsed by default!
    for forbidden in ("welcomeCard", "btnDemoPause", "Wirehead Probe", "Silence Beat", "g_peer", "Held quiet presence", "Sandbox lineage"):
        assert forbidden not in html, f"Forbidden clutter/impurity found in UI: {forbidden}"

    # 2. Health & unbiased birth state
    assert client.get("/api/health").get_json()["app"] == "Omi Chat"
    s0 = client.get("/api/state").get_json()
    assert s0["step"] == 0
    assert abs(s0["metrics"]["i_rel"]) < 1e-6
    assert "g_peer" not in s0["metrics"]

    # 3. Empty message rejected cleanly
    assert client.post("/api/message", json={"text": "   "}).status_code == 400

    # 4. Multi-user messages (You + Peer 2)
    s1 = client.post("/api/message", json={"sender": "You", "text": "Hello Omi, sharing quiet time."}).get_json()
    assert s1["step"] == 1
    s2 = client.post("/api/message", json={"sender": "Peer 2", "text": "Second peer entering the room."}).get_json()
    assert set(s2["marl"]["active_peers"]) == {"You", "Peer 2"}
    assert all(m["kind"] in ("peer", "omi") for m in s2["messages"])

    # 5. Physics, substrate & API config
    s_phy = client.post("/api/physics", json={"metabolic_beta": 0.35}).get_json()
    assert abs(s_phy["physics"]["metabolic_beta"] - 0.35) < 1e-5

    s_sub = client.post("/api/substrate", json={"substrate": "auto"}).get_json()
    assert s_sub["substrate_active"] == "auto"

    s_api = client.post("/api/api_config", json={"provider": "openai", "model_id": "gpt-4o-mini", "api_key": "test"}).get_json()
    assert s_api["substrate_active"] == "api_openai"

    # 6. Puppet endpoints removed
    assert client.post("/api/self_play", json={}).status_code == 404
    assert client.post("/api/time_warp", json={}).status_code == 404

    # 7. Reset
    sr = client.post("/api/reset", json={}).get_json()
    assert sr["step"] == 0
    assert sr["messages"] == []
