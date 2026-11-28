"""Flask Studio API & Pure Light-Only Soft Periwinkle UI contract tests (Omi 12.0)."""

from __future__ import annotations

from ui.server import create_app


def test_flask_api_portal_clock_jump_and_pure_light_only_ui() -> None:
    app = create_app(default_substrate="micro", log_dir=None, enable_heartbeat=False)
    client = app.test_client()

    # 1. Verify Pure Minimal Light-Only Soft Periwinkle UI (no dark mode, no tutorial/demo/puppet/Peer 2 clutter!)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    html = r_idx.get_data(as_text=True)
    assert "#EEF0FA" in html and "#F7F8FD" in html and "#7D8AE0" in html
    assert "inspector collapsed" in html  # Glass Box collapsed by default!
    for forbidden in (
        "welcomeCard",
        "btnDemoPause",
        "Wirehead Probe",
        "Silence Beat",
        "g_peer",
        "Held quiet presence",
        "Sandbox lineage",
        "spkPeer2",
        "Peer 2",
    ):
        assert forbidden not in html, f"Forbidden clutter/impurity found in UI: {forbidden}"

    # 2. Health & unbiased birth state with live 3-node Portal network
    h = client.get("/api/health").get_json()
    assert h["app"] == "Omi Chat" and h["version"] == "12.0.0"
    s0 = client.get("/api/state").get_json()
    assert s0["step"] == 0
    assert abs(s0["metrics"]["i_rel"]) < 1e-6
    assert "g_peer" not in s0["metrics"]
    assert s0["portal"]["total_nodes"] == 3
    assert s0["portal"]["alive_nodes"] == 3

    # 3. Empty message rejected cleanly
    assert client.post("/api/message", json={"text": "   "}).status_code == 400

    # 4. Pure You <-> Your Omi private message
    s1 = client.post("/api/message", json={"text": "Hello Omi, sharing quiet time."}).get_json()
    assert s1["step"] == 1
    assert all(m["kind"] in ("peer", "omi") for m in s1["messages"])

    # 5. Glass-Box Silence Clock Step (/api/advance_clock)
    s_jump = client.post("/api/advance_clock", json={"seconds": 900}).get_json()
    assert s_jump["silence_elapsed_sec"] >= 899.0
    assert s_jump["energy"] < s1["energy"]

    # 6. Physics (manual beta & auto beta toggle), substrate & API config
    s_phy = client.post("/api/physics", json={"metabolic_beta": 0.45, "beta_auto": False}).get_json()
    assert abs(s_phy["physics"]["metabolic_beta"] - 0.45) < 1e-5
    assert s_phy["physics"]["beta_auto"] is False
    s_auto = client.post("/api/physics", json={"beta_auto": True}).get_json()
    assert s_auto["physics"]["beta_auto"] is True

    s_sub = client.post("/api/substrate", json={"substrate": "auto"}).get_json()
    assert s_sub["substrate_active"] == "auto"

    s_api = client.post("/api/api_config", json={"provider": "openai", "model_id": "gpt-4o-mini", "api_key": "test"}).get_json()
    assert s_api["substrate_active"] == "api_openai"

    # 7. Puppet endpoints stay removed
    assert client.post("/api/self_play", json={}).status_code == 404
    assert client.post("/api/time_warp", json={}).status_code == 404

    # 8. Reset restores live 3-node Portal cleanly
    sr = client.post("/api/reset", json={}).get_json()
    assert sr["step"] == 0
    assert sr["alive"] is True
    assert sr["portal"]["alive_nodes"] == 3
    assert sr["messages"] == []
