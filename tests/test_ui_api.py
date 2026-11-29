"""Flask Studio API & Pure Light-Only Soft Periwinkle UI contract tests (Omi 13.1)."""

from __future__ import annotations

from ui.server import create_app


def test_flask_api_friend_circle_fuel_pause_and_pure_light_only_ui() -> None:
    app = create_app(default_substrate="micro", log_dir=None, enable_heartbeat=False)
    client = app.test_client()

    # 1. Verify Pure Minimal Light-Only Soft Periwinkle UI (no dark mode, no clutter, no Auto beta / Auto Route!)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    html = r_idx.get_data(as_text=True)
    assert "#EEF0FA" in html and "#F7F8FD" in html and "#7D8AE0" in html
    assert "inspector collapsed" in html  # Glass Box collapsed by default!
    assert "Pareto slope" in html
    assert "Two-Way Influence" in html
    assert "Meaning" in html and "Timing" in html
    assert "Fast-forward" in html
    for forbidden in (
        "welcomeCard",
        "btnDemoPause",
        "btnAutoBeta",
        "Auto Route",
        "Wirehead Probe",
        "Silence Beat",
        "g_peer",
        "Held quiet presence",
        "Sandbox lineage",
        "spkPeer2",
        "Peer 2",
    ):
        assert forbidden not in html, f"Forbidden clutter/impurity found in UI: {forbidden}"

    # 2. Health & unbiased birth state with live 4-node Friend-Circle Portal
    h = client.get("/api/health").get_json()
    assert h["app"] == "Omi Chat" and h["version"] == "13.1.0"
    s0 = client.get("/api/state").get_json()
    assert s0["step"] == 0
    assert s0["active"] is True
    assert abs(s0["metrics"]["i_rel"]) < 1e-6
    assert "g_peer" not in s0["metrics"]
    assert s0["portal"]["total_nodes"] == 4
    assert s0["portal"]["active_nodes"] == 4
    assert s0["portal"]["friend_count"] == 1
    assert len(s0["portal"]["recommendations"]) == 2

    # 3. Empty message rejected cleanly
    assert client.post("/api/message", json={"text": "   "}).status_code == 400

    # 4. Pure You <-> Your Omi private message: Turn 1 must NOT collapse E[dt] to 0s!
    s1 = client.post("/api/message", json={"text": "Hello Omi, sharing quiet time."}).get_json()
    assert s1["step"] == 1
    assert all(m["kind"] in ("peer", "omi") for m in s1["messages"])
    assert s1["metrics"]["expected_wait_sec"] >= 20.0
    # Exact physical conservation of energy: sum(6 terms) == total_energy_granted - energy
    burned_1 = sum(s1["cost_breakdown_cum"].values())
    assert abs((s1["total_energy_granted"] - s1["energy"]) - burned_1) < 1e-3

    # 5. Human Friend Circle add & remove (/api/friends)
    s_add = client.post("/api/friends", json={"node_id": "Omi-Sol", "action": "add"}).get_json()
    assert s_add["portal"]["friend_count"] == 2
    s_rem = client.post("/api/friends", json={"node_id": "Omi-Sol", "action": "remove"}).get_json()
    assert s_rem["portal"]["friend_count"] == 1

    # 6. Gillespie Fast-Forward (/api/advance_clock), E=0 Auto-Pause (exact conservation!) & +1.5 E Wake
    s_jump = client.post("/api/advance_clock", json={"seconds": 900}).get_json()
    assert s_jump["silence_elapsed_sec"] >= 899.0
    assert s_jump["step"] > s1["step"] + 1  # multi-step continuous-time Gillespie simulation ran
    assert s_jump["energy"] < s1["energy"]
    burned_jump = sum(s_jump["cost_breakdown_cum"].values())
    assert abs((s_jump["total_energy_granted"] - s_jump["energy"]) - burned_jump) < 1e-3

    s_ap = client.post("/api/advance_clock", json={"seconds": 86_400}).get_json()
    assert s_ap["auto_paused"] is True and s_ap["active"] is False and s_ap["energy"] == 0.0
    burned_ap = sum(s_ap["cost_breakdown_cum"].values())
    assert abs((s_ap["total_energy_granted"] - s_ap["energy"]) - burned_ap) < 1e-3

    s_grant = client.post("/api/grant_energy", json={"amount": 1.5}).get_json()
    assert s_grant["active"] is True and s_grant["auto_paused"] is False
    assert abs(s_grant["energy"] - 1.5) < 1e-5
    assert len(s_grant["messages"]) >= 1  # lived memory preserved!

    # 7. Human Manual Pause (0 W) & Resume (/api/pause)
    s_p = client.post("/api/pause", json={"paused": True}).get_json()
    assert s_p["manual_paused"] is True and s_p["active"] is False
    e_paused = s_p["energy"]
    s_p2 = client.post("/api/advance_clock", json={"seconds": 3600}).get_json()
    assert abs(s_p2["energy"] - e_paused) < 1e-6
    s_res = client.post("/api/pause", json={"paused": False}).get_json()
    assert s_res["active"] is True and s_res["manual_paused"] is False

    # 8. Steady physical exchange rate beta across full [0.05, 3.0] slider range, substrate & API config
    s_phy = client.post("/api/physics", json={"metabolic_beta": 2.75}).get_json()
    assert abs(s_phy["physics"]["metabolic_beta"] - 2.75) < 1e-5
    assert "beta_auto" not in s_phy["physics"]

    s_sub = client.post("/api/substrate", json={"substrate": "micro"}).get_json()
    assert s_sub["substrate_active"] == "micro"

    s_api = client.post("/api/api_config", json={"provider": "openai", "model_id": "gpt-4o-mini", "api_key": "test"}).get_json()
    assert s_api["substrate_active"] == "api_openai"

    # 9. Puppet endpoints stay removed
    assert client.post("/api/self_play", json={}).status_code == 404
    assert client.post("/api/time_warp", json={}).status_code == 404

    # 10. Reset performs clean wipe back to neutral birth
    sr = client.post("/api/reset", json={}).get_json()
    assert sr["step"] == 0
    assert sr["active"] is True
    assert sr["portal"]["active_nodes"] == 4
    assert sr["portal"]["friend_count"] == 1
    assert sr["messages"] == []
