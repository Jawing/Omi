"""Flask API and web UI contract tests."""

from __future__ import annotations

import os
import tempfile

from ui.server import create_app


def test_flask_api_model_display_save_fast_forward_and_ui() -> None:
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "portal.pt")
        app = create_app(default_substrate="micro", log_dir=None, state_path=ckpt, enable_heartbeat=False)
        client = app.test_client()

        r_idx = client.get("/")
        assert r_idx.status_code == 200
        html = r_idx.get_data(as_text=True)
        assert "#EEF0FA" in html and "#F7F8FD" in html and "#7D8AE0" in html
        assert "inspector collapsed" in html
        assert "activeModelBadge" in html
        assert "modelMetaLine" in html
        assert "thoughtBox" in html
        assert "Model &amp; Adapter (Δψ)" in html
        assert "Consol" in html and "Refl" in html
        assert "Fast-forward" in html
        for forbidden in (
            "welcomeCard",
            "btnDemoPause",
            "btnAutoBeta",
            "Auto Route",
            "Wirehead Probe",
            "g_peer",
            "Learned Tone (z_act",
            'value="micro"',
        ):
            assert forbidden not in html, f"Unexpected legacy UI string found: {forbidden}"

        h = client.get("/api/health").get_json()
        assert h["app"] == "Omi Chat" and h["status"] == "ok" and "model_id" in h
        s0 = client.get("/api/state").get_json()
        assert s0["step"] == 0 and s0["active"] is True
        assert abs(s0["metrics"]["i_rel"]) < 1e-6
        assert len(s0["metrics"]["mode_probs"]) == 4
        assert "model" in s0 and "model_id" in s0["model"]
        assert "adapter" in s0 and s0["adapter"]["delta_norm"] == 0.0
        assert set(s0["cost_breakdown_cum"].keys()) == {"idle", "compute", "update"}
        assert s0["portal"]["total_nodes"] == 4 and s0["portal"]["friend_count"] == 1

        assert client.post("/api/message", json={"text": "   "}).status_code == 400

        s1 = client.post("/api/message", json={"text": "Hello, checking in."}).get_json()
        assert s1["step"] == 1
        assert s1["metrics"]["expected_wait_sec"] >= 20.0
        assert s1["adapter"]["delta_norm"] > 0.0
        burned_1 = sum(s1["cost_breakdown_cum"].values())
        assert abs((s1["total_energy_granted"] - s1["energy"]) - burned_1) < 1e-3

        s_save = client.post("/api/save", json={}).get_json()
        assert s_save["last_saved"]["saved"] is True
        assert os.path.exists(ckpt)

        assert client.post("/api/friends", json={"node_id": "peer-2", "action": "add"}).get_json()["portal"]["friend_count"] == 2
        assert client.post("/api/friends", json={"node_id": "peer-2", "action": "remove"}).get_json()["portal"]["friend_count"] == 1

        s_jump = client.post("/api/advance_clock", json={"seconds": 900}).get_json()
        assert s_jump["silence_elapsed_sec"] >= 899.0
        assert s_jump["step"] > s1["step"] + 1
        assert s_jump["energy"] < s1["energy"]
        assert abs((s_jump["total_energy_granted"] - s_jump["energy"]) - sum(s_jump["cost_breakdown_cum"].values())) < 1e-3

        s_ap = client.post("/api/advance_clock", json={"seconds": 86_400}).get_json()
        assert s_ap["auto_paused"] is True and s_ap["active"] is False and s_ap["energy"] == 0.0
        assert abs((s_ap["total_energy_granted"] - s_ap["energy"]) - sum(s_ap["cost_breakdown_cum"].values())) < 1e-3

        s_grant = client.post("/api/grant_energy", json={"amount": 1.5}).get_json()
        assert s_grant["active"] is True and s_grant["auto_paused"] is False and abs(s_grant["energy"] - 1.5) < 1e-5
        assert len(s_grant["messages"]) >= 1

        s_p = client.post("/api/pause", json={"paused": True}).get_json()
        e_paused = s_p["energy"]
        s_p2 = client.post("/api/advance_clock", json={"seconds": 3600}).get_json()
        assert abs(s_p2["energy"] - e_paused) < 1e-6
        assert client.post("/api/pause", json={"paused": False}).get_json()["active"] is True

        assert abs(client.post("/api/physics", json={"metabolic_beta": 2.75}).get_json()["physics"]["metabolic_beta"] - 2.75) < 1e-5
        assert client.post("/api/api_config", json={"provider": "openai", "model_id": "gpt-4o-mini", "api_key": "test"}).get_json()["substrate_active"] == "api_openai"

        sr = client.post("/api/reset", json={}).get_json()
        assert sr["step"] == 0 and sr["active"] is True and sr["messages"] == []
        assert sr["adapter"]["delta_norm"] == 0.0
