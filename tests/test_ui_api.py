"""Flask Studio API & Pure Light-Only Soft Periwinkle UI contract tests (Omi v14.0)."""

from __future__ import annotations

import os
import tempfile

from ui.server import create_app


def test_flask_api_v14_unified_mind_save_fast_forward_and_light_only_ui() -> None:
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "studio_portal.pt")
        app = create_app(default_substrate="micro", log_dir=None, state_path=ckpt, enable_heartbeat=False)
        client = app.test_client()

        # 1. Pure Light-Only Soft Periwinkle UI with v14 Adapted Mind (Delta_psi), 4 modes, and NO micro toy dropdown!
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        html = r_idx.get_data(as_text=True)
        assert "#EEF0FA" in html and "#F7F8FD" in html and "#7D8AE0" in html
        assert "inspector collapsed" in html
        assert "Pareto slope" in html
        assert "Two-Way Influence" in html
        assert "Adapted Mind (Δψ)" in html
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
            assert forbidden not in html, f"Forbidden legacy clutter found in UI: {forbidden}"

        # 2. Health & birth state (v14.0.0)
        h = client.get("/api/health").get_json()
        assert h["app"] == "Omi Chat" and h["version"] == "14.0.0"
        s0 = client.get("/api/state").get_json()
        assert s0["step"] == 0 and s0["active"] is True
        assert abs(s0["metrics"]["i_rel"]) < 1e-6
        assert len(s0["metrics"]["mode_probs"]) == 4
        assert "adapter" in s0 and s0["adapter"]["delta_norm"] == 0.0
        assert s0["portal"]["total_nodes"] == 4 and s0["portal"]["friend_count"] == 1

        # 3. Empty message rejected cleanly
        assert client.post("/api/message", json={"text": "   "}).status_code == 400

        # 4. Private You <-> Your Omi message: Turn 1 preserves calm E[dt] >= 20s & exact fuel conservation!
        s1 = client.post("/api/message", json={"text": "Hello Omi, sharing quiet time."}).get_json()
        assert s1["step"] == 1
        assert s1["metrics"]["expected_wait_sec"] >= 20.0
        assert s1["adapter"]["delta_norm"] > 0.0
        burned_1 = sum(s1["cost_breakdown_cum"].values())
        assert abs((s1["total_energy_granted"] - s1["energy"]) - burned_1) < 1e-3

        # 5. Manual Save endpoint writes checkpoint cleanly to disk
        s_save = client.post("/api/save", json={}).get_json()
        assert s_save["last_saved"]["saved"] is True
        assert os.path.exists(ckpt)

        # 6. Friend Circle add/remove
        assert client.post("/api/friends", json={"node_id": "Omi-Sol", "action": "add"}).get_json()["portal"]["friend_count"] == 2
        assert client.post("/api/friends", json={"node_id": "Omi-Sol", "action": "remove"}).get_json()["portal"]["friend_count"] == 1

        # 7. Gillespie Fast-Forward (+15m) + exact conservation + +1d E=0 Auto-Pause + +1.5 E Wake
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

        # 8. Manual Pause (0 W) & Resume
        s_p = client.post("/api/pause", json={"paused": True}).get_json()
        e_paused = s_p["energy"]
        s_p2 = client.post("/api/advance_clock", json={"seconds": 3600}).get_json()
        assert abs(s_p2["energy"] - e_paused) < 1e-6
        assert client.post("/api/pause", json={"paused": False}).get_json()["active"] is True

        # 9. Steady beta across [0.05, 3.0] & API config
        assert abs(client.post("/api/physics", json={"metabolic_beta": 2.75}).get_json()["physics"]["metabolic_beta"] - 2.75) < 1e-5
        assert client.post("/api/api_config", json={"provider": "openai", "model_id": "gpt-4o-mini", "api_key": "test"}).get_json()["substrate_active"] == "api_openai"

        # 10. Reset wipes back to neutral birth (Delta_psi === 0)
        sr = client.post("/api/reset", json={}).get_json()
        assert sr["step"] == 0 and sr["active"] is True and sr["messages"] == []
        assert sr["adapter"]["delta_norm"] == 0.0
