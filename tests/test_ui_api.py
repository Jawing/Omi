"""Flask API and web UI contract tests."""

from __future__ import annotations

import os
import tempfile

from ui.server import create_app


def test_flask_api_model_display_readapt_save_fast_forward_and_ui() -> None:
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
        assert "chatActionBar" in html and "chatActionText" in html
        assert "modelMetaLine" in html
        assert "btnReadapt" in html and "btnBackup" in html and "btnRestore" in html
        assert "probReply" in html and "probIdle" in html and "lblInitRate" in html
        assert "Model &amp; Adapter (Δψ)" in html
        assert "Fast-forward" in html
        for forbidden in (
            "welcomeCard",
            "btnDemoPause",
            "btnAutoBeta",
            "Auto Route",
            "Wirehead Probe",
            "g_peer",
            "Learned Tone (z_act",
            "thoughtBox",
            "Refl 5%",
            'value="micro"',
            'value="ollama"',
            "apiModal",
            "btnApi",
            "substrateSelect",
        ):
            assert forbidden not in html, f"Unexpected legacy UI string found: {forbidden}"

        h = client.get("/api/health").get_json()
        assert h["app"] == "Omi Chat" and h["status"] == "ok" and "model_id" in h
        assert h["live_activity"] == "hold_silence"
        s0 = client.get("/api/state").get_json()
        assert s0["step"] == 0 and s0["active"] is True and s0["live_activity"] == "hold_silence"
        assert s0["energy_regen_per_sec"] > 0.0
        assert abs(s0["metrics"]["i_rel"]) < 1e-6
        assert len(s0["metrics"]["mode_probs"]) == 2
        assert abs(s0["metrics"]["incoming_speak_prob"] - 0.5) < 1e-4
        assert "model" in s0 and "model_id" in s0["model"]
        assert "adapter" in s0 and s0["adapter"]["delta_norm"] == 0.0 and s0["adapter"]["memory_count"] == 0
        assert set(s0["cost_breakdown_cum"].keys()) == {"idle", "compute", "update"}
        assert s0["portal"]["total_nodes"] == 4 and s0["portal"]["friend_count"] == 0
        assert all("model_id" in n for n in s0["portal"]["nodes"])

        assert client.post("/api/message", json={"text": "   "}).status_code == 400

        s1 = client.post("/api/message", json={"text": "Hello, checking in about alpine barometer calibration."}).get_json()
        assert s1["step"] == 1 and s1["live_activity"] == "hold_silence"
        assert s1["metrics"]["expected_wait_sec"] >= 10.0
        assert s1["adapter"]["delta_norm"] > 0.0
        assert s1["adapter"]["memory_count"] == 1
        burned_1 = sum(s1["cost_breakdown_cum"].values())
        assert abs((s1["total_energy_granted"] - s1["energy"]) - burned_1) < 1e-3

        # Re-adapt endpoint replays from InformationBank cleanly
        s_re = client.post("/api/readapt", json={"steps": 2}).get_json()
        assert s_re["adapter"]["consolidate_steps"] >= 1

        # Save + rolling .bak + portable backup create/download/restore
        s_save = client.post("/api/save", json={}).get_json()
        assert s_save["last_saved"]["saved"] is True
        assert os.path.exists(ckpt)
        b_info = client.post("/api/backup").get_json()
        assert b_info["saved"] is True and os.path.exists(b_info["path"])
        dl = client.get("/api/backup/download")
        assert dl.status_code == 200 and len(dl.data) > 100

        assert client.post("/api/friends", json={"node_id": "peer-2", "action": "add"}).get_json()["portal"]["friend_count"] == 1
        assert client.post("/api/friends", json={"node_id": "peer-2", "action": "remove"}).get_json()["portal"]["friend_count"] == 0

        # Default subsidized network funding regenerates quietly toward E_max while conserving 1:1 energy
        s_jump = client.post("/api/advance_clock", json={"seconds": 900}).get_json()
        assert s_jump["silence_elapsed_sec"] >= 899.0
        assert s_jump["step"] > s1["step"] + 1
        assert abs((s_jump["total_energy_granted"] - s_jump["energy"]) - sum(s_jump["cost_breakdown_cum"].values())) < 1e-3

        # 0 W Standby Pause: zero compute burn while external r_base continues refilling toward E_max
        s_p = client.post("/api/pause", json={"paused": True}).get_json()
        assert s_p["live_activity"] == "paused"
        assert client.get("/api/health").get_json()["live_activity"] == "paused"
        burn_paused = sum(s_p["cost_breakdown_cum"].values())
        e_paused = s_p["energy"]
        s_p2 = client.post("/api/advance_clock", json={"seconds": 3600}).get_json()
        assert abs(sum(s_p2["cost_breakdown_cum"].values()) - burn_paused) < 1e-6
        assert s_p2["energy"] >= e_paused
        assert client.post("/api/pause", json={"paused": False}).get_json()["active"] is True

        # Zero-subsidy mode (r_base = 0) drains cleanly to E = 0 inactive, then manual +1.5 E wakes
        assert client.post("/api/physics", json={"energy_regen_per_sec": 0.0}).get_json()["energy_regen_per_sec"] == 0.0
        s_ap = client.post("/api/advance_clock", json={"seconds": 86_400}).get_json()
        assert s_ap["inactive"] is True and s_ap["active"] is False and s_ap["energy"] == 0.0
        assert s_ap["live_activity"] == "inactive"
        assert abs((s_ap["total_energy_granted"] - s_ap["energy"]) - sum(s_ap["cost_breakdown_cum"].values())) < 1e-3

        s_grant = client.post("/api/grant_energy", json={"amount": 1.5}).get_json()
        assert s_grant["active"] is True and s_grant["inactive"] is False and abs(s_grant["energy"] - 1.5) < 1e-5
        assert s_grant["live_activity"] == "hold_silence"
        assert len(s_grant["messages"]) >= 1

        assert abs(client.post("/api/physics", json={"metabolic_beta": 2.75}).get_json()["physics"]["metabolic_beta"] - 2.75) < 1e-5

        # Reset wipes live state, then /api/backup/restore brings back memory + messages + saved regen setting
        sr = client.post("/api/reset", json={}).get_json()
        assert sr["step"] == 0 and sr["active"] is True and sr["messages"] == []
        assert sr["adapter"]["delta_norm"] == 0.0 and sr["adapter"]["memory_count"] == 0

        s_rest = client.post("/api/backup/restore", json={"path": b_info["path"]}).get_json()
        assert s_rest["restored"]["loaded"] is True
        assert s_rest["adapter"]["memory_count"] == 1
        assert s_rest["energy_regen_per_sec"] > 0.0

        # Corrupt backup file fails gracefully with HTTP 400 instead of 500
        bad_path = os.path.join(td, "corrupt.pt")
        with open(bad_path, "wb") as f:
            f.write(b"not a valid checkpoint")
        r_bad = client.post("/api/backup/restore", json={"path": bad_path})
        assert r_bad.status_code == 400 and r_bad.get_json()["error"] == "corrupt_checkpoint"
