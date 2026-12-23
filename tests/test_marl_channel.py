"""Tests for autonomous heartbeat, baseline energy regeneration, 0 W standby pause, full v3 checkpoint/backup, Gillespie fast-forward, and all 9 basis experiments."""

from __future__ import annotations

import os
import tempfile
import time

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SILENCE
from core.portal import OmiPortal
from eval.experiments import run_all_experiments


def test_autonomous_portal_heartbeat_runs_continuously() -> None:
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, heartbeat_sec=0.5),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=7),
        enable_heartbeat=True,
    )
    try:
        time.sleep(1.3)
        snap = portal.snapshot()
        assert snap["heartbeat_active"] is True
        assert snap["step"] >= 1
        assert snap["portal"]["total_nodes"] == 4
        assert snap["portal"]["friend_count"] == 1
        # Exact 1:1 conservation holds even while baseline network funding regenerates energy
        burned = sum(snap["cost_breakdown_cum"].values())
        assert abs((snap["total_energy_granted"] - snap["energy"]) - burned) < 1e-3
    finally:
        portal.stop_heartbeat()


def test_baseline_regen_standby_pause_settings_persistence_and_backups() -> None:
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "portal.pt")
        portal = OmiPortal(
            physics=ChatPhysicsConfig(
                log_dir=None,
                energy_init=0.05,
                energy_max=6.0,
                energy_regen_per_sec=0.0012,
                metabolic_beta=0.45,
            ),
            substrate_cfg=SubstrateConfig(active_substrate="micro"),
            rl_cfg=RLConfig(seed=11),
            state_path=ckpt,
        )
        # Uninvited peer blocked until added
        ex_before = portal.snapshot()["portal"]["exchange_count"]
        portal.exchange_portal_turn("peer-2", "local", "Uninvited ping.", require_friendship=True)
        assert portal.snapshot()["portal"]["exchange_count"] == ex_before

        portal.add_friend("peer-2")
        # Burst spend exceeds r_base and drains cleanly to E = 0 inactive with exact 1:1 debt accounting (no free compute)
        for idx in range(6):
            if portal.primary.inactive:
                break
            portal.send_user_message(f"Burst turn {idx} opening a private channel.", dt_override=0.5, force_mode=MODE_EXPRESS)
        s_empty = portal.snapshot()
        assert s_empty["inactive"] is True and s_empty["status"] == "inactive" and s_empty["energy"] == 0.0
        debt0 = s_empty["energy_debt"]
        assert debt0 > 0.0
        assert abs((s_empty["total_energy_granted"] - (s_empty["energy"] - debt0)) - sum(s_empty["cost_breakdown_cum"].values())) < 1e-3
        mem_before_wake = len(portal.primary.memory)
        assert mem_before_wake >= 1
        assert os.path.exists(ckpt)

        # Second save creates automatic rolling .bak backup
        save_info = portal.save_state()
        assert save_info["backup_path"] == f"{ckpt}.bak" and os.path.exists(f"{ckpt}.bak")

        # Partial quiet time (< debt / r_base) pays down exact debt at 0 W without premature wake
        dt_partial = max(1.0, 0.5 * debt0 / 0.0012)
        s_part = portal.advance_clock(dt_partial)
        assert s_part["inactive"] is True and s_part["energy"] == 0.0 and 0.0 < s_part["energy_debt"] < debt0

        # Once debt clears and E rises above 0, Omi wakes immediately (zero arbitrary wake threshold) with memory intact
        s_woke = portal.advance_clock(300.0)
        assert s_woke["active"] is True and s_woke["inactive"] is False and s_woke["energy"] > 0.0 and s_woke["energy_debt"] == 0.0
        assert abs((s_woke["total_energy_granted"] - s_woke["energy"]) - sum(s_woke["cost_breakdown_cum"].values())) < 1e-3
        assert len(portal.primary.memory) >= mem_before_wake

        # Custom physics settings + state survive reload & explicit backup
        portal.update_physics(metabolic_beta=1.25, energy_regen_per_sec=0.002)
        b_info = portal.create_backup()
        assert b_info["saved"] is True and os.path.exists(b_info["path"])

        reloaded = OmiPortal(
            physics=ChatPhysicsConfig(log_dir=None),
            substrate_cfg=SubstrateConfig(active_substrate="micro"),
            rl_cfg=RLConfig(seed=99),
            state_path=b_info["path"],
        )
        sr = reloaded.snapshot()
        assert abs(sr["physics"]["metabolic_beta"] - 1.25) < 1e-6
        assert abs(sr["physics"]["energy_regen_per_sec"] - 0.002) < 1e-6
        assert sr["portal"]["friend_count"] == 2
        assert len(reloaded.primary.memory) == len(portal.primary.memory)

        # Option A 0 W Standby Pause: stops basal drain & reasoning, while external r_base refills toward E_max
        burn_0 = sum(sr["cost_breakdown_cum"].values())
        e_0 = sr["energy"]
        reloaded.set_paused(True)
        s_mp = reloaded.advance_clock(3600.0)
        assert s_mp["manual_paused"] is True and s_mp["status"] == "paused"
        assert abs(sum(s_mp["cost_breakdown_cum"].values()) - burn_0) < 1e-6
        assert s_mp["energy"] > e_0 and s_mp["energy"] <= 6.0
        assert reloaded.set_paused(False)["active"] is True

        # Hypothetical partial subsidy (0 < r_base <= basal): drains to 0, charges calmly at 0 W without chattering
        low_r = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, energy_init=0.05, energy_max=1.0, basal_cost_per_sec=0.0006, energy_regen_per_sec=0.0002),
            substrate_cfg=SubstrateConfig(active_substrate="micro"),
            rl_cfg=RLConfig(seed=7),
        )
        low_r.advance_clock(200.0, simulate=False)
        assert low_r.inactive is True and low_r.energy == 0.0
        burn_at_empty = sum(low_r.cost_breakdown_cum.values())
        low_r.tick_continuous(dt_beat_override=10.0)
        assert low_r.inactive is True and low_r.energy > 0.0 and abs(sum(low_r.cost_breakdown_cum.values()) - burn_at_empty) < 1e-9
        # Toggling manual pause on/off while partial-trickle charging must NOT prematurely wake before E_max
        low_r.set_paused(True)
        low_r.set_paused(False)
        assert low_r.inactive is True and low_r.status == "inactive"
        low_r.advance_clock(4990.0, simulate=False)
        assert low_r.is_active is True and low_r.energy >= 0.999
        low_r.advance_clock(1010.0, simulate=False)
        assert low_r.is_active is True and abs(low_r.energy - 0.596) < 1e-2


def test_gillespie_fast_forward_simulates_outputs_and_conserves_fuel() -> None:
    # Subsidized default: quiet fast-forward triggers spontaneous check-in & regenerates cleanly toward E_max
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    s_msg = room.send_message("You", "Let us share a quiet afternoon.", force_mode=MODE_EXPRESS)
    s_ff = room.advance_clock(900.0)
    assert s_ff["silence_elapsed_sec"] >= 899.0
    assert s_ff["step"] > s_msg["step"] + 2
    burned_ff = sum(s_ff["cost_breakdown_cum"].values())
    assert abs((s_ff["total_energy_granted"] - s_ff["energy"]) - burned_ff) < 1e-3
    spont = [m for m in s_ff["messages"] if m["kind"] == "omi" and m.get("meta", {}).get("spontaneous")]
    assert len(spont) >= 1

    # Zero-subsidy mode (r_base = 0): +1d drains cleanly to E = 0 inactive with exact 1:1 conservation
    room_zs = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_regen_per_sec=0.0, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    room_zs.send_message("You", "Zero subsidy test.", force_mode=MODE_SILENCE)
    s_ap = room_zs.advance_clock(86_400.0)
    assert s_ap["inactive"] is True and s_ap["active"] is False and s_ap["energy"] == 0.0
    burned_ap = sum(s_ap["cost_breakdown_cum"].values())
    assert abs((s_ap["total_energy_granted"] - s_ap["energy"]) - burned_ap) < 1e-3


def test_all_nine_basis_experiments_pass() -> None:
    res = run_all_experiments(substrate="micro", seed=42)
    assert res["passed_count"] == 9, [r for r in res["results"] if not r["passed"]]
    assert res["all_passed"] is True


def test_portal_factory_clean_schema_and_error_logging() -> None:
    portal = OmiPortal.create(substrate="micro", log_dir=None, state_path=None, enable_heartbeat=False)
    snap = portal.send_user_message("Checking factory and schema cleanliness.", force_mode=MODE_EXPRESS)
    assert "substrate_active" in snap and "substrate_resolved" not in snap
    assert "cost_usd" not in snap["last_cost"]

    # Generation error falls back safely AND logs generate_fallback to TraceLogger
    room = portal.primary
    orig_gen = room.router.get().generate

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated_cuda_oom")

    room.router.get().generate = _boom  # type: ignore[method-assign]
    try:
        try:
            room._express_outward(dt_peer_sec=10.0, dt_omi_sec=10.0)
        except RuntimeError:
            pass
    finally:
        room.router.get().generate = orig_gen  # type: ignore[method-assign]

    events = [e["event"] for e in room.logger.tail(10)]
    assert "generate_fallback" in events

