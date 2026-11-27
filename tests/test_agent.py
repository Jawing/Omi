"""Tests for Omi 10.0: Homeostatic RL, stone shape_head, exact counterfactual Causal Influence D_KL, 0-KL BPTT & compact Q16 weight export parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from agents.export_js import export_agent_weights, load_exported_weights
from agents.mirror import AttractorMirror, project_text_to_wave
from agents.policy import AgenticOmi, homeostatic_drive, homeostatic_reward
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.budget import EnergyBudget
from worlds import make_world


def test_homeostatic_drive_convex_urgency_and_satiation() -> None:
    assert homeostatic_drive(0.85, setpoint=0.85) == 0.0
    assert homeostatic_drive(0.20, setpoint=0.85) > homeostatic_drive(0.60, setpoint=0.85)

    r_starving = homeostatic_reward(0.20, 0.40)
    r_comfortable = homeostatic_reward(0.65, 0.85)
    r_satiated = homeostatic_reward(0.85, 1.00)
    assert r_starving > r_comfortable > 0.0
    assert r_satiated <= 0.0
    assert homeostatic_reward(0.50, 0.38) < -0.2
    assert homeostatic_reward(0.05, 0.0, alive_after=False) < -1.0


def test_conserved_budget_accounting_no_magic_recovery() -> None:
    kcfg = KernelConfig()
    b = EnergyBudget.from_config(kcfg)
    e0 = b.energy
    total_out = 0.0
    for _ in range(15):
        st = b.step(emitted=True, amp=0.5, gate_mean=0.65, speed=0.4, tension=0.45)
        total_out += st["to_ambient"] + st["to_wave"]
    assert abs((b.energy + total_out) - e0) < 1e-6
    assert b.energy < e0


def test_exact_zero_kl_bptt_with_shape_head_and_causal_influence() -> None:
    torch.manual_seed(0)
    w = make_world(WorldConfig(backend="grid", depth=2, continuous_flow=False, seed=7))
    ag = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    assert ag.obs_dim == 32 and ag.msg_dim == 4 and ag.tone_dim == 2
    assert ag.predictor.target_dim == ag.config.hidden_dim
    obs, _ = w.reset(seed=7)
    ag.reset_episode(energy=w.energies["B"], alive=True)
    rng = np.random.default_rng(7)

    # Counterfactual Causal Influence is strictly 0 on silence and > 0 when hearing a non-zero acoustic pulse!
    dec_silent = ag.act_and_inspect(obs["B"], np.zeros(4, dtype=np.float32), deterministic=True)
    assert dec_silent["causal_kl"] == 0.0
    dec_heard = ag.act_and_inspect(obs["B"], np.array([0.7, -0.5, 0.8, 0.4], dtype=np.float32), deterministic=True)
    assert dec_heard["causal_kl"] > 0.0 and np.isfinite(dec_heard["causal_kl"])

    ag.reset_episode(energy=w.energies["B"], alive=True)
    rollout = []
    for step_i in range(16):
        msg = rng.uniform(-0.5, 0.5, size=(ag.msg_dim,)).astype(np.float32)
        cur_obs = obs["B"].copy()
        ag.sync_vitality(w.energies["B"], True)
        dec = ag.act_and_inspect(cur_obs, msg, silent_ticks=2, deterministic=False)
        assert 0.0 <= dec["gate_val"] <= 1.0
        assert dec["force_action"].shape == (2,)
        assert "shape" in dec["probabilities"] and "causal_kl" in dec["probabilities"]
        obs, world_r, _, _, _ = w.step(
            {"A": np.zeros(2, dtype=np.float32), "B": dec["force_action"]},
            shape_actions={"A": False, "B": bool(dec["shaped"])},
        )
        assert world_r["B"] == 0.0
        room_boundary = (step_i == 7)
        if room_boundary:
            obs, _ = w.reset(seed=8)
            ag.reset_episode(carry_memory=True, decay=0.85, energy=w.energies["B"], alive=True)
        r_int = ag.compute_homeostatic_reward(dec["energy_norm"], w.energies["B"])
        rollout.append(ag.make_transition(obs=cur_obs, msg_vec=msg, decision=dec, reward=r_int, done=False, room_done=room_boundary))

    chunks = [rollout[:8], rollout[8:]]
    with torch.no_grad():
        ev = ag._eval_chunks_bptt(chunks)
    old_lp = torch.tensor([t["old_log_prob"] for t in rollout], dtype=torch.float32)
    max_diff = float((ev["log_prob"] - old_lp).abs().max().item())
    assert max_diff < 1e-4, f"BPTT drift exceeded threshold with shape_head: {max_diff}"

    stats = ag.ppo_update(rollout, next_value=0.0, epochs=2, seq_len=8)
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["approx_kl"])


def test_calm_stillness_shape_mask_latent_jepa_curiosity_and_lineage() -> None:
    k_cfg = KernelConfig(log_dir=None)
    w_cfg = WorldConfig(backend="grid", depth=1, seed=3)
    a_cfg = AgentConfig()
    assert a_cfg.max_intrinsic_per_tick < k_cfg.basal_decay

    w = make_world(w_cfg, kernel_cfg=k_cfg)
    ag = AgenticOmi(w.observation_space, w.action_space, a_cfg, k_cfg)
    obs, _ = w.reset(seed=3)
    zero = np.zeros(ag.msg_dim, dtype=np.float32)

    dec = ag.act_and_inspect(obs["B"], zero, silent_ticks=0, deterministic=False)
    assert dec["probabilities"]["ping"]["still_prob"] > 0.65
    assert dec["probabilities"]["shape"]["idle_prob"] > 0.70

    ag.sync_vitality(0.01, True)
    dec_low = ag.act_and_inspect(obs["B"], zero, silent_ticks=5, deterministic=False)
    assert dec_low["emit_idx"] == 0 and dec_low["probabilities"]["ping"]["energy_masked"] is True
    assert dec_low["shape_idx"] == 0 and dec_low["probabilities"]["shape"]["energy_masked"] is True

    ag.sync_vitality(w.energies["B"], True)
    next_obs, _, _, _, _ = w.step({"A": [0.0, 0.0], "B": dec["force_action"]})
    ls = ag.learn_from_transition(
        obs=obs["B"],
        msg_vec=zero,
        decision=dec,
        next_obs=next_obs["B"],
        next_msg_vec=zero,
        new_energy=w.energies["B"],
        alive_after=True,
        done=False,
        ext_reward=None,
        online_learn=False,
    )
    assert np.isfinite(ls["pred_error"]) and ls["pred_error"] >= 0.0
    assert np.isfinite(ls["homeostatic_reward"])
    assert 0.0 <= ls["intrinsic_reward"] <= a_cfg.max_intrinsic_per_tick + 1e-6

    parent2 = AgenticOmi(w.observation_space, w.action_space, a_cfg, k_cfg)
    child = AgenticOmi(w.observation_space, w.action_space, a_cfg, k_cfg)
    child.inherit_weights_from([ag, parent2], mutation_std=0.01, generation=1, label="child-g1")
    assert child.generation == 1 and child.checkpoint_label == "child-g1"


def test_export_js_q16_roundtrip_and_grid_to_mujoco_zero_shot(tmp_path: Path) -> None:
    torch.manual_seed(11)
    w_grid = make_world(WorldConfig(backend="grid", depth=1, seed=4))
    w_mj4 = make_world(WorldConfig(backend="mujoco", depth=4, seed=4))
    ag1 = AgenticOmi(w_grid.observation_space, w_grid.action_space, AgentConfig(), KernelConfig(log_dir=None), label="Omi (trained)")
    js_path = tmp_path / "omi10_q16.json"
    export_agent_weights(ag1, js_path, metadata={"tag": "q16_parity"})
    assert js_path.exists() and js_path.stat().st_size < 220_000

    ag2 = AgenticOmi(w_mj4.observation_space, w_mj4.action_space, AgentConfig(), KernelConfig(log_dir=None))
    meta = load_exported_weights(ag2, js_path)
    assert meta["tag"] == "q16_parity"

    obs4, _ = w_mj4.reset(seed=4)
    msg = np.array([0.4, -0.6, 0.7, -0.2], dtype=np.float32)
    ag1.reset_episode(energy=0.65)
    ag2.reset_episode(energy=0.65)
    d1 = ag1.act_and_inspect(obs4["C"], msg, silent_ticks=3, deterministic=True)
    d2 = ag2.act_and_inspect(obs4["C"], msg, silent_ticks=3, deterministic=True)
    assert np.allclose(d1["force_action"], d2["force_action"], atol=1e-3)
    assert abs(d1["value"] - d2["value"]) < 1e-3
    assert abs(d1["causal_kl"] - d2["causal_kl"]) < 1e-3


def test_text_projection_and_relational_mirror() -> None:
    w1, a1 = project_text_to_wave("test this glyph", wave_dim=2)
    w2, a2 = project_text_to_wave("test this glyph", wave_dim=2)
    w3, a3 = project_text_to_wave("something totally different", wave_dim=2)
    assert w1.shape == (2,) and np.allclose(w1, w2) and a1 == a2
    assert not np.allclose(w1, w3) and 0.35 <= a3 <= 0.95

    mirror = AttractorMirror(window=100, n_bins=8)
    for t in range(20):
        wv = [1.0, 0.0, 0.0, 0.0] if t % 2 == 0 else [-1.0, 0.0, 0.0, 0.0]
        force = [0.8, 0.0] if t % 2 == 0 else [-0.8, 0.0]
        mirror.record_emission(tick=t * 10, sender="A", amp=0.7, wave=wv, force=force)
        mirror.record_emission(tick=t * 10 + 1, sender="B", amp=0.7, wave=wv, force=force)
        mirror.record_response(heard_wave=wv, listener_force=force)
        mirror.record_gate("B", [0.25, 0.55, 0.85])
    s = mirror.summary()
    assert s["emissions"] == 40
    assert s["mutual_info_bits"] > 0.5
    assert len(s["gate_traces"]["B"]) == 20


def test_pytorch_vs_js_neural_engine_exact_parity(tmp_path: Path) -> None:
    """Verify ui/static/omi_neural.js reproduces PyTorch RecurrentOmiCore + JEPA + Causal Influence D_KL to < 1e-3 over 5 recurrent ticks."""
    import json
    import shutil
    import subprocess

    assert shutil.which("node") is not None, "node is required to verify PyTorch <-> JS neural parity"
    torch.manual_seed(77)
    w = make_world(WorldConfig(backend="grid", depth=2, seed=19))
    ag = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    ag.reset_episode(energy=0.65)
    rng = np.random.default_rng(77)
    weights = export_agent_weights(ag)

    steps = []
    py_outs = []
    for t in range(5):
        o = rng.uniform(-1, 1, size=(32,)).astype(np.float32)
        m = rng.uniform(-0.8, 0.8, size=(4,)).astype(np.float32) if t % 2 == 1 else np.zeros(4, dtype=np.float32)
        e = float(0.70 - t * 0.05)
        st = int(t * 2)
        ag.sync_vitality(e, True)
        d = ag.act_and_inspect(o, m, silent_ticks=st, deterministic=True)
        steps.append({"obs": o.tolist(), "msg": m.tolist(), "energy": e, "silent": st})
        py_outs.append(
            {
                "force": d["force_action"].tolist(),
                "gate": float(d["probabilities"]["gate_peer"]),
                "value": float(d["value"]),
                "causal_kl": float(d["causal_kl"]),
                "jepa_drop": float(d["jepa_drop"]),
                "h": d["h_out"].tolist(),
            }
        )

    payload_path = tmp_path / "parity.json"
    payload_path.write_text(json.dumps({"weights": weights, "steps": steps}), encoding="utf-8")
    js_path = Path(__file__).resolve().parent.parent / "ui" / "static" / "omi_neural.js"
    js_runner = (
        "const fs=require('fs');"
        f"const {{unpackWeights,OmiNeuralMind}}=require({json.dumps(str(js_path))});"
        "const d=JSON.parse(fs.readFileSync(process.argv[1],'utf8'));"
        "const m=new OmiNeuralMind(unpackWeights(d.weights));"
        "console.log(JSON.stringify(d.steps.map(s=>{"
        "const o=m.step(s.obs,s.msg,s.energy,s.silent,true);"
        "return {force:o.force_action,gate:o.gate_mean,value:o.value,causal_kl:o.causal_kl,jepa_drop:o.jepa_drop,h:o.h_next};"
        "})));"
    )
    res = subprocess.run(["node", "-e", js_runner, str(payload_path)], capture_output=True, text=True, check=True)
    js_outs = json.loads(res.stdout)

    for p, j in zip(py_outs, js_outs):
        assert np.max(np.abs(np.array(p["h"]) - np.array(j["h"]))) < 1e-3
        assert np.max(np.abs(np.array(p["force"]) - np.array(j["force"]))) < 1e-3
        assert abs(p["gate"] - j["gate"]) < 1e-3
        assert abs(p["value"] - j["value"]) < 1e-3
        assert abs(p["causal_kl"] - j["causal_kl"]) < 1e-3
        assert abs(p["jepa_drop"] - j["jepa_drop"]) < 1e-3

