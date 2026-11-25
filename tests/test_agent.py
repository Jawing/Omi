"""Tests for RecurrentOmiCore (36d/18d), exact 0-KL BPTT, conserved EnergyBudget, lineage blending & Mirror."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from agents.mirror import AttractorMirror, project_text_to_wave
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.budget import EnergyBudget
from worlds import make_world


def test_conserved_budget_accounting_no_magic_recovery() -> None:
    kcfg = KernelConfig()
    b = EnergyBudget.from_config(kcfg)
    e0 = b.energy
    total_out = 0.0
    for _ in range(15):
        st = b.step(emitted=True, amp=0.5, gate_mean=0.65, speed=0.4, tension=0.45)
        total_out += st["to_ambient"] + st["to_wave"]
    # Exact conservation: remaining energy + emitted ambient/wave energy == starting energy!
    assert abs((b.energy + total_out) - e0) < 1e-6
    assert b.energy < e0, "Without absorbing conserved forms, vitality must strictly decrease (zero magic recovery)"


def test_exact_zero_kl_bptt_and_update() -> None:
    torch.manual_seed(0)
    w = make_world(WorldConfig(backend="field", n_agents=2, tension=0.45, continuous_flow=False, seed=7))
    ag = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    assert ag.obs_dim == 36 and ag.msg_dim == 18
    obs, _ = w.reset(seed=7)
    ag.reset_episode(energy=w.energies["B"], alive=w.alive["B"])
    rng = np.random.default_rng(7)

    rollout = []
    for _ in range(16):
        msg = rng.uniform(-0.5, 0.5, size=(ag.msg_dim,)).astype(np.float32)
        cur_obs = obs["B"].copy()
        ag.sync_vitality(w.energies["B"], w.alive["B"])
        dec = ag.act_and_inspect(cur_obs, msg, silent_ticks=2, deterministic=False)
        assert dec["gate_vec"].shape == (3,)
        assert dec["force_action"].shape == (2,)
        assert dec["wave"].shape == (4,)
        obs, rewards, _, _, _ = w.step({"A": np.zeros(2, dtype=np.float32), "B": dec["force_action"]})
        rollout.append(ag.make_transition(obs=cur_obs, msg_vec=msg, decision=dec, reward=rewards["B"], done=False))

    with torch.no_grad():
        ev = ag._eval_chunks_bptt([rollout])
    old_lp = torch.tensor([t["old_log_prob"] for t in rollout], dtype=torch.float32)
    max_diff = float((ev["log_prob"] - old_lp).abs().max().item())
    assert max_diff < 1e-4, f"BPTT drift exceeded threshold: {max_diff}"

    stats = ag.ppo_update(rollout, next_value=0.0, epochs=2, seq_len=8)
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["approx_kl"])
    assert stats["bptt_seq_len"] == 8.0


def test_calm_stillness_energy_mask_bounded_curiosity_and_lineage() -> None:
    k_cfg = KernelConfig(log_dir=None)
    w_cfg = WorldConfig(backend="field", n_agents=2, tension=0.45, seed=3)
    a_cfg = AgentConfig()
    assert a_cfg.max_intrinsic_per_tick < k_cfg.basal_decay, "Intrinsic curiosity must stay below basal entropy"

    w = make_world(w_cfg, kernel_cfg=k_cfg)
    ag = AgenticOmi(w.observation_space, w.action_space, a_cfg, k_cfg)
    obs, _ = w.reset(seed=3)
    zero = np.zeros(ag.msg_dim, dtype=np.float32)

    dec = ag.act_and_inspect(obs["B"], zero, silent_ticks=0, deterministic=False)
    assert dec["probabilities"]["wave"]["still_prob"] > 0.65

    ag.sync_vitality(0.05, True)
    dec_low = ag.act_and_inspect(obs["B"], zero, silent_ticks=5, deterministic=False)
    assert dec_low["emit_idx"] == 0 and dec_low["probabilities"]["wave"]["energy_masked"] is True

    ag.sync_vitality(w.energies["B"], True)
    next_obs, rewards, _, _, _ = w.step({"A": [0.0, 0.0], "B": dec["force_action"]})
    ls = ag.learn_from_transition(
        obs=obs["B"],
        msg_vec=zero,
        decision=dec,
        next_obs=next_obs["B"],
        next_msg_vec=zero,
        ext_reward=rewards["B"],
        new_energy=w.energies["B"],
        alive_after=w.alive["B"],
        done=False,
        online_learn=False,
    )
    assert 0.0 <= ls["intrinsic_reward"] <= a_cfg.max_intrinsic_per_tick + 1e-6

    # Co-birth lineage blending between 2 parent minds
    parent2 = AgenticOmi(w.observation_space, w.action_space, a_cfg, k_cfg)
    child = AgenticOmi(w.observation_space, w.action_space, a_cfg, k_cfg)
    child.inherit_weights_from([ag, parent2], mutation_std=0.01, generation=1, label="child-g1")
    assert child.generation == 1 and child.checkpoint_label == "child-g1"


def test_save_load_and_n2_to_n4_zero_shot(tmp_path: Path) -> None:
    w2 = make_world(WorldConfig(backend="field", n_agents=2, seed=4))
    w4 = make_world(WorldConfig(backend="field", n_agents=4, seed=4))
    ag2 = AgenticOmi(w2.observation_space, w2.action_space, AgentConfig(), KernelConfig(log_dir=None))
    ckpt = ag2.save(tmp_path / "omi_test.pt", metadata={"tag": "zero_shot_n4"})

    ag4 = AgenticOmi(w4.observation_space, w4.action_space, AgentConfig(), KernelConfig(log_dir=None))
    meta = ag4.load(ckpt)
    assert meta["tag"] == "zero_shot_n4"
    obs4, _ = w4.reset(seed=4)
    dec = ag4.act_and_inspect(obs4["D"], np.zeros(ag4.msg_dim, dtype=np.float32), deterministic=True)
    assert dec["force_action"].shape == (2,)


def test_text_projection_and_relational_mirror() -> None:
    w1, a1 = project_text_to_wave("hello quiet field")
    w2, a2 = project_text_to_wave("hello quiet field")
    w3, a3 = project_text_to_wave("something totally different")
    assert np.allclose(w1, w2) and a1 == a2
    assert not np.allclose(w1, w3) and 0.35 <= a3 <= 0.95

    mirror = AttractorMirror(window=100, n_bins=8)
    for t in range(20):
        wv = [1.0, 0.0, 0.5, 0.0] if t % 2 == 0 else [-1.0, 0.0, -0.5, 0.0]
        force = [0.8, 0.0] if t % 2 == 0 else [-0.8, 0.0]
        mirror.record_emission(tick=t * 10, sender="A", amp=0.7, wave=wv, force=force)
        mirror.record_emission(tick=t * 10 + 1, sender="B", amp=0.7, wave=wv, force=force)
        mirror.record_response(heard_wave=wv, listener_force=force)
        mirror.record_gate("B", [0.25, 0.55, 0.85])
    s = mirror.summary()
    assert s["emissions"] == 40
    assert s["mutual_info_bits"] > 0.5
    assert s["effective_clusters"] < 3.0
    assert s["echo_coherence"] > 0.5
    assert len(s["gate_traces"]["B"]) == 20
