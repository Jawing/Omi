"""Tests for RecurrentOmiCore, AgenticOmi exact 0-KL BPTT, bounded curiosity, save/load & AttractorMirror."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from agents.mirror import AttractorMirror, project_text_to_wave
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from worlds import make_world


def test_exact_zero_kl_bptt_and_update() -> None:
    torch.manual_seed(0)
    w = make_world(WorldConfig(backend="field", n_agents=2, tension=0.45, continuous_flow=False, seed=7))
    ag = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=7)
    ag.reset_episode()
    rng = np.random.default_rng(7)

    rollout = []
    for _ in range(16):
        msg = rng.uniform(-0.5, 0.5, size=(ag.msg_dim,)).astype(np.float32)
        cur_obs = obs["B"].copy()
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


def test_calm_stillness_energy_mask_and_bounded_curiosity() -> None:
    w_cfg = WorldConfig(backend="field", n_agents=2, tension=0.45, seed=3)
    a_cfg = AgentConfig()
    assert a_cfg.max_intrinsic_per_tick < abs(w_cfg.entropy_step_cost)

    w = make_world(w_cfg)
    ag = AgenticOmi(w.observation_space, w.action_space, a_cfg, KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=3)
    zero = np.zeros(ag.msg_dim, dtype=np.float32)

    dec = ag.act_and_inspect(obs["B"], zero, silent_ticks=0, deterministic=False)
    assert dec["probabilities"]["wave"]["still_prob"] > 0.72

    # Force low energy -> emission strictly masked
    ag.budget.energy = 0.01
    dec_low = ag.act_and_inspect(obs["B"], zero, silent_ticks=5, deterministic=False)
    assert dec_low["emit_idx"] == 0
    assert dec_low["probabilities"]["wave"]["energy_masked"] is True

    # Learn transition -> intrinsic reward strictly capped below |entropy_step_cost|
    ag.budget.energy = 0.85
    next_obs, rewards, _, _, info = w.step({"A": [0.0, 0.0], "B": dec["force_action"]})
    ls = ag.learn_from_transition(
        obs=obs["B"],
        msg_vec=zero,
        decision=dec,
        next_obs=next_obs["B"],
        next_msg_vec=zero,
        ext_reward=rewards["B"],
        energy_delta=info["energy_deltas"]["B"],
        tension=w.tension,
        done=False,
        online_learn=False,
    )
    assert 0.0 <= ls["intrinsic_reward"] <= a_cfg.max_intrinsic_per_tick + 1e-6


def test_save_load_and_n2_to_n3_zero_shot(tmp_path: Path) -> None:
    w2 = make_world(WorldConfig(backend="field", n_agents=2, seed=4))
    w3 = make_world(WorldConfig(backend="field", n_agents=3, seed=4))
    ag2 = AgenticOmi(w2.observation_space, w2.action_space, AgentConfig(), KernelConfig(log_dir=None))
    ckpt = ag2.save(tmp_path / "omi_test.pt", metadata={"tag": "zero_shot"})

    ag3 = AgenticOmi(w3.observation_space, w3.action_space, AgentConfig(), KernelConfig(log_dir=None))
    meta = ag3.load(ckpt)
    assert meta["tag"] == "zero_shot"
    obs3, _ = w3.reset(seed=4)
    dec = ag3.act_and_inspect(obs3["C"], np.zeros(ag3.msg_dim, dtype=np.float32), deterministic=True)
    assert dec["force_action"].shape == (2,)


def test_text_projection_and_attractor_mirror() -> None:
    w1, a1 = project_text_to_wave("hello quiet field")
    w2, a2 = project_text_to_wave("hello quiet field")
    w3, a3 = project_text_to_wave("something totally different")
    assert np.allclose(w1, w2) and a1 == a2
    assert not np.allclose(w1, w3) and 0.35 <= a3 <= 0.95

    mirror = AttractorMirror(window=100, n_bins=8)
    for t in range(20):
        # Coherent mirroring between A and B -> positive echo coherence & non-zero MI
        wv = [1.0, 0.0, 0.5, 0.0] if t % 2 == 0 else [-1.0, 0.0, -0.5, 0.0]
        force = [0.8, 0.0] if t % 2 == 0 else [-0.8, 0.0]
        mirror.record_emission(tick=t * 10, sender="A", amp=0.7, wave=wv, force=force)
        mirror.record_emission(tick=t * 10 + 1, sender="B", amp=0.7, wave=wv, force=force)
        mirror.record_response(heard_wave=wv, listener_force=force)
    s = mirror.summary()
    assert s["emissions"] == 40
    assert s["mutual_info_bits"] > 0.5
    assert s["effective_clusters"] < 3.0
    assert s["echo_coherence"] > 0.5
