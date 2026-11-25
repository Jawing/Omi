"""Tests for v5 2-ch peer gate, symmetric vocal tract, capped curiosity, BPTT gate gradients & MI/PointAlign."""

from __future__ import annotations

import numpy as np
import torch

from agents import COMM_SIGNALS, AgenticOmi, ConventionTracker, encode_message
from config import AgentConfig, KernelConfig, WorldConfig
from worlds import make_world


def test_vocal_tract_two_channel_gate_silence_prior_energy_mask_and_capped_intrinsic():
    wcfg = WorldConfig(backend="grid", n_agents=2, seed=11)
    acfg = AgentConfig()
    grid_w = make_world(wcfg)
    agent = AgenticOmi(grid_w.observation_space, grid_w.action_space, acfg, KernelConfig(log_dir=None))
    obs, _ = grid_w.reset(seed=11)

    zero = np.zeros(agent.msg_dim, dtype=np.float32)
    dec_q = agent.act_and_inspect(obs["B"], zero, silent_ticks=0)
    assert dec_q["probabilities"]["comm"]["silence_prob"] > 0.50

    msg = encode_message("○", dim=agent.msg_dim, signal="○", point_vec=(0.8, -0.6), loudness=0.9)
    dec = agent.act_and_inspect(obs["B"], msg, silent_ticks=0)
    p = dec["probabilities"]

    assert abs(sum(p["motor"]["probs"].values()) - 1.0) < 1e-3
    assert abs(sum(p["comm"]["probs"].values()) - 1.0) < 1e-3
    assert set(p["comm"]["probs"].keys()) == set(COMM_SIGNALS)
    assert len(p["gate"]["channels"]) == 2 and all(0.0 < g < 1.0 for g in p["gate"]["channels"])
    assert len(p["comm"]["point_vec"]) == 2 and 0.0 <= p["comm"]["loudness"] <= 1.0
    assert p["counterfactual_listening_shift"] >= 0.0

    # Intrinsic curiosity MUST stay strictly below |step_cost| (eliminates curiosity timeout-farming!)
    nobs, rew, term, trunc, _ = grid_w.step({"A": 0, "B": dec["motor_action"]})
    ls = agent.learn_from_transition(
        obs=obs["B"], msg_vec=msg, decision=dec, next_obs=nobs["B"], next_msg_vec=zero,
        ext_reward=float(rew["B"]), done=bool(term or trunc), online_learn=False, update_predictor=True,
    )
    assert 0.0 <= ls["intrinsic_reward"] <= acfg.max_intrinsic_per_tick < abs(wcfg.step_cost)

    # Energy depletion below whisper cost cleanly masks speech to P(<SILENCE>) == 1.0
    agent.budget.energy = 0.05
    dec2 = agent.act_and_inspect(obs["B"], zero, silent_ticks=3)
    assert dec2["probabilities"]["comm"]["energy_masked"] is True
    assert dec2["probabilities"]["comm"]["silence_prob"] == 1.0
    assert dec2["comm_signal"] == "<SILENCE>"

    # Continuous MuJoCo motor + vocal tract
    mj_w = make_world(WorldConfig(backend="mujoco", n_agents=2, seed=12))
    mj_agent = AgenticOmi(mj_w.observation_space, mj_w.action_space, acfg, KernelConfig(log_dir=None))
    mj_obs, _ = mj_w.reset(seed=12)
    mj_dec = mj_agent.act_and_inspect(mj_obs["B"], msg, silent_ticks=0)
    mp = mj_dec["probabilities"]["motor"]
    assert mp["type"] == "continuous" and len(mp["mean"]) == 2 and all(s > 0.0 for s in mp["std"])


def test_bptt_chunk_exact_initial_log_ratio_and_temporal_gate_gradient():
    w = make_world(WorldConfig(backend="grid", n_agents=2, seed=19))
    agent = AgenticOmi(w.observation_space, w.action_space, AgentConfig(seq_len=6), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=19)

    chunk = []
    for t in range(6):
        msg = encode_message("△", dim=agent.msg_dim, signal="△", point_vec=(1.0, 0.0), loudness=0.8) if t == 0 else np.zeros(agent.msg_dim, dtype=np.float32)
        dec = agent.act_and_inspect(obs["B"], msg, silent_ticks=t, deterministic=False)
        next_obs, rew, term, trunc, _ = w.step({"A": 0, "B": dec["motor_action"]})
        done = bool(term or trunc)
        chunk.append(agent.make_transition(obs=obs["B"], msg_vec=msg, decision=dec, reward=float(rew["B"]), done=done))
        obs = next_obs
        if done:
            break
    assert len(chunk) >= 4

    # 1. Re-evaluating entire contiguous chunk MUST match rollout log_probs bit-for-bit (0 KL)!
    ev = agent._eval_chunks_bptt([chunk])
    old_lp = torch.as_tensor([tr["old_log_prob"] for tr in chunk], dtype=torch.float32)
    max_diff = float((ev["log_prob"] - old_lp).abs().max().item())
    assert max_diff < 1e-4, f"BPTT chunk initial log_prob drift too large: {max_diff}"

    # 2. Terminal-only value loss at T-1 MUST backpropagate through GRU into tick-0 2-ch gate_net!
    agent.policy_opt.zero_grad()
    (-ev["value"][-1]).backward()
    gate_grad = sum(float(p.grad.abs().sum().item()) for p in agent.core.gate_net.parameters() if p.grad is not None)
    assert gate_grad > 0.0, "Expected BPTT temporal gradient from final tick into 2-ch gate_net!"


def test_persistent_memory_carry_convention_mi_point_alignment_and_checkpoint(tmp_path):
    w = make_world(WorldConfig(backend="grid", n_agents=2, seed=8))
    agent = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=8)
    agent.act_and_inspect(obs["B"], encode_message("□", dim=agent.msg_dim, signal="□"), silent_ticks=0)
    h_before = agent.h.clone()
    assert float(h_before.abs().sum().item()) > 0.1

    agent.reset_episode(carry_memory=True, decay=0.55)
    assert torch.allclose(agent.h, h_before * 0.55, atol=1e-5)

    agent.reset_episode(carry_memory=False)
    assert float(agent.h.abs().sum().item()) == 0.0

    # ConventionTracker measures BOTH discrete MI and continuous pointing alignment!
    conv = ConventionTracker(window=100)
    for _ in range(20):
        conv.record("○", 1, point_vec=(0.0, -1.0))  # Up
        conv.record("△", 2, point_vec=(0.0, 1.0))   # Down
        conv.record("□", 3, point_vec=(-1.0, 0.0))  # Left
        conv.record("◇", 4, point_vec=(1.0, 0.0))   # Right
    s_high = conv.summary()
    assert s_high["mutual_info_bits"] > 1.8
    assert s_high["point_alignment"] == 1.0
    assert s_high["matrix"]["○"]["up"] == 1.0

    ck = agent.save(tmp_path / "omi.pt", metadata={"tag": "v5_bptt"})
    agent2 = AgenticOmi(w.observation_space, w.action_space)
    assert agent2.load(ck)["tag"] == "v5_bptt"
