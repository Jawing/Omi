"""Tests for 5-signal silence prior, BPTT gate gradients, persistent memory carry & ConventionTracker MI."""

from __future__ import annotations

import numpy as np
import torch

from agents import COMM_SIGNALS, AgenticOmi, ConventionTracker, encode_message
from config import AgentConfig, KernelConfig, WorldConfig
from worlds import make_world


def test_neutral_proto_simplices_high_silence_prior_and_energy_mask():
    grid_w = make_world(WorldConfig(backend="grid", n_agents=2, seed=11))
    agent = AgenticOmi(grid_w.observation_space, grid_w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = grid_w.reset(seed=11)

    # Fresh untrained agent has calm high silence prior (~65%), not 82% noisy babble!
    zero = np.zeros(agent.msg_dim, dtype=np.float32)
    dec_quiet = agent.act_and_inspect(obs["B"], zero, silent_ticks=0)
    assert dec_quiet["probabilities"]["comm"]["silence_prob"] > 0.50

    msg = encode_message("○", dim=agent.msg_dim, signal="○", ping_xy=(4.0, 3.0))
    dec = agent.act_and_inspect(obs["B"], msg, silent_ticks=0)
    p = dec["probabilities"]

    assert abs(sum(p["motor"]["probs"].values()) - 1.0) < 1e-3
    assert abs(sum(p["comm"]["probs"].values()) - 1.0) < 1e-3
    assert set(p["comm"]["probs"].keys()) == set(COMM_SIGNALS)
    assert len(COMM_SIGNALS) == 5
    assert 0.0 < p["gate"]["value"] < 1.0
    assert np.isclose(p["comm"]["silence_prob"] + p["comm"]["speak_prob"], 1.0, atol=1e-3)
    assert p["counterfactual_listening_shift"] >= 0.0

    # Energy depletion cleanly masks speech to P(<SILENCE>) == 1.0
    agent.budget.energy = 0.05
    dec2 = agent.act_and_inspect(obs["B"], zero, silent_ticks=3)
    assert dec2["probabilities"]["comm"]["energy_masked"] is True
    assert dec2["probabilities"]["comm"]["silence_prob"] == 1.0
    assert dec2["comm_signal"] == "<SILENCE>"

    # Continuous MuJoCo probabilities
    mj_w = make_world(WorldConfig(backend="mujoco", n_agents=2, seed=12))
    mj_agent = AgenticOmi(mj_w.observation_space, mj_w.action_space, AgentConfig(), KernelConfig(log_dir=None))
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
        msg = encode_message("△", dim=agent.msg_dim, signal="△") if t == 0 else np.zeros(agent.msg_dim, dtype=np.float32)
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

    # 2. Loss ONLY at final tick T-1 MUST backpropagate through GRU into tick-0 gate_net!
    agent.policy_opt.zero_grad()
    terminal_only_loss = -ev["value"][-1]
    terminal_only_loss.backward()
    gate_grad = sum(float(p.grad.abs().sum().item()) for p in agent.core.gate_net.parameters() if p.grad is not None)
    assert gate_grad > 0.0, "Expected BPTT temporal gradient from final tick into gate_net!"


def test_persistent_memory_carry_convention_mi_and_checkpoint_roundtrip(tmp_path):
    w = make_world(WorldConfig(backend="grid", n_agents=2, seed=8))
    agent = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=8)
    agent.act_and_inspect(obs["B"], encode_message("□", dim=agent.msg_dim, signal="□"), silent_ticks=0)
    h_before = agent.h.clone()
    assert float(h_before.abs().sum().item()) > 0.1

    # Persistent carry scales GRU hidden state by decay factor instead of wiping to zero
    agent.reset_episode(carry_memory=True, decay=0.55)
    assert torch.allclose(agent.h, h_before * 0.55, atol=1e-5)

    # Fresh reset wipes hidden state to zero
    agent.reset_episode(carry_memory=False)
    assert float(agent.h.abs().sum().item()) == 0.0

    # ConventionTracker Mutual Information: deterministic convention -> high MI; uniform -> ~0 MI
    conv = ConventionTracker(window=100)
    for _ in range(20):
        conv.record("○", 1)  # Up
        conv.record("△", 2)  # Down
        conv.record("□", 3)  # Left
        conv.record("◇", 4)  # Right
    s_high = conv.summary()
    assert s_high["mutual_info_bits"] > 1.8
    assert s_high["matrix"]["○"]["up"] == 1.0

    conv_flat = ConventionTracker(window=100)
    for sig in COMM_SIGNALS[1:]:
        for act in range(5):
            conv_flat.record(sig, act)
    assert conv_flat.summary()["mutual_info_bits"] < 1e-6

    # Checkpoint save/load roundtrip
    ck = agent.save(tmp_path / "omi.pt", metadata={"tag": "v4_bptt"})
    agent2 = AgenticOmi(w.observation_space, w.action_space)
    assert agent2.load(ck)["tag"] == "v4_bptt"
