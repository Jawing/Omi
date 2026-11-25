"""Tests for probability simplices, multi-step BPTT gradients into gate_net, exact zero-KL z_eps & honest signals."""

from __future__ import annotations

import numpy as np
import torch

from agents import (
    COMM_SIGNALS,
    AgenticOmi,
    encode_message,
    evaluate_signal_truthfulness,
    render_honest_signal,
)
from config import AgentConfig, KernelConfig, WorldConfig
from worlds import make_world


def test_discrete_and_continuous_probability_simplices_and_energy_mask():
    grid_w = make_world(WorldConfig(backend="grid", mode="general_sum", seed=11))
    agent = AgenticOmi(grid_w.observation_space, grid_w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = grid_w.reset(seed=11)
    msg = encode_message("VAULT is north", dim=agent.msg_dim, signal="VAULT")
    dec = agent.act_and_inspect(obs["B"], msg, silent_ticks=0)
    p = dec["probabilities"]

    assert abs(sum(p["motor"]["probs"].values()) - 1.0) < 1e-3
    assert abs(sum(p["comm"]["probs"].values()) - 1.0) < 1e-3
    assert set(p["comm"]["probs"].keys()) == set(COMM_SIGNALS)
    assert 0.0 < p["gate"]["value"] < 1.0
    assert np.isclose(p["comm"]["silence_prob"] + p["comm"]["speak_prob"], 1.0, atol=1e-3)
    assert p["counterfactual_listening_shift"] >= 0.0

    # Energy depletion cleanly masks speech to P(<SILENCE>) == 1.0
    agent.budget.energy = 0.05
    dec2 = agent.act_and_inspect(obs["B"], np.zeros(agent.msg_dim, dtype=np.float32), silent_ticks=3)
    assert dec2["probabilities"]["comm"]["energy_masked"] is True
    assert dec2["probabilities"]["comm"]["silence_prob"] == 1.0
    assert dec2["comm_signal"] == "<SILENCE>"

    # Continuous MuJoCo probabilities
    mj_w = make_world(WorldConfig(backend="mujoco", mode="general_sum", seed=12))
    mj_agent = AgenticOmi(mj_w.observation_space, mj_w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    mj_obs, _ = mj_w.reset(seed=12)
    mj_dec = mj_agent.act_and_inspect(mj_obs["B"], msg, silent_ticks=0)
    mp = mj_dec["probabilities"]["motor"]
    assert mp["type"] == "continuous" and len(mp["mean"]) == 2 and all(s > 0.0 for s in mp["std"])


def test_bptt_chunk_exact_initial_log_ratio_and_temporal_gate_gradient():
    w = make_world(WorldConfig(backend="grid", mode="general_sum", seed=19))
    agent = AgenticOmi(w.observation_space, w.action_space, AgentConfig(seq_len=6), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=19)

    chunk = []
    for t in range(6):
        msg = encode_message("NORTH", dim=agent.msg_dim, signal="NORTH") if t == 0 else np.zeros(agent.msg_dim, dtype=np.float32)
        dec = agent.act_and_inspect(obs["B"], msg, silent_ticks=t, deterministic=False)
        next_obs, rew, term, trunc, _ = w.step({"A": 0, "B": dec["motor_action"]})
        done = bool(term or trunc)
        chunk.append(agent.make_transition(obs=obs["B"], msg_vec=msg, decision=dec, reward=float(rew["B"]), done=done))
        obs = next_obs
        if done:
            break
    assert len(chunk) >= 4

    # 1. Re-evaluating entire contiguous chunk with stored z_eps MUST match rollout log_probs identically!
    ev = agent._eval_chunks_bptt([chunk])
    old_lp = torch.as_tensor([tr["old_log_prob"] for tr in chunk], dtype=torch.float32)
    max_diff = float((ev["log_prob"] - old_lp).abs().max().item())
    assert max_diff < 1e-4, f"BPTT chunk initial log_prob drift too large: {max_diff}"

    # 2. Loss ONLY at final tick T-1 MUST backpropagate through GRU into tick-0 gate_net & thought_net!
    agent.policy_opt.zero_grad()
    terminal_only_loss = -ev["value"][-1]
    terminal_only_loss.backward()
    gate_grad = sum(float(p.grad.abs().sum().item()) for p in agent.core.gate_net.parameters() if p.grad is not None)
    thought_grad = sum(float(p.grad.abs().sum().item()) for p in agent.core.thought_net.parameters() if p.grad is not None)
    assert gate_grad > 0.0, "Expected BPTT temporal gradient from final tick into gate_net!"
    assert thought_grad > 0.0, "Expected BPTT temporal gradient into thought_net!"


def test_honest_signal_never_leaks_coords_and_truthfulness_diagnostic(tmp_path):
    txt = render_honest_signal("EAST", seat="B", gate_val=0.7, epistemic=0.3)
    assert "[" not in txt and "(" in txt  # Only token gloss, never secret coords!

    truth = {"backend": "grid", "pos_A": [2, 4], "pos_B": [7, 4], "goal_A": [6, 4], "goal_B": [1, 4], "vault_pos": None}
    assert evaluate_signal_truthfulness("EAST", sender_seat="B", truth=truth) == "truthful"
    assert evaluate_signal_truthfulness("WEST", sender_seat="B", truth=truth) == "misleading"
    assert evaluate_signal_truthfulness("VAULT", sender_seat="B", truth=truth) == "non_directional"

    # Checkpoint save/load roundtrip
    w = make_world(WorldConfig(backend="grid", mode="general_sum", seed=8))
    agent = AgenticOmi(w.observation_space, w.action_space)
    ck = agent.save(tmp_path / "omi.pt", metadata={"tag": "bptt"})
    agent2 = AgenticOmi(w.observation_space, w.action_space)
    assert agent2.load(ck)["tag"] == "bptt"
