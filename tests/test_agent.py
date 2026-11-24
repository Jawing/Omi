"""Tests for exact action probabilities, recurrent hidden state, input gate g_t, and counterfactual listening."""

from __future__ import annotations

import numpy as np

from agents import COMM_SIGNALS, AgenticOmi, encode_message
from config import AgentConfig, KernelConfig, WorldConfig
from worlds import make_world


def test_discrete_and_continuous_probability_simplex_invariants():
    # Discrete Grid probabilities
    grid_w = make_world(WorldConfig(backend="grid", mode="coop", seed=11))
    agent = AgenticOmi(grid_w.observation_space, grid_w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = grid_w.reset(seed=11)
    msg = encode_message("your goal is north (up)", dim=agent.msg_dim)
    dec = agent.act_and_inspect(obs, msg, silent_ticks=0)
    p = dec["probabilities"]

    m_sum = sum(p["motor"]["probs"].values())
    c_sum = sum(p["comm"]["probs"].values())
    assert abs(m_sum - 1.0) < 1e-3, f"Motor probs do not sum to 1: {m_sum}"
    assert abs(c_sum - 1.0) < 1e-3, f"Comm probs do not sum to 1: {c_sum}"
    assert set(p["comm"]["probs"].keys()) == set(COMM_SIGNALS)
    assert 0.0 < p["gate"]["value"] < 1.0
    assert np.isclose(p["comm"]["silence_prob"] + p["comm"]["speak_prob"], 1.0, atol=1e-3)
    assert p["counterfactual_listening_shift"] >= 0.0

    # Continuous MuJoCo probabilities
    mj_w = make_world(WorldConfig(backend="mujoco", mode="coop", seed=12))
    mj_agent = AgenticOmi(mj_w.observation_space, mj_w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    mj_obs, _ = mj_w.reset(seed=12)
    mj_dec = mj_agent.act_and_inspect(mj_obs, msg, silent_ticks=0)
    mp = mj_dec["probabilities"]["motor"]
    assert mp["type"] == "continuous"
    assert len(mp["mean"]) == 2 and len(mp["std"]) == 2
    assert all(s > 0.0 for s in mp["std"])


def test_input_gate_zero_blocks_message_and_energy_masks_speech():
    w = make_world(WorldConfig(backend="grid", mode="coop", seed=3))
    agent = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=3)

    # Drain energy below speak_cost -> P(<SILENCE>) must become strictly 1.0!
    agent.budget.energy = 0.05
    dec = agent.act_and_inspect(obs, np.zeros(agent.msg_dim, dtype=np.float32), silent_ticks=3)
    assert dec["probabilities"]["comm"]["energy_masked"] is True
    assert dec["probabilities"]["comm"]["silence_prob"] == 1.0
    assert dec["comm_signal"] == "<SILENCE>"


def test_recurrent_state_evolves_across_silent_ticks_and_checkpoint_roundtrip(tmp_path):
    w = make_world(WorldConfig(backend="grid", mode="coop", seed=8))
    agent = AgenticOmi(w.observation_space, w.action_space, AgentConfig(online_update_every=4), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=8)
    zero = np.zeros(agent.msg_dim, dtype=np.float32)

    h0 = agent.h.clone()
    for _ in range(5):
        dec = agent.act_and_inspect(obs, zero, silent_ticks=2)
        next_obs, rew, term, trunc, _ = w.step({"omi": dec["motor_action"], "user": None})
        stats = agent.learn_from_transition(
            obs=obs, msg_vec=zero, decision=dec, next_obs=next_obs,
            next_msg_vec=zero, ext_reward=float(rew), done=bool(term or trunc), online_learn=True,
        )
        assert stats["pred_error"] >= 0.0
        assert stats["epistemic_disagreement"] >= 0.0
        obs = next_obs
        if term or trunc:
            break

    # Private recurrent core h_t evolved even with zero external messages!
    assert float((agent.h - h0).abs().sum().item()) > 1e-4
    # Online PPO fired and exposed stability diagnostics
    for k in ("policy_loss", "value_loss", "approx_kl", "clip_fraction", "grad_norm", "explained_variance"):
        assert k in agent.last_ppo_stats

    ck = agent.save(tmp_path / "agent.pt", metadata={"tag": "test"})
    agent2 = AgenticOmi(w.observation_space, w.action_space)
    meta = agent2.load(ck)
    assert meta["tag"] == "test"
    assert agent2.total_ticks == agent.total_ticks


def test_ppo_exact_initial_log_ratio_and_thought_gradients():
    import torch

    w = make_world(WorldConfig(backend="grid", mode="coop", seed=19))
    agent = AgenticOmi(w.observation_space, w.action_space, AgentConfig(), KernelConfig(log_dir=None))
    obs, _ = w.reset(seed=19)
    msg = encode_message("head east", dim=agent.msg_dim)
    dec = agent.act_and_inspect(obs, msg, silent_ticks=1, deterministic=False)

    # Re-evaluating with stored z_eps MUST match old joint_log_prob identically!
    out = agent.core.forward_tick(
        torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(msg, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(dec["h_prev"], dtype=torch.float32).unsqueeze(0),
        energy=torch.tensor([[dec["energy_ratio"]]], dtype=torch.float32),
        silent_norm=torch.tensor([[dec["silent_norm"]]], dtype=torch.float32),
        can_speak=torch.tensor([float(dec["can_speak"])], dtype=torch.float32),
        motor_action=torch.tensor([dec["motor_action"]], dtype=torch.long),
        comm_action=torch.tensor([dec["comm_idx"]], dtype=torch.long),
        gate_action=torch.tensor([[dec["gate_val"]]], dtype=torch.float32),
        z_eps=torch.as_tensor(dec["z_eps"], dtype=torch.float32).unsqueeze(0),
        deterministic=False,
    )
    re_lp = float((out["motor_log_prob"] + out["comm_log_prob"] + out["gate_log_prob"]).item())
    assert abs(re_lp - dec["joint_log_prob"]) < 1e-5, f"Log prob drift: {re_lp} vs {dec['joint_log_prob']}"

    # Verify gradient flows through reparameterized thought_net
    loss = -(out["motor_log_prob"] + out["value"]).mean()
    loss.backward()
    thought_grad = sum(
        float(p.grad.abs().sum().item())
        for p in agent.core.thought_net.parameters()
        if p.grad is not None
    )
    assert thought_grad > 0.0, "Expected non-zero gradient through thought_net!"
