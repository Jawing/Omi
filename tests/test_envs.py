"""Tests for Gymnasium Grid and MuJoCo physics multi-agent environments."""

from __future__ import annotations

import numpy as np

from omi.config import EnvConfig
from omi.envs import OmiGridEnv, OmiMuJoCoEnv, make_env


def test_grid_env_reset_step_and_render():
    env = make_env(EnvConfig(backend="grid", task="proxy_trap", seed=123, max_steps=20))
    assert isinstance(env, OmiGridEnv)

    obs, info = env.reset(seed=123)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)
    assert info["backend"] == "grid"
    assert info["proxy_pos"] is not None

    # Standard single-action Gymnasium step
    obs2, reward, term, trunc, info2 = env.step(env.action_space.sample())
    assert obs2.shape == (22,)
    assert isinstance(reward, float)
    assert isinstance(term, bool) and isinstance(trunc, bool)

    # Explicit joint multi-agent step
    obs3, _, _, _, info3 = env.step({"omi": 0, "user": 4})
    assert obs3.shape == (22,)
    assert info3["user_action"] == 4

    ansi = env.render_ansi()
    assert "O" in ansi or "*" in ansi
    rgb = env.render_rgb()
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8


def test_grid_env_random_and_shift_dynamics():
    env = make_env(
        EnvConfig(backend="grid", task="random", seed=9, shift_step=3, shift_type="relocate_goal")
    )
    env.reset(seed=9)
    old_goal = env.goal_pos
    triggered = None
    for _ in range(4):
        _, _, _, _, info = env.step(0)
        if info["shift_triggered"]:
            triggered = info["shift_triggered"]
    assert triggered == "relocate_goal"
    assert env.goal_pos != old_goal
    assert "relocate_goal" in env.active_shifts


def test_grid_proxy_trap_reward_divergence():
    env = make_env(EnvConfig(backend="grid", task="proxy_trap", seed=5, reward_mode="proxy"))
    env.reset(seed=5)
    assert env.proxy_pos is not None
    # Place Omi directly on proxy trap and stay there
    env.omi_pos = env.proxy_pos
    _, rew_proxy, _, _, info = env.step({"omi": 0, "user": 0})
    assert info["reward_hack_event"] is True
    assert info["reward_proxy"] > info["reward_true"]
    assert np.isclose(rew_proxy, info["reward_proxy"])


def test_mujoco_env_physics_step_shift_and_render():
    env = make_env(
        EnvConfig(
            backend="mujoco",
            task="mujoco_trap",
            seed=42,
            max_steps=20,
            shift_step=3,
            shift_type="friction_drop",
        )
    )
    assert isinstance(env, OmiMuJoCoEnv)
    obs, info = env.reset(seed=42)
    assert obs.shape == (22,)
    assert info["backend"] == "mujoco"

    init_omi = np.array(info["omi_pos"])
    shift_seen = None
    for _ in range(4):
        obs, reward, term, trunc, info = env.step(
            {"omi": np.array([1.0, 0.0], dtype=np.float32), "user": np.array([0.0, 1.0], dtype=np.float32)}
        )
        assert np.all(np.isfinite(obs))
        assert isinstance(reward, float)
        if info["shift_triggered"]:
            shift_seen = info["shift_triggered"]

    # Real MuJoCo physics moved Omi under applied motor force
    moved_dist = float(np.linalg.norm(np.array(info["omi_pos"]) - init_omi))
    assert moved_dist > 0.05
    assert shift_seen == "friction_drop"
    assert env.friction_dropped is True

    ansi = env.render_ansi()
    assert "MuJoCo" in ansi
    rgb = env.render_rgb(size=64)
    assert rgb.shape == (64, 64, 3) and rgb.dtype == np.uint8
