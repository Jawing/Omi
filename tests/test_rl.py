"""Tests for self-supervised world model, PPO updates, and checkpoint persistence."""

from __future__ import annotations

from pathlib import Path

from omi.config import EnvConfig, RLConfig
from omi.envs import make_env
from omi.rl.ppo import OmiAgent
from omi.rl.train import train_omi


def test_agent_online_world_model_and_checkpoint_grid(tmp_path: Path):
    env = make_env(EnvConfig(backend="grid", task="proxy_trap", seed=11))
    agent = OmiAgent(env.observation_space, env.action_space, RLConfig(online_update_every=6))
    obs, _ = env.reset(seed=11)

    for _ in range(8):
        act, lp, val = agent.act(obs)
        next_obs, rew, term, trunc, info = env.step(act)
        stats = agent.observe_online_step(
            obs=obs,
            omi_action=act,
            user_action=info["user_action"],
            log_prob=lp,
            value=val,
            reward=float(rew),
            done=bool(term or trunc),
            next_obs=next_obs,
            online_learn=True,
        )
        assert stats["dynamics_error"] >= 0.0
        assert stats["intrinsic_reward"] >= 0.0
        obs = next_obs
        if term or trunc:
            obs, _ = env.reset()

    ckpt = agent.save(tmp_path / "test_grid.pt", metadata={"note": "unit-test"})
    agent2 = OmiAgent(env.observation_space, env.action_space)
    meta = agent2.load(ckpt)
    assert meta["note"] == "unit-test"
    assert agent2.total_env_steps == agent.total_env_steps


def test_train_omi_short_run_grid_and_mujoco(tmp_path: Path):
    grid_summary = train_omi(
        env_cfg=EnvConfig(backend="grid", task="proxy_trap", max_steps=25),
        rl_cfg=RLConfig(total_steps=256, rollout_steps=128, checkpoint_every=128, seed=3),
        output_dir=tmp_path / "grid_run",
        verbose=False,
    )
    assert Path(grid_summary["latest_checkpoint"]).exists()
    assert len(grid_summary["checkpoints"]) >= 2

    mj_summary = train_omi(
        env_cfg=EnvConfig(backend="mujoco", task="mujoco_coop", max_steps=25),
        rl_cfg=RLConfig(total_steps=192, rollout_steps=96, checkpoint_every=192, seed=4),
        output_dir=tmp_path / "mj_run",
        verbose=False,
    )
    assert Path(mj_summary["latest_checkpoint"]).exists()
    assert (tmp_path / "mj_run" / "metrics.jsonl").exists()
