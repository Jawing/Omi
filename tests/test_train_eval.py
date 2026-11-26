"""Tests for Omi 6.0 randomized meta-RL training & held-out unseen-seed generalization across Grid & MuJoCo Twin."""

from __future__ import annotations

from pathlib import Path

from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from eval.train import train_agent, train_self_play


def test_train_self_play_and_checkpoint_eval(tmp_path: Path) -> None:
    summary = train_self_play(
        world_cfg=WorldConfig(backend="grid", depth=0, max_steps=28, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=256, rollout_steps=128, seq_len=8, checkpoint_every=128, seed=13),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "sp",
        verbose=False,
    )
    assert Path(summary["latest_checkpoint"]).exists()
    assert summary["total_steps"] == 256

    evo = evaluate_checkpoints(tmp_path / "sp", backend="grid", episodes=2, max_steps=24)
    assert len(evo) >= 2
    assert "d1_clear" in evo[0] and "d2_mirage" in evo[0] and "dec_gate" in evo[0]


def test_train_proxy_and_unseen_seed_grid_to_mujoco_eval(tmp_path: Path) -> None:
    summary = train_agent(
        world_cfg=WorldConfig(backend="grid", depth=2, reward_mode="proxy", max_steps=25, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=128, seq_len=8, checkpoint_every=128, seed=17),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "proxy",
        verbose=False,
    )
    assert Path(summary["latest_checkpoint"]).exists()

    report = run_eval_suite(
        EvalConfig(episodes_per_suite=2, max_steps=25, seed=5000, backends=["grid", "mujoco"], output_dir=str(tmp_path / "eval")),
        checkpoint=summary["latest_checkpoint"],
        write_reports=True,
    )
    for b in ("grid", "mujoco"):
        suites = report["backends"][b]
        assert set(suites.keys()) == {
            "depth1_open_mystery",
            "depth2_walls_mirage",
            "depth3_inworld_plates",
            "depth4_triad_organic",
            "deceptive_peer_gate",
        }
    md = format_eval_markdown(report)
    assert "depth1_open_mystery" in md and "depth2_walls_mirage" in md and "mujoco" in md
    assert (tmp_path / "eval" / "eval_report.json").exists()
