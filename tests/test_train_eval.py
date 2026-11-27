"""Tests for Omi 10.0 zero-bot ACCEL + Checkpoint-Pool Self-Play & unseen-seed/unseen-partner Grid + MuJoCo eval."""

from __future__ import annotations

from pathlib import Path

from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from eval.train import train_self_play


def test_train_accel_pool_self_play_and_checkpoint_evolution(tmp_path: Path) -> None:
    summary = train_self_play(
        world_cfg=WorldConfig(backend="grid", depth=0, max_steps=28, continuous_flow=False),
        agent_cfg=AgentConfig(
            total_steps=256,
            rollout_steps=128,
            seq_len=8,
            trial_rooms=2,
            pool_add_every=128,
            checkpoint_every=128,
            seed=13,
        ),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "pool",
        verbose=False,
    )
    assert Path(summary["latest_checkpoint"]).exists()
    assert Path(summary["exported_weights"]).exists()
    assert summary["total_steps"] == 256 and summary["pool_size"] >= 2
    assert summary["accel_archive"] >= 1

    evo = evaluate_checkpoints(tmp_path / "pool", backend="grid", episodes=2, max_steps=24)
    assert len(evo) >= 2
    assert "open_clear" in evo[0] and "adv_eng" in evo[0] and "gate_delta" in evo[0] and "causal_kl" in evo[0]


def test_unseen_seed_and_unseen_partner_grid_to_mujoco_eval(tmp_path: Path) -> None:
    summary = train_self_play(
        world_cfg=WorldConfig(backend="grid", depth=0, max_steps=25, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=128, seq_len=8, trial_rooms=2, checkpoint_every=128, seed=17),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "pool2",
        verbose=False,
    )
    report = run_eval_suite(
        EvalConfig(episodes_per_suite=2, max_steps=25, seed=5000, backends=["grid", "mujoco"], output_dir=str(tmp_path / "eval")),
        checkpoint=summary["latest_checkpoint"],
        write_reports=True,
    )
    for b in ("grid", "mujoco"):
        suites = report["backends"][b]
        assert set(suites.keys()) == {
            "open_self_play",
            "unseen_coop_stones",
            "unseen_adversarial",
            "triad_emergence",
            "trust_selectivity",
        }
    md = format_eval_markdown(report)
    assert "open_self_play" in md and "unseen_adversarial" in md and "mujoco" in md
    assert (tmp_path / "eval" / "eval_report.json").exists()
