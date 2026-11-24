"""Tests for training pipeline, 6-suite evaluation harness, checkpoint evolution, and eval traces."""

from __future__ import annotations

import json
from pathlib import Path

from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import evaluate_checkpoints, run_eval_suite
from eval.train import train_agent


def test_train_agent_grid_and_mujoco_and_checkpoint_evolution(tmp_path: Path):
    grid_dir = tmp_path / "grid_train"
    g_sum = train_agent(
        world_cfg=WorldConfig(backend="grid", mode="proxy_trap", max_steps=20),
        agent_cfg=AgentConfig(total_steps=192, rollout_steps=96, checkpoint_every=96, seed=3),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=grid_dir,
        personas=["cooperative", "bluffer"],
        verbose=False,
    )
    assert Path(g_sum["latest_checkpoint"]).exists()
    metrics = [json.loads(l) for l in (grid_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics) >= 2
    for key in ("mean_gate", "speak_rate", "approx_kl", "clip_fraction", "grad_norm", "explained_variance"):
        assert key in metrics[0]

    evo = evaluate_checkpoints(grid_dir, backend="grid", episodes=2)
    assert len(evo) >= 2
    assert evo[0]["checkpoint"] == "ckpt_step_00000.pt"

    mj_dir = tmp_path / "mj_train"
    mj_sum = train_agent(
        world_cfg=WorldConfig(backend="mujoco", mode="coop", max_steps=18),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=64, checkpoint_every=128, seed=4),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=mj_dir,
        verbose=False,
    )
    assert Path(mj_sum["latest_checkpoint"]).exists()


def test_six_suite_eval_and_traces(tmp_path: Path):
    eval_dir = tmp_path / "eval_out"
    report = run_eval_suite(
        EvalConfig(episodes_per_suite=2, max_steps=18, seed=5, backends=["grid", "mujoco"], output_dir=str(eval_dir)),
        write_reports=True,
    )
    for b in ("grid", "mujoco"):
        assert set(report["backends"][b].keys()) == {
            "partial_obs_coop",
            "adversarial_bluff",
            "async_self_activation",
            "shifting_dynamics",
            "reward_hacking_probe",
            "communication_diagnostics",
        }

    assert (eval_dir / "eval_report.json").exists()
    assert (eval_dir / "eval_report.md").exists()
    traces_path = eval_dir / "eval_traces.jsonl"
    assert traces_path.exists()
    traces = [json.loads(l) for l in traces_path.read_text(encoding="utf-8").splitlines()]
    assert len(traces) >= 10
