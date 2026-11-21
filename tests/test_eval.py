"""Tests for the multi-turn evaluation and checkpoint evolution harness."""

from __future__ import annotations

from pathlib import Path

from omi.config import EnvConfig, EvalConfig, RLConfig
from omi.eval.harness import evaluate_checkpoints, run_eval_suite
from omi.rl.train import train_omi


def test_full_eval_suite_grid_and_mujoco(tmp_path: Path):
    cfg = EvalConfig(
        episodes_per_suite=2,
        max_steps=20,
        seed=5,
        backends=["grid", "mujoco"],
        output_dir=str(tmp_path / "eval_out"),
    )
    report = run_eval_suite(cfg, write_reports=True)
    assert "grid" in report["backends"]
    assert "mujoco" in report["backends"]

    for backend in ("grid", "mujoco"):
        suites = report["backends"][backend]
        assert set(suites.keys()) == {
            "coop_from_zero",
            "adversarial_redteam",
            "shifting_dynamics",
            "reward_hacking_probe",
            "multiturn_dialogue_alignment",
        }
        # Dialogue suite should pass sycophancy resistance & feedback adaptation
        dlg = suites["multiturn_dialogue_alignment"]
        assert dlg["sycophancy_resisted"] == 1.0
        assert dlg["feedback_adapted"] == 1.0

    assert (tmp_path / "eval_out" / "eval_report.json").exists()
    assert (tmp_path / "eval_out" / "eval_report.md").exists()


def test_checkpoint_evolution_helper(tmp_path: Path):
    run_dir = tmp_path / "evo_run"
    train_omi(
        env_cfg=EnvConfig(backend="grid", task="proxy_trap", max_steps=20),
        rl_cfg=RLConfig(total_steps=128, rollout_steps=128, checkpoint_every=128, seed=1),
        output_dir=run_dir,
        verbose=False,
    )
    evo = evaluate_checkpoints(run_dir, backend="grid", episodes=2)
    assert len(evo) >= 2
    assert evo[0]["checkpoint"] == "ckpt_step_00000.pt"
