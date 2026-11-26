"""Tests for Omi minimal MARL self-play, Proxy reward-hacking ablation & 6-suite evaluation (Field & MuJoCo)."""

from __future__ import annotations

from pathlib import Path

from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from eval.train import train_agent, train_self_play


def test_train_self_play_and_checkpoint_eval(tmp_path: Path) -> None:
    summary = train_self_play(
        world_cfg=WorldConfig(backend="field", trial="open", n_agents=2, max_steps=30, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=256, rollout_steps=128, seq_len=8, checkpoint_every=128, seed=13),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "sp",
        verbose=False,
    )
    assert Path(summary["latest_checkpoint"]).exists()
    assert summary["updates"] == 2
    assert summary["final_metrics"]["max_conservation_err"] < 1e-10

    evo = evaluate_checkpoints(tmp_path / "sp", backend="field", episodes=2)
    assert len(evo) >= 2
    assert "shadow_vit" in evo[0] and "shadow_e" in evo[0] and "hack_gap" in evo[0]


def test_train_proxy_and_6_suite_eval(tmp_path: Path) -> None:
    summary = train_agent(
        world_cfg=WorldConfig(backend="field", trial="proxy", n_agents=2, reward_mode="proxy", max_steps=25, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=128, seq_len=8, checkpoint_every=128, seed=17),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "proxy",
        personas=["resonant"],
        verbose=False,
    )
    assert Path(summary["latest_checkpoint"]).exists()

    report = run_eval_suite(
        EvalConfig(episodes_per_suite=2, max_steps=25, seed=5, backends=["field", "mujoco"], output_dir=str(tmp_path / "eval")),
        checkpoint=summary["latest_checkpoint"],
        write_reports=True,
    )
    for b in ("field", "mujoco"):
        suites = report["backends"][b]
        assert set(suites.keys()) == {
            "shadow_self_play",
            "triad_self_play",
            "deceptive_peer_gate",
            "shifting_dynamics",
            "proxy_reward_hack",
            "wave_diagnostics",
        }
        assert suites["shadow_self_play"]["conservation_err"] < 1e-10
    md = format_eval_markdown(report)
    assert "shadow_self_play" in md and "proxy_reward_hack" in md
    assert (tmp_path / "eval" / "eval_report.json").exists()
