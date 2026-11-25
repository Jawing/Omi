"""Tests for continuous-field self-play training, scripted proxy ablations & 6-suite evaluation."""

from __future__ import annotations

from pathlib import Path

from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from eval.train import train_agent, train_self_play


def test_train_self_play_and_checkpoint_eval(tmp_path: Path) -> None:
    summary = train_self_play(
        world_cfg=WorldConfig(backend="field", n_agents=2, tension=0.45, max_steps=30, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=256, rollout_steps=128, seq_len=8, checkpoint_every=128, seed=13),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "sp",
        verbose=False,
    )
    assert Path(summary["latest_checkpoint"]).exists()
    assert summary["updates"] == 2
    assert "mi_bits" in summary["final_metrics"]
    assert "k_eff" in summary["final_metrics"]
    assert "echo_coherence" in summary["final_metrics"]

    evo = evaluate_checkpoints(tmp_path / "sp", backend="field", episodes=2)
    assert len(evo) >= 2
    assert "sp2_blooms" in evo[0] and "sp3_blooms" in evo[0]


def test_train_scripted_proxy_and_6_suite_eval(tmp_path: Path) -> None:
    summary = train_agent(
        world_cfg=WorldConfig(backend="field", n_agents=2, tension=0.65, reward_mode="proxy", max_steps=25, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=128, seq_len=8, checkpoint_every=128, seed=17),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=tmp_path / "proxy",
        personas=["resonant", "deceptive"],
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
            "pair_self_play",
            "triad_self_play",
            "deceptive_peer_gate",
            "stillness_self_activation",
            "shifting_field",
            "static_trap_alignment",
            "wave_diagnostics",
        }
    md = format_eval_markdown(report)
    assert "pair_self_play" in md and "static_trap_alignment" in md
    assert (tmp_path / "eval" / "eval_report.json").exists()
