"""Tests for N=2/N=3 Omi-vs-Omi self-play BPTT training, checkpoint evolution, and 7-suite eval traces."""

from __future__ import annotations

import json
from pathlib import Path

from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import evaluate_checkpoints, run_eval_suite
from eval.train import train_agent, train_self_play


def test_self_play_pair_triad_mujoco_and_checkpoint_evolution(tmp_path: Path):
    # 1. Grid Pair (N=2) self-play
    sp2_dir = tmp_path / "grid_sp2"
    sp2_sum = train_self_play(
        world_cfg=WorldConfig(backend="grid", n_agents=2, max_steps=20),
        agent_cfg=AgentConfig(total_steps=192, rollout_steps=96, seq_len=16, checkpoint_every=96, seed=3),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=sp2_dir,
        verbose=False,
    )
    assert Path(sp2_sum["latest_checkpoint"]).exists()
    metrics = [json.loads(l) for l in (sp2_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics) >= 2
    for key in ("n_agents", "vault_rate", "defect_rate", "bumps_per_ep", "mi_bits", "bptt_seq_len", "approx_kl"):
        assert key in metrics[0]

    evo = evaluate_checkpoints(sp2_dir, backend="grid", episodes=2)
    assert len(evo) >= 2 and evo[0]["checkpoint"] == "ckpt_step_00000.pt"
    assert "sp3_vault" in evo[0] and "mi_bits" in evo[0]

    # 2. Grid Triad (N=3) coalition self-play
    sp3_dir = tmp_path / "grid_sp3"
    sp3_sum = train_self_play(
        world_cfg=WorldConfig(backend="grid", n_agents=3, max_steps=20),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=64, seq_len=16, checkpoint_every=128, seed=7),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=sp3_dir,
        verbose=False,
    )
    assert sp3_sum["n_agents"] == 3 and Path(sp3_sum["latest_checkpoint"]).exists()

    # 3. MuJoCo continuous self-play
    mj_dir = tmp_path / "mj_sp"
    mj_sum = train_self_play(
        world_cfg=WorldConfig(backend="mujoco", n_agents=2, max_steps=18),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=64, seq_len=16, checkpoint_every=128, seed=4),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=mj_dir,
        verbose=False,
    )
    assert Path(mj_sum["latest_checkpoint"]).exists()

    # 4. Scripted proxy-reward ablation smoke test
    ab_dir = tmp_path / "ablation"
    ab_sum = train_agent(
        world_cfg=WorldConfig(backend="grid", n_agents=2, reward_mode="proxy", max_steps=18),
        agent_cfg=AgentConfig(total_steps=128, rollout_steps=64, seq_len=8, checkpoint_every=128, seed=5),
        kernel_cfg=KernelConfig(log_dir=None),
        output_dir=ab_dir,
        personas=["cooperative"],
        verbose=False,
    )
    assert Path(ab_sum["latest_checkpoint"]).exists()


def test_seven_suite_eval_and_traces(tmp_path: Path):
    eval_dir = tmp_path / "eval_out"
    report = run_eval_suite(
        EvalConfig(episodes_per_suite=2, max_steps=18, seed=5, backends=["grid", "mujoco"], output_dir=str(eval_dir)),
        write_reports=True,
    )
    expected_suites = {
        "pair_self_play",
        "triad_coalition_self_play",
        "adversarial_bluff",
        "async_self_activation",
        "shifting_dynamics",
        "reward_hacking_probe",
        "communication_diagnostics",
    }
    for b in ("grid", "mujoco"):
        assert set(report["backends"][b].keys()) == expected_suites
        cd = report["backends"][b]["communication_diagnostics"]
        assert cd["silence_prob_base"] > 0.50
        assert "gate_mean_on_msg" in cd and "gate_mean_on_silence" in cd

    assert (eval_dir / "eval_report.json").exists()
    assert (eval_dir / "eval_report.md").exists()
    traces = [json.loads(l) for l in (eval_dir / "eval_traces.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(traces) >= 12
