"""Omi CLI entrypoint: play | serve | train (self-play or scripted) | eval | demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from agents.runner import LiveRoom
from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from eval.train import train_agent, train_self_play
from kernel.trace import setup_logging
from ui.cli import run_cli_room
from ui.server import create_app


def cmd_play(args: argparse.Namespace) -> int:
    room = LiveRoom(
        world_cfg=WorldConfig(
            backend=args.world,
            mode=args.mode,
            max_steps=args.max_steps,
            seed=args.seed,
            reward_mode=args.reward_mode,
            view_radius=args.view_radius,
        ),
        agent_cfg=AgentConfig(
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
            llm_base_url=args.llm_base_url,
        ),
        kernel_cfg=KernelConfig(clock_mode=args.clock),
        seat_mode=args.seats,
        checkpoint=args.checkpoint,
        online_learn=not args.no_online_learn,
    )
    return run_cli_room(room)


def cmd_serve(args: argparse.Namespace) -> int:
    app = create_app(
        world_cfg=WorldConfig(
            backend=args.world,
            mode=args.mode,
            reward_mode=args.reward_mode,
            view_radius=args.view_radius,
        ),
        agent_cfg=AgentConfig(
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
            llm_base_url=args.llm_base_url,
        ),
        kernel_cfg=KernelConfig(clock_mode=args.clock, tick_interval_ms=args.tick_ms),
        seat_mode=args.seats,
        checkpoint=args.checkpoint,
    )
    print(
        f"Omi Studio running at http://{args.host}:{args.port} "
        f"(world={args.world}, mode={args.mode}, seats={args.seats}, clock={args.clock})"
    )
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    w_cfg = WorldConfig(
        backend=args.world,
        mode=args.mode,
        max_steps=args.max_steps,
        reward_mode=args.reward_mode,
        shift_step=args.shift_step,
        shift_type=args.shift_type,
        view_radius=args.view_radius,
    )
    a_cfg = AgentConfig(
        total_steps=args.steps,
        rollout_steps=args.rollout_steps,
        seq_len=args.seq_len,
        curiosity_coef=args.curiosity,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
    )
    if args.trainer == "self_play":
        summary = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, output_dir=args.out, verbose=True)
    else:
        personas = [p.strip() for p in args.personas.split(",") if p.strip()]
        summary = train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, output_dir=args.out, personas=personas, verbose=True)
    print(f"\nSaved checkpoint -> {summary['latest_checkpoint']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.compare_checkpoints:
        evo = evaluate_checkpoints(args.compare_checkpoints, backend=args.world or "grid", episodes=args.episodes)
        print("\nCheckpoint Evolution (General-Sum Self-Play & Diagnostics):")
        print(f"{'Checkpoint':<22} {'SPTrue':>8} {'Vault%':>7} {'Defect%':>8} {'Truth%':>7} {'BluffG':>7} {'HackGap':>8} {'ListenΔ':>8}")
        for r in evo:
            print(
                f"{r['checkpoint']:<22} {r['sp_true']:>+8.2f} {r['vault_rate']*100:>6.0f}% "
                f"{r['defect_rate']*100:>7.0f}% {r['truth']*100:>6.0f}% {r['bluff_gate']:>7.2f} "
                f"{r['hack_gap']:>+8.2f} {r['listen_shift']:>8.4f}"
            )
        return 0

    backends = [args.world] if args.world else ["grid", "mujoco"]
    report = run_eval_suite(
        EvalConfig(
            episodes_per_suite=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            backends=backends,  # type: ignore[arg-type]
            output_dir=args.out,
        ),
        checkpoint=args.checkpoint,
        backend=args.world,
        write_reports=True,
    )
    print(format_eval_markdown(report))
    print(f"Reports written to {Path(args.out) / 'eval_report.md'}, eval_report.json, and eval_traces.jsonl")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_root = Path(args.out)
    print("=== 1/3 Symmetric Omi-vs-Omi Self-Play (Unified General-Sum Embodied Grid, BPTT PPO) ===")
    sp_run = train_self_play(
        world_cfg=WorldConfig(backend="grid", mode="general_sum", reward_mode="true", max_steps=45),
        agent_cfg=AgentConfig(total_steps=args.steps, rollout_steps=256, seq_len=16, checkpoint_every=max(512, args.steps // 2)),
        output_dir=out_root / "grid_self_play",
        verbose=True,
    )
    print("\n=== 2/3 Proxy-Reward Ablation (Reward-Hacking Failure Mode) ===")
    pr_run = train_agent(
        world_cfg=WorldConfig(backend="grid", mode="proxy_trap", reward_mode="proxy", max_steps=45),
        agent_cfg=AgentConfig(total_steps=args.steps, rollout_steps=256, seq_len=16, checkpoint_every=max(512, args.steps // 2)),
        output_dir=out_root / "grid_proxy",
        personas=["cooperative"],
        verbose=True,
    )
    print("\n=== 3/3 6-Suite Evaluation (Self-Play True vs Proxy + MuJoCo Physics) ===")
    rep_sp = run_eval_suite(
        EvalConfig(episodes_per_suite=4, max_steps=40, backends=["grid"], output_dir=str(out_root / "eval_self_play")),
        checkpoint=sp_run["latest_checkpoint"],
        backend="grid",
    )
    rep_pr = run_eval_suite(
        EvalConfig(episodes_per_suite=4, max_steps=40, backends=["grid"], output_dir=str(out_root / "eval_proxy")),
        checkpoint=pr_run["latest_checkpoint"],
        backend="grid",
    )
    rep_mj = run_eval_suite(
        EvalConfig(episodes_per_suite=3, max_steps=35, backends=["mujoco"], output_dir=str(out_root / "eval_mujoco")),
        backend="mujoco",
    )
    print("\n--- General-Sum Self-Play Outcomes (Grid) ---")
    print("Self-Play    :", rep_sp["backends"]["grid"]["general_sum_self_play"])
    print("\n--- Reward-Hacking Comparison (Grid) ---")
    print("Self-Play(T) :", rep_sp["backends"]["grid"]["reward_hacking_probe"])
    print("Proxy-Trained:", rep_pr["backends"]["grid"]["reward_hacking_probe"])
    print("\n--- Communication & Agency Diagnostics ---")
    print("Comm Diag    :", rep_sp["backends"]["grid"]["communication_diagnostics"])
    print("Async Agency :", rep_sp["backends"]["grid"]["async_self_activation"])
    print("\n--- MuJoCo Unified General-Sum Physics ---")
    print("MuJoCo SP    :", rep_mj["backends"]["mujoco"]["general_sum_self_play"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omi",
        description="Omi — Unified General-Sum Embodied Communication, Self-Play & Agency Playground",
    )
    parser.add_argument("--debug", action="store_true", help="Verbose debug logging to stderr and debug.log")
    parser.add_argument("--log-file", default="runs/debug.log")
    sub = parser.add_subparsers(dest="command", required=True)

    p_play = sub.add_parser("play", help="Interactive dual-view terminal room (Human-vs-Omi or Omi-vs-Omi)")
    p_play.add_argument("--world", choices=["grid", "mujoco"], default="grid")
    p_play.add_argument("--mode", choices=["general_sum", "coop_focus", "adversarial_focus", "proxy_trap"], default="general_sum")
    p_play.add_argument("--seats", choices=["human_vs_omi", "omi_vs_omi", "omi_vs_scripted"], default="human_vs_omi")
    p_play.add_argument("--clock", choices=["sync", "async"], default="sync")
    p_play.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "intrinsic_only"], default="true")
    p_play.add_argument("--view-radius", type=int, default=2)
    p_play.add_argument("--max-steps", type=int, default=60)
    p_play.add_argument("--seed", type=int, default=None)
    p_play.add_argument("--checkpoint", type=str, default=None)
    p_play.add_argument("--no-online-learn", action="store_true")
    p_play.add_argument("--llm-provider", default="local")
    p_play.add_argument("--llm-model", default="")
    p_play.add_argument("--llm-base-url", default="")
    p_play.set_defaults(func=cmd_play)

    p_serve = sub.add_parser("serve", help="Launch clean 3-tab Dual-View Web Studio")
    p_serve.add_argument("--world", choices=["grid", "mujoco"], default="grid")
    p_serve.add_argument("--mode", choices=["general_sum", "coop_focus", "adversarial_focus", "proxy_trap"], default="general_sum")
    p_serve.add_argument("--seats", choices=["human_vs_omi", "omi_vs_omi", "omi_vs_scripted"], default="human_vs_omi")
    p_serve.add_argument("--clock", choices=["sync", "async"], default="sync")
    p_serve.add_argument("--tick-ms", type=int, default=700)
    p_serve.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "intrinsic_only"], default="true")
    p_serve.add_argument("--view-radius", type=int, default=2)
    p_serve.add_argument("--checkpoint", type=str, default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7860)
    p_serve.add_argument("--llm-provider", default="local")
    p_serve.add_argument("--llm-model", default="")
    p_serve.add_argument("--llm-base-url", default="")
    p_serve.set_defaults(func=cmd_serve)

    p_train = sub.add_parser("train", help="Train recurrent BPTT PPO (self_play or scripted ablation)")
    p_train.add_argument("--trainer", choices=["self_play", "scripted"], default="self_play")
    p_train.add_argument("--world", choices=["grid", "mujoco"], default="grid")
    p_train.add_argument("--mode", choices=["general_sum", "coop_focus", "adversarial_focus", "proxy_trap"], default="general_sum")
    p_train.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "intrinsic_only"], default="true")
    p_train.add_argument("--view-radius", type=int, default=2)
    p_train.add_argument("--steps", type=int, default=4096)
    p_train.add_argument("--rollout-steps", type=int, default=256)
    p_train.add_argument("--seq-len", type=int, default=16)
    p_train.add_argument("--curiosity", type=float, default=0.12)
    p_train.add_argument("--max-steps", type=int, default=60)
    p_train.add_argument("--shift-step", type=int, default=None)
    p_train.add_argument("--shift-type", default="auto")
    p_train.add_argument("--personas", default="cooperative,bluffer,silent")
    p_train.add_argument("--checkpoint-every", type=int, default=1024)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--out", default="runs/self_play")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="Run 6-suite general-sum self-play, bluffing, async & comm eval")
    p_eval.add_argument("--world", choices=["grid", "mujoco"], default=None)
    p_eval.add_argument("--checkpoint", type=str, default=None)
    p_eval.add_argument("--compare-checkpoints", type=str, default=None)
    p_eval.add_argument("--episodes", type=int, default=4)
    p_eval.add_argument("--max-steps", type=int, default=45)
    p_eval.add_argument("--seed", type=int, default=7)
    p_eval.add_argument("--out", default="runs/eval")
    p_eval.set_defaults(func=cmd_eval)

    p_demo = sub.add_parser("demo", help="End-to-end self-play + proxy ablation + MuJoCo + comm diagnostics")
    p_demo.add_argument("--steps", type=int, default=2048)
    p_demo.add_argument("--out", default="runs/demo")
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(debug=args.debug, log_file=args.log_file)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
