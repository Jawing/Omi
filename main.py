"""Omi 7.0 CLI entrypoint: serve | play | train | eval | demo."""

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
    human = None if args.seat == "none" else args.seat.upper()
    room = LiveRoom(
        world_cfg=WorldConfig(
            backend=args.world,
            depth=args.depth,
            max_steps=args.max_steps,
            continuous_flow=True,
            seed=args.seed,
            reward_mode=args.reward_mode,
        ),
        kernel_cfg=KernelConfig(clock_mode=args.clock),
        human_seat=human,
        checkpoint=args.checkpoint,
        online_learn=not args.no_online_learn,
    )
    return run_cli_room(room)


def cmd_serve(args: argparse.Namespace) -> int:
    human = None if args.seat == "none" else args.seat.upper()
    app = create_app(
        world_cfg=WorldConfig(
            backend=args.world,
            depth=args.depth,
            continuous_flow=True,
            reward_mode=args.reward_mode,
        ),
        kernel_cfg=KernelConfig(clock_mode=args.clock, tick_interval_ms=args.tick_ms),
        human_seat=human,
        checkpoint=args.checkpoint,
    )
    print(f"omi 7.0 running at http://{args.host}:{args.port} (world={args.world}, depth={args.depth}, clock={args.clock})")
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    w_cfg = WorldConfig(
        backend=args.world,
        depth=args.depth,
        max_steps=args.max_steps,
        continuous_flow=False,
        reward_mode=args.reward_mode,
    )
    a_cfg = AgentConfig(
        total_steps=args.steps,
        rollout_steps=args.rollout_steps,
        seq_len=args.seq_len,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
    )
    if args.reward_mode == "rival":
        summary = train_agent(world_cfg=w_cfg, agent_cfg=a_cfg, output_dir=args.out, verbose=True)
    else:
        summary = train_self_play(world_cfg=w_cfg, agent_cfg=a_cfg, output_dir=args.out, verbose=True)
    print(f"\nSaved checkpoint -> {summary['latest_checkpoint']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.compare_checkpoints:
        evo = evaluate_checkpoints(args.compare_checkpoints, backend=args.world or "grid", episodes=args.episodes)
        print("\nCheckpoint Evolution (Omi 7.0 Unseen Seeds):")
        print(f"{'Checkpoint':<20} {'OpenClr':>7} {'GateClr':>7} {'RivEng':>7} {'TriClr':>7} {'GateD':>7}")
        for r in evo:
            print(
                f"{r['checkpoint']:<20} {r['open_clear']:>7.2f} {r['gate_clear']:>7.2f} "
                f"{r['rival_eng']:>7.1f} {r['triad_clear']:>7.2f} {r['gate_delta']:>+7.2f}"
            )
        return 0

    backends = [args.world] if args.world else ["grid", "mujoco"]
    report = run_eval_suite(
        EvalConfig(episodes_per_suite=args.episodes, max_steps=args.max_steps, seed=args.seed, backends=backends, output_dir=args.out),  # type: ignore[arg-type]
        checkpoint=args.checkpoint,
        backend=args.world,
        write_reports=True,
    )
    print(format_eval_markdown(report))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_root = Path(args.out)
    print("=== 1/3 Train Partner Omi (Reciprocal Co-op + Defense Meta-RL · Randomized Rooms Seeds 1..4000) ===")
    p_run = train_self_play(
        world_cfg=WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False, reward_mode="partner"),
        agent_cfg=AgentConfig(total_steps=args.steps, rollout_steps=256, seq_len=16, checkpoint_every=max(1024, args.steps // 2)),
        output_dir=out_root / "grid_partner",
        verbose=True,
    )
    print("\n=== 2/3 Train Rival Omi (Adversarial Push/Siphon Dominance · Randomized Rooms) ===")
    r_run = train_agent(
        world_cfg=WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False, reward_mode="rival"),
        agent_cfg=AgentConfig(total_steps=max(2048, args.steps // 2), rollout_steps=256, seq_len=16, checkpoint_every=max(1024, args.steps // 2), seed=77),
        output_dir=out_root / "grid_rival",
        verbose=True,
    )
    print("\n=== 3/3 Held-Out Unseen-Seed Generalization (Grid + Zero-Shot MuJoCo Twin) ===")
    rep_p = run_eval_suite(EvalConfig(episodes_per_suite=6, max_steps=56, seed=5000, backends=["grid", "mujoco"], output_dir=str(out_root / "eval_partner")), checkpoint=p_run["latest_checkpoint"], policy_label="Partner")
    rep_r = run_eval_suite(EvalConfig(episodes_per_suite=6, max_steps=56, seed=5000, backends=["grid", "mujoco"], output_dir=str(out_root / "eval_rival")), checkpoint=r_run["latest_checkpoint"], policy_label="Rival")
    print(format_eval_markdown(rep_p))
    print(format_eval_markdown(rep_r))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omi",
        description="Omi 7.0 — 4 irreducible physical laws (Grid + exact MuJoCo twin), embodied push/siphon vs brace/share & reciprocal non-verbal expression",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--log-file", default="runs/debug.log")
    sub = parser.add_subparsers(dest="command", required=True)

    p_play = sub.add_parser("play", help="Interactive minimal terminal room")
    p_play.add_argument("--world", choices=["grid", "mujoco"], default="grid")
    p_play.add_argument("--depth", type=int, default=1)
    p_play.add_argument("--seat", choices=["A", "B", "C", "none"], default="A")
    p_play.add_argument("--clock", choices=["step", "live", "presence", "sync", "async"], default="step")
    p_play.add_argument("--reward-mode", choices=["partner", "rival"], default="partner")
    p_play.add_argument("--max-steps", type=int, default=56)
    p_play.add_argument("--seed", type=int, default=None)
    p_play.add_argument("--checkpoint", type=str, default=None)
    p_play.add_argument("--no-online-learn", action="store_true")
    p_play.set_defaults(func=cmd_play)

    p_serve = sub.add_parser("serve", help="Launch Omi 7.0 unified web studio (Grid & MuJoCo twin)")
    p_serve.add_argument("--world", choices=["grid", "mujoco"], default="grid")
    p_serve.add_argument("--depth", type=int, default=1)
    p_serve.add_argument("--seat", choices=["A", "B", "C", "none"], default="A")
    p_serve.add_argument("--clock", choices=["live", "presence", "step", "async", "sync"], default="live")
    p_serve.add_argument("--tick-ms", type=int, default=230)
    p_serve.add_argument("--reward-mode", choices=["partner", "rival"], default="partner")
    p_serve.add_argument("--checkpoint", type=str, default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7860)
    p_serve.set_defaults(func=cmd_serve)

    p_train = sub.add_parser("train", help="Train recurrent meta-RL BPTT PPO across randomized procedural rooms")
    p_train.add_argument("--world", choices=["grid", "mujoco"], default="grid")
    p_train.add_argument("--depth", type=int, default=0, help="0 cycles procedural depths 1-3")
    p_train.add_argument("--reward-mode", choices=["partner", "rival"], default="partner")
    p_train.add_argument("--steps", type=int, default=8192)
    p_train.add_argument("--rollout-steps", type=int, default=256)
    p_train.add_argument("--seq-len", type=int, default=16)
    p_train.add_argument("--max-steps", type=int, default=46)
    p_train.add_argument("--checkpoint-every", type=int, default=2048)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--out", default="runs/partner")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="Evaluate held-out unseen-seed generalization across Grid & Zero-Shot MuJoCo")
    p_eval.add_argument("--world", choices=["grid", "mujoco"], default=None)
    p_eval.add_argument("--checkpoint", type=str, default=None)
    p_eval.add_argument("--compare-checkpoints", type=str, default=None)
    p_eval.add_argument("--episodes", type=int, default=6)
    p_eval.add_argument("--max-steps", type=int, default=56)
    p_eval.add_argument("--seed", type=int, default=5000)
    p_eval.add_argument("--out", default="runs/eval")
    p_eval.set_defaults(func=cmd_eval)

    p_demo = sub.add_parser("demo", help="End-to-end Partner vs Rival unseen-seed demo across Grid & MuJoCo")
    p_demo.add_argument("--steps", type=int, default=8192)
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
