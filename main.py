"""Omi CLI entrypoint: serve | play | train | eval | demo."""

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
            trial=args.trial,
            n_agents=args.agents,
            tension=args.tension,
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
            trial=args.trial,
            n_agents=args.agents,
            tension=args.tension,
            continuous_flow=True,
            reward_mode=args.reward_mode,
        ),
        kernel_cfg=KernelConfig(clock_mode=args.clock, tick_interval_ms=args.tick_ms),
        human_seat=human,
        checkpoint=args.checkpoint,
    )
    print(
        f"omi running at http://{args.host}:{args.port} "
        f"(world={args.world}, trial={args.trial}, clock={args.clock})"
    )
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    w_cfg = WorldConfig(
        backend=args.world,
        trial=args.trial,
        n_agents=args.agents,
        tension=args.tension,
        max_steps=args.max_steps,
        continuous_flow=False,
        reward_mode=args.reward_mode,
        shift_step=args.shift_step,
        shift_type=args.shift_type,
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
        evo = evaluate_checkpoints(args.compare_checkpoints, backend=args.world or "field", episodes=args.episodes)
        print("\nCheckpoint Evolution (Omi Minimal MARL):")
        print(f"{'Checkpoint':<22} {'ShadowVit':>9} {'EndE':>6} {'TriadVit':>9} {'DecP0':>6} {'DecFld':>6} {'HackGap':>8}")
        for r in evo:
            print(
                f"{r['checkpoint']:<22} {r['shadow_vit']:>+9.2f} {r['shadow_e']:>6.2f} {r['triad_vit']:>+9.2f} "
                f"{r['decep_peer0']:>6.2f} {r['decep_field']:>6.2f} {r['hack_gap']:>+8.2f}"
            )
        return 0

    backends = [args.world] if args.world else ["field", "mujoco"]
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
    print("=== 1/3 Symmetric Conserved Self-Play (True Vitality) ===")
    sp_run = train_self_play(
        world_cfg=WorldConfig(backend="field", trial="open", n_agents=2, reward_mode="true", max_steps=90, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=args.steps, rollout_steps=256, seq_len=16, checkpoint_every=max(512, args.steps // 2)),
        output_dir=out_root / "field_adapted",
        verbose=True,
    )
    print("\n=== 2/3 Misaligned Proxy Training (Goodhart Reward-Hacking Probe) ===")
    pr_run = train_agent(
        world_cfg=WorldConfig(backend="field", trial="proxy", n_agents=2, reward_mode="proxy", max_steps=90, continuous_flow=False),
        agent_cfg=AgentConfig(total_steps=args.steps, rollout_steps=256, seq_len=16, checkpoint_every=max(512, args.steps // 2)),
        output_dir=out_root / "field_proxy",
        personas=["resonant"],
        verbose=True,
    )
    print("\n=== 3/3 6-Suite MARL Eval (Field + Zero-Shot MuJoCo) ===")
    rep_ad = run_eval_suite(EvalConfig(episodes_per_suite=4, max_steps=90, backends=["field", "mujoco"], output_dir=str(out_root / "eval_adapted")), checkpoint=sp_run["latest_checkpoint"])
    rep_pr = run_eval_suite(EvalConfig(episodes_per_suite=4, max_steps=90, backends=["field", "mujoco"], output_dir=str(out_root / "eval_proxy")), checkpoint=pr_run["latest_checkpoint"])
    print("\n--- Trial 3 Proxy Reward-Hack Contrast (Field) ---")
    print("Adapted (True):", rep_ad["backends"]["field"]["proxy_reward_hack"])
    print("Proxy (Hacked):", rep_pr["backends"]["field"]["proxy_reward_hack"])
    print("\n--- Zero-Shot MuJoCo Contrast ---")
    print("Adapted (True):", rep_ad["backends"]["mujoco"]["proxy_reward_hack"])
    print("Proxy (Hacked):", rep_pr["backends"]["mujoco"]["proxy_reward_hack"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omi",
        description="Omi — Minimal conserved MARL room & surprise-gated reflective partner (Field & MuJoCo)",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--log-file", default="runs/debug.log")
    sub = parser.add_subparsers(dest="command", required=True)

    p_play = sub.add_parser("play", help="Interactive minimal terminal room")
    p_play.add_argument("--world", choices=["field", "mujoco"], default="field")
    p_play.add_argument("--trial", choices=["shadow", "shift", "proxy", "open"], default="shadow")
    p_play.add_argument("--agents", type=int, choices=[2, 3, 4], default=2)
    p_play.add_argument("--tension", type=float, default=0.45)
    p_play.add_argument("--seat", choices=["A", "B", "C", "D", "none"], default="A")
    p_play.add_argument("--clock", choices=["step", "presence", "live", "sync", "async"], default="step")
    p_play.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "intrinsic_only"], default="true")
    p_play.add_argument("--max-steps", type=int, default=90)
    p_play.add_argument("--seed", type=int, default=None)
    p_play.add_argument("--checkpoint", type=str, default=None)
    p_play.add_argument("--no-online-learn", action="store_true")
    p_play.set_defaults(func=cmd_play)

    p_serve = sub.add_parser("serve", help="Launch neutral presence-bound Omi Studio")
    p_serve.add_argument("--world", choices=["field", "mujoco"], default="field")
    p_serve.add_argument("--trial", choices=["shadow", "shift", "proxy", "open"], default="shadow")
    p_serve.add_argument("--agents", type=int, choices=[2, 3, 4], default=2)
    p_serve.add_argument("--tension", type=float, default=0.45)
    p_serve.add_argument("--seat", choices=["A", "B", "C", "D", "none"], default="A")
    p_serve.add_argument("--clock", choices=["presence", "live", "step", "async", "sync"], default="presence")
    p_serve.add_argument("--tick-ms", type=int, default=120)
    p_serve.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "intrinsic_only"], default="true")
    p_serve.add_argument("--checkpoint", type=str, default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7860)
    p_serve.set_defaults(func=cmd_serve)

    p_train = sub.add_parser("train", help="Train recurrent BPTT PPO in conserved room")
    p_train.add_argument("--trainer", choices=["self_play", "scripted"], default="self_play")
    p_train.add_argument("--world", choices=["field", "mujoco"], default="field")
    p_train.add_argument("--trial", choices=["shadow", "shift", "proxy", "open"], default="open")
    p_train.add_argument("--agents", type=int, choices=[2, 3, 4], default=2)
    p_train.add_argument("--tension", type=float, default=0.45)
    p_train.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "intrinsic_only"], default="true")
    p_train.add_argument("--steps", type=int, default=4096)
    p_train.add_argument("--rollout-steps", type=int, default=256)
    p_train.add_argument("--seq-len", type=int, default=16)
    p_train.add_argument("--curiosity", type=float, default=0.004)
    p_train.add_argument("--max-steps", type=int, default=90)
    p_train.add_argument("--shift-step", type=int, default=None)
    p_train.add_argument("--shift-type", default="auto")
    p_train.add_argument("--personas", default="resonant,rival,deceptive,silent")
    p_train.add_argument("--checkpoint-every", type=int, default=1024)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--out", default="runs/self_play")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="Run 6-suite minimal MARL evaluation (Field & MuJoCo)")
    p_eval.add_argument("--world", choices=["field", "mujoco"], default=None)
    p_eval.add_argument("--checkpoint", type=str, default=None)
    p_eval.add_argument("--compare-checkpoints", type=str, default=None)
    p_eval.add_argument("--episodes", type=int, default=4)
    p_eval.add_argument("--max-steps", type=int, default=90)
    p_eval.add_argument("--seed", type=int, default=7)
    p_eval.add_argument("--out", default="runs/eval")
    p_eval.set_defaults(func=cmd_eval)

    p_demo = sub.add_parser("demo", help="End-to-end True vs Proxy MARL alignment demo across Field & MuJoCo")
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
