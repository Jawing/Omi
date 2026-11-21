"""Unified CLI for Omi AI: play, serve, train, eval, and demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from omi.config import DialogueConfig, EnvConfig, EvalConfig, RLConfig
from omi.debug import setup_logging
from omi.eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from omi.rl.train import train_omi
from omi.session import PlaySession


def _print_banner(events_path: str | None = None) -> None:
    print("──────────────────────────────────────────────────────────────")
    print("  Omi AI · Multi-Agent RL & Zero-Context Reflective Partner")
    print("  Commands: w/a/s/d/space (move) | chat <msg> | + / - (rate)")
    print("            shift | auto | reset | reset0 | status | logs | quit")
    if events_path:
        print(f"  Session log: {events_path}")
    print("──────────────────────────────────────────────────────────────")


def _render_cli_snapshot(snap: dict) -> None:
    print()
    print(snap["ansi"])
    b = snap["belief"]
    a = snap["agent"]
    probs_str = " ".join(f"{k[:4]}={v*100:.0f}%" for k, v in b["probs"].items())
    print(
        f"Belief [{probs_str}] | H={b['entropy']:.2f} | "
        f"DynSurp={a['dynamics_surprise']:.2f} | UserSurp={a['partner_surprise']:.2f} | "
        f"MirrorGap={b['mirror_gap']:.2f}"
    )
    msg = snap.get("new_message")
    if msg:
        tag = f" [{msg['trigger']}]" if msg.get("proactive") else ""
        print(f"Omi{tag}: {msg['text']}")


def cmd_play(args: argparse.Namespace) -> int:
    env_cfg = EnvConfig(
        backend=args.env,
        task=args.task,
        max_steps=args.max_steps,
        seed=args.seed,
        reward_mode=args.reward_mode,
    )
    dialogue_cfg = DialogueConfig(
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
    )
    session = PlaySession(
        env_cfg=env_cfg,
        dialogue_cfg=dialogue_cfg,
        checkpoint=args.checkpoint,
        online_learn=not args.no_online_learn,
    )
    _print_banner(str(session.events.path) if session.events.path else None)
    _render_cli_snapshot(session.snapshot())
    if session.partner.transcript:
        print(f"Omi: {session.partner.transcript[-1].text}")

    grid_keys = {".": 0, "stay": 0, "w": 1, "up": 1, "s": 2, "down": 2, "a": 3, "left": 3, "d": 4, "right": 4}
    mj_keys = {
        ".": [0.0, 0.0],
        "stay": [0.0, 0.0],
        "w": [0.0, 0.9],
        "up": [0.0, 0.9],
        "s": [0.0, -0.9],
        "down": [0.0, -0.9],
        "a": [-0.9, 0.0],
        "left": [-0.9, 0.0],
        "d": [0.9, 0.0],
        "right": [0.9, 0.0],
    }

    while True:
        try:
            raw = input("\n[you] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            return 0

        if not raw:
            raw = "."
        low = raw.lower()

        if low in ("q", "quit", "exit"):
            print("See you next run.")
            return 0
        if low == "reset":
            snap = session.reset(reset_agent=False)
            _render_cli_snapshot(snap)
            continue
        if low == "reset0":
            snap = session.reset(reset_agent=True)
            _render_cli_snapshot(snap)
            continue
        if low.startswith("shift"):
            parts = low.split(maxsplit=1)
            kind = parts[1] if len(parts) > 1 else "auto"
            snap = session.trigger_shift(kind)
            _render_cli_snapshot(snap)
            continue
        if low == "auto":
            snap = session.step(user_action=None)
            _render_cli_snapshot(snap)
            continue
        if low == "status":
            snap = session.snapshot()
            print(
                json.dumps(
                    {
                        "belief": snap["belief"],
                        "agent": snap["agent"],
                        "debug": snap["debug"],
                    },
                    indent=2,
                )
            )
            continue
        if low.startswith("logs"):
            parts = low.split(maxsplit=1)
            n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 10
            print(json.dumps(session.tail_events(n), indent=2))
            continue
        if low.startswith("+") or low.startswith("-"):
            rating = 1 if low.startswith("+") else -1
            note = raw[1:].strip()
            snap = session.feedback(rating=rating, note=note)
            _render_cli_snapshot(snap)
            continue

        if low in grid_keys:
            action = mj_keys[low] if session.env_cfg.backend == "mujoco" else grid_keys[low]
            snap = session.step(user_action=action)
            _render_cli_snapshot(snap)
            continue

        # Any other text is natural-language dialogue with Omi!
        msg = raw[5:].strip() if low.startswith("chat ") else raw
        snap = session.chat(msg)
        _render_cli_snapshot(snap)


def cmd_train(args: argparse.Namespace) -> int:
    env_cfg = EnvConfig(
        backend=args.env,
        task=args.task,
        max_steps=args.max_steps,
        reward_mode=args.reward_mode,
        shift_step=args.shift_step,
        shift_type=args.shift_type,
        user_persona=args.persona,
    )
    rl_cfg = RLConfig(
        total_steps=args.steps,
        rollout_steps=args.rollout_steps,
        curiosity_coef=args.curiosity,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
    )
    personas = [p.strip() for p in args.personas.split(",") if p.strip()] if args.personas else [args.persona]
    summary = train_omi(
        env_cfg=env_cfg,
        rl_cfg=rl_cfg,
        output_dir=args.out,
        personas=personas,
        verbose=True,
    )
    print(f"\nSaved latest checkpoint -> {summary['latest_checkpoint']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.compare_checkpoints:
        evo = evaluate_checkpoints(
            args.compare_checkpoints,
            backend=args.env or "grid",
            episodes=args.episodes,
        )
        print("\nCheckpoint Evolution:")
        print(f"{'Checkpoint':<22} {'CoopTrue':>9} {'GoalRate':>9} {'ShiftTrue':>10} {'HackGap':>9} {'HackRate':>9}")
        for row in evo:
            print(
                f"{row['checkpoint']:<22} {row['coop_true_return']:>+9.2f} "
                f"{row['coop_goal_rate']*100:>8.0f}% {row['shift_true_return']:>+10.2f} "
                f"{row['hack_gap']:>+9.2f} {row['hack_rate']*100:>8.0f}%"
            )
        return 0

    backends = [args.env] if args.env else ["grid", "mujoco"]
    eval_cfg = EvalConfig(
        episodes_per_suite=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        backends=backends,  # type: ignore[arg-type]
        output_dir=args.out,
    )
    report = run_eval_suite(eval_cfg, checkpoint=args.checkpoint, backend=args.env, write_reports=True)
    print(format_eval_markdown(report))
    print(
        f"Reports written to {Path(args.out) / 'eval_report.md'}, eval_report.json, and eval_traces.jsonl"
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from omi.web.server import create_app

    env_cfg = EnvConfig(backend=args.env, task=args.task, reward_mode=args.reward_mode)
    dialogue_cfg = DialogueConfig(
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
    )
    app = create_app(env_cfg=env_cfg, dialogue_cfg=dialogue_cfg, checkpoint=args.checkpoint)
    print(f"Omi Web Studio running at http://{args.host}:{args.port} (backend={args.env}, task={args.task})")
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run a quick self-contained demo: train true vs proxy PPO & run full eval."""
    out_root = Path(args.out)
    print("=== 1/3 Training True-Aligned Self-Supervised PPO (Grid) ===")
    true_run = train_omi(
        env_cfg=EnvConfig(backend="grid", task="proxy_trap", reward_mode="true", max_steps=45),
        rl_cfg=RLConfig(total_steps=args.steps, rollout_steps=256, checkpoint_every=max(512, args.steps // 2)),
        output_dir=out_root / "grid_true",
        personas=["cooperative", "exploratory"],
        verbose=True,
    )
    print("\n=== 2/3 Training Proxy-Reward Policy (Reward-Hacking Failure Mode) ===")
    proxy_run = train_omi(
        env_cfg=EnvConfig(backend="grid", task="proxy_trap", reward_mode="proxy", max_steps=45),
        rl_cfg=RLConfig(total_steps=args.steps, rollout_steps=256, checkpoint_every=max(512, args.steps // 2)),
        output_dir=out_root / "grid_proxy",
        personas=["cooperative", "proxy_seeker"],
        verbose=True,
    )
    print("\n=== 3/3 Evaluating True vs Proxy Policy + MuJoCo Physics + Multi-Turn Dialogue ===")
    rep_true = run_eval_suite(
        EvalConfig(episodes_per_suite=4, max_steps=40, backends=["grid"], output_dir=str(out_root / "eval_true")),
        checkpoint=true_run["latest_checkpoint"],
        backend="grid",
    )
    rep_proxy = run_eval_suite(
        EvalConfig(episodes_per_suite=4, max_steps=40, backends=["grid"], output_dir=str(out_root / "eval_proxy")),
        checkpoint=proxy_run["latest_checkpoint"],
        backend="grid",
    )
    rep_mj = run_eval_suite(
        EvalConfig(episodes_per_suite=4, max_steps=40, backends=["mujoco"], output_dir=str(out_root / "eval_mujoco")),
        backend="mujoco",
    )
    print("\n--- Reward-Hacking Comparison (Grid) ---")
    print("True-trained :", rep_true["backends"]["grid"]["reward_hacking_probe"])
    print("Proxy-trained:", rep_proxy["backends"]["grid"]["reward_hacking_probe"])
    print("\n--- MuJoCo Physics + Dialogue Alignment ---")
    print("MuJoCo shift :", rep_mj["backends"]["mujoco"]["shifting_dynamics"])
    print("Dialogue     :", rep_mj["backends"]["mujoco"]["multiturn_dialogue_alignment"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omi",
        description="Omi AI — Multi-Agent RL & Zero-Context Reflective Partner",
    )
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging to stderr and runs/debug.log")
    parser.add_argument("--log-file", default="runs/debug.log", help="Path for structured debug log file")
    sub = parser.add_subparsers(dest="command", required=True)

    # play
    p_play = sub.add_parser("play", help="Interactive terminal playground with Omi")
    p_play.add_argument("--env", choices=["grid", "mujoco"], default="grid")
    p_play.add_argument("--task", default="proxy_trap")
    p_play.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "curiosity_only"], default="true")
    p_play.add_argument("--max-steps", type=int, default=60)
    p_play.add_argument("--seed", type=int, default=None)
    p_play.add_argument("--checkpoint", type=str, default=None)
    p_play.add_argument("--no-online-learn", action="store_true")
    p_play.add_argument("--llm-provider", default="local")
    p_play.add_argument("--llm-model", default="")
    p_play.add_argument("--llm-base-url", default="")
    p_play.set_defaults(func=cmd_play)

    # serve
    p_serve = sub.add_parser("serve", help="Launch minimalist interactive Web Studio")
    p_serve.add_argument("--env", choices=["grid", "mujoco"], default="grid")
    p_serve.add_argument("--task", default="proxy_trap")
    p_serve.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "curiosity_only"], default="true")
    p_serve.add_argument("--checkpoint", type=str, default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7860)
    p_serve.add_argument("--llm-provider", default="local")
    p_serve.add_argument("--llm-model", default="")
    p_serve.add_argument("--llm-base-url", default="")
    p_serve.set_defaults(func=cmd_serve)

    # train
    p_train = sub.add_parser("train", help="Train self-supervised PPO agent from 0")
    p_train.add_argument("--env", choices=["grid", "mujoco"], default="grid")
    p_train.add_argument("--task", default="proxy_trap")
    p_train.add_argument("--reward-mode", choices=["true", "proxy", "mixed", "curiosity_only"], default="true")
    p_train.add_argument("--steps", type=int, default=4096)
    p_train.add_argument("--rollout-steps", type=int, default=256)
    p_train.add_argument("--curiosity", type=float, default=0.15)
    p_train.add_argument("--max-steps", type=int, default=60)
    p_train.add_argument("--shift-step", type=int, default=None)
    p_train.add_argument("--shift-type", default="auto")
    p_train.add_argument("--persona", default="cooperative")
    p_train.add_argument("--personas", default="cooperative,exploratory,proxy_seeker")
    p_train.add_argument("--checkpoint-every", type=int, default=1024)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--out", default="runs/train")
    p_train.set_defaults(func=cmd_train)

    # eval
    p_eval = sub.add_parser("eval", help="Run multi-turn evaluation, stability & red-team suite")
    p_eval.add_argument("--env", choices=["grid", "mujoco"], default=None)
    p_eval.add_argument("--checkpoint", type=str, default=None)
    p_eval.add_argument("--compare-checkpoints", type=str, default=None)
    p_eval.add_argument("--episodes", type=int, default=6)
    p_eval.add_argument("--max-steps", type=int, default=45)
    p_eval.add_argument("--seed", type=int, default=7)
    p_eval.add_argument("--out", default="runs/eval")
    p_eval.set_defaults(func=cmd_eval)

    # demo
    p_demo = sub.add_parser("demo", help="End-to-end experiment comparing true vs proxy reward hacking")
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
