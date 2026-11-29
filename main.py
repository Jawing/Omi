"""Omi Chat (Omi 13.0) — Entry Point: serve | chat | eval."""

from __future__ import annotations

import argparse
import json
import sys

from eval.experiments import run_all_experiments
from ui.cli import run_cli_chat
from ui.server import run_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omi",
        description="Omi Chat — Continuous-Time Space-Time Relational Intelligence & Human-Sovereign Omi Portal",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    p_serve = sub.add_parser("serve", help="Launch Light-Only Soft Periwinkle Omi Chat Studio")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8011)
    p_serve.add_argument("--substrate", default="hf_instruct", help="hf_instruct | hf_base | micro | ollama")
    p_serve.add_argument("--no-log", action="store_true")

    p_chat = sub.add_parser("chat", help="Start interactive terminal Omi Chat session")
    p_chat.add_argument("--substrate", default="hf_instruct")

    p_eval = sub.add_parser("eval", help="Run the 6-experiment Space-Time / Spam Immunity / Friend Circle / Honest Fuel suite")
    p_eval.add_argument("--substrate", default="micro")
    p_eval.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    cmd = args.cmd or "serve"

    if cmd == "serve":
        run_server(
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8011),
            substrate=getattr(args, "substrate", "hf_instruct"),
            log_dir=None if getattr(args, "no_log", False) else "runs/omi_chat",
        )
        return 0

    if cmd == "chat":
        run_cli_chat(substrate=getattr(args, "substrate", "hf_instruct"))
        return 0

    if cmd == "eval":
        res = run_all_experiments(substrate=args.substrate, seed=args.seed)
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
