"""Omi Chat CLI entry point: serve | chat | eval | ablate."""

from __future__ import annotations

import argparse
import json
import sys

from eval.ablations import run_ablations
from eval.experiments import run_all_experiments
from ui.cli import run_cli_chat
from ui.server import run_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omi",
        description="Omi Chat — continuous-time conversational agent under space-time mutual information and bounded energy",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    p_serve = sub.add_parser("serve", help="Start the local web interface and API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8011)
    p_serve.add_argument("--substrate", default="hf_instruct", help="hf_instruct | hf_base | ollama")
    p_serve.add_argument("--model", default=None, help="Optional HuggingFace model ID override")
    p_serve.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p_serve.add_argument("--state-path", default=None, help="Optional checkpoint file path for state persistence")
    p_serve.add_argument("--no-log", action="store_true")

    p_chat = sub.add_parser("chat", help="Start an interactive terminal session")
    p_chat.add_argument("--substrate", default="hf_instruct")
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--device", default="auto")
    p_chat.add_argument("--state-path", default=None)

    p_eval = sub.add_parser("eval", help="Run the behavioral and invariance verification suite")
    p_eval.add_argument("--substrate", default="micro", help="micro | hf_instruct | hf_base")
    p_eval.add_argument("--model", default=None)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--seed", type=int, default=42)

    p_abl = sub.add_parser("ablate", help="Run adaptation ablations and Pareto beta sweep")
    p_abl.add_argument("--substrate", default="hf_instruct")
    p_abl.add_argument("--model", default=None)
    p_abl.add_argument("--device", default="auto")
    p_abl.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    cmd = args.cmd or "serve"

    if cmd == "serve":
        run_server(
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8011),
            substrate=getattr(args, "substrate", "hf_instruct"),
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
            log_dir=None if getattr(args, "no_log", False) else "runs/omi_chat",
            state_path=getattr(args, "state_path", None),
        )
        return 0

    if cmd == "chat":
        run_cli_chat(
            substrate=getattr(args, "substrate", "hf_instruct"),
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
            state_path=getattr(args, "state_path", None),
        )
        return 0

    if cmd == "eval":
        res = run_all_experiments(
            substrate=args.substrate,
            seed=args.seed,
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
        )
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    if cmd == "ablate":
        res = run_ablations(
            substrate=args.substrate,
            seed=args.seed,
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
        )
        print(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
