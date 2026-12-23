"""Omi Chat CLI entry point: serve | chat | eval | ablate | view."""

from __future__ import annotations

import argparse
import json
import os
import sys

from config import DEFAULT_STATE_PATH
from eval.ablations import run_ablations
from eval.experiments import run_all_experiments
from eval.viewer import build_report_html, load_artifacts
from ui.cli import run_cli_chat
from ui.server import run_server


def _write_json_out(path: str | None, payload: dict) -> None:
    if not path:
        return
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results -> {abs_path}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omi",
        description="Omi — continuous-time conversational agent under space-time mutual information and bounded energy",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    p_serve = sub.add_parser("serve", help="Start the local web interface and API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8011)
    p_serve.add_argument("--substrate", default="hf_instruct", help="hf_instruct | hf_base | micro")
    p_serve.add_argument("--model", default=None, help="Optional HuggingFace model ID override")
    p_serve.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p_serve.add_argument(
        "--state-path",
        default=DEFAULT_STATE_PATH,
        help=f"Checkpoint path for automatic state persistence (default: {DEFAULT_STATE_PATH})",
    )
    p_serve.add_argument("--ephemeral", action="store_true", help="Disable automatic disk persistence")
    p_serve.add_argument("--no-log", action="store_true")

    p_chat = sub.add_parser("chat", help="Start an interactive terminal session")
    p_chat.add_argument("--substrate", default="hf_instruct")
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--device", default="auto")
    p_chat.add_argument("--state-path", default=DEFAULT_STATE_PATH)
    p_chat.add_argument("--ephemeral", action="store_true", help="Disable automatic disk persistence")

    p_eval = sub.add_parser("eval", help="Run the behavioral and invariance verification suite")
    p_eval.add_argument("--substrate", default="micro", help="micro | hf_instruct | hf_base")
    p_eval.add_argument("--model", default=None)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--out", default=None, help="Optional JSON path to save evaluation report")

    p_abl = sub.add_parser("ablate", help="Run adaptation ablations and Pareto beta sweep")
    p_abl.add_argument("--substrate", default="hf_instruct")
    p_abl.add_argument("--model", default=None)
    p_abl.add_argument("--device", default="auto")
    p_abl.add_argument("--seed", type=int, default=42)
    p_abl.add_argument("--out", default=None, help="Optional JSON path to save ablation report")

    p_view = sub.add_parser(
        "view",
        help="Build a self-contained local HTML diff & transcript report from eval/ablate JSONs and TraceLogger JSONLs",
    )
    p_view.add_argument(
        "paths",
        nargs="*",
        default=["runs"],
        help="Files or directories to scan for .json/.jsonl artifacts (default: runs)",
    )
    p_view.add_argument("--out", default="runs/report.html", help="Output HTML path (default: runs/report.html)")
    p_view.add_argument("--title", default="Omi — Experiment & Trace Viewer", help="Optional HTML report title")

    args = parser.parse_args(argv)
    cmd = args.cmd or "serve"

    if cmd == "serve":
        state_path = None if getattr(args, "ephemeral", False) else getattr(args, "state_path", DEFAULT_STATE_PATH)
        run_server(
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8011),
            substrate=getattr(args, "substrate", "hf_instruct"),
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
            log_dir=None if getattr(args, "no_log", False) else "runs/omi_chat",
            state_path=state_path,
        )
        return 0

    if cmd == "chat":
        state_path = None if getattr(args, "ephemeral", False) else getattr(args, "state_path", DEFAULT_STATE_PATH)
        run_cli_chat(
            substrate=getattr(args, "substrate", "hf_instruct"),
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
            state_path=state_path,
        )
        return 0

    if cmd == "eval":
        res = run_all_experiments(
            substrate=args.substrate,
            seed=args.seed,
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
        )
        _write_json_out(getattr(args, "out", None), res)
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    if cmd == "ablate":
        res = run_ablations(
            substrate=args.substrate,
            seed=args.seed,
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
        )
        _write_json_out(getattr(args, "out", None), res)
        print(json.dumps(res, indent=2))
        return 0

    if cmd == "view":
        scan_paths = list(args.paths) if args.paths else ["runs"]
        bundle = load_artifacts(scan_paths)
        build_report_html(scan_paths, out_path=args.out, title=args.title)
        abs_out = os.path.abspath(args.out)
        print(
            f"Built Omi report -> {abs_out} "
            f"({len(bundle['evals'])} eval, {len(bundle['ablations'])} ablation, {len(bundle['sessions'])} session trace)"
        )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
