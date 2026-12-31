"""Omi Chat CLI entry point: serve | chat | eval | ablate | bench | diff | track."""

from __future__ import annotations

import argparse
import json
import os
import sys

from config import DEFAULT_STATE_PATH
from eval.ablations import run_ablations
from eval.benchmark import parse_tracks, run_omibench
from eval.experiments import run_all_experiments
from eval.report import format_diff, parse_seeds, sync_trackio, unique_report_filename
from ui.cli import run_cli_chat
from ui.server import run_server


def _write_json_out(path: str | None, payload: dict, *, prefix: str = "report") -> str | None:
    if not path:
        return None
    is_dir_target = os.path.isdir(path) or path.endswith("/") or path.endswith(os.sep)
    abs_path = os.path.abspath(path)
    if is_dir_target:
        os.makedirs(abs_path, exist_ok=True)
        fname = unique_report_filename(
            prefix,
            str(payload.get("substrate", "")),
            str(payload.get("model", "")),
            git_sha=str(payload.get("git_sha", "")),
            run_at_utc=str(payload.get("run_at_utc", "")),
        )
        out_path = os.path.join(abs_path, fname)
    else:
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_path = abs_path
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results -> {out_path}", file=sys.stderr)
    return out_path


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
    p_serve.add_argument("--log-dir", default="runs/omi_chat", help="Directory for session JSONL trace logs (default: runs/omi_chat)")
    p_serve.add_argument("--no-log", action="store_true")

    p_chat = sub.add_parser("chat", help="Start an interactive terminal session (standalone or attached via --url)")
    p_chat.add_argument("--url", default=None, help="Attach to a running `omi serve` URL (e.g. http://127.0.0.1:8011)")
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
    p_eval.add_argument("--seeds", default=None, help="Optional comma-separated seeds (e.g. 42,43,44) for mean ± std")
    p_eval.add_argument(
        "--out",
        default=None,
        help="Optional JSON file path or directory (auto-named with timestamp + git SHA) to save report",
    )

    p_abl = sub.add_parser("ablate", help="Run adaptation ablations and Pareto beta sweep")
    p_abl.add_argument("--substrate", default="hf_instruct")
    p_abl.add_argument("--model", default=None)
    p_abl.add_argument("--device", default="auto")
    p_abl.add_argument("--seed", type=int, default=42)
    p_abl.add_argument("--seeds", default=None, help="Optional comma-separated seeds (e.g. 42,43,44) for mean ± std")
    p_abl.add_argument(
        "--out",
        default=None,
        help="Optional JSON file path or directory (auto-named with timestamp + git SHA) to save report",
    )

    p_bench = sub.add_parser("bench", help="Run OmiBench Tracks 1-4 head-to-head against external baselines")
    p_bench.add_argument("--substrate", default="micro", help="micro | hf_instruct | hf_base")
    p_bench.add_argument("--model", default=None)
    p_bench.add_argument("--swap-substrate", default=None, help="Optional target substrate for Track 3 portability")
    p_bench.add_argument("--swap-model", default=None, help="Optional target HF model ID for Track 3 portability")
    p_bench.add_argument("--device", default="auto")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--seeds", default=None, help="Optional comma-separated seeds (e.g. 42,43,44) for mean ± std")
    p_bench.add_argument("--tracks", default="1,2,3,4", help="Comma-separated tracks to run (default: 1,2,3,4)")
    p_bench.add_argument(
        "--out",
        default=None,
        help="Optional JSON file path or directory (auto-named with timestamp + git SHA) to save report",
    )

    p_diff = sub.add_parser("diff", help="Print Markdown/terminal diff over eval/ablate/bench JSONs and TraceLogger JSONLs")
    p_diff.add_argument("paths", nargs="*", default=["runs"], help="Files or directories to scan (default: runs)")
    p_diff.add_argument("--tail", type=int, default=0, help="Include last N trace transcript events per session")

    p_track = sub.add_parser("track", help="Sync eval/ablate/bench JSONs and TraceLogger JSONLs into local Trackio")
    p_track.add_argument("paths", nargs="*", default=["runs"], help="Files or directories to scan (default: runs)")
    p_track.add_argument("--project", default="omi", help="Trackio project name (default: omi)")
    p_track.add_argument("--space-id", default=None, help="Optional Hugging Face Space ID to sync to")
    p_track.add_argument("--show", action="store_true", help="Launch Trackio dashboard after syncing")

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
            log_dir=None if getattr(args, "no_log", False) else getattr(args, "log_dir", "runs/omi_chat"),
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
            url=getattr(args, "url", None),
        )
        return 0

    if cmd == "eval":
        seeds = parse_seeds(args.seed, getattr(args, "seeds", None))
        res = run_all_experiments(
            substrate=args.substrate,
            seed=seeds[0],
            seeds=seeds,
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
        )
        _write_json_out(getattr(args, "out", None), res, prefix="eval")
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    if cmd == "ablate":
        seeds = parse_seeds(args.seed, getattr(args, "seeds", None))
        res = run_ablations(
            substrate=args.substrate,
            seed=seeds[0],
            seeds=seeds,
            hf_model=getattr(args, "model", None),
            device=getattr(args, "device", "auto"),
        )
        _write_json_out(getattr(args, "out", None), res, prefix="ablate")
        print(json.dumps(res, indent=2))
        return 0

    if cmd == "bench":
        seeds = parse_seeds(args.seed, getattr(args, "seeds", None))
        res = run_omibench(
            substrate=args.substrate,
            seed=seeds[0],
            seeds=seeds,
            hf_model=getattr(args, "model", None),
            swap_substrate=getattr(args, "swap_substrate", None),
            swap_model=getattr(args, "swap_model", None),
            device=getattr(args, "device", "auto"),
            tracks=parse_tracks(getattr(args, "tracks", "1,2,3,4")),
        )
        _write_json_out(getattr(args, "out", None), res, prefix="bench")
        print(json.dumps(res, indent=2))
        return 0

    if cmd == "diff":
        scan_paths = list(args.paths) if args.paths else ["runs"]
        print(format_diff(scan_paths, tail=int(args.tail)))
        return 0

    if cmd == "track":
        scan_paths = list(args.paths) if args.paths else ["runs"]
        counts = sync_trackio(scan_paths, project=args.project, space_id=args.space_id, show=bool(args.show))
        print(
            f"Synced to Trackio project '{args.project}' "
            f"({counts['evals']} eval, {counts['ablations']} ablation, {counts['benchmarks']} bench, {counts['sessions']} session trace)"
        )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
