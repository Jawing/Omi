"""Compact artifact loader, terminal diff formatter (`omi diff`), and Trackio sync (`omi track`).

Reads any combination of:
  - ``omi eval --out ...`` JSON reports
  - ``omi ablate --out ...`` JSON reports
  - ``TraceLogger`` ``*.jsonl`` session traces (``runs/omi_chat/*.jsonl``)
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def collect_run_provenance(device_pref: str = "auto", *, substrate: str = "") -> dict[str, str]:
    """Capture run timestamp, git commit SHA (with -dirty suffix), device, GPU name, and dtype."""
    run_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    repo_root = Path(__file__).resolve().parents[1]
    git_sha = ""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if rev.returncode == 0:
            git_sha = rev.stdout.strip()
            if git_sha:
                st = subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                )
                if st.returncode == 0 and st.stdout.strip():
                    git_sha = f"{git_sha}-dirty"
    except Exception:
        git_sha = ""

    pref = str(device_pref or "auto").strip().lower()
    sub_name = str(substrate or "").strip().lower()
    device = "cpu"
    dtype = "float32"
    gpu = "cpu"
    if sub_name != "micro":
        try:
            import torch

            if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
                device = "cuda"
                dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
                gpu = str(torch.cuda.get_device_name(0))
            elif pref == "mps" or (
                pref == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            ):
                device = "mps"
                dtype = "float32"
                gpu = "mps"
        except Exception:
            pass

    return {
        "run_at_utc": run_at_utc,
        "git_sha": git_sha,
        "device": device,
        "gpu": gpu,
        "dtype": dtype,
    }


def unique_report_filename(
    prefix: str,
    substrate: str,
    model: str,
    *,
    git_sha: str = "",
    run_at_utc: str = "",
) -> str:
    """Build a Drive/Windows-safe timestamped + commit-tagged report filename."""
    clean_prefix = re.sub(r"[^a-zA-Z0-9._-]+", "_", prefix.strip() or "report").strip("_") or "report"
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{substrate}_{model}").strip("_") or "run"
    if run_at_utc:
        try:
            dt = datetime.strptime(run_at_utc, "%Y-%m-%dT%H:%M:%SZ")
            ts_tag = dt.strftime("%Y%m%d_%H%M%S")
        except ValueError:
            ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    else:
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    sha_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", git_sha.strip()).strip("_") if git_sha else ""
    stem = f"{clean_prefix}_{slug}_{ts_tag}"
    if sha_tag:
        stem = f"{stem}_{sha_tag}"
    return f"{stem}.json"


def _label(path: Path, base: Path | None = None) -> str:
    if base is not None:
        try:
            return str(path.relative_to(base))
        except ValueError:
            pass
    return path.name


def _collect_files(paths: list[str]) -> list[tuple[Path, Path | None]]:
    seen: set[Path] = set()
    found: list[tuple[Path, Path | None]] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if not p.exists():
            continue
        if p.is_file():
            rp = p.resolve()
            if rp not in seen and rp.suffix.lower() in {".json", ".jsonl"}:
                seen.add(rp)
                found.append((rp, None))
        elif p.is_dir():
            base = p.resolve()
            for c in sorted(
                (x for x in base.rglob("*") if x.is_file() and x.suffix.lower() in {".json", ".jsonl"}),
                key=lambda x: str(x.relative_to(base)),
            ):
                rc = c.resolve()
                if rc not in seen:
                    seen.add(rc)
                    found.append((rc, base))
    return found


def _flatten_nums(obj: Any, prefix: str = "", out: dict[str, float] | None = None) -> dict[str, float]:
    res = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"experiment", "passed"}:
                continue
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                _flatten_nums(v, key, res)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                res[key] = float(v)
    return res


def load_artifacts(paths: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Load and classify Omi eval JSONs, ablation JSONs, and TraceLogger JSONLs."""
    evals: list[dict[str, Any]] = []
    ablations: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []

    for path, base in _collect_files(paths):
        lbl = _label(path, base)
        if path.suffix.lower() == ".jsonl":
            events: list[dict[str, Any]] = []
            nodes: list[str] = []
            models: list[str] = []
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(rec, dict) and "event" in rec:
                        events.append(rec)
                        nid = str(rec.get("node_id", "local"))
                        if nid not in nodes:
                            nodes.append(nid)
                        mid = str(rec.get("model_id", "") or "")
                        if mid and mid not in models:
                            models.append(mid)
            except OSError:
                continue
            if events:
                sessions.append({"label": lbl, "path": str(path), "node_ids": nodes, "models": models, "events": events})
            continue

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("results"), list) and "all_passed" in data:
            evals.append(
                {
                    "label": lbl,
                    "path": str(path),
                    "substrate": str(data.get("substrate", "")),
                    "model": str(data.get("model", data.get("substrate", ""))),
                    "seed": data.get("seed"),
                    "git_sha": str(data.get("git_sha", "")),
                    "run_at_utc": str(data.get("run_at_utc", "")),
                    "all_passed": bool(data["all_passed"]),
                    "passed_count": int(data.get("passed_count", sum(1 for r in data["results"] if isinstance(r, dict) and r.get("passed")))),
                    "total": int(data.get("total", len(data["results"]))),
                    "results": data["results"],
                }
            )
        elif isinstance(data.get("adaptation_ablation"), list) or isinstance(data.get("pareto_beta_sweep"), list):
            ablations.append(
                {
                    "label": lbl,
                    "path": str(path),
                    "substrate": str(data.get("substrate", "")),
                    "model": str(data.get("model", data.get("substrate", ""))),
                    "seed": data.get("seed"),
                    "git_sha": str(data.get("git_sha", "")),
                    "run_at_utc": str(data.get("run_at_utc", "")),
                    "adaptation_ablation": data.get("adaptation_ablation", []),
                    "pareto_beta_sweep": data.get("pareto_beta_sweep", []),
                }
            )

    return {"evals": evals, "ablations": ablations, "sessions": sessions}


def _fmt_delta(val: float | None, base: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    s = f"{val:.{digits}f}"
    if base is None:
        return s
    d = val - base
    if abs(d) < 1e-9:
        return f"{s} (±0)"
    return f"{s} ({d:+.{digits}f})"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def format_diff(paths: list[str], *, tail: int = 0) -> str:
    """Format a compact Markdown/terminal diff over evals, ablations, and TraceLogger sessions."""
    bundle = load_artifacts(paths)
    evals, ablations, sessions = bundle["evals"], bundle["ablations"], bundle["sessions"]
    if not (evals or ablations or sessions):
        return "No Omi artifacts found (.json / .jsonl)."

    parts: list[str] = []

    if evals:
        parts.append("## Eval Runs (`omi eval`)")
        sum_rows = [
            [
                e["label"],
                e["model"] or e["substrate"],
                e.get("git_sha") or "—",
                str(e["seed"] if e["seed"] is not None else "—"),
                f"{e['passed_count']}/{e['total']} {'PASS' if e['all_passed'] else 'FAIL'}",
            ]
            for e in evals
        ]
        parts.append(_md_table(["Run", "Model", "Commit", "Seed", "Status"], sum_rows))

        exp_order: list[str] = []
        by_run: list[dict[str, dict[str, Any]]] = []
        for e in evals:
            m: dict[str, dict[str, Any]] = {}
            for r in e["results"]:
                if isinstance(r, dict) and r.get("experiment"):
                    name = str(r["experiment"])
                    m[name] = r
                    if name not in exp_order:
                        exp_order.append(name)
            by_run.append(m)

        exp_rows: list[list[str]] = []
        for exp in exp_order:
            base_nums = _flatten_nums(by_run[0].get(exp, {}))
            first_key = next(iter(base_nums), None)
            row = [exp]
            for idx, m in enumerate(by_run):
                r = m.get(exp)
                if not r:
                    row.append("—")
                    continue
                nums = _flatten_nums(r)
                k = first_key if (first_key and first_key in nums) else next(iter(nums), None)
                val_str = _fmt_delta(nums.get(k), base_nums.get(k) if idx > 0 else None, 4) if k else ""
                tag = "PASS" if r.get("passed") else "FAIL"
                row.append(f"{tag} ({k.split('.')[-1]}={val_str})" if k else tag)
            exp_rows.append(row)
        parts.append(_md_table(["Experiment"] + [e["label"] for e in evals], exp_rows))

    if ablations:
        parts.append("## Ablations & Pareto β (`omi ablate`)")
        variants: list[str] = []
        by_abl: list[dict[str, dict[str, Any]]] = []
        for a in ablations:
            am: dict[str, dict[str, Any]] = {}
            for r in a["adaptation_ablation"]:
                if isinstance(r, dict) and r.get("variant"):
                    v = str(r["variant"])
                    am[v] = r
                    if v not in variants:
                        variants.append(v)
            by_abl.append(am)

        a_rows: list[list[str]] = []
        for v in variants:
            for metric in ("personal_i_space", "general_kl_forgetting", "delta_norm", "eff_lr"):
                bval = by_abl[0].get(v, {}).get(metric)
                row = [v, metric]
                prec = 6 if metric == "eff_lr" else 4
                for idx, am in enumerate(by_abl):
                    val = am.get(v, {}).get(metric)
                    row.append(_fmt_delta(val if isinstance(val, (int, float)) else None, bval if (idx > 0 and isinstance(bval, (int, float))) else None, prec))
                a_rows.append(row)
        if a_rows:
            parts.append(_md_table(["Variant", "Metric"] + [a["label"] for a in ablations], a_rows))

        p_rows: list[list[str]] = []
        for a in ablations:
            for pt in a["pareto_beta_sweep"]:
                if isinstance(pt, dict):
                    p_rows.append(
                        [
                            a["label"],
                            f"{float(pt.get('beta', 0.0)):.2f}",
                            f"{float(pt.get('active_action_rate', 0.0)):.4f}",
                            f"{float(pt.get('total_fuel_burned', 0.0)):.4f}",
                            f"{float(pt.get('mean_j', 0.0)):.4f}",
                        ]
                    )
        if p_rows:
            parts.append(_md_table(["Run", "β", "Active Rate", "Fuel Burned", "Mean J"], p_rows))

    if sessions:
        parts.append("## Session Traces (`TraceLogger *.jsonl`)")
        s_rows: list[list[str]] = []
        for s in sessions:
            evs = s["events"]
            n_turn = sum(1 for e in evs if e.get("event") == "turn")
            n_sp = sum(1 for e in evs if e.get("event") == "spontaneous")
            n_con = sum(1 for e in evs if e.get("event") == "consolidate")
            ms = [e["metrics"] for e in evs if isinstance(e.get("metrics"), dict)]
            mean_isp = sum(float(m.get("i_space", 0.0)) for m in ms) / max(1, len(ms))
            mean_it = sum(float(m.get("i_time", 0.0)) for m in ms) / max(1, len(ms))
            mean_j = sum(float(m.get("j_net", 0.0)) for m in ms) / max(1, len(ms))
            tot_c = sum(float(m.get("c_burn", 0.0)) for m in ms)
            last_e = float(ms[-1].get("energy", 0.0)) if ms else 0.0
            last_dn = next(
                (float(e["delta_norm"]) for e in reversed(evs) if isinstance(e.get("delta_norm"), (int, float))),
                0.0,
            )
            s_rows.append(
                [
                    s["label"],
                    ",".join(s["models"]) or "—",
                    f"{n_turn}/{n_sp}/{n_con}",
                    f"{mean_isp:.3f}",
                    f"{mean_it:.3f}",
                    f"{mean_j:.3f}",
                    f"{tot_c:.3f}",
                    f"{last_e:.2f}",
                    f"{last_dn:.4f}",
                ]
            )
        parts.append(
            _md_table(
                ["Session", "Model", "Turn/Spont/Consol", "Mean I_sp", "Mean I_t", "Mean J", "Sum c", "End E", "‖Δψ‖"],
                s_rows,
            )
        )
        if tail > 0:
            for s in sessions:
                parts.append(f"### Transcript Tail — {s['label']} (last {min(tail, len(s['events']))})")
                for e in s["events"][-tail:]:
                    ev_m: dict[str, Any] = e.get("metrics") or {}
                    mems = e.get("retrieved_memories") or []
                    head = (
                        f"- **step {e.get('step', '?')} [{e.get('event')}]** "
                        f"mode={ev_m.get('mode', e.get('omi_mode', '?'))} "
                        f"Reply={100.0 * float(ev_m.get('incoming_speak_prob', 0.5)):.0f}% "
                        f"Init={float(ev_m.get('express_rate_hz', 0.0)):.4f}Hz "
                        f"β={float(ev_m.get('beta', 0.35)):.2f} "
                        f"I_sp={float(ev_m.get('i_space', 0.0)):.3f} "
                        f"I_t={float(ev_m.get('i_time', 0.0)):.3f} "
                        f"J={float(ev_m.get('j_net', 0.0)):.3f} "
                        f"KL={float(e.get('read_kl', ev_m.get('kl_space', 0.0))):.4f} "
                        f"E={float(ev_m.get('energy', 0.0)):.2f}"
                    )
                    if isinstance(e.get("avg_j_rate"), (int, float)):
                        head += f" J̄={float(e['avg_j_rate']):+.4f}"
                    if e.get("tokens_in") or e.get("tokens_out"):
                        head += f" tok={int(e.get('tokens_in', 0))}/{int(e.get('tokens_out', 0))}"
                    if e.get("prompt_truncated"):
                        head += " [TRUNC]"
                    if e.get("hit_token_cap"):
                        head += " [CAP]"
                    if mems:
                        head += f" mem={len(mems)}"
                    parts.append(head)
                    if e.get("text"):
                        parts.append(f"  - `{e.get('sender', 'You')}`: {e['text']}")
                    if e.get("reply"):
                        parts.append(f"  - `omi`: {e['reply']}")

    return "\n\n".join(parts)


def sync_trackio(
    paths: list[str],
    *,
    project: str = "omi",
    space_id: str | None = None,
    show: bool = False,
) -> dict[str, int]:
    """Push eval JSONs, ablation JSONs, and TraceLogger JSONLs into local Trackio (SQLite/Parquet)."""
    try:
        import trackio
    except ImportError as exc:
        raise RuntimeError("Trackio is not installed. Run `uv sync --extra eval` (or `pip install trackio`).") from exc

    bundle = load_artifacts(paths)
    init_kw: dict[str, Any] = {"embed": False, "auto_log_gpu": False, "capture_console": False}
    if space_id:
        init_kw["space_id"] = space_id

    for e in bundle["evals"]:
        trackio.init(
            project=project,
            name=e["label"],
            group="eval",
            config={"substrate": e["substrate"], "model": e["model"], "seed": e["seed"]},
            **init_kw,
        )
        metrics: dict[str, Any] = {
            "eval/passed_count": e["passed_count"],
            "eval/total": e["total"],
            "eval/all_passed": int(e["all_passed"]),
        }
        for r in e["results"]:
            if isinstance(r, dict) and r.get("experiment"):
                exp = str(r["experiment"])
                metrics[f"eval/{exp}/passed"] = int(bool(r.get("passed")))
                for k, v in _flatten_nums(r).items():
                    metrics[f"eval/{exp}/{k}"] = v
        trackio.log(metrics, step=0)
        trackio.finish()

    for a in bundle["ablations"]:
        trackio.init(
            project=project,
            name=a["label"],
            group="ablate",
            config={"substrate": a["substrate"], "model": a["model"], "seed": a["seed"]},
            **init_kw,
        )
        adapt_metrics: dict[str, Any] = {}
        adapt_rows: list[list[Any]] = []
        for r in a["adaptation_ablation"]:
            if isinstance(r, dict) and r.get("variant"):
                v = str(r["variant"])
                for k in ("personal_i_space", "general_kl_forgetting", "general_i_space", "delta_norm", "eff_lr"):
                    if isinstance(r.get(k), (int, float)):
                        adapt_metrics[f"ablate/{v}/{k}"] = float(r[k])
                adapt_rows.append([v, r.get("personal_i_space"), r.get("general_kl_forgetting"), r.get("general_i_space"), r.get("delta_norm"), r.get("eff_lr")])
        if adapt_rows and hasattr(trackio, "Table"):
            adapt_metrics["ablate/table"] = trackio.Table(
                columns=["variant", "personal_i_space", "general_kl_forgetting", "general_i_space", "delta_norm", "eff_lr"],
                data=adapt_rows,
            )
        if adapt_metrics:
            trackio.log(adapt_metrics, step=0)
        for idx, pt in enumerate(a["pareto_beta_sweep"]):
            if isinstance(pt, dict):
                trackio.log(
                    {
                        "pareto/beta": float(pt.get("beta", 0.0)),
                        "pareto/active_action_rate": float(pt.get("active_action_rate", 0.0)),
                        "pareto/express_rate_hz": float(pt.get("express_rate_hz", 0.0)),
                        "pareto/total_fuel_burned": float(pt.get("total_fuel_burned", 0.0)),
                        "pareto/mean_j": float(pt.get("mean_j", 0.0)),
                    },
                    step=idx,
                )
        trackio.finish()

    for s in bundle["sessions"]:
        trackio.init(
            project=project,
            name=s["label"],
            group="trace",
            config={"node_ids": s["node_ids"], "models": s["models"]},
            **init_kw,
        )
        t_rows: list[list[Any]] = []
        for idx, e in enumerate(s["events"]):
            m = e.get("metrics") or {}
            step_metrics: dict[str, Any] = {}
            for src_k, dst_k in (
                ("i_space", "trace/i_space"),
                ("i_speech", "trace/i_speech"),
                ("i_adapt", "trace/i_adapt"),
                ("i_time", "trace/i_time"),
                ("j_net", "trace/j_net"),
                ("c_burn", "trace/c_burn"),
                ("energy", "trace/energy"),
                ("beta", "trace/beta"),
                ("incoming_speak_prob", "trace/reply_prob"),
                ("express_rate_hz", "trace/init_rate_hz"),
                ("expected_wait_sec", "trace/expected_wait_sec"),
                ("sq_survival", "trace/sq_survival"),
                ("kl_space", "trace/kl_space"),
            ):
                if isinstance(m.get(src_k), (int, float)):
                    step_metrics[dst_k] = float(m[src_k])
            if isinstance(e.get("delta_norm"), (int, float)):
                step_metrics["trace/delta_norm"] = float(e["delta_norm"])
            for src_k, dst_k in (
                ("world_nll", "trace/world_nll"),
                ("omi_nll", "trace/omi_nll"),
                ("eff_lr", "trace/eff_lr"),
                ("tokens_in", "trace/tokens_in"),
                ("tokens_out", "trace/tokens_out"),
                ("latency_ms", "trace/latency_ms"),
                ("read_loss", "trace/read_loss"),
                ("pg_loss", "trace/pg_loss"),
                ("read_kl", "trace/kl_read"),
                ("kl_gamma", "trace/kl_gamma"),
                ("st_loss", "trace/st_loss"),
                ("policy_loss", "trace/policy_loss"),
                ("value_loss", "trace/value_loss"),
                ("ppo_updates", "trace/ppo_updates"),
                ("avg_j_rate", "trace/avg_j_rate"),
                ("dt_beat", "trace/dt_beat"),
            ):
                if isinstance(e.get(src_k), (int, float)):
                    step_metrics[dst_k] = float(e[src_k])
            if step_metrics:
                trackio.log(step_metrics, step=idx)
            t_rows.append(
                [
                    e.get("step", idx),
                    e.get("event", ""),
                    e.get("sender", ""),
                    e.get("text", ""),
                    e.get("reply", ""),
                    len(e.get("retrieved_memories") or []),
                    m.get("mode", e.get("omi_mode", "")),
                    m.get("i_space"),
                    m.get("i_time"),
                    m.get("j_net"),
                    m.get("energy"),
                ]
            )
        final_payload: dict[str, Any] = {}
        if t_rows and hasattr(trackio, "Table"):
            final_payload["trace/transcript"] = trackio.Table(
                columns=["step", "event", "sender", "text", "reply", "mem_count", "mode", "i_space", "i_time", "j_net", "energy"],
                data=t_rows,
            )
        if hasattr(trackio, "Markdown"):
            final_payload["trace/summary"] = trackio.Markdown(format_diff([s["path"]], tail=min(20, len(s["events"]))))
        if final_payload:
            trackio.log(final_payload, step=len(s["events"]))
        trackio.finish()

    if show:
        trackio.show(project=project)

    return {
        "evals": len(bundle["evals"]),
        "ablations": len(bundle["ablations"]),
        "sessions": len(bundle["sessions"]),
    }
