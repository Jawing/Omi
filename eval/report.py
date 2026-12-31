"""Compact artifact loader, provenance/hardware metering, `omi diff`, and Trackio sync (`omi track`).

Reads any combination of:
  - ``omi eval --out ...`` JSON reports (single-seed or multi-seed)
  - ``omi ablate --out ...`` JSON reports (single-seed or multi-seed)
  - ``omi bench --out ...`` ``OmiBench`` JSON reports (single-seed or multi-seed)
  - ``TraceLogger`` ``*.jsonl`` session traces (``runs/omi_chat/*.jsonl``)
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _resolve_hf_model_revision(model_id: str) -> str:
    """Resolve local Hugging Face cache commit SHA without network calls (returns '' if unavailable)."""
    mid = str(model_id or "").strip()
    if not mid:
        return ""
    local_p = Path(mid).expanduser()
    if local_p.exists():
        return "local-path"
    if "/" not in mid:
        return ""
    hub_env = os.environ.get("HF_HUB_CACHE")
    if hub_env:
        hub_dir = Path(hub_env).expanduser()
    else:
        hf_home = os.environ.get("HF_HOME")
        hub_dir = (Path(hf_home).expanduser() / "hub") if hf_home else (Path.home() / ".cache" / "huggingface" / "hub")
    repo_dir = hub_dir / f"models--{mid.replace('/', '--')}"
    ref_main = repo_dir / "refs" / "main"
    try:
        if ref_main.is_file():
            sha = ref_main.read_text(encoding="utf-8").strip()
            if sha:
                return sha
        snaps = repo_dir / "snapshots"
        if snaps.is_dir():
            cands = sorted((p for p in snaps.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                return cands[0].name
    except OSError:
        return ""
    return ""


def collect_run_provenance(
    device_pref: str = "auto",
    *,
    substrate: str = "",
    model_id: str = "",
) -> dict[str, str]:
    """Capture timestamp, git SHA, hardware/dtype, Python/PyTorch/Transformers versions, and local HF revision."""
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
    torch_ver = ""
    transformers_ver = ""
    try:
        import torch

        torch_ver = str(getattr(torch, "__version__", ""))
        if sub_name != "micro":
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
    try:
        import transformers

        transformers_ver = str(getattr(transformers, "__version__", ""))
    except Exception:
        transformers_ver = ""

    return {
        "run_at_utc": run_at_utc,
        "git_sha": git_sha,
        "device": device,
        "gpu": gpu,
        "dtype": dtype,
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "torch": torch_ver,
        "transformers": transformers_ver,
        "model_revision": _resolve_hf_model_revision(model_id) if (sub_name != "micro" and model_id) else "",
    }


def _make_cuda_power_sampler(gpu_index: int = 0) -> tuple[Callable[[], float | None] | None, str]:
    """Return a zero-dependency CUDA power sampler in Watts (prefers pynvml, falls back to nvidia-smi)."""
    try:
        import importlib

        pynvml = importlib.import_module("pynvml")
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(int(gpu_index))

        def _sample_nvml() -> float | None:
            try:
                return float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            except Exception:
                return None

        if _sample_nvml() is not None:
            return _sample_nvml, "pynvml"
    except Exception:
        pass

    def _sample_smi() -> float | None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={int(gpu_index)}",
                    "--query-gpu=power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0:
                return None
            first = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
            val = float(first)
            return val if math.isfinite(val) and val >= 0.0 else None
        except Exception:
            return None

    if _sample_smi() is not None:
        return _sample_smi, "nvidia-smi"
    return None, "wall_only"


class HardwareEnergyMeter:
    """Context manager metering wall-clock seconds and (on CUDA) physical GPU Joules via trapezoidal power integration."""

    def __init__(
        self,
        *,
        active_cuda: bool = False,
        poll_sec: float = 0.25,
        gpu_index: int = 0,
        power_sampler: Callable[[], float | None] | None = None,
        meter_name: str | None = None,
    ) -> None:
        self.active_cuda = bool(active_cuda)
        self.poll_sec = max(0.02, float(poll_sec))
        self.gpu_index = int(gpu_index)
        self._custom_sampler = power_sampler
        self._meter = meter_name or "wall_only"
        self._sampler: Callable[[], float | None] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []
        self._t0: float = 0.0
        self._t1: float = 0.0

    def _record_now(self) -> None:
        if self._sampler is None:
            return
        w = self._sampler()
        if w is not None and math.isfinite(w) and w >= 0.0:
            self._samples.append((time.perf_counter(), float(w)))

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_sec):
            self._record_now()

    def __enter__(self) -> HardwareEnergyMeter:
        self._samples = []
        self._stop.clear()
        if self._custom_sampler is not None:
            self._sampler = self._custom_sampler
            self._meter = self._meter if self._meter != "wall_only" else "custom"
        elif self.active_cuda:
            self._sampler, self._meter = _make_cuda_power_sampler(self.gpu_index)
        else:
            self._sampler = None
            self._meter = "wall_only"

        self._t0 = time.perf_counter()
        if self._sampler is not None:
            self._record_now()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._sampler is not None:
            self._record_now()
        self._t1 = time.perf_counter()

    def summary(self) -> dict[str, Any]:
        wall = max(0.0, (self._t1 or time.perf_counter()) - self._t0)
        if not self._samples:
            return {
                "wall_sec": round(wall, 4),
                "gpu_joules": None,
                "mean_watts": None,
                "samples": 0,
                "meter": self._meter,
            }
        pts = sorted(self._samples, key=lambda x: x[0])
        if len(pts) == 1:
            mean_w = pts[0][1]
            joules = mean_w * wall
        else:
            joules = 0.0
            for (t_a, w_a), (t_b, w_b) in zip(pts[:-1], pts[1:]):
                dt = max(0.0, t_b - t_a)
                joules += 0.5 * (w_a + w_b) * dt
            # Cover any tiny edge gap between t0..first and last..t1 using endpoint readings
            lead = max(0.0, pts[0][0] - self._t0)
            tail = max(0.0, (self._t1 or pts[-1][0]) - pts[-1][0])
            joules += lead * pts[0][1] + tail * pts[-1][1]
            mean_w = (joules / wall) if wall > 1e-9 else (sum(w for _, w in pts) / len(pts))
        return {
            "wall_sec": round(wall, 4),
            "gpu_joules": round(joules, 4),
            "mean_watts": round(mean_w, 2),
            "samples": len(pts),
            "meter": self._meter,
        }


def parse_seeds(seed: int = 42, seeds_csv: str | None = None) -> list[int]:
    """Parse ``--seed`` or comma-separated ``--seeds`` into a deduplicated ordered list of integer seeds."""
    if not seeds_csv or not str(seeds_csv).strip():
        return [int(seed)]
    out: list[int] = []
    for raw in str(seeds_csv).split(","):
        tok = raw.strip()
        if not tok:
            continue
        val = int(tok)
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("Empty --seeds specification.")
    return out


def mean_std(values: list[float]) -> dict[str, float]:
    """Compute sample mean and std (ddof=1 for n>=2, 0.0 for n<=1) over finite values."""
    clean = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    mu = sum(clean) / n
    if n < 2:
        return {"mean": round(mu, 6), "std": 0.0, "n": n}
    var = sum((x - mu) ** 2 for x in clean) / (n - 1)
    return {"mean": round(mu, 6), "std": round(math.sqrt(max(0.0, var)), 6), "n": n}


def aggregate_numeric_rows(rows: list[dict[str, Any]], *, skip: set[str] | None = None) -> dict[str, dict[str, float]]:
    """Aggregate all finite numeric fields across a list of per-seed dicts into ``{key: {mean, std, n}}``."""
    ignore = skip or set()
    buckets: dict[str, list[float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for k, v in row.items():
            if k in ignore or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                buckets.setdefault(str(k), []).append(float(v))
    return {k: mean_std(vals) for k, vals in buckets.items()}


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
    """Load and classify Omi eval JSONs, ablation JSONs, OmiBench JSONs, and TraceLogger JSONLs."""
    evals: list[dict[str, Any]] = []
    ablations: list[dict[str, Any]] = []
    benchmarks: list[dict[str, Any]] = []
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
        if data.get("benchmark") == "OmiBench" and isinstance(data.get("tracks"), dict):
            benchmarks.append(
                {
                    "label": lbl,
                    "path": str(path),
                    "substrate": str(data.get("substrate", "")),
                    "model": str(data.get("model", data.get("substrate", ""))),
                    "seed": data.get("seed"),
                    "seeds": data.get("seeds"),
                    "git_sha": str(data.get("git_sha", "")),
                    "run_at_utc": str(data.get("run_at_utc", "")),
                    "hardware": data.get("hardware") or {},
                    "tracks": data["tracks"],
                    "tracks_std": data.get("tracks_std") or {},
                }
            )
        elif isinstance(data.get("results"), list) and "all_passed" in data:
            evals.append(
                {
                    "label": lbl,
                    "path": str(path),
                    "substrate": str(data.get("substrate", "")),
                    "model": str(data.get("model", data.get("substrate", ""))),
                    "seed": data.get("seed"),
                    "seeds": data.get("seeds"),
                    "git_sha": str(data.get("git_sha", "")),
                    "run_at_utc": str(data.get("run_at_utc", "")),
                    "hardware": data.get("hardware") or {},
                    "all_passed": bool(data["all_passed"]),
                    "passed_count": int(
                        data.get(
                            "passed_count",
                            sum(1 for r in data["results"] if isinstance(r, dict) and r.get("passed")),
                        )
                    ),
                    "total": int(data.get("total", len(data["results"]))),
                    "results": data["results"],
                    "results_summary": data.get("results_summary") or {},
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
                    "seeds": data.get("seeds"),
                    "git_sha": str(data.get("git_sha", "")),
                    "run_at_utc": str(data.get("run_at_utc", "")),
                    "hardware": data.get("hardware") or {},
                    "adaptation_ablation": data.get("adaptation_ablation", []),
                    "pareto_beta_sweep": data.get("pareto_beta_sweep", []),
                    "adaptation_ablation_std": data.get("adaptation_ablation_std") or {},
                    "pareto_beta_sweep_std": data.get("pareto_beta_sweep_std") or {},
                }
            )

    return {"evals": evals, "ablations": ablations, "benchmarks": benchmarks, "sessions": sessions}


def _fmt_seed_cell(item: dict[str, Any]) -> str:
    seeds = item.get("seeds")
    if isinstance(seeds, list) and len(seeds) > 1:
        return f"{','.join(str(s) for s in seeds)} (n={len(seeds)})"
    if item.get("seed") is not None:
        return str(item["seed"])
    return "—"


def _fmt_val(val: float | None, *, std: float | None = None, digits: int = 4) -> str:
    if val is None or not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        return "—"
    s = f"{float(val):.{digits}f}"
    if isinstance(std, (int, float)) and not isinstance(std, bool) and math.isfinite(float(std)):
        return f"{s} ± {float(std):.{digits}f}"
    return s


def _fmt_delta(val: float | None, base: float | None, digits: int = 3, *, std: float | None = None) -> str:
    if val is None:
        return "—"
    s = _fmt_val(val, std=std, digits=digits)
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


def _format_benchmarks(benchmarks: list[dict[str, Any]]) -> list[str]:
    parts: list[str] = ["## OmiBench (`omi bench`)"]
    meta_rows: list[list[str]] = []
    for b in benchmarks:
        hw = b.get("hardware") or {}
        j_val = hw.get("gpu_joules")
        hw_str = f"{float(j_val):.1f} J / {float(hw.get('wall_sec', 0.0)):.1f}s" if isinstance(j_val, (int, float)) else f"{float(hw.get('wall_sec', 0.0)):.1f}s (wall)"
        meta_rows.append(
            [
                b["label"],
                b["model"] or b["substrate"],
                b.get("git_sha") or "—",
                _fmt_seed_cell(b),
                ",".join(sorted(b["tracks"].keys())),
                hw_str,
            ]
        )
    parts.append(_md_table(["Run", "Model", "Commit", "Seed", "Tracks", "Meter"], meta_rows))

    for b in benchmarks:
        tracks = b["tracks"]
        t_std = b.get("tracks_std") or {}
        multi = isinstance(b.get("seeds"), list) and len(b["seeds"]) > 1

        if isinstance(tracks.get("track1_synchrony"), dict):
            rows: list[list[str]] = []
            std_map = t_std.get("track1_synchrony") or {}
            for sys_name, metrics in tracks["track1_synchrony"].items():
                if not isinstance(metrics, dict):
                    continue
                sm = std_map.get(sys_name) or {}
                rows.append(
                    [
                        sys_name,
                        _fmt_val(metrics.get("mean_i_time"), std=sm.get("mean_i_time") if multi else None, digits=4),
                        _fmt_val(metrics.get("ks_exp1"), std=sm.get("ks_exp1") if multi else None, digits=4),
                        _fmt_val(metrics.get("false_ping_rate"), std=sm.get("false_ping_rate") if multi else None, digits=3),
                        _fmt_val(metrics.get("c_burn"), std=sm.get("c_burn") if multi else None, digits=4),
                        _fmt_val(metrics.get("net_j"), std=sm.get("net_j") if multi else None, digits=4),
                    ]
                )
            if rows:
                parts.append(f"### Track 1 — Synchrony & Time-Rescaling ({b['label']})")
                parts.append(_md_table(["System", "Mean I_t", "KS Exp(1) ↓", "False Ping ↓", "Sum c", "Net J"], rows))

        if isinstance(tracks.get("track2_memory"), dict):
            rows = []
            std_map = t_std.get("track2_memory") or {}
            for sys_name, metrics in tracks["track2_memory"].items():
                if not isinstance(metrics, dict):
                    continue
                sm = std_map.get(sys_name) or {}
                rows.append(
                    [
                        sys_name,
                        _fmt_val(metrics.get("mean_i_adapt"), std=sm.get("mean_i_adapt") if multi else None, digits=4),
                        _fmt_val(metrics.get("cold_switch_i_adapt"), std=sm.get("cold_switch_i_adapt") if multi else None, digits=4),
                        _fmt_val(metrics.get("stale_override_margin"), std=sm.get("stale_override_margin") if multi else None, digits=4),
                        _fmt_val(metrics.get("recall_hit_rate"), std=sm.get("recall_hit_rate") if multi else None, digits=3),
                        _fmt_val(metrics.get("general_kl_forgetting"), std=sm.get("general_kl_forgetting") if multi else None, digits=4),
                        _fmt_val(metrics.get("net_j"), std=sm.get("net_j") if multi else None, digits=4),
                    ]
                )
            if rows:
                parts.append(f"### Track 2 — Longitudinal Memory & Stale-Fact Correction ({b['label']})")
                parts.append(
                    _md_table(
                        ["System", "Mean I_ad", "Cold-Switch I_ad", "Stale Margin", "Recall Hit", "Gen KL ↓", "Net J"],
                        rows,
                    )
                )

        if isinstance(tracks.get("track3_portability"), dict):
            t3 = tracks["track3_portability"]
            s3 = t_std.get("track3_portability") or {}
            arms = [
                ("cold_reset", t3.get("i_adapt_cold"), s3.get("i_adapt_cold"), 0.0, 0.0),
                ("rag_static", t3.get("i_adapt_rag"), s3.get("i_adapt_rag"), t3.get("recall_hit_rag"), 0.0),
                ("omi_readapt", t3.get("i_adapt_omi"), s3.get("i_adapt_omi"), t3.get("recall_hit_omi"), t3.get("readapt_c_burn")),
            ]
            rows = [
                [
                    arm,
                    f"{t3.get('src_model', '')} → {t3.get('dst_model', '')}",
                    _fmt_val(ia, std=ia_s if multi else None, digits=4),
                    _fmt_val(rh, digits=3),
                    _fmt_val(rc, digits=4),
                ]
                for arm, ia, ia_s, rh, rc in arms
            ]
            parts.append(f"### Track 3 — Cross-Architecture Portability ({b['label']})")
            parts.append(_md_table(["Arm", "Swap", "Post-Swap I_ad", "Recall Hit", "Re-adapt c"], rows))

        if isinstance(tracks.get("track4_pareto"), list):
            rows = []
            std_list = t_std.get("track4_pareto") or {}
            for pt in tracks["track4_pareto"]:
                if not isinstance(pt, dict):
                    continue
                sys_name = str(pt.get("system", ""))
                beta_val = float(pt.get("beta", 0.0))
                sm = std_list.get(f"{sys_name}@{beta_val:.2f}") or {}
                rows.append(
                    [
                        sys_name,
                        f"{beta_val:.2f}",
                        _fmt_val(pt.get("i_rel_total"), std=sm.get("i_rel_total") if multi else None, digits=4),
                        _fmt_val(pt.get("c_burn_total"), std=sm.get("c_burn_total") if multi else None, digits=4),
                        _fmt_val(pt.get("phi_mi_per_c"), std=sm.get("phi_mi_per_c") if multi else None, digits=4),
                        _fmt_val(pt.get("phi_mi_per_joule"), std=sm.get("phi_mi_per_joule") if multi else None, digits=4),
                        _fmt_val(pt.get("net_j_total"), std=sm.get("net_j_total") if multi else None, digits=4),
                    ]
                )
            if rows:
                parts.append(f"### Track 4 — Metabolic Pareto β & Realized MI / Energy ({b['label']})")
                parts.append(_md_table(["System", "β", "Σ I_rel", "Σ c", "Φ (nats/c)", "Φ (nats/J)", "Σ Net J"], rows))

    return parts


def format_diff(paths: list[str], *, tail: int = 0) -> str:
    """Format a compact Markdown/terminal diff over evals, ablations, OmiBench runs, and TraceLogger sessions."""
    bundle = load_artifacts(paths)
    evals, ablations, benchmarks, sessions = (
        bundle["evals"],
        bundle["ablations"],
        bundle["benchmarks"],
        bundle["sessions"],
    )
    if not (evals or ablations or benchmarks or sessions):
        return "No Omi artifacts found (.json / .jsonl)."

    parts: list[str] = []

    if evals:
        parts.append("## Eval Runs (`omi eval`)")
        sum_rows = [
            [
                e["label"],
                e["model"] or e["substrate"],
                e.get("git_sha") or "—",
                _fmt_seed_cell(e),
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
                exp_summary = (evals[idx].get("results_summary") or {}).get(exp) or {}
                std_val = (exp_summary.get(k) or {}).get("std") if (k and isinstance(evals[idx].get("seeds"), list) and len(evals[idx]["seeds"]) > 1) else None
                val_str = _fmt_delta(nums.get(k), base_nums.get(k) if idx > 0 else None, 4, std=std_val) if k else ""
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
                    std_map = (ablations[idx].get("adaptation_ablation_std") or {}).get(v) or {}
                    std_v = std_map.get(metric) if (isinstance(ablations[idx].get("seeds"), list) and len(ablations[idx]["seeds"]) > 1) else None
                    row.append(
                        _fmt_delta(
                            val if isinstance(val, (int, float)) else None,
                            bval if (idx > 0 and isinstance(bval, (int, float))) else None,
                            prec,
                            std=std_v,
                        )
                    )
                a_rows.append(row)
        if a_rows:
            parts.append(_md_table(["Variant", "Metric"] + [a["label"] for a in ablations], a_rows))

        p_rows: list[list[str]] = []
        for a in ablations:
            multi = isinstance(a.get("seeds"), list) and len(a["seeds"]) > 1
            p_std = a.get("pareto_beta_sweep_std") or {}
            for pt in a["pareto_beta_sweep"]:
                if isinstance(pt, dict):
                    b_str = f"{float(pt.get('beta', 0.0)):.2f}"
                    sm = p_std.get(b_str) or {}
                    p_rows.append(
                        [
                            a["label"],
                            b_str,
                            _fmt_val(pt.get("active_action_rate"), std=sm.get("active_action_rate") if multi else None, digits=4),
                            _fmt_val(pt.get("total_fuel_burned"), std=sm.get("total_fuel_burned") if multi else None, digits=4),
                            _fmt_val(pt.get("mean_j"), std=sm.get("mean_j") if multi else None, digits=4),
                        ]
                    )
        if p_rows:
            parts.append(_md_table(["Run", "β", "Active Rate", "Fuel Burned", "Mean J"], p_rows))

    if benchmarks:
        parts.extend(_format_benchmarks(benchmarks))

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
    """Push eval, ablation, OmiBench JSONs, and TraceLogger JSONLs into local Trackio (SQLite/Parquet)."""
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
            config={"substrate": e["substrate"], "model": e["model"], "seed": e["seed"], "seeds": e.get("seeds")},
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
            config={"substrate": a["substrate"], "model": a["model"], "seed": a["seed"], "seeds": a.get("seeds")},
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
                adapt_rows.append(
                    [v, r.get("personal_i_space"), r.get("general_kl_forgetting"), r.get("general_i_space"), r.get("delta_norm"), r.get("eff_lr")]
                )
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

    for b in bundle["benchmarks"]:
        trackio.init(
            project=project,
            name=b["label"],
            group="bench",
            config={"substrate": b["substrate"], "model": b["model"], "seed": b["seed"], "seeds": b.get("seeds")},
            **init_kw,
        )
        b_metrics: dict[str, Any] = {}
        tracks = b["tracks"]
        for tname in ("track1_synchrony", "track2_memory"):
            if isinstance(tracks.get(tname), dict):
                for sys_name, sm in tracks[tname].items():
                    if isinstance(sm, dict):
                        for k, v in _flatten_nums(sm).items():
                            b_metrics[f"bench/{tname}/{sys_name}/{k}"] = v
        if isinstance(tracks.get("track3_portability"), dict):
            for k, v in _flatten_nums(tracks["track3_portability"]).items():
                b_metrics[f"bench/track3_portability/{k}"] = v
        if isinstance(tracks.get("track4_pareto"), list):
            for pt in tracks["track4_pareto"]:
                if isinstance(pt, dict):
                    sys_name = str(pt.get("system", ""))
                    b_tag = f"b{float(pt.get('beta', 0.0)):.2f}"
                    for k, v in _flatten_nums(pt).items():
                        if k != "beta":
                            b_metrics[f"bench/track4_pareto/{sys_name}/{b_tag}/{k}"] = v
        if hasattr(trackio, "Markdown"):
            b_metrics["bench/summary"] = trackio.Markdown("\n\n".join(_format_benchmarks([b])))
        if b_metrics:
            trackio.log(b_metrics, step=0)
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
        "benchmarks": len(bundle["benchmarks"]),
        "sessions": len(bundle["sessions"]),
    }
