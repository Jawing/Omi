"""Zero-dependency local HTML run-diff, ablation, and TraceLogger transcript viewer.

Loads any combination of:
  - ``omi eval --out ...`` JSON reports
  - ``omi ablate --out ...`` JSON reports
  - ``TraceLogger`` ``*.jsonl`` live session traces (``runs/omi_chat/*.jsonl``)

Generates a single self-contained offline HTML report (inline SVG charts, zero CDN
dependencies, client-side drag-and-drop for additional files) so local CPU and remote
Colab GPU runs can be compared side-by-side in any browser.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _safe_json_for_html(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` block."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _display_label(path: Path, base_dir: Path | None = None) -> str:
    if base_dir is not None:
        try:
            return str(path.relative_to(base_dir))
        except ValueError:
            pass
    return path.name


def _collect_candidate_files(paths: list[str]) -> list[tuple[Path, Path | None]]:
    """Expand file/directory arguments into a deduplicated, sorted list of ``.json``/``.jsonl`` files."""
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
            candidates = sorted(
                (c for c in base.rglob("*") if c.is_file() and c.suffix.lower() in {".json", ".jsonl"}),
                key=lambda x: str(x.relative_to(base)),
            )
            for c in candidates:
                rc = c.resolve()
                if rc not in seen:
                    seen.add(rc)
                    found.append((rc, base))
    return found


def _parse_json_file(path: Path, label: str) -> tuple[str | None, dict[str, Any] | None]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    if isinstance(data.get("results"), list) and "all_passed" in data:
        return "eval", {
            "label": label,
            "path": str(path),
            "substrate": str(data.get("substrate", "")),
            "model": str(data.get("model", data.get("substrate", ""))),
            "seed": data.get("seed"),
            "all_passed": bool(data.get("all_passed", False)),
            "passed_count": int(data.get("passed_count", sum(1 for r in data["results"] if isinstance(r, dict) and r.get("passed")))),
            "total": int(data.get("total", len(data["results"]))),
            "results": data["results"],
        }
    if isinstance(data.get("adaptation_ablation"), list) or isinstance(data.get("pareto_beta_sweep"), list):
        return "ablation", {
            "label": label,
            "path": str(path),
            "substrate": str(data.get("substrate", "")),
            "model": str(data.get("model", data.get("substrate", ""))),
            "seed": data.get("seed"),
            "adaptation_ablation": data.get("adaptation_ablation", []),
            "pareto_beta_sweep": data.get("pareto_beta_sweep", []),
        }
    return None, None


def _parse_jsonl_file(path: Path, label: str) -> dict[str, Any] | None:
    events: list[dict[str, Any]] = []
    node_ids: list[str] = []
    seen_nodes: set[str] = set()
    models: list[str] = []
    seen_models: set[str] = set()

    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict) or "event" not in rec:
                    continue
                nid = str(rec.get("node_id", "local"))
                if nid not in seen_nodes:
                    seen_nodes.add(nid)
                    node_ids.append(nid)
                mid = str(rec.get("model_id", "") or "")
                if mid and mid not in seen_models:
                    seen_models.add(mid)
                    models.append(mid)
                events.append(rec)
    except OSError:
        return None

    if not events:
        return None

    return {
        "label": label,
        "path": str(path),
        "node_ids": node_ids,
        "models": models,
        "event_count": len(events),
        "events": events,
    }


def load_artifacts(paths: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Load and classify Omi eval JSONs, ablation JSONs, and TraceLogger JSONLs."""
    evals: list[dict[str, Any]] = []
    ablations: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []

    for path, base in _collect_candidate_files(paths):
        label = _display_label(path, base)
        if path.suffix.lower() == ".jsonl":
            sess = _parse_jsonl_file(path, label)
            if sess is not None:
                sessions.append(sess)
        else:
            kind, parsed = _parse_json_file(path, label)
            if kind == "eval" and parsed is not None:
                evals.append(parsed)
            elif kind == "ablation" and parsed is not None:
                ablations.append(parsed)

    return {
        "evals": evals,
        "ablations": ablations,
        "sessions": sessions,
    }


def build_report_html(
    paths: list[str],
    *,
    out_path: str | None = None,
    title: str = "Omi — Experiment & Trace Viewer",
) -> str:
    """Build a self-contained interactive HTML report from eval, ablation, and trace artifacts."""
    bundle = load_artifacts(paths)
    payload_json = _safe_json_for_html(bundle)
    safe_title = (
        title.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    html = _HTML_TEMPLATE.replace("__OMI_TITLE__", safe_title).replace("__OMI_DATA_JSON__", payload_json)

    if out_path:
        abs_out = os.path.abspath(out_path)
        parent = os.path.dirname(abs_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(abs_out, "w", encoding="utf-8") as f:
            f.write(html)
    return html


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__OMI_TITLE__</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #eef0fa;
      --bg-subtle: #e3e7f6;
      --surface: #ffffff;
      --surface-tint: #f7f8fd;
      --border: #d4daf0;
      --border-strong: #b6c0e3;
      --ink: #2c3149;
      --ink-soft: #565f82;
      --ink-muted: #7b83a4;
      --code-bg: #eaedf9;
      --omi-brand: #7d8ae0;
      --omi-on-brand: #ffffff;
      --space: #5866c2;
      --space-soft: #eceffd;
      --time: #3b7c6e;
      --time-soft: #ebf6f2;
      --energy: #b07d27;
      --energy-soft: #fbf4e4;
      --clay: #b8586a;
      --clay-soft: #faedf0;
      --shadow-sm: 0 1px 2px rgba(44, 49, 73, 0.04), 0 4px 14px rgba(44, 49, 73, 0.05);
      --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    :root[data-theme="dark"] {
      color-scheme: dark;
      --bg: #171a28;
      --bg-subtle: #1f2336;
      --surface: #22273b;
      --surface-tint: #1b1f30;
      --border: #313854;
      --border-strong: #465075;
      --ink: #e6e9fb;
      --ink-soft: #b2bada;
      --ink-muted: #828bae;
      --code-bg: #292f47;
      --omi-brand: #a8b3fa;
      --omi-on-brand: #171a28;
      --space: #a8b3fa;
      --space-soft: #282f4e;
      --time: #8ac3b5;
      --time-soft: #1d312e;
      --energy: #e3b868;
      --energy-soft: #362e1e;
      --clay: #e38b9a;
      --clay-soft: #3a232a;
      --shadow-sm: 0 2px 10px rgba(0, 0, 0, 0.28);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.45;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      box-shadow: var(--shadow-sm);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand-dot {
      width: 12px;
      height: 12px;
      border-radius: 50%;
      background: var(--omi-brand);
      box-shadow: 0 0 0 4px var(--space-soft);
    }
    .brand h1 {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .brand-sub {
      color: var(--ink-muted);
      font-size: 12px;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .tabs {
      display: inline-flex;
      background: var(--bg-subtle);
      border-radius: 10px;
      padding: 3px;
      gap: 3px;
    }
    .tab-btn {
      border: none;
      background: transparent;
      color: var(--ink-soft);
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 8px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .tab-btn.active {
      background: var(--surface);
      color: var(--ink);
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }
    .count-pill {
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 1px 6px;
      border-radius: 99px;
      background: var(--space-soft);
      color: var(--space);
    }
    .btn {
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--ink);
      font-family: inherit;
      font-size: 12px;
      font-weight: 600;
      padding: 6px 10px;
      border-radius: 8px;
      cursor: pointer;
    }
    .btn:hover { background: var(--surface-tint); }
    .btn.primary {
      background: var(--omi-brand);
      color: var(--omi-on-brand);
      border-color: transparent;
    }
    main {
      max-width: 1380px;
      margin: 0 auto;
      padding: 18px 20px 40px;
    }
    .drop-banner {
      border: 1.5px dashed var(--border-strong);
      border-radius: 12px;
      padding: 10px 14px;
      margin-bottom: 16px;
      background: var(--surface-tint);
      color: var(--ink-soft);
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 12.5px;
      transition: border-color 0.15s, background 0.15s;
    }
    .drop-banner.dragover {
      border-color: var(--omi-brand);
      background: var(--space-soft);
      color: var(--ink);
    }
    .panel { display: none; }
    .panel.active { display: block; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 16px;
      box-shadow: var(--shadow-sm);
    }
    .card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 12px;
    }
    .card-title {
      font-size: 14px;
      font-weight: 700;
      margin: 0;
    }
    .grid-cards {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .run-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      box-shadow: var(--shadow-sm);
    }
    .run-card .rc-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 6px;
    }
    .run-card .rc-name {
      font-weight: 700;
      font-size: 13px;
      word-break: break-word;
    }
    .run-card .rc-meta {
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-muted);
    }
    .badge {
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 99px;
      white-space: nowrap;
    }
    .badge.pass { background: var(--time-soft); color: var(--time); }
    .badge.fail { background: var(--clay-soft); color: var(--clay); }
    .badge.info { background: var(--space-soft); color: var(--space); }
    .badge.warn { background: var(--energy-soft); color: var(--energy); }
    .controls-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    label.ctrl {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12.5px;
      color: var(--ink-soft);
      font-weight: 600;
    }
    select, input[type="range"] {
      font-family: inherit;
      font-size: 12.5px;
      background: var(--surface-tint);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      padding: 5px 8px;
    }
    .table-wrap { overflow-x: auto; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }
    th {
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--ink-muted);
      background: var(--surface-tint);
      white-space: nowrap;
    }
    tr.clickable { cursor: pointer; }
    tr.clickable:hover td { background: var(--surface-tint); }
    .mono { font-family: var(--font-mono); }
    .delta-pos { color: var(--time); font-family: var(--font-mono); font-size: 11.5px; }
    .delta-neg { color: var(--clay); font-family: var(--font-mono); font-size: 11.5px; }
    .delta-zero { color: var(--ink-muted); font-family: var(--font-mono); font-size: 11.5px; }
    .sub-detail {
      background: var(--surface-tint);
      padding: 10px 14px;
    }
    .sub-detail table { font-size: 12px; }
    .chart-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 14px;
    }
    .svg-box {
      width: 100%;
      overflow-x: auto;
      background: var(--surface-tint);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
    }
    .svg-box svg {
      width: 100%;
      height: auto;
      display: block;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 8px;
      font-size: 12px;
      color: var(--ink-soft);
    }
    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .swatch {
      width: 12px;
      height: 3px;
      border-radius: 2px;
      display: inline-block;
    }
    .metric-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 10px;
    }
    .mpill {
      border: 1px solid var(--border-strong);
      background: var(--surface-tint);
      color: var(--ink-soft);
      font-family: var(--font-mono);
      font-size: 11.5px;
      padding: 4px 9px;
      border-radius: 99px;
      cursor: pointer;
    }
    .mpill.on {
      border-color: transparent;
      color: #ffffff;
    }
    .scrubber {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
    }
    .scrubber input[type="range"] {
      flex: 1;
      min-width: 180px;
      padding: 0;
      border: none;
      background: transparent;
    }
    .transcript-cols {
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
    }
    .transcript-cols.two-col {
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    }
    .t-col-head {
      font-weight: 700;
      font-size: 13px;
      margin-bottom: 8px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .t-list {
      max-height: 620px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding-right: 4px;
    }
    .t-turn {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      background: var(--surface-tint);
      cursor: pointer;
      transition: border-color 0.12s, box-shadow 0.12s;
    }
    .t-turn.selected {
      border-color: var(--omi-brand);
      box-shadow: 0 0 0 2px var(--space-soft);
      background: var(--surface);
    }
    .t-meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--ink-muted);
      margin-bottom: 6px;
    }
    .bubble {
      padding: 7px 10px;
      border-radius: 8px;
      margin-bottom: 6px;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 13px;
    }
    .bubble.in {
      background: var(--bg-subtle);
      color: var(--ink);
    }
    .bubble.out {
      background: var(--space-soft);
      color: var(--ink);
      border-left: 3px solid var(--omi-brand);
    }
    .bubble.quiet {
      background: transparent;
      border: 1px dashed var(--border-strong);
      color: var(--ink-muted);
      font-style: italic;
      font-size: 12px;
    }
    .mem-box {
      margin: 4px 0 6px;
      font-size: 11.5px;
      color: var(--ink-soft);
    }
    .mem-box summary {
      cursor: pointer;
      font-family: var(--font-mono);
      color: var(--time);
    }
    .mem-item {
      margin-top: 4px;
      padding: 4px 8px;
      border-radius: 6px;
      background: var(--time-soft);
      color: var(--ink);
      font-family: var(--font-mono);
      font-size: 11px;
    }
    .m-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--ink-soft);
    }
    .m-kv {
      background: var(--code-bg);
      padding: 2px 6px;
      border-radius: 6px;
    }
    .empty-state {
      text-align: center;
      padding: 36px 20px;
      color: var(--ink-muted);
    }
    .empty-state code {
      background: var(--code-bg);
      padding: 2px 6px;
      border-radius: 5px;
      font-family: var(--font-mono);
      color: var(--ink);
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-dot"></div>
      <div>
        <h1>__OMI_TITLE__</h1>
        <div class="brand-sub">Offline run-diff, Pareto &beta; ablations &amp; synchronized TraceLogger transcript inspector</div>
      </div>
    </div>
    <div class="header-actions">
      <div class="tabs" role="tablist">
        <button class="tab-btn active" data-tab="evals">Eval Diff <span class="count-pill" id="cnt-evals">0</span></button>
        <button class="tab-btn" data-tab="ablations">Ablations &amp; &beta; <span class="count-pill" id="cnt-ablations">0</span></button>
        <button class="tab-btn" data-tab="sessions">Traces &amp; Transcripts <span class="count-pill" id="cnt-sessions">0</span></button>
      </div>
      <label class="btn" style="cursor:pointer;">
        + Load Files
        <input id="file-picker" type="file" accept=".json,.jsonl" multiple style="display:none;" />
      </label>
      <button class="btn" id="theme-btn" title="Toggle Light / Dark">Theme</button>
    </div>
  </header>

  <main>
    <div class="drop-banner" id="drop-zone">
      <span><strong>Tip:</strong> Drag &amp; drop extra <code>eval_*.json</code>, <code>ablate_*.json</code>, or <code>runs/omi_chat/*.jsonl</code> files anywhere on this bar to diff live without re-running Python.</span>
      <span id="drop-status" class="mono"></span>
    </div>

    <section class="panel active" id="panel-evals"></section>
    <section class="panel" id="panel-ablations"></section>
    <section class="panel" id="panel-sessions"></section>
  </main>

  <script id="omi-data" type="application/json">__OMI_DATA_JSON__</script>
  <script>
    (function () {
      const DATA = JSON.parse(document.getElementById("omi-data").textContent || '{"evals":[],"ablations":[],"sessions":[]}');
      const PALETTE = ["#5866c2", "#3b7c6e", "#b07d27", "#b8586a", "#7b52ab", "#2f7fa3", "#c46c3b"];
      const METRIC_DEFS = [
        { key: "i_space", label: "I_space", color: "#5866c2", get: (e) => num(e.metrics && e.metrics.i_space) },
        { key: "i_speech", label: "I_speech", color: "#7b52ab", get: (e) => num(e.metrics && e.metrics.i_speech) },
        { key: "i_adapt", label: "I_adapt", color: "#2f7fa3", get: (e) => num(e.metrics && e.metrics.i_adapt) },
        { key: "i_time", label: "I_time", color: "#3b7c6e", get: (e) => num(e.metrics && e.metrics.i_time) },
        { key: "j_net", label: "J_net", color: "#c46c3b", get: (e) => num(e.metrics && e.metrics.j_net) },
        { key: "c_burn", label: "c_burn", color: "#b8586a", get: (e) => num(e.metrics && e.metrics.c_burn) },
        { key: "energy", label: "Energy", color: "#b07d27", get: (e) => num(e.metrics && e.metrics.energy) },
        { key: "reply_p", label: "Reply%", color: "#4b88a2", get: (e) => num(e.metrics && e.metrics.incoming_speak_prob) },
        { key: "delta_norm", label: "||dpsi||", color: "#8c6bb1", get: (e) => num(e.delta_norm) },
        { key: "kl_space", label: "KL", color: "#c94c4c", get: (e) => num(e.metrics && e.metrics.kl_space) },
      ];

      const state = {
        tab: "evals",
        evalBaseIdx: 0,
        expandedExp: {},
        ablBaseIdx: 0,
        sessAIdx: 0,
        sessBIdx: -1,
        nodeFilter: "__all__",
        activeMetrics: new Set(["i_space", "i_time", "j_net", "energy"]),
        selectedTurn: 0,
      };

      function num(v) {
        return typeof v === "number" && Number.isFinite(v) ? v : null;
      }
      function fmt(v, digits = 3) {
        if (v === null || v === undefined) return "—";
        if (typeof v === "boolean") return v ? "true" : "false";
        if (typeof v === "number") {
          if (!Number.isFinite(v)) return "—";
          if (Math.abs(v) > 0 && Math.abs(v) < 0.0005) return v.toExponential(1);
          return Number.isInteger(v) ? String(v) : v.toFixed(digits);
        }
        return String(v);
      }
      function fmtDelta(v, base, digits = 3) {
        if (typeof v !== "number" || typeof base !== "number" || !Number.isFinite(v) || !Number.isFinite(base)) return "";
        const d = v - base;
        if (Math.abs(d) < 1e-9) return '<span class="delta-zero">(&plusmn;0)</span>';
        const cls = d > 0 ? "delta-pos" : "delta-neg";
        const sign = d > 0 ? "+" : "";
        return '<span class="' + cls + '">(' + sign + d.toFixed(digits) + ")</span>";
      }
      function esc(s) {
        return String(s == null ? "" : s)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }
      function flattenObj(obj, prefix = "", out = {}) {
        if (!obj || typeof obj !== "object") return out;
        for (const [k, v] of Object.entries(obj)) {
          if (k === "experiment" || k === "passed") continue;
          const key = prefix ? prefix + "." + k : k;
          if (v !== null && typeof v === "object" && !Array.isArray(v)) {
            flattenObj(v, key, out);
          } else {
            out[key] = v;
          }
        }
        return out;
      }

      // Theme toggle
      const themeBtn = document.getElementById("theme-btn");
      themeBtn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", cur);
      });

      // Tabs
      document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.tab = btn.dataset.tab;
          syncTabs();
        });
      });

      function syncTabs() {
        document.getElementById("cnt-evals").textContent = String(DATA.evals.length);
        document.getElementById("cnt-ablations").textContent = String(DATA.ablations.length);
        document.getElementById("cnt-sessions").textContent = String(DATA.sessions.length);
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === state.tab));
        document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + state.tab));
      }

      // Auto-select first non-empty tab on initial load
      if (DATA.evals.length === 0) {
        if (DATA.ablations.length > 0) state.tab = "ablations";
        else if (DATA.sessions.length > 0) state.tab = "sessions";
      }
      if (DATA.sessions.length >= 2) {
        state.sessBIdx = 1;
      }

      // Client-side file ingestion (drag & drop + file picker)
      async function ingestFiles(fileList) {
        let added = 0;
        for (const file of fileList) {
          const text = await file.text();
          if (file.name.toLowerCase().endsWith(".jsonl")) {
            const events = [];
            const nodes = new Set();
            const models = new Set();
            for (const line of text.split(/\\r?\\n/)) {
              const s = line.trim();
              if (!s) continue;
              try {
                const rec = JSON.parse(s);
                if (rec && typeof rec === "object" && "event" in rec) {
                  events.push(rec);
                  nodes.add(String(rec.node_id || "local"));
                  if (rec.model_id) models.add(String(rec.model_id));
                }
              } catch (_) {}
            }
            if (events.length > 0) {
              DATA.sessions.push({
                label: file.name,
                path: file.name,
                node_ids: Array.from(nodes),
                models: Array.from(models),
                event_count: events.length,
                events,
              });
              if (DATA.sessions.length === 2 && state.sessBIdx < 0) state.sessBIdx = 1;
              added++;
            }
          } else {
            try {
              const obj = JSON.parse(text);
              if (obj && typeof obj === "object") {
                if (Array.isArray(obj.results) && "all_passed" in obj) {
                  DATA.evals.push({
                    label: file.name,
                    path: file.name,
                    substrate: String(obj.substrate || ""),
                    model: String(obj.model || obj.substrate || ""),
                    seed: obj.seed,
                    all_passed: Boolean(obj.all_passed),
                    passed_count: Number(obj.passed_count || 0),
                    total: Number(obj.total || obj.results.length),
                    results: obj.results,
                  });
                  added++;
                } else if (Array.isArray(obj.adaptation_ablation) || Array.isArray(obj.pareto_beta_sweep)) {
                  DATA.ablations.push({
                    label: file.name,
                    path: file.name,
                    substrate: String(obj.substrate || ""),
                    model: String(obj.model || obj.substrate || ""),
                    seed: obj.seed,
                    adaptation_ablation: obj.adaptation_ablation || [],
                    pareto_beta_sweep: obj.pareto_beta_sweep || [],
                  });
                  added++;
                }
              }
            } catch (_) {}
          }
        }
        const st = document.getElementById("drop-status");
        st.textContent = added > 0 ? "Loaded +" + added + " file(s)" : "No recognized Omi artifacts in drop";
        renderAll();
      }

      const dropZone = document.getElementById("drop-zone");
      ["dragenter", "dragover"].forEach((ev) => {
        dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
      });
      ["dragleave", "drop"].forEach((ev) => {
        dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("dragover"); });
      });
      dropZone.addEventListener("drop", (e) => {
        if (e.dataTransfer && e.dataTransfer.files) ingestFiles(e.dataTransfer.files);
      });
      document.getElementById("file-picker").addEventListener("change", (e) => {
        if (e.target.files) ingestFiles(e.target.files);
        e.target.value = "";
      });

      // =======================================================================
      // TAB 1: EVAL DIFF
      // =======================================================================
      function headlineForExp(r) {
        if (!r) return "—";
        const name = r.experiment || "";
        if (name === "pause_vs_ghosting") {
          return "err=" + fmt(r.telescoping_tick_invariance_err, 5) + ", I_t=" + fmt(r.informed_pause && r.informed_pause.arrival_i_time_3d, 2);
        }
        if (name === "coherent_vs_noise") {
          return "J=" + fmt(r.coherent && r.coherent.mean_j_net, 3) + " vs " + fmt(r.random_noise && r.random_noise.mean_j_net, 3);
        }
        if (name === "spam_and_repetition_immunity") {
          return "I_sp=" + fmt(r.late_mean_i_space, 3) + ", J=" + fmt(r.late_mean_j_net, 3);
        }
        if (name === "closed_loop_speech_vs_ignored") {
          return "P(sp)=" + fmt(r.interactive_partner && r.interactive_partner.final_incoming_speak_prob, 2) + " vs " + fmt(r.ignored_monologue && r.ignored_monologue.final_incoming_speak_prob, 2);
        }
        if (name === "idle_consolidation_and_drift_recovery") {
          return "drift=" + fmt(r.drifted_i_time, 2) + " -> rec=" + fmt(r.recovered_i_time, 2);
        }
        const flat = flattenObj(r);
        const firstNums = Object.entries(flat).filter(([, v]) => typeof v === "number").slice(0, 2);
        return firstNums.map(([k, v]) => k.split(".").pop() + "=" + fmt(v, 3)).join(", ") || "ok";
      }

      function renderEvals() {
        const el = document.getElementById("panel-evals");
        if (DATA.evals.length === 0) {
          el.innerHTML = '<div class="card empty-state">No <code>omi eval</code> reports loaded yet.<br/>Run <code>uv run omi eval --out runs/eval.json</code> and re-run <code>uv run omi view</code>, or drop a JSON file above.</div>';
          return;
        }
        if (state.evalBaseIdx >= DATA.evals.length) state.evalBaseIdx = 0;

        const cardsHtml = DATA.evals.map((run, idx) => {
          const cls = run.all_passed ? "pass" : "fail";
          return (
            '<div class="run-card">' +
              '<div class="rc-head">' +
                '<div class="rc-name">' + esc(run.label) + '</div>' +
                '<span class="badge ' + cls + '">' + run.passed_count + "/" + run.total + (run.all_passed ? " PASS" : " FAIL") + '</span>' +
              '</div>' +
              '<div class="rc-meta">model: ' + esc(run.model || "—") + "<br/>substrate: " + esc(run.substrate || "—") + " &middot; seed: " + esc(run.seed ?? "—") + (idx === state.evalBaseIdx ? " &middot; <strong>BASELINE</strong>" : "") + '</div>' +
            '</div>'
          );
        }).join("");

        const expNames = [];
        const seen = new Set();
        for (const run of DATA.evals) {
          for (const r of run.results || []) {
            if (r && r.experiment && !seen.has(r.experiment)) {
              seen.add(r.experiment);
              expNames.push(r.experiment);
            }
          }
        }

        const byRun = DATA.evals.map((run) => {
          const m = {};
          for (const r of run.results || []) if (r && r.experiment) m[r.experiment] = r;
          return m;
        });

        let rowsHtml = "";
        for (const exp of expNames) {
          const isOpen = !!state.expandedExp[exp];
          rowsHtml += '<tr class="clickable" data-exp="' + esc(exp) + '">';
          rowsHtml += '<td><span class="mono">' + (isOpen ? "&#9662; " : "&#9656; ") + esc(exp) + '</span></td>';
          for (let i = 0; i < DATA.evals.length; i++) {
            const r = byRun[i][exp];
            if (!r) {
              rowsHtml += '<td class="mono">—</td>';
            } else {
              const cls = r.passed ? "pass" : "fail";
              rowsHtml += '<td><span class="badge ' + cls + '">' + (r.passed ? "PASS" : "FAIL") + '</span> <span class="mono" style="font-size:11.5px;color:var(--ink-soft);">' + esc(headlineForExp(r)) + '</span></td>';
            }
          }
          rowsHtml += "</tr>";

          if (isOpen) {
            const allKeys = new Set();
            const flatPerRun = DATA.evals.map((_, i) => {
              const f = flattenObj(byRun[i][exp] || {});
              Object.keys(f).forEach((k) => allKeys.add(k));
              return f;
            });
            const baseFlat = flatPerRun[state.evalBaseIdx] || {};
            let subRows = "";
            for (const k of Array.from(allKeys).sort()) {
              subRows += "<tr><td class='mono'>" + esc(k) + "</td>";
              for (let i = 0; i < DATA.evals.length; i++) {
                const v = flatPerRun[i][k];
                const d = i !== state.evalBaseIdx ? " " + fmtDelta(v, baseFlat[k], 4) : "";
                subRows += "<td class='mono'>" + esc(fmt(v, 4)) + d + "</td>";
              }
              subRows += "</tr>";
            }
            rowsHtml += '<tr><td colspan="' + (DATA.evals.length + 1) + '" class="sub-detail"><table><thead><tr><th>Metric</th>' + DATA.evals.map((r) => "<th>" + esc(r.label) + "</th>").join("") + '</tr></thead><tbody>' + subRows + '</tbody></table></td></tr>';
          }
        }

        const baseOpts = DATA.evals.map((r, i) => '<option value="' + i + '"' + (i === state.evalBaseIdx ? " selected" : "") + ">" + esc(r.label) + " (" + esc(r.model) + ")</option>").join("");

        el.innerHTML =
          '<div class="grid-cards">' + cardsHtml + '</div>' +
          '<div class="card">' +
            '<div class="card-header">' +
              '<h2 class="card-title">9-Experiment Basis Verification Matrix (click any row to inspect &Delta;)</h2>' +
              '<label class="ctrl">Baseline Run: <select id="eval-base-sel">' + baseOpts + '</select></label>' +
            '</div>' +
            '<div class="table-wrap"><table><thead><tr><th>Experiment</th>' +
              DATA.evals.map((r, i) => "<th>" + esc(r.label) + (i === state.evalBaseIdx ? " (Base)" : "") + "</th>").join("") +
            '</tr></thead><tbody>' + rowsHtml + '</tbody></table></div>' +
          '</div>';

        const sel = document.getElementById("eval-base-sel");
        if (sel) sel.addEventListener("change", (e) => { state.evalBaseIdx = Number(e.target.value); renderEvals(); });
        el.querySelectorAll("tr[data-exp]").forEach((tr) => {
          tr.addEventListener("click", () => {
            const k = tr.dataset.exp;
            state.expandedExp[k] = !state.expandedExp[k];
            renderEvals();
          });
        });
      }

      // =======================================================================
      // TAB 2: ABLATIONS & PARETO BETA
      // =======================================================================
      function buildParetoSvg(runs, yKey, yLabel) {
        const W = 520, H = 240, padL = 52, padR = 20, padT = 20, padB = 36;
        const allX = [], allY = [];
        runs.forEach((run) => {
          (run.pareto_beta_sweep || []).forEach((pt) => {
            if (typeof pt.beta === "number") allX.push(pt.beta);
            if (typeof pt[yKey] === "number") allY.push(pt[yKey]);
          });
        });
        if (allX.length === 0 || allY.length === 0) return '<div class="empty-state">No Pareto sweep points.</div>';

        const xMin = Math.min(...allX), xMax = Math.max(...allX);
        const yMin = Math.min(0, Math.min(...allY));
        const yMax = Math.max(1e-6, Math.max(...allY) * 1.12);
        const xSpan = Math.max(1e-6, xMax - xMin);
        const ySpan = Math.max(1e-6, yMax - yMin);
        const sx = (x) => (xMax === xMin ? (padL + W - padR) / 2 : padL + ((x - xMin) / xSpan) * (W - padL - padR));
        const sy = (y) => H - padB - ((y - yMin) / ySpan) * (H - padT - padB);

        let grid = "";
        for (let t = 0; t <= 4; t++) {
          const val = yMin + (ySpan * t) / 4;
          const yy = sy(val);
          grid += '<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yy.toFixed(1) + '" stroke="var(--border)" stroke-dasharray="3,3"/>';
          grid += '<text x="' + (padL - 8) + '" y="' + (yy + 4).toFixed(1) + '" text-anchor="end" font-size="10.5" fill="var(--ink-muted)" font-family="var(--font-mono)">' + val.toFixed(2) + '</text>';
        }
        const uniqX = Array.from(new Set(allX)).sort((a, b) => a - b);
        uniqX.forEach((bx) => {
          const xx = sx(bx);
          grid += '<line x1="' + xx.toFixed(1) + '" y1="' + padT + '" x2="' + xx.toFixed(1) + '" y2="' + (H - padB) + '" stroke="var(--border)" stroke-dasharray="2,3"/>';
          grid += '<text x="' + xx.toFixed(1) + '" y="' + (H - padB + 16) + '" text-anchor="middle" font-size="10.5" fill="var(--ink-muted)" font-family="var(--font-mono)">&beta;=' + bx.toFixed(2) + '</text>';
        });

        let paths = "";
        runs.forEach((run, idx) => {
          const col = PALETTE[idx % PALETTE.length];
          const pts = (run.pareto_beta_sweep || []).slice().sort((a, b) => a.beta - b.beta);
          if (!pts.length) return;
          const d = pts.map((p, k) => (k === 0 ? "M" : "L") + sx(p.beta).toFixed(1) + "," + sy(p[yKey]).toFixed(1)).join(" ");
          paths += '<path d="' + d + '" fill="none" stroke="' + col + '" stroke-width="2.4" stroke-linejoin="round"/>';
          pts.forEach((p) => {
            const cx = sx(p.beta).toFixed(1), cy = sy(p[yKey]).toFixed(1);
            paths += '<circle cx="' + cx + '" cy="' + cy + '" r="4.2" fill="' + col + '" stroke="var(--surface)" stroke-width="1.5"><title>' + esc(run.label) + " | beta=" + p.beta + " | " + yLabel + "=" + fmt(p[yKey], 4) + '</title></circle>';
          });
        });

        return (
          '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(yLabel) + '">' +
            grid +
            '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="var(--border-strong)"/>' +
            '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="var(--border-strong)"/>' +
            paths +
            '<text x="' + padL + '" y="13" font-size="11.5" font-weight="700" fill="var(--ink)">' + esc(yLabel) + ' vs. &beta;</text>' +
          '</svg>'
        );
      }

      function renderAblations() {
        const el = document.getElementById("panel-ablations");
        if (DATA.ablations.length === 0) {
          el.innerHTML = '<div class="card empty-state">No <code>omi ablate</code> reports loaded yet.<br/>Run <code>uv run omi ablate --out runs/ablate.json</code> and re-run <code>uv run omi view</code>, or drop a JSON file above.</div>';
          return;
        }
        if (state.ablBaseIdx >= DATA.ablations.length) state.ablBaseIdx = 0;

        const variants = [];
        const vSeen = new Set();
        const byRun = DATA.ablations.map((run) => {
          const m = {};
          for (const row of run.adaptation_ablation || []) {
            if (row && row.variant) {
              m[row.variant] = row;
              if (!vSeen.has(row.variant)) { vSeen.add(row.variant); variants.push(row.variant); }
            }
          }
          return m;
        });

        const baseMap = byRun[state.ablBaseIdx] || {};
        const cols = ["personal_i_space", "general_kl_forgetting", "general_i_space", "delta_norm"];
        let adaptRows = "";
        for (const v of variants) {
          for (const c of cols) {
            adaptRows += "<tr><td class='mono'>" + esc(v) + "</td><td class='mono'>" + esc(c) + "</td>";
            for (let i = 0; i < DATA.ablations.length; i++) {
              const val = byRun[i][v] ? byRun[i][v][c] : null;
              const bval = baseMap[v] ? baseMap[v][c] : null;
              const d = i !== state.ablBaseIdx ? " " + fmtDelta(val, bval, 4) : "";
              adaptRows += "<td class='mono'>" + esc(fmt(val, 4)) + d + "</td>";
            }
            adaptRows += "</tr>";
          }
        }

        const legendHtml = DATA.ablations.map((r, i) =>
          '<span class="legend-item"><span class="swatch" style="background:' + PALETTE[i % PALETTE.length] + '"></span>' + esc(r.label) + " (" + esc(r.model) + ")</span>"
        ).join("");

        let paretoTable = "";
        DATA.ablations.forEach((run) => {
          (run.pareto_beta_sweep || []).forEach((pt) => {
            paretoTable +=
              "<tr><td>" + esc(run.label) + "</td><td class='mono'>" + fmt(pt.beta, 2) +
              "</td><td class='mono'>" + fmt(pt.active_action_rate, 4) +
              "</td><td class='mono'>" + fmt(pt.express_rate_hz, 5) +
              "</td><td class='mono'>" + fmt(pt.total_fuel_burned, 4) +
              "</td><td class='mono'>" + fmt(pt.mean_j, 4) + "</td></tr>";
          });
        });

        const baseOpts = DATA.ablations.map((r, i) => '<option value="' + i + '"' + (i === state.ablBaseIdx ? " selected" : "") + ">" + esc(r.label) + "</option>").join("");

        el.innerHTML =
          '<div class="card">' +
            '<div class="card-header">' +
              '<h2 class="card-title">Adaptation Ablation (Regularized KL + Weight Decay vs. Frozen vs. Unconstrained MLE)</h2>' +
              '<label class="ctrl">Baseline Run: <select id="abl-base-sel">' + baseOpts + '</select></label>' +
            '</div>' +
            '<div class="table-wrap"><table><thead><tr><th>Variant</th><th>Metric</th>' +
              DATA.ablations.map((r, i) => "<th>" + esc(r.label) + (i === state.ablBaseIdx ? " (Base)" : "") + "</th>").join("") +
            '</tr></thead><tbody>' + adaptRows + '</tbody></table></div>' +
          '</div>' +
          '<div class="card">' +
            '<div class="card-header"><h2 class="card-title">Pareto &beta; Frontier Curves</h2></div>' +
            '<div class="chart-grid">' +
              '<div class="svg-box">' + buildParetoSvg(DATA.ablations, "active_action_rate", "Active Action Rate") + '</div>' +
              '<div class="svg-box">' + buildParetoSvg(DATA.ablations, "total_fuel_burned", "Total Fuel Burned") + '</div>' +
            '</div>' +
            '<div class="legend">' + legendHtml + '</div>' +
            '<div class="table-wrap" style="margin-top:12px;"><table><thead><tr><th>Run</th><th>&beta;</th><th>Active Rate</th><th>Express Hz</th><th>Fuel Burned</th><th>Mean J</th></tr></thead><tbody>' + paretoTable + '</tbody></table></div>' +
          '</div>';

        const sel = document.getElementById("abl-base-sel");
        if (sel) sel.addEventListener("change", (e) => { state.ablBaseIdx = Number(e.target.value); renderAblations(); });
      }

      // =======================================================================
      // TAB 3: SESSION TRACES & SIDE-BY-SIDE TRANSCRIPTS
      // =======================================================================
      function filterEvents(sess) {
        if (!sess) return [];
        if (state.nodeFilter === "__all__") return sess.events || [];
        return (sess.events || []).filter((e) => String(e.node_id || "local") === state.nodeFilter);
      }

      function buildTraceSvg(evA, evB) {
        const W = 980, H = 260, padL = 54, padR = 24, padT = 18, padB = 34;
        const maxLen = Math.max(evA.length, evB ? evB.length : 0);
        if (maxLen === 0) return '<div class="empty-state">No trace events for selected filter.</div>';

        const activeDefs = METRIC_DEFS.filter((d) => state.activeMetrics.has(d.key));
        const ys = [];
        const extract = (evs, d) => evs.map((e, i) => ({ i, y: d.get(e) })).filter((p) => p.y !== null);
        activeDefs.forEach((d) => {
          extract(evA, d).forEach((p) => ys.push(p.y));
          if (evB) extract(evB, d).forEach((p) => ys.push(p.y));
        });
        const yMinRaw = ys.length ? Math.min(...ys) : -1;
        const yMaxRaw = ys.length ? Math.max(...ys) : 1;
        const yPad = Math.max(0.1, (yMaxRaw - yMinRaw) * 0.12);
        const yMin = yMinRaw - yPad;
        const yMax = yMaxRaw + yPad;
        const sx = (i) => maxLen <= 1 ? (padL + W - padR) / 2 : padL + (i / (maxLen - 1)) * (W - padL - padR);
        const sy = (y) => H - padB - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * (H - padT - padB);

        let grid = "";
        for (let t = 0; t <= 4; t++) {
          const val = yMin + ((yMax - yMin) * t) / 4;
          const yy = sy(val);
          grid += '<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yy.toFixed(1) + '" stroke="var(--border)" stroke-dasharray="3,3"/>';
          grid += '<text x="' + (padL - 8) + '" y="' + (yy + 4).toFixed(1) + '" text-anchor="end" font-size="10.5" fill="var(--ink-muted)" font-family="var(--font-mono)">' + val.toFixed(2) + '</text>';
        }
        if (yMin < 0 && yMax > 0) {
          const y0 = sy(0);
          grid += '<line x1="' + padL + '" y1="' + y0.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y0.toFixed(1) + '" stroke="var(--border-strong)" stroke-width="1.2"/>';
        }

        // Cursor line for selectedTurn
        const selIdx = Math.min(state.selectedTurn, maxLen - 1);
        const cxSel = sx(selIdx);
        let cursor = '<line x1="' + cxSel.toFixed(1) + '" y1="' + padT + '" x2="' + cxSel.toFixed(1) + '" y2="' + (H - padB) + '" stroke="var(--omi-brand)" stroke-width="1.8" stroke-dasharray="4,3"/>';

        let series = "";
        const drawSeries = (evs, dashed) => {
          activeDefs.forEach((d) => {
            const pts = extract(evs, d);
            if (!pts.length) return;
            const pathD = pts.map((p, k) => (k === 0 ? "M" : "L") + sx(p.i).toFixed(1) + "," + sy(p.y).toFixed(1)).join(" ");
            series += '<path d="' + pathD + '" fill="none" stroke="' + d.color + '" stroke-width="' + (dashed ? "1.8" : "2.2") + '"' + (dashed ? ' stroke-dasharray="6,4" opacity="0.82"' : "") + '/>';
            pts.forEach((p) => {
              const r = p.i === selIdx ? 4.4 : 2.7;
              series += '<circle class="pt-click" data-idx="' + p.i + '" cx="' + sx(p.i).toFixed(1) + '" cy="' + sy(p.y).toFixed(1) + '" r="' + r + '" fill="' + d.color + '" style="cursor:pointer;"><title>' + (dashed ? "Run B" : "Run A") + " #" + (p.i + 1) + " | " + d.label + "=" + fmt(p.y, 4) + '</title></circle>';
            });
          });
        };
        drawSeries(evA, false);
        if (evB) drawSeries(evB, true);

        // Event markers on bottom rail for Run A
        let markers = "";
        evA.forEach((e, i) => {
          const x = sx(i).toFixed(1);
          const col = e.event === "consolidate" ? "#3b7c6e" : e.event === "spontaneous" ? "#b07d27" : "#5866c2";
          markers += '<rect class="pt-click" data-idx="' + i + '" x="' + (Number(x) - 3) + '" y="' + (H - padB + 6) + '" width="6" height="6" rx="1.5" fill="' + col + '" style="cursor:pointer;"><title>Event #' + (i + 1) + ": " + esc(e.event) + '</title></rect>';
        });
        const tickStep = Math.max(1, Math.ceil(maxLen / 10));
        for (let i = 0; i < maxLen; i += tickStep) {
          markers += '<text x="' + sx(i).toFixed(1) + '" y="' + (H - 6) + '" text-anchor="middle" font-size="10" fill="var(--ink-muted)" font-family="var(--font-mono)">#' + (i + 1) + '</text>';
        }

        return (
          '<svg viewBox="0 0 ' + W + " " + H + '">' +
            grid + cursor + series + markers +
            '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="var(--border-strong)"/>' +
            '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="var(--border-strong)"/>' +
          '</svg>'
        );
      }

      function renderTurnCard(ev, idx, otherEv) {
        const m = ev.metrics || {};
        const om = otherEv && otherEv.metrics ? otherEv.metrics : null;
        const selected = idx === state.selectedTurn ? " selected" : "";
        const evKind = ev.event || "turn";
        const kindBadge = evKind === "consolidate" ? "pass" : evKind === "spontaneous" ? "warn" : "info";
        const mode = m.mode || ev.omi_mode || "—";

        let body = "";
        if (ev.text) {
          body += '<div class="bubble in"><strong>' + esc(ev.sender || "You") + ':</strong> ' + esc(ev.text) + '</div>';
        }
        const mems = Array.isArray(ev.retrieved_memories) ? ev.retrieved_memories : [];
        if (mems.length > 0) {
          body += '<details class="mem-box"><summary>Retrieved ' + mems.length + ' memor' + (mems.length === 1 ? "y" : "ies") + '</summary>' +
            mems.map((mt) => '<div class="mem-item">' + esc(mt) + '</div>').join("") +
          '</details>';
        }
        if (ev.reply) {
          body += '<div class="bubble out"><strong>omi' + (evKind === "spontaneous" ? " (spontaneous)" : "") + ':</strong> ' + esc(ev.reply) + '</div>';
        } else if (evKind === "consolidate") {
          body += '<div class="bubble quiet">Quiet idle consolidation inside hold_silence (pure update energy, zero external MI)</div>';
        } else {
          body += '<div class="bubble quiet">hold_silence (no outward reply)</div>';
        }

        const kv = (lbl, val, oval, d = 3) =>
          '<span class="m-kv">' + lbl + "=" + fmt(val, d) + (om ? " " + fmtDelta(val, oval, d) : "") + "</span>";

        const strip =
          '<div class="m-strip">' +
            kv("I_sp", m.i_space, om && om.i_space) +
            kv("I_s", m.i_speech, om && om.i_speech) +
            kv("I_ad", m.i_adapt, om && om.i_adapt) +
            kv("I_t", m.i_time, om && om.i_time) +
            kv("J", m.j_net, om && om.j_net) +
            kv("c", m.c_burn, om && om.c_burn, 4) +
            kv("E", m.energy, om && om.energy, 2) +
            kv("Reply%", typeof m.incoming_speak_prob === "number" ? m.incoming_speak_prob * 100 : null, om && typeof om.incoming_speak_prob === "number" ? om.incoming_speak_prob * 100 : null, 0) +
            (typeof ev.delta_norm === "number" ? kv("||dpsi||", ev.delta_norm, otherEv && otherEv.delta_norm, 4) : "") +
          '</div>';

        return (
          '<div class="t-turn' + selected + '" data-tidx="' + idx + '">' +
            '<div class="t-meta">' +
              '<span class="badge ' + kindBadge + '">#' + (idx + 1) + " " + esc(evKind) + '</span>' +
              '<span>step ' + esc(ev.step ?? "—") + '</span>' +
              (ev.t_rel != null ? '<span>t=' + fmt(ev.t_rel, 1) + 's</span>' : "") +
              (ev.dt_sec != null ? '<span>&Delta;t=' + fmt(ev.dt_sec, 1) + 's</span>' : "") +
              '<span>mode=' + esc(mode) + '</span>' +
              (ev.node_id ? '<span>node=' + esc(ev.node_id) + '</span>' : "") +
              (ev.model_id ? '<span>model=' + esc(ev.model_id) + '</span>' : "") +
            '</div>' +
            body + strip +
          '</div>'
        );
      }

      function renderSessions() {
        const el = document.getElementById("panel-sessions");
        if (DATA.sessions.length === 0) {
          el.innerHTML = '<div class="card empty-state">No <code>TraceLogger</code> JSONL sessions loaded yet.<br/>Chat with <code>uv run omi serve</code> (writes to <code>runs/omi_chat/*.jsonl</code>) then run <code>uv run omi view</code>, or drop a <code>.jsonl</code> file above.</div>';
          return;
        }
        if (state.sessAIdx >= DATA.sessions.length) state.sessAIdx = 0;
        if (state.sessBIdx >= DATA.sessions.length) state.sessBIdx = -1;

        const sessA = DATA.sessions[state.sessAIdx];
        const sessB = state.sessBIdx >= 0 ? DATA.sessions[state.sessBIdx] : null;

        const allNodes = new Set();
        (sessA.node_ids || []).forEach((n) => allNodes.add(n));
        if (sessB) (sessB.node_ids || []).forEach((n) => allNodes.add(n));
        if (state.nodeFilter !== "__all__" && !allNodes.has(state.nodeFilter)) state.nodeFilter = "__all__";

        const evA = filterEvents(sessA);
        const evB = sessB ? filterEvents(sessB) : null;
        const maxLen = Math.max(1, evA.length, evB ? evB.length : 0);
        if (state.selectedTurn >= maxLen) state.selectedTurn = maxLen - 1;

        const optsA = DATA.sessions.map((s, i) => '<option value="' + i + '"' + (i === state.sessAIdx ? " selected" : "") + ">" + esc(s.label) + " (" + s.event_count + " ev)</option>").join("");
        const optsB = '<option value="-1"' + (state.sessBIdx < 0 ? " selected" : "") + ">None (Single Run)</option>" +
          DATA.sessions.map((s, i) => '<option value="' + i + '"' + (i === state.sessBIdx ? " selected" : "") + ">" + esc(s.label) + " (" + s.event_count + " ev)</option>").join("");
        const optsNode = '<option value="__all__"' + (state.nodeFilter === "__all__" ? " selected" : "") + ">All nodes</option>" +
          Array.from(allNodes).map((n) => '<option value="' + esc(n) + '"' + (state.nodeFilter === n ? " selected" : "") + ">" + esc(n) + "</option>").join("");

        const pillsHtml = METRIC_DEFS.map((d) => {
          const on = state.activeMetrics.has(d.key);
          const style = on ? 'style="background:' + d.color + ';"' : "";
          return '<button class="mpill' + (on ? " on" : "") + '" data-mkey="' + d.key + '" ' + style + ">" + esc(d.label) + "</button>";
        }).join("");

        const colA = '<div class="t-col"><div class="t-col-head"><span>Run A: ' + esc(sessA.label) + '</span><span class="badge info">' + evA.length + ' events (solid)</span></div><div class="t-list" id="tlist-a">' +
          evA.map((e, i) => renderTurnCard(e, i, null)).join("") + '</div></div>';
        const colB = sessB
          ? '<div class="t-col"><div class="t-col-head"><span>Run B: ' + esc(sessB.label) + '</span><span class="badge warn">' + evB.length + ' events (dashed, &Delta; vs A)</span></div><div class="t-list" id="tlist-b">' +
            evB.map((e, i) => renderTurnCard(e, i, evA[i] || null)).join("") + '</div></div>'
          : "";

        el.innerHTML =
          '<div class="card">' +
            '<div class="card-header">' +
              '<div class="controls-row">' +
                '<label class="ctrl">Run A: <select id="sess-a">' + optsA + '</select></label>' +
                '<label class="ctrl">Compare B: <select id="sess-b">' + optsB + '</select></label>' +
                '<label class="ctrl">Node: <select id="sess-node">' + optsNode + '</select></label>' +
              '</div>' +
              '<div class="legend" style="margin:0;">' +
                '<span class="legend-item"><span class="swatch" style="background:#5866c2;height:7px;width:7px;"></span>turn</span>' +
                '<span class="legend-item"><span class="swatch" style="background:#b07d27;height:7px;width:7px;"></span>spontaneous</span>' +
                '<span class="legend-item"><span class="swatch" style="background:#3b7c6e;height:7px;width:7px;"></span>consolidate</span>' +
              '</div>' +
            '</div>' +
            '<div class="metric-pills">' + pillsHtml + '</div>' +
            '<div class="svg-box">' + buildTraceSvg(evA, evB) + '</div>' +
            '<div class="scrubber">' +
              '<button class="btn" id="scrub-prev">&larr; Prev</button>' +
              '<input type="range" id="scrub-range" min="0" max="' + Math.max(0, maxLen - 1) + '" value="' + state.selectedTurn + '" />' +
              '<button class="btn" id="scrub-next">Next &rarr;</button>' +
              '<span class="badge info">Event #' + (state.selectedTurn + 1) + " / " + maxLen + '</span>' +
            '</div>' +
          '</div>' +
          '<div class="card">' +
            '<div class="transcript-cols' + (sessB ? " two-col" : "") + '">' + colA + colB + '</div>' +
          '</div>';

        document.getElementById("sess-a").addEventListener("change", (e) => { state.sessAIdx = Number(e.target.value); state.selectedTurn = 0; renderSessions(); });
        document.getElementById("sess-b").addEventListener("change", (e) => { state.sessBIdx = Number(e.target.value); renderSessions(); });
        document.getElementById("sess-node").addEventListener("change", (e) => { state.nodeFilter = e.target.value; state.selectedTurn = 0; renderSessions(); });
        el.querySelectorAll(".mpill").forEach((b) => {
          b.addEventListener("click", () => {
            const k = b.dataset.mkey;
            if (state.activeMetrics.has(k) && state.activeMetrics.size > 1) state.activeMetrics.delete(k);
            else state.activeMetrics.add(k);
            renderSessions();
          });
        });
        const jumpTo = (idx) => {
          state.selectedTurn = Math.max(0, Math.min(maxLen - 1, idx));
          renderSessions();
          ["tlist-a", "tlist-b"].forEach((lid) => {
            const box = document.getElementById(lid);
            if (!box) return;
            const selCard = box.querySelector('.t-turn[data-tidx="' + state.selectedTurn + '"]');
            if (selCard) selCard.scrollIntoView({ block: "nearest" });
          });
        };
        document.getElementById("scrub-prev").addEventListener("click", () => jumpTo(state.selectedTurn - 1));
        document.getElementById("scrub-next").addEventListener("click", () => jumpTo(state.selectedTurn + 1));
        document.getElementById("scrub-range").addEventListener("input", (e) => jumpTo(Number(e.target.value)));
        el.querySelectorAll(".pt-click").forEach((pt) => pt.addEventListener("click", () => jumpTo(Number(pt.dataset.idx))));
        el.querySelectorAll(".t-turn").forEach((card) =>
          card.addEventListener("click", (e) => {
            if (e.target && e.target.closest && e.target.closest("details")) return;
            jumpTo(Number(card.dataset.tidx));
          })
        );
      }

      function renderAll() {
        syncTabs();
        renderEvals();
        renderAblations();
        renderSessions();
      }
      renderAll();
    })();
  </script>
</body>
</html>
"""
