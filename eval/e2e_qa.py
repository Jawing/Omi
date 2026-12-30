"""Standardized Playwright E2E UI/API verification harness for Omi Chat.

Runs in two modes:
  1. Fast CPU prototyping gate (~10s): `python3 eval/e2e_qa.py --spawn-micro`
     Spawns a local `micro` server on a free port and verifies every UI/DOM/API flow with zero console/page errors.
  2. Live GPU server check (~20s on Colab L4/A100): `python3 eval/e2e_qa.py --url http://127.0.0.1:8011`
     Audits a running `hf_instruct` / `hf_base` server end-to-end without blocking CPU prototyping.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, timeout_sec: float = 45.0) -> dict[str, Any]:
    deadline = time.time() + timeout_sec
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=2) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.3)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout_sec}s: {last_err}")


def run_e2e(base_url: str, *, expect_model_substr: str | None = None, turn_timeout_ms: int = 60000) -> dict[str, Any]:
    try:
        sync_playwright = importlib.import_module("playwright.sync_api").sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is an optional dependency; install with `uv sync --extra e2e && uv run playwright install chromium`."
        ) from exc

    health = _wait_health(base_url)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1320, "height": 840})
        errors: list[str] = []
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))

        page.goto(f"{base_url}/", wait_until="domcontentloaded")
        page.wait_for_selector("#msgInput")
        page.wait_for_timeout(300)

        # 1. Clean reset & verify default collapsed inspector + inline chatbox action indicator
        page.click("#btnReset")
        page.wait_for_function("() => document.getElementById('badgeStep').textContent === 'step 0'", timeout=15000)
        default_collapsed = "collapsed" in (page.get_attribute("#inspector", "class") or "")
        model_badge = (page.text_content("#activeModelBadge") or "").strip()
        chat_action_idle = (page.text_content("#chatActionText") or "").strip()

        # 2. Send 3 structured turns
        turns = [
            "We tuned the alpine weather station telemetry for steady winter gusts.",
            "Winter barometric pressure intervals shape how our alpine weather station conserves power.",
            "Overnight telemetry logs show our alpine weather station holding calibration steadily.",
        ]
        for txt in turns:
            page.fill("#msgInput", txt)
            page.click("#btnSend")
            page.wait_for_function(
                "() => !document.getElementById('btnSend').disabled && document.getElementById('btnSend').textContent === 'Send'",
                timeout=turn_timeout_ms,
            )
            page.wait_for_timeout(150)

        # 3. Open Inspector, run Re-adapt, Save checkpoint
        page.click("#btnInspector")
        page.wait_for_timeout(200)
        with page.expect_response(lambda r: "/api/readapt" in r.url and r.status == 200, timeout=turn_timeout_ms):
            page.click("#btnReadapt")
        page.wait_for_function("() => !document.getElementById('btnSend').disabled", timeout=30000)

        page.click("#btnSave")
        page.wait_for_function("() => document.getElementById('saveStatus').textContent.includes('KB')", timeout=15000)

        i_space = float(page.text_content("#valISpace") or "0")
        i_rel_ui = float(page.text_content("#valIRel") or "0")
        c_ui = float(page.text_content("#valCost") or "0")
        j_ui = float(page.text_content("#valJNet") or "0")
        beta_ui = float(page.text_content("#betaVal") or "0.35")
        kpi_consistent = abs(j_ui - (i_rel_ui - beta_ui * c_ui)) < 0.005
        model_meta = (page.text_content("#modelMetaLine") or "").strip()
        prob_reply = (page.text_content("#probReply") or "").strip()
        cost_grid = " ".join((page.text_content("#costGrid") or "").split())

        # 4. Connect peer-2, then remove peer-2, then reconnect peer-2 (neutral birth starts with 0 peers)
        page.locator("button.friend-btn[data-node='peer-2'][data-action='add']").click()
        page.wait_for_function("() => document.getElementById('badgePortal').textContent.startsWith('1 peer')", timeout=10000)
        page.locator("button.friend-btn[data-node='peer-2'][data-action='remove']").click()
        page.wait_for_function("() => document.getElementById('badgePortal').textContent.startsWith('0 peers')", timeout=10000)
        page.locator("button.friend-btn[data-node='peer-2'][data-action='add']").click()
        page.wait_for_function("() => document.getElementById('badgePortal').textContent.startsWith('1 peer')", timeout=10000)

        # 5. Fast-forward +15m and +1d (baseline network funding regenerates smoothly toward E_max), +1.0 E, Full E, 0 W Standby Pause, Backup
        with page.expect_response(lambda r: "/api/advance_clock" in r.url and r.status == 200, timeout=max(90000, turn_timeout_ms)):
            page.locator("button.clock-step[data-sec='900']").click()
        page.wait_for_function("() => !document.getElementById('btnSend').disabled", timeout=30000)

        with page.expect_response(lambda r: "/api/advance_clock" in r.url and r.status == 200, timeout=max(90000, turn_timeout_ms)):
            page.locator("button.clock-step[data-sec='86400']").click()
        page.wait_for_function(
            "() => parseFloat((document.getElementById('badgeEnergy').textContent || '').replace('E', '').trim()) > 5.0",
            timeout=15000,
        )

        page.click("#btnGrantEnergy")
        page.click("#btnFullEnergy")
        page.wait_for_function("() => document.getElementById('valStatus').textContent === 'active'", timeout=10000)

        # Manual Standby Pause: 0 W compute burn (cost grid unchanged), external r_base continues
        page.click("#btnPause")
        page.wait_for_function("() => document.getElementById('valStatus').textContent === 'paused'", timeout=10000)
        chat_action_paused = (page.text_content("#chatActionText") or "").strip()
        cost_p0 = " ".join((page.text_content("#costGrid") or "").split())
        with page.expect_response(lambda r: "/api/advance_clock" in r.url and r.status == 200, timeout=15000):
            page.locator("button.clock-step[data-sec='3600']").click()
        page.wait_for_timeout(150)
        cost_p1 = " ".join((page.text_content("#costGrid") or "").split())
        page.click("#btnPause")
        page.wait_for_function("() => document.getElementById('valStatus').textContent === 'active'", timeout=10000)

        # Verify portable backup endpoint succeeds
        backup_ok = page.evaluate(
            "async () => { const r = await fetch('/api/backup', { method: 'POST' }); const j = await r.json(); return Boolean(r.ok && j.saved && j.filename); }"
        )

        page.click("#btnReset")
        page.wait_for_function("() => document.getElementById('badgeStep').textContent === 'step 0'", timeout=10000)
        page.close()
        browser.close()

    report = {
        "health": health,
        "errors": errors,
        "default_collapsed": default_collapsed,
        "model_badge": model_badge,
        "model_meta": model_meta,
        "chat_action_idle": chat_action_idle,
        "chat_action_paused": chat_action_paused,
        "prob_reply": prob_reply,
        "i_space": i_space,
        "kpi_consistent": kpi_consistent,
        "cost_grid": cost_grid,
        "manual_pause_zero_burn": cost_p0 == cost_p1,
        "backup_ok": bool(backup_ok),
        "passed": (
            errors == []
            and default_collapsed
            and ("holding silence" in chat_action_idle)
            and ("paused" in chat_action_paused)
            and kpi_consistent
            and ("idle" in cost_grid and "compute" in cost_grid and "update" in cost_grid)
            and (cost_p0 == cost_p1)
            and bool(backup_ok)
            and (expect_model_substr is None or expect_model_substr in model_meta or expect_model_substr in model_badge)
        ),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Playwright E2E UI/API verification for Omi Chat")
    parser.add_argument("--url", default=None, help="Base URL of an already-running Omi Chat server")
    parser.add_argument("--spawn-micro", action="store_true", help="Spawn a fast temporary micro server (~10s total)")
    parser.add_argument("--expect-model", default=None, help="Optional substring expected in model badge/meta")
    args = parser.parse_args(argv)

    proc: subprocess.Popen[bytes] | None = None
    try:
        if args.spawn_micro or not args.url:
            port = _find_free_port()
            base_url = f"http://127.0.0.1:{port}"
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            proc = subprocess.Popen(
                [sys.executable, "main.py", "serve", "--host", "127.0.0.1", "--port", str(port), "--substrate", "micro", "--ephemeral", "--no-log"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
            )
            report = run_e2e(base_url, expect_model_substr=args.expect_model, turn_timeout_ms=20000)
        else:
            report = run_e2e(args.url.rstrip("/"), expect_model_substr=args.expect_model, turn_timeout_ms=120000)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
