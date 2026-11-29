"""Interactive Continuous-Time Terminal Chat client for Omi Chat (Omi 13.0)."""

from __future__ import annotations

import threading
import time

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.portal import OmiPortal


def run_cli_chat(substrate: str = "hf_instruct") -> None:
    portal = OmiPortal(
        physics=ChatPhysicsConfig(),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(),
        enable_heartbeat=True,
    )
    seen_ids: set[int] = set()
    stop_evt = threading.Event()

    def _watch_spontaneous() -> None:
        while not stop_evt.wait(0.8):
            for msg in portal.snapshot()["messages"]:
                if msg["id"] not in seen_ids and msg["kind"] == "omi":
                    seen_ids.add(msg["id"])
                    print(f"\nOmi > {msg['text']}\nYou > ", end="", flush=True)

    watcher = threading.Thread(target=_watch_spontaneous, daemon=True)
    watcher.start()
    print(f"Omi Chat (v13.1.0) · {portal.primary.router.active_name} · live Portal & Friend Circle active")
    print("Commands: '/portal', '/add <id>', '/grant', '/pause', '/resume', '/reset', '/quit'.\n")

    try:
        while True:
            try:
                raw = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nLeaving space quietly.")
                break
            if not raw:
                continue
            if raw in ("/quit", "/exit"):
                break
            if raw == "/reset":
                portal.reset()
                seen_ids.clear()
                print("— reset to neutral birth —")
                continue
            if raw == "/grant":
                s = portal.grant_energy(1.0)
                print(f"— granted +1.0 E (now {s['energy']:.2f}/{s['energy_max']:.1f}) —")
                continue
            if raw == "/pause":
                portal.set_paused(True)
                print("— paused (0.000 W) —")
                continue
            if raw == "/resume":
                portal.set_paused(False)
                print("— resumed —")
                continue
            if raw.startswith("/add "):
                pid = raw[5:].strip()
                portal.add_friend(pid)
                print(f"— added {pid} to Friend Circle —")
                continue
            if raw == "/portal":
                p = portal.snapshot()["portal"]
                for n in p["nodes"]:
                    tag = "you" if n["is_self"] else ("friend" if n["is_friend"] else f"compat {int(n['compatibility']*100)}%")
                    print(f"  {n['node_id']} ({n['owner']} · {tag}) · E={n['energy']:.2f}/{n['energy_max']:.1f} · {n['status']}")
                continue

            snap = portal.send_user_message(raw)
            for msg in snap["messages"]:
                if msg["id"] not in seen_ids:
                    seen_ids.add(msg["id"])
                    if msg["kind"] == "omi":
                        print(f"Omi > {msg['text']}")
            time.sleep(0.05)
    finally:
        stop_evt.set()
        portal.stop_heartbeat()
