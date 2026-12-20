"""Interactive terminal chat client for Omi Chat."""

from __future__ import annotations

import threading
import time

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.portal import OmiPortal


def run_cli_chat(
    substrate: str = "hf_instruct",
    *,
    hf_model: str | None = None,
    device: str = "auto",
    state_path: str | None = None,
) -> None:
    sub_cfg = SubstrateConfig(active_substrate=substrate, device=device)
    sub_cfg.apply_model_override(hf_model)
    portal = OmiPortal(
        physics=ChatPhysicsConfig(state_path=state_path),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(),
        enable_heartbeat=True,
        state_path=state_path,
    )
    seen_ids: set[int] = {m["id"] for m in portal.snapshot()["messages"]}
    stop_evt = threading.Event()

    def _watch_spontaneous() -> None:
        while not stop_evt.wait(0.8):
            for msg in portal.snapshot()["messages"]:
                if msg["id"] not in seen_ids and msg["kind"] == "omi":
                    seen_ids.add(msg["id"])
                    print(f"\nOmi > {msg['text']}\nYou > ", end="", flush=True)

    watcher = threading.Thread(target=_watch_spontaneous, daemon=True)
    watcher.start()
    sub = portal.primary.router.get()
    model_id = getattr(sub, "model_id", sub.name)
    dev = getattr(sub, "device", "cpu")
    print(f"Omi Chat · {sub.name} ({model_id} on {dev}) · state: {state_path or 'ephemeral'}")
    print("Commands: '/peers', '/add <id>', '/grant', '/pause', '/resume', '/readapt', '/save', '/backup', '/reset', '/quit'.\n")

    try:
        while True:
            try:
                raw = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not raw:
                continue
            if raw in ("/quit", "/exit"):
                break
            if raw == "/reset":
                portal.reset()
                seen_ids.clear()
                print("— reset to birth state —")
                continue
            if raw == "/readapt":
                s = portal.readapt_all(steps=4)
                print(f"— re-adapted Delta_psi from {s['adapter'].get('memory_count', 0)} memories —")
                continue
            if raw == "/save":
                info = portal.save_state()
                print(f"— saved checkpoint ({info['size_kb']} KB -> {info['path']}) —")
                continue
            if raw == "/backup":
                info = portal.create_backup()
                print(f"— created backup ({info['size_kb']} KB -> {info['path']}) —")
                continue
            if raw == "/grant":
                s = portal.grant_energy(1.0)
                print(f"— granted +1.0 E (now {s['energy']:.2f}/{s['energy_max']:.1f}) —")
                continue
            if raw == "/pause":
                portal.set_paused(True)
                print("— paused (0 W standby; baseline regen continues) —")
                continue
            if raw == "/resume":
                s = portal.set_paused(False)
                if s["status"] == "inactive":
                    print("— inactive (E = 0; regenerating or use /grant) —")
                else:
                    print(f"— {s['status']} —")
                continue
            if raw.startswith("/add "):
                pid = raw[5:].strip()
                portal.add_friend(pid)
                print(f"— connected peer {pid} —")
                continue
            if raw in ("/peers", "/portal"):
                p = portal.snapshot()["portal"]
                for n in p["nodes"]:
                    tag = "local" if n["is_self"] else ("connected" if n["is_friend"] else f"match {int(n['compatibility']*100)}%")
                    print(f"  {n['node_id']} ({n['owner']} · {tag}) · E={n['energy']:.2f}/{n['energy_max']:.1f} · {n['status']}")
                continue

            pre = portal.snapshot()
            if pre["status"] != "active":
                hint = "/resume" if pre["status"] == "paused" else "/grant"
                print(f"— {pre['status']} (message not sent; use {hint}) —")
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
