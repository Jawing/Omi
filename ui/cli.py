"""Interactive terminal room showing dual views, live action probabilities, and chat."""

from __future__ import annotations

import json
from typing import Any

from agents.runner import LiveRoom


def _fmt_probs(snap: dict[str, Any]) -> str:
    a = snap["agent"]
    p = a.get("probabilities") or {}
    if not p:
        return f"Energy={a['energy']:.2f} | waiting for first tick..."
    m = p["motor"]
    if m["type"] == "discrete":
        m_str = " ".join(f"{k}:{v*100:.0f}%" for k, v in m["probs"].items())
    else:
        m_str = f"mu={m['mean']} std={m['std']} -> {m['chosen']}"
    c = p["comm"]
    top_comm = sorted(c["probs"].items(), key=lambda kv: kv[1], reverse=True)[:4]
    c_str = " ".join(f"{k}:{v*100:.0f}%" for k, v in top_comm)
    g = p["gate"]
    return (
        f"Motor [{m_str}] (H={m['entropy']:.2f})\n"
        f"Comm  [{c_str}] (speak={c['speak_prob']*100:.0f}% H={c['entropy']:.2f})\n"
        f"Gate  g_t={g['value']:.2f} (mean={g['mean']:.2f}) | ListenΔ={p['counterfactual_listening_shift']:.3f} | "
        f"Epistemic={a['epistemic_disagreement']:.3f} | Energy={a['energy']:.2f}"
    )


def _render_terminal(snap: dict[str, Any]) -> None:
    print()
    print(snap["ansi"])
    print(_fmt_probs(snap))
    bus = snap.get("bus") or []
    if bus:
        print("Recent Bus:")
        for ev in bus[-4:]:
            who = ev["sender"].upper()
            sig = f" [{ev['signal']}]" if ev.get("signal") not in (None, "<MESSAGE>") else ""
            print(f"  t={ev['tick']:02d} {who}{sig}: {ev['text']}")


def run_cli_room(room: LiveRoom) -> int:
    print("────────────────────────────────────────────────────────────────────")
    print("  Omi · Partially Observable Communication, Timing & Agency Room")
    print("  Keys: w/a/s/d/. (move) | tick (Omi acts alone) | sync / async")
    print("        shift | + / - (feedback) | probs | logs [N] | reset0 | quit")
    print("        (type any sentence to message Omi on the Shared Bus)")
    if room.events.path:
        print(f"  Trace log: {room.events.path}")
    print("────────────────────────────────────────────────────────────────────")

    _render_terminal(room.snapshot())
    grid_keys = {".": 0, "stay": 0, "w": 1, "up": 1, "s": 2, "down": 2, "a": 3, "left": 3, "d": 4, "right": 4}
    mj_keys = {
        ".": [0.0, 0.0], "stay": [0.0, 0.0], "w": [0.0, 0.9], "up": [0.0, 0.9],
        "s": [0.0, -0.9], "down": [0.0, -0.9], "a": [-0.9, 0.0], "left": [-0.9, 0.0],
        "d": [0.9, 0.0], "right": [0.9, 0.0],
    }

    try:
        while True:
            try:
                raw = input("\n[you] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
                return 0

            if not raw:
                raw = "."
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                print("See you next run.")
                return 0
            if low == "tick":
                _render_terminal(room.tick(user_action=None, idle_user=True))
                continue
            if low == "auto":
                _render_terminal(room.tick(use_sim_user=True))
                continue
            if low == "async":
                room.start_async()
                print(f"Async clock ON ({room.kernel_cfg.tick_interval_ms}ms/tick). Press Enter anytime to view latest state.")
                continue
            if low == "sync":
                room.stop_async()
                print("Sync clock ON.")
                continue
            if low == "reset":
                _render_terminal(room.reset(reset_agent=False))
                continue
            if low == "reset0":
                _render_terminal(room.reset(reset_agent=True))
                continue
            if low.startswith("shift"):
                parts = low.split(maxsplit=1)
                _render_terminal(room.trigger_shift(parts[1] if len(parts) > 1 else "auto"))
                continue
            if low == "probs":
                print(json.dumps(room.snapshot()["agent"]["probabilities"], indent=2))
                continue
            if low.startswith("logs"):
                parts = low.split(maxsplit=1)
                n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 8
                print(json.dumps(room.tail_events(n), indent=2))
                continue
            if low.startswith("+") or low.startswith("-"):
                r = 1 if low.startswith("+") else -1
                _render_terminal(room.feedback(rating=r, note=raw[1:].strip()))
                continue
            if low in grid_keys:
                act = mj_keys[low] if room.world_cfg.backend == "mujoco" else grid_keys[low]
                _render_terminal(room.tick(user_action=act, idle_user=False))
                continue

            # General message input on SharedBus!
            msg = raw[5:].strip() if low.startswith("chat ") else raw
            _render_terminal(room.send_user_message(msg, tick_immediately=(room.clock_mode == "sync")))
    finally:
        room.stop_async()
