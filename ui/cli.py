"""Interactive dual-view terminal room supporting Human-vs-Omi, Omi-vs-Omi self-play & probabilities."""

from __future__ import annotations

import json
from typing import Any

from agents.runner import LiveRoom


def _fmt_seat_probs(label: str, telemetry: dict[str, Any]) -> str:
    p = telemetry.get("probabilities") or {}
    if not p:
        return f"{label}: Energy={telemetry['energy']:.2f} (waiting for first tick)"
    m = p["motor"]
    m_str = (
        " ".join(f"{k}:{v*100:.0f}%" for k, v in m["probs"].items())
        if m["type"] == "discrete"
        else f"mu={m['mean']} std={m['std']} -> {m['chosen']}"
    )
    c = p["comm"]
    top_c = sorted(c["probs"].items(), key=lambda kv: kv[1], reverse=True)[:4]
    c_str = " ".join(f"{k}:{v*100:.0f}%" for k, v in top_c)
    g = p["gate"]
    return (
        f"{label} Motor [{m_str}] (H={m['entropy']:.2f})\n"
        f"{label} Comm  [{c_str}] (speak={c['speak_prob']*100:.0f}% H={c['entropy']:.2f})\n"
        f"{label} Gate  g_t={g['value']:.2f} | ListenΔ={p['counterfactual_listening_shift']:.3f} | "
        f"Epi={telemetry['epistemic_disagreement']:.3f} | E={telemetry['energy']:.2f}"
    )


def _render_terminal(snap: dict[str, Any]) -> None:
    print()
    print(snap["ansi"])
    if snap["seat_mode"] == "omi_vs_omi":
        print(_fmt_seat_probs("Omi-A", snap["agents"]["A"]))
    print(_fmt_seat_probs("Omi-B", snap["agents"]["B"]))
    bus = snap.get("bus") or []
    if bus:
        print("Shared Bus:")
        for ev in bus[-5:]:
            meta = ev.get("meta") or {}
            who = meta.get("seat_label") or ev["sender"].upper()
            sig = f" [{ev['signal']}]" if ev.get("signal") not in (None, "<MESSAGE>") else ""
            print(f"  t={ev['tick']:02d} {who}{sig}: {ev['text']}")


def run_cli_room(room: LiveRoom) -> int:
    print("────────────────────────────────────────────────────────────────────────")
    print("  Omi · Unified General-Sum Embodied Communication & Self-Play Room")
    print("  Keys: w/a/s/d/. (move Seat A) | step (step Omi-A vs Omi-B) | tick (B alone)")
    print("        selfplay / takeover | sync / async | shift | probs | logs [N] | quit")
    print("        (type any sentence to message Seat B on the Shared Bus)")
    if room.events.path:
        print(f"  Trace log: {room.events.path}")
    print("────────────────────────────────────────────────────────────────────────")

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
                raw = input(f"\n[{room.seat_mode}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
                return 0

            if not raw:
                raw = "step" if room.seat_mode != "human_vs_omi" else "."
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                print("See you next run.")
                return 0
            if low == "step":
                _render_terminal(room.tick())
                continue
            if low == "tick":
                _render_terminal(room.tick(human_action=None, idle_seat_a=True))
                continue
            if low == "selfplay":
                _render_terminal(room.set_seat_mode("omi_vs_omi"))
                continue
            if low == "takeover":
                _render_terminal(room.set_seat_mode("human_vs_omi"))
                continue
            if low == "async":
                room.start_async()
                print(f"Async clock ON ({room.kernel_cfg.tick_interval_ms}ms/tick).")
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
                snap = room.snapshot()
                print(json.dumps({"A": snap["agents"]["A"]["probabilities"], "B": snap["agents"]["B"]["probabilities"]}, indent=2))
                continue
            if low.startswith("logs"):
                parts = low.split(maxsplit=1)
                n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 6
                print(json.dumps(room.tail_events(n), indent=2))
                continue
            if low.startswith("+") or low.startswith("-"):
                r = 1 if low.startswith("+") else -1
                _render_terminal(room.feedback(rating=r, note=raw[1:].strip()))
                continue
            if low in grid_keys and room.seat_mode == "human_vs_omi":
                act = mj_keys[low] if room.world_cfg.backend == "mujoco" else grid_keys[low]
                _render_terminal(room.tick(human_action=act, idle_seat_a=False))
                continue

            msg = raw[5:].strip() if low.startswith("chat ") else raw
            _render_terminal(room.send_human_message(msg, tick_immediately=(room.clock_mode == "sync")))
    finally:
        room.stop_async()
