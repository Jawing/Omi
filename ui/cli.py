"""Minimal terminal room for Omi 5.0 (Discrete Grid & MuJoCo twin, 4 stages, pings & quiet reflection)."""

from __future__ import annotations

import json
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    p = ag.get("probabilities") or {}
    ver = ag.get("version", "from-0")
    ts = ag.get("true_score", 0.0)
    if not p or "force" not in p:
        return f"Omi-{seat} ({ver}): score={ts:+.2f}"
    f, w, g = p["force"], p["wave"], p["gate"]
    g_ch = "/".join(f"{v:.2f}" for v in g.get("channels", [g["value"]]))
    wave_s = f"PING amp={w.get('amp', 0.0):.2f}" if w.get("emitted") else f"STILL ({w.get('still_prob', 0.0)*100:.0f}%)"
    return f"Omi-{seat} ({ver}) Move=({f['mean'][0]:+.2f},{f['mean'][1]:+.2f}) | {wave_s} | Gate [{g_ch}] | score={ts:+.2f}"


def _render(snap: dict[str, Any]) -> None:
    hs = snap["human_seat"]
    print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != hs:
            print("  " + _fmt_agent(s, snap["agents"][s]))
    ts = snap.get("true_scores", {})
    scores_s = " ".join(f"{k}={v:+.2f}" for k, v in ts.items())
    shift_s = " [SHIFT]" if snap.get("shift_active") else ""
    print(
        f"t={snap['tick']} {snap['backend']} · {snap['stage_name']}{shift_s} · mind={snap['mind_mode']} "
        f"[{snap['clock_mode']}{'/paused' if snap.get('is_paused') else ''}] | "
        f"Round {snap['round_count']} Shared={snap['shared_wins']} ({scores_s}) | Surprise={snap.get('surprise', 0.0):.2f}"
    )
    ref = (snap.get("reflection") or {}).get("text", "")
    if ref:
        print(f'  omi: "{ref}"')


def run_cli_room(room: LiveRoom) -> int:
    print("omi 5.0 — simple discrete grid + exact MuJoCo twin (1 Meet | 2 Walls | 3 Lure | 4 Shift)")
    print("Move: w/a/s/d/x [phrase] | stage <1-4> | world <grid|mujoco> | mind <from-0|adapted|proxy> | shift | mirror | q")
    _render(room.snapshot())

    fkeys = {"x": [0.0, 0.0], "w": [0.0, -0.85], "s": [0.0, 0.85], "a": [-0.85, 0.0], "d": [0.85, 0.0]}

    try:
        while True:
            try:
                raw = input(f"\n[t={room.field.tick} s{room.world.stage} {room.world_cfg.backend}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not raw:
                _render(room.tick(human_force=[0.0, 0.0]))
                continue
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                return 0
            if low == "reset":
                _render(room.reset(reset_agent=True))
                continue
            if low == "shift":
                _render(room.toggle_shift())
                continue
            if low.startswith("stage "):
                try:
                    _render(room.set_stage(int(low.split(maxsplit=1)[1].strip())))
                except ValueError:
                    print("Usage: stage <1|2|3|4>")
                continue
            if low.startswith("world "):
                _render(room.set_backend(low.split(maxsplit=1)[1].strip()))
                continue
            if low.startswith("mind "):
                _render(room.set_mind_mode(low.split(maxsplit=1)[1].strip()))
                continue
            if low == "mirror":
                print(json.dumps(room.snapshot()["mirror"], indent=2))
                continue

            parts = raw.split(maxsplit=1)
            if parts[0].lower() in fkeys and room.human_seat is not None:
                fv = fkeys[parts[0].lower()]
                txt = parts[1].strip() if len(parts) > 1 else ""
                _render(room.tick(human_force=fv, human_text=txt))
                continue

            _render(room.emit_human_wave(text=raw, emit_immediately=True))
    finally:
        room.close()
