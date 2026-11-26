"""Minimal terminal room for Omi (move, ripple/say, stillness, trials, mind modes & ReflectiveVoice)."""

from __future__ import annotations

import json
import math
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    if not ag.get("alive", True):
        return f"Omi-{seat}: [absent]"
    p = ag.get("probabilities") or {}
    if not p or "force" not in p:
        return f"Omi-{seat} ({ag.get('version', 'from-0')}): E={ag.get('energy', 0.0):.2f}"
    f, w, g = p["force"], p["wave"], p["gate"]
    g_ch = "/".join(f"{v:.2f}" for v in g.get("channels", [g["value"]]))
    wave_s = f"RIPPLE amp={w.get('amp', 0.0):.2f}" if w.get("emitted") else f"STILL ({w.get('still_prob', 0.0)*100:.0f}%)"
    return (
        f"Omi-{seat} ({ag.get('version', 'from-0')}) Force=({f['mean'][0]:+.2f},{f['mean'][1]:+.2f}) | {wave_s} | "
        f"Gate [{g_ch}] | E={ag['energy']:.2f}"
    )


def _render(snap: dict[str, Any]) -> None:
    hs = snap["human_seat"]
    led = snap.get("energy_ledger", {})
    if hs and hs in snap["views"]:
        v = snap["views"][hs]
        peers_s = ", ".join(f"{k}@({p['pos'][0]:+.2f},{p['pos'][1]:+.2f})" for k, p in v["peers"].items()) or "none in sight"
        print(
            f"\nYour Sight ({hs}, r={v['sense_radius']:.2f}) | pos=({v['self_pos'][0]:+.2f},{v['self_pos'][1]:+.2f}) | "
            f"peers=[{peers_s}] | stones={len(v.get('stones') or [])}"
        )
    else:
        print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != hs and snap["agents"][s].get("alive", False):
            print("  " + _fmt_agent(s, snap["agents"][s]))
    print(
        f"t={snap['tick']} trial={snap.get('trial', 'shadow')} mind={snap.get('mind_mode', 'from-0')} "
        f"[{snap['clock_mode']}{'/still' if snap.get('is_paused') else ''}] | "
        f"You={snap['human_energy']:.2f} Omi={snap['agents']['B']['energy']:.2f} Room={led.get('medium', 0.0):.2f} dE={led.get('error', 0.0):.1e} | "
        f"Surprise={snap.get('surprise', 0.0):.2f}"
    )
    ref = (snap.get("reflection") or {}).get("text", "")
    if ref:
        print(f'  omi: "{ref}"')


def run_cli_room(room: LiveRoom) -> int:
    print("omi — minimal conserved MARL room (shadow | shift | proxy | open)")
    print("Move: w/a/s/d/x [phrase] | trial <shadow|shift|proxy|open> | mind <from-0|adapted|proxy> | wind | other | mirror | q")
    _render(room.snapshot())

    fkeys = {"x": [0.0, 0.0], "w": [0.0, -0.85], "s": [0.0, 0.85], "a": [-0.85, 0.0], "d": [0.85, 0.0]}

    try:
        while True:
            try:
                raw = input(f"\n[t={room.field.tick} {room.world.trial}] > ").strip()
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
            if low == "wind":
                _render(room.toggle_wind())
                continue
            if low == "other":
                _render(room.toggle_other())
                continue
            if low.startswith("trial "):
                _render(room.set_trial(low.split(maxsplit=1)[1].strip()))
                continue
            if low.startswith("mind "):
                _render(room.set_mind_mode(low.split(maxsplit=1)[1].strip()))
                continue
            if low == "mirror":
                print(json.dumps(room.snapshot()["mirror"], indent=2))
                continue
            if low.startswith("wave ") and room.human_seat is not None:
                parts = low.split()
                try:
                    deg = float(parts[1]) if len(parts) > 1 else 0.0
                    amp = float(parts[2]) if len(parts) > 2 else 0.72
                    rad = math.radians(deg)
                    _render(room.emit_human_wave(amp=amp, wave=[math.cos(rad), math.sin(rad), 0.3, 0.0], emit_immediately=True))
                except ValueError:
                    print("Usage: wave <deg> <amp>")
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
