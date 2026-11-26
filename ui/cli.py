"""Minimal terminal room for Omi 7.0 (4 irreducible physical laws, unbounded rooms & non-verbal reciprocal expression)."""

from __future__ import annotations

import json
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    p = ag.get("probabilities") or {}
    ver = ag.get("version", "from-0")
    en = ag.get("energy", 0.0)
    br = " [BRACED]" if ag.get("braced") else ""
    if not p or "move" not in p:
        return f"Omi-{seat} ({ver}): E={en:.0f}%{br}"
    mv, pg, gp = p["move"], p["ping"], p.get("gate_peer", 0.5)
    ping_s = f"TONE({pg['tone'][0]:+.2f},{pg['tone'][1]:+.2f})" if pg.get("emitted") else f"STILL ({pg.get('still_prob', 0.0)*100:.0f}%)"
    return f"Omi-{seat} ({ver}) Move=({mv['mean'][0]:+.2f},{mv['mean'][1]:+.2f}) | {ping_s} | g_peer={gp:.2f} | E={en:.0f}%{br}"


def _render(snap: dict[str, Any]) -> None:
    hs = snap["human_seat"]
    print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != hs:
            print("  " + _fmt_agent(s, snap["agents"][s]))
    es = snap.get("energies", {})
    e_s = " ".join(f"{k}={v:.0f}%" for k, v in es.items())
    expr = snap.get("expression") or {}
    sa = (expr.get("seats") or {}).get("A", {})
    sb = (expr.get("seats") or {}).get("B", {})
    print(
        f"t={snap['tick']} {snap['backend']} · Room {snap['depth']} (#{snap['room_seed']}) · "
        f"Cleared={snap['rooms_cleared']} ({e_s}) | Surprise={snap.get('surprise', 0.0):.2f}"
    )
    print(
        f"  Expr A={sa.get('stance', 'still')} {sa.get('tone', [0, 0])} ↔ "
        f"B={sb.get('stance', 'still')} {sb.get('tone', [0, 0])} | "
        f"Attune={expr.get('attunement', 0.0):+.2f} | Bal={expr.get('balance', 0.0):+.2f} | g_peer={expr.get('gate_peer', 0.5):.2f}"
    )


def run_cli_room(room: LiveRoom) -> int:
    print("omi 7.0 — 4 irreducible physical laws: Move (push/siphon) · Stop (brace/share) · Gate · 2D Reciprocal Tone")
    print("Move: w/a/s/d/x [signal] | call / echo / guard | depth <1..> | new | world <grid|mujoco> | mind <from-0|partner|rival> | q")
    _render(room.snapshot())

    fkeys = {"x": [0.0, 0.0], "w": [0.0, -0.85], "s": [0.0, 0.85], "a": [-0.85, 0.0], "d": [0.85, 0.0]}

    try:
        while True:
            try:
                raw = input(f"\n[t={room.field.tick} Room {room.world.depth} {room.world_cfg.backend}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not raw:
                _render(room.tick(human_force=[0.0, 0.0]))
                continue
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                return 0
            if low == "new":
                _render(room.new_room())
                continue
            if low == "reset":
                _render(room.reset(reset_agent=True))
                continue
            if low in ("call", "echo", "guard"):
                _render(room.emit_human_ping(preset=low, emit_immediately=True))
                continue
            if low.startswith("depth "):
                try:
                    _render(room.set_depth(int(low.split(maxsplit=1)[1].strip())))
                except ValueError:
                    print("Usage: depth <1..>")
                continue
            if low.startswith("world "):
                _render(room.set_backend(low.split(maxsplit=1)[1].strip()))
                continue
            if low.startswith("mind "):
                _render(room.set_mind_mode(low.split(maxsplit=1)[1].strip()))
                continue
            if low == "mirror":
                print(json.dumps(room.snapshot()["expression"], indent=2))
                continue

            parts = raw.split(maxsplit=1)
            if parts[0].lower() in fkeys and room.human_seat is not None:
                fv = fkeys[parts[0].lower()]
                txt = parts[1].strip() if len(parts) > 1 else ""
                _render(room.tick(human_force=fv, human_text=txt))
                continue

            _render(room.emit_human_ping(text=raw, emit_immediately=True))
    finally:
        room.close()
