"""Minimal terminal room for Omi 6.0 (unified procedural mystery room, vitality & Grid/MuJoCo twin)."""

from __future__ import annotations

import json
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    p = ag.get("probabilities") or {}
    ver = ag.get("version", "from-0")
    en = ag.get("energy", 0.0)
    if not p or "move" not in p:
        return f"Omi-{seat} ({ver}): E={en:.0f}%"
    mv, pg, gp = p["move"], p["ping"], p.get("gate_peer", 0.5)
    ping_s = "PING" if pg.get("emitted") else f"QUIET ({pg.get('still_prob', 0.0)*100:.0f}%)"
    return f"Omi-{seat} ({ver}) Move=({mv['mean'][0]:+.2f},{mv['mean'][1]:+.2f}) | {ping_s} | Trust={gp:.2f} | E={en:.0f}%"


def _render(snap: dict[str, Any]) -> None:
    hs = snap["human_seat"]
    print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != hs:
            print("  " + _fmt_agent(s, snap["agents"][s]))
    es = snap.get("energies", {})
    e_s = " ".join(f"{k}={v:.0f}%" for k, v in es.items())
    shift_s = " [SHIFTED]" if snap.get("shift_active") else ""
    print(
        f"t={snap['tick']} {snap['backend']} · Room {snap['depth']} (#{snap['room_seed']}){shift_s} · "
        f"Cleared={snap['rooms_cleared']} ({e_s}) | Surprise={snap.get('surprise', 0.0):.2f}"
    )
    ref = (snap.get("reflection") or {}).get("text", "")
    if ref:
        print(f'  omi: "{ref}"')


def run_cli_room(room: LiveRoom) -> int:
    print("omi 6.0 — unified procedural mystery room (every room shuffles layout & glyph meanings)")
    print("Move: w/a/s/d/x [phrase] | depth <1-6> | new | world <grid|mujoco> | mind <from-0|adapted|proxy> | mirror | q")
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
            if low.startswith("depth "):
                try:
                    _render(room.set_depth(int(low.split(maxsplit=1)[1].strip())))
                except ValueError:
                    print("Usage: depth <1..6>")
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

            _render(room.emit_human_ping(text=raw, emit_immediately=True))
    finally:
        room.close()
