"""Minimal terminal room for Omi 8.0 (pure physics, Homeostatic RL & non-verbal reciprocal presence)."""

from __future__ import annotations

import json
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    p = ag.get("probabilities") or {}
    ver = ag.get("version", "from-0")
    en = ag.get("energy", 0.0)
    br = " [brace]" if ag.get("braced") else ""
    if not p or "move" not in p:
        return f"Omi-{seat} ({ver}): E={en:.0f}{br}"
    pg, gp = p["ping"], p.get("gate_peer", 0.5)
    t_s = f"tone({pg['tone'][0]:+.1f},{pg['tone'][1]:+.1f})" if pg.get("emitted") else "still"
    return f"Omi-{seat} ({ver}) E={en:.0f}{br} · {t_s} · g={gp:.2f}"


def _render(snap: dict[str, Any]) -> None:
    hs = snap["human_seat"]
    print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != hs:
            print("  " + _fmt_agent(s, snap["agents"][s]))


def run_cli_room(room: LiveRoom) -> int:
    print("omi 8.0 — w/a/s/d/x | call / echo / guard | depth <n> | new | world <grid|mujoco> | mind <from-0|pool> | q")
    _render(room.snapshot())
    fkeys = {"x": [0.0, 0.0], "w": [0.0, -0.85], "s": [0.0, 0.85], "a": [-0.85, 0.0], "d": [0.85, 0.0]}

    try:
        while True:
            try:
                raw = input(f"\n[{room.world.depth} {room.world_cfg.backend}] > ").strip()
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
                    pass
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
