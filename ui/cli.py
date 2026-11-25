"""Minimal continuous-field terminal room for Omi (move, radiate wave/text, adjust tension & openness)."""

from __future__ import annotations

import json
import math
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    p = ag.get("probabilities") or {}
    if not p or "force" not in p:
        return f"Omi-{seat}: E={ag.get('energy', 1.0):.2f} (present)"
    f, w, g = p["force"], p["wave"], p["gate"]
    g_ch = "/".join(f"{v:.2f}" for v in g.get("channels", [g["value"]]))
    sig = w.get("signature", [0.0, 0.0, 0.0, 0.0])
    phi = math.degrees(math.atan2(sig[1], sig[0])) if (abs(sig[0]) + abs(sig[1]) > 1e-4) else 0.0
    wave_s = f"EMIT amp={w.get('amp', 0.0):.2f} phi={phi:+.0f}deg" if w.get("emitted") else f"STILL ({w.get('still_prob', 0.0)*100:.0f}%)"
    return (
        f"Omi-{seat} Force mu=({f['mean'][0]:+.2f},{f['mean'][1]:+.2f}) | Wave [{wave_s}] | "
        f"Gate [{g_ch}] | ListenΔ={p['counterfactual_listening_shift']:.3f} | E={ag['energy']:.2f}"
    )


def _render(snap: dict[str, Any]) -> None:
    hs = snap["human_seat"]
    if hs and hs in snap["views"]:
        v = snap["views"][hs]
        peers_s = ", ".join(f"{k}@({p[0]:+.2f},{p[1]:+.2f})" for k, p in v["peers"].items()) or "none in horizon"
        cues_s = f" | horizon_cues={len(v['horizon_cues'])}" if v.get("horizon_cues") else ""
        print(f"\nYour Horizon ({hs}, r={v['sense_radius']:.2f}) | pos=({v['self_pos'][0]:+.2f},{v['self_pos'][1]:+.2f}) | peers=[{peers_s}] | motes={len(v['motes'])} wells={len(v['wells'])}{cues_s}")
    else:
        print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != hs:
            ver = (snap.get("seat_versions") or {}).get(s, "from-0")
            print(f"[{ver}] " + _fmt_agent(s, snap["agents"][s]))
    m = snap["mirror"]
    print(
        f"t={snap['tick']} | Tension={snap['tension']:.2f} | Commons={snap.get('field_energy', 0.0):.2f} | "
        f"Seat={hs or 'Watch'} (E={snap['human_energy']:.2f} open={snap['human_openness']:.2f}) | "
        f"MI={m['mutual_info_bits']:.3f}b K={m['effective_clusters']:.1f} Echo={m['echo_coherence']:+.2f}"
    )
    for ev in snap["history"][-4:]:
        who = (ev.get("meta") or {}).get("label", ev["sender"])
        note = f' "{ev["note"]}"' if ev.get("note") else ""
        print(f"  t={ev['tick']:03d} {who} amp={ev['amp']:.2f} w={[round(v, 2) for v in ev['wave']]}{note}")


def run_cli_room(room: LiveRoom) -> int:
    print("Omi 1.1 — Location-Bound Living Spacetime · Separated Waves · All Versions of Ourselves")
    print("Move: w/a/s/d/x [text] | wave <deg> <amp> | tension <0..1> | open <0..1> | seat A/B/C/D/none | version B <from-0|self_play|proxy|deceptive|resonant> | mirror | q")
    _render(room.snapshot())

    fkeys = {"x": [0.0, 0.0], "w": [0.0, -0.85], "s": [0.0, 0.85], "a": [-0.85, 0.0], "d": [0.85, 0.0]}

    try:
        while True:
            try:
                raw = input(f"\n[t={room.field.tick} seat={room.human_seat or 'Watch'}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not raw:
                _render(room.tick(human_force=[0.0, 0.0]))
                continue
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                return 0
            if low == "reset0":
                _render(room.reset(reset_agent=True))
                continue
            if low == "async":
                room.start_async()
                print(f"Living pulse ON ({room.kernel_cfg.tick_interval_ms}ms).")
                continue
            if low == "sync":
                room.stop_async()
                print("Step-by-step Sync mode ON.")
                continue
            if low.startswith("tension "):
                try:
                    _render(room.set_tension(float(low.split(maxsplit=1)[1])))
                except ValueError:
                    print("Usage: tension 0.0 .. 1.0")
                continue
            if low.startswith("open "):
                try:
                    room.human_openness = max(0.0, min(1.0, float(low.split(maxsplit=1)[1])))
                    print(f"Human sensory openness set to {room.human_openness:.2f}.")
                except ValueError:
                    print("Usage: open 0.0 (closed) .. 1.0 (open)")
                continue
            if low.startswith("seat "):
                target = raw.split(maxsplit=1)[1].strip().upper()
                _render(room.set_human_seat(None if target == "NONE" else target))
                continue
            if low.startswith("version "):
                parts = raw.split()
                if len(parts) >= 3:
                    _render(room.set_seat_version(parts[1], parts[2]))
                else:
                    print("Usage: version <seat> <from-0|self_play|proxy|deceptive|resonant>")
                continue
            if low == "mirror":
                print(json.dumps(room.snapshot()["mirror"], indent=2))
                continue
            if low.startswith("logs"):
                parts = low.split(maxsplit=1)
                n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 6
                print(json.dumps(room.tail_events(n), indent=2))
                continue
            if low.startswith("shift"):
                parts = low.split(maxsplit=1)
                _render(room.trigger_shift(parts[1] if len(parts) > 1 else "auto"))
                continue
            if low.startswith("wave ") and room.human_seat is not None:
                parts = low.split()
                try:
                    deg = float(parts[1]) if len(parts) > 1 else 0.0
                    amp = float(parts[2]) if len(parts) > 2 else 0.7
                    rad = math.radians(deg)
                    _render(room.emit_human_wave(amp=amp, wave=[math.cos(rad), math.sin(rad), 0.3, 0.0], emit_immediately=True))
                except ValueError:
                    print("Usage: wave <angle_deg> <amp_0_to_1>")
                continue

            parts = raw.split(maxsplit=1)
            if parts[0].lower() in fkeys and room.human_seat is not None:
                fv = fkeys[parts[0].lower()]
                txt = parts[1].strip() if len(parts) > 1 else ""
                _render(room.tick(human_force=fv, human_text=txt))
                continue

            _render(room.emit_human_wave(text=raw, emit_immediately=True))
    finally:
        room.stop_async()
