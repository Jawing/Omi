"""Minimal conserved-continuum terminal room for Omi 3.1 (stones, harmonic cores, eddies, adaptive depth & conservation)."""

from __future__ import annotations

import json
import math
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    if not ag.get("alive", True):
        return f"Omi-{seat}: [dissolved · potential in field]"
    p = ag.get("probabilities") or {}
    gen = ag.get("generation", 0)
    if not p or "force" not in p:
        return f"Omi-{seat} (g{gen}): E={ag.get('energy', 0.0):.2f} (present)"
    f, w, g = p["force"], p["wave"], p["gate"]
    g_ch = "/".join(f"{v:.2f}" for v in g.get("channels", [g["value"]]))
    sig = w.get("signature", [0.0, 0.0, 0.0, 0.0])
    phi = math.degrees(math.atan2(sig[1], sig[0])) if (abs(sig[0]) + abs(sig[1]) > 1e-4) else 0.0
    wave_s = f"EMIT amp={w.get('amp', 0.0):.2f} phi={phi:+.0f}deg" if w.get("emitted") else f"STILL ({w.get('still_prob', 0.0)*100:.0f}%)"
    return (
        f"Omi-{seat}(g{gen}) Force mu=({f['mean'][0]:+.2f},{f['mean'][1]:+.2f}) | Wave [{wave_s}] | "
        f"Gate [{g_ch}] | ListenΔ={p['counterfactual_listening_shift']:.3f} | E={ag['energy']:.2f}"
    )


def _render(snap: dict[str, Any]) -> None:
    hs = snap["human_seat"]
    led = snap.get("energy_ledger", {})
    if hs and hs in snap["views"]:
        v = snap["views"][hs]
        if not v.get("alive", True):
            print(f"\nDissolved ({hs}) · medium E={snap.get('ambient_energy', 0.0):.2f} (type 'embody' to condense at warmest peak)")
        else:
            peers_s = ", ".join(f"{k}@({p['pos'][0]:+.2f},{p['pos'][1]:+.2f})" for k, p in v["peers"].items()) or "none in sight"
            wd = v.get("warm_dir", [0.0, 0.0])
            print(
                f"\nYour Horizon ({hs}, r={v['sense_radius']:.2f}) | pos=({v['self_pos'][0]:+.2f},{v['self_pos'][1]:+.2f}) | "
                f"peers=[{peers_s}] | cores={len(v.get('cores') or [])} stones={len(v.get('stones') or [])} | warm_dir=({wd[0]:+.2f},{wd[1]:+.2f})"
            )
    else:
        print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != hs:
            ver = (snap.get("seat_versions") or {}).get(s, "from-0")
            print(f"[{ver}] " + _fmt_agent(s, snap["agents"][s]))
    m = snap["mirror"]
    print(
        f"t={snap['tick']} Depth {snap.get('depth', 1)} ({snap.get('challenge_mode', 'coop')}) "
        f"Cores {snap.get('cores_unlocked', 0)}/{snap.get('cores_total', 0)} [{snap['clock_mode']}{'/paused' if snap.get('is_paused') else ''}] | "
        f"E_tot={led.get('total', 0.0):.2f} (beings={led.get('beings', 0.0):.2f} cores={led.get('cores', 0.0):.2f} "
        f"waves={led.get('waves', 0.0):.3f} medium={led.get('medium', 0.0):.2f} dE={led.get('error', 0.0):.1e}) | "
        f"Seat={hs or 'Watch'} (E={snap['human_energy']:.2f} open={snap['human_openness']:.2f}) | "
        f"MI={m['mutual_info_bits']:.3f}b Echo={m['echo_coherence']:+.2f}"
    )
    for ev in snap["history"][-4:]:
        who = (ev.get("meta") or {}).get("label", ev["sender"])
        note = f' "{ev["note"]}"' if ev.get("note") else ""
        print(f"  t={ev['tick']:03d} {who} amp={ev['amp']:.2f} E={ev.get('energy', 0.0):.3f} w={[round(v, 2) for v in ev['wave']]}{note}")


def run_cli_room(room: LiveRoom) -> int:
    print("Omi 3.1 — Living Resonance · Wave-Reflecting Stones · Sight Shadows · Harmonic Cores · Adaptive Depth")
    print("Move: w/a/s/d/x [text] | wave <deg> <amp> | depth <1..8> | mode <coop|mixed|rival> | embody | tension <0..1> | open <0..1> | seat A/B/C/D/none | version B <...> | mirror | q")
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
            if low == "embody":
                _render(room.embody_human())
                continue
            if low in ("presence", "live", "step", "async", "sync"):
                _render(room.set_clock_mode(low))
                continue
            if low.startswith("depth "):
                try:
                    _render(room.set_depth_or_mode(depth=int(low.split(maxsplit=1)[1])))
                except ValueError:
                    print("Usage: depth <1..8>")
                continue
            if low.startswith("mode "):
                m_val = low.split(maxsplit=1)[1].strip()
                if m_val in ("coop", "mixed", "rival"):
                    _render(room.set_depth_or_mode(challenge_mode=m_val))
                else:
                    print("Usage: mode <coop|mixed|rival>")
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
                    print("Usage: version <seat> <from-0|self_play|proxy|deceptive|resonant|rival>")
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
        room.close()
