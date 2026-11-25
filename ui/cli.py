"""Interactive terminal room for Omi v5 (co-occurring move + symbol + loudness, N=2/N=3, Trust Mirror)."""

from __future__ import annotations

import json
from typing import Any

from agents.runner import LiveRoom


def _fmt_agent(seat: str, ag: dict[str, Any]) -> str:
    p = ag.get("probabilities") or {}
    if not p or "motor" not in p:
        return f"Omi-{seat}: E={ag.get('energy', 1.0):.2f} (ready)"
    m, c, g = p["motor"], p["comm"], p["gate"]
    m_str = (
        " ".join(f"{k}:{v*100:2.0f}%" for k, v in m["probs"].items())
        if m["type"] == "discrete"
        else f"mu={m['mean']} std={m['std']}"
    )
    c_str = " ".join(f"{('SIL' if k == '<SILENCE>' else k)}:{v*100:2.0f}%" for k, v in c["probs"].items())
    g_ch = "/".join(f"{v:.2f}" for v in g.get("channels", [g["value"]]))
    pv = c.get("point_vec", [0.0, 0.0])
    return (
        f"Omi-{seat} Move [{m_str}] (H={m['entropy']:.2f})\n"
        f"Omi-{seat} Voc  [{c_str}] loud={c.get('loudness', 0.0):.2f} pt=({pv[0]:+.1f},{pv[1]:+.1f})\n"
        f"Omi-{seat} Gate [{g_ch}] | ListenΔ={p['counterfactual_listening_shift']:.3f} | E={ag['energy']:.2f}"
    )


def _render(snap: dict[str, Any]) -> None:
    print("\n" + snap["ansi"])
    for s in snap["seats"]:
        if s != snap["human_seat"]:
            print(_fmt_agent(s, snap["agents"][s]))
    conv = snap["convention"]
    print(
        f"Round {snap['round']} | Human={snap['human_seat'] or 'AI'} (E={snap['human_energy']:.2f} loud={snap['human_loudness']:.2f}) | "
        f"MI={conv['mutual_info_bits']:.3f}b | Align={conv['point_alignment']:+.2f} | Ripples={len(snap['ripples'])}"
    )
    print(f"Mirror: {snap['mirror_shift']['summary']}")
    print("Acoustic Field:")
    for ev in snap["bus"][-5:]:
        who = (ev.get("meta") or {}).get("seat_label", ev["sender"])
        print(f"  t={ev['tick']:02d} {who} [{ev['signal']}]: {ev['text']}")


def run_cli_room(room: LiveRoom) -> int:
    print("Omi v5 — Symmetric Vocal Tract · Vault Warmth · N-Agent Mirror")
    print("Move + Pulse together:  w/a/s/d/x [1-4 | text]  |  loud <0..1>  |  arc  |  seat A/B/C/none  |  next  |  mi  |  q")
    _render(room.snapshot())

    gkeys = {"x": 0, "w": 1, "s": 2, "a": 3, "d": 4}
    mkeys = {"x": [0.0, 0.0], "w": [0.0, 0.9], "s": [0.0, -0.9], "a": [-0.9, 0.0], "d": [0.9, 0.0]}
    skeys = {"1": "○", "2": "△", "3": "□", "4": "◇", "○": "○", "△": "△", "□": "□", "◇": "◇"}

    try:
        while True:
            try:
                raw = input(f"\n[R{room.match_round} seat={room.human_seat or 'AI'}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not raw:
                _render(room.tick(human_action=None))
                continue
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                return 0
            if low == "next":
                _render(room.next_round(reset_match=False))
                continue
            if low == "arc":
                _render(room.reset(arc_mode=not room.arc_mode))
                continue
            if low == "reset0":
                _render(room.reset(reset_agent=True))
                continue
            if low.startswith("loud "):
                try:
                    room.human_loudness = max(0.0, min(1.0, float(low.split(maxsplit=1)[1])))
                    print(f"Human loudness set to {room.human_loudness:.2f}.")
                except ValueError:
                    print("Usage: loud 0.2 (whisper) .. 1.0 (shout)")
                continue
            if low == "async":
                room.start_async()
                print(f"Async heartbeat ON ({room.kernel_cfg.tick_interval_ms}ms).")
                continue
            if low == "sync":
                room.stop_async()
                print("Sync heartbeat ON.")
                continue
            if low.startswith("seat "):
                target = raw.split(maxsplit=1)[1].strip().upper()
                _render(room.set_human_seat(None if target == "NONE" else target))
                continue
            if low == "mi":
                print(json.dumps(room.snapshot()["convention"], indent=2, ensure_ascii=False))
                continue
            if low.startswith("logs"):
                parts = low.split(maxsplit=1)
                n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 6
                print(json.dumps(room.tail_events(n), indent=2, ensure_ascii=False))
                continue
            if low.startswith("shift"):
                parts = low.split(maxsplit=1)
                _render(room.trigger_shift(parts[1] if len(parts) > 1 else "auto"))
                continue

            parts = raw.split(maxsplit=1)
            if parts[0].lower() in gkeys and room.human_seat is not None:
                mv = mkeys[parts[0].lower()] if room.world_cfg.backend == "mujoco" else gkeys[parts[0].lower()]
                sig = skeys.get(parts[1].strip()) if len(parts) > 1 else None
                txt = parts[1].strip() if (len(parts) > 1 and sig is None) else None
                _render(room.tick(human_action=mv, human_signal=sig, human_text=txt))
                continue
            if low in skeys and room.human_seat is not None:
                _render(room.queue_human_signal(signal=skeys[low], emit_immediately=True))
                continue

            _render(room.queue_human_signal(text=raw, emit_immediately=True))
    finally:
        room.stop_async()
