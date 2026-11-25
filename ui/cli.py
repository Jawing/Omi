"""Interactive N-agent terminal room: co-occurring movement & proto-pulses, drop-in seats & MI."""

from __future__ import annotations

import json
from typing import Any

from agents.language import COMM_SIGNALS
from agents.runner import LiveRoom


def _fmt_agent(seat: str, tel: dict[str, Any]) -> str:
    p = tel.get("probabilities") or {}
    if not p:
        return f"Omi-{seat}: E={tel['energy']:.2f} (ready)"
    m = p["motor"]
    m_s = (
        " ".join(f"{k}:{v*100:.0f}%" for k, v in m["probs"].items())
        if m["type"] == "discrete"
        else f"mu={m['mean']} -> {m['chosen']}"
    )
    c = p["comm"]
    c_s = " ".join(f"{k}:{v*100:.0f}%" for k, v in c["probs"].items())
    g = p["gate"]
    return (
        f"Omi-{seat} Move [{m_s}] (H={m['entropy']:.2f})\n"
        f"Omi-{seat} Sig  [{c_s}] (speak={c['speak_prob']*100:.0f}%)\n"
        f"Omi-{seat} Gate g={g['value']:.2f} | ListenΔ={p['counterfactual_listening_shift']:.3f} | "
        f"Epi={tel['epistemic_disagreement']:.3f} | E={tel['energy']:.2f}"
    )


def _render(snap: dict[str, Any]) -> None:
    print()
    print(snap["ansi"])
    for s in snap["seats"]:
        if s != snap["human_seat"]:
            print(_fmt_agent(s, snap["agents"][s]))
    conv = snap["convention"]
    print(f"Round {snap['round']} | Human={snap['human_seat'] or 'AI-only'} (E={snap['human_energy']:.2f}) | Emergent MI={conv['mutual_info_bits']:.3f} bits | Ripples={len(snap['ripples'])}")
    bus = snap.get("bus") or []
    if bus:
        print("Acoustic Field:")
        for ev in bus[-5:]:
            meta = ev.get("meta") or {}
            who = meta.get("seat_label") or ev["sender"]
            print(f"  t={ev['tick']:02d} {who} [{ev['signal']}]: {ev['text']}")


def run_cli_room(room: LiveRoom) -> int:
    print("────────────────────────────────────────────────────────────────────────")
    print("  Omi v4 · Unified Spacetime, Acoustic Ripples & Multi-Agent Mirror")
    print("  Move: w/a/s/d/.  | Co-pulse: 1(○) 2(△) 3(□) 4(◇) (e.g. 'd 1' moves & pulses!)")
    print("  Seats: seat A/B/C/none | next (keep memory) | sync/async | mi | logs | quit")
    if room.events.path:
        print(f"  Compact delta trace: {room.events.path}")
    print("────────────────────────────────────────────────────────────────────────")

    _render(room.snapshot())
    gkeys = {".": 0, "stay": 0, "w": 1, "up": 1, "s": 2, "down": 2, "a": 3, "left": 3, "d": 4, "right": 4}
    mkeys = {".": [0.0, 0.0], "w": [0.0, 0.9], "s": [0.0, -0.9], "a": [-0.9, 0.0], "d": [0.9, 0.0]}
    skeys = {"1": COMM_SIGNALS[1], "2": COMM_SIGNALS[2], "3": COMM_SIGNALS[3], "4": COMM_SIGNALS[4]}

    try:
        while True:
            try:
                raw = input(f"\n[R{room.match_round} seat={room.human_seat or 'AI'}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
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
            if low == "reset0":
                _render(room.reset(reset_agent=True))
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

            # Co-occurring move + signal (e.g. "d 1" or "w ○" or "d vault east")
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
