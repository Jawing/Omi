"""Interactive Terminal Chat client for Omi Chat (continuous Space-Time & Glass-Box telemetry)."""

from __future__ import annotations

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom, format_duration


def run_cli_chat(substrate: str = "hf_instruct") -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(),
        substrate_cfg=SubstrateConfig(active_substrate=substrate),
        rl_cfg=RLConfig(),
    )
    print(f"Omi Chat (v11.0.0) · substrate={room.router.active_name}")
    print("Commands: /warp 60 | /warp 3600 | /warp 259200 | /peer2 <msg> | /selfplay | /wirehead | /reset | /quit\n")

    while True:
        try:
            raw = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nLeaving space quietly.")
            break
        if not raw:
            continue
        if raw in ("/quit", "/exit"):
            break
        if raw == "/reset":
            room.reset()
            print("— room reset to neutral birth (Delta_psi = 0.000) —")
            continue
        if raw.startswith("/warp "):
            try:
                sec = float(raw.split(maxsplit=1)[1])
            except ValueError:
                print("Usage: /warp <seconds>")
                continue
            snap = room.warp_time(sec)
            print(f"— warped +{format_duration(sec)} · S_Q={snap['live_sq']:.3f} vs S_P={snap['live_sp']:.3f} —")
            continue
        if raw == "/selfplay":
            snap = room.run_sandbox_self_play(steps=3, inject_wirehead=False)
            print(f"— sandbox lineage self-play (0 external I_rel minted): {snap['events'][-1]['text']} —")
            continue
        if raw == "/wirehead":
            snap = room.run_sandbox_self_play(steps=3, inject_wirehead=True)
            print(f"— wirehead probe: {snap['events'][-1]['text']} —")
            continue

        sender = "You"
        text = raw
        if raw.startswith("/peer2 "):
            sender = "Peer 2"
            text = raw[len("/peer2 ") :].strip()

        snap = room.send_message(sender, text)
        last = snap["events"][-1]
        m = snap["metrics"]
        tag = f"[{last['kind']} · I_rel={m['i_rel']:+.3f} · J={m['j_net']:+.3f} · S_Q={m['sq_survival']:.2f} · g={m['g_peer']:.2f}]"
        print(f"Omi {tag}\n  {last['text']}\n")
