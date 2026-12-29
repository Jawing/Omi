"""Interactive terminal chat client for Omi Chat (standalone or attached via --url)."""

from __future__ import annotations

import datetime
import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from core.portal import OmiPortal


def _parse_duration_sec(token: str) -> float | None:
    s = (token or "").strip().lower()
    if not s:
        return None
    mult = 1.0
    if s.endswith("s"):
        s = s[:-1]
    elif s.endswith("m"):
        mult = 60.0
        s = s[:-1]
    elif s.endswith("h"):
        mult = 3600.0
        s = s[:-1]
    elif s.endswith("d"):
        mult = 86400.0
        s = s[:-1]
    try:
        val = float(s) * mult
    except ValueError:
        return None
    return val if val > 0.0 else None


def _fmt_clock(ts_wall: Any) -> str:
    if not ts_wall:
        return ""
    try:
        dt = datetime.datetime.fromtimestamp(float(ts_wall))
        return dt.strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _fmt_interval(sec: float) -> str:
    s = max(0.0, float(sec))
    if s < 60.0:
        return f"{int(s)}s"
    if s < 3600.0:
        return f"{s / 60.0:.1f}m"
    if s < 86400.0:
        return f"{s / 3600.0:.1f}h"
    return f"{s / 86400.0:.1f}d"


def _format_status_line(snap: dict[str, Any]) -> str:
    m = snap.get("metrics") or {}
    ad = snap.get("adapter") or {}
    status = str(snap.get("status", "active"))
    if status == "active" and str(m.get("omi_substrate", "")) == "consolidate":
        status = "consolidating"
    e_now = float(snap.get("energy", m.get("energy", 0.0)))
    e_max = float(snap.get("energy_max", m.get("energy_max", 6.0)))
    beta = float(m.get("beta", 0.35))
    reply_pct = 100.0 * float(m.get("incoming_speak_prob", 0.5))
    init_hz = float(m.get("express_rate_hz", 0.0))
    init_lbl = _fmt_interval(1.0 / init_hz) if init_hz > 1e-7 else "∞"
    i_sp = float(m.get("i_space", 0.0))
    i_t = float(m.get("i_time", 0.0))
    j_net = float(m.get("j_net", 0.0))
    kl = float(ad.get("kl_last", m.get("kl_space", 0.0)))
    dn = float(ad.get("delta_norm", 0.0))
    mem = int(ad.get("memory_count", 0))
    consol = int(ad.get("consolidate_steps", 0))
    step = int(snap.get("step", 0))
    return (
        f"{status} · E={e_now:.2f}/{e_max:.1f} · β={beta:.2f} · Reply={reply_pct:.0f}% · Init={init_lbl} "
        f"· I_sp={i_sp:+.2f} I_t={i_t:+.2f} J={j_net:+.2f} · KL={kl:.3f} ‖Δψ‖={dn:.3f} · mem={mem} consol={consol} step={step}"
    )


def _format_msg_block(msg: dict[str, Any], *, show_divider: bool = True) -> str:
    lines: list[str] = []
    if show_divider and float(msg.get("dt_prev", 0.0) or 0.0) >= 60.0:
        lbl = str(msg.get("dt_label") or _fmt_interval(float(msg.get("dt_prev", 0.0))))
        lines.append(f"─── {lbl} quiet ───")
    wall = _fmt_clock(msg.get("ts_wall"))
    ts = f" [{wall}]" if wall else ""
    if msg.get("kind") == "omi":
        meta = msg.get("meta") or {}
        tag = " (initiated)" if meta.get("spontaneous") else ""
        lines.append(f"Omi{tag}{ts} > {msg.get('text', '')}")
    else:
        sender = str(msg.get("sender") or "You")
        lines.append(f"{sender}{ts} > {msg.get('text', '')}")
    return "\n".join(lines)


class _LocalBackend:
    def __init__(self, portal: OmiPortal, state_path: str | None) -> None:
        self.portal = portal
        self.state_path = state_path

    def header(self) -> str:
        sub = self.portal.primary.router.get()
        model_id = getattr(sub, "model_id", sub.name)
        dev = getattr(sub, "device", "cpu")
        return f"Omi Chat (local) · {model_id} ({dev}) · state: {self.state_path or 'ephemeral'}"

    def snapshot(self) -> dict[str, Any]:
        return self.portal.snapshot()

    def send_message(self, text: str) -> dict[str, Any]:
        return self.portal.send_user_message(text)

    def grant_energy(self, amount: float) -> dict[str, Any]:
        return self.portal.grant_energy(amount)

    def set_paused(self, paused: bool) -> dict[str, Any]:
        return self.portal.set_paused(paused)

    def advance_clock(self, seconds: float) -> dict[str, Any]:
        return self.portal.advance_clock(seconds)

    def set_beta(self, beta: float) -> dict[str, Any]:
        return self.portal.update_physics(metabolic_beta=beta)

    def add_friend(self, peer_id: str) -> dict[str, Any]:
        return self.portal.add_friend(peer_id)

    def remove_friend(self, peer_id: str) -> dict[str, Any]:
        return self.portal.remove_friend(peer_id)

    def readapt(self, steps: int = 4) -> dict[str, Any]:
        return self.portal.readapt_all(steps=steps)

    def save(self) -> dict[str, Any]:
        return self.portal.save_state()

    def backup(self) -> dict[str, Any]:
        return self.portal.create_backup()

    def reset(self) -> dict[str, Any]:
        return self.portal.reset()

    def close(self) -> None:
        self.portal.stop_heartbeat()


class _RemoteBackend:
    def __init__(self, base_url: str, *, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._health = self._req("GET", "/api/health")

    def _req(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            try:
                msg = str(json.loads(body).get("error", body))
            except Exception:
                msg = body or str(exc)
            raise RuntimeError(f"HTTP {exc.code}: {msg}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach {self.base_url}: {exc.reason}") from exc

    def header(self) -> str:
        model_id = self._health.get("model_id", self._health.get("substrate", "omi"))
        dev = self._health.get("device", "?")
        st = self._health.get("state_path") or "ephemeral"
        return f"Omi Chat (attached {self.base_url}) · {model_id} ({dev}) · state: {st}"

    def snapshot(self) -> dict[str, Any]:
        return self._req("GET", "/api/state")

    def send_message(self, text: str) -> dict[str, Any]:
        return self._req("POST", "/api/message", {"text": text})

    def grant_energy(self, amount: float) -> dict[str, Any]:
        return self._req("POST", "/api/grant_energy", {"amount": float(amount)})

    def set_paused(self, paused: bool) -> dict[str, Any]:
        return self._req("POST", "/api/pause", {"paused": bool(paused)})

    def advance_clock(self, seconds: float) -> dict[str, Any]:
        return self._req("POST", "/api/advance_clock", {"seconds": float(seconds)})

    def set_beta(self, beta: float) -> dict[str, Any]:
        return self._req("POST", "/api/physics", {"metabolic_beta": float(beta)})

    def add_friend(self, peer_id: str) -> dict[str, Any]:
        return self._req("POST", "/api/friends", {"node_id": peer_id, "action": "add"})

    def remove_friend(self, peer_id: str) -> dict[str, Any]:
        return self._req("POST", "/api/friends", {"node_id": peer_id, "action": "remove"})

    def readapt(self, steps: int = 4) -> dict[str, Any]:
        return self._req("POST", "/api/readapt", {"steps": int(steps)})

    def save(self) -> dict[str, Any]:
        snap = self._req("POST", "/api/save", {})
        return dict(snap.get("last_saved") or {"size_kb": "?", "path": self._health.get("state_path", "?")})

    def backup(self) -> dict[str, Any]:
        return self._req("POST", "/api/backup", {})

    def reset(self) -> dict[str, Any]:
        return self._req("POST", "/api/reset", {})

    def close(self) -> None:
        return None


_HELP_LINE = (
    "Commands: /status · /ff <1m|15m|1h|1d|3d> · /beta <v> · /grant [amt] · /full · "
    "/pause · /resume · /peers · /add <id> · /remove <id> · /readapt · /save · /backup · /reset · /quit"
)


def run_cli_chat(
    substrate: str = "hf_instruct",
    *,
    hf_model: str | None = None,
    device: str = "auto",
    state_path: str | None = None,
    url: str | None = None,
) -> None:
    backend: _LocalBackend | _RemoteBackend
    if url:
        backend = _RemoteBackend(url)
    else:
        portal = OmiPortal.create(
            substrate=substrate,
            hf_model=hf_model,
            device=device,
            enable_heartbeat=True,
            state_path=state_path,
        )
        backend = _LocalBackend(portal, state_path)

    init_snap = backend.snapshot()
    seen_lock = threading.Lock()
    seen_ids: set[int] = {int(m["id"]) for m in init_snap.get("messages", [])}
    state_track: dict[str, Any] = {
        "status": str(init_snap.get("status", "active")),
        "consol": int((init_snap.get("adapter") or {}).get("consolidate_steps", 0)),
    }
    stop_evt = threading.Event()

    def _watch_spontaneous() -> None:
        while not stop_evt.wait(1.0):
            try:
                snap = backend.snapshot()
            except Exception:
                continue
            notices: list[str] = []
            with seen_lock:
                for msg in snap.get("messages", []):
                    mid = int(msg["id"])
                    if mid not in seen_ids:
                        seen_ids.add(mid)
                        if msg.get("kind") == "omi":
                            notices.append(_format_msg_block(msg, show_divider=True))
                cur_status = str(snap.get("status", "active"))
                if cur_status != str(state_track["status"]):
                    state_track["status"] = cur_status
                    if cur_status == "inactive":
                        notices.append("— inactive (E = 0 · 0 W standby; regenerating or /grant) —")
                    elif cur_status == "paused":
                        notices.append("— paused (0 W standby) —")
                    else:
                        notices.append("— active —")
                cur_consol = int((snap.get("adapter") or {}).get("consolidate_steps", 0))
                if cur_consol > int(state_track["consol"]):
                    state_track["consol"] = cur_consol
                    ad = snap.get("adapter") or {}
                    notices.append(
                        f"— consolidated quietly (consol={cur_consol}, ‖Δψ‖={float(ad.get('delta_norm', 0.0)):.3f}, "
                        f"KL={float(ad.get('kl_last', 0.0)):.3f}) —"
                    )
            if notices:
                print("\n" + "\n".join(notices) + "\nYou > ", end="", flush=True)

    watcher = threading.Thread(target=_watch_spontaneous, daemon=True)
    watcher.start()

    print(backend.header())
    print(_HELP_LINE)
    print(f"  {_format_status_line(init_snap)}\n")
    existing = init_snap.get("messages", [])
    if existing:
        tail_msgs = existing[-6:]
        if len(existing) > len(tail_msgs):
            print(f"  … showing last {len(tail_msgs)} of {len(existing)} messages …")
        for idx, msg in enumerate(tail_msgs):
            print(_format_msg_block(msg, show_divider=(idx > 0)))
        print()

    try:
        while True:
            try:
                raw = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not raw:
                continue
            if raw in ("/quit", "/exit"):
                break
            if raw == "/help":
                print(_HELP_LINE)
                continue
            try:
                if raw == "/status":
                    print(f"— {_format_status_line(backend.snapshot())} —")
                    continue
                if raw == "/reset":
                    s = backend.reset()
                    with seen_lock:
                        seen_ids.clear()
                        state_track["status"] = str(s.get("status", "active"))
                        state_track["consol"] = int((s.get("adapter") or {}).get("consolidate_steps", 0))
                    print(f"— reset to neutral birth ({_format_status_line(s)}) —")
                    continue
                if raw.startswith("/readapt"):
                    parts = raw.split()
                    steps = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 4
                    s = backend.readapt(steps=steps)
                    ad = s.get("adapter") or {}
                    print(f"— re-adapted Delta_psi ({ad.get('memory_count', 0)} memories, ‖Δψ‖={float(ad.get('delta_norm', 0.0)):.3f}) —")
                    continue
                if raw == "/save":
                    info = backend.save()
                    print(f"— saved checkpoint ({info.get('size_kb', '?')} KB -> {info.get('path', '?')}) —")
                    continue
                if raw == "/backup":
                    info = backend.backup()
                    print(f"— created backup ({info.get('size_kb', '?')} KB -> {info.get('path', '?')}) —")
                    continue
                if raw.startswith("/grant"):
                    parts = raw.split()
                    amt = float(parts[1]) if len(parts) > 1 else 1.0
                    s = backend.grant_energy(amt)
                    print(f"— granted +{amt:.2f} E (now {float(s['energy']):.2f}/{float(s['energy_max']):.1f} · {s['status']}) —")
                    continue
                if raw == "/full":
                    cur = backend.snapshot()
                    need = max(0.05, float(cur.get("energy_max", 6.0)) - float(cur.get("energy", 0.0)))
                    s = backend.grant_energy(min(20.0, need))
                    print(f"— energy full ({float(s['energy']):.2f}/{float(s['energy_max']):.1f} · {s['status']}) —")
                    continue
                if raw.startswith("/ff"):
                    parts = raw.split()
                    sec = _parse_duration_sec(parts[1]) if len(parts) > 1 else 900.0
                    if sec is None:
                        print("— usage: /ff <1m|15m|1h|1d|3d|seconds> —")
                        continue
                    s = backend.advance_clock(sec)
                    new_blocks: list[str] = []
                    with seen_lock:
                        for msg in s.get("messages", []):
                            mid = int(msg["id"])
                            if mid not in seen_ids:
                                seen_ids.add(mid)
                                if msg.get("kind") == "omi":
                                    new_blocks.append(_format_msg_block(msg, show_divider=True))
                        state_track["status"] = str(s.get("status", "active"))
                        state_track["consol"] = int((s.get("adapter") or {}).get("consolidate_steps", 0))
                    print(f"— fast-forwarded +{_fmt_interval(sec)} ({_format_status_line(s)}) —")
                    for blk in new_blocks:
                        print(blk)
                    continue
                if raw.startswith("/beta"):
                    parts = raw.split()
                    if len(parts) < 2:
                        print("— usage: /beta <value> (e.g. /beta 0.10 or /beta 1.50) —")
                        continue
                    beta_val = float(parts[1])
                    s = backend.set_beta(beta_val)
                    print(f"— β set to {float((s.get('metrics') or {}).get('beta', beta_val)):.2f} —")
                    continue
                if raw == "/pause":
                    backend.set_paused(True)
                    with seen_lock:
                        state_track["status"] = "paused"
                    print("— paused (0 W standby; baseline regen continues) —")
                    continue
                if raw == "/resume":
                    s = backend.set_paused(False)
                    with seen_lock:
                        state_track["status"] = str(s.get("status", "active"))
                    if s["status"] == "inactive":
                        print("— inactive (E = 0; regenerating or use /grant) —")
                    else:
                        print(f"— {s['status']} —")
                    continue
                if raw.startswith("/add "):
                    pid = raw[5:].strip()
                    backend.add_friend(pid)
                    print(f"— connected peer {pid} —")
                    continue
                if raw.startswith("/remove "):
                    pid = raw[8:].strip()
                    backend.remove_friend(pid)
                    print(f"— removed peer {pid} —")
                    continue
                if raw in ("/peers", "/portal"):
                    p = backend.snapshot()["portal"]
                    for n in p["nodes"]:
                        tag = "local" if n["is_self"] else ("connected" if n["is_friend"] else f"match {int(n['compatibility'] * 100)}%")
                        print(f"  {n['node_id']} ({n['owner']} · {tag}) · E={n['energy']:.2f}/{n['energy_max']:.1f} · {n['status']}")
                    continue
                if raw.startswith("/"):
                    print(f"— unknown command '{raw}' (try /help) —")
                    continue

                pre = backend.snapshot()
                if pre["status"] != "active":
                    hint = "/resume" if pre["status"] == "paused" else "/grant"
                    print(f"— {pre['status']} (message not sent; use {hint}) —")
                    continue

                snap = backend.send_message(raw)
                replies: list[str] = []
                with seen_lock:
                    for msg in snap.get("messages", []):
                        mid = int(msg["id"])
                        if mid not in seen_ids:
                            seen_ids.add(mid)
                            if msg.get("kind") == "omi":
                                replies.append(_format_msg_block(msg, show_divider=False))
                    state_track["status"] = str(snap.get("status", "active"))
                    state_track["consol"] = int((snap.get("adapter") or {}).get("consolidate_steps", 0))
                if replies:
                    for blk in replies:
                        print(blk)
                else:
                    print("— Omi held silence —")
                time.sleep(0.05)
            except Exception as exc:
                print(f"— error: {exc} —")
    finally:
        stop_evt.set()
        backend.close()
