"""Interactive terminal chat client for Omi Chat (standalone or attached via --url)."""

from __future__ import annotations

import datetime
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from core.portal import OmiPortal


def _use_color() -> bool:
    return bool(sys.stdout.isatty()) and not bool(os.environ.get("NO_COLOR"))


def _ansi(text: str, code: str, *, color: bool) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if color else text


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


def _format_notice_line(notice: dict[str, Any] | str, *, ts_wall: Any = None, color: bool = False) -> str:
    if isinstance(notice, dict):
        text = str(notice.get("text", "")).strip()
        wall = _fmt_clock(notice.get("ts_wall")) or _fmt_clock(ts_wall)
        kind = str(notice.get("kind", "status"))
    else:
        text = str(notice).strip()
        wall = _fmt_clock(ts_wall or time.time())
        kind = "status"
    prefix = f"[{wall}] " if wall else ""
    line = f"  · {prefix}{text}"
    if kind == "consolidate":
        return _ansi(line, "2;36", color=color)
    return _ansi(line, "2", color=color)


_ACTION_LABELS: dict[str, str] = {
    "hold_silence": "holding silence",
    "reading": "reading…",
    "writing": "writing…",
    "consolidating": "consolidating quietly…",
    "paused": "paused · 0 W",
    "inactive": "inactive · E=0",
}


def _action_label(activity: str) -> str:
    return _ACTION_LABELS.get(str(activity or "").strip(), str(activity or "holding silence"))


def _snap_activity(snap: dict[str, Any]) -> str:
    act = str(snap.get("live_activity") or "").strip()
    if act:
        return act
    st = str(snap.get("status", "active")).strip()
    return "hold_silence" if st == "active" else st


def _format_prompt(activity: str, *, color: bool = False) -> str:
    badge = _ansi(f"[{_action_label(activity)}]", "2", color=color)
    return f"{badge} {_ansi('You', '1;33', color=color)} > "


def _format_async_redraw(lines: list[str], prompt_str: str, *, is_tty: bool) -> str:
    """Erase the idle prompt line in place on a TTY so background Omi turns never leave a ghost 'You >' line."""
    prefix = "\r\x1b[2K" if is_tty else "\n"
    return f"{prefix}" + "\n".join(lines) + f"\n{prompt_str}"


def _format_transient_action(activity: str, *, color: bool = False) -> str:
    return "\r\x1b[2K" + _ansi(f"  · Omi is {_action_label(activity)}", "2;36", color=color)


def _format_msg_block(msg: dict[str, Any], *, show_divider: bool = True, color: bool = False) -> str:
    lines: list[str] = []
    if show_divider and float(msg.get("dt_prev", 0.0) or 0.0) >= 60.0:
        lbl = str(msg.get("dt_label") or _fmt_interval(float(msg.get("dt_prev", 0.0))))
        lines.append(_ansi(f"─── {lbl} quiet ───", "2", color=color))
    wall = _fmt_clock(msg.get("ts_wall"))
    ts = _ansi(f" [{wall}]", "2", color=color) if wall else ""
    is_omi = msg.get("kind") == "omi"
    sender_raw = "Omi" if is_omi else str(msg.get("sender") or "You")
    sender = _ansi(sender_raw, "1;36" if is_omi else "1;33", color=color)
    lines.append(f"{sender}{ts} > {msg.get('text', '')}")
    return "\n".join(lines)


def _merge_timeline(
    messages: list[dict[str, Any]], notices: list[dict[str, Any]]
) -> list[tuple[str, dict[str, Any]]]:
    """Chronologically interleave chat messages and observational timeline notices."""
    items: list[tuple[float, int, int, str, dict[str, Any]]] = []
    for idx, m in enumerate(messages):
        t_key = float(m.get("ts_wall") or m.get("t_rel") or 0.0)
        items.append((t_key, 0, idx, "msg", m))
    for idx, n in enumerate(notices):
        t_key = float(n.get("ts_wall") or n.get("t_rel") or 0.0)
        items.append((t_key, 1, idx, "notice", n))
    items.sort(key=lambda x: (x[0], x[1], x[2]))
    return [(kind, obj) for _, _, _, kind, obj in items]


class _LocalBackend:
    def __init__(self, portal: OmiPortal, state_path: str | None) -> None:
        self.portal = portal
        self.state_path = state_path

    def header(self) -> str:
        sub = self.portal.primary.router.get()
        model_id = getattr(sub, "model_id", sub.name)
        dev = getattr(sub, "device", "cpu")
        return f"Omi Chat (local) · {model_id} ({dev}) · state: {self.state_path or 'ephemeral'}"

    def live_activity(self) -> str:
        return self.portal.primary.live_activity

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

    def _req(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=(self.timeout if timeout is None else float(timeout))) as resp:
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

    def live_activity(self) -> str:
        info = self._req("GET", "/api/health", timeout=3.0)
        return str(info.get("live_activity") or "hold_silence")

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

    is_tty = bool(sys.stdout.isatty())
    color = _use_color()

    init_snap = backend.snapshot()
    seen_lock = threading.Lock()
    term_lock = threading.Lock()
    seen_ids: set[int] = {int(m["id"]) for m in init_snap.get("messages", [])}
    seen_notice_ids: set[int] = {int(n["id"]) for n in init_snap.get("notices", [])}
    current_activity = [_snap_activity(init_snap)]
    transient_shown = [""]
    in_flight = threading.Event()
    stop_evt = threading.Event()

    def _prompt() -> str:
        return _format_prompt(current_activity[0], color=color)

    def _sync_seen(snap: dict[str, Any], *, include_omi_replies: bool = True, include_notices: bool = True) -> list[str]:
        """Collect unseen messages & observational notices in chronological order under seen_lock."""
        new_msgs: list[dict[str, Any]] = []
        new_notices: list[dict[str, Any]] = []
        with seen_lock:
            for msg in snap.get("messages", []):
                mid = int(msg["id"])
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    if include_omi_replies and msg.get("kind") == "omi":
                        new_msgs.append(msg)
            for nt in snap.get("notices", []):
                nid = int(nt["id"])
                if nid not in seen_notice_ids:
                    seen_notice_ids.add(nid)
                    if include_notices:
                        new_notices.append(nt)
        out: list[str] = []
        for kind, obj in _merge_timeline(new_msgs, new_notices):
            if kind == "msg":
                out.append(_format_msg_block(obj, show_divider=True, color=color))
            else:
                out.append(_format_notice_line(obj, color=color))
        return out

    def _run_with_live_action(fn: Callable[[], dict[str, Any]], *, default_activity: str | None = None) -> dict[str, Any]:
        """Execute a foreground backend call while showing live lock-free Omi action in place on TTY."""
        box: list[Any] = [None, None]
        done = threading.Event()

        def _worker() -> None:
            try:
                box[0] = fn()
            except Exception as exc:
                box[1] = exc
            finally:
                done.set()

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        shown = ""
        try:
            while not done.wait(0.25):
                if not is_tty:
                    continue
                try:
                    act = backend.live_activity()
                except Exception:
                    act = ""
                disp = act if act in ("reading", "writing", "consolidating") else (default_activity or "")
                if disp and disp != shown:
                    with term_lock:
                        sys.stdout.write(_format_transient_action(disp, color=color))
                        sys.stdout.flush()
                    shown = disp
        finally:
            if shown and is_tty:
                with term_lock:
                    sys.stdout.write("\r\x1b[2K")
                    sys.stdout.flush()
        if box[1] is not None:
            raise box[1]
        return box[0]

    def _watch_spontaneous() -> None:
        while not stop_evt.wait(0.35 if transient_shown[0] else 1.0):
            if in_flight.is_set():
                continue
            try:
                act = backend.live_activity()
            except Exception:
                continue
            if in_flight.is_set():
                continue
            if act in ("reading", "writing", "consolidating"):
                if is_tty and transient_shown[0] != act:
                    with term_lock:
                        if not in_flight.is_set():
                            sys.stdout.write(_format_transient_action(act, color=color))
                            sys.stdout.flush()
                            transient_shown[0] = act
                continue
            try:
                snap = backend.snapshot()
            except Exception:
                continue
            if in_flight.is_set():
                continue
            lines = _sync_seen(snap, include_omi_replies=True, include_notices=True)
            rest_act = _snap_activity(snap)
            with term_lock:
                if in_flight.is_set():
                    continue
                prev_act = current_activity[0]
                current_activity[0] = rest_act
                had_transient = bool(transient_shown[0])
                transient_shown[0] = ""
                if lines:
                    sys.stdout.write(_format_async_redraw(lines, _prompt(), is_tty=is_tty))
                    sys.stdout.flush()
                elif is_tty and (had_transient or rest_act != prev_act):
                    sys.stdout.write("\r\x1b[2K" + _prompt())
                    sys.stdout.flush()

    watcher = threading.Thread(target=_watch_spontaneous, daemon=True)
    watcher.start()

    print(_ansi(backend.header(), "1", color=color))
    print(_ansi(_HELP_LINE, "2", color=color))
    print(_ansi(f"  {_format_status_line(init_snap)}", "2", color=color) + "\n")
    timeline = _merge_timeline(list(init_snap.get("messages", [])), list(init_snap.get("notices", [])))
    if timeline:
        tail_items = timeline[-10:]
        if len(timeline) > len(tail_items):
            print(_ansi(f"  … showing last {len(tail_items)} of {len(timeline)} events …", "2", color=color))
        seen_first_msg = False
        for kind, obj in tail_items:
            if kind == "msg":
                print(_format_msg_block(obj, show_divider=seen_first_msg, color=color))
                seen_first_msg = True
            else:
                print(_format_notice_line(obj, color=color))
        print()

    try:
        while True:
            try:
                raw = input(_prompt()).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not raw:
                continue
            if raw in ("/quit", "/exit"):
                break
            if raw == "/help":
                print(_ansi(_HELP_LINE, "2", color=color))
                continue
            try:
                if raw == "/status":
                    st_snap = backend.snapshot()
                    current_activity[0] = _snap_activity(st_snap)
                    print(_format_notice_line(_format_status_line(st_snap), color=color))
                    continue
                if raw == "/reset":
                    in_flight.set()
                    try:
                        s = backend.reset()
                        current_activity[0] = _snap_activity(s)
                        with seen_lock:
                            seen_ids.clear()
                            seen_notice_ids.clear()
                    finally:
                        in_flight.clear()
                    print(_format_notice_line(f"reset to neutral birth ({_format_status_line(s)})", color=color))
                    continue
                if raw.startswith("/readapt"):
                    parts = raw.split()
                    steps = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 4
                    in_flight.set()
                    try:
                        s = _run_with_live_action(lambda _steps=steps: backend.readapt(steps=_steps), default_activity="consolidating")
                        current_activity[0] = _snap_activity(s)
                    finally:
                        in_flight.clear()
                    ad = s.get("adapter") or {}
                    print(_format_notice_line(f"re-adapted Delta_psi ({ad.get('memory_count', 0)} memories, ‖Δψ‖={float(ad.get('delta_norm', 0.0)):.3f})", color=color))
                    continue
                if raw == "/save":
                    info = backend.save()
                    print(_format_notice_line(f"saved checkpoint ({info.get('size_kb', '?')} KB -> {info.get('path', '?')})", color=color))
                    continue
                if raw == "/backup":
                    info = backend.backup()
                    print(_format_notice_line(f"created backup ({info.get('size_kb', '?')} KB -> {info.get('path', '?')})", color=color))
                    continue
                if raw.startswith("/grant"):
                    parts = raw.split()
                    amt = float(parts[1]) if len(parts) > 1 else 1.0
                    in_flight.set()
                    try:
                        s = backend.grant_energy(amt)
                        current_activity[0] = _snap_activity(s)
                        _sync_seen(s, include_omi_replies=False, include_notices=False)
                    finally:
                        in_flight.clear()
                    print(_format_notice_line(f"granted +{amt:.2f} E (now {float(s['energy']):.2f}/{float(s['energy_max']):.1f} · {s['status']})", color=color))
                    continue
                if raw == "/full":
                    in_flight.set()
                    try:
                        cur = backend.snapshot()
                        need = max(0.05, float(cur.get("energy_max", 6.0)) - float(cur.get("energy", 0.0)))
                        s = backend.grant_energy(min(20.0, need))
                        current_activity[0] = _snap_activity(s)
                        _sync_seen(s, include_omi_replies=False, include_notices=False)
                    finally:
                        in_flight.clear()
                    print(_format_notice_line(f"energy full ({float(s['energy']):.2f}/{float(s['energy_max']):.1f} · {s['status']})", color=color))
                    continue
                if raw.startswith("/ff"):
                    parts = raw.split()
                    sec = _parse_duration_sec(parts[1]) if len(parts) > 1 else 900.0
                    if sec is None:
                        print(_format_notice_line("usage: /ff <1m|15m|1h|1d|3d|seconds>", color=color))
                        continue
                    in_flight.set()
                    try:
                        s = _run_with_live_action(lambda _sec=sec: backend.advance_clock(_sec), default_activity=None)
                        current_activity[0] = _snap_activity(s)
                        new_lines = _sync_seen(s, include_omi_replies=True, include_notices=True)
                    finally:
                        in_flight.clear()
                    print(_format_notice_line(f"fast-forwarded +{_fmt_interval(sec)} ({_format_status_line(s)})", color=color))
                    for line in new_lines:
                        print(line)
                    continue
                if raw.startswith("/beta"):
                    parts = raw.split()
                    if len(parts) < 2:
                        print(_format_notice_line("usage: /beta <value> (e.g. /beta 0.10 or /beta 1.50)", color=color))
                        continue
                    beta_val = float(parts[1])
                    s = backend.set_beta(beta_val)
                    print(_format_notice_line(f"β set to {float((s.get('metrics') or {}).get('beta', beta_val)):.2f}", color=color))
                    continue
                if raw == "/pause":
                    in_flight.set()
                    try:
                        s = backend.set_paused(True)
                        current_activity[0] = _snap_activity(s)
                        _sync_seen(s, include_omi_replies=False, include_notices=False)
                    finally:
                        in_flight.clear()
                    print(_format_notice_line("paused · 0 W standby (baseline regen continues)", color=color))
                    continue
                if raw == "/resume":
                    in_flight.set()
                    try:
                        s = backend.set_paused(False)
                        current_activity[0] = _snap_activity(s)
                        _sync_seen(s, include_omi_replies=False, include_notices=False)
                    finally:
                        in_flight.clear()
                    if s["status"] == "inactive":
                        print(_format_notice_line("inactive · E = 0 · regenerating or /grant", color=color))
                    else:
                        print(_format_notice_line(str(s["status"]), color=color))
                    continue
                if raw.startswith("/add "):
                    pid = raw[5:].strip()
                    backend.add_friend(pid)
                    print(_format_notice_line(f"connected peer {pid}", color=color))
                    continue
                if raw.startswith("/remove "):
                    pid = raw[8:].strip()
                    backend.remove_friend(pid)
                    print(_format_notice_line(f"removed peer {pid}", color=color))
                    continue
                if raw in ("/peers", "/portal"):
                    p = backend.snapshot()["portal"]
                    for n in p["nodes"]:
                        tag = "local" if n["is_self"] else ("connected" if n["is_friend"] else f"match {int(n['compatibility'] * 100)}%")
                        print(f"  {n['node_id']} ({n['owner']} · {tag}) · E={n['energy']:.2f}/{n['energy_max']:.1f} · {n['status']}")
                    continue
                if raw.startswith("/"):
                    print(_format_notice_line(f"unknown command '{raw}' (try /help)", color=color))
                    continue

                in_flight.set()
                try:
                    pre = backend.snapshot()
                    current_activity[0] = _snap_activity(pre)
                    if pre["status"] != "active":
                        hint = "/resume" if pre["status"] == "paused" else "/grant"
                        print(_format_notice_line(f"{pre['status']} (message not sent; use {hint})", color=color))
                        continue
                    snap = _run_with_live_action(lambda _msg=raw: backend.send_message(_msg), default_activity="reading")
                    current_activity[0] = _snap_activity(snap)
                    lines = _sync_seen(snap, include_omi_replies=True, include_notices=True)
                finally:
                    in_flight.clear()
                if lines:
                    for line in lines:
                        print(line)
                else:
                    print(_format_notice_line("Omi held silence", color=color))
            except Exception as exc:
                print(_format_notice_line(f"error: {exc}", color=color))
    finally:
        stop_evt.set()
        backend.close()
