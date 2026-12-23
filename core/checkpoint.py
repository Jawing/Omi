"""Atomic backward-compatible checkpoint save/load for portal and per-agent state."""

from __future__ import annotations

import os
import pickle
import shutil
import zipfile
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import torch

from config import DEFAULT_STATE_PATH

if TYPE_CHECKING:
    from core.portal import OmiPortal


CHECKPOINT_FORMAT_VERSION = 3


def save_portal_checkpoint(portal: OmiPortal, path: str, *, keep_backup: bool = True) -> dict[str, Any]:
    """Atomically save portal topology, configs, pairwise MI, and every node's Layer 1 + Layer 2 state."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with portal._lock:
        payload: dict[str, Any] = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "saved_at_utc": saved_at,
            "substrate_active": portal.shared_router.active_name,
            "active_model_id": str(getattr(portal.shared_router.get(), "model_id", "")),
            "physics_cfg": portal.primary.physics.to_dict(),
            "substrate_cfg": portal.primary.substrate_cfg.to_dict(),
            "rl_cfg": portal.primary.rl_cfg.to_dict(),
            "friends": {k: sorted(v) for k, v in portal.friends.items()},
            "exchanges": [e.to_dict() for e in portal.exchanges],
            "pair_mi": {f"{a}\t{b}": float(v) for (a, b), v in getattr(portal, "pair_mi", {}).items()},
            "pair_turns": {f"{a}\t{b}": int(v) for (a, b), v in getattr(portal, "pair_turns", {}).items()},
            "next_ex_id": int(portal._next_ex_id),
            "portal_tick_count": int(portal._portal_tick_count),
            "nodes": {nid: node.export_state() for nid, node in portal.nodes.items()},
        }

    backup_path: str | None = None
    if keep_backup and os.path.exists(abs_path):
        backup_path = f"{abs_path}.bak"
        try:
            shutil.copy2(abs_path, backup_path)
        except OSError:
            backup_path = None

    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, abs_path)
    size_kb = os.path.getsize(abs_path) / 1024.0
    return {
        "saved": True,
        "path": abs_path,
        "backup_path": backup_path,
        "saved_at_utc": saved_at,
        "size_kb": round(size_kb, 1),
        "nodes": len(payload["nodes"]),
        "format_version": CHECKPOINT_FORMAT_VERSION,
    }


def create_portal_backup(portal: OmiPortal, backup_dir: str | None = None) -> dict[str, Any]:
    """Write a timestamped, self-contained portable backup snapshot (state + settings + adapters + D_i)."""
    base_dir = backup_dir
    if not base_dir:
        state_parent = os.path.dirname(os.path.abspath(portal.state_path or DEFAULT_STATE_PATH))
        base_dir = os.path.join(state_parent, "backups")
    os.makedirs(base_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    target = os.path.join(base_dir, f"omi_backup_{stamp}.pt")
    info = save_portal_checkpoint(portal, target, keep_backup=False)
    info["filename"] = os.path.basename(target)
    return info


def load_portal_checkpoint(portal: OmiPortal, path: str, *, preserve_active_substrate: bool = True) -> dict[str, Any]:
    """Restore a v3 OmiPortal checkpoint safely across same or upgraded world models."""
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        return {"loaded": False, "path": abs_path, "reason": "not_found"}

    try:
        payload: dict[str, Any] = torch.load(abs_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError, ValueError, pickle.PickleError, zipfile.BadZipFile):
        return {"loaded": False, "path": abs_path, "reason": "corrupt_checkpoint"}
    if not isinstance(payload, dict) or "nodes" not in payload:
        return {"loaded": False, "path": abs_path, "reason": "invalid_checkpoint"}

    if not preserve_active_substrate:
        sub_name = payload.get("substrate_active")
        if isinstance(sub_name, str) and sub_name in portal.shared_router.substrates:
            portal.shared_router.set_active(sub_name)

    with portal._lock:
        for nid, node_state in (payload.get("nodes") or {}).items():
            if nid in portal.nodes:
                portal.nodes[nid].load_state(node_state)

        saved_friends = payload.get("friends") or {}
        portal.friends = {nid: set() for nid in portal.nodes}
        for nid, peers in saved_friends.items():
            if nid not in portal.nodes:
                continue
            for f in peers or ():
                if f in portal.nodes and f != nid:
                    portal.friends[nid].add(f)
                    portal.friends[f].add(nid)

        from core.portal import PortalExchange

        portal.exchanges = []
        for ex_d in payload.get("exchanges") or []:
            portal.exchanges.append(
                PortalExchange(
                    id=int(ex_d["id"]),
                    from_omi=str(ex_d["from_omi"]),
                    to_omi=str(ex_d["to_omi"]),
                    text=str(ex_d["text"]),
                    t_rel=float(ex_d["t_rel"]),
                    i_rel_receiver=float(ex_d["i_rel_receiver"]),
                    receiver_mode=str(ex_d["receiver_mode"]),
                )
            )

        portal.pair_mi = {}
        for k, v in (payload.get("pair_mi") or {}).items():
            parts = str(k).split("\t", 1)
            if len(parts) == 2:
                portal.pair_mi[(parts[0], parts[1])] = float(v)
        portal.pair_turns = {}
        for k, v in (payload.get("pair_turns") or {}).items():
            parts = str(k).split("\t", 1)
            if len(parts) == 2:
                portal.pair_turns[(parts[0], parts[1])] = int(v)

        portal._next_ex_id = int(payload.get("next_ex_id", len(portal.exchanges) + 1))
        portal._portal_tick_count = int(payload.get("portal_tick_count", 0))

    return {
        "loaded": True,
        "path": abs_path,
        "nodes": len(payload.get("nodes") or {}),
        "format_version": int(payload.get("format_version", 1)),
        "saved_at_utc": payload.get("saved_at_utc"),
    }
