"""Flask web server and JSON API for Omi Chat."""

from __future__ import annotations

import math
import os
import tempfile
from typing import Any

from flask import Flask, jsonify, request, send_file, send_from_directory

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.portal import OmiPortal

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def _parse_finite_float(val: Any, default: float) -> float | None:
    if val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _parse_int(val: Any, default: int) -> int | None:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def create_app(
    portal: OmiPortal | None = None,
    *,
    default_substrate: str = "hf_instruct",
    hf_model: str | None = None,
    device: str = "auto",
    log_dir: str | None = "runs/omi_chat",
    state_path: str | None = None,
    enable_heartbeat: bool = False,
) -> Flask:
    app = Flask(__name__, static_folder=STATIC_DIR)
    sub_cfg = SubstrateConfig(active_substrate=default_substrate, device=device)
    sub_cfg.apply_model_override(hf_model)
    active_portal = portal or OmiPortal(
        physics=ChatPhysicsConfig(log_dir=log_dir, state_path=state_path),
        substrate_cfg=sub_cfg,
        rl_cfg=RLConfig(),
        enable_heartbeat=enable_heartbeat,
        state_path=state_path,
    )
    app.config["OMI_PORTAL"] = active_portal
    app.config["OMI_ROOM"] = active_portal.primary

    @app.get("/")
    def index() -> Any:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/health")
    def health() -> Any:
        sub = active_portal.primary.router.get()
        return jsonify(
            {
                "status": "ok",
                "app": "Omi Chat",
                "substrate": sub.name,
                "model_id": str(getattr(sub, "model_id", sub.name)),
                "device": str(getattr(sub, "device", "cpu")),
                "state_path": active_portal.state_path,
            }
        )

    @app.get("/api/state")
    def get_state() -> Any:
        return jsonify(active_portal.snapshot())

    @app.post("/api/message")
    def post_message() -> Any:
        body = request.get_json(silent=True) or {}
        text = str(body.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Message text is required"}), 400
        return jsonify(active_portal.send_user_message(text, node_id=active_portal.primary.node_id))

    @app.post("/api/grant_energy")
    def post_grant_energy() -> Any:
        body = request.get_json(silent=True) or {}
        amount = _parse_finite_float(body.get("amount"), 1.0)
        node_id = str(body.get("node_id", active_portal.primary.node_id))
        if amount is None or amount <= 0.0 or amount > 20.0:
            return jsonify({"error": "amount must be a finite number in (0, 20]"}), 400
        return jsonify(active_portal.grant_energy(amount, node_id=node_id))

    @app.post("/api/pause")
    def post_pause() -> Any:
        body = request.get_json(silent=True) or {}
        paused = bool(body.get("paused", True))
        node_id = str(body.get("node_id", active_portal.primary.node_id))
        return jsonify(active_portal.set_paused(paused, node_id=node_id))

    @app.post("/api/friends")
    def post_friends() -> Any:
        body = request.get_json(silent=True) or {}
        peer_id = str(body.get("node_id", "")).strip()
        action = str(body.get("action", "add")).strip().lower()
        if not peer_id or peer_id not in active_portal.nodes or peer_id == active_portal.primary.node_id:
            return jsonify({"error": "Valid peer node_id is required"}), 400
        if action == "remove":
            return jsonify(active_portal.remove_friend(peer_id))
        return jsonify(active_portal.add_friend(peer_id))

    @app.post("/api/advance_clock")
    def post_advance_clock() -> Any:
        body = request.get_json(silent=True) or {}
        seconds = _parse_finite_float(body.get("seconds"), 60.0)
        if seconds is None or seconds <= 0.0 or seconds > 30 * 86400.0:
            return jsonify({"error": "seconds must be a finite number in (0, 2592000]"}), 400
        return jsonify(active_portal.advance_clock(seconds))

    @app.post("/api/save")
    def post_save() -> Any:
        body = request.get_json(silent=True) or {}
        path = body.get("path")
        info = active_portal.save_state(str(path) if path else None)
        snap = active_portal.snapshot()
        snap["last_saved"] = info
        return jsonify(snap)

    @app.post("/api/backup")
    def post_backup() -> Any:
        info = active_portal.create_backup()
        return jsonify(info)

    @app.get("/api/backup/download")
    def download_backup() -> Any:
        info = active_portal.create_backup()
        return send_file(info["path"], as_attachment=True, download_name=info["filename"])

    @app.post("/api/backup/restore")
    def restore_backup() -> Any:
        upload = request.files.get("file")
        if upload is not None and upload.filename:
            fd, tmp_path = tempfile.mkstemp(prefix="omi_restore_", suffix=".pt")
            os.close(fd)
            try:
                upload.save(tmp_path)
                res = active_portal.load_state(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            if not res.get("loaded"):
                return jsonify({"error": res.get("reason", "restore_failed")}), 400
            active_portal._maybe_autosave()
            snap = active_portal.snapshot()
            snap["restored"] = res
            return jsonify(snap)

        body = request.get_json(silent=True) or {}
        path = str(body.get("path", "")).strip()
        if not path:
            return jsonify({"error": "Provide a multipart 'file' upload or JSON 'path'"}), 400
        res = active_portal.load_state(path)
        if not res.get("loaded"):
            return jsonify({"error": res.get("reason", "restore_failed")}), 400
        active_portal._maybe_autosave()
        snap = active_portal.snapshot()
        snap["restored"] = res
        return jsonify(snap)

    @app.post("/api/substrate")
    def post_substrate() -> Any:
        body = request.get_json(silent=True) or {}
        name = str(body.get("substrate", "hf_instruct"))
        raw_steps = _parse_int(body.get("readapt_steps"), 0)
        if raw_steps is None:
            return jsonify({"error": "readapt_steps must be an integer"}), 400
        readapt_steps = max(0, min(16, raw_steps))
        return jsonify(active_portal.set_substrate(name, readapt_steps=readapt_steps))

    @app.post("/api/readapt")
    def post_readapt() -> Any:
        body = request.get_json(silent=True) or {}
        raw_steps = _parse_int(body.get("steps"), 4)
        if raw_steps is None:
            return jsonify({"error": "steps must be an integer"}), 400
        steps = max(1, min(16, raw_steps))
        return jsonify(active_portal.readapt_all(steps=steps))

    @app.post("/api/physics")
    def post_physics() -> Any:
        body = request.get_json(silent=True) or {}
        beta_raw = body.get("metabolic_beta")
        cadence_raw = body.get("world_cadence_rate")
        regen_raw = body.get("energy_regen_per_sec")
        beta = _parse_finite_float(beta_raw, 0.0) if beta_raw is not None else None
        cadence = _parse_finite_float(cadence_raw, 0.0) if cadence_raw is not None else None
        regen = _parse_finite_float(regen_raw, 0.0) if regen_raw is not None else None
        if (
            (beta_raw is not None and beta is None)
            or (cadence_raw is not None and cadence is None)
            or (regen_raw is not None and (regen is None or regen < 0.0))
        ):
            return jsonify({"error": "Physics parameters must be valid finite numbers"}), 400
        return jsonify(
            active_portal.update_physics(
                metabolic_beta=beta,
                world_cadence_rate=cadence,
                energy_regen_per_sec=regen,
            )
        )

    @app.post("/api/reset")
    def post_reset() -> Any:
        return jsonify(active_portal.reset())

    @app.get("/api/logs")
    def get_logs() -> Any:
        limit = _parse_int(request.args.get("limit"), 40)
        if limit is None:
            return jsonify({"error": "limit must be an integer"}), 400
        return jsonify({"logs": active_portal.primary.logger.tail(limit)})

    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8011,
    *,
    substrate: str = "hf_instruct",
    hf_model: str | None = None,
    device: str = "auto",
    log_dir: str | None = "runs/omi_chat",
    state_path: str | None = None,
) -> None:
    app = create_app(
        default_substrate=substrate,
        hf_model=hf_model,
        device=device,
        log_dir=log_dir,
        state_path=state_path,
        enable_heartbeat=True,
    )
    portal: OmiPortal = app.config["OMI_PORTAL"]
    sub = portal.primary.router.get()
    model_id = str(getattr(sub, "model_id", sub.name))
    dev = str(getattr(sub, "device", "cpu"))
    state_lbl = state_path or "ephemeral (in-memory only)"
    regen_lbl = f"{portal.primary.physics.energy_regen_per_sec:.4f}/s"
    print(f"Omi Chat · http://{host}:{int(port)} · {model_id} ({dev}) · regen {regen_lbl} · state: {state_lbl}", flush=True)
    try:
        app.run(host=host, port=int(port), debug=False, threaded=True)
    finally:
        portal.stop_heartbeat()
