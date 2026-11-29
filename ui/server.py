"""Flask Glass-Box API & Autonomous Continuous-Time Omi Chat Studio Server (Omi 13.0).

Backed by a live OmiPortal with:
  - Honest 6-term physical fuel conservation (E=0 Auto-Pause + human /api/grant_energy + /api/pause).
  - Steady physical exchange rate beta (Pareto slope dI*/dc) via /api/physics.
  - Human-controlled Friend Circle & Compatibility Recommendations via /api/friends.
  - Glass-Box continuous silence step via /api/advance_clock.
"""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.portal import OmiPortal

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def create_app(
    portal: OmiPortal | None = None,
    *,
    default_substrate: str = "hf_instruct",
    log_dir: str | None = "runs/omi_chat",
    enable_heartbeat: bool = False,
) -> Flask:
    app = Flask(__name__, static_folder=STATIC_DIR)
    active_portal = portal or OmiPortal(
        physics=ChatPhysicsConfig(log_dir=log_dir),
        substrate_cfg=SubstrateConfig(active_substrate=default_substrate),
        rl_cfg=RLConfig(),
        enable_heartbeat=enable_heartbeat,
    )
    app.config["OMI_PORTAL"] = active_portal
    app.config["OMI_ROOM"] = active_portal.primary

    @app.get("/")
    def index() -> Any:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/health")
    def health() -> Any:
        return jsonify({"status": "ok", "app": "Omi Chat", "version": "13.1.0"})

    @app.get("/api/state")
    def get_state() -> Any:
        return jsonify(active_portal.snapshot())

    @app.post("/api/message")
    def post_message() -> Any:
        body = request.get_json(silent=True) or {}
        text = str(body.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Message text is required"}), 400
        return jsonify(active_portal.send_user_message(text, node_id="Omi-You"))

    @app.post("/api/grant_energy")
    def post_grant_energy() -> Any:
        """Human supporter supplies real fuel r_supporter (wakes an auto-paused Omi with memory intact!)."""
        body = request.get_json(silent=True) or {}
        amount = float(body.get("amount", 1.0))
        node_id = str(body.get("node_id", "Omi-You"))
        if amount <= 0.0 or amount > 20.0:
            return jsonify({"error": "amount must be in (0, 20]"}), 400
        return jsonify(active_portal.grant_energy(amount, node_id=node_id))

    @app.post("/api/pause")
    def post_pause() -> Any:
        """Human manual Pause / Resume (0.000 watts, clock frozen, remaining fuel preserved)."""
        body = request.get_json(silent=True) or {}
        paused = bool(body.get("paused", True))
        node_id = str(body.get("node_id", "Omi-You"))
        return jsonify(active_portal.set_paused(paused, node_id=node_id))

    @app.post("/api/friends")
    def post_friends() -> Any:
        """Human final say over Friend Circle N(Omi-You): add or remove a peer Omi."""
        body = request.get_json(silent=True) or {}
        peer_id = str(body.get("node_id", "")).strip()
        action = str(body.get("action", "add")).strip().lower()
        if not peer_id or peer_id not in active_portal.nodes or peer_id == "Omi-You":
            return jsonify({"error": "Valid peer node_id is required"}), 400
        if action == "remove":
            return jsonify(active_portal.remove_friend(peer_id))
        return jsonify(active_portal.add_friend(peer_id))

    @app.post("/api/advance_clock")
    def post_advance_clock() -> Any:
        """Glass-Box-only continuous silence clock step (+1m, +15m, +1h, +1d, +3d)."""
        body = request.get_json(silent=True) or {}
        seconds = float(body.get("seconds", 60.0))
        if seconds <= 0.0 or seconds > 30 * 86400.0:
            return jsonify({"error": "seconds must be in (0, 2592000]"}), 400
        return jsonify(active_portal.advance_clock(seconds))

    @app.post("/api/substrate")
    def post_substrate() -> Any:
        body = request.get_json(silent=True) or {}
        name = str(body.get("substrate", "hf_instruct"))
        return jsonify(active_portal.set_substrate(name))

    @app.post("/api/api_config")
    def post_api_config() -> Any:
        body = request.get_json(silent=True) or {}
        provider = str(body.get("provider", "openai"))
        model_id = str(body.get("model_id", "")).strip()
        base_url = str(body.get("base_url", "")).strip()
        api_key = str(body.get("api_key", "")).strip()
        activate = bool(body.get("activate", True))
        return jsonify(
            active_portal.configure_api(
                provider=provider,
                model_id=model_id,
                base_url=base_url,
                api_key=api_key,
                activate=activate,
            )
        )

    @app.post("/api/physics")
    def post_physics() -> Any:
        body = request.get_json(silent=True) or {}
        beta = body.get("metabolic_beta")
        cadence = body.get("world_cadence_rate")
        return jsonify(
            active_portal.update_physics(
                metabolic_beta=float(beta) if beta is not None else None,
                world_cadence_rate=float(cadence) if cadence is not None else None,
            )
        )

    @app.post("/api/reset")
    def post_reset() -> Any:
        return jsonify(active_portal.reset())

    @app.get("/api/logs")
    def get_logs() -> Any:
        limit = int(request.args.get("limit", 40))
        return jsonify({"logs": active_portal.primary.logger.tail(limit)})

    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8011,
    *,
    substrate: str = "hf_instruct",
    log_dir: str | None = "runs/omi_chat",
) -> None:
    app = create_app(default_substrate=substrate, log_dir=log_dir, enable_heartbeat=True)
    try:
        app.run(host=host, port=int(port), debug=False, threaded=True)
    finally:
        app.config["OMI_PORTAL"].stop_heartbeat()
