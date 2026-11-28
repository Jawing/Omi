"""Flask Glass-Box API & Autonomous Continuous-Time Omi Chat Studio Server (Omi 12.0).

Backed by a live OmiPortal network of independent, mortal (User, Omi) nodes:
  - Your private chat is strictly You <-> Your Omi (Omi-You).
  - Independent peer Omis (Omi-Nova, Omi-Sol, ...) run concurrently under identical metabolism
    and converse autonomously across the shared online Portal.
  - Glass-Box-only /api/advance_clock advances the shared continuous silence clock (+1m..+3d)
    across the entire Portal network using exact telescoping survival & exact linear basal burn.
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
        return jsonify({"status": "ok", "app": "Omi Chat", "version": "12.0.0"})

    @app.get("/api/state")
    def get_state() -> Any:
        return jsonify(active_portal.snapshot())

    @app.post("/api/message")
    def post_message() -> Any:
        body = request.get_json(silent=True) or {}
        text = str(body.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Message text is required"}), 400
        # Pure You <-> Your Omi private conversation (no fake Peer 2 switch!)
        snap = active_portal.send_user_message(text, node_id="Omi-You")
        return jsonify(snap)

    @app.post("/api/advance_clock")
    def post_advance_clock() -> Any:
        """Glass-Box-only continuous silence clock step/jump (+1m, +15m, +1h, +1d, +3d)."""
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
        beta_auto = body.get("beta_auto")
        budget = body.get("power_budget_rate")
        cadence = body.get("world_cadence_rate")
        return jsonify(
            active_portal.update_physics(
                metabolic_beta=float(beta) if beta is not None else None,
                beta_auto=bool(beta_auto) if beta_auto is not None else None,
                power_budget_rate=float(budget) if budget is not None else None,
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
