"""Flask Glass-Box API & Light-Only Soft Periwinkle Studio server for Omi Chat (Omi 11.0)."""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def create_app(
    room: OmiChatRoom | None = None,
    *,
    default_substrate: str = "hf_instruct",
    log_dir: str | None = "runs/omi_chat",
) -> Flask:
    app = Flask(__name__, static_folder=STATIC_DIR)
    active_room = room or OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=log_dir),
        substrate_cfg=SubstrateConfig(active_substrate=default_substrate),
        rl_cfg=RLConfig(),
    )
    app.config["OMI_ROOM"] = active_room

    @app.get("/")
    def index() -> Any:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/health")
    def health() -> Any:
        return jsonify({"status": "ok", "app": "Omi Chat", "version": "11.0.0"})

    @app.get("/api/state")
    def get_state() -> Any:
        return jsonify(active_room.snapshot())

    @app.post("/api/message")
    def post_message() -> Any:
        body = request.get_json(silent=True) or {}
        sender = str(body.get("sender", "You"))
        text = str(body.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Message text is required"}), 400
        dt_override = body.get("dt_override")
        force_mode = body.get("force_mode")
        snap = active_room.send_message(
            sender,
            text,
            dt_override=float(dt_override) if dt_override is not None else None,
            force_mode=int(force_mode) if force_mode is not None else None,
        )
        return jsonify(snap)

    @app.post("/api/tick")
    def post_tick() -> Any:
        body = request.get_json(silent=True) or {}
        allow_spont = bool(body.get("allow_spontaneous_express", True))
        force_mode = body.get("force_mode")
        snap = active_room.tick_silence(
            force_mode=int(force_mode) if force_mode is not None else None,
            allow_spontaneous_express=allow_spont,
        )
        return jsonify(snap)

    @app.post("/api/time_warp")
    def post_time_warp() -> Any:
        body = request.get_json(silent=True) or {}
        seconds = float(body.get("seconds", 60.0))
        allow_spont = bool(body.get("allow_spontaneous_express", False))
        snap = active_room.warp_time(seconds, allow_spontaneous_express=allow_spont)
        return jsonify(snap)

    @app.post("/api/substrate")
    def post_substrate() -> Any:
        body = request.get_json(silent=True) or {}
        name = str(body.get("substrate", "hf_instruct"))
        return jsonify(active_room.set_substrate(name))

    @app.post("/api/api_config")
    def post_api_config() -> Any:
        body = request.get_json(silent=True) or {}
        provider = str(body.get("provider", "openai"))
        model_id = str(body.get("model_id", "")).strip()
        base_url = str(body.get("base_url", "")).strip()
        api_key = str(body.get("api_key", "")).strip()
        activate = bool(body.get("activate", True))
        return jsonify(
            active_room.configure_api(
                provider=provider,
                model_id=model_id,
                base_url=base_url,
                api_key=api_key,
                activate=activate,
            )
        )

    @app.post("/api/self_play")
    def post_self_play() -> Any:
        body = request.get_json(silent=True) or {}
        steps = int(body.get("steps", 3))
        inject_wh = bool(body.get("inject_wirehead", False))
        return jsonify(active_room.run_sandbox_self_play(steps=steps, inject_wirehead=inject_wh))

    @app.post("/api/physics")
    def post_physics() -> Any:
        body = request.get_json(silent=True) or {}
        beta = body.get("metabolic_beta")
        cadence = body.get("world_cadence_rate")
        return jsonify(
            active_room.update_physics(
                metabolic_beta=float(beta) if beta is not None else None,
                world_cadence_rate=float(cadence) if cadence is not None else None,
            )
        )

    @app.post("/api/reset")
    def post_reset() -> Any:
        return jsonify(active_room.reset())

    @app.get("/api/logs")
    def get_logs() -> Any:
        limit = int(request.args.get("limit", 40))
        return jsonify({"logs": active_room.logger.tail(limit)})

    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8011,
    *,
    substrate: str = "hf_instruct",
    log_dir: str | None = "runs/omi_chat",
) -> None:
    app = create_app(default_substrate=substrate, log_dir=log_dir)
    app.run(host=host, port=int(port), debug=False, threaded=True)
