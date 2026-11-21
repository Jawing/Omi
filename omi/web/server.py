"""Lightweight Flask API and static host for the playable Omi Web Studio."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from flask import Flask, g, jsonify, request, send_from_directory

from omi.config import DialogueConfig, EnvConfig, EvalConfig, RLConfig
from omi.debug import get_logger
from omi.eval.harness import run_eval_suite
from omi.session import PlaySession

STATIC_DIR = Path(__file__).parent / "static"
logger = get_logger("web.server")


def create_app(
    env_cfg: EnvConfig | None = None,
    rl_cfg: RLConfig | None = None,
    dialogue_cfg: DialogueConfig | None = None,
    checkpoint: str | Path | None = None,
    session_log_dir: str | Path | None = "runs/sessions",
) -> Flask:
    """Create the Flask application hosting the Omi interactive playground."""
    app = Flask(__name__, static_folder=str(STATIC_DIR))
    session = PlaySession(
        env_cfg=env_cfg,
        rl_cfg=rl_cfg,
        dialogue_cfg=dialogue_cfg,
        checkpoint=checkpoint,
        session_log_dir=session_log_dir,
    )

    @app.before_request
    def _start_timer() -> None:
        g.req_t0 = time.perf_counter()

    @app.after_request
    def _log_request(response: Any) -> Any:
        elapsed_ms = (time.perf_counter() - getattr(g, "req_t0", time.perf_counter())) * 1000.0
        if request.path.startswith("/api/"):
            logger.debug(
                "%s %s -> %d (%.1f ms)",
                request.method,
                request.path,
                response.status_code,
                elapsed_ms,
            )
        return response

    @app.errorhandler(Exception)
    def _handle_exception(exc: Exception) -> Any:
        logger.exception("Unhandled error on %s %s", request.method, request.path)
        session.events.emit(
            "error",
            path=request.path,
            method=request.method,
            error=f"{type(exc).__name__}: {exc}",
        )
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    @app.get("/")
    def index() -> Any:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/state")
    def get_state() -> Any:
        return jsonify(session.snapshot())

    @app.get("/api/logs")
    def get_logs() -> Any:
        try:
            n = int(request.args.get("n", 30))
        except ValueError:
            n = 30
        n = max(1, min(n, 200))
        snap = session.snapshot()
        return jsonify({"debug": snap["debug"], "events": session.tail_events(n)})

    @app.post("/api/reset")
    def post_reset() -> Any:
        body = request.get_json(silent=True) or {}
        snap = session.reset(
            backend=body.get("backend"),
            task=body.get("task"),
            reward_mode=body.get("reward_mode"),
            seed=body.get("seed"),
            reset_agent=bool(body.get("reset_agent", False)),
        )
        return jsonify(snap)

    @app.post("/api/step")
    def post_step() -> Any:
        body = request.get_json(silent=True) or {}
        user_action = body.get("user_action")
        snap = session.step(user_action=user_action)
        return jsonify(snap)

    @app.post("/api/chat")
    def post_chat() -> Any:
        body = request.get_json(silent=True) or {}
        msg = str(body.get("message", "")).strip()
        if not msg:
            return jsonify({"error": "Empty message"}), 400
        return jsonify(session.chat(msg))

    @app.post("/api/feedback")
    def post_feedback() -> Any:
        body = request.get_json(silent=True) or {}
        rating = int(body.get("rating", 0))
        note = str(body.get("note", ""))
        return jsonify(session.feedback(rating=rating, note=note))

    @app.post("/api/shift")
    def post_shift() -> Any:
        body = request.get_json(silent=True) or {}
        shift_type = str(body.get("shift_type", "auto"))
        return jsonify(session.trigger_shift(shift_type=shift_type))

    @app.post("/api/settings")
    def post_settings() -> Any:
        body = request.get_json(silent=True) or {}
        if "online_learn" in body:
            session.online_learn = bool(body["online_learn"])
            session.events.emit("settings", online_learn=session.online_learn)
        return jsonify(session.snapshot())

    @app.post("/api/train")
    def post_train() -> Any:
        body = request.get_json(silent=True) or {}
        steps = int(body.get("steps", 1024))
        steps = max(256, min(steps, 8192))
        reward_mode = body.get("reward_mode")
        return jsonify(session.quick_train(steps=steps, reward_mode=reward_mode))

    @app.post("/api/eval")
    def post_eval() -> Any:
        body = request.get_json(silent=True) or {}
        episodes = max(2, min(int(body.get("episodes", 4)), 12))
        backend = session.env_cfg.backend
        report = run_eval_suite(
            EvalConfig(episodes_per_suite=episodes, max_steps=40, backends=[backend]),
            backend=backend,
            write_reports=False,
        )
        session.events.emit("eval_probe", backend=backend, episodes=episodes, summary=report["backends"][backend])
        return jsonify(report)

    return app
