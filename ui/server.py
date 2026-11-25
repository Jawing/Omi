"""Flask API for Omi v5: symmetric vocal tract (symbol + point_vec + loudness), 5-Stage Arc & Trust Mirror."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from flask import Flask, g, jsonify, request, send_from_directory

from agents.runner import LiveRoom
from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from eval.harness import run_eval_suite
from kernel.trace import get_logger

STATIC_DIR = Path(__file__).parent / "static"
logger = get_logger("ui.server")


def create_app(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    human_seat: str | None = "A",
    checkpoint: str | Path | None = None,
) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR))
    room = LiveRoom(
        world_cfg=world_cfg,
        agent_cfg=agent_cfg,
        kernel_cfg=kernel_cfg,
        human_seat=human_seat,
        checkpoint=checkpoint,
    )

    @app.before_request
    def _t0() -> None:
        g.req_t0 = time.perf_counter()

    @app.after_request
    def _log_req(resp: Any) -> Any:
        ms = (time.perf_counter() - getattr(g, "req_t0", time.perf_counter())) * 1000.0
        if request.path.startswith("/api/"):
            logger.debug("%s %s -> %d (%.1f ms)", request.method, request.path, resp.status_code, ms)
        return resp

    @app.errorhandler(Exception)
    def _on_error(exc: Exception) -> Any:
        logger.exception("Unhandled error on %s %s", request.method, request.path)
        room.events.emit("error", path=request.path, error=f"{type(exc).__name__}: {exc}")
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    @app.get("/")
    def index() -> Any:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/state")
    def get_state() -> Any:
        return jsonify(room.snapshot())

    @app.get("/api/logs")
    def get_logs() -> Any:
        try:
            n = max(1, min(int(request.args.get("n", 30)), 200))
        except ValueError:
            n = 30
        flt = request.args.get("filter", "all")
        return jsonify({"debug": room.snapshot()["debug"], "events": room.tail_events(n, event_filter=flt)})

    @app.post("/api/reset")
    def post_reset() -> Any:
        b = request.get_json(silent=True) or {}
        kw: dict[str, Any] = {
            "backend": b.get("backend"),
            "n_agents": b.get("n_agents"),
            "grid_size": b.get("grid_size"),
            "reward_mode": b.get("reward_mode"),
            "seed": b.get("seed"),
            "reset_agent": bool(b.get("reset_agent", False)),
            "arc_mode": b.get("arc_mode"),
        }
        if "human_seat" in b:
            kw["human_seat"] = b["human_seat"]
        return jsonify(room.reset(**kw))

    @app.post("/api/next_round")
    def post_next_round() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.next_round(reset_match=bool(b.get("reset_match", False)), arc_mode=b.get("arc_mode")))

    @app.post("/api/seat")
    def post_seat() -> Any:
        b = request.get_json(silent=True) or {}
        seat = b.get("human_seat")
        return jsonify(room.set_human_seat(None if not seat else str(seat).upper()))

    @app.post("/api/step")
    def post_step() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(
            room.tick(
                human_action=b.get("user_action"),
                human_signal=b.get("signal"),
                human_text=b.get("text"),
                human_ping=b.get("ping_xy"),
                human_point=b.get("point_vec"),
                human_loudness=b.get("loudness"),
            )
        )

    @app.post("/api/signal")
    def post_signal() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(
            room.queue_human_signal(
                text=str(b.get("text", "")),
                signal=b.get("signal"),
                ping_xy=b.get("ping_xy"),
                point_vec=b.get("point_vec"),
                loudness=b.get("loudness"),
                emit_immediately=bool(b.get("emit_immediately", False)),
            )
        )

    @app.post("/api/clock")
    def post_clock() -> Any:
        b = request.get_json(silent=True) or {}
        mode = str(b.get("clock_mode", "sync"))
        if "tick_interval_ms" in b:
            room.kernel_cfg.tick_interval_ms = max(200, min(3000, int(b["tick_interval_ms"])))
        if mode == "async":
            room.start_async()
        else:
            room.stop_async()
        return jsonify(room.snapshot())

    @app.post("/api/shift")
    def post_shift() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.trigger_shift(str(b.get("shift_type", "auto"))))

    @app.post("/api/feedback")
    def post_feedback() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.feedback(rating=int(b.get("rating", 0)), note=str(b.get("note", "")), seat=str(b.get("seat", "B"))))

    @app.post("/api/settings")
    def post_settings() -> Any:
        b = request.get_json(silent=True) or {}
        if "online_learn" in b:
            room.online_learn = bool(b["online_learn"])
        if "human_muted" in b:
            room.human_muted = bool(b["human_muted"])
        if "human_loudness" in b:
            room.human_loudness = max(0.0, min(1.0, float(b["human_loudness"])))
        if "carry_memory" in b:
            room.kernel_cfg.carry_memory = bool(b["carry_memory"])
        return jsonify(room.snapshot())

    @app.post("/api/train")
    def post_train() -> Any:
        b = request.get_json(silent=True) or {}
        steps = max(256, min(int(b.get("steps", 2048)), 8192))
        mode = str(b.get("mode", "self_play"))
        return jsonify(room.quick_train(steps=steps, mode=mode, reward_mode=b.get("reward_mode")))

    @app.post("/api/eval")
    def post_eval() -> Any:
        b = request.get_json(silent=True) or {}
        eps = max(2, min(int(b.get("episodes", 4)), 10))
        with room._lock:
            backend = room.world_cfg.backend
            ag = room.agents["B"]
            bundle = {
                "core_state": {k: v.detach().cpu().clone() for k, v in ag.core.state_dict().items()},
                "predictor_state": {k: v.detach().cpu().clone() for k, v in ag.predictor.state_dict().items()},
            }
            label = ag.checkpoint_label
        rep = run_eval_suite(
            EvalConfig(episodes_per_suite=eps, max_steps=35, backends=[backend]),
            backend=backend,
            write_reports=False,
            state_bundle=bundle,
            policy_label=label,
        )
        return jsonify(rep)

    return app
