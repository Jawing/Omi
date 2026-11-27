"""Flask API for Omi 10.0: transformable loose stones, real neural weights, Causal Influence D_KL & Interactive Glass-Box."""

from __future__ import annotations

import atexit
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
    atexit.register(room.close)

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

    @app.post("/api/force")
    def post_force() -> Any:
        b = request.get_json(silent=True) or {}
        room.set_human_force(b.get("force"), holding_still=b.get("holding_still"), breath=b.get("breath"))
        return jsonify({"ok": True, "is_paused": room.is_paused()})

    @app.post("/api/step")
    def post_step() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(
            room.tick(
                human_force=b.get("force"),
                human_shape=bool(b.get("shape", False)),
                human_tone=b.get("tone"),
                human_preset=str(b.get("preset", "")),
                human_text=str(b.get("text", "")),
            )
        )

    @app.post("/api/shape")
    def post_shape() -> Any:
        b = request.get_json(silent=True) or {}
        force = b.get("force")
        if force is None:
            force = [float(b.get("dx", 0)), float(b.get("dy", 0))]
        return jsonify(room.shape_human_tile(force))

    @app.post("/api/physics")
    def post_physics() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.update_physics(b))

    @app.post("/api/ping")
    @app.post("/api/wave")
    def post_ping() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(
            room.emit_human_ping(
                tone=b.get("tone"),
                intensity=b.get("intensity"),
                timbre=b.get("timbre"),
                preset=str(b.get("preset", "")),
                text=str(b.get("text", "")),
                emit_immediately=bool(b.get("emit_immediately", True)),
            )
        )

    @app.post("/api/bodies")
    def post_bodies() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.set_n_agents(int(b.get("n_agents", 2))))

    @app.post("/api/depth")
    def post_depth() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.set_depth(int(b.get("depth", 1)), seed=b.get("seed"), reset_mind=bool(b.get("reset_mind", False))))

    @app.post("/api/new_room")
    def post_new_room() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.new_room(seed=b.get("seed")))

    @app.post("/api/backend")
    def post_backend() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.set_backend(str(b.get("backend", "grid"))))

    @app.post("/api/mind")
    def post_mind() -> Any:
        b = request.get_json(silent=True) or {}
        steps = max(256, min(int(b.get("train_steps", 1024)), 4096))
        return jsonify(room.set_mind_mode(str(b.get("mode", "from-0")), train_steps=steps))

    @app.post("/api/seat")
    def post_seat() -> Any:
        b = request.get_json(silent=True) or {}
        seat = b.get("human_seat")
        return jsonify(room.set_human_seat(None if not seat else str(seat).upper()))

    @app.post("/api/version")
    def post_version() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.set_seat_version(str(b.get("seat", "B")), str(b.get("version", "from-0"))))

    @app.post("/api/clock")
    def post_clock() -> Any:
        b = request.get_json(silent=True) or {}
        mode = str(b.get("clock_mode", room.clock_mode))
        if "tick_interval_ms" in b:
            room.kernel_cfg.tick_interval_ms = max(80, min(2000, int(b["tick_interval_ms"])))
        wp = b.get("witness_playing")
        return jsonify(room.set_clock_mode(mode, witness_playing=(None if wp is None else bool(wp))))

    @app.post("/api/reset")
    def post_reset() -> Any:
        b = request.get_json(silent=True) or {}
        kw: dict[str, Any] = {
            "backend": b.get("backend"),
            "depth": b.get("depth"),
            "n_agents": b.get("n_agents"),
            "seed": b.get("seed"),
            "reset_agent": bool(b.get("reset_agent", False)),
        }
        if "human_seat" in b:
            kw["human_seat"] = b["human_seat"]
        return jsonify(room.reset(**kw))

    @app.post("/api/train")
    def post_train() -> Any:
        b = request.get_json(silent=True) or {}
        steps = max(256, min(int(b.get("steps", 1024)), 8192))
        return jsonify(room.quick_train(steps=steps))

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
            EvalConfig(episodes_per_suite=eps, max_steps=50, backends=[backend]),
            backend=backend,
            write_reports=False,
            state_bundle=bundle,
            policy_label=label,
        )
        return jsonify(rep)

    return app
