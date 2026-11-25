"""Flask API for Omi's unified general-sum Dual-View Play, Self-Play & Debug Studio."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from flask import Flask, g, jsonify, request, send_from_directory

from agents.runner import LiveRoom
from config import AgentConfig, EvalConfig, KernelConfig, SeatMode, WorldConfig
from eval.harness import run_eval_suite
from kernel.trace import get_logger

STATIC_DIR = Path(__file__).parent / "static"
logger = get_logger("ui.server")


def create_app(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    seat_mode: SeatMode = "human_vs_omi",
    checkpoint: str | Path | None = None,
) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR))
    room = LiveRoom(
        world_cfg=world_cfg,
        agent_cfg=agent_cfg,
        kernel_cfg=kernel_cfg,
        seat_mode=seat_mode,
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
            n = int(request.args.get("n", 30))
        except ValueError:
            n = 30
        n = max(1, min(n, 200))
        flt = request.args.get("filter", "all")
        snap = room.snapshot()
        return jsonify({"debug": snap["debug"], "events": room.tail_events(n, event_filter=flt)})

    @app.post("/api/reset")
    def post_reset() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(
            room.reset(
                backend=b.get("backend"),
                mode=b.get("mode"),
                reward_mode=b.get("reward_mode"),
                seat_mode=b.get("seat_mode"),
                seed=b.get("seed"),
                reset_agent=bool(b.get("reset_agent", False)),
            )
        )

    @app.post("/api/seats")
    def post_seats() -> Any:
        """Switch seamlessly between Human-vs-Omi, Omi-vs-Omi self-play, and Scripted without losing board state."""
        b = request.get_json(silent=True) or {}
        mode = str(b.get("seat_mode", "human_vs_omi"))
        if mode not in ("human_vs_omi", "omi_vs_omi", "omi_vs_scripted"):
            return jsonify({"error": f"Invalid seat_mode '{mode}'"}), 400
        return jsonify(room.set_seat_mode(mode, partner_persona=b.get("partner_persona")))  # type: ignore[arg-type]

    @app.post("/api/step")
    def post_step() -> Any:
        b = request.get_json(silent=True) or {}
        if room.seat_mode != "human_vs_omi":
            return jsonify(room.tick())
        if "user_action" not in b or b["user_action"] is None:
            return jsonify(room.tick(human_action=None, idle_seat_a=True))
        return jsonify(room.tick(human_action=b["user_action"], idle_seat_a=False))

    @app.post("/api/tick")
    def post_tick() -> Any:
        """Advance one desynchronous tick where Seat B acts/thinks/speaks while Seat A is idle."""
        return jsonify(room.tick(human_action=None, idle_seat_a=True))

    @app.post("/api/chat")
    def post_chat() -> Any:
        b = request.get_json(silent=True) or {}
        msg = str(b.get("message", "")).strip()
        if not msg:
            return jsonify({"error": "Empty message"}), 400
        tick_now = bool(b.get("tick", room.clock_mode == "sync"))
        return jsonify(room.send_human_message(msg, tick_immediately=tick_now))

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
        return jsonify(
            room.feedback(
                rating=int(b.get("rating", 0)),
                note=str(b.get("note", "")),
                seat=str(b.get("seat", "B")),
            )
        )

    @app.post("/api/settings")
    def post_settings() -> Any:
        b = request.get_json(silent=True) or {}
        if "online_learn" in b:
            room.online_learn = bool(b["online_learn"])
        return jsonify(room.snapshot())

    @app.post("/api/train")
    def post_train() -> Any:
        b = request.get_json(silent=True) or {}
        steps = max(256, min(int(b.get("steps", 1024)), 8192))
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
