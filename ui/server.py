"""Flask API for Omi: minimal conserved MARL room (Field & MuJoCo), trials, mind modes & ReflectiveVoice."""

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
        room.set_human_force(
            b.get("force"),
            holding_still=b.get("holding_still"),
            breath=b.get("breath"),
        )
        return jsonify({"ok": True, "is_paused": room.is_paused()})

    @app.post("/api/embody")
    def post_embody() -> Any:
        return jsonify(room.embody_human())

    @app.post("/api/step")
    def post_step() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(
            room.tick(
                human_force=b.get("force"),
                human_wave=b.get("wave"),
                human_amp=b.get("amp"),
                human_text=str(b.get("text", "")),
            )
        )

    @app.post("/api/wave")
    def post_wave() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(
            room.emit_human_wave(
                amp=b.get("amp"),
                wave=b.get("wave"),
                text=str(b.get("text", "")),
                emit_immediately=bool(b.get("emit_immediately", True)),
            )
        )

    @app.post("/api/trial")
    def post_trial() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.set_trial(str(b.get("trial", "shadow")), reset_mind=bool(b.get("reset_mind", False))))

    @app.post("/api/mind")
    def post_mind() -> Any:
        b = request.get_json(silent=True) or {}
        steps = max(256, min(int(b.get("train_steps", 512)), 4096))
        return jsonify(room.set_mind_mode(str(b.get("mode", "from-0")), train_steps=steps))

    @app.post("/api/wind")
    def post_wind() -> Any:
        return jsonify(room.toggle_wind())

    @app.post("/api/other")
    def post_other() -> Any:
        return jsonify(room.toggle_other())

    @app.post("/api/seat")
    def post_seat() -> Any:
        b = request.get_json(silent=True) or {}
        seat = b.get("human_seat")
        return jsonify(room.set_human_seat(None if not seat else str(seat).upper()))

    @app.post("/api/version")
    def post_version() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.set_seat_version(str(b.get("seat", "B")), str(b.get("version", "from-0"))))

    @app.post("/api/tension")
    def post_tension() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.set_tension(float(b.get("tension", 0.45))))

    @app.post("/api/settings")
    def post_settings() -> Any:
        b = request.get_json(silent=True) or {}
        if "online_learn" in b:
            room.online_learn = bool(b["online_learn"])
        if "human_openness" in b:
            room.human_openness = max(0.0, min(1.0, float(b["human_openness"])))
        if "carry_memory" in b:
            room.kernel_cfg.carry_memory = bool(b["carry_memory"])
        return jsonify(room.snapshot())

    @app.post("/api/clock")
    def post_clock() -> Any:
        b = request.get_json(silent=True) or {}
        mode = str(b.get("clock_mode", room.clock_mode))
        if "tick_interval_ms" in b:
            room.kernel_cfg.tick_interval_ms = max(80, min(2000, int(b["tick_interval_ms"])))
        wp = b.get("witness_playing")
        return jsonify(room.set_clock_mode(mode, witness_playing=(None if wp is None else bool(wp))))

    @app.post("/api/shift")
    def post_shift() -> Any:
        b = request.get_json(silent=True) or {}
        return jsonify(room.trigger_shift(str(b.get("shift_type", "auto"))))

    @app.post("/api/reset")
    def post_reset() -> Any:
        b = request.get_json(silent=True) or {}
        kw: dict[str, Any] = {
            "backend": b.get("backend"),
            "trial": b.get("trial"),
            "n_agents": b.get("n_agents"),
            "tension": b.get("tension"),
            "reward_mode": b.get("reward_mode"),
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
            EvalConfig(episodes_per_suite=eps, max_steps=60, backends=[backend]),
            backend=backend,
            write_reports=False,
            state_bundle=bundle,
            policy_label=label,
        )
        return jsonify(rep)

    return app
