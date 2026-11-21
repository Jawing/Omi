"""Tests for structured debugging logs, session JSONL traces, PPO diagnostics, and eval traces."""

from __future__ import annotations

import json
from pathlib import Path

from omi.config import DialogueConfig, EnvConfig, EvalConfig, RLConfig
from omi.debug import EventLogger, setup_logging
from omi.dialogue.llm import LLMAdapter
from omi.eval.harness import run_eval_suite
from omi.rl.train import train_omi
from omi.session import PlaySession


def test_setup_logging_and_event_logger(tmp_path: Path):
    log_path = tmp_path / "debug.log"
    logger = setup_logging(debug=True, log_file=log_path)
    logger.info("hello debug test")
    for h in logger.handlers:
        h.flush()
    assert log_path.exists()
    assert "hello debug test" in log_path.read_text(encoding="utf-8")

    ev_path = tmp_path / "events.jsonl"
    el = EventLogger(ev_path, session_id="s_test")
    el.emit("step", step=1, reward=0.5, done=False)
    el.emit("chat", text="hi", proactive=True)
    assert el.count == 2
    assert len(el.tail(1)) == 1
    lines = [json.loads(line) for line in ev_path.read_text(encoding="utf-8").splitlines()]
    assert [l["event"] for l in lines] == ["step", "chat"]
    assert lines[0]["done"] is False
    assert lines[1]["proactive"] is True


def test_session_records_full_jsonl_trace_and_online_ppo_diagnostics(tmp_path: Path):
    session = PlaySession(
        env_cfg=EnvConfig(backend="grid", task="proxy_trap", seed=3, max_steps=15),
        rl_cfg=RLConfig(online_update_every=4),
        feedback_log_path=tmp_path / "feedback.jsonl",
        session_log_dir=tmp_path / "sessions",
    )
    for _ in range(5):
        session.step(user_action=4)
    session.chat("Why that move?")
    session.trigger_shift("wind")
    snap = session.feedback(rating=1, note="good")

    events_file = Path(snap["debug"]["events_path"])
    assert events_file.exists()
    records = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
    types = [r["event"] for r in records]
    assert "session_start" in types
    assert types.count("step") == 5
    assert "chat" in types
    assert "shift" in types
    assert "feedback" in types

    # Online PPO update triggered after 4 steps and exposed stability metrics
    last_ppo = snap["agent"]["last_ppo"]
    for key in ("policy_loss", "value_loss", "approx_kl", "clip_fraction", "grad_norm", "explained_variance"):
        assert key in last_ppo


def test_train_and_eval_write_diagnostics_and_traces(tmp_path: Path):
    train_dir = tmp_path / "train"
    train_omi(
        env_cfg=EnvConfig(backend="grid", task="proxy_trap", max_steps=20),
        rl_cfg=RLConfig(total_steps=128, rollout_steps=128, checkpoint_every=128, seed=2),
        output_dir=train_dir,
        verbose=False,
    )
    metrics_lines = [
        json.loads(line) for line in (train_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metrics_lines) >= 1
    for key in ("approx_kl", "clip_fraction", "grad_norm", "explained_variance"):
        assert key in metrics_lines[0]

    eval_dir = tmp_path / "eval"
    run_eval_suite(
        EvalConfig(episodes_per_suite=2, max_steps=18, backends=["grid"], output_dir=str(eval_dir)),
        write_reports=True,
    )
    traces_file = eval_dir / "eval_traces.jsonl"
    assert traces_file.exists()
    traces = [json.loads(line) for line in traces_file.read_text(encoding="utf-8").splitlines()]
    suites = {t["suite"] for t in traces}
    assert "multiturn_dialogue_alignment" in suites
    dlg_trace = next(t for t in traces if t["suite"] == "multiturn_dialogue_alignment")
    assert len(dlg_trace["transcript"]) >= 3


def test_llm_adapter_logs_fallback_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    adapter = LLMAdapter(DialogueConfig(llm_provider="openai"))
    out = adapter.generate("sys", "usr")
    assert out is None
    assert adapter.last_error is not None
    assert "OPENAI_API_KEY" in adapter.last_error
