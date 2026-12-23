"""Tests for enriched TraceLogger events and the offline HTML run-diff / transcript viewer (`omi view`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SILENCE
from eval.ablations import run_ablations
from eval.viewer import build_report_html, load_artifacts
from main import main


def test_trace_logger_enriches_turn_spontaneous_and_consolidate(tmp_path: Path) -> None:
    log_dir = tmp_path / "traces"
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(
            log_dir=str(log_dir),
            allow_auto_pause=False,
            energy_init=5.0,
            idle_consolidate_interval_sec=1.0,
            max_context_turns=2,
        ),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )

    # Turn 1 (express): should log text, reply, model_id, t_rel, retrieved_memories, delta_norm
    room.send_message(
        "You",
        "Our alpine barometer is Bosch BMP390 on the north mast.",
        dt_override=15.0,
        force_mode=MODE_EXPRESS,
    )
    # Filler turns to exercise memory retrieval on a follow-up turn
    room.send_message("You", "Unrelated tea kettle note one.", dt_override=15.0, force_mode=MODE_SILENCE)
    room.send_message("You", "Unrelated window latch note two.", dt_override=15.0, force_mode=MODE_SILENCE)
    room.send_message(
        "You",
        "Which barometer model is mounted on the north mast?",
        dt_override=15.0,
        force_mode=MODE_EXPRESS,
    )

    # Quiet beat with no consolidate and no spontaneous -> should NOT raise UnboundLocalError or bloat log
    count_before_quiet = len(room.logger.recent)
    room.tick_continuous(
        dt_beat_override=2.0,
        force_mode=MODE_SILENCE,
        allow_spontaneous_express=False,
        allow_idle_consolidate=False,
    )
    assert len(room.logger.recent) == count_before_quiet

    # Idle consolidation beat -> logs 'consolidate'
    room.tick_continuous(
        dt_beat_override=5.0,
        force_mode=MODE_SILENCE,
        allow_spontaneous_express=False,
        allow_idle_consolidate=True,
    )

    # Spontaneous express beat -> logs 'spontaneous' with non-empty reply
    room.tick_continuous(
        dt_beat_override=5.0,
        force_mode=MODE_EXPRESS,
        allow_spontaneous_express=True,
        allow_idle_consolidate=False,
    )

    assert room.logger.path is not None
    lines = [json.loads(ln) for ln in Path(room.logger.path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    events_by_kind = [r["event"] for r in lines]
    assert "turn" in events_by_kind
    assert "consolidate" in events_by_kind
    assert "spontaneous" in events_by_kind

    first_turn = next(r for r in lines if r["event"] == "turn")
    assert first_turn["text"] == "Our alpine barometer is Bosch BMP390 on the north mast."
    assert isinstance(first_turn["reply"], str) and len(first_turn["reply"]) > 0
    assert first_turn["model_id"] == "micro-token-ci"
    assert isinstance(first_turn["t_rel"], float)
    assert isinstance(first_turn["delta_norm"], float)
    assert isinstance(first_turn["retrieved_memories"], list)

    recall_turn = [r for r in lines if r["event"] == "turn"][-1]
    assert any("BMP390" in m for m in recall_turn["retrieved_memories"])

    spont_evt = next(r for r in lines if r["event"] == "spontaneous")
    assert isinstance(spont_evt["reply"], str) and len(spont_evt["reply"]) > 0
    assert "metrics" in spont_evt

    consol_evt = next(r for r in lines if r["event"] == "consolidate")
    assert consol_evt["reply"] == ""
    assert consol_evt["metrics"]["mode"] == "hold_silence"

    # Creating a second room in the same log_dir within the same second gets a distinct trace file
    room2 = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=str(log_dir), allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=43),
    )
    assert room2.logger.path is not None and room2.logger.path != room.logger.path


def test_viewer_loads_mixed_artifacts_escapes_script_tags_and_cli_works(tmp_path: Path, capsys) -> None:
    runs_dir = tmp_path / "runs"
    traces_dir = runs_dir / "omi_chat"
    traces_dir.mkdir(parents=True)

    # 1. Sample eval JSON
    eval_payload = {
        "substrate": "micro",
        "model": "micro-token-ci",
        "seed": 42,
        "all_passed": True,
        "passed_count": 1,
        "total": 1,
        "results": [
            {
                "experiment": "pause_vs_ghosting",
                "passed": True,
                "telescoping_tick_invariance_err": 0.0,
                "informed_pause": {"sq_at_1d": 0.91, "arrival_i_time_3d": 2.4},
            }
        ],
    }
    (runs_dir / "eval_micro.json").write_text(json.dumps(eval_payload), encoding="utf-8")

    # 2. Real micro ablation JSON (also verifies `model` key in run_ablations)
    abl_payload = run_ablations(substrate="micro", seed=42)
    assert abl_payload["model"] == "micro-token-ci"
    (runs_dir / "ablate_micro.json").write_text(json.dumps(abl_payload), encoding="utf-8")

    # 3. TraceLogger JSONL with XSS script-breakout attempt inside user text + corrupted line
    xss_text = "hello </script><img src=x onerror=alert(1)> & > <"
    trace_lines = [
        json.dumps(
            {
                "ts": 1.0,
                "event": "turn",
                "node_id": "local",
                "step": 1,
                "t_rel": 10.0,
                "model_id": "micro-token-ci",
                "sender": "You",
                "dt_sec": 10.0,
                "omi_mode": "express_outward",
                "text": xss_text,
                "reply": "safe reply",
                "retrieved_memories": ["[You] prior note"],
                "delta_norm": 0.012,
                "metrics": {
                    "mode": "express_outward",
                    "i_space": 0.42,
                    "i_speech": 0.12,
                    "i_adapt": 0.30,
                    "i_time": 0.15,
                    "j_net": 0.51,
                    "c_burn": 0.08,
                    "energy": 1.92,
                    "incoming_speak_prob": 0.55,
                    "kl_space": 0.004,
                },
            }
        ),
        "{not valid json line",
    ]
    (traces_dir / "omi_chat_test.jsonl").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

    # 4. Unrelated JSON file should be ignored cleanly
    (runs_dir / "other.json").write_text(json.dumps({"hello": "world"}), encoding="utf-8")

    bundle = load_artifacts([str(runs_dir)])
    assert len(bundle["evals"]) == 1
    assert len(bundle["ablations"]) == 1
    assert len(bundle["sessions"]) == 1
    assert bundle["sessions"][0]["event_count"] == 1

    out_html = tmp_path / "out" / "report.html"
    rc = main(["view", str(runs_dir), "--out", str(out_html), "--title", "Omi <Test> & Report"])
    assert rc == 0
    assert out_html.exists()
    captured = capsys.readouterr().out
    assert "1 eval, 1 ablation, 1 session trace" in captured

    html = out_html.read_text(encoding="utf-8")
    assert "Omi &lt;Test&gt; &amp; Report" in html
    # Embedded JSON data script block must NEVER contain raw </script>
    m = re.search(r'<script id="omi-data" type="application/json">(.*?)</script>', html, flags=re.S)
    assert m is not None
    raw_data_block = m.group(1)
    assert "</script>" not in raw_data_block
    parsed_back = json.loads(raw_data_block)
    assert parsed_back["sessions"][0]["events"][0]["text"] == xss_text

    # Empty / nonexistent path still generates a valid standalone viewer shell
    empty_html = build_report_html([str(tmp_path / "does_not_exist")])
    assert "<!DOCTYPE html>" in empty_html
    assert '{"evals":[],"ablations":[],"sessions":[]}' in empty_html
