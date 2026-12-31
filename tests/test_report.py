"""Tests for enriched TraceLogger events, `omi diff`, and Trackio sync (`omi track`)."""

from __future__ import annotations

import json
from pathlib import Path

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_EXPRESS, MODE_SILENCE
from eval.ablations import run_ablations
from eval.report import format_diff, load_artifacts, sync_trackio
from main import main


def test_trace_logger_enriches_turn_spontaneous_consolidate_and_unique_paths(tmp_path: Path) -> None:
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

    room.send_message("You", "Our alpine barometer is Bosch BMP390 on the north mast.", dt_override=15.0, force_mode=MODE_EXPRESS)
    room.send_message("You", "Unrelated tea kettle note one.", dt_override=15.0, force_mode=MODE_SILENCE)
    room.send_message("You", "Unrelated window latch note two.", dt_override=15.0, force_mode=MODE_SILENCE)
    room.send_message("You", "Which barometer model is mounted on the north mast?", dt_override=15.0, force_mode=MODE_EXPRESS)

    # Quiet beat with no consolidate/spontaneous should not crash or append noise
    before_quiet = len(room.logger.recent)
    room.tick_continuous(dt_beat_override=2.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=False)
    assert len(room.logger.recent) == before_quiet

    room.tick_continuous(dt_beat_override=5.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=True)
    room.tick_continuous(dt_beat_override=5.0, force_mode=MODE_EXPRESS, allow_spontaneous_express=True, allow_idle_consolidate=False)

    assert room.logger.path is not None
    lines = [json.loads(ln) for ln in Path(room.logger.path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    kinds = [r["event"] for r in lines]
    assert {"turn", "consolidate", "spontaneous"}.issubset(set(kinds))

    first_turn = next(r for r in lines if r["event"] == "turn")
    assert first_turn["text"] == "Our alpine barometer is Bosch BMP390 on the north mast."
    assert first_turn["reply"]
    assert first_turn["model_id"] == "micro-token-ci"
    assert isinstance(first_turn["t_rel"], float) and isinstance(first_turn["delta_norm"], float)

    recall_turn = [r for r in lines if r["event"] == "turn"][-1]
    assert any("BMP390" in m for m in recall_turn["retrieved_memories"])

    # Same-second room creation gets a distinct trace file
    room2 = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=str(log_dir), allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=43),
    )
    assert room2.logger.path is not None and room2.logger.path != room.logger.path


def test_diff_and_real_trackio_sync(tmp_path: Path, monkeypatch, capsys) -> None:
    runs_dir = tmp_path / "runs"
    traces_dir = runs_dir / "omi_chat"
    traces_dir.mkdir(parents=True)

    for idx, val in enumerate((2.1, 2.4)):
        eval_payload = {
            "substrate": "micro",
            "model": f"micro-v{idx + 1}",
            "seed": 42 + idx,
            "all_passed": True,
            "passed_count": 1,
            "total": 1,
            "results": [{"experiment": "pause_vs_ghosting", "passed": True, "arrival_i_time_3d": val}],
        }
        (runs_dir / f"eval_{idx}.json").write_text(json.dumps(eval_payload), encoding="utf-8")

    abl_payload = run_ablations(substrate="micro", seed=42)
    assert abl_payload["model"] == "micro-token-ci"
    (runs_dir / "ablate_micro.json").write_text(json.dumps(abl_payload), encoding="utf-8")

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
                "omi_mode": "express_outward",
                "text": "BMP390 on north mast",
                "reply": "Got it, BMP390 logged.",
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
        "{corrupted line ignored",
        json.dumps({"ts": 2.0, "event": "advance_clock", "node_id": "local", "step": 2, "t_rel": 910.0, "seconds": 900.0}),
    ]
    (traces_dir / "session.jsonl").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    (runs_dir / "unrelated.json").write_text(json.dumps({"hello": "world"}), encoding="utf-8")

    bundle = load_artifacts([str(runs_dir)])
    assert len(bundle["evals"]) == 2
    assert len(bundle["ablations"]) == 1
    assert len(bundle["sessions"]) == 1

    # CLI `omi diff` prints delta, preserves last non-missing delta_norm past audit tail, & transcript tail cleanly
    assert main(["diff", str(runs_dir), "--tail", "2"]) == 0
    diff_out = capsys.readouterr().out
    assert "pause_vs_ghosting" in diff_out
    assert "+0.3000" in diff_out
    assert "0.0120" in diff_out
    assert "BMP390 on north mast" in diff_out
    assert "No Omi artifacts found" in format_diff([str(tmp_path / "missing")])

    # Real Trackio sync isolated inside tmp_path (zero leakage to ~/.cache)
    import trackio.sqlite_storage as t_sql
    import trackio.utils as t_utils

    trackio_dir = tmp_path / "trackio_db"
    trackio_dir.mkdir(parents=True)
    monkeypatch.setattr(t_utils, "TRACKIO_DIR", trackio_dir)
    monkeypatch.setattr(t_sql, "TRACKIO_DIR", trackio_dir)

    counts = sync_trackio([str(runs_dir)], project="omi_test", show=False)
    assert counts == {"evals": 2, "ablations": 1, "benchmarks": 0, "sessions": 1}
    assert main(["track", str(runs_dir), "--project", "omi_test_cli"]) == 0
    assert "2 eval, 1 ablation, 0 bench, 1 session trace" in capsys.readouterr().out
    assert any(trackio_dir.glob("*.db"))


def test_eval_ablate_provenance_and_non_clobbering_out_dir(tmp_path: Path, monkeypatch, capsys) -> None:
    from eval.report import collect_run_provenance

    # Offline HF model_revision pin from local cache (zero network calls)
    fake_hub = tmp_path / "hf_hub"
    ref_file = fake_hub / "models--Qwen--Qwen3-4B-Instruct-2507" / "refs" / "main"
    ref_file.parent.mkdir(parents=True)
    ref_file.write_text("abc123def4567890\n", encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(fake_hub))
    prov_hf = collect_run_provenance("cpu", substrate="hf_instruct", model_id="Qwen/Qwen3-4B-Instruct-2507")
    assert prov_hf["model_revision"] == "abc123def4567890"
    assert prov_hf["python"] and prov_hf["platform"]

    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    assert main(["eval", "--substrate", "micro", "--out", str(out_dir)]) == 0
    assert main(["ablate", "--substrate", "micro", "--out", str(out_dir)]) == 0
    capsys.readouterr()

    written = sorted(out_dir.glob("*.json"))
    assert len(written) == 2
    assert written[0].name.startswith("ablate_micro_micro-token-ci_")
    assert written[1].name.startswith("eval_micro_micro-token-ci_")
    ab_res = json.loads(written[0].read_text(encoding="utf-8"))
    ev_res = json.loads(written[1].read_text(encoding="utf-8"))
    for res in (ev_res, ab_res):
        for key in ("run_at_utc", "git_sha", "device", "gpu", "dtype", "python", "platform", "torch", "transformers", "model_revision"):
            assert key in res and isinstance(res[key], str)
        assert res["run_at_utc"].endswith("Z")
        assert res["device"] == "cpu" and res["gpu"] == "cpu" and res["dtype"] == "float32"
        assert isinstance(res.get("hardware"), dict) and res["hardware"]["meter"] == "wall_only"
    for p in written:
        assert ":" not in p.name and " " not in p.name

    diff_md = format_diff([str(out_dir)])
    assert "| Run | Model | Commit | Seed | Status |" in diff_md
    if ev_res["git_sha"]:
        assert ev_res["git_sha"] in diff_md


def test_hardware_meter_and_time_rescaling_ks() -> None:
    import math
    import time

    from eval.benchmark import ks_exp1_statistic
    from eval.report import HardwareEnergyMeter

    with HardwareEnergyMeter(active_cuda=False) as hw_cpu:
        time.sleep(0.01)
    s_cpu = hw_cpu.summary()
    assert s_cpu["gpu_joules"] is None and s_cpu["mean_watts"] is None
    assert s_cpu["meter"] == "wall_only" and s_cpu["wall_sec"] >= 0.005

    # Synthetic constant 120 W power sampler -> exact trapezoidal integration
    with HardwareEnergyMeter(poll_sec=0.02, power_sampler=lambda: 120.0, meter_name="mock-nvml") as hw_gpu:
        time.sleep(0.06)
    s_gpu = hw_gpu.summary()
    assert s_gpu["meter"] == "mock-nvml" and s_gpu["samples"] >= 2
    assert s_gpu["mean_watts"] is not None and abs(s_gpu["mean_watts"] - 120.0) < 0.5
    assert s_gpu["gpu_joules"] is not None and s_gpu["gpu_joules"] > 4.0

    # Exact Exp(1) quantiles have tiny KS error; degenerate hazards have large KS error
    n = 40
    exact_exp1 = [-math.log(1.0 - (i + 0.5) / n) for i in range(n)]
    assert ks_exp1_statistic(exact_exp1) < 0.03
    assert ks_exp1_statistic([0.01] * 20) > 0.90


def test_multiseed_eval_ablate_and_omibench_diff_trackio(tmp_path: Path, monkeypatch, capsys) -> None:
    out_dir = tmp_path / "bench_runs"
    out_dir.mkdir()

    assert main(["eval", "--substrate", "micro", "--seeds", "42,43", "--out", str(out_dir)]) == 0
    assert main(["ablate", "--substrate", "micro", "--seeds", "42,43", "--out", str(out_dir)]) == 0
    assert main(["bench", "--substrate", "micro", "--seeds", "42,43", "--out", str(out_dir)]) == 0
    capsys.readouterr()

    files = sorted(out_dir.glob("*.json"))
    assert len(files) == 3
    bench_file = next(p for p in files if p.name.startswith("bench_micro_micro-token-ci_"))
    bench_data = json.loads(bench_file.read_text(encoding="utf-8"))
    assert bench_data["benchmark"] == "OmiBench"
    assert bench_data["seeds"] == [42, 43]
    assert set(bench_data["tracks"].keys()) == {
        "track1_synchrony",
        "track2_memory",
        "track3_portability",
        "track4_pareto",
    }
    assert set(bench_data["tracks"]["track1_synchrony"].keys()) == {
        "stateless_llm",
        "rag_static",
        "proactive_timer",
        "omi",
    }
    assert bench_data["tracks"]["track3_portability"]["cross_arch"] is True
    assert len(bench_data["tracks"]["track4_pareto"]) == 12  # 3 betas x 4 systems

    diff_md = format_diff([str(out_dir)])
    assert "## OmiBench (`omi bench`)" in diff_md
    assert "42,43 (n=2)" in diff_md
    assert "±" in diff_md
    assert "KS Exp(1)" in diff_md
    assert "Φ (nats/c)" in diff_md

    import trackio.sqlite_storage as t_sql
    import trackio.utils as t_utils

    trackio_dir = tmp_path / "trackio_bench_db"
    trackio_dir.mkdir(parents=True)
    monkeypatch.setattr(t_utils, "TRACKIO_DIR", trackio_dir)
    monkeypatch.setattr(t_sql, "TRACKIO_DIR", trackio_dir)

    counts = sync_trackio([str(out_dir)], project="omi_bench_test", show=False)
    assert counts == {"evals": 1, "ablations": 1, "benchmarks": 1, "sessions": 0}

