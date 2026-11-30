"""Tests for token-level substrates: micro mock, HTTP proxy, and local SmolLM2-135M-Instruct LoRA + time embedding."""

from __future__ import annotations

import numpy as np

from config import SubstrateConfig
from substrates.hf_open import HFOpenSubstrate
from substrates.http_api import HTTPSubstrate
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter


def test_micro_substrate_neutral_birth_token_adaptation_and_compatibility() -> None:
    sub = MicroStatisticalSubstrate()
    ctx = [{"sender": "You", "text": "Let us calibrate the mountain weather station telemetry."}]

    ts0 = sub.score_turn("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="local")
    assert abs(ts0.i_space) < 1e-6 and abs(ts0.kl_div) < 1e-6
    assert ts0.h_ctx.shape == (sub.hidden_size,)
    assert np.isclose(np.linalg.norm(ts0.h_ctx), 1.0, atol=1e-4)

    sub.learn_read_step("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="local", steps=2)
    ts1 = sub.score_turn("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="local")
    assert ts1.i_space > 0.05

    ts_peer0 = sub.score_turn("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="peer-1")
    assert abs(ts_peer0.i_space) < 1e-6
    sub.learn_read_step("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="peer-1", steps=2)
    sub.learn_read_step("Quarterly tax ledger spreadsheet municipal yields.", [], node_id="peer-2", steps=2)
    assert sub.adapter_compatibility("local", "peer-1") > sub.adapter_compatibility("local", "peer-2")

    blob = sub.export_adapter("local")
    sub.reset_adapter("local")
    assert abs(sub.score_turn("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="local").i_space) < 1e-6
    sub.load_adapter("local", blob)
    assert abs(sub.score_turn("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="local").omi_log_prob - ts1.omi_log_prob) < 1e-5


def test_http_substrate_zero_persona_proxy_tier() -> None:
    sub = HTTPSubstrate(name="api_openai", provider="openai", model_id="gpt-4o-mini")
    captured: list[list[dict[str, str]]] = []

    def fake_call(messages: list[dict[str, str]], temp: float, top_p: float, max_tokens: int) -> tuple[str, int, int]:
        captured.append(list(messages))
        return "A clear grounded reply about cadence and timing.", 20, 10

    sub._call_once = fake_call  # type: ignore[method-assign]
    ctx = [
        {"sender": "You", "text": "Tell me about silence and timing."},
        {"sender": "peer-1", "text": "Noticed a steady rhythm too."},
    ]
    txt, h_ctx, meta, cost = sub.generate(ctx, node_id="local")
    assert len(captured) == 1
    assert all(m["role"] != "system" for m in captured[0])
    assert "[peer-1]: Noticed a steady rhythm too." in captured[0][0]["content"]
    assert txt.startswith("A clear grounded reply")
    assert h_ctx.shape == (sub.hidden_size,)
    assert meta["mode"] == "proxy_http_zero_persona"
    assert cost.c_scalar > 0.05


def test_hf_open_substrate_real_smollm2_lora_etime_isolation_and_checkpoint() -> None:
    """Integration test on HuggingFaceTB/SmolLM2-135M-Instruct verifying birth neutrality,
    per-agent LoRA isolation, time embedding gradients, speech PG, natural generation,
    private reflection isolation from P_world, and adapter save/load round-trip.
    """
    sub = HFOpenSubstrate(
        model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        name="hf_instruct",
        lora_rank=4,
        lora_top_k_layers=6,
        lora_lr=3e-3,
    )
    ctx = [{"sender": "You", "text": "We are calibrating our alpine weather station telemetry."}]
    target_msg = "Steady winter barometric pressure lets the alpine weather station hold calibration."

    ts0 = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local")
    assert abs(ts0.i_space) < 1e-5, f"Expected 0 birth I_space, got {ts0.i_space}"
    assert ts0.kl_div < 1e-5
    assert ts0.h_ctx.shape == (sub.hidden_size,) and np.isclose(np.linalg.norm(ts0.h_ctx), 1.0, atol=1e-4)
    assert ts0.cost.flops_m > 0 and ts0.cost.latency_ms > 0

    portal_prompt = sub._format_context(
        [{"sender": "You", "text": "Calm pauses."}, {"sender": "peer-1", "text": "Steady rhythm."}],
        add_gen_prompt=True,
    )
    assert "<|im_start|>system" not in portal_prompt.lower()
    assert "[peer-1]: Steady rhythm." in portal_prompt

    info1 = sub.learn_read_step(target_msg, ctx, dt_peer_sec=30.0, node_id="local", steps=2)
    assert info1["delta_norm"] > 0.0 and info1["mflops"] > 0.0
    ts1 = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local")
    assert ts1.i_space > 0.05, f"Expected positive token-level I_space gain, got {ts1.i_space}"
    assert ts1.omi_log_prob > ts0.omi_log_prob

    ad_local = sub._get_adapter("local")
    assert float(ad_local.time_mlp[2].weight.abs().max().item()) > 1e-6

    ts_peer = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="peer-1")
    assert abs(ts_peer.i_space) < 1e-5

    pg = sub.learn_speak_pg_step("That sounds steady and well calibrated.", ctx, advantage=0.5, node_id="local")
    assert pg["mflops"] > 0.0 and np.isfinite(pg["loss"])

    reply, h_rep, meta_rep, c_rep = sub.generate(ctx, max_new_tokens=20, node_id="local")
    assert isinstance(reply, str) and len(reply.strip()) >= 1
    assert h_rep.shape == (sub.hidden_size,)
    assert meta_rep["mode"] == "native_lora_q_omi"
    assert c_rep.tokens_out >= 1

    # Private thought is visible only to Q_omi and never alters P_world
    ts_with_thought = sub.score_turn(
        target_msg, ctx, dt_peer_sec=30.0, node_id="peer-1", thought_text="alpine weather station winter calibration"
    )
    assert abs(ts_with_thought.world_log_prob - ts_peer.world_log_prob) < 1e-5
    assert abs(ts_with_thought.omi_log_prob - ts_peer.omi_log_prob) > 1e-4

    saved_blob = sub.export_adapter("local")
    ts_before_reset = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local")
    sub.reset_adapter("local")
    assert abs(sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local").i_space) < 1e-5
    sub.load_adapter("local", saved_blob)
    ts_reloaded = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local")
    assert abs(ts_reloaded.omi_log_prob - ts_before_reset.omi_log_prob) < 1e-2


def test_substrate_router_registration_and_switching() -> None:
    router = SubstrateRouter(SubstrateConfig(active_substrate="micro"))
    assert router.active_name == "micro"
    api_name = router.register_api(provider="gemini", model_id="gemini-2.0-flash", api_key="test-key")
    assert api_name == "api_gemini"
    assert router.set_active(api_name) == "api_gemini"
    info = router.list_info()
    assert any(s["name"] == "hf_instruct" and s["tier"] == "whitebox" for s in info)
    assert any(s["name"] == "api_gemini" and s["active"] for s in info)
