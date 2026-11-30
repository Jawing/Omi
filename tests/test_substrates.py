"""Tests for Omi v14 unified token-level substrates: Micro CI mock, Proxy HTTP, and REAL local SmolLM2-135M-Instruct LoRA + e_time."""

from __future__ import annotations

import numpy as np

from config import SubstrateConfig
from substrates.hf_open import HFOpenSubstrate
from substrates.http_api import HTTPSubstrate
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter


def test_micro_substrate_neutral_birth_token_adaptation_and_compatibility() -> None:
    sub = MicroStatisticalSubstrate()
    ctx = [{"sender": "You", "text": "Let us explore shared silence across ocean crossings."}]

    # Exact neutral birth (I_space === 0.0, KL === 0.0)
    ts0 = sub.score_turn("Shared silence reveals calm oceanic continuity.", ctx, node_id="Omi-You")
    assert abs(ts0.i_space) < 1e-6 and abs(ts0.kl_div) < 1e-6
    assert ts0.h_ctx.shape == (sub.hidden_size,)
    assert np.isclose(np.linalg.norm(ts0.h_ctx), 1.0, atol=1e-4)

    # Online read adaptation increases prequential token-level I_space on recurring theme
    sub.learn_read_step("Shared silence reveals calm oceanic continuity.", ctx, node_id="Omi-You", steps=2)
    ts1 = sub.score_turn("Shared silence reveals calm oceanic continuity.", ctx, node_id="Omi-You")
    assert ts1.i_space > 0.05

    # Per-Omi isolation: Omi-Nova stays at neutral birth until trained, and aligned training raises compatibility!
    ts_nova0 = sub.score_turn("Shared silence reveals calm oceanic continuity.", ctx, node_id="Omi-Nova")
    assert abs(ts_nova0.i_space) < 1e-6
    sub.learn_read_step("Shared silence reveals calm oceanic continuity.", ctx, node_id="Omi-Nova", steps=2)
    sub.learn_read_step("Quarterly tax ledger spreadsheet municipal yields.", [], node_id="Omi-Sol", steps=2)
    assert sub.adapter_compatibility("Omi-You", "Omi-Nova") > sub.adapter_compatibility("Omi-You", "Omi-Sol")

    # Export / load round-trip
    blob = sub.export_adapter("Omi-You")
    sub.reset_adapter("Omi-You")
    assert abs(sub.score_turn("Shared silence reveals calm oceanic continuity.", ctx, node_id="Omi-You").i_space) < 1e-6
    sub.load_adapter("Omi-You", blob)
    assert abs(sub.score_turn("Shared silence reveals calm oceanic continuity.", ctx, node_id="Omi-You").omi_log_prob - ts1.omi_log_prob) < 1e-5


def test_http_substrate_zero_persona_proxy_tier() -> None:
    sub = HTTPSubstrate(name="api_openai", provider="openai", model_id="gpt-4o-mini")
    captured: list[list[dict[str, str]]] = []

    def fake_call(messages: list[dict[str, str]], temp: float, top_p: float, max_tokens: int) -> tuple[str, int, int]:
        captured.append(list(messages))
        return "A calm grounded reply about silence and shared timing.", 20, 10

    sub._call_once = fake_call  # type: ignore[method-assign]
    ctx = [
        {"sender": "You", "text": "Tell me about silence and timing."},
        {"sender": "Omi-Nova", "text": "Nova noticed a steady rhythm too."},
    ]
    txt, h_ctx, meta, cost = sub.generate(ctx, node_id="Omi-You")
    assert len(captured) == 1
    assert all(m["role"] != "system" for m in captured[0])
    assert "[Omi-Nova]: Nova noticed a steady rhythm too." in captured[0][0]["content"]
    assert txt.startswith("A calm grounded reply")
    assert h_ctx.shape == (sub.hidden_size,)
    assert meta["mode"] == "proxy_http_zero_persona"
    assert cost.c_scalar > 0.05


def test_hf_open_substrate_real_smollm2_unified_lora_etime_isolation_and_checkpoint() -> None:
    """Real local PyTorch test on cached HuggingFaceTB/SmolLM2-135M-Instruct:
    verifies exact 0.000000 birth neutrality, token-level I_space gain, per-Omi LoRA isolation,
    continuous time embedding gradients, causal speech PG, non-'...' empty-room generation,
    ephemeral thought privacy, and adapter save/load round-trip!
    """
    sub = HFOpenSubstrate(
        model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        name="hf_instruct",
        lora_rank=4,
        lora_top_k_layers=6,
        lora_lr=3e-3,
    )
    ctx = [{"sender": "You", "text": "We are calibrating our solar trimaran autopilot telemetry."}]
    target_msg = "Calm Pacific swells let the solar trimaran autopilot hold steady course."

    # 1. Exact neutral birth: Q_omi === P_world to machine precision!
    ts0 = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-You")
    assert abs(ts0.i_space) < 1e-5, f"Expected exact 0 birth I_space, got {ts0.i_space}"
    assert ts0.kl_div < 1e-5
    assert ts0.h_ctx.shape == (sub.hidden_size,) and np.isclose(np.linalg.norm(ts0.h_ctx), 1.0, atol=1e-4)
    assert ts0.cost.flops_m > 0 and ts0.cost.latency_ms > 0

    # Zero hidden vendor system prompt + speaker tag preservation
    portal_prompt = sub._format_context(
        [{"sender": "You", "text": "Calm pauses."}, {"sender": "Omi-Nova", "text": "Steady rhythm."}],
        add_gen_prompt=True,
    )
    assert "<|im_start|>system" not in portal_prompt.lower()
    assert "[Omi-Nova]: Steady rhythm." in portal_prompt

    # 2. Online Variational Bayes learn_read_step raises real token-level I_space on Omi-You while Omi-Nova stays untouched!
    info1 = sub.learn_read_step(target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-You", steps=2)
    assert info1["delta_norm"] > 0.0 and info1["mflops"] > 0.0
    ts1 = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-You")
    assert ts1.i_space > 0.05, f"Expected real positive token-level I_space gain, got {ts1.i_space}"
    assert ts1.omi_log_prob > ts0.omi_log_prob

    # Continuous time embedding e_time actually received gradients and moved off zero!
    ad_you = sub._get_adapter("Omi-You")
    assert float(ad_you.time_mlp[2].weight.abs().max().item()) > 1e-6

    # Strict per-Omi isolation: Omi-Nova is still at exact neutral birth!
    ts_nova = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-Nova")
    assert abs(ts_nova.i_space) < 1e-5

    # 3. Causal speech policy gradient step runs cleanly
    pg = sub.learn_speak_pg_step("That sounds steady and calm.", ctx, advantage=0.5, node_id="Omi-You")
    assert pg["mflops"] > 0.0 and np.isfinite(pg["loss"])

    # 4. Empty-room generation NEVER returns bare "..."!
    empty_reply, h_empty, meta_empty, c_empty = sub.generate([], max_new_tokens=16, node_id="Omi-You")
    assert isinstance(empty_reply, str) and len(empty_reply.strip()) >= 4 and empty_reply.strip() != "..."
    assert h_empty.shape == (sub.hidden_size,)
    assert meta_empty["mode"] == "native_lora_q_omi"
    assert c_empty.tokens_out >= 4

    # 5. Ephemeral private thought is visible ONLY to Q_omi, NEVER P_world!
    ts_with_thought = sub.score_turn(
        target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-Nova", thought_text="solar trimaran autopilot steady Pacific"
    )
    assert abs(ts_with_thought.world_log_prob - ts_nova.world_log_prob) < 1e-5
    assert abs(ts_with_thought.omi_log_prob - ts_nova.omi_log_prob) > 1e-4

    # 6. Exact adapter export / reset / reload round-trip
    saved_blob = sub.export_adapter("Omi-You")
    ts_before_reset = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-You")
    sub.reset_adapter("Omi-You")
    assert abs(sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-You").i_space) < 1e-5
    sub.load_adapter("Omi-You", saved_blob)
    ts_reloaded = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="Omi-You")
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
