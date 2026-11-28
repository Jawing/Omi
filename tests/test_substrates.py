"""Tests for World Norm substrates: Micro, HTTP Tier-1 Best-of-K, and REAL local SmolLM2-135M-Instruct open weights."""

from __future__ import annotations

import numpy as np

from config import SubstrateConfig
from substrates.hf_open import HFOpenSubstrate
from substrates.http_api import HTTPSubstrate, hash_semantic_32d
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter


def test_micro_substrate_echo_vs_novel_and_distill() -> None:
    sub = MicroStatisticalSubstrate(latent_dim=32)
    ctx = [{"sender": "You", "text": "Let us explore shared silence across days."}]
    lp_ok, emb_ok, c1 = sub.world_log_prob("ok", ctx)
    lp_nov, emb_nov, c2 = sub.world_log_prob("Shared temporal continuity reveals genuine relational structure.", ctx)
    assert lp_nov < lp_ok  # novel content carries higher World Norm surprise (-log P_world)
    assert np.isclose(np.linalg.norm(emb_ok), 1.0, atol=1e-4)
    assert np.isclose(np.linalg.norm(emb_nov), 1.0, atol=1e-4)
    assert c1.c_scalar > 0 and c2.c_scalar > 0

    z = np.array([0.4, -0.3, 0.2, 0.1, 0.0, 0.5, -0.2, 0.3], dtype=np.float32)
    txt, emb, meta, cost = sub.generate(ctx, z, gate_val=0.7)
    assert isinstance(txt, str) and len(txt) > 0
    assert emb.shape == (32,)
    assert meta["mode"] == "micro_latent_steered"
    assert cost.c_scalar > 0

    err_before = sub.distill_step(z, emb_nov, lr=0.1)
    err_after = sub.distill_step(z, emb_nov, lr=0.1)
    assert err_after < err_before


def test_http_substrate_strict_tier1_best_of_k_zero_system_prompt() -> None:
    sub = HTTPSubstrate(name="api_openai", provider="openai", model_id="gpt-4o-mini", best_of_k=3)
    captured_payloads: list[list[dict[str, str]]] = []
    canned = ["short", "A clear grounded response about silence and shared timing.", "maybe"]

    def fake_call(messages: list[dict[str, str]], temp: float, top_p: float, max_tokens: int) -> tuple[str, int, int]:
        captured_payloads.append(list(messages))
        idx = len(captured_payloads) - 1
        return canned[idx % len(canned)], 18, 10

    sub._call_once = fake_call  # type: ignore[method-assign]
    target_emb = hash_semantic_32d(canned[1], 32)
    ctx = [{"sender": "You", "text": "Tell me about silence and timing."}]
    txt, emb, meta, cost = sub.generate(
        ctx,
        np.zeros(8, dtype=np.float32),
        gate_val=0.8,
        scorer_fn=lambda _t, e: float(np.dot(e, target_emb)),
    )
    assert len(captured_payloads) == 3
    # Strict Zero-Persona Rule: NO system prompt ever injected!
    for msgs in captured_payloads:
        assert all(m["role"] != "system" for m in msgs)
    assert txt == canned[1]
    assert meta["k_samples"] == 3
    assert cost.c_scalar > 0.5


def test_hf_open_substrate_real_smollm2_exact_logprob_steering_and_distill() -> None:
    """Real local PyTorch test on cached HuggingFaceTB/SmolLM2-135M-Instruct: exact token logprobs + middle-layer steering."""
    sub = HFOpenSubstrate(model_id="HuggingFaceTB/SmolLM2-135M-Instruct", name="hf_instruct", steering_scale=0.35)
    ctx = [{"sender": "You", "text": "I need some quiet time to reflect on our conversation."}]

    lp_coh, emb_coh, c_eval = sub.world_log_prob("Take all the space you need and return whenever you are ready.", ctx)
    lp_gib, emb_gib, _ = sub.world_log_prob("xq9! z4m@ v2k# p8w% r3n^ b7t&", ctx)

    assert np.isfinite(lp_coh) and np.isfinite(lp_gib)
    assert lp_coh > lp_gib  # coherent English has strictly higher exact token log-prob than random gibberish!
    assert emb_coh.shape == (32,) and np.isclose(np.linalg.norm(emb_coh), 1.0, atol=1e-4)
    assert c_eval.flops_m > 0 and c_eval.latency_ms > 0

    # Verify zero persona system prompt in formatted prompt
    prompt_str = sub._format_context(ctx, add_gen_prompt=True)
    assert "system" not in prompt_str.lower() or "<|im_start|>system" not in prompt_str.lower()

    # Real middle-layer residual steering forward pass + generation
    z_act = np.array([0.5, -0.2, 0.3, 0.1, -0.4, 0.2, 0.0, 0.6], dtype=np.float32)
    reply, reply_emb, meta, c_gen = sub.generate(ctx, z_act, gate_val=0.8, max_new_tokens=18)
    assert isinstance(reply, str) and len(reply) > 0
    assert reply_emb.shape == (32,)
    assert meta["mode"] == "whitebox_residual_steering"
    assert meta["steer_norm"] > 0.0
    assert c_gen.tokens_out > 0 and c_gen.flops_m > 0

    # Verify plastic fast-weights steering distillation updates W_steer cleanly
    e1 = sub.distill_step(z_act, emb_coh, lr=0.05)
    e2 = sub.distill_step(z_act, emb_coh, lr=0.05)
    assert e1 > 0.0 and e2 < e1


def test_substrate_router_registration_and_switching() -> None:
    router = SubstrateRouter(SubstrateConfig(active_substrate="micro"))
    assert router.active_name == "micro"
    api_name = router.register_api(provider="gemini", model_id="gemini-2.0-flash", api_key="test-key")
    assert api_name == "api_gemini"
    assert router.set_active(api_name) == "api_gemini"
    info = router.list_info()
    assert any(s["name"] == "hf_instruct" and s["tier"] == "whitebox" for s in info)
    assert any(s["name"] == "api_gemini" and s["active"] for s in info)
