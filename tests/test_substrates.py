"""Tests for open-weight token-level substrates: micro CI fixture and local SmolLM2-135M-Instruct LoRA + time embedding."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from config import SubstrateConfig
from substrates.hf_open import HFOpenSubstrate
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter


def test_micro_substrate_neutral_birth_speech_counterfactual_adaptation_and_hotswap() -> None:
    sub = MicroStatisticalSubstrate()
    ctx = [{"sender": "You", "text": "Let us calibrate the mountain weather station telemetry."}]

    ts0 = sub.score_turn("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="local")
    assert abs(ts0.i_space) < 1e-6 and abs(ts0.i_speech) < 1e-6 and abs(ts0.kl_div) < 1e-6
    assert ts0.h_ctx.shape == (sub.hidden_size,)
    assert np.isclose(np.linalg.norm(ts0.h_ctx), 1.0, atol=1e-4)

    # Uncancelled forward speech I(B -> A) > 0 even at birth (Delta_psi = 0) when peer answers Omi!
    ctx_with_omi = ctx + [{"sender": "omi", "text": "Are you using the BMP390 summit barometer sensor?"}]
    ts_speech = sub.score_turn("Yes the BMP390 summit barometer sensor is mounted.", ctx_with_omi, node_id="local")
    assert ts_speech.i_speech > 0.05
    assert ts_speech.i_space > 0.05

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
    assert sub.load_adapter("local", blob) is True
    assert abs(sub.score_turn("Steady winter barometric pressure logs keep calibration reliable.", ctx, node_id="local").omi_log_prob - ts1.omi_log_prob) < 1e-5
    # Foreign LoRA state rejected cleanly without crashing
    assert sub.load_adapter("local", {"kind": "hf_lora_adapter", "lora_a": {"l24_q_proj": torch.zeros(4, 576)}}) is False


@pytest.mark.slow
def test_hf_open_substrate_real_smollm2_3dist_lora_etime_memory_and_safe_hotswap() -> None:
    """Integration test on HuggingFaceTB/SmolLM2-135M-Instruct verifying:
    - Exact birth neutrality (I_space = 0, KL = 0)
    - Uncancelled forward speech I_speech > 0 at Delta_psi = 0 when user answers Omi
    - Template-agnostic zero-persona formatting
    - Per-agent LoRA isolation, time embedding gradients, speech PG, natural generation
    - Retrieved InformationBank memories visible only to Q_omi (never P_world)
    - Exact checkpoint round-trip AND shape-safe rejection of foreign-dim LoRA states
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
    assert abs(ts0.i_speech) < 1e-5 and ts0.kl_div < 1e-5
    assert ts0.h_ctx.shape == (sub.hidden_size,) and np.isclose(np.linalg.norm(ts0.h_ctx), 1.0, atol=1e-4)
    assert ts0.cost.flops_m > 0 and ts0.cost.latency_ms > 0

    # Uncancelled I(B -> A) on real SmolLM2-135M-Instruct at Delta_psi = 0!
    ctx_q = [
        {"sender": "You", "text": "I am planning a weekend trip soon."},
        {"sender": "omi", "text": "Are you heading to Kyoto or Lisbon for the trip?"},
    ]
    ts_ans = sub.score_turn("Yes, Kyoto—I want to visit the cedar shrines in Kyoto.", ctx_q, dt_peer_sec=10.0, node_id="local")
    assert ts_ans.i_speech > 0.1, f"Expected uncancelled forward speech gain > 0.1, got {ts_ans.i_speech}"
    assert abs(ts_ans.i_space - (ts_ans.i_speech + ts_ans.i_adapt)) < 1e-3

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
    time_out = ad_local.time_mlp[2]
    assert isinstance(time_out, torch.nn.Linear)
    assert float(time_out.weight.abs().max().item()) > 1e-6

    ts_peer = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="peer-1")
    assert abs(ts_peer.i_space) < 1e-5

    pg = sub.learn_speak_pg_step("That sounds steady and well calibrated.", ctx, advantage=0.5, node_id="local")
    assert pg["mflops"] > 0.0 and np.isfinite(pg["loss"])

    reply, h_rep, meta_rep, c_rep = sub.generate(ctx, max_new_tokens=20, node_id="local")
    assert isinstance(reply, str) and len(reply.strip()) >= 1
    assert h_rep.shape == (sub.hidden_size,)
    assert meta_rep["mode"] == "native_lora_q_omi"
    assert c_rep.tokens_out >= 1

    # Retrieved memories from InformationBank D_i are visible ONLY to Q_omi and never alter P_world
    ts_with_mem = sub.score_turn(
        target_msg,
        ctx,
        dt_peer_sec=30.0,
        node_id="peer-1",
        retrieved_memories=["[user] Steady winter barometric pressure keeps alpine calibration reliable."],
    )
    assert abs(ts_with_mem.world_log_prob - ts_peer.world_log_prob) < 1e-5
    assert ts_with_mem.omi_log_prob > ts_peer.omi_log_prob

    saved_blob = sub.export_adapter("local")
    ts_before_reset = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local")
    sub.reset_adapter("local")
    assert abs(sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local").i_space) < 1e-5
    assert sub.load_adapter("local", saved_blob) is True
    ts_reloaded = sub.score_turn(target_msg, ctx, dt_peer_sec=30.0, node_id="local")
    assert abs(ts_reloaded.omi_log_prob - ts_before_reset.omi_log_prob) < 1e-2

    # Shape- and model-safe rejection of incompatible LoRA checkpoint (e.g. 1536-dim Qwen2.5 into 576-dim SmolLM2)
    foreign_lora = {
        "kind": "hf_lora_adapter",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "d_model": 1536,
        "lora_a": {"l24_q_proj": torch.zeros(4, 1536)},
        "lora_b": {"l24_q_proj": torch.zeros(1536, 4)},
    }
    assert sub.load_adapter("peer-1", foreign_lora) is False


def test_substrate_router_registration_and_switching() -> None:
    router = SubstrateRouter(SubstrateConfig(active_substrate="micro"))
    assert router.active_name == "micro"
    custom = HFOpenSubstrate(model_id="Qwen/Qwen2.5-1.5B-Instruct", name="hf_qwen_1_5b")
    router.register(custom)
    assert router.set_active("hf_qwen_1_5b") == "hf_qwen_1_5b"
    info = router.list_info()
    assert any(s["name"] == "hf_instruct" and s["tier"] == "whitebox" for s in info)
    assert any(s["name"] == "hf_base" and s["tier"] == "whitebox" for s in info)
    assert any(s["name"] == "hf_qwen_1_5b" and s["active"] for s in info)
    assert all(s["tier"] != "blackbox" for s in info)


def test_hf_open_left_truncation_preserves_latest_turn() -> None:
    """Overlong prompts must truncate from the LEFT so the latest user turn and assistant prefix are never dropped."""

    class _FakeTok:
        def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = False) -> dict[str, torch.Tensor]:
            _ = (return_tensors, truncation)
            ids = [ord(ch) for ch in text]
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    sub = HFOpenSubstrate(model_id="fake-local", name="hf_instruct", device="cpu")
    sub.tokenizer = _FakeTok()
    sub.device = torch.device("cpu")
    long_prompt = ("OLD_HISTORY " * 40) + "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    enc = sub._encode_prompt_left(long_prompt, max_length=64)
    kept = "".join(chr(int(x)) for x in enc["input_ids"][0].tolist())
    assert enc["input_ids"].shape == (1, 64)
    assert enc["attention_mask"].shape == (1, 64)
    assert kept.endswith("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
