"""Comprehensive basis-invariant tests covering every theoretical & architectural foundation of Omi.

Basis domains verified:
  1. InformationBank (D_i): multilingual retrieval (Latin, CJK, code), unbiased consolidation (no noise bias),
     capacity eviction, and exact v3 serialization.
  2. Markov-blanket anti-wireheading & global pairwise symmetry: agents score only external arrivals (never
     self-generated tokens); two connected peers obey the identical symmetric law with model-agnostic compatibility.
  3. Semi-Markov continuous-time differential TD invariance: exact multi-step discount composition exp(-rho*(t1+t2))
     and differential return telescoping across irregular wall-clock intervals.
  4. Modular world-model hotswap: switching between incompatible hidden sizes preserves Layer 1 identity/memory,
     stashes per-model adapters cleanly, never crashes, and warm re-adapts the new model from D_i.
"""

from __future__ import annotations

import math

import numpy as np

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.memory import InformationBank
from core.mind import MODE_EXPRESS, MODE_SILENCE, OmiChatMind
from core.portal import OmiPortal
from substrates.micro import MicroStatisticalSubstrate


def test_information_bank_multilingual_retrieval_and_unbiased_sampling() -> None:
    bank = InformationBank(max_records=64)
    bank.add(t_rel=1.0, peer_id="You", sender="You", text="Our weather station uses the BMP390 barometer on mast north.", i_rel=1.4)
    bank.add(t_rel=2.0, peer_id="peer-1", sender="peer-1", text="東京の天気予報では明日の朝に強い北風が吹く予定です。", i_rel=1.1)
    bank.add(t_rel=3.0, peer_id="You", sender="You", text="xkz9! qm72 pl0v random noise tokens", i_rel=-0.2)
    bank.add(t_rel=4.0, peer_id="You", sender="You", text="def compute_survival(dt_sec): return math.erfc(dt_sec)", i_rel=0.9)

    # English retrieval
    r_en = bank.retrieve("Which BMP390 barometer sits on the north mast?", top_k=2)
    assert len(r_en) >= 1 and "BMP390" in r_en[0].text

    # CJK (non-English) retrieval works via Unicode + char 3-grams
    r_ja = bank.retrieve("明日の朝の東京の天気予報はどうですか", top_k=2)
    assert len(r_ja) >= 1 and "東京" in r_ja[0].text

    # Code identifier retrieval
    r_code = bank.retrieve("Remind me how compute_survival uses erfc", top_k=2)
    assert len(r_code) >= 1 and "compute_survival" in r_code[0].text

    # Exclusion prevents duplicating turns already in live context window
    r_excl = bank.retrieve(
        "Which BMP390 barometer sits on the north mast?",
        exclude_texts={"Our weather station uses the BMP390 barometer on mast north."},
        top_k=2,
    )
    assert all("BMP390" not in r.text for r in r_excl)

    # Unbiased unconsolidated-first sampling visits every newly added record once before uniform replay
    rng = np.random.default_rng(123)
    seen_first_pass = set()
    for _ in range(4):
        rec = bank.sample_for_consolidation(rng)
        assert rec is not None
        seen_first_pass.add(rec.id)
    assert len(seen_first_pass) == 4 and bank.unconsolidated_count == 0

    # Pure Jaccard overlap: 0.5 when empty, 1.0 when identical, 0.0 when disjoint
    empty_b = InformationBank()
    assert abs(bank.vocabulary_overlap(empty_b) - 0.5) < 1e-6
    assert abs(bank.vocabulary_overlap(bank) - 1.0) < 1e-6
    disjoint = InformationBank()
    disjoint.add(t_rel=1.0, peer_id="p", sender="p", text="quasar nebula pulsar", i_rel=0.0)
    assert abs(bank.vocabulary_overlap(disjoint) - 0.0) < 1e-6

    # Round-trip export/load preserves all records and indices
    exported = bank.export_state()
    bank2 = InformationBank()
    bank2.load_state(exported)
    assert len(bank2) == len(bank)
    assert len(bank2.retrieve("BMP390 barometer north mast", top_k=1)) == 1


def test_pairwise_network_symmetry_and_anti_wireheading() -> None:
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=4.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
        peer_nodes=(("peer-1", "Peer 1", True), ("peer-2", "Peer 2", False)),
    )
    # Anti-wireheading: speaking into an empty room (or idle consolidation) NEVER produces positive external i_space
    s_spont = portal.primary.tick_continuous(dt_beat_override=5.0, force_mode=MODE_EXPRESS)
    assert s_spont["metrics"]["i_space"] == 0.0
    assert s_spont["metrics"]["c_burn"] > 0.0

    # Symmetric pairwise interaction: both directions update the exact same symmetric pair key (local, peer-1)
    portal.send_user_message("Alpine barometer calibration keeps ridge telemetry stable.", node_id="local", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.send_user_message("Alpine barometer calibration keeps ridge telemetry stable.", node_id="peer-1", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.exchange_portal_turn(
        "local", "peer-1", "Checking alpine barometer calibration stability.", force_reply_mode=MODE_EXPRESS, allow_reply_bounce=True
    )
    pk = portal._pair_key("local", "peer-1")
    assert portal.pair_turns.get(pk, 0) >= 2
    assert abs(portal.compute_compatibility("local", "peer-1") - portal.compute_compatibility("peer-1", "local")) < 1e-6


def test_semimarkov_exponential_discount_composition_invariance() -> None:
    """Verify exp(-rho * dt) composes identically across fine vs coarse ticks for nonzero rho."""
    rho = 1.0 / 3600.0
    mind = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=7, td_rho_per_sec=rho), ctx_dim=32, seed=7)
    mind.avg_j_rate = 0.0

    # Single terminal reward R at t = 600s with V = 0 everywhere:
    # Split into 10 x 60s vs 1 x 600s -> discounted advantage at t=0 must match identically!
    adv_fine, _ = mind.compute_differential_returns(
        rewards=[0.0] * 9 + [1.0],
        dts=[60.0] * 10,
        values=[0.0] * 10,
        dones=[False] * 9 + [True],
        next_val=0.0,
    )
    adv_coarse, _ = mind.compute_differential_returns(
        rewards=[1.0],
        dts=[600.0],
        values=[0.0],
        dones=[True],
        next_val=0.0,
    )
    # Fine step 0 gets reward after 9 intervals of 60s = 540s -> exp(-rho*540)
    assert abs(float(adv_fine[0].item()) - math.exp(-rho * 540.0)) < 1e-5
    # Verify value telescoping: intermediate V_1..V_9 cancel completely!
    adv_fine_v, _ = mind.compute_differential_returns(
        rewards=[0.0] * 9 + [1.0],
        dts=[60.0] * 10,
        values=[0.2, 0.9, -0.4, 1.3, 0.1, -0.8, 0.6, 0.3, -0.2, 0.7],
        dones=[False] * 9 + [True],
        next_val=0.0,
    )
    # A_0 = -V_0 + exp(-rho * 540) * 1.0 regardless of arbitrary intermediate values V_1..V_9!
    assert abs(float(adv_fine_v[0].item()) - (-0.2 + math.exp(-rho * 540.0))) < 1e-5
    assert abs(float(adv_coarse[0].item()) - 1.0) < 1e-5


def test_modular_hotswap_preserves_layer1_and_readapts_cleanly() -> None:
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=17),
    )
    alt = MicroStatisticalSubstrate(name="alt_192", model_id="alt-world-192d", hidden_dim=192, seed=99)
    room.router.register(alt)

    for txt in (
        "North ridge photovoltaic charger stabilizes battery at minus twenty degrees.",
        "Battery voltage on the north ridge photovoltaic charger held steady overnight.",
        "Photovoltaic charge logs confirm winter endurance on the north ridge.",
    ):
        room.send_message("You", txt, dt_override=12.0, force_mode=MODE_SILENCE)

    micro_norm_before = room.router.get("micro").adapter_stats("local")["delta_norm"]
    assert micro_norm_before > 0.0
    assert len(room.memory) == 3

    # Hotswap to 192-dim model with automatic 3-step warm re-adaptation from InformationBank D_i
    room.set_substrate("alt_192", readapt_steps=3)
    assert room.mind.ctx_dim == 192
    assert room.spacetime.ctx_dim == 192
    assert alt.adapter_stats("local")["delta_norm"] > 0.0
    assert len(room.memory) == 3

    # Swap back to original 64-dim model -> original adapter restored cleanly
    room.set_substrate("micro")
    assert room.mind.ctx_dim == 64
    assert abs(room.router.get("micro").adapter_stats("local")["delta_norm"] - micro_norm_before) < 1e-4

    # Portal-wide hotswap preserves BOTH local and peer-1 adapters cleanly
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=19),
        peer_nodes=(("peer-1", "Peer 1", True),),
    )
    alt_p = MicroStatisticalSubstrate(name="alt_128", model_id="alt-portal-128d", hidden_dim=128, seed=101)
    portal.shared_router.register(alt_p)
    portal.send_user_message("Glacier telemetry sensors track pressure.", node_id="local", dt_override=15.0, force_mode=MODE_SILENCE)
    portal.send_user_message("Ocean buoy conductivity tracks salinity.", node_id="peer-1", dt_override=15.0, force_mode=MODE_SILENCE)
    n_loc_before = portal.shared_router.get("micro").adapter_stats("local")["delta_norm"]
    n_p1_before = portal.shared_router.get("micro").adapter_stats("peer-1")["delta_norm"]
    assert n_loc_before > 0.0 and n_p1_before > 0.0
    portal.set_substrate("alt_128", readapt_steps=2)
    assert portal.primary.mind.ctx_dim == 128 and portal.nodes["peer-1"].mind.ctx_dim == 128
    assert alt_p.adapter_stats("local")["delta_norm"] > 0.0 and alt_p.adapter_stats("peer-1")["delta_norm"] > 0.0
    portal.set_substrate("micro")
    assert abs(portal.shared_router.get("micro").adapter_stats("local")["delta_norm"] - n_loc_before) < 1e-4
    assert abs(portal.shared_router.get("micro").adapter_stats("peer-1")["delta_norm"] - n_p1_before) < 1e-4


def test_fast_slow_continuous_time_ema_lora_and_legacy_checkpoint_compat() -> None:
    """Verify continuous-time Fast->Slow EMA alpha(dt)=1-exp(-dt/tau), spam damping, and legacy checkpoint restore."""
    import torch

    from substrates.hf_open import OmiLoRAAdapter

    specs = [(0, "q_proj", 32, 32), (0, "v_proj", 32, 32)]
    ad = OmiLoRAAdapter(specs, d_model=32, model_id="test-model", rank=4, ema_tau_sec=45.0, seed=7)

    # Exact neutral birth on both fast and slow weights
    assert ad.delta_frob_norm(use_slow=True) == 0.0
    assert ad.delta_frob_norm(use_slow=False) == 0.0

    # Perturb fast weights, then compare rapid spam dt=0.5s vs normal dialogue dt=30s
    with torch.no_grad():
        for k in ad.lora_b:
            ad.lora_b[k].fill_(0.5)
    fast_norm = ad.delta_frob_norm(use_slow=False)
    assert fast_norm > 0.1

    alpha_spam = ad.consolidate_ema(0.5)
    norm_after_spam = ad.delta_frob_norm(use_slow=True)
    assert abs(alpha_spam - (1.0 - math.exp(-0.5 / 45.0))) < 1e-6
    assert norm_after_spam < 0.05 * fast_norm  # Rapid spam barely perturbs serving slow weights

    alpha_dialogue = ad.consolidate_ema(45.0)
    norm_after_dialogue = ad.delta_frob_norm(use_slow=True)
    assert abs(alpha_dialogue - (1.0 - math.exp(-1.0))) < 1e-6
    assert norm_after_dialogue > 0.55 * fast_norm

    # Exact v3 Fast/Slow export & roundtrip preserves both slow and fast norms plus exported delta_norm
    exported = ad.export_state()
    assert abs(float(exported["delta_norm"]) - norm_after_dialogue) < 1e-4
    ad2 = OmiLoRAAdapter(specs, d_model=32, model_id="test-model", rank=4, ema_tau_sec=45.0, seed=11)
    assert ad2.load_state(exported) is True
    assert abs(ad2.delta_frob_norm(use_slow=True) - norm_after_dialogue) < 1e-3
    assert abs(ad2.delta_frob_norm(use_slow=False) - fast_norm) < 1e-3


def test_model_size_invariant_energy_scaling_and_timing_reserve() -> None:
    """Verify compute cost scales consistently from 135M to 8B and idle consolidation respects E[dt] reserve."""
    import time

    from substrates.hf_open import HFOpenSubstrate

    t0 = time.perf_counter()
    s_small = HFOpenSubstrate(model_id="small-135m")
    s_small.n_params = 135_000_000
    s_large = HFOpenSubstrate(model_id="large-8b")
    s_large.n_params = 8_000_000_000

    c_small = s_small._make_cost(t0, tok_in=120, tok_out=60)
    c_large = s_large._make_cost(t0, tok_in=120, tok_out=60)
    # Physical FLOPs scale with n_params, while normalized energy c_scalar stays identical across 135M and 8B!
    assert c_large.flops_m > c_small.flops_m * 50.0
    assert abs(c_large.c_scalar - c_small.c_scalar) < 0.01
    assert c_large.c_scalar < 0.15  # 8B model never auto-pauses in 1-2 turns!

    # Timing-derived idle consolidation reserve (zero-subsidy): consolidates when spare E > net_basal*E[dt], conserves on 3-day wait
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_regen_per_sec=0.0, allow_auto_pause=False, idle_consolidate_interval_sec=5.0),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=7),
    )
    room.send_message("You", "Quick check on ridge telemetry.", dt_override=10.0, force_mode=MODE_SILENCE)
    assert room.consolidate_steps == 0
    # Short expected wait (~10-20s): spare energy is ample -> consolidates cleanly inside hold_silence
    room.tick_continuous(dt_beat_override=10.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=True)
    assert room.consolidate_steps >= 1

    # Now set peer timing baseline to multi-day pause (100,000s -> reserve ~52 E >> 2.0 E) -> skips consolidation to conserve battery!
    ps = room.spacetime._get_peer("You")
    ps.pub_mu_t = math.log(100_000.0)
    ps.interval_forecast = None
    room.send_message("You", "Heading offline for three days.", dt_override=100_000.0, force_mode=MODE_SILENCE)
    steps_before = room.consolidate_steps
    room.tick_continuous(dt_beat_override=20.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=True)
    assert room.consolidate_steps == steps_before


def test_decoupled_reply_vs_init_heads_rvi_centering_and_mixed_dt_zero_kl() -> None:
    """Verify decoupled Marked TPP heads (reply_head vs init_head) and exact 0-KL across mixed dt_beat/dt_sec."""
    from core.mind import build_policy_scalars

    mind = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=13, lr_policy=2e-2), ctx_dim=32, seed=13)
    rng = np.random.default_rng(13)

    # 1. Pure silence-beat updates penalizing spontaneous speech must push init_head down WITHOUT touching reply_head!
    h_probe = np.ones(32, dtype=np.float32) / math.sqrt(32.0)
    sc_probe = build_policy_scalars(15.0, is_peer_msg=True)
    reply_p_before = mind.incoming_speak_prob(h_probe, sc_probe)
    init_rate_before = mind.silence_hazard_rate(h_probe, build_policy_scalars(15.0, is_peer_msg=False), base_rate_hz=0.05)

    for k in range(6):
        sc_sil = build_policy_scalars(15.0, is_peer_msg=False)
        m_k = MODE_EXPRESS if k % 2 == 0 else MODE_SILENCE
        mind.act(h_probe, sc_sil, is_silence_beat=True, dt_beat=3.5, base_rate_hz=0.05, force_mode=m_k)
        mind.assign_last_reward(-0.5 if m_k == MODE_EXPRESS else -0.002)
    mind.update_ppo(epochs=3)

    reply_p_after = mind.incoming_speak_prob(h_probe, sc_probe)
    init_rate_after = mind.silence_hazard_rate(h_probe, build_policy_scalars(15.0, is_peer_msg=False), base_rate_hz=0.05)
    assert init_rate_after < init_rate_before * 0.95
    assert abs(reply_p_after - reply_p_before) < 1e-4  # Silence updates cannot suppress incoming reply probability!
    assert float(mind.reply_head.weight.abs().max().item()) < 1e-7

    # 2. Mixed silence beat (dt_beat=3.5s) credited with long sojourn (dt_sec=25.0s) must keep EXACT approx_kl_epoch0 == 0!
    mind_mix = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=29), ctx_dim=32, seed=29)
    for k in range(4):
        hk = rng.standard_normal(32).astype(np.float32)
        hk /= np.linalg.norm(hk)
        is_sil = (k % 2 == 0)
        mind_mix.act(
            hk,
            build_policy_scalars(10.0, is_peer_msg=not is_sil),
            is_silence_beat=is_sil,
            dt_beat=3.5,
            base_rate_hz=0.05,
            force_mode=MODE_SILENCE if is_sil else MODE_EXPRESS,
        )
        mind_mix.assign_last_reward(-0.02)
        # Credit with a completely different sojourn duration dt_sec=25.0 (simulating user replying 25s after a 3.5s beat)
        mind_mix.credit_last_step(0.4 if not is_sil else -0.05, dt_sec=25.0)
    stats_mix = mind_mix.update_ppo(epochs=2)
    assert stats_mix["approx_kl_epoch0"] < 1e-6

    # 3. Soft RVI reference anchor keeps V(0) bounded near 0
    v0 = mind_mix.value_estimate(np.zeros(32, dtype=np.float32), np.zeros(mind_mix.SCALAR_DIM, dtype=np.float32))
    assert abs(v0) < 0.5


def test_multi_edge_symmetric_silence_heartbeat_and_per_peer_speech_isolation() -> None:
    """Verify symmetric silence survival across all active edges j in N(i) and per-peer _pending_speech isolation."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    # Owner sends a turn and Omi speaks -> _pending_speech["You"] is recorded
    room.send_message("You", "Calibrating alpine summit barometer today.", dt_override=15.0, force_mode=MODE_EXPRESS)
    assert "You" in room._pending_speech
    assert "You" in room.peer_last_h_ctx

    # Connected peer-1 sends a portal message -> must NOT hijack or consume You's pending speech!
    room.receive_portal_message("peer-1", "Independent coastal buoy telemetry check.", dt_override=20.0, force_mode=MODE_SILENCE)
    assert "You" in room._pending_speech
    assert "peer-1" in room.peer_last_h_ctx
    assert not np.allclose(room.peer_last_h_ctx["You"], room.peer_last_h_ctx["peer-1"])

    # Symmetric heartbeat evaluates silence across BOTH You and peer-1 intervals cleanly
    room.spacetime.begin_interval(room.peer_last_h_ctx["You"], room.peer_last_mode_oh["You"], peer_id="You")
    room.spacetime.begin_interval(room.peer_last_h_ctx["peer-1"], room.peer_last_mode_oh["peer-1"], peer_id="peer-1")
    room.tick_continuous(dt_beat_override=120.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=False)
    assert room.spacetime._get_peer("You").interval_forecast is not None
    assert room.spacetime._get_peer("peer-1").interval_forecast is not None

    # When You finally replies, You's pending speech is consumed with exact Semi-Markov differential advantage
    captured_adv: list[float] = []
    sub = room.router.get()
    orig_pg = sub.learn_speak_pg_step

    def spy_pg(reply_text, context, advantage, **kwargs):
        captured_adv.append(float(advantage))
        return orig_pg(reply_text, context, advantage, **kwargs)

    sub.learn_speak_pg_step = spy_pg  # type: ignore[method-assign]
    room.send_message("You", "Confirmed alpine summit barometer reads steady.", dt_override=25.0, force_mode=MODE_SILENCE)
    assert "You" not in room._pending_speech
    assert len(captured_adv) == 1 and math.isfinite(captured_adv[0])


def test_information_bank_eviction_and_model_override() -> None:
    """Verify unconsolidated_count stays exact across eviction/reload and --model routes cleanly for hf_base."""
    bank = InformationBank(max_records=16)
    for i in range(24):
        bank.add(t_rel=float(i), peer_id="You", sender="You", text=f"unique telemetry log item_{i}", mark_unconsolidated=True)
    assert len(bank) == 16
    assert bank.unconsolidated_count == 16

    # Reload preserves exact unconsolidated count
    bank2 = InformationBank(max_records=16)
    bank2.load_state(bank.export_state())
    assert bank2.unconsolidated_count == 16

    # SubstrateConfig.apply_model_override targets hf_base_model when active_substrate == 'hf_base'
    cfg_base = SubstrateConfig(active_substrate="hf_base")
    cfg_base.apply_model_override("Qwen/Qwen2.5-1.5B")
    assert cfg_base.hf_base_model == "Qwen/Qwen2.5-1.5B"
    assert cfg_base.hf_instruct_model == "HuggingFaceTB/SmolLM2-135M-Instruct"

    cfg_inst = SubstrateConfig(active_substrate="hf_instruct")
    cfg_inst.apply_model_override("Qwen/Qwen2.5-3B-Instruct")
    assert cfg_inst.hf_instruct_model == "Qwen/Qwen2.5-3B-Instruct"


def test_live_pause_pending_credit_and_capped_advance_clock_on_policy() -> None:
    """Verify B1 (no 42s premature PPO punishment), B2 (no off-policy forced silence in advance_clock), and B6 (J_bar persists across 15m pause)."""
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42, online_update_every=2),
    )
    for _ in range(3):
        room.send_message("You", "Checking ridge barometer pressure slowly.", dt_override=90.0, force_mode=MODE_SILENCE)
    updates_before = room.mind.update_count
    room.send_message("You", "Should we inspect the north mast seal?", dt_override=90.0, force_mode=MODE_EXPRESS)
    updates_after_speak = room.mind.update_count
    for _ in range(15):
        room.tick_continuous(dt_beat_override=3.5, allow_spontaneous_express=True, allow_idle_consolidate=False)
    assert room.mind.update_count == updates_after_speak >= updates_before
    assert any(not s.is_silence_beat for s in room.mind.buffer)

    room_adv = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=7, online_update_every=2),
    )
    room_adv.advance_clock(7200.0, simulate=True, max_express=1)
    assert room_adv.mind.last_ppo_stats["approx_kl_epoch0"] < 1e-5
    room_nosim = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=7),
    )
    room_nosim.advance_clock(3600.0, simulate=False)
    assert len(room_nosim.mind.buffer) == 0
    assert room_nosim.mind.update_count == 0

    mind = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=11), ctx_dim=16, seed=11)
    mind.avg_j_num = 10.0
    mind.avg_j_den = 100.0
    mind.avg_j_rate = 0.10
    from core.mind import build_policy_scalars

    h0 = np.ones(16, dtype=np.float32) / 4.0
    mind.act(h0, build_policy_scalars(900.0, is_peer_msg=False), is_silence_beat=True, dt_beat=3.5, dt_elapsed_sec=900.0, force_mode=MODE_SILENCE)
    mind.assign_last_reward(-0.001)
    mind.act(h0, build_policy_scalars(10.0, is_peer_msg=True), is_silence_beat=False, dt_elapsed_sec=10.0, force_mode=MODE_EXPRESS)
    mind.assign_last_reward(0.1)
    mind.update_ppo(epochs=1)
    assert mind.avg_j_den > 50.0


def test_disconnected_peer_eviction_and_strict_prequential_retrieval() -> None:
    """Verify B3 (removing friend evicts peer_last_t) and B4 (zero hindsight retrieval peek in score_turn)."""
    from core.portal import OmiPortal

    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False, max_context_turns=3),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
        peer_nodes=(("peer-1", "Peer 1", True),),
    )
    portal.exchange_portal_turn(
        "peer-1",
        "local",
        "Spare barometer BMP390 sits on north mast.",
        force_reply_mode=MODE_SILENCE,
        allow_reply_bounce=False,
    )
    assert "peer-1" in portal.primary.peer_last_t

    portal.remove_friend("peer-1")
    assert "peer-1" not in portal.primary.peer_last_t
    assert "peer-1" not in portal.primary.peer_last_h_ctx
    assert "peer-1" not in portal.primary.peer_last_mode_oh
    assert "peer-1" not in portal.primary._pending_speech
    portal.primary.tick_continuous(dt_beat_override=30.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
    assert portal.primary.spacetime._get_peer("peer-1").interval_forecast is None

    for i in range(5):
        portal.send_user_message(f"Routine tea kettle note number {i}.", node_id="local", dt_override=15.0, force_mode=MODE_SILENCE)

    seen_score_mems: list[list[str]] = []
    sub = portal.primary.router.get()
    orig_score = sub.score_turn

    def spy_score(text, context, **kwargs):
        seen_score_mems.append(list(kwargs.get("retrieved_memories") or []))
        return orig_score(text, context, **kwargs)

    sub.score_turn = spy_score  # type: ignore[method-assign]
    snap_switch = portal.send_user_message(
        "Tell me about the BMP390 barometer on the north mast.",
        node_id="local",
        dt_override=15.0,
        force_mode=MODE_EXPRESS,
    )
    assert not any("BMP390" in m for m in seen_score_mems[-1])
    assert snap_switch["metrics"]["retrieved_count"] >= 1

    portal.send_user_message(
        "Let us check the BMP390 north mast calibration log.",
        node_id="local",
        dt_override=15.0,
        force_mode=MODE_SILENCE,
    )
    assert any("BMP390" in m for m in seen_score_mems[-1])


def test_hf_right_preserving_tokenization_fp16_guard_and_idle_ema_dt() -> None:
    """Verify B5 (long-context right-preserving LCP tokenization + NaN grad guard) and B7 (idle consolidation EMA dt)."""
    import torch

    from substrates.hf_open import HFOpenSubstrate, OmiLoRAAdapter

    class _FakeBpeTokenizer:
        chat_template = None

        def __call__(self, text: str, add_special_tokens: bool = True, **kwargs):
            toks = [1] if add_special_tokens else []
            for w in text.split():
                toks.append(10 + (abs(hash(w)) % 50000))
            if text.endswith("TARGET_A TARGET_B TARGET_C TARGET_D TARGET_E"):
                toks[-6] = 99999
            return {"input_ids": toks}

    sub = HFOpenSubstrate(model_id="mock-hf", is_base_model=True)
    sub.tokenizer = _FakeBpeTokenizer()
    sub.device = torch.device("cpu")
    long_ctx = [{"sender": "You", "text": " ".join(f"ctx{i}" for i in range(440))}]
    f_ids, start = sub._tokenize_turn("TARGET_A TARGET_B TARGET_C TARGET_D TARGET_E", long_ctx, sender="You")
    assert int(f_ids.shape[1]) == 384
    target_ids = f_ids[0, start:].tolist()
    assert len(target_ids) == 6
    assert target_ids[0] == 99999

    specs = [(0, "q_proj", 8, 8)]
    ad = OmiLoRAAdapter(specs, d_model=8, model_id="mock-hf", rank=2, seed=5)
    before_b = ad.lora_b["l0_q_proj"].detach().clone()
    nan_loss = ad.lora_b["l0_q_proj"].sum() * float("nan")
    assert sub._safe_adapter_step(ad, nan_loss, 0.8) is False
    assert torch.equal(ad.lora_b["l0_q_proj"], before_b)

    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False, idle_consolidate_interval_sec=5.0),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    room.memory.add(t_rel=10.0, peer_id="You", sender="You", text="Returned after three days.", dt_peer=259200.0, mark_unconsolidated=True)
    seen_ema_dts: list[float] = []
    msub = room.router.get()
    orig_learn = msub.learn_read_step

    def spy_learn(text, context, **kwargs):
        seen_ema_dts.append(float(kwargs.get("ema_dt_sec", -1.0)))
        return orig_learn(text, context, **kwargs)

    msub.learn_read_step = spy_learn  # type: ignore[method-assign]
    room._last_consolidate_t = 0.0
    room._run_consolidate(25.0)
    assert len(seen_ema_dts) == 1
    assert abs(seen_ema_dts[0] - 25.0) < 1e-6


def test_server_rejects_nan_and_malformed_numeric_payloads() -> None:
    """Verify B8: Flask API rejects NaN, Inf, and non-numeric payloads with 400 and never corrupts state."""
    from ui.server import create_app

    app = create_app(default_substrate="micro", log_dir=None, enable_heartbeat=False)
    client = app.test_client()
    room = app.config["OMI_ROOM"]
    e0 = room.energy

    for ep, payload in (
        ("/api/grant_energy", {"amount": "NaN"}),
        ("/api/grant_energy", {"amount": "Infinity"}),
        ("/api/advance_clock", {"seconds": "NaN"}),
        ("/api/physics", {"metabolic_beta": "NaN"}),
        ("/api/readapt", {"steps": "not_an_int"}),
    ):
        resp = client.post(ep, json=payload)
        assert resp.status_code == 400, (ep, payload, resp.status_code)
    assert client.get("/api/logs?limit=bad").status_code == 400
    assert math.isfinite(room.energy) and abs(room.energy - e0) < 1e-9


def test_operational_status_and_uncapped_realized_mi_compatibility() -> None:
    """Status reflects only physical state (active/paused/inactive), compat prior decays to 0, and B9 PG dt_peer."""
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_regen_per_sec=0.0, allow_auto_pause=True),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    room = portal.primary
    assert room.status == "active"

    room.set_paused(True)
    assert room.status == "paused"
    room.set_paused(False)
    assert room.status == "active"

    # B9 regression: learn_speak_pg_step must receive speaking-time dt_peer (ps_info['dt_peer']), not next-turn dt_sec
    captured_dt: list[float] = []
    sub = room.router.get()
    orig_pg = sub.learn_speak_pg_step

    def _spy_pg(*args, **kwargs):
        captured_dt.append(float(kwargs.get("dt_peer_sec", -1.0)))
        return orig_pg(*args, **kwargs)

    sub.learn_speak_pg_step = _spy_pg  # type: ignore[method-assign]
    try:
        room.send_message("You", "First message on solar mountain barometer", dt_override=12.0, force_mode=MODE_EXPRESS)
        room.send_message("You", "Second reply after a long three hour gap", dt_override=10800.0, force_mode=MODE_SILENCE)
    finally:
        sub.learn_speak_pg_step = orig_pg  # type: ignore[method-assign]
    assert captured_dt and abs(captured_dt[0] - 12.0) < 1e-6, f"B9: expected speaking-time dt_peer=12.0, got {captured_dt}"

    # E = 0 enters 'inactive' state and wakes back to 'active' upon external energy resupply
    snap_empty = room.advance_clock(86400.0, simulate=False)
    assert snap_empty["status"] == "inactive" and snap_empty["metrics"]["mode"] == "inactive"
    snap_woke = room.grant_energy(1.0)
    assert snap_woke["status"] == "active" and snap_woke["metrics"]["mode"] != "inactive"

    # Compatibility prior vanishes cleanly as realized turns grow (no 0.85 ceiling)
    pk = portal._pair_key("local", "peer-1")
    portal.pair_turns[pk] = 200
    portal.pair_mi[pk] = 4.0  # mi_score = sigmoid(6.0) ~= 0.9975
    compat = portal.compute_compatibility("local", "peer-1")
    assert compat > 0.98, f"Expected realized MI to dominate without 0.85 cap, got {compat}"


def test_ctx_proj_model_id_hotswap_and_lazy_restore() -> None:
    """Verify B10: same-d_model model swaps reset ctx_proj & h_ctx, while lazy unloaded same-model restores preserve them."""
    import torch

    from substrates.hf_open import HFOpenSubstrate
    from substrates.micro import MicroStatisticalSubstrate
    from substrates.router import SubstrateRouter

    # 1. Live same-d_model hotswap (both d=64, different model_id) must reset ctx_proj & peer_last_h_ctx
    router = SubstrateRouter(SubstrateConfig(active_substrate="micro"))
    sub_b = MicroStatisticalSubstrate(name="micro_b")
    sub_b.model_id = "micro-model-b"
    router.register(sub_b)

    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
        router=router,
    )
    m_lin = room.mind.ctx_proj[1]
    s_lin = room.spacetime.ctx_proj[1]
    assert isinstance(m_lin, torch.nn.Linear) and isinstance(s_lin, torch.nn.Linear)
    with torch.no_grad():
        m_lin.weight.fill_(0.1234)
        s_lin.weight.fill_(0.4321)
    room.cached_h_ctx = np.ones(64, dtype=np.float32)
    room.peer_last_h_ctx[room.owner_name] = np.ones(64, dtype=np.float32)
    router.get("micro").learn_read_step("mountain barometer calibration", [], node_id=room.node_id)
    assert router.get("micro").adapter_stats(room.node_id)["delta_norm"] > 0.0

    exported_a = room.export_state()
    room.set_substrate("micro_b")
    m_lin2 = room.mind.ctx_proj[1]
    s_lin2 = room.spacetime.ctx_proj[1]
    assert isinstance(m_lin2, torch.nn.Linear) and isinstance(s_lin2, torch.nn.Linear)
    assert not torch.allclose(m_lin2.weight, torch.full_like(m_lin2.weight, 0.1234))
    assert not torch.allclose(s_lin2.weight, torch.full_like(s_lin2.weight, 0.4321))
    assert np.allclose(room.cached_h_ctx, 0.0) and np.allclose(room.peer_last_h_ctx[room.owner_name], 0.0)

    # Loading Model A's checkpoint into same-width Model B must also reset ctx_proj, zero cached_h_ctx, and skip foreign adapter
    room.load_state(exported_a)
    m_lin3 = room.mind.ctx_proj[1]
    s_lin3 = room.spacetime.ctx_proj[1]
    assert isinstance(m_lin3, torch.nn.Linear) and isinstance(s_lin3, torch.nn.Linear)
    assert not torch.allclose(m_lin3.weight, torch.full_like(m_lin3.weight, 0.1234))
    assert not torch.allclose(s_lin3.weight, torch.full_like(s_lin3.weight, 0.4321))
    assert np.allclose(room.cached_h_ctx, 0.0)
    assert router.get("micro_b").adapter_stats(room.node_id)["delta_norm"] == 0.0

    # 2. Same-model restore into a lazy (unloaded) HFOpenSubstrate must preserve 1536-d ctx_proj & cached_h_ctx
    qwen_mid = "Qwen/Qwen2.5-1.5B-Instruct"
    router_lazy = SubstrateRouter(SubstrateConfig(active_substrate="hf_instruct", hf_instruct_model=qwen_mid))
    lazy_sub = router_lazy.get("hf_instruct")
    assert isinstance(lazy_sub, HFOpenSubstrate) and not lazy_sub._loaded and lazy_sub.hidden_size == 576

    room_src = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=SubstrateConfig(active_substrate="hf_instruct", hf_instruct_model=qwen_mid),
        rl_cfg=RLConfig(seed=42),
        router=router_lazy,
    )
    room_src._sync_ctx_dim(1536, model_id=qwen_mid)
    src_m = room_src.mind.ctx_proj[1]
    src_s = room_src.spacetime.ctx_proj[1]
    assert isinstance(src_m, torch.nn.Linear) and isinstance(src_s, torch.nn.Linear)
    with torch.no_grad():
        src_m.weight.fill_(0.2222)
        src_s.weight.fill_(0.3333)
    saved_vec = np.linspace(0.01, 0.5, 1536, dtype=np.float32)
    room_src.cached_h_ctx = saved_vec.copy()
    ckpt_qwen = room_src.export_state()

    room_dst = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=SubstrateConfig(active_substrate="hf_instruct", hf_instruct_model=qwen_mid),
        rl_cfg=RLConfig(seed=42),
        router=router_lazy,
    )
    room_dst.load_state(ckpt_qwen)
    dst_m = room_dst.mind.ctx_proj[1]
    dst_s = room_dst.spacetime.ctx_proj[1]
    assert isinstance(dst_m, torch.nn.Linear) and isinstance(dst_s, torch.nn.Linear)
    assert room_dst.mind.ctx_dim == 1536 and room_dst.spacetime.ctx_dim == 1536
    assert torch.allclose(dst_m.weight, torch.full((room_dst.mind.hidden_dim, 1536), 0.2222))
    assert torch.allclose(dst_s.weight, torch.full((room_dst.spacetime.hidden_dim, 1536), 0.3333))
    assert room_dst.cached_h_ctx.shape == (1536,) and np.allclose(room_dst.cached_h_ctx, saved_vec)

    # 3. OmiPortal.set_substrate flips shared_router BEFORE node.set_substrate -> must still restore/reset adapters!
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    sub_pb = MicroStatisticalSubstrate(name="micro_b")
    sub_pb.model_id = "micro-portal-b"
    portal.shared_router.register(sub_pb)
    primary = portal.primary
    portal.send_user_message("Alpine barometer calibration on the north mast", node_id="local", dt_override=12.0)
    norm_a = portal.shared_router.get("micro").adapter_stats(primary.node_id)["delta_norm"]
    assert norm_a > 0.0

    # Swap A -> B via OmiPortal: B must start clean (zero norm), while A's adapter stays stashed
    portal.set_substrate("micro_b")
    assert portal.shared_router.get("micro_b").adapter_stats(primary.node_id)["delta_norm"] == 0.0
    # Clear A's live adapter in-memory on substrate A to prove swap-back genuinely restores from _adapters_by_model
    portal.shared_router.get("micro").reset_adapter(primary.node_id)
    assert portal.shared_router.get("micro").adapter_stats(primary.node_id)["delta_norm"] == 0.0

    # Swap B -> A via OmiPortal: must restore stashed A adapter cleanly
    portal.set_substrate("micro")
    restored_norm_a = portal.shared_router.get("micro").adapter_stats(primary.node_id)["delta_norm"]
    assert math.isclose(restored_norm_a, norm_a, rel_tol=1e-4), f"Expected restored norm {norm_a}, got {restored_norm_a}"

    # No-op swap to current substrate must leave live adapter untouched
    portal.set_substrate("micro")
    assert math.isclose(portal.shared_router.get("micro").adapter_stats(primary.node_id)["delta_norm"], norm_a, rel_tol=1e-4)


def test_b11_restore_buffers_peer_cap_mid_ff_wake_and_lazy_stats() -> None:
    """Verify B11 fixes: same-model load clears RL/timing buffers, >160-msg peer forwarding, mid-ff wake, readapt sync, lazy stats."""
    from substrates.hf_open import HFOpenSubstrate
    from substrates.micro import MicroStatisticalSubstrate
    from substrates.router import SubstrateRouter

    # 1. Same-model load_state must clear transient mind.buffer and spacetime._replay
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    ckpt0 = room.export_state()
    room.send_message("You", "First live turn initializes prior h_ctx.", dt_override=10.0, force_mode=MODE_SILENCE)
    room.send_message("You", "Second live turn populates RL and timing replay buffers.", dt_override=15.0, force_mode=MODE_SILENCE)
    assert len(room.mind.buffer) >= 1 and len(room.spacetime._replay) >= 1
    room.load_state(ckpt0)
    assert len(room.mind.buffer) == 0 and len(room.spacetime._replay) == 0

    # 2. Peer spontaneous forwarding continues cleanly even after node.messages reaches the 160-message ring cap
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
        peer_nodes=(("peer-1", "Peer 1", True),),
    )
    peer = portal.nodes["peer-1"]
    for idx in range(165):
        peer.send_message("Peer 1", f"Historical peer turn {idx}", dt_override=5.0, force_mode=MODE_SILENCE)
    assert len(peer.messages) == 160
    ex_before = len(portal.exchanges)
    portal.advance_clock(900.0, simulate=True)
    assert len(portal.exchanges) > ex_before, "Expected peer spontaneous forwarding to keep firing past 160-msg cap"

    # 3. Mid-fast-forward E = 0 under r_base > basal wakes at dt_wake and resumes active simulation instead of skipping the rest
    room_ff = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=0.04, energy_max=6.0, energy_regen_per_sec=0.0012, allow_auto_pause=True),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    room_ff.send_message("You", "Low energy before long quiet fast-forward.", dt_override=5.0, force_mode=MODE_SILENCE)
    steps_start = room_ff.step_count
    snap_ff = room_ff.advance_clock(3600.0, simulate=True)
    assert snap_ff["active"] is True and snap_ff["inactive"] is False
    assert snap_ff["step"] > steps_start + 2
    assert abs((snap_ff["total_energy_granted"] - snap_ff["energy"]) - sum(snap_ff["cost_breakdown_cum"].values())) < 1e-3

    # 4. readapt_to_substrate refreshes peer_last_h_ctx[owner] after hotswap and syncs energy metrics
    router = SubstrateRouter(SubstrateConfig(active_substrate="micro"))
    sub_b = MicroStatisticalSubstrate(name="micro_b", model_id="micro-b-sync", hidden_dim=96)
    router.register(sub_b)
    room_ra = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=0.5, allow_auto_pause=True),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
        router=router,
    )
    room_ra.send_message("You", "North mast barometer telemetry.", dt_override=12.0, force_mode=MODE_SILENCE)
    room_ra.set_substrate("micro_b")
    room_ra.peer_last_h_ctx[room_ra.owner_name] = np.zeros(96, dtype=np.float32)
    room_ra.readapt_to_substrate(steps=1)
    assert np.allclose(room_ra.peer_last_h_ctx[room_ra.owner_name], room_ra.cached_h_ctx)
    assert float(np.linalg.norm(room_ra.peer_last_h_ctx[room_ra.owner_name])) > 0.1

    # 5. Lazy unloaded HFOpenSubstrate surfaces restored delta_norm/updates from _pending_adapter_states immediately
    lazy_hf = HFOpenSubstrate(model_id="Qwen/Qwen2.5-1.5B-Instruct")
    assert lazy_hf.load_adapter(
        "local",
        {
            "kind": "hf_lora_adapter",
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "delta_norm": 0.4215,
            "kl_last": 0.031,
            "kl_gamma": 0.35,
            "updates": 7,
            "n_params": 12345,
        },
    )
    st_lazy = lazy_hf.adapter_stats("local")
    assert abs(st_lazy["delta_norm"] - 0.4215) < 1e-5 and st_lazy["updates"] == 7.0


def test_reset_cleanliness_width_lr_scaling_and_unified_trace(tmp_path) -> None:
    """Verify OmiPortal.reset() wipes all poisoned state, F6 width-scales lora_lr, and turns log full thesis telemetry."""
    import json

    from substrates.hf_open import HFOpenSubstrate

    # 1. Complete reset cleanliness + unified trace fields on every turn
    trace_dir = tmp_path / "traces"
    state_file = tmp_path / "portal.pt"
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=str(trace_dir), state_path=str(state_file), energy_init=4.0),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    assert len(portal.friends["local"]) == 0  # Clean 1-on-1 birth with zero auto-connected demo peers
    portal.add_friend("peer-1")
    assert "peer-1" in portal.friends["local"]
    portal.send_user_message("Barometer reading 1013 hPa on north ridge.", node_id="local", dt_override=12.0, force_mode=MODE_EXPRESS)
    assert portal.shared_router.get("micro").adapter_stats("local")["delta_norm"] > 0.0
    assert len(portal.primary.messages) >= 1 and len(portal.primary.memory) >= 1

    # Verify unified thesis telemetry keys were written to trace JSONL
    trace_files = sorted(trace_dir.glob("*.jsonl"))
    assert len(trace_files) == 1
    events = [json.loads(line) for line in trace_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    turn_evts = [e for e in events if e.get("event") == "turn"]
    assert len(turn_evts) == 1
    for key in (
        "tokens_in",
        "tokens_out",
        "latency_ms",
        "prompt_truncated",
        "hit_token_cap",
        "world_nll",
        "omi_nll",
        "eff_lr",
        "st_loss",
        "policy_loss",
        "value_loss",
        "ppo_updates",
        "ppo_buffer_len",
        "avg_j_rate",
        "cost_breakdown_cum",
    ):
        assert key in turn_evts[0], f"Missing unified trace field: {key}"

    # Reset clears router adapters, EMAs, call counts, messages, memory, friends, and opens a fresh clean state
    portal.reset()
    assert len(portal.friends["local"]) == 0
    assert len(portal.primary.messages) == 0 and len(portal.primary.memory) == 0
    assert portal.shared_router.get("micro").adapter_stats("local")["delta_norm"] == 0.0
    assert abs(portal.shared_router.ema_cost["micro"] - portal.shared_router.get("micro").nominal_cost) < 1e-9
    assert portal.shared_router.call_counts["micro"] == 0

    # 2. F6 width-invariant LoRA LR scaling: 1.0x at d=576 (135M), ~0.474x at d=2560 (4B), logged in adapter_stats
    sub_4b = HFOpenSubstrate(model_id="dummy-4b", lora_lr=2e-3)
    sub_4b._loaded = True
    sub_4b._d_model = 2560
    sub_4b._proj_specs = [(0, "q_proj", 2560, 2560)]
    ad_4b = sub_4b._get_adapter("local")
    expected_lr = 2e-3 * math.sqrt(576.0 / 2560.0)
    assert abs(ad_4b.optimizer.param_groups[0]["lr"] - expected_lr) < 1e-7
    assert abs(sub_4b.adapter_stats("local")["eff_lr"] - round(expected_lr, 6)) < 1e-6


def test_smooth_hazard_bellman_floor_clean_turn1_and_full_trace(tmp_path) -> None:
    """Regression test for Session 1/2 L4 traces:
    1. Smooth C^2 algebraic log-hazard preserves exact neutral birth and never hits zero gradient at high/low logits.
    2. SMDP Bellman floor J_bar >= -beta * basal_cost_per_sec prevents negative-J_bar slow-spam advantage inversion.
    3. Pre-Turn-1 boot-uptime silence does not shift Q_time or contaminate Turn-1 I_time (exact 0.0 on first live turn).
    4. Spontaneous, consolidate, and grant_energy JSONL traces carry full verifiable SMDP telemetry & omi_substrate.
    """
    import json

    import torch

    from core.mind import build_policy_scalars

    # 1. Exact neutral birth & strictly positive gradient even far past old [-8, +1] clamp
    phy = ChatPhysicsConfig(metabolic_beta=0.35, basal_cost_per_sec=0.0006, log_dir=None)
    mind = OmiChatMind(phy, RLConfig(seed=42, lr_policy=1e-2), ctx_dim=16, seed=42)
    h = torch.zeros(16)
    sc = torch.zeros(mind.SCALAR_DIM)
    logits0, _ = mind.forward_heads(h, sc, is_silence_beat=True)
    rate0 = float(mind._hazard_from_logits(logits0, base_rate_hz=0.05).item())
    assert abs(rate0 - 0.05) < 1e-6

    for bias_val in (3.0, -12.0):
        mind.zero_grad()
        with torch.no_grad():
            mind.init_head.bias[MODE_EXPRESS] = bias_val
            mind.init_head.bias[MODE_SILENCE] = 0.0
        lg, _ = mind.forward_heads(h, sc, is_silence_beat=True)
        dist, _ = mind.mode_distribution(lg, is_silence_beat=True, dt_beat=3.5, base_rate_hz=0.05)
        loss = -(dist.log_prob(torch.tensor(MODE_EXPRESS)) * (-1.0))
        loss.backward()
        assert mind.init_head.bias.grad is not None
        assert float(mind.init_head.bias.grad.norm().item()) > 1e-4

    # 2. Bellman lower bound J_bar >= -beta * c_basal even after extreme negative transient
    with torch.no_grad():
        mind.init_head.bias[MODE_EXPRESS] = 2.0
        mind.init_head.bias[MODE_SILENCE] = 0.0
    rate_hi = mind.silence_hazard_rate(h, sc, base_rate_hz=0.05)
    mind.avg_j_num = -5.0
    mind.avg_j_den = 20.0
    # Record a slow unreturned express step (11.3s, r=-0.08) + silence step (3.5s, r=-0.0007)
    s_vec = build_policy_scalars(30.0, is_peer_msg=False)
    mind.act(h, s_vec, is_silence_beat=True, dt_beat=3.5, dt_elapsed_sec=11.3, base_rate_hz=0.05, force_mode=MODE_EXPRESS)
    mind.assign_last_reward(-0.08)
    mind.act(h, s_vec, is_silence_beat=True, dt_beat=3.5, dt_elapsed_sec=3.5, base_rate_hz=0.05, force_mode=MODE_SILENCE)
    mind.assign_last_reward(-phy.metabolic_beta * phy.basal_cost_per_sec * 3.5)
    mind.update_ppo(epochs=3, flush_pending=True)
    j_floor = -phy.metabolic_beta * phy.basal_cost_per_sec
    assert mind.avg_j_rate >= j_floor - 1e-9
    rate_after = mind.silence_hazard_rate(h, sc, base_rate_hz=0.05)
    assert rate_after < rate_hi, f"Expected initiation hazard to drop after unreturned spam, got {rate_hi} -> {rate_after}"

    # 3 & 4. Clean pre-Turn-1 silence + exact I_time=0 on Turn 1 + full verifiable JSONL traces
    trace_dir = tmp_path / "traces_smdp"
    room = OmiChatRoom(
        physics=ChatPhysicsConfig(
            log_dir=str(trace_dir),
            energy_init=4.0,
            allow_auto_pause=False,
            idle_consolidate_interval_sec=1.0,
        ),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42, online_update_every=2),
    )
    # 120s of boot-uptime silence before Turn 1 must NOT shift Q_time or contaminate Turn-1 I_time
    for _ in range(10):
        room.tick_continuous(dt_beat_override=12.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=False)
    assert room.spacetime._get_peer("You").count == 0
    assert abs(room.last_metrics["mu_tau"] - round(room.spacetime.mu0, 4)) < 1e-6

    snap_t1 = room.send_message("You", "Hi Omi, testing clean Turn-1 clock.", force_mode=MODE_EXPRESS)
    assert abs(snap_t1["metrics"]["i_time"]) < 1e-6, f"Expected exact 0.0 Turn-1 I_time, got {snap_t1['metrics']['i_time']}"
    assert room.spacetime._get_peer("You").count == 0  # Turn 1 anchors t_1 without fake 20s training sample

    # Train spacetime on subsequent turns from "You" so out_heads become non-zero, then verify
    # a newly arriving 2nd partner's first live turn STILL gets exact I_time == 0.0 (first_arrival=True).
    room.send_message("You", "Second turn after 15 seconds.", dt_override=15.0, force_mode=MODE_EXPRESS)
    room.send_message("You", "Third turn after 18 seconds.", dt_override=18.0, force_mode=MODE_EXPRESS)
    assert room.spacetime._get_peer("You").count >= 2
    _, snap_p1 = room.receive_portal_message("peer-1", "First live message from peer-1.", force_mode=MODE_SILENCE)
    assert abs(snap_p1["metrics"]["i_time"]) < 1e-12
    assert room.spacetime._get_peer("peer-1").count == 0

    # Trigger consolidate, spontaneous, grant_energy, set_paused, set_physics, advance_clock, readapt, substrate_switch, reset
    snap_con = room.tick_continuous(dt_beat_override=5.0, force_mode=MODE_SILENCE, allow_spontaneous_express=False, allow_idle_consolidate=True)
    assert snap_con["metrics"]["omi_substrate"] == "consolidate"
    room.tick_continuous(dt_beat_override=5.0, force_mode=MODE_EXPRESS, allow_spontaneous_express=True, allow_idle_consolidate=False)
    room.grant_energy(1.0)
    room.set_paused(True)
    room.set_paused(False)
    room.update_physics(metabolic_beta=0.45)
    room.advance_clock(30.0)
    room.readapt_to_substrate(steps=1)
    room.set_substrate("micro")

    # Also verify peer_connect and peer_disconnect audit logging via OmiPortal
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=str(trace_dir), energy_init=2.0),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
        peer_nodes=(("peer-1", "Alice", False),),
        enable_heartbeat=False,
    )
    portal.add_friend("peer-1")
    portal.remove_friend("peer-1")
    portal.primary.reset()

    evts = [
        json.loads(line)
        for p in sorted(trace_dir.glob("*.jsonl"))
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_type = {e["event"]: e for e in evts}
    turn_evts = [e for e in evts if e["event"] == "turn"]
    peer_first = [e for e in turn_evts if e.get("sender") == "peer-1"][0]
    assert peer_first["first_arrival"] is True and peer_first["dt_sec"] == 0.0
    for ev_name in ("spontaneous", "consolidate"):
        assert ev_name in by_type
        for k in ("dt_beat", "avg_j_rate", "policy_loss", "value_loss", "cost_breakdown_cum"):
            assert k in by_type[ev_name], f"Missing {k} on {ev_name} trace"
    for audit_ev in (
        "grant_energy",
        "set_paused",
        "set_physics",
        "advance_clock",
        "readapt",
        "substrate_switch",
        "peer_connect",
        "peer_disconnect",
        "reset",
    ):
        assert audit_ev in by_type, f"Missing audit trace event {audit_ev}"
        assert by_type[audit_ev]["step"] is not None
        assert "t_rel" in by_type[audit_ev]
    assert by_type["grant_energy"]["energy"] > 0.0

    # 5. Exact wall-clock, energy, and SMDP sojourn conservation across slow GPU generate()
    orig_express = room._express_outward
    room.time_offset_sec += 4.0  # 4s since last beat before tick starts

    def _slow_express(*args, **kwargs):
        res = orig_express(*args, **kwargs)
        room.time_offset_sec += 7.5  # simulate 7.5s GPU decode latency
        return res

    room._express_outward = _slow_express  # type: ignore[method-assign]
    try:
        idle_before = float(room.cost_breakdown_cum["idle"])
        room.tick_continuous(force_mode=MODE_EXPRESS, allow_spontaneous_express=True, allow_idle_consolidate=False, record_rl=True)
        idle_delta = float(room.cost_breakdown_cum["idle"]) - idle_before
        assert idle_delta >= room.physics.basal_cost_per_sec * 11.49, f"Expected >=11.5s basal idle conserved, got {idle_delta}"
        # Next silence beat 3.5s later must preserve _last_gen_dt (7.5s) + dt_beat (3.5s) = 11.0s on the credited step!
        room.time_offset_sec += 3.5
        room.tick_continuous(force_mode=MODE_SILENCE, allow_spontaneous_express=True, allow_idle_consolidate=False, record_rl=True)
        assert len(room.mind.buffer) >= 2
        assert room.mind.buffer[-2].dt_sec >= 10.95, f"Expected >=11.0s sojourn dt_sec preserved, got {room.mind.buffer[-2].dt_sec}"
    finally:
        room._express_outward = orig_express  # type: ignore[method-assign]

    # 6. Post-turn spontaneous burst must NOT starve PPO via self.last_event_t resets (Session 3 L4 regression)
    burst_room = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=6.0, allow_auto_pause=False, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42, online_update_every=4, lr_policy=1e-2),
    )
    burst_room.send_message("You", "Hi there!", force_mode=MODE_EXPRESS)
    burst_room.send_message("You", "I'm okay.", dt_override=20.0, force_mode=MODE_EXPRESS)
    ppo_before = int(burst_room.mind.update_count)
    # Simulate 80s of silence with Omi repeatedly initiating every 15s (previously reset last_event_t and blocked PPO!)
    for idx in range(16):
        mode = MODE_EXPRESS if (idx % 3 == 2) else MODE_SILENCE
        burst_room.tick_continuous(
            dt_beat_override=5.0,
            force_mode=mode,
            allow_spontaneous_express=True,
            allow_idle_consolidate=False,
            record_rl=True,
        )
    assert burst_room.mind.update_count > ppo_before, "Expected past_reply_horizon to trigger PPO despite spontaneous self-pings"

    # 7. Observational notices (held_silence, consolidate, paused, active) persist across snapshot & checkpoint reload
    snap_nt = room.snapshot()
    kinds = {n["kind"] for n in snap_nt["notices"]}
    assert {"consolidate", "status"} <= kinds
    room.send_message("You", "Quiet turn for held_silence notice.", dt_override=12.0, force_mode=MODE_SILENCE)
    assert any(n["kind"] == "held_silence" for n in room.snapshot()["notices"])
    exported = room.export_state()
    room_reloaded = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    room_reloaded.load_state(exported)
    assert len(room_reloaded.snapshot()["notices"]) == len(room.snapshot()["notices"])


def test_cli_remote_attach_and_formatting() -> None:
    """Verify unified CLI helpers and _RemoteBackend attaching to a live Omi HTTP API server."""
    import socket
    import threading

    from werkzeug.serving import make_server

    from ui.cli import (
        _format_async_redraw,
        _format_msg_block,
        _format_notice_line,
        _format_status_line,
        _format_transient_action,
        _merge_timeline,
        _parse_duration_sec,
        _RemoteBackend,
    )
    from ui.server import create_app

    assert _parse_duration_sec("15m") == 900.0
    assert _parse_duration_sec("1d") == 86400.0
    assert _parse_duration_sec("30s") == 30.0
    assert _parse_duration_sec("bogus") is None

    nt_line = _format_notice_line({"kind": "consolidate", "text": "consolidated quietly", "ts_wall": 1767049925.0})
    assert "consolidated quietly" in nt_line and "[" in nt_line and "]" in nt_line
    merged = _merge_timeline(
        [{"id": 1, "ts_wall": 100.0, "text": "hi"}, {"id": 2, "ts_wall": 120.0, "text": "yo"}],
        [{"id": 1, "ts_wall": 110.0, "kind": "consolidate", "text": "consolidated quietly"}],
    )
    assert [k for k, _ in merged] == ["msg", "notice", "msg"]

    # TTY async redraw erases idle 'You > ' in place (\r\x1b[2K, zero leading newline -> no ghost 'You > ' line)
    prompt_clean = "You > "
    tty_out = _format_async_redraw(["Omi [18:07:37] > Hello"], prompt_clean, is_tty=True)
    assert tty_out.startswith("\r\x1b[2K") and not tty_out.startswith("\n")
    assert tty_out.endswith(f"\n{prompt_clean}")
    pipe_out = _format_async_redraw(["Omi [18:07:37] > Hello"], prompt_clean, is_tty=False)
    assert "\x1b[2K" not in pipe_out and pipe_out.startswith("\n")
    # Transient action displays ONLY active physical work, never resting silence or standby
    assert "Omi is writing…" in _format_transient_action("writing", color=False)
    assert "Omi is consolidating…" in _format_transient_action("consolidating", color=False)
    assert _format_transient_action("hold_silence", color=False) == ""
    assert _format_transient_action("paused", color=False) == ""
    assert _format_transient_action("inactive", color=False) == ""

    app = create_app(default_substrate="micro", log_dir=None, state_path=None, enable_heartbeat=False)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    srv = make_server("127.0.0.1", port, app, threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        remote = _RemoteBackend(f"http://127.0.0.1:{port}", timeout=15.0)
        assert "attached http://127.0.0.1" in remote.header()
        assert remote.live_activity() == "hold_silence"
        s0 = remote.snapshot()
        assert "E=" in _format_status_line(s0)
        s1 = remote.set_beta(0.55)
        assert abs(float(s1["metrics"]["beta"]) - 0.55) < 1e-4
        # Verify lock-free /api/health reports 'writing' while generate() holds room._lock
        room = app.config["OMI_ROOM"]
        orig_gen = room.router.get().generate
        in_gen = threading.Event()
        release_gen = threading.Event()

        def _blocked_gen(*args, **kwargs):
            in_gen.set()
            release_gen.wait(timeout=5.0)
            return orig_gen(*args, **kwargs)

        room.router.get().generate = _blocked_gen  # type: ignore[method-assign]
        try:
            res_box: list[dict] = []
            t_send = threading.Thread(
                target=lambda: res_box.append(room.send_message("You", "Live writing probe.", force_mode=MODE_EXPRESS)),
                daemon=True,
            )
            t_send.start()
            assert in_gen.wait(timeout=5.0)
            assert remote.live_activity() == "writing"
            release_gen.set()
            t_send.join(timeout=5.0)
            assert res_box and res_box[0]["live_activity"] == "hold_silence"
        finally:
            release_gen.set()
            room.router.get().generate = orig_gen  # type: ignore[method-assign]
        s2 = remote.send_message("Testing unified CLI attachment.")
        assert len(s2["messages"]) >= 1
        spont_blk = _format_msg_block(
            {"kind": "omi", "text": "Checking in.", "dt_prev": 900.0, "dt_label": "15.0m", "meta": {"spontaneous": True}}
        )
        assert "15.0m quiet" in spont_blk and "Omi > Checking in." in spont_blk and "(initiated)" not in spont_blk
        s_ff = remote.advance_clock(60.0)
        assert s_ff["t_rel"] >= 60.0
    finally:
        srv.shutdown()
        th.join(timeout=3.0)


def test_b12_low_energy_offpolicy_zeno_and_zero_lag_ppo_critic_consistency() -> None:
    """Verify B12 fixes:
    1. Low-energy silence beats (E < est_speak_cost) never record hallucinated free-lunch MODE_EXPRESS into PPO.
    2. advance_clock near E ~= est_speak_cost cleanly clears threshold in 1 step (no 48-step Zeno loop or off-policy PPO).
    3. Pre-act 0-lag PPO + single-critic V_cur keeps exact approx_kl_epoch0 == 0 across multi-update post-turn silence
       and eliminates cross-update pending_tail phantom TD errors.
    """
    import torch

    from core.mind import build_policy_scalars

    # 1. Low-energy tick_continuous must NOT record hallucinated free-lunch MODE_EXPRESS when E < est_speak_cost
    room_low = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=0.05, energy_max=6.0, energy_regen_per_sec=0.0012, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    room_low.router.ema_cost["micro"] = 0.25
    with torch.no_grad():
        # Bias init_head high so an unguarded act() would sample MODE_EXPRESS while E=0.05 < 0.25
        room_low.mind.init_head.bias[MODE_EXPRESS] = 4.0
        room_low.mind.init_head.bias[MODE_SILENCE] = 0.0
    for _ in range(6):
        snap = room_low.tick_continuous(dt_beat_override=3.5, allow_spontaneous_express=True, allow_idle_consolidate=False)
        assert snap["metrics"]["mode"] == "hold_silence"
    assert len(room_low.mind.buffer) == 0, "Low-energy forced silence must stay off-policy (zero hallucinated MODE_EXPRESS)"

    # 2. advance_clock starting just below est_speak_cost clears threshold cleanly without Zeno oscillation
    room_zeno = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=2.0, energy_max=6.0, energy_regen_per_sec=0.0012),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    room_zeno._n_params_st = 125_000
    room_zeno._n_params_mind = 125_000
    room_zeno.router.ema_cost["micro"] = 0.22
    room_zeno.send_message("You", "Checking low-energy fast-forward threshold.", force_mode=MODE_SILENCE)
    room_zeno.reservoir.energy = 0.219
    steps_before = room_zeno.step_count
    room_zeno.advance_clock(900.0, simulate=True)
    assert (room_zeno.step_count - steps_before) < 20, f"Expected no Zeno loop, got {room_zeno.step_count - steps_before} steps"
    assert room_zeno.mind.last_ppo_stats["approx_kl_epoch0"] < 1e-6

    # 3. Direct update_ppo(flush_pending=False) evaluates all step values under single consistent current critic V_cur
    mind = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=11, lr_policy=1e-2), ctx_dim=16, seed=11)
    h0 = np.ones(16, dtype=np.float32) / 4.0
    sc0 = build_policy_scalars(10.0, is_peer_msg=False)
    for _ in range(3):
        mind.act(h0, sc0, is_silence_beat=True, dt_beat=3.5, force_mode=MODE_SILENCE)
        mind.assign_last_reward(-0.000735)
    # Inject a stale pre-update value on step 0; update_ppo must ignore stale s.value and use live V_cur
    mind.buffer[0].value = 5.0
    mind.update_ppo(epochs=1, flush_pending=False)
    assert abs(mind.last_ppo_stats["value_loss"]) < 1e-2, f"Stale s.value leaked into TD target: {mind.last_ppo_stats}"

    # 4. Multi-update post-turn silence in OmiChatRoom keeps exact approx_kl_epoch0 == 0 and backs off cleanly
    room_sil = OmiChatRoom(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=6.0, energy_max=6.0, energy_regen_per_sec=0.0012, metabolic_beta=0.35),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    sub = room_sil.router.get()
    orig_score = sub.score_turn

    def _pos_score(*args, **kwargs):
        ts = orig_score(*args, **kwargs)
        ts.i_space = 1.2
        ts.i_speech = 1.2
        return ts

    sub.score_turn = _pos_score  # type: ignore[method-assign]
    try:
        for idx in range(4):
            room_sil.send_message("You", f"Substantive alpine barometer check {idx}.", dt_override=15.0, force_mode=MODE_EXPRESS)
    finally:
        sub.score_turn = orig_score  # type: ignore[method-assign]
    hz_start = room_sil._current_silence_hazard()
    max_kl0 = 0.0
    for _ in range(150):
        room_sil.tick_continuous(dt_beat_override=3.5, allow_spontaneous_express=True, allow_idle_consolidate=False)
        max_kl0 = max(max_kl0, abs(float(room_sil.mind.last_ppo_stats.get("approx_kl_epoch0", 0.0))))
    assert max_kl0 < 1e-6, f"Expected exact 0-KL at epoch 0 across all silence updates, got {max_kl0}"
    assert room_sil._current_silence_hazard() < hz_start, (
        f"Expected silence initiation hazard to back off, got {hz_start} -> {room_sil._current_silence_hazard()}"
    )


def test_b13_memory_preserved_under_truncation_and_portal_turn_snapshot_atomicity() -> None:
    """Verify B13 fixes:
    1. HFOpenSubstrate never amputates retrieved_memories when long context exceeds 384/512-token truncation cap.
    2. OmiPortal.send_user_message returns the atomic turn snapshot even if a background tick runs during autosave.
    """
    import torch

    from substrates.hf_open import HFOpenSubstrate

    class _WordTokenizer:
        chat_template = None

        def __init__(self) -> None:
            self.vocab: dict[str, int] = {"<pad>": 0}

        def _encode_words(self, text: str) -> list[int]:
            ids: list[int] = []
            for w in text.split():
                if w not in self.vocab:
                    self.vocab[w] = len(self.vocab)
                ids.append(self.vocab[w])
            return ids

        def __call__(self, text: str, return_tensors: str | None = None, **kwargs):
            ids = self._encode_words(text)
            if return_tensors == "pt":
                t = torch.tensor([ids], dtype=torch.long)
                return {"input_ids": t, "attention_mask": torch.ones_like(t)}
            return {"input_ids": ids}

    tok = _WordTokenizer()
    sub = HFOpenSubstrate(model_id="mock-hf-b13", is_base_model=True)
    sub.tokenizer = tok
    sub.device = torch.device("cpu")

    # 12 long turns (~720 words > 512 & 384 caps) + 1 short retrieved memory containing BMP390_TOKEN
    long_ctx = [{"sender": "You" if i % 2 == 0 else "omi", "text": " ".join(f"filler{i}_{j}" for j in range(60))} for i in range(12)]
    mems = ["[user] North mast barometer is BMP390_TOKEN mounted high."]

    enc_gen = sub._encode_context_prompt(long_ctx, add_gen_prompt=True, retrieved_memories=mems, max_length=512)
    ids_gen = enc_gen["input_ids"][0].tolist()
    assert len(ids_gen) <= 512
    assert sub._last_prompt_truncated is True
    assert tok.vocab["BMP390_TOKEN"] in ids_gen, "Retrieved memory was amputated by generate() truncation!"
    assert tok.vocab["filler11_59"] in ids_gen, "Latest context turn was lost during memory-preserving truncation!"

    f_ids, start = sub._tokenize_turn("TARGET_QUERY_WORD", long_ctx, retrieved_memories=mems, sender="You")
    ids_tok = f_ids[0].tolist()
    assert len(ids_tok) <= 384
    assert tok.vocab["BMP390_TOKEN"] in ids_tok, "Retrieved memory was amputated by _tokenize_turn() truncation!"
    assert tok.vocab["TARGET_QUERY_WORD"] in ids_tok[start:]

    # 2. Portal send_user_message preserves atomic turn snapshot even if a heartbeat tick runs during _maybe_autosave
    portal = OmiPortal(
        physics=ChatPhysicsConfig(log_dir=None, energy_init=5.0, allow_auto_pause=False),
        substrate_cfg=SubstrateConfig(active_substrate="micro"),
        rl_cfg=RLConfig(seed=42),
    )
    orig_autosave = portal._maybe_autosave

    def _racy_autosave() -> None:
        # Simulate background heartbeat firing during slow Drive autosave and overwriting primary.last_metrics!
        portal.primary.tick_continuous(dt_beat_override=3.5, force_mode=MODE_SILENCE, allow_spontaneous_express=False)
        orig_autosave()

    portal._maybe_autosave = _racy_autosave  # type: ignore[method-assign]
    snap = portal.send_user_message("Testing atomic turn snapshot during autosave.", force_mode=MODE_EXPRESS)
    assert snap["metrics"]["mode"] == "express_outward", f"Heartbeat overwrote turn snapshot: {snap['metrics']}"



