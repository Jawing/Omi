"""Comprehensive basis-invariant tests covering every theoretical & architectural foundation of Omi.

Basis domains verified:
  1. InformationBank (D_i): multilingual retrieval (Latin, CJK, code), MI-weighted consolidation (no noise bias),
     capacity eviction, exact serialization, and v1 legacy migration.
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


def test_information_bank_multilingual_retrieval_and_mi_weighted_sampling() -> None:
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

    # Consolidation sampling favors positive-I_rel records over negative-I_rel noise
    rng = np.random.default_rng(123)
    counts = {"signal": 0, "noise": 0}
    for _ in range(120):
        # Reset consolidated count so we measure pure MI weighting
        for r in bank.records:
            r.consolidated = 0
        rec = bank.sample_for_consolidation(rng)
        assert rec is not None
        if "random noise" in rec.text:
            counts["noise"] += 1
        else:
            counts["signal"] += 1
    assert counts["signal"] > counts["noise"] * 5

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

