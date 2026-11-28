"""Tests for purified SpaceTimeResidualModel (Delta_psi=0 birth, context-conditioned P_world, zero-drift telescoping) & OmiChatMind (0-KL BPTT PPO, resting-prior KL, causal credit)."""

from __future__ import annotations

import math

import numpy as np
import torch

from config import ChatPhysicsConfig, RLConfig
from core.mind import MODE_EXPRESS, MODE_SILENCE, OmiChatMind, build_obs_vector
from core.spacetime import SpaceTimeResidualModel, lognormal_survival_scalar


def test_exact_birth_neutrality_zero_delta_psi() -> None:
    st = SpaceTimeResidualModel(hidden_dim=64, action_feat_dim=11, latent_dim=32)
    h = torch.randn(64)
    a = torch.randn(11)
    prev_e = np.ones(32, dtype=np.float32) / math.sqrt(32.0)
    obs_e = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    obs_e /= np.linalg.norm(obs_e)

    est = st.evaluate_arrival(h, a, obs_e, dt_sec=120.0, world_mean_lp=-3.5, prev_emb=prev_e)
    assert abs(est.i_space) < 1e-6
    assert abs(est.i_time) < 1e-6
    assert abs(est.i_silence_log_ratio) < 1e-6
    assert abs(est.i_rel) < 1e-6
    assert abs(est.ci_omi_to_peer) < 1e-6
    assert abs(est.sq_survival - est.sp_survival) < 1e-6

    est_sil = st.evaluate_silence(h, a, elapsed_sec=3600.0, prev_elapsed_sec=0.0, prev_emb=prev_e)
    assert abs(est_sil.i_silence_log_ratio) < 1e-6
    assert abs(est_sil.i_rel) < 1e-6


def test_exact_zero_drift_telescoping_with_mid_gap_survival_updates() -> None:
    st = SpaceTimeResidualModel(hidden_dim=64, action_feat_dim=11, latent_dim=32)
    h = torch.randn(64)
    a = torch.randn(11)
    e = np.ones(32, dtype=np.float32) / math.sqrt(32.0)
    # Train slightly so Q != P
    st.update_on_arrival(h, a, e, dt_sec=86_400.0, prev_emb=e, steps=8)
    st.begin_interval(h, a, e)

    ticks = [30.0, 120.0, 600.0, 1800.0, 3600.0]
    sil_sum = 0.0
    for tk in ticks:
        sil_sum += st.evaluate_silence(h, a, tk, prev_emb=e, use_interval=True).i_time
        # Even mutating neural weights mid-gap must NOT introduce telescoping drift!
        st.update_on_silence(h, a, tk, prev_emb=e)
    arr_after_ticks = st.evaluate_arrival(h, a, e, dt_sec=7200.0, world_mean_lp=-3.5, prev_emb=e, use_interval=True)
    assert abs((sil_sum + arr_after_ticks.i_time) - arr_after_ticks.i_time_full) < 1e-4


def test_analytical_lognormal_survival_properties() -> None:
    mu = math.log(259_200.0)
    sig = 0.5
    assert abs(lognormal_survival_scalar(259_200.0, mu, sig) - 0.5) < 1e-4
    assert lognormal_survival_scalar(3600.0, mu, sig) > lognormal_survival_scalar(86_400.0, mu, sig) > 0.95
    assert lognormal_survival_scalar(604_800.0, mu, sig) < 0.05


def test_uncorrelated_white_noise_cannot_farm_positive_space_mi() -> None:
    rng = np.random.default_rng(123)
    st = SpaceTimeResidualModel(hidden_dim=64, action_feat_dim=11, latent_dim=32, lr=5e-3)
    scores: list[float] = []
    for t in range(30):
        h = torch.randn(64)
        a = torch.randn(11)
        prev_e = rng.standard_normal(32).astype(np.float32)
        prev_e /= np.linalg.norm(prev_e)
        e = rng.standard_normal(32).astype(np.float32)
        e /= np.linalg.norm(e)
        est = st.evaluate_arrival(h, a, e, dt_sec=20.0, world_mean_lp=-4.0, prev_emb=prev_e)
        if t >= 10:
            scores.append(est.i_space)
        st.update_on_arrival(h, a, e, dt_sec=20.0, prev_emb=prev_e, steps=3)
    assert float(np.mean(scores)) <= 0.15


def test_mind_neutral_birth_causal_credit_and_exact_zero_kl_bptt_ppo() -> None:
    mind = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=7), n_substrates=4, seed=7)
    assert not hasattr(mind, "gate_net")
    obs = build_obs_vector(
        np.zeros(32, dtype=np.float32),
        10.0,
        is_peer_msg=True,
        is_omi_msg=False,
        is_silence_beat=False,
        is_portal_omi=False,
        last_i_space=0.0,
        last_i_time=0.0,
        last_c_burn=0.0,
        last_sq=1.0,
    )
    a0 = mind.act(obs, deterministic=True, record_step=False)
    assert all(abs(p - 1.0 / 3.0) < 0.02 for p in a0.mode_probs)
    assert float(np.linalg.norm(a0.z_act)) < 1e-5

    rng = np.random.default_rng(7)
    for k in range(8):
        e = rng.standard_normal(32).astype(np.float32)
        e /= np.linalg.norm(e)
        o = build_obs_vector(
            e,
            12.0 + k,
            is_peer_msg=(k % 2 == 0),
            is_omi_msg=False,
            is_silence_beat=False,
            is_portal_omi=(k % 2 == 1),
            last_i_space=0.2,
            last_i_time=0.1,
            last_c_burn=0.05,
            last_sq=0.8,
        )
        mind.credit_last_step(0.35 if k % 2 == 0 else 0.1)
        mind.act(o, force_mode=MODE_EXPRESS if k % 2 == 0 else MODE_SILENCE, route_substrate=(k % 2 == 0))
        mind.assign_last_reward(-0.05)

    stats = mind.update_ppo(epochs=2)
    assert stats["approx_kl_epoch0"] < 1e-5
    assert stats["updates"] == 1
