"""Tests for Omi v14 ContinuousTimeModel (3-component Log-Normal mixture, zero-init birth, zero-drift telescoping) & 4-mode OmiChatMind (0-KL PPO, 3-way Poisson hazards)."""

from __future__ import annotations

import math

import numpy as np
import torch

from config import ChatPhysicsConfig, RLConfig
from core.mind import (
    MODE_CONSOLIDATE,
    MODE_EXPRESS,
    MODE_REFLECT,
    MODE_SILENCE,
    OmiChatMind,
    build_policy_scalars,
)
from core.spacetime import ContinuousTimeModel, lognormal_survival_scalar, mixture_survival_scalar


def test_exact_birth_neutrality_3_component_mixture() -> None:
    st = ContinuousTimeModel(ctx_dim=64, num_modes=4, n_components=3)
    h = torch.randn(64)
    m_oh = torch.tensor([1.0, 0.0, 0.0, 0.0])

    est = st.evaluate_arrival(h, m_oh, dt_sec=120.0, i_space=0.0)
    assert abs(est.i_space) < 1e-6
    assert abs(est.i_time) < 1e-6
    assert abs(est.i_silence_log_ratio) < 1e-6
    assert abs(est.i_rel) < 1e-6
    assert abs(est.ci_omi_to_peer) < 1e-6
    assert abs(est.sq_survival - est.sp_survival) < 1e-6

    est_sil = st.evaluate_silence(h, m_oh, elapsed_sec=3600.0, prev_elapsed_sec=0.0)
    assert abs(est_sil.i_silence_log_ratio) < 1e-6
    assert abs(est_sil.i_rel) < 1e-6


def test_exact_zero_drift_telescoping_with_mid_gap_mixture_survival_updates() -> None:
    st = ContinuousTimeModel(ctx_dim=64, num_modes=4, n_components=3)
    h = torch.randn(64)
    m_oh = torch.tensor([0.0, 1.0, 0.0, 0.0])
    st.update_on_arrival(h, m_oh, dt_sec=86_400.0, steps=8)
    st.begin_interval(h, m_oh)

    ticks = [30.0, 120.0, 600.0, 1800.0, 3600.0]
    sil_sum = 0.0
    for tk in ticks:
        sil_sum += st.evaluate_silence(h, m_oh, tk, use_interval=True).i_time
        st.update_on_silence(h, m_oh, tk)
    arr = st.evaluate_arrival(h, m_oh, dt_sec=7200.0, use_interval=True)
    assert abs((sil_sum + arr.i_time) - arr.i_time_full) < 1e-4


def test_analytical_mixture_survival_and_symmetry_breaking() -> None:
    mu = math.log(259_200.0)
    sig = 0.5
    assert abs(lognormal_survival_scalar(259_200.0, mu, sig) - 0.5) < 1e-4
    # Bimodal mixture (50% fast 15s, 50% slow 3d): at 10m survival should sit right near 0.50!
    sq_mid = mixture_survival_scalar(600.0, (0.5, 0.5), (math.log(15.0), math.log(259_200.0)), (0.4, 0.4))
    assert 0.45 < sq_mid < 0.55

    # Verify hidden-branch symmetry breaking separates components after MLE steps
    st = ContinuousTimeModel(ctx_dim=32, num_modes=4, n_components=3, lr=1e-2)
    h_fast = torch.ones(32) / math.sqrt(32.0)
    h_slow = -h_fast
    m0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    for _ in range(6):
        st.update_on_arrival(h_fast, m0, dt_sec=10.0, steps=4)
        st.update_on_arrival(h_slow, m0, dt_sec=86_400.0, steps=4)
    pis, mus, _ = st.predict_mixture(h_slow, m0)
    assert float(mus.max().item() - mus.min().item()) > 1e-3
    assert abs(float(pis.sum().item()) - 1.0) < 1e-5


def test_mind_4_modes_neutral_birth_hazards_and_exact_zero_kl_ppo() -> None:
    mind = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=7), ctx_dim=64, seed=7)
    assert not hasattr(mind, "gate_net")
    assert not hasattr(mind, "sub_head")
    assert not hasattr(mind, "z_mean_head")
    h0 = np.zeros(64, dtype=np.float32)
    sc = build_policy_scalars(10.0, is_peer_msg=True)
    a0 = mind.act(h0, sc, deterministic=True, record_step=False)
    assert len(a0.mode_probs) == 4
    assert all(abs(p - 0.25) < 1e-4 for p in a0.mode_probs)
    assert abs(a0.value) < 1e-6

    le, lc, lr = mind.silence_hazard_rates(h0, sc)
    assert le > 0.0 and lc > 0.0 and lr > 0.0
    assert abs(le - lc) < 1e-6 and abs(lc - lr) < 1e-6

    rng = np.random.default_rng(7)
    modes_seq = [MODE_EXPRESS, MODE_SILENCE, MODE_CONSOLIDATE, MODE_REFLECT]
    for k in range(8):
        hk = rng.standard_normal(64).astype(np.float32)
        hk /= np.linalg.norm(hk)
        sck = build_policy_scalars(12.0 + k, is_peer_msg=(k % 2 == 0), last_i_space=0.2)
        mind.credit_last_step(0.3 if k % 2 == 0 else -0.05)
        mind.act(hk, sck, force_mode=modes_seq[k % 4])
        mind.assign_last_reward(-0.04)

    stats = mind.update_ppo(epochs=2)
    assert stats["approx_kl_epoch0"] < 1e-5
    assert stats["updates"] == 1
