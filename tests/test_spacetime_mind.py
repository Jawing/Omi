"""Tests for ContinuousTimeModel (3-component Log-Normal mixture) and 2-mode Semi-Markov OmiChatMind."""

from __future__ import annotations

import math

import numpy as np
import torch

from config import ChatPhysicsConfig, RLConfig
from core.mind import (
    MODE_EXPRESS,
    MODE_SILENCE,
    NUM_MODES,
    OmiChatMind,
    build_policy_scalars,
)
from core.spacetime import ContinuousTimeModel, lognormal_survival_scalar, mixture_survival_scalar


def test_exact_birth_neutrality_3_component_mixture() -> None:
    st = ContinuousTimeModel(ctx_dim=64, num_modes=NUM_MODES, n_components=3)
    h = torch.randn(64)
    m_oh = torch.tensor([1.0, 0.0])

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
    st = ContinuousTimeModel(ctx_dim=64, num_modes=NUM_MODES, n_components=3)
    h = torch.randn(64)
    m_oh = torch.tensor([0.0, 1.0])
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
    sq_mid = mixture_survival_scalar(600.0, (0.5, 0.5), (math.log(15.0), math.log(259_200.0)), (0.4, 0.4))
    assert 0.45 < sq_mid < 0.55

    st = ContinuousTimeModel(ctx_dim=32, num_modes=NUM_MODES, n_components=3, lr=1e-2)
    h_fast = torch.ones(32) / math.sqrt(32.0)
    h_slow = -h_fast
    m0 = torch.tensor([1.0, 0.0])
    for _ in range(6):
        st.update_on_arrival(h_fast, m0, dt_sec=10.0, steps=4)
        st.update_on_arrival(h_slow, m0, dt_sec=86_400.0, steps=4)
    pis, mus, _ = st.predict_mixture(h_slow, m0)
    assert float(mus.max().item() - mus.min().item()) > 1e-3
    assert abs(float(pis.sum().item()) - 1.0) < 1e-5


def test_mind_2_mode_symmetric_birth_peer_adaptive_hazard_and_semimarkov_ppo() -> None:
    mind = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=7), ctx_dim=64, seed=7)
    h0 = np.zeros(64, dtype=np.float32)
    sc = build_policy_scalars(10.0, is_peer_msg=True)
    a0 = mind.act(h0, sc, deterministic=True, record_step=False)
    assert len(a0.mode_probs) == 2
    assert abs(a0.mode_probs[MODE_SILENCE] - 0.5) < 1e-4
    assert abs(a0.mode_probs[MODE_EXPRESS] - 0.5) < 1e-4
    assert abs(a0.value) < 1e-6

    # Peer-adaptive hazard rate scales proportionally to peer baseline cadence
    r_fast = mind.silence_hazard_rate(h0, sc, base_rate_hz=0.2)
    r_slow = mind.silence_hazard_rate(h0, sc, base_rate_hz=0.002)
    assert abs(r_fast / r_slow - 100.0) < 1e-4

    # Semi-Markov differential TD exact tick-invariance (rho = 0)
    mind_ti = OmiChatMind(ChatPhysicsConfig(), RLConfig(seed=7, td_rho_per_sec=0.0), ctx_dim=64, seed=7)
    mind_ti.avg_j_rate = 0.02
    adv_fine, _ = mind_ti.compute_differential_returns(
        rewards=[-0.001] * 20, dts=[3.0] * 20, values=[0.5] * 20, dones=[False] * 20, next_val=0.5
    )
    adv_coarse, _ = mind_ti.compute_differential_returns(
        rewards=[-0.02], dts=[60.0], values=[0.5], dones=[False], next_val=0.5
    )
    assert abs(float(adv_fine[0].item()) - float(adv_coarse[0].item())) < 1e-5

    # Exact 0-KL PPO at epoch 0
    rng = np.random.default_rng(7)
    modes_seq = [MODE_EXPRESS, MODE_SILENCE]
    for k in range(8):
        hk = rng.standard_normal(64).astype(np.float32)
        hk /= np.linalg.norm(hk)
        sck = build_policy_scalars(12.0 + k, is_peer_msg=(k % 2 == 0), last_i_space=0.2)
        mind.credit_last_step(0.6 if k % 2 == 0 else -0.02, dt_sec=10.0)
        mind.act(hk, sck, dt_elapsed_sec=10.0, base_rate_hz=0.1, force_mode=modes_seq[k % 2])
        mind.assign_last_reward(-0.04)

    stats = mind.update_ppo(epochs=2)
    assert stats["approx_kl_epoch0"] < 1e-5
    assert stats["updates"] == 1
