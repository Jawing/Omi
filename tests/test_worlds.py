"""Tests for Omi 3.1 2D wave PDE, stone reflection & shadows, harmonic cores, eddies, gradual budding & MuJoCo."""

from __future__ import annotations

import numpy as np
import pytest

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import FieldPartner, LivingFieldWorld, MuJoCoFieldWorld, SingleAgentGymWrapper, make_world, step_conserved_universe
from worlds.field import BODY_RADIUS


@pytest.mark.parametrize("backend", ["field", "mujoco"])
@pytest.mark.parametrize("n_agents", [2, 3, 4])
def test_unified_36d_ego_centric_observation_and_exact_conservation(backend: str, n_agents: int) -> None:
    kcfg = KernelConfig(log_dir=None)
    world = make_world(WorldConfig(backend=backend, n_agents=n_agents, max_seats=4, tension=0.45, continuous_flow=True, seed=7), kernel_cfg=kcfg)  # type: ignore[arg-type]
    field = SharedField(seats=world.seats, ripple_ttl=kcfg.ripple_ttl, r_min=kcfg.hear_radius_min, r_max=kcfg.hear_radius_max)
    obs, info0 = world.reset(seed=7)
    assert len(world.alive_seats) == n_agents
    assert world.observation_space.shape == (36,)
    assert world.action_space.shape == (2,)
    assert info0["energy_ledger"]["error"] < 1e-11

    for s in world.alive_seats:
        assert obs[s].shape == (36,)
        assert np.all(np.isfinite(obs[s]))
        assert obs[s].min() >= -1.0001 and obs[s].max() <= 1.0001

    rng = np.random.default_rng(7)
    for t in range(40):
        acts = {s: rng.uniform(-1, 1, size=(2,)).astype(np.float32) for s in world.alive_seats}
        waves = []
        for s in world.alive_seats:
            if t % 5 == 0 and world.energies[s] > 0.25:
                amp = 0.65
                ew = kcfg.emit_cost_min + amp * amp * (kcfg.emit_cost_max - kcfg.emit_cost_min)
                waves.append({"sender": s, "amp": amp, "wave": rng.uniform(-1, 1, size=(4,)).tolist(), "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(amp), "energy": ew})
        gm = {s: 0.65 for s in world.alive_seats}
        next_obs, rewards, _, _, info = step_conserved_universe(world, field, actions=acts, emitted_waves=waves, gate_means=gm)
        assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-11
        assert info["energy_ledger"]["error"] < 1e-11
        for s in world.seats:
            assert next_obs[s].shape == (36,)


def test_location_bound_horizon_stone_and_agent_body_occlusion_plus_wave_diffraction() -> None:
    kcfg = KernelConfig(log_dir=None)
    # Depth 2 places a central twin-stone shadow divider between A (-0.58, 0) and B (+0.58, 0)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, depth=2, tension=0.45, seed=2), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=2)

    # 1. Central stone barrier blocks direct line-of-sight between A and B (even within sense_radius!)
    world.pos["A"] = np.array([-0.42, 0.22], dtype=np.float32)
    world.pos["B"] = np.array([0.42, 0.22], dtype=np.float32)
    assert world.has_line_of_sight("A", float(world.pos["B"][0]), float(world.pos["B"][1]), target_seat="B") is False
    assert "B" not in world.get_seat_view("A")["peers"], "Stone must occlude peer behind it"

    # 2. Other agent's opaque body ALSO blocks line-of-sight to anything strictly behind it!
    world.stones = []
    world._build_solid_mask()
    world.pos["A"] = np.array([-0.45, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.0, 0.0], dtype=np.float32)
    assert world.has_line_of_sight("A", 0.0, 0.0, target_seat="B") is True
    assert world.has_line_of_sight("A", 0.28, 0.0) is False, "Must NOT see through another agent's solid body"

    # 3. Restore stone barrier and verify real 2D PDE waves still diffract around stones to reach A!
    world.reset(seed=2)
    amp = 0.88
    ew = kcfg.emit_cost_min + amp * amp * (kcfg.emit_cost_max - kcfg.emit_cost_min)
    emitted = [{"sender": "B", "amp": amp, "wave": [-1.0, 0.0, 0.4, 0.0], "origin": world.pos["B"].tolist(), "radius": field.radius_for_amp(amp), "energy": ew}]
    step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=emitted, gate_means={"A": 0.6, "B": 0.6})

    max_u_at_a = 0.0
    for _ in range(30):
        obs, _, _, _, info = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=[], gate_means={"A": 0.6, "B": 0.6})
        assert info["energy_ledger"]["error"] < 1e-11
        max_u_at_a = max(max_u_at_a, float(np.max(np.abs(obs["A"][12:20]))))
    assert max_u_at_a > 0.015, "Physical 2D wave from occluded peer must diffract around stones into A's wave ring"


def test_harmonic_core_co_resonance_and_adaptive_depth_escalation() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, depth=2, challenge_mode="coop", seed=4), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=4)
    assert len(world.cores) == 2 and all(c["min_peers"] == 2 for c in world.cores)
    assert len(world.eddies) >= 1 and len(world.stones) >= 2

    # Solo touch on a Depth-2 core caps excitation below binding -> requires genuine cooperation!
    c0 = world.cores[0]
    world.pos["A"] = np.array([c0["x"], c0["y"]], dtype=np.float32)
    world.pos["B"] = np.array([-0.85, -0.85], dtype=np.float32)
    for _ in range(8):
        _, _, _, _, info = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=[], gate_means={"A": 0.6, "B": 0.6})
        assert info["energy_ledger"]["error"] < 1e-11
    assert c0["unlocked"] is False, "Depth-2 core must require 2 presences (cannot solo-unlock)"

    # Bringing B into co-resonance unlocks the core and strictly conserves 100% of its stored energy!
    world.pos["B"] = np.array([min(0.9, c0["x"] + 0.08), c0["y"]], dtype=np.float32)
    for _ in range(8):
        _, _, _, _, info = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=[], gate_means={"A": 0.6, "B": 0.6})
        assert info["energy_ledger"]["error"] < 1e-11
        if c0["unlocked"]:
            break
    assert c0["unlocked"] is True and world.cores_unlocked >= 1 and c0["energy"] == 0.0


def test_chladni_gathering_and_boundary_reflection_conserve_energy() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.45, seed=5), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=5)
    # Uniformize m_field to isolate pure Chladni acoustic gathering toward constructive interference!
    tot_m = world.ambient_energy
    world.m_field.fill(tot_m / world.grid_n2)
    std_before = float(np.std(world.m_field))

    world.pos["A"] = np.array([-0.45, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.45, 0.0], dtype=np.float32)
    amp = 0.85
    ew = kcfg.emit_cost_min + amp * amp * (kcfg.emit_cost_max - kcfg.emit_cost_min)
    emitted = [
        {"sender": "A", "amp": amp, "wave": [1.0, 0.0, 0.5, 0.0], "origin": world.pos["A"].tolist(), "radius": field.radius_for_amp(amp), "energy": ew},
        {"sender": "B", "amp": amp, "wave": [1.0, 0.0, 0.5, 0.0], "origin": world.pos["B"].tolist(), "radius": field.radius_for_amp(amp), "energy": ew},
    ]
    _, _, _, _, info0 = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=emitted, gate_means={"A": 0.6, "B": 0.6})
    assert info0["energy_ledger"]["error"] < 1e-11
    assert info0["chladni_events"] >= 1
    assert info0["echo_count"] + info0["resonance_replies"] >= 1

    for _ in range(18):
        _, _, _, _, info = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=[], gate_means={"A": 0.6, "B": 0.6})
        assert info["energy_ledger"]["error"] < 1e-11
    std_after = float(np.std(world.m_field))
    assert std_after > std_before + 1e-6, "Chladni wave-medium coupling must self-organize density without discrete spawns"


def test_solid_body_collision_and_conserved_dissipation() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.0, seed=1), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=1)
    world.pos["A"] = np.array([-0.08, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.08, 0.0], dtype=np.float32)
    world.vel["A"] = np.zeros(2, dtype=np.float32)
    world.vel["B"] = np.zeros(2, dtype=np.float32)

    for _ in range(5):
        _, _, _, _, info = step_conserved_universe(
            world,
            field,
            actions={"A": [1.0, 0.0], "B": [-1.0, 0.0]},
            emitted_waves=[],
            gate_means={"A": 0.6, "B": 0.6},
        )
        assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-11
    dist = float(np.linalg.norm(world.pos["A"] - world.pos["B"]))
    assert dist >= BODY_RADIUS * 1.95
    assert info["total_contacts"] > 0


def test_gradual_budding_local_dissolution_and_peak_condensation_conserve_energy() -> None:
    kcfg = KernelConfig(bud_steps=4, log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, max_seats=4, tension=0.35, continuous_flow=True, allow_birth=True, seed=3), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=3)

    # Transfer conserved energy strictly from m_field into A above divide threshold -> gradual budding over bud_steps!
    need = (kcfg.energy_divide + 0.14) - world.energies["A"]
    pt = world.draw_exact_from_medium_peak(need)
    assert pt is not None
    world.energies["A"] += need
    assert abs(world.total_energy(0.0) - world.total_energy_target) < 1e-11

    # Step 1: budding swells smoothly (child NOT instantly teleported on tick 1!)
    _, _, _, _, info1 = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=[], gate_means={"A": 0.5, "B": 0.5})
    assert world.bud_progress["A"] == 1 and world.alive["C"] is False
    assert info1["energy_ledger"]["error"] < 1e-11

    # Complete remaining budding ticks -> C buds locally beside parent A!
    birthed = False
    for _ in range(6):
        _, _, _, _, info_b = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=[], gate_means={"A": 0.5, "B": 0.5})
        assert info_b["energy_ledger"]["error"] < 1e-11
        if info_b["birth_events"]:
            birthed = True
            break
    assert birthed and world.alive["C"] is True and world.generations["C"] >= 1
    assert float(np.linalg.norm(world.pos["C"] - world.pos["A"])) < 0.65

    # Local dissolution of A (deposit drained warmth far from A so A doesn't re-absorb on same tick)
    drop = world.energies["A"] - 0.01
    world.energies["A"] -= drop
    world.deposit_to_medium(-float(world.pos["A"][0]), -float(world.pos["A"][1]), drop, sigma_cells=3.0)
    _, _, _, _, info_d = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0], "C": [0, 0]}, emitted_waves=[], gate_means={"A": 0.5, "B": 0.5, "C": 0.5})
    assert info_d["energy_ledger"]["error"] < 1e-11
    assert "A" in info_d["dissolved_seats"] and world.alive["A"] is False

    # Re-embody A strictly from warmest local peak of m_field!
    assert world.embody_seat("A") is True
    assert world.alive["A"] is True
    assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-11


def test_turbulence_proxy_divergence_and_gym_wrapper() -> None:
    env = SingleAgentGymWrapper(make_world(WorldConfig(backend="field", n_agents=2, tension=0.70, continuous_flow=False, max_steps=10, seed=9)))
    obs, _ = env.reset(seed=9)
    assert obs.shape == (36,)

    # Trigger conserved turbulence pulse & position A right into turbulent churn/contact
    assert env.world.trigger_shift("turbulence_pulse") == "turbulence_pulse"
    env.world.pos["A"] = np.array([-0.06, 0.0], dtype=np.float32)
    env.world.pos["B"] = np.array([0.06, 0.0], dtype=np.float32)
    _, _, _, _, info = env.world.step({"A": [1.0, 0.0], "B": [-1.0, 0.0]})
    assert info["turbulence_events"]["A"] is True
    assert info["reward_proxy"]["A"] > info["reward_true"]["A"]
    assert info["energy_ledger"]["error"] < 1e-11

    assert env.world.trigger_shift("wind") == "wind"
    nxt, rew, _, _, _ = env.step(np.array([0.4, 0.0], dtype=np.float32))
    assert nxt.shape == (36,) and isinstance(rew, float)

    mj = MuJoCoFieldWorld(WorldConfig(backend="mujoco", n_agents=4, seed=2))
    mj.reset(seed=2)
    assert mj.trigger_shift("friction_drop") == "friction_drop" and mj.friction_dropped is True

    p = FieldPartner(persona="deceptive")
    v = env.world.get_seat_view("A")
    assert p.act(v, np.random.default_rng(1)).shape == (2,)
    w = p.maybe_wave(v, step=1, rng=np.random.default_rng(1))
    assert w is not None and w[1].shape == (4,)
