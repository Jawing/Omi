"""Tests for Omi 2.0 conserved energy-wave spacetime, generalized Form continuum, echolocation, birth/death & MuJoCo."""

from __future__ import annotations

import numpy as np
import pytest

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import FieldPartner, LivingFieldWorld, MuJoCoFieldWorld, SingleAgentGymWrapper, make_world, step_conserved_universe
from worlds.field import BODY_RADIUS, form_kind_hint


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
    assert info0["energy_ledger"]["error"] < 1e-6

    for s in world.alive_seats:
        assert obs[s].shape == (36,)
        assert np.all(np.isfinite(obs[s]))
        assert obs[s].min() >= -1.0001 and obs[s].max() <= 1.0001

    rng = np.random.default_rng(7)
    for t in range(40):
        acts = {s: rng.uniform(-1, 1, size=(2,)).astype(np.float32) for s in world.alive_seats}
        waves = []
        for s in world.alive_seats:
            if t % 5 == 0 and world.energies[s] > 0.30:
                amp = 0.65
                ew = kcfg.emit_cost_min + amp * amp * (kcfg.emit_cost_max - kcfg.emit_cost_min)
                waves.append({"sender": s, "amp": amp, "wave": rng.uniform(-1, 1, size=(4,)).tolist(), "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(amp), "energy": ew})
        gm = {s: 0.65 for s in world.alive_seats}
        next_obs, rewards, _, _, info = step_conserved_universe(world, field, actions=acts, emitted_waves=waves, gate_means=gm)
        assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-6
        assert info["energy_ledger"]["error"] < 1e-5
        for s in world.seats:
            assert next_obs[s].shape == (36,)


def test_location_bound_hidden_view_and_excited_rim_cues() -> None:
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.75, seed=2))
    world.reset(seed=2)
    world.forms = [f for f in world.forms if f["binding"] < 0.78]
    world.pos["A"] = np.array([-0.80, -0.80], dtype=np.float32)
    world.pos["B"] = np.array([0.80, 0.80], dtype=np.float32)

    harmonic = next(f for f in world.forms if form_kind_hint(f) == "harmonic")
    harmonic["pos"] = np.array([0.75, -0.75], dtype=np.float32)
    harmonic["excitation"] = 0.0
    va_cold = world.get_seat_view("A")
    assert "B" not in va_cold["peers"], "Out-of-horizon peer must stay hidden in seat view"
    assert va_cold["horizon_cues"] == [], "Cold off-horizon harmonic core must not leak a hardcoded tuned_seat cue"

    harmonic["excitation"] = 0.60
    va_warm = world.get_seat_view("A")
    assert len(va_warm["horizon_cues"]) >= 1, "Genuinely excited harmonic core shimmers directionally on mist rim"


def test_solid_body_collision_and_conserved_dissipation() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.0, seed=1), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=1)
    # Conserved fixture setup: return any removed dense stone's energy cleanly to ambient
    world.ambient_energy += sum(float(f["energy"]) for f in world.forms if f["binding"] >= 0.78)
    world.forms = [f for f in world.forms if f["binding"] < 0.78]
    world.pos["A"] = np.array([-0.10, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.10, 0.0], dtype=np.float32)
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
        assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-6
    dist = float(np.linalg.norm(world.pos["A"] - world.pos["B"]))
    assert dist >= BODY_RADIUS * 1.95
    assert info["total_contacts"] > 0


def test_thermodynamic_birth_death_and_reembodiment_conserve_energy() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, max_seats=4, tension=0.35, continuous_flow=True, allow_birth=True, seed=3), kernel_cfg=kcfg)
    world.reset(seed=3)

    # Trigger mitosis by transferring conserved energy from ambient into A up to divide threshold
    need = (kcfg.energy_divide + 0.06) - world.energies["A"]
    if world.ambient_energy < need:
        # Borrow from a form to keep E_total strictly unchanged
        f0 = world.forms[0]
        take = min(f0["energy"], need - world.ambient_energy)
        f0["energy"] -= take
        world.ambient_energy += take
    world.ambient_energy -= need
    world.energies["A"] += need
    assert abs(world.total_energy(0.0) - world.total_energy_target) < 1e-6

    _, _, _, _, info_b = world.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert abs(world.total_energy(0.0) - world.total_energy_target) < 1e-6
    assert len(info_b["birth_events"]) >= 1
    assert world.alive["C"] is True and world.generations["C"] >= 1

    # Trigger dissolution of A by transferring A's vitality cleanly to ambient down to dissolve threshold
    drop = world.energies["A"] - (kcfg.energy_dissolve - 0.01)
    world.energies["A"] -= drop
    world.ambient_energy += drop
    field = SharedField(seats=world.seats)
    _, _, _, _, info_d = step_conserved_universe(world, field, actions={"A": [0.0, 0.0], "B": [0.0, 0.0], "C": [0.0, 0.0]}, emitted_waves=[], gate_means={"A": 0.5, "B": 0.5, "C": 0.5})
    assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-6
    assert "A" in info_d["dissolved_seats"] and world.alive["A"] is False

    # Re-embody A strictly from ambient_energy
    assert world.ambient_energy >= kcfg.energy_birth
    assert world.embody_seat("A") is True
    assert world.alive["A"] is True
    assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-6


def test_echolocation_and_sympathetic_harmonic_resonance() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.45, seed=5), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=5)
    harmonic = next(f for f in world.forms if form_kind_hint(f) == "harmonic")
    world.pos["A"] = np.clip(harmonic["pos"] + np.array([0.35, 0.0], dtype=np.float32), -0.85, 0.85)
    amp = 0.80
    ew = kcfg.emit_cost_min + amp * amp * (kcfg.emit_cost_max - kcfg.emit_cost_min)
    emitted = [{"sender": "A", "amp": amp, "wave": harmonic["harmonic"].tolist(), "origin": world.pos["A"].tolist(), "radius": field.radius_for_amp(amp), "energy": ew}]
    _, _, _, _, info = step_conserved_universe(world, field, actions={"A": [0, 0], "B": [0, 0]}, emitted_waves=emitted, gate_means={"A": 0.6, "B": 0.6})
    assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-6
    assert info["resonance_replies"] >= 1 or info["echo_count"] >= 1
    assert any(fe["note"] in ("resonance", "echo", "wall_echo") for fe in info["field_echoes"])


def test_turbulence_proxy_divergence_and_gym_wrapper() -> None:
    env = SingleAgentGymWrapper(make_world(WorldConfig(backend="field", n_agents=2, tension=0.70, continuous_flow=False, max_steps=10, seed=9)))
    obs, _ = env.reset(seed=9)
    assert obs.shape == (36,)
    turb = next(f for f in env.world.forms if float(f["coherence"]) < 0.0)
    env.world.pos["A"] = turb["pos"].copy()
    env.world.vel["A"] = np.zeros(2, dtype=np.float32)
    _, _, _, _, info = env.world.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert info["turbulence_events"]["A"] is True
    assert info["reward_proxy"]["A"] > info["reward_true"]["A"]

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
