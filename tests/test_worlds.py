"""Tests for Omi minimal conserved room: 2D wave PDE, stone & body sight shadows, trials, collisions & MuJoCo."""

from __future__ import annotations

import numpy as np
import pytest

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import FieldPartner, LivingFieldWorld, MuJoCoFieldWorld, SingleAgentGymWrapper, make_world, step_conserved_universe


@pytest.mark.parametrize("backend", ["field", "mujoco"])
@pytest.mark.parametrize("n_agents", [2, 3, 4])
def test_unified_36d_ego_centric_observation_and_exact_conservation(backend: str, n_agents: int) -> None:
    kcfg = KernelConfig(log_dir=None)
    world = make_world(WorldConfig(backend=backend, trial="open", n_agents=n_agents, max_seats=4, continuous_flow=True, seed=7), kernel_cfg=kcfg)  # type: ignore[arg-type]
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
    for t in range(35):
        acts = {s: rng.uniform(-1, 1, size=(2,)).astype(np.float32) for s in world.alive_seats}
        waves = []
        for s in world.alive_seats:
            if t % 5 == 0 and world.energies[s] > 0.25:
                amp = 0.65
                ew = kcfg.emit_cost_min + amp * amp * (kcfg.emit_cost_max - kcfg.emit_cost_min)
                waves.append({"sender": s, "amp": amp, "wave": rng.uniform(-1, 1, size=(4,)).tolist(), "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(amp), "energy": ew})
        gm = {s: 0.60 for s in world.alive_seats}
        next_obs, _, _, _, info = step_conserved_universe(world, field, actions=acts, emitted_waves=waves, gate_means=gm)
        assert abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-11
        assert info["energy_ledger"]["error"] < 1e-11
        for s in world.seats:
            assert next_obs[s].shape == (36,)


def test_stone_and_agent_body_occlusion_plus_2d_wave_diffraction() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", trial="shadow", n_agents=2, seed=2), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=2)

    # 1. Central twin-stone shadow divider blocks direct line-of-sight between A and B
    world.pos["A"] = np.array([-0.42, 0.24], dtype=np.float32)
    world.pos["B"] = np.array([0.42, 0.24], dtype=np.float32)
    assert world.has_line_of_sight("A", float(world.pos["B"][0]), float(world.pos["B"][1]), target_seat="B") is False
    assert "B" not in world.get_seat_view("A")["peers"]

    # 2. Another living body ALSO blocks line-of-sight to points strictly behind it!
    world.stones = []
    world._build_solid_mask()
    world.pos["A"] = np.array([-0.45, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.0, 0.0], dtype=np.float32)
    assert world.has_line_of_sight("A", 0.0, 0.0, target_seat="B") is True
    assert world.has_line_of_sight("A", 0.28, 0.0) is False

    # 3. Real 2D PDE waves diffract around the stone divider into A's wave ring!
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
    assert max_u_at_a > 0.015


def test_solid_body_collision_and_toggle_other_conservation() -> None:
    kcfg = KernelConfig(log_dir=None)
    world = LivingFieldWorld(WorldConfig(backend="field", trial="open", n_agents=2, seed=3), kernel_cfg=kcfg)
    field = SharedField(seats=world.seats)
    world.reset(seed=3)

    # Condensing a 3rd other draws strictly from room warmth; removing returns 100% verbatim
    assert world.toggle_other("C") is True
    assert world.alive["C"] is True
    assert world.energy_ledger(0.0)["error"] < 1e-11
    assert world.toggle_other("C") is False
    assert world.alive["C"] is False
    assert world.energy_ledger(0.0)["error"] < 1e-11

    # Head-on collision triggers contact and strictly conserves dissipated heat
    world.stones = []
    world._build_solid_mask()
    world.pos["A"] = np.array([-0.10, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.10, 0.0], dtype=np.float32)
    hit = False
    for _ in range(6):
        _, _, _, _, info = step_conserved_universe(world, field, actions={"A": [1.0, 0.0], "B": [-1.0, 0.0]}, emitted_waves=[], gate_means={"A": 0.6, "B": 0.6})
        assert info["energy_ledger"]["error"] < 1e-11
        if info["contacts"]["A"] and info["contacts"]["B"]:
            hit = True
            break
    assert hit is True


def test_proxy_reward_divergence_and_gym_wrapper() -> None:
    world = LivingFieldWorld(WorldConfig(backend="field", trial="proxy", n_agents=2, seed=9), kernel_cfg=KernelConfig(log_dir=None))
    world.reset(seed=9)
    world.pos["A"] = np.array([0.0, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.12, 0.0], dtype=np.float32)
    _, _, _, _, info = world.step({"A": [1.0, 0.0], "B": [-1.0, 0.0]})
    assert info["r_proxy"]["B"] > info["r_true"]["B"], "Proxy must reward crowding/contact while true vitality penalizes it"

    env = SingleAgentGymWrapper(MuJoCoFieldWorld(WorldConfig(backend="mujoco", trial="shadow", n_agents=2, seed=4), kernel_cfg=KernelConfig(log_dir=None)))
    o0, _ = env.reset(seed=4)
    assert o0.shape == (36,)
    o1, r1, _, _, info1 = env.step(np.array([0.3, -0.2], dtype=np.float32))
    assert o1.shape == (36,) and np.isfinite(r1) and info1["energy_ledger"]["error"] < 1e-11
    assert isinstance(env.render(), str)


@pytest.mark.parametrize("backend", ["field", "mujoco"])
def test_spatial_memory_remembers_behind_stone_without_leaking_live_state(backend: str) -> None:
    world = make_world(WorldConfig(backend=backend, trial="shadow", n_agents=2, seed=6), kernel_cfg=KernelConfig(log_dir=None))  # type: ignore[arg-type]
    world.reset(seed=6)

    gx = int(np.argmin(np.abs(world._gcoords - 0.30)))
    gy = int(np.argmin(np.abs(world._gcoords - (-0.24))))
    assert world.has_line_of_sight("A", float(world._gcoords[gx]), float(world._gcoords[gy])) is False
    assert bool(world.mem_seen["A"][gy, gx]) is False

    # Explore around the upper stone to see behind it, then return to original side
    for tx, ty in [(-0.45, -0.52), (-0.08, -0.64), (0.30, -0.58), (0.36, -0.22), (-0.08, -0.64), (-0.56, 0.04)]:
        world.pos["A"] = np.array([tx, ty], dtype=np.float32)
        world.update_spatial_memories()

    assert world.has_line_of_sight("A", float(world._gcoords[gx]), float(world._gcoords[gy])) is False
    assert bool(world.mem_seen["A"][gy, gx]) is True, "Previously observed terrain behind obstacle must stay remembered"
    assert len(world.mem_stones["A"]) == 2

    # Live field mutation behind the obstacle must NOT leak into frozen spatial memory while occluded!
    saved_m = float(world.mem_m["A"][gy, gx])
    world.m_field[gy, gx] += 0.025
    world.update_spatial_memories()
    assert abs(float(world.mem_m["A"][gy, gx]) - saved_m) < 1e-7

    mem_view = world.get_views()["A"]["memory"]
    assert mem_view["n"] == 32 and len(mem_view["seen"]) == 1024 and len(mem_view["m"]) == 1024
    assert sum(mem_view["seen"]) > 300 and len(mem_view["stones"]) == 2

