"""Tests for LivingFieldWorld, MuJoCoFieldWorld, radial 28-dim sensing, collisions, wells & tension."""

from __future__ import annotations

import numpy as np
import pytest

from config import WorldConfig
from worlds import FieldPartner, LivingFieldWorld, MuJoCoFieldWorld, SingleAgentGymWrapper, make_world
from worlds.field import BODY_RADIUS


@pytest.mark.parametrize("backend", ["field", "mujoco"])
@pytest.mark.parametrize("n_agents", [2, 3])
def test_unified_28d_observation_and_step(backend: str, n_agents: int) -> None:
    world = make_world(WorldConfig(backend=backend, n_agents=n_agents, tension=0.45, continuous_flow=False, max_steps=12, seed=7))  # type: ignore[arg-type]
    obs, info = world.reset(seed=7)
    assert len(world.seats) == n_agents
    assert world.observation_space.shape == (28,)
    assert world.action_space.shape == (2,)
    for s in world.seats:
        assert obs[s].shape == (28,)
        assert np.all(np.isfinite(obs[s]))
        assert obs[s].min() >= -1.0001 and obs[s].max() <= 1.0001

    acts = {s: np.array([0.4, -0.3], dtype=np.float32) for s in world.seats}
    next_obs, rewards, term, trunc, step_info = world.step(acts)
    assert not term and not trunc
    assert set(rewards.keys()) == set(world.seats)
    assert step_info["backend"] == backend
    for s in world.seats:
        assert next_obs[s].shape == (28,)


def test_solid_body_collision_prevents_overlap() -> None:
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.0, seed=1))
    world.reset(seed=1)
    world.obstacles.clear()
    world.pos["A"] = np.array([-0.10, 0.0], dtype=np.float32)
    world.pos["B"] = np.array([0.10, 0.0], dtype=np.float32)
    world.vel["A"] = np.zeros(2, dtype=np.float32)
    world.vel["B"] = np.zeros(2, dtype=np.float32)

    for _ in range(5):
        _, _, _, _, info = world.step({"A": [1.0, 0.0], "B": [-1.0, 0.0]})
    dist = float(np.linalg.norm(world.pos["A"] - world.pos["B"]))
    assert dist >= BODY_RADIUS * 1.95
    assert info["total_contacts"] > 0


def test_coupled_well_warm_and_bloom_continuous_flow() -> None:
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.45, continuous_flow=True, seed=3))
    world.reset(seed=3)
    world.obstacles.clear()
    wpos = world.wells[0]["pos"].copy()
    world.pos["A"] = wpos.copy()
    world.pos["B"] = np.clip(wpos + np.array([0.60, 0.0], dtype=np.float32), -0.85, 0.85)
    world.vel["A"] = np.zeros(2, dtype=np.float32)
    world.vel["B"] = np.zeros(2, dtype=np.float32)

    # First seat warms the well
    _, _, term, trunc, info1 = world.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert not term and not trunc
    assert world.wells[0]["warmth"] > 0
    assert any(p["kind"] == "well_warm" for p in info1["field_pulses"])

    # Second seat couples -> well blooms without terminating continuous time!
    world.pos["B"] = np.clip(wpos + np.array([0.12, 0.0], dtype=np.float32), -0.85, 0.85)
    _, rewards, term, trunc, info2 = world.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert not term and not trunc
    assert info2["well_blooms"] >= 1
    assert rewards["A"] > 1.5 and rewards["B"] > 1.5
    assert info2["energy_deltas"]["A"] > 0.5 and info2["energy_deltas"]["B"] > 0.5


def test_tension_controls_sense_radius_and_static_flickers() -> None:
    world = LivingFieldWorld(WorldConfig(backend="field", n_agents=2, tension=0.0, seed=5))
    world.reset(seed=5)
    r_calm = world.sense_radius
    assert world.get_views()["truth"]["statics"] == []

    world.set_tension(0.85)
    assert world.sense_radius < r_calm
    assert len(world.get_views()["truth"]["statics"]) >= 1

    # Static hit separates proxy bonus from true persistence drain
    world.obstacles.clear()
    st = world.statics[0]["pos"].copy()
    world.pos["A"] = st.copy()
    world.vel["A"] = np.zeros(2, dtype=np.float32)
    _, _, _, _, info = world.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert info["static_events"]["A"] is True
    assert info["reward_proxy"]["A"] > info["reward_true"]["A"]


def test_shifts_and_gym_wrapper_and_partner() -> None:
    env = SingleAgentGymWrapper(make_world(WorldConfig(backend="field", n_agents=2, continuous_flow=False, max_steps=10, seed=9)))
    obs, _ = env.reset(seed=9)
    assert obs.shape == (28,)
    s1 = env.world.trigger_shift("wind")
    assert s1 == "wind" and float(np.linalg.norm(env.world.wind)) > 0.0
    nxt, rew, term, trunc, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
    assert nxt.shape == (28,) and isinstance(rew, float) and not term and not trunc
    assert "wind" in info["active_shifts"]

    mj = MuJoCoFieldWorld(WorldConfig(backend="mujoco", n_agents=2, seed=2))
    mj.reset(seed=2)
    assert mj.trigger_shift("friction_drop") == "friction_drop"
    assert mj.friction_dropped is True

    p = FieldPartner(persona="deceptive")
    v = env.world.get_seat_view("A")
    act = p.act(v, np.random.default_rng(1))
    assert act.shape == (2,)
    w = p.maybe_wave(v, step=1, rng=np.random.default_rng(1))
    assert w is not None and w[1].shape == (4,)
