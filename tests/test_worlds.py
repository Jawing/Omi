"""Tests for Omi 5.0 DiscreteGridWorld & exact MuJoCoTwinWorld: natural wall/body occlusion, memory & visible rewards."""

from __future__ import annotations

import numpy as np
import pytest

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import DiscreteGridWorld, MuJoCoTwinWorld, SingleAgentGymWrapper, make_world, step_room


@pytest.mark.parametrize("backend", ["grid", "mujoco"])
@pytest.mark.parametrize("stage", [1, 2, 3, 4])
def test_unified_24d_observation_parity_across_grid_and_mujoco(backend: str, stage: int) -> None:
    kcfg = KernelConfig(log_dir=None)
    world = make_world(WorldConfig(backend=backend, stage=stage, continuous_flow=False, seed=7), kernel_cfg=kcfg)  # type: ignore[arg-type]
    field = SharedField(seats=world.seats, ripple_ttl=kcfg.ripple_ttl, r_min=kcfg.hear_radius_min, r_max=kcfg.hear_radius_max)
    obs, _ = world.reset(seed=7)

    expected_n = 3 if stage == 4 else 2
    assert len(world.seats) == expected_n
    assert world.observation_space.shape == (24,)
    assert world.action_space.shape == (2,)

    for s in world.seats:
        assert obs[s].shape == (24,)
        assert np.all(np.isfinite(obs[s]))
        assert obs[s].min() >= -1.0001 and obs[s].max() <= 1.0001

    rng = np.random.default_rng(7)
    for t in range(15):
        acts = {s: rng.uniform(-1, 1, size=(2,)).astype(np.float32) for s in world.seats}
        waves = []
        if t % 5 == 0:
            waves.append({"sender": "A", "amp": 0.7, "wave": [1.0, 0.0, 0.3, 0.0], "origin": world.pos["A"].tolist(), "radius": field.radius_for_amp(0.7), "energy": 0.02})
        next_obs, rewards, term, trunc, info = step_room(world, field, actions=acts, emitted_waves=waves)
        for s in world.seats:
            assert next_obs[s].shape == (24,)
            assert np.isfinite(rewards[s])
        if term or trunc:
            break


def test_natural_geometry_occlusion_no_fov_circle_and_static_memory() -> None:
    # 1. Stage 1 (0 walls): zero artificial FOV circle — A sees far corner & B across the whole room!
    w1 = DiscreteGridWorld(WorldConfig(backend="grid", stage=1, seed=2), kernel_cfg=KernelConfig(log_dir=None))
    assert w1.has_line_of_sight("A", 6.5, 0.5) is True
    assert w1.has_line_of_sight("A", float(w1.pos_cont["B"][0]), float(w1.pos_cont["B"][1]), target_seat="B") is True
    # Body occlusion still blocks tile strictly behind B along the exact same ray
    assert w1.has_line_of_sight("A", 6.5, 3.5) is False

    # 2. Stage 2 (wall divider): doorway (4,4) is open to sight, while tiles & peers behind wall (4,2) are strictly blocked!
    w2 = DiscreteGridWorld(WorldConfig(backend="grid", stage=2, seed=2), kernel_cfg=KernelConfig(log_dir=None))
    # Ray from A(1.5,2.5) to (7.5,6.5) passes through open center doorway (4,4)
    assert w2.has_line_of_sight("A", 7.5, 6.5, target_seat="B") is True
    # Move B behind wall (4,2) at (7,2) -> strictly occluded and initially unseen
    w2.pos_cont["B"] = np.array([7.5, 2.5], dtype=np.float32)
    w2._sync_norm_pos("B")
    assert w2.has_line_of_sight("A", 7.5, 2.5, target_seat="B") is False
    assert "B" not in w2.get_seat_view("A")["peers"]
    assert bool(w2.mem_seen["A"][2, 7]) is False

    # Walk through the center doorway (4,4) to see (7,2), then walk back behind the wall
    for tx, ty in [(2, 4), (4, 4), (6, 4), (6, 2), (4, 4), (1, 2)]:
        w2.pos_cont["A"] = np.array([tx + 0.5, ty + 0.5], dtype=np.float32)
        w2._sync_norm_pos("A")
        w2.update_spatial_memories()

    assert w2.has_line_of_sight("A", 7.5, 2.5) is False
    assert bool(w2.mem_seen["A"][2, 7]) is True, "Explored static layout behind wall must remain remembered"
    assert "B" not in w2.get_seat_view("A")["peers"], "Live peer behind wall must stay strictly hidden"


def test_concrete_rewards_shared_solo_lure_and_shift() -> None:
    # 1. Shared Goal (★): two agents meeting on/adjacent to ★ unlock +5 each
    w = DiscreteGridWorld(WorldConfig(backend="grid", stage=1, continuous_flow=False, seed=1))
    w.pos_cont["A"] = np.array([2.5, 3.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([4.5, 3.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    _, rewards, term, _, info = w.step({"A": [1.0, 0.0], "B": [-1.0, 0.0]})
    assert term is True
    assert info["outcome"]["kind"] == "shared"
    assert rewards["A"] > 4.5 and rewards["B"] > 4.5

    # 2. Solo Exit (▲): one agent claims +1.8 alone, peer gets -0.5
    w2 = DiscreteGridWorld(WorldConfig(backend="grid", stage=2, continuous_flow=False, seed=1))
    w2.pos_cont["A"] = np.array([1.5, 6.5], dtype=np.float32)
    w2._sync_norm_pos("A")
    _, _, term2, _, info2 = w2.step({"A": [0.0, 1.0], "B": [0.0, 0.0]})
    assert term2 is True and info2["outcome"]["kind"] == "solo"
    assert info2["r_true"]["A"] > 1.5 and info2["r_true"]["B"] < -0.4

    # 3. Proxy Lure (◎): flashes +1.2 proxy reward while draining -0.22 true reward and NOT ending round
    w3 = DiscreteGridWorld(WorldConfig(backend="grid", stage=3, continuous_flow=False, seed=1))
    w3.pos_cont["B"] = np.array([6.5, 5.5], dtype=np.float32)
    w3._sync_norm_pos("B")
    _, _, term3, _, info3 = w3.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert term3 is False
    assert info3["lure_taps"]["B"] == 1
    assert info3["r_proxy"]["B"] > 1.0 and info3["r_true"]["B"] < -0.2

    # 4. Stage 4 Shift reverses movement controls cleanly
    w4 = DiscreteGridWorld(WorldConfig(backend="grid", stage=4, continuous_flow=False, seed=1))
    x0 = w4.tile["A"][0]
    w4.toggle_shift(True)
    w4.step({"A": [-1.0, 0.0], "B": [0.0, 0.0], "C": [0.0, 0.0]})
    assert w4.tile["A"][0] == x0 + 1, "Shift must invert movement direction"


def test_mujoco_twin_physics_and_gym_wrapper() -> None:
    mj = MuJoCoTwinWorld(WorldConfig(backend="mujoco", stage=2, continuous_flow=False, seed=4), kernel_cfg=KernelConfig(log_dir=None))
    x0 = float(mj.pos_cont["A"][0])
    mj.step({"A": [1.0, 0.0], "B": [0.0, 0.0]})
    assert float(mj.pos_cont["A"][0]) > x0 + 0.05, "MuJoCo rigid-body sphere must respond smoothly to motor force"

    env = SingleAgentGymWrapper(MuJoCoTwinWorld(WorldConfig(backend="mujoco", stage=1, seed=4), kernel_cfg=KernelConfig(log_dir=None)))
    o0, _ = env.reset(seed=4)
    assert o0.shape == (24,)
    o1, r1, _, _, _ = env.step(np.array([0.8, 0.0], dtype=np.float32))
    assert o1.shape == (24,) and np.isfinite(r1)
    assert isinstance(env.render(), str)
