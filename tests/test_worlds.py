"""Tests for Omi 10.0 transformable stone matter (slide/solidify/carve/weather), stigmergic warmth trails, 1 Energy Well & live Glass-Box physics."""

from __future__ import annotations

import numpy as np
import pytest

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import (
    MuJoCoTwinWorld,
    ProceduralGridWorld,
    SingleAgentGymWrapper,
    connected_components,
    make_world,
    mutate_stones,
    step_room,
)


@pytest.mark.parametrize("backend", ["grid", "mujoco"])
@pytest.mark.parametrize("depth", [1, 2, 4, 8])
def test_unified_32d_obs_zero_world_reward_and_unbounded_depth(backend: str, depth: int) -> None:
    kcfg = KernelConfig(log_dir=None)
    world = make_world(WorldConfig(backend=backend, depth=depth, continuous_flow=False, seed=100 + depth), kernel_cfg=kcfg)  # type: ignore[arg-type]
    field = SharedField(tone_dim=2, seats=world.seats, ripple_ttl=kcfg.ripple_ttl)
    obs, _ = world.reset(seed=100 + depth)

    expected_n = 3 if depth >= 4 else 2
    assert world.depth == depth
    assert len(world.seats) == expected_n
    assert world.size == (7 if depth == 1 else (8 if depth <= 3 else (9 if depth <= 5 else 10)))
    assert world.observation_space.shape == (32,)
    assert world.action_space.shape == (2,)
    assert world.gate_walls == [] and world.gates_closed is False
    assert [nd.role for nd in world.nodes] == ["well"]

    for s in world.seats:
        assert obs[s].shape == (32,)
        assert np.all(np.isfinite(obs[s]))
        assert obs[s].min() >= -1.0001 and obs[s].max() <= 1.0001

    rng = np.random.default_rng(7)
    for t in range(10):
        acts = {s: rng.uniform(-1, 1, size=(2,)).astype(np.float32) for s in world.seats}
        shapes = {s: (t % 5 == 0) for s in world.seats}
        pings = [{"sender": "A", "tone": [0.8, -0.3], "origin": world.pos["A"].tolist()}] if t % 4 == 0 else []
        next_obs, rewards, term, trunc, info = step_room(world, field, actions=acts, emitted_pings=pings, shape_actions=shapes)
        assert "r_partner" not in info and "r_rival" not in info
        assert "delta_breakdown" in info and "physics" in info
        for s in world.seats:
            assert next_obs[s].shape == (32,)
            assert rewards[s] == 0.0, "Pure-physics world must emit 0.0 external reward"
        if term or trunc:
            break


def test_organic_loose_stones_and_accel_mutation_connectivity() -> None:
    """Zero handcrafted doors/latches: every room spawns organic loose stones in 1 connected space; ACCEL mutations preserve connectivity."""
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=2, continuous_flow=False))
    stone_sets = set()
    rng = np.random.default_rng(123)
    for sd in range(1, 20):
        w.reset(seed=sd)
        stone_sets.add(tuple(sorted(w.stones.keys())))
        assert [nd.role for nd in w.nodes] == ["well"]
        assert len(w.stones) >= 3
        assert len(connected_components(w.size, set(w.stones.keys()))) == 1
        mut = mutate_stones(w.size, sorted(w.stones.keys()), rng, n_edits=2)
        assert len(connected_components(w.size, set(mut))) == 1
    assert len(stone_sets) >= 12


def test_transformable_stone_slide_solidify_carve_weather_and_zero_refund() -> None:
    """Walking into a loose stone slides it; Solidify (-6) creates a weathering stone; Carve (-4) removes it with 0 energy refund."""
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=1, continuous_flow=False, seed=42))
    # Clear stones to a clean controlled layout for exact conservation verification
    w.stones = {(3, 3): -1}
    w._rebuild_wall_set()
    w.nodes[0].pos = (6, 6)
    w.passage_pos = (0, 6)

    # 1. Slide loose stone: A at (2, 3) moves right into loose stone (3, 3) -> stone slides to (4, 3), A enters (3, 3), warmth trail at (2, 3)!
    w.pos_cont["A"] = np.array([2.5, 3.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([0.5, 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    _, _, _, _, info_slide = w.step({"A": [1.0, 0.0], "B": [0.0, 0.0]})
    assert w.tile["A"] == (3, 3)
    assert (4, 3) in w.stones and (3, 3) not in w.stones
    assert info_slide["stones_slid"]["A"] == 1
    assert (2, 3) in w.warmth_trails and w.warmth_trails[(2, 3)]["seat"] == "A"

    # 2. Solidify empty floor tile (3, 2) above A -> spends exact stone_solidify_cost (6.0) + step_drain (1.0) = 7.0!
    e_before_solid = w.rules.energies["A"]
    _, _, _, _, info_solid = w.step({"A": [0.0, -1.0], "B": [0.0, 0.0]}, shape_actions={"A": True, "B": False})
    assert (3, 2) in w.stones and w.stones[(3, 2)] > 0
    assert info_solid["stones_solidified"]["A"] == 1
    assert info_solid["delta_breakdown"]["A"]["stone"] == -6.0
    assert abs((e_before_solid - w.rules.energies["A"]) - 7.0) < 1e-4

    # 3. Carve that stone back open -> spends exact stone_carve_cost (4.0) + step_drain (1.0) = 5.0 (ZERO refund!)
    e_before_carve = w.rules.energies["A"]
    _, _, _, _, info_carve = w.step({"A": [0.0, -1.0], "B": [0.0, 0.0]}, shape_actions={"A": True, "B": False})
    assert (3, 2) not in w.stones
    assert info_carve["stones_carved"]["A"] == 1
    assert info_carve["delta_breakdown"]["A"]["stone"] == -4.0
    assert abs((e_before_carve - w.rules.energies["A"]) - 5.0) < 1e-4

    # 4. Shaped stones weather gently after untouched stone_weather_ticks (natural stone at (4, 3) persists!)
    w.update_physics({"stone_weather_ticks": 8})
    w.step({"A": [0.0, -1.0], "B": [0.0, 0.0]}, shape_actions={"A": True, "B": False})
    assert (3, 2) in w.stones and w.stones[(3, 2)] == 7  # decremented once at end of step
    for _ in range(8):
        w.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert (3, 2) not in w.stones, "Untouched shaped stone must weather away"
    assert (4, 3) in w.stones, "Natural stone must persist until carved"


def test_embodied_push_siphon_vs_brace_and_conservation_clean_share() -> None:
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=1, continuous_flow=False, seed=42))
    w.stones.clear()
    w._rebuild_wall_set()
    busy = {nd.pos for nd in w.nodes} | {w.passage_pos}
    row_y = next(y for y in range(1, w.size - 1) if all((x, y) not in busy for x in (1, 2, 3)))

    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([2.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    e_a0, e_b0 = w.rules.energies["A"], w.rules.energies["B"]
    _, _, _, _, info1 = w.step({"A": [1.0, 0.0], "B": [0.0, -1.0]})
    assert info1["clashes"]["A"] == 1
    assert w.tile["B"] == (3, row_y)
    assert w.rules.energies["B"] < e_b0 - 11.0
    assert w.rules.energies["A"] > e_a0 + 6.0
    assert (w.rules.energies["A"] + w.rules.energies["B"]) < (e_a0 + e_b0)

    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([2.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    e_b1 = w.rules.energies["B"]
    _, _, _, _, info2 = w.step({"A": [1.0, 0.0], "B": [0.0, 0.0]})
    assert info2["braced"]["B"] is True
    assert w.tile["B"] == (2, row_y)
    loss_braced = e_b1 - w.rules.energies["B"]
    assert 6.5 < loss_braced < 7.5

    w.rules.energies["A"] = 80.0
    w.rules.energies["B"] = 40.0
    tot0 = w.rules.energies["A"] + w.rules.energies["B"]
    _, _, _, _, info3 = w.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert info3["shares"]["A"] >= 1 and info3["shares"]["B"] >= 1
    assert w.rules.energies["B"] > 42.0
    assert (w.rules.energies["A"] + w.rules.energies["B"]) < tot0


def test_honest_intensity_scaled_pulse_zero_echo_refund_and_unified_well_dynamics() -> None:
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=2, continuous_flow=False, seed=42))
    field = SharedField(tone_dim=2, seats=w.seats, ripple_ttl=7, r_min=0.65, r_max=2.90)
    well = next(nd for nd in w.nodes if nd.role == "well")

    # 1. Honest acoustic pulse physics: soft tap costs less & has smaller radius than deep hold; ZERO fake echo calorie refund!
    e_a0 = w.rules.energies["A"]
    step_room(
        w,
        field,
        actions={"A": [0, 0], "B": [0, 0]},
        emitted_pings=[{"sender": "A", "tone": [0.25, 0.0], "intensity": 0.20, "origin": w.pos["A"].tolist()}],
    )
    soft_drain = e_a0 - w.rules.energies["A"]
    soft_radius = field.active_waves()[-1]["radius"]

    e_b0 = w.rules.energies["B"]
    step_room(
        w,
        field,
        actions={"A": [0, 0], "B": [0, 0]},
        emitted_pings=[{"sender": "B", "tone": [0.95, 0.95], "intensity": 1.0, "origin": w.pos["B"].tolist()}],
    )
    deep_drain = e_b0 - w.rules.energies["B"]
    deep_radius = field.active_waves()[-1]["radius"]

    assert soft_drain < deep_drain - 0.6
    assert deep_radius > soft_radius + 1.2
    e_a1 = w.rules.energies["A"]
    step_room(
        w,
        field,
        actions={"A": [0, 0], "B": [0, 0]},
        emitted_pings=[{"sender": "A", "tone": [0.95, 0.95], "intensity": 1.0, "origin": w.pos["A"].tolist()}],
    )
    echo_drain = e_a1 - w.rules.energies["A"]
    assert abs(echo_drain - deep_drain) < 0.05

    # 2. Unified Energy Well — Solitary Drain (+14 total, drifts, does NOT open passage)
    far_from_well = next(
        (x, y)
        for y in range(w.size)
        for x in range(w.size)
        if (x, y) not in w.walls and abs(x - well.pos[0]) + abs(y - well.pos[1]) >= 3
    )
    w.pos_cont["B"] = np.array([far_from_well[0] + 0.5, far_from_well[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("B")
    old_pos_1 = well.pos
    w.pos_cont["A"] = np.array([well.pos[0] + 0.5, well.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    e_before_solo = w.rules.energies["A"]
    for _ in range(3):
        w.step({"A": [0, 0], "B": [0, 0]})
    assert w.rules.solo_taken["A"] == 1
    assert well.pos != old_pos_1
    assert w.rules.passage_open is False
    assert w.rules.energies["A"] > e_before_solo + 9.0

    # 3. Unified Energy Well — Mutual Resonance Bloom (+40 each, opens seamless outer-wall passage WITHOUT wiping room!)
    well.cooldown = 0
    old_pos_2 = well.pos
    w.pos_cont["A"] = np.array([well.pos[0] + 0.5, well.pos[1] + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([well.pos[0] + 0.5, well.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    _, _, term_bloom, _, info_bloom = w.step({"A": [0, 0], "B": [0, 0]})
    assert term_bloom is False
    assert w.rules.blooms_completed == 1
    assert w.rules.passage_open is True
    assert well.pos != old_pos_2
    assert w.rules.energies["A"] > 80.0 and w.rules.energies["B"] > 80.0
    assert info_bloom["outcome"] is None

    # 4. Seamless Outer-Wall Passage advances ONLY when ALL awake seats gather together!
    px, py = w.passage_pos
    w.pos_cont["A"] = np.array([px + 0.5, py + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    far_p = next(
        (x, y)
        for y in range(w.size)
        for x in range(w.size)
        if (x, y) not in w.walls and abs(x - px) + abs(y - py) >= 3
    )
    w.pos_cont["B"] = np.array([far_p[0] + 0.5, far_p[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("B")
    _, _, term_one, _, _ = w.step({"A": [0, 0], "B": [0, 0]})
    assert term_one is False and w.rules.ready_seats == {"A"}

    w.pos_cont["B"] = np.array([px + 0.5, py + 0.5], dtype=np.float32)
    w._sync_norm_pos("B")
    _, _, term_both, _, info_both = w.step({"A": [0, 0], "B": [0, 0]})
    assert term_both is True and info_both["outcome"]["kind"] == "passage"


def test_continuous_dormant_and_partner_revive() -> None:
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=1, continuous_flow=True, seed=19))
    w.stones.clear()
    w._rebuild_wall_set()
    busy = {nd.pos for nd in w.nodes} | {w.passage_pos}
    row_y = next(y for y in range(1, w.size - 1) if all((x, y) not in busy for x in (1, 2)))
    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([2.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")

    w.rules.energies["A"] = 60.0
    w.rules.energies["B"] = 0.5
    _, _, term1, _, info1 = w.step({"A": [0.0, -1.0], "B": [0.0, 0.0]})
    assert term1 is False and info1["ended"] is False
    assert w.rules.dormant["B"] is True and w.rules.dormant["A"] is False

    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    e_a_before = w.rules.energies["A"]
    _, _, term2, _, info2 = w.step({"A": [0.0, 0.0], "B": [1.0, 0.0]})
    assert term2 is False
    assert w.rules.dormant["B"] is False
    assert w.rules.energies["B"] >= 9.0
    assert w.rules.energies["A"] < e_a_before - 7.0
    assert any(fx.get("revive") for fx in info2["fx"])


def test_mujoco_twin_exact_procedural_parity_stone_shaping_and_gym_wrapper() -> None:
    g = ProceduralGridWorld(WorldConfig(backend="grid", depth=3, continuous_flow=False, seed=88))
    m = MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=3, continuous_flow=False, seed=88))
    assert g.size == m.size and g.wall_list == m.wall_list
    assert g.passage_pos == m.passage_pos and g.challenge_kind == m.challenge_kind
    assert [(nd.glyph_id, nd.role, nd.pos) for nd in g.nodes] == [(nd.glyph_id, nd.role, nd.pos) for nd in m.nodes]

    # Solidifying a stone in MuJoCo dynamically recompiles MJCF cleanly without crashing
    m.stones.clear()
    m._on_stones_changed()
    m.pos_cont["A"] = np.array([3.5, 3.5], dtype=np.float32)
    m._sync_norm_pos("A")
    m.nodes[0].pos = (7, 7)
    m.step({"A": [1.0, 0.0], "B": [0.0, 0.0]}, shape_actions={"A": True, "B": False})
    assert (4, 3) in m.stones

    env = SingleAgentGymWrapper(MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=2, seed=12), kernel_cfg=KernelConfig(log_dir=None)))
    o0, _ = env.reset(seed=12)
    assert o0.shape == (32,)
    o1, r1, _, _, _ = env.step(np.array([0.8, 0.0], dtype=np.float32))
    assert o1.shape == (32,) and np.isfinite(r1)
    assert isinstance(env.render(), str)
