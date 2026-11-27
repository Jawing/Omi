"""Tests for Omi 9.0 irreducible pure-physics worlds (1 unified Energy Well, adjacent Door Latch, honest intensity-scaled acoustic pulse & seamless outer-wall passage)."""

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
    assert world.size == (7 if depth == 1 else (8 if depth == 2 else (9 if depth <= 5 else 10)))
    assert world.observation_space.shape == (32,)
    assert world.action_space.shape == (2,)

    for s in world.seats:
        assert obs[s].shape == (32,)
        assert np.all(np.isfinite(obs[s]))
        assert obs[s].min() >= -1.0001 and obs[s].max() <= 1.0001

    rng = np.random.default_rng(7)
    for t in range(10):
        acts = {s: rng.uniform(-1, 1, size=(2,)).astype(np.float32) for s in world.seats}
        pings = [{"sender": "A", "tone": [0.8, -0.3], "origin": world.pos["A"].tolist()}] if t % 4 == 0 else []
        next_obs, rewards, term, trunc, info = step_room(world, field, actions=acts, emitted_pings=pings)
        assert "r_partner" not in info and "r_rival" not in info
        for s in world.seats:
            assert next_obs[s].shape == (32,)
            assert rewards[s] == 0.0, "Pure-physics world must emit 0.0 external reward"
        if term or trunc:
            break


def test_procedural_randomization_and_irreducible_two_form_world() -> None:
    """Zero 3-symbol shell game: Depth 1 has 1 Energy Well; Depth >= 2 has 1 Energy Well + 1 direct Door Latch."""
    w1 = ProceduralGridWorld(WorldConfig(backend="grid", depth=1, continuous_flow=False, seed=7))
    assert [nd.role for nd in w1.nodes] == ["well"]

    w3 = ProceduralGridWorld(WorldConfig(backend="grid", depth=3, continuous_flow=False))
    wall_sets = set()
    for sd in range(1, 20):
        w3.reset(seed=sd)
        wall_sets.add(tuple(w3.wall_list))
        assert [nd.role for nd in w3.nodes] == ["well", "latch"]
    assert len(wall_sets) >= 12


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_meaningful_chamber_partitioning_and_adjacent_door_latch(depth: int) -> None:
    """Every Depth >= 2 room must strictly split into 2 chambers when doors are closed, 1 when open, with physical Door Latch directly adjacent to a door in Seat A's chamber."""
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=depth, continuous_flow=False))
    topologies: set[str] = set()
    for sd in range(1, 21):
        w.reset(seed=sd)
        walls = set(w.wall_list)
        gates = set(w.gate_walls)
        assert len(gates) >= 1
        assert w.gates_closed is True
        comps_open = connected_components(w.size, walls)
        comps_closed = connected_components(w.size, walls | gates)
        assert len(comps_open) == 1, f"depth={depth} seed={sd}: open room must be 1 connected space"
        assert len(comps_closed) == 2, f"depth={depth} seed={sd}: closed doors must strictly partition into 2 chambers"
        latch = next(nd for nd in w.nodes if nd.role == "latch")
        c_a = next(c for c in comps_closed if w.layout.starts["A"] in c)
        assert latch.pos in c_a, f"depth={depth} seed={sd}: Door Latch must be reachable from Seat A's chamber"
        assert any(abs(latch.pos[0] - gx) + abs(latch.pos[1] - gy) == 1 for gx, gy in gates), (
            f"depth={depth} seed={sd}: physical Door Latch must sit directly adjacent to a hinged door!"
        )
        topologies.add(w.challenge_kind)
    assert len(topologies) >= 2


def test_embodied_push_siphon_vs_brace_and_conservation_clean_share() -> None:
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=1, continuous_flow=False, seed=42))
    busy = {nd.pos for nd in w.nodes} | {w.passage_pos}
    row_y = next(y for y in range(1, w.size - 1) if all((x, y) not in busy for x in (1, 2, 3)))

    # 1. Push + Siphon against UNBRACED target -> knocks target back 1 tile & siphons 12 vitality (9 gained, 3 heat loss)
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

    # 2. Push + Siphon against BRACED (still) target -> blocks knockback & halves siphon loss (-6 + -1 tick = -7)
    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([2.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    e_b1 = w.rules.energies["B"]
    _, _, _, _, info2 = w.step({"A": [1.0, 0.0], "B": [0.0, 0.0]})
    assert info2["braced"]["B"] is True
    assert w.tile["B"] == (2, row_y)
    loss_braced = e_b1 - w.rules.energies["B"]
    assert 6.5 < loss_braced < 7.5, f"Expected ~7.0 loss (-6 braced siphon -1 tick), got {loss_braced}"

    # 3. Mutual Stillness Share -> transfers vitality stronger -> weaker, never creates perpetual free energy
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
    latch = next(nd for nd in w.nodes if nd.role == "latch")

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

    assert soft_drain < deep_drain - 0.6, f"Deep call ({deep_drain}) must cost more breath than soft tap ({soft_drain})"
    assert deep_radius > soft_radius + 1.2, f"Deep call ({deep_radius}) must travel farther across walls than soft tap ({soft_radius})"
    # Verify NO fake echo calorie bonus when A matches B's exact tone at intensity 1.0
    e_a1 = w.rules.energies["A"]
    step_room(
        w,
        field,
        actions={"A": [0, 0], "B": [0, 0]},
        emitted_pings=[{"sender": "A", "tone": [0.95, 0.95], "intensity": 1.0, "origin": w.pos["A"].tolist()}],
    )
    echo_drain = e_a1 - w.rules.energies["A"]
    assert abs(echo_drain - deep_drain) < 0.05, "Echoing a peer tone must NOT grant fake calorie discounts"

    # 2. Direct Door Latch toggles hinged doors open
    closed_before = w.gates_closed
    w.pos_cont["B"] = np.array([latch.pos[0] + 0.5, latch.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("B")
    w.step({"A": [0, 0], "B": [0, 0]})
    assert w.gates_closed is (not closed_before)

    # 3. Unified Energy Well — Solitary Drain (standing directly ON Well alone for 3 ticks drains +14 total & drifts!)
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
    assert w.rules.passage_open is False, "Selfish solitary drain must NOT open the outer-wall passage"
    assert w.rules.energies["A"] > e_before_solo + 9.0

    # 4. Unified Energy Well — Mutual Resonance Bloom (+40 each, opens seamless outer-wall passage WITHOUT wiping room!)
    well.cooldown = 0
    old_pos_2 = well.pos
    w.pos_cont["A"] = np.array([well.pos[0] + 0.5, well.pos[1] + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([well.pos[0] + 0.5, well.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    _, _, term_bloom, _, info_bloom = w.step({"A": [0, 0], "B": [0, 0]})
    assert term_bloom is False, "Resonance Bloom must keep the space continuously alive"
    assert w.rules.blooms_completed == 1
    assert w.rules.passage_open is True
    assert well.pos != old_pos_2
    assert w.rules.energies["A"] > 80.0 and w.rules.energies["B"] > 80.0
    assert info_bloom["outcome"] is None

    # 5. Seamless Outer-Wall Passage advances ONLY when ALL awake seats gather together!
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
    """In continuous_flow mode, depleting one body puts it dormant without wiping the room, and an adjacent braced partner revives it."""
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=1, continuous_flow=True, seed=19))
    busy = {nd.pos for nd in w.nodes} | {w.passage_pos}
    row_y = next(y for y in range(1, w.size - 1) if all((x, y) not in busy for x in (1, 2)))
    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([2.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")

    w.rules.energies["A"] = 60.0
    w.rules.energies["B"] = 0.5
    _, _, term1, _, info1 = w.step({"A": [0.0, -1.0], "B": [0.0, 0.0]})
    assert term1 is False
    assert info1["ended"] is False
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


def test_mujoco_twin_exact_procedural_parity_and_gym_wrapper() -> None:
    g = ProceduralGridWorld(WorldConfig(backend="grid", depth=3, continuous_flow=False, seed=88))
    m = MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=3, continuous_flow=False, seed=88))
    assert g.size == m.size and g.wall_list == m.wall_list and g.gate_walls == m.gate_walls
    assert g.passage_pos == m.passage_pos and g.challenge_kind == m.challenge_kind
    assert [(nd.glyph_id, nd.role, nd.pos) for nd in g.nodes] == [(nd.glyph_id, nd.role, nd.pos) for nd in m.nodes]

    env = SingleAgentGymWrapper(MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=2, seed=12), kernel_cfg=KernelConfig(log_dir=None)))
    o0, _ = env.reset(seed=12)
    assert o0.shape == (32,)
    o1, r1, _, _, _ = env.step(np.array([0.8, 0.0], dtype=np.float32))
    assert o1.shape == (32,) and np.isfinite(r1)
    assert isinstance(env.render(), str)

