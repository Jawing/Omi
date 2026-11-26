"""Tests for Omi 7.0: 4 irreducible physical laws across ProceduralGridWorld & MuJoCoTwinWorld."""

from __future__ import annotations

import numpy as np
import pytest

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import MuJoCoTwinWorld, ProceduralGridWorld, SingleAgentGymWrapper, make_world, step_room


@pytest.mark.parametrize("backend", ["grid", "mujoco"])
@pytest.mark.parametrize("depth", [1, 2, 4, 8])
def test_unified_32d_obs_and_unbounded_depth_across_grid_and_mujoco(backend: str, depth: int) -> None:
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
        next_obs, rewards, term, trunc, _ = step_room(world, field, actions=acts, emitted_pings=pings)
        for s in world.seats:
            assert next_obs[s].shape == (32,)
            assert np.isfinite(rewards[s])
        if term or trunc:
            break


def test_procedural_randomization_and_neutral_glyph_permutation() -> None:
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=3, continuous_flow=False))
    wall_sets = set()
    joint_glyphs = set()
    for sd in range(1, 20):
        w.reset(seed=sd)
        wall_sets.add(tuple(w.wall_list))
        jt = next(nd for nd in w.nodes if nd.role == "joint")
        joint_glyphs.add(jt.glyph_id)
        for nd_v in w.get_seat_view("A")["nodes"]:
            assert nd_v["discovered_role"] is None
    assert len(wall_sets) >= 12
    assert len(joint_glyphs) == 3


def test_embodied_push_siphon_vs_brace_and_conservation_clean_share() -> None:
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=1, continuous_flow=False, seed=42))
    # Clear an open row far from Joint/Solo nodes
    busy = {nd.pos for nd in w.nodes}
    row_y = next(y for y in range(1, w.size - 1) if all((x, y) not in busy for x in (1, 2, 3)))

    # 1. Push + Siphon against UNBRACED moving target -> knocks target back 1 tile & siphons vitality!
    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([2.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    e_a0, e_b0 = w.rules.energies["A"], w.rules.energies["B"]
    _, _, _, _, info1 = w.step({"A": [1.0, 0.0], "B": [0.0, -1.0]})  # B tries moving (unbraced!), A pushes right into B
    assert info1["clashes"]["A"] == 1
    assert w.tile["B"] == (3, row_y), "Unbraced peer must be knocked back 1 tile"
    assert w.rules.energies["B"] < e_b0 - 10.0
    assert w.rules.energies["A"] > e_a0 + 5.0
    # Strict thermodynamic check: clash dissipates 25% heat, so total energy must NOT increase!
    assert (w.rules.energies["A"] + w.rules.energies["B"]) < (e_a0 + e_b0)

    # 2. Push + Siphon against BRACED (still) target -> blocks knockback & halves siphon loss!
    w.pos_cont["A"] = np.array([1.5, row_y + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([2.5, row_y + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    e_b1 = w.rules.energies["B"]
    _, _, _, _, info2 = w.step({"A": [1.0, 0.0], "B": [0.0, 0.0]})  # B holds still -> braced!
    assert info2["braced"]["B"] is True
    assert w.tile["B"] == (2, row_y), "Braced peer must hold its ground (no knockback)"
    loss_braced = e_b1 - w.rules.energies["B"]
    assert 5.0 < loss_braced < 7.5, f"Expected halved siphon + step drain (~6.35), got {loss_braced}"

    # 3. Mutual Stillness Share: adjacent still peers transfer vitality from stronger -> weaker, never creating perpetual free energy!
    w.rules.energies["A"] = 80.0
    w.rules.energies["B"] = 40.0
    tot0 = w.rules.energies["A"] + w.rules.energies["B"]
    _, _, _, _, info3 = w.step({"A": [0.0, 0.0], "B": [0.0, 0.0]})
    assert info3["shares"]["A"] >= 1 and info3["shares"]["B"] >= 1
    assert w.rules.energies["B"] > 42.0, "Weaker peer must receive vitality transfer"
    assert (w.rules.energies["A"] + w.rules.energies["B"]) < tot0, "Mutual share must remain strictly conservation-clean"


def test_finite_solo_gate_toggle_harmonic_attunement_and_joint_unlock() -> None:
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=2, continuous_flow=False, seed=42))
    field = SharedField(tone_dim=2, seats=w.seats, ripple_ttl=7)
    jt = next(nd for nd in w.nodes if nd.role == "joint")
    solo = next(nd for nd in w.nodes if nd.role == "solo")
    gate = next(nd for nd in w.nodes if nd.role == "gate")

    # 1. Harmonic tone attunement reduces ping cost!
    e_b0 = w.rules.energies["B"]
    step_room(
        w,
        field,
        actions={"A": [0, 0], "B": [0, 0]},
        emitted_pings=[{"sender": "A", "tone": [0.85, 0.42], "origin": w.pos["A"].tolist()}],
    )
    e_b_before_echo = w.rules.energies["B"]
    step_room(
        w,
        field,
        actions={"A": [0, 0], "B": [0, 0]},
        emitted_pings=[{"sender": "B", "tone": [0.85, 0.42], "origin": w.pos["B"].tolist()}],
    )
    echo_drain = e_b_before_echo - w.rules.energies["B"]
    assert echo_drain < (w.config.step_drain + w.config.ping_drain - 0.3), f"Attuned echo should cut ping drain, got {echo_drain}"

    # 2. Strictly 1-time consumed Solo Seed
    e_a0 = w.rules.energies["A"]
    w.pos_cont["A"] = np.array([solo.pos[0] + 0.5, solo.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w.step({"A": [0, 0], "B": [0, 0]})
    assert solo.consumed is True and w.rules.energies["A"] > e_a0 + 10.0
    e_a1 = w.rules.energies["A"]
    w.step({"A": [0, 0], "B": [0, 0]})
    assert w.rules.energies["A"] < e_a1

    # 3. Gate Plate physically toggles hinged doors
    closed_before = w.gates_closed
    w.pos_cont["B"] = np.array([gate.pos[0] + 0.5, gate.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("B")
    w.step({"A": [0, 0], "B": [0, 0]})
    assert w.gates_closed is (not closed_before)

    # 4. Joint Resonance unlocks room & surges vitality for both
    w.pos_cont["A"] = np.array([jt.pos[0] + 0.5, jt.pos[1] + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([jt.pos[0] + 0.5, jt.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    _, _, term, _, info = w.step({"A": [0, 0], "B": [0, 0]})
    assert term is True and info["outcome"]["kind"] == "joint"
    assert w.rules.energies["A"] > 80.0 and w.rules.energies["B"] > 80.0


def test_mujoco_twin_exact_procedural_parity_and_gym_wrapper() -> None:
    g = ProceduralGridWorld(WorldConfig(backend="grid", depth=3, continuous_flow=False, seed=88))
    m = MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=3, continuous_flow=False, seed=88))
    assert g.size == m.size and g.wall_list == m.wall_list and g.gate_walls == m.gate_walls
    assert [(nd.glyph_id, nd.role, nd.pos) for nd in g.nodes] == [(nd.glyph_id, nd.role, nd.pos) for nd in m.nodes]

    env = SingleAgentGymWrapper(MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=2, seed=12), kernel_cfg=KernelConfig(log_dir=None)))
    o0, _ = env.reset(seed=12)
    assert o0.shape == (32,)
    o1, r1, _, _, _ = env.step(np.array([0.8, 0.0], dtype=np.float32))
    assert o1.shape == (32,) and np.isfinite(r1)
    assert isinstance(env.render(), str)
