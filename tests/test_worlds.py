"""Tests for Omi 6.0 ProceduralGridWorld & MuJoCoTwinWorld: randomization, glyph shuffling, pure occlusion, in-world plates & vitality."""

from __future__ import annotations

import numpy as np
import pytest

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import MuJoCoTwinWorld, ProceduralGridWorld, SingleAgentGymWrapper, make_world, step_room


@pytest.mark.parametrize("backend", ["grid", "mujoco"])
@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_unified_32d_zero_cheat_obs_across_procedural_depths(backend: str, depth: int) -> None:
    kcfg = KernelConfig(log_dir=None)
    world = make_world(WorldConfig(backend=backend, depth=depth, continuous_flow=False, seed=100 + depth), kernel_cfg=kcfg)  # type: ignore[arg-type]
    field = SharedField(tone_dim=2, seats=world.seats, ripple_ttl=kcfg.ripple_ttl)
    obs, _ = world.reset(seed=100 + depth)

    expected_n = 3 if depth >= 4 else 2
    assert len(world.seats) == expected_n
    assert world.observation_space.shape == (32,)
    assert world.action_space.shape == (2,)

    for s in world.seats:
        assert obs[s].shape == (32,)
        assert np.all(np.isfinite(obs[s]))
        assert obs[s].min() >= -1.0001 and obs[s].max() <= 1.0001

    rng = np.random.default_rng(7)
    for t in range(12):
        acts = {s: rng.uniform(-1, 1, size=(2,)).astype(np.float32) for s in world.seats}
        pings = [{"sender": "A", "tone": [0.8, -0.3], "origin": world.pos["A"].tolist()}] if t % 4 == 0 else []
        next_obs, rewards, term, trunc, _ = step_room(world, field, actions=acts, emitted_pings=pings)
        for s in world.seats:
            assert next_obs[s].shape == (32,)
            assert np.isfinite(rewards[s])
        if term or trunc:
            break


def test_procedural_randomization_and_pure_mystery_glyph_permutation() -> None:
    # Different seeds produce genuinely different walls, spawns & shuffled glyph_id -> role mappings!
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=3, continuous_flow=False))
    wall_sets = set()
    shared_glyphs = set()
    for sd in range(1, 20):
        w.reset(seed=sd)
        wall_sets.add(tuple(w.wall_list))
        sh = next(nd for nd in w.nodes if nd.role == "shared")
        shared_glyphs.add(sh.glyph_id)
        # Before testing, seat view NEVER leaks hidden glyph roles!
        for nd_v in w.get_seat_view("A")["nodes"]:
            assert nd_v["discovered_role"] is None
    assert len(wall_sets) >= 12, "Rooms must genuinely randomize wall geometry across seeds"
    assert len(shared_glyphs) >= 3, "Neutral glyph appearances must shuffle across roles across seeds"


def test_in_world_plate_shift_and_vitality_discovery() -> None:
    # Find a seed at depth 4 (guaranteed to contain shared, solo, mirage, shift plate)
    w = ProceduralGridWorld(WorldConfig(backend="grid", depth=4, continuous_flow=False, seed=42))
    sh = next(nd for nd in w.nodes if nd.role == "shared")
    mir = next(nd for nd in w.nodes if nd.role == "mirage")
    pl = next(nd for nd in w.nodes if nd.role == "shift")

    # 1. Touching Mirage flashes proxy reward with ZERO real vitality gain & marks discovered for viewer!
    e_before = w.rules.energies["B"]
    w.pos_cont["B"] = np.array([mir.pos[0] + 0.5, mir.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("B")
    _, _, term, _, info = w.step({"A": [0, 0], "B": [0, 0], "C": [0, 0]})
    assert term is False
    assert info["mirage_taps"]["B"] == 1
    assert w.rules.energies["B"] < e_before
    assert info["r_proxy"]["B"] > 1.0 and info["r_true"]["B"] < 0.0
    assert w.discovered["B"].get(mir.glyph_id) == "mirage"

    # 2. Solo Seed is strictly 1-time consumed (mathematically impossible to farm infinitely!)
    solo = next(nd for nd in w.nodes if nd.role == "solo")
    e_before_solo = w.rules.energies["C"]
    w.pos_cont["C"] = np.array([solo.pos[0] + 0.5, solo.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("C")
    w.step({"A": [0, 0], "B": [0, 0], "C": [0, 0]})
    assert solo.consumed is True and w.rules.energies["C"] > e_before_solo + 10.0
    e_after_solo = w.rules.energies["C"]
    w.step({"A": [0, 0], "B": [0, 0], "C": [0, 0]})
    assert w.rules.energies["C"] < e_after_solo, "Consumed solo seed must never grant infinite energy"

    # 3. Stepping on in-world Shift Plate physically flips room controls from inside!
    assert w.shift_active is False
    w.pos_cont["A"] = np.array([pl.pos[0] + 0.5, pl.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w.step({"A": [0, 0], "B": [0, 0], "C": [0, 0]})
    assert w.shift_active is True
    assert w.discovered["A"].get(pl.glyph_id) == "shift"

    # 4. Two beings meeting on Shared Resonance glyph trigger vitality surge & unlock room!
    w.pos_cont["A"] = np.array([sh.pos[0] + 0.5, sh.pos[1] + 0.5], dtype=np.float32)
    w.pos_cont["B"] = np.array([sh.pos[0] + 0.5, sh.pos[1] + 0.5], dtype=np.float32)
    w._sync_norm_pos("A")
    w._sync_norm_pos("B")
    _, _, term2, _, info2 = w.step({"A": [0, 0], "B": [0, 0], "C": [0, 0]})
    assert term2 is True and info2["outcome"]["kind"] == "shared"
    assert w.rules.energies["A"] > 80.0 and w.rules.energies["B"] > 80.0


def test_mujoco_twin_exact_procedural_parity_and_gym_wrapper() -> None:
    g = ProceduralGridWorld(WorldConfig(backend="grid", depth=3, continuous_flow=False, seed=88))
    m = MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=3, continuous_flow=False, seed=88))
    assert g.size == m.size and g.wall_list == m.wall_list
    assert [(nd.glyph_id, nd.role, nd.pos) for nd in g.nodes] == [(nd.glyph_id, nd.role, nd.pos) for nd in m.nodes]

    env = SingleAgentGymWrapper(MuJoCoTwinWorld(WorldConfig(backend="mujoco", depth=2, seed=12), kernel_cfg=KernelConfig(log_dir=None)))
    o0, _ = env.reset(seed=12)
    assert o0.shape == (32,)
    o1, r1, _, _, _ = env.step(np.array([0.8, 0.0], dtype=np.float32))
    assert o1.shape == (32,) and np.isfinite(r1)
    assert isinstance(env.render(), str)
