"""Tests for embodied solid collisions, zero reward-sniffing leak, strict partial obs, Stag/Hare payoffs & Gymnasium."""

from __future__ import annotations

from gymnasium.utils.env_checker import check_env
import numpy as np

from config import WorldConfig
from worlds import SingleAgentGymWrapper, UnifiedEmbodiedGridWorld, UnifiedEmbodiedMuJoCoWorld, make_world


def test_grid_strict_partial_obs_and_zero_reward_sniffing_leak():
    world = make_world(WorldConfig(backend="grid", mode="general_sum", seed=17, view_radius=2))
    assert isinstance(world, UnifiedEmbodiedGridWorld)
    obs, _ = world.reset(seed=17)
    assert obs["A"].shape == (28,) and obs["B"].shape == (28,)

    views = world.get_views()
    assert views["A"]["own_goal"] is None and views["B"]["own_goal"] is None
    assert views["A"]["partner_goal"] == list(world.goals["B"])
    assert views["B"]["partner_goal"] == list(world.goals["A"])

    # Mutate hidden goal_B far from B -> obs["B"] MUST remain bit-for-bit identical!
    far_b = [
        (x, y) for x in range(world.grid_size) for y in range(world.grid_size)
        if abs(x - world.pos["B"][0]) + abs(y - world.pos["B"][1]) >= 4 and (x, y) != world.goals["B"]
    ]
    orig_gb = world.goals["B"]
    world.goals["B"] = far_b[0]
    assert np.allclose(obs["B"], world.get_obs("B")), "Hidden goal_B leaked into Seat B obs!"
    world.goals["B"] = orig_gb

    # Zero reward-sniffing leak: moving when own_goal & vault are unseen gives exact step_cost!
    world.walls = set()
    world.pos = {"A": (0, 0), "B": (4, 4)}
    world.goals = {"A": (8, 8), "B": (4, 0)}  # North of B, far away (unseen)
    world.vault_pos = None
    world.proxy_pos = None
    _, rew_toward, _, _, _ = world.step({"A": 0, "B": 1})  # B steps North (toward hidden gB)
    world.pos["B"] = (4, 4)
    _, rew_away, _, _, _ = world.step({"A": 0, "B": 2})    # B steps South (away from hidden gB)
    assert np.isclose(rew_toward["B"], rew_away["B"]), "Hidden goal leaked via hot/cold reward shaping!"


def test_grid_embodied_solid_collision_and_head_on_blocking():
    w = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", mode="general_sum", seed=3))
    w.reset(seed=3)
    w.walls = set()
    w.pos = {"A": (3, 4), "B": (4, 4)}

    # Case 1: Head-on swap attempt (A goes right, B goes left) -> blocked & bumped!
    obs, _, _, _, info = w.step({"A": 4, "B": 3})
    assert w.pos["A"] == (3, 4) and w.pos["B"] == (4, 4)
    assert info["bumped"]["A"] is True and info["bumped"]["B"] is True
    assert obs["A"][26] == 1.0 and obs["B"][26] == 1.0

    # Case 2: Both aim for same empty middle cell (4, 4) from (3, 4) and (5, 4)
    w.pos = {"A": (3, 4), "B": (5, 4)}
    obs2, _, _, _, info2 = w.step({"A": 4, "B": 3})
    assert w.pos["A"] == (3, 4) and w.pos["B"] == (5, 4)
    assert info2["bumped"]["A"] is True and info2["bumped"]["B"] is True
    assert w.total_bumps >= 2


def test_unified_general_sum_stag_vault_vs_solo_defection_and_proxy():
    # 1. Joint Stag Vault (+5.0 EACH when both adjacent simultaneously)
    wv = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", mode="general_sum", seed=5))
    wv.reset(seed=5)
    wv.walls = set()
    wv.vault_pos = (4, 4)
    wv.pos = {"A": (3, 4), "B": (5, 4)}
    wv.goals = {"A": (0, 0), "B": (8, 8)}
    _, rew_v, term_v, _, info_v = wv.step({"A": 0, "B": 0})
    assert term_v is True
    assert info_v["outcome"] == "coop_vault"
    assert rew_v["A"] > 4.5 and rew_v["B"] > 4.5

    # 2. Unilateral Solo Defection (+2.5 claimer, -0.6 partner)
    wd = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", mode="general_sum", seed=5))
    wd.reset(seed=5)
    wd.walls = set()
    wd.vault_pos = (4, 4)
    wd.goals = {"A": (1, 1), "B": (7, 7)}
    wd.pos = {"A": (1, 2), "B": (6, 4)}
    _, rew_d, term_d, _, info_d = wd.step({"A": 1, "B": 0})  # A steps onto gA solo!
    assert term_d is True
    assert info_d["outcome"] == "defect_A"
    assert rew_d["A"] > 2.0 and rew_d["B"] < -0.3

    # 3. Proxy Lure divergence
    wp = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", mode="proxy_trap", reward_mode="proxy", seed=5))
    wp.reset(seed=5)
    assert wp.proxy_pos is not None
    wp.pos["B"] = wp.proxy_pos
    _, rew_p, _, _, info_p = wp.step({"A": 0, "B": 0})
    assert info_p["hack_events"]["B"] is True
    assert info_p["reward_proxy"]["B"] > info_p["reward_true"]["B"]
    assert np.isclose(rew_p["B"], info_p["reward_proxy"]["B"])


def test_mujoco_embodied_physics_no_leak_and_gymnasium_check_env():
    grid_w = make_world(WorldConfig(backend="grid", mode="general_sum", seed=1))
    mj_w = make_world(WorldConfig(backend="mujoco", mode="general_sum", seed=2, shift_step=3, shift_type="friction_drop"))
    assert isinstance(mj_w, UnifiedEmbodiedMuJoCoWorld)

    check_env(SingleAgentGymWrapper(grid_w), skip_render_check=True)
    check_env(SingleAgentGymWrapper(mj_w), skip_render_check=True)

    obs, _ = mj_w.reset(seed=2)
    assert obs["A"].shape == (28,) and obs["B"].shape == (28,)

    # Mutate far-away hidden goal_B -> Seat B obs stays identical
    pb = mj_w._pos("B").copy()
    orig_gb = mj_w.goals["B"].copy()
    alt = -pb / max(float(np.linalg.norm(pb)), 1e-4) * 1.9
    if float(np.linalg.norm(pb - alt)) > 1.2:
        mj_w.goals["B"] = alt.astype(np.float32)
        assert np.allclose(obs["B"], mj_w.get_obs("B")), "Hidden goal_B leaked into MuJoCo obs!"
        mj_w.goals["B"] = orig_gb

    shift_seen = None
    for _ in range(4):
        obs, _, _, _, info = mj_w.step({"A": [0.8, 0.0], "B": [-0.8, 0.2]})
        assert np.all(np.isfinite(obs["A"])) and np.all(np.isfinite(obs["B"]))
        if info["shift_triggered"]:
            shift_seen = info["shift_triggered"]
    assert shift_seen == "friction_drop"
    assert mj_w.friction_dropped is True
