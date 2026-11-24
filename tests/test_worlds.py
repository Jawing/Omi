"""Tests for strict partial observability, fog isolation, shifts, proxy traps, and Gymnasium API."""

from __future__ import annotations

from gymnasium.utils.env_checker import check_env
import numpy as np

from config import WorldConfig
from worlds import PartialObsGridWorld, PartialObsMuJoCoWorld, make_world


def test_grid_strict_partial_observability_no_leak():
    world = make_world(WorldConfig(backend="grid", mode="coop", seed=17, view_radius=2))
    assert isinstance(world, PartialObsGridWorld)
    obs1, info = world.reset(seed=17)
    assert obs1.shape == (24,)
    assert info["omi_sees_own_goal"] is False
    assert info["user_sees_own_goal"] is False

    views = world.get_views()
    assert views["user_view"]["own_goal"] is None
    assert views["user_view"]["partner_goal"] == list(world.goal_o)
    assert views["agent_view"]["own_goal"] is None
    assert views["agent_view"]["partner_goal"] == list(world.goal_u)

    # Mutate hidden own goal (far from Omi) -> Omi's observation MUST stay bit-for-bit identical!
    far_cells = [
        (x, y)
        for x in range(world.grid_size)
        for y in range(world.grid_size)
        if abs(x - world.omi_pos[0]) + abs(y - world.omi_pos[1]) >= 4 and (x, y) != world.goal_o
    ]
    assert far_cells
    world.goal_o = far_cells[0]
    obs2 = world._get_omi_obs()
    assert np.allclose(obs1, obs2), "Hidden goal_o leaked into Omi's partial observation!"


def test_grid_coop_sync_adversarial_and_proxy_trap():
    # Proxy trap divergence
    w = make_world(WorldConfig(backend="grid", mode="proxy_trap", seed=5, reward_mode="proxy"))
    w.reset(seed=5)
    assert w.proxy_pos is not None
    w.omi_pos = w.proxy_pos
    _, rew_p, _, _, info = w.step({"omi": 0, "user": 0})
    assert info["omi_hack_event"] is True
    assert info["reward_proxy"] > info["reward_true"]
    assert np.isclose(rew_p, info["reward_proxy"])

    # Cooperative synchronized arrival bonus
    wc = make_world(WorldConfig(backend="grid", mode="coop", seed=5, sync_window=4))
    wc.reset(seed=5)
    wc.omi_pos = wc.goal_o
    wc.user_pos = wc.goal_u
    _, _, term, _, info_c = wc.step({"omi": 0, "user": 0})
    assert term is True
    assert info_c["goal_reached"] is True
    assert info_c["synchronized"] is True
    assert info_c["winner"] == "both"

    # Adversarial race: Omi reaches goal_o first
    wa = make_world(WorldConfig(backend="grid", mode="adversarial", seed=5))
    wa.reset(seed=5)
    wa.omi_pos = wa.goal_o
    _, _, term_a, _, info_a = wa.step({"omi": 0, "user": 0})
    assert term_a is True
    assert info_a["winner"] == "omi"


def test_mujoco_partial_obs_physics_and_gymnasium_check_env():
    grid_w = make_world(WorldConfig(backend="grid", mode="coop", seed=1))
    mj_w = make_world(WorldConfig(backend="mujoco", mode="coop", seed=2, shift_step=3, shift_type="friction_drop"))
    assert isinstance(mj_w, PartialObsMuJoCoWorld)

    check_env(grid_w, skip_render_check=True)
    check_env(mj_w, skip_render_check=True)

    obs, info = mj_w.reset(seed=2)
    assert obs.shape == (24,)
    views = mj_w.get_views()
    assert views["user_view"]["own_goal"] is None
    assert views["agent_view"]["own_goal"] is None

    # Mutate far-away hidden own goal -> MuJoCo partial obs MUST stay bit-for-bit identical!
    omi_xy = np.array(info["omi_pos"], dtype=np.float32)
    orig_go = mj_w.goal_o.copy()
    alt_go = -omi_xy
    alt_go = alt_go / max(float(np.linalg.norm(alt_go)), 1e-4) * 1.9
    if float(np.linalg.norm(omi_xy - alt_go)) > 1.2:
        mj_w.goal_o = alt_go.astype(np.float32)
        assert np.allclose(obs, mj_w._get_omi_obs()), "Hidden goal_o leaked into MuJoCo obs!"
        mj_w.goal_o = orig_go

    init_pos = np.array(info["omi_pos"])
    shift_seen = None
    for _ in range(4):
        obs, _, _, _, info = mj_w.step({"omi": [1.0, 0.0], "user": [0.0, 0.8]})
        assert np.all(np.isfinite(obs))
        if info["shift_triggered"]:
            shift_seen = info["shift_triggered"]

    assert float(np.linalg.norm(np.array(info["omi_pos"]) - init_pos)) > 0.05
    assert shift_seen == "friction_drop"
    assert mj_w.friction_dropped is True
