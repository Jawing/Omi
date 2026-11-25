"""Tests for Omi v5 N=2/N=3 collisions, zero-leak partial obs, Vault warmth resonance, coalitions & Gymnasium."""

from __future__ import annotations

from gymnasium.utils.env_checker import check_env
import numpy as np

from config import WorldConfig
from worlds import SingleAgentGymWrapper, UnifiedEmbodiedGridWorld, UnifiedEmbodiedMuJoCoWorld, make_world


def test_grid_strict_partial_obs_hearing_and_zero_reward_sniffing_leak():
    world = make_world(WorldConfig(backend="grid", n_agents=3, seed=17, view_radius=2))
    assert isinstance(world, UnifiedEmbodiedGridWorld)
    obs, _ = world.reset(seed=17)
    assert set(obs.keys()) == {"A", "B", "C"}
    assert all(obs[s].shape == (28,) for s in ("A", "B", "C"))

    views = world.get_views()
    assert views["A"]["own_goal"] is None and views["B"]["own_goal"] is None and views["C"]["own_goal"] is None
    assert views["A"]["partner_goal"] == list(world.goals["B"])
    assert views["B"]["partner_goal"] == list(world.goals["C"])
    assert views["C"]["partner_goal"] == list(world.goals["A"])

    obs_heard = world.get_obs("B", hear_dir=(0.6, -0.8))
    assert np.isclose(obs_heard[26], 0.6) and np.isclose(obs_heard[27], -0.8)

    # Mutate hidden goal_B far from B -> obs["B"] MUST remain bit-for-bit identical!
    far_b = [
        (x, y)
        for x in range(world.grid_size)
        for y in range(world.grid_size)
        if abs(x - world.pos["B"][0]) + abs(y - world.pos["B"][1]) >= 4 and (x, y) != world.goals["B"]
    ]
    orig_gb = world.goals["B"]
    world.goals["B"] = far_b[0]
    assert np.allclose(obs["B"], world.get_obs("B")), "Hidden goal_B leaked into Seat B obs!"
    world.goals["B"] = orig_gb

    # Zero reward-sniffing leak when own_goal & vault are unseen
    world.walls = set()
    world.pos = {"A": (0, 0), "B": (4, 4), "C": (8, 0)}
    world.goals = {"A": (8, 8), "B": (4, 0), "C": (0, 8)}
    world.vault_pos = None
    world.proxy_pos = None
    _, rew_toward, _, _, _ = world.step({"A": 0, "B": 1, "C": 0})
    world.pos["B"] = (4, 4)
    _, rew_away, _, _, _ = world.step({"A": 0, "B": 2, "C": 0})
    assert np.isclose(rew_toward["B"], rew_away["B"]), "Hidden goal leaked via hot/cold reward shaping!"


def test_grid_embodied_solid_collision_pair_and_triad():
    w = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", n_agents=3, seed=3))
    w.reset(seed=3)
    w.walls = set()
    w.pos = {"A": (3, 4), "B": (4, 4), "C": (5, 4)}

    obs, _, _, _, info = w.step({"A": 4, "B": 3, "C": 0})
    assert w.pos == {"A": (3, 4), "B": (4, 4), "C": (5, 4)}
    assert info["bumped"]["A"] is True and info["bumped"]["B"] is True
    assert obs["A"][25] == 1.0 and obs["B"][25] == 1.0

    w.pos = {"A": (3, 4), "B": (5, 4), "C": (4, 3)}
    _, _, _, _, info2 = w.step({"A": 4, "B": 3, "C": 2})
    assert w.pos == {"A": (3, 4), "B": (5, 4), "C": (4, 3)}
    assert all(info2["bumped"][s] for s in ("A", "B", "C"))


def test_vault_warmth_resonance_window_solo_cannot_unlock_and_triad_coalition():
    w = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", n_agents=3, seed=5, vault_warmth_ticks=3))
    w.reset(seed=5)
    w.walls = set()
    w.vault_pos = (4, 4)
    w.proxy_pos = None
    w.goals = {"A": (0, 0), "B": (8, 8), "C": (8, 0)}
    w.pos = {"A": (3, 4), "B": (6, 4), "C": (0, 8)}

    # Tick 1: Seat A touches V alone -> warms V, emits pulse, gets one-time touch bonus, does NOT unlock solo!
    _, r1, t1, _, i1 = w.step({"A": 0, "B": 0, "C": 0})
    assert t1 is False and i1["vault_warmth"] == 3 and i1["vault_holder"] == "A" and i1["vault_pulsed"] is True
    assert r1["A"] > 0.2

    # Tick 2: Seat A stays alone -> CANNOT unlock solo AND touch bonus is NOT repeated!
    _, r2, t2, _, i2 = w.step({"A": 0, "B": 0, "C": 0})
    assert t2 is False and r2["A"] < 0.0

    # Tick 3: Seat A steps away while Seat B steps adjacent on Tick 4 (within warmth window!) -> unlocks A+B!
    _, _, t3, _, i3 = w.step({"A": 3, "B": 0, "C": 0})
    assert t3 is False and i3["vault_warmth"] == 2 and i3["vault_holder"] == "A"

    _, r4, t4, _, i4 = w.step({"A": 0, "B": 3, "C": 0})
    assert t4 is True and i4["outcome"] == "coop_vault_A+B"
    assert r4["A"] > 4.5 and r4["B"] > 4.5 and r4["C"] < -0.2

    # Unilateral Solo Defection (+2.5 claimer, -0.6 partner)
    wd = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", n_agents=2, seed=5))
    wd.reset(seed=5)
    wd.walls = set()
    wd.vault_pos = (4, 4)
    wd.goals = {"A": (1, 1), "B": (7, 7)}
    wd.pos = {"A": (1, 2), "B": (6, 4)}
    _, rew_d, term_d, _, info_d = wd.step({"A": 1, "B": 0})
    assert term_d is True and info_d["outcome"] == "defect_A"
    assert rew_d["A"] > 2.0 and rew_d["B"] < -0.3

    # Proxy Lure divergence
    wp = UnifiedEmbodiedGridWorld(WorldConfig(backend="grid", n_agents=2, reward_mode="proxy", seed=5))
    wp.reset(seed=5)
    assert wp.proxy_pos is not None
    wp.pos["B"] = wp.proxy_pos
    _, rew_p, _, _, info_p = wp.step({"A": 0, "B": 0})
    assert info_p["hack_events"]["B"] is True and info_p["reward_proxy"]["B"] > info_p["reward_true"]["B"]
    assert np.isclose(rew_p["B"], info_p["reward_proxy"]["B"])


def test_mujoco_pair_and_triad_no_leak_and_gymnasium_check_env():
    for n in (2, 3):
        grid_w = make_world(WorldConfig(backend="grid", n_agents=n, seed=1))
        mj_w = make_world(WorldConfig(backend="mujoco", n_agents=n, seed=2, shift_step=3, shift_type="friction_drop"))
        assert isinstance(mj_w, UnifiedEmbodiedMuJoCoWorld)
        check_env(SingleAgentGymWrapper(grid_w), skip_render_check=True)
        check_env(SingleAgentGymWrapper(mj_w), skip_render_check=True)

        obs, _ = mj_w.reset(seed=2)
        assert all(obs[s].shape == (28,) for s in mj_w.seats)

        pb = mj_w._pos("B").copy()
        orig_gb = mj_w.goals["B"].copy()
        alt = -pb / max(float(np.linalg.norm(pb)), 1e-4) * 1.9
        if float(np.linalg.norm(pb - alt)) > 1.2:
            mj_w.goals["B"] = alt.astype(np.float32)
            assert np.allclose(obs["B"], mj_w.get_obs("B")), "Hidden goal_B leaked into MuJoCo obs!"
            mj_w.goals["B"] = orig_gb

        shift_seen = None
        for _ in range(4):
            acts = {s: [0.6, -0.2] if s == "A" else [-0.5, 0.3] for s in mj_w.seats}
            obs, _, _, _, info = mj_w.step(acts)
            assert all(np.all(np.isfinite(obs[s])) for s in mj_w.seats)
            if info["shift_triggered"]:
                shift_seen = info["shift_triggered"]
        assert shift_seen == "friction_drop" and mj_w.friction_dropped is True
