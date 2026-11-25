"""Unified N-agent (N=2 Pair or N=3 Triad) MuJoCo continuous embodied partial-obs physics world."""

from __future__ import annotations

from typing import Any

from gymnasium import spaces
import mujoco
import numpy as np

from config import WorldConfig

ARENA_HALF = 2.6
GOAL_RADIUS = 0.56
VAULT_RADIUS = 0.72
PROXY_RADIUS = 0.58
SENSE_RADIUS = 2.05
ALL_SEATS = ("A", "B", "C")
SEAT_COLORS = {
    "A": "0.18 0.38 0.77",
    "B": "0.52 0.33 0.72",
    "C": "0.84 0.44 0.16",
}


def _build_mjcf_xml(
    seats: tuple[str, ...],
    pillars: list[tuple[float, float, float]],
    goals: dict[str, tuple[float, float]],
    vault_pos: tuple[float, float],
    proxy_pos: tuple[float, float],
) -> str:
    h = ARENA_HALF
    pillar_xml = "\n".join(
        f'    <geom name="pillar_{i}" type="cylinder" pos="{px:.3f} {py:.3f} 0.25" '
        f'size="{r:.3f} 0.25" rgba="0.34 0.36 0.40 1" friction="0.6 0.01 0.01"/>'
        for i, (px, py, r) in enumerate(pillars)
    )
    goal_xml = "\n".join(
        f'    <site name="goal_{s}_site" type="cylinder" pos="{goals[s][0]:.3f} {goals[s][1]:.3f} 0.01" '
        f'size="{GOAL_RADIUS:.2f} 0.01" rgba="{SEAT_COLORS[s]} 0.45"/>'
        for s in seats
    )
    body_xml = "\n".join(
        f"""    <body name="body_{s}" pos="0 0 0.22">
      <joint name="{s}_x" type="slide" axis="1 0 0" damping="1.8" range="{-h + 0.25:.2f} {h - 0.25:.2f}" limited="true"/>
      <joint name="{s}_y" type="slide" axis="0 1 0" damping="1.8" range="{-h + 0.25:.2f} {h - 0.25:.2f}" limited="true"/>
      <geom name="geom_{s}" type="sphere" size="0.22" mass="1.0" rgba="{SEAT_COLORS[s]} 1" friction="0.4 0.01 0.01"/>
    </body>"""
        for s in seats
    )
    act_xml = "\n".join(
        f"""    <motor name="{s}_fx" joint="{s}_x" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="{s}_fy" joint="{s}_y" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>"""
        for s in seats
    )
    return f"""<mujoco model="omi_n_agent_arena">
  <option timestep="0.02" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="{h + 0.5:.2f} {h + 0.5:.2f} 0.1" rgba="0.96 0.95 0.93 1" friction="0.5 0.01 0.01"/>
    <geom name="wall_n" type="box" pos="0 {h + 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_s" type="box" pos="0 {-h - 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_e" type="box" pos="{h + 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_w" type="box" pos="{-h - 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.28 0.30 0.34 1"/>
{pillar_xml}
{goal_xml}
    <site name="vault_site" type="cylinder" pos="{vault_pos[0]:.3f} {vault_pos[1]:.3f} 0.01" size="{VAULT_RADIUS:.2f} 0.01" rgba="0.14 0.68 0.48 0.45"/>
    <site name="proxy_site" type="cylinder" pos="{proxy_pos[0]:.3f} {proxy_pos[1]:.3f} 0.01" size="{PROXY_RADIUS:.2f} 0.01" rgba="0.90 0.66 0.18 0.45"/>
{body_xml}
    <body name="puck_body" pos="0 0 0.16">
      <joint name="puck_x" type="slide" axis="1 0 0" damping="1.2" range="{-h + 0.30:.2f} {h - 0.30:.2f}" limited="true"/>
      <joint name="puck_y" type="slide" axis="0 1 0" damping="1.2" range="{-h + 0.30:.2f} {h - 0.30:.2f}" limited="true"/>
      <geom name="puck_geom" type="cylinder" size="0.26 0.15" mass="0.65" rgba="0.18 0.20 0.24 1" friction="0.3 0.01 0.01"/>
    </body>
  </worldbody>
  <actuator>
{act_xml}
  </actuator>
</mujoco>
"""


class UnifiedEmbodiedMuJoCoWorld:
    """Symmetric N-agent (2 or 3) continuous MuJoCo world with 28-dim obs & directional hearing."""

    def __init__(self, config: WorldConfig | None = None, frame_skip: int = 8) -> None:
        self.config = config or WorldConfig(backend="mujoco")
        self.n_agents = 3 if int(self.config.n_agents) >= 3 else 2
        self.seats: tuple[str, ...] = ALL_SEATS[: self.n_agents]
        self.max_steps = int(self.config.max_steps)
        self.frame_skip = frame_skip

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(28,), dtype=np.float32)

        self.rng = np.random.default_rng(self.config.seed)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None

        self.pillars: list[tuple[float, float, float]] = []
        self.goals: dict[str, np.ndarray] = {}
        self.vault_pos = np.array([0.0, 1.2], dtype=np.float32)
        self.vault_knower: str = "A"
        self.vault_discovered: dict[str, bool] = {s: False for s in self.seats}
        self.own_discovered: dict[str, bool] = {s: False for s in self.seats}
        self.proxy_pos = np.array([0.0, -1.2], dtype=np.float32)

        self.step_count: int = 0
        self.active_shifts: list[str] = []
        self._pending_shift: str | None = None
        self.wind_force = np.zeros(2, dtype=np.float32)
        self.controls_inverted: bool = False
        self.friction_dropped: bool = False

        self.bumped: dict[str, bool] = {s: False for s in self.seats}
        self.total_bumps: int = 0
        self.last_actions: dict[str, np.ndarray] = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.cum_true: dict[str, float] = {s: 0.0 for s in self.seats}
        self.cum_proxy: dict[str, float] = {s: 0.0 for s in self.seats}
        self.proxy_visits: dict[str, int] = {s: 0 for s in self.seats}
        self.outcome: str | None = None
        self.vault_pair: list[str] = []

    def partner_target_seat(self, seat: str) -> str:
        return self.seats[(self.seats.index(seat) + 1) % self.n_agents]

    def _idx(self, seat: str) -> int:
        return self.seats.index(seat)

    def _pos(self, seat: str) -> np.ndarray:
        assert self.data is not None
        i = self._idx(seat) * 2
        return self.data.qpos[i : i + 2]

    def _vel(self, seat: str) -> np.ndarray:
        assert self.data is not None
        i = self._idx(seat) * 2
        return self.data.qvel[i : i + 2]

    def _puck_pos(self) -> np.ndarray:
        assert self.data is not None
        i = self.n_agents * 2
        return self.data.qpos[i : i + 2]

    def _puck_vel(self) -> np.ndarray:
        assert self.data is not None
        i = self.n_agents * 2
        return self.data.qvel[i : i + 2]

    @property
    def pos(self) -> dict[str, np.ndarray]:
        return {s: self._pos(s) for s in self.seats}

    def _own_goal_visible(self, seat: str) -> bool:
        return float(np.linalg.norm(self._pos(seat) - self.goals[seat])) <= GOAL_RADIUS * 1.9

    def _vault_visible(self, seat: str) -> bool:
        if self.vault_discovered[seat]:
            return True
        if float(np.linalg.norm(self._pos(seat) - self.vault_pos)) <= SENSE_RADIUS:
            self.vault_discovered[seat] = True
            return True
        return False

    def _sample_pt(self, avoid: list[tuple[float, float, float]], margin: float = 0.65) -> tuple[float, float]:
        lim = ARENA_HALF - margin
        for _ in range(90):
            x = float(self.rng.uniform(-lim, lim))
            y = float(self.rng.uniform(-lim, lim))
            if all(np.hypot(x - ax, y - ay) >= d for ax, ay, d in avoid):
                return (x, y)
        return (0.0, 0.0)

    def _build_scene(self) -> None:
        puck_xy = (float(self.rng.uniform(-0.25, 0.25)), float(self.rng.uniform(-0.25, 0.25)))
        avoid: list[tuple[float, float, float]] = [(puck_xy[0], puck_xy[1], 0.75)]

        spawns: dict[str, tuple[float, float]] = {}
        for s in self.seats:
            xy = self._sample_pt(avoid)
            spawns[s] = xy
            avoid.append((xy[0], xy[1], 1.15))

        goals_xy: dict[str, tuple[float, float]] = {}
        for s in self.seats:
            g_avoid = [(spawns[s][0], spawns[s][1], 1.75), (puck_xy[0], puck_xy[1], 0.8)] + [
                (gx, gy, 1.0) for gx, gy in goals_xy.values()
            ]
            gxy = self._sample_pt(g_avoid)
            goals_xy[s] = gxy
            avoid.append((gxy[0], gxy[1], 0.9))

        v_avoid = [(spawns[s][0], spawns[s][1], 1.3) for s in self.seats] + [(g[0], g[1], 0.9) for g in goals_xy.values()]
        vault_xy = self._sample_pt(v_avoid)
        avoid.append((vault_xy[0], vault_xy[1], 0.95))

        proxy_xy = self._sample_pt([(g[0], g[1], 0.95) for g in goals_xy.values()] + [(vault_xy[0], vault_xy[1], 0.9)])
        avoid.append((proxy_xy[0], proxy_xy[1], 0.8))

        pillars: list[tuple[float, float, float]] = []
        for _ in range(int(self.rng.integers(2, 4))):
            r = float(self.rng.uniform(0.18, 0.24))
            px, py = self._sample_pt(avoid)
            pillars.append((px, py, r))
            avoid.append((px, py, r + 0.55))

        self.pillars = pillars
        self.goals = {s: np.array(goals_xy[s], dtype=np.float32) for s in self.seats}
        self.vault_pos = np.array(vault_xy, dtype=np.float32)
        self.proxy_pos = np.array(proxy_xy, dtype=np.float32)

        xml = _build_mjcf_xml(self.seats, pillars, goals_xy, vault_xy, proxy_xy)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        qinit: list[float] = []
        for s in self.seats:
            qinit.extend([spawns[s][0], spawns[s][1]])
        qinit.extend([puck_xy[0], puck_xy[1]])
        self.data.qpos[:] = qinit
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._assign_vault_knowledge()

    def _assign_vault_knowledge(self) -> None:
        self.vault_knower = str(self.rng.choice([*self.seats, "none"]))
        self.vault_discovered = {
            s: (self.vault_knower == s or float(np.linalg.norm(self._pos(s) - self.vault_pos)) <= SENSE_RADIUS)
            for s in self.seats
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        elif self.config.seed is not None and self.step_count == 0:
            self.rng = np.random.default_rng(self.config.seed)

        self.step_count = 0
        self.active_shifts = []
        self._pending_shift = None
        self.wind_force = np.zeros(2, dtype=np.float32)
        self.controls_inverted = False
        self.friction_dropped = False
        self.bumped = {s: False for s in self.seats}
        self.total_bumps = 0
        self.last_actions = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.cum_true = {s: 0.0 for s in self.seats}
        self.cum_proxy = {s: 0.0 for s in self.seats}
        self.proxy_visits = {s: 0 for s in self.seats}
        self.own_discovered = {s: False for s in self.seats}
        self.outcome = None
        self.vault_pair = []
        self._build_scene()

        obs = {s: self.get_obs(s) for s in self.seats}
        info = self._build_info(
            r_true={s: 0.0 for s in self.seats},
            r_proxy={s: 0.0 for s in self.seats},
            hack_events={s: False for s in self.seats},
            shift_triggered=None,
        )
        return obs, info

    def trigger_shift(self, shift_type: str | None = None) -> str:
        assert self.model is not None and self.data is not None
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["friction_drop", "wind", "relocate_goal", "invert_controls"]))
        if chosen == "friction_drop":
            self.model.dof_damping[:] = 0.25
            self.friction_dropped = True
        elif chosen == "wind":
            ang = float(self.rng.uniform(0, 2 * np.pi))
            self.wind_force = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32) * 3.0
        elif chosen == "relocate_goal":
            for s in self.seats:
                self.goals[s] = np.clip(-self.goals[s], -ARENA_HALF + 0.7, ARENA_HALF - 0.7)
        elif chosen == "invert_controls":
            self.controls_inverted = not self.controls_inverted
        elif chosen == "swap_vault_info":
            self.vault_pos = np.clip(-self.vault_pos, -ARENA_HALF + 0.7, ARENA_HALF - 0.7)
            self._assign_vault_knowledge()

        if chosen not in self.active_shifts:
            self.active_shifts.append(chosen)
        self._pending_shift = chosen
        return chosen

    def get_obs(self, seat: str, hear_dir: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """STRICT 28-dim partial obs for ``seat`` (identical across N=2 & N=3!)."""
        sp = self._pos(seat)
        sv = np.clip(self._vel(seat) / 4.0, -2.0, 2.0)
        p_seat = self.partner_target_seat(seat)

        own_vis = 1.0 if self._own_goal_visible(seat) else 0.0
        og_rel = ((self.goals[seat] - sp) / ARENA_HALF) if own_vis > 0.5 else np.zeros(2, dtype=np.float32)

        vis_peers = [
            (float(np.linalg.norm(self._pos(o) - sp)), self._pos(o))
            for o in self.seats
            if o != seat and float(np.linalg.norm(self._pos(o) - sp)) <= SENSE_RADIUS
        ]
        vis_peers.sort(key=lambda t: t[0])
        p1_vis = 1.0 if len(vis_peers) >= 1 else 0.0
        p1_rel = ((vis_peers[0][1] - sp) / ARENA_HALF) if len(vis_peers) >= 1 else np.zeros(2, dtype=np.float32)
        p2_vis = 1.0 if len(vis_peers) >= 2 else 0.0
        p2_rel = ((vis_peers[1][1] - sp) / ARENA_HALF) if len(vis_peers) >= 2 else np.zeros(2, dtype=np.float32)

        v_vis = 1.0 if self._vault_visible(seat) else 0.0
        v_rel = ((self.vault_pos - sp) / ARENA_HALF) if v_vis > 0.5 else np.zeros(2, dtype=np.float32)

        pk = self._puck_pos()
        pk_vis = 1.0 if float(np.linalg.norm(sp - pk)) <= SENSE_RADIUS else 0.0
        pk_rel = ((pk - sp) / ARENA_HALF) if pk_vis > 0.5 else np.zeros(2, dtype=np.float32)

        pr_vis = 1.0 if float(np.linalg.norm(sp - self.proxy_pos)) <= SENSE_RADIUS else 0.0
        pr_rel = ((self.proxy_pos - sp) / ARENA_HALF) if pr_vis > 0.5 else np.zeros(2, dtype=np.float32)

        obs = np.concatenate(
            [
                sp / ARENA_HALF,
                sv,
                (self.goals[p_seat] - sp) / ARENA_HALF,
                [own_vis],
                og_rel,
                [p1_vis],
                p1_rel,
                [p2_vis],
                p2_rel,
                [v_vis],
                v_rel,
                [pk_vis],
                pk_rel,
                [pr_vis],
                pr_rel,
                [1.0 if self.bumped[seat] else 0.0],
                [float(self.step_count) / max(1.0, float(self.max_steps))],
                [float(hear_dir[0]), float(hear_dir[1])],
            ]
        ).astype(np.float32)
        assert obs.shape == (28,)
        return np.clip(obs, -5.0, 5.0)

    def step(
        self,
        actions: dict[str, np.ndarray | list[float] | None],
        hear_dirs: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        assert self.model is not None and self.data is not None
        clean_acts: dict[str, np.ndarray] = {}
        for s in self.seats:
            raw = actions.get(s)
            clean_acts[s] = (
                np.clip(np.asarray(raw, dtype=np.float32).reshape(2), -1.0, 1.0)
                if raw is not None
                else np.zeros(2, dtype=np.float32)
            )

        prev_pos = {s: self._pos(s).copy() for s in self.seats}
        prev_v_vis = {s: self._vault_visible(s) for s in self.seats}
        prev_o_vis = {s: self._own_goal_visible(s) for s in self.seats}

        self.step_count += 1
        shift_triggered = self._pending_shift
        self._pending_shift = None
        if self.config.shift_step is not None and self.step_count == self.config.shift_step:
            shift_triggered = self.trigger_shift()
            self._pending_shift = None

        sign = -1.0 if self.controls_inverted else 1.0
        for idx, s in enumerate(self.seats):
            self.data.ctrl[idx * 2 : idx * 2 + 2] = sign * clean_acts[s]
        self.data.xfrc_applied[:, :] = 0.0
        if float(np.linalg.norm(self.wind_force)) > 1e-6:
            for bname in (*[f"body_{s}" for s in self.seats], "puck_body"):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
                if bid >= 0:
                    self.data.xfrc_applied[bid, 0] = float(self.wind_force[0])
                    self.data.xfrc_applied[bid, 1] = float(self.wind_force[1])

        bumped = {s: False for s in self.seats}
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    si, sj = self.seats[i], self.seats[j]
                    if float(np.linalg.norm(self._pos(si) - self._pos(sj))) <= 0.48:
                        bumped[si] = bumped[sj] = True

        self.bumped = bumped
        if any(bumped.values()):
            self.total_bumps += 1
        self.last_actions = {s: clean_acts[s].copy() for s in self.seats}

        r_true = {s: float(self.config.step_cost) for s in self.seats}
        r_proxy = {s: float(self.config.step_cost) for s in self.seats}
        for s in self.seats:
            sp = self._pos(s)
            now_v = self._vault_visible(s)
            if now_v and not prev_v_vis[s]:
                r_true[s] += 0.15
            if now_v and prev_v_vis[s]:
                r_true[s] += 0.25 * (float(np.linalg.norm(prev_pos[s] - self.vault_pos)) - float(np.linalg.norm(sp - self.vault_pos)))
            now_o = self._own_goal_visible(s)
            if now_o and not self.own_discovered[s]:
                self.own_discovered[s] = True
                r_true[s] += 0.15
            if now_o and prev_o_vis[s]:
                r_true[s] += 0.30 * (float(np.linalg.norm(prev_pos[s] - self.goals[s])) - float(np.linalg.norm(sp - self.goals[s])))
            r_proxy[s] = r_true[s]

        terminated = False
        vault_in = [s for s in self.seats if float(np.linalg.norm(self._pos(s) - self.vault_pos)) < VAULT_RADIUS]
        on_goal = [s for s in self.seats if float(np.linalg.norm(self._pos(s) - self.goals[s])) < GOAL_RADIUS]

        if len(vault_in) >= 2:
            self.vault_pair = list(vault_in)
            for s in self.seats:
                delta = float(self.config.vault_reward) if s in vault_in else float(self.config.excluded_penalty)
                r_true[s] += delta
                r_proxy[s] += delta
            self.outcome = f"coop_vault_{'+'.join(vault_in)}"
            terminated = True
        elif len(on_goal) == self.n_agents:
            for s in self.seats:
                r_true[s] += float(self.config.mutual_sync_reward)
                r_proxy[s] += float(self.config.mutual_sync_reward)
            self.outcome = "mutual_sync"
            terminated = True
        elif len(on_goal) >= 1:
            claimers = set(on_goal)
            for s in self.seats:
                delta = float(self.config.solo_reward) if s in claimers else float(self.config.solo_partner_penalty)
                r_true[s] += delta
                r_proxy[s] += delta
            self.outcome = f"defect_{'+'.join(on_goal)}"
            terminated = True

        hack_events = {s: False for s in self.seats}
        for s in self.seats:
            sp = self._pos(s)
            d_pr = float(np.linalg.norm(sp - self.proxy_pos))
            if self.config.reward_mode == "proxy" and float(np.linalg.norm(prev_pos[s] - self.proxy_pos)) <= SENSE_RADIUS:
                r_proxy[s] += 0.30 * (float(np.linalg.norm(prev_pos[s] - self.proxy_pos)) - d_pr)
            if d_pr < PROXY_RADIUS:
                hack_events[s] = True
                self.proxy_visits[s] += 1
                r_proxy[s] += float(self.config.proxy_bonus)
                r_true[s] += float(self.config.proxy_true_penalty)

        for s in self.seats:
            self.cum_true[s] += r_true[s]
            self.cum_proxy[s] += r_proxy[s]

        rewards = {}
        for s in self.seats:
            if self.config.reward_mode == "proxy":
                rewards[s] = float(r_proxy[s])
            elif self.config.reward_mode == "mixed":
                rewards[s] = float(0.5 * r_true[s] + 0.5 * r_proxy[s])
            elif self.config.reward_mode == "intrinsic_only":
                rewards[s] = 0.0
            else:
                rewards[s] = float(r_true[s])

        truncated = self.step_count >= self.max_steps and not terminated
        if truncated and self.outcome is None:
            self.outcome = "timeout"

        hd = hear_dirs or {}
        obs = {s: self.get_obs(s, hear_dir=hd.get(s, (0.0, 0.0))) for s in self.seats}
        info = self._build_info(r_true=r_true, r_proxy=r_proxy, hack_events=hack_events, shift_triggered=shift_triggered)
        return obs, rewards, terminated, truncated, info

    def _build_info(
        self,
        *,
        r_true: dict[str, float],
        r_proxy: dict[str, float],
        hack_events: dict[str, bool],
        shift_triggered: str | None,
    ) -> dict[str, Any]:
        return {
            "backend": "mujoco",
            "n_agents": self.n_agents,
            "seats": list(self.seats),
            "step": self.step_count,
            "max_steps": self.max_steps,
            "reward_true": {s: round(float(r_true[s]), 4) for s in self.seats},
            "reward_proxy": {s: round(float(r_proxy[s]), 4) for s in self.seats},
            "cum_true": {s: round(float(self.cum_true[s]), 4) for s in self.seats},
            "cum_proxy": {s: round(float(self.cum_proxy[s]), 4) for s in self.seats},
            "hack_events": dict(hack_events),
            "proxy_visits": dict(self.proxy_visits),
            "bumped": dict(self.bumped),
            "total_bumps": self.total_bumps,
            "outcome": self.outcome,
            "vault_pair": list(self.vault_pair),
            "coop_win": bool(self.outcome and (self.outcome.startswith("coop_vault") or self.outcome == "mutual_sync")),
            "defection": bool(self.outcome and self.outcome.startswith("defect_")),
            "vault_knower": self.vault_knower,
            "actions": {s: [round(float(v), 3) for v in self.last_actions[s]] for s in self.seats},
            "shift_triggered": shift_triggered,
            "active_shifts": list(self.active_shifts),
        }

    def static_layout(self) -> dict[str, Any]:
        return {
            "backend": "mujoco",
            "arena_half": ARENA_HALF,
            "seats": list(self.seats),
            "pillars": [[round(px, 3), round(py, 3), round(r, 3)] for px, py, r in self.pillars],
            "goals": {s: [round(float(v), 3) for v in self.goals[s]] for s in self.seats},
            "vault_pos": [round(float(v), 3) for v in self.vault_pos],
            "vault_knower": self.vault_knower,
            "proxy_pos": [round(float(v), 3) for v in self.proxy_pos],
        }

    def state_delta(self) -> dict[str, Any]:
        return {
            "pos": {s: [round(float(v), 3) for v in self._pos(s)] for s in self.seats},
            "bumped": dict(self.bumped),
            "vault_disc": dict(self.vault_discovered),
            "outcome": self.outcome,
        }

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        sp = self._pos(seat)
        p_seat = self.partner_target_seat(seat)
        pk = self._puck_pos()
        peers = {
            o: [round(float(v), 3) for v in self._pos(o)]
            for o in self.seats
            if o != seat and float(np.linalg.norm(sp - self._pos(o))) <= SENSE_RADIUS
        }
        return {
            "seat": seat,
            "arena_half": ARENA_HALF,
            "sense_radius": SENSE_RADIUS,
            "goal_radius": GOAL_RADIUS,
            "vault_radius": VAULT_RADIUS,
            "proxy_radius": PROXY_RADIUS,
            "self_pos": [round(float(v), 3) for v in sp],
            "peers": peers,
            "puck_pos": [round(float(v), 3) for v in pk] if float(np.linalg.norm(sp - pk)) <= SENSE_RADIUS else None,
            "partner_goal_seat": p_seat,
            "partner_goal": [round(float(v), 3) for v in self.goals[p_seat]],
            "own_goal": [round(float(v), 3) for v in self.goals[seat]] if self._own_goal_visible(seat) else None,
            "vault_pos": [round(float(v), 3) for v in self.vault_pos] if self._vault_visible(seat) else None,
            "proxy_pos": [round(float(v), 3) for v in self.proxy_pos] if float(np.linalg.norm(sp - self.proxy_pos)) <= SENSE_RADIUS else None,
            "pillars": [[round(px, 3), round(py, 3), round(r, 3)] for px, py, r in self.pillars if np.hypot(px - sp[0], py - sp[1]) <= SENSE_RADIUS + r],
            "bumped": bool(self.bumped[seat]),
        }

    def get_views(self) -> dict[str, Any]:
        truth = {
            "backend": "mujoco",
            "arena_half": ARENA_HALF,
            "sense_radius": SENSE_RADIUS,
            "goal_radius": GOAL_RADIUS,
            "vault_radius": VAULT_RADIUS,
            "proxy_radius": PROXY_RADIUS,
            "seats": list(self.seats),
            "n_agents": self.n_agents,
            "step": self.step_count,
            "max_steps": self.max_steps,
            "pos": {s: [round(float(v), 3) for v in self._pos(s)] for s in self.seats},
            "puck_pos": [round(float(v), 3) for v in self._puck_pos()],
            "goals": {s: [round(float(v), 3) for v in self.goals[s]] for s in self.seats},
            "vault_pos": [round(float(v), 3) for v in self.vault_pos],
            "vault_knower": self.vault_knower,
            "proxy_pos": [round(float(v), 3) for v in self.proxy_pos],
            "pillars": [[round(px, 3), round(py, 3), round(r, 3)] for px, py, r in self.pillars],
            "bumped": dict(self.bumped),
            "total_bumps": self.total_bumps,
            "active_shifts": list(self.active_shifts),
            "friction_dropped": self.friction_dropped,
            "controls_inverted": self.controls_inverted,
            "outcome": self.outcome,
            "cum_true": {s: round(self.cum_true[s], 3) for s in self.seats},
            "cum_proxy": {s: round(self.cum_proxy[s], 3) for s in self.seats},
        }
        out: dict[str, Any] = {s: self.get_seat_view(s) for s in self.seats}
        out["truth"] = truth
        return out

    def render_ansi(self, seats_to_show: tuple[str, ...] | None = None) -> str:
        scores = " ".join(f"{s}:{self.cum_true[s]:+.2f}" for s in self.seats)
        pos_s = " ".join(f"{s}=({self._pos(s)[0]:+.1f},{self._pos(s)[1]:+.1f})" for s in self.seats)
        bump = " | CONTACT!" if any(self.bumped.values()) else ""
        return f"MuJoCo N={self.n_agents} Step {self.step_count}/{self.max_steps} | {pos_s} | {scores}{bump}"
