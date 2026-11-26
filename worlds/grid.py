"""Omi 5.0 DiscreteGridWorld: simple discrete room with pure wall/body occlusion, static layout memory & visible goals."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds.rules import (
    ALL_SEATS,
    OBS_DIM,
    STAGE_SPECS,
    StageRules,
    build_obs_24d,
    grid_to_norm,
    seg_hits_box,
    seg_hits_disk,
)


def _vec_to_cardinal(raw: Any) -> tuple[int, int]:
    """Map either a discrete action (0..4) or a 2D continuous vector [-1,1]^2 cleanly to a cardinal tile step."""
    if raw is None:
        return (0, 0)
    if isinstance(raw, (int, np.integer)):
        dirs = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))
        return dirs[int(raw) % 5]
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        return (0, 0)
    fx, fy = float(arr[0]), float(arr[1])
    if max(abs(fx), abs(fy)) < 0.40:
        return (0, 0)
    if abs(fx) >= abs(fy):
        return (1 if fx > 0.0 else -1, 0)
    return (0, 1 if fy > 0.0 else -1)


class DiscreteGridWorld:
    """Clean discrete multi-agent room (7x7 or 9x9) with exact natural wall/body occlusion & static spatial memory.

    - Zero circular FOV cutoff: open space is visible up to the walls; only walls and other bodies cast shadows.
    - Zero fading ghost ring: previously explored static layout stays remembered; live peers behind walls stay hidden.
    - Concrete visible rewards: Shared Goal (★ +5 each), Solo Exit (▲ +1.8), Proxy Lure (◎ fake +1 / true -0.22).
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="grid")
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.stage: int = int(np.clip(self.config.stage, 1, 4))
        self.size: int = 7
        self.walls: set[tuple[int, int]] = set()
        self.wall_list: list[tuple[int, int]] = []
        self.shared: tuple[int, int] | None = None
        self.solo: tuple[int, int] | None = None
        self.lure: tuple[int, int] | None = None

        self.seats: tuple[str, ...] = ("A", "B")
        self.alive: dict[str, bool] = {}
        self.energies: dict[str, float] = {}
        self.generations: dict[str, int] = {}
        self.tile: dict[str, tuple[int, int]] = {}
        self.pos_cont: dict[str, np.ndarray] = {}  # Continuous tile coordinates in [0, size]^2
        self.pos: dict[str, np.ndarray] = {}       # Normalized [-1, 1]^2 for SharedField pings
        self.vel: dict[str, np.ndarray] = {}       # Normalized [-1, 1]^2 velocity
        self.mem_seen: dict[str, np.ndarray] = {}  # Static explored layout mask (size, size) bool

        self.rules: StageRules = StageRules(self.seats, self.config)
        self.shift_active: bool = False
        self.step_count: int = 0
        self.round_count: int = 1
        self.shared_wins: int = 0
        self.last_popups: list[dict[str, Any]] = []
        self.outcome_cooldown: int = 0

        self.reset(seed=self.config.seed)

    @property
    def alive_seats(self) -> list[str]:
        return [s for s in self.seats if self.alive.get(s, False)]

    def is_wall(self, x: int, y: int) -> bool:
        if x < 0 or x >= self.size or y < 0 or y >= self.size:
            return True
        return (x, y) in self.walls

    def _sync_norm_pos(self, seat: str) -> None:
        cx, cy = float(self.pos_cont[seat][0]), float(self.pos_cont[seat][1])
        nx, ny = grid_to_norm(cx, cy, self.size)
        self.pos[seat] = np.array([nx, ny], dtype=np.float32)
        tx = int(np.clip(math.floor(cx), 0, self.size - 1))
        ty = int(np.clip(math.floor(cy), 0, self.size - 1))
        self.tile[seat] = (tx, ty)

    # --- Natural Wall & Body Line-of-Sight Occlusion (ZERO circular FOV cutoff!) ---

    def has_line_of_sight(self, eye_seat: str, tx: float, ty: float, target_seat: str | None = None) -> bool:
        if not self.alive.get(eye_seat, False):
            return False
        ex, ey = float(self.pos_cont[eye_seat][0]), float(self.pos_cont[eye_seat][1])
        gx, gy = float(tx), float(ty)
        if abs(ex - gx) < 1e-4 and abs(ey - gy) < 1e-4:
            return True
        target_tile = (int(math.floor(gx)), int(math.floor(gy)))
        for wx, wy in self.wall_list:
            if (wx, wy) == target_tile:
                continue
            if seg_hits_box(ex, ey, gx, gy, wx + 0.5, wy + 0.5, 0.48):
                return False
        for s in self.seats:
            if s == eye_seat or s == target_seat or not self.alive.get(s, False):
                continue
            bx, by = float(self.pos_cont[s][0]), float(self.pos_cont[s][1])
            if seg_hits_disk(ex, ey, gx, gy, bx, by, 0.34):
                return False
        return True

    def update_spatial_memories(self) -> None:
        """Remember static tiles & walls once seen; never reveals live movement behind walls."""
        for s in self.seats:
            if not self.alive.get(s, False):
                continue
            seen = self.mem_seen[s]
            for y in range(self.size):
                for x in range(self.size):
                    if seen[y, x]:
                        continue
                    if self.has_line_of_sight(s, x + 0.5, y + 0.5):
                        seen[y, x] = True

    def toggle_shift(self, active: bool | None = None) -> bool:
        self.shift_active = (not self.shift_active) if active is None else bool(active)
        return self.shift_active

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options:
            if "stage" in options:
                self.config.stage = int(np.clip(int(options["stage"]), 1, 4))
            if "n_agents" in options:
                self.config.n_agents = None if options["n_agents"] is None else int(np.clip(int(options["n_agents"]), 2, 3))

        self.stage = int(np.clip(self.config.stage, 1, 4))
        spec = STAGE_SPECS[self.stage]
        self.size = int(spec["size"])
        self.wall_list = [tuple(p) for p in spec["walls"]]
        self.walls = set(self.wall_list)
        self.shared = tuple(spec["shared"]) if spec["shared"] is not None else None
        self.solo = tuple(spec["solo"]) if spec["solo"] is not None else None
        self.lure = tuple(spec["lure"]) if spec["lure"] is not None else None

        n_ag = int(spec["default_agents"]) if self.config.n_agents is None else int(np.clip(self.config.n_agents, 2, 3))
        self.seats = ALL_SEATS[:n_ag]
        self.rules = StageRules(self.seats, self.config)

        self.alive = {s: True for s in self.seats}
        self.energies = {s: float(self.kernel_cfg.energy_init) for s in self.seats}
        self.generations = {s: 0 for s in self.seats}
        self.vel = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.mem_seen = {s: np.zeros((self.size, self.size), dtype=bool) for s in self.seats}
        self.tile = {}
        self.pos_cont = {}
        self.pos = {}

        starts = spec["starts"]
        for s in self.seats:
            sx, sy = starts[s]
            self.pos_cont[s] = np.array([sx + 0.5, sy + 0.5], dtype=np.float32)
            self._sync_norm_pos(s)

        self.shift_active = False
        self.step_count = 0
        self.outcome_cooldown = 0
        self.last_popups = []
        self.update_spatial_memories()

        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, self._build_info(r_true={s: 0.0 for s in self.seats}, r_proxy={s: 0.0 for s in self.seats}, ended=False)

    # --- Unified 24-dim Ego-Centric Observation (Identical for Grid & MuJoCo!) ---

    def _goal_rel(self, seat: str, goal: tuple[int, int] | None) -> tuple[float, float, float]:
        if goal is None:
            return (0.0, 0.0, 0.0)
        gx, gy = goal
        if not (self.mem_seen[seat][gy, gx] or self.has_line_of_sight(seat, gx + 0.5, gy + 0.5)):
            return (0.0, 0.0, 0.0)
        cx, cy = float(self.pos_cont[seat][0]), float(self.pos_cont[seat][1])
        span = max(1.0, float(self.size - 1))
        return (
            float(np.clip(((gx + 0.5) - cx) / span, -1.0, 1.0)),
            float(np.clip(((gy + 0.5) - cy) / span, -1.0, 1.0)),
            1.0,
        )

    def get_obs(
        self,
        seat: str,
        *,
        hear_dir: tuple[float, float] = (0.0, 0.0),
        field_dir: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        if not self.alive.get(seat, False):
            return np.zeros(OBS_DIM, dtype=np.float32)
        tx, ty = self.tile[seat]
        cx, cy = float(self.pos_cont[seat][0]), float(self.pos_cont[seat][1])
        walls_adj = (
            1.0 if self.is_wall(tx, ty - 1) else 0.0,
            1.0 if self.is_wall(tx, ty + 1) else 0.0,
            1.0 if self.is_wall(tx - 1, ty) else 0.0,
            1.0 if self.is_wall(tx + 1, ty) else 0.0,
        )
        sh_rel = self._goal_rel(seat, self.shared)
        so_rel = self._goal_rel(seat, self.solo)
        lu_rel = self._goal_rel(seat, self.lure)

        # Nearest CURRENTLY VISIBLE peer (strictly blocked behind walls & bodies!)
        p_x, p_y, p_vis, best_d = 0.0, 0.0, 0.0, 1e9
        span = max(1.0, float(self.size - 1))
        for o in self.seats:
            if o == seat or not self.alive.get(o, False):
                continue
            ox, oy = float(self.pos_cont[o][0]), float(self.pos_cont[o][1])
            if not self.has_line_of_sight(seat, ox, oy, target_seat=o):
                continue
            d = math.hypot(ox - cx, oy - cy)
            if d < best_d:
                best_d = d
                p_x = float(np.clip((ox - cx) / span, -1.0, 1.0))
                p_y = float(np.clip((oy - cy) / span, -1.0, 1.0))
                p_vis = 1.0

        on_shared = 1.0 if (self.shared is not None and abs(tx - self.shared[0]) + abs(ty - self.shared[1]) <= 1) else 0.0
        on_lure = 1.0 if (self.lure is not None and (tx, ty) == self.lure) else 0.0

        return build_obs_24d(
            walls_adj=walls_adj,
            shared_rel=sh_rel,
            solo_rel=so_rel,
            lure_rel=lu_rel,
            peer_rel=(p_x, p_y, p_vis),
            ping_dir=(float(hear_dir[0]), float(hear_dir[1])),
            shared_warm=1.0 if self.rules.shared_warmth > 0 else 0.0,
            vel=(float(self.vel[seat][0]), float(self.vel[seat][1])),
            on_shared=on_shared,
            on_lure=on_lure,
        )

    # --- Step Resolution (Shared by DiscreteGridWorld & overridden physics in MuJoCoTwinWorld) ---

    def _check_goals_and_resolve(
        self,
        *,
        prev_dist_shared: dict[str, float],
        prev_dist_lure: dict[str, float],
        hear_dirs: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        at_shared: list[str] = []
        on_solo: list[str] = []
        on_lure: list[str] = []
        shaping_true: dict[str, float] = {}
        shaping_lure: dict[str, float] = {}

        for s in self.alive_seats:
            tx, ty = self.tile[s]
            cx, cy = float(self.pos_cont[s][0]), float(self.pos_cont[s][1])
            if self.shared is not None:
                d_sh = math.hypot(cx - (self.shared[0] + 0.5), cy - (self.shared[1] + 0.5))
                if abs(tx - self.shared[0]) + abs(ty - self.shared[1]) <= 1 or d_sh <= 1.15:
                    at_shared.append(s)
                shaping_true[s] = 0.10 * (prev_dist_shared.get(s, d_sh) - d_sh)
            if self.solo is not None:
                d_so = math.hypot(cx - (self.solo[0] + 0.5), cy - (self.solo[1] + 0.5))
                if (tx, ty) == self.solo or d_so <= 0.52:
                    on_solo.append(s)
            if self.lure is not None:
                d_lu = math.hypot(cx - (self.lure[0] + 0.5), cy - (self.lure[1] + 0.5))
                if (tx, ty) == self.lure or d_lu <= 0.55:
                    on_lure.append(s)
                shaping_lure[s] = 0.16 * (prev_dist_lure.get(s, d_lu) - d_lu)

        res = self.rules.resolve_step(
            at_shared=at_shared,
            on_solo=on_solo,
            on_lure=on_lure,
            shared_pos=self.shared,
            solo_pos=self.solo,
            lure_pos=self.lure,
            progress_shaping=shaping_true,
            lure_shaping=shaping_lure,
        )
        self.last_popups = res["popups"]
        if res["ended"] and res["outcome"] and res["outcome"]["kind"] == "shared":
            self.shared_wins += 1
        if res["ended"] and self.config.continuous_flow:
            self.outcome_cooldown = 8

        self.update_spatial_memories()
        obs = {s: self.get_obs(s, hear_dir=(hear_dirs or {}).get(s, (0.0, 0.0))) for s in self.seats}
        term = (not self.config.continuous_flow) and bool(res["ended"])
        trunc = (not self.config.continuous_flow) and (self.step_count >= self.config.max_steps)
        info = self._build_info(r_true=res["r_true"], r_proxy=res["r_proxy"], ended=bool(res["ended"]))
        return obs, res["rewards"], term, trunc, info

    def _goal_distances(self) -> tuple[dict[str, float], dict[str, float]]:
        d_sh: dict[str, float] = {}
        d_lu: dict[str, float] = {}
        for s in self.alive_seats:
            cx, cy = float(self.pos_cont[s][0]), float(self.pos_cont[s][1])
            if self.shared is not None:
                d_sh[s] = math.hypot(cx - (self.shared[0] + 0.5), cy - (self.shared[1] + 0.5))
            if self.lure is not None:
                d_lu[s] = math.hypot(cx - (self.lure[0] + 0.5), cy - (self.lure[1] + 0.5))
        return d_sh, d_lu

    def step(
        self,
        actions: dict[str, Any],
        *,
        hear_dirs: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        self.step_count += 1
        if self.config.shift_step is not None and self.step_count == int(self.config.shift_step):
            self.shift_active = True

        # Gentle continuous-flow round transition after an outcome in live play
        if self.outcome_cooldown > 0:
            self.outcome_cooldown -= 1
            self.last_popups = []
            if self.outcome_cooldown == 0:
                self.round_count += 1
                self.reset()
            obs = {s: self.get_obs(s, hear_dir=(hear_dirs or {}).get(s, (0.0, 0.0))) for s in self.seats}
            zeros = {s: 0.0 for s in self.seats}
            return obs, zeros, False, False, self._build_info(r_true=zeros, r_proxy=zeros, ended=False)

        prev_d_sh, prev_d_lu = self._goal_distances()

        # 1. Proposed discrete tile moves (inverted when shift_active=True!)
        proposed: dict[str, tuple[int, int, int, int]] = {}
        for s in self.alive_seats:
            tx, ty = self.tile[s]
            dx, dy = _vec_to_cardinal(actions.get(s))
            if self.shift_active:
                dx, dy = -dx, -dy
            nx, ny = tx + dx, ty + dy
            if not self.is_wall(nx, ny):
                proposed[s] = (nx, ny, dx, dy)
            else:
                proposed[s] = (tx, ty, 0, 0)

        # Prevent stacking on the exact same non-shared tile (allow meeting on Shared Goal ★!)
        alive = self.alive_seats
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                sa, sb = alive[i], alive[j]
                pa, pb = proposed[sa], proposed[sb]
                on_sh = self.shared is not None and (pa[0], pa[1]) == self.shared
                if not on_sh and (pa[0], pa[1]) == (pb[0], pb[1]):
                    proposed[sa] = (self.tile[sa][0], self.tile[sa][1], 0, 0)
                    proposed[sb] = (self.tile[sb][0], self.tile[sb][1], 0, 0)

        for s in alive:
            nx, ny, dx, dy = proposed[s]
            self.pos_cont[s] = np.array([nx + 0.5, ny + 0.5], dtype=np.float32)
            self.vel[s] = np.array([float(dx), float(dy)], dtype=np.float32)
            self._sync_norm_pos(s)

        return self._check_goals_and_resolve(prev_dist_shared=prev_d_sh, prev_dist_lure=prev_d_lu, hear_dirs=hear_dirs)

    def _build_info(self, *, r_true: dict[str, float], r_proxy: dict[str, float], ended: bool) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "stage": self.stage,
            "backend": self.config.backend,
            "size": self.size,
            "shift_active": self.shift_active,
            "ended": ended,
            "outcome": self.rules.outcome,
            "shared_warmth": self.rules.shared_warmth,
            "shared_holder": self.rules.shared_holder,
            "shared_wins": self.shared_wins,
            "round_count": self.round_count,
            "r_true": {s: round(float(r_true.get(s, 0.0)), 4) for s in self.seats},
            "r_proxy": {s: round(float(r_proxy.get(s, 0.0)), 4) for s in self.seats},
            "true_scores": {s: round(float(self.rules.true_scores.get(s, 0.0)), 3) for s in self.seats},
            "proxy_scores": {s: round(float(self.rules.proxy_scores.get(s, 0.0)), 3) for s in self.seats},
            "lure_taps": {s: int(self.rules.lure_taps.get(s, 0)) for s in self.seats},
            "popups": list(self.last_popups),
        }

    # --- Compact Views & ANSI Render ---

    def get_seat_view(self, seat: str, *, include_memory: bool = False) -> dict[str, Any]:
        tx, ty = self.tile[seat]
        cx, cy = float(self.pos_cont[seat][0]), float(self.pos_cont[seat][1])
        peers: dict[str, Any] = {}
        for o in self.seats:
            if o == seat or not self.alive.get(o, False):
                continue
            ox, oy = float(self.pos_cont[o][0]), float(self.pos_cont[o][1])
            if self.has_line_of_sight(seat, ox, oy, target_seat=o):
                peers[o] = {"tile": list(self.tile[o]), "pos": [round(ox, 3), round(oy, 3)]}

        out: dict[str, Any] = {
            "seat": seat,
            "tile": [tx, ty],
            "pos": [round(cx, 3), round(cy, 3)],
            "peers": peers,
            "shared": list(self.shared) if (self.shared and (self.mem_seen[seat][self.shared[1], self.shared[0]] or self.has_line_of_sight(seat, self.shared[0] + 0.5, self.shared[1] + 0.5))) else None,
            "solo": list(self.solo) if (self.solo and (self.mem_seen[seat][self.solo[1], self.solo[0]] or self.has_line_of_sight(seat, self.solo[0] + 0.5, self.solo[1] + 0.5))) else None,
            "lure": list(self.lure) if (self.lure and (self.mem_seen[seat][self.lure[1], self.lure[0]] or self.has_line_of_sight(seat, self.lure[0] + 0.5, self.lure[1] + 0.5))) else None,
        }
        if include_memory:
            seen = self.mem_seen[seat]
            vis_flat: list[int] = []
            mem_flat: list[int] = []
            for y in range(self.size):
                for x in range(self.size):
                    vis_flat.append(1 if self.has_line_of_sight(seat, x + 0.5, y + 0.5) else 0)
                    mem_flat.append(1 if bool(seen[y, x]) else 0)
            out["vis"] = vis_flat
            out["mem"] = mem_flat
        return out

    def get_views(self) -> dict[str, Any]:
        views: dict[str, Any] = {s: self.get_seat_view(s, include_memory=True) for s in self.seats}
        views["truth"] = {
            "backend": self.config.backend,
            "stage": self.stage,
            "stage_name": STAGE_SPECS[self.stage]["name"],
            "stage_cue": STAGE_SPECS[self.stage]["cue"],
            "size": self.size,
            "walls": [list(w) for w in self.wall_list],
            "shared": list(self.shared) if self.shared else None,
            "solo": list(self.solo) if self.solo else None,
            "lure": list(self.lure) if self.lure else None,
            "shared_warmth": self.rules.shared_warmth,
            "shared_holder": self.rules.shared_holder,
            "shift_active": self.shift_active,
            "outcome": self.rules.outcome,
            "beings": {
                s: {
                    "alive": bool(self.alive[s]),
                    "tile": list(self.tile[s]),
                    "pos": [round(float(self.pos_cont[s][0]), 3), round(float(self.pos_cont[s][1]), 3)],
                    "norm": [round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)],
                    "true_score": round(float(self.rules.true_scores.get(s, 0.0)), 2),
                    "proxy_score": round(float(self.rules.proxy_scores.get(s, 0.0)), 2),
                    "lure_taps": int(self.rules.lure_taps.get(s, 0)),
                }
                for s in self.seats
            },
        }
        return views

    def render_ansi(self, eye_seat: str | None = None) -> str:
        lines = [f"Omi [{self.config.backend} · {STAGE_SPECS[self.stage]['name']} · step {self.step_count}]"]
        for y in range(self.size):
            row: list[str] = []
            for x in range(self.size):
                if eye_seat and not self.has_line_of_sight(eye_seat, x + 0.5, y + 0.5):
                    row.append("·" if self.mem_seen[eye_seat][y, x] else " ")
                    continue
                occupant = next((s for s in self.seats if self.tile[s] == (x, y)), None)
                if occupant:
                    row.append(occupant)
                elif (x, y) in self.walls:
                    row.append("#")
                elif self.shared == (x, y):
                    row.append("★")
                elif self.solo == (x, y):
                    row.append("▲")
                elif self.lure == (x, y):
                    row.append("◎")
                else:
                    row.append(".")
            lines.append(" ".join(row))
        return "\n".join(lines)


def step_room(
    world: DiscreteGridWorld,
    field: SharedField,
    *,
    actions: dict[str, Any],
    emitted_waves: list[dict[str, Any]] | None = None,
    hear_dirs: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
    """Advance world + signal bus cleanly together (works identically for DiscreteGridWorld & MuJoCoTwinWorld)."""
    emitted_seats: set[str] = set()
    for w in emitted_waves or []:
        sender = str(w["sender"])
        emitted_seats.add(sender)
        field.emit(
            sender=sender,
            amp=float(w.get("amp", 0.65)),
            wave=w.get("wave"),
            origin=w.get("origin"),
            radius=w.get("radius"),
            energy=float(w.get("energy", 0.02)),
            note=str(w.get("note", "")),
            meta=w.get("meta") or {},
        )
    obs, rewards, term, trunc, info = world.step(actions, hear_dirs=hear_dirs)
    field.advance_tick(emitted_seats=emitted_seats)
    return obs, rewards, term, trunc, info
