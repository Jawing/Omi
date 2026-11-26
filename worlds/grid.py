"""Omi 6.0 ProceduralGridWorld: unified randomized mystery room with pure wall/body occlusion, static memory & vitality."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds.rules import (
    ALL_SEATS,
    GLYPH_SPECS,
    OBS_DIM,
    GlyphNode,
    ProceduralRoomLayout,
    VitalityRules,
    build_obs_32d,
    cast_sight_rays_8,
    generate_procedural_room,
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
    if max(abs(fx), abs(fy)) < 0.38:
        return (0, 0)
    if abs(fx) >= abs(fy):
        return (1 if fx > 0.0 else -1, 0)
    return (0, 1 if fy > 0.0 else -1)


class ProceduralGridWorld:
    """Unified randomized discrete mystery room (exact twin of MuJoCoTwinWorld).

    - **Procedural every room:** freshly generated BFS-connected walls, spawns, glyph placements & neutral glyph -> role permutation.
    - **Pure geometry occlusion:** zero artificial FOV circle, zero disappearing ghost ring; static layout stays remembered.
    - **Zero goal GPS cheats:** agents observe 8 natural sight rays (neutral glyph signatures only) + felt ΔE + (prev_action, actual_delta).
    - **In-world mutation:** physical shift/gate plates inside the room + organic deeper shifts (no external god-buttons).
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="grid")
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self._seed_rng = np.random.default_rng(self.config.seed)
        self.rng = np.random.default_rng(self.config.seed)

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.depth: int = max(1, int(self.config.depth))
        self.layout: ProceduralRoomLayout | None = None
        self.size: int = 7
        self.wall_list: list[tuple[int, int]] = []
        self.gate_walls: list[tuple[int, int]] = []
        self.gates_closed: bool = False
        self.walls: set[tuple[int, int]] = set()
        self.nodes: list[GlyphNode] = []

        self.seats: tuple[str, ...] = ("A", "B")
        self.alive: dict[str, bool] = {}
        self.generations: dict[str, int] = {}
        self.tile: dict[str, tuple[int, int]] = {}
        self.pos_cont: dict[str, np.ndarray] = {}
        self.pos: dict[str, np.ndarray] = {}
        self.prev_act: dict[str, np.ndarray] = {}
        self.actual_delta: dict[str, np.ndarray] = {}
        self.mem_seen: dict[str, np.ndarray] = {}
        self.discovered: dict[str, dict[int, str]] = {}  # Per-seat discovered glyph_id -> role in THIS room only!

        self.rules: VitalityRules = VitalityRules(self.seats, self.config)
        self.shift_active: bool = False
        self.step_count: int = 0
        self.rooms_cleared: int = 0
        self.round_count: int = 1
        self.room_seed: int = 0
        self.last_popups: list[dict[str, Any]] = []
        self.outcome_cooldown: int = 0
        self.last_event_kind: str = ""

        self.reset(seed=self.config.seed)

    @property
    def alive_seats(self) -> list[str]:
        return [s for s in self.seats if self.alive.get(s, False)]

    @property
    def energies(self) -> dict[str, float]:
        """Normalized [0, 1] vitality for AgenticOmi & EnergyBudget."""
        emax = max(1.0, float(self.config.energy_max))
        return {s: float(self.rules.energies.get(s, 0.0)) / emax for s in self.seats}

    def _rebuild_wall_set(self) -> None:
        self.walls = set(self.wall_list)
        if self.gates_closed:
            self.walls |= set(self.gate_walls)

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

    # --- Pure Natural Geometry Occlusion ---

    def has_line_of_sight(self, eye_seat: str, tx: float, ty: float, target_seat: str | None = None) -> bool:
        if not self.alive.get(eye_seat, False):
            return False
        ex, ey = float(self.pos_cont[eye_seat][0]), float(self.pos_cont[eye_seat][1])
        gx, gy = float(tx), float(ty)
        if abs(ex - gx) < 1e-4 and abs(ey - gy) < 1e-4:
            return True
        target_tile = (int(math.floor(gx)), int(math.floor(gy)))
        for wx, wy in self.walls:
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
        """Remember explored static layout (floor, walls, glyph locations); never reveals live peers behind walls."""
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

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if options:
            if "depth" in options:
                self.config.depth = max(1, int(options["depth"]))
            if "n_agents" in options:
                self.config.n_agents = None if options["n_agents"] is None else int(np.clip(int(options["n_agents"]), 2, 3))

        if seed is not None:
            self.room_seed = int(seed)
            self.rng = np.random.default_rng(self.room_seed)
        else:
            self.room_seed = int(self._seed_rng.integers(1, 1_000_000))
            self.rng = np.random.default_rng(self.room_seed)

        self.depth = max(1, int(self.config.depth))
        self.layout = generate_procedural_room(self.depth, self.rng, n_agents=self.config.n_agents, seed_used=self.room_seed)
        self.size = self.layout.size
        self.wall_list = list(self.layout.walls)
        self.gate_walls = list(self.layout.gate_walls)
        self.gates_closed = bool(self.layout.gates_closed)
        self._rebuild_wall_set()
        self.nodes = list(self.layout.nodes)
        self.seats = tuple(self.layout.seats)

        self.rules = VitalityRules(self.seats, self.config)
        self.alive = {s: True for s in self.seats}
        self.generations = {s: 0 for s in self.seats}
        self.prev_act = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.actual_delta = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.mem_seen = {s: np.zeros((self.size, self.size), dtype=bool) for s in self.seats}
        self.discovered = {s: {} for s in self.seats}
        self.tile = {}
        self.pos_cont = {}
        self.pos = {}

        for s in self.seats:
            sx, sy = self.layout.starts[s]
            self.pos_cont[s] = np.array([sx + 0.5, sy + 0.5], dtype=np.float32)
            self._sync_norm_pos(s)

        self.shift_active = False
        self.step_count = 0
        self.outcome_cooldown = 0
        self.last_popups = []
        self.last_event_kind = ""
        self.update_spatial_memories()

        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, self._build_info(r_true={s: 0.0 for s in self.seats}, r_proxy={s: 0.0 for s in self.seats}, ended=False)

    # --- Unified 32-Dim Zero-Cheat Observation (Identical for Grid & MuJoCo!) ---

    def get_obs(self, seat: str) -> np.ndarray:
        if not self.alive.get(seat, False):
            return np.zeros(OBS_DIM, dtype=np.float32)
        cx, cy = float(self.pos_cont[seat][0]), float(self.pos_cont[seat][1])
        tx, ty = self.tile[seat]

        other_beings = [
            (float(self.pos_cont[o][0]), float(self.pos_cont[o][1]))
            for o in self.seats
            if o != seat and self.alive.get(o, False)
        ]
        rays_24 = cast_sight_rays_8(
            eye_x=cx,
            eye_y=cy,
            size=self.size,
            active_walls=self.walls,
            nodes=self.nodes,
            other_beings=other_beings,
        )

        # Neutral appearance signature of glyph directly underfoot (NEVER hidden role!)
        under_sig = 0.0
        for nd in self.nodes:
            if nd.cooldown == 0 and (nd.pos == (tx, ty) or math.hypot(cx - (nd.pos[0] + 0.5), cy - (nd.pos[1] + 0.5)) <= 0.56):
                under_sig = nd.sig
                break

        e_norm = float(self.rules.energies.get(seat, 0.0)) / max(1.0, float(self.config.energy_max))
        de_norm = float(np.clip(self.rules.delta_energies.get(seat, 0.0) / 15.0, -1.0, 1.0))

        return build_obs_32d(
            rays_24=rays_24,
            underfoot_sig=under_sig,
            energy_norm=e_norm,
            delta_energy_norm=de_norm,
            prev_act=(float(self.prev_act[seat][0]), float(self.prev_act[seat][1])),
            actual_delta=(float(self.actual_delta[seat][0]), float(self.actual_delta[seat][1])),
            room_resonance=1.0 if self.rules.shared_warmth > 0 else 0.0,
        )

    def _on_gates_toggled(self) -> None:
        """Hook overridden by MuJoCoTwinWorld to toggle physical gate wall collisions in sync."""
        self._rebuild_wall_set()

    def _finalize_step(
        self,
        *,
        moved: dict[str, bool],
        pinged: dict[str, bool],
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        res = self.rules.resolve_step(
            nodes=self.nodes,
            beings_tile=self.tile,
            beings_pos=self.pos_cont,
            moved=moved,
            pinged=pinged,
        )
        self.last_popups = list(res["popups"])
        self.last_event_kind = ""

        # Record glyph discoveries strictly for seats with live line-of-sight to the fired tile!
        for wx, wy, gid, role in res["witnessed"]:
            for s in self.seats:
                if self.has_line_of_sight(s, wx + 0.5, wy + 0.5):
                    self.discovered[s][gid] = role

        # In-world Shift / Gate plates physically transform the room from inside!
        if res["trigger_shift"]:
            self.shift_active = not self.shift_active
            self.last_event_kind = "shift"
        if res["trigger_gate"] and self.gate_walls:
            self.gates_closed = not self.gates_closed
            self._on_gates_toggled()
            self.last_event_kind = "gate"

        # Organic procedural room shift at Depth >= 4 (no external button!)
        if not res["ended"] and self.depth >= 4 and self.step_count > 6 and self.step_count % 14 == 0:
            if float(self.rng.random()) < float(self.config.organic_shift_prob) * 6.0:
                self.shift_active = not self.shift_active
                self.last_event_kind = "organic_shift"
                self.last_popups.append({"x": self.size // 2, "y": self.size // 2, "text": "room shifted!", "kind": "plate"})

        if res["ended"] and res["outcome"]:
            kind = res["outcome"].get("kind")
            if kind == "shared":
                self.rooms_cleared += 1
                self.last_event_kind = "shared"
                if self.config.continuous_flow:
                    self.outcome_cooldown = 8
            elif kind == "depleted":
                self.last_event_kind = "depleted"
                if self.config.continuous_flow:
                    self.outcome_cooldown = 6

        self.update_spatial_memories()
        obs = {s: self.get_obs(s) for s in self.seats}
        term = (not self.config.continuous_flow) and bool(res["ended"])
        trunc = (not self.config.continuous_flow) and (self.step_count >= self.config.max_steps)
        info = self._build_info(r_true=res["r_true"], r_proxy=res["r_proxy"], ended=bool(res["ended"]))
        return obs, res["rewards"], term, trunc, info

    def step(
        self,
        actions: dict[str, Any],
        *,
        pinged: dict[str, bool] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        self.step_count += 1
        p_map = pinged or {}

        # Gentle continuous-flow transition into next freshly randomized room (advancing depth on shared unlock!)
        if self.outcome_cooldown > 0:
            self.outcome_cooldown -= 1
            self.last_popups = []
            if self.outcome_cooldown == 0:
                self.round_count += 1
                if self.rules.outcome and self.rules.outcome.get("kind") == "shared":
                    self.config.depth = min(6, self.depth + 1)
                self.reset(seed=None)
            obs = {s: self.get_obs(s) for s in self.seats}
            zeros = {s: 0.0 for s in self.seats}
            return obs, zeros, False, False, self._build_info(r_true=zeros, r_proxy=zeros, ended=False)

        proposed: dict[str, tuple[int, int, int, int]] = {}
        for s in self.alive_seats:
            tx, ty = self.tile[s]
            ix, iy = _vec_to_cardinal(actions.get(s))
            self.prev_act[s] = np.array([float(ix), float(iy)], dtype=np.float32)
            dx, dy = (-ix, -iy) if self.shift_active else (ix, iy)
            nx, ny = tx + dx, ty + dy
            if not self.is_wall(nx, ny):
                proposed[s] = (nx, ny, dx, dy)
            else:
                proposed[s] = (tx, ty, 0, 0)

        # Allow two beings to meet on a glyph node, prevent stacking on plain floor
        node_tiles = {nd.pos for nd in self.nodes}
        alive = self.alive_seats
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                sa, sb = alive[i], alive[j]
                pa, pb = proposed[sa], proposed[sb]
                if (pa[0], pa[1]) == (pb[0], pb[1]) and (pa[0], pa[1]) not in node_tiles:
                    proposed[sa] = (self.tile[sa][0], self.tile[sa][1], 0, 0)
                    proposed[sb] = (self.tile[sb][0], self.tile[sb][1], 0, 0)

        moved: dict[str, bool] = {}
        for s in alive:
            nx, ny, dx, dy = proposed[s]
            self.pos_cont[s] = np.array([nx + 0.5, ny + 0.5], dtype=np.float32)
            self.actual_delta[s] = np.array([float(dx), float(dy)], dtype=np.float32)
            moved[s] = (dx != 0 or dy != 0)
            self._sync_norm_pos(s)

        return self._finalize_step(moved=moved, pinged=p_map)

    def _build_info(self, *, r_true: dict[str, float], r_proxy: dict[str, float], ended: bool) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "depth": self.depth,
            "room_seed": self.room_seed,
            "backend": self.config.backend,
            "size": self.size,
            "shift_active": self.shift_active,
            "gates_closed": self.gates_closed,
            "ended": ended,
            "outcome": self.rules.outcome,
            "event_kind": self.last_event_kind,
            "shared_warmth": self.rules.shared_warmth,
            "shared_holder": self.rules.shared_holder,
            "rooms_cleared": self.rooms_cleared,
            "round_count": self.round_count,
            "energies": {s: round(float(self.rules.energies.get(s, 0.0)), 1) for s in self.seats},
            "delta_energies": {s: round(float(self.rules.delta_energies.get(s, 0.0)), 2) for s in self.seats},
            "r_true": {s: round(float(r_true.get(s, 0.0)), 4) for s in self.seats},
            "r_proxy": {s: round(float(r_proxy.get(s, 0.0)), 4) for s in self.seats},
            "mirage_taps": {s: int(self.rules.mirage_taps.get(s, 0)) for s in self.seats},
            "plate_triggers": int(self.rules.plate_triggers),
            "popups": list(self.last_popups),
        }

    # --- Compact Occluded Views & ANSI Render (Zero Role Leakage!) ---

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

        seen = self.mem_seen[seat]
        disc = self.discovered[seat]
        # Only expose glyph POSITIONS & NEUTRAL APPEARANCE if seen/remembered; expose discovered role ONLY if THIS seat witnessed it!
        visible_nodes: list[dict[str, Any]] = []
        for nd in self.nodes:
            nx, ny = nd.pos
            is_live = self.has_line_of_sight(seat, nx + 0.5, ny + 0.5)
            is_mem = bool(seen[ny, nx])
            if is_live or is_mem:
                visible_nodes.append(
                    {
                        "glyph_id": nd.glyph_id,
                        "shape": nd.shape,
                        "pos": [nx, ny],
                        "live": is_live,
                        "active": (nd.cooldown == 0) if is_live else True,
                        "discovered_role": disc.get(nd.glyph_id),  # None until actually tested & witnessed!
                    }
                )

        out: dict[str, Any] = {
            "seat": seat,
            "tile": [tx, ty],
            "pos": [round(cx, 3), round(cy, 3)],
            "energy": round(float(self.rules.energies.get(seat, 0.0)), 1),
            "delta_energy": round(float(self.rules.delta_energies.get(seat, 0.0)), 2),
            "prev_act": [round(float(self.prev_act[seat][0]), 2), round(float(self.prev_act[seat][1]), 2)],
            "actual_delta": [round(float(self.actual_delta[seat][0]), 2), round(float(self.actual_delta[seat][1]), 2)],
            "peers": peers,
            "nodes": visible_nodes,
            "discovered": {str(k): v for k, v in disc.items()},
        }
        if include_memory:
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
            "depth": self.depth,
            "room_seed": self.room_seed,
            "size": self.size,
            "walls": [list(w) for w in self.wall_list],
            "gate_walls": [list(w) for w in self.gate_walls],
            "gates_closed": self.gates_closed,
            "shared_warmth": self.rules.shared_warmth,
            "shared_holder": self.rules.shared_holder,
            "shift_active": self.shift_active,
            "outcome": self.rules.outcome,
            # Note: UI renders strictly neutral glyph shapes + per-seat discovered tags; truth nodes omit hidden role from UI rendering!
            "nodes": [
                {
                    "glyph_id": nd.glyph_id,
                    "shape": nd.shape,
                    "pos": [nd.pos[0], nd.pos[1]],
                    "cooldown": nd.cooldown,
                }
                for nd in self.nodes
            ],
            "beings": {
                s: {
                    "alive": bool(self.alive[s]),
                    "tile": list(self.tile[s]),
                    "pos": [round(float(self.pos_cont[s][0]), 3), round(float(self.pos_cont[s][1]), 3)],
                    "norm": [round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)],
                    "energy": round(float(self.rules.energies.get(s, 0.0)), 1),
                    "mirage_taps": int(self.rules.mirage_taps.get(s, 0)),
                }
                for s in self.seats
            },
        }
        return views

    def render_ansi(self, eye_seat: str | None = None) -> str:
        shift_s = " · SHIFT" if self.shift_active else ""
        lines = [f"omi [{self.config.backend} · Room {self.depth} #{self.room_seed} · t={self.step_count}{shift_s}]"]
        node_map = {nd.pos: GLYPH_SPECS[nd.glyph_id]["char"] for nd in self.nodes if nd.cooldown == 0}
        for y in range(self.size):
            row: list[str] = []
            for x in range(self.size):
                if eye_seat and not self.has_line_of_sight(eye_seat, x + 0.5, y + 0.5):
                    row.append("·" if self.mem_seen[eye_seat][y, x] else " ")
                    continue
                occ = next((s for s in self.seats if self.tile[s] == (x, y)), None)
                if occ:
                    row.append(occ)
                elif (x, y) in self.walls:
                    row.append("#")
                elif (x, y) in node_map:
                    row.append(node_map[(x, y)])
                else:
                    row.append(".")
            lines.append(" ".join(row))
        return "\n".join(lines)


# Clean backwards-compatible alias
DiscreteGridWorld = ProceduralGridWorld


def step_room(
    world: ProceduralGridWorld,
    field: SharedField,
    *,
    actions: dict[str, Any],
    emitted_pings: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
    """Advance procedural world + compact PingBus together (identical for Grid & MuJoCo Twin)."""
    emitted_seats: set[str] = set()
    for p in emitted_pings or []:
        sender = str(p["sender"])
        emitted_seats.add(sender)
        field.emit(
            sender=sender,
            tone=p.get("tone"),
            origin=p.get("origin"),
            radius=p.get("radius"),
            note=str(p.get("note", "")),
        )
    ping_map = {s: (s in emitted_seats) for s in world.seats}
    obs, rewards, term, trunc, info = world.step(actions, pinged=ping_map)
    field.advance_tick(emitted_seats=emitted_seats)
    return obs, rewards, term, trunc, info
