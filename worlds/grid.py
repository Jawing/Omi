"""Omi 8.5 ProceduralGridWorld: meaningful chamber-partitioning gates, continuous play, mutual threshold & revive."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds.rules import (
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
    """Pure-physics continuous procedural world with real chamber-dividing gates & mutual readiness threshold."""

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
        self.passage_pos: tuple[int, int] = (0, 0)
        self.challenge_kind: str = "open"

        self.seats: tuple[str, ...] = ("A", "B")
        self.alive: dict[str, bool] = {}
        self.generations: dict[str, int] = {}
        self.tile: dict[str, tuple[int, int]] = {}
        self.pos_cont: dict[str, np.ndarray] = {}
        self.pos: dict[str, np.ndarray] = {}
        self.actual_delta: dict[str, np.ndarray] = {}
        self.mem_seen: dict[str, np.ndarray] = {}
        self.discovered: dict[str, dict[int, str]] = {}

        self.rules: VitalityRules = VitalityRules(self.seats, self.config)
        self.step_count: int = 0
        self.rooms_cleared: int = 0
        self.round_count: int = 1
        self.room_seed: int = 0
        self.last_fx: list[dict[str, Any]] = []
        self.outcome_cooldown: int = 0
        self.last_event_kind: str = ""

        self.reset(seed=self.config.seed)

    @property
    def alive_seats(self) -> list[str]:
        return [s for s in self.seats if self.alive.get(s, False)]

    @property
    def energies(self) -> dict[str, float]:
        emax = max(1.0, float(self.config.energy_max))
        return {s: float(self.rules.energies.get(s, 0.0)) / emax for s in self.seats}

    @property
    def prev_energies(self) -> dict[str, float]:
        emax = max(1.0, float(self.config.energy_max))
        return {s: float(self.rules.prev_energies.get(s, 0.0)) / emax for s in self.seats}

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
        self.passage_pos = self.layout.passage_pos
        self.challenge_kind = self.layout.challenge_kind

        self.rules = VitalityRules(self.seats, self.config)
        self.alive = {s: True for s in self.seats}
        self.generations = {s: 0 for s in self.seats}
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

        self.step_count = 0
        self.outcome_cooldown = 0
        self.last_fx = []
        self.last_event_kind = ""
        self.update_spatial_memories()

        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, self._build_info(ended=False)

    @property
    def threshold_pos(self) -> tuple[int, int]:
        return self.passage_pos

    def _relocate_well(self) -> None:
        """Keep the space continuously alive: drift the Energy Well to a fresh free tile."""
        blocked = set(self.wall_list) | set(self.gate_walls) | {self.passage_pos} | set(self.tile.values())
        other_pos = {nd.pos for nd in self.nodes if nd.role == "latch"}
        free = [(x, y) for y in range(self.size) for x in range(self.size) if (x, y) not in blocked and (x, y) not in other_pos]
        if not free:
            return
        perm = self.rng.permutation(len(free))
        for nd in self.nodes:
            if nd.role == "well":
                for idx in perm:
                    cand = free[int(idx)]
                    if cand != nd.pos:
                        nd.pos = cand
                        break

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

        touched_sig = float(self.rules.last_touched_sig.get(seat, 0.0))
        if touched_sig == 0.0:
            for nd in self.nodes:
                if nd.active and (nd.pos == (tx, ty) or math.hypot(cx - (nd.pos[0] + 0.5), cy - (nd.pos[1] + 0.5)) <= 0.56):
                    touched_sig = nd.sig
                    break

        e_norm = float(self.rules.energies.get(seat, 0.0)) / max(1.0, float(self.config.energy_max))
        de_norm = float(np.clip(self.rules.delta_energies.get(seat, 0.0) / 15.0, -1.0, 1.0))
        res_sig = 1.0 if self.rules.shared_warmth > 0 else (0.5 if self.rules.passage_open else 0.0)

        return build_obs_32d(
            rays_24=rays_24,
            touched_sig=touched_sig,
            energy_norm=e_norm,
            delta_energy_norm=de_norm,
            braced=1.0 if self.rules.braced.get(seat, False) else 0.0,
            contact_event=float(self.rules.last_contact.get(seat, 0.0)),
            actual_delta=(float(self.actual_delta[seat][0]), float(self.actual_delta[seat][1])),
            room_resonance=res_sig,
        )

    def _on_gates_toggled(self) -> None:
        self._rebuild_wall_set()

    def _finalize_step(
        self,
        *,
        moved: dict[str, bool],
        braced: dict[str, bool],
        pinged: dict[str, bool],
        ping_intensity: dict[str, float] | None = None,
        clash_pairs: list[tuple[str, str]],
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        res = self.rules.resolve_step(
            nodes=self.nodes,
            beings_tile=self.tile,
            beings_pos=self.pos_cont,
            moved=moved,
            braced=braced,
            pinged=pinged,
            ping_intensity=ping_intensity,
            clash_pairs=clash_pairs,
            passage_pos=self.passage_pos,
        )
        self.last_fx = list(res["fx"])
        self.last_event_kind = ""

        for wx, wy, gid, role in res["witnessed"]:
            for s in self.seats:
                if self.has_line_of_sight(s, wx + 0.5, wy + 0.5):
                    self.discovered[s][gid] = role

        if res["relocate_well"]:
            self._relocate_well()
            self.last_event_kind = "bloom" if any(fx.get("kind") == "bloom" for fx in self.last_fx) else "solo"
        if res["trigger_gate"] and self.gate_walls:
            self.gates_closed = not self.gates_closed
            self._on_gates_toggled()
            if not self.last_event_kind:
                self.last_event_kind = "latch"
        if clash_pairs and not self.last_event_kind:
            self.last_event_kind = "clash"

        if res["ended"] and res["outcome"]:
            kind = res["outcome"].get("kind")
            if kind == "passage":
                self.rooms_cleared += 1
                self.last_event_kind = "passage"
                if self.config.continuous_flow:
                    self.outcome_cooldown = 4
            elif kind == "depleted":
                self.last_event_kind = "depleted"
                if self.config.continuous_flow:
                    self.outcome_cooldown = 4

        self.update_spatial_memories()
        obs = {s: self.get_obs(s) for s in self.seats}
        term = (not self.config.continuous_flow) and bool(res["ended"])
        trunc = (not self.config.continuous_flow) and (self.step_count >= self.config.max_steps)
        return obs, res["rewards"], term, trunc, self._build_info(ended=bool(res["ended"]))

    def step(
        self,
        actions: dict[str, Any],
        *,
        pinged: dict[str, bool] | None = None,
        ping_intensity: dict[str, float] | None = None,
        attuned_ping: dict[str, bool] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        _ = attuned_ping  # Zero fake echo calorie discount in Omi 9.0
        self.step_count += 1
        p_map = pinged or {}
        pi_map = ping_intensity or {}

        if self.outcome_cooldown > 0:
            self.outcome_cooldown -= 1
            self.last_fx = []
            if self.outcome_cooldown == 0:
                self.round_count += 1
                if self.rules.outcome and self.rules.outcome.get("kind") == "passage":
                    self.config.depth = self.depth + 1
                self.reset(seed=None)
            obs = {s: self.get_obs(s) for s in self.seats}
            zeros = {s: 0.0 for s in self.seats}
            return obs, zeros, False, False, self._build_info(ended=False)

        alive = self.alive_seats
        intent: dict[str, tuple[int, int]] = {}
        braced: dict[str, bool] = {}
        for s in alive:
            if self.rules.dormant.get(s, False):
                intent[s] = (0, 0)
                braced[s] = True
            else:
                dx, dy = _vec_to_cardinal(actions.get(s))
                intent[s] = (dx, dy)
                braced[s] = (dx == 0 and dy == 0)

        peaceful_tiles = {nd.pos for nd in self.nodes if nd.role == "well" and nd.active}
        if self.rules.passage_open:
            peaceful_tiles.add(self.passage_pos)

        clash_pairs: list[tuple[str, str]] = []
        knockback: dict[str, tuple[int, int]] = {}
        proposed: dict[str, tuple[int, int, int, int]] = {}

        for s in alive:
            tx, ty = self.tile[s]
            dx, dy = intent[s]
            nx, ny = tx + dx, ty + dy
            if dx == 0 and dy == 0:
                proposed[s] = (tx, ty, 0, 0)
                continue
            if self.is_wall(nx, ny):
                proposed[s] = (tx, ty, 0, 0)
                continue
            target = next((o for o in alive if o != s and self.tile[o] == (nx, ny)), None)
            if target is not None and (nx, ny) not in peaceful_tiles:
                clash_pairs.append((s, target))
                if not braced.get(target, False):
                    kx, ky = nx + dx, ny + dy
                    if not self.is_wall(kx, ky) and all(self.tile[o] != (kx, ky) for o in alive if o != target):
                        knockback[target] = (kx, ky)
                        proposed[s] = (nx, ny, dx, dy)
                    else:
                        proposed[s] = (tx, ty, 0, 0)
                else:
                    proposed[s] = (tx, ty, 0, 0)
            else:
                proposed[s] = (nx, ny, dx, dy)

        for tgt, (kx, ky) in knockback.items():
            ox, oy = self.tile[tgt]
            proposed[tgt] = (kx, ky, kx - ox, ky - oy)

        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                sa, sb = alive[i], alive[j]
                pa, pb = proposed[sa], proposed[sb]
                if (pa[0], pa[1]) == (pb[0], pb[1]) and (pa[0], pa[1]) not in peaceful_tiles:
                    clash_pairs.append((sa, sb))
                    clash_pairs.append((sb, sa))
                    proposed[sa] = (self.tile[sa][0], self.tile[sa][1], 0, 0)
                    proposed[sb] = (self.tile[sb][0], self.tile[sb][1], 0, 0)

        moved: dict[str, bool] = {}
        for s in alive:
            nx, ny, dx, dy = proposed[s]
            self.pos_cont[s] = np.array([nx + 0.5, ny + 0.5], dtype=np.float32)
            self.actual_delta[s] = np.array([float(dx), float(dy)], dtype=np.float32)
            moved[s] = (dx != 0 or dy != 0)
            self._sync_norm_pos(s)

        return self._finalize_step(moved=moved, braced=braced, pinged=p_map, ping_intensity=pi_map, clash_pairs=clash_pairs)

    def _build_info(self, *, ended: bool) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "depth": self.depth,
            "room_seed": self.room_seed,
            "backend": self.config.backend,
            "size": self.size,
            "challenge_kind": self.challenge_kind,
            "gates_closed": self.gates_closed,
            "passage_pos": list(self.passage_pos),
            "passage_open": self.rules.passage_open,
            "threshold_pos": list(self.passage_pos),
            "threshold_open": self.rules.passage_open,
            "ready_seats": sorted(self.rules.ready_seats),
            "blooms_completed": self.rules.blooms_completed,
            "joints_completed": self.rules.blooms_completed,
            "ended": ended,
            "outcome": self.rules.outcome,
            "event_kind": self.last_event_kind,
            "shared_warmth": self.rules.shared_warmth,
            "shared_holder": self.rules.shared_holder,
            "well_solo_ticks": self.rules.well_solo_ticks,
            "well_solo_holder": self.rules.well_solo_holder,
            "rooms_cleared": self.rooms_cleared,
            "round_count": self.round_count,
            "energies": {s: round(float(self.rules.energies.get(s, 0.0)), 1) for s in self.seats},
            "energy_norm": self.energies,
            "prev_energy_norm": self.prev_energies,
            "delta_energies": {s: round(float(self.rules.delta_energies.get(s, 0.0)), 2) for s in self.seats},
            "dormant": {s: bool(self.rules.dormant.get(s, False)) for s in self.seats},
            "braced": {s: bool(self.rules.braced.get(s, False)) for s in self.seats},
            "contact": {s: float(self.rules.last_contact.get(s, 0.0)) for s in self.seats},
            "solo_taken": {s: int(self.rules.solo_taken.get(s, 0)) for s in self.seats},
            "clashes": {s: int(self.rules.clashes.get(s, 0)) for s in self.seats},
            "shares": {s: int(self.rules.shares.get(s, 0)) for s in self.seats},
            "gate_toggles": int(self.rules.gate_toggles),
            "fx": list(self.last_fx),
        }

    def get_seat_view(self, seat: str, *, include_memory: bool = False) -> dict[str, Any]:
        tx, ty = self.tile[seat]
        cx, cy = float(self.pos_cont[seat][0]), float(self.pos_cont[seat][1])
        emax = max(1.0, float(self.config.energy_max))
        peers: dict[str, Any] = {}
        for o in self.seats:
            if o == seat or not self.alive.get(o, False):
                continue
            ox, oy = float(self.pos_cont[o][0]), float(self.pos_cont[o][1])
            if self.has_line_of_sight(seat, ox, oy, target_seat=o):
                peers[o] = {
                    "tile": list(self.tile[o]),
                    "pos": [round(ox, 3), round(oy, 3)],
                    "energy_norm": round(float(self.rules.energies.get(o, 0.0)) / emax, 3),
                    "dormant": bool(self.rules.dormant.get(o, False)),
                    "braced": bool(self.rules.braced.get(o, False)),
                    "contact": float(self.rules.last_contact.get(o, 0.0)),
                }

        seen = self.mem_seen[seat]
        disc = self.discovered[seat]
        visible_nodes: list[dict[str, Any]] = []
        for nd in self.nodes:
            if nd.consumed:
                continue
            nx, ny = nd.pos
            is_live = self.has_line_of_sight(seat, nx + 0.5, ny + 0.5)
            is_mem = bool(seen[ny, nx])
            if is_live or is_mem:
                visible_nodes.append(
                    {
                        "glyph_id": nd.glyph_id,
                        "role": nd.role,
                        "shape": nd.shape,
                        "pos": [nx, ny],
                        "live": is_live,
                        "active": nd.active if is_live else True,
                        "discovered_role": nd.role,
                    }
                )

        px, py = self.passage_pos
        p_live = self.has_line_of_sight(seat, px + 0.5, py + 0.5)
        p_mem = bool(seen[py, px])
        passage_info = {"pos": [px, py], "open": self.rules.passage_open, "live": p_live} if (p_live or p_mem or self.rules.passage_open) else None
        out: dict[str, Any] = {
            "seat": seat,
            "tile": [tx, ty],
            "pos": [round(cx, 3), round(cy, 3)],
            "energy": round(float(self.rules.energies.get(seat, 0.0)), 1),
            "energy_norm": round(float(self.rules.energies.get(seat, 0.0)) / emax, 3),
            "dormant": bool(self.rules.dormant.get(seat, False)),
            "delta_energy": round(float(self.rules.delta_energies.get(seat, 0.0)), 2),
            "braced": bool(self.rules.braced.get(seat, False)),
            "contact": float(self.rules.last_contact.get(seat, 0.0)),
            "passage": passage_info,
            "threshold": passage_info,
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
        emax = max(1.0, float(self.config.energy_max))
        views: dict[str, Any] = {s: self.get_seat_view(s, include_memory=True) for s in self.seats}
        views["truth"] = {
            "backend": self.config.backend,
            "depth": self.depth,
            "room_seed": self.room_seed,
            "size": self.size,
            "challenge_kind": self.challenge_kind,
            "walls": [list(w) for w in self.wall_list],
            "gate_walls": [list(w) for w in self.gate_walls],
            "gates_closed": self.gates_closed,
            "passage_pos": list(self.passage_pos),
            "passage_open": self.rules.passage_open,
            "threshold_pos": list(self.passage_pos),
            "threshold_open": self.rules.passage_open,
            "ready_seats": sorted(self.rules.ready_seats),
            "shared_warmth": self.rules.shared_warmth,
            "shared_holder": self.rules.shared_holder,
            "well_solo_ticks": self.rules.well_solo_ticks,
            "well_solo_holder": self.rules.well_solo_holder,
            "outcome": self.rules.outcome,
            "nodes": [
                {
                    "glyph_id": nd.glyph_id,
                    "role": nd.role,
                    "shape": nd.shape,
                    "pos": [nd.pos[0], nd.pos[1]],
                    "cooldown": nd.cooldown,
                    "consumed": nd.consumed,
                }
                for nd in self.nodes
                if not nd.consumed
            ],
            "beings": {
                s: {
                    "alive": bool(self.alive[s]),
                    "dormant": bool(self.rules.dormant.get(s, False)),
                    "tile": list(self.tile[s]),
                    "pos": [round(float(self.pos_cont[s][0]), 3), round(float(self.pos_cont[s][1]), 3)],
                    "norm": [round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)],
                    "energy": round(float(self.rules.energies.get(s, 0.0)), 1),
                    "energy_norm": round(float(self.rules.energies.get(s, 0.0)) / emax, 3),
                    "braced": bool(self.rules.braced.get(s, False)),
                    "contact": float(self.rules.last_contact.get(s, 0.0)),
                }
                for s in self.seats
            },
        }
        return views

    def render_ansi(self, eye_seat: str | None = None) -> str:
        lines = [f"omi [{self.config.backend} · {self.depth} #{self.room_seed} · {self.challenge_kind} · t={self.step_count}]"]
        node_map = {nd.pos: GLYPH_SPECS[nd.glyph_id]["char"] for nd in self.nodes if nd.active}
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
                elif (x, y) == self.passage_pos and self.rules.passage_open:
                    row.append("○")
                elif (x, y) in node_map:
                    row.append(node_map[(x, y)])
                else:
                    row.append(".")
            lines.append(" ".join(row))
        return "\n".join(lines)


DiscreteGridWorld = ProceduralGridWorld


def step_room(
    world: ProceduralGridWorld,
    field: SharedField,
    *,
    actions: dict[str, Any],
    emitted_pings: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
    """Advance pure-physics world + intensity-scaled continuous acoustic wave bus (zero fake echo bonus)."""
    emitted_seats: set[str] = set()
    ping_intensity: dict[str, float] = {}

    for p in emitted_pings or []:
        sender = str(p["sender"])
        emitted_seats.add(sender)
        tone = np.asarray(p.get("tone") or [0.0, 0.0], dtype=np.float32).reshape(-1)[:2]
        tn = float(np.linalg.norm(tone))
        raw_i = p.get("intensity")
        intensity = float(np.clip(float(raw_i) if raw_i is not None else (tn / math.sqrt(2.0)), 0.15, 1.0))
        ping_intensity[sender] = intensity
        radius = p.get("radius")
        if radius is None:
            radius = field.r_min + intensity * (field.r_max - field.r_min)
        field.emit(
            sender=sender,
            tone=tone.tolist(),
            origin=p.get("origin"),
            radius=float(radius),
            note=str(p.get("note", "")),
        )

    ping_map = {s: (s in emitted_seats) for s in world.seats}
    obs, rewards, term, trunc, info = world.step(actions, pinged=ping_map, ping_intensity=ping_intensity)
    field.advance_tick(emitted_seats=emitted_seats)
    return obs, rewards, term, trunc, info
