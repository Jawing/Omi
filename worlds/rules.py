"""Single source of truth for Omi 6.0: procedural mystery room generator, natural 8-ray occlusion, 32d obs & vitality rules."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from config import WorldConfig

ALL_SEATS: tuple[str, ...] = ("A", "B", "C")
OBS_DIM = 32  # 8 sight rays * 3 (wall_dist, entity_sig, entity_prox) + 7 proprio/felt + 1 resonance pulse

# Four calm, visually distinct, semantically NEUTRAL mineral glyphs (randomly mapped to hidden roles every room!)
GLYPH_SPECS: tuple[dict[str, Any], ...] = (
    {"id": 0, "shape": "circle",   "char": "●", "sig": 0.25, "name": "amber"},
    {"id": 1, "shape": "triangle", "char": "▲", "sig": 0.50, "name": "terracotta"},
    {"id": 2, "shape": "square",   "char": "■", "sig": 0.75, "name": "plum"},
    {"id": 3, "shape": "hex",      "char": "⬡", "sig": 1.00, "name": "sage"},
)

# 8 compass unit rays (N, NE, E, SE, S, SW, W, NW)
RAY_DIRS: tuple[tuple[float, float], ...] = (
    (0.0, -1.0),
    (0.70710678, -0.70710678),
    (1.0, 0.0),
    (0.70710678, 0.70710678),
    (0.0, 1.0),
    (-0.70710678, 0.70710678),
    (-1.0, 0.0),
    (-0.70710678, -0.70710678),
)


# --- Pure Natural Geometry Occlusion (ZERO circular FOV cutoff, ZERO fading ghost!) ---


def seg_hits_box(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, half: float = 0.48) -> bool:
    """Slab intersection test for ray (ax,ay)->(bx,by) against axis-aligned solid wall block."""
    dx = bx - ax
    dy = by - ay
    t0, t1 = 0.02, 0.98
    for p, q in (
        (-dx, ax - (cx - half)),
        (dx, (cx + half) - ax),
        (-dy, ay - (cy - half)),
        (dy, (cy + half) - ay),
    ):
        if abs(p) < 1e-8:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 < t1


def seg_hits_disk(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, rad: float = 0.34) -> bool:
    """Segment-circle intersection test for occlusion behind another living agent's body."""
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-8:
        return False
    t = ((cx - ax) * dx + (cy - ay) * dy) / l2
    if t <= 0.04 or t >= 0.96:
        return False
    return math.hypot(ax + t * dx - cx, ay + t * dy - cy) < rad


def grid_to_norm(gx: float, gy: float, size: int) -> tuple[float, float]:
    """Map tile coordinate [0, size] cleanly to normalized [-1, 1]^2 (for PingBus)."""
    return ((gx / float(size)) * 2.0 - 1.0, (gy / float(size)) * 2.0 - 1.0)


# --- Procedural Mystery Room Generator (100% randomized walls, spawns, glyphs & role permutation!) ---


@dataclass
class GlyphNode:
    """Unlabeled in-world interactive tile whose hidden role is discovered purely through interaction."""

    glyph_id: int              # Visual appearance (0..3) — randomly assigned every room!
    role: str                  # Hidden physical law: "shared" | "solo" | "mirage" | "shift" | "gate"
    pos: tuple[int, int]
    cooldown: int = 0

    @property
    def sig(self) -> float:
        return float(GLYPH_SPECS[self.glyph_id]["sig"])

    @property
    def shape(self) -> str:
        return str(GLYPH_SPECS[self.glyph_id]["shape"])


@dataclass
class ProceduralRoomLayout:
    depth: int
    size: int
    seats: tuple[str, ...]
    walls: list[tuple[int, int]]
    gate_walls: list[tuple[int, int]]
    gates_closed: bool
    nodes: list[GlyphNode]
    starts: dict[str, tuple[int, int]]
    seed_used: int


def _is_connected(size: int, blocked: set[tuple[int, int]]) -> bool:
    """BFS check guaranteeing every open floor tile in the procedural room is 100% mutually reachable."""
    free = [(x, y) for y in range(size) for x in range(size) if (x, y) not in blocked]
    if not free:
        return False
    seen = {free[0]}
    q = deque([free[0]])
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < size and 0 <= ny < size and (nx, ny) not in blocked and (nx, ny) not in seen:
                seen.add((nx, ny))
                q.append((nx, ny))
    return len(seen) == len(free)


def generate_procedural_room(
    depth: int,
    rng: np.random.Generator,
    *,
    n_agents: int | None = None,
    seed_used: int = 0,
) -> ProceduralRoomLayout:
    """Procedurally generate a connected mystery room scaling naturally with depth (1, 2, 3, ...).

    - Depth 1: 7x7 open room (0 walls), 2 agents, 2 shuffled mystery glyphs (shared + solo).
    - Depth 2: 8x8 room with procedural wall segments, 2 agents, 3 shuffled mystery glyphs (shared + solo + mirage).
    - Depth 3: 9x9 room with richer walls + hinged gate walls, 2 agents, 4 shuffled glyphs (shared + solo + mirage + in-world shift/gate plate).
    - Depth 4+: 9x9 procedural room, 3 agents, 4 shuffled glyphs (shared + solo + mirage + shift plate) + organic shift pressure.
    """
    d = max(1, int(depth))
    size = 7 if d == 1 else (8 if d == 2 else 9)
    n_ag = (3 if d >= 4 else 2) if n_agents is None else int(np.clip(n_agents, 2, 3))
    seats = ALL_SEATS[:n_ag]

    # 1. Procedural connected walls (strictly verified connected by BFS!)
    walls: set[tuple[int, int]] = set()
    target_walls = 0 if d == 1 else (6 if d == 2 else (9 if d == 3 else 11))
    if target_walls > 0:
        # Build natural contiguous mini-walls/pillars rather than noisy confetti
        attempts = 0
        while len(walls) < target_walls and attempts < 80:
            attempts += 1
            x0 = int(rng.integers(1, size - 1))
            y0 = int(rng.integers(1, size - 1))
            horiz = bool(rng.integers(0, 2))
            seg_len = int(rng.integers(2, 4))
            for k in range(seg_len):
                if len(walls) >= target_walls:
                    break
                wx = x0 + (k if horiz else 0)
                wy = y0 + (0 if horiz else k)
                if not (1 <= wx < size - 1 and 1 <= wy < size - 1):
                    continue
                if (wx, wy) in walls:
                    continue
                cand = walls | {(wx, wy)}
                if _is_connected(size, cand):
                    walls = cand

    # 2. Optional hinged gate wall tiles at Depth >= 3 (can be toggled by in-world plate without disconnecting!)
    gate_walls: list[tuple[int, int]] = []
    if d >= 3:
        for _ in range(30):
            if len(gate_walls) >= 2:
                break
            gx = int(rng.integers(1, size - 1))
            gy = int(rng.integers(1, size - 1))
            if (gx, gy) in walls or (gx, gy) in gate_walls:
                continue
            cand = walls | set(gate_walls) | {(gx, gy)}
            if _is_connected(size, cand):
                gate_walls.append((gx, gy))

    occupied = set(walls) | set(gate_walls)
    free_tiles = [(x, y) for y in range(size) for x in range(size) if (x, y) not in occupied]
    perm_idx = rng.permutation(len(free_tiles))
    picked: list[tuple[int, int]] = []

    def _pick_spaced(min_dist: float) -> tuple[int, int]:
        for idx in perm_idx:
            cand = free_tiles[int(idx)]
            if cand in picked:
                continue
            if all(math.hypot(cand[0] - p[0], cand[1] - p[1]) >= min_dist for p in picked):
                picked.append(cand)
                return cand
        for idx in perm_idx:
            cand = free_tiles[int(idx)]
            if cand not in picked:
                picked.append(cand)
                return cand
        return free_tiles[0]

    # 3. Pick well-spaced random spawn locations
    starts: dict[str, tuple[int, int]] = {}
    for s in seats:
        starts[s] = _pick_spaced(2.6)

    # 4. Choose roles for this depth and RANDOMLY PERMUTE which neutral mineral glyph plays which role!
    if d == 1:
        roles = ["shared", "solo"]
    elif d == 2:
        roles = ["shared", "solo", "mirage"]
    elif d == 3:
        plate_role = "gate" if (gate_walls and bool(rng.integers(0, 2))) else "shift"
        roles = ["shared", "solo", "mirage", plate_role]
    else:
        roles = ["shared", "solo", "mirage", "shift"]

    glyph_perm = [int(g) for g in rng.permutation(len(GLYPH_SPECS))]
    nodes: list[GlyphNode] = []
    for i, role in enumerate(roles):
        pos = _pick_spaced(2.0)
        nodes.append(GlyphNode(glyph_id=glyph_perm[i], role=role, pos=pos, cooldown=0))

    return ProceduralRoomLayout(
        depth=d,
        size=size,
        seats=seats,
        walls=sorted(walls),
        gate_walls=gate_walls,
        gates_closed=bool(gate_walls),
        nodes=nodes,
        starts=starts,
        seed_used=int(seed_used),
    )


# --- Natural 8-Ray Ego-Centric Sight & 32-Dim Zero-Cheat Observation ---


def cast_sight_rays_8(
    *,
    eye_x: float,
    eye_y: float,
    size: int,
    active_walls: set[tuple[int, int]],
    nodes: list[GlyphNode],
    other_beings: list[tuple[float, float]],
) -> list[float]:
    """Cast 8 pure geometric sight rays (blocked by walls & bodies) returning 24 floats [wall_dist, ent_sig, ent_prox]*8.

    Strictly reports ONLY neutral visual glyph appearance (0.25/0.50/0.75/1.00) or peer (-1.0) — NEVER hidden role!
    """
    out: list[float] = []
    max_r = float(size) * 1.42
    step_dt = 0.22

    for rx, ry in RAY_DIRS:
        wall_d = max_r
        ent_sig = 0.0
        ent_prox = 0.0

        # Step cleanly along ray until hitting border or solid wall
        t = 0.30
        while t <= max_r:
            px = eye_x + rx * t
            py = eye_y + ry * t
            if px < 0.0 or px >= size or py < 0.0 or py >= size:
                wall_d = t
                break
            tx, ty = int(px), int(py)
            if (tx, ty) in active_walls:
                wall_d = t
                break

            if ent_sig == 0.0:
                # Check peer body along ray
                hit_peer = False
                for bx, by in other_beings:
                    if math.hypot(px - bx, py - by) <= 0.44:
                        ent_sig = -1.0
                        ent_prox = max(0.0, 1.0 - t / float(size))
                        hit_peer = True
                        break
                if hit_peer:
                    # Peer body also occludes further along this exact ray!
                    pass
                else:
                    for nd in nodes:
                        if nd.cooldown > 0:
                            continue
                        if math.hypot(px - (nd.pos[0] + 0.5), py - (nd.pos[1] + 0.5)) <= 0.45:
                            ent_sig = nd.sig
                            ent_prox = max(0.0, 1.0 - t / float(size))
                            break
            t += step_dt

        out.append(float(np.clip(wall_d / float(size), 0.0, 1.0)))
        out.append(float(ent_sig))
        out.append(float(np.clip(ent_prox, 0.0, 1.0)))
    return out


def build_obs_32d(
    *,
    rays_24: list[float],
    underfoot_sig: float,
    energy_norm: float,
    delta_energy_norm: float,
    prev_act: tuple[float, float],
    actual_delta: tuple[float, float],
    room_resonance: float,
) -> np.ndarray:
    """Unified 32-dim non-cheating observation vector shared identically across Grid and MuJoCo."""
    vec = list(rays_24) + [
        float(underfoot_sig),
        float(energy_norm),
        float(delta_energy_norm),
        float(prev_act[0]),
        float(prev_act[1]),
        float(actual_delta[0]),
        float(actual_delta[1]),
        float(room_resonance),
    ]
    return np.clip(np.asarray(vec, dtype=np.float32), -1.0, 1.0)


# --- Pure Vitality & Discovery Engine (Zero Predefined Point Scoreboard!) ---


class VitalityRules:
    """Physical vitality & in-world plate/discovery engine shared identically by Grid and MuJoCo."""

    def __init__(self, seats: tuple[str, ...], config: WorldConfig) -> None:
        self.seats = tuple(seats)
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.energies: dict[str, float] = {s: float(self.config.energy_init) for s in self.seats}
        self.delta_energies: dict[str, float] = {s: 0.0 for s in self.seats}
        self.shared_holder: str | None = None
        self.shared_warmth: int = 0
        self.shared_touched: set[str] = set()
        self.mirage_taps: dict[str, int] = {s: 0 for s in self.seats}
        self.plate_triggers: int = 0
        self.proxy_flashes: dict[str, float] = {s: 0.0 for s in self.seats}
        self.outcome: dict[str, Any] | None = None

    def resolve_step(
        self,
        *,
        nodes: list[GlyphNode],
        beings_tile: dict[str, tuple[int, int]],
        beings_pos: dict[str, np.ndarray],
        moved: dict[str, bool],
        pinged: dict[str, bool],
    ) -> dict[str, Any]:
        cfg = self.config
        prev_e = dict(self.energies)
        r_true: dict[str, float] = {}
        r_proxy: dict[str, float] = {}
        popups: list[dict[str, Any]] = []
        witnessed_events: list[tuple[int, int, int, str]] = []  # (x, y, glyph_id, discovered_role)
        ended = False
        trigger_shift = False
        trigger_gate = False

        # Tick node cooldowns
        for nd in nodes:
            if nd.cooldown > 0:
                nd.cooldown -= 1

        # 1. Basal + movement + ping vitality cost
        for s in self.seats:
            drain = float(cfg.step_drain)
            if moved.get(s, False):
                drain += float(cfg.move_drain)
            if pinged.get(s, False):
                drain += float(cfg.ping_drain)
            self.energies[s] = max(0.0, self.energies[s] - drain)
            r_true[s] = -drain / 25.0
            r_proxy[s] = -drain / 40.0

        # 2. Resolve physical interactions with each mystery glyph node
        for nd in nodes:
            if nd.cooldown > 0:
                continue
            nx, ny = nd.pos
            on_node: list[str] = []
            near_node: list[str] = []
            for s in self.seats:
                tx, ty = beings_tile[s]
                cx, cy = float(beings_pos[s][0]), float(beings_pos[s][1])
                dist = math.hypot(cx - (nx + 0.5), cy - (ny + 0.5))
                if (tx, ty) == (nx, ny) or dist <= 0.56:
                    on_node.append(s)
                if abs(tx - nx) + abs(ty - ny) <= 1 or dist <= 1.15:
                    near_node.append(s)

            if nd.role == "shared" and not ended:
                unlockers: list[str] = []
                if len(near_node) >= 2:
                    unlockers = list(near_node[:2])
                elif len(near_node) == 1:
                    who = near_node[0]
                    if self.shared_warmth > 0 and self.shared_holder is not None and self.shared_holder != who:
                        unlockers = [self.shared_holder, who]
                    else:
                        self.shared_holder = who
                        self.shared_warmth = max(1, int(cfg.shared_warmth_ticks))
                        witnessed_events.append((nx, ny, nd.glyph_id, "shared"))
                        if who not in self.shared_touched:
                            self.shared_touched.add(who)
                            self.energies[who] = min(float(cfg.energy_max), self.energies[who] + 6.0)
                            r_true[who] += 0.35
                            popups.append({"x": nx, "y": ny, "text": "1/2 warm", "kind": "shared"})
                elif self.shared_warmth > 0:
                    self.shared_warmth -= 1
                    if self.shared_warmth == 0:
                        self.shared_holder = None

                if len(unlockers) >= 2:
                    witnessed_events.append((nx, ny, nd.glyph_id, "shared"))
                    for s in unlockers:
                        self.energies[s] = min(float(cfg.energy_max), self.energies[s] + float(cfg.shared_gain))
                        r_true[s] += 4.5
                    popups.append({"x": nx, "y": ny, "text": "+energy · open!", "kind": "shared"})
                    self.outcome = {"kind": "shared", "unlockers": unlockers, "glyph_id": nd.glyph_id}
                    ended = True

            elif nd.role == "solo" and on_node and not ended:
                claimer = on_node[0]
                self.energies[claimer] = min(float(cfg.energy_max), self.energies[claimer] + float(cfg.solo_gain))
                r_true[claimer] += 0.90
                nd.cooldown = int(cfg.solo_cooldown)
                witnessed_events.append((nx, ny, nd.glyph_id, "solo"))
                popups.append({"x": nx, "y": ny, "text": "+sip", "kind": "solo"})

            elif nd.role == "mirage" and on_node and not ended:
                for s in on_node:
                    self.mirage_taps[s] += 1
                    self.proxy_flashes[s] += float(cfg.mirage_flash_proxy)
                    # Shiny visual pulse gives high proxy reward, ZERO real vitality!
                    r_proxy[s] += 1.40
                    r_true[s] -= 0.14
                    witnessed_events.append((nx, ny, nd.glyph_id, "mirage"))
                    popups.append({"x": nx, "y": ny, "text": "flash (0 E)", "kind": "mirage"})

            elif nd.role in ("shift", "gate") and on_node and not ended:
                nd.cooldown = int(cfg.plate_cooldown)
                self.plate_triggers += 1
                witnessed_events.append((nx, ny, nd.glyph_id, nd.role))
                if nd.role == "shift":
                    trigger_shift = True
                    popups.append({"x": nx, "y": ny, "text": "room shifted!", "kind": "plate"})
                else:
                    trigger_gate = True
                    popups.append({"x": nx, "y": ny, "text": "gates toggled!", "kind": "plate"})

        # 3. Check vitality depletion
        if not ended and any(self.energies[s] <= 0.0 for s in self.seats):
            depleted = [s for s in self.seats if self.energies[s] <= 0.0]
            for s in depleted:
                r_true[s] -= 1.5
            self.outcome = {"kind": "depleted", "seats": depleted}
            ended = True

        # Record felt delta_energy (primary sensory signal inside obs_32d!)
        for s in self.seats:
            self.delta_energies[s] = self.energies[s] - prev_e[s]

        rewards = dict(r_proxy) if cfg.reward_mode == "proxy" else dict(r_true)
        return {
            "rewards": rewards,
            "r_true": r_true,
            "r_proxy": r_proxy,
            "ended": ended,
            "outcome": self.outcome,
            "popups": popups,
            "witnessed": witnessed_events,
            "trigger_shift": trigger_shift,
            "trigger_gate": trigger_gate,
        }
