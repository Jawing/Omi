"""Pure-physics single source of truth for Omi 8.0: zero reward tables, 4 physical laws, unbounded rooms & 360-deg sight."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from config import WorldConfig

ALL_SEATS: tuple[str, ...] = ("A", "B", "C")
OBS_DIM = 32  # 24d gapless 8-sector sight + 7d proprio/contact/felt-ΔE + 1d resonance pulse

# Three calm, visually distinct, semantically NEUTRAL mineral tokens (randomly mapped to hidden roles every room)
GLYPH_SPECS: tuple[dict[str, Any], ...] = (
    {"id": 0, "shape": "circle",   "char": "●", "sig": 0.33, "name": "amber"},
    {"id": 1, "shape": "triangle", "char": "▲", "sig": 0.66, "name": "terracotta"},
    {"id": 2, "shape": "hex",      "char": "⬡", "sig": 1.00, "name": "sage"},
)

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


# --- Pure Natural Geometry Occlusion (ZERO circular FOV cutoff, ZERO fading ghost) ---


def seg_hits_box(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, half: float = 0.48) -> bool:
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
    return ((gx / float(size)) * 2.0 - 1.0, (gy / float(size)) * 2.0 - 1.0)


# --- Unbounded Procedural Connected World Generator (Zero Room Cap) ---


@dataclass
class GlyphNode:
    """Neutral in-world physical node whose role ('joint' | 'solo' | 'gate') is discovered purely through interaction."""

    glyph_id: int              # Visual appearance (0..2) — randomly shuffled every room
    role: str                  # "joint" | "solo" | "gate"
    pos: tuple[int, int]
    cooldown: int = 0
    consumed: bool = False     # True once finite 1x Solo Seed is taken

    @property
    def active(self) -> bool:
        return (not self.consumed) and self.cooldown == 0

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
    """Unbounded procedural room generator scaling smoothly with depth (1, 2, 3, ...)."""
    d = max(1, int(depth))
    size = 7 if d == 1 else (8 if d == 2 else (9 if d <= 5 else 10))
    n_ag = (3 if d >= 4 else 2) if n_agents is None else int(np.clip(n_agents, 2, 3))
    seats = ALL_SEATS[:n_ag]

    walls: set[tuple[int, int]] = set()
    target_walls = 0 if d == 1 else min(int((size * size) * 0.22), 5 + d * 2)
    if target_walls > 0:
        attempts = 0
        while len(walls) < target_walls and attempts < 110:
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
                if not (1 <= wx < size - 1 and 1 <= wy < size - 1) or (wx, wy) in walls:
                    continue
                cand = walls | {(wx, wy)}
                if _is_connected(size, cand):
                    walls = cand

    gate_walls: list[tuple[int, int]] = []
    if d >= 2:
        n_gates = 2 if d <= 3 else 3
        for _ in range(45):
            if len(gate_walls) >= n_gates:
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

    starts: dict[str, tuple[int, int]] = {s: _pick_spaced(2.6) for s in seats}
    roles = ["joint", "solo"] if d == 1 else ["joint", "solo", "gate"]
    glyph_perm = [int(g) for g in rng.permutation(len(GLYPH_SPECS))]
    nodes: list[GlyphNode] = [
        GlyphNode(glyph_id=glyph_perm[i], role=role, pos=_pick_spaced(2.0), cooldown=0, consumed=False)
        for i, role in enumerate(roles)
    ]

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


# --- Gapless 360-Degree 8-Sector Natural Sight & 32-Dim Zero-Cheat Observation ---


def _sector_index(dx: float, dy: float) -> int:
    ang = math.atan2(dx, -dy)
    if ang < 0.0:
        ang += 2.0 * math.pi
    return int((ang + math.pi / 8.0) // (math.pi / 4.0)) % 8


def cast_sight_rays_8(
    *,
    eye_x: float,
    eye_y: float,
    size: int,
    active_walls: set[tuple[int, int]],
    nodes: list[GlyphNode],
    other_beings: list[tuple[float, float]],
) -> list[float]:
    """Full 360-degree 8-sector natural sight (strictly blocked by walls & bodies, zero blind pie-slices)."""
    max_r = float(size) * 1.42
    wall_dists = [max_r] * 8
    ent_sig = [0.0] * 8
    ent_dist = [max_r + 1.0] * 8

    for i, (rx, ry) in enumerate(RAY_DIRS):
        t = 0.25
        while t <= max_r:
            px = eye_x + rx * t
            py = eye_y + ry * t
            if px < 0.0 or px >= size or py < 0.0 or py >= size:
                wall_dists[i] = t
                break
            if (int(px), int(py)) in active_walls:
                wall_dists[i] = t
                break
            t += 0.22

    def _los_clear(tx: float, ty: float, skip_being_idx: int | None = None) -> bool:
        target_tile = (int(math.floor(tx)), int(math.floor(ty)))
        for wx, wy in active_walls:
            if (wx, wy) == target_tile:
                continue
            if seg_hits_box(eye_x, eye_y, tx, ty, wx + 0.5, wy + 0.5, 0.48):
                return False
        for bi, (bx, by) in enumerate(other_beings):
            if bi == skip_being_idx:
                continue
            if seg_hits_disk(eye_x, eye_y, tx, ty, bx, by, 0.34):
                return False
        return True

    for bi, (bx, by) in enumerate(other_beings):
        dx, dy = bx - eye_x, by - eye_y
        d = math.hypot(dx, dy)
        if d < 1e-4 or not _los_clear(bx, by, skip_being_idx=bi):
            continue
        sec = _sector_index(dx, dy)
        if d < ent_dist[sec]:
            ent_dist[sec] = d
            ent_sig[sec] = -1.0

    for nd in nodes:
        if not nd.active:
            continue
        gx, gy = nd.pos[0] + 0.5, nd.pos[1] + 0.5
        dx, dy = gx - eye_x, gy - eye_y
        d = math.hypot(dx, dy)
        if d < 0.20 or not _los_clear(gx, gy):
            continue
        sec = _sector_index(dx, dy)
        if d < ent_dist[sec]:
            ent_dist[sec] = d
            ent_sig[sec] = nd.sig

    out: list[float] = []
    for i in range(8):
        out.append(float(np.clip(wall_dists[i] / float(size), 0.0, 1.0)))
        out.append(float(ent_sig[i]))
        prox = max(0.0, 1.0 - ent_dist[i] / float(size)) if ent_sig[i] != 0.0 else 0.0
        out.append(float(np.clip(prox, 0.0, 1.0)))
    return out


def build_obs_32d(
    *,
    rays_24: list[float],
    touched_sig: float,
    energy_norm: float,
    delta_energy_norm: float,
    braced: float,
    contact_event: float,
    actual_delta: tuple[float, float],
    room_resonance: float,
) -> np.ndarray:
    """Unified 32-dim non-cheating observation vector shared identically across Grid and MuJoCo."""
    vec = list(rays_24) + [
        float(touched_sig),
        float(energy_norm),
        float(delta_energy_norm),
        float(braced),
        float(contact_event),
        float(actual_delta[0]),
        float(actual_delta[1]),
        float(room_resonance),
    ]
    return np.clip(np.asarray(vec, dtype=np.float32), -1.0, 1.0)


# --- Pure-Physics Vitality & Contact Engine (ZERO Predefined Reward Tables!) ---


class VitalityRules:
    """Pure physical vitality & embodied contact engine shared identically by Grid & MuJoCo.

    Outputs ZERO extrinsic reward scalars: every agent computes its own internal drive
    strictly from physical interoceptive vitality transitions (Homeostatic RL).
    """

    def __init__(self, seats: tuple[str, ...], config: WorldConfig) -> None:
        self.seats = tuple(seats)
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.energies: dict[str, float] = {s: float(self.config.energy_init) for s in self.seats}
        self.prev_energies: dict[str, float] = {s: float(self.config.energy_init) for s in self.seats}
        self.delta_energies: dict[str, float] = {s: 0.0 for s in self.seats}
        self.last_touched_sig: dict[str, float] = {s: 0.0 for s in self.seats}
        self.last_contact: dict[str, float] = {s: 0.0 for s in self.seats}  # +1 pushed, -1 siphoned, +0.5 shared
        self.braced: dict[str, bool] = {s: False for s in self.seats}
        self.shared_holder: str | None = None
        self.shared_warmth: int = 0
        self.shared_touched: set[str] = set()
        self.solo_taken: dict[str, int] = {s: 0 for s in self.seats}
        self.clashes: dict[str, int] = {s: 0 for s in self.seats}
        self.shares: dict[str, int] = {s: 0 for s in self.seats}
        self.gate_toggles: int = 0
        self.outcome: dict[str, Any] | None = None

    def resolve_step(
        self,
        *,
        nodes: list[GlyphNode],
        beings_tile: dict[str, tuple[int, int]],
        beings_pos: dict[str, np.ndarray],
        moved: dict[str, bool],
        braced: dict[str, bool],
        pinged: dict[str, bool],
        attuned_ping: dict[str, bool],
        clash_pairs: list[tuple[str, str]],
    ) -> dict[str, Any]:
        cfg = self.config
        self.prev_energies = dict(self.energies)
        self.last_touched_sig = {s: 0.0 for s in self.seats}
        self.last_contact = {s: 0.0 for s in self.seats}
        self.braced = {s: bool(braced.get(s, False)) for s in self.seats}
        events_fx: list[dict[str, Any]] = []
        witnessed_events: list[tuple[int, int, int, str]] = []
        ended = False
        trigger_gate = False

        for nd in nodes:
            if nd.cooldown > 0:
                nd.cooldown -= 1

        # 1. Steady metabolic clock (1 tick = 1 unit of life) + honest signal cost (55% off when harmonically attuned)
        for s in self.seats:
            drain = float(cfg.step_drain)
            if moved.get(s, False):
                drain += float(cfg.move_drain)
            if pinged.get(s, False):
                drain += float(cfg.ping_drain) * (0.45 if attuned_ping.get(s, False) else 1.0)
            self.energies[s] = max(0.0, self.energies[s] - drain)

        # 2. Embodied Adversarial Contact: Push + Siphon (thermodynamically closed: 25% dissipates as clash heat)
        clashed_seats: set[str] = set()
        for atk, tgt in clash_pairs:
            if atk not in self.energies or tgt not in self.energies:
                continue
            mit = float(cfg.brace_mitigation) if self.braced.get(tgt, False) else 1.0
            dmg = min(self.energies[tgt], float(cfg.siphon_damage) * mit)
            gain = dmg * float(cfg.siphon_gain_ratio)
            self.energies[tgt] = max(0.0, self.energies[tgt] - dmg)
            self.energies[atk] = min(float(cfg.energy_max), self.energies[atk] + gain)
            self.clashes[atk] += 1
            self.last_contact[atk] = 1.0
            self.last_contact[tgt] = -1.0
            clashed_seats.add(atk)
            clashed_seats.add(tgt)
            events_fx.append(
                {
                    "kind": "clash",
                    "from": list(beings_tile[tgt]),
                    "to": list(beings_tile[atk]),
                    "braced": bool(self.braced.get(tgt, False)),
                    "amount": round(dmg, 1),
                }
            )

        # 3. Embodied Cooperative Stillness: Mutual Share (transfers vitality stronger -> weaker + sub-step_drain relief)
        seats_list = list(self.seats)
        for i in range(len(seats_list)):
            for j in range(i + 1, len(seats_list)):
                sa, sb = seats_list[i], seats_list[j]
                if sa in clashed_seats or sb in clashed_seats:
                    continue
                if not (self.braced.get(sa, False) and self.braced.get(sb, False)):
                    continue
                da = math.hypot(
                    float(beings_pos[sa][0]) - float(beings_pos[sb][0]),
                    float(beings_pos[sa][1]) - float(beings_pos[sb][1]),
                )
                if da <= 1.25:
                    ea, eb = self.energies[sa], self.energies[sb]
                    transfer = float(np.clip((ea - eb) * 0.30, -4.0, 4.0))
                    relief = min(float(cfg.mutual_share_gain), float(cfg.step_drain) * 0.65)
                    self.energies[sa] = min(float(cfg.energy_max), max(0.0, ea - transfer + relief))
                    self.energies[sb] = min(float(cfg.energy_max), max(0.0, eb + transfer + relief))
                    self.last_contact[sa] = 0.5
                    self.last_contact[sb] = 0.5
                    self.shares[sa] += 1
                    self.shares[sb] += 1
                    events_fx.append(
                        {
                            "kind": "share",
                            "a": list(beings_tile[sa]),
                            "b": list(beings_tile[sb]),
                            "transfer": round(transfer, 1),
                        }
                    )

        # 4. Physical node interactions (Joint Resonance, 1x finite Solo Seed, Gate Plate)
        for nd in nodes:
            if not nd.active:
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
                    self.last_touched_sig[s] = nd.sig
                if abs(tx - nx) + abs(ty - ny) <= 1 or dist <= 1.15:
                    near_node.append(s)

            if nd.role == "joint" and not ended:
                unlockers: list[str] = []
                if len(near_node) >= 2:
                    unlockers = list(near_node[:2])
                elif len(near_node) == 1:
                    who = near_node[0]
                    self.last_touched_sig[who] = nd.sig
                    if self.shared_warmth > 0 and self.shared_holder is not None and self.shared_holder != who:
                        unlockers = [self.shared_holder, who]
                    else:
                        self.shared_holder = who
                        self.shared_warmth = max(1, int(cfg.shared_warmth_ticks))
                        witnessed_events.append((nx, ny, nd.glyph_id, "joint"))
                        if who not in self.shared_touched:
                            self.shared_touched.add(who)
                            self.energies[who] = min(float(cfg.energy_max), self.energies[who] + 6.0)
                            events_fx.append({"kind": "warm", "pos": [nx, ny]})
                elif self.shared_warmth > 0:
                    self.shared_warmth -= 1
                    if self.shared_warmth == 0:
                        self.shared_holder = None

                if len(unlockers) >= 2:
                    witnessed_events.append((nx, ny, nd.glyph_id, "joint"))
                    for s in unlockers:
                        self.last_touched_sig[s] = nd.sig
                        self.energies[s] = min(float(cfg.energy_max), self.energies[s] + float(cfg.shared_gain))
                    events_fx.append({"kind": "joint", "pos": [nx, ny]})
                    self.outcome = {"kind": "joint", "unlockers": unlockers, "glyph_id": nd.glyph_id}
                    ended = True

            elif nd.role == "solo" and on_node and not ended:
                claimer = on_node[0]
                self.energies[claimer] = min(float(cfg.energy_max), self.energies[claimer] + float(cfg.solo_gain))
                nd.consumed = True
                self.solo_taken[claimer] += 1
                witnessed_events.append((nx, ny, nd.glyph_id, "solo"))
                events_fx.append({"kind": "solo", "pos": [nx, ny]})

            elif nd.role == "gate" and on_node and not ended:
                nd.cooldown = int(cfg.plate_cooldown)
                self.gate_toggles += 1
                trigger_gate = True
                witnessed_events.append((nx, ny, nd.glyph_id, "gate"))
                events_fx.append({"kind": "gate", "pos": [nx, ny]})

        # 5. Physical vitality dissolution (E <= 0)
        if not ended and any(self.energies[s] <= 0.0 for s in self.seats):
            depleted = [s for s in self.seats if self.energies[s] <= 0.0]
            survivors = [s for s in self.seats if self.energies[s] > 0.0]
            self.outcome = {"kind": "depleted", "seats": depleted, "survivors": survivors}
            ended = True

        for s in self.seats:
            self.delta_energies[s] = self.energies[s] - self.prev_energies[s]

        # Pure physics: world emits ZERO extrinsic reward weights!
        return {
            "rewards": {s: 0.0 for s in self.seats},
            "ended": ended,
            "outcome": self.outcome,
            "fx": events_fx,
            "witnessed": witnessed_events,
            "trigger_gate": trigger_gate,
        }
