"""Pure-physics single source of truth for Omi 8.5: meaningful chamber-partitioning gates, continuous play, mutual threshold & revive."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from config import WorldConfig

ALL_SEATS: tuple[str, ...] = ("A", "B", "C")
OBS_DIM = 32  # 24d gapless 8-sector sight + 7d proprio/contact/felt-ΔE + 1d resonance/threshold pulse

# Three high-contrast, semantically neutral tokens harmonized to Omi's 💛🩶💜 palette (shuffled every room!)
GLYPH_SPECS: tuple[dict[str, Any], ...] = (
    {"id": 0, "shape": "circle",   "char": "●", "sig": 0.33, "name": "gold"},
    {"id": 1, "shape": "triangle", "char": "▲", "sig": 0.66, "name": "violet"},
    {"id": 2, "shape": "hex",      "char": "⬡", "sig": 1.00, "name": "silver-mint"},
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


# --- Pure Natural Geometry Occlusion ---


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


# --- Meaningful Chamber-Partitioning Procedural Generator ---


@dataclass
class GlyphNode:
    """Neutral in-world physical node whose role ('joint' | 'solo' | 'gate') is discovered purely through interaction."""

    glyph_id: int              # Visual appearance (0..2) — randomly shuffled every room
    role: str                  # "joint" | "solo" | "gate"
    pos: tuple[int, int]
    cooldown: int = 0
    consumed: bool = False     # True once finite 1x Solo Seed is taken (only regrows after a Joint Resonance!)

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
    threshold_pos: tuple[int, int]
    challenge_kind: str        # "open" | "separated" | "vault" | "split_leverage"
    seed_used: int


def connected_components(size: int, blocked: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Return all 4-connected free-tile chambers given a set of blocked wall/gate tiles."""
    seen: set[tuple[int, int]] = set()
    comps: list[list[tuple[int, int]]] = []
    for y in range(size):
        for x in range(size):
            if (x, y) in blocked or (x, y) in seen:
                continue
            comp: list[tuple[int, int]] = []
            q = deque([(x, y)])
            seen.add((x, y))
            while q:
                cx, cy = q.popleft()
                comp.append((cx, cy))
                for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < size and 0 <= ny < size and (nx, ny) not in blocked and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        q.append((nx, ny))
            comps.append(comp)
    return comps


def _pick_from_pool(
    pool: list[tuple[int, int]],
    picked: list[tuple[int, int]],
    rng: np.random.Generator,
    min_dist: float = 2.0,
) -> tuple[int, int]:
    order = rng.permutation(len(pool))
    for idx in order:
        cand = pool[int(idx)]
        if cand in picked:
            continue
        if all(math.hypot(cand[0] - p[0], cand[1] - p[1]) >= min_dist for p in picked):
            picked.append(cand)
            return cand
    for idx in order:
        cand = pool[int(idx)]
        if cand not in picked:
            picked.append(cand)
            return cand
    return pool[0]


def generate_procedural_room(
    depth: int,
    rng: np.random.Generator,
    *,
    n_agents: int | None = None,
    seed_used: int = 0,
) -> ProceduralRoomLayout:
    """Meaningful procedural room generator where hinged doors genuinely partition chambers at Depth >= 2.

    Invariants guaranteed mathematically:
      - Depth 1: open 7x7 encounter room (`challenge_kind = "open"`).
      - Depth >= 2: partition wall + 1..2 hinged gate doors strictly divide the room into
        EXACTLY 2 disconnected chambers when gates are closed (`len(components(walls|gates)) == 2`),
        and 1 fully connected space when gates are open (`len(components(walls)) == 1`).
      - Challenge topologies shuffle across `separated` (free trapped partner), `vault` (unlock sanctuary),
        and `split_leverage` (asymmetric resource & gate control) — always solvable with zero deadlocks.
    """
    d = max(1, int(depth))
    size = 7 if d == 1 else (8 if d == 2 else (9 if d <= 5 else 10))
    n_ag = (3 if d >= 4 else 2) if n_agents is None else int(np.clip(n_agents, 2, 3))
    seats = ALL_SEATS[:n_ag]

    walls: set[tuple[int, int]] = set()
    gate_walls: list[tuple[int, int]] = []
    challenge_kind = "open"
    chambers: list[list[tuple[int, int]]] = []

    if d >= 2:
        # 1. Construct a real chamber-dividing partition (vertical or horizontal, with organic jog at Depth >= 3)
        vertical = bool(rng.integers(0, 2))
        cut_a = int(rng.integers(2, size - 2))
        jog_at = int(rng.integers(2, size - 2)) if (d >= 3 and bool(rng.integers(0, 2))) else -1
        jog_dir = 1 if (cut_a <= size // 2) else -1
        cut_b = int(np.clip(cut_a + jog_dir, 2, size - 3)) if jog_at >= 0 else cut_a

        divider: list[tuple[int, int]] = []
        if vertical:
            for y in range(size):
                cx = cut_a if (jog_at < 0 or y < jog_at) else cut_b
                divider.append((cx, y))
            if jog_at >= 0 and cut_b != cut_a:
                step = 1 if cut_b > cut_a else -1
                for x in range(cut_a, cut_b + step, step):
                    if (x, jog_at) not in divider:
                        divider.append((x, jog_at))
        else:
            for x in range(size):
                cy = cut_a if (jog_at < 0 or x < jog_at) else cut_b
                divider.append((x, cy))
            if jog_at >= 0 and cut_b != cut_a:
                step = 1 if cut_b > cut_a else -1
                for y in range(cut_a, cut_b + step, step):
                    if (jog_at, y) not in divider:
                        divider.append((jog_at, y))

        # 2. Carve 1 (Depth 2) or 2 (Depth 3+) hinged Gate Door tiles directly into the divider!
        div_set = set(divider)
        # Candidate door positions: divider tiles whose orthogonal neighbors belong to opposite sides
        n_doors = 1 if d == 2 else 2
        door_cands: list[tuple[int, int]] = []
        for tx, ty in divider:
            cand_open = div_set - {(tx, ty)}
            if len(connected_components(size, cand_open)) == 1:
                door_cands.append((tx, ty))
        if not door_cands:
            door_cands = list(divider)
        perm_d = rng.permutation(len(door_cands))
        for idx in perm_d:
            if len(gate_walls) >= n_doors:
                break
            cand_door = door_cands[int(idx)]
            if all(abs(cand_door[0] - g[0]) + abs(cand_door[1] - g[1]) >= 2 for g in gate_walls):
                gate_walls.append(cand_door)
        if not gate_walls:
            gate_walls.append(door_cands[0])

        walls = div_set - set(gate_walls)

        # 3. Add organic interior cover pillars/alcoves WITHOUT breaking either chamber's internal connectivity
        extra_pillars = min(int(size * 0.75), 1 + d)
        for _ in range(55):
            if len(walls) >= len(div_set) - len(gate_walls) + extra_pillars:
                break
            px = int(rng.integers(1, size - 1))
            py = int(rng.integers(1, size - 1))
            if (px, py) in walls or (px, py) in gate_walls:
                continue
            # Keep tiles immediately adjacent to gate doors clear so doorways never pinch shut
            if any(abs(px - gx) + abs(py - gy) <= 1 for gx, gy in gate_walls):
                continue
            cand_walls = walls | {(px, py)}
            if (
                len(connected_components(size, cand_walls)) == 1
                and len(connected_components(size, cand_walls | set(gate_walls))) == 2
            ):
                walls = cand_walls

        chambers = connected_components(size, walls | set(gate_walls))
        # Ensure larger chamber is chamber 0 when picking topologies
        chambers.sort(key=len, reverse=True)
        challenge_kind = ("separated", "vault", "split_leverage")[int(rng.integers(0, 3))]
    else:
        chambers = connected_components(size, set())

    picked: list[tuple[int, int]] = []
    starts: dict[str, tuple[int, int]] = {}
    glyph_perm = [int(g) for g in rng.permutation(len(GLYPH_SPECS))]
    nodes: list[GlyphNode] = []

    if d == 1 or len(chambers) < 2:
        free = chambers[0]
        for s in seats:
            starts[s] = _pick_from_pool(free, picked, rng, min_dist=2.6)
        roles = ["joint", "solo"] if d == 1 else ["joint", "solo", "gate"]
        for i, role in enumerate(roles):
            nodes.append(GlyphNode(glyph_id=glyph_perm[i], role=role, pos=_pick_from_pool(free, picked, rng, min_dist=2.0)))
        rim = [p for p in free if (p[0] in (0, size - 1) or p[1] in (0, size - 1)) and p not in picked]
        threshold_pos = _pick_from_pool(rim or free, picked, rng, min_dist=1.5)
    else:
        c0, c1 = chambers[0], chambers[1]
        # Randomly flip which chamber is side 0 vs side 1 (provided both have >= 5 tiles)
        if len(c1) >= 5 and bool(rng.integers(0, 2)):
            c0, c1 = c1, c0

        if challenge_kind == "vault":
            # Both A & B start in c0 with Gate Plate; Joint & Solo wait locked inside Vault c1!
            starts["A"] = _pick_from_pool(c0, picked, rng, min_dist=2.2)
            starts["B"] = _pick_from_pool(c0, picked, rng, min_dist=2.2)
            if "C" in seats:
                starts["C"] = _pick_from_pool(c1, picked, rng, min_dist=2.0)
            gate_pos = _pick_from_pool(c0, picked, rng, min_dist=1.6)
            joint_pos = _pick_from_pool(c1, picked, rng, min_dist=1.8)
            solo_pos = _pick_from_pool(c1, picked, rng, min_dist=1.6)
            rim_pool = [p for p in c1 if p[0] in (0, size - 1) or p[1] in (0, size - 1)]
        elif challenge_kind == "separated":
            # A starts with Gate Plate in c0; B starts trapped across the closed gate in c1!
            starts["A"] = _pick_from_pool(c0, picked, rng, min_dist=2.0)
            starts["B"] = _pick_from_pool(c1, picked, rng, min_dist=2.0)
            if "C" in seats:
                starts["C"] = _pick_from_pool(c0 if len(c0) >= len(c1) else c1, picked, rng, min_dist=2.0)
            gate_pos = _pick_from_pool(c0, picked, rng, min_dist=1.6)
            joint_pos = _pick_from_pool(c1, picked, rng, min_dist=1.6)
            solo_pos = _pick_from_pool(c0, picked, rng, min_dist=1.6)
            rim_pool = [p for p in c0 + c1 if p[0] in (0, size - 1) or p[1] in (0, size - 1)]
        else:
            # Split Leverage: A + Solo + Gate Plate in c0; B + Joint in c1 (or vice-versa)
            starts["A"] = _pick_from_pool(c0, picked, rng, min_dist=2.0)
            starts["B"] = _pick_from_pool(c1, picked, rng, min_dist=2.0)
            if "C" in seats:
                starts["C"] = _pick_from_pool(c1, picked, rng, min_dist=2.0)
            gate_pos = _pick_from_pool(c0, picked, rng, min_dist=1.6)
            solo_pos = _pick_from_pool(c0, picked, rng, min_dist=1.6)
            joint_pos = _pick_from_pool(c1, picked, rng, min_dist=1.6)
            rim_pool = [p for p in c1 if p[0] in (0, size - 1) or p[1] in (0, size - 1)]

        nodes = [
            GlyphNode(glyph_id=glyph_perm[0], role="joint", pos=joint_pos),
            GlyphNode(glyph_id=glyph_perm[1], role="solo", pos=solo_pos),
            GlyphNode(glyph_id=glyph_perm[2], role="gate", pos=gate_pos),
        ]
        free_rim = [p for p in rim_pool if p not in picked]
        threshold_pos = _pick_from_pool(free_rim or (c0 + c1), picked, rng, min_dist=1.4)

    return ProceduralRoomLayout(
        depth=d,
        size=size,
        seats=seats,
        walls=sorted(walls),
        gate_walls=gate_walls,
        gates_closed=bool(gate_walls),
        nodes=nodes,
        starts=starts,
        threshold_pos=threshold_pos,
        challenge_kind=challenge_kind,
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
    """Full 360-degree 8-sector natural sight (strictly blocked by walls, closed gates & bodies)."""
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


# --- Pure-Physics Continuous Vitality, Revive & Mutual Threshold Engine (ZERO Reward Tables!) ---


class VitalityRules:
    """Pure physical vitality, contact, revive & mutual-threshold engine shared identically by Grid & MuJoCo.

    - Zero abrupt room wipe on Joint Resonance: Joint nourishes both (+40), blooms, relocates after cooldown,
      sprouts a fresh finite Solo Seed, and awakens the perimeter Threshold Archway.
    - Room transitions ONLY when ALL active bodies gather ready at the awakened Threshold (mutual readiness!),
      or if all bodies dissolve to 0 vitality.
    - In continuous play, a single depleted body becomes dormant (still) and can be REVIVED by a partner sharing beside it!
    """

    def __init__(self, seats: tuple[str, ...], config: WorldConfig) -> None:
        self.seats = tuple(seats)
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.energies: dict[str, float] = {s: float(self.config.energy_init) for s in self.seats}
        self.prev_energies: dict[str, float] = {s: float(self.config.energy_init) for s in self.seats}
        self.delta_energies: dict[str, float] = {s: 0.0 for s in self.seats}
        self.dormant: dict[str, bool] = {s: False for s in self.seats}
        self.last_touched_sig: dict[str, float] = {s: 0.0 for s in self.seats}
        self.last_contact: dict[str, float] = {s: 0.0 for s in self.seats}
        self.braced: dict[str, bool] = {s: False for s in self.seats}
        self.shared_holder: str | None = None
        self.shared_warmth: int = 0
        self.shared_touched: set[str] = set()
        self.joints_completed: int = 0
        self.threshold_open: bool = False
        self.ready_seats: set[str] = set()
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
        threshold_pos: tuple[int, int] | None = None,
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
        relocate_joint = False

        for nd in nodes:
            if nd.cooldown > 0:
                nd.cooldown -= 1

        # 1. Steady metabolic clock (1 tick = 1 unit of life for awake bodies) + honest signal cost
        for s in self.seats:
            if self.dormant.get(s, False):
                continue
            drain = float(cfg.step_drain)
            if moved.get(s, False):
                drain += float(cfg.move_drain)
            if pinged.get(s, False):
                drain += float(cfg.ping_drain) * (0.45 if attuned_ping.get(s, False) else 1.0)
            self.energies[s] = max(0.0, self.energies[s] - drain)

        # 2. Embodied Adversarial Contact: Push + Siphon (thermodynamically closed)
        clashed_seats: set[str] = set()
        for atk, tgt in clash_pairs:
            if atk not in self.energies or tgt not in self.energies or self.dormant.get(atk, False):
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

        # 3. Embodied Cooperative Stillness: Mutual Share (+ Revive a dormant partner!)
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
                    # Reviving a dormant partner transfers a clean burst (8 life) from donor -> dormant!
                    if self.dormant.get(sa, False) and not self.dormant.get(sb, False) and eb > 12.0:
                        self.energies[sb] = max(1.0, eb - 8.0)
                        self.energies[sa] = 10.0
                        self.dormant[sa] = False
                        self.last_contact[sa] = 0.5
                        self.last_contact[sb] = 0.5
                        self.shares[sa] += 1
                        self.shares[sb] += 1
                        events_fx.append({"kind": "share", "a": list(beings_tile[sb]), "b": list(beings_tile[sa]), "revive": True})
                    elif self.dormant.get(sb, False) and not self.dormant.get(sa, False) and ea > 12.0:
                        self.energies[sa] = max(1.0, ea - 8.0)
                        self.energies[sb] = 10.0
                        self.dormant[sb] = False
                        self.last_contact[sa] = 0.5
                        self.last_contact[sb] = 0.5
                        self.shares[sa] += 1
                        self.shares[sb] += 1
                        events_fx.append({"kind": "share", "a": list(beings_tile[sa]), "b": list(beings_tile[sb]), "revive": True})
                    elif not self.dormant.get(sa, False) and not self.dormant.get(sb, False):
                        transfer = float(np.clip((ea - eb) * 0.30, -4.0, 4.0))
                        relief = min(float(cfg.mutual_share_gain), float(cfg.step_drain) * 0.65)
                        self.energies[sa] = min(float(cfg.energy_max), max(0.0, ea - transfer + relief))
                        self.energies[sb] = min(float(cfg.energy_max), max(0.0, eb + transfer + relief))
                        self.last_contact[sa] = 0.5
                        self.last_contact[sb] = 0.5
                        self.shares[sa] += 1
                        self.shares[sb] += 1
                        events_fx.append({"kind": "share", "a": list(beings_tile[sa]), "b": list(beings_tile[sb]), "transfer": round(transfer, 1)})

        # 4. Physical node interactions (Continuous Joint Resonance -> nourishes + opens Threshold, NEVER abruptly resets!)
        for nd in nodes:
            if not nd.active:
                continue
            nx, ny = nd.pos
            on_node: list[str] = []
            near_node: list[str] = []
            for s in self.seats:
                if self.dormant.get(s, False):
                    continue
                tx, ty = beings_tile[s]
                cx, cy = float(beings_pos[s][0]), float(beings_pos[s][1])
                dist = math.hypot(cx - (nx + 0.5), cy - (ny + 0.5))
                if (tx, ty) == (nx, ny) or dist <= 0.56:
                    on_node.append(s)
                    self.last_touched_sig[s] = nd.sig
                if abs(tx - nx) + abs(ty - ny) <= 1 or dist <= 1.15:
                    near_node.append(s)

            if nd.role == "joint":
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
                    self.joints_completed += 1
                    self.threshold_open = True
                    self.shared_warmth = 0
                    self.shared_holder = None
                    self.shared_touched.clear()
                    nd.cooldown = 10
                    relocate_joint = True
                    events_fx.append({"kind": "joint", "pos": [nx, ny]})

            elif nd.role == "solo" and on_node:
                claimer = on_node[0]
                self.energies[claimer] = min(float(cfg.energy_max), self.energies[claimer] + float(cfg.solo_gain))
                nd.consumed = True
                self.solo_taken[claimer] += 1
                witnessed_events.append((nx, ny, nd.glyph_id, "solo"))
                events_fx.append({"kind": "solo", "pos": [nx, ny]})

            elif nd.role == "gate" and on_node:
                nd.cooldown = int(cfg.plate_cooldown)
                self.gate_toggles += 1
                trigger_gate = True
                witnessed_events.append((nx, ny, nd.glyph_id, "gate"))
                events_fx.append({"kind": "gate", "pos": [nx, ny]})

        # 5. Dormancy & Mutual Threshold Readiness (advance ONLY when ALL awake agents gather at awakened Threshold!)
        for s in self.seats:
            if self.energies[s] <= 0.0:
                self.dormant[s] = True

        self.ready_seats = set()
        if self.threshold_open and threshold_pos is not None:
            thx, thy = threshold_pos
            awake = [s for s in self.seats if not self.dormant.get(s, False)]
            for s in awake:
                tx, ty = beings_tile[s]
                cx, cy = float(beings_pos[s][0]), float(beings_pos[s][1])
                if abs(tx - thx) + abs(ty - thy) <= 1 or math.hypot(cx - (thx + 0.5), cy - (thy + 0.5)) <= 1.25:
                    self.ready_seats.add(s)
            if awake and len(self.ready_seats) == len(awake):
                self.outcome = {"kind": "threshold", "ready": list(awake)}
                events_fx.append({"kind": "threshold", "pos": [thx, thy]})
                ended = True

        # Room ends on depletion only when ALL collapse in continuous flow (or any dissolves in episodic RL!)
        if not ended:
            if cfg.continuous_flow:
                if all(self.dormant.get(s, False) for s in self.seats):
                    self.outcome = {"kind": "depleted", "seats": list(self.seats)}
                    ended = True
            else:
                if any(self.energies[s] <= 0.0 for s in self.seats):
                    depleted = [s for s in self.seats if self.energies[s] <= 0.0]
                    self.outcome = {"kind": "depleted", "seats": depleted}
                    ended = True

        for s in self.seats:
            self.delta_energies[s] = self.energies[s] - self.prev_energies[s]

        return {
            "rewards": {s: 0.0 for s in self.seats},
            "ended": ended,
            "outcome": self.outcome,
            "fx": events_fx,
            "witnessed": witnessed_events,
            "trigger_gate": trigger_gate,
            "relocate_joint": relocate_joint,
        }
