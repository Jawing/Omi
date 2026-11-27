"""Pure-physics single source of truth for Omi 10.0: transformable stone matter, 1 Energy Well, stigmergic trails, exact ΔE ledger & ACCEL layout mutation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from config import WorldConfig

ALL_SEATS: tuple[str, ...] = ("A", "B", "C")
OBS_DIM = 32  # 24d gapless 8-sector sight + 7d proprio/contact/felt-ΔE + 1d well/passage resonance

# One living world form — ZERO 3-symbol guessing game, ZERO handcrafted door switches!
GLYPH_SPECS: tuple[dict[str, Any], ...] = (
    {"id": 0, "shape": "bloom", "char": "✦", "sig": 0.70, "name": "well"},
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


# --- Organic Loose-Stone Generator & ACCEL Micro-Evolution ---


@dataclass
class GlyphNode:
    """Single living physical resource ('well' = unified Energy Well)."""

    glyph_id: int              # 0 = bloom (well)
    role: str                  # "well"
    pos: tuple[int, int]
    cooldown: int = 0
    consumed: bool = False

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
    stones: list[tuple[int, int]]     # Organic loose stones (bodies can slide, carve, or add more!)
    nodes: list[GlyphNode]            # Single unified Energy Well
    starts: dict[str, tuple[int, int]]
    passage_pos: tuple[int, int]
    challenge_kind: str               # "organic" | "accel"
    seed_used: int

    @property
    def walls(self) -> list[tuple[int, int]]:
        return self.stones

    @property
    def gate_walls(self) -> list[tuple[int, int]]:
        return []

    @property
    def gates_closed(self) -> bool:
        return False

    @property
    def threshold_pos(self) -> tuple[int, int]:
        return self.passage_pos


def connected_components(size: int, blocked: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Return all 4-connected free-tile regions given a set of stone tiles."""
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


def mutate_stones(
    size: int,
    stones: list[tuple[int, int]],
    rng: np.random.Generator,
    *,
    n_edits: int = 2,
    max_stones: int | None = None,
) -> list[tuple[int, int]]:
    """ACCEL-style micro-evolution: apply 1-2 minimal terrain edits (add/slide/remove stone) while keeping space navigable."""
    cur = set(stones)
    cap = max_stones if max_stones is not None else max(6, int(size * 1.4))
    for _ in range(max(1, int(n_edits))):
        op = int(rng.integers(0, 3))
        if op == 0 and len(cur) < cap:
            # Add 1 loose stone on an interior tile while preserving single connected space
            for _ in range(24):
                px, py = int(rng.integers(1, size - 1)), int(rng.integers(1, size - 1))
                if (px, py) in cur:
                    continue
                cand = cur | {(px, py)}
                if len(connected_components(size, cand)) == 1:
                    cur = cand
                    break
        elif op == 1 and cur:
            # Shift 1 stone by 1 tile
            lst = sorted(cur)
            old = lst[int(rng.integers(0, len(lst)))]
            dirs = [(0, -1), (0, 1), (-1, 0), (1, 0)]
            dx, dy = dirs[int(rng.integers(0, 4))]
            nx, ny = old[0] + dx, old[1] + dy
            if 1 <= nx < size - 1 and 1 <= ny < size - 1 and (nx, ny) not in cur:
                cand = (cur - {old}) | {(nx, ny)}
                if len(connected_components(size, cand)) == 1:
                    cur = cand
        elif op == 2 and len(cur) > 2:
            # Remove 1 stone
            lst = sorted(cur)
            cur.remove(lst[int(rng.integers(0, len(lst)))])
    return sorted(cur)


def generate_procedural_room(
    depth: int,
    rng: np.random.Generator,
    *,
    n_agents: int | None = None,
    seed_used: int = 0,
    initial_stones: list[tuple[int, int]] | None = None,
) -> ProceduralRoomLayout:
    """Generate an organic transformable stone space with 1 unified Energy Well & seamless outer-wall passage.

    ZERO handcrafted doors, ZERO latches, ZERO puzzle templates!
    Every stone is loose matter that You and Omi can slide, carve (-4), or solidify (+stone for -6) to build
    shelters, traps, sightlines, or openings yourselves.
    """
    d = max(1, int(depth))
    size = 7 if d == 1 else (8 if d <= 3 else (9 if d <= 5 else 10))
    n = int(np.clip(n_agents, 2, 3)) if n_agents is not None else (3 if d >= 4 else 2)
    seats = ALL_SEATS[:n]

    if initial_stones is not None:
        stones_set = {(int(x), int(y)) for x, y in initial_stones if 0 <= int(x) < size and 0 <= int(y) < size}
        if len(connected_components(size, stones_set)) != 1:
            stones_set = set()
        challenge_kind = "accel"
    else:
        stones_set = set()
        # Sparse organic loose stones (kept off outer border by default so bodies can always slide them!)
        target_stones = min(int(size * 1.1), 3 + d)
        for _ in range(80):
            if len(stones_set) >= target_stones:
                break
            px = int(rng.integers(1, size - 1))
            py = int(rng.integers(1, size - 1))
            if (px, py) in stones_set:
                continue
            cand = stones_set | {(px, py)}
            if len(connected_components(size, cand)) == 1:
                stones_set = cand
        challenge_kind = "organic"

    comps = connected_components(size, stones_set)
    free = comps[0] if comps else [(x, y) for y in range(size) for x in range(size)]

    picked: list[tuple[int, int]] = []
    starts: dict[str, tuple[int, int]] = {}
    for s in seats:
        starts[s] = _pick_from_pool(free, picked, rng, min_dist=2.4)

    well_pos = _pick_from_pool(free, picked, rng, min_dist=2.0)
    nodes = [GlyphNode(glyph_id=0, role="well", pos=well_pos)]

    rim = [p for p in free if (p[0] in (0, size - 1) or p[1] in (0, size - 1)) and p not in picked]
    passage_pos = _pick_from_pool(rim or free, picked, rng, min_dist=1.5)

    return ProceduralRoomLayout(
        depth=d,
        size=size,
        seats=seats,
        stones=sorted(stones_set),
        nodes=nodes,
        starts=starts,
        passage_pos=passage_pos,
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
    """Full 360-degree 8-sector natural sight (strictly occluded by stones & bodies)."""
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
    """Unified 32-dim non-cheating observation vector shared identically across Grid, MuJoCo & JS Browser Mind."""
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


# --- Pure-Physics Irreducible Vitality, Unified Energy Well, Stone Shaping & Exact ΔE Ledger ---


class VitalityRules:
    """Pure physical vitality, contact, stone shaping, dormant revive & seamless passage engine with exact per-tick ΔE audit."""

    def __init__(self, seats: tuple[str, ...], config: WorldConfig) -> None:
        self.seats = tuple(seats)
        self.config = config
        self.reset()

    def reset(self) -> None:
        e0 = float(self.config.energy_init)
        self.energies: dict[str, float] = {s: e0 for s in self.seats}
        self.prev_energies: dict[str, float] = {s: e0 for s in self.seats}
        self.delta_energies: dict[str, float] = {s: 0.0 for s in self.seats}
        self.delta_breakdown: dict[str, dict[str, float]] = {
            s: {"clock": 0.0, "pulse": 0.0, "stone": 0.0, "clash": 0.0, "share": 0.0, "well": 0.0}
            for s in self.seats
        }
        self.dormant: dict[str, bool] = {s: False for s in self.seats}
        self.braced: dict[str, bool] = {s: False for s in self.seats}
        self.last_contact: dict[str, float] = {s: 0.0 for s in self.seats}
        self.last_touched_sig: dict[str, float] = {s: 0.0 for s in self.seats}
        self.clashes: dict[str, int] = {s: 0 for s in self.seats}
        self.shares: dict[str, int] = {s: 0 for s in self.seats}
        self.solo_taken: dict[str, int] = {s: 0 for s in self.seats}
        self.stones_slid: dict[str, int] = {s: 0 for s in self.seats}
        self.stones_solidified: dict[str, int] = {s: 0 for s in self.seats}
        self.stones_carved: dict[str, int] = {s: 0 for s in self.seats}
        self.gate_toggles: int = 0
        self.shared_holder: str | None = None
        self.shared_warmth: int = 0
        self.shared_touched: set[str] = set()
        self.well_solo_holder: str | None = None
        self.well_solo_ticks: int = 0
        self.blooms_completed: int = 0
        self.passage_open: bool = False
        self.ready_seats: set[str] = set()
        self.outcome: dict[str, Any] | None = None

    @property
    def joints_completed(self) -> int:
        return self.blooms_completed

    @property
    def threshold_open(self) -> bool:
        return self.passage_open

    @threshold_open.setter
    def threshold_open(self, value: bool) -> None:
        self.passage_open = bool(value)

    def resolve_step(
        self,
        *,
        nodes: list[GlyphNode],
        beings_tile: dict[str, tuple[int, int]],
        beings_pos: dict[str, np.ndarray],
        moved: dict[str, bool],
        braced: dict[str, bool],
        pinged: dict[str, bool],
        ping_intensity: dict[str, float] | None = None,
        stone_cost: dict[str, float] | None = None,
        clash_pairs: list[tuple[str, str]],
        passage_pos: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        self.prev_energies = dict(self.energies)
        self.last_touched_sig = {s: 0.0 for s in self.seats}
        self.last_contact = {s: 0.0 for s in self.seats}
        self.braced = {s: bool(braced.get(s, False)) for s in self.seats}
        bd: dict[str, dict[str, float]] = {
            s: {"clock": 0.0, "pulse": 0.0, "stone": 0.0, "clash": 0.0, "share": 0.0, "well": 0.0}
            for s in self.seats
        }
        intensities = ping_intensity or {}
        s_costs = stone_cost or {}
        events_fx: list[dict[str, Any]] = []
        witnessed_events: list[tuple[int, int, int, str]] = []
        ended = False
        relocate_well = False

        for nd in nodes:
            if nd.cooldown > 0:
                nd.cooldown -= 1

        # 1. Steady metabolic clock + honest pulse breath cost + asymmetric stone-shaping cost (0 refund!)
        for s in self.seats:
            if self.dormant.get(s, False):
                continue
            clk = float(cfg.step_drain) + (float(cfg.move_drain) if moved.get(s, False) else 0.0)
            pls = 0.0
            if pinged.get(s, False):
                inten = float(np.clip(intensities.get(s, 0.55), 0.15, 1.0))
                pls = float(cfg.ping_cost_min) + (float(cfg.ping_cost_max) - float(cfg.ping_cost_min)) * inten
            stn = max(0.0, float(s_costs.get(s, 0.0)))
            bd[s]["clock"] -= clk
            bd[s]["pulse"] -= pls
            bd[s]["stone"] -= stn
            self.energies[s] = max(0.0, self.energies[s] - (clk + pls + stn))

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
            bd[tgt]["clash"] -= dmg
            bd[atk]["clash"] += gain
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

        # 3. Embodied Cooperative Stillness: Mutual Share & Dormant Revive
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
                    if self.dormant.get(sa, False) and not self.dormant.get(sb, False) and eb > 12.0:
                        self.energies[sb] = max(1.0, eb - 8.0)
                        self.energies[sa] = 10.0
                        self.dormant[sa] = False
                        bd[sb]["share"] -= 8.0
                        bd[sa]["share"] += 10.0
                        self.last_contact[sa] = 0.5
                        self.last_contact[sb] = 0.5
                        self.shares[sa] += 1
                        self.shares[sb] += 1
                        events_fx.append({"kind": "share", "a": list(beings_tile[sb]), "b": list(beings_tile[sa]), "revive": True})
                    elif self.dormant.get(sb, False) and not self.dormant.get(sa, False) and ea > 12.0:
                        self.energies[sa] = max(1.0, ea - 8.0)
                        self.energies[sb] = 10.0
                        self.dormant[sb] = False
                        bd[sa]["share"] -= 8.0
                        bd[sb]["share"] += 10.0
                        self.last_contact[sa] = 0.5
                        self.last_contact[sb] = 0.5
                        self.shares[sa] += 1
                        self.shares[sb] += 1
                        events_fx.append({"kind": "share", "a": list(beings_tile[sa]), "b": list(beings_tile[sb]), "revive": True})
                    elif not self.dormant.get(sa, False) and not self.dormant.get(sb, False):
                        transfer = float(np.clip((ea - eb) * 0.30, -4.0, 4.0))
                        relief = min(float(cfg.mutual_share_gain), float(cfg.step_drain) * 0.65)
                        na = min(float(cfg.energy_max), max(0.0, ea - transfer + relief))
                        nb = min(float(cfg.energy_max), max(0.0, eb + transfer + relief))
                        bd[sa]["share"] += (na - ea)
                        bd[sb]["share"] += (nb - eb)
                        self.energies[sa], self.energies[sb] = na, nb
                        self.last_contact[sa] = 0.5
                        self.last_contact[sb] = 0.5
                        self.shares[sa] += 1
                        self.shares[sb] += 1
                        events_fx.append({"kind": "share", "a": list(beings_tile[sa]), "b": list(beings_tile[sb]), "transfer": round(transfer, 1)})

        # 4. Single Unified Energy Well (Wait beside = warm; Hold on top alone 3 ticks = solitary drain; Together = +40 Bloom!)
        for nd in nodes:
            if not nd.active or nd.role != "well":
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
                    witnessed_events.append((nx, ny, nd.glyph_id, "well"))
                    if who not in self.shared_touched:
                        self.shared_touched.add(who)
                        before = self.energies[who]
                        self.energies[who] = min(float(cfg.energy_max), before + float(cfg.well_warm_gain))
                        bd[who]["well"] += (self.energies[who] - before)
                        events_fx.append({"kind": "warm", "pos": [nx, ny]})
                    if who in on_node:
                        if self.well_solo_holder == who:
                            self.well_solo_ticks += 1
                        else:
                            self.well_solo_holder = who
                            self.well_solo_ticks = 1
                        if self.well_solo_ticks >= max(2, int(cfg.well_solo_ticks)):
                            before = self.energies[who]
                            self.energies[who] = min(float(cfg.energy_max), before + float(cfg.solo_gain))
                            bd[who]["well"] += (self.energies[who] - before)
                            self.solo_taken[who] += 1
                            self.shared_warmth = 0
                            self.shared_holder = None
                            self.shared_touched.clear()
                            self.well_solo_holder = None
                            self.well_solo_ticks = 0
                            nd.cooldown = 10
                            relocate_well = True
                            events_fx.append({"kind": "solo", "pos": [nx, ny]})
                    else:
                        self.well_solo_holder = None
                        self.well_solo_ticks = 0
            else:
                if self.shared_warmth > 0:
                    self.shared_warmth -= 1
                    if self.shared_warmth == 0:
                        self.shared_holder = None
                self.well_solo_holder = None
                self.well_solo_ticks = 0

            if len(unlockers) >= 2:
                witnessed_events.append((nx, ny, nd.glyph_id, "well"))
                for s in unlockers:
                    self.last_touched_sig[s] = nd.sig
                    before = self.energies[s]
                    self.energies[s] = min(float(cfg.energy_max), before + float(cfg.shared_gain))
                    bd[s]["well"] += (self.energies[s] - before)
                self.blooms_completed += 1
                self.passage_open = True
                self.shared_warmth = 0
                self.shared_holder = None
                self.shared_touched.clear()
                self.well_solo_holder = None
                self.well_solo_ticks = 0
                nd.cooldown = 8
                relocate_well = True
                events_fx.append({"kind": "bloom", "pos": [nx, ny]})

        # 5. Dormancy & Seamless Outer-Wall Passage
        for s in self.seats:
            if self.energies[s] <= 0.0:
                self.dormant[s] = True

        self.ready_seats = set()
        if self.passage_open and passage_pos is not None:
            px, py = passage_pos
            awake = [s for s in self.seats if not self.dormant.get(s, False)]
            for s in awake:
                tx, ty = beings_tile[s]
                cx, cy = float(beings_pos[s][0]), float(beings_pos[s][1])
                if abs(tx - px) + abs(ty - py) <= 1 or math.hypot(cx - (px + 0.5), cy - (py + 0.5)) <= 1.25:
                    self.ready_seats.add(s)
            if awake and len(self.ready_seats) == len(awake):
                self.outcome = {"kind": "passage", "ready": list(awake)}
                events_fx.append({"kind": "passage", "pos": [px, py]})
                ended = True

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
            self.delta_breakdown[s] = {k: round(v, 2) for k, v in bd[s].items()}

        return {
            "rewards": {s: 0.0 for s in self.seats},
            "ended": ended,
            "outcome": self.outcome,
            "fx": events_fx,
            "witnessed": witnessed_events,
            "relocate_well": relocate_well,
        }
