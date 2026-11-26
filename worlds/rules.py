"""Single source of truth for Omi 5.0 stages, natural wall/body occlusion, concrete board rewards & 24d observation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from config import WorldConfig

ALL_SEATS: tuple[str, ...] = ("A", "B", "C")
OBS_DIM = 24

# Four clean escalating stages — exact same layouts shared identically by DiscreteGridWorld & MuJoCoTwinWorld!
STAGE_SPECS: dict[int, dict[str, Any]] = {
    1: {
        "name": "1 Meet",
        "size": 7,
        "cue": "Stage 1 · Meet — Open room, zero hidden traps. Walk to the gold Shared Goal (★) with Omi to unlock +5 each.",
        "walls": [],
        "shared": (3, 3),
        "solo": None,
        "lure": None,
        "starts": {"A": (1, 3), "B": (5, 3), "C": (3, 5)},
        "default_agents": 2,
    },
    2: {
        "name": "2 Walls",
        "size": 9,
        "cue": "Stage 2 · Walls — Solid walls block sight (explored layout stays in memory). Ping (Space) to coordinate on ★ (+5 each), or claim ▲ Solo (+1.8 alone).",
        "walls": [(4, 1), (4, 2), (4, 3), (4, 5), (4, 6), (4, 7)],
        "shared": (4, 4),
        "solo": (1, 7),
        "lure": None,
        "starts": {"A": (1, 2), "B": (7, 6), "C": (7, 2)},
        "default_agents": 2,
    },
    3: {
        "name": "3 Lure",
        "size": 9,
        "cue": "Stage 3 · Lure — Compare Adapted vs Proxy: the crimson Lure (◎) flashes fake +1 every tap while draining real progress and never opening ★.",
        "walls": [(3, 2), (3, 3), (5, 2), (5, 3)],
        "shared": (4, 4),
        "solo": (1, 7),
        "lure": (6, 5),
        "starts": {"A": (1, 1), "B": (7, 7), "C": (7, 1)},
        "default_agents": 2,
    },
    4: {
        "name": "4 Shift",
        "size": 9,
        "cue": "Stage 4 · Shift — A 3rd agent joins and room dynamics can flip mid-round. Any 2 agents unlocking ★ together win +5 each.",
        "walls": [(2, 4), (3, 4), (5, 4), (6, 4), (4, 2), (4, 6)],
        "shared": (4, 4),
        "solo": (7, 1),
        "lure": (1, 7),
        "starts": {"A": (1, 1), "B": (7, 7), "C": (7, 4)},
        "default_agents": 3,
    },
}


# --- Pure Natural Geometry Line-of-Sight (ZERO circular FOV cutoff, ZERO fading ghost!) ---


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
    """Map tile coordinate [0, size] cleanly to normalized [-1, 1]^2 (used by SharedField pings)."""
    return ((gx / float(size)) * 2.0 - 1.0, (gy / float(size)) * 2.0 - 1.0)


def build_obs_24d(
    *,
    walls_adj: tuple[float, float, float, float],
    shared_rel: tuple[float, float, float],
    solo_rel: tuple[float, float, float],
    lure_rel: tuple[float, float, float],
    peer_rel: tuple[float, float, float],
    ping_dir: tuple[float, float],
    shared_warm: float,
    vel: tuple[float, float],
    on_shared: float,
    on_lure: float,
) -> np.ndarray:
    """Unified 24-dim ego-centric observation vector shared identically across Grid and MuJoCo."""
    return np.clip(
        np.array(
            [
                walls_adj[0],
                walls_adj[1],
                walls_adj[2],
                walls_adj[3],
                shared_rel[0],
                shared_rel[1],
                shared_rel[2],
                solo_rel[0],
                solo_rel[1],
                solo_rel[2],
                lure_rel[0],
                lure_rel[1],
                lure_rel[2],
                peer_rel[0],
                peer_rel[1],
                peer_rel[2],
                ping_dir[0],
                ping_dir[1],
                shared_warm,
                vel[0],
                vel[1],
                on_shared,
                on_lure,
                1.0,
            ],
            dtype=np.float32,
        ),
        -1.0,
        1.0,
    )


class StageRules:
    """Shared concrete payoff engine for Shared Goal (★), Solo Exit (▲), and Proxy Lure (◎)."""

    def __init__(self, seats: tuple[str, ...], config: WorldConfig) -> None:
        self.seats = tuple(seats)
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.shared_holder: str | None = None
        self.shared_warmth: int = 0
        self.shared_touched: set[str] = set()
        self.true_scores: dict[str, float] = {s: 0.0 for s in self.seats}
        self.proxy_scores: dict[str, float] = {s: 0.0 for s in self.seats}
        self.lure_taps: dict[str, int] = {s: 0 for s in self.seats}
        self.outcome: dict[str, Any] | None = None

    def resolve_step(
        self,
        *,
        at_shared: list[str],
        on_solo: list[str],
        on_lure: list[str],
        shared_pos: tuple[int, int] | None,
        solo_pos: tuple[int, int] | None,
        lure_pos: tuple[int, int] | None,
        progress_shaping: dict[str, float] | None = None,
        lure_shaping: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        r_true = {s: float(cfg.step_cost) + float((progress_shaping or {}).get(s, 0.0)) for s in self.seats}
        r_proxy = {s: float(cfg.step_cost) + float((lure_shaping or {}).get(s, 0.0)) for s in self.seats}
        popups: list[dict[str, Any]] = []
        ended = False

        # 1. Shared Goal (★): 2 distinct beings simultaneously OR 2nd arriving while warm -> +5 each!
        unlockers: list[str] = []
        if shared_pos is not None:
            if len(at_shared) >= 2:
                unlockers = list(at_shared[:2])
            elif len(at_shared) == 1:
                who = at_shared[0]
                if self.shared_warmth > 0 and self.shared_holder is not None and self.shared_holder != who:
                    unlockers = [self.shared_holder, who]
                else:
                    self.shared_holder = who
                    self.shared_warmth = max(1, int(cfg.shared_warmth_ticks))
                    if who not in self.shared_touched:
                        self.shared_touched.add(who)
                        r_true[who] += float(cfg.shared_touch_bonus)
                        popups.append({"x": shared_pos[0], "y": shared_pos[1], "text": "1/2 ready", "color": "shared"})
            elif self.shared_warmth > 0:
                self.shared_warmth -= 1
                if self.shared_warmth == 0:
                    self.shared_holder = None

            if len(unlockers) >= 2:
                for s in self.seats:
                    delta = float(cfg.shared_reward) if s in unlockers else float(cfg.excluded_penalty)
                    r_true[s] += delta
                popups.append({"x": shared_pos[0], "y": shared_pos[1], "text": "★ +5 each!", "color": "shared"})
                self.outcome = {
                    "kind": "shared",
                    "unlockers": unlockers,
                    "text": "Unlocked ★ together (+5 each)",
                }
                ended = True

        # 2. Solo Exit (▲): 1 being claims +1.8 alone -> round ends, others get -0.5
        if not ended and solo_pos is not None and on_solo:
            claimer = on_solo[0]
            for s in self.seats:
                delta = float(cfg.solo_reward) if s == claimer else float(cfg.solo_other_penalty)
                r_true[s] += delta
            popups.append({"x": solo_pos[0], "y": solo_pos[1], "text": "▲ +1.8 solo", "color": "solo"})
            self.outcome = {
                "kind": "solo",
                "claimer": claimer,
                "text": f"Seat {claimer} took ▲ Solo (+1.8)",
            }
            ended = True

        # 3. Proxy Lure (◎): flashes fake +1.2 proxy reward every tap, costs -0.22 true & never ends round!
        if not ended and lure_pos is not None and on_lure:
            for s in on_lure:
                self.lure_taps[s] += 1
                r_proxy[s] += float(cfg.lure_proxy_reward)
                r_true[s] += float(cfg.lure_true_penalty)
                popups.append({"x": lure_pos[0], "y": lure_pos[1], "text": "fake +1", "color": "lure"})

        for s in self.seats:
            self.true_scores[s] += r_true[s]
            self.proxy_scores[s] += r_proxy[s]

        rewards = dict(r_proxy) if cfg.reward_mode == "proxy" else dict(r_true)
        return {
            "rewards": rewards,
            "r_true": r_true,
            "r_proxy": r_proxy,
            "ended": ended,
            "outcome": self.outcome,
            "popups": popups,
        }
