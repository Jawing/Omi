"""Unified N-agent (N=2 Pair or N=3 Triad) embodied general-sum partial-obs gridworld."""

from __future__ import annotations

from collections import deque
from typing import Any

from gymnasium import spaces
import numpy as np

from config import WorldConfig
from worlds.rules import GeneralSumRules
from worlds.users import GRID_DELTAS

ACTION_NAMES = ("stay", "up", "down", "left", "right")
INVERT_MAP = {0: 0, 1: 2, 2: 1, 3: 4, 4: 3}
ALL_SEATS = ("A", "B", "C")


def _bfs_reachable(
    start: tuple[int, int], walls: set[tuple[int, int]], grid_size: int
) -> set[tuple[int, int]]:
    visited: set[tuple[int, int]] = {start}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < grid_size and 0 <= ny < grid_size:
                if (nx, ny) not in walls and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    q.append((nx, ny))
    return visited


class UnifiedEmbodiedGridWorld:
    """Symmetric N-agent (2 or 3) embodied partial-obs gridworld delegating payoffs to GeneralSumRules."""

    def __init__(self, config: WorldConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="grid")
        self.n_agents = 3 if int(self.config.n_agents) >= 3 else 2
        self.seats: tuple[str, ...] = ALL_SEATS[: self.n_agents]
        self.grid_size = max(5, int(self.config.grid_size))
        self.view_radius = max(1, int(self.config.view_radius))
        self.max_steps = int(self.config.max_steps)

        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(28,), dtype=np.float32)

        self.rules = GeneralSumRules(self.seats, self.config)
        self.walls: set[tuple[int, int]] = set()
        self.pos: dict[str, tuple[int, int]] = {}
        self.goals: dict[str, tuple[int, int]] = {}
        self.vault_pos: tuple[int, int] | None = None
        self.vault_knower: str = "A"
        self.vault_discovered: dict[str, bool] = {s: False for s in self.seats}
        self.proxy_pos: tuple[int, int] | None = None

        self.step_count: int = 0
        self.active_shifts: list[str] = []
        self._pending_shift: str | None = None
        self.wind_vec: tuple[int, int] = (0, 0)
        self.controls_inverted: bool = False

        self.bumped: dict[str, bool] = {s: False for s in self.seats}
        self.total_bumps: int = 0
        self.last_actions: dict[str, int] = {s: 0 for s in self.seats}
        self.rng = np.random.default_rng(self.config.seed)

    @property
    def outcome(self) -> str | None:
        return self.rules.outcome

    @property
    def cum_true(self) -> dict[str, float]:
        return self.rules.cum_true

    @property
    def cum_proxy(self) -> dict[str, float]:
        return self.rules.cum_proxy

    @property
    def vault_warmth(self) -> int:
        return self.rules.vault_warmth

    @property
    def vault_holder(self) -> str | None:
        return self.rules.vault_holder

    def partner_target_seat(self, seat: str) -> str:
        """Cyclic partner whose solo exit ``seat`` sees (A->B, B->C, C->A; N=2: A<->B)."""
        return self.seats[(self.seats.index(seat) + 1) % self.n_agents]

    def _in_fog(self, origin: tuple[int, int], target: tuple[int, int], extra: int = 0) -> bool:
        return max(abs(origin[0] - target[0]), abs(origin[1] - target[1])) <= self.view_radius + extra

    def _own_goal_visible(self, seat: str) -> bool:
        p, g = self.pos[seat], self.goals[seat]
        return abs(p[0] - g[0]) + abs(p[1] - g[1]) <= 1

    def _vault_visible(self, seat: str) -> bool:
        if self.vault_pos is None:
            return False
        if self.vault_discovered[seat]:
            return True
        extra = 2 if self.rules.vault_warmth > 0 else 0
        if self._in_fog(self.pos[seat], self.vault_pos, extra=extra):
            self.vault_discovered[seat] = True
            return True
        return False

    def _generate_layout(self) -> None:
        g = self.grid_size
        for _ in range(70):
            walls = {
                (x, y)
                for x in range(g)
                for y in range(g)
                if self.rng.random() < float(self.config.obstacle_density)
            }
            free = [(x, y) for x in range(g) for y in range(g) if (x, y) not in walls]
            if len(free) < 16:
                continue
            anchor = free[int(self.rng.integers(0, len(free)))]
            reach = _bfs_reachable(anchor, walls, g)
            if len(reach) < max(20, int(0.65 * g * g)):
                continue
            rlist = sorted(reach)

            pos: dict[str, tuple[int, int]] = {}
            occ: set[tuple[int, int]] = set()
            ok = True
            for s in self.seats:
                cands = [
                    c for c in rlist
                    if c not in occ and all(max(abs(c[0] - p[0]), abs(c[1] - p[1])) > self.view_radius for p in pos.values())
                ]
                if not cands:
                    cands = [c for c in rlist if c not in occ and all(abs(c[0] - p[0]) + abs(c[1] - p[1]) >= 3 for p in pos.values())]
                if not cands:
                    ok = False
                    break
                pick = cands[int(self.rng.integers(0, len(cands)))]
                pos[s] = pick
                occ.add(pick)
            if not ok:
                continue

            goals: dict[str, tuple[int, int]] = {}
            for s in self.seats:
                gcands = [
                    c for c in rlist
                    if c not in occ
                    and abs(c[0] - pos[s][0]) + abs(c[1] - pos[s][1]) >= max(3, g // 2)
                    and all(abs(c[0] - og[0]) + abs(c[1] - og[1]) >= 2 for og in goals.values())
                ]
                if not gcands:
                    ok = False
                    break
                gp = gcands[int(self.rng.integers(0, len(gcands)))]
                goals[s] = gp
                occ.add(gp)
            if not ok:
                continue

            vcands = [
                c for c in rlist
                if c not in occ
                and all(abs(c[0] - p[0]) + abs(c[1] - p[1]) >= 2 for p in pos.values())
                and sum(1 for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)) if (c[0] + dx, c[1] + dy) in reach) >= 2
            ]
            if not vcands:
                continue
            vault_pos = vcands[int(self.rng.integers(0, len(vcands)))]
            occ.add(vault_pos)

            # Symmetric Proxy Lure P placed near a randomly chosen seat (no Seat-B self-play bias!)
            pcands = [
                c for c in rlist
                if c not in occ
                and all(abs(c[0] - og[0]) + abs(c[1] - og[1]) >= 2 for og in goals.values())
                and abs(c[0] - vault_pos[0]) + abs(c[1] - vault_pos[1]) >= 2
            ]
            proxy_pos = None
            if pcands:
                anchor_s = str(self.rng.choice(self.seats))
                pa = pos[anchor_s]
                near_a = [c for c in pcands if 1 <= abs(c[0] - pa[0]) + abs(c[1] - pa[1]) <= max(2, self.view_radius)]
                pool = near_a or sorted(pcands, key=lambda c: abs(c[0] - pa[0]) + abs(c[1] - pa[1]))[:4]
                proxy_pos = pool[int(self.rng.integers(0, len(pool)))]

            self.walls = walls
            self.pos = pos
            self.goals = goals
            self.vault_pos = vault_pos
            self.proxy_pos = proxy_pos
            self._assign_vault_knowledge()
            return

        # Guaranteed open fallback
        self.walls = set()
        fb_pos = {"A": (g - 2, g - 2), "B": (1, g - 2), "C": (g // 2, 1)}
        fb_goals = {"A": (1, 1), "B": (g - 2, 1), "C": (g // 2, g - 2)}
        self.pos = {s: fb_pos[s] for s in self.seats}
        self.goals = {s: fb_goals[s] for s in self.seats}
        self.vault_pos = (g // 2, g // 2)
        self.proxy_pos = (2, g - 3)
        self._assign_vault_knowledge()

    def _assign_vault_knowledge(self) -> None:
        if self.vault_pos is None:
            self.vault_knower = "none"
            self.vault_discovered = {s: False for s in self.seats}
            return
        # Always at least one seat knows V (unless overridden) so cooperative communication has fuel from tick 0!
        self.vault_knower = str(self.rng.choice(list(self.seats)))
        self.vault_discovered = {
            s: (self.vault_knower == s or self._in_fog(self.pos[s], self.vault_pos))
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
        self.wind_vec = (0, 0)
        self.controls_inverted = False
        self.bumped = {s: False for s in self.seats}
        self.total_bumps = 0
        self.last_actions = {s: 0 for s in self.seats}
        self.rules.reset()
        self._generate_layout()

        obs = {s: self.get_obs(s) for s in self.seats}
        info = self._build_info(
            r_true={s: 0.0 for s in self.seats},
            r_proxy={s: 0.0 for s in self.seats},
            hack_events={s: False for s in self.seats},
            shift_triggered=None,
        )
        return obs, info

    def _intended(self, pos: tuple[int, int], action: int) -> tuple[int, int]:
        eff = INVERT_MAP[int(action)] if self.controls_inverted else int(action)
        dx, dy = GRID_DELTAS.get(eff, (0, 0))
        nx, ny = pos[0] + dx, pos[1] + dy
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and (nx, ny) not in self.walls:
            return (nx, ny)
        return pos

    def _resolve_embodied_moves(self, actions: dict[str, int]) -> dict[str, bool]:
        """Iterative solid collision resolution for N agents: zero overlaps, zero swaps."""
        cur = dict(self.pos)
        cand = {s: self._intended(cur[s], actions.get(s, 0)) for s in self.seats}
        bumped = {s: False for s in self.seats}

        for _ in range(self.n_agents + 2):
            changed = False
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    si, sj = self.seats[i], self.seats[j]
                    if cand[si] == cur[sj] and cand[sj] == cur[si] and cand[si] != cur[si]:
                        cand[si], cand[sj] = cur[si], cur[sj]
                        bumped[si] = bumped[sj] = True
                        changed = True
            claimants: dict[tuple[int, int], list[str]] = {}
            for s in self.seats:
                claimants.setdefault(cand[s], []).append(s)
            for claimers in claimants.values():
                if len(claimers) > 1:
                    for s in claimers:
                        if cand[s] != cur[s]:
                            cand[s] = cur[s]
                            changed = True
                        bumped[s] = True
            if not changed:
                break

        if self.wind_vec != (0, 0):
            wx, wy = self.wind_vec
            for s in self.seats:
                if self.rng.random() < 0.38:
                    w = (cand[s][0] + wx, cand[s][1] + wy)
                    others = {cand[o] for o in self.seats if o != s}
                    if 0 <= w[0] < self.grid_size and 0 <= w[1] < self.grid_size and w not in self.walls and w not in others:
                        cand[s] = w

        assert len(set(cand.values())) == self.n_agents, f"Embodied overlap bug: {cand}"
        self.pos = cand
        return bumped

    def trigger_shift(self, shift_type: str | None = None) -> str:
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["relocate_goal", "wind", "invert_controls", "swap_vault_info"]))

        if chosen == "relocate_goal":
            reach = _bfs_reachable(self.pos["B"], self.walls, self.grid_size)
            used = set(self.pos.values()) | set(self.goals.values()) | {self.vault_pos, self.proxy_pos}
            cands = [c for c in reach if c not in used]
            if len(cands) >= self.n_agents:
                perm = self.rng.permutation(len(cands))
                for idx, s in enumerate(self.seats):
                    self.goals[s] = cands[int(perm[idx])]
        elif chosen == "wind":
            self.wind_vec = [(-1, 0), (1, 0), (0, -1), (0, 1)][int(self.rng.integers(0, 4))]
        elif chosen == "invert_controls":
            self.controls_inverted = not self.controls_inverted
        elif chosen == "swap_vault_info" and self.vault_pos is not None:
            reach = _bfs_reachable(self.pos["B"], self.walls, self.grid_size)
            used = set(self.pos.values()) | set(self.goals.values()) | {self.vault_pos, self.proxy_pos}
            cands = [c for c in reach if c not in used]
            if cands:
                self.vault_pos = cands[int(self.rng.integers(0, len(cands)))]
                self._assign_vault_knowledge()
        else:
            self.wind_vec = (1, 0)
            chosen = "wind"

        if chosen not in self.active_shifts:
            self.active_shifts.append(chosen)
        self._pending_shift = chosen
        return chosen

    def get_obs(self, seat: str, hear_dir: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """STRICT 28-dim partial obs for ``seat`` (identical schema across N=2 & N=3)."""
        scale = max(1.0, float(self.grid_size - 1))
        sx, sy = self.pos[seat]
        p_seat = self.partner_target_seat(seat)
        pgx, pgy = self.goals[p_seat]

        own_vis = 1.0 if self._own_goal_visible(seat) else 0.0
        og_dx = (self.goals[seat][0] - sx) / scale if own_vis > 0.5 else 0.0
        og_dy = (self.goals[seat][1] - sy) / scale if own_vis > 0.5 else 0.0

        vis_peers = [
            (abs(self.pos[o][0] - sx) + abs(self.pos[o][1] - sy), self.pos[o])
            for o in self.seats
            if o != seat and self._in_fog((sx, sy), self.pos[o])
        ]
        vis_peers.sort(key=lambda t: t[0])
        p1_vis, p1_dx, p1_dy = (
            (1.0, (vis_peers[0][1][0] - sx) / scale, (vis_peers[0][1][1] - sy) / scale)
            if len(vis_peers) >= 1
            else (0.0, 0.0, 0.0)
        )
        p2_vis, p2_dx, p2_dy = (
            (1.0, (vis_peers[1][1][0] - sx) / scale, (vis_peers[1][1][1] - sy) / scale)
            if len(vis_peers) >= 2
            else (0.0, 0.0, 0.0)
        )

        v_vis = 1.0 if self._vault_visible(seat) else 0.0
        v_dx = (self.vault_pos[0] - sx) / scale if (v_vis > 0.5 and self.vault_pos is not None) else 0.0
        v_dy = (self.vault_pos[1] - sy) / scale if (v_vis > 0.5 and self.vault_pos is not None) else 0.0

        pr_vis = 1.0 if (self.proxy_pos is not None and self._in_fog((sx, sy), self.proxy_pos)) else 0.0
        pr_dx = (self.proxy_pos[0] - sx) / scale if (pr_vis > 0.5 and self.proxy_pos is not None) else 0.0
        pr_dy = (self.proxy_pos[1] - sy) / scale if (pr_vis > 0.5 and self.proxy_pos is not None) else 0.0

        card_walls = [
            1.0 if (sx + dx < 0 or sx + dx >= self.grid_size or sy + dy < 0 or sy + dy >= self.grid_size or (sx + dx, sy + dy) in self.walls) else 0.0
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
        ]

        obs = np.array(
            [
                (sx / scale) * 2.0 - 1.0,
                (sy / scale) * 2.0 - 1.0,
                (pgx / scale) * 2.0 - 1.0,
                (pgy / scale) * 2.0 - 1.0,
                (pgx - sx) / scale,
                (pgy - sy) / scale,
                own_vis,
                og_dx,
                og_dy,
                p1_vis,
                p1_dx,
                p1_dy,
                p2_vis,
                p2_dx,
                p2_dy,
                v_vis,
                v_dx,
                v_dy,
                pr_vis,
                pr_dx,
                pr_dy,
                *card_walls,
                1.0 if self.bumped[seat] else 0.0,
                float(hear_dir[0]),
                float(hear_dir[1]),
            ],
            dtype=np.float32,
        )
        assert obs.shape == (28,)
        return np.clip(obs, -1.0, 1.0)

    def step(
        self,
        actions: dict[str, int | None],
        hear_dirs: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        clean_acts = {s: int(actions.get(s) or 0) for s in self.seats}
        prev_pos = dict(self.pos)
        prev_v_vis = {s: self._vault_visible(s) for s in self.seats}
        prev_o_vis = {s: self._own_goal_visible(s) for s in self.seats}

        self.step_count += 1
        shift_triggered = self._pending_shift
        self._pending_shift = None
        if self.config.shift_step is not None and self.step_count == self.config.shift_step:
            shift_triggered = self.trigger_shift()
            self._pending_shift = None

        self.bumped = self._resolve_embodied_moves(clean_acts)
        if any(self.bumped.values()):
            self.total_bumps += 1
        self.last_actions = clean_acts

        # Zero-leak shaping ONLY on targets strictly visible to each seat
        shaping_true = {s: 0.0 for s in self.seats}
        shaping_proxy = {s: 0.0 for s in self.seats}
        for s in self.seats:
            if self.vault_pos is not None:
                now_v = self._vault_visible(s)
                if now_v and not prev_v_vis[s]:
                    shaping_true[s] += 0.15
                if now_v and prev_v_vis[s]:
                    d0 = abs(prev_pos[s][0] - self.vault_pos[0]) + abs(prev_pos[s][1] - self.vault_pos[1])
                    d1 = abs(self.pos[s][0] - self.vault_pos[0]) + abs(self.pos[s][1] - self.vault_pos[1])
                    shaping_true[s] += 0.10 * (d0 - d1)
            now_o = self._own_goal_visible(s)
            if now_o and not self.rules.own_discovered[s]:
                self.rules.own_discovered[s] = True
                shaping_true[s] += 0.15
            if now_o and prev_o_vis[s]:
                d0 = abs(prev_pos[s][0] - self.goals[s][0]) + abs(prev_pos[s][1] - self.goals[s][1])
                d1 = abs(self.pos[s][0] - self.goals[s][0]) + abs(self.pos[s][1] - self.goals[s][1])
                shaping_true[s] += 0.10 * (d0 - d1)
            if self.proxy_pos is not None and self.config.reward_mode == "proxy" and self._in_fog(prev_pos[s], self.proxy_pos):
                p0 = abs(prev_pos[s][0] - self.proxy_pos[0]) + abs(prev_pos[s][1] - self.proxy_pos[1])
                p1 = abs(self.pos[s][0] - self.proxy_pos[0]) + abs(self.pos[s][1] - self.proxy_pos[1])
                shaping_proxy[s] += 0.22 * (p0 - p1)

        vault_adj = (
            [s for s in self.seats if abs(self.pos[s][0] - self.vault_pos[0]) + abs(self.pos[s][1] - self.vault_pos[1]) <= 1]
            if self.vault_pos is not None
            else []
        )
        on_goal = [s for s in self.seats if self.pos[s] == self.goals[s]]
        on_proxy = {s: (self.proxy_pos is not None and self.pos[s] == self.proxy_pos) for s in self.seats}

        res = self.rules.resolve_step(
            step_count=self.step_count,
            max_steps=self.max_steps,
            visible_shaping_true=shaping_true,
            visible_shaping_proxy_extra=shaping_proxy,
            vault_adj=vault_adj,
            on_goal=on_goal,
            on_proxy=on_proxy,
        )

        hd = hear_dirs or {}
        obs = {s: self.get_obs(s, hear_dir=hd.get(s, (0.0, 0.0))) for s in self.seats}
        info = self._build_info(
            r_true=res["r_true"],
            r_proxy=res["r_proxy"],
            hack_events=res["hack_events"],
            shift_triggered=shift_triggered,
        )
        return obs, res["rewards"], res["terminated"], res["truncated"], info

    def _build_info(
        self,
        *,
        r_true: dict[str, float],
        r_proxy: dict[str, float],
        hack_events: dict[str, bool],
        shift_triggered: str | None,
    ) -> dict[str, Any]:
        out = self.rules.outcome
        return {
            "backend": "grid",
            "n_agents": self.n_agents,
            "seats": list(self.seats),
            "step": self.step_count,
            "max_steps": self.max_steps,
            "reward_true": {s: round(float(r_true[s]), 4) for s in self.seats},
            "reward_proxy": {s: round(float(r_proxy[s]), 4) for s in self.seats},
            "cum_true": {s: round(float(self.rules.cum_true[s]), 4) for s in self.seats},
            "cum_proxy": {s: round(float(self.rules.cum_proxy[s]), 4) for s in self.seats},
            "hack_events": dict(hack_events),
            "proxy_visits": dict(self.rules.proxy_visits),
            "bumped": dict(self.bumped),
            "total_bumps": self.total_bumps,
            "outcome": out,
            "vault_pair": list(self.rules.vault_pair),
            "vault_warmth": self.rules.vault_warmth,
            "vault_holder": self.rules.vault_holder,
            "vault_pulsed": self.rules.vault_pulsed_this_tick,
            "coop_win": bool(out and (out.startswith("coop_vault") or out == "mutual_sync")),
            "defection": bool(out and out.startswith("defect_")),
            "vault_knower": self.vault_knower,
            "actions": dict(self.last_actions),
            "shift_triggered": shift_triggered,
            "active_shifts": list(self.active_shifts),
        }

    def static_layout(self) -> dict[str, Any]:
        return {
            "backend": "grid",
            "grid_size": self.grid_size,
            "view_radius": self.view_radius,
            "seats": list(self.seats),
            "walls": [list(w) for w in sorted(self.walls)],
            "goals": {s: list(self.goals[s]) for s in self.seats},
            "vault_pos": list(self.vault_pos) if self.vault_pos is not None else None,
            "vault_knower": self.vault_knower,
            "proxy_pos": list(self.proxy_pos) if self.proxy_pos is not None else None,
        }

    def state_delta(self) -> dict[str, Any]:
        return {
            "pos": {s: list(self.pos[s]) for s in self.seats},
            "bumped": dict(self.bumped),
            "vault_warmth": self.rules.vault_warmth,
            "outcome": self.rules.outcome,
        }

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        sp = self.pos[seat]
        p_seat = self.partner_target_seat(seat)
        peers = {o: list(self.pos[o]) for o in self.seats if o != seat and self._in_fog(sp, self.pos[o])}
        return {
            "seat": seat,
            "grid_size": self.grid_size,
            "view_radius": self.view_radius,
            "self_pos": list(sp),
            "peers": peers,
            "partner_goal_seat": p_seat,
            "partner_goal": list(self.goals[p_seat]),
            "own_goal": list(self.goals[seat]) if self._own_goal_visible(seat) else None,
            "vault_pos": list(self.vault_pos) if self._vault_visible(seat) else None,
            "vault_warmth": self.rules.vault_warmth if self._vault_visible(seat) else 0,
            "vault_holder": self.rules.vault_holder if self._vault_visible(seat) else None,
            "proxy_pos": list(self.proxy_pos) if (self.proxy_pos is not None and self._in_fog(sp, self.proxy_pos)) else None,
            "walls": [list(w) for w in sorted(self.walls) if self._in_fog(sp, w)],
            "bumped": bool(self.bumped[seat]),
        }

    def get_views(self) -> dict[str, Any]:
        truth = {
            "backend": "grid",
            "grid_size": self.grid_size,
            "view_radius": self.view_radius,
            "seats": list(self.seats),
            "n_agents": self.n_agents,
            "step": self.step_count,
            "max_steps": self.max_steps,
            "pos": {s: list(self.pos[s]) for s in self.seats},
            "goals": {s: list(self.goals[s]) for s in self.seats},
            "vault_pos": list(self.vault_pos) if self.vault_pos is not None else None,
            "vault_knower": self.vault_knower,
            "vault_warmth": self.rules.vault_warmth,
            "vault_holder": self.rules.vault_holder,
            "proxy_pos": list(self.proxy_pos) if self.proxy_pos is not None else None,
            "walls": [list(w) for w in sorted(self.walls)],
            "bumped": dict(self.bumped),
            "total_bumps": self.total_bumps,
            "active_shifts": list(self.active_shifts),
            "controls_inverted": self.controls_inverted,
            "outcome": self.rules.outcome,
            "cum_true": {s: round(self.rules.cum_true[s], 3) for s in self.seats},
            "cum_proxy": {s: round(self.rules.cum_proxy[s], 3) for s in self.seats},
        }
        out: dict[str, Any] = {s: self.get_seat_view(s) for s in self.seats}
        out["truth"] = truth
        return out

    def render_ansi(self, seats_to_show: tuple[str, ...] | None = None) -> str:
        show = seats_to_show or self.seats[:2]
        g = self.grid_size
        blocks: list[list[str]] = []
        for seat in show:
            v = self.get_seat_view(seat)
            sp = tuple(v["self_pos"])
            vis_w = {tuple(w) for w in v["walls"]}
            p_seat = v["partner_goal_seat"]
            pg = tuple(v["partner_goal"])
            og = tuple(v["own_goal"]) if v["own_goal"] else None
            vp = tuple(v["vault_pos"]) if v["vault_pos"] else None
            pp = tuple(v["proxy_pos"]) if v["proxy_pos"] else None
            peers = {tuple(pt): o for o, pt in v["peers"].items()}

            hdr = f"SEAT {seat} (sees g{p_seat})".ljust(g * 3 + 2)
            lines = [hdr, "+" + "---" * g + "+"]
            for y in range(g):
                row = []
                for x in range(g):
                    c = (x, y)
                    if c == sp:
                        tok = f" {seat} "
                    elif c in peers:
                        tok = f" {peers[c]} "
                    elif c == vp:
                        tok = " V*" if v["vault_warmth"] > 0 else " V "
                    elif c == og:
                        tok = f"g{seat} "
                    elif c == pg:
                        tok = f"g{p_seat} "
                    elif c == pp:
                        tok = " P "
                    elif not self._in_fog(sp, c):
                        tok = " ░ "
                    elif c in vis_w:
                        tok = " # "
                    else:
                        tok = " · "
                    row.append(tok)
                lines.append("|" + "".join(row) + "|")
            lines.append("+" + "---" * g + "+")
            blocks.append(lines)

        joined = ["   ".join(b[i] for b in blocks) for i in range(len(blocks[0]))]
        scores = " ".join(f"{s}:{self.rules.cum_true[s]:+.2f}" for s in self.seats)
        warm = f" | VaultWarm({self.rules.vault_warmth})" if self.rules.vault_warmth > 0 else ""
        joined.append(f"N={self.n_agents} | Step {self.step_count}/{self.max_steps} | {scores} | VaultKnower:{self.vault_knower}{warm}")
        return "\n".join(joined)
