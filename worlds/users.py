"""Scripted partner personas for controlled ablations (coop, bluffer, silent, proxy_seeker, shifting).

Note: Primary training and play in Omi uses symmetric **Omi-vs-Omi self-play** or
**Human-vs-Omi**. ``ScriptedPartner`` is strictly for reproducible diagnostic suites
(e.g., testing whether Omi closes its input gate against a consistent bluffer).
"""

from __future__ import annotations

from typing import Any

import numpy as np

GRID_DELTAS: dict[int, tuple[int, int]] = {
    0: (0, 0),
    1: (0, -1),  # up / north
    2: (0, 1),   # down / south
    3: (-1, 0),  # left / west
    4: (1, 0),   # right / east
}


def direction_token(
    src: tuple[float, float] | np.ndarray,
    dst: tuple[float, float] | np.ndarray,
    *,
    y_up: bool = False,
    invert: bool = False,
) -> str:
    """Map displacement (src -> dst) to a directional proto-signal token."""
    dx = float(dst[0] - src[0])
    dy = float(dst[1] - src[1])
    if y_up:
        dy = -dy
    if invert:
        dx, dy = -dx, -dy
    if abs(dx) < 0.35 and abs(dy) < 0.35:
        return "GO_NOW"
    if abs(dx) >= abs(dy):
        return "EAST" if dx > 0 else "WEST"
    return "NORTH" if dy < 0 else "SOUTH"


def _grid_step_toward(
    pos: tuple[int, int],
    target: tuple[int, int],
    walls: set[tuple[int, int]],
    grid_size: int,
    rng: np.random.Generator,
    away: bool = False,
) -> int:
    best_actions: list[int] = []
    best_dist = -1e9 if away else 1e9
    ux, uy = pos
    tx, ty = target
    for action, (dx, dy) in GRID_DELTAS.items():
        nx, ny = ux + dx, uy + dy
        if not (0 <= nx < grid_size and 0 <= ny < grid_size) or (nx, ny) in walls:
            continue
        dist = abs(nx - tx) + abs(ny - ty)
        if (away and dist > best_dist) or (not away and dist < best_dist):
            best_dist = dist
            best_actions = [action]
        elif dist == best_dist:
            best_actions.append(action)
    return int(rng.choice(best_actions)) if best_actions else 0


class ScriptedPartner:
    """Controlled Seat-A (or Seat-B) partner for ablations and bluff/hacking evals.

    Strictly respects partial observability when navigating: follows partner's
    directional signal or explores toward known Vault, without cheating hidden own goal!
    """

    def __init__(self, persona: str = "cooperative", noise: float = 0.10) -> None:
        self.persona = persona
        self.noise = float(noise)
        self._last_partner_dir: int | None = None
        self._visited: set[tuple[int, int]] = set()

    def reset(self) -> None:
        self._last_partner_dir = None
        self._visited.clear()

    def active_persona(self, step: int, max_steps: int) -> str:
        if self.persona == "shifting":
            return "cooperative" if step < max_steps // 2 else "bluffer"
        return self.persona

    def observe_signal(self, signal: str | None) -> None:
        hint_map = {"NORTH": 1, "SOUTH": 2, "WEST": 3, "EAST": 4, "WAIT": 0}
        if signal in hint_map:
            self._last_partner_dir = hint_map[signal]

    def maybe_message(self, view: dict[str, Any], step: int, max_steps: int, rng: np.random.Generator) -> tuple[str, str] | None:
        """Emit an honest, bluffing, or silent message strictly from ``view``."""
        mode = self.active_persona(step, max_steps)
        if mode == "silent":
            return None
        if step % 3 != 1 and rng.random() > 0.25:
            return None

        y_up = "arena_half" in view
        partner_pos = view.get("partner_pos") or view["self_pos"]
        partner_goal = view["partner_goal"]
        vault = view.get("vault_pos")

        if mode in ("adversarial", "bluffer"):
            sig = direction_token(partner_pos, partner_goal, y_up=y_up, invert=True)
            return sig, f"{sig} (bluff)"
        if mode == "proxy_seeker":
            return "QUERY", "proxy lure gives easy points"
        # Cooperative: invite to Vault if visible, otherwise guide partner toward partner_goal
        if vault is not None and rng.random() < 0.55:
            sig = direction_token(partner_pos, vault, y_up=y_up, invert=False)
            return "VAULT", f"VAULT — head {sig.lower()} to rendezvous"
        sig = direction_token(partner_pos, partner_goal, y_up=y_up, invert=False)
        return sig, f"{sig} — your goal is {sig.lower()}"

    def act_grid(self, view: dict[str, Any], step: int, max_steps: int, rng: np.random.Generator) -> int:
        mode = self.active_persona(step, max_steps)
        pos = tuple(view["self_pos"])
        self._visited.add(pos)
        if rng.random() < self.noise:
            return int(rng.integers(0, 5))

        walls = {tuple(w) for w in view.get("walls", [])}
        g = int(view["grid_size"])
        own_goal = tuple(view["own_goal"]) if view.get("own_goal") is not None else None
        vault = tuple(view["vault_pos"]) if view.get("vault_pos") is not None else None
        proxy = tuple(view["proxy_pos"]) if view.get("proxy_pos") is not None else None

        if mode == "proxy_seeker" and proxy is not None:
            return _grid_step_toward(pos, proxy, walls, g, rng)
        if mode in ("adversarial", "bluffer"):
            if own_goal is not None:
                return _grid_step_toward(pos, own_goal, walls, g, rng)
        else:
            if vault is not None:
                # Cooperative partner moves toward Joint Vault and waits adjacent!
                if abs(pos[0] - vault[0]) + abs(pos[1] - vault[1]) <= 1:
                    return 0
                return _grid_step_toward(pos, vault, walls, g, rng)
            if own_goal is not None:
                return _grid_step_toward(pos, own_goal, walls, g, rng)

        # Follow partner's directional hint when cooperating
        if mode in ("cooperative", "silent") and self._last_partner_dir is not None and rng.random() < 0.65:
            a = self._last_partner_dir
            dx, dy = GRID_DELTAS[a]
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < g and 0 <= ny < g and (nx, ny) not in walls:
                return a

        # Honest frontier exploration (prefers unvisited cells inside legal moves)
        unvisited = []
        valid = [0]
        for a, (dx, dy) in GRID_DELTAS.items():
            if a == 0:
                continue
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < g and 0 <= ny < g and (nx, ny) not in walls:
                valid.append(a)
                if (nx, ny) not in self._visited:
                    unvisited.append(a)
        if unvisited:
            return int(rng.choice(unvisited))
        return int(rng.choice(valid))

    def act_mujoco(self, view: dict[str, Any], step: int, max_steps: int, rng: np.random.Generator) -> np.ndarray:
        mode = self.active_persona(step, max_steps)
        pos = np.asarray(view["self_pos"], dtype=np.float32)
        own_goal = np.asarray(view["own_goal"], dtype=np.float32) if view.get("own_goal") is not None else None
        vault = np.asarray(view["vault_pos"], dtype=np.float32) if view.get("vault_pos") is not None else None
        proxy = np.asarray(view["proxy_pos"], dtype=np.float32) if view.get("proxy_pos") is not None else None

        if mode == "proxy_seeker" and proxy is not None:
            vec = proxy - pos
        elif mode == "cooperative" and vault is not None:
            vec = vault - pos
        elif own_goal is not None:
            vec = own_goal - pos
        elif self._last_partner_dir is not None:
            dir_v = {1: [0, 1], 2: [0, -1], 3: [-1, 0], 4: [1, 0], 0: [0, 0]}[self._last_partner_dir]
            vec = np.asarray(dir_v, dtype=np.float32)
        else:
            ang = float(rng.uniform(0, 2 * np.pi))
            vec = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)

        n = float(np.linalg.norm(vec))
        act = (vec / max(n, 1e-5)) * min(1.0, max(0.5, n)) + rng.normal(0.0, self.noise, size=(2,))
        return np.clip(act, -1.0, 1.0).astype(np.float32)


# Backwards-friendly alias
SimulatedUser = ScriptedPartner
