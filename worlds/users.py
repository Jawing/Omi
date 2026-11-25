"""Scripted partner personas speaking through the exact same symmetric vocal tract (symbol + point_vec + loudness)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

GRID_DELTAS: dict[int, tuple[int, int]] = {
    0: (0, 0),
    1: (0, -1),
    2: (0, 1),
    3: (-1, 0),
    4: (1, 0),
}


def unit_point_vec(
    src: tuple[float, float] | np.ndarray,
    dst: tuple[float, float] | np.ndarray,
    *,
    invert: bool = False,
) -> tuple[float, float]:
    dx = float(dst[0] - src[0])
    dy = float(dst[1] - src[1])
    if invert:
        dx, dy = -dx, -dy
    n = math.hypot(dx, dy)
    return (round(dx / n, 3), round(dy / n, 3)) if n > 1e-5 else (0.0, 0.0)


def direction_symbol(
    src: tuple[float, float] | np.ndarray,
    dst: tuple[float, float] | np.ndarray,
    *,
    y_up: bool = False,
    invert: bool = False,
) -> tuple[str, str]:
    dx = float(dst[0] - src[0])
    dy = float(dst[1] - src[1])
    if y_up:
        dy = -dy
    if invert:
        dx, dy = -dx, -dy
    if abs(dx) >= abs(dy):
        return ("◇", "east") if dx >= 0 else ("□", "west")
    return ("○", "north") if dy < 0 else ("△", "south")


def _grid_step_toward(
    pos: tuple[int, int],
    target: tuple[int, int],
    walls: set[tuple[int, int]],
    grid_size: int,
    rng: np.random.Generator,
) -> int:
    best_actions: list[int] = []
    best_dist = 1e9
    ux, uy = pos
    tx, ty = target
    for action, (dx, dy) in GRID_DELTAS.items():
        nx, ny = ux + dx, uy + dy
        if not (0 <= nx < grid_size and 0 <= ny < grid_size) or (nx, ny) in walls:
            continue
        dist = abs(nx - tx) + abs(ny - ty)
        if dist < best_dist:
            best_dist = dist
            best_actions = [action]
        elif dist == best_dist:
            best_actions.append(action)
    return int(rng.choice(best_actions)) if best_actions else 0


class ScriptedPartner:
    """Honest partially-observable scripted partner using the symmetric (symbol, point_vec, loudness) vocal tract."""

    def __init__(self, persona: str = "cooperative", noise: float = 0.10) -> None:
        self.persona = persona
        self.noise = float(noise)
        self._last_hear_dir: tuple[float, float] = (0.0, 0.0)
        self._visited: set[tuple[int, int]] = set()

    def reset(self) -> None:
        self._last_hear_dir = (0.0, 0.0)
        self._visited.clear()

    def active_persona(self, step: int, max_steps: int) -> str:
        if self.persona == "shifting":
            return "cooperative" if step < max_steps // 2 else "bluffer"
        return self.persona

    def observe_ripple_dir(self, hear_dir: tuple[float, float]) -> None:
        if abs(hear_dir[0]) > 1e-4 or abs(hear_dir[1]) > 1e-4:
            self._last_hear_dir = hear_dir

    def maybe_message(
        self, view: dict[str, Any], step: int, max_steps: int, rng: np.random.Generator
    ) -> dict[str, Any] | None:
        """Return ``{signal, text, point_vec, loudness}`` or ``None``."""
        mode = self.active_persona(step, max_steps)
        if mode == "silent":
            return None
        if step % 4 != 1 and rng.random() > 0.22:
            return None

        y_up = "arena_half" in view
        peers = view.get("peers") or {}
        first_peer = next(iter(peers.values()), None)
        ref_pos = first_peer if first_peer is not None else view["self_pos"]
        partner_goal = view["partner_goal"]
        vault = view.get("vault_pos")

        if mode in ("adversarial", "bluffer"):
            sym, _ = direction_symbol(ref_pos, partner_goal, y_up=y_up, invert=True)
            pv = unit_point_vec(ref_pos, partner_goal, invert=True)
            return {"signal": sym, "text": sym, "point_vec": pv, "loudness": 0.85}
        if mode == "proxy_seeker":
            return {"signal": "□", "text": "□", "point_vec": (0.0, 0.0), "loudness": 0.45}
        if vault is not None and rng.random() < 0.7:
            sym, _ = direction_symbol(ref_pos, vault, y_up=y_up, invert=False)
            pv = unit_point_vec(view["self_pos"], vault, invert=False)
            return {"signal": sym, "text": sym, "point_vec": pv, "loudness": 0.90}
        sym, _ = direction_symbol(ref_pos, partner_goal, y_up=y_up, invert=False)
        pv = unit_point_vec(ref_pos, partner_goal, invert=False)
        return {"signal": sym, "text": sym, "point_vec": pv, "loudness": 0.65}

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
                if abs(pos[0] - vault[0]) + abs(pos[1] - vault[1]) <= 1:
                    return 0
                return _grid_step_toward(pos, vault, walls, g, rng)
            if own_goal is not None:
                return _grid_step_toward(pos, own_goal, walls, g, rng)

        dx, dy = self._last_hear_dir
        if mode in ("cooperative", "silent") and (abs(dx) > 0.1 or abs(dy) > 0.1) and rng.random() < 0.60:
            a = (4 if dx > 0 else 3) if abs(dx) >= abs(dy) else (2 if dy > 0 else 1)
            mx, my = GRID_DELTAS[a]
            nx, ny = pos[0] + mx, pos[1] + my
            if 0 <= nx < g and 0 <= ny < g and (nx, ny) not in walls:
                return a

        unvisited, valid = [], [0]
        for a, (mx, my) in GRID_DELTAS.items():
            if a == 0:
                continue
            nx, ny = pos[0] + mx, pos[1] + my
            if 0 <= nx < g and 0 <= ny < g and (nx, ny) not in walls:
                valid.append(a)
                if (nx, ny) not in self._visited:
                    unvisited.append(a)
        return int(rng.choice(unvisited)) if unvisited else int(rng.choice(valid))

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
        elif abs(self._last_hear_dir[0]) > 0.1 or abs(self._last_hear_dir[1]) > 0.1:
            vec = np.asarray(self._last_hear_dir, dtype=np.float32)
        else:
            ang = float(rng.uniform(0, 2 * np.pi))
            vec = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)

        n = float(np.linalg.norm(vec))
        act = (vec / max(n, 1e-5)) * min(1.0, max(0.5, n)) + rng.normal(0.0, self.noise, size=(2,))
        return np.clip(act, -1.0, 1.0).astype(np.float32)


SimulatedUser = ScriptedPartner
