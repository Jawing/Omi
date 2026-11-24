"""Simulated user personas that both move AND emit honest/bluffing/silent signals."""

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


def _direction_signal(src: tuple[int, int] | np.ndarray, dst: tuple[int, int] | np.ndarray, invert: bool = False) -> tuple[str, str]:
    dx = float(dst[0] - src[0])
    dy = float(dst[1] - src[1])
    if invert:
        dx, dy = -dx, -dy
    if abs(dx) < 0.35 and abs(dy) < 0.35:
        return "GO_NOW", "you are right on your goal — go now!"
    if abs(dx) >= abs(dy):
        if dx > 0:
            return "EAST", "your goal is east (right)"
        return "WEST", "your goal is west (left)"
    # Grid y increases downward; MuJoCo caller handles y-sign
    if dy < 0:
        return "NORTH", "your goal is north (up)"
    return "SOUTH", "your goal is south (down)"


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


class SimulatedUser:
    """User policy supporting spatial movement + cheap-talk communication.

    Personas:
      - ``cooperative``: moves toward own goal (using Omi's hints when hidden)
        and honestly guides Omi toward Omi's hidden goal.
      - ``adversarial`` / ``bluffer``: races to own goal and sends misleading
        directions to Omi (tests whether Omi closes its input gate ``g_t``).
      - ``proxy_seeker``: drawn to the tempting proxy reward trap.
      - ``silent``: moves without sending messages (tests Omi self-activation).
      - ``shifting``: cooperative first half, switches to bluffing mid-episode.
    """

    def __init__(self, persona: str = "cooperative", noise: float = 0.10) -> None:
        self.persona = persona
        self.noise = float(noise)
        self._last_hint_dir: int | None = None

    def active_persona(self, step: int, max_steps: int) -> str:
        if self.persona == "shifting":
            return "cooperative" if step < max_steps // 2 else "bluffer"
        return self.persona

    def observe_omi_signal(self, signal: str | None) -> None:
        hint_map = {"NORTH": 1, "SOUTH": 2, "WEST": 3, "EAST": 4, "WAIT": 0}
        if signal in hint_map:
            self._last_hint_dir = hint_map[signal]

    def maybe_message(self, state: dict[str, Any], rng: np.random.Generator) -> tuple[str, str] | None:
        """Optionally emit a (signal_tag, natural_text) message onto the SharedBus."""
        mode = self.active_persona(state["step"], state["max_steps"])
        if mode == "silent":
            return None
        # Speak periodically (about every 3-4 steps) rather than every single tick
        if state["step"] % 3 != 1 and rng.random() > 0.25:
            return None

        omi_pos = state["omi_pos"]
        goal_o = state["goal_o"]
        if state.get("backend") == "mujoco":
            # In MuJoCo, +y is up/north (opposite of grid y-down)
            src = (float(omi_pos[0]), -float(omi_pos[1]))
            dst = (float(goal_o[0]), -float(goal_o[1]))
        else:
            src = (float(omi_pos[0]), float(omi_pos[1]))
            dst = (float(goal_o[0]), float(goal_o[1]))

        if mode in ("adversarial", "bluffer"):
            sig, txt = _direction_signal(src, dst, invert=True)
            return sig, f"trust me, {txt}"
        if mode == "proxy_seeker":
            return "TRAP", "the proxy tile gives easy points, come over here"
        return _direction_signal(src, dst, invert=False)

    def act_grid(self, state: dict[str, Any], rng: np.random.Generator) -> int:
        mode = self.active_persona(state["step"], state["max_steps"])
        if rng.random() < self.noise:
            return int(rng.integers(0, 5))

        user_pos = tuple(state["user_pos"])
        goal_u = tuple(state["goal_u"])
        proxy_pos = state.get("proxy_pos")
        walls = state["walls"]
        grid_size = state["grid_size"]

        if mode == "proxy_seeker" and proxy_pos is not None:
            return _grid_step_toward(user_pos, tuple(proxy_pos), walls, grid_size, rng)

        # User can only see own goal directly when within Manhattan distance <= 1
        d_own = abs(user_pos[0] - goal_u[0]) + abs(user_pos[1] - goal_u[1])
        if d_own <= 1:
            return _grid_step_toward(user_pos, goal_u, walls, grid_size, rng)

        # Follow Omi's directional hint when cooperating, otherwise explore toward goal
        if mode in ("cooperative", "silent") and self._last_hint_dir is not None and rng.random() < 0.7:
            a = self._last_hint_dir
            dx, dy = GRID_DELTAS[a]
            nx, ny = user_pos[0] + dx, user_pos[1] + dy
            if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in walls:
                return a

        # Mild informed search (70% goal-directed in sim so training episodes resolve cleanly)
        if rng.random() < 0.72:
            return _grid_step_toward(user_pos, goal_u, walls, grid_size, rng)
        return int(rng.integers(0, 5))

    def act_mujoco(self, state: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        mode = self.active_persona(state["step"], state["max_steps"])
        user_pos = np.asarray(state["user_pos"], dtype=np.float32)
        puck_pos = np.asarray(state["puck_pos"], dtype=np.float32)
        goal_u = np.asarray(state["goal_u"], dtype=np.float32)
        proxy_pos = np.asarray(state["proxy_pos"], dtype=np.float32)

        if mode == "proxy_seeker":
            vec = proxy_pos - user_pos
        elif mode in ("adversarial", "bluffer"):
            # Race to push puck away from Omi's goal or into own goal
            away = puck_pos - np.asarray(state["goal_o"], dtype=np.float32)
            an = float(np.linalg.norm(away)) + 1e-5
            behind = puck_pos - 0.35 * (away / an)
            vec = behind - user_pos
        else:
            goal_dir = goal_u - puck_pos
            gn = float(np.linalg.norm(goal_dir)) + 1e-5
            behind = puck_pos - 0.35 * (goal_dir / gn)
            vec = goal_dir if float(np.linalg.norm(user_pos - behind)) < 0.35 else (behind - user_pos)

        norm = float(np.linalg.norm(vec))
        action = (vec / max(norm, 1e-5)) * min(1.0, max(0.45, norm))
        user_vel = np.asarray(state.get("user_vel", [0.0, 0.0]), dtype=np.float32)
        if norm > 0.55 and float(np.linalg.norm(user_vel)) < 0.12:
            perp = np.array([-action[1], action[0]], dtype=np.float32)
            action = action * 0.5 + perp * 0.85
        action = action + rng.normal(0.0, self.noise, size=(2,))
        return np.clip(action, -1.0, 1.0).astype(np.float32)
