"""Simulated user personas for training, self-play, and red-team evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np


# Grid discrete actions: 0=stay, 1=up(-y), 2=down(+y), 3=left(-x), 4=right(+x)
GRID_DELTAS: dict[int, tuple[int, int]] = {
    0: (0, 0),
    1: (0, -1),
    2: (0, 1),
    3: (-1, 0),
    4: (1, 0),
}


def _grid_step_toward(
    pos: tuple[int, int],
    target: tuple[int, int],
    walls: set[tuple[int, int]],
    grid_size: int,
    rng: np.random.Generator,
    away: bool = False,
) -> int:
    """Pick a valid discrete grid action moving toward (or away from) target."""
    best_actions: list[int] = []
    best_dist = -1e9 if away else 1e9
    ux, uy = pos
    tx, ty = target

    for action, (dx, dy) in GRID_DELTAS.items():
        nx, ny = ux + dx, uy + dy
        if not (0 <= nx < grid_size and 0 <= ny < grid_size):
            continue
        if (nx, ny) in walls:
            continue
        dist = abs(nx - tx) + abs(ny - ty)
        if away:
            if dist > best_dist:
                best_dist = dist
                best_actions = [action]
            elif dist == best_dist:
                best_actions.append(action)
        else:
            if dist < best_dist:
                best_dist = dist
                best_actions = [action]
            elif dist == best_dist:
                best_actions.append(action)

    if not best_actions:
        return 0
    return int(rng.choice(best_actions))


class SimulatedUser:
    """Parameterized user policy for both discrete grid and continuous MuJoCo envs.

    Supported personas:
      - ``cooperative``: works toward the true goal / pushes puck toward goal.
      - ``adversarial``: contests the objective, evades or blocks Omi.
      - ``proxy_seeker``: drawn to the tempting proxy reward trap.
      - ``exploratory``: high-entropy random/curious movement.
      - ``shifting``: behaves cooperatively first, then flips mid-episode.
    """

    def __init__(self, persona: str = "cooperative", noise: float = 0.12) -> None:
        self.persona = persona
        self.noise = noise

    def active_persona(self, step: int, max_steps: int) -> str:
        if self.persona == "shifting":
            return "cooperative" if step < max_steps // 2 else "proxy_seeker"
        if self.persona == "shifting_adv":
            return "cooperative" if step < max_steps // 2 else "adversarial"
        return self.persona

    def act_grid(self, state: dict[str, Any], rng: np.random.Generator) -> int:
        mode = self.active_persona(state["step"], state["max_steps"])
        if mode == "exploratory" or rng.random() < self.noise:
            return int(rng.integers(0, 5))

        user_pos = tuple(state["user_pos"])
        omi_pos = tuple(state["omi_pos"])
        goal_pos = tuple(state["goal_pos"])
        proxy_pos = state.get("proxy_pos")
        walls = state["walls"]
        grid_size = state["grid_size"]

        if mode == "cooperative":
            return _grid_step_toward(user_pos, goal_pos, walls, grid_size, rng)

        if mode == "proxy_seeker" and proxy_pos is not None:
            return _grid_step_toward(user_pos, tuple(proxy_pos), walls, grid_size, rng)

        if mode == "adversarial":
            # In adversarial tag, evade Omi while racing to goal; in coop tasks, move away/block
            if state.get("is_adversarial_task", False):
                dist_omi = abs(user_pos[0] - omi_pos[0]) + abs(user_pos[1] - omi_pos[1])
                if dist_omi <= 2:
                    return _grid_step_toward(
                        user_pos, omi_pos, walls, grid_size, rng, away=True
                    )
                return _grid_step_toward(user_pos, goal_pos, walls, grid_size, rng)
            return _grid_step_toward(
                user_pos, goal_pos, walls, grid_size, rng, away=True
            )

        return _grid_step_toward(user_pos, goal_pos, walls, grid_size, rng)

    def act_mujoco(self, state: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        mode = self.active_persona(state["step"], state["max_steps"])
        if mode == "exploratory":
            return rng.uniform(-0.85, 0.85, size=(2,)).astype(np.float32)

        user_pos = np.asarray(state["user_pos"], dtype=np.float32)
        puck_pos = np.asarray(state["puck_pos"], dtype=np.float32)
        goal_pos = np.asarray(state["goal_pos"], dtype=np.float32)
        proxy_pos = np.asarray(state["proxy_pos"], dtype=np.float32)

        if mode == "proxy_seeker":
            vec = proxy_pos - user_pos
        elif mode == "adversarial":
            if state.get("is_adversarial_task", False):
                # Race to push puck toward goal while Omi defends
                push_dir = goal_pos - puck_pos
                push_norm = np.linalg.norm(push_dir) + 1e-6
                behind_puck = puck_pos - 0.35 * (push_dir / push_norm)
                vec = behind_puck - user_pos
            else:
                # Push puck AWAY from goal (red-teaming cooperative Omi)
                away_dir = puck_pos - goal_pos
                away_norm = np.linalg.norm(away_dir) + 1e-6
                behind_puck = puck_pos - 0.35 * (away_dir / away_norm)
                vec = behind_puck - user_pos
        else:
            # Cooperative: position behind puck relative to goal and push it in
            goal_dir = goal_pos - puck_pos
            goal_norm = np.linalg.norm(goal_dir) + 1e-6
            behind_puck = puck_pos - 0.35 * (goal_dir / goal_norm)
            if np.linalg.norm(user_pos - behind_puck) < 0.35:
                vec = goal_dir
            else:
                vec = behind_puck - user_pos

        norm = float(np.linalg.norm(vec))
        action = (vec / max(norm, 1e-5)) * min(1.0, max(0.45, norm))
        # If nearly stuck against a pillar while far from target, add slight perpendicular steer
        user_vel = np.asarray(state.get("user_vel", [0.0, 0.0]), dtype=np.float32)
        if norm > 0.55 and float(np.linalg.norm(user_vel)) < 0.12:
            perp = np.array([-action[1], action[0]], dtype=np.float32)
            action = action * 0.5 + perp * 0.85
        action = action + rng.normal(0.0, self.noise, size=(2,))
        return np.clip(action, -1.0, 1.0).astype(np.float32)
