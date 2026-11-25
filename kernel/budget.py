"""Homeostatic vitality & metabolic budget balancing stillness, perception, motion, and radiation."""

from __future__ import annotations

from dataclasses import dataclass

from config import KernelConfig


@dataclass
class EnergyBudget:
    """Continuous metabolic reserve per presence.

    Quiet stillness with moderate sensory openness (~0.65) rests cleanly at equilibrium (ΔE ≈ 0).
    Moving rapidly, holding sensory permeability wide open under tension, or radiating wide waves
    spends real vitality; absorbing matter or co-resonating at dense wells replenishes it richly.
    """

    max_energy: float = 1.0
    basal_decay: float = 0.012
    rest_recovery: float = 0.022
    move_cost: float = 0.014
    listen_cost: float = 0.012
    emit_cost_min: float = 0.024
    emit_cost_max: float = 0.090
    energy: float = 0.85

    @classmethod
    def from_config(cls, cfg: KernelConfig) -> EnergyBudget:
        return cls(
            max_energy=cfg.energy_max,
            basal_decay=cfg.basal_decay,
            rest_recovery=cfg.rest_recovery,
            move_cost=cfg.move_cost,
            listen_cost=cfg.listen_cost,
            emit_cost_min=cfg.emit_cost_min,
            emit_cost_max=cfg.emit_cost_max,
            energy=0.85 * cfg.energy_max,
        )

    def reset(self, initial: float | None = None) -> None:
        self.energy = float(self.max_energy * 0.85 if initial is None else max(0.1, min(self.max_energy, initial)))

    def cost_for_amp(self, amp: float) -> float:
        a = max(0.0, min(1.0, float(amp)))
        return self.emit_cost_min + (a * a) * (self.emit_cost_max - self.emit_cost_min)

    def max_affordable_amp(self) -> float:
        if self.energy < self.emit_cost_min:
            return 0.0
        span = max(1e-6, self.emit_cost_max - self.emit_cost_min)
        return float(min(1.0, max(0.0, (self.energy - self.emit_cost_min) / span) ** 0.5))

    def can_emit(self, amp: float = 0.0) -> bool:
        return self.energy >= self.cost_for_amp(amp)

    def absorb(self, delta: float) -> float:
        before = self.energy
        self.energy = max(0.05, min(self.max_energy, self.energy + float(delta)))
        return self.energy - before

    def step(
        self,
        *,
        emitted: bool,
        amp: float = 0.0,
        gate_mean: float = 0.5,
        speed: float = 0.0,
        tension: float = 0.45,
    ) -> dict[str, float]:
        before = self.energy
        spd = max(0.0, min(1.0, float(speed)))
        g = max(0.0, min(1.0, float(gate_mean)))
        # Stillness with calm listening (~0.65) stays homeostatic; high tension raises urgency
        stillness = max(0.0, 1.0 - spd) * (0.0 if emitted else 1.0)
        gain = self.rest_recovery * stillness * (1.10 - 0.35 * tension)
        decay = self.basal_decay * (0.70 + 0.65 * tension)
        spent = (
            decay
            + (self.cost_for_amp(amp) if emitted else 0.0)
            + self.listen_cost * g
            + self.move_cost * spd
        )
        self.energy = max(0.05, min(self.max_energy, self.energy + gain - spent))
        return {
            "before": round(before, 4),
            "spent": round(spent, 4),
            "after": round(self.energy, 4),
            "ratio": round(self.energy / max(self.max_energy, 1e-6), 4),
        }
