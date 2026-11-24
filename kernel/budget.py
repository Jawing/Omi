"""Finite energy/bandwidth reserve that makes silence and selective gating natural."""

from __future__ import annotations

from dataclasses import dataclass

from config import KernelConfig


@dataclass
class EnergyBudget:
    """Metabolic/bandwidth budget per agent.

    Every tick recharges a fixed increment; speaking, holding the input gate wide
    open, and moving consume energy. If reserve falls below ``speak_cost``, the
    agent naturally drops to ``<SILENCE>`` until energy recovers—avoiding brittle
    hand-tuned penalty schedules.
    """

    max_energy: float = 1.0
    recharge: float = 0.24
    speak_cost: float = 0.30
    listen_cost: float = 0.08
    move_cost: float = 0.05
    energy: float = 1.0

    @classmethod
    def from_config(cls, cfg: KernelConfig) -> EnergyBudget:
        return cls(
            max_energy=cfg.energy_max,
            recharge=cfg.energy_recharge,
            speak_cost=cfg.speak_cost,
            listen_cost=cfg.listen_cost,
            move_cost=cfg.move_cost,
            energy=cfg.energy_max,
        )

    def reset(self) -> None:
        self.energy = self.max_energy

    def can_speak(self) -> bool:
        return self.energy >= self.speak_cost

    def step(self, *, spoke: bool, gate: float, moved: bool) -> dict[str, float]:
        """Recharge then deduct bandwidth costs; return energy telemetry."""
        before = self.energy
        spent = (
            (self.speak_cost if spoke else 0.0)
            + self.listen_cost * max(0.0, min(1.0, float(gate)))
            + (self.move_cost if moved else 0.0)
        )
        self.energy = max(0.0, min(self.max_energy, self.energy + self.recharge - spent))
        return {
            "before": round(before, 4),
            "spent": round(spent, 4),
            "after": round(self.energy, 4),
            "ratio": round(self.energy / max(self.max_energy, 1e-6), 4),
        }
