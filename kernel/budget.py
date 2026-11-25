"""Balanced finite energy/bandwidth reserve making silence, whisper-vs-shout, and selective gating real."""

from __future__ import annotations

from dataclasses import dataclass

from config import KernelConfig


@dataclass
class EnergyBudget:
    """Metabolic/bandwidth budget per seat.

    With ``recharge=0.16``, ``move_cost=0.05``, and ``listen_cost=0.12``:
      - Moving with attention gate wide open (``g=1.0``) slowly drains ``-0.01/tick``,
        creating real metabolic incentive to close the gate on silence or bluffers.
      - Speaking scales continuously with loudness ``a in [0, 1]`` from cheap local
        whisper (``speak_cost_min=0.12``) to expensive map-wide shout (``speak_cost_max=0.36``).
    """

    max_energy: float = 1.0
    recharge: float = 0.16
    speak_cost_min: float = 0.12
    speak_cost_max: float = 0.36
    listen_cost: float = 0.12
    move_cost: float = 0.05
    energy: float = 1.0

    @classmethod
    def from_config(cls, cfg: KernelConfig) -> EnergyBudget:
        return cls(
            max_energy=cfg.energy_max,
            recharge=cfg.energy_recharge,
            speak_cost_min=cfg.speak_cost_min,
            speak_cost_max=cfg.speak_cost_max,
            listen_cost=cfg.listen_cost,
            move_cost=cfg.move_cost,
            energy=cfg.energy_max,
        )

    def reset(self) -> None:
        self.energy = self.max_energy

    def cost_for_loudness(self, loudness: float) -> float:
        a = max(0.0, min(1.0, float(loudness)))
        return self.speak_cost_min + a * (self.speak_cost_max - self.speak_cost_min)

    def max_affordable_loudness(self) -> float:
        if self.energy < self.speak_cost_min:
            return 0.0
        span = max(1e-6, self.speak_cost_max - self.speak_cost_min)
        return max(0.0, min(1.0, (self.energy - self.speak_cost_min) / span))

    def can_speak(self, loudness: float = 0.0) -> bool:
        return self.energy >= self.cost_for_loudness(loudness)

    def step(
        self,
        *,
        spoke: bool,
        gate: float,
        moved: bool,
        loudness: float = 0.5,
    ) -> dict[str, float]:
        """Recharge then deduct bandwidth costs; return energy telemetry."""
        before = self.energy
        spent = (
            (self.cost_for_loudness(loudness) if spoke else 0.0)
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
