"""Strictly conserved vitality ledger per presence (zero magic recovery, local medium return & gradual budding)."""

from __future__ import annotations

from dataclasses import dataclass

from config import KernelConfig


@dataclass
class EnergyBudget:
    """Conserved metabolic energy store for a single presence.

    Every joule spent on basal metabolism, openness, motion, or collision is returned verbatim as
    ``to_ambient`` (deposited directly into local ``m(x,y)``). Every joule spent radiating a wave
    is returned verbatim as ``to_wave`` (entering the 2D wave PDE + relational ``SharedField``).
    There is zero energy creation from thin air and zero artificial immortality clamp.
    """

    max_energy: float = 1.25
    energy_init: float = 0.66
    energy_dissolve: float = 0.06
    energy_divide: float = 1.06
    energy_birth: float = 0.44
    basal_decay: float = 0.0065
    move_cost: float = 0.0075
    listen_cost: float = 0.0040
    contact_cost: float = 0.040
    emit_cost_min: float = 0.014
    emit_cost_max: float = 0.050
    energy: float = 0.66
    alive: bool = True

    @classmethod
    def from_config(cls, cfg: KernelConfig) -> EnergyBudget:
        return cls(
            max_energy=cfg.energy_cap,
            energy_init=cfg.energy_init,
            energy_dissolve=cfg.energy_dissolve,
            energy_divide=cfg.energy_divide,
            energy_birth=cfg.energy_birth,
            basal_decay=cfg.basal_decay,
            move_cost=cfg.move_cost,
            listen_cost=cfg.listen_cost,
            contact_cost=cfg.contact_cost,
            emit_cost_min=cfg.emit_cost_min,
            emit_cost_max=cfg.emit_cost_max,
            energy=cfg.energy_init,
            alive=True,
        )

    def reset(self, initial: float | None = None, *, alive: bool = True) -> None:
        self.alive = bool(alive)
        if not self.alive:
            self.energy = 0.0
        else:
            val = self.energy_init if initial is None else float(initial)
            self.energy = float(max(0.0, min(self.max_energy, val)))

    def sync_from(self, energy: float, alive: bool) -> None:
        self.alive = bool(alive)
        self.energy = float(max(0.0, min(self.max_energy, energy))) if self.alive else 0.0

    def cost_for_amp(self, amp: float) -> float:
        a = max(0.0, min(1.0, float(amp)))
        return self.emit_cost_min + (a * a) * (self.emit_cost_max - self.emit_cost_min)

    def max_affordable_amp(self) -> float:
        if not self.alive:
            return 0.0
        usable = self.energy - self.energy_dissolve * 1.15
        if usable < self.emit_cost_min:
            return 0.0
        span = max(1e-6, self.emit_cost_max - self.emit_cost_min)
        return float(min(1.0, max(0.0, (usable - self.emit_cost_min) / span) ** 0.5))

    def can_emit(self, amp: float = 0.0) -> bool:
        return self.alive and (self.energy - self.energy_dissolve * 1.15) >= self.cost_for_amp(amp)

    def metabolic_burn(
        self,
        *,
        gate_mean: float = 0.5,
        speed: float = 0.0,
        contact: bool = False,
        tension: float = 0.45,
    ) -> float:
        """Compute exact non-wave metabolic dissipation (to deposit locally into m(x,y))."""
        if not self.alive or self.energy <= 0.0:
            return 0.0
        spd = max(0.0, min(1.0, float(speed)))
        g = max(0.0, min(1.0, float(gate_mean)))
        raw = (
            self.basal_decay * (0.75 + 0.50 * tension)
            + self.listen_cost * g
            + self.move_cost * spd
            + (self.contact_cost if contact else 0.0)
        )
        return float(min(self.energy, max(0.0, raw)))

    def absorb(self, delta: float) -> tuple[float, float]:
        """Apply ``delta`` energy strictly bounded by ``[0, max_energy]``; return ``(applied, overflow_to_medium)``."""
        if not self.alive:
            return 0.0, max(0.0, float(delta))
        before = self.energy
        target = before + float(delta)
        if target > self.max_energy:
            self.energy = self.max_energy
            return self.energy - before, target - self.max_energy
        if target < 0.0:
            self.energy = 0.0
            return -before, 0.0
        self.energy = target
        return self.energy - before, 0.0

    def step(
        self,
        *,
        emitted: bool,
        amp: float = 0.0,
        gate_mean: float = 0.5,
        speed: float = 0.0,
        contact: bool = False,
        tension: float = 0.45,
    ) -> dict[str, float]:
        """Deduct conserved metabolic + wave costs and return exact accounting ledger."""
        before = self.energy
        if not self.alive:
            return {"before": 0.0, "to_ambient": 0.0, "to_wave": 0.0, "spent": 0.0, "after": 0.0, "ratio": 0.0}

        to_wave = 0.0
        if emitted and amp >= 0.05:
            want_w = self.cost_for_amp(amp)
            to_wave = float(min(max(0.0, self.energy), want_w))
            self.energy -= to_wave

        to_ambient = self.metabolic_burn(gate_mean=gate_mean, speed=speed, contact=contact, tension=tension)
        self.energy = max(0.0, self.energy - to_ambient)
        spent = to_wave + to_ambient
        return {
            "before": round(before, 5),
            "to_ambient": to_ambient,
            "to_wave": to_wave,
            "spent": round(spent, 5),
            "after": round(self.energy, 5),
            "ratio": round(self.energy / max(self.max_energy, 1e-6), 4),
        }
