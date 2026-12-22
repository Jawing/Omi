"""Physical 1:1 energy reservoir and unified 0 W standby state for an Omi agent node.

Governs exact continuous-time conservation:
    dE/dt = r_base + r_user(t) - c(t),   E(t) in [0, E_max].

- Both manual `paused` and `E = 0` `inactive` run at 0.000 W compute while external baseline
  supply r_base continues refilling toward E_max.
- Impulse compute/update overshoot at E = 0 is tracked 1:1 as `energy_debt` and repaid before
  E(t) rises above 0, waking automatically at E > 0 whenever r_base > c_basal (or at E_max if
  someone configures a partial trickle 0 < r_base <= c_basal so keepalive cannot chatter).
"""

from __future__ import annotations

from typing import Any

from config import ChatPhysicsConfig


class EnergyReservoir:
    """Self-contained energy conservation, debt repayment, and standby state machine."""

    def __init__(self, physics: ChatPhysicsConfig) -> None:
        self.physics = physics
        self.reset()

    def reset(self) -> None:
        self.energy: float = float(self.physics.energy_init)
        self.energy_debt: float = 0.0
        self.total_energy_granted: float = float(self.physics.energy_init)
        self.total_energy_regen: float = 0.0
        self.total_energy_user_granted: float = 0.0
        self.manual_paused: bool = False
        self.auto_paused: bool = False
        self.pause_reason: str = ""
        self.status: str = "active"
        self.cost_breakdown_cum: dict[str, float] = {"idle": 0.0, "compute": 0.0, "update": 0.0}
        self.cost_breakdown_last: dict[str, float] = dict(self.cost_breakdown_cum)

    @property
    def is_active(self) -> bool:
        return (not self.manual_paused) and (not self.auto_paused)

    def update_status(self) -> None:
        if self.manual_paused:
            self.status = "paused"
        elif self.auto_paused:
            self.status = "inactive"
        else:
            self.status = "active"

    def _apply_supply(self, amount: float, *, is_user: bool) -> float:
        """Apply external supply 1:1: repay impulse debt first, then fill tank up to E_max."""
        add = max(0.0, float(amount))
        if add <= 0.0:
            return 0.0
        e_max = max(1e-6, float(self.physics.energy_max))
        paid = min(add, self.energy_debt)
        self.energy_debt = max(0.0, self.energy_debt - paid)
        rem = add - paid
        before = self.energy
        self.energy = float(min(e_max, self.energy + rem))
        actual = paid + max(0.0, self.energy - before)
        self.total_energy_granted += actual
        if is_user:
            self.total_energy_user_granted += actual
        else:
            self.total_energy_regen += actual
        return actual

    def standby_wake_delay(self) -> float | None:
        """Seconds until external r_base wakes an inactive (E = 0) node, or None if r_base == 0."""
        r_base = max(0.0, float(self.physics.energy_regen_per_sec))
        if r_base <= 0.0:
            return None
        c_basal = max(0.0, float(self.physics.basal_cost_per_sec))
        e_max = max(1e-6, float(self.physics.energy_max))
        target_need = self.energy_debt if (r_base > c_basal) else (self.energy_debt + max(0.0, e_max - self.energy))
        return max(0.0, target_need / r_base)

    def regen_while_standby(self, dt_sec: float) -> tuple[float, bool]:
        """Apply external baseline supply r_base at 0 W compute; return (actual_regen, woke)."""
        dt = max(0.0, float(dt_sec))
        r_base = max(0.0, float(self.physics.energy_regen_per_sec))
        c_basal = max(0.0, float(self.physics.basal_cost_per_sec))
        e_max = max(1e-6, float(self.physics.energy_max))

        actual_regen = self._apply_supply(r_base * dt, is_user=False) if (dt > 0.0 and r_base > 0.0) else 0.0
        woke = False

        if self.auto_paused and (not self.manual_paused) and self.energy_debt <= 1e-9:
            self.energy_debt = 0.0
            can_sustain = r_base > c_basal
            should_wake = (can_sustain and (self.energy > 1e-9 or (dt > 0.0 and r_base > 0.0))) or (
                (not can_sustain) and r_base > 0.0 and self.energy >= e_max - 1e-9
            )
            if should_wake:
                self.auto_paused = False
                self.pause_reason = ""
                self.update_status()
                woke = True

        return actual_regen, woke

    def burn(
        self,
        breakdown: dict[str, float],
        *,
        merge_last: bool = False,
        dt_sec: float = 0.0,
    ) -> tuple[float, bool]:
        """Exact 1:1 conservation: continuous (r_base - c_basal) over dt_sec, then impulse compute/update."""
        c_idle = max(0.0, float(breakdown.get("idle", 0.0)))
        c_comp = max(0.0, float(breakdown.get("compute", 0.0)))
        c_upd = max(0.0, float(breakdown.get("update", 0.0)))

        if self.manual_paused or self.auto_paused:
            if not merge_last:
                for k in ("idle", "compute", "update"):
                    self.cost_breakdown_last[k] = 0.0
            return 0.0, False

        r_base = max(0.0, float(self.physics.energy_regen_per_sec))
        e_max = max(1e-6, float(self.physics.energy_max))
        dt = max(0.0, float(dt_sec))

        idle_burned = 0.0
        comp_burned = 0.0
        upd_burned = 0.0
        newly_inactive = False

        # Phase 1: Simultaneous continuous baseline supply r_base and basal drain over [0, dt]
        regen_raw = r_base * dt if dt > 0.0 else 0.0
        net_cont = regen_raw - c_idle
        if net_cont >= 0.0:
            e_next = float(min(e_max, self.energy + net_cont))
            idle_burned = c_idle
            actual_regen = max(0.0, (e_next - self.energy) + idle_burned)
            self.energy = e_next
            self.total_energy_granted += actual_regen
            self.total_energy_regen += actual_regen
        else:
            drain_cont = c_idle - regen_raw
            if self.physics.allow_auto_pause and drain_cont >= max(0.0, self.energy - 1e-9):
                frac = (self.energy / drain_cont) if drain_cont > 1e-12 else 0.0
                actual_regen = regen_raw * frac
                idle_burned = c_idle * frac
                self.total_energy_granted += actual_regen
                self.total_energy_regen += actual_regen
                self.energy = 0.0
                self.auto_paused = True
                self.pause_reason = "energy_depleted"
                self.status = "inactive"
                newly_inactive = True
            else:
                self.total_energy_granted += regen_raw
                self.total_energy_regen += regen_raw
                idle_burned = c_idle
                self.energy = float(max(0.0, self.energy - drain_cont))

        # Phase 2: Instantaneous compute + update impulse (1:1 accounting; any overshoot becomes energy_debt)
        c_imp = c_comp + c_upd
        if (not newly_inactive) and c_imp > 0.0:
            comp_burned = c_comp
            upd_burned = c_upd
            if self.physics.allow_auto_pause and c_imp >= max(0.0, self.energy - 1e-9):
                self.energy_debt += max(0.0, c_imp - self.energy)
                self.energy = 0.0
                self.auto_paused = True
                self.pause_reason = "energy_depleted"
                self.status = "inactive"
                newly_inactive = True
            else:
                self.energy = float(max(0.0, self.energy - c_imp))

        burned_map = {"idle": idle_burned, "compute": comp_burned, "update": upd_burned}
        c_burned = idle_burned + comp_burned + upd_burned
        for k, vb in burned_map.items():
            if merge_last:
                self.cost_breakdown_last[k] = round(self.cost_breakdown_last.get(k, 0.0) + vb, 5)
            else:
                self.cost_breakdown_last[k] = round(vb, 5)
            self.cost_breakdown_cum[k] += vb

        return c_burned, newly_inactive

    def grant(self, amount: float) -> tuple[float, bool]:
        """External supporter supplies r_user(t) > 0; return (actual_added, woke)."""
        add = max(0.0, float(amount))
        if add <= 0.0:
            return 0.0, False
        actual_added = self._apply_supply(add, is_user=True)
        woke = False
        if self.auto_paused and self.energy_debt <= 1e-9 and self.energy > 1e-9:
            self.energy_debt = 0.0
            self.auto_paused = False
            self.pause_reason = ""
            woke = True
        self.update_status()
        return actual_added, woke

    def set_paused(self, paused: bool, *, dt_paused: float = 0.0) -> tuple[float, bool]:
        """Toggle manual 0 W Standby Pause; return (actual_regen, woke)."""
        want = bool(paused)
        actual_regen = 0.0
        woke = False
        if want and not self.manual_paused:
            self.manual_paused = True
            self.pause_reason = "manual_pause"
            self.status = "paused"
        elif (not want) and self.manual_paused:
            actual_regen, woke = self.regen_while_standby(dt_paused)
            self.manual_paused = False
            if self.auto_paused and self.energy_debt <= 1e-9 and self.energy > 1e-9:
                self.energy_debt = 0.0
                self.auto_paused = False
                woke = True
            self.pause_reason = "energy_depleted" if self.auto_paused else ""
            self.update_status()
        return actual_regen, woke

    def export_state(self) -> dict[str, Any]:
        return {
            "manual_paused": self.manual_paused,
            "auto_paused": self.auto_paused,
            "pause_reason": self.pause_reason,
            "status": self.status,
            "energy": self.energy,
            "energy_debt": self.energy_debt,
            "total_energy_granted": self.total_energy_granted,
            "total_energy_regen": self.total_energy_regen,
            "total_energy_user_granted": self.total_energy_user_granted,
            "cost_breakdown_cum": dict(self.cost_breakdown_cum),
            "cost_breakdown_last": dict(self.cost_breakdown_last),
        }

    def load_state(self, st: dict[str, Any]) -> None:
        self.manual_paused = bool(st.get("manual_paused", False))
        self.auto_paused = bool(st.get("auto_paused", False))
        self.pause_reason = str(st.get("pause_reason", ""))
        self.energy = float(st.get("energy", self.physics.energy_init))
        self.energy_debt = max(0.0, float(st.get("energy_debt", 0.0)))
        self.total_energy_granted = float(st.get("total_energy_granted", self.energy))
        self.total_energy_regen = float(st.get("total_energy_regen", 0.0))
        self.total_energy_user_granted = float(st.get("total_energy_user_granted", 0.0))
        self.cost_breakdown_cum = {
            k: float((st.get("cost_breakdown_cum") or {}).get(k, 0.0)) for k in ("idle", "compute", "update")
        }
        self.cost_breakdown_last = {
            k: float((st.get("cost_breakdown_last") or {}).get(k, 0.0)) for k in ("idle", "compute", "update")
        }
        self.update_status()
