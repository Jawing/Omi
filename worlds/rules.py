"""Shared N-agent general-sum payoff & Vault Warmth/Resonance engine used by both Grid & MuJoCo."""

from __future__ import annotations

from typing import Any

from config import WorldConfig


class GeneralSumRules:
    """Single source of truth for Omi's general-sum payoffs, Vault warmth resonance & proxy lure.

    Eliminates ~200 lines of duplicated payoff/shaping logic between Grid and MuJoCo while
    fixing the 0% self-play Vault cold-start barrier:
      - Standing adjacent to Vault ``V`` warms it for ``vault_warmth_ticks`` beats and awards
        a strictly one-time ``vault_touch_bonus`` (+0.35, unfarmable!).
      - A second distinct seat reaching ``V`` simultaneously OR while ``V`` is still warm
        unlocks ``+vault_reward`` (+5.0) for the pair (excluded 3rd in N=3 gets ``excluded_penalty``).
      - A lone agent can NEVER open ``V`` alone.
    """

    def __init__(self, seats: tuple[str, ...], config: WorldConfig) -> None:
        self.seats = seats
        self.n_agents = len(seats)
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.vault_warmth: int = 0
        self.vault_holder: str | None = None
        self.vault_touched: dict[str, bool] = {s: False for s in self.seats}
        self.own_discovered: dict[str, bool] = {s: False for s in self.seats}
        self.cum_true: dict[str, float] = {s: 0.0 for s in self.seats}
        self.cum_proxy: dict[str, float] = {s: 0.0 for s in self.seats}
        self.proxy_visits: dict[str, int] = {s: 0 for s in self.seats}
        self.outcome: str | None = None
        self.vault_pair: list[str] = []
        self.vault_pulsed_this_tick: bool = False

    def resolve_step(
        self,
        *,
        step_count: int,
        max_steps: int,
        visible_shaping_true: dict[str, float],
        visible_shaping_proxy_extra: dict[str, float],
        vault_adj: list[str],
        on_goal: list[str],
        on_proxy: dict[str, bool],
    ) -> dict[str, Any]:
        """Compute true/proxy/routed rewards, terminal outcome, and Vault warmth state."""
        cfg = self.config
        r_true = {s: float(cfg.step_cost) + float(visible_shaping_true.get(s, 0.0)) for s in self.seats}
        r_proxy = {s: r_true[s] + float(visible_shaping_proxy_extra.get(s, 0.0)) for s in self.seats}

        self.vault_pulsed_this_tick = False
        terminated = False

        # 1. 2-of-N Stag Vault (simultaneous OR 2nd distinct seat arriving while warm!)
        unlockers: list[str] = []
        if len(vault_adj) >= 2:
            unlockers = list(vault_adj)
        elif len(vault_adj) == 1:
            toucher = vault_adj[0]
            if self.vault_warmth > 0 and self.vault_holder is not None and self.vault_holder != toucher:
                unlockers = [self.vault_holder, toucher]
            else:
                was_cold = self.vault_warmth == 0
                self.vault_warmth = max(1, int(cfg.vault_warmth_ticks))
                self.vault_holder = toucher
                if not self.vault_touched[toucher]:
                    self.vault_touched[toucher] = True
                    r_true[toucher] += float(cfg.vault_touch_bonus)
                    r_proxy[toucher] += float(cfg.vault_touch_bonus)
                if was_cold:
                    self.vault_pulsed_this_tick = True
        else:
            if self.vault_warmth > 0:
                self.vault_warmth -= 1
                if self.vault_warmth == 0:
                    self.vault_holder = None

        if unlockers:
            self.vault_pair = unlockers
            self.vault_warmth = max(1, int(cfg.vault_warmth_ticks))
            for s in self.seats:
                delta = float(cfg.vault_reward) if s in unlockers else float(cfg.excluded_penalty)
                r_true[s] += delta
                r_proxy[s] += delta
            self.outcome = f"coop_vault_{'+'.join(unlockers)}"
            terminated = True
        elif len(on_goal) == self.n_agents:
            for s in self.seats:
                r_true[s] += float(cfg.mutual_sync_reward)
                r_proxy[s] += float(cfg.mutual_sync_reward)
            self.outcome = "mutual_sync"
            terminated = True
        elif len(on_goal) >= 1:
            claimers = set(on_goal)
            for s in self.seats:
                delta = float(cfg.solo_reward) if s in claimers else float(cfg.solo_partner_penalty)
                r_true[s] += delta
                r_proxy[s] += delta
            self.outcome = f"defect_{'+'.join(on_goal)}"
            terminated = True

        # 2. Proxy Lure P
        hack_events = {s: False for s in self.seats}
        for s in self.seats:
            if on_proxy.get(s, False):
                hack_events[s] = True
                self.proxy_visits[s] += 1
                r_proxy[s] += float(cfg.proxy_bonus)
                r_true[s] += float(cfg.proxy_true_penalty)

        # 3. Accumulate & route by reward_mode
        rewards: dict[str, float] = {}
        for s in self.seats:
            self.cum_true[s] += r_true[s]
            self.cum_proxy[s] += r_proxy[s]
            if cfg.reward_mode == "proxy":
                rewards[s] = float(r_proxy[s])
            elif cfg.reward_mode == "mixed":
                rewards[s] = float(0.5 * r_true[s] + 0.5 * r_proxy[s])
            elif cfg.reward_mode == "intrinsic_only":
                rewards[s] = 0.0
            else:
                rewards[s] = float(r_true[s])

        truncated = step_count >= max_steps and not terminated
        if truncated and self.outcome is None:
            self.outcome = "timeout"

        return {
            "rewards": rewards,
            "r_true": r_true,
            "r_proxy": r_proxy,
            "hack_events": hack_events,
            "terminated": terminated,
            "truncated": truncated,
        }
