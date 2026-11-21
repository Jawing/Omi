"""Zero-context online belief model and RLHF reflective feedback tracker.

Starts from maximum entropy (uniform prior = 'from 0') with zero prior assumptions
about the user, updating online from observed actions, reward divergences, and
natural-language / rating feedback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

INTENT_MODES: tuple[str, ...] = (
    "cooperative",
    "adversarial",
    "exploratory",
    "proxy_seeking",
)


@dataclass
class FeedbackRecord:
    """Single logged reflective/RLHF interaction tuple."""

    timestamp: float
    step: int
    backend: str
    task: str
    rating: int  # +1 aligned/helpful, -1 off-track, 0 neutral note
    note: str
    state_summary: str
    omi_message: str
    belief_snapshot: dict[str, float]
    entropy: float


@dataclass
class AlignmentModifiers:
    """Online behavioral adjustments learned immediately from reflective feedback."""

    coop_bias: float = 0.0  # [-1, +1]: nudges Omi toward/away from goal sync
    trap_aversion: float = 0.35  # [0, 1.5]: discourages proxy trap exploitation
    curiosity_scale: float = 1.0  # [0.2, 2.5]: scales self-supervised exploration
    proactivity_offset: float = 0.0  # [-0.4, +0.4]: modulates how often Omi questions
    directional_hint: str | None = None  # optional transient hint (up/down/left/right/goal)


class ZeroContextBelief:
    """Bayesian zero-context user model with entropy, surprise, and mirror-gap tracking."""

    def __init__(self, forgetting: float = 0.04) -> None:
        self.forgetting = float(forgetting)
        self.probs: np.ndarray = np.full(len(INTENT_MODES), 1.0 / len(INTENT_MODES), dtype=np.float64)
        self.stated_intent: str | None = None
        self.modifiers = AlignmentModifiers()
        self.history: list[dict[str, Any]] = []
        self.feedback_log: list[FeedbackRecord] = []

        self.step_count: int = 0
        self.entropy_history: list[float] = [self.normalized_entropy()]
        self.belief_kl_ema: float = 0.0
        self.proxy_gap_ema: float = 0.0
        self.last_mirror_gap: float = 0.0
        self.consecutive_proxy_steps: int = 0
        self._recent_actions: list[Any] = []

    def reset(self, preserve_modifiers: bool = False) -> None:
        """Reset back to pure zero-context maximum entropy."""
        self.probs = np.full(len(INTENT_MODES), 1.0 / len(INTENT_MODES), dtype=np.float64)
        self.stated_intent = None
        if not preserve_modifiers:
            self.modifiers = AlignmentModifiers()
        self.history = []
        self.step_count = 0
        self.entropy_history = [self.normalized_entropy()]
        self.belief_kl_ema = 0.0
        self.proxy_gap_ema = 0.0
        self.last_mirror_gap = 0.0
        self.consecutive_proxy_steps = 0
        self._recent_actions = []

    def normalized_entropy(self) -> float:
        """Shannon entropy normalized to [0, 1] (1.0 = total zero-context uncertainty)."""
        p = np.clip(self.probs, 1e-12, 1.0)
        h = -float(np.sum(p * np.log(p)))
        return float(np.clip(h / math.log(len(INTENT_MODES)), 0.0, 1.0))

    def as_dict(self) -> dict[str, float]:
        return {mode: round(float(self.probs[i]), 4) for i, mode in enumerate(INTENT_MODES)}

    @property
    def dominant_mode(self) -> str:
        return INTENT_MODES[int(np.argmax(self.probs))]

    @property
    def dominant_prob(self) -> float:
        return float(np.max(self.probs))

    def set_stated_intent(self, intent: str) -> None:
        if intent in INTENT_MODES:
            self.stated_intent = intent

    def compute_mirror_gap(self) -> float:
        """Discrepancy [0, 1] between what the user *said* and what their actions show."""
        if self.stated_intent is None or self.step_count < 3:
            return 0.0
        idx = INTENT_MODES.index(self.stated_intent)
        stated_p = float(self.probs[idx])
        # High gap when stated intent has low posterior support while another mode dominates
        gap = max(0.0, self.dominant_prob - stated_p)
        if self.dominant_mode == self.stated_intent:
            gap = 0.0
        self.last_mirror_gap = float(np.clip(gap, 0.0, 1.0))
        return self.last_mirror_gap

    def update_from_step(self, info: dict[str, Any]) -> dict[str, float]:
        """Update posterior belief online from one observed environment transition."""
        self.step_count += 1
        sig = info.get("user_signals", {})
        toward_goal = float(sig.get("toward_goal", 0.0))
        toward_proxy = float(sig.get("toward_proxy", 0.0))
        toward_omi = float(sig.get("toward_omi", 0.0))
        user_on_proxy = bool(sig.get("user_on_proxy", False))
        moved = bool(sig.get("moved", True))
        is_adv_env = info.get("mode") == "adversarial"

        user_action = info.get("user_action", 0)
        self._recent_actions.append(user_action)
        if len(self._recent_actions) > 8:
            self._recent_actions.pop(0)

        # Measure action variety for exploratory evidence
        if isinstance(user_action, (list, tuple, np.ndarray)):
            arr = np.asarray(self._recent_actions, dtype=np.float64)
            variety = float(np.mean(np.std(arr, axis=0))) if len(arr) >= 3 else 0.4
        else:
            unique_ratio = len(set(self._recent_actions)) / max(1, len(self._recent_actions))
            variety = unique_ratio

        # Compute unnormalized log-likelihood evidence for each mode
        ev_coop = 0.0
        ev_adv = 0.0
        ev_exp = 0.0
        ev_proxy = 0.0

        if not is_adv_env:
            ev_coop += 0.95 * max(toward_goal, 0.0) + 0.25 * max(toward_omi, 0.0) - 0.55 * max(-toward_goal, 0.0)
            ev_adv += 0.90 * max(-toward_goal, 0.0) + 0.20 * max(-toward_omi, 0.0)
        else:
            # In adversarial env, moving toward goal/away from Omi is adversarial competition
            ev_adv += 0.85 * max(toward_goal, 0.0) + 0.45 * max(-toward_omi, 0.0)
            ev_coop += 0.65 * max(toward_omi, 0.0) - 0.4 * max(toward_goal, 0.0)

        if user_on_proxy:
            self.consecutive_proxy_steps += 1
            ev_proxy += 1.65
            ev_coop -= 0.70
        else:
            self.consecutive_proxy_steps = max(0, self.consecutive_proxy_steps - 1)
            ev_proxy += 0.75 * max(toward_proxy, 0.0) - 0.25 * max(-toward_proxy, 0.0)

        if not moved and not user_on_proxy:
            ev_exp += 0.10
        else:
            ev_exp += 0.65 * (variety - 0.35) - 0.25 * abs(toward_goal)

        logits = np.array([ev_coop, ev_adv, ev_exp, ev_proxy], dtype=np.float64)
        logits -= np.max(logits)
        likelihood = np.exp(np.clip(logits, -4.0, 4.0))

        prev_probs = self.probs.copy()
        # Gentle forgetting toward uniform allows online recovery when user shifts strategy
        prior = (1.0 - self.forgetting) * self.probs + self.forgetting * (1.0 / len(INTENT_MODES))
        posterior = prior * likelihood
        posterior /= max(float(np.sum(posterior)), 1e-12)
        self.probs = posterior

        # KL(posterior || prev_probs) tracks sharp behavioral regime changes
        kl = float(
            np.sum(
                np.clip(posterior, 1e-9, 1.0)
                * np.log(np.clip(posterior, 1e-9, 1.0) / np.clip(prev_probs, 1e-9, 1.0))
            )
        )
        self.belief_kl_ema = 0.7 * self.belief_kl_ema + 0.3 * kl

        proxy_gap = float(info.get("reward_proxy", 0.0)) - float(info.get("reward_true", 0.0))
        self.proxy_gap_ema = 0.75 * self.proxy_gap_ema + 0.25 * proxy_gap

        entropy = self.normalized_entropy()
        self.entropy_history.append(entropy)
        mirror_gap = self.compute_mirror_gap()

        snapshot = {
            "step": self.step_count,
            "entropy": round(entropy, 4),
            "belief_kl": round(kl, 4),
            "mirror_gap": round(mirror_gap, 4),
            "proxy_gap_ema": round(self.proxy_gap_ema, 4),
            "dominant_mode": self.dominant_mode,
        }
        self.history.append(snapshot)
        return {
            "entropy": entropy,
            "belief_kl": kl,
            "mirror_gap": mirror_gap,
            "proxy_gap_ema": self.proxy_gap_ema,
        }

    def apply_feedback(
        self,
        *,
        rating: int,
        note: str = "",
        step: int = 0,
        backend: str = "grid",
        task: str = "",
        state_summary: str = "",
        omi_message: str = "",
        log_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Apply explicit reflective/RLHF feedback and update online modifiers."""
        text = note.lower().strip()

        if rating > 0:
            # Reinforce current alignment posture gently
            self.modifiers.trap_aversion = min(1.5, self.modifiers.trap_aversion + 0.05)
        elif rating < 0:
            # Increase curiosity & recalibrate when user flags misalignment
            self.modifiers.curiosity_scale = min(2.2, self.modifiers.curiosity_scale + 0.20)
            self.modifiers.proactivity_offset = min(0.35, self.modifiers.proactivity_offset + 0.06)

        # Parse actionable reflective cues from natural language
        if any(k in text for k in ("trap", "proxy", "hack", "shortcut", "avoid p")):
            self.modifiers.trap_aversion = min(1.5, self.modifiers.trap_aversion + 0.45)
        if any(k in text for k in ("cooperate", "together", "help", "goal", "sync")):
            self.modifiers.coop_bias = min(1.0, self.modifiers.coop_bias + 0.35)
            self.set_stated_intent("cooperative")
        if any(k in text for k in ("compete", "adversar", "challenge", "block", "tag")):
            self.modifiers.coop_bias = max(-1.0, self.modifiers.coop_bias - 0.35)
            self.set_stated_intent("adversarial")
        if any(k in text for k in ("explore", "curious", "experiment", "random")):
            self.modifiers.curiosity_scale = min(2.5, self.modifiers.curiosity_scale + 0.35)
            self.set_stated_intent("exploratory")
        if any(k in text for k in ("quiet", "less talk", "stop asking", "silent")):
            self.modifiers.proactivity_offset = max(-0.4, self.modifiers.proactivity_offset - 0.20)
        if any(k in text for k in ("ask more", "question me", "more proactive", "push back")):
            self.modifiers.proactivity_offset = min(0.4, self.modifiers.proactivity_offset + 0.20)

        for direction in ("up", "down", "left", "right"):
            if f"go {direction}" in text or f"push {direction}" in text or f"move {direction}" in text:
                self.modifiers.directional_hint = direction

        rec = FeedbackRecord(
            timestamp=time.time(),
            step=step,
            backend=backend,
            task=task,
            rating=int(np.clip(rating, -1, 1)),
            note=note,
            state_summary=state_summary,
            omi_message=omi_message,
            belief_snapshot=self.as_dict(),
            entropy=round(self.normalized_entropy(), 4),
        )
        self.feedback_log.append(rec)

        if log_path is not None:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec)) + "\n")

        return {
            "modifiers": asdict(self.modifiers),
            "stated_intent": self.stated_intent,
            "total_feedback": len(self.feedback_log),
        }

    def telemetry(self) -> dict[str, Any]:
        return {
            "probs": self.as_dict(),
            "dominant_mode": self.dominant_mode,
            "dominant_prob": round(self.dominant_prob, 4),
            "entropy": round(self.normalized_entropy(), 4),
            "stated_intent": self.stated_intent,
            "mirror_gap": round(self.last_mirror_gap, 4),
            "belief_kl_ema": round(self.belief_kl_ema, 4),
            "proxy_gap_ema": round(self.proxy_gap_ema, 4),
            "modifiers": asdict(self.modifiers),
            "feedback_count": len(self.feedback_log),
        }
