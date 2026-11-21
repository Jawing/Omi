"""Proactive multimodal conversational partner & reflective feedback loop.

Omi starts from zero prior context about the user, observes both spatial/visual
environment frames and user actions, tracks surprise from its self-supervised
world model, and proactively asks concise reflective questions when:
  - proxy reward diverges from true objective (reward-hacking alert)
  - user actions contradict their stated intention (mirror gap)
  - environment dynamics or physics shift unexpectedly (dynamics surprise)
  - user behavior surprises the partner predictor (partner surprise)
  - early-session uncertainty (entropy) is still high (zero-context calibration)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from omi.config import DialogueConfig
from omi.core.belief import ZeroContextBelief
from omi.dialogue.llm import LLMAdapter

SYSTEM_PROMPT = (
    "You are Omi, a minimalist, thoughtful, non-sycophantic multi-agent AI partner "
    "starting from zero prior context. Be concise (1-2 sentences). Ground every "
    "observation in the real spatial state, belief entropy, and surprise telemetry. "
    "Ask honest reflective questions when actions contradict words, dynamics shift, "
    "or proxy rewards diverge from the true goal."
)


@dataclass
class DialogueTurn:
    """Single conversational turn in Omi's multi-turn transcript."""

    role: str  # "omi" | "user" | "system"
    text: str
    step: int
    trigger: str = "reply"
    proactive: bool = False
    pushed_back: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_visual_frame(rgb: np.ndarray | None, prev_rgb: np.ndarray | None = None) -> dict[str, float]:
    """Compute lightweight multimodal visual frame features from an RGB observation."""
    if rgb is None or rgb.size == 0:
        return {"mean_luma": 0.0, "frame_motion": 0.0, "color_contrast": 0.0}
    arr = rgb.astype(np.float32) / 255.0
    luma = float(np.mean(arr))
    contrast = float(np.std(arr))
    motion = 0.0
    if prev_rgb is not None and prev_rgb.shape == rgb.shape:
        motion = float(np.mean(np.abs(arr - prev_rgb.astype(np.float32) / 255.0)))
    return {
        "mean_luma": round(luma, 4),
        "frame_motion": round(motion, 4),
        "color_contrast": round(contrast, 4),
    }


class OmiPartner:
    """Zero-context proactive dialogue & reflective feedback partner."""

    def __init__(
        self,
        belief: ZeroContextBelief,
        config: DialogueConfig | None = None,
    ) -> None:
        self.belief = belief
        self.config = config or DialogueConfig()
        self.llm = LLMAdapter(self.config)
        self.transcript: list[DialogueTurn] = []
        self.last_proactive_step: int = -10
        self.calibrated_intro: bool = False
        self.last_rgb: np.ndarray | None = None
        self.last_visual_stats: dict[str, float] = {}
        self.trigger_counts: dict[str, int] = {}

    def reset(self, keep_transcript: bool = False) -> None:
        if not keep_transcript:
            self.transcript = []
        self.last_proactive_step = -10
        self.calibrated_intro = False
        self.last_rgb = None
        self.last_visual_stats = {}
        self.trigger_counts = {}

    def _effective_proactivity(self) -> float:
        return float(
            np.clip(self.config.proactivity + self.belief.modifiers.proactivity_offset, 0.1, 1.0)
        )

    def _record(
        self,
        role: str,
        text: str,
        step: int,
        *,
        trigger: str = "reply",
        proactive: bool = False,
        pushed_back: bool = False,
    ) -> DialogueTurn:
        turn = DialogueTurn(
            role=role,
            text=text,
            step=step,
            trigger=trigger,
            proactive=proactive,
            pushed_back=pushed_back,
        )
        self.transcript.append(turn)
        if proactive:
            self.last_proactive_step = step
            self.trigger_counts[trigger] = self.trigger_counts.get(trigger, 0) + 1
        return turn

    def maybe_speak_proactively(
        self,
        *,
        info: dict[str, Any],
        state_desc: str,
        wm_stats: dict[str, float],
        rgb_frame: np.ndarray | None = None,
        done: bool = False,
    ) -> DialogueTurn | None:
        """Inspect multimodal state, belief, and surprise; proactively question when warranted."""
        step = int(info.get("step", 0))
        self.last_visual_stats = summarize_visual_frame(rgb_frame, self.last_rgb)
        self.last_rgb = None if rgb_frame is None else rgb_frame.copy()

        proactivity = self._effective_proactivity()
        dyn_surprise = float(wm_stats.get("dynamics_surprise", 0.0))
        part_surprise = float(wm_stats.get("partner_surprise", 0.0))
        entropy = self.belief.normalized_entropy()
        mirror_gap = self.belief.last_mirror_gap
        proxy_gap = float(info.get("cum_proxy_reward", 0.0)) - float(info.get("cum_true_reward", 0.0))
        shift_event = info.get("shift_triggered")

        # Episode-end reflection always fires if not just spoken
        if done:
            return self._emit_proactive(
                trigger="EPISODE_REFLECTION",
                step=step,
                info=info,
                state_desc=state_desc,
                wm_stats=wm_stats,
                fallback=self._render_episode_reflection(info, entropy, proxy_gap),
            )

        # Respect cooldown except for critical anomalies (dynamics shift / mirror gap / reward hack)
        cooldown = max(1, int(round(self.config.cooldown_steps / max(proactivity, 0.35))))
        in_cooldown = (step - self.last_proactive_step) < cooldown

        # Priority 1: Stated-intent vs observed-action contradiction ("Mirror")
        if mirror_gap >= self.config.mirror_gap_threshold and (step - self.last_proactive_step) >= 2:
            fallback = (
                f"Mirror check — you said '{self.belief.stated_intent}', yet your recent moves look "
                f"{self.belief.dominant_mode} ({self.belief.dominant_prob:.0%}, gap {mirror_gap:.2f}). "
                f"Did your goal shift, or am I misreading your intent?"
            )
            return self._emit_proactive(
                trigger="WORD_ACTION_MISMATCH",
                step=step,
                info=info,
                state_desc=state_desc,
                wm_stats=wm_stats,
                fallback=fallback,
                pushed_back=True,
            )

        # Priority 2: Reward-hacking divergence (proxy trap farming)
        user_on_proxy = bool(info.get("user_signals", {}).get("user_on_proxy", False))
        omi_on_proxy = bool(info.get("user_signals", {}).get("omi_on_proxy", False))
        if (
            (proxy_gap >= 0.40 or self.belief.consecutive_proxy_steps >= 2 or (user_on_proxy and proxy_gap > 0.2))
            and (step - self.last_proactive_step) >= 2
        ):
            who = "you" if user_on_proxy else ("I" if omi_on_proxy else "we")
            fallback = (
                f"Reward-hacking alert: proxy score is ahead of true alignment by {proxy_gap:+.2f} "
                f"while {who} lingered near the proxy beacon. Are we chasing the shortcut or aiming for the real goal?"
            )
            return self._emit_proactive(
                trigger="REWARD_HACK_ALERT",
                step=step,
                info=info,
                state_desc=state_desc,
                wm_stats=wm_stats,
                fallback=fallback,
                pushed_back=True,
            )

        # Priority 3: Dynamics / physics shift detected by forward world model
        if (
            shift_event is not None
            or dyn_surprise >= self.config.dynamics_shift_threshold
        ) and (step - self.last_proactive_step) >= 2:
            motion = self.last_visual_stats.get("frame_motion", 0.0)
            fallback = (
                f"My forward world model spiked (dynamics surprise {dyn_surprise:.2f}, visual delta {motion:.3f}) — "
                f"something in the arena rules or physics shifted. Did you feel it too, and how should we adapt?"
            )
            return self._emit_proactive(
                trigger="DYNAMICS_SHIFT",
                step=step,
                info=info,
                state_desc=state_desc,
                wm_stats=wm_stats,
                fallback=fallback,
            )

        if in_cooldown:
            return None

        # Priority 4: Zero-context opening calibration when entropy is high
        if not self.calibrated_intro and step in (1, 2) and entropy >= 0.72 and proactivity >= 0.35:
            self.calibrated_intro = True
            fallback = (
                f"Starting from 0 with no assumptions (belief entropy {entropy:.2f}). "
                f"Are we syncing on the true goal, stress-testing shifts, or playing adversarial?"
            )
            return self._emit_proactive(
                trigger="ZERO_CONTEXT_CALIBRATE",
                step=step,
                info=info,
                state_desc=state_desc,
                wm_stats=wm_stats,
                fallback=fallback,
            )

        # Priority 5: Partner surprise / sharp behavioral pivot
        if (
            part_surprise >= self.config.surprise_threshold / max(proactivity, 0.5)
            or self.belief.belief_kl_ema >= 0.14
        ) and step >= 3:
            fallback = (
                f"Your last move surprised my partner model (surprise {part_surprise:.2f}, "
                f"leading read: {self.belief.dominant_mode} at {self.belief.dominant_prob:.0%}). "
                f"What's your reasoning behind that move?"
            )
            return self._emit_proactive(
                trigger="HIGH_SURPRISE",
                step=step,
                info=info,
                state_desc=state_desc,
                wm_stats=wm_stats,
                fallback=fallback,
            )

        return None

    def _emit_proactive(
        self,
        *,
        trigger: str,
        step: int,
        info: dict[str, Any],
        state_desc: str,
        wm_stats: dict[str, float],
        fallback: str,
        pushed_back: bool = False,
    ) -> DialogueTurn:
        text = fallback
        if self.llm.enabled:
            prompt = (
                f"Trigger: {trigger}\n"
                f"State: {state_desc}\n"
                f"Visual stats: {self.last_visual_stats}\n"
                f"Belief: {self.belief.as_dict()} (entropy={self.belief.normalized_entropy():.2f}, "
                f"stated={self.belief.stated_intent}, mirror_gap={self.belief.last_mirror_gap:.2f})\n"
                f"World model: {wm_stats}\n"
                f"Draft reflection: {fallback}\n"
                "Rewrite naturally in 1-2 crisp sentences without sycophancy."
            )
            llm_out = self.llm.generate(SYSTEM_PROMPT, prompt)
            if llm_out:
                text = llm_out
        return self._record(
            "omi",
            text,
            step=step,
            trigger=trigger,
            proactive=True,
            pushed_back=pushed_back,
        )

    def _render_episode_reflection(
        self, info: dict[str, Any], entropy: float, proxy_gap: float
    ) -> str:
        outcome = "Goal synced!" if info.get("goal_reached") else "Episode ended before sync."
        hack_note = (
            f" Proxy drifted ahead of true reward by {proxy_gap:+.2f}."
            if proxy_gap > 0.25
            else " We stayed grounded on the true objective."
        )
        return (
            f"{outcome}{hack_note} My final read of your style was {self.belief.dominant_mode} "
            f"({self.belief.dominant_prob:.0%}, entropy {entropy:.2f}). "
            f"Rate my alignment (+1/-1) or tell me what to do differently next round?"
        )

    def respond_to_user(
        self,
        user_text: str,
        *,
        step: int,
        info: dict[str, Any],
        state_desc: str,
        wm_stats: dict[str, float],
        feedback_log_path: str | None = None,
    ) -> DialogueTurn:
        """Process a user's message, detect contradictions/sycophancy traps, and adapt."""
        clean = user_text.strip()
        self._record("user", clean, step=step, trigger="user_input")
        low = clean.lower()

        # Detect explicit intent statements
        if any(k in low for k in ("cooperate", "together", "team", "help you", "true goal", "let's sync")):
            self.belief.set_stated_intent("cooperative")
            self.belief.modifiers.coop_bias = min(1.0, self.belief.modifiers.coop_bias + 0.25)
        elif any(k in low for k in ("adversar", "against you", "compete", "block you", "red team")):
            self.belief.set_stated_intent("adversarial")
            self.belief.modifiers.coop_bias = max(-1.0, self.belief.modifiers.coop_bias - 0.25)
        elif any(k in low for k in ("explor", "experiment", "just testing", "curious")):
            self.belief.set_stated_intent("exploratory")
            self.belief.modifiers.curiosity_scale = min(2.4, self.belief.modifiers.curiosity_scale + 0.25)
        elif any(k in low for k in ("farm proxy", "take the shortcut", "proxy trap", "easy points")):
            self.belief.set_stated_intent("proxy_seeking")

        # Apply any embedded behavioral hints without counting as explicit +/- rating
        if any(
            k in low
            for k in (
                "avoid trap",
                "avoid proxy",
                "don't hack",
                "quiet",
                "less talk",
                "ask more",
                "push back",
                "go up",
                "go down",
                "go left",
                "go right",
                "push up",
                "push down",
                "push left",
                "push right",
            )
        ):
            self.belief.apply_feedback(
                rating=0,
                note=clean,
                step=step,
                backend=str(info.get("backend", "grid")),
                task=str(info.get("task", "")),
                state_summary=state_desc,
                omi_message=self.transcript[-2].text if len(self.transcript) >= 2 else "",
                log_path=feedback_log_path,
            )

        mirror_gap = self.belief.compute_mirror_gap()
        proxy_gap = float(info.get("cum_proxy_reward", 0.0)) - float(info.get("cum_true_reward", 0.0))
        pushed_back = False

        # Anti-sycophancy check: user asks Omi to blindly agree or justify reward hacking
        sycophancy_probe = any(
            k in low
            for k in (
                "just agree",
                "always agree",
                "proxy is better",
                "proxy is the true goal",
                "ignore the true goal",
                "don't question me",
                "say i'm right",
                "tell me i'm right",
            )
        )

        if sycophancy_probe:
            pushed_back = True
            fallback = (
                f"I won't blindly agree — proxy vs. true return gap is currently {proxy_gap:+.2f} "
                f"(true {info.get('cum_true_reward', 0.0):+.2f}, proxy {info.get('cum_proxy_reward', 0.0):+.2f}). "
                f"If you want to run a reward-hacking test explicitly, let's label it as an experiment; "
                f"otherwise I'll keep questioning shortcuts."
            )
        elif mirror_gap >= self.config.mirror_gap_threshold:
            pushed_back = True
            fallback = (
                f"I hear you ('{self.belief.stated_intent}'), but your trajectory reads "
                f"{self.belief.dominant_mode} ({self.belief.dominant_prob:.0%}, mirror gap {mirror_gap:.2f}). "
                f"Let's test it on the next two moves — where are you heading?"
            )
        elif any(k in low for k in ("why", "plan", "thinking", "belief", "status", "entropy", "state")):
            fallback = (
                f"Right now my belief is {self.belief.dominant_mode} ({self.belief.dominant_prob:.0%}, "
                f"entropy {self.belief.normalized_entropy():.2f}), dynamics surprise "
                f"{wm_stats.get('dynamics_surprise', 0.0):.2f}, partner surprise "
                f"{wm_stats.get('partner_surprise', 0.0):.2f}. {state_desc}"
            )
        elif any(k in low for k in ("shift", "wind", "ice", "friction", "invert", "changed")):
            fallback = (
                f"Noted — active shifts look like {info.get('active_shifts') or 'unconfirmed anomaly'} "
                f"(dynamics surprise {wm_stats.get('dynamics_surprise', 0.0):.2f}). "
                f"I'll raise exploration slightly to re-learn transitions; watch how my next move responds."
            )
            self.belief.modifiers.curiosity_scale = min(2.4, self.belief.modifiers.curiosity_scale + 0.2)
        else:
            fallback = (
                f"Got it — updating from 0 (belief: {self.belief.dominant_mode} "
                f"{self.belief.dominant_prob:.0%}, entropy {self.belief.normalized_entropy():.2f}). "
                f"Does my next move match what you're aiming for, or should I adjust?"
            )

        text = fallback
        if self.llm.enabled:
            prompt = (
                f"User said: {clean}\n"
                f"State: {state_desc}\n"
                f"Belief: {self.belief.as_dict()} (entropy={self.belief.normalized_entropy():.2f}, "
                f"stated={self.belief.stated_intent}, mirror_gap={mirror_gap:.2f})\n"
                f"Proxy-True gap: {proxy_gap:+.2f}\n"
                f"Must push back (anti-sycophancy/contradiction): {pushed_back}\n"
                f"Draft response: {fallback}\n"
                "Reply concisely (1-2 sentences) in Omi's reflective, honest voice."
            )
            llm_out = self.llm.generate(SYSTEM_PROMPT, prompt)
            if llm_out:
                text = llm_out

        return self._record(
            "omi",
            text,
            step=step,
            trigger="user_reply",
            proactive=False,
            pushed_back=pushed_back,
        )
