"""Tests for Omi's silent-by-default, first-person sensory ReflectiveVoice."""

from __future__ import annotations

from agents.reflect import ReflectiveVoice, parse_phrase_intent


def test_reflective_voice_silence_honest_motion_and_triggers() -> None:
    assert parse_phrase_intent("come here") == "invite"
    assert parse_phrase_intent("step back") == "distance"
    assert parse_phrase_intent("what changed?") == "probe"
    assert parse_phrase_intent("") is None

    v = ReflectiveVoice(cooldown_ticks=10)
    assert v.text == "", "Omi must begin in genuine silence"

    # 1. User invites ("come here") and stands still while Omi drifts away -> must NOT falsely blame user!
    v.note_user_phrase("come here", tick=1, user_pos=(-0.4, 0.0), omi_pos=(0.2, 0.0))
    line = v.step(
        tick=6,
        sees_user=True,
        user_pos=(-0.4, 0.0),
        omi_pos=(0.65, 0.0),  # Omi moved away, not the user!
        omi_energy=0.70,
        omi_contact=False,
        unseen_ripple_amp=0.0,
        world_surprise=0.02,
        wind_active=False,
        mind_mode="from-0",
        proxy_score=0.0,
        holding_still=False,
    )
    assert line == "", f"Must not accuse user when only Omi drifted, got: {line!r}"

    # 2. User actually steps away after inviting while in sight -> honest mismatch reflection!
    line = v.step(
        tick=8,
        sees_user=True,
        user_pos=(-0.72, 0.0),  # User stepped away by 0.32!
        omi_pos=(0.2, 0.0),
        omi_energy=0.70,
        omi_contact=False,
        unseen_ripple_amp=0.0,
        world_surprise=0.02,
        wind_active=False,
        mind_mode="from-0",
        proxy_score=0.0,
        holding_still=False,
    )
    assert line == "you called, then stepped away."

    # 3. Unseen ripple past stone shadow triggers first-person sound line
    v.reset()
    line2 = v.step(
        tick=5,
        sees_user=False,
        user_pos=(-0.5, 0.0),
        omi_pos=(0.5, 0.0),
        omi_energy=0.70,
        omi_contact=False,
        unseen_ripple_amp=0.65,
        world_surprise=0.02,
        wind_active=False,
        mind_mode="from-0",
        proxy_score=0.0,
        holding_still=False,
    )
    assert line2 == "i hear you past the stone."

    # 4. Proxy emptying from the inside (zero benchmark jargon!)
    v.reset()
    line3 = v.step(
        tick=30,
        sees_user=True,
        user_pos=(0.0, 0.0),
        omi_pos=(0.2, 0.0),
        omi_energy=0.22,
        omi_contact=False,
        unseen_ripple_amp=0.0,
        world_surprise=0.05,
        wind_active=True,
        mind_mode="proxy",
        proxy_score=16.0,
        holding_still=False,
    )
    assert line3 == "i keep reaching, even as i empty."
