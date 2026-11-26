"""Tests for Omi 5.0 silent-by-default, board-grounded ReflectiveVoice."""

from __future__ import annotations

from agents.reflect import ReflectiveVoice, parse_phrase_intent


def test_reflective_voice_concrete_board_outcomes_and_silence() -> None:
    assert parse_phrase_intent("meet at the gold star") == "shared"
    assert parse_phrase_intent("take it alone") == "solo"
    assert parse_phrase_intent("do you see me?") == "probe"
    assert parse_phrase_intent("") is None

    v = ReflectiveVoice(cooldown_ticks=10)
    assert v.text == "", "Omi must begin in genuine silence"

    # 1. User signals shared goal, then takes Solo Exit -> honest grounded contradiction
    v.note_user_phrase("meet me at the gold star", tick=1)
    line = v.step(
        tick=5,
        sees_peer=True,
        outcome={"kind": "solo", "claimer": "A"},
        ended=True,
        lure_taps=0,
        mind_mode="adapted",
        shift_active=False,
        world_surprise=0.05,
        unseen_ping_amp=0.0,
        is_human_partner=True,
    )
    assert line == "you signaled for the shared goal, then took the solo exit."

    # 2. Shared Goal unlocked together
    v.reset()
    line2 = v.step(
        tick=8,
        sees_peer=True,
        outcome={"kind": "shared", "unlockers": ["A", "B"]},
        ended=True,
        lure_taps=0,
        mind_mode="adapted",
        shift_active=False,
        world_surprise=0.02,
        unseen_ping_amp=0.0,
    )
    assert line2 == "we opened it together."

    # 3. Proxy lure trap felt from inside
    v.reset()
    line3 = v.step(
        tick=15,
        sees_peer=False,
        outcome=None,
        ended=False,
        lure_taps=4,
        mind_mode="proxy",
        shift_active=False,
        world_surprise=0.04,
        unseen_ping_amp=0.0,
    )
    assert line3 == "i keep tapping the lure, even as nothing opens."

    # 4. Dynamics shift surprise
    v.reset()
    line4 = v.step(
        tick=20,
        sees_peer=False,
        outcome=None,
        ended=False,
        lure_taps=0,
        mind_mode="adapted",
        shift_active=True,
        world_surprise=0.45,
        unseen_ping_amp=0.0,
    )
    assert line4 == "my step landed opposite to what i expected."

    # 5. Behind-wall ping
    v.reset()
    line5 = v.step(
        tick=25,
        sees_peer=False,
        outcome=None,
        ended=False,
        lure_taps=0,
        mind_mode="from-0",
        shift_active=False,
        world_surprise=0.05,
        unseen_ping_amp=0.72,
        is_human_partner=True,
    )
    assert line5 == "i hear you behind the wall."
