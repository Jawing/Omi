"""Tests for Omi 7.0 zero-canned-text ReciprocalExpression (harmonic attunement, balance, stance & neural g_peer)."""

from __future__ import annotations

from agents.reflect import ReciprocalExpression, cosine_attunement


def test_reciprocal_expression_zero_canned_text_and_harmonic_balance() -> None:
    assert cosine_attunement([1.0, 0.0], [1.0, 0.0]) > 0.99
    assert cosine_attunement([1.0, 0.0], [-1.0, 0.0]) < -0.99
    assert cosine_attunement([0.0, 0.0], [1.0, 0.0]) == 0.0

    ex = ReciprocalExpression(seats=("A", "B"), tone_ttl=8)
    s0 = ex.snapshot()
    assert "text" not in s0, "Omi 7.0 must NEVER generate canned English text templates"
    assert s0["attunement"] == 0.0 and s0["balance"] == 0.0

    # Seat A calls with an open tone
    s1 = ex.step(
        tick=1,
        seats=("A", "B"),
        emitted_pings=[{"sender": "A", "tone": [0.86, 0.42]}],
        braced={"A": False, "B": True},
        contact={"A": 0.0, "B": 0.0},
        delta_energies={"A": -1.85, "B": -0.85},
        shared_holder=None,
        shared_warmth=0,
        gate_peer=0.72,
        surprise=0.05,
        outcome=None,
    )
    assert s1["seats"]["A"]["emits"] == 1 and s1["seats"]["A"]["active"] is True
    assert s1["seats"]["B"]["stance"] == "brace"
    assert s1["balance"] < 0.0  # Seat A has emitted more so far

    # Seat B harmonically echoes Seat A -> attunement climbs & expression balance returns to 0.0!
    s2 = ex.step(
        tick=2,
        seats=("A", "B"),
        emitted_pings=[{"sender": "B", "tone": [0.85, 0.43]}],
        braced={"A": True, "B": True},
        contact={"A": 0.5, "B": 0.5},
        delta_energies={"A": -0.4, "B": -0.4},
        shared_holder=None,
        shared_warmth=0,
        gate_peer=0.80,
        surprise=0.03,
        outcome=None,
    )
    assert s2["seats"]["B"]["attuned"] == 1
    assert s2["attunement"] > 0.4
    assert s2["balance"] == 0.0, "Equal mutual signals must center balance at 0.0"
    assert s2["seats"]["A"]["stance"] == "share" and s2["seats"]["B"]["stance"] == "share"
    assert s2["gate_peer"] == 0.8

    # Embodied clash stance tracking
    s3 = ex.step(
        tick=3,
        seats=("A", "B"),
        emitted_pings=[],
        braced={"A": False, "B": False},
        contact={"A": 1.0, "B": -1.0},
        delta_energies={"A": 7.4, "B": -11.8},
        shared_holder=None,
        shared_warmth=0,
        gate_peer=0.25,
        surprise=0.21,
        outcome=None,
    )
    assert s3["seats"]["A"]["stance"] == "push" and s3["seats"]["B"]["stance"] == "siphoned"
    assert s3["gate_peer"] == 0.25
