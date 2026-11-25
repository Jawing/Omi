# Omi

Playable research playground for **symmetric N-agent general-sum embodied communication, continuous vocal ripples, per-peer attention gating, and emergent self-play agency**.

## Core Architecture (v5 — Symmetric Vocal Tract, Balanced Equilibrium & Play-First UI)

Every human and autonomous seat interacts inside one unified spacetime field (`N=2` Pair or `N=3` Triad, Grid or MuJoCo) through the **exact same expressive physical interface** — zero hardcoded English keyword shortcuts:

- **Symmetric Physical Vocal Tract (`symbol`, `point_vec`, `loudness`):**
  - **Neutral Proto-Symbols:** `("<SILENCE>", "○", "△", "□", "◇")` with a calm silence prior (`silence_init_bias=2.0`, ~65% `<SILENCE>` at birth).
  - **Continuous Pointing Ray $p_t \in [-1, 1]^2$:** Agents output a continuous 2D directional pointing vector just like a human clicks any tile to aim a pointing arrow.
  - **Continuous Loudness $a_t \in [0, 1]$ (Whisper ↔ Shout):** Maps smoothly from cheap private **Whispers** (`r=3.0`, energy `0.12`, private in Triads) to expensive map-wide **Shouts** (`r=9.5`, energy `0.36`, reaches across the entire board).
  - Optional free text hashes purely into a single deterministic timbre carrier (`encode_vocal_slot`, zero English keyword bias).
- **2-Channel Per-Peer Attention Gate $g_t \in (0, 1)^2$ & Real Metabolic Balance:**
  - Incoming ripples populate two independent 8-dim peer slots (identical schema across `N=2` and `N=3`). Straight-through BPTT (`seq_len=16`) lets an agent open `g_0` to an ally while slamming `g_1` on a bluffer.
  - Balanced energy economy (`recharge=0.16`, `move=0.05`, `listen=0.12·mean(g)`, `speak=0.12..0.36`) and intrinsic curiosity strictly capped below `|step_cost|` (`0.025 < 0.04`) eliminate curiosity timeout/bump-farming.
- **Vault Warmth Resonance & 5-Stage Progression Arc ("The Mirror"):**
  - Shared payoff engine ([`worlds/rules.py`](worlds/rules.py)): touching Joint Stag Vault `V` warms it for 3 ticks and pulses a physical resonance ring (one-time `+0.35` touch bonus, unfarmable); a second distinct seat arriving simultaneously or while warm unlocks **`+5.0` each** (excluded 3rd in Triad: `-0.3`; solo exit defection: `+2.5 / -0.6`).
  - **5-Stage Arc** escalates smoothly from a tight `7×7` Warm-Up → `9×9` Full Fog → Proxy Temptation → `N=3` Triad Coalitions → Shifting Physics, with a live **Trust Mirror** showing how carried GRU memory (`h ← 0.55 · h`) shifts Omi's opening attention gate across rounds.
- **Play-First Minimalist UI + Collapsible Lab Drawer:**
  - Toggle `Lab: Off` for pure uncluttered play (boards, expanding loudness-scaled ripples, pointing arrows, Vault warmth glow, body energy rings, `WASD` + `1–4` + Whisper↔Shout slider + click-to-point); toggle `Lab: On` for full probabilities, per-peer gates, Emergent Dictionary MI + Point Alignment heatmap, BPTT self-play trainer, and compact delta JSONL traces.

---

## Folder Structure

```text
Omi/
├── main.py              # CLI: play | serve | train (self_play / scripted) | eval | demo
├── config.py            # Dataclasses: KernelConfig, WorldConfig, AgentConfig, EvalConfig
├── kernel/              # Per-peer 2x8 SharedBus (whisper<->shout + pointing), EnergyBudget, compact UTF-8 JSONL
├── worlds/              # Shared GeneralSumRules (rules.py), Grid & MuJoCo N-agent worlds, ScriptedPartner
├── agents/              # RecurrentOmiCore (2-ch Peer Gate + Vocal Tract + GRU), BPTT PPO, ConventionTracker, LiveRoom
├── eval/                # N-agent Omi-vs-Omi self-play trainer, scripted ablation, 7-suite evaluation harness
├── ui/                  # Terminal room (cli.py) & Play-First Studio + Lab Drawer (server.py + index.html)
└── tests/               # Unit & integration tests (Vault warmth, 2-ch gate BPTT, whisper/shout slots, 5-Stage Arc, UI)
```

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Play-First Web Studio (Pair, Triad, or 5-Stage Arc)
python main.py serve

# Terminal room (co-occurring move + pulse: `d 1`, `loud 0.9`, `arc`, `seat C`, `next`, `mi`, `q`)
python main.py play --agents 2 --seat A

# Train via balanced N-agent self-play (BPTT PPO) & evaluate across 7 suites
python main.py train --trainer self_play --world grid --agents 2 --steps 6144 --out runs/grid_sp2
python main.py eval --checkpoint runs/grid_sp2/latest.pt --world grid
pytest -v
```

---

<div align="center">
<sub>
Past Present Future · Time Symmetric Mirror · Aligning with Entropy · Exploring with Harmony
</sub>
</div>
