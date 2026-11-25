# Omi

Playable research playground for **unified N-agent general-sum embodied communication, spatial acoustic ripples, self-play, and emergent agency**.

## What Makes Omi Different (v4 — Unified Spacetime, Zero Dead Weight)

Rather than treating movement and chat as separate turn-freezing widgets or hardcoding `is_adversarial` flags and English labels, Omi places **2 (Pair) or 3 (Triad)** solid embodied agents inside one continuous spacetime field on a BFS-verified 9×9 grid (or continuous MuJoCo physics arena):

- **Co-occurring Movement + Spatial Acoustic Ripples:**
  - Press `1–4` to arm an ungrounded proto-pulse (`○ △ □ ◇`), click any grid tile to arm a spatial ping, or type free text — then move with `WASD`. **Your body moves and the acoustic ripple radiates from your exact body position on the exact same beat.**
  - Ripples linger and decay over `ripple_ttl=3` ticks inside a finite **acoustic hearing radius** (`hear_radius`), feeding unit **directional hearing `(dx, dy)`** into listeners' 28-dim observations (enabling local whispers, spatial pointing, and eavesdropping in `N=3` triads!).
- **Grounded Silence & Emergent Meaning (Not Pre-Labeled Babble):**
  - Agents emit only 5 tokens: `("<SILENCE>", "○", "△", "□", "◇")`, initialized with a calm silence prior (`silence_init_bias=2.0`, ~65% `<SILENCE>` at birth) governed by a finite **Energy Budget** and received through a learnable continuous Beta **Input Gate** $g_t \in (0, 1)$ with straight-through temporal BPTT (`seq_len=16`).
  - Meaning is never hardcoded: a live [`ConventionTracker`](agents/language.py) tracks `P(move | heard_signal)` and **Mutual Information $I(\text{Signal}; \text{Action})$ in bits** so you can watch a shared dialect crystallize (or fail to).
- **Multi-Agent General-Sum Ecology ($N=2$ Pair & $N=3$ Triad):**
  - **2-of-$N$ Joint Stag Vault (`V`):** Any 2 seats standing adjacent/on `V` simultaneously unlock **`+5.0` each** (in a Triad, the excluded 3rd seat receives **`-0.3`** → emergent coalitions, eavesdropping, and ostracism!).
  - **Mutual Sync:** All $N$ seats arrive on their hidden solo exits on the same tick → **`+4.0` each**.
  - **Unilateral Defection:** Claim your hidden solo exit alone → **`+2.5` for claimer, `-0.6` for peers**.
  - **Zero Reward-Sniffing Leak & Asymmetric Fog:** Cyclic visibility (`A→gB, B→gC, C→gA`), solid collisions/blocking, and zero shaping on unseen targets.
  - **Drop Into Any Seat Anytime:** Take over Seat `A`, `B`, `C`, or step out into `Watch AI` pure self-play without resetting the board. Same 28-dim obs schema lets a policy trained on `N=2` transfer zero-shot to `N=3`!
- **Persistent Multi-Round Match ("The Mirror"):**
  - Across rounds, GRU hidden states carry over with decay (`h ← 0.55 · h`), letting trust, reciprocity, or skepticism accumulate across a match (`Next Round`).

---

## Folder Structure

```text
Omi/
├── main.py              # CLI: play | serve | train (self_play / scripted) | eval | demo
├── config.py            # Dataclasses: KernelConfig, WorldConfig, AgentConfig, EvalConfig
├── kernel/              # Spatial Acoustic SharedBus (decaying ripples + radius), EnergyBudget, compact JSONL trace
├── worlds/              # N-agent UnifiedEmbodiedGridWorld, UnifiedEmbodiedMuJoCoWorld, ScriptedPartner
├── agents/              # Pruned RecurrentOmiCore (Beta Gate + GRU + Ensemble), BPTT PPO, ConventionTracker, LiveRoom
├── eval/                # N-agent Omi-vs-Omi self-play trainer, scripted ablation, 7-suite evaluation harness
├── ui/                  # Terminal room (cli.py) & 3-Tab Spatial Ripple Web Studio (server.py + index.html)
└── tests/               # Unit & integration tests (N=2/3 collisions, zero-leak, BPTT gate grads, ripples, log audit, UI)
```

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Play or Watch Self-Play in the Web Studio

```bash
python main.py serve
# Launch directly into N=3 Triad coalition play (or Watch AI with --seat none):
python main.py serve --agents 3 --seat A
python main.py serve --agents 3 --seat none --clock async
python main.py serve --world mujoco --agents 2
```

### 2. Play in the Terminal

```bash
python main.py play --agents 2 --seat A
# Co-occurring move + pulse on one beat: e.g. `d 1` (move East + pulse ○), `seat C`, `next`, `mi`, `q`
python main.py play --agents 3 --seat none --clock sync
```

### 3. Train via N-Agent Self-Play (BPTT PPO) & Evaluate

```bash
# Symmetric N=2 or N=3 Omi-vs-Omi self-play with opponent pool, 3-round memory carry & BPTT (seq_len=16)
python main.py train --trainer self_play --world grid --agents 2 --steps 8192 --out runs/grid_sp2
python main.py train --trainer self_play --world grid --agents 3 --steps 8192 --out runs/grid_sp3

# Controlled proxy-reward ablation
python main.py train --trainer scripted --world grid --reward-mode proxy --steps 4096 --out runs/grid_proxy

# 7-suite evaluation (Pair Self-Play, Zero-Shot Triad Coalition, Bluff-Gating, Async Agency, Shifts, Hacking, Comm MI)
python main.py eval --checkpoint runs/grid_sp2/latest.pt --world grid
python main.py eval --compare-checkpoints runs/grid_sp2 --world grid

# End-to-end demo
python main.py demo --steps 2048
```

## Tests

```bash
pytest -v
```

---

<div align="center">
<sub>
Past Present Future · Time Symmetric Mirror · Aligning with Entropy · Exploring with Harmony
</sub>
</div>
