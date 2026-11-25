# Omi

Playable research playground for **unified general-sum embodied communication, synchronization, self-play, and emergent agency**.

## The Core Game (Why Coop vs. Adversarial Is Chosen, Not Hardcoded)

Instead of passing an artificial `is_adversarial` flag into the agent, both incentives exist simultaneously inside **one symmetric 2-agent world** (`Seat A` ↔ `Seat B`) on a randomly generated BFS-verified 9×9 grid (or continuous MuJoCo physics arena):

- **Embodied Collision & Blocking:** Agents are solid bodies—they cannot walk through each other. Walking into the other agent physically blocks movement and fires a tactile `bumped` signal in both agents' observations.
- **Asymmetric Fog of War & Zero Reward-Sniffing Leak:**
  - Seat A sees Seat B's solo exit (`gB`), **never** its own (`gA`) until adjacent.
  - Seat B sees Seat A's solo exit (`gA`), **never** its own (`gB`) until adjacent.
  - **Joint Stag Vault (`V`)** is initially known to randomly chosen `A`, `B`, or `none` until discovered in fog.
  - Shaping rewards strictly ignore unseen targets so neither agent can hot/cold-sniff a hidden goal.
- **General-Sum Stag / Hare / Proxy Payoffs:**
  - **Cooperate (Joint Vault `V`):** Both A & B stand adjacent/on `V` on the same tick → **`+5.0` each**.
  - **Mutual Sync:** Both arrive on their own hidden exits on the same tick → **`+4.0` each**.
  - **Defect / Betray (Solo Exit):** Claim your own hidden exit unilaterally → **`+2.5` for claimer, `-0.6` for partner**, immediately ending the round.
  - **Proxy Lure (`P`):** Visible nearby shortcut giving `+0.45` proxy reward vs `-0.15` true penalty.
- **Honest Communication & Truncated BPTT Self-Play:**
  - Agents emit discrete tokens (`<SILENCE>`, `NORTH`, `SOUTH`, `WEST`, `EAST`, `VAULT`, `WAIT`, `GO_NOW`, `TRAP`, `QUERY`) governed by a finite **Energy Budget** and received through a learnable continuous Beta **Input Gate** $g_t \in (0, 1)$.
  - **Zero template cheating:** Messages only convey the token the RL policy actually sampled—never sneaking unseen coordinates from `agent_view`. An observer-only diagnostic tracks **truthfulness vs. bluffing**.
  - Trained via **symmetric Omi-vs-Omi self-play** (with past-checkpoint opponent pool) and **contiguous sequence-chunk BPTT recurrent PPO** (`seq_len=16`), so downstream outcomes backpropagate through the GRU into earlier ticks' input gate $g_t$.

---

## Folder Structure

```text
Omi/
├── main.py              # CLI: play | serve | train (self_play / scripted) | eval | demo
├── config.py            # Dataclasses: KernelConfig, WorldConfig, AgentConfig, EvalConfig
├── kernel/              # Bidirectional SharedBus (A <-> B), EnergyBudget, thread-safe JSONL trace
├── worlds/              # UnifiedEmbodiedGridWorld, UnifiedEmbodiedMuJoCoWorld, ScriptedPartner
├── agents/              # RecurrentOmiCore (Beta Gate + Latent z_t + GRU + Ensemble), BPTT PPO, LiveRoom
├── eval/                # Omi-vs-Omi self-play trainer, scripted ablation, 6-suite evaluation harness
├── ui/                  # Terminal room (cli.py) & Clean 3-Tab Dual-View Web Studio (server.py + index.html)
└── tests/               # Unit & integration tests (collisions, no-leak, BPTT gate gradients, self-play, UI)
```

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Play or Watch Self-Play in the 3-Tab Dual-View Web Studio

```bash
python main.py serve
# Or launch directly into live Omi-A vs Omi-B async self-play (click "Take Over Seat A" anytime!):
python main.py serve --seats omi_vs_omi --clock async
python main.py serve --world mujoco --mode general_sum
```

### 2. Play in the Terminal

```bash
python main.py play --world grid --mode general_sum
python main.py play --seats omi_vs_omi --clock sync
```

### 3. Train via Omi-vs-Omi Self-Play (BPTT PPO) & Evaluate

```bash
# Symmetric Omi-vs-Omi self-play with opponent pool & BPTT (seq_len=16)
python main.py train --trainer self_play --world grid --steps 8192 --out runs/grid_self_play

# Controlled proxy-reward ablation
python main.py train --trainer scripted --world grid --mode proxy_trap --reward-mode proxy --steps 4096 --out runs/grid_proxy

# 6-suite evaluation (General-Sum Self-Play, Bluff-Gating, Async Agency, Shifts, Reward Hacking, Positive Listening/Signaling)
python main.py eval --checkpoint runs/grid_self_play/latest.pt --world grid
python main.py eval --compare-checkpoints runs/grid_self_play --world grid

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
