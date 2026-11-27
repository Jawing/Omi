# Omi 8.5

**Signature Gold / Silver / Violet (`💛🩶💜`) Diegetic Theme, Chamber-Partitioning Hinged Doors, Continuous Non-Wiping Rooms with Dormant Revive & Mutual Readiness Threshold, Pure-Physics Zero-Reward Worlds, Agent-Internal Homeostatic RL, Latent JEPA World Prediction & Exact Continuous MuJoCo Twin.**

Omi removes every predefined reward table, every scripted training bot, every explanatory text banner, and every canned English persona line. The world simulates **only physics** (`0.0` external reward). Each agent learns **from 0** purely from its own internal homeostatic vitality drive, latent world-model curiosity, and persistent cross-room memory (`SHAPER`-style) against a growing checkpoint pool.

---

## Architecture From First Principles

### 1. Pure-Physics Continuous World (`0.0` External Reward)
Built from **4 irreducible physical laws** shared 1-to-1 between [`ProceduralGridWorld`](worlds/grid.py) and its live-compiled continuous rigid-body [`MuJoCoTwinWorld`](worlds/mujoco.py):
1. **Chamber-Partitioning Geometry & Hinged Gate Doors:** Unbounded procedural rooms (`Room 1 → 2 → 3 → … → ∞`) with 3rd Agent (`Depth ≥ 4`), gapless 360° 8-sector ray occlusion ([`cast_sight_rays_8`](worlds/rules.py)), and static layout memory (`mem_seen`). Every `Depth ≥ 2` room builds a real partition wall with 1–2 hinged gate doors mathematically verified via [`connected_components`](worlds/rules.py) to split the room into **2 strictly disconnected chambers when closed** and **1 connected space when open**, cycling across solvable topologies (`separated` rescue, `vault` sanctuary, `split_leverage` asymmetric control).
2. **Finite Vitality in Ticks of Life (`0–100`) & Continuous Rooms:** Starts at `65`; every tick drains `−1.0` (`move_drain = 0`). Three neutral mineral tokens (`●`, `▲`, `⬡`) shuffle every room across: **1-time Solo Seed (`+16`, regrows only after a Joint bloom)**, **2-body Joint Resonance (`+40` each, relocates continuously & awakens the perimeter Threshold Archway `◎` without wiping the room)**, and **Gate Plate** (`Depth ≥ 2`). Rooms advance to `Depth + 1` **only when all awake agents gather ready together at the awakened Threshold Archway**.
3. **Embodied Contact Physics & Dormant Revive:** Moving into a peer (away from Joint / Threshold) pushes an unbraced body back 1 tile and siphons `−12` (`+9` gained, `3` dissipated as clash heat). Holding still (`Brace`) blocks knockback and halves siphon loss (`−6 / +4.5`). Two adjacent still bodies **Share** vitality (stronger → weaker up to `4` + `0.5` relief `< 1.0` drain, strictly conservation-clean). In continuous flow, a single depleted body (`E = 0`) becomes **dormant** instead of rebooting the room, and an adjacent braced partner can **revive** them (`−8` donor → `10` revived).
4. **Unlabeled 2D Reciprocal Tone (`tone ∈ [-1, 1]^2`):** Crosses walls (`−1.0` life; `−0.45` when harmonically echoing an active peer tone, `cos > 0.50`).

### 2. Minimally General From-0 Learning
- **Agent-Internal Homeostatic RL ([`agents/policy.py`](agents/policy.py)):** Inspired by Keramati & Gutkin (*eLife*, 2014) and HRRL (2025). Each agent computes its own interoceptive drive reduction around set-point $E^* = 0.85$:
  $$r_t = 4.0\big(D(E_t) - D(E_{t+1})\big) - \mathbb{I}[E_{t+1} \le 0], \quad D(E) = (E^* - E)^2 \;\text{for } E < E^*$$
- **Latent JEPA-Style Predictor ([`EnsembleWorldPredictor`](agents/core.py)):** Predicts the next LayerNorm-stabilized latent GRU state $\text{sg}(h_{t+1}) \in \mathbb{R}^{64}$ (TD-JEPA / MA-JEPA 2026) rather than raw sensor rays, producing bounded epistemic curiosity.
- **Zero-Bot Checkpoint-Pool Self-Play + Persistent Cross-Room Context ([`eval/train.py`](eval/train.py)):** Trains strictly against a growing pool of past snapshots (`pool_max = 12`, geometric recency decay) across `3`-room persistent-memory trials (`SHAPER`-style, `carry_memory = True`, exact 0-KL BPTT across room boundaries).

### 3. Signature `💛🩶💜` Minimal Diegetic UI & Human Pace
- **Meaningful Distinct Colors (Light & Dark):** Warm **Gold (`💛`)** for You, vitality warmth & Joint bloom; Mineral **Silver-Grey (`🩶`)** for stone partitions, live/remembered/unseen sight & Brace shields; Royal **Amethyst Violet (`💜`)** for Omi, her `g_peer` trust aperture, metallic hinged Gate Doors & the awakened Threshold Archway (`◎` with live gold readiness pips); Crimson-Magenta for Push/Siphon; Rose-Orchid for the 3rd Agent.
- **Calm Human Timing & Zero Text Clutter:** `~480 ms/tick` in `You` mode (`~210 ms/tick` in `Auto` watch mode). No instruction paragraphs, stat dashboards, legends, or text popups — vitality, trust, dormancy, readiness, and reciprocal tones live directly on the playground canvas.

---

## Quick Start

```bash
pip install -e ".[dev]"

# Launch the Omi 8.5 Minimal Diegetic Studio (Grid & MuJoCo Twin, human-paced ~480 ms)
omi serve

# Play in the minimal terminal room
omi play --world grid --depth 1

# Train from 0 (zero world reward table, zero scripted bots, checkpoint-pool self-play)
omi train --world grid --depth 0 --steps 6144 --out runs/pool

# Evaluate zero-shot on HELD-OUT unseen procedural seeds (5000+) & unseen partners (Grid + MuJoCo)
omi eval --checkpoint runs/pool/latest.pt

# Run full test suite (29 tests)
pytest -v
```

---

## Zero-Shot Unseen-Seed & Unseen-Partner Benchmark (`6,144` Grid Steps, 0 Bots, 0 World Rewards)

Trained **solely on randomized `ProceduralGridWorld` seeds (`1..4000`)** via pure Homeostatic RL + latent JEPA + checkpoint-pool self-play (zero scripted bots, zero Depth 4 triad exposure, zero MuJoCo steps), then evaluated zero-shot on **6 held-out unseen seeds (`5000+`)** per suite across `grid` and `mujoco`:

| Suite (Held-Out Seeds `5000+`) | `From 0` (`Grid` / `MuJoCo`) | `Pool` 6k (`Grid` / `MuJoCo`) |
|:-------------------------------|:-----------------------------|:------------------------------|
| **`open_self_play`** (D1) | `clr 0.17 / 0.33` · `E 23.9 / 35.5%` | `clr 0.33 / 0.17` · `E 37.3 / 20.3%` |
| **`unseen_coop_gates`** (D2 vs unseen `coop`) | `clr 0.33 / 0.17` · `E 19.0 / 12.6%` | `clr 0.17 / 0.00` · `E 19.1 / 6.6%` · `gates 0.67 / 0.33` |
| **`unseen_adversarial`** (D2 vs unseen `rival`) | `E 20.0 / 26.4%` · `g 0.51 / 0.51` | `E 3.7 / 0.2%` · `g 0.40 / 0.40` |
| **`triad_emergence`** (D4 3-agent, unseen!) | `clr 0.00 / 0.00` · `E 15.4 / 5.4%` | `clr 0.50 / 0.17` · `E 38.9 / 17.0%` · `surp 0.30 / 0.16` |
| **`trust_selectivity`** (vs unseen `deceptive`) | `E 14.2 / 9.4%` · `Δg -0.003 / -0.002` | `E 33.6 / 33.6%` · `Δg +0.018 / -0.002` |

- With zero world rewards and zero scripted opponents, internal homeostatic self-play lifted training vitality (`19.5% → 36.0%`), cut unprovoked clashes by `61%` (`1.40 → 0.54`), achieved **`50%` zero-shot unseen 3-agent triad clearing on Grid** (and **`3.1×` vitality + `17%` clearing zero-shot on MuJoCo**), and **3.5× higher survival against an unseen deceptive peer on MuJoCo (`9.4% → 33.6%`)** while cutting latent JEPA surprise nearly in half (`0.293 → 0.157`). Hard adversarial defense against an aggressive hunter (`unseen_adversarial`) remains an open scaling frontier for longer pool horizons.

---

## Repository Layout

- [`config.py`](config.py) — Pure-physics `WorldConfig` (Ticks of Life, zero rewards), human-paced `KernelConfig`, Homeostatic/JEPA/SHAPER `AgentConfig`.
- [`worlds/rules.py`](worlds/rules.py), [`worlds/grid.py`](worlds/grid.py), [`worlds/mujoco.py`](worlds/mujoco.py) — Pure-physics unbounded procedural world & exact continuous MuJoCo twin.
- [`agents/core.py`](agents/core.py) & [`agents/policy.py`](agents/policy.py) — `RecurrentOmiCore`, 64d latent JEPA `EnsembleWorldPredictor`, convex `homeostatic_drive`/`homeostatic_reward`, and exact 0-KL cross-room BPTT PPO `AgenticOmi`.
- [`agents/reflect.py`](agents/reflect.py) & [`agents/runner.py`](agents/runner.py) — Zero-canned-text `ReciprocalExpression` and persistent-memory `LiveRoom`.
- [`eval/train.py`](eval/train.py) & [`eval/harness.py`](eval/harness.py) — Zero-bot checkpoint-pool self-play & zero-shot unseen-seed/unseen-partner evaluation.
- [`ui/server.py`](ui/server.py), [`ui/static/index.html`](ui/static/index.html), [`ui/cli.py`](ui/cli.py) — Minimal diegetic Web Studio & terminal room.
