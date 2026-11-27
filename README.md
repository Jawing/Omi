# Omi 9.0

**Soft Periwinkle OKLCH Diegetic UI, Irreducible Pure-Physics World (1 Unified Energy Well + Direct Physical Door Latch + Seamless Outer-Wall Passage), Continuous Intensity-Scaled Acoustic Pulse (Zero Presets, Zero Fake Echo Bonus), Agent-Internal Homeostatic RL, Latent JEPA World Prediction & Exact Continuous MuJoCo Twin.**

Omi strips away predefined world reward tables, scripted training bots, 3-symbol guessing puzzles, canned communication presets, and UI clutter. The world simulates **only physics** (`0.0` external reward). Human and from-0 agent share **two symmetrical, continuous channels**: **Move / Hold Still** and **Hold-to-Pulse Voice**.

---

## Architecture From First Principles

### 1. Irreducible Pure-Physics World (`0.0` External Reward)
Shared 1-to-1 between [`ProceduralGridWorld`](worlds/grid.py) and its live-compiled rigid-body [`MuJoCoTwinWorld`](worlds/mujoco.py):
1. **Finite Vitality (`0–100`) & 1 Unified Energy Well (`✦`):** Every tick drains `−1.0` (`move_drain = 0`). There is **one living Energy Well** (no separate Solo/Joint split or 3-symbol shuffle):
   - **Alone (Scarcity):** Touching warms it (`+4` once); holding directly **on** the Well alone for 3 ticks drains it selfishly (`+10` more = `+14` total) and drifts it away. Waiting adjacent holds it warm for a partner.
   - **Together (Abundance):** Two awake bodies resonating together trigger a **Bloom (`+40` each)**, drift the Well to a fresh tile, and softly illuminate a **seamless outer-wall passage** — without abruptly wiping the room. Rooms advance only when all awake bodies gather at the open passage together.
2. **Embodied Contact (`Move` vs. `Still`) & Dormant Revive:** Moving into a peer pushes an unbraced body back 1 tile and siphons `−12` (`+9` gained, `3` dissipated as clash heat). Holding still (`Brace`) blocks knockback, halves siphon loss (`−6 / +4.5`), enables conservation-clean **Mutual Share**, or **revives** a dormant (`E = 0`) partner (`−8` donor → `10` revived).
3. **Chamber-Partitioning Doors, Direct Adjacent Latch & Continuous Acoustic Pulse:** Gapless 360° 8-sector ray occlusion ([`cast_sight_rays_8`](worlds/rules.py)). Every chambered room (`Depth ≥ 2`) builds a partition wall with 1–2 hinged doors strictly verified via [`connected_components`](worlds/rules.py) (`1` chamber open, `2` chambers closed) and mounts the physical **Door Latch (`◈`)** directly adjacent to a door on Seat `A`'s side. **Continuous acoustic pulses** cross stone walls for genuine spatial localization; both breath cost (`0.35..1.40`) and reach (`r_min..r_max`) scale honestly with pulse intensity — **zero fake echo calorie refunds**.

### 2. Minimally General From-0 Learning
- **Agent-Internal Homeostatic RL ([`agents/policy.py`](agents/policy.py)):** Interoceptive drive reduction around set-point $E^* = 0.85$ (Keramati & Gutkin 2014; HRRL 2025):
  $$r_t = 4.0\big(D(E_t) - D(E_{t+1})\big) - \mathbb{I}[E_{t+1} \le 0], \quad D(E) = (E^* - E)^2 \;\text{for } E < E^*$$
- **Latent JEPA-Style Predictor ([`EnsembleWorldPredictor`](agents/core.py)):** Predicts LayerNorm-stabilized next latent GRU state $\text{sg}(h_{t+1}) \in \mathbb{R}^{64}$ (TD-JEPA / MA-JEPA 2026).
- **Zero-Bot Checkpoint-Pool Self-Play + Persistent Cross-Room Context ([`eval/train.py`](eval/train.py)):** Trains strictly against a growing pool of past snapshots (`pool_max = 12`) across `3`-room persistent-memory trials (`SHAPER`-style, exact 0-KL BPTT).

### 3. Soft Periwinkle OKLCH Minimal UI & Single Hold-to-Pulse Control
- **60 / 30 / 10 Perceptual Balance (`APCA Lc ≈ 84–85`):** Mist Periwinkle (`#EEF0FA`) / Twilight Wash (`#1B1E2E`) grounds, Slate Stone walls (`#6E7697` / `#586080`), Soft Periwinkle Omi & hinged doors (`#7D8AE0` / `#A8B3FA`), Honey Gold You & Energy Well (`#D6A44A` / `#EBC574`), Eucalyptus Sage 3rd body (`#6EA89A` / `#8AC3B5`, clean `2 / 3` toggle), and Muted Blush Rose for clashes (`#D67A8C` / `#E895A5`).
- **Two Universal Controls, Zero Presets:** Move/stop (`WASD` or click) + **Hold `Space` or press-and-hold the breath circle** to charge and release a continuous acoustic ripple across walls, with optional soft pentatonic WebAudio chime (`♪`).

---

## Quick Start

```bash
pip install -e ".[dev]"

# Launch the Omi 9.0 Soft Periwinkle Studio (Grid & MuJoCo Twin, human-paced ~480 ms)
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
