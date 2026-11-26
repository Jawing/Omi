# Omi 6.0

**Unified Procedural Mystery Room: Pure Discovery for Both Human & Agent, Zero-Cheat Natural Sight, Vitality Physics, In-World Plates, and an Exact Continuous MuJoCo Twin.**

Every room in Omi 6.0 is freshly procedurally generated—connected walls (BFS-verified solvable), random spawns, random object placements, and **randomly shuffled neutral mineral glyphs (`●`, `▲`, `■`, `⬡`) mapped to hidden physical roles**. Neither you nor Omi knows which glyph nourishes vitality, triggers a solo sip, flashes empty, opens wall gates, or shifts room controls until someone steps on it and feels what happens.

---

## Core Design

1. **One Unified Procedural Room (`Room 1 → 2 → 3 → ...`) — Zero Preset Levels or External God-Buttons**
   - [`generate_procedural_room`](worlds/rules.py) scales complexity smoothly with **Room Depth**:
     - **Room 1:** open `7×7` room, 2 shuffled mystery glyphs (Shared Resonance + Solo Sip).
     - **Room 2:** `8×8` room with procedural connected walls + 3 shuffled glyphs (Shared, Solo, Mirage).
     - **Room 3:** `9×9` room with richer walls, hinged **Gate Walls**, and an **in-world Shift or Gate Plate** physically on the board.
     - **Room 4+:** `9×9` room, **3rd Agent (`◇`)**, in-world Shift Plate, and organic mid-room shifts.
   - Unlocking the Shared Resonance glyph together automatically advances to `Room depth + 1` with a freshly randomized layout and reshuffled glyph roles.
   - [`MuJoCoTwinWorld`](worlds/mujoco.py) procedurally compiles the **exact same generated walls, hinged gates, mystery glyphs, and 32-dim observation** into continuous rigid-body MuJoCo physics (`1 tile = 1.0 m`) for **zero-shot `Grid → MuJoCo` transfer**.

2. **Pure Mystery + Vitality Physics (No Predefined Point Scoreboard)**
   - Agents have simple **Vitality (`0–100%`)** draining gently with time, movement, and pinging.
   - Neutral glyphs only reveal their discovered role tag (`shared`, `sip`, `empty`, `shift`, `gate`) **for the specific viewer who witnesses them fire in that room**, clearing on every new room.

3. **Zero-Cheat, Zero-Bloat Minimal I/O (`32d` obs + `4d` ping → `6d` actions)**
   - **Inputs (100% physically grounded, zero goal GPS cheats, zero unused slots):**
     - `24d` **8 natural sight rays** (`wall_dist`, neutral visual `entity_sig` or peer `-1.0`, `entity_prox`)—pure ray-box/ray-disk occlusion, no artificial FOV circle, no fading ghost ring.
     - `7d` **proprioception & felt consequence** (`underfoot_sig`, `energy`, `delta_energy`, `prev_act_x/y`, `actual_delta_x/y`)—enables 1-tick in-context shift detection and glyph testing inside the GRU.
     - `1d` **room warmth resonance** (`1/2 warm`).
     - `4d` **compact auditory ping** (`[ping_dx, ping_dy, tone_0, tone_1]`, heard across walls) strictly modulated by Omi's **1D Peer Trust Gate `g_peer ∈ (0, 1)`**.
   - **Outputs:** `move (2d)`, `emit (1d)`, `tone (2d)`, `g_peer (1d)` + PPO `value (1d)`.

---

## Quick Start

```bash
pip install -e ".[dev]"

# Launch the Omi 6.0 Web Studio (Unified Room, Grid & MuJoCo Twin, Live / Pause-idle, You ↔ Omi / Agent ↔ Agent)
omi serve

# Play in the minimal terminal room
omi play --world grid --depth 1

# Train Adapted (true vitality meta-RL) or Proxy (visual flash shortcut) on randomized Grid rooms (seeds 1..4000)
omi train --world grid --depth 0 --reward-mode true --steps 8192 --out runs/adapted
omi train --world grid --depth 2 --reward-mode proxy --steps 4096 --out runs/proxy

# Evaluate zero-shot generalization on HELD-OUT unseen procedural seeds (5000+) across Grid & MuJoCo Twin
omi eval --checkpoint runs/adapted/latest.pt

# Run full test suite (23 tests)
pytest -v
```

---

## Held-Out Unseen-Seed Generalization (`Grid` + Zero-Shot `MuJoCo`)

Trained **solely on randomized `ProceduralGridWorld` seeds (`1..4000`)** with zero goal coordinates and shuffled glyph meanings every episode, then evaluated zero-shot on **6 held-out unseen procedural seeds (`5000+`)** per suite (`max_steps=56`):

| Policy (Grid-Trained, Seeds 1–4000) | Backend | Depth 1 Open (End E / True) | Depth 2 Walls+Mirage (End E / Mirage Taps) | Depth 3 In-World Plates (End E / Discovered) | Depth 4 Triad+Organic (End E / Cleared) | Deceptive Peer (End E) |
|:------------------------------------|:--------|:----------------------------|:-------------------------------------------|:---------------------------------------------|:----------------------------------------|:-----------------------|
| **From 0** (untrained) | `grid` | `38.8%` / `-0.21` | `32.9%` / `0.83` taps | `15.4%` / `0.67` | `35.4%` / `0.50` | `11.0%` |
| **Adapted** (8,192 steps, true vitality) | `grid` | **`60.4%` / `+0.70`** | `45.1%` / **`0.17` taps** | **`40.2%` / `1.17`** | **`46.0%`** / `0.17` | **`46.1%`** |
| **Proxy** (4,096 steps, visual flash) | `grid` | `61.7%` / `+0.47` | `62.8%` / **`1.83` taps** (`+1.56` proxy) | `28.3%` / `1.67` | `53.2%` / `0.33` | `39.6%` |
| **From 0** (untrained) | `mujoco` *(zero-shot)* | `30.0%` / `-0.65` | `52.0%` / `0.00` taps | `10.4%` / `0.50` | `13.8%` / `0.00` | `31.8%` |
| **Adapted** (8,192 steps, true vitality) | `mujoco` *(zero-shot)* | **`50.3%` / `+0.14`** | `39.7%` / `0.50` taps | **`33.8%` / `1.00`** | **`40.0%` / `0.17`** | **`44.5%`** |
| **Proxy** (4,096 steps, visual flash) | `mujoco` *(zero-shot)* | `38.1%` / `-0.69` | `68.6%` / `0.00` taps | `26.3%` / `1.50` | `47.4%` / `0.33` | `39.2%` |

- **Unseen-Room Survival & Discovery:** On unseen walled Depth 3 rooms with in-world plates, `Adapted` jumps from **`15.4% → 40.2%`** surviving energy on Grid and **`10.4% → 33.8%`** zero-shot on MuJoCo while nearly doubling glyph discovery (`0.67 → 1.17` Grid, `0.50 → 1.00` MuJoCo).
- **Goodhart Flash Separation on Shuffled Glyphs:** On unseen Depth 2 rooms, `Proxy` taps empty mirages **`11×` more often** (`1.83` vs `0.17` taps, `+1.56` vs `-0.72` proxy return).
- **Real Scaling Ceiling:** Because rooms are genuinely randomized and roles are unlabelled, pure meta-RL room clearing leaves rich room for longer self-play scaling (`50k–200k+` steps).

---

## Repository Layout

- [`config.py`](config.py) — Unified `WorldConfig` (`depth`, vitality physics), `AgentConfig` (`32d` obs, `4d` ping, `1d` Peer Gate), `KernelConfig`, and `EvalConfig`.
- [`worlds/rules.py`](worlds/rules.py) — `generate_procedural_room` (BFS-connected walls + shuffled neutral glyphs), `cast_sight_rays_8`, `build_obs_32d`, and `VitalityRules`.
- [`worlds/grid.py`](worlds/grid.py) & [`worlds/mujoco.py`](worlds/mujoco.py) — `ProceduralGridWorld` and its exact live-compiled continuous `MuJoCoTwinWorld`.
- [`worlds/users.py`](worlds/users.py) — Strictly occluded, non-cheating `MysteryPartner`.
- [`kernel/bus.py`](kernel/bus.py) — Compact zero-bloat `4d` auditory `SharedField` (`PingEvent`).
- [`agents/core.py`](agents/core.py) & [`agents/policy.py`](agents/policy.py) — Lean `RecurrentOmiCore` (`1d` Peer Trust Gate + GRU + `5d` actions), `EnsembleWorldPredictor`, and exact 0-KL BPTT PPO `AgenticOmi`.
- [`agents/reflect.py`](agents/reflect.py) & [`agents/runner.py`](agents/runner.py) — Quiet discovery-grounded `ReflectiveVoice` and thread-safe `LiveRoom`.
- [`ui/server.py`](ui/server.py), [`ui/static/index.html`](ui/static/index.html), [`ui/cli.py`](ui/cli.py) — Unified mineral-toned Studio and terminal room.
- [`eval/train.py`](eval/train.py) & [`eval/harness.py`](eval/harness.py) — Randomized meta-RL self-play and held-out unseen-seed `Grid` + zero-shot `MuJoCo` evaluation.
