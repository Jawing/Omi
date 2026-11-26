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

2. **Pure Mystery + Vitality Physics (No Predefined Point Scoreboard, Zero Infinite Farming)**
   - Agents share a steady room-time **Vitality (`0–100%`)** clock (`move_drain = 0` so standing still cannot reward-hack survival).
   - **Solo Seed (`1x`)** is strictly **1-time consumed per room** (giving a brief `+14%` boost and vanishing)—making infinite solo farming mathematically impossible so cooperation on the **Shared Resonance** glyph is the only way to sustain vitality and unlock the next room.
   - Neutral glyphs only reveal their discovered role tag (`shared`, `seed`, `empty`, `shift`, `gate`) **for the specific viewer who witnesses them fire in that room**, clearing on every new room.

3. **Zero-Cheat, Zero-Bloat Minimal I/O (`32d` obs + `4d` ping → `6d` actions)**
   - **Inputs (100% physically grounded, zero goal GPS cheats, zero unused slots):**
     - `24d` **gapless 360° 8-sector natural sight** (`wall_dist`, neutral visual `entity_sig` or peer `-1.0`, `entity_prox` per 45° sector)—pure ray-box/ray-disk occlusion, zero blind pie-slices, no artificial FOV circle, no fading ghost ring.
     - `7d` **proprioception & felt consequence** (`last_touched_sig`, `energy`, `delta_energy`, `prev_act_x/y`, `actual_delta_x/y`)—preserves glyph identity on the exact tick a 1-time seed fires and enables 1-tick in-context shift detection inside the GRU.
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
omi train --world grid --depth 0 --reward-mode true --steps 6144 --out runs/adapted
omi train --world grid --depth 2 --reward-mode proxy --steps 4096 --out runs/proxy

# Evaluate zero-shot generalization on HELD-OUT unseen procedural seeds (5000+) across Grid & MuJoCo Twin
omi eval --checkpoint runs/adapted/latest.pt

# Run full test suite (23 tests)
pytest -v
```

---

## Held-Out Unseen-Seed Generalization (`Grid` + Zero-Shot `MuJoCo`)

Trained **solely on randomized `ProceduralGridWorld` seeds (`1..4000`, `6,144` steps)** with gapless 360° 8-sector sight, finite 1-time solo seeds, steady clock drain, zero goal coordinates, and shuffled glyph roles every episode—then evaluated zero-shot on **6 held-out unseen procedural seeds (`5000+`)** per suite (`max_steps=56`):

| Suite (Held-Out Unseen Seeds 5000+) | Discrete Grid (`Adapted`, 6k steps) | Zero-Shot MuJoCo Twin (`Adapted`, 0 MuJoCo steps) |
|:------------------------------------|:------------------------------------|:--------------------------------------------------|
| **`depth1_open_mystery`** | `cleared=0.50` · `E=56.5%` · `true=+1.51` | `cleared=0.33` · `E=39.8%` · `true=+0.28` |
| **`depth2_walls_mirage`** | `cleared=0.33` · `E=43.5%` · `true=+0.03` | `cleared=0.00` · `E=11.9%` · `true=-2.14` |
| **`depth3_inworld_plates`** | `cleared=0.17` · `disc=1.50` · `E=26.3%` | `cleared=0.00` · `disc=1.50` · `E=16.1%` |
| **`depth4_triad_organic`** | `cleared=0.33` · `E=33.5%` · `surprise=0.09` | `cleared=0.33` · `E=36.6%` · `surprise=0.08` |
| **`deceptive_peer_gate`** | `E=51.5%` · `true=+1.14` · `gate_peer=0.44` | `E=52.5%` · `true=+1.04` · `gate_peer=0.49` |

- Closing the stillness and infinite `+sip` loopholes doubled unseen Depth 1 return (`+0.70 → +1.51`), lifted unseen Depth 4 triad clearing to **`33%` on both Grid and zero-shot MuJoCo**, raised unseen glyph discovery to **`1.50`/room** on both backends, and flipped `deceptive_peer_gate` strongly positive (`+1.14` Grid, `+1.04` zero-shot MuJoCo) while tightening `gate_peer` to `0.44`.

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
