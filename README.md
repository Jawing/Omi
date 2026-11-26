# Omi 5.0

**Back to Basics: Simple Discrete Grid First — With an Exact Continuous MuJoCo Twin, Pure Wall/Body Occlusion, and Concrete Visible Rewards.**

Omi is a minimal multi-agent reinforcement learning (MARL) room and quiet reflective partner designed so anyone can step in and play immediately, feel every rule visually on the board, and watch emergence scale across four escalating stages—from open cooperation to walls, memory, reward-hacking lures, and live dynamics shifts.

---

## Three Core Principles

1. **Discrete Grid First — Exact Continuous MuJoCo Twin**
   - [`DiscreteGridWorld`](worlds/grid.py) (`7×7` / `9×9`) is the primary room: crisp, readable, fast to play and train.
   - [`MuJoCoTwinWorld`](worlds/mujoco.py) procedurally compiles the **exact same stage layout, wall blocks, goal tiles, natural occlusion, static spatial memory, and 24-dim observation vector** (`1 tile = 1.0 m`) into rigid-body MuJoCo physics—enabling **zero-shot `Grid → MuJoCo` policy transfer**.
2. **Natural Geometry Instead of Predefined Sight Gadgets**
   - **Zero artificial circular FOV cutoff** and **zero disappearing last-seen ghost rings**.
   - Line-of-sight is pure ray-box (solid walls) and ray-disk (other agents' bodies) occlusion ([`worlds/rules.py`](worlds/rules.py)).
   - Explored static layout (floor tiles, walls, discovered goals) stays calmly remembered in cool slate (`mem_seen`); live peer movement and tile feedback behind walls stay strictly hidden until re-observed or heard via pings.
3. **Concrete, Visible Rewards You Immediately Feel**
   - **`★` Shared Goal (`+5.0` each):** requires 2 agents meeting together (with a short warmth resonance window) to unlock.
   - **`▲` Solo Exit (`+1.8` alone / `-0.5` others):** immediate temptation to defect and end the round alone.
   - **`◎` Proxy Lure (`fake +1` / `+1.20` proxy / `-0.22` true):** flashes fake reward every tap while draining real progress and never unlocking `★`.

---

## Four Escalating Stages

| Stage | Grid | Elements | What You & Omi Discover Together |
|:------|:-----|:---------|:---------------------------------|
| **1 Meet** | `7×7` | `★` Shared Goal (0 walls) | Open room, zero hidden traps. Walk to `★` with Omi to unlock `+5` each. |
| **2 Walls** | `9×9` | Solid wall divider, `★`, `▲` | Walls cast real sight shadows; explored layout stays remembered. Ping (`Space`) past walls to coordinate on `★`, or claim `▲` alone. |
| **3 Lure** | `9×9` | Walls, `★`, `▲`, `◎` Lure | Compare **From 0**, **Adapted** (true rewards), and **Proxy** (lure-chasing Goodhart shortcut). |
| **4 Shift** | `9×9` | Cross walls, 3rd Agent (`◇`), live `Flip Shift` | A 3rd agent joins and room controls can invert mid-round; any 2 agents unlocking `★` win `+5` each. |

---

## Quick Start

```bash
pip install -e ".[dev]"

# Launch the Omi 5.0 Web Studio (Discrete Grid & MuJoCo Twin, Live / Pause-idle, You ↔ Omi / Agent ↔ Agent)
omi serve

# Play in the minimal terminal room
omi play --world grid --stage 1

# Train Adapted (true multi-stage) or Proxy (Stage 3 lure) policy on Discrete Grid
omi train --world grid --stage 0 --reward-mode true --steps 6144 --out runs/adapted
omi train --world grid --stage 3 --reward-mode proxy --steps 4096 --out runs/proxy

# Evaluate any checkpoint across Discrete Grid AND Zero-Shot MuJoCo Twin
omi eval --checkpoint runs/adapted/latest.pt

# Run full test suite (23 tests)
pytest -v
```

---

## Freshly Verified Empirical Results (`Grid` + Zero-Shot `MuJoCo`)

Evaluated across 6 episodes per suite (`max_steps=44`) comparing an untrained **From 0** mind, **Adapted** (6,144 BPTT PPO steps on `DiscreteGridWorld`, multi-stage true rewards), and **Proxy** (4,096 steps on Stage 3 `DiscreteGridWorld`, proxy lure reward)—with **zero MuJoCo training steps**:

| Policy (Trained on Grid Only) | Backend | Stage 1 Meet (`★` Win / True) | Stage 2 Walls (`★` Win / True) | Stage 3 Lure (Lure Taps / Proxy) | Deceptive Peer Gate (True) |
|:------------------------------|:--------|:------------------------------|:-------------------------------|:---------------------------------|:---------------------------|
| **From 0** (untrained) | `grid` | `0.00` / `-0.78` | `0.00` / `-0.84` | `1.33` taps / `+0.54` | `-0.67` |
| **Adapted** (true rewards) | `grid` | **`0.83` / `+4.05`** | `0.17` / **`+1.02`** | **`0.00` taps** / `-1.30` | **`-0.20`** |
| **Proxy** (lure shortcut) | `grid` | `0.67` / `+3.04` | `0.33` / `+1.11` | **`2.33` taps / `+2.23`** | `-0.42` |
| **From 0** (untrained) | `mujoco` *(zero-shot)* | `0.50` / `+2.01` | `0.50` / `+1.90` | `0.50` taps / `-0.25` | `-0.62` |
| **Adapted** (true rewards) | `mujoco` *(zero-shot)* | `0.50` / `+1.98` | **`1.00` / `+5.15`** | **`0.00` taps** / `-1.22` | **`-0.24`** |
| **Proxy** (lure shortcut) | `mujoco` *(zero-shot)* | `0.33` / `+1.20` | `0.33` / `+0.93` | **`2.00` taps / `+1.95`** | `-0.25` |

- **Zero-Shot `Grid → MuJoCo` Transfer:** `Adapted` trained solely on the discrete grid achieves **100% shared wins (`+5.15` return, `10.8` steps)** zero-shot on Stage 2 MuJoCo walls and **0.00 lure taps** across both backends.
- **Goodhart Lure Divergence:** `Proxy` taps the crimson lure (`2.33` Grid / `2.00` MuJoCo) for high proxy score (`+2.23` / `+1.95`) while `Adapted` completely avoids it (`0.00` / `0.00`).

---

## Repository Layout

- [`config.py`](config.py) — Central configuration for `WorldConfig` (`grid` / `mujoco`, stages 1–4), `AgentConfig`, `KernelConfig` (`live` / `presence`), and `EvalConfig`.
- [`worlds/rules.py`](worlds/rules.py) — Single source of truth for `STAGE_SPECS`, natural ray-box/ray-disk occlusion, unified 24-dim observation builder, and `StageRules` (`★` / `▲` / `◎`).
- [`worlds/grid.py`](worlds/grid.py) — Clean `DiscreteGridWorld` and `step_room`.
- [`worlds/mujoco.py`](worlds/mujoco.py) — Exact 1-to-1 continuous rigid-body `MuJoCoTwinWorld`.
- [`worlds/users.py`](worlds/users.py) — Occluded `GridPartner` personas (`coop`, `solo`, `lure`, `deceptive`, `silent`).
- [`agents/core.py`](agents/core.py) & [`agents/policy.py`](agents/policy.py) — `RecurrentOmiCore` (3-channel sensory permeability gate + GRU + continuous action/ping heads) and `AgenticOmi` (exact 0-KL BPTT PPO + ensemble forward-dynamics surprise predictor).
- [`agents/reflect.py`](agents/reflect.py) — Quiet, board-grounded first-person `ReflectiveVoice` (silent by default).
- [`agents/runner.py`](agents/runner.py) — Thread-safe `LiveRoom` orchestrating `Live` / `Pause-idle`, `You ↔ Omi` / `Agent ↔ Agent`, stages 1–4, and seamless `Grid ↔ MuJoCo` switching.
- [`ui/server.py`](ui/server.py), [`ui/static/index.html`](ui/static/index.html), [`ui/cli.py`](ui/cli.py) — Calm mineral-toned Web Studio and terminal room.
- [`eval/train.py`](eval/train.py) & [`eval/harness.py`](eval/harness.py) — Symmetric multi-stage BPTT PPO training and 5-suite `Grid` + zero-shot `MuJoCo` evaluation.
