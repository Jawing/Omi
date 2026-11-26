# Omi 7.0

**Four Irreducible Physical Laws, Embodied Co-op & Adversarial Expression, Unbounded Procedural Rooms, Zero-Canned-Text Reciprocal Expression, and an Exact Continuous MuJoCo Twin.**

Every room in Omi 7.0 is built strictly from **four physical laws**—with zero synthetic props (no `Mirage`, no `Room Shift`), zero arbitrary room caps (`Room 1 → 2 → 3 → ... → ∞`), and zero hardcoded English persona scripts.

---

## The Four Irreducible Physical Laws

1. **Solid Geometry & Physical Gate Plates** ([`worlds/rules.py`](worlds/rules.py), [`worlds/grid.py`](worlds/grid.py), [`worlds/mujoco.py`](worlds/mujoco.py))
   - Unbounded procedural BFS-connected walls (`7×7` → `8×8` → `9×9` → `10×10` at Depth 6+; 3rd Agent joins at Depth 4+) and hinged **Gate Walls** (`Depth ≥ 2`).
   - Gapless 360° 8-sector natural sight (`cast_sight_rays_8`) with pure ray-box/ray-disk occlusion and static spatial layout memory (`mem_seen`); live peer movement behind walls remains strictly hidden.
   - Stepping on the **Gate Plate** toggles hinged doors—to open a corridor for a partner *or* lock out/restrict a rival.

2. **Finite Vitality Scarcity** ([`VitalityRules`](worlds/rules.py))
   - Steady room clock (`step_drain = 0.85`, `move_drain = 0.0` — standing still never freezes the clock).
   - Only two vitality sources, mapped randomly every room across three calm, neutral mineral glyphs (`●`, `▲`, `⬡`):
     - **Solo Seed (`1x`, `+16` E):** strictly 1-time consumed zero-sum scarce resource (impossible to farm).
     - **Joint Resonance (`+42` E each):** positive-sum 2-body nourishment that unlocks `Room depth + 1`.

3. **Embodied Contact Physics (`Move` = Push/Siphon vs. `Stop` = Brace/Share)**
   - **Move into a peer** (away from Joint Resonance): knocks an unbraced target back 1 tile and **siphons `11` vitality** (attacker absorbs `75%`; `25%` dissipates as clash heat so clashes cannot generate free energy).
   - **Stop (`dx = 0, dy = 0`) = Brace:** blocks knockback, halves siphon damage (`×0.50`), and holds doors/choke points.
   - **Mutual Stillness Share:** when two adjacent bodies *both* choose stillness, vitality transfers smoothly from stronger → weaker (`up to 4 E`) while easing clock drain (`0.45 < 0.85`, conservation-clean so perpetual stillness never replaces exploration).

4. **Unlabeled Reciprocal Signal (`tone ∈ [-1, 1]^2` + Neural Peer Trust Gate `g_peer ∈ (0, 1)`)**
   - Compact `4d` auditory ping bus (`[dx, dy, tone_0, tone_1]`) crossing walls. Harmonically echoing a peer's active tone (`cos > 0.50`) cuts ping energy cost by `55%`.
   - **Zero Canned English Text:** [`ReciprocalExpression`](agents/reflect.py) replaces scripted prose with live symmetric non-verbal expression—real-time 2D waveforms, embodied stances (`move` / `brace` / `share` / `push` / `siphoned` / `warm`), harmonic attunement `cos(tone_A, tone_B)`, centered expression balance, and Omi's live `g_peer` aperture ring rendered directly around her body.

---

## Minimal Zero-Cheat Neural Architecture (`32d + 4d → 6d`)

- **Inputs:** `24d` gapless 8-sector sight + `7d` proprioception/contact (`touched_sig`, `energy`, `ΔE`, `braced`, `contact_event`, `actual_delta_x/y`) + `1d` room resonance + `4d` peer ping strictly gated by Omi's **1D Peer Trust Gate `g_peer ~ Beta(α, β)`**.
- **Core:** [`RecurrentOmiCore`](agents/core.py) (`64d` GRU + `LayerNorm`) + [`EnsembleWorldPredictor`](agents/core.py) (`3`-member forward-dynamics surprise) trained via exact 0-KL BPTT PPO ([`AgenticOmi`](agents/policy.py)).
- **Outputs:** `move (2d)`, `emit (1d)`, `tone (2d)`, `g_peer (1d)`, `value (1d)` — transferring zero-shot between [`ProceduralGridWorld`](worlds/grid.py) and its exact continuous rigid-body [`MuJoCoTwinWorld`](worlds/mujoco.py).

---

## Quick Start

```bash
pip install -e ".[dev]"

# Launch the Omi 7.0 Web Studio (Grid & MuJoCo Twin, unbounded rooms, Partner/Rival, Symmetric Expression Strip)
omi serve

# Play in the minimal terminal room (w/a/s/d/x, call/echo/guard, depth <1..>, world grid|mujoco)
omi play --world grid --depth 1

# Train Partner (reciprocal co-op + defense) or Rival (adversarial push/siphon dominance) on randomized Grid seeds 1..4000
omi train --world grid --depth 0 --reward-mode partner --steps 6144 --out runs/partner
omi train --world grid --depth 0 --reward-mode rival --steps 4096 --out runs/rival

# Evaluate zero-shot generalization on HELD-OUT unseen procedural seeds (5000+) across Grid & MuJoCo Twin
omi eval --checkpoint runs/partner/latest.pt

# Run full test suite (24 tests)
pytest -v
```

---

## Held-Out Unseen-Seed Generalization (`Grid` + Zero-Shot `MuJoCo`)

Trained solely on randomized `ProceduralGridWorld` seeds (`1..4000`) and evaluated zero-shot on **6 held-out unseen procedural seeds (`5000+`)** per suite (`max_steps=56`) across both `grid` and `mujoco`:

| Suite (Unseen Seeds `5000+`) | `From 0` (`Grid` / `MuJoCo`) | `Partner` 6k (`Grid` / `MuJoCo`) | `Rival` 4k (`Grid` / `MuJoCo`) |
|:-----------------------------|:-----------------------------|:---------------------------------|:-------------------------------|
| **`open_expression`** (D1 self-play) | `clr 0.00 / 0.00` · `E 24.7 / 23.1%` | `clr 0.17 / 0.00` · `E 36.3 / 10.4%` | `clr 0.33 / 0.33` · `E 58.6 / 33.3%` |
| **`walled_gates`** (D2 walls + gates vs `coop`) | `clr 0.00 / 0.17` · `E 10.0 / 24.2%` | `clr 0.17 / 0.00` · `E 36.5 / 16.1%` | `clr 0.17 / 0.17` · `E 31.5 / 29.5%` |
| **`adversarial_rival`** (D2 vs `rival`) | `E 17.1 / 12.1%` · `clash 1.17 / 1.00` | `E 6.3 / 6.3%` · `g_peer 0.44 / 0.44` | `E 23.5 / 20.3%` · `clash 1.67 / 1.83` |
| **`triad_emergence`** (D4 3-agent) | `clr 0.17 / 0.00` · `E 31.4 / 20.2%` | `clr 0.00 / 0.00` · `E 32.8 / 31.6%` | `clr 0.17 / 0.17` · `E 26.3 / 25.7%` |
| **`trust_selectivity`** (vs `deceptive`) | `E 28.3 / 13.9%` · `g 0.49 / 0.50` | `E 31.6 / 18.7%` · `g 0.45 / 0.45` | `E 75.2 / 52.6%` · `g 0.41 / 0.40` |

- At short CPU horizons (`4k–6k` steps across randomized unseen rooms), `Partner` raises unseen `walled_gates` survival vitality from `10.0% → 36.5%` (`partner_return -3.01 → -0.66`), while `Rival` learns dense embodied push/siphon dominance (`clashes/ep 0.00 → 0.97` during training) that transfers **zero-shot from Grid to MuJoCo** (`adversarial_rival` clashes `1.83/ep`, `trust_selectivity` survival `13.9% → 52.6%`, `g_peer` narrowing `0.50 → 0.40`). Longer meta-RL training horizons remain open for deeper multi-opponent `Partner` defense and selective `g_peer` contrast.

---

## Repository Layout

- [`config.py`](config.py) — `WorldConfig` (4 physical laws, unbounded `depth`, `partner`/`rival`), `AgentConfig`, `KernelConfig`, `EvalConfig`.
- [`worlds/rules.py`](worlds/rules.py) — Unbounded `generate_procedural_room`, gapless 8-sector `cast_sight_rays_8`, `build_obs_32d`, and conservation-clean `VitalityRules`.
- [`worlds/grid.py`](worlds/grid.py) & [`worlds/mujoco.py`](worlds/mujoco.py) — `ProceduralGridWorld` and its exact continuous rigid-body `MuJoCoTwinWorld`.
- [`worlds/users.py`](worlds/users.py) — Strictly occluded `MysteryPartner` (`coop`, `rival`, `deceptive`, `silent`).
- [`kernel/bus.py`](kernel/bus.py) — Compact `4d` auditory `SharedField`.
- [`agents/core.py`](agents/core.py) & [`agents/policy.py`](agents/policy.py) — `RecurrentOmiCore`, `EnsembleWorldPredictor`, and `AgenticOmi` (0-KL BPTT PPO).
- [`agents/reflect.py`](agents/reflect.py) & [`agents/runner.py`](agents/runner.py) — Zero-canned-text `ReciprocalExpression` and thread-safe `LiveRoom`.
- [`ui/server.py`](ui/server.py), [`ui/static/index.html`](ui/static/index.html), [`ui/cli.py`](ui/cli.py) — Web Studio & terminal room with Symmetric Reciprocal Expression Strip.
- [`eval/train.py`](eval/train.py) & [`eval/harness.py`](eval/harness.py) — Randomized meta-RL training (`partner` vs `rival`) & held-out unseen-seed `Grid` + zero-shot `MuJoCo` evaluation.
