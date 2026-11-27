# Omi 10.0

**Transformable Stone Matter (Zero Handcrafted Doors/Switches), 100% Real Exported Neural Weights in Browser + Exact Counterfactual Causal Influence ($D_{\mathrm{KL}}$), ACCEL-Style Stone Micro-Evolution, Agent-Internal Homeostatic RL, Latent JEPA World Prediction & Interactive Glass-Box Soft Periwinkle UI.**

Omi strips away predefined world reward tables, scripted training bots, handcrafted door/latch puzzles, decorative waveform docks, and browser heuristic bots. The world simulates **only physics** (`0.0` external reward). Both human and neural bodies share **transformable stone matter, finite vitality, and grounded acoustic pulses** across identical `ProceduralGridWorld` and continuous rigid-body `MuJoCoTwinWorld` physics.

---

## Architecture From First Principles

### 1. Transformable Pure-Physics World (`0.0` External Reward)
Shared 1-to-1 between [`ProceduralGridWorld`](worlds/grid.py) and its live-compiled rigid-body [`MuJoCoTwinWorld`](worlds/mujoco.py):
1. **Transformable Loose Stone Matter & Stigmergic Trails (Embodied Niche Construction):**
   - Zero handcrafted `Open / Doors` modes, zero `Door Latch` switches, zero puzzle templates. Every room spawns sparse organic loose stones (`3 + depth` stones in 1 connected space).
   - **Slide:** Walking into a loose stone slides it `1` tile forward if clear — organically building shelters, sightlines, choke points, or traps.
   - **Solidify (`−6` vitality, `0` refund):** Long-press an adjacent empty tile (`~280 ms`) or press `Shift + WASD` to solidify a new stone block. Untouched shaped stones gently weather back to open floor after `stone_weather_ticks = 48` ticks so spaces never clog permanently (sliding refreshes durability).
   - **Carve (`−4` vitality, `0` refund):** Long-press an adjacent stone (`~280 ms`) or press `Shift + WASD` to carve it open. Both operations are strictly dissipative (`0` refund — impossible to energy-farm).
   - **Fading Stigmergic Warmth Trails (`ttl = 6` ticks):** Moving bodies leave subtle visible thermal traces strictly within line of sight.
2. **Finite Vitality (`0–100`) & 1 Unified Energy Well (`✦`):**
   - Every tick drains `−1.0` (`move_drain = 0`). Touching the Energy Well warms it (`+4` once); holding directly **on** it alone for `3` ticks drains it selfishly (`+10` more = `+14` total, drifts). Two awake bodies resonating together trigger a **Bloom (`+40` each)**, drift the Well, and softly illuminate a **seamless outer-wall passage** without abruptly wiping the room.
3. **Embodied Contact (`Move` vs. `Still`) & Dormant Revive:**
   - Moving into an unbraced peer knocks them back `1` tile and siphons `−12` (`+9` gained, `3` dissipated as clash heat). Holding still (`Brace`) blocks knockback, halves siphon loss (`−6 / +4.5`), enables conservation-clean **Mutual Share**, or **revives** a dormant (`E = 0`) partner (`−8` donor → `10` revived).

### 2. Minimally General From-0 Learning & Grounded Expression Valuation
- **Agent-Internal Homeostatic RL ([`agents/policy.py`](agents/policy.py)):** Interoceptive drive reduction around set-point $E^* = 0.85$ (Keramati & Gutkin 2014; HRRL 2025):
  $$r_t = 4.0\big(D(E_t) - D(E_{t+1})\big) - \mathbb{I}[E_{t+1} \le 0], \quad D(E) = (E^* - E)^2 \;\text{for } E < E^*$$
- **Latent JEPA-Style Predictor ([`EnsembleWorldPredictor`](agents/core.py)):** 3-member ensemble predicting LayerNorm-stabilized next latent GRU state $\text{sg}(h_{t+1}) \in \mathbb{R}^{64}$ conditioned on `(h, force, shaped, emitted, tone)`.
- **Exact Counterfactual Causal Influence ([`RecurrentOmiCore.compute_causal_influence`](agents/core.py)):** Acoustic pulses carry zero hardcoded meaning or echo bonus; instead, expression value is measured honestly via exact analytical counterfactual KL divergence when a body hears a pulse vs. counterfactual silence:
  $$I_{\text{causal}} = D_{\mathrm{KL}}\!\big(P(a_t \mid h_{t-1}, m_t) \,\|\, P(a_t \mid h_{t-1}, \mathbf{0})\big)$$
  paired with 3-member JEPA epistemic uncertainty reduction $\Delta J = \sigma^2_{\text{silent}} - \sigma^2_{\text{heard}}$.
- **ACCEL Stone Micro-Evolution + Zero-Bot Checkpoint-Pool SHAPER Self-Play ([`eval/train.py`](eval/train.py)):** Maintains a frontier archive (`24` stone layouts) scored by homeostatic tension + JEPA surprise, mutating `1–2` stones via [`mutate_stones`](worlds/rules.py) on 50% of episodes while sampling peers strictly from a growing checkpoint pool (`pool_max = 12`) across `3`-room persistent-memory trials (`0-KL` BPTT).
- **100% Real Neural Inference in Browser ([`agents/export_js.py`](agents/export_js.py) & [`ui/static/omi_neural.js`](ui/static/omi_neural.js)):** Exports exact `RecurrentOmiCore` + 3-member JEPA weights via per-tensor symmetric `int16` base64 (`~153 KB`, verified `≤ 1.34e-4` parity vs PyTorch across 5 recurrent steps in Node.js) to [`agents/exported_omi10_weights.json`](agents/exported_omi10_weights.json).

### 3. Single-Hand Controls & Interactive Glass-Box Soft Periwinkle UI
- **Soft Periwinkle OKLCH (`60/30/10 · APCA Lc ≈ 84–85`) & Zero Bottom Wave Dock:** Mist Periwinkle (`#EEF0FA`) / Twilight Wash (`#1B1E2E`) grounds, Honey Gold You & Well (`#D6A44A` / `#EBC574`), Soft Periwinkle Omi (`#7D8AE0` / `#A8B3FA`), Eucalyptus Sage 3rd body (`#6EA89A` / `#8AC3B5`), and Slate Stone loose matter (`#6E7697` / `#586080`).
- **Single-Hand Controls:** Click adjacent tile (or `WASD`) to Move / Slide stone / Push · **Hold adjacent tile (`~280 ms`)** (or `Shift + WASD`) to Solidify / Carve with a live radial frame and dimmed vitality-cost slice on your ring · **Hold your body** (or hold `Space`) to charge & release a continuous acoustic pulse across stones (optional chime `♪`).
- **Interactive Glass-Box Inspector (`≡` or `I` key, closed by default):** Displays mind source, live `g_peer`, JEPA surprise, exact counterfactual $D_{\mathrm{KL}}$ + `JEPA Δ`, action probabilities, exact per-tick `ΔE` ledger (`clock / stone / pulse / well / clash+share`), stone counts, and **live interactive physics sliders** (`POST /api/physics`).

---

## Quick Start

```bash
pip install -e ".[dev]"

# Launch the Omi 10.0 Soft Periwinkle Glass-Box Studio (Grid & MuJoCo Twin)
omi serve

# Play in the minimal terminal room (supports `shape <w|a|s|d>` and `glass`)
omi play --world grid --depth 1

# Train from 0 (Homeostatic RL + ACCEL stone evolution + checkpoint-pool self-play) & export JS weights
omi train --world grid --depth 0 --steps 12288 --out runs/pool --export-js agents/exported_omi10_weights.json

# Evaluate zero-shot on HELD-OUT unseen procedural seeds (5000+) & unseen partners (Grid + MuJoCo)
omi eval --checkpoint runs/pool/latest.pt

# Run full test suite (28 tests including PyTorch <-> Node.js recurrent neural parity!)
pytest -v
```

---

## Zero-Shot Unseen-Seed & Unseen-Partner Benchmark (`12,288` Grid Steps, 0 Bots, 0 World Rewards)

Trained **solely on randomized & ACCEL-mutated `ProceduralGridWorld` seeds (`1..4000`)** via pure Homeostatic RL + latent JEPA + checkpoint-pool self-play (zero scripted bots, zero Depth 4 triad exposure, zero MuJoCo steps), then evaluated zero-shot on **6 held-out unseen seeds (`5000+`)** per suite across `grid` and `mujoco`:

| Suite (Held-Out Seeds `5000+`) | `From 0` (`Grid` / `MuJoCo`) | `Trained 12k ACCEL+Pool` (`Grid` / `MuJoCo`) |
|:-------------------------------|:-----------------------------|:---------------------------------------------|
| **`open_self_play`** (D1) | `clr 0.00 / 0.00` · `E 3.8 / 14.9%` · `homeo -2.99 / -2.02` | `clr 0.33 / 0.17` · `E 27.8 / 20.3%` · `homeo -1.33 / -2.26` |
| **`unseen_coop_stones`** (D2 vs unseen `coop`) | `clr 0.00 / 0.17` · `E 0.0 / 0.0%` · `KL 0.000 / 0.000` | `clr 0.17 / 0.50` · `E 18.0 / 23.4%` · `KL 0.019 / 0.019` |
| **`unseen_adversarial`** (D2 vs unseen `rival`) | `E 0.0 / 0.0%` · `brace 0.21 / 0.12` | `E 1.2 / 0.0%` · `g 0.62 / 0.62` |
| **`triad_emergence`** (D4 3-body, unseen!) | `E 18.8 / 6.4%` · `surp 0.354 / 0.391` | `E 19.2 / 10.8%` · `surp 0.079 / 0.086` |
| **`trust_selectivity`** (vs unseen `deceptive`) | `E 0.0 / 0.0%` · `KL 0.000 / 0.000` | `E 67.1 / 37.0%` · `KL 0.023 / 0.030` |

- With zero world rewards, zero communication bonuses, and zero scripted bots, 12k steps of ACCEL + pool self-play lifted training end vitality **7.4×** (`4.9% → 36.5%`), achieved **`50%` zero-shot unseen cooperative Resonance Bloom clearing on rigid-body MuJoCo** (without a single MuJoCo training step), lifted survival against an unseen deceptive peer from **`0% → 67.1%` on Grid and `0% → 37.0%` on MuJoCo**, cut 3-body latent JEPA surprise by **4.5×** (`0.354 → 0.079` Grid; `0.391 → 0.086` MuJoCo), and organically grew counterfactual **Causal Influence $D_{\mathrm{KL}}$ from `0.000 → 0.019–0.030`**. Hard defense against an aggressive hunter (`unseen_adversarial`) and intentional proactive stone-building beyond thermodynamic restraint remain clear scaling frontiers for longer training horizons.

---

## Repository Layout

- [`config.py`](config.py) — Pure-physics `WorldConfig` (transformable stone costs, weathering, warmth trails, zero rewards), `KernelConfig`, Homeostatic/JEPA/SHAPER `AgentConfig`.
- [`worlds/rules.py`](worlds/rules.py), [`worlds/grid.py`](worlds/grid.py), [`worlds/mujoco.py`](worlds/mujoco.py) — Transformable loose-stone world, ACCEL `mutate_stones`, exact `ΔE` ledger & continuous MuJoCo twin.
- [`agents/core.py`](agents/core.py) & [`agents/policy.py`](agents/policy.py) — `RecurrentOmiCore` (with `shape_head` & analytical counterfactual `compute_causal_influence`), 64d latent JEPA `EnsembleWorldPredictor`, Homeostatic RL & exact 0-KL BPTT PPO.
- [`agents/export_js.py`](agents/export_js.py) & [`agents/exported_omi10_weights.json`](agents/exported_omi10_weights.json) — Compact Q16 weight export shared identically between PyTorch Studio and browser JS (`ui/static/omi_neural.js`).
- [`eval/train.py`](eval/train.py) & [`eval/harness.py`](eval/harness.py) — ACCEL stone micro-evolution + checkpoint-pool self-play & zero-shot unseen-seed/unseen-partner evaluation.
- [`ui/server.py`](ui/server.py), [`ui/static/index.html`](ui/static/index.html), [`ui/static/omi_neural.js`](ui/static/omi_neural.js), [`ui/cli.py`](ui/cli.py) — Soft Periwinkle Glass-Box Web Studio, exact JS neural inference engine & terminal room.
