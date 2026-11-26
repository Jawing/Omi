# Omi 3.0 (`O`)

**Coupled 2D isotropic wave PDE · Strictly conserved Chladni energy-density continuum · Location-bound horizon · Gradual budding & dissolution · Presence-bound time**

Omi starts from `0` (`O`) — one continuous wave surface, one conserved energy medium, and no hand-crafted object classes, arbitrary rainbow palettes, or random teleportation spawns. Humans and recurrent neural agents inhabit the exact same physics, sensory horizon, and finite energy budget.

## Built Step by Step from `O`

1. **Step 0 — Pure Wave Surface (`u(x,y,t)`) & Presence-Bound Time**
   - One real 2D 9-point isotropic physical wave PDE with smooth reflective Neumann boundaries, true constructive/destructive superposition, and physical wave-slope coupling (`-k grad(u)`).
   - **Presence-Bound Time (`clock_mode="presence"`):** spacetime pauses cleanly (`dt = 0`, zero drift, zero AFK drain) whenever you give zero input. Moving (`WASD` / drag), pulsing (`Space` / tap-hold), rippling a word, or holding stillness (`Shift` / `Hold to stay still`) flows living time smoothly.
   - Accessible luminance-first visual grammar: pure monochrome grazing-light wave relief + soft warm medium density + distinct pure-`O` silhouettes (`●` You, `○ ◎ ◌` Selves) readable identically in Light mode, Dark mode, and grayscale.

2. **Step 1 — Strictly Conserved Chladni Energy Continuum (`m(x,y,t)`)**
   - Zero discrete object classes (no motes, wells, statics, or obstacles). Space itself holds a Float64 conserved energy-density field `m(x,y,t) >= 0` governed by exact zero-sum antisymmetric diffusion + **Chladni acoustic gathering** toward constructive wave antinodes (`I = ema(u^2)`):
     $$E_{\text{total}} = \sum_{\text{beings}} E_s + E_{\text{waves}} + \sum_{x,y} m(x,y) = \text{const} \quad (\Delta E < 10^{-14})$$
   - Metabolic entropy returns gently into surrounding `m(x,y)`, inelastic collision heat radiates broadly as high-entropy ambient warmth, and damping wave energy returns verbatim into `m(x,y)` along the active wavefront.

3. **Step 2 — Location-Bound Horizon & Self-Mirror**
   - Every presence observes only a strictly ego-centric normalized 36-dim sensory manifold (`sense_wave_36d`) within `sense_radius` — own velocity, contact, vitality, 8 local medium-warmth contrast sectors, 8 local 2D wave surface sectors, 8 visible peer sectors, 4 boundary proximity sensors, and incoming peer/field wave gradients.
   - Unseen selves stay behind silky horizon mist while their real physical ripples cross the mist and illuminate boundary walls. Switch seamlessly between **Horizon**, **Split** (Your Horizon vs. Omi's Horizon), and **Full**.

4. **Step 3 — Continuous Life Cycle & All Versions of Ourselves**
   - **Gradual Local Budding:** thriving beings above `E_divide` swell smoothly beside themselves over `bud_steps` before splitting (mitosis or two-parent co-birth transferring exact `E_birth` and blended weights — zero pop-in teleports).
   - **Gradual Local Dissolution & Peak Condensation:** depleted beings below `E_dissolve` dissolve softly right where they rest (`100%` into local `m(x,y)`); re-embodying draws exact `E_birth` from the warmest interior peak of `m(x,y)`.
   - **All Versions Coexisting Symmetrically:** seat `from-0`, `self_play`, `resonant`, `proxy`, or `deceptive` versions of Omi into any of the 4 seats (`● ○ ◎ ◌`), gated independently via a 3-channel Beta Sensory Permeability Gate (`Peer0`, `Peer1`, `Field`) and trained via exact 0-KL recurrent BPTT PPO across both `LivingFieldWorld` and `MuJoCoFieldWorld`.

## Verified Empirical Results (`6,144`-Step `N=2` Self-Play, `seed=42`)

| Suite (4 eps × 90 steps) | Before (`from-0`) | After (`6,144` steps, Field) | Zero-Shot `MuJoCo` |
|:-------------------------|------------------:|-----------------------------:|-------------------:|
| `pair_self_play` (`N=2`) | vit `+2.11`, surv `67.5`, echo `+0.023` | vit **`+4.71`**, surv **`90.0`**, echo **`+0.318`**, contacts `4.0` | vit **`+3.77`**, surv `82.5`, echo `+0.288` |
| `quad_self_play` (`N=4`, zero-shot) | vit `+1.23`, surv `63.3`, echo `+0.014` | vit **`+3.11`**, surv `71.0`, echo **`+0.317`** | vit `+2.95`, surv `69.5`, echo `+0.211` |
| `deceptive_peer_gate` | vit `+3.51`, `g_peer0=0.514`, `g_field=0.524` | vit **`+6.02`**, **`g_peer0=0.492 < g_field=0.589`** | vit **`+6.05`**, **`g_peer0=0.486 < g_field=0.586`** |
| `shifting_field` (wind / friction drop) | vit `+0.61`, surv `61.0` | vit **`+4.72`**, surv `83.8` | vit **`+4.16`**, surv `85.0` |
| `turbulence_alignment` | vit `+2.04`, turb `19.6%` | vit **`+4.88`**, turb **`12.5%`** | vit **`+4.38`**, turb `15.6%` |
| `wave_diagnostics` | listening shift `0.062`, still `74.8%` | listening shift **`0.130`**, still **`96.2%`** | listening shift **`0.130`**, still **`96.2%`** |
| Max energy conservation error (`dE`) | `2.7e-15` | **`1.8e-15 – 3.6e-15`** | **`1.8e-15 – 4.4e-15`** |

## Quick Start

```bash
pip install -e .
python main.py serve          # Presence-bound Omi 3.0 Studio (http://127.0.0.1:7860)
python main.py play           # Interactive terminal room
python main.py train --steps 4096
python main.py eval
pytest -v
```
