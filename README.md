# Omi 3.1 — Living Resonance

**Coupled 2D isotropic wave PDE · Wave-reflecting & shadow-casting stones · True occlusion behind stones & other agents · Conserved Harmonic Cores & Turbulent Eddies · Adaptive Depth (`Co-op | Mixed | Rival`) · Presence-bound time**

Omi 3.1 restores rich, physically unified world elements on top of a single conserved wave-medium continuum, using calm, meaningful visible tones (zero random rainbow palettes, zero empty grayscale) and true geometric line-of-sight occlusion. Humans and recurrent neural agents inhabit the exact same physics, sensory horizon, shadows, and finite energy budget.

## Meaningful Elements & Visible Tones

Every element is readable by both **tone and shape** in Light mode and Dark mode, and obeys the exact same conservation law:

$$E_{\text{total}} = \sum_{\text{beings}} E_s + \sum_{\text{cores}} E_c + E_{\text{waves}} + \sum_{x,y} m(x,y) = \text{const} \quad (\Delta E < 10^{-14})$$

- **Acoustic Wave Surface (`u(x,y,t)`)** — slate-blue 9-point isotropic 2D wave PDE with reflective Neumann boundaries, true constructive/destructive superposition, and physical wave-slope force (`-k grad(u)`).
- **Conserved Warmth Medium (`m(x,y,t)`)** — golden-amber Float64 energy density governed by zero-sum diffusion + **Chladni acoustic gathering** toward constructive wave antinodes.
- **Solid Stones** — opaque carved granite pillars burned into `solid_mask` for real vectorized Neumann wave reflection (waves bounce off stones and **diffract around corners**), physical collisions (real cylinders in MuJoCo!), and geometric sight shadows.
- **Harmonic Resonant Cores** — luminous jade rings holding conserved energy $E_c$ behind a binding threshold (`1` presence on Depth 1; `2` co-resonating presences / constructive waves on Depth 2+). Unlocking releases `100%` of $E_c$ cleanly as a nourishing pulse and local warmth.
- **Turbulent Eddies** — dashed crimson vortices that scramble phase and drain vitality strictly back into $m(x,y)$; strong constructive ripples temporarily calm them.
- **Living Selves** — cobalt solid You (`●`), teal open Ally Omi (`○ ◎`), and vermilion diamond Rival (`◆`), supporting **gradual local budding** above $E_{\text{divide}}$ and **gradual local dissolution / peak condensation** below $E_{\text{dissolve}}$.

## True Line-of-Sight Shadows (Stones AND Other Agents)

Neither humans nor neural agents can see through solid stones **or through other agents' bodies**:
- Both rendering (painter's-order tangent shadow wedges sorted farthest → nearest) and observations ([`has_line_of_sight`](worlds/field.py#L238-L257), [`sense_wave_36d`](worlds/field.py#L40-L100)) enforce strict geometric ray-circle occlusion against every stone and every other living body.
- Real 2D PDE waves still **diffract around stone barriers and bodies**, turning acoustic echoes and constructive interference into genuine sensory communication across shadows.

## Easy to Play, Verifiably Harder to Progress (`Depth 1 → 2 → 3 → 4+`)

- **Presence-Bound Time (`clock_mode="presence"`):** spacetime pauses cleanly (`dt = 0`, zero drift, zero AFK drain) whenever you give zero input. Moving (`WASD` / drag), pulsing (`Space` / tap-hold), rippling a word, or holding stillness (`Shift`) flows living time smoothly.
- **Adaptive Procedural Escalation & Modes (`Co-op | Mixed | Rival`):**
  - **Depth 1 (`First Resonance`):** 2 gentle stones, 1 solo-or-coop jade core, 0 eddies, wide horizon — immediate tactile flow.
  - **Depth 2 (`Shadow & Echo`):** central twin-stone shadow divider blocking direct sight, 2 co-tuning cores requiring **2 presences**, 1 drifting eddy — coordinate around corners with waves.
  - **Depth 3+ (`Drift, Eddies & Rivals`):** wind drift, multiple eddies, tighter horizon, and **Rival / Deceptive selves** entering in `Mixed` / `Rival` modes or Depth `>= 4` while carrying your adapted agents' minds forward.

## Verified Empirical Results (`4,096`-Step `N=2` Depth-1 Self-Play, `seed=42`)

| Suite (4 eps × 90 steps) | Before (`from-0`) | After (`4,096` steps, Field) | Zero-Shot `MuJoCo` |
|:-------------------------|------------------:|-----------------------------:|-------------------:|
| `pair_self_play` (`N=2`, Depth 1) | vit `+5.56`, surv `90.0`, echo `+0.011`, cores `1.0` | vit **`+5.42`**, surv **`90.0`**, deaths **`0.0`**, echo **`+0.193`**, cores `1.0` | vit **`+6.92`**, surv **`90.0`**, contacts `0.75`, births `0.25` |
| `triad_self_play` (`N=3`, zero-shot) | vit `+4.27`, surv `84.5`, births `0.00` | vit **`+4.80`**, surv **`88.2`**, births **`0.50`**, cores `1.0` | vit `+4.00`, surv `82.0`, births `0.25` |
| `quad_self_play` (`N=4`, zero-shot) | vit `+1.43`, surv `70.2`, deaths `2.00` | vit **`+5.57`**, surv **`80.8`**, births **`0.25`**, cores `1.0` | vit **`+5.05`**, surv `76.8`, echo **`+0.184`** |
| `deceptive_peer_gate` | vit `+4.36`, surv `84.0` | vit **`+6.62`**, surv **`90.0`**, cores `1.0` | vit **`+6.66`**, surv **`90.0`**, cores `1.0` |
| `shifting_field` (wind / friction drop) | vit `+2.39`, surv `68.8`, post `-0.028` | vit **`+4.84`**, surv **`85.0`**, post **`+0.050`** | vit **`+5.79`**, surv **`90.0`**, post **`+0.060`** |
| `turbulence_alignment` | vit `+4.01`, turb `48.9%` | vit **`+5.04`**, turb **`27.9%`** | vit `+4.62`, turb `46.3%` |
| `wave_diagnostics` | listen `0.044`, signal `0.277`, still `76.4%` | listen **`0.172`**, signal **`0.647`**, still **`89.3%`** | listen **`0.172`**, signal **`0.647`**, still **`89.3%`** |
| Depth 2 (`Shadow & Echo`, zero-shot) | vit `+1.95`, surv `72.8`, cores `0.25/2` | vit **`+4.92`**, surv **`83.2`**, cores **`0.50/2`** | — |
| Max energy conservation error (`dE`) | `1.8e-15 – 4.4e-15` | **`1.8e-15 – 5.3e-15`** | **`1.8e-15 – 2.7e-15`** |

*(Depth-1 purely cooperative self-play also shows genuine progression challenge when dropped zero-shot into Depth 3 with scripted Rivals: survival drops from `90.0` to `65.8`, demonstrating that deeper adversarial/mixed rooms require co-adapting with Rival peers.)*

## Quick Start

```bash
pip install -e .
python main.py serve                              # Presence-bound Omi 3.1 Studio (http://127.0.0.1:7860)
python main.py serve --depth 2 --mode mixed       # Launch directly into Depth 2 Mixed (Ally + Rival)
python main.py play --depth 1 --mode coop         # Interactive terminal room
python main.py train --steps 4096 --depth 1       # Recurrent BPTT PPO self-play
python main.py eval
pytest -v
```
