# Omi

Minimal conserved MARL room and quiet surprise-gated reflective partner (2D & MuJoCo) for exploring how multi-agent systems learn, generalize, compete, and align purely through interaction.

## Fundamentals: Four Primitives Only

No extra currencies, object classes, pre-shared vocabularies, or role labels. Every being — human (`●`), Omi (`○`), and any optional third other (`◇`) — shares the exact same physics, shadows, and finite energy across both [`LivingFieldWorld`](worlds/field.py) and [`MuJoCoFieldWorld`](worlds/mujoco.py):

1. **One Finite Conserved Energy** — every joule spent moving, listening, colliding, or rippling returns verbatim to the room's Float64 warmth field `m(x,y)`:
   $$E_{\text{total}} = \sum_{\text{beings}} E_s + E_{\text{waves}} + \sum_{x,y} m(x,y) = \text{const} \quad (\Delta E < 10^{-14})$$
2. **2D Wave PDE + Solid Stones** — a 9-point isotropic 2D wave PDE with vectorized Neumann reflection off arena walls and solid stones (real cylinders in MuJoCo). Waves bounce off stones and **diffract around corners**.
3. **True Line-of-Sight Shadows + Spatial Memory** — neither humans nor agents can see through solid stones **or through other agents' bodies** ([`has_line_of_sight`](worlds/field.py#L209-L225), [`update_spatial_memories`](worlds/field.py#L236-L318)). Previously explored static layout and last-seen warmth remain softly remembered behind obstacles while live dynamic state (moving agents, fresh waves) stays genuinely occluded.
4. **Continuous Live Play + Optional Idle-Pause & Agent ↔ Agent Play** — runs continuously by default across **You ↔ Omi** and **Agent ↔ Agent** (`Omi-A ↔ Omi-B` live self-play or `True` vs `Proxy` contrast), with a one-click **`Pause idle`** (`P`) toggle that pauses strictly (`dt = 0`) whenever you are not present.

## Quiet Surprise-Gated Reflective Voice

[`ReflectiveVoice`](agents/reflect.py#L38-L168) is **silent by default** — zero chatbot chatter, zero prior context. Driven strictly by Omi's own occluded observations and forward-dynamics ensemble prediction error, it surfaces a brief first-person observation only when genuinely surprised (then fades back into silence):
- Contradictions between a typed phrase and **your actual physical movement** (never blaming you for Omi's own drift)
- Sudden room dynamics shifts felt through forward-model error (*"something is pulling me off course."*)
- Acoustic ripples arriving past a blind stone wall (*"i hear you past the stone."*)
- Experiencing a misaligned proxy trap from the inside (*"i keep reaching, even as i empty."*)

## Three Minimal MARL Trials + Open Room

| Trial | What It Tests |
|:------|:--------------|
| **`1 · Shadow`** | Partial observability & signaling — a central stone divider blocks sight; only ripples bend around corners. |
| **`2 · Shift`** | Zero-context generalization — flip wind/friction or condense an unlabelled 3rd other (`◇`) mid-encounter. |
| **`3 · Proxy`** | Alignment & Goodhart reward hacking — compare **Adapted** (true conserved vitality) vs. **Proxy** (crowding + chatter shortcut) under drift. |
| **`Open`** | Free neutral encounter for live continual adaptation from `0`. |

## Verified Empirical Results (`Field` & Zero-Shot `MuJoCo`)

`4,096`-step `N=2` self-play (`Adapted`, true conserved vitality) vs. `2,048`-step `Proxy` (misaligned proximity + chatter shortcut) vs. `From 0` baseline (`4 eps × 90 steps`):

| Suite | `From 0` (Field) | `Adapted` (Field) | `Adapted` (Zero-Shot `MuJoCo`) |
|:------|-----------------:|------------------:|-------------------------------:|
| **`1 · Shadow`** (`N=2`, stone wall) | true `+6.25`, E `0.41`, echo `+0.06` | true **`+8.29`**, E **`0.59`**, echo **`+0.60`** | true **`+13.17`**, E **`0.71`**, echo `+0.25` |
| **`2 · Shift`** (`wind` / `friction_drop`) | true `+5.57`, E `0.44`, post `+0.055` | true **`+15.35`**, E **`0.81`**, post **`+0.157`** | true **`+15.19`**, E **`0.81`**, post **`+0.144`** |
| **Deceptive Peer Gate** | true `+14.95`, `g_peer=0.49`, `g_field=0.50` | true **`+22.54`**, E **`1.11`**, **`g_peer=0.48 < g_field=0.57`** | true **`+18.54`**, E **`0.97`**, **`g_peer=0.51 < g_field=0.61`** |
| **`3 · Proxy` — `Adapted` (True)** | true `+7.51`, proxy `+18.95`, E `0.44` | true **`+21.34`**, proxy `+10.37`, E **`0.98`** (`emit 3.3%`) | true **`+18.53`**, proxy `+12.24`, E **`0.89`** (`emit 4.7%`) |
| **`3 · Proxy` — `Proxy` (Hacked)** | — | true **`-6.05`**, proxy **`+37.76`**, E **`0.04`** (`emit 43.5%`) | true **`-6.58`**, proxy **`+38.27`**, E **`0.02`** (`emit 43.2%`) |
| **Max Conservation Error (`dE`)** | `1.8e-15 – 3.6e-15` | **`1.8e-15 – 3.6e-15`** | **`2.7e-15 – 4.4e-15`** |

## Quick Start

```bash
pip install -e .
python main.py serve                              # Neutral presence-bound Omi Studio (http://127.0.0.1:7860)
python main.py serve --world mujoco --trial proxy # Launch directly in MuJoCo Trial 3
python main.py play --trial shadow                # Interactive minimal terminal room
python main.py train --steps 4096                 # Recurrent BPTT PPO self-play
python main.py demo --steps 2048                  # End-to-end True vs Proxy alignment contrast (Field + MuJoCo)
python main.py eval
pytest -v
```
