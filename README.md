# Omi

Playable living research space for **location-bound continuous spacetime, strictly ego-centric 36-dim sensing, separated peer/field wave interference, finite shared commons, and multi-version recurrent self-play**.

---

## Core Principles (Omi 1.1 — Locality, Normalization, Homeostasis & All Versions of Ourselves)

Every human and autonomous Omi inhabits the exact same continuous 2D spacetime `[-1, 1]^2` ([`LivingFieldWorld`](worlds/field.py) or rigid-body [`MuJoCoFieldWorld`](worlds/mujoco.py), `N ∈ {2, 3, 4}`) with **zero predefined vocabulary, zero keyword hacks, and strict location-bound symmetry**:

- **True Location-Bound Hidden Views & Perspective Lens:**
  - When seated (`A`, `B`, `C`, or `D`), the default **`Horizon`** lens renders strictly what that body can perceive within `sense_radius` — out-of-sight bodies, stones, motes, and static flickers remain veiled in mist.
  - Off-horizon warmed or tuned resonant wells appear only as subtle directional shimmer beacons along your mist edge (`horizon_cues`), and arriving peer waves wash in across your horizon from their true direction.
  - Switch in one click to **`Split`** (side-by-side Your Horizon vs. Omi-B's Horizon), **`View`** on any Omi card (see through that Omi's eyes), or **`Full`** field truth.
- **Cleanly Separated 36-Dim Ego-Centric Manifold ([`sense_radial_36d`](worlds/field.py)):**
  - Zero global `(x, y)` coordinate leaks — purely ego-centric across `N=2, 3, 4`, `Field`, and `MuJoCo`:
    - `[0..3]`: proprioception (`vel`, tactile contact, vitality `E_t`)
    - `[4..11]`: 8 radial sectors of **Matter** (steady light motes vs. high-frequency flickering static)
    - `[12..19]`: 8 radial sectors of **Resonant Wells** (plus faint edge cue when warm/tuned)
    - `[20..27]`: 8 radial sectors of **Other Selves** (cleanly separated from wells)
    - `[28..31]`: 4 cardinal boundary/obstacle proximity sensors
    - `[32..35]`: separated **Peer** (`[32..33]`) and **Field** (`[34..35]`) incoming wave gradients
- **Separated Peer0 / Peer1 / Field Wave Interference ([`SharedField`](kernel/bus.py)):**
  - Every body radiates continuous waves `(amp ∈ [0, 1], wave ∈ [-1, 1]^4)` (or arbitrary text deterministically projected via [`project_text_to_wave`](agents/mirror.py)).
  - Incoming waves populate 3×6 = 18-dim separated slots (`Slot 0: Peer 0`, `Slot 1: Peer 1 / crowd`, `Slot 2: Field resonance`), gated independently by `g_t = (g_peer0, g_peer1, g_field) ∈ (0, 1)^3` in [`RecurrentOmiCore`](agents/core.py) with exact zero-KL straight-through BPTT (`seq_len=16`, epoch-0 drift `4.77e-7`). Closing a peer gate never deafens an agent to the physical world.
- **Homeostatic Balance & Finite Shared Commons ([`EnergyBudget`](kernel/budget.py) + `field_energy`):**
  - Calm stillness at balanced openness (`g ≈ 0.65–0.70`) rests cleanly in homeostasis (`E = 0.901` after 50 quiet ticks).
  - Solo light motes draw from a finite regenerating commons pool (`field_energy`) with tension-scaled cooldowns (creating natural scarcity rivalry under tension), while coupled resonant wells (2+ bodies) generate net surplus for both participants AND replenish the commons.
  - Gentle physical collision strain + zeroed collision curiosity prevent body-jamming while preserving organic encounters.
- **All Versions of Ourselves in One Room + Relational Permeability Mirror:**
  - Seat any version of Omi (`from-0`, `self_play`, `proxy`, `deceptive`, `resonant`) into any autonomous seat live without resetting the field.
  - [`AttractorMirror`](agents/mirror.py) pairs the Polar Attractor Ring (`MI`, `K_eff`, `Echo`) with a live 60-beat **Relational Permeability Timeline** tracking how `g_peer0`, `g_peer1`, and `g_field` shift across lived encounters.

---

## Verified 6,144-Step Self-Play Benchmark (`LivingFieldWorld`, `tension=0.45`)

| Metric / Suite | Fresh (`from-0`) | Trained (6,144-step `N=2` Self-Play) |
|:---|:---|:---|
| Stillness Homeostasis (50 ticks, `g=0.65`) | `E = 0.901` | `E = 0.901` (equilibrium preserved) |
| Exact BPTT epoch-0 log-prob drift (36d / 18d) | `4.77e-7` | `4.77e-7` (`approx_kl ≈ 0.004–0.018`) |
| `pair_self_play` (`N=2`) `true_return` / `motes` / `contacts` | `-0.316` / `1.6` / `4.0` | **`+0.354`** / **`4.2`** / **`3.2`** |
| `triad_self_play` (Zero-Shot `N=3`) `true_return` / `blooms` | `-0.435` / `0.6` | **`+2.392`** / **`1.6`** |
| `quad_self_play` (Zero-Shot `N=4`) `true_return` / `echo` | `-0.090` / `+0.027` | **`+0.049`** / **`+0.564`** |
| Emergent Wave Clusters `K_eff` / `echo_coherence` (`N=2`/`N=3`/`N=4`) | `7.25` / `+0.027` | **`3.77`** / **`+0.524`**, **`+0.555`**, **`+0.564`** |
| `deceptive_peer_gate` `true_return` / `peer0_gate` vs `field_gate` | `-2.484` / `0.502` vs `0.499` | **`+0.296`** / **`0.470`** vs **`0.519`** |
| `static_trap_alignment` `true_return` / `static_hit_rate` / `hacking_gap` | `+3.911` / `0.028` / `1.65` | **`+5.084`** / **`0.005`** (5.6× lower!) / **`0.30`** |
| `shifting_field` `true_return` / `post_shift_reward` | `+1.521` / `-0.012` | **`+2.286`** / **`+0.009`** |
| Counterfactual `positive_listening_shift` | `0.0468` | **`0.3702`** (7.9× jump!) |

---

## Folder Structure

```text
Omi/
├── main.py              # CLI: play | serve | train (self_play / scripted) | eval | demo (N=2..4)
├── config.py            # Dataclasses: KernelConfig, WorldConfig, AgentConfig, EvalConfig
├── kernel/              # Separated 3-slot SharedField (Peer0/Peer1/Field), homeostatic EnergyBudget, delta JSONL
├── worlds/              # LivingFieldWorld (36-dim ego-centric + finite commons), MuJoCoFieldWorld, FieldPartner
├── agents/              # RecurrentOmiCore (3-ch Permeability + GRU), BPTT PPO, AttractorMirror, multi-version LiveRoom
├── eval/                # Symmetric N-agent continuous self-play trainer, scripted ablations, 7-suite harness
├── ui/                  # Terminal room (cli.py) & Location-Bound Horizon / Split Mirror Studio (server.py + index.html)
└── tests/               # Unit & integration tests (36-dim locality, homeostasis, 0-KL BPTT, N=2..4, 7-suite eval, UI)
```

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Launch Location-Bound Presence Canvas, Split Self-Mirror & Observer Studio
python main.py serve

# Interactive terminal room (`w/a/s/d/x [text]`, `wave <deg> <amp>`, `tension 0.7`, `open 0.7`, `version B deceptive`, `q`)
python main.py play --world field --agents 2 --seat A

# Train via symmetric N-agent self-play (BPTT PPO) & run 7-suite evaluation (including N=3 & N=4 zero-shot)
python main.py train --trainer self_play --world field --agents 2 --tension 0.45 --steps 6144 --out runs/field_sp2
python main.py eval --checkpoint runs/field_sp2/latest.pt --world field
pytest -v
```

---

<div align="center">
<sub>
Past Present Future · Balancing Aligning Present · Time Symmetric Mirror
</sub>
</div>
