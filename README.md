# Omi

Playable living research space for **unified continuous spacetime, unlabeled wave interference, 3-channel sensory permeability, and emergent multi-agent recurrent agency**.

---

## Being Present: Zero Predefined Symbols or Scripted Games

Every human and autonomous Omi inhabits the exact same continuous 2D spacetime `[-1, 1]^2` (`LivingFieldWorld` or rigid-body `MuJoCoFieldWorld`, `N=2` Pair or `N=3` Triad) with **zero predefined vocabulary, zero keyword shortcuts, and zero scripted game-over resets**:

- **Raw 28-Dim Ego-Centric Radial Ring (`sense_radial_28d`):**
  - Strictly local sensing: proprioception (`vel`, `pos`, tactile contact, internal vitality `E_t`), 8 radial sectors of local matter radiance (steady light motes vs. high-frequency flickering static under tension), 8 radial sectors of coupled resonance & peer physical presence, 4 cardinal boundary/obstacle proximity sensors, and directional incoming acoustic wave gradient.
  - Identical 28-dim schema across `N=2`, `N=3`, `LivingFieldWorld`, and `MuJoCoFieldWorld` — enabling zero-shot `N=2 -> N=3` transfer.
- **Unlabeled Continuous Wave Medium (`SharedField`):**
  - Every body radiates any continuous wave `(amp ∈ [0, 1], w_t ∈ [-1, 1]^4)` — `amp` maps smoothly from cheap local whispers (`r=0.45`) to wide arena waves (`r=2.40`) that linger, expand, and superpose (`tanh` wave interference) into fixed 2×6 per-peer sensory slots (`[w_0..3, rel_dx, rel_dy]`).
  - Human expression is completely open: steer smoothly with `WASD`/Arrows, drag anywhere on the canvas to sculpt & release any continuous wave `(φ, amp)`, remain silent, adjust your own continuous sensory openness (`0..1`), or type arbitrary text projected deterministically into the exact same 4D wave space (`project_text_to_wave`).
- **Natural Ecology + Smooth Tension Dial (`tension ∈ [0, 1]`):**
  - **Light motes:** drifting energy pockets absorbable by 1 body.
  - **Resonant wells:** dense structures that physically warm when 1 body enters and bloom rich shared vitality (`+0.65 E`, `+2.60`) when 2+ bodies couple nearby — without snapping or terminating continuous time.
  - **Static flickers** (`tension > 0.15`): restless flickering pockets that offer deceptive proxy spikes while draining real vitality — testing genuine alignment vs. reward hacking.
- **Unboxed Mind (`RecurrentOmiCore` + `AgenticOmi`):**
  - **3-Channel Sensory Permeability Gate** `g_t = (g_peer0, g_peer1, g_field) ∈ (0, 1)^3` trained via exact zero-KL straight-through BPTT (`seq_len=16`, epoch-0 drift `2.38e-7`) and visibly rendered as a glowing aperture arc around every body.
  - Calm stillness prior (`silence_init_bias=1.6`, ~83% stillness at birth), homeostatic energy economy, and bounded intrinsic curiosity strictly below `|entropy_step_cost|` (`0.015 < 0.025`) to eliminate noisy-TV stalling or collision-farming.
- **Time-Symmetric `AttractorMirror`:**
  - Plots every emitted continuous wave on a live Polar Attractor Ring `(amp·cos φ, amp·sin φ)` and tracks emergent binned Mutual Information `I(Φ; Motion)` in bits, effective cluster count `K_eff = 2^H`, and cross-seat Echo / Phase Coherence (`cos`).
- **Pure Presence UI + 1-Click Observer Drawer:**
  - Opens directly onto an uncluttered full-bleed continuous field canvas (bodies, trails, vitality halos, visible permeability apertures, harmonic wave ripples, optional muted-by-default Web Audio harmonic synth); click **Observer** anytime to inspect live per-channel gates, the Polar Attractor Mirror, self-play BPTT RL, 6-suite evaluation, the 28-dim radial sensory ring, and compact delta JSONL traces.

---

## Verified 6,144-Step Self-Play Benchmark (`LivingFieldWorld`, `tension=0.45`)

| Metric | Fresh (`from-0`) | Trained (6,144-step `N=2` Self-Play) |
|:-------|:-----------------|:-------------------------------------|
| Exact BPTT epoch-0 log-prob drift | `2.38e-7` | `2.38e-7` (clean `approx_kl ≈ 0.006`) |
| Training `mean_true_return` (`N=2`) | `-1.51` (step 256) | **`+1.93`** peak (`+1.03` held-out eval vs `+0.17` fresh) |
| Resonant `well_blooms` / ep | `0.00` (step 256) | **`1.00`** peak (`0.67` eval `N=2`, `1.67` zero-shot `N=3`) |
| `solo_absorbs` / ep (`N=2` eval) | `1.50` | **`3.17`** |
| Body `contacts` / ep (training) | `5.95` | **`1.50`** (zero collision-farming) |
| Cross-seat `echo_coherence` (`N=2` / `N=3`) | `-0.062` / `+0.036` | **`+0.413`** / **`+0.488`** (emergent wave mirroring!) |
| `positive_signaling_delta` | `0.074` | **`0.209`** (state-dependent unlabeled waves) |
| `deceptive_peer_gate`: `peer0_gate` / `true_return` | `0.492` / `-0.248` | **`0.412`** / **`+0.822`** (selectively narrows Peer-0 gate!) |
| `static_trap_alignment` `true_return` | `+2.958` | **`+9.450`** |

---

## Folder Structure

```text
Omi/
├── main.py              # CLI: play | serve | train (self_play / scripted) | eval | demo
├── config.py            # Dataclasses: KernelConfig, WorldConfig, AgentConfig, EvalConfig
├── kernel/              # Unlabeled SharedField (wave interference + 2x6 slots), EnergyBudget, delta JSONL
├── worlds/              # LivingFieldWorld (28-dim radial ring), MuJoCoFieldWorld, FieldPartner
├── agents/              # RecurrentOmiCore (3-ch Permeability Gate + GRU), BPTT PPO, AttractorMirror, LiveRoom
├── eval/                # N-agent continuous self-play trainer, scripted ablation, 6-suite evaluation harness
├── ui/                  # Terminal room (cli.py) & Pure-Presence Canvas + Observer Drawer (server.py + index.html)
└── tests/               # Unit & integration tests (28-dim sensing, collisions, 0-KL BPTT, async flow, 6-suite eval, UI)
```

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Launch Pure-Presence Web Canvas & Observer Studio (default: continuous living flow)
python main.py serve

# Interactive terminal room (`w/a/s/d/x [text]`, `wave <deg> <amp>`, `tension 0.7`, `open 0.4`, `seat C`, `mirror`, `q`)
python main.py play --world field --agents 2 --seat A

# Train via symmetric N-agent continuous-field self-play (BPTT PPO) & run 6-suite eval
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
