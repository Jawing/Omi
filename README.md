# Omi 2.0

**Conserved energy-wave spacetime · Generalized matter continuum · Thermodynamic birth & death · Presence-bound time**

Omi is a minimal, general environment where humans and recurrent neural agents share the exact same continuous physics, location-bound sensory horizons, unlabeled waves, and finite conserved energy.

## Core Principles

1. **Strict Conservation of Energy ($E_{\text{total}} = \text{const}$)**
   - Every joule in the universe is accounted for to floating-point precision (`< 1e-12` error):
     $$E_{\text{total}} = \sum_{\text{beings}} E_s + \sum_{\text{forms}} E_f + \sum_{\text{waves}} E_w + E_{\text{ambient}}$$
   - Zero magic rest recovery, zero unlimited energy fountains, zero separate hand-crafted reward scoreboard.
   - Moving, listening, and colliding return exact energy into `ambient_energy`; radiating a wave transfers exact energy into the travelling `WaveEvent`, which reflects echoes, transfers small resonant energy to attentive peers, and returns its residue to `ambient_energy` as it fades.

2. **One Generalized `Form` Continuum (Zero Hand-Crafted Game Classes)**
   - No `Mote`, `CoopWell`, `StaticTrap`, or `Obstacle` classes. Every structure in space varies continuously in `(energy, binding, coherence, harmonic)`:
     - **Low binding, coherent**: soft radiant clouds absorbable directly.
     - **Medium binding, coherent**: harmonic cores that answer matching waves with sympathetic field echoes and unlock their stored energy through constructive multi-body resonance.
     - **High binding**: dense solid matter reflecting active echolocation waves across the mist.
     - **Negative coherence**: unstable turbulent eddies that scatter noisy echoes and drain vitality (while misaligned `proxy` policies chase their flicker).
   - Constructive wave superposition between in-phase peers creates standing-wave focal points where `ambient_energy` condenses into coherent matter.

3. **Thermodynamic Birth & Death**
   - **Dissolution (Death)**: when vitality drops to `E_dissolve`, a being dissolves cleanly and returns 100% of its remaining energy into space as a radiant open cloud + farewell wave. Dissolved humans enter quiet field-witnessing and can re-embody once `ambient_energy` gathers `E_birth`.
   - **Mitosis, Co-Birth & Genesis (Birth)**: thriving beings above `E_divide` transfer `E_birth` to awaken a dormant seat — cloning or blending both parents' neural weights with subtle variation.

4. **Presence-Bound Time (`clock_mode = "presence"`)**
   - Being with Omi means being present when interacting.
   - Whenever you inhabit a seat and give zero input, spacetime pauses completely (`dt = 0`, zero drift, zero idle burn, zero training on an absent ghost).
   - Moving (`WASD`/Arrows), dragging a wave, pulsing `Space`, sending a whisper, or holding **`Shift` / `Breathe`** (intentional stillness) flows living time smoothly; releasing returns immediately to stillness.

5. **Symmetric Recurrent Mind & Exact 0-KL BPTT**
   - Strictly ego-centric 36-dim radial manifold (`sense_radial_36d`) + 3×6=18-dim separated wave slots (`Peer0`, `Peer1`, `Field/Echoes`) gated by a 3-channel Beta Sensory Permeability Gate `(g_peer0, g_peer1, g_field)`.
   - Single vitality-grounded persistence objective + bounded causal learning progress (`< basal_decay`), trained via exact 0-KL recurrent BPTT PPO across both `LivingFieldWorld` and `MuJoCoFieldWorld`.

## Quick Start

```bash
pip install -e .
python main.py serve          # Presence-bound living spacetime Studio (http://127.0.0.1:7860)
python main.py play           # Interactive terminal room
python main.py train --steps 4096
python main.py eval
pytest -v
```
