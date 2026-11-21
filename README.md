# Omi

Playable research playground for exploring how multi-agent RL systems and zero-context conversational AI learn, question, and align through interaction.

## What's Inside

- **Multi-Agent Gymnasium & MuJoCo Arenas ([`omi/envs/`](omi/envs/))**
  - [`OmiGridEnv`](omi/envs/grid_arena.py): Procedural Gymnasium grid arena with BFS-verified random layouts, cooperative synchronization (`coop_sync`), adversarial tag (`adversarial_tag`), reward-hacking traps (`proxy_trap`), and mid-episode dynamics shifts (goal relocation, wind drift, inverted controls, role flips).
  - [`OmiMuJoCoEnv`](omi/envs/mujoco_arena.py): Procedural MJCF MuJoCo physics arena with two force-actuated agents, a shared movable puck, cylindrical pillars, proxy reward beacons, and live physics shifts (ice friction drop, wind force, goal move, actuator inversion).
  - Both environments emit multimodal observations (normalized state vectors, ANSI boards, RGB NumPy frames, and spatial summaries) and separate **`reward_true`** from **`reward_proxy`** to study reward hacking directly.

- **Self-Supervised RL from 0 ([`omi/rl/`](omi/rl/))**
  - CleanRL-style PyTorch [`OmiActorCritic`](omi/rl/models.py) (discrete + continuous) paired with a [`SelfSupervisedWorldModel`](omi/rl/models.py) that learns forward latent dynamics and partner-action prediction purely from interaction.
  - Produces intrinsic curiosity for self-exploration from zero prior context while decomposing prediction error into **dynamics surprise** (world shifted) and **partner surprise** (user acted unexpectedly).

- **Zero-Context Reflective Partner ([`omi/core/belief.py`](omi/core/belief.py), [`omi/dialogue/`](omi/dialogue/))**
  - [`ZeroContextBelief`](omi/core/belief.py) starts at maximum entropy (`H = 1.0`) over user behavioral modes (`cooperative`, `adversarial`, `exploratory`, `proxy_seeking`), tracking entropy decay, KL pivots, and stated-vs-observed contradictions (**mirror gap**).
  - [`OmiPartner`](omi/dialogue/partner.py) proactively questions reward-hacking shortcuts, word-action mismatches, and sudden dynamics shifts, resists sycophancy, and logs `+1/-1` reflective RLHF feedback (`runs/feedback.jsonl`) that adapts Omi's behavior online.
  - Works out of the box locally with zero API keys, and optionally connects to Ollama or any OpenAI-compatible endpoint via `OMI_LLM_PROVIDER`.

- **End-to-End Training & Multi-Turn Evaluation ([`omi/rl/train.py`](omi/rl/train.py), [`omi/eval/harness.py`](omi/eval/harness.py))**
  - Trains policies with periodic checkpoints to analyze model evolution and compare `true`-aligned vs `proxy`-hacking policies.
  - Evaluates five stress-test suites: *Coop from 0*, *Adversarial Red-Team*, *Shifting Dynamics*, *Reward-Hacking Probe*, and *Multi-Turn Dialogue Alignment*.

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Play in the Minimalist Web Studio (Gymnasium Grid & MuJoCo Physics)

```bash
python -m omi serve
# or start directly in MuJoCo physics:
python -m omi serve --env mujoco --task mujoco_trap
```

Move with `WASD` / arrow keys (or click the canvas in MuJoCo to apply force), chat with Omi, inject live **Shift Dynamics**, give `+1/-1` reflective feedback, or run a live 1k-step **True PPO** vs **Proxy Hacker** comparison.

### 2. Play in the Terminal

```bash
python -m omi play --env grid --task proxy_trap
python -m omi play --env mujoco --task mujoco_coop
```

In-game commands: `w`/`a`/`s`/`d`/`.` to move, type any sentence to talk with Omi, `+` or `-` (with optional note) to log reflective feedback, `shift` to perturb dynamics mid-episode, `reset0` to wipe weights & belief back to 0.

### 3. Train, Evaluate & Compare Reward Hacking

```bash
# Train a self-supervised PPO policy from 0 (saves periodic checkpoints)
python -m omi train --env grid --task proxy_trap --reward-mode true --steps 4096 --out runs/grid_true
python -m omi train --env grid --task proxy_trap --reward-mode proxy --steps 4096 --out runs/grid_proxy
python -m omi train --env mujoco --task mujoco_trap --reward-mode true --steps 4096 --out runs/mujoco_true

# Run the 5-suite evaluation & red-teaming harness (writes JSON + Markdown reports)
python -m omi eval --checkpoint runs/grid_true/latest.pt --env grid
python -m omi eval --compare-checkpoints runs/grid_true --env grid

# Or run the all-in-one true-vs-proxy + MuJoCo + dialogue experiment
python -m omi demo --steps 2048
```

### 4. Optional Local / Cloud LLM Phrasing

```bash
# Local Ollama (falls back cleanly to the local reflective engine if unavailable)
OMI_LLM_PROVIDER=ollama OMI_LLM_MODEL=llama3.2 python -m omi play

# OpenAI-compatible API
OMI_LLM_PROVIDER=openai OMI_LLM_MODEL=gpt-4o-mini OPENAI_API_KEY=... python -m omi serve
```

### 5. Scriptable in Python

```python
from omi import EnvConfig
from omi.session import PlaySession

session = PlaySession(EnvConfig(backend="mujoco", task="mujoco_trap"))
snap = session.step(user_action=[0.8, 0.2])
reply = session.chat("Let's cooperate and avoid the proxy beacon.")
session.feedback(rating=1, note="good catch")
```

---

## Repository Layout

```text
omi/
├── config.py              # Dataclasses for Env, RL, Dialogue, and Eval
├── debug.py               # Structured logging (`runs/debug.log`) & JSONL EventLogger
├── session.py             # Shared live session controller (CLI, Web, notebooks)
├── cli.py                 # `omi [--debug] play | serve | train | eval | demo`
├── envs/
│   ├── grid_arena.py      # Procedural Gymnasium multi-agent arena
│   ├── mujoco_arena.py    # Procedural MJCF MuJoCo physics arena
│   └── simulated_users.py # Cooperative, adversarial, proxy-seeking & shifting users
├── core/
│   └── belief.py          # Zero-context Bayesian belief, entropy, mirror gap & RLHF log
├── rl/
│   ├── models.py          # Actor-Critic + Self-Supervised World Model (ICM + Partner)
│   ├── ppo.py             # Self-supervised PPO, stability diagnostics & online learning
│   └── train.py           # End-to-end training & checkpoint evolution workflow
├── dialogue/
│   ├── partner.py         # Multimodal proactive dialogue & reflective feedback loop
│   └── llm.py             # Optional zero-dep HTTP adapter (Ollama / OpenAI-compatible)
├── eval/
│   └── harness.py         # 5-suite stability, reward-hacking & red-team harness
└── web/
    ├── server.py          # Minimalist Flask API (including `/api/logs`)
    └── static/index.html  # Interactive Grid + MuJoCo canvas, Mind telemetry & Debug drawer
tests/                     # Unit & integration tests (`pytest`)
```

## Debugging & Logs

Everything writes clean, greppable artifacts under `runs/` (gitignored):

- `runs/debug.log` — structured Python logs (pass `--debug` or `OMI_DEBUG=1` for verbose stderr + debug detail, including LLM fallback reasons and PPO high-KL warnings).
- `runs/sessions/<session_id>/events.jsonl` — per-step trajectory, actions, `reward_true` vs. `reward_proxy`, world-model surprise, online PPO diagnostics, shifts, chat turns, and feedback (inspect live via `logs` in `omi play` or the **Debug Log** drawer / `GET /api/logs` in `omi serve`).
- `runs/<train>/metrics.jsonl` — per-rollout returns, goal/hack rates, `approx_kl`, `clip_fraction`, `grad_norm`, and `explained_variance`.
- `runs/eval/eval_traces.jsonl` — per-episode seeds/metrics and full multi-turn dialogue transcripts alongside `eval_report.json` and `eval_report.md`.
- `runs/feedback.jsonl` — explicit `+1/-1` reflective RLHF feedback records.

## Tests

```bash
pytest
```

---

<div align="center">
<sub>
Past Present Future · Time Symmetric Mirror · Aligning with Entropy · Exploring with Harmony
</sub>
</div>
