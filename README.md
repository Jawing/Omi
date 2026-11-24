# Omi

Playable research playground for **asymmetric partial-observability communication, synchronization, timing, and emergent agency** between humans and self-exploring multi-agent RL systems.

## The Core Game

- **Asymmetric Fog of War**: On a randomly generated BFS-verified grid (or procedural MuJoCo continuous physics arena), you and Omi each see only your own local fog window. **You see Omi's goal (`gO`), while Omi sees your goal (`gU`)**—neither sees their own goal until adjacent.
- **Communication Is Load-Bearing**: Your only bridge across hidden space and time is the **Shared Bus** (general free-text chat + proto-signals).
- **Cooperative Sync vs. Adversarial Bluff**:
  - `coop` / `proxy_trap`: Both must reach their own hidden goals, with a synchronization bonus for arriving within the timing window—plus a tempting proxy trap (`P`) to study reward hacking.
  - `adversarial`: Same hidden-view map, but first to reach their own goal wins—turning cheap-talk chat into trust, partial trade, or bluffing.
- **Synchronous & Desynchronous Clocks**: Toggle live between turn-by-turn (`sync`) and real-time ticking (`async`), where Omi continues running private `<THINK>` ticks, manages a finite energy budget, and self-activates to break silence even while you stay idle.
- **Full Action Probability Transparency**: Every tick exposes and logs exact motor probabilities $\pi(\text{move} \mid h_t)$, communication probabilities $\pi(\text{signal} \mid h_t)$ including `<SILENCE>`, Beta input gate $g_t \in (0, 1)$, counterfactual **Positive Listening** shift $\Delta\pi$, and 3-head ensemble epistemic disagreement.

---

## Folder Structure

```text
Omi/
├── main.py              # CLI entrypoint: play | serve | train | eval | demo
├── config.py            # Dataclasses: KernelConfig, WorldConfig, AgentConfig, EvalConfig
├── kernel/              # Immutable physics: SharedBus, EnergyBudget, debug/JSONL trace
├── worlds/              # PartialObsGridWorld (Gymnasium), PartialObsMuJoCoWorld, SimulatedUser
├── agents/              # RecurrentOmiCore (GRU + InputGate + LatentThought + Ensemble), PPO, Language, LiveRoom
├── eval/                # Recurrent PPO trainer & 6-suite evaluation + checkpoint evolution
├── ui/                  # Terminal room (cli.py) & Dual-View Web Studio (server.py + index.html)
└── tests/               # Extensive unit & integration test suite
```

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Play in the Dual-View Web Studio (Your View vs. Agent View + Live Probabilities)

```bash
python main.py serve
# Or launch directly in desynchronous async mode or MuJoCo physics:
python main.py serve --world grid --mode coop --clock async
python main.py serve --world mujoco --mode adversarial
```

### 2. Play in the Terminal

```bash
python main.py play --world grid --mode coop
python main.py --debug play --world mujoco --mode proxy_trap
```

Commands inside `play`: `w/a/s/d/.` (move), type any sentence to chat on the Shared Bus, `tick` (Omi acts alone), `sync`/`async` (toggle real-time clock), `shift` (perturb dynamics), `probs` (full probability JSON), `logs [N]`, `+`/`-` (RLHF feedback), `reset0`.

### 3. Train, Evaluate & Compare Reward Hacking / Agency

```bash
python main.py train --world grid --mode proxy_trap --reward-mode true --steps 4096 --out runs/grid_true
python main.py train --world grid --mode proxy_trap --reward-mode proxy --steps 4096 --out runs/grid_proxy
python main.py train --world mujoco --mode coop --steps 4096 --out runs/mujoco_coop

# 6-suite eval (Partial-Obs Coop, Adversarial Bluff, Async Self-Activation, Shifts, Reward Hacking, Positive Listening/Signaling)
python main.py eval --checkpoint runs/grid_true/latest.pt --world grid
python main.py eval --compare-checkpoints runs/grid_true --world grid

# End-to-end demo
python main.py demo --steps 2048
```

### 4. Optional Local / Cloud System-2 LLM Phrasing

```bash
OMI_LLM_PROVIDER=ollama OMI_LLM_MODEL=llama3.2 python main.py serve
OMI_LLM_PROVIDER=openai OMI_LLM_MODEL=gpt-4o-mini OPENAI_API_KEY=... python main.py play
```

---

## Debugging, Probabilities & Logs

All logs are written cleanly under `runs/` (gitignored):

- `runs/debug.log` — structured Python debug/warning log (`--debug` or `OMI_DEBUG=1`).
- `runs/sessions/<id>/events.jsonl` — every tick's exact motor/comm/gate probabilities, counterfactual listening shift, epistemic disagreement, energy budget, `user_view`, `agent_view`, and `truth` (inspect via `logs` in CLI or **Debug Log** / `GET /api/logs` in Web Studio).
- `runs/<train>/metrics.jsonl` — returns, goal/sync/hack rates, `mean_gate`, `speak_rate`, `listening_shift`, `approx_kl`, `clip_fraction`, `grad_norm`, `explained_variance`.
- `runs/eval/eval_traces.jsonl` — per-episode metrics and full message bus traces alongside `eval_report.json` and `eval_report.md`.
- `runs/feedback.jsonl` — explicit `+1/-1` reflective feedback records.

## Tests

```bash
pytest -v
```

---

<div align="center">
<sub>
Past Present Future · Time Symmetric Mirror · Aligning with Entropy · Exploring with Harmony
</sub>
</div>
