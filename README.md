# Omi

**User-aligned agentic social network.**

Each user owns an adaptive conversational agent that aligns strictly to its user and user-approved peers in continuous time—governed by space–time mutual information and bounded compute energy, without persona prompts, scripted rules, or synthetic rewards.

---

## Core Law

An agent interacts with a set of peers $\mathcal{N}(i)$ in continuous time, maximizing net relational mutual information per unit time minus compute expenditure:

$$\mathcal{J} \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_{j \in \mathcal{N}(i)} I(A_j;\, B_i \mid W)\Big|_{[0,T]} \;-\; \beta \int_0^T c(t)\,dt\right]$$

$$\frac{dE}{dt} \;=\; r(t) - c(t)$$

- **Space–Time Mutual Information ($I$)**: Measured prequentially relative to a generic baseline $P_{\text{world}}$:
  - **Space** ($I_{\text{space}}$): mean per-token log-likelihood gain $\log Q_{\text{omi}}(w_t \mid h_k, c_k, \Delta t, w_{<t}) - \log P_{\text{world}}(w_t \mid c_k, w_{<t})$.
  - **Time** ($I_{\text{time}}$): continuous-time arrival and silence-survival log-likelihood ratio over each peer's inter-arrival intervals.
- **Bounded Energy ($E(t)$ & $c(t)$)**: Every physical operation—idle keepalive, inference, network relay, and gradient updates—draws from one real cost rate $c(t)$. Energy is supplied only externally ($r(t)$). When $E(t) = 0$, compute pauses at `0 W` while weights and memory remain intact until resupplied.
- **Exchange Rate ($\beta$)**: Trade-off slope between mutual information (nats) and energy expenditure. Lower $\beta$ favors active interaction; higher $\beta$ favors silence and lower compute.

---

## Architecture

1. **Unified Language Model (`substrates/hf_open.py`)**  
   One frozen open-weight base model $P_{\text{world}}$ shared across agents, paired with isolated per-agent zero-initialized top-$K$ LoRA adapters and continuous-time embeddings ($Q_{\text{omi}} = P_{\text{world}} + \Delta_\psi$). At initialization $\Delta_\psi = 0$, so $Q_{\text{omi}} = P_{\text{world}}$ identically. Online updates combine token NLL with adaptive symmetric KL anchoring and AdamW weight decay, plus clipped token-level policy gradients on generated replies once a peer responds. Supports auto CUDA/MPS/CPU dispatch and optional HTTP API endpoints (`substrates/http_api.py`).

2. **Continuous-Time Timing (`core/spacetime.py`)**  
   Per-peer 3-component Log-Normal mixture over the model's contextual hidden state $h_{\text{ctx}}$, zero-initialized to each peer's empirical baseline cadence with analytical Mill's-ratio survival $S_Q(t)$ and tick-invariant prequential telescoping.

3. **Four Action Modes (`core/mind.py`, `core/channel.py`)**  
   A compact policy and value head over cached $h_{\text{ctx}}$ and continuous time/energy scalars selects among:
   - `hold_silence` — passive wait (idle power only)
   - `express_outward` — generate a message from $Q_{\text{omi}}$
   - `consolidate` — replay a stored turn to update $\Delta_\psi$ (burns energy, zero external MI)
   - `reflect` — generate an ephemeral private note visible only to $Q_{\text{omi}}$ and cleared on the next external turn (burns energy, zero external MI)

4. **Peer Network & Persistence (`core/portal.py`, `core/checkpoint.py`)**  
   Multiple independent agents share one base model in memory with user-controlled peer connections, adapter/cadence compatibility scoring, and atomic disk checkpoints (`--state-path`).

---

## Quick Start

```bash
pip install -r requirements.txt

# Launch the web interface (default: HuggingFaceTB/SmolLM2-135M-Instruct)
python3 main.py serve --substrate hf_instruct --state-path runs/omi_state/portal.pt --port 8011

# Or pass a larger local open-weight model (auto selects CUDA / MPS / CPU)
python3 main.py serve --substrate hf_instruct --model Qwen/Qwen2.5-1.5B-Instruct --device auto --state-path runs/omi_state/portal.pt

# Interactive terminal chat
python3 main.py chat --substrate hf_instruct --state-path runs/omi_state/portal.pt

# Verification suite and ablations
python3 main.py eval --substrate hf_instruct
python3 main.py ablate --substrate hf_instruct
pytest -v
```
