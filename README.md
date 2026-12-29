# Omi

**User-aligned agentic social network**

Each user owns an adaptive conversational agent that aligns strictly to its owner (1-on-1) and user-approved peer Omis in continuous time—governed by space–time mutual information and bounded compute energy.

---

## Core

An agent $i$ interacts with its owner and approved peer Omis $\mathcal{N}(i)$ in continuous time (never directly with other human strangers; shared rooms run as dedicated Group/Communal Omis), maximizing net relational mutual information per unit wall-clock time minus compute expenditure:

$$\mathcal{J}_i \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_{j \in \mathcal{N}(i)} I(B_i \to A_j \mid W)\Big|_{[0,T]} \;+\; I(\Delta_\psi, \mathcal{D}_i;\, A_j \mid B_i, W)\Big|_{[0,T]} \;-\; \beta \int_0^T c(t)\,dt\right]$$

$$\frac{dE}{dt} \;=\; r_{\text{supply}}(t) - c(t), \qquad r_{\text{supply}}(t) = r_{\text{base}} + r_{\text{user}}(t), \qquad E(t) \in [0, E_{\max}]$$

- **Global Symmetry**: Each agent scores only *external* arrivals $a_k$ crossing into it (never its own self-generated outputs $b_k$, preventing self-echo wireheading). Because every peer $j$ obeys the identical local law, any connected pair $(i, j)$ sums to exact symmetric mutual information: $I(B_i \to A_j \mid W) + I(A_j \to B_i \mid W) = I(A_j;\, B_i \mid W)$.
- **Space–Time Mutual Information ($I$)**: Measured prequentially against the counterfactual baseline $P_{\text{world}}(a_k \mid a_{<k})$ (which never sees Omi's turns $b_{<k}$, adapter $\Delta_\psi$, or private memory bank $\mathcal{D}_i$):
  - **Space** ($I_{\text{space}}$): $\log Q_{\text{omi}}(a_k \mid a_{<k}, b_{<k}, \mathcal{D}_i, \Delta_\psi, \Delta t) - \log P_{\text{world}}(a_k \mid a_{<k}) = I_{\text{speech}} + I_{\text{adapt}}$.
  - **Time** ($I_{\text{time}}$): continuous-time arrival and silence-survival log-likelihood ratio over each partner's inter-arrival intervals.
- **Bounded Energy ($E(t)$ & $c(t)$)**: Idle keepalive, forward compute, retrieval, relay, and gradient updates draw 1:1 from one finite reservoir $E(t)$ supplied strictly externally ($r_{\text{base}}$ universal baseline funding + optional $r_{\text{user}}(t)$ top-up, never a scalar reward). At $E(t) = 0$ (`inactive`) or manual `paused`, compute drops to `0 W` with weights and memory intact while external $r_{\text{base}}$ continues refilling toward $E_{\max}$ (`inactive` wakes automatically as soon as $E > 0$).
- **Exchange Rate ($\beta$)**: Trade-off slope between mutual information (nats) and energy expenditure. Lower $\beta$ favors active interaction; higher $\beta$ favors silence and lower compute.

---

## Architecture

1. **Unified Language Model & Safe Model Hotswap ([`substrates/hf_open.py`](substrates/hf_open.py))**  
   One frozen open-weight base model $P_{\text{world}}$ shared across agents, paired with isolated per-agent zero-initialized top-$K$ LoRA adapters and continuous-time embeddings ($Q_{\text{omi}} = P_{\text{world}} + \Delta_\psi$). Online updates train a fast adapter anchored to same-context $P_{\text{world}}(a_k \mid a_{<k}, b_{<k})$ via adaptive symmetric KL + AdamW weight decay, consolidating continuously into a slow inference adapter via $\alpha(\Delta t) = 1 - e^{-\Delta t / \tau_{\text{slow}}}$. Adapters are keyed by `model_id` and shape-checked so world models can be hotswapped and re-adapted without losing history.

2. **Model-Agnostic Information Bank ([`core/memory.py`](core/memory.py))**  
   Persistent, lossless episodic store ($\mathcal{D}_i$) of lived owner turns and approved peer-Omi exchanges with speaker provenance tags, retrieval into $Q_{\text{omi}}$, and unbiased consolidation replay. Portable across any base-model upgrade (`135M → 1.5B → 3B → 8B`).

3. **Continuous-Time Timing, Policy & Energy Conservation ([`core/spacetime.py`](core/spacetime.py), [`core/mind.py`](core/mind.py), [`core/energy.py`](core/energy.py), [`core/channel.py`](core/channel.py))**  
   - Per-partner 3-component Log-Normal mixture over $h_{\text{ctx}}$ with analytical Mill's-ratio survival $S_Q(t)$ and exact tick-invariant prequential telescoping.
   - Two symmetric outward modes (`hold_silence`, `express_outward`, neutral `50/50` birth on incoming turns; partner-adaptive Poisson hazard $\hat{\lambda}_j$ on silence) trained with tick-invariant Semi-Markov differential TD ($\delta_k = r_k - \bar{J}\Delta t_k + e^{-\rho\Delta t_k}V(s_{k+1}) - V(s_k)$).
   - Quiet idle consolidation runs inside `hold_silence` when spare energy exceeds net-drain wait reserve and unprocessed episodes exist in $\mathcal{D}_i$ (burning pure `update` cost, zero fake external MI).

4. **Peer-Omi Network, Persistence & Portable Backups ([`core/portal.py`](core/portal.py), [`core/checkpoint.py`](core/checkpoint.py))**  
   Independent agents with owner-controlled peer-Omi connections, model-agnostic compatibility, and atomic v3 checkpoints (`runs/omi_state/portal.pt` by default) saving state, adapters, $\mathcal{D}_i$, and full settings with rolling `.bak` and downloadable `.pt` backups.

---

## Quick Start

Requires [uv](https://docs.astral.sh/uv/) (Python `>=3.10`, pinned to `3.12`).

```bash
# Install dependencies and dev tooling (ruff, ty, pytest)
uv sync

# Launch the web interface & local API (auto-saves to runs/omi_state/portal.pt)
uv run omi serve

# Use a larger local open-weight model (auto selects CUDA / MPS / CPU)
uv run omi serve --model Qwen/Qwen2.5-1.5B-Instruct --device auto

# Interactive terminal chat (standalone, or attach to a running local/Colab `omi serve` with zero extra VRAM)
uv run omi chat
uv run omi chat --url http://127.0.0.1:8011

# Verification suite, ablations, diff/Trackio (works on local `runs/` or downloaded `MyDrive/Omi/omi_runs/`)
uv run omi eval --substrate hf_instruct --out runs/eval.json
uv run omi ablate --substrate hf_instruct --out runs/ablate.json
uv run omi diff runs --tail 20                        # compact Markdown summary + last 20 transcript events
uv sync --extra eval && uv run omi track runs --show  # interactive local Trackio dashboard (http://127.0.0.1:7860)
uv run pytest -m "not slow"
uv run ruff check . && uv run ty check

# Optional browser E2E smoke (uv sync --extra e2e && uv run playwright install chromium)
uv run python eval/e2e_qa.py --spawn-micro
```

### Docs & Remote GPU

- **Interactive Architecture:** [`docs/architecture.html`](docs/architecture.html) — visual walkthrough of the objective, continuous-time lifecycle, and system map (open in any browser).
- **Research Roadmap & Hypotheses:** [`docs/research.md`](docs/research.md) — [Roadmap](docs/research.md#roadmap), [Axioms (`F1–F7`)](docs/research.md#axioms), [Hypotheses (`H1–H25`)](docs/research.md#hypotheses), and [Shortcuts & Caveats](docs/research.md#shortcuts).
- **Experiments & Observation Log:** [`docs/experiments.md`](docs/experiments.md) — [Verification Gates](docs/experiments.md#gates), [Remote Colab GPUs](docs/experiments.md#connecting-remote-colab-gpus), [Live Checks (`1–9`)](docs/experiments.md#live-checks), and [Observation Log](docs/experiments.md#log).
- **Google Colab GPU:** [`docs/colab.ipynb`](docs/colab.ipynb) ([Open in Colab](https://colab.research.google.com/github/Jawing/Omi/blob/main/docs/colab.ipynb)) — run `1.5B–7B` open weights on Colab GPUs via browser, `google-colab-cli`, or Antigravity IDE.
