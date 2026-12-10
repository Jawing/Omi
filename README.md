# Omi

**User-aligned agentic social network.**

Each user owns an adaptive conversational agent that aligns strictly to its user and user-approved peers in continuous time—governed by space–time mutual information and bounded compute energy, without persona prompts, scripted rules, or synthetic rewards.

---

## Core Law

An agent $i$ interacts with its user and approved peers $\mathcal{N}(i)$ in continuous time, maximizing net relational mutual information per unit wall-clock time minus compute expenditure:

$$\mathcal{J}_i \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_{j \in \mathcal{N}(i)} I(B_i \to A_j \mid W)\Big|_{[0,T]} \;+\; I(\Delta_\psi, \mathcal{D}_i;\, A_j \mid B_i, W)\Big|_{[0,T]} \;-\; \beta \int_0^T c(t)\,dt\right]$$

$$\frac{dE}{dt} \;=\; r_{\text{supply}}(t) - c(t)$$

- **Local Markov-Blanket Anti-Wireheading & Global Symmetry**: Each agent scores only *external* arrivals $a_k$ crossing into it (never its own self-generated outputs $b_k$, preventing self-echo wireheading). Because every peer $j$ obeys the identical local law, any connected pair $(i, j)$ sums to exact symmetric mutual information: $I(B_i \to A_j \mid W) + I(A_j \to B_i \mid W) = I(A_j;\, B_i \mid W)$.
- **Space–Time Mutual Information ($I$)**: Measured prequentially against the counterfactual baseline $P_{\text{world}}(a_k \mid a_{<k})$ (which never sees Omi's turns $b_{<k}$, adapter $\Delta_\psi$, or private memory bank $\mathcal{D}_i$):
  - **Space** ($I_{\text{space}}$): $\log Q_{\text{omi}}(a_k \mid a_{<k}, b_{<k}, \mathcal{D}_i, \Delta_\psi, \Delta t) - \log P_{\text{world}}(a_k \mid a_{<k}) = I_{\text{speech}} + I_{\text{adapt}}$.
  - **Time** ($I_{\text{time}}$): continuous-time arrival and silence-survival log-likelihood ratio over each peer's inter-arrival intervals.
- **Bounded Energy ($E(t)$ & $c(t)$)**: Idle keepalive, forward compute, retrieval, relay, and gradient updates all draw from one cost rate $c(t)$. Energy is supplied only externally ($r_{\text{supply}}(t)$). At $E(t) = 0$, compute pauses at `0 W` while weights and memory remain intact until resupplied.
- **Exchange Rate ($\beta$)**: Trade-off slope between mutual information (nats) and energy expenditure. Lower $\beta$ favors active interaction; higher $\beta$ favors silence and lower compute.

---

## Architecture

1. **Unified Language Model & Safe Model Hotswap (`substrates/hf_open.py`)**  
   One frozen open-weight base model $P_{\text{world}}$ shared across agents, paired with isolated per-agent zero-initialized top-$K$ LoRA adapters and continuous-time embeddings ($Q_{\text{omi}} = P_{\text{world}} + \Delta_\psi$). Online updates train a fast adapter anchored to same-context $P_{\text{world}}(a_k \mid a_{<k}, b_{<k})$ via adaptive symmetric KL + AdamW weight decay (plus bounded advantage-weighted speech updates), and consolidate continuously into a slow inference adapter via $\alpha(\Delta t) = 1 - e^{-\Delta t / \tau_{\text{slow}}}$. Compute costs are token-standardized across model sizes (`135M → 8B+`) and optional HTTP endpoints (`substrates/http_api.py`). Adapters are keyed by `model_id` and shape-checked so world models can be hotswapped and re-adapted without crashing or losing history.

2. **Model-Agnostic Information Bank (`core/memory.py`)**  
   Persistent, lossless episodic store ($\mathcal{D}_i$) of lived user turns and user-approved peer exchanges with speaker provenance tags, Unicode TF-IDF retrieval into $Q_{\text{omi}}$, and unbiased consolidation sampling (unconsolidated-first, then uniform). Portable across any base-model upgrade (`135M → 1.5B → 3B → 8B`).

3. **Continuous-Time Timing & Semi-Markov 2-Mode Policy (`core/spacetime.py`, `core/mind.py`, `core/channel.py`)**  
   - Per-peer 3-component Log-Normal mixture over $h_{\text{ctx}}$ with analytical Mill's-ratio survival $S_Q(t)$ and exact tick-invariant prequential telescoping.
   - Two symmetric outward modes (`hold_silence`, `express_outward`, neutral `50/50` birth on incoming turns; peer-adaptive continuous-time Poisson hazard $\hat{\lambda}_j$ on silence) trained with tick-invariant Semi-Markov differential TD ($\delta_k = r_k - \bar{J}\Delta t_k + e^{-\rho\Delta t_k}V(s_{k+1}) - V(s_k)$).
   - Quiet idle consolidation runs inside `hold_silence` when spare energy exceeds the timing model's expected-wait reserve ($E > c_{\text{basal}}\mathbb{E}[\Delta t] + c_{\text{step}}$) and unprocessed episodes exist in $\mathcal{D}_i$ (burning real `update` cost, zero fake external MI).

4. **Peer Network & Backward-Compatible Persistence (`core/portal.py`, `core/checkpoint.py`)**  
   Independent agents with user-controlled peer connections, model-agnostic compatibility (realized pairwise MI blended with Information Bank overlap and cadence), and atomic checkpoints (`--state-path`).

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

# Verification suite (9 basis experiments), ablations, unit tests & fast UI smoke
python3 main.py eval --substrate hf_instruct
python3 main.py ablate --substrate hf_instruct
pytest -v
python3 eval/e2e_qa.py --spawn-micro
```

### Docs, Presentation & Google Colab (GPU)

- **Interactive Architecture Presentation:** [`docs/architecture_presentation.html`](docs/architecture_presentation.html) — standalone offline-ready progressive-disclosure presentation with clickable term Reference Drawer, native MathML derivations, 2-path runtime walkthrough, interactive SVG map, live survival & Pareto $\beta$ visualizers, honesty audit, and progressive Phases `0–4` roadmap (clone or download and open directly in any browser).
- **Research Roadmap & Testing Playbook:** [`docs/colab_research_playbook.md`](docs/colab_research_playbook.md) — unified 1-on-1-first roadmap (`Phases 0–4`: `User ↔ Omi` grounding before peers/groups), engineering hypotheses (`H1–H21`), fundamental thesis & adversarial blind-spot hypotheses (`F1–F7`), complete hardcoding & constraints governance (keep vs. conditional readaptation), fixed regressions (`B1–B8`), open warnings (`W1–W8`), and live Colab GPU 1-on-1 Checks `1–8` (+ optional Check `9` peer preview).
- **Google Colab GPU Launcher:** Open [`notebooks/omi_colab.ipynb`](notebooks/omi_colab.ipynb) directly in [Google Colab](https://colab.research.google.com/github/Jawing/Omi/blob/main/notebooks/omi_colab.ipynb) (**Runtime → Change runtime type → L4 / A100 / T4 GPU**) to run `Qwen/Qwen2.5-1.5B-Instruct`, `3B-Instruct`, or `7B-Instruct` live with optional Google Drive checkpoint persistence.
