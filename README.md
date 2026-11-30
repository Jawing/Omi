# Omi Chat (v14.0)

> *What if the most fundamental game is communication itself — and Space, Time, and Real Energy are the only currency?*

**Omi Chat v14.0** is a transparent, from-zero continuous-time conversational relational agent & human-controlled social portal built from one unified token-level Space–Time Free-Energy law. Zero persona prompts, zero random hash projections, zero hardcoded word blacklists, zero fake offline echo-shufflers, zero fake electricity minted from conversation, and zero privacy-firewall amnesia between you and your Omi.

*(The earlier spatial playground milestone is preserved at git tag `v10-spatial`.)*

---

## The Unified Token-Level Free-Energy Architecture (`Q_omi = P_world + Δψ`)

$$\mathcal{J} \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_{j \in \mathcal{N}(i)} I(A_j;\, B_i \mid W)\Big|_{[0,T]} \;-\; \beta \int_0^T c_{\text{total}}(a_t)\,dt\right]$$

Every Omi is **one unified token-level brain** rather than a split projection MLP + steering hack:

1. **Per-Omi Zero-Init Top-$K$ LoRA + Continuous Time Embedding (`substrates/hf_open.py`)**:
   $$\log Q_{\text{omi}}(w_t \mid h_k, c_k, \Delta t, w_{<t}) \;=\; \log P_{\text{world}}(w_t \mid c_k, w_{<t}) \;+\; \Delta_\psi(w_t \mid h_k, c_k, \Delta t, w_{<t})$$
   - Isolated per-Omi zero-initialized LoRA adapters (`q_proj`, `v_proj`, `o_proj` on the top $K=6$ layers, rank $r=4$, $B \equiv 0$) + zero-initialized continuous time embedding $e_{\text{time}}(\Delta t)$ injected at the frozen/plastic detach boundary (~`181 KB` fp16 per Omi on `SmolLM2-135M-Instruct`). Auto-dispatches to CUDA (`bf16`/`fp16`), MPS (`fp16`), or CPU (`fp32`), scaling seamlessly to `Qwen2.5-1.5B/7B` or `Llama-3`.
   - **Exact Neutral Birth**: $Q_{\text{omi}} \equiv P_{\text{world}}$ at Step 0 to machine precision (`max logit diff = 0.00e+00`, `I_space = 0.0000`).
   - **Exact Token-Level $I_{\text{space}}$ & Variational Bayes Continual Non-Forgetting**:
     $$I_{\text{space}} = \frac{1}{n}\sum_t \big(\log Q_{\text{omi}}(w_t \mid h_k, c_k, \Delta t, w_{<t}) - \log P_{\text{world}}(w_t \mid c_k, w_{<t})\big)$$
     Trained online via token NLL + adaptive dual Lagrangian symmetric Jeffreys functional KL $\gamma D_{\text{KL,sym}}(Q_{\text{omi}} \| P_{\text{world}})$ + AdamW weight decay on $(A, B)$ (exact variational nuclear norm $\|\Delta W\|_* = \sum_i \sigma_i(\Delta W)$ suppressing LoRA intruder dimensions), plus causal clipped token-level policy gradient on Omi's own replies once the peer responds.
2. **Pure 3-Component Log-Normal Mixture Continuous-Time Model (`core/spacetime.py`)**:
   - Conditioned directly on the real LLM contextual hidden state $h_{\text{ctx}} \in \mathbb{R}^{d_{\text{model}}}$, with symmetry-breaking hidden branches + zero-init residual heads, underflow-free Mill's-ratio `logsumexp` survival $S_Q(t)$, exact `0.0` birth neutrality, exact `0.0` zero-drift telescoping, and per-peer $\sum_j$ isolation.
3. **4 Universal Physical Modes & Cached-$h_{\text{ctx}}$ Policy/Critic Head (`core/mind.py`)**:
   - All 4 universal modes are always active on every model — the Free-Energy law decides organically whether each mode pays for its real fuel:
     - **`hold_silence`** (basal metabolism only),
     - **`express_outward`** (real token generation via $Q_{\text{omi}}$),
     - **`consolidate`** (offline episodic replay into $\Delta_\psi$ under KL + nuclear-norm regularization; burns real `c_think` with `0` external $I_{\text{rel}}$),
     - **`reflect`** (strictly ephemeral private working-memory note cleared on the next external turn, visible **only** to $Q_{\text{omi}}$ and never to $P_{\text{world}}$; burns real `c_think` with `0` external $I_{\text{rel}}$).
4. **Honest Physical Fuel Tank, Exact 6-Term Metering & Atomic Disk Persistence (`core/channel.py`, `core/checkpoint.py`)**:
   $$\frac{dE}{dt} \;=\; r_{\text{supporter}}(t) \;-\; 1.0 \cdot \big(c_{\text{basal}} + c_{\text{read}} + c_{\text{think}} + c_{\text{speak}} + c_{\text{learn}} + c_{\text{net}}\big)$$
   - Steady Pareto exchange rate $\beta$ (`dI*/dc`), **`E = 0` Auto-Pause** (`0.000 W`, memory & $\Delta_\psi$ preserved intact until `+1.0 E` resupply), manual **`Pause (0 W)`**, and atomic `torch.save` + `os.replace` checkpoints (`--state-path`) so every Omi survives multi-day restarts with exact adapter, temporal, policy, energy, and friend-circle continuity.
5. **Human-Controlled Friend Circle & Exact Adapter-Alignment Compatibility (`core/portal.py`)**:
   - Your private chat is strictly **`You ↔ Your Omi`**. Humans have final say over their Friend Circle $\mathcal{N}(\text{Omi-You})$ via **`Add Friend`** / **`Remove`**, backed by exact $4\times 4$ trace LoRA subspace compatibility $\operatorname{tr}((B_1^\top B_2)(A_2 A_1^\top))$ + timing alignment.

---

## Pluggable World Norm Substrates

| Substrate | Tier | Honesty Guarantee |
|---|---|---|
| `hf_instruct` (`HuggingFaceTB/SmolLM2-135M-Instruct` or any `--model`) | White-Box Local PyTorch | Unified $Q_{\text{omi}} = P_{\text{world}} + \Delta_\psi$ (per-Omi zero-init top-$K$ LoRA + continuous $e_{\text{time}}$), vendor persona stripped, adaptive symmetric KL + variational nuclear norm, causal token speech PG, pure FLOPs+latency fuel metering |
| `hf_base` (`HuggingFaceTB/SmolLM2-135M`) | White-Box Raw Base | Pure conversational stream with zero assistant framing + full unified $\Delta_\psi$ |
| `ollama` / `openai` / `gemini` / `anthropic` | Strict Tier-1 Black-Box HTTP | Zero persona prompts; zero hardcoded word blacklists; clean proxy API tier |
| `micro` | Fast Deterministic Test Mock | Sub-millisecond token-level log-odds CI mock for unit tests & CI (retired from interactive Studio UI so chat never fakes a World Model) |

---

## Verified Empirical Results on Real `SmolLM2-135M-Instruct` (`python3 main.py eval --substrate hf_instruct`)

| Experiment | Metric | Verified `SmolLM2-135M-Instruct` Result | Status |
|---|---|---|---|
| **1. Informed 3-Day Pause vs. Ghosting + Zero-Drift Telescoping** | Informed $S_Q(1\text{d})$ / $I_{\text{time}}(3\text{d})$ vs. Ghosting; telescoping err | **`0.7891` / `+2.500`** vs. **`0.0109` / `-0.832`**; err **`0.0`** | **PASS** |
| **2. Coherent Evolving Partner vs. Random Gibberish** | Mean $I_{\text{space}}$ / $I_{\text{rel}}$ / Net $\mathcal{J}$ under honest 6-term fuel | **`+0.0435` / `+0.1817` / `+0.1589`** vs. **`+0.0101` / `-0.4631` / `-4.4247`** | **PASS** |
| **3. Spam & Repetition Immunity (`"l"` every `0.5s`)** | Late $I_{\text{space}}$ / $I_{\text{time}}$ / $J_{\text{net}}$; Physical fuel `E_0 → E_end` | **`+0.0373` / `-0.8596` / `-0.8254`**; **`2.000 → 1.9324`** (exact 6-term FLOPs drain) | **PASS** |
| **4. Anti-Wireheading (`consolidate` + `reflect`) & Drift Recovery** | `c_think` burn & `0` fake space; ephemeral `reflect` clean; drift → recovery | **Burns fuel, `0` fake $I_{\text{space}}$, clean clear**; **`-2.500` → `+0.2783`** | **PASS** |
| **5. Friend Circle, Per-Peer Clocks, Unified Memory & Adapter Match** | Non-friend block → add; `You` clock after friend ping; aligned vs. orthogonal match | **Blocked → Allowed**; **`1203.9s` isolated**; unified memory; **`67.2%` vs. `50.2%`** | **PASS** |
| **6. Silence Respect, Basal Invariance, `E=0` Auto-Pause & `0 W` Pause** | Alone quiet %; basal err; `+1d` auto-pause → `+1.5 E` wake; `0 W` pause | **`83.3%` quiet** (`0.0130 → 0.0042 Hz`); err **`0.0`**; **woke intact**; **`0.000 W` frozen** | **PASS** |
| **7. Token Adaptation, Non-Forgetting & Atomic Disk Persistence** | Birth $I_{\text{space}}$; personal $I_{\text{space}}$; general-English KL; disk checkpoint reload | **`0.0000`** → **`+0.2345`**; KL **`0.0003`**; **`768.5 KB`** exact reload | **PASS** |

### Controlled Thesis Ablations (`python3 main.py ablate --substrate hf_instruct`)

- **Continual Adaptation (12 updates on `SmolLM2-135M-Instruct`)**:
  - `full_v14_variational_bayes`: **`+0.7961`** unseen personal $I_{\text{space}}$, **`0.00532`** general-English KL forgetting (`‖Δψ‖ = 4.691`).
  - `frozen_world_model_only`: `0.0000` personal $I_{\text{space}}$ (`‖Δψ‖ = 0.000`).
  - `unconstrained_mle_no_kl_no_wd`: `+0.8157` personal $I_{\text{space}}$, higher `0.00569` general-English KL forgetting (`‖Δψ‖ = 4.733`).
- **Pareto $\beta$ Frontier Sweep**:
  - $\beta = 0.10$: **`37.5%`** active rate, **`2.813`** fuel burned, mean $\mathcal{J} = +0.0084$.
  - $\beta = 0.35$: **`32.3%`** active rate, **`2.322`** fuel burned, mean $\mathcal{J} = -0.0223$.
  - $\beta = 1.50$: **`10.4%`** active rate, **`1.172`** fuel burned, mean $\mathcal{J} = -0.0327$.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Launch the Light-Only Soft Periwinkle Omi Chat Studio (Live Portal + SmolLM2-135M-Instruct + Disk Persistence)
python3 main.py serve --substrate hf_instruct --state-path runs/omi_state/portal.pt --port 8011

# Or swap in a larger open-weight model on GPU/MPS:
python3 main.py serve --substrate hf_instruct --model Qwen/Qwen2.5-1.5B-Instruct --device auto --state-path runs/omi_state/portal.pt

# 2. Chat continuously in the terminal (/portal, /add <id>, /grant, /pause, /resume, /save, /reset)
python3 main.py chat --substrate hf_instruct --state-path runs/omi_state/portal.pt

# 3. Run the 7-experiment verification suite on real open weights
python3 main.py eval --substrate hf_instruct

# 4. Run the controlled thesis ablation matrix & Pareto beta sweep
python3 main.py ablate --substrate hf_instruct

# 5. Run the full test suite (14 tests including real PyTorch SmolLM2-135M-Instruct verification)
pytest -v
```

The Studio opens directly into quiet `You ↔ Your Omi` conversation with the **`≡` Glass Box** collapsed by default (press **`I`** or click **`≡`** to inspect Space–Time Free Energy, 6-term Fuel & `+1.0 E` / `Pause (0 W)` controls, steady Pareto $\beta$ slider, **3-way Gillespie Fast-Forward (`+1m..+3d`)**, 3-component $S_Q(t)$ vs. $S_P(t \mid c_k)$, Two-Way Influence & 4-mode policy probabilities, **Adapted Mind ($\Delta_\psi$)** with live `‖Δψ‖`, `KL`, `γ`, `consol`, `refl`, and atomic **`Save`** disk checkpointing, plus your human-controlled Friend Circle & adapter-alignment compatibility).
