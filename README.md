# Omi Chat (v11.0)

> *What if the most fundamental game is communication itself — and Space and Time are the only currency?*

**Omi Chat** is a transparent, from-zero continuous-time conversational relational agent built around one symmetric Space–Time Free-Energy law. There are no 2D game grids, no personality system prompts, no artificial gate heads (`g_peer`), no tutorial demos, and no manual puppet controls.

*(The earlier spatial playground milestone is preserved intact at git tag `v10-spatial`.)*

---

## The Unified Symmetric Free-Energy Law

$$\mathcal{J} \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_j I(A_j;\, B \mid W)\Big|_{[0,T]} \;-\; \beta \int_0^T c(a_t)\,dt\right]$$

- **Exact Neutral Birth ($\Delta_\psi \equiv 0$)**: Omi parameterizes its Space–Time belief as a zero-initialized residual over a generic World Norm $P_{\text{world}}$:
  $$\log Q_{\text{omi}}(x_k, \Delta t_k \mid h_k, e_{k-1}, a_k) \;=\; \log P_{\text{world}}(x_k, \Delta t_k \mid c_k) \;+\; \Delta_\psi(x_k, \Delta t_k \mid h_k, e_{k-1}, a_k)$$
  At Turn `0`, $I_{\text{space}} = I_{\text{time}} = I_{\text{rel}} = 0.000$ identically — zero cold-start bias and zero negative estimator crash.
- **Exact Symmetric Space + Continuous-Time Telescoping Integral**:
  - Analytical Log-Normal Silence Continuity $S_Q(t) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\log t - \mu_\tau}{\sqrt{2}\,\sigma_\tau}\right)$ vs. broad World Norm $S_P(t)$ ($\mu_0 = \log 40\text{s},\ \sigma_0 = 2.20$).
  - Across any silent interval $[t_{\text{prev}}, t_{\text{now}}]$, silence contributes the exact tick-rate-invariant telescoping increment:
    $$\Delta I_{\text{silence}}(t_{\text{prev}} \to t_{\text{now}}) \;=\; \log\frac{S_Q(t_{\text{now}})}{S_P(t_{\text{now}})} \;-\; \log\frac{S_Q(t_{\text{prev}})}{S_P(t_{\text{prev}})}$$
    and arrival at $\Delta t$ adds the exact remainder so total temporal credit across silence + arrival equals $\log\frac{q(\Delta t)}{p(\Delta t)}$ identically with zero double-counting. Space and Time enter symmetrically (`I_rel = I_space + I_time`).
- **True Continuous-Time Autonomy**: A live background heartbeat runs continuously inside `OmiChatRoom`. At every moment $t$, Omi's recurrent GRU core (`core/mind.py`) autonomously chooses `{hold_silence, express_outward, internal_self_play}` + unlabeled $z_{\text{act}} \in \mathbb{R}^8$ trained with exact `0-KL` recurrent BPTT PPO. Silence and internal mental rehearsal stay quiet in the conversation stream; Omi self-activates and speaks outward whenever its own policy chooses to.
- **Bidirectional Massey Symmetry**: $I(\text{Omi} \to \text{Peer} \mid W)$ and $I(\text{Peer} \to \text{Omi} \mid W)$ are measured directly via counterfactual KL — no artificial `g_peer` gate head needed (the GRU's native gates learn sensory sensitivity organically).
- **Anti-Wireheading**: Internal self-play performs genuine mental rehearsal across Omi's recurrent state & parallel branches while burning real physical compute $-\beta\,c(a_t)$ and minting strictly `0.0` external $I_{\text{rel}}$.

---

## Pluggable World Norm Substrates

| Substrate | Tier | Honesty Guarantee |
|---|---|---|
| `hf_instruct` (`HuggingFaceTB/SmolLM2-135M-Instruct`) | White-Box Local PyTorch | Exact token $\log P_{\text{world}}(x_k \mid c_k)$, vendor default system-persona stripped, unlabeled middle-layer residual steering $h_l \leftarrow h_l + s W_{\text{steer}} z_{\text{act}}$, plastic fast-weights `distill_step` |
| `hf_base` (`HuggingFaceTB/SmolLM2-135M`) | White-Box Raw Base | Pure conversational stream with zero assistant framing + residual steering |
| `ollama` / `openai` / `gemini` / `anthropic` | Strict Tier-1 Black-Box HTTP | Zero persona prompt adjectives; $z_{\text{act}}$ maps strictly to physical sampling controls + Best-of-$K$ latent selection |
| `micro` | Instant Test Mock | Sub-millisecond transparent bigram World Norm for unit tests and fast evals |

---

## Verified Empirical Results (`python3 main.py eval`)

| Experiment | Metric | Result | Status |
|---|---|---|---|
| **1. Informed 3-Day Pause vs. Ghosting + Telescoping** | Informed $S_Q(1\text{d})$ / $I_{\text{time}}(3\text{d})$ vs. Ghosting; tick-invariance err | **`0.9932` / `+2.500`** vs. **`0.0000` / `-2.500`**; err **`0.0`** | **PASS** |
| **2. Coherent Partner vs. Random Gibberish** | Mean $I_{\text{rel}}$ / Net $\mathcal{J}$ | **`+1.435` / `+1.424`** vs. **`-0.703` / `-0.719`** | **PASS** |
| **3. Anti-Wireheading & Organic Drift Recovery** | Self-play external $I_{\text{rel}}$ minted; `Omi-2` drift → recovery | **`0.000` minted**; `-3.000` → **`-0.637`** | **PASS** |
| **4. Multi-User MARL vs. Single-User Echo Loop** | Mean $I_{\text{space}}$ / World Norm entropy $H_{\text{world}}$ | **`+0.372` / `3.316`** (`You + Peer 2`) vs. **`+0.052` / `0.050`** | **PASS** |
| **5. Silence Respect & Simulated Metabolic Death** | Alone `280s` silence ratio & rate drop; forced starvation death | **`96.25%` quiet** (`0.019 → 0.0017 /s`, `E=1.71`); **halted in 5 steps (`E=0.0`)** | **PASS** |

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Launch the serene Light-Only Soft Periwinkle Omi Chat Studio (continuous heartbeat + SmolLM2-135M-Instruct)
python3 main.py serve --substrate hf_instruct --port 8011

# 2. Or chat continuously in the terminal (Omi can self-activate across silence)
python3 main.py chat --substrate hf_instruct

# 3. Run the 4-experiment Space-Time / Anti-Wireheading / MARL verification suite
python3 main.py eval

# 4. Run full test suite (includes real PyTorch SmolLM2-135M-Instruct verification)
pytest -v
```

The Studio opens directly into quiet continuous conversation with the **`≡` Glass Box** microscope collapsed by default (press **`I`** or click **`≡`** to inspect live Space–Time Free Energy, $S_Q(t)$, Massey symmetry, $z_{\text{act}}$, metabolism, and parallel branches).
