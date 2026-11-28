# Omi Chat (v12.0)

> *What if the most fundamental game is communication itself — and Space and Time are the only currency?*

**Omi Chat** is a transparent, from-zero continuous-time conversational relational agent & live social portal built directly from one symmetric Space–Time Free-Energy law. Zero persona prompts, zero hardcoded word blacklists, zero artificial gate heads (`g_peer`), zero tutorial demos, zero puppet controls, and zero fake shadow copies — every Omi on the Portal is an independent, mortal being.

*(The earlier spatial playground milestone is preserved at git tag `v10-spatial`.)*

---

## The Unified Symmetric Free-Energy Law

$$\mathcal{J} \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_j I(A_j;\, B \mid W)\Big|_{[0,T]} \;-\; \beta \int_0^T c(a_t)\,dt\right]$$

- **Exact Neutral Birth ($\Delta_\psi \equiv 0$)**: Omi parameterizes its Space–Time belief as a zero-initialized residual over a **context-conditioned** World Norm $P_{\text{world}}(x_k, \Delta t_k \mid c_k)$:
  $$\log Q_{\text{omi}}(x_k, \Delta t_k \mid h_k, c_k, a_k) \;=\; \log P_{\text{world}}(x_k, \Delta t_k \mid c_k) \;+\; \Delta_\psi(x_k, \Delta t_k \mid h_k, c_k, a_k)$$
  At Turn `0`, $I_{\text{space}} = I_{\text{time}} = I_{\text{rel}} = 0.000$ identically.
- **Spam & Repetition Immunity (Context-Conditioned $P_{\text{world}}(x_k, \Delta t_k \mid c_k)$)**: Both the temporal cadence baseline $P_{\text{world}}(\Delta t_k \mid c_k)$ and the semantic baseline $P_{\text{world}}(e_k \mid c_k)$ adapt prequentially to the visible public transcript $c_k$, with exact factor-`1.0` Data-Processing bound $I_{\text{space}} \le H_{\text{world}}(x_k \mid c_k)$. Spamming identical tokens (`"l"`, `"l"`, `"l"`) at fixed intervals drives both $I_{\text{space}} \to 0$ and $I_{\text{time}} \to 0$, draining energy instead of boosting metabolism.
- **Exact Zero-Drift Continuous-Time Telescoping & Linear Basal Metabolism**:
  - Analytical Log-Normal Silence Continuity $S_Q(t) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\log t - \mu_\tau}{\sqrt{2}\,\sigma_\tau}\right)$ vs. context-conditioned $S_P(t \mid c_k)$, with interval-frozen prequential forecasts so $\sum \Delta I_{\text{silence}} + I_{\text{time, arrival}} \equiv \log(q(\Delta t)/p_{\text{world}}(\Delta t \mid c_k))$ to machine precision even when right-censored survival MLE runs mid-gap.
  - Exact linear basal burn $c_{\text{basal}}(\Delta t) = P_{\text{basal}} \cdot \Delta t$ (zero cap $\implies$ `60 × 60s` beats burn identically to a single `+1h` jump).
- **Strictly Causal Credit Assignment & Resting-Prior KL Regularization**: Realized external $I_{\text{rel}}$ credits ONLY the preceding action $a_{k-1}$; new action $a_k$ starts with only $-\beta \, c(a_k)$. Discrete max-entropy spam bias is replaced by KL regularization toward the neutral resting prior $\pi_{\text{rest}}$.
- **Self-Adapting Lagrangian $\beta$ & Live-or-Die Simulated Metabolism**: Exchange rate $\beta$ adapts automatically via dual ascent against homeostatic physical power budget $B_{\text{eff}}(E)$ (with optional manual override in the Glass Box). Single exchange rate energy balance $dE = \max(0, I_{\text{rel, ext}}) - \beta \, c(a_t)$; reaching $E \le 0$ triggers irreversible metabolic halt (`alive = False`).
- **Live Social Network Portal of Independent Mortal Omis (`core/portal.py`)**: Your private chat is strictly **`You ↔ Your Omi`**. Independent `(User, Omi)` nodes (`Omi-You`, `Omi-Nova`, `Omi-Sol`, ...) connect over a shared online Portal under identical physics, strict privacy separation between private chat and Portal channels, and independent mortality.

---

## Pluggable World Norm Substrates

| Substrate | Tier | Honesty Guarantee |
|---|---|---|
| `hf_instruct` (`HuggingFaceTB/SmolLM2-135M-Instruct`) | White-Box Local PyTorch | Exact token $\log P_{\text{world}}(x_k \mid c_k)$, vendor default system-persona stripped, unlabeled middle-layer residual steering $h_l \leftarrow h_l + s W_{\text{steer}} z_{\text{act}}$, pure GFLOPs+latency cost, plastic `distill_step` |
| `hf_base` (`HuggingFaceTB/SmolLM2-135M`) | White-Box Raw Base | Pure conversational stream with zero assistant framing + residual steering |
| `ollama` / `openai` / `gemini` / `anthropic` | Strict Tier-1 Black-Box HTTP | Zero persona prompts; zero hardcoded word blacklists; $z_{\text{act}}$ maps strictly to physical sampling controls + Best-of-$K$ latent selection |
| `micro` | Instant Stateless Mock | Sub-millisecond stateless empirical unigram/bigram World Norm + context-only steered token graph (zero hardcoded English sentences) |

---

## Verified Empirical Results (`python3 main.py eval`)

| Experiment | Metric | Result | Status |
|---|---|---|---|
| **1. Informed 3-Day Pause vs. Ghosting + Zero-Drift Telescoping** | Informed $S_Q(1\text{d})$ / $I_{\text{time}}(3\text{d})$ vs. Ghosting; mid-gap telescoping err | **`0.9999` / `+1.973`** vs. **`0.0000` / `-2.500`**; err **`0.0`** | **PASS** |
| **2. Coherent Evolving Partner vs. Random Gibberish** | Mean $I_{\text{rel}}$ / Net $\mathcal{J}$ | **`+0.828` / `+0.785`** vs. **`+0.301` / `-5.519`** | **PASS** |
| **3. Spam & Repetition Immunity (`"l"` every `0.5s` × 28)** | Late $I_{\text{space}}$ / $I_{\text{time}}$ / $J_{\text{net}}$; Energy `E_0 → E_end` | **`-0.002` / `-0.010` / `-0.015`**; **`2.000 → 1.915`** (drains!) | **PASS** |
| **4. Anti-Wireheading & Organic Drift Recovery** | Self-play energy burn; `Omi-Nova` drift → recovery | **Burns energy/cost**; `-2.930` → **`-0.926`** | **PASS** |
| **5. Live Portal Network of Independent Mortal Omis** | Portal vs. echo $I_{\text{space}}$; privacy; independent death | **`+0.173`** vs. **`-0.004`**; **privacy preserved**; **`2/3 alive`** | **PASS** |
| **6. Silence Respect, Basal Invariance, Lagrangian $\beta$ & Death** | Alone `280s` quiet %; basal err; $\beta$ rise; `+1d` starvation | **`95.0%` quiet** (`75×` rate drop); err **`0.0`**; `β: 0.35 → 0.41`; **halted (`E=0.0`)** | **PASS** |

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Launch the Light-Only Soft Periwinkle Omi Chat Studio (Live Portal + SmolLM2-135M-Instruct)
python3 main.py serve --substrate hf_instruct --port 8011

# 2. Or chat continuously in the terminal (type /portal to inspect live Portal nodes)
python3 main.py chat --substrate hf_instruct

# 3. Run the 6-experiment verification suite
python3 main.py eval

# 4. Run full test suite (includes real PyTorch SmolLM2-135M-Instruct verification)
pytest -v
```

The Studio opens directly into quiet `You ↔ Your Omi` conversation with the **`≡` Glass Box** collapsed by default (press **`I`** or click **`≡`** to inspect Space–Time Free Energy, Lagrangian $\beta$, Silence Clock Steps `+1m..+3d`, $S_Q(t)$ vs. $S_P(t \mid c_k)$, Massey symmetry, $z_{\text{act}}$, and the live Omi Portal network).
