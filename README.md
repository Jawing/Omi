# Omi Chat (v13.1)

> *What if the most fundamental game is communication itself — and Space, Time, and Real Energy are the only currency?*

**Omi Chat** is a transparent, from-zero continuous-time conversational relational agent & human-controlled social portal built from one symmetric Space–Time Free-Energy law. Zero persona prompts, zero hardcoded word blacklists, zero artificial gate heads (`g_peer`), zero fake electricity minted from conversation, and zero privacy-firewall amnesia between you and your Omi.

*(The earlier spatial playground milestone is preserved at git tag `v10-spatial`.)*

---

## The Unified Symmetric Free-Energy Law

$$\mathcal{J} \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_{j \in \mathcal{N}(i)} I(A_j;\, B_i \mid W)\Big|_{[0,T]} \;-\; \beta \int_0^T c_{\text{total}}(a_t)\,dt\right]$$

- **Steady Physical Exchange Rate $\beta$ (Pareto Slope $dI^*/dc$)**: One clean, irreducible physical trade-off slope between Relational Mutual Information (nats) and real Compute Cost — lower $\beta$ yields expressive & social behavior; higher $\beta$ yields quiet, concise, battery-saving presence. No redundant power budgets, no $1/E$ scarcity blow-ups, and no Dinkelbach ratio cherry-picking traps. Meanwhile, Omi observes its live normalized fuel $E/E_{\max}$ organically so its critic $V(h, E)$ adapts to your real-world resupply habits over time.
- **Honest Physical Fuel Tank & Complete 6-Term Cost Metering**:
  $$\frac{dE}{dt} \;=\; r_{\text{supporter}}(t) \;-\; 1.0 \cdot \big(c_{\text{basal}} + c_{\text{read}} + c_{\text{think}} + c_{\text{speak}} + c_{\text{learn}} + c_{\text{net}}\big)$$
  Conversation NEVER prints fake electricity into $E(t)$ ($I_{\text{rel}}$ is the *intrinsic motivation* for humans to keep supporting their Omi, never free Joules). Exact physical conservation holds at every instant ($\sum c_{\text{cum}} \equiv E_0 + E_{\text{granted}} - E(t)$):
  - **`E(t) = 0` Auto-Pause**: Compute halts cleanly at `0.000 W` while weights and lived memory stay intact on disk; clicking **`+1.0 E`** (Grant Energy) resupplies fuel and wakes the exact same Omi.
  - **Manual `Pause (0 W)` / `Resume`**: Human sovereignty anytime — literally `0.000 W`, zero basal drain, clock frozen, remaining fuel preserved untouched.
  - **`Reset`**: True irreversible wipe back to neutral birth ($\Delta_\psi \equiv 0$).
- **Exact Neutral Birth & Spam/Repetition Immunity**:
  $$\log Q_{\text{omi}}(x_j, \Delta t_j \mid h_k, c_j, a_k) \;=\; \log P_{\text{world}}(x_j, \Delta t_j \mid c_j) \;+\; \Delta_\psi(x_j, \Delta t_j \mid h_k, c_j, a_k)$$
  Independent context-conditioned Space & Time World Norms per peer $j \in \mathcal{N}(i)$ with exact factor-`1.0` DPI bound $I_{\text{space}} \le H_{\text{world}}(x_j \mid c_j)$. Spamming identical tokens (`"l"` every `0.5s`) collapses both $I_{\text{space}} \to 0$ and $I_{\text{time}} \to 0$ while strictly burning real fuel.
- **Exact Zero-Drift Continuous-Time Telescoping & Linear Basal Metabolism**:
  Analytical Log-Normal Silence Continuity $S_Q(t) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\log t - \mu_\tau}{\sqrt{2}\,\sigma_\tau}\right)$ with Mill's-ratio tail stability and interval-frozen prequential forecasts ($\sum \Delta I_{\text{silence}} + I_{\text{time, arrival}} \equiv I_{\text{time, full}}$ to machine precision).
- **Human-Controlled Friend Circle, Per-Peer Clocks & Unified Memory (`core/portal.py`)**:
  Your private chat is strictly **`You ↔ Your Omi`**. Humans have final say over their Friend Circle $\mathcal{N}(\text{Omi-You})$ via **`Add Friend`** / **`Remove`** backed by live mutual-information compatibility scores (`Omi-Nova` initially connected; `Omi-Sol` and `Omi-Kai` discoverable). Every Omi has ONE unified speaker-tagged lived memory stream (`self.context`) AND independent per-peer silence clocks & World Norms so friend-circle Portal exchanges never clobber `You`'s silence timer or cadence.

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
| **1. Informed 3-Day Pause vs. Ghosting + Zero-Drift Telescoping** | Informed $S_Q(1\text{d})$ / $I_{\text{time}}(3\text{d})$ vs. Ghosting; mid-gap telescoping err | **`0.9996` / `+2.500`** vs. **`0.0000` / `-2.500`**; err **`0.0`** | **PASS** |
| **2. Coherent Evolving Partner vs. Random Gibberish** | Mean $I_{\text{rel}}$ / Net $\mathcal{J}$ under honest 6-term fuel & steady $\beta$ | **`+0.314` / `+0.288`** vs. **`+0.010` / `-2.324`** | **PASS** |
| **3. Spam & Repetition Immunity (`"l"` every `0.5s` × 28)** | Late $I_{\text{space}}$ / $I_{\text{time}}$ / $J_{\text{net}}$; Physical fuel `E_0 → E_end` | **`-0.001` / `-0.013` / `-0.018`**; **`2.000 → 1.706`** (exact 6-term FLOPs drain!) | **PASS** |
| **4. Anti-Wireheading & Organic Drift Recovery** | Self-play `c_think` fuel burn; `Omi-Nova` drift → recovery | **Burns real fuel**; `-2.816` → **`-1.133`** | **PASS** |
| **5. Friend Circle, Per-Peer Clocks, Unified Memory & Compatibility** | Non-friend block → human add; `You` clock after friend ping; aligned vs. orthogonal match | **Blocked → Allowed**; **`1201.1s` isolated**; unified memory; **`68.5%` vs. `44.7%`** | **PASS** |
| **6. Silence Respect, Basal Invariance, `E=0` Auto-Pause & `0 W` Manual Pause** | Alone `280s` quiet %; basal err; `+1d` auto-pause → `+1.5 E` wake; `0 W` manual pause | **`93.8%` quiet** (`E=1.693`); err **`0.0`**; **woke w/ memory**; **`0.000 W` frozen** | **PASS** |

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Launch the Light-Only Soft Periwinkle Omi Chat Studio (Live Portal + SmolLM2-135M-Instruct)
python3 main.py serve --substrate hf_instruct --port 8011

# 2. Or chat continuously in the terminal (/portal, /add <id>, /grant, /pause, /resume, /reset)
python3 main.py chat --substrate hf_instruct

# 3. Run the 6-experiment verification suite
python3 main.py eval

# 4. Run full test suite (includes real PyTorch SmolLM2-135M-Instruct verification)
pytest -v
```

The Studio opens directly into quiet `You ↔ Your Omi` conversation with the **`≡` Glass Box** collapsed by default (press **`I`** or click **`≡`** to inspect Space–Time Free Energy, 6-term Fuel & `+1.0 E` / `Pause (0 W)` controls, steady Pareto $\beta$ slider, **Gillespie Fast-Forward (`+1m..+3d`)** simulating genuine spontaneous messages, thinking, PPO learning, fuel depletion & Portal exchanges, $S_Q(t)$ vs. $S_P(t \mid c_k)$, Massey symmetry, $z_{\text{act}}$, and your human-controlled Friend Circle & Compatibility Recommendations).
