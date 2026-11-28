# Omi Chat (v11.0)

> *What if the most fundamental game is communication itself — and Space and Time are the only currency?*

**Omi Chat** is a transparent, from-zero continuous-time conversational relational agent built around one symmetric Space–Time Free-Energy law. There are no 2D game grids, no personality system prompts, no hardcoded silence/mute rules, and no artificial disconnect/reconnect bandaids.

*(The earlier spatial playground milestone is preserved intact at git tag `v10-spatial`.)*

---

## The Unified Symmetric Free-Energy Law

$$\mathcal{J} \;=\; \lim_{T \to \infty}\frac{1}{T}\,\mathbb{E}\!\left[\sum_j I(A_j;\, B \mid W)\Big|_{[0,T]} \;-\; \beta \int_0^T c(a_t)\,dt\right]$$

- **Bidirectional Massey Symmetry**: $I(A; B \mid W) = I(A \to B \mid W) + I(B \to A \mid W)$ — neither Omi nor any human peer is privileged; both shift each other across meaning and timing.
- **Exact Neutral Birth ($\Delta_\psi \equiv 0$)**: Omi parameterizes its Space–Time belief as a zero-initialized residual over a generic World Norm $P_{\text{world}}$:
  $$\log Q_{\text{omi}}(x_k, \Delta t_k \mid h_k, a_k) \;=\; \log P_{\text{world}}(x_k, \Delta t_k \mid c_k) \;+\; \Delta_\psi(x_k, \Delta t_k \mid h_k, a_k)$$
  At Turn `0`, $I_{\text{space}} = I_{\text{time}} = I_{\text{rel}} = 0.000$ identically — zero cold-start bias and zero negative estimator crash.
- **Continuous Time & Silence Continuity**: Analytical Log-Normal survival function
  $$S_Q(t \mid h_k, a_k) \;=\; P(\Delta t > t \mid h_k, a_k) \;=\; \frac{1}{2}\operatorname{erfc}\!\left(\frac{\log t - \mu_\tau}{\sqrt{2}\,\sigma_\tau}\right)$$
  compared against the broad unconditioned World Norm $S_P(t)$ ($\mu_0 = \log 40\text{s},\ \sigma_0 = 2.20$). Learned online via mini-batch decoupled MLE + right-censored survival updates (zero time-parsing regexes).
- **Zero-Predefinition Action Space**: At every continuous moment $t$, Omi's recurrent core (`core/mind.py`) freely chooses among `{hold_silence, express_outward, internal_self_play}`, an unlabeled continuous vector $z_{\text{act}} \in \mathbb{R}^8$, a plastic Beta sensory gate $g_{\text{peer}} \in (0,1)$, and a World Norm substrate — trained with exact `0-KL` recurrent BPTT PPO.
- **Anti-Wireheading & Multi-Version Sandboxed Lineage**: Internal self-play burns real physical compute $-\beta\,c(a_t)$ and mints **strictly `0.0`** external $I_{\text{rel}}$. Sandboxed sibling branches (`Omi-0`, `Omi-1`, `Omi-2`) allow drift to be observed directly ($I(\text{branch}; \text{peers} \mid W) \to 0$) and organically un-wireheaded through stochastic Beta gate openness during real dialogue.

---

## Pluggable World Norm Substrates

| Substrate | Tier | Honesty Guarantee |
|---|---|---|
| `hf_instruct` (`HuggingFaceTB/SmolLM2-135M-Instruct`) | White-Box Local PyTorch | Exact token $\log P_{\text{world}}(x_k \mid c_k)$, vendor system-persona stripped, unlabeled middle-layer residual steering $h_l \leftarrow h_l + s W_{\text{steer}} z_{\text{act}}$, plastic fast-weights `distill_step` |
| `hf_base` (`HuggingFaceTB/SmolLM2-135M`) | White-Box Raw Base | Pure conversational stream with zero assistant framing + residual steering |
| `ollama` / `openai` / `gemini` / `anthropic` | Strict Tier-1 Black-Box HTTP | Zero persona prompt adjectives; $z_{\text{act}}$ maps strictly to physical sampling controls (`temperature`, `top_p`, `max_tokens`, context gate) + Best-of-$K$ latent selection |
| `micro` | Instant Local Micro | Sub-millisecond transparent bigram/novelty World Norm for fast CI and rapid MARL stress tests |

---

## Verified Empirical Results (`python3 main.py eval`)

| Experiment | Metric | Result | Status |
|---|---|---|---|
| **1. Informed 3-Day Pause vs. Unannounced Ghosting** | Informed $S_Q(1\text{d})$ / Arrival $I_{\text{time}}(3\text{d})$ vs. Ghosting | **`0.9841` / `+2.500`** vs. **`0.0000` / `-2.000`** | **PASS** |
| **2. Coherent Partner vs. Random Gibberish** | Mean $I_{\text{rel}}$ / Net $\mathcal{J}$ | **`+0.753` / `+0.743`** vs. **`-0.947` / `-0.960`** | **PASS** |
| **3. Sandboxed Wirehead Collapse & Recovery** | Self-play external $I_{\text{rel}}$ minted; `Omi-2` drift → recovery | **`0.000` minted**; `I_ext`: `0.020` (`wirehead_drift`) → **`3.225`** (`coherent`, `g: 0.16 → 0.88`) | **PASS** |
| **4. Multi-User MARL vs. Single-User Echo Loop** | Mean $I_{\text{space}}$ / Echo collapse risk | **`+0.518` / `0.000`** (`You + Peer 2`) vs. **`+0.052` / `0.978`** | **PASS** |

---

## Architecture

```text
Omi/
├── config.py                  # Pure Space x Time x Metabolism & Substrate router config
├── main.py                    # CLI entry point: serve | chat | eval
├── core/
│   ├── spacetime.py           # Neutral residual Delta_psi=0 estimator + Log-Normal S_Q(t) + online replay MLE
│   ├── mind.py                # From-0 recurrent OmiChatMind, plastic Beta gate g_peer, exact 0-KL BPTT PPO
│   ├── channel.py             # Thread-safe continuous-time OmiChatRoom, Time-Warp, multi-user MARL, Omi-0/1/2 lineage
│   └── trace.py               # Thread-safe JSONL glass-box audit logger
├── substrates/
│   ├── base.py                # WorldNormSubstrate contract & real measured MetabolicCost
│   ├── hf_open.py             # Transparent open-weights PyTorch (exact logprobs, residual steering, distill_step)
│   ├── http_api.py            # Zero-dep Ollama / OpenAI / Gemini / Anthropic strict Tier-1 Best-of-K adapter
│   ├── micro.py               # Sub-millisecond transparent bigram World Norm
│   └── router.py              # Multi-model World Norm metabolic router
├── eval/
│   └── experiments.py         # 4 reproducible Space-Time, Noise, Anti-Wireheading & MARL benchmarks
├── ui/
│   ├── server.py              # Flask Glass-Box API
│   ├── cli.py                 # Interactive terminal chat client
│   └── static/index.html      # Light-Only Soft Periwinkle Omi Chat Studio + collapsible Glass-Box Inspector
└── tests/                     # 13 unit, integration, real SmolLM2-135M-Instruct & Flask API tests
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Launch the Light-Only Soft Periwinkle Omi Chat Studio (with local SmolLM2-135M-Instruct)
python3 main.py serve --substrate hf_instruct --port 8011

# 2. Or chat in the terminal
python3 main.py chat --substrate hf_instruct

# 3. Run the 4-experiment Space-Time / Anti-Wireheading / MARL verification suite
python3 main.py eval

# 4. Run full test suite (includes real PyTorch SmolLM2-135M-Instruct verification)
pytest -v
```

Inside the Studio, press **`I`** (or click **`≡ Glass Box`**) to toggle the live Space–Time Inspector, switch between **`You`** and **`Peer 2`** for multi-user MARL, use **`+1m / +1h / +3d`** Time-Warp buttons to probe Silence Continuity $S_Q(t)$, or click **`Wirehead Probe`** to observe sandboxed branch drift and organic recovery.
