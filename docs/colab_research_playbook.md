# Omi — Research Roadmap, TODO & Google Colab GPU Testing Playbook

> Persistent engineering & empirical verification plan for testing Omi live on GPU (`Qwen/Qwen2.5-1.5B-Instruct` / `3B-Instruct` via [`notebooks/omi_colab.ipynb`](../notebooks/omi_colab.ipynb)) and validating architectural unifications strictly under Omi's core thesis.

---

## 1. Prioritized TODO

### Phase A — Core Basis Cleanups & Audit Fixes (Completed & Pushed — See Epistemic Audit Below)
- [x] **Exact Semi-Markov differential TD error for `adv_speech` + per-peer `_pending_speech` isolation** in [`core/channel.py`](../core/channel.py#L765-L785): uses $\delta_k = r_k - \bar{J}\Delta t_k + e^{-\rho\Delta t_k}V(s_{k+1}) - V(s_k)$ keyed per `peer_id` so peer turns cannot hijack `You`'s pending speech advantage. *(Note: whether 1-sample token-level `learn_speak_pg_step` helps or adds noise on 1.5B–3B is empirical — see H8.)*
- [x] **Decoupled `reply_head` vs. `init_head`, soft RVI $V(0)$ centering, unbiased `avg_j_den = 0.0`, and separated `dt_beat` vs. `dt_sec`** in [`core/mind.py`](../core/mind.py#L50-L235): fixes exact epoch-0 KL mismatch across mixed silence/incoming transitions, eliminates zero-prior birth bias in $\bar{J}$, mitigates critic overshoot on near-zero advantages (`lr_value = 0.5 * lr_policy`, `eps = 1e-3`), separates arrival vs. silence heads, and caps initiation hazard at `exp(1)`. *(Note: head split, `0.02` RVI weight, optimizer tuning, and asymmetric `[-8, +1]` cap are empirical engineering choices — see H9/H11.)*
- [x] **Multi-edge silence heartbeat with per-edge `peer_last_h_ctx` / `peer_last_mode_oh` isolation** in [`core/channel.py`](../core/channel.py#L991-L1016): tracks silence survival $S_Q(t)$ across edges without cross-edge hidden-state overwrite. *(Note: exposed blinded issue B3 below — disconnected peers remain in `peer_last_t` and silence policy/spontaneous target still anchors on `owner`.)*
- [x] **Smooth regularized timing residual & faster cold-start `P_world` adaptation** in [`core/spacetime.py`](../core/spacetime.py#L199-L384): fixes constant-`dt` oscillation ringing and prevents early spam from exploiting a stale 20s prior. *(Note: residual gains/decay constants are tuned engineering hyperparameters — see H10.)*
- [x] **General codebase cleanup & bug fixes**: derived `InformationBank.unconsolidated_count` directly from records, thread-safe locked checkpoint snapshots in [`core/checkpoint.py`](../core/checkpoint.py#L17-L37), fixed `--substrate hf_base --model` override via [`SubstrateConfig.apply_model_override`](../config.py#L39-L46), collision-free world cache keys + base stop markers in [`substrates/hf_open.py`](../substrates/hf_open.py#L707-L920), cleaned stale docstrings/aliases/dead CSS, and upgraded [`notebooks/omi_colab.ipynb`](../notebooks/omi_colab.ipynb).

### Phase B — Live Google Colab GPU Session (`Qwen2.5-1.5B` & `3B`) — NEXT
- [x] **Structural Blinded Bugs B1–B8 & W3/W6/W7 fixed & regression-tested (`27/27` pytest + `eval/e2e_qa.py --spawn-micro`)** before Colab GPU testing.
- [ ] Open [`notebooks/omi_colab.ipynb`](../notebooks/omi_colab.ipynb) on Colab Pro GPU (L4 / A100 / T4) and run **Cells 1–2** (`MODEL = "Qwen/Qwen2.5-1.5B-Instruct"`, Drive `STATE_PATH`).
- [ ] Run **Cell 3** (**Automated GPU Gate**, before live server): `pytest -q`, `main.py eval --model "$MODEL"`, and `main.py ablate --model "$MODEL"` — verify `9/9` basis experiments, KL/EMA non-forgetting, and strict monotonic Pareto $\beta$ sweep on real `1.5B` weights.
- [ ] Run **Cell 4** to launch the live web UI (`proxy_url` tab), run all **8 Live User & Text-vs-Numbers Checks** below (Section 5), and log both **Glass-Box numbers** and **actual generated text quality** in Section 6.
- [ ] Re-run **Cell 2** with `MODEL = "Qwen/Qwen2.5-3B-Instruct"` (same Drive `STATE_PATH`) → re-run **Cell 4** → click **Re-adapt** → verify zero-crash hotswap & model-size-invariant `c_burn`.
- [ ] *(Optional)* Run **Cell 5** (`eval/e2e_qa.py --url http://127.0.0.1:8011 --expect-model "$MODEL"`) for automated live-GPU Playwright UI smoke.

### Phase C — Longer-Term Architectural Unifications (Data-Driven After Colab Results)
- [ ] **Consolidate 3× duplicated turn storage** (`messages`, `context`, `memory` in [`core/channel.py`](../core/channel.py#L1365-L1367)): derive recent `context` and UI `messages` views from one canonical episodic store.
- [ ] **Share one `h_ctx` encoder trunk** across [`ContinuousTimeModel`](../core/spacetime.py#L221-L225) and [`OmiChatMind`](../core/mind.py#L137-L141) as one unified Marked Temporal Point Process (peer arrival intensity $\lambda_A(t)$ + agent initiation intensity $\lambda_B(t \mid S_Q(t))$).
- [ ] **Production Energy Fairness**: move from demo-fast `basal_cost_per_sec = 0.0006` (~2.8h tank) to event-driven ~`0 W` idle sleep + homeostatic primal–dual $\beta(E)$ so modest-budget users never starve overnight.
- [ ] **Evaluate H1–H15** below via controlled ablations (including the 3-Regime Memory Benchmark for H1/H5/H7 and 50+ turn LoRA adaptation curve) before adopting any change into `main`.

---

## 2. Core Tensions — Status & Long-Term Resolution ("Being Ourselves")

| Tension / Redundancy | Current Status (Shipped) | Long-Term Resolution (Unified Architecture) |
|---|---|---|
| **1. `adv_speech` missing $-\bar{J}\Delta t + e^{-\rho\Delta t}V(s')$** ([`core/channel.py:L765`](../core/channel.py#L765-L785)) | **Aligned with SMDP TD** & keyed per `peer_id`; intermediate silence cost between speak & reply is still omitted, and 1-sample REINFORCE usefulness is untested (H8). | Ablate `learn_speak_pg_step` ON vs. OFF on `1.5B–3B`; include full sojourn cost if kept. |
| **2. Shared logit pair for reply vs. silence initiation** ([`core/mind.py:L147`](../core/mind.py#L147-L235)) | **Decoupled** zero-init `reply_head` & `init_head` + soft RVI $V(0)$ anchor (`0.02`) + asymmetric hazard cap `[-8, +1]`. | Unified Marked TPP conditioning initiation intensity $\lambda_B(t \mid \mathcal{H}_t, S_Q(t))$ directly on peer survival shape; ablate cap & head split (H6, H11). |
| **3. Owner-only silence heartbeat** ([`core/channel.py:L991`](../core/channel.py#L991-L1016)) | **Partially fixed:** survival runs per edge with isolated `h_ctx`/`mode_oh`, **but** disconnected peers stay in `peer_last_t` (fixed in B3) and initiation still targets `owner` only. | Cleanly scope active edges to connected neighbors $\mathcal{N}(i)$ and unify edge-level policy + survival. |
| **4. Per-token mean vs. sum in $I_{\text{space}}$** ([`substrates/hf_open.py:L635`](../substrates/hf_open.py#L635-L671)) | Keep per-token mean for Colab baseline; observe behavior on short (`"yes"`) vs. rich (`30+` token) replies. | Test sublinear length scaling (e.g. $\text{mean} \cdot \sqrt{L}$ or $\log(1+L)$) vs. pure sum + scaled $\beta$ via ablation (H4). |
| **5. Single-model token cost vs. multi-model routing** ([`substrates/hf_open.py:L552`](../substrates/hf_open.py#L552-L565)) | **Resolved by principle:** Omi uses ONE unified active base model $P_{\text{world}}$ (hotswapped on upgrades, not auto-routed per turn), so token-standardized energy is consistent across `135M → 8B+`. | Simplify `SubstrateRouter` into a pure hotswap registry; only re-introduce relative FLOP weighting if heterogeneous per-turn routing is ever intentionally requested. |
| **6. Lexical-only TF-IDF (`recent_ctx[-3:]`) & memory prompt formatting** ([`core/channel.py:L730`](../core/channel.py#L730), [`core/memory.py:L150`](../core/memory.py#L150-L210)) | Hardcoded `recent_ctx[-3:]` + TF-IDF misses paraphrases (`Check 3c`) and cold topic switches (`Check 3d`). | Unify memory under net $\Delta J = \Delta I_{\text{space}} - \beta c$: replace `recent_ctx[-3:]` with continuous `h_ctx` (H5), and ablate H1 vs. H5 vs. H7 on one 3-regime benchmark to keep zero redundant layers. |
| **7. 3× turn storage & duplicated `h_ctx` encoders** ([`core/channel.py`](../core/channel.py#L1365-L1367)) | Stale docstrings, dead aliases, and dead UI CSS cleaned; storage kept stable for Colab baseline. | Unify turn storage into one append-only log + sliding view, and unify `spacetime`/`mind` under one shared `ctx_proj`. |

---

## 3. Research Hypotheses & Empirical Ablations (What Must Be Tested, Not Assumed)

| ID | Hypothesis / Empirical Check | What We Change in Ablation | Pass / Adopt Criterion |
|---|---|---|---|
| **H1** | **Dual-Anchor Self-Distillation** (*Google Sleep Framework*, Oct 2026): Anchoring $\Delta_\psi^{\text{fast}}$ to both $P_{\text{world}}$ and $\Delta_\psi^{\text{slow}}$ (`KL(Q_fast ‖ P_world) + KL(Q_fast ‖ Q_slow)`) prevents long-horizon forgetting of earlier personal topics when learning new ones (always-on prequential prior at zero prompt cost). | Add `0.5 * KL(Q_fast ‖ Q_slow)` term in `learn_read_step`. | Sequential multi-topic & cold-switch benchmark: Topic A retention improves without hurting Topic C plasticity or general English KL. |
| **H2** | **Outlier-Bounded Inner Loss** (*MIRAS-YAAD*, Dec 2025): Huber / smoothly capped per-token NLL in `learn_read_step` reduces sensitivity to typos/gibberish bursts and prevents gradient spikes in $\Delta_\psi^{\text{fast}}$. | Replace raw `F.nll_loss` with Huber/soft-capped token NLL (`c * tanh(nll / c)` or Huber at `4.0` nats). | Lower general-English KL under injected gibberish bursts while maintaining equal or higher `personal_i_space` on clean turns. |
| **H3** | **Surprise-Gated Update Energy Savings** (*Titans*, Dec 2024–2025): Skipping or scaling down `learn_read_step` when prequential NLL is already low saves real `update` energy on routine turns with zero MI loss. | Gate `learn_read_step` LR smoothly by normalized prediction residual. | Lower cumulative `update` energy on repetitive/routine chats with equal `i_space` on novel facts. |
| **H4** | **Length-Aware $I_{\text{space}}$ Scaling** (Exact Shannon MI vs. Per-Token Mean): Comparing `mean`, `mean * sqrt(L)`, and `sum` on real `1.5B–3B` replies. | Log and ablate all three scalings across short (`"yes"`) vs. rich (`30+` token) replies. | Substantive engaging replies outperform terse acknowledgments without swamping `I_time` (`pause_vs_ghosting` still passes cleanly). |
| **H5** | **Continuous `h_ctx` Semantic Retrieval (Eliminating Hardcoded `recent_ctx[-3:]`)**: Querying $\mathcal{D}_i$ with the LLM's already-computed continuous prior state `h_ctx` (rebuilt lazily on model swap) removes the arbitrary `-3` turn slice and recovers paraphrases at zero extra forward passes. | Store non-persisted `h_ctx` vector cache alongside `MemoryRecord`; query via prior `h_ctx` blended with lexical TF-IDF. | Beats hardcoded `recent_ctx[-3:]` on Same-Topic + Paraphrase (`Check 3c`) recall with strictly higher net $\Delta J = \Delta I_{\text{space}} - \beta c$ and zero hotswap regression. |
| **H6** | **Survival-Conditioned Initiation Hazard (Marked TPP)**: Conditioning `init_head` cleanly on elapsed silence $t$ and peer survival $S_Q(t)$ eliminates back-to-back unreturned spontaneous spam during `+15m` without hardcoded caps. | Feed survival feature + separate `init_head`; remove `express_cap` dependence on `micro` vs `hf`. | Spontaneous initiation occurs cleanly once around expected cadence window, then naturally quiets if unreturned. |
| **H7** | **Energy-Budgeted Active Working Notepad at `3B+`** (*Letta Sleep-time Compute* / *SCM* 2026): Test whether a small always-on compressed note set (maintained during idle time) beats `(H1 + H5)` on cold topic switches (`Check 3d`) *after paying its per-turn prompt-token cost $\beta c_{\text{ctx}}$*. | Prototype optional sleep-time note compaction on `3B` and compare directly against `(H1 + H5)` on the 3-Regime Memory Benchmark (Same-Topic / Paraphrase / Cold-Switch). | Strictly positive net $\Delta J = \Delta I_{\text{space}} - \beta c_{\text{ctx}}$ over `(H1 + H5)` on cold topic returns; otherwise do NOT add redundant prompt overhead. |
| **H8** | **Token-Level Speech PG (`learn_speak_pg_step`) Necessity**: Does 1-sample REINFORCE on Omi's own generated tokens actually improve conversational engagement on `1.5B–3B`, or does high gradient variance degrade fluency / add noise? | Ablate `learn_speak_pg_step` **ON vs. OFF** over 20-turn live/simulated dialogues on `Qwen2.5-1.5B/3B`. | Measurable gain in `I_speech` & human text quality without increasing KL or repetition; otherwise disable/replace. |
| **H9** | **Boundary `time_mlp` Embedding Necessity**: Does injecting `e_time(dt_peer, dt_omi)` into the top-K detach boundary measurably improve `I_space` across varying intervals (10s vs. 3 days), or is it dead weight? | Ablate `time_mlp` **ON vs. OFF** on short-cadence vs. post-pause dialogues. | Non-trivial `I_space` gain across silence-conditioned turns; otherwise simplify out of `OmiLoRAAdapter`. |
| **H10** | **Timing Model Complexity & `P_world` Parity**: Does the 3-component neural mixture + `0.03 * raw_reg` + `5`-step replay outperform a simpler symmetric baseline on multimodal human cadences (chat burst + sleep) without ringing? | Compare 3-comp neural residual vs. 1-comp / lighter regularization and symmetric censored `P_world`. | Strictly positive `I_time` on multimodal/context-dependent pauses and `<= 0` on constant/random noise. |
| **H11** | **Policy Architecture & Asymmetric Guardrails**: Are decoupled `reply_head`/`init_head`, `0.02 * v_ref^2`, `lr_value = 0.5 * lr`, and asymmetric hazard cap `[-8, +1]` all necessary once H14 is in place? | Ablate `max_delta ∈ {1.0, 2.0, 4.0}`, RVI anchor weight `{0.0, 0.02}`, and decoupled vs. shared head. | Clean multi-seed stability + strict monotonic Pareto without overly constraining legitimate high-cadence initiation. |
| **H12** | **Fast/Slow EMA Timescale (`ema_tau_sec = 45s`) & Memory Prompt Format**: Does `45s` over-dampen rapid genuine human chat (`3–5s` turns), and does merging `[user]` memories into turn 0 confuse `Qwen2.5`? | Test fast genuine chat (`5s/turn`) vs. spam (`1s/turn`), and inspect raw formatted prompts in `Check 3`. | Fast genuine chat adapts smoothly while spam stays bounded; memory attribution stays clear in generated replies. |
| **H13** | **Cadence-Normalized / TD-Driven Timescales (Eliminating `1800s` & `45s` Stopwatches)**: Fixed wall-clock `avg_j_tau_sec = 1800s` (B6) still erases $\bar{J}$ for a 1-letter/day pen-pal, and `ema_tau_sec = 45s` (B7) treats fast 3s friends like spam. | Replace wall-clock `tau_j` with peer-cadence scaling (or differential TD $\bar{J} \leftarrow \bar{J} + \alpha_J \delta_k$ per decision epoch) and gate Fast→Slow consolidation by surprise/KL or peer cadence $E[\Delta t]$. | Scale-invariant behavior from 3-second live chat to 3-day pen-pal threads with zero hardcoded second constants. |
| **H14** | **True Event-Driven SMDP Sojourns (Eliminating B1's `0.10`/`60s` Wait Threshold & Tick-Chopped Buffers)**: Pushing a `_RolloutStep` every 3.5s quiet tick is the sole reason B1 needed a pending-wait threshold. | Keep heartbeat updating UI/survival/energy continuously, but close RL sojourns only on true SMDP events (arrival, spontaneous initiation, `E=0`, or long-horizon survival shift) / continuous eligibility traces. | Zero arbitrary wait-threshold constants, exact tick invariance, and clean credit assignment across arbitrary human pauses. |
| **H15** | **Defensive Timing Mixture (Eliminating Hard `[-2.5, +2.5]` Log-Ratio Clamp)**: Pure Log-Normal tails can produce `-400` nat surprise on unexpected 10-day absences; mixing a tiny baseline floor $Q_{\text{def}} = (1-\varepsilon)Q + \varepsilon P_{\text{world}}$ bounds tail surprise analytically ($\ge \log\varepsilon$) while keeping survival telescoping 100% exact. | Replace post-hoc `np.clip(..., -2.5, 2.5)` in [`core/spacetime.py`](../core/spacetime.py#L480) with defensive mixture $Q_{\text{def}}$ (e.g. $\varepsilon = 0.05$). | Exact zero-drift telescoping even under extreme 10-day ghosting outliers, with bounded PPO critic variance and zero post-hoc clipping hack. |

---

## 4. Blinded Bugs Fixed (B1–B8) & Remaining Warnings Watchlist (W1–W8)

### High-Severity Blinded Bugs — Fixed & Regression-Tested (`27/27` pytest)
- [x] **B1 — 42-Second Premature PPO Punishment in Live Chat** ([`core/channel.py:L576-L590`](../core/channel.py#L576-L590)): Replaced the tick-count-dependent `12`-beat cap with a continuous-time survival horizon (`est.sq_survival < 0.10` and `elapsed >= max(60s, 2 * E[Δt])`), so normal human reading/typing pauses never flush pending speech credit prematurely.
- [x] **B2 — Off-Policy Forced-Silence PPO Corruption in `advance_clock`** ([`core/channel.py:L1062-L1268`](../core/channel.py#L1062-L1268), [`core/mind.py:L383-L398`](../core/mind.py#L383-L398)): Added `record_rl` so forced silence steps after `express_cap` (or `simulate=False`) never inject fake off-policy actions into `mind.buffer`, while still accumulating exact sojourn energy cost and `dt_sec`.
- [x] **B3 — Disconnected Peers Lingering in `peer_last_t`** ([`core/channel.py:L293-L306`](../core/channel.py#L293-L306), [`core/portal.py:L184-L193`](../core/portal.py#L184-L193)): Added `drop_peer()` called from `remove_friend()` to immediately evict disconnected peers from `peer_last_t`, `peer_last_h_ctx`, `peer_last_mode_oh`, `_pending_speech`, and frozen intervals.
- [x] **B4 — Hindsight Retrieval Leak in `score_turn`** ([`core/channel.py:L728-L905`](../core/channel.py#L728-L905)): Split memory retrieval cleanly into strictly prequential `score_mems` (queries `recent_ctx` ONLY — zero peek at arriving `clean_text`) vs. causal `reply_mems` (queries `clean_text` after arrival for reply generation).
- [x] **B5 — Colab T4 `float16` NaN/Underflow & `>320`-Token Truncation Drift** ([`substrates/hf_open.py:L595-L632`](../substrates/hf_open.py#L595-L632)): Implemented right-preserving longest-common-prefix tokenization (preserving exact target tokens even past 384 tokens and across BPE merges) + `_safe_adapter_step` (256× loss scaling on CUDA `float16` and strict `torch.isfinite` guard on loss & grads).
- [x] **B6 — Session-Scale $\bar{J}$ Time Constant** ([`config.py:L98`](../config.py#L98)): Raised `avg_j_tau_sec` from `60s` so normal 15-minute human breaks do not erase `avg_j_rate` baseline.
- [x] **B7 — Idle Consolidation EMA Duration** ([`core/channel.py:L474-L492`](../core/channel.py#L474-L492), [`substrates/hf_open.py:L768-L775`](../substrates/hf_open.py#L768-L775)): Decoupled `ema_dt_sec` from `rec.dt_peer` and moved `consolidate_ema` outside the `n_steps` loop so idle consolidation integrates proportional to actual elapsed calm time.
- [x] **B8 — Flask API Finite Numeric Validation** ([`ui/server.py:L15-L32`](../ui/server.py#L15-L32)): Rejects `NaN`, `Infinity`, and non-numeric JSON/query inputs cleanly with HTTP `400`.
- [x] **W3 / W6 / W7 quick fixes**: Propagated `sender` tag consistently into `score_turn`/`learn_read_step`, used owner-isolated vectors in `snapshot()`, and added fused `qkv_proj` LoRA hook support.

### Remaining Open Warnings to Monitor in Colab (W1, W2, W4, W5, W8)
- **W1 — Right-Censored Silence Asymmetry (`Q` vs. `P_world`)** ([`core/spacetime.py:L658-L692`](../core/spacetime.py#L658-L692)): `update_on_silence` updates `Q` (without `0.03 * raw_reg`) while `P_world` never updates on right-censored silence; `_replay` pools transitions across peers.
- **W2 — Portal Unseeded Peer Chatter & No-Bounce Asymmetry** ([`core/portal.py:L368-L378, L399-L414`](../core/portal.py#L368-L378)): Peer spontaneous messages generate against their unseeded owner context and forward with `allow_reply_bounce=False`; silence initiation target in `tick_continuous` still anchors on `owner`.
- **W4 — `max_new_tokens = 64` Mid-Sentence Truncation** ([`config.py:L29`](../config.py#L29)): Observe on `Qwen2.5-1.5B/3B` whether raising to `96–128` improves naturalness without excessive energy burn.
- **W5 — `dt_override` Disables Prequential `use_interval` & Partial Reload State** ([`core/channel.py:L734, L1430`](../core/channel.py#L734)): Mixing `tick_continuous` with explicit `dt_override` skips subtracting credited silence; `export_state()`/`load_state()` does not serialize per-peer `peer_last_h_ctx` / `spacetime._replay`.
- **W8 — Extreme-Tail Clamping Asymmetry in `spacetime.py`** ([`core/spacetime.py:L480, L536-L537`](../core/spacetime.py#L536-L537)): `evaluate_silence` clips `delta_sil` to `[-2.5, 2.5]` while storing unclipped `ratio_now` in `interval_credited_ratio`, which can break exact telescoping when extreme tails exceed `±2.5` — superseded cleanly by **H15 (Defensive Mixture)**.

---

## 5. Standardized Two-Tier Testing & Google Colab Pro GPU Playbook

### Standardized Testing Split (Chat VM CPU vs. Colab Pro GPU)
| Tier | Environment | Commands | Runtime | What It Verifies |
|---|---|---|---|---|
| **Tier 1 (Fast Prototyping Gate)** | Chat VM (CPU) | `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v` + `python3 eval/e2e_qa.py --spawn-micro` | **~45s total** (~35s pytest + ~10s Playwright) | All 27 deterministic math/basis invariants, B1–B8 regressions, and full browser UI/DOM/API smoke without slow CPU LLM decoding. |
| **Tier 2 (Real-Weight & Text Gate)** | **Colab Pro GPU** (L4 / A100 / T4) | [`notebooks/omi_colab.ipynb`](../notebooks/omi_colab.ipynb) Cells 1–5 (`eval`, `ablate`, live UI Checks 1–8, optional `eval/e2e_qa.py --url`) | **~1–2 min** on L4/A100 | Real `1.5B–7B` open weights, CUDA `bf16`/`fp16` dynamics, actual human text fluency/recall, `1.5B → 3B` Drive hotswap, and H1–H15 ablations. |

### Step 0 — Launch & Automated Sanity on Colab Pro GPU
1. Open [`notebooks/omi_colab.ipynb`](../notebooks/omi_colab.ipynb) in Google Colab Pro → **Runtime → Change runtime type → L4 / A100 / T4 GPU**.
2. Run **Cell 1** (pull latest `main`, install deps, confirm GPU VRAM & `bf16`/`fp16` mode) and **Cell 2** (select `MODEL = "Qwen/Qwen2.5-1.5B-Instruct"` and mount Google Drive `STATE_PATH`).
3. Run **Cell 3** (**Automated GPU Verification Gate**, runs *before* launching the server so 100% VRAM is free): executes `pytest -q`, `main.py eval --model "$MODEL"`, and `main.py ablate --model "$MODEL"`.
4. Run **Cell 4** to launch the live server and open `proxy_url` in a new tab for **Checks 1–8** below.
5. *(Optional)* Run **Cell 5** (`eval/e2e_qa.py --url http://127.0.0.1:8011`) for automated live-GPU Playwright UI verification (~20s on L4; note it clicks Reset, so run before/after saving your Drive checkpoint).

---

### Step 1 — Eight Live User Checks (Exact Prompts + Numbers vs. Output Text Audit)

> [!IMPORTANT]
> For every check below, compare **both** the **Glass-Box numbers** *and* the **actual text Omi generates**. Never trust green numbers alone if the reply text looks unnatural, sycophantic, repetitive, or broken!

#### Check 1 — Neutral Birth, Natural First-Turn Voice & Zero Persona Clichés
*Click **Reset**, open Inspector (`≡`), verify `step 0`, `Reply 50%`, `‖Δψ‖ 0.000`, `KL 0.000`, `mem 0`, `E 2.00 / 6.0`.*

Send these 3 natural turns (wait ~15–20s between turns):
1. `Hey, I'm testing a small solar weather station setup on a windy mountain ridge.`
2. `The barometer I'm using is a Bosch BMP390 mounted on the north mast.`
3. `What would you look out for first when calibrating pressure readings in freezing winter gusts?`

**Check both numbers & text:**
- [ ] Does Omi reply naturally (no `"As an AI language model..."`, no hidden persona clichés, no truncated half-sentences, no hallucinated `"user\n..."` tags)?
- [ ] Notice `Reply XX%` starts at `50%` (so Omi may stay quiet on 1 of the first 2 turns—that’s exact symmetric birth!). Once Omi replies and you respond to what it said, does `I_space` become positive and `Reply XX%` trend upward?
- [ ] Check `c_burn`: ~`0.01–0.02` on quiet turns, ~`0.08–0.12` on reply turns (`E` still > `1.5 / 6.0`).

---

#### Check 2 — Closed-Loop Engagement vs. Ignored Monologue (Does Policy Follow Real MI?)
**Part A (Engaged Dialogue):** Over 5 turns, whenever Omi replies, directly answer or build on a specific concept from Omi's reply (wait ~10–15s per turn).
- [ ] Watch `I_space` (especially `I_speech` / `Agent → Peer` meter) turn clearly positive.
- [ ] Watch `Reply XX%` rise cleanly above `50%` (e.g. `65–95%`).

**Part B (Ignored Monologue):** Click **Reset**, then send 6 completely disconnected solo journal notes ignoring whatever Omi says (wait ~15s each):
1. `Bought three green notebooks and a brass ruler from the stationery shop.`
2. `Need to replace the bicycle rear brake cable before Saturday morning.`
3. `Watered the rosemary and thyme pots on the balcony before sunset.`
4. `Booked the dentist appointment for Tuesday afternoon at three.`
5. `Sorted the winter wool socks and folded the linen bedsheets.`
6. `Picked up roasted oolong tea leaves and ceramic coasters downtown.`

- [ ] Watch `Reply XX%` drop below Part A (Omi learns speaking isn't changing your next message while burning energy, so it holds quiet more often).
- [ ] Compare Omi's actual tone: when it *does* speak, does it avoid desperate spam?

---

#### Check 3 — Long-Range `InformationBank` Recall, Multilingual, Paraphrase & Cold Switch (Tests H1 / H5 / H7!)
*Continuing from a session where you mentioned `Bosch BMP390 on the north mast` (or send that turn first), send 14 short unrelated filler messages (pushing the BMP390 turn completely outside `max_context_turns = 12`!).*

Then send these **4 probe prompts**:
- **3a (Exact long-range recall):** `Which barometer model did I say is mounted on the north mast?`
  - [ ] Verify `mem` count grew, Inspector shows `I_space > 0`, and **Omi's actual reply correctly names `BMP390`**!
- **3b (Multilingual — non-English):**
  - First send: `東京の北側の観測所では明日の朝に強い北風が吹く予定です。`
  - Send 2 unrelated turns, then ask: `東京の観測所の明日の朝の天気はどうでしたか？`
  - [ ] Verify non-English text is stored, retrieved cleanly (CJK trigrams!), and replied to in Japanese without English-only bias!
- **3c (Semantic paraphrase — diagnostic for H5):**
  - Earlier you said `solar weather station on a windy mountain ridge` and `freezing winter gusts`.
  - Ask using **zero overlapping keywords**: `How is that cold alpine air-pressure rig holding up?`
  - [ ] **Honest observation:** Note whether lexical TF-IDF missed retrieval (`retrieved_count == 0`) or caught it. This directly measures how valuable **H5 (`h_ctx` continuous retrieval replacing `recent_ctx[-3:]`)** is!
- **3d (Cold topic switch — diagnostic for H1 vs. H7):**
  - Send 4 completely unrelated casual turns (e.g., cooking/music) so the prior `recent_ctx[-3:]` carries **zero** weather-station hints.
  - Abruptly return to the earlier topic in a single message: `The BMP390 pressure drift on the north mast stabilized after I shielded the solar sensor from winter gusts.`
  - [ ] **Honest observation:** Watch **prequential `I_adapt`** on that arriving turn (`score_mems` cannot peek at the arriving message!). This cleanly measures whether **H1** (zero-prompt-cost dual-anchor LoRA $\Delta_\psi$) already carries the cold-switch prior or whether **H7** (prompt-costed active notepad) earns strictly positive net $\Delta J = \Delta I_{\text{space}} - \beta c_{\text{ctx}}$ over `(H1 + H5)`.

---

#### Check 4 — Continuous-Time Timing, Informed Pause vs. Ghosting, Idle Consolidation & Auto-Pause
Send 2–3 quick messages (~10–15s apart), then:
1. Send: `Heading offline to travel for three days; I will message you again in three days.`
2. Click **`+15m`**, then **`+1h`**:
   - [ ] Watch `Timing Survival S_Q(t)` curve & `E[Δt]`, and watch `consol` increment **only** while spare energy exceeds expected-wait reserve and `unconsolidated_count > 0`.
   - [ ] Check whether Omi spontaneously initiates cleanly or stacks multiple unreturned messages (note this for **H6**!).
3. Click **`+1d`**:
   - [ ] Verify energy drains cleanly to `E 0.00 / 6.0` → status becomes **`auto-paused`** → `#btnSend` disables → zero compute burn while paused.
4. Click **`+1.0 E`**:
   - [ ] Verify status returns to **`active`**, memory `mem` and `‖Δψ‖` are **100% intact**.
5. Click **`Pause (0 W)`** → click **`+1h`** → verify `E` does not change by even `0.001` → click **`Resume`**.

---

#### Check 5 — Spam & Random Gibberish Immunity (Fast/Slow EMA Verification)
1. Note current `‖Δψ‖` and `KL` in the **Model & Adapter** card.
2. Rapidly send `l` six times in a row (~1s apart), then send 3 random noise strings:
   - `xkz9! qm72 pl0v r88z`
   - `w4t! b91q m0vx k22p`
   - `z7p# n38y c61d j44w`
3. Now ask a normal general-knowledge English question:
   - `What is the difference between sourdough fermentation and commercial yeast in baking bread?`
- [ ] Verify `I_space` on spam stays near `0` (`< 0.05`) and `Net J` goes negative.
- [ ] Verify `KL` stays tiny (`< 0.05`) thanks to continuous-time Fast/Slow EMA (`dt = 1s → α ≈ 0.02`).
- [ ] **Text check:** Verify Omi's sourdough answer is still fluent, coherent, and uncorrupted (no gibberish bleed!).

---

#### Check 6 — Peer Network & Cross-Scope Transfer (Unrestricted Unified Memory)
1. In the **Peers** card, inspect model badges (`Qwen2.5-1.5B-Instruct`) and compatibility `match XX%`.
2. Connect **`peer-2`** (`Add`).
3. Click **`+15m`** (or let heartbeat tick) so peer exchanges occur in the peer feed.
4. Ask your Omi in your 1-on-1 chat: `Have you heard anything interesting from your connected peers recently?`
- [ ] Verify peer exchanges appear with realized `I` and model IDs.
- [ ] Verify no hard wall blocked cross-scope context—Omi can reference connected peer messages naturally in your chat.

---

#### Check 7 — Persistent Checkpoint, Model Hotswap (`1.5B → 3B`) & **Re-adapt**
1. Click **`Save`** → verify `disk XXXX KB` updates on Google Drive (`/content/drive/MyDrive/omi_portal.pt`).
2. Change `MODEL = "Qwen/Qwen2.5-3B-Instruct"` in **Cell 2** (re-run Cell 2), then re-run **Cell 4** (Cell 4 automatically stops the old `1.5B` server and loads the exact same `STATE_PATH`!).
- [ ] **Zero crash** despite `1.5B` (`d_model=1536`) → `3B` (`d_model=2048`) shape change!
- [ ] Verify all messages, `mem` count, energy, and timing state restored intact, while `3B` starts cleanly at `‖Δψ‖ 0.000`.
3. Click **`Re-adapt`** in the Inspector:
- [ ] Verify `‖Δψ‖` grows `> 0.0`, `consol` increments, `KL` stays small, and `3B` immediately adapts to your lived history from $\mathcal{D}_i$!
4. Send 2 turns on `3B` and confirm `c_burn` stays in the same `~0.08–0.12` range (confirming model-size-invariant energy scaling!).

---

#### Check 8 — Live Pareto $\beta$ Frontier Feel
1. Slide **$\beta$** down to **`0.10`** and chat 4–5 turns → notice higher expressiveness / initiation rate and faster energy spend.
2. Slide **$\beta$** up to **`1.50`** and chat 4–5 turns → notice quieter, more selective replies and slower energy spend.
- [ ] Confirm $\beta$ feels like a smooth, genuine behavioral dial rather than an on/off switch.

---

## 6. Colab Session Observation Log Template

Record brief real observations during your session so we can decide which of **H1–H15** earn their keep, verify **B1–B8 / W1–W8**, and measure the real **50+ turn LoRA adaptation curve**:

| Check | Model (`1.5B` / `3B`) | Key Numbers (`I_space`, `Reply %`, `KL`, `c_burn`) | Actual Output Text Quality / Weirdness | Follow-up Needed? |
|---|---|---|---|---|
| 1. Birth & First Chat | | | | |
| 2. Engaged vs. Ignored | | | | |
| 3a/b/c/d. Recall / CJK / Paraphrase / Cold Switch | | | | |
| 4. Pause / Auto-Pause / 0 W | | | | |
| 5. Spam & Gibberish Immunity | | | | |
| 6. Peer Network & Transfer | | | | |
| 7. Drive Save + `1.5B → 3B` Hotswap | | | | |
| 8. Pareto $\beta$ (`0.10` vs `1.50`) | | | | |
| 9. (Extended) 50+ Turn `I_adapt` & `KL` Knee | | | | |
