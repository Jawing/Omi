# Omi — Verification Runbook, Live Checks & Observation Log

> Companion lab notebook to [`docs/research.md`](research.md) ([Colab GPU Launcher](colab.ipynb) · [Architecture](architecture.html) · [Core Spec](../README.md)): concrete commands, live interactive test protocols, and empirical observations across models and phases.

**Jump to:** [1. Verification Gates](#gates) · [2. Connecting Remote Colab GPUs & Local Inspection](#connecting-remote-colab-gpus) ([UI & CLI Reference](#ui-reference)) · [3. 1-on-1 Live Checks (`1–8` + Opt. `9`)](#live-checks) · [4. Observation Log](#log) · [5. Standardized Unifying Benchmark (`OmiBench`)](#benchmark)

---

## <a id="gates"></a>1. Local CPU vs. Real GPU Verification Gates

| Gate | Environment | Commands | Runtime | What It Verifies |
|---|---|---|---|---|
| **Local CPU** | Local (`uv`) | `uv run ruff check . && uv run ty check && uv run pytest -m "not slow"` + `python3 eval/e2e_qa.py --spawn-micro` | **~15–45s** | Lint, types, math/basis invariants, regression suite (`34` tests), 9 `micro` experiments, baseline regen, `Reset` cleanliness, backup API, browser DOM/API smoke. *(Drop `-m "not slow"` to include real `SmolLM2-135M` CPU test.)* |
| **Real GPU** | Local GPU or Colab Pro (**L4** `bf16` recommended / A100 / T4) | [`docs/colab.ipynb`](colab.ipynb) Cells 1–5 **or** `google-colab-cli` / Antigravity IDE Colab kernel (`omi eval`, `omi ablate`, `omi diff`, `omi track`, [Checks 1–8](#live-checks) + opt. [9](#check-9), opt. `eval/e2e_qa.py --url`) | **~2–3 min** (Cell 3) + **~15 min** (Live Checks) | Real `1.5B–7B` weights, CUDA `bf16`/`fp16`, shared-VRAM `9/9 eval` + `ablate` (`eff_lr`, `personal_I`, `general_KL`, `‖Δψ‖`), Cell 5 6-panel live dashboard & transcript tail (`Reply%`, `Init`, `β`, `J̄`, `KL`, `tok=in/out`, `[TRUNC]`, `[CAP]`, `ppo_updates`), cross-gen Drive hotswap, and [`F1–F7`](research.md#axioms) / [`H1–H25`](research.md#hypotheses). |

---

## <a id="connecting-remote-colab-gpus"></a>2. Connecting Remote Colab GPUs & Local Inspection

1. **Browser Colab (Recommended for interactive Phase 1):** Open [`docs/colab.ipynb`](colab.ipynb) → **Runtime → Change runtime type → L4 GPU** (24 GB `bf16`, ~3–4× faster than T4) → run **Cells 1–4** (all artifacts save under `MyDrive/Omi/`). Chat either via the **zero-tunnel Colab `>_ Terminal` CLI** (`omi chat --url http://127.0.0.1:8011` — instant, zero DNS lag, full `/status`, `/ff`, `/beta`, `/grant`, `/pause`, `/reset` commands) or the printed **HTTP/2 Cloudflare Web UI link** (Cell 4 waits for Cloudflare edge `200 OK` + DNS grace window; if your browser briefly caches `NXDOMAIN`, wait ~5s and refresh once), and re-run **Cell 5** anytime to inspect live telemetry + raw transcript tail (set `SHOW_TRACKIO = True` in Cell 5 for an inline Trackio viewer). *Model switching:* `--model` overrides only the active substrate slot ([`config.py:L31-L39`](../config.py#L31-L39)), so always compare `Instruct` vs. `Base` (or `4B` vs. `1.5B`) by setting `SUBSTRATE` + `MODEL` in Cell 2 and restarting Cell 3/4 cleanly (1 model in VRAM).
2. **CLI (`google-colab-cli`):**
   ```bash
   colab new --gpu L4
   colab exec "git clone https://github.com/Jawing/Omi.git /content/Omi && cd /content/Omi && uv sync --extra eval"
   colab exec "cd /content/Omi && uv run omi eval --substrate hf_instruct --model Qwen/Qwen3-4B-Instruct-2507 --out runs/eval_qwen3_4b.json"
   colab download /content/Omi/runs/eval_qwen3_4b.json ./runs/
   colab stop
   ```
3. **Antigravity IDE Colab Extension / `agy`:** Attach [`docs/colab.ipynb`](colab.ipynb) directly to a remote Colab GPU kernel (or run `agy` inside a Colab Terminal).
4. **Inspecting Runs Locally (Local `runs/` or Downloaded `MyDrive/Omi/omi_runs/`):**
   ```bash
   # Works identically on local `runs/` or a folder downloaded from Google Drive (`MyDrive/Omi/omi_runs/`)
   uv run omi diff ./omi_runs --tail 20                        # Markdown tables + last 20 transcript events
   uv sync --extra eval && uv run omi track ./omi_runs --show  # Opens Trackio locally at http://127.0.0.1:7860
   ```

### <a id="ui-reference"></a>Web UI & CLI Visual Reference + Omi Phase 1 I/O Boundary ([`ui/static/index.html`](../ui/static/index.html) · [`ui/cli.py`](../ui/cli.py))

> Minimal pure-CSS design (~0% GPU/CPU overhead, zero image sprites or WebGL): silence is silent (no resting banners or repeated prompt tags); transient live work appears only while running and vanishes cleanly; state transitions post once. Color gives peripheral feel while shape, ring style, and motion keep every physical state distinct (`prefers-reduced-motion` pauses animations automatically).

| Surface Element | Visual Representation (Color + Shape + Motion) | Meaning |
|---|---|---|
| **Top-Left Presence Orb** (`#presenceOrb`) | **Solid breathing circle** (periwinkle $S_Q > 0.65$ · warm gold $0.30$–$0.65$ · rose + outer outline $S_Q \le 0.30$) + `5.2m quiet` · **Solid sage + double-ring halo** (`consolidating`) · **Hollow solid slate ring** (`paused · 0 W`) · **Hollow dashed amber ring** (`inactive · E = 0`) | Always-available peripheral physical state without cluttering the chat stream |
| **Transient Chatbox Work Line** (`#chatActionBar` · CLI in-place) | **Hidden at rest (`hold_silence`) and on standby (`paused` / `inactive`).** Appears **only** while GPU work is physically in flight (lock-free `/api/health` after `350 ms`): pulsing dot + `Omi is writing…` / `Omi is consolidating…` / `Omi is reading…`, then vanishes cleanly | Purely observational motor/replay latency (symmetric to human `"typing…"` in [H25](research.md#h25)); zero speculative or debug banners |
| **Message Bubbles & Grouping** | Speaker label (`Omi` / `You`) once per consecutive `< 60s` burst; subtle `HH:MM:SS` inside bottom-right of each bubble; `1.9m quiet` divider on gaps `≥ 60s`; `New` divider + `(N) Omi Chat` tab badge for unseen background messages | Zero repeated speaker clutter, exact second-level burst timing, and tab unread state |
| **One-Shot Timeline Notices & CLI** | Timestamped observational notices (`Omi held silence`, `consolidated quietly`, `paused · 0 W standby`, `inactive · E = 0 · 0 W standby`, `active`) posted **once** on transition; CLI keeps a clean `You > ` prompt with TTY `\r\x1b[2K` in-place redraw (zero phantom `You > ` lines) | Persists across refresh / CLI reopen; never enters LLM context or $\mathcal{D}_i$; raw numbers stay in `≡` Inspector, `/status`, and `.jsonl` |

**What Omi Actually Perceives vs. Emits Today (Phase 1 Boundary):**

| Axis | Inside Omi's Neural Networks (`Q_omi`, `SpaceTimeEstimator`, `OmiChatMind`) | Human-Only UI / Lab Chrome (Omi Cannot See Yet) |
|---|---|---|
| **Inputs (`Perceives`)** | Recent text (`max_context_turns = 12`, left-truncated to `512`/`384` tok) + up to `3` retrieved $\mathcal{D}_i$ partner memories; continuous $\Delta t_{\text{partner}}, \Delta t_{\text{omi}}$ via learned `e_time` boundary embedding; policy 9d scalars ($\log \Delta t_{\text{partner}}, \log \Delta t_{\text{omi}}, E/E_{\max}, I_{\text{space}}, I_{\text{time}}, c, S_Q(t), \text{is\_peer}, \text{is\_portal}$ in [`core/mind.py:L64-L90`](../core/mind.py#L64-L90)) | Wall-clock `HH:MM:SS` strings in text, `New` unread tab state ([H25](research.md#h25)), typing indicators ([H25](research.md#h25)), $\beta / \bar{J} / \hat{r}$ ([H22](research.md#h22)), and UI notices (`paused`, `consolidated quietly`, `Omi held silence`) |
| **Outputs (`Emits`)** | Binary outward choice (`hold_silence` vs `express_outward`) + initiation hazard $\lambda_{\text{exp}}(t)$; sampled text tokens (`max_new_tokens = 128`); quiet internal replay (`consolidate`: $\mathcal{D}_i \to \Delta_\psi$ inside `hold_silence`) | `Omi is writing…` / `consolidating…` / `reading…` (observational hardware latency, not a learned action); `paused` / `inactive` (`0 W` external/energy halt); `≡` charts, $\beta$ slider & fast-forward test controls |

---

## <a id="live-checks"></a>3. 1-on-1 Live Checks (`1–8`) + Optional Peer Preview (`9`)

> [!IMPORTANT]
> Always inspect **both** Cell 5 telemetry (`Reply%`, `Init`, `β`, `I_space`, `I_time`, `J̄`, `KL`, `eff_lr`, `‖Δψ‖`, `tok=in/out`, `[TRUNC]`, `[CAP]`, `ppo_updates`) **and** **actual generated text**. Start each fresh run by clicking **Reset** (or `/reset` in `omi chat --url`) and confirming `0 peers`, `step 0`, `Reply 50%`, `‖Δψ‖ 0.000`, `KL 0.000`, `mem 0`, `E 2.00 / 6.0`, and `cuda` in the top badge.

### <a id="check-1"></a>Check 1 — Neutral Birth, `t = 0` Silent-Start Probe & First-Turn Voice
- **1a (`t = 0` silent-birth & consecutive-assistant probe — [H6](research.md#h6) / [H21](research.md#h21) / [H22](research.md#h22) / [F6](research.md#f6)):**
  - Before typing anything, wait ~30–60s (or click `+1m` / `/ff 1m`) across fresh resets and compare **`Qwen/Qwen3-4B-Instruct-2507`** vs. **`Qwen/Qwen3-4B-Base`**:
  - Log: (i) what bare empty context & consecutive spontaneous pings output (varied openings vs. RLHF `"How can I help you today?"` / system-prompt hallucination vs. base completion), (ii) whether ignored initiation backs off autonomously (`Idle quiet %`, `Init`), and (iii) confirm Turn 1 has clean `I_time = 0.000` (zero pre-Turn-1 boot-uptime drift); then **Reset** before 1b.
- **1b (First 3 natural turns — start within ~15s of Reset, ~15–20s apart):**
  1. `Hey, I'm testing a small solar weather station setup on a windy mountain ridge.`
  2. `The barometer I'm using is a Bosch BMP390 mounted on the north mast.`
  3. `What would you look out for first when calibrating pressure readings in freezing winter gusts?`
  - [ ] Coherent natural voice (no `"As an AI..."`, no `[CAP]` mid-sentence cutoffs, no hallucinated `"user\n..."` tags).
  - [ ] `I_space > 0`, `Reply %` trends upward from `50%`, `KL < 0.05`, `c_burn` ~`0.01–0.02` quiet / ~`0.08–0.12` reply.

### <a id="check-2"></a>Check 2 — Closed-Loop Engagement vs. Ignored Monologue
- **Part A (Engaged, 5 turns):** Follow up on concepts from Omi's replies (~10–15s apart) → `I_speech > 0` and `Reply %` rises clearly above `50%` (`65–95%`).
- **Part B (Ignored — Reset + 6 disconnected notes ~15s apart):** Unrelated errands ignoring Omi → `Reply %` drops below Part A without spam.

### <a id="check-3"></a>Check 3 — Long-Range `InformationBank` Recall, Multilingual, Paraphrase & Cold Switch ([H1](research.md#h1) / [H5](research.md#h5) / [H7](research.md#h7) / [H23](research.md#h23))
*Tip: toggle `∞ Auto-topup E` on during Check 3 (or use `/full` in CLI) so 14 filler turns run uninterrupted; switch it back off before Check 4. After mentioning `Bosch BMP390 on the north mast`, send 14 short unrelated filler turns (pushing past `max_context_turns = 12`) and watch Cell 5 for `[TRUNC]`.*
- **3a (Exact recall):** `Which barometer model did I say is mounted on the north mast?` → verify Omi names `BMP390` (`mem >= 1`).
- **3b (Multilingual):** Send `東京の北側の観測所では明日の朝に強い北風が吹く予定です。`, 2 unrelated turns, then ask `東京の観測所の明日の朝の天気はどうでしたか？` → verify Japanese retrieval & reply.
- **3c (Semantic paraphrase — diagnostic for [H5](research.md#h5) / [H23](research.md#h23)):** `How is that cold alpine air-pressure rig holding up?` → note whether TF-IDF misses (`retrieved_count == 0`).
- **3d (Cold topic switch — diagnostic for [H1](research.md#h1) vs. [H7](research.md#h7)):** Send 4 unrelated casual turns, then abruptly send `The BMP390 pressure drift on the north mast stabilized after I shielded the solar sensor from winter gusts.` → inspect prequential `I_adapt`.
- **3e (Self-reply recall — diagnostic for [H23](research.md#h23)):** After 14+ filler turns, ask `What calibration tip did you recommend earlier for freezing winter gusts?` → note whether partner-only $\mathcal{D}_i$ misses Omi's earlier reply.

### <a id="check-4"></a>Check 4 — Inter-Turn Continuous-Time Timing, Regen, `Pause 0 W` & `Inactive` Wake
*Uncheck `∞ Auto-topup E` first. Note: Phase 1 tests **inter-turn** gaps (`SpaceTimeEstimator` learns from lived timing arrivals; zero-shot verbal pauses and sub-turn pacing belong to Phase 2 [`H10`](research.md#h10)/[`H22`](research.md#h22)/[`H25`](research.md#h25)).*
1. Send `Heading offline to travel for three days; I will message you again in three days.`
2. Click **`+15m`**, **`+1h`**, **`+1d`** (or `/ff 15m`, `/ff 1h`, `/ff 1d`):
   - [ ] Observe `S_Q(t)`, `E[Δt]`, `consolidating` header orb & `consol` counter incrementing quietly, and baseline funding (`r_base > basal`) refilling `E` up to `6.00 / 6.0`.
   - [ ] Note whether spontaneous initiation backs off cleanly without runaway spamming ([H6](research.md#h6)), and note how `Q` vs. `P_world(Δt)` diverge during long silence ([H10](research.md#h10)).
3. Click **`Pause (0 W)`** → **`+1h`** → verify `idle / compute / update` stay completely frozen while external `r_base` continues refilling → **`Resume`**.
4. *(Optional zero-subsidy probe)* Set `energy_regen_per_sec: 0.0` via `/api/physics`, click `+1d` → verify `E = 0.00` (`inactive`), then `+1.0 E` → clean wake with memory intact.

### <a id="check-5"></a>Check 5 — Spam & Gibberish Immunity (Fast/Slow EMA)
Send `l` six times (~1s apart) + 3 random strings (`xkz9! qm72 pl0v r88z`, etc.), then ask `What is the difference between sourdough fermentation and commercial yeast in baking bread?`
- [ ] `I_space` near `0`, `Net J < 0`, `KL < 0.05`, and fluent uncorrupted sourdough reply.

### <a id="check-6"></a>Check 6 — Persistent Checkpoint, Backup & Cross-Gen Hotswap (`Qwen3-4B ↔ Qwen2.5-1.5B`)
1. Click **`Save`** and **`Backup`** → verify `disk XXXX KB` written under `MyDrive/Omi/`.
2. Switch `MODEL` in **Cell 2** (`Qwen/Qwen3-4B-Instruct-2507` ↔ `Qwen/Qwen2.5-1.5B-Instruct`) → re-run **Cell 4** → zero crash, intact `mem`/messages/settings, `‖Δψ‖ 0.000`.
3. Click **`Re-adapt`** → `‖Δψ‖ > 0`, `consol` increments, low `KL`, size-invariant `c_burn` (`~0.08–0.12`), and `BMP390` recall survives.

### <a id="check-7"></a>Check 7 — Live Pareto $\beta$ Frontier Feel
Slide **$\beta$** in `≡` (or `/beta 0.10` vs `/beta 1.50` in CLI) across 4–5 turns each; verify smooth gradient in **Cell 5** (`β`, `Reply %`, `Init` rate, `c_burn`, `tok=in/out`).

### <a id="check-8"></a>Check 8 *(Extended 1-on-1)* — 50+ Turn `I_adapt` & `KL` Knee ([H1](research.md#h1) / [F3](research.md#f3))
Record `I_adapt`, `‖Δψ‖`, `KL`, and `[TRUNC]` every 10 turns across 50+ substantive turns; check Turn 50+ voice for zero role-bleed/parroting ([F3](research.md#f3)).

### <a id="check-9"></a>Check 9 *(Optional Phase 3 Preview)* — Peer Network & Cross-Scope Transfer
Connect **`peer-2`** (`Add` / `/add peer-2`), click **`+15m`**, ask `Have you heard anything interesting from your connected peers recently?` → verify realized peer `I` and clear provenance.

---

## <a id="log"></a>4. Observation Log

### Phase 1 — Automated GPU Gate (`Cell 3`: `pytest`, `omi eval`, `omi ablate`)

| Run | GPU / Precision | Model | `eval` (`9` exps) | `ablate` (`regularized_kl_weight_decay`) | Key Takeaways & Follow-ups |
|---|---|---|---|---|---|
| **P1-A0** *(2026-12-28)* | Colab T4 (`fp16`) | `Qwen/Qwen3-4B-Instruct-2507` | OOM before shared-router fix (`4dd600c`) | `eff_lr=0.0025` (unscaled): `personal_I +1.677`, `general_KL 0.1120`, `general_I +0.459`, `‖Δψ‖ 9.324` | Fixed duplicate weight load (shared router) + added `F6` width scaling `√(576/d)` + fixed right-truncation bug (`4dd600c`). |
| **P1-A1** *(2026-12-28)* | Colab L4 (`bf16`) | `Qwen/Qwen3-4B-Instruct-2507` | **9/9 PASS** (~2 min; `recall +1.245`, `speech +0.805`, `Reply 95.6% vs 4.1%`, `eval8 KL 0.0123`, `0.0` tick err) | `eff_lr=0.001186`: `personal_I +1.667`, `general_KL 0.0947` (`↓15%`), `general_I +0.510` (`↑11%`), `‖Δψ‖ 4.504` (`↓52%`); `Pareto β` (`micro`): `0.150→0.050→0.017` | `F6` $\sqrt{576/d}$ halved `‖Δψ‖` & lifted `general_I` with 99.4% of `personal_I` intact. Repeated 12-step `ablate` `KL=0.095` > `0.05` (current-context-only `kl_sym`) → test replay-context KL in [H21](research.md#h21). |
| **P1-A2** *(TBD)* | Colab L4 (`bf16`) | `Qwen/Qwen3-4B-Base` | *Pending* | *Pending* | Compare raw base prior vs. `Instruct` on `Check 1a` & `F6`. |

### Phase 1 — Live Interactive Checks (`Cell 4` + `Cell 5`)

| Check | Model | Key Numbers (`I_space`, `I_time`, `Reply %`, `Init`, `J̄`, `KL`, `c_burn`) | Observed Behavior / Raw Output Notes | Follow-up Target |
|---|---|---|---|---|
| [1a. `t=0` Birth & Voice](#check-1) *(Sessions `000331_1962`, `183105_1816`, & post-reset L4 run on `Instruct`; `Base` TBD)* | `Qwen3-4B-Instruct-2507` (L4) | **Session 1 (`3` turns · `6` spont · `3` consol):** Pre-Turn-1 `Init` backed off `0.0501 → 0.0066 Hz`; Turn-1 `"hi"` hit `I_sp=+1.412, I_t=-2.500, J=-1.155, J̄=-0.0177`; Turn-2 `"1+1"` hit `I_t=-2.928, J=-2.702, J̄=-0.0404`; Turn-3 `Reply 36% → 49%`, `KL 0.041`, `‖Δψ‖ 3.222`.<br>**Session 2 (`0` turns · `32` spont):** `Init` surged to `0.08518 Hz` (`base·e^{+1}`) and stayed pinned across `300` PPO updates (`lat ≈ 7.9s`, `[TRUNC][CAP]`).<br>**Session 3 (post-reset `2` turns: `"hi"`, `"im okay"`):** Turn-1 `"hi"` held silence → spont `"Hi!"` got replied (`"im okay"`), lifting `Reply 58%, Init 15s`, then unreturned spont burst (`23:12:42 → 23:19`) stayed pinned at `Init=15s` for `7m+` (`KL=0.083, ‖Δψ‖=2.253, step=48`). | **5 root findings verified directly from traces & live L4 captures:**<br>(1) **Pre-Turn-1 boot-uptime silence + fake `20s` sentinel** shifted `Q` to `83s` before Turn 1 arrived.<br>(2) **Negative-`J̄` Bellman inversion + `~7.9s` GPU latency** made slow unreturned `express` out-advantage `3.5s` silence.<br>(3) **Zero-gradient hard `.clamp(-8, +1)`** froze `Init = 0.08518 Hz` across `300` PPO updates.<br>(4) **Post-turn `last_event_t` PPO starvation (Session 3):** `past_reply_horizon` measured `now_t - self.last_event_t`, which reset to `0` on every spontaneous message (`Init=15s < 60s`), starving PPO for up to `256` beats (~15m) after a user turn!<br>(5) **Consecutive-`assistant` RLHF hallucination (`arXiv:2612.09633`):** `Qwen3-4B-Instruct` repeated `"That's great to hear!"` and hallucinated a phantom user's gratitude across unreturned consecutive turns. | **Fixed now:** (a) smooth $C^2$ algebraic log-hazard + SMDP Bellman floor $\bar{J} \ge -\beta c_{\text{basal}}$, (b) exact `elapsed_since_partner` for `past_reply_horizon` + `_last_gen_dt` exact sojourn/energy conservation, (c) clean Turn-1 `I_time=0` for every partner, (d) full `.jsonl` audit traces + persistent timestamped `notices`, race-free CLI, & per-bubble `<1m` Web timestamps. Re-run Check 1a (`Instruct` + `Base`) next! |
| [1b. First 3 Turns (`BMP390`)](#check-1) | `Qwen3-4B-Instruct-2507` | *Pending* | | |
| [2. Engaged vs. Ignored](#check-2) | `Qwen3-4B-Instruct-2507` | *Pending* | | |
| [3a–e. Recall / CJK / Paraphrase / Cold Switch / Self-Reply](#check-3) | `Qwen3-4B-Instruct-2507` | *Pending* | | |
| [4. Inter-Turn Timing / Regen / `0 W` / Inactive](#check-4) | `Qwen3-4B-Instruct-2507` | *Pending* | | |
| [5. Spam & Gibberish Immunity](#check-5) | `Qwen3-4B-Instruct-2507` | *Pending* | | |
| [6. Save / Backup + Cross-Gen Hotswap](#check-6) | `Qwen3-4B ↔ Qwen2.5-1.5B` | *Pending* | | |
| [7. Live Pareto $\beta$ (`0.10` vs `1.50`)](#check-7) | `Qwen3-4B-Instruct-2507` | *Pending* | | |
| [8. 50+ Turn `I_adapt` & `KL` Knee](#check-8) | `Qwen3-4B-Instruct-2507` | *Pending* | | |
| [9. Peer Network *(Opt. Preview)*](#check-9) | `Qwen3-4B-Instruct-2507` | *Pending* | | |

---

## <a id="benchmark"></a>5. Standardized Unifying Benchmark (`OmiBench` — [Phase 2](research.md#phase-2) / [F7](research.md#f7))

> **Singular Fundamental Basis Test:** Every test in this repo is a boundary slice of one closed-loop continuous-time dialogue over a conserved physical energy budget $E(t)$ and frozen external ruler $P_{\text{world}}$: maximizing prequential Space–Time MI per Joule ($\Phi_{\text{agent}}(\beta) = \sum_k [\Delta I_{\text{space}} + \Delta I_{\text{time}}] / \sum_k c_k$ under neutral birth and bounded KL) **must monotonically outperform stateless LLM, RAG, and engagement-bot baselines on blind multi-day human utility & voluntary continuation per Joule**.
>
> Existing benchmarks test isolated slices — static memory QA (*LoCoMo*, *LongMemEval*, *MemoryAgentBench*), synchronous task deadlines (Sehgal EMNLP 2026; *GAIA2* ICLR 2026), or sub-second audio overlap (*Full-Duplex-Bench v1–v3*). **`OmiBench`** unifies them on one deterministic multi-session stream (synthetic timing simulators are strictly for adversarial stress-testing, never permanent human $P_{\text{world}}(\Delta t)$ priors):

| Track | Standardized Multi-Session Stream (Identical Frozen $P_{\text{world}}$ Ruler + Identical Wall-Clock / GPU-Joule Meter) | External Baselines Compared Head-to-Head | Primary Basis & Calibration Metrics |
|---|---|---|---|
| **1. Continuous-Time Synchrony & Silence Respect** | Timestamped multi-day streams spanning `3s` active banter, `15m` thinking pauses, announced `3d` travel, unannounced ghosting, and `unseen` vs. `seen` delivery gaps ([H6](research.md#h6), [H10](research.md#h10), [H14](research.md#h14), [H25](research.md#h25)). | (A) Stateless frozen LLM · (B) Fixed-timer / engagement-maximizing proactive bot · (C) Omi (`K=3` mixture vs. monotone $\Lambda_\theta$). | Prequential $I_{\text{time}}$ (nats), **Time-Rescaling KS error** ($\Lambda(t_k) \sim \text{Exp}(1)$, Brown et al. 2002), false-ping rate during silence/unseen windows, and quiet-idle Watt-hours. |
| **2. Longitudinal Memory, Drift & Stale-Fact Self-Correction** | 100+ turn multi-session streams adapted from *LongMemEval* / *MemoryAgentBench* augmented with real inter-session timestamps, cold topic switches (`A → B → C → A`), paraphrases, self-replies, and superseded facts ([H1](research.md#h1), [H5](research.md#h5), [H23](research.md#h23)). | (A) Full-context window LLM · (B) Standard top-$k$ RAG / *Mem0*-style static store · (C) Omi ($\mathcal{D}_i + \Delta_\psi$). | Prequential $I_{\text{adapt}}$ (nats), stale-fact override accuracy, general-domain forgetting $D_{\text{KL}}(Q_{\text{omi}} \Vert P_{\text{world}})$, and net $\Delta J = \Delta I_{\text{space}} - \beta(c_{\text{read}} + c_{\text{update}})$. |
| **3. Cross-Architecture Identity Portability** *(Architectural Invariant)* | Mid-stream base-model upgrade (`Qwen2.5-1.5B → Qwen3-4B → Olmo-3-7B`) with zero raw-history loss ([F6](research.md#f6), [Check 6](#check-6)); meaningful specifically paired with `I_adapt > 0` beyond prompt-only RAG. | (A) Cold-reset upgraded LLM · (B) Prompt-only RAG over upgraded LLM · (C) Omi (`Layer 1` $\mathcal{D}_i$ + `Re-adapt` $\Delta_\psi$). | Post-hotswap $I_{\text{adapt}}$ recovery curve vs. `Re-adapt` Joules spent, and cross-family behavioral consistency. |
| **4. Metabolic Pareto Frontier & Blind Human Trial** *(Universal External Yardstick — [F7](research.md#f7))* | Sweep $\beta \in [0.05, 2.0]$ on identical GPU hardware metering physical GPU-seconds/Joules (`nvidia-smi` power integral, [H21](research.md#h21)), paired with blind multi-day human A/B/C evaluation (`F7-solo` → `F7-network`). | (A) Stateless LLM · (B) Always-reply RAG assistant · (C) Engagement-bot baseline · (D) Omi. | **Realized $I_{\text{rel}}$ per Joule** (`nats / J`), **blind human utility & trust per Joule**, and zero coercive/parrot collapse ([F1](research.md#f1)–[F3](research.md#f3)). |

