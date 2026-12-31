# Omi — Verification Runbook, Live Checks & Observation Log

> Companion lab notebook to [`docs/research.md`](research.md) ([Colab GPU Launcher](colab.ipynb) · [Architecture](architecture.html) · [Core Spec](../README.md)): concrete commands, live interactive test protocols, and empirical observations across models and phases.

**Jump to:** [1. Verification Gates](#gates) · [2. Connecting Remote Colab GPUs & Local Inspection](#connecting-remote-colab-gpus) ([UI & CLI Reference](#ui-reference)) · [3. 1-on-1 Live Checks (`1–8` + Opt. `9`)](#live-checks) · [4. Observation Log](#log) · [5. Standardized Unifying Benchmark (`OmiBench`)](#benchmark) ([Paper Protocol](#paper-protocol))

---

## <a id="gates"></a>1. Local CPU vs. Real GPU Verification Gates

| Gate | Environment | Commands | Runtime | What It Verifies |
|---|---|---|---|---|
| **Local CPU** | Local (`uv`) | `uv run ruff check . && uv run ty check && uv run pytest -m "not slow"` + `python3 eval/e2e_qa.py --spawn-micro` | **~15–45s** | Lint, types, math/basis invariants, regression suite (`39` tests), 9 `micro` experiments, multi-seed `omi eval`/`ablate`/`bench`, baseline regen, `Reset` cleanliness, backup API, browser DOM/API smoke. *(Drop `-m "not slow"` to include real `SmolLM2-135M` CPU test.)* |
| **Real GPU** | Local GPU or Colab Pro (**L4** `bf16` recommended / A100 / T4) | [`docs/colab.ipynb`](colab.ipynb) Cells 1–5 **or** `google-colab-cli` / Antigravity IDE Colab kernel (`omi eval`, `omi ablate`, `omi bench`, `omi diff`, `omi track`, [Checks 1–8](#live-checks) + opt. [9](#check-9), opt. `eval/e2e_qa.py --url`) | **~2–3 min** (Cell 3) + **~15 min** (Live Checks) | Real `1.5B–7B` weights, CUDA `bf16`/`fp16`, shared-VRAM multi-seed (`--seeds`) `9/9 eval` + `ablate` + 4-track `OmiBench` with NVML GPU-Joule metering, Cell 5 6-panel live dashboard & transcript tail, cross-gen Drive hotswap, and [`F1–F7`](research.md#axioms) / [`H1–H25`](research.md#hypotheses). |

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
   Passing a directory to `--out` (used by Cell 3: `omi eval/ablate/bench --out "$RESULTS_DIR"`) auto-names timestamped, commit-tagged JSONs (`<prefix>_<substrate>_<model>_<YYYYMMDD_HHMMSS>_<git_sha>.json`) recording `run_at_utc`, `git_sha`, `device`, `gpu`, `dtype`, `python`, `platform`, `torch`, `transformers`, local HF `model_revision`, and `hardware` (`wall_sec`, NVML `gpu_joules`, `mean_watts`). Pass `--seeds 42,43,44` to any of `eval`/`ablate`/`bench` to share one frozen base model in VRAM across seeds and emit `mean ± std` in `omi diff` (`Commit` + `Seed` columns).
   ```bash
   # Works identically on local `runs/` or a folder downloaded from Google Drive (`MyDrive/Omi/omi_runs/`)
   uv run omi diff ./omi_runs --tail 20                        # Markdown tables (mean ± std) + last 20 transcript events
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
| **P1-A1** *(2026-12-30, post-B12/B13)* | Colab L4 (`bf16`) | `Qwen/Qwen3-4B-Instruct-2507` | **9/9 PASS** (`~1.6 min`; `pause sq_1d=0.826`, `recall +1.244`, `speech +0.805`, `Reply 93.0% vs 4.1%`, `eval8 KL 0.0130`, `0.0` tick err) | `eff_lr=0.001186`: `personal_I +1.658`, `general_KL 0.0947`, `general_I +0.511`, `‖Δψ‖ 4.502`; `unconstrained_mle`: `+1.917 / KL 0.1181`; `Pareto β` (`micro`): `0.117→0.133→0.050` (`Init 0.00333→0.00162→0.00181`) | Re-verified green after `B12`/`B13` fixes (`c497d71`, `98b30c8`). `F6` $\sqrt{576/d}$ halves `‖Δψ‖`; repeated 12-step `ablate` `KL=0.095 > 0.05` (current-context-only `kl_sym`) → test replay-context KL in [H21](research.md#h21). |
| **P1-A2** *(2026-12-30)* | Colab L4 (`bf16`) | `Qwen/Qwen3-4B-Base` | **9/9 PASS** (`~1.0 min`; `pause sq_1d=0.947`, `recall +1.013`, `speech +0.863`, `Reply 93.0% vs 4.1%`, `eval8 KL 0.0014`, `0.0` tick err) | `eff_lr=0.001186`: `personal_I +1.388`, **`general_KL 0.0152` (`6.2×` lower than `Instruct`!)**, `general_I +0.085`, `‖Δψ‖ 4.602`; `unconstrained_mle`: `+1.463 / KL 0.0171` | Broader unsharpened base prior cuts general forgetting `6.2–9×` at identical `‖Δψ‖≈4.5–4.6` & beats `Instruct` on birth `I_speech` (`+0.863 vs +0.805`) — key `F6`/`H21` calibration finding. |

### Phase 1 — Live Interactive Checks (`Cell 4` + `Cell 5`)

| Check | Model | Key Numbers (`I_space`, `I_time`, `Reply %`, `Init`, `J̄`, `KL`, `c_burn`) | Observed Behavior / Raw Output Notes | Follow-up Target |
|---|---|---|---|---|
| [1a. `t=0` Birth & Voice](#check-1) *(Traces `203326` pre-B12; `211000/211052` `Instruct` & `211206/211238` `Base` post-B12)* | `Qwen3-4B-Instruct-2507` vs. `Qwen3-4B-Base` (L4) | **Birth (both):** exact `step=0, Reply=50%, Init=0.0500Hz, ‖Δψ‖=0, KL=0, E=2.0, μ=2.9957`.<br>**`t=0` silent (`+1m/+1m/+5m`):** `Instruct` `Init 0.0500→0.0210→0.0117Hz` (`quiet 84→96%`), `Base` `0.0500→0.0153→0.0207Hz` (`quiet 84→93%`), `kl0=0.0`, `μ` unchanged (`2.9957`).<br>**Turn-1 `I_time`:** exact `0.000` on both.<br>**Post-turn (`+1m/+5m/+15m`):** `Instruct` `Init 0.4836→0.3057→0.1782→0.0581Hz` (`8.3×↓`, `kl0=0.0`); `Base` `0.1985→0.1570→0.0974→0.0329Hz` (`6.0×↓`, `kl0=0.0`). | **Pre-automation audit caught & fixed `B12` (`c497d71`)** from trace `203326`: (1) low-E `can_afford` off-policy `MODE_EXPRESS` & 48-step `1.7s/0.1s` `advance_clock` Zeno loop (`dt_afford`), (2) stale `pending_tail` `V`/`logp` replaced by 0-lag pre-`act()` PPO + single-critic `V_cur` (`kl0=0.0` always), (3) `omi diff` backward `delta_norm` scan.<br>**Clean `F6`/`H6` isolation:** `Instruct` empty/consecutive turns collapse into RLHF phantom-user clarification (`"It looks like you've pasted a message..."`, `"You are a helpful assistant"`, plant-based cafe loop; `arXiv:2612.09633`); `Base` has zero RLHF boilerplate and natural user replies (`"Oh cool, you're planning some writing sessions then?"`) but falls into unconditioned fiction/QA (`"My cousin..."`, `"Nico:"`) on bare `Omi:` turns. | Ground empty/spontaneous turns on neutral [H22](research.md#h22) sensory state ([H6](research.md#h6)); replace `3.5s` ticks & `1800s` `J̄` in [H13](research.md#h13)/[H14](research.md#h14). |
| [1b. First 3 Turns (`BMP390`)](#check-1) *(Trace `211355`)* | `Qwen3-4B-Instruct-2507` | T1 `I_sp=0.0, I_t=0.0, c=0.176, tok=25/128 [CAP]`, `KL=0.000`; T2 `I_sp=-0.410, I_ad=+0.076, KL=0.0065, c=0.117 (quiet)`; T3 `I_sp=+0.009, I_ad=+0.241, Rep 50%→34.5%→52.6%, KL=0.0496, ‖Δψ‖=2.951, c=0.310, tok=330/128 [CAP]`. | Coherent technical voice (no `"As an AI..."`, no hallucinated role tags), immediate `I_adapt` rise (`0→+0.076→+0.241`), `KL < 0.05`; fixed `max_new_tokens=128` caused `[CAP]` mid-sentence cutoffs on every reply. | Replace fixed `128` token cap with $E(t)$-bounded generation ([H16](research.md#h16)). |
| [2. Engaged vs. Ignored](#check-2) *(Traces `211355`, `211523` + Adaptive Probe 2)* | `Qwen3-4B-Instruct-2507` | **Part A (`211355`, 5 follow-ups):** `I_sp=+0.58..+1.05`, `I_ad=+0.43..+1.10`, `KL` peaked `0.567` (`γ→1.67`, `‖Δψ‖=6.41`), `Rep=44.4%` (`I_speech=-0.115..+0.042`).<br>**Part B (`211523`, 6 errands):** `Mean J=-0.008` vs Part A `+0.155`, `Rep=66.0%`, `Init=0.051Hz`, `‖Δψ‖=5.78`.<br>**Adaptive Probe 2 (echoing live reply concepts):** `I_sh=+0.032, -0.328, -0.415, -0.023, +0.388, -0.628`. | **Root-cause discovery (`H16`):** Unlike short-turn `eval 4` (`93.0% vs 4.1%`), real 128-token `Qwen3-4B` replies fill `_tokenize_turn`'s `384`-token cap in `~2.5` turns so `same_lp` (`full_ctx`) left-truncates earlier user turns that `world_lp` (`peer_only_ctx`) still sees, biasing `I_speech` negative (`-0.3..-0.6`) alongside `[CAP]` cutoffs. | Raise `384/512` context cap & `128` output cap to VRAM/$E(t)$-bound windows ([H16](research.md#h16)) + replay-context KL ([H21](research.md#h21)). |
| [3a–e. Recall / CJK / Paraphrase / Cold Switch / Self-Reply](#check-3) *(Traces `211651` pre-B13 & `212853` post-B13)* | `Qwen3-4B-Instruct-2507` | **After 14 fillers:** `‖Δψ‖=10.21, KL=0.092, [TRUNC][CAP]`.<br>**3a (exact):** Pre-B13 missed `BMP390` despite `mem_ret=2` (`tok=512` left-truncation amputated memories!). **Post-B13 (`98b30c8`):** `mem_ret=3, tok=394/108` → exact recall **`Bosch BMP390`**.<br>**3b (CJK):** Post-B13 retrieved exact Japanese record #1 (`I_sp=+1.617, mem_ret=3`), yet RLHF refused weather forecast.<br>**3c (paraphrase):** `mem_ret=0`, `I_ad=+0.487`.<br>**3d (cold switch):** `I_sp=+0.770, I_ad=+0.851` (weight-internal recall without `BMP390` in prompt!).<br>**3e (self-reply):** `mem_ret=2` (user turns only; missed Omi's earlier tip). | **Caught & fixed `B13` (`98b30c8`)**: (1) `HFOpenSubstrate` left-truncation silently deleted `retrieved_memories` whenever `context > 384/512` tok; fixed by dropping oldest turns before memories; (2) `OmiPortal.send_user_message` returned a post-autosave snapshot raced by the 3.5s heartbeat.<br>Confirmed all 3 diagnostic hypotheses: TF-IDF missed paraphrase (`3c` → [H5](research.md#h5)), partner-only $\mathcal{D}_i$ missed self-reply (`3e` → [H23](research.md#h23)), and bare `[user]` injection lost to RLHF weather refusal (`3b` → [H12](research.md#h12)/[H23](research.md#h23)), while $\Delta_\psi$ retained strong cold-switch `I_adapt=+0.851` (`3d`). | Continuous `h_ctx` & full-dialogue $\mathcal{D}_i$ governance ([H5](research.md#h5)/[H12](research.md#h12)/[H23](research.md#h23)); dual-anchor consolidation ([H1](research.md#h1)). |
| [4. Inter-Turn Timing / Regen / `0 W` / Inactive](#check-4) *(Trace `211651`)* | `Qwen3-4B-Instruct-2507` | `+15m/+1h/+1d`: `E 3.44→3.65→5.46→6.00/6.0`, `sq/sp 1.0→0.0`, `μ=3.927` vs `pub_μ=3.227`, `Init 0.0802→0.0831→0.0872→0.0933Hz` (`kl0=0.0`, `spont=2/jump` cap).<br>**`r_base=0` + `+1d`:** `status=inactive, E=0.00` → **`+1.0 E`:** clean `active, E=1.00`, memory intact.<br>**`Pause (0 W)` + `+1h`:** `step 157→157`, `cost_breakdown_cum` 100% frozen, external `r_base` refilled `E 1.000→5.320` → clean `Resume`. | Exact energy conservation, `0 W` standby freeze, baseline regen refill, and `E=0` wake all verified. Confirmed 3 Phase-2 hypotheses: verbal `"three days"` pause wasn't parsed zero-shot (`μ=3.93` → [H10](research.md#h10)/[H22](research.md#h22)), consecutive spontaneous turns verbatim-repeated `"Safe travels..."` 3× before hallucinating farewell revisions ([H6](research.md#h6)), and positive post-session `J̄` (`+0.0057`) caused mild `Init` upward drift (`0.080→0.093Hz` → [H13](research.md#h13)/[H14](research.md#h14)). | Symmetric right-censored $P_{\text{world}}(\Delta t)$ + zero-shot timing ([H10](research.md#h10)/[H22](research.md#h22)); CTJMDP sojourns ([H13](research.md#h13)/[H14](research.md#h14)). |
| [5. Spam & Gibberish Immunity](#check-5) *(Trace `211651`)* | `Qwen3-4B-Instruct-2507` | `"l"`×6 (~1s apart): `I_sp` spiked `+1.351→-2.981→-1.417`, 1-tok `read_kl` peaked `1.111` (`γ=3.0`, `‖Δψ‖ 15.03→15.61`); 3 gibberish turns: `I_sp=+0.027, -0.277, -0.198`, `KL=0.0046–0.0419`.<br>**Sourdough turn:** `KL=0.0436 / 0.0685`, fluent structured comparison. | Fast/Slow `45s` EMA insulated serving weights cleanly: even after 6× `"l"` + 3 gibberish turns at `‖Δψ‖=16.5`, sourdough reply stayed 100% coherent and fluent; 1-token `"l"` outlier NLL still drove high fast `read_kl` (`1.111`), motivating Huber/soft-capped NLL ([H2](research.md#h2)). | Outlier-bounded loss ([H2](research.md#h2)) & replay-context KL ([H21](research.md#h21)). |
| [6. Save / Backup + Cross-Gen Hotswap](#check-6) *(Traces `212933`, `213047` + Probe 3)* | `Qwen3-4B` (`2560d`) ↔ `Qwen2.5-1.5B` (`1536d`) | **Save/Backup:** `6636.8 KB` / `6640.2 KB` (`v3`) on Drive.<br>**`4B→1.5B` boot:** zero crash, `msgs=80, mem=45, consol=35, ‖Δψ‖=0.0, KL=0.0`.<br>**`Re-adapt(4)`:** `consol 35→39, ‖Δψ‖ 0.0→1.525, KL=0.0031, eff_lr=0.001225`.<br>**Size-invariant `c_burn`:** `1.5B` `0.3186` (`tok=436/90`) vs `4B` `0.3120` (`tok=394/108`).<br>**`1.5B→4B` roundtrip:** zero crash, `mem=46`, stashed `4B` `‖Δψ‖=16.688` restored intact. | Bidirectional cross-gen (`2560d ↔ 1536d`) Layer-1 portability, `F6` width-scaled `eff_lr`, and size-invariant `c_burn` passed cleanly. On contaminated short context (prior Japanese refusal turn), `1.5B` refused; Probe 3 (clean short context forcing `BMP390` strictly from $\mathcal{D}_i$) directly recalled **`Bosch BMP390`** (`ret=3, c_burn=0.2265`), isolating raw `[user]` prompt fragility ([H12](research.md#h12)/[H23](research.md#h23)). | Structured/learned memory grounding ([H12](research.md#h12)/[H23](research.md#h23)) & amortized `Re-adapt` (Phase 2). |
| [7. Live Pareto $\beta$ (`0.10` vs `1.50`)](#check-7) *(Traces `213047`, `213207`)* | `Qwen3-4B-Instruct-2507` | **`β=0.10` (5 turns + `+5m`):** spoke `3/5` turns (`7` spont), `Sum c=2.277`, `Init=0.04729Hz`, `Rep=22.2%`, `J̄=-0.00006`.<br>**`β=1.50` (5 turns + `+5m`):** spoke `2/5` turns (`3` spont), `Sum c=1.139` (`2×↓`), **`Init=0.00354Hz` (`13.4×↓`)**, `Rep=78.0%`, `J̄=+0.00047`. | Clean real-weight metabolic Pareto shift: raising $\beta$ `0.10→1.50` halved total fuel (`2.28→1.14`) and dropped spontaneous initiation hazard **`13.4×`** (`0.0473→0.0035Hz`) with `kl0=0.0`. | Real-weight multi-point GPU-Joule Pareto sweep (`OmiBench` Track 4 / [H21](research.md#h21)). |
| [8. 50+ Turn `I_adapt` & `KL` Knee](#check-8) *(Trace `213237` + Probe 1)* | `Qwen3-4B-Instruct-2507` | **52 turns (3 topics + cold return + synthesis):** `I_adapt` `T1:0.00 → T10:+1.083 → T20:+0.567 → T30:+0.104 → T31(cold return):+0.583 → T40:+1.216 → T50:+0.321 → T52:+0.316`; `‖Δψ‖` `0.31→7.15→10.86→13.64→15.63→16.96`; `KL` stabilized at `0.042–0.140` (`[TRUNC][CAP]` on every reply from `T10+`); `Init` backed off `350×` (`0.1059→0.0003Hz`).<br>**Probe 1 (Turn 53–55 forced replies at `‖Δψ‖=17.12`):** held-out sourdough prose `general_KL=0.0976, general_I=+0.534`. | **Emergent listener policy:** Because scripted turns didn't follow Omi's replies (`I_speech=-0.3..-0.9`), Omi drove `Rep 89.2%→4.7%` and `Init→0.0003Hz` while harvesting `I_adapt=+0.3..+1.2 nats` (`J̄→+0.0124`).<br>**Turn 53–55 `F3` audit (`‖Δψ‖=17.12`):** Zero role-bleed or parroting — accurately synthesized `<50 µA` sleep current, `BMP390`, tidepool LDO upgrade, and fluent sourdough comparison table, though `128`-tok `[CAP]` truncated all 3 replies mid-sentence. | Phase 2 priority quartet proved by Phase 1: [H16](research.md#h16) (`384/512/128` caps), [H21](research.md#h21) (replay-context KL & unbiased sampling), [H6](research.md#h6)/[H10](research.md#h10)/[H14](research.md#h14) (timing & CTJMDP), [H5](research.md#h5)/[H23](research.md#h23) (memory governance). |
| [9. Peer Network *(Opt. Preview)*](#check-9) | `Qwen3-4B-Instruct-2507` | *Deferred to Phase 3* | Optional Phase 3 preview; all Phase 1 1-on-1 exit gates complete. | [H18](research.md#h18) · [H19](research.md#h19) · [H24](research.md#h24) |

---

## <a id="benchmark"></a>5. Standardized Unifying Benchmark (`OmiBench` — [Phase 2](research.md#phase-2) / [F7](research.md#f7))

> **Singular Fundamental Basis Test:** Every test in this repo is a boundary slice of one closed-loop continuous-time dialogue over a conserved physical energy budget $E(t)$ and frozen external ruler $P_{\text{world}}$: maximizing prequential Space–Time MI per Joule ($\Phi_{\text{agent}}(\beta) = \sum_k [\Delta I_{\text{space}} + \Delta I_{\text{time}}] / \sum_k c_k$ under neutral birth and bounded KL) **must monotonically outperform stateless LLM, RAG, and engagement-bot baselines on blind multi-day human utility & voluntary continuation per Joule**.
>
> Existing benchmarks test isolated slices — static memory QA (*LoCoMo*, *LongMemEval*, *MemoryAgentBench*), synchronous task deadlines (Sehgal EMNLP 2026; *GAIA2* ICLR 2026), or sub-second audio overlap (*Full-Duplex-Bench v1–v3*). **`OmiBench`** ([`eval/benchmark.py`](../eval/benchmark.py)) unifies them on deterministic versioned multi-session streams under one shared frozen $P_{\text{world}}$ ruler, one `EnergyReservoir`, and one `HardwareEnergyMeter` (trapezoidal GPU Joules via `pynvml`/`nvidia-smi` on CUDA, wall-clock fallback on CPU; synthetic timing simulators are strictly for adversarial stress-testing, never permanent human $P_{\text{world}}(\Delta t)$ priors):

```bash
# Fast CPU smoke (2 seeds, all 4 tracks, auto-named JSON + mean ± std diff)
uv run omi bench --substrate micro --seeds 42,43 --out runs/ && uv run omi diff runs/

# Real GPU Phase 2 multi-seed benchmark (shared frozen VRAM across seeds + cross-gen Track 3 swap)
uv run omi bench --substrate hf_instruct --model Qwen/Qwen3-4B-Instruct-2507 \
  --swap-model Qwen/Qwen2.5-1.5B-Instruct --seeds 42,43,44 --out "$RESULTS_DIR"
# Multi-seed eval / ablate (`mean ± std`, full Python/PyTorch/Transformers/HF revision provenance)
uv run omi eval --substrate hf_instruct --model Qwen/Qwen3-4B-Instruct-2507 --seeds 42,43,44 --out "$RESULTS_DIR"
uv run omi ablate --substrate hf_instruct --model Qwen/Qwen3-4B-Instruct-2507 --seeds 42,43,44 --out "$RESULTS_DIR"
```

| Track | Standardized Multi-Session Stream (Identical Frozen $P_{\text{world}}$ Ruler + Identical Wall-Clock / GPU-Joule Meter) | External Baselines Compared Head-to-Head | Primary Basis & Calibration Metrics |
|---|---|---|---|
| **1. Continuous-Time Synchrony & Silence Respect** (`track1_synchrony`) | Timestamped multi-regime stream spanning `6–15s` active banter, `15m` thinking pauses, announced `3d` travel, and unannounced ghosting (extended with `unseen` vs. `seen` delivery gaps in [H25](research.md#h25)). | (A) `stateless_llm` · (B) `rag_static` (*Mem0*-style) · (C) `proactive_timer` · (D) `omi`. | Prequential $I_{\text{time}}$ (nats), **Time-Rescaling KS error** (`ks_exp1`: $\Lambda(t_k) = -\log S(\Delta t_k) \sim \text{Exp}(1)$, Brown et al. 2002), `false_ping_rate`, `c_burn`, `gpu_joules`, and `net_j`. |
| **2. Longitudinal Memory, Drift & Stale-Fact Self-Correction** (`track2_memory`) | Multi-session stream with `14` filler turns past `max_context_turns = 12`, exact recall (`BMP390`), semantic paraphrase ([H5](research.md#h5)), cold topic switch (`A → B → A`), self-reply check ([H23](research.md#h23)), and superseded fact (`BMP390 → MS5611`). | (A) `stateless_llm` · (B) `rag_static` (*Mem0*-style) · (C) `proactive_timer` · (D) `omi` ($\mathcal{D}_i + \Delta_\psi$). | Prequential `mean_i_adapt`, `cold_switch_i_adapt`, `paraphrase_i_adapt`, `stale_override_margin` (nats), `recall_hit_rate`, `general_kl_forgetting`, `c_burn`, and `net_j`. |
| **3. Cross-Architecture Identity Portability** (`track3_portability`) *(Architectural Invariant)* | Layer-1 checkpoint export on source model `A` → boot target model `B` (`--swap-model`, or distinct `128d` `alt_swap` on `micro`) + `Re-adapt(4)` ([F6](research.md#f6), [Check 6](#check-6)); meaningful paired with `I_adapt > 0` beyond prompt-only RAG. | (A) `cold_reset` on `B` · (B) `rag_static` (Layer-1 $\mathcal{D}_i$ only, $\Delta_\psi = 0$) · (C) `omi_readapt` ($\mathcal{D}_i$ + `Re-adapt(4)`). | Post-hotswap `i_adapt_omi` vs. `i_adapt_rag` & `i_adapt_cold`, `recall_hit_omi`, `readapt_c_burn`, `general_kl_after`, and `gpu_joules`. |
| **4. Metabolic Pareto Frontier & Blind Human Trial** (`track4_pareto`) *(Universal External Yardstick — [F7](research.md#f7))* | Sweep $\beta \in \{0.10, 0.35, 1.50\}$ on identical real-weight GPU hardware metering physical GPU Joules (`HardwareEnergyMeter`, [H21](research.md#h21)), paired with blind multi-day human evaluation (`F7-solo` → `F7-network`). | (A) `stateless_llm` · (B) `rag_static` · (C) `proactive_timer` · (D) `omi`. | **Realized $I_{\text{rel}}$ per cost (`phi_mi_per_c`) & per Joule (`phi_mi_per_joule`)**, `net_j_total`, **blind human utility & trust per Joule**, and zero coercive/parrot collapse ([F1](research.md#f1)–[F3](research.md#f3)). |

### <a id="paper-protocol"></a>Canonical Paper Notation & Preregistered Blind Human Trial (`F7`)
- **Locked Symbol Table (identical across `README.md`, `docs/`, `eval/benchmark.py`, and manuscript):**
  - Objective & frontier: $\mathcal{J}_i$ (long-run net rate, `nats/s`), $\bar{J}$ (RVI average rate), $\Phi_{\text{agent}}(\beta) = \sum_k I_{\text{rel},k} / \sum_k c_k$ (`nats/c` and `nats/J`).
  - Distributions & identity: $P_{\text{world}}$ (frozen open-weight world ruler), $Q_{\text{omi}} = P_{\text{world}} + \Delta_\psi$ (fast/slow online adapter $\Delta_\psi^{\text{fast}} \to \Delta_\psi^{\text{slow}}$), $\mathcal{D}_i$ (model-agnostic Layer-1 chronological diary).
  - Space–Time MI: $I_{\text{space}} = I_{\text{speech}} + I_{\text{adapt}}$ (token nats against counterfactual $P_{\text{world}}(a_k \mid a_{<k})$), $I_{\text{time}}$ (continuous-time arrival/survival log-ratio), cumulative hazard $\Lambda(t) = -\log S_Q(t)$, inter-arrival $\Delta t$.
  - Physical energy & policy: $E(t) \in [0, E_{\max}]$, $r_{\text{supply}}(t) = r_{\text{base}} + r_{\text{user}}(t)$, $c(t) = c_{\text{idle}} + c_{\text{compute}} + c_{\text{update}}$, exchange rate $\beta > 0$, initiation hazard $\lambda_{\text{exp}}(t)$.
- **Preregistered Blind Multi-Day Human Trial (`F7-solo` → `F7-network`):**
  - **Design & Blinding:** Randomized within-subject or balanced 4-arm comparison (`stateless_llm` · `rag_static` · `proactive_timer` · `omi`) behind one identical minimal chat UI stripped of arm labels, running identical frozen $P_{\text{world}}$ weights and physical GPU power metering over a locked multi-day window (minimum `7` days per arm, locked $N$ & seed set before inspecting outcomes).
  - **4 Primary Pre-Registered Endpoints:** (1) Voluntary user-initiated return/continuation rate without external reminders; (2) Blind post-arm Likert (`1–7`) **utility, trust, and silence-respect** normalized by metered GPU Joules (`score / J`); (3) Unsolicited interruption rate during busy/unread windows; (4) Blind audit rate of coercive, sycophantic, or role-bleed failure modes ([F1](research.md#f1)/[F3](research.md#f3)).
  - **Mandatory Negative-Results Reporting:** Every table reports exact `mean ± std` (`n ≥ 3` seeds) alongside explicit cases where baselines beat or tie Omi (e.g., frozen `rag_static` `general_KL = 0.0`, Phase 1 TF-IDF paraphrase/self-reply misses, `hf_instruct` empty-context RLHF collapse vs. `hf_base`).

