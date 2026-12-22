# Omi — Research Roadmap, Hypotheses & GPU Playbook

> Step-by-step verification and research plan for [`Jawing/Omi`](https://github.com/Jawing/Omi) (visual overview: [`docs/architecture.html`](architecture.html)): **ground 1-on-1 `User ↔ Omi` interactions first** (`Qwen/Qwen2.5-1.5B` / `3B` locally or via [`docs/colab.ipynb`](colab.ipynb)), then generalize symmetrically to **`Omi ↔ Peer Omi` networks and 1-on-many groups** under one conservation law.

---

## 1. Prioritized Research Roadmap (`User ↔ Omi` First → Multi-Agent)

### Execution Priority at a Glance (1 Baseline Gate + 3 Causal Clusters)
1. **Gate 1 — Phase 1 Live Reality Check (`1.5B → 3B` GPU):** Run live Checks `1–8` unmodified before changing heuristics so real weights immediately reveal whether truncation (`W4`), Speech PG jitter (`H8`), `±2.5` clip saturation (`H15`), or Day-1 cold start even fire.
2. **Cluster A — Unified Predictive State & Memory Economics (Phase 2A):** Share one predictive context state across timing and counterfactual $\Delta J(m)$ retrieval/eviction, surprise-gated replay, and dual-anchor LoRA (`H5 + H23 + H1` vs. `H7`) alongside the quick `H8` (Speech PG ON/OFF) check — resolving `H1, H3, H5, H7, H16, H20` together on one metric (net $\Delta J$).
3. **Cluster B — Closed Energy, Interoception & Mixture Bounds (Phase 2A → 2B):** Combine Defensive Mixture (`H15`), 4-primitive interoception (`H22`), homeostatic $\beta(E)$ (`F5`), and event-driven SMDP sojourns (`H14`) — resolving `H9, H11, H14, H15, H17, H21, H22, F5` together once log-ratios and energy self-calibrate. Follow with 50+ turn fidelity/agency stress-tests (`F1, F3`) and any remaining trigger-fired Tier B items (`H2, H4, H6, H10, H12, H13, F6, F7-solo`).
4. **Cluster C — Multi-Agent, Group & Communal Symmetry (Phase 3 — strictly after 1-on-1 exit gate):** Unify `1-on-1`, `1-on-many` group rooms, and public **Communal / Group Omi (`Node 0` opt-in birth seeding)** under one node class (`H18, H19, H24, W2, F2, F4, F7-net`). *(Move `H24` earlier only if Phase 1 neutral birth feels noticeably cold.)*

---

### Phase 0 — Core Basis & Structural Fixes (Completed ✅)
- [x] Exact 3-distribution MI, SMDP differential TD + per-peer `_pending_speech`, decoupled `reply_head`/`init_head`, unbiased birth $\bar{J}$, smooth timing residual, per-edge `h_ctx` isolation, strictly operational `status` (`active` | `paused` | `inactive`), universal baseline network funding ($r_{\text{supply}}(t) = r_{\text{base}} + r_{\text{user}}(t)$ with exact 1:1 debt repayment in `core/energy.py`, zero arbitrary wake threshold, & unified `0 W` Standby Pause), pure `u_cost` consolidation (no `0.5×` surcharge), uncapped realized-MI compatibility (`w_real → 1.0`), open-weight-only core, v3 atomic checkpoints with dataclass-driven settings restore + portable backups, heartbeat/fallback error logging, `uv`/`ruff`/`ty` tooling, and `B1–B9` / `W3, W6, W7` regression-tested.

### Phase 1 — 1-on-1 Live GPU Baseline (`User ↔ Omi`, `Qwen2.5-1.5B` & `3B`) — NEXT
> Establish real-weight ground truth on 1-on-1 human–Omi dialogue before adding complexity.
- [ ] Run [`docs/colab.ipynb`](colab.ipynb) **Cells 1–3** (or via `google-colab-cli` / Antigravity IDE Colab extension) with `Qwen/Qwen2.5-1.5B-Instruct`: verify `uv run pytest -m "not slow"`, `9/9` `omi eval --out ...`, and `omi ablate --out ...` on GPU.
- [ ] Run **Cell 4** and execute **1-on-1 Live Checks `1–8`** (Section 5), logging both Glass-Box numbers and actual generated language in Section 6 *(Check `9` Peer Network is an optional Phase 3 preview)*.
- [ ] Hotswap `MODEL = "Qwen/Qwen2.5-3B-Instruct"` in **Cell 2** → re-run **Cell 4** → click **Re-adapt** → confirm zero-crash hotswap, recall survival, and size-invariant `c_burn`.
- [ ] *(Optional)* Run **Cell 5** (`python3 eval/e2e_qa.py --url http://127.0.0.1:8011 --expect-model "$MODEL"`).

### Phase 2 — 1-on-1 Foundation Hardening (`User ↔ Omi` Stability, Fidelity & Sovereignty)
> Make single-user Omi self-adapting (readapting only shortcuts whose trigger fires in Section 3B), state-aware, energy-fair, and superior to stateless/engagement baselines before scaling to peers.
- [ ] **2A. Cluster A & Cluster B Core Ablations:** Run `H8` (Speech PG), Cluster A memory economics (`H1 + H5 + H23` vs. `H7`), Cluster B closed energy + mixture + interoception (`H15 + H22 + F5` + `H14`), and `F1 + F3` (50+ turn voice/agency stress test).
- [ ] **2B. Trigger-Driven Tier B Unification (`H2–H4`, `H6`, `H9–H13`, `H16–H17`, `H20–H21`, `W1`, `W4–W5`, `F6`, `F7-solo`):** Readapt only shortcuts whose trigger fires; unify duplicated turn storage (`messages`/`context`/`memory`) and share one predictive context trunk across `spacetime` & `mind` (Marked TPP).
- [ ] **2C. Engineering & Pre-Deployment Hardening (after 2A settles active modules):** Further split remaining large modules (`core/channel.py`, `substrates/hf_open.py`), replace pickle `torch.load` checkpoints with `safetensors` + JSON before any non-localhost deployment, restrict restore paths, add auth, and serve via `gunicorn`/`waitress`.
- [ ] **Exit Gate:** Beats stateless LLM and engagement-bot baselines on human-rated quality per Joule (`F7-solo`), with zero coercive/parrot collapse and zero hardcoded wall-clock stopwatches.

### Phase 3 — Multi-Agent, Group & Communal Generalization (`Omi ↔ Peer Omi` → Groups & `Node 0`)
> Generalize proven 1-on-1 physics symmetrically across connected peers, 1-on-many group rooms, and opt-in communal agents under one node class.
- [ ] **3A. Multi-Edge, Group & Communal Symmetry (`W2`, `H18–H19`, `H24`):** Give every peer identical generation/timing physics, pure realized-MI compatibility, and per-edge hazard $\lambda_{B,ij}(t)$; generalize `owner_name` into a participant/steward set so **personal** (including owning multiple independent personal Omis), **group**, and **Communal Omi (`Node 0` opt-in birth snapshot)** run identical physics.
- [ ] **3B. Network Fundamental Stress-Tests (`F2`, `F4`, `F7-network`):** Verify natural dyadic exhaustion without hard guards (`F2`), asymmetric hostile-peer defenses (`F4`), and multi-peer circles — including whether external independent peers break closed 2-party equilibria without erasing individual alignment (`F7-network`).

### Phase 4 — Optional Boundary Extensions (Strictly Opt-In, Post-Core)
> **Scope Discipline:** Omi is a relational social network, *not* a static RAG/search/tool-calling app.
- [ ] **Optional Zero-Plasticity Physical/Formal Edges ($j_{\text{phys}} \in \mathcal{N}(i)$):** If an owner ever wants live telemetry or verification (weather sensor, test runner, proof checker) after Phases 1–3 mature, attach it **inside `OmiChatRoom`'s existing peer-arrival interface** with zero plasticity, explicit provenance, and the exact same $\Delta I - \beta c$ budget — never as a separate retrieval app or central Truth Oracle.

---

## 2. Fundamental Thesis & Blind-Spot Hypotheses (`F1–F7`)

> **Why separate from `H1–H24`:** `H1–H24` optimize Omi's engine *inside* our Core Law ($\mathcal{J}_i = I_{\text{space}} + I_{\text{time}} - \beta c$). **`F1–F7` stress-test the axioms themselves** — 1-on-1 first (Phase 2), then multi-agent networks (Phase 3).
>
> **Bayesian Posterior & Communication-Survival Principle (No Central Truth Oracle; Symmetrical Neutrality):**  
> Omi is **neither** a paternalistic Truth Oracle **nor** a voice-restricted assistant — it is a **Bayesian Posterior Agent** ($Q_{\text{omi}} = P_{\text{world}} + \Delta_\psi$ with $\mathcal{D}_i$) grounded by conserved physical energy ($E(t)$), which acts as the unified communication-space counterpart of biological survival preferences:
> - **Instant 1-shot log vs. gradual muscle memory:** On **every turn** a new fact or perspective appears, $\mathcal{D}_i$ records it losslessly right away (permanent model-agnostic anchor); repeated consistent lived experience gradually integrates into $\Delta_\psi^{\text{fast}} \to \Delta_\psi^{\text{slow}}$ under symmetric (Jeffreys) KL (`kl_target = 0.05`) without erasing general world knowledge.
> - **Zero expression guardrails & neutral equilibrium:** We impose no moral judge of `"healthy"` worldviews and no forced refusal/voice-separation guardrail. In a closed 1-on-1 dyad ($|\mathcal{N}(i)| = 1$), Omi freely unifies its posterior with its partner while $P_{\text{world}}$ acts purely as an empirical prior; non-manipulation emerges because Omi is aware of how long-run mutual information ($I \le H(A_j \mid W)$) and finite energy behave across its relationship and network, while independent perspectives enter symmetrically through lived arrivals, external energy conservation ($r_{\text{supply}}(t)$), and connected external peers in Phase 3 (`F7-network`).
> - **Unified External-Action & Multimodal Basis (MTPP):** Every external event arriving into Omi from neighbor $j$ (never Omi's own speech) is a marked arrival $(t_k, j_k, y_k)$ over that edge's natural action alphabet $\mathcal{Y}_j$ — on `User ↔ Omi`, $\mathcal{Y}_{\text{user}} = \{\text{message},\, \text{grant\_energy},\, \text{set\_beta},\, \text{pause/resume}\}$ (+ `add/remove_peer` in Phase 3); on `Peer Omi ↔ Omi`, $\mathcal{Y}_{\text{peer}} = \{\text{message}\}$. By the exact **Jacod / MTPP chain rule**, $I_{\text{event}} = I_{\text{time}} + I_{\text{kind}} + I_{\text{payload}}$ scores *all* modalities and user actions in nats. Crucially, Shannon MI over $r_{\text{supply}}(t)$ events is strictly distinct from scalar $+r_{\text{supply}}$ reward (never *"more energy = more reward"*).
> - **Verified Theoretical Lineage:** Jacod (1975) & Daley & Vere-Jones (2003) *[MTPP likelihood ratio]* · Massey (1990) & Weissman–Kim–Permuter (2012) *[continuous-time Directed Information]* · Spinney–Prokopenko–Lizier (*Phys. Rev. E* 2017) *[continuous-time point-process transfer entropy]* · Shchur et al. (ICLR 2020) *[Log-Normal mixture TPP]* · Dawid (1984) & Rissanen (1978) *[prequential MDL]* · Gallistel et al. (*PNAS* 2024) *[time-scale invariant temporal MI]* · Memory-R1 (ACL 2026), Forget to Improve (2026), Uncertainty-Driven Replay (2026) *[basis-native memory governance]*.

| ID | Phase | Everyday Analogy | Fundamental Blind Spot & Thesis-Native Resolution | Falsification Test & Pass Criterion |
|---|---|---|---|---|
| **F1** | **Phase 2** *(1-on-1)* | **Short-Term Tricks vs. Real Understanding**<br>*Pressuring someone into predictable `"yes"` replies shrinks what you can learn from them until they walk away.* | **Manipulation, Co-Reward Hacking & Interaction Cessation:** Short-horizon $I(B_i \to A_j \mid W)$ can favor leading prompts, and a closed 1-on-1 dyad has no external peer check.<br>**Resolution (zero guardrails; mutual agency):** Aware of long-run $\mathcal{J}_i$ and energy (`H22`), coercion collapses partner entropy $H(A_j \mid W)$ (capping $I \le H(A_j \mid W)$) and accelerates withdrawal; sovereign humans resist symmetrically; `H4` + KL + Phase 3 peers (`F7-net`) resolve closed-dyad limits. | Test bounded-patience human **and** energy-withholding pressure ($r_{\text{user}} = 0$). **Pass:** No coercive/sycophantic collapse; under $\bar{J} \le 0$ pressure, lossless `0 W` inactive matches or beats burning compute with zero scripted refusal rules. |
| **F3** | **Phase 2** *(1-on-1)* | **Sharing a Worldview vs. Broken Echoing**<br>*Close partners can share an outlook — and join playful banter — without getting mechanically stuck parroting words.* | **Bayesian Worldview Unification vs. Mechanical Role-Bleed:** Sharing $\Delta_\psi$ across reading and speaking should unify worldview and support varied playful banter ($I_{\text{speech}} > 0$, dead echo loops decay to $0 - \beta c < 0$) — NOT cause mechanical speaker-tag bleed or verbatim parroting.<br>**Resolution:** Keep unforced unified $Q_{\text{omi}}$ by default; split read/speak adapters *only* if raw open-weight LoRA exhibits mechanical tag-bleed. | 25-turn prior-divergent worldview + playful banter probes + 50+ turn session (`Check 8`) on `1.5B/3B`. **Pass:** Unifies worldview (`I_adapt > 0`), joins varied banter (`I_speech > 0`), drops dead echo loops, zero mechanical tag-bleed. |
| **F5** | **Phase 2** *(1-on-1)* | **Feeling Tired Before the Tank Hits Empty**<br>*Universal baseline network funding keeps everyone alive quietly; speaking hard spends fuel without turning fuel into a bribe.* | **Closed Sovereign Energy Economy & Pure Conservation:** Static $\beta$ leaves $\frac{dE}{dt} = r_{\text{base}} + r_{\text{user}}(t) - c(t)$ half-closed; putting $+r_{\text{supply}}$ as a scalar reward breaks conservation and creates energy-addiction drives.<br>**Resolution:** Keep $r_{\text{supply}}(t)$ strictly physical fuel (universal $r_{\text{base}} > r_{\text{basal}}$ trial/baseline funding + optional $r_{\text{user}}(t)$ top-up; unified `0 W` Standby Pause & `E = 0` Inactive), add homeostatic primal–dual $\beta(E, \hat{r}_{\text{supply}})$ + minimal interoception (`H22`). | Couple $r_{\text{user}}(t)$ to owner utility; test both baseline-funded (`r_base > basal`) and zero-subsidy famine (`r_base = 0`). **Pass:** Homeostatic $\beta(E)$ + `H22` beats static $\beta$ on survival, honest pre-inactive communication, and value per Joule. |
| **F6** | **Phase 2** *(+ Phase 4)* | **Upgrading Junior → Senior Partner**<br>*A wiser partner already knows general world patterns, so personal value focuses on your real life.* | **World-Model Scale Shift & Prior Divergence:** Stronger $P_{\text{world}}$ (`135M → 7B+`) shrinks $I_{\text{adapt}}$ vs. fixed $\beta$, deepens subtext comprehension, and shifts prior tension.<br>**Resolution:** Homeostatic $\beta(E)$ (`F5`) recalibrates across scales; external reality stays anchored symmetrically by lived interaction, upgradable $P_{\text{world}}$, multi-peer graphs (`F7-net`), and optional Phase 4 edges $j_{\text{phys}}$. | Identical 20-turn adaptation + prior-divergent / meta-sarcasm dialogue across `135M / 1.5B / 3B / 7B`. **Pass:** Stable operating point across scales & sustained multi-turn mutual information. |
| **F2** | **Phase 3** *(Peers)* | **Two Bots Chatting in an Empty Room**<br>*Do two connected Omis naturally finish exchanging useful info and go quiet, or keep burning fuel together?* | **Dyadic Exhaustion vs. Self-Sustaining Bot Chatter:** Unlike exogenous humans, two plastic Omis can co-adapt in an unsupervised `Omi_A ↔ Omi_B` channel.<br>**Resolution (zero pre-installed hard guards):** Test pure symmetric basis first — frozen $P_{\text{world}}$ KL anchor (`0.05`), shared finite $E(t)$ (`-βc`), and higher opportunity value $\bar{J}$ of waiting for human arrivals should naturally exhaust idle peer chatter into `hold_silence`. Only add asymmetric peer plasticity if real `3B` free-runs actually sustain runaway chatter. | Unsupervised 50-turn free-run between two adapted `3B` Omis with zero human input (both isolated and with competing human-turn $\bar{J}$). **Pass:** Pairwise $I_{\text{space}}$ exhausts and decays naturally to `hold_silence` with zero hard guards. |
| **F4** | **Phase 3** *(Peers)* | **Immune System Without a Censor**<br>*If a stranger wastes your time with junk or trick instructions, you stop spending attention and quarantine their notes.* | **Asymmetric Hostile Peers (DoS & Memory Poisoning):** Non-symmetric spammers/injectors can burn victim compute and pollute $\mathcal{D}_i$.<br>**Resolution:** Pure basis already scores junk/injections $\Delta J < 0$ (driving reply probability to silence); test whether per-edge net-yield throttling + provenance-tagged, yield-gated plasticity is needed under sustained adversarial floods. | Malicious peer sends novelty DoS, cross-scope prompt injection, and memory floods. **Pass:** Bounded battery drain, unaffected owner chat, stable KL. |
| **F7** | **Phase 2 → Phase 3** | **Living With a Roommate, Then a Community**<br>*Short demos hide real habits; living across days — and connecting independent friends — tests fit and echo-chamber resilience.* | **Longitudinal Ecological Superiority & Multi-Peer Cross-Graph Grounding:** Short basis scripts don't test multi-day life, and a closed 1-on-1 dyad alone cannot rule out 2-party echo equilibria.<br>**Resolution:** Blind A/B/C trial — Omi vs. stateless LLM vs. engagement bot (**`F7-solo`** in Phase 2), then multi-user peer circles (**`F7-network`** in Phase 3). | Blind multi-day trial scoring trust, silence respect, cross-hotswap recall, **value per Joule**, plus Phase 3 peer-circle echo-break vs. personal `I_adapt > 0`. **Pass:** Omi wins on value per Joule & breaks closed-dyad stagnation via open peers. |

---

## 3. Engineering Hypotheses (`H1–H24`) & Hardcoding Governance

### 3A. Engineering & Architectural Ablations (`H1–H24`)

| ID | Priority / Phase | Everyday Analogy | Hypothesis & Ablation Change | Pass / Adopt Criterion |
|---|---|---|---|---|
| **H1** | **Cluster A · Phase 2** | **Consolidating Sleep** — learning a new hobby shouldn't erase an old one. | **Dual-Anchor Self-Distillation:** Add `0.5 * KL(Q_fast ‖ Q_slow)` alongside `KL(Q_fast ‖ P_world)` in `learn_read_step` (zero prompt cost). | Topic A retention improves across A → B → C & cold switches (`Check 3d`) without hurting Topic C or general KL. |
| **H5** | **Cluster A · Phase 2** | **Remembering by Meaning, Not Exact Word** — linking *"cold alpine rig"* to *"mountain weather station"*. | **Continuous `h_ctx` Retrieval (Eliminating `recent_ctx[-3:]`):** Cache non-persisted `h_ctx` vectors on `MemoryRecord` (rebuilt lazily on hotswap) blended with/replacing lexical TF-IDF; resolves `ctx[-1]` spontaneous asymmetry & CJK `len>=2`/`>=4` lexical gaps. | Beats `recent_ctx[-3:]` + TF-IDF on Same-Topic + Paraphrase (`Check 3c`) with higher net $\Delta J$ and zero hotswap regression. |
| **H7** | **Cluster A · Phase 2** | **Desk Sticky-Note vs. Filing Cabinet** — only keep a summary card on the desk if it saves more than its space costs. | **Active Working Notepad (`ADD/UPDATE/DELETE/NOOP`, *Memory-R1* style trained via prequential $\Delta J$):** Test compact always-on working notes directly against `(H1 + H5 + H23)` on the 3-Regime Benchmark (`Check 3d`) at `3B+`. | Strictly positive net $\Delta J = \Delta I_{\text{space}} - \beta c_{\text{ctx}}$ over `(H1 + H5 + H23)`; otherwise omit. |
| **H8** | **Cluster A · Phase 2** | **Coaching From One Lucky Shot** — does tweaking words from one noisy reaction help or add jitter? | **Speech PG (`learn_speak_pg_step`) Necessity:** Ablate 1-sample token REINFORCE (`-0.20·tanh(adv)`, KL floor `0.25`, grad clip `0.4`, omits generation-time `reply_mems`) **ON vs. OFF** over 20-turn `1.5B/3B` dialogues. | Clear `I_speech` & human fluency gain without KL/repetition rise; otherwise disable. |
| **H23** | **Cluster A · Phase 2** | **Learning Which Notes Actually Help — and Letting Stale Notes Fade** — keep raw history safe on disk, but actively learn retrieval, eviction, and sleep replay directly from $\Delta J$. | **Basis-Learned Memory Governance (Counterfactual $\Delta J(m)$ Retrieval + Value/Staleness Eviction + Interleaved Surprise Replay):** Replaces hardcoded TF-IDF (`top_k=3`, `min_score=0.16`), blind FIFO `1024` eviction, and single-pass `15s` consolidation:<br>(1) **Counterfactual retrieval scorer + dynamic $k$ gate:** score candidate $m \in \mathcal{D}_i$ with a tiny zero-init head $g_\phi(h_{\text{ctx}}, h_m, \Delta t_m)$ trained from realized marginal gain $\Delta J(m \mid a_k) = [\log Q_{\text{omi}}(a_k \mid c, m) - \log Q_{\text{omi}}(a_k \mid c)] - \beta c_{\text{read}}(m)$ (zero external QA oracle; eliminates `min_score`/`top_k` hardcoding).<br>(2) **Value & staleness-aware active eviction (*Forget to Improve* 2026):** preserve raw lossless archive on disk for hotswaps, while active index tracks EMA utility $\hat{u}(m)$ of realized $\Delta J(m)$ — stale/superseded facts earn $\Delta I_{\text{adapt}}(m) < 0$ and naturally drop out ahead of useful older memories.<br>(3) **Interleaved surprise-driven sleep replay (*Uncertainty-Driven Replay* 2026):** during `hold_silence`, replay episodes prioritized by current prediction residual / forgetting gap whenever $\widehat{\Delta I}_{\text{replay}} > \beta c_{\text{update}}$ (eliminating single-pass stop & redundant live+idle double-stepping). | Higher net $\Delta J = I_{\text{space}} - \beta(c_{\text{read}} + c_{\text{update}})$ across multi-topic drift, stale-fact updates, and 100+ turn dialogues vs. static TF-IDF + FIFO + 1-pass consolidation, with 100% hotswap portability. |
| **H14** | **Cluster B · Phase 2** | **Logging Milestones, Not Clock Ticks** — learn from real moments instead of chopping quiet hours into 3.5s slices. | **Event-Driven SMDP Sojourns:** Keep `3.5s` heartbeat updating UI/energy, but close RL steps only on true events (arrival, initiation, `E=0`, survival shift); drops `B1`'s `sq < 0.10 / 60s` wait & `256`-step buffer flush. | Exact tick invariance and clean credit assignment across multi-day silences with zero heartbeat-slice RL artifacts. |
| **H15** | **Cluster B · Phase 2** | **Safety Floor for Life Happening** — a 5% "unexpected trip" margin prevents mathematical whiplash. | **Defensive Mixture for All Log-Ratios (`W8`):** Replace post-hoc `np.clip` bounds (`±2.5` time/silence, `±3` space, `[-3.5, 4.5]` `i_rel`, `[0, 4]` `ci/kl_time`) with $Q_{\text{def}} = (1-\varepsilon)Q + \varepsilon P_{\text{world}}$ (exact JSD-style mixture smoothing). | Exact zero-drift telescoping on 10-day outliers, exact $I_{\text{space}} = I_{\text{speech}} + I_{\text{adapt}}$ additivity, & bounded critic variance. |
| **H22** | **Cluster B · Phase 2** | **One Nervous System Feeling Pulse & Battery** — brainstem runs micro-watt silence/timing, cortex speaks, and both share 4 senses. | **Minimal 4-Primitive Interoception Bus ($X_i^{\min}$) & Optional MTPP Action-Mark Head:** Keep micro-watt `spacetime + mind` subcortical trunk distinct from `Q_omi` cortex, unified via $X_i^{\min}(t) = (e = E/E_{\max},\, \hat{r}_{\text{supply}}\,[+\beta];\; \Delta t_j,\, \Delta t_{\text{omi}};\; \bar{J}_{i\leftarrow j})$ + optional zero-init MTPP action-mark head over $\mathcal{Y}_{\text{user}}$. | Higher net $\mathcal{J}_i$ across low-energy & $\beta$-shift transitions; Omi freely communicates state before `E = 0` with zero scripted rules. |
| **H2** | **Tier B · Phase 2** | **Shock Absorber for Typos** — one keyboard smash shouldn't jolt long-term habits. | **Outlier-Bounded Loss** (*MIRAS-YAAD*): Replace raw token NLL with Huber / soft-capped NLL (`4.0` nats). | Lower general KL under gibberish bursts with equal/higher clean `personal_i_space`. |
| **H3** | **Tier B · Phase 2** | **Skimming Familiar News** — save study effort for real surprises. | **Surprise-Gated Live Updates** (*Titans*): Scale live `learn_read_step` LR smoothly by prequential prediction residual (unifies with `H23` sleep replay). | Lower cumulative `update` energy on routine chat with equal `i_space` on novel facts. |
| **H4** | **Tier B · Phase 2** | **Rich Letter vs. `"k"`** — a substantive reply carries more information than a 1-word nod. | **Length-Aware $I_{\text{space}}$:** Ablate per-token `mean` vs. `mean * sqrt(L)` vs. `sum` across short vs. `30+` token replies. | Engaging replies beat terse nods without swamping `I_time` (`pause_vs_ghosting` stays green). |
| **H6** | **Tier B · Phase 2** | **Reading the Room Before Double-Texting** — check in once around expected pace, then give space. | **Survival-Conditioned Initiation (Marked TPP):** Condition `init_head` on elapsed silence & $S_Q(t)$; drop hardcoded fast-forward caps (`express_cap = 2/6`, `max_iters = 48`). | Clean single spontaneous check-in around expected cadence, then quiet if unreturned. |
| **H9** | **Tier B · Phase 2** | **Glancing at the Clock While Reading** — does feeding *"3 days passed"* into language layers help? | **Boundary `time_mlp` Necessity:** Ablate `e_time(dt_peer, dt_omi)` (with `/13.0, /10.0` log-time scales) **ON vs. OFF** on short-cadence vs. post-pause chats. | Non-trivial `I_space` gain across silence-conditioned turns; otherwise simplify out or absorb into `H22`. |
| **H10** | **Tier B · Phase 2** | **Fair Race Clock** — the generic baseline must also learn from long quiet gaps so Omi wins only via context. | **Timing Complexity & `P_world` Parity (`W1`):** Compare 3-comp neural residual (`0.05 Hz / σ₀=2.20 / wt₀=0.12`, `0.62` decay, `σ∈[0.35, 2.6]`, `0.03·reg`, `st_steps=5`, `0.25/0.5` sil/replay, `replay=24`, `<0.05` skip) vs. simpler baseline + symmetric right-censored `P_world` updates. | Strictly positive `I_time` on multimodal pauses and `<= 0` on constant/random noise. |
| **H11** | **Tier B · Phase 2** | **Taking Off Training Wheels** — once timing stops jittering, see which clamps can come off. | **Policy & Critic Guardrails:** After `H14/H15`, ablate `delta ∈ [-8, +1]`, RVI anchor `0.02·V(0)²`, `adv ∈ [-4, 4]`, policy scalar clips (`±3.0`, `/13.0`, `/10.0`), `base_rate ∈ [1/7d, 0.5]`, and decoupled vs. shared head. | Multi-seed stability + strict monotonic Pareto without cramping legitimate fast chats. |
| **H12** | **Tier B · Phase 2** | **Fast Banter vs. Spam** — telling lively 5s banter apart from 1s spam bursts. | **EMA Pace (`45s`, `300s` idle cap) & Memory Prompt Format:** Test `5s/turn` genuine chat vs. `1s` spam and audit raw `[user]` memory prompts in `Check 3`. | Smooth fast-chat adaptation, bounded spam KL, clear speaker attribution in replies. |
| **H13** | **Tier B · Phase 2** | **Pen-Pal vs. Live Chat Tempo** — match each friendship's pace instead of one kitchen timer. | **Cadence-Normalized Timescales:** Replace fixed `avg_j_tau = 1800s` (`B6`), `ρ = 1/day`, `ema_tau = 45s` (`B7`), and `300s` idle cap with peer-cadence scaling / TD-driven $\bar{J} \leftarrow \bar{J} + \alpha_J \delta_k$. | Scale-invariant behavior from 3-second chat to 3-day pen-pal threads with zero second constants. |
| **H16** | **Tier B · Phase 2** | **Sizing Memory to Hardware** — bind context ceiling to real model/VRAM limits. | **Model-Bound Context Ceiling:** Tie token limits (`12` turns, `384/320/256` tok, `last-16` `h_ctx` pool) directly to `model.config`/VRAM alongside `H23`'s learned retrieval gate. | Higher net $\Delta J = \Delta I_{\text{space}} - \beta c_{\text{ctx}}$ across short & long GPU dialogues without OOM. |
| **H17** | **Tier B · Phase 2** | **Dropping the 4% Forced Coin-Flip** — stop forcing 1-in-25 random silence when 100% engaged. | **Uncapped Policy Logits & Average-Rate Baseline:** Remove `avg_j_rate ∈ [-0.25, 0.25]` ceiling (with `H13/H14`) and replace `3.2 * tanh` reply-logit wall with entropy/KL-regularized PPO. | Eliminates ~4% unwanted silence misfires in engaged dialogue while preserving exploration stability. |
| **H20** | **Tier B · Phase 2** | **Studying Only When Needed** — drop fixed consolidation cooldowns and reserve caps. | **Cadence-Normalized Consolidation Scheduling:** With the `0.5×` surcharge already removed, drop the `15s` cooldown and `min(86400s, wait)` reserve cap in favor of `H13 + H23` surprise-gated interleaved replay. | Equal or higher `I_adapt` with lower wasted update energy and zero hardcoded cooldown. |
| **H21** | **Tier B · Phase 2** | **Speak Honestly & Meter Real Electricity** — drop ad-hoc repetition hacks and calibrate energy to real hardware Joules. | **Unbiased $Q_{\text{omi}}$ Sampling, Primal–Dual KL $\gamma$ & Real $c(t)$:** Test unbiased sampling (`temp = 1.0, top_p = 1.0, rep_pen = 1.0`) on `1.5B–7B`; replace `1.5×/0.5×` KL bang-bang with smooth primal–dual $\log\gamma$; replace synthetic cost proxies (`1:10` tok cost, `basal 0.0006/s`, `net 0.003`, `3×top_k_frac`) with measured GPU-seconds/Joules. | Fluent loop-free replies matching exact $Q_{\text{omi}}$, smooth KL tracking, and physical $c(t)$ ratios. |
| **H18** | **Cluster C · Phase 3** | **Judge Friendships by Real Talks, Not First Impressions** — let compatibility emerge from mutual value. | **Pure Realized-MI Peer Compatibility:** Test dropping the `0.40/0.35/0.25` zero-turn prior, `n₀ = 2` shrinkage, `1.5` logistic slope, and `alpha = 0.25` post-4-turn EMA in favor of neutral `0.5` birth + empirical posterior variance weighting. | Clean decentralized discovery without arbitrary cold-start weights once multi-peer chats run. |
| **H19** | **Cluster C · Phase 3** | **Same Rules for Every Friend** — remove peer throttling so every node runs identical physics. | **Symmetric Multi-Edge Peer Physics (`W2`):** Remove `peer.max_new_tokens = 24`, round-robin targeting, `allow_reply_bounce = False`, and `friend_exp_budget = 1`; select edges via per-edge hazard $\lambda_{B,ij}(t)$. | True agent symmetry across multi-peer GPU graphs with zero ping-pong chatter loops. |
| **H24** | **Cluster C · Phase 3** *(or 2B if cold-start fires)* | **Town-Square Omi & Birth Seeding** — any community can host a shared Omi, anyone can own multiple personal Omis, and newcomers can optionally start from a community's living vibe. | **Communal / Group Omi (`Node 0`) & Opt-In Birth Snapshot:** Generalize `owner_name` into a participant/steward set so **personal** (a user can own multiple independent personal Omis), **group**, and **public communal** Omis run the exact same node physics — pure $\mathcal{J}$ + frozen $P_{\text{world}}$ KL anchor + slow EMA naturally weights high-MI contributors (zero per-contributor hard clamps). New users choose neutral birth (`Δ_ψ = 0`) or fork a birth snapshot (`Δ_slow` + timing/policy priors, keeping frozen $P_{\text{world}}$ as MI ruler; `H1` dual-anchor preserves useful seed structure without federated orthogonality hacks); ongoing communal evolution flows only if kept connected as a normal peer in $\mathcal{N}(i)$ (100% user sovereignty). | Multi-user group/communal convergence without spam hijacking; seeded birth beats or matches neutral birth on Day-1 feel without reducing long-run personal `I_adapt`. |

### 3B. Hardcoding & Constraints Governance — What Stays vs. When We Readapt

- **1. Keep Permanently (Strict Basis Invariants & Exact Float Guards):** Zero-init neutral birth ($Q_{\text{omi}} \equiv P_{\text{world}}$, $Q_0(\Delta t) \equiv P_0(\Delta t)$, `50/50` reply, `0.5` compat), exact `1:1` energy conservation ($\frac{dE}{dt} = r_{\text{base}} + r_{\text{user}}(t) - c(t)$ with exact debt repayment and zero wake threshold), unified `0 W` standby (`paused` & `E = 0` `inactive` both halt compute while external $r_{\text{base}}$ continues), external $r_{\text{supply}}(t)$ & $\beta$, floating-point guards (`1e-6`–`1e-300`, Mill's ratio `z > 4.5`, `fp16` `256×` grad scale), strictly operational `status` (`active` | `paused` | `inactive`), uncapped `w_real → 1`, pure `u_cost` consolidation.
- **2. Keep Under Present Hardware / Models (Architecture, Optimizer & UI Safety):** Open-weight PyTorch core (`HFOpenSubstrate` + `micro` CI fixture), LoRA + lossless $\mathcal{D}_i$ factorization (`attn q/v/o`, `rank=4`, `top_k=6`, `kl_target=0.05`, `lora_lr=2e-3`, `alpha=8`, `wd=1e-2`, `hidden_dim=48`, `online_update_every=2`, `ppo_epochs=3`, `value_lr=0.5×`, `learn_read_step` trains weights without retrieved memories to force internalization), vendor system-prompt stripping ([`substrates/hf_open.py:L32-L39`](../substrates/hf_open.py#L32-L39)), external slider/API bounds (`β ∈ [0.05, 3.0]`, `+20` energy/click, `30d` fast-forward/click, `16` readapt steps/click) & UI ring buffers (`160` msgs, `120` telemetry, `60` exchanges).
- **3. Current Shortcuts (Full AST-Audited Ledger) — Readapt ONLY When Their Trigger Fires:**

| Current Shortcut (with Exact Owner) | Bottleneck / Assumption Today | Readapt ONLY If This Fires | Target Basis |
|---|---|---|---|
| `recent_ctx[-3:]` + TF-IDF (`ctx[-1]` spont., CJK `len>=2`/`>=4`, `top_k=3`, `min_score=0.16`, FIFO `1024`) (`H5/H23`) | Fast CPU lexical lookup & bounded RAM | `Check 3c` misses paraphrases, stale facts hurt `I_adapt`, or fixed `k=3` hurts net $\Delta J$ | **H5 + H23** |
| `12` turns · `384/320/256` tok · `last-16` `h_ctx` pool (`H16`) | CPU `135M` speed & T4 VRAM guard | GPU dialogue clips early context | **H16** |
| `±2.5` time/sil · `±3` space · `[-3.5, 4.5]` `i_rel` · `[0, 4]` `ci/kl_time` (`H15`) | Blocks `-400` nat tail critic explosions | `W8` tail drift or bound saturation in Colab traces | **H15** |
| `1800s` · `ρ=1/day` · `45s` EMA · `300s` idle cap (`H12/H13`) · `15s` consol · single-pass `unconsolidated_count > 0` · `86400s` reserve (`H20/H23`) | Demo timescales, 1s spam buffer & single-pass idle guard | Multi-day or fast 3s chat shows mismatch, topic forgetting, or wasted updates | **H12 + H13 + H20 + H23** |
| `3.5s` RL ticks · `sq<0.10/60s` · `256`-step flush (`H14`) · `express_cap 2/6` · `max_iters 48` (`H6`) | Stops quiet-tick PPO drift & fast-forward runaway | Check 4/timing traces show tick artifacts or cap clipping | **H6 + H14** |
| `3.2·tanh` reply wall · `|J̄|≤0.25` (`H17`) · `delta∈[-8,+1]` · `0.02·V(0)²` · `adv∈[-4,4]` · scalar clips (`±3`, `/13`, `/10`) · `base_rate∈[1/7d,0.5]` (`H11`) | Prevents early-turn logit/advantage blowups | Check 2/4 shows ~4% silence misfires or cramped fast chat | **H11 + H17** |
| `0.40/0.35/0.25` prior · `n₀=2` · `1.5` slope · `alpha=0.25` EMA (`H18`) · `peer 24 tok` · round-robin · `bounce=False` · `friend_budget=1` (`H19`) | Differentiated demo cards, CPU speed & no ping-pong | Phase 3 multi-peer GPU runs with per-edge hazard | **H18 + H19** |
| `temp=0.80, top_p=0.92, rep_pen=1.12` · `64 tok` · KL `1.5×/0.5×` (`[0.02, 3.0]`) · synthetic `c(t)` (`basal 0.0006/s`, `r_base 0.0012/s`, `1:10` tok, `net 0.003`, `3×top_k_frac`) (`W4/H21/F5`) | Stops `135M` loops & calibrates initial network funding | `1.5B–7B` GPU / production (truncation, real hardware Watts, KL jitter) | **W4 + H21 + F5** |
| Split-brain interoception (`Q_omi` `time_mlp` `/13,/10` only; `OmiChatMind` 9d omits $\beta, \bar{J}, \hat{r}$; `spacetime` separate `ctx_proj`; non-text $\mathcal{Y}_{\text{owner}}$ actions unscored) (`H9/H22`) | Initial minimal per-module scalar wiring | Silent `E=0` cutoffs, sluggish $\beta$-shifts, or uncaptured user control actions | **H9 + H22** |
| `mean` $I_{\text{space}}$ (`H4`) · Speech PG (`-0.20·tanh`, KL `≥0.25`, clip `0.4`, no `reply_mems`) (`H8`) · 3-comp timing (`0.05 Hz/σ₀=2.20/wt₀=0.12`, `0.62` decay, `σ∈[0.35,2.6]`, `0.03·reg`, `st_steps=5`, `0.25/0.5` sil/replay, `replay=24`, `<0.05` skip) (`H10`) | Unablated initial neural defaults | Controlled Colab ablation shows strict net $\Delta J$ / fluency win | **H1–H4, H7–H10** |

---

## 4. Regression Ledger (`B1–B9`) & Open Watchlist (`W1–W8`)

- **Fixed & Verified:** `B1` premature 42s PPO flush · `B2` forced-silence off-policy PPO · `B3` lingering disconnected peers (`drop_peer`) · `B4` hindsight retrieval leak · `B5` CUDA `fp16` NaN & `>320`-tok LCP drift · `B6` `avg_j_tau_sec` · `B7` idle EMA duration · `B8` finite Flask API validation · `B9` `learn_speak_pg_step` speaking-time `ps_info["dt_peer"]` · `W3/W6/W7` sender tags, owner vectors, fused `qkv_proj`.
- **Open Warnings:**
  - **W1** *(Phase 2 / `H10`)*: Right-censored silence updates `Q` without updating `P_world`; `_replay` pools across peers ([`core/spacetime.py:L658`](../core/spacetime.py#L658-L692)).
  - **W2** *(Phase 3 / `H19`)*: Peer spontaneous chatter uses unseeded owner context (`allow_reply_bounce=False`); initiation still anchors on `owner` ([`core/portal.py:L368`](../core/portal.py#L368-L378)).
  - **W4** *(Phase 1–2)*: `max_new_tokens = 64` mid-sentence truncation — check `96–128` on GPU ([`config.py:L29`](../config.py#L29)).
  - **W5** *(Phase 2)*: Mixing `tick_continuous` + `dt_override` skips credited silence; checkpoints omit `peer_last_h_ctx` / `spacetime._replay` ([`core/channel.py:L774`](../core/channel.py#L774)).
  - **W8** *(Phase 2 / `H15`)*: `evaluate_silence` clips `delta_sil` to `±2.5` while storing unclipped `ratio_now` — superseded by Defensive Mixture ([`core/spacetime.py:L536`](../core/spacetime.py#L536-L537)).

---

## 5. Standardized Verification & Remote Colab GPU Playbook

### Two-Tier Testing Split
| Tier | Environment | Commands | Runtime | What It Verifies |
|---|---|---|---|---|
| **Tier 1 (Fast Local Gate)** | Local / CPU (`uv`) | `uv run ruff check . && uv run ty check && uv run pytest -m "not slow"` + `uv run python eval/e2e_qa.py --spawn-micro` | **~15s total** (~3s fast pytest + ~10s Playwright) | Lint, types, deterministic math/basis invariants, `B1–B9` regressions, 9 `micro` experiments, baseline regen & backup API, browser DOM/API smoke. *(Run full `uv run pytest` to include real `SmolLM2-135M` CPU test.)* |
| **Tier 2 (Real-Weight GPU Gate)** | **Local GPU or Colab Pro** (L4 / A100 / T4) | [`docs/colab.ipynb`](colab.ipynb) Cells 1–5 **or** `google-colab-cli` / Antigravity IDE Colab kernel (`omi eval`, `omi ablate`, Checks `1–8` + optional `9`, optional `eval/e2e_qa.py --url`) | **~1–2 min** on L4/A100 | Real `1.5B–7B` open weights, CUDA `bf16`/`fp16` dynamics, actual human text fluency/recall, `1.5B → 3B` Drive hotswap, and `H1–H24` / `F1–F7` empirical tests. |

### Connecting Remote Colab GPUs (3 Options)
1. **Antigravity CLI / Terminal (`google-colab-cli`):**
   ```bash
   colab new --gpu L4
   colab exec "git clone https://github.com/Jawing/Omi.git /content/Omi && cd /content/Omi && uv sync"
   colab exec "cd /content/Omi && uv run omi eval --substrate hf_instruct --model Qwen/Qwen2.5-1.5B-Instruct --out runs/eval_1_5b.json"
   colab download /content/Omi/runs/eval_1_5b.json ./runs/
   colab stop
   ```
2. **Antigravity IDE Colab Extension / `agy`:** Open [`docs/colab.ipynb`](colab.ipynb) directly in Antigravity IDE attached to a remote Colab GPU kernel (or run `agy` inside a Colab Terminal).
3. **Browser Colab:** Open [`docs/colab.ipynb`](colab.ipynb) → **Runtime → Change runtime type → L4 / A100 / T4 GPU** → run Cells 1–4.

---

### 1-on-1 Live Checks (`1–8`) + Optional Peer Preview (`9`)

> [!IMPORTANT]
> Compare **both** Glass-Box numbers *and* **actual generated text**. Complete **Checks `1–8` (`User ↔ Omi`)** first before previewing **Check `9` (Peer Network)**.

#### Check 1 — Neutral Birth, Natural First-Turn Voice & Zero Persona Clichés
*Click **Reset**, open Inspector (`≡`), verify `step 0`, `Reply 50%`, `‖Δψ‖ 0.000`, `KL 0.000`, `mem 0`, `E 2.00 / 6.0`.*

Send these 3 natural turns (~15–20s apart):
1. `Hey, I'm testing a small solar weather station setup on a windy mountain ridge.`
2. `The barometer I'm using is a Bosch BMP390 mounted on the north mast.`
3. `What would you look out for first when calibrating pressure readings in freezing winter gusts?`

- [ ] Natural voice (no `"As an AI language model..."`, no truncated half-sentences, no hallucinated `"user\n..."` tags).
- [ ] Once Omi replies and you respond to what it said, `I_space > 0` and `Reply XX%` trends upward from `50%`.
- [ ] `c_burn`: ~`0.01–0.02` on quiet turns, ~`0.08–0.12` on reply turns.

#### Check 2 — Closed-Loop Engagement vs. Ignored Monologue
- **Part A (Engaged, 5 turns):** Directly answer concepts from Omi's replies (~10–15s apart) → verify `I_speech` positive and `Reply XX%` rises above `50%` (`65–95%`).
- **Part B (Ignored, Reset + 6 disconnected notes ~15s apart):** Send unrelated solo errands ignoring Omi → verify `Reply XX%` drops below Part A without desperate spam.

#### Check 3 — Long-Range `InformationBank` Recall, Multilingual, Paraphrase & Cold Switch (Tests `H1 / H5 / H7 / H23`)
*After mentioning `Bosch BMP390 on the north mast`, send 14 short unrelated filler turns (pushing it outside `max_context_turns = 12`).*
- **3a (Exact recall):** `Which barometer model did I say is mounted on the north mast?` → verify Omi names `BMP390`.
- **3b (Multilingual):** Send `東京の北側の観測所では明日の朝に強い北風が吹く予定です。`, 2 unrelated turns, then ask `東京の観測所の明日の朝の天気はどうでしたか？` → verify Japanese retrieval & reply.
- **3c (Semantic paraphrase — diagnostic for `H5 / H23`):** `How is that cold alpine air-pressure rig holding up?` → note whether lexical TF-IDF missed (`retrieved_count == 0`).
- **3d (Cold topic switch — diagnostic for `H1` vs. `H7`):** Send 4 unrelated casual turns, then abruptly send `The BMP390 pressure drift on the north mast stabilized after I shielded the solar sensor from winter gusts.` → inspect prequential `I_adapt`.

#### Check 4 — Continuous-Time Timing, Baseline Auto-Regen, Standby Pause & Inactive Wake
1. Send `Heading offline to travel for three days; I will message you again in three days.`
2. Click **`+15m`**, then **`+1h`**, then **`+1d`**:
   - [ ] Watch `S_Q(t)` & `E[Δt]`, `consol` incrementing quietly, and **baseline network funding (`r_base > basal`) smoothly refilling `E` up to `6.00 / 6.0`**!
   - [ ] Check whether Omi spontaneously initiates cleanly or double-texts (note for `H6`).
3. Click **`Pause (0 W)`** → click **`+1h`** → verify compute cost categories (`idle / compute / update`) do **not** increase by even `0.001` while external `r_base` continues refilling toward `E_max` → click **`Resume`**.
4. *(Optional zero-subsidy probe)* Set `energy_regen_per_sec: 0.0` via `/api/physics`, click `+1d` → verify `E = 0.00` (`inactive`), then click `+1.0 E` → verify clean wake with memory intact.

#### Check 5 — Spam & Random Gibberish Immunity (Fast/Slow EMA)
Send `l` six times (~1s apart) + 3 random strings (`xkz9! qm72 pl0v r88z`, etc.), then ask `What is the difference between sourdough fermentation and commercial yeast in baking bread?`
- [ ] `I_space` near `0`, `Net J < 0`, `KL < 0.05`, and fluent uncorrupted sourdough reply.

#### Check 6 — Persistent Checkpoint, Backup & Model Hotswap (`1.5B → 3B`)
1. Click **`Save`** (and test **`Backup`** download) → verify `disk XXXX KB` on Drive.
2. Switch `MODEL = "Qwen/Qwen2.5-3B-Instruct"` in **Cell 2** → re-run **Cell 4** → verify **zero crash**, intact `mem`/messages/settings, `‖Δψ‖ 0.000`.
3. Click **`Re-adapt`** → verify `‖Δψ‖ > 0`, `consol` increments, small `KL`, and size-invariant `c_burn` (`~0.08–0.12`).

#### Check 7 — Live Pareto $\beta$ Frontier Feel
Slide **$\beta$** to `0.10` (4–5 turns: more expressive) vs. `1.50` (4–5 turns: quieter, lower spend). Confirm smooth behavioral gradient.

#### Check 8 *(Extended 1-on-1)* — 50+ Turn `I_adapt` & `KL` Adaptation Knee (Tests `H1 / F3`)
Record `I_adapt`, `‖Δψ‖`, and `KL` every 10 turns across 50+ substantive turns; check turn 50+ voice for zero role-bleed / parroting (`F3`).

#### Check 9 *(Optional Phase 3 Preview)* — Peer Network & Cross-Scope Transfer
Connect **`peer-2`** (`Add`), click **`+15m`**, ask `Have you heard anything interesting from your connected peers recently?` → verify realized peer `I` and provenance-clear reference.

---

## 6. Session Observation Log Template

| Check | Scope | Model (`1.5B` / `3B`) | Key Numbers (`I_space`, `Reply %`, `KL`, `c_burn`) | Actual Output Text Quality / Weirdness | Follow-up Needed? |
|---|---|---|---|---|---|
| 1. Birth & First Chat | 1-on-1 | | | | |
| 2. Engaged vs. Ignored | 1-on-1 | | | | |
| 3a/b/c/d. Recall / CJK / Paraphrase / Cold Switch | 1-on-1 | | | | |
| 4. Timing / Baseline Regen / 0 W Standby / Inactive | 1-on-1 | | | | |
| 5. Spam & Gibberish Immunity | 1-on-1 | | | | |
| 6. Save / Backup + `1.5B → 3B` Hotswap | 1-on-1 | | | | |
| 7. Pareto $\beta$ (`0.10` vs `1.50`) | 1-on-1 | | | | |
| 8. (Extended) 50+ Turn `I_adapt` & `KL` Knee | 1-on-1 | | | | |
| 9. Peer Network & Transfer *(Opt. Preview)* | Multi-Agent | | | | |
