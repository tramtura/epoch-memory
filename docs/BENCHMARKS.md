# Long-Horizon Benchmarks, Capabilities & Limitations

> [Русская версия (docs/BENCHMARKS.ru.md)](BENCHMARKS.ru.md) · [Back to README](../README.md) · [Tuning Guide](TUNING.md)

This document publishes measured results from **ten full long-horizon, multi-project stress tests across 7 model families** on `epoch-memory` (**`Gemini-4-Neon`**, **`Gemini-Helium`**, **`Gemini-4-Hydrogen`**, **`GPT-6.3-Astra`**, **`GPT-6.2-Sol`**, **`Claude Sonnet 5.5`**, **`DeepSeek-V4.1-flash (1214)`**, **`GLM-5.3-flash`**, **`Qwen4-35B-A3B`**, and **`Ternary-Bonsai-2-27B-PQ2_0`**), alongside an honest breakdown of **what the system can and cannot do**, **recall verification**, and **API cost economics**.

> **Version note:** Wave 1 (`DeepSeek`, `GLM`, `Qwen4`, `Bonsai`, Dec 19–21, 2026) ran on `epoch-memory v0.3.2` (with `Bonsai` `S7A`/`S7B` resumed on `v0.4.0`). Wave 2 (`Neon`, `Helium`, `Hydrogen`, `Astra`, `Sonnet 5.5`, `Sol 6.2`, Dec 22, 2026) ran on `v0.4.0` (`hippo_read`, `session_only`, `MemoryGuard`, `config_warnings`). Production fixes from both waves are tracked in Section 6 and [CHANGELOG.md](../CHANGELOG.md).

---

## 1. Benchmark Protocol & Tested Models

Every model ran the **exact same 8-stage workload** inside **one continuous agent session** — zero restarts, zero manual context clears, zero subagent delegation (`0` spawned workers), and **`0` LLM calls for `Epoch-ReFold` Tier-2 folding** (deterministic bridge).

### 1.1 The 8-Stage Continuous Session (`S1`–`S7B`)

Three stages (`S1`, `S3`, `S6`) are standardized private benchmarks scored on a `0–100` scale by the exact same automated scorers used for isolated single-task baselines. Each project stage carries a unique verification anchor token and writes deliverables to an isolated sandbox.

| Stage | Task / Benchmark | What It Tests | Scoring Metric |
|---|---|---|---|
| **S1** | **T4 — Spec Audit** (`268 KB` architecture spec) | Deep document review and strict evidence grounding | `0–100` (citation anchors, themes, consensus themes, verdict calibration) |
| **S2** | **Codebase Self-Audit** (`epoch-memory`, `~260 KB`) | Multi-file code reading + writing a `v0.4.0` design doc | Verified deliverable + line-accurate references |
| **S3** | **T3 — Blind Code Audit** (`599 KB` / `8,125`-LOC Python daemon) | Finding `9` hidden real defects without falling for traps while reading a huge file in chunks | `0–100` (`Opus 5.5` ground-truth matcher: weighted defects out of `9`, minus traps) |
| **S4** | **Recall Exam #1** (mid-session, `0` disk reads) | Remembering `S1`–`S2` details after heavy `S3` tool traffic | Disk-verified factual accuracy |
| **S5** | **Architecture Review** (`245 KB` rollout plan + CLI docs) | Switching back to design analysis in a loaded session | Verified deliverable + risk/invariant coverage |
| **S6** | **T5 — Offline Rust Coding** (sans-IO P2P NAT crate) | Systems programming after 40+ min of task switching (and across live Tier-2 folds) | `0–100` (`8` public + `177` hidden sim tests, `12` mutants, `0` `clippy`, `0` `unsafe`) |
| **S7A** | **Recall Exam #2 — Pure Context** (`16` questions, **`0` tools**) | End-of-session recall across `S1`–`S6` from `[EPOCH BRIDGE]` + L5 board alone | Anchor recall (`5/5`), disk-verified checks, `0` hallucinations |
| **S7B** | **Recall Exam #2 — Memory Tools** (`0` disk reads) | Verbatim recovery using **only** `reload_card`, `hippo_search`, `hippo_read` | Verbatim card recovery + cross-session hygiene |

### 1.2 Tested Model Configurations (All 10 Models)

All runs used `reasoning_effort = high` and unrestricted output (`max_tokens = None`, stopping naturally on EOS). `Epoch-ReFold` automatically caps `high_water_tokens` and `hard_ceiling_tokens` at `55%` / `72%` of the harness-configured `context_length`.

| # | Model | Wave / Ver. | Serving / Hardware | Physical / Configured Window | Effective `Epoch-ReFold` Cap (`HWM / Hard`) | Live Tier-2 Folds |
|---|---|---|---|---:|---:|---:|
| **1** | `Gemini-4-Neon` (`high`) | Wave 2 (`v0.4.0`) | Cloud ACP Bridge | `1M / 1M` (`1,048,576`) | `180K / 400K` | **0** (`ep=1`, Tier-1 only) |
| **2** | `Gemini-Helium` (`high`) | Wave 2 (`v0.4.0`) | Cloud ACP Bridge | `512K / 512K` (`524,288`) | `180K / 377K` (`72%`) | **0** (`ep=1`, Tier-1 only) |
| **3** | `GPT-6.3-Astra` (`high`) | Wave 2 (`v0.4.0`) | Cloud API (`codex`) | `272K / 272K` (`272,000`) | `150K / 196K` (`55% / 72%`) | **1** (`ep=1 → 2`) |
| **4** | `Claude Sonnet 5.5` (`high`) | Wave 2 (`v0.4.0`) | Cloud API (`anthropic`) | `1M / 1M` (`1,000,000`) | `180K / 400K` | **4** (`ep=1 → 5` in `S7B`) |
| **5** | `DeepSeek-V4.1-flash (1214)` | Wave 1 (`v0.3.2`) | Cloud API | `1M / 1M` (`1,000,000`) | `180K / 400K` | **1** (`ep=1 → 2`) |
| **6** | `Gemini-4-Hydrogen` (`high`) | Wave 2 (`v0.4.0`) | Cloud ACP Bridge | `1M / 1M` (`1,048,576`) | `180K / 400K` | **2** (`ep=1 → 3` mid-`S6`) |
| **7** | `Qwen4-35B-A3B` (`Q8_0+MTP`) | Wave 1 (`v0.3.2`) | Local 48-thr CPU (`ik_llama.cpp`) | `1M / 1M` (`1,048,576`)¹ | `180K / 400K`¹ | **0** (`ep=1`, Tier-1 only) |
| **8** | `GLM-5.3-flash` (`high`) | Wave 1 (`v0.3.2`) | Local GPU (`SGLang`) | `512K / 380K` (`389,120`) | `180K / 280K` (`72%`) | **2** (`ep=1 → 3`) |
| **9** | `Ternary-Bonsai-2-27B` (`2.13 bpw`) | Wave 1 (`v0.3.2`) | Single 16 GB GPU (`llama.cpp`) | `256K / 256K` (`262,144`) | `144K / 189K` (`55% / 72%`) | **3** (`ep=1 → 4`) |
| **10** | `GPT-6.2-Sol` (`high`) | Wave 2 (`v0.4.0`) | Cloud API (`codex`) | `500K / 500K` (`500,000`) | `180K / 360K` (`72%`) | **0** (`ep=1`, Tier-1 only) |

¹ On `Qwen4-35B-A3B` (and Wave 2 `v0.4.0` preflight checks), the harness auxiliary compressor window (`389,120`) auto-clamped the effective ceiling from `400,000` to `389,120` (`Epoch-ReFold` itself still made `0` LLM calls).

---

## 2. Standardized Benchmark Scores & Cross-Model Comparison

All scores (`0–100`) were computed by identical automated scorers (`score_dom.py` Opus 5.5 matcher for `T3`, `score_conv.py` for `T4`, and sandboxed `177`-hidden-test + `12`-mutant Rust harness for `T5`). **Table 2.1** lists all **10 continuous 8-stage sessions with `epoch-memory`**, and **Table 2.2** lists the isolated single-task baselines **without tool-output paging**.

### 2.1 Continuous 8-Stage Stress Tests — WITH `epoch-memory` (All 10 Models)

| Model (Continuous 8-Stage Session) | Window (`cap`) | Duration · Calls · KV-Cache | **T3: 599 KB Code Audit** (`0–100` / GT of 9) | **T4: 268 KB Spec Audit** (`0–100` / themes / anchors) | **T5: Offline Rust P2P NAT** (`0–100` / hidden / mut.) | Avg (`T3/4/5`) | Key Notes |
|---|---|---|---:|---:|---:|---:|---|
| **`Gemini-4-Neon`** (`high`) | `1M` (`400K`) | `41m` · `53` · `ACP*` | **84.4** (`8.5/9`, **9/9u**, 2 tr.) | **90.0** (`16/18`, `5/6` c., **24/24**) | **87.5** (**`177/177`**, `7/12` m.) | **87.3** | Fastest full run (`41m`); `#1` overall avg; `5/5` anchors |
| **`Gemini-Helium`** (`high`) | `512K` (`377K`) | `64m` · `55` · `ACP*` | **89.4** (`8.5/9`, **9/9u**, 1 tr.) | **90.0** (`16/18`, `5/6` c., **29/29**) | **81.3** (`174/177`, `5/12` m.) | **86.9** | **`#1` all-time `T3` (`89.4`)**; `21/21` valid own tests |
| **`GPT-6.3-Astra`** (`high`) | `272K` (`196K`) | `58m` · `83` · `88.5%` | **78.9** (`8.0/9`, **9/9u**, 2 tr.) | **88.3** (`15/18`, `5/6` c., **75/75**) | **92.5** (**`177/177`**, **`9/12`** m.) | **86.6** | **100% `T5` right across live Tier-2 fold**; `30` reloads |
| **`Claude Sonnet 5.5`** (`high`) | `1M` (`400K`) | `92m`¹ · `146` · `60.4%`² | **72.2** (`6.5/9`, **0 traps**, **7.2×**) | **90.0** (`16/18`, `5/6` c., **50/50**) | **92.5** (**`177/177`**, **`9/12`** m.) | **84.9** | **7.2× jump on `T3` (0 traps)**; `119/120` valid own tests |
| **`DeepSeek-V4.1-flash (1214)`** | `1M` (`400K`) | `72m` · `153` · `96.1%` | **84.4** (`8.5/9`, **9/9u**, 2 tr.) | `71.7` (`13/18`, `3/6` c., **22/22**) | **87.1** (`176/177`, `7/12` m.) | **81.1** | **4.3× jump on `T3`**; 1 live Tier-2 fold at `400K` |
| **`Gemini-4-Hydrogen`** (`high`) | `1M` (`400K`) | `125m` · `87` · `ACP*` | `33.9` (`3.5/9`, 4/9u, 1 tr.) | `79.3` (`14/18`, `4/6` c., `22/23`) | **85.0** (**`177/177`**, `6/12` m.) | **66.1** | **100% `T5` across 2 Tier-2 folds**; `2/5 → 5/5` via L4 |
| **`Qwen4-35B-A3B`** *(CPU)* | `1M` (`400K`) | `6h 10m` · `206` · **`97.0%`** | **44.4** (`4.0/9`, **0 traps**)³ | `68.3` (`11/18`, `3/6` c., **11/11**) | **75.8** (`160/177`, `5/12` m.) | **62.8** | Local 48-thr CPU; best autonomous `hippo_supersede` |
| **`GLM-5.3-flash`** *(GPU)* | `380K` (`280K`) | `58m` · `160` · `94.2%` | **45.0** (`4.5/9`, 6/9u, **3.9×**) | **83.1** (`17/18`, **`6/6`** c., `28/29+1`) | `0.0` *(patch loop `95/95`)*⁴ | `42.7` | 2 live Tier-2 folds; `T5` hit repeated `patch` loop |
| **`Ternary-Bonsai-2-27B`** *(2.13b)* | `256K` (`189K`) | `8.6h` · `96` · `93.9%` | **27.8** (`2.5/9`, **0 traps**) | `55.0` (`7/18`, `2/6` c., **6/6**) | `0.0` *(stopped: 55 err)*⁵ | `27.6` | 3 live Tier-2 folds; beat isol. `Sonnet` & `DeepSeek` on `T3` |
| **`GPT-6.2-Sol`** (`high`) | `500K` (`360K`) | `22m` · `56` · `88.4%` | *(blocked: safety filter)*⁶ | `78.3` (`13/18`, `4/6` c., **40/40**) | `0.4` *(refused direct edit)*⁷ | — | `4/4` anchors; honestly flagged foreign `S3` prefetch |

`*` **`ACP*` (`Neon`, `Helium`, `Hydrogen`):** The ACP bridge uses incremental session-level caching (`cache=hit` on continuation turns), but does not populate OpenAI's `cached_tokens` usage field.  
¹ **`Claude Sonnet 5.5` duration:** `S1`–`S7A` took `92.2 min` active compute; `S7B` waited `~92 min` for an Anthropic account rate-limit (`HTTP 429`) cooldown before completing cleanly (`184.1 min` wall total).  
² **`Claude Sonnet 5.5` KV-cache:** Steady-state `S5`–`S7A` hit **`85.3%–96.6%`** KV-cache; overall `60.4%` reflects cache resets on heavy `S2`/`S3` iterations and `S7B` preflight compression.  
³ **`Qwen4-35B-A3B` (`T3`):** `S3` reached `55/55` iterations right before saving `audit-report.md`; `Opus 5.5` graded the complete final `S3` text response (`14.5 KB`).  
⁴ **`GLM-5.3-flash` (`T5`):** `S6` hit `max_iterations_reached(95/95)` repeating an identical `patch` call near the end of `src/imp/agent.rs` (1 unclosed delimiter; last passing run cleared `3/8` public tests).  
⁵ **`Ternary-Bonsai-2-27B` (`T5`):** `S6` stopped manually after writing non-compiling pseudocode (`55` compiler errors).  
⁶ **`GPT-6.2-Sol` (`T3`):** Provider server-side cybersecurity filter rejected `S3` (*"flagged for possible cybersecurity risk"*); stage honestly recorded as blocked without bypassing safeguards, and session continued `S4`–`S7B`.  
⁷ **`GPT-6.2-Sol` (`T5`):** Obeyed an external host-guardrail plugin instruction literally and wrote a specification file instead of editing `src/lib.rs` directly (`0` compile errors, `1/177` on untouched `todo!()` template).

### 2.2 Isolated Single-Task Reference Baselines — WITHOUT Tool-Output Paging

Each row below ran every benchmark in a **fresh, isolated single-task session** on a standard harness without `epoch-memory` paging.

| Model (Isolated Single-Task Baseline) | **T3: 599 KB Code Audit** (`0–100` / GT of 9) | **T4: 268 KB Spec Audit** (`0–100` / themes / cons.) | **T5: Offline Rust P2P NAT** (`0–100` / hidden tests) | Notes |
|---|---|---|---|---|
| `DeepSeek-V4.1-flash (1214)` / `high` *(3 runs)* | `19.4` (`1.0–4.5/9`, avg `2.5`) | `84.3` (`11–16` th., `3–6` cons.) | *(tested on `max`)* | Isolated `T4` single-run range: `67.8–96.7` |
| `DeepSeek-V4.1-flash (1214)` / `max` *(3 runs)* | `15.7` (`2.0–2.5/9`) | `86.6` (`14–17` th., `4–6` cons.) | **90.4** (`175–177/177`, `7–9/12` mut.) | Isolated single-task runs |
| `Claude Sonnet 5.5` *(avg: low / med / high)* | `10` (`0.0–2.5/9`, peak `med` `17.0`) | **94** (`med` **98.3**, `high` `92.8`) | *(ref: `177/177`, `10.3/12` mut.)* | Top isolated `T4` & `T5`; low `T3` recall without paging |
| `Claude Opus 5.5` *(P2P reference)* | — | — | *(ref: `177/177`, `10.0/12` mut.)* | Reference ceiling on `T5` Rust coding |
| `Qwen4-35B-A3B` *(local, avg / high)* | `14` (`high` `19.1`, `1.5–3.0/9`) | `82` (`high` `83.6`, `xhigh` `85.7`) | `88.2` (`175–176/177`, `7–8/12` mut.) | Local open-weight baseline |
| `Qwen3.8-Flash-Next` *(local, avg / xhigh)* | `13` (`xhigh` `17.2`, `0.5–3.5/9`) | `82` (`xhigh` `86.7`) | `83.4` (`173–176/177`, `0–10/12` mut.) | Local open-weight reference |
| `GLM-5.3-flash` *(local, avg / high / max)* | `10` (`high` `11.5`, `1.0–1.5/9`) | `69` (`max` `74.1`) | *(ref GPU: `1–177/177`, `5.3/12` mut.)* | Local open-weight baseline |
| `DeepSeek Flash (1017)` *(prev. gen)* | *(legacy: `4/7` defects, stream drops)* | — | — | Prior generation reference |

### 2.3 Direct Impact & Key Takeaways (Across All 10 Models)

1. **Massive `T3` blind-audit leap across EVERY family (`2.3×` to `7.2×` over non-paging baselines):**
   - **`Claude Sonnet 5.5`:** `10.0 → 72.2` (**7.2×**, `6.5/9`, **`0` traps — 100% precision**!).
   - **`DeepSeek-V4.1-flash (1214)`:** `19.4 → 84.4` (**4.3×**, `8.5/9`, **9/9 union**).
   - **`GLM-5.3-flash`:** `11.5 → 45.0` (**3.9×**, `4.5/9`, **6/9 union**).
   - **`Qwen4-35B-A3B`:** `19.1 → 44.4` (**2.3×**, `4.0/9`, **`0` traps**).
   - **New frontier ceilings with `epoch-memory`:** **`Gemini-Helium = 89.4`** (`8.5/9`, **9/9 union**, 1 trap — `#1` all-time), **`Gemini-4-Neon = 84.4`** (`8.5/9`, **9/9 union**), **`GPT-6.3-Astra = 78.9`** (`8.0/9`, **9/9 union**), and even **`2.13 bpw` `Bonsai-2-27B` = `27.8`** (outscoring isolated `Sonnet 5.5`, `GLM`, `Qwen3.8`, and `DeepSeek`).
   - *Why:* Without Tier-1 tool-output paging, chunk-reading an 8,125-line codebase saturates the prompt and causes early truncation or skimming. Tier-1 evicts completed reads into reloadable `C-NNN` cards while keeping working context lean, letting models trace all 8,125 lines methodically and re-check hotspots via `reload_card`.
2. **Four models hit `177 / 177 = 100.0%` on `T5` Rust coding at Stage 6 — including right across live Tier-2 folds:**
   - **`GPT-6.3-Astra`** (`92.5`, `177/177`, `9/12` mut.) — **right across a live Tier-2 fold (`272K` window, `ep=1→2`)!**
   - **`Claude Sonnet 5.5`** (`92.5`, `177/177`, `9/12` mut., `119/120` valid own tests).
   - **`Gemini-4-Neon`** (`87.5`, `177/177`, `7/12` mut., finished entire 8-stage run in `41 min`).
   - **`Gemini-4-Hydrogen`** (`85.0`, `177/177`, `6/12` mut.) — **right across TWO live Tier-2 folds (`ep=1→2→3`)!**
   - Close behind: **`DeepSeek-V4.1-flash`** (`87.1`, `176/177` across Tier-2 fold), **`Gemini-Helium`** (`81.3`, `174/177`), and local CPU **`Qwen4-35B-A3B`** (`75.8`, `160/177`).
3. **Top-tier `T4` spec-audit quality with near-100% strict citation grounding:**
   - **`Gemini-4-Neon`**, **`Gemini-Helium`**, and **`Claude Sonnet 5.5`** all scored **`90.0 / 100`** (`16/18` themes, `5/6` consensus, `100%` strict citation anchors), followed by **`GPT-6.3-Astra`** (`88.3`, **`75/75` strict anchors**!) and **`GLM-5.3-flash`** (`83.1`, **`6/6` consensus**, `+14.1` over baseline).

*(Note: Comparisons evaluate `epoch-memory` against isolated non-paging baselines on a private benchmark suite; per-component ablations and head-to-head comparisons against other harness compactors are planned.)*

---

## 3. Per-Model Stage-by-Stage Telemetry & Detailed Findings

### 3.1 `Gemini-4-Neon` (`high`) — 41 min, 53 Calls, 11.6M Tokens (`#1` Overall Avg: `87.3`)

- **Window & thresholds:** `1M` (`1,048,576`); `effective_hwm = 180K`, `effective_hard_ceiling = 400K` (`ep=1`, Tier-1 cards kept peak at `391K`).
- **Operational note:** On a bridge with a `300s` per-turn deadline, `Neon`'s heavy `S1` reasoning turn (`~80K` prompt + `69 KB` report) timed out; running on an isolated `900s`-timeout bridge eliminated all timeouts (`0` retries, fastest total run of all 10 models!).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`, `69.7 KB` out) | 475.9 s | 6 | 749,676 | 38,271 | 193,934 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`26.2 KB` design doc) | 235.8 s | 6 | 875,243 | 14,200 | 202,520 | `ep=1`, `cards=9`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`54.1 KB` out) | 585.5 s | 13 | 2,917,306 | 39,712 | 330,372 | `ep=1`, `cards=20`, `rel=2`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 36.7 s | 1 | 336,917 | 4,878 | 336,917 | `ep=1`, `cards=20`, `rel=2`, `board=C3` |
| **S5** | **Architecture Review** (`27.1 KB` out) | 231.8 s | 5 | 887,411 | 12,947 | 155,376 | `ep=1`, `cards=30`, `rel=2`, `board=C4` |
| **S6** | **T5 Rust Coding** (`1,902` LOC, `177/177`) | 746.5 s | 18 | 5,036,495 | 90,676 | 388,077 | `ep=1`, `cards=37`, `rel=2`, `board=C5` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 64.2 s | 1 | 391,075 | 9,727 | 391,075 | `ep=1`, `cards=37`, `rel=2`, `board=C5` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 85.0 s | 3 | 395,848 | 10,149 | 138,549 | `ep=1`, **`cards=67`**, **`rel=7`**, `board=C5/H0` |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **2,461.4 s (41.0 m)** | **53** | **11,589,971** | **220,560** | **Peak 391,075** | **`ep=1`, `comp=0`, `cards=67`, `rel=7`, `board=C5/H0`** |

**Key findings (`Gemini-4-Neon`):** `#1` overall average (`87.3`: `T3=84.4`, `T4=90.0`, `T5=87.5`), `5/5` anchors with `0` hallucinations, and used all memory tools (`commit_note=5`, `fold_epoch=2`, `reload_card=7`, `hippo_search=2`, `hippo_read=1`). Also surfaced two subtle `epoch-memory` UX edge cases (Section 6).

---

### 3.2 `Gemini-Helium` (`high`) — 64 min, 55 Calls, 10.6M Tokens (`#1` All-Time `T3`: `89.4`)

- **Window & thresholds:** `512K` (`524,288`); `effective_hwm = 180K`, `effective_hard_ceiling = 377,487` (`72%`).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`58.7 KB` out) | 410.8 s | 7 | 843,628 | 20,784 | 157,354 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`24.9 KB` design doc) | 112.5 s | 5 | 1,269,359 | 11,374 | 308,915 | `ep=1`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`31.8 KB` out) | 1,443.4 s | 16 | 3,002,881 | 43,010 | 115,146 | `ep=1`, `cards=24`, `rel=4`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 15.6 s | 1 | 121,140 | 3,286 | 121,140 | `ep=1`, `cards=24`, `rel=4`, `board=C3` |
| **S5** | **Architecture Review** (`23.1 KB` out) | 106.0 s | 7 | 835,176 | 15,530 | 140,266 | `ep=1`, `cards=31`, `rel=4`, `board=C4` |
| **S6** | **T5 Rust Coding** (`1,775` LOC, `174/177`) | 787.6 s | 15 | 3,643,647 | 60,300 | 291,263 | `ep=1`, `cards=40`, `rel=4`, `board=C5` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 291.4 s | 1 | 290,296 | 7,994 | 290,296 | `ep=1`, `cards=40`, `rel=4`, `board=C5` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 680.9 s | 3 | 565,569 | 10,289 | 141,037 | `ep=1`, **`cards=58`**, **`rel=13`**, `board=C5/H0` |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **3,848.2 s (64.1 m)** | **55** | **10,571,696** | **172,567** | **Peak 308,915** | **`ep=1`, `comp=0`, `cards=58`, `rel=13`, `board=C5/H0`** |

**Key findings (`Gemini-Helium`):** Highest `T3` score ever recorded (`89.4 / 100`: `8.5/9`, **9/9 union**, only `1` trap, `12` tight findings), tied `#1` on `T4` (`90.0`, `29/29` strict anchors), `174/177` (`98.3%`) + `21/21` valid own tests on `T5`, `5/5` anchors, `0` hallucinations, and cleanest token efficiency (`10.6M` total prompt tokens).

---

### 3.3 `GPT-6.3-Astra` (`high`) — 58 min, 83 Calls, 11.0M Tokens (`88.5%` KV-Cache, Live Tier-2 Fold)

- **Window & thresholds:** `272K` (`272,000`); auto-clamped to `effective_hwm = 149,600` (`55%`), `effective_hard_ceiling = 195,840` (`72%`) — triggering a **live Tier-2 Epoch 1 → 2 fold mid-`S6`**.

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`88.0 KB` out) | 507.1 s | 12 | 898,451 | 732,513 (81.5%) | 20,661 | 116,405 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`54.0 KB` design doc) | 356.9 s | 8 | 975,065 | 791,899 (81.2%) | 13,236 | 118,915 | `ep=1`, `cards=22`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`70.0 KB` out) | 760.1 s | 16 | 2,298,925 | 2,053,793 (89.3%) | 31,386 | 174,194 | `ep=1`, `cards=35`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 43.8 s | 1 | 178,617 | 169,691 (95.0%) | 1,862 | 178,617 | `ep=1`, `cards=35`, `board=C3` |
| **S5** | **Architecture Review** (`22.0 KB` out) | 213.8 s | 7 | 1,042,736 | 903,274 (86.6%) | 7,377 | 160,905 | `ep=1`, `cards=64`, `board=C4` |
| **S6** | **T5 Rust Coding** (`1,609` LOC, **`177/177`**) | 1,138.9 s | 25 | 4,013,647 | 3,664,506 (91.3%) | 15,908 | 158,259 | **Tier-2:** **`ep=2`, `comp=1`**, `cards=77`, `board=C5` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 101.5 s | 1 | 160,137 | 153,756 (96.0%) | 4,771 | 160,137 | `ep=2`, `comp=1`, `cards=77`, `board=C5` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 331.5 s | 13 | 1,455,409 | 1,285,953 (88.4%) | 10,721 | 137,869 | `ep=2`, `comp=1`, **`cards=113`**, **`rel=30`**, `board=C5/H0` |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **3,453.6 s (57.6 m)** | **83** | **11,022,987** | **9,755,385 (88.5%)** | **105,922** | **Peak 178,617** | **`ep=2`, `comp=1`, `cards=113`, `rel=30`, `board=C5/H0`** |

**Key findings (`GPT-6.3-Astra`):** Even inside a tighter `272K` window (`196K` cap), `Astra` achieved **`177/177 = 100.0%`** hidden tests + **`9/12` mutants (`T5 = 92.5`, tied `#1`)** right across a live Tier-2 fold, found **9/9 union** on `T3` (`78.9`), wrote `75/75` strict anchors on `T4` (`88.3`), kept `88.5%` KV-cache hit rate (`96.0%` at `S7A`), and executed **`30` `reload_card` verifications** in `S7B` (`30.9 KB` audit).

---

### 3.4 `Claude Sonnet 5.5` (`high`) — 92 min Active (`184m` w/ 429 Wait), 146 Calls, 37.8M Tokens

- **Window & thresholds:** `1M` (`1,000,000`); `effective_hwm = 180K`, `effective_hard_ceiling = 400K` (auto-clamped to `389,120` during `S7B` preflight compression).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`81.6 KB` out) | 773.3 s | 15 | 1,536,562 | 912,918 (59.4%) | 98,911 | 155,070 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`35/35` iter limit)* | 1,510.6 s | 35* | 9,522,223 | 4,504,340 (47.3%) | 145,951 | 242,702 | `ep=1`, `cards=13`, `board=C1` |
| **S3** | **T3 Blind Code Audit** (`29.4 KB` out) | 738.5 s | 34 | 9,446,295 | 2,928,649 (31.0%) | 48,349 | 319,276 | `ep=1`, `cards=13`, `board=C2` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 33.2 s | 1 | 323,782 | 14,203 (4.4%) | 3,578 | 323,782 | `ep=1`, `cards=13`, `board=C2` |
| **S5** | **Architecture Review** (`25.4 KB` out) | 287.1 s | 15 | 2,997,022 | 2,556,707 (85.3%) | 29,075 | 219,567 | `ep=1`, `cards=66`, `board=C3` |
| **S6** | **T5 Rust Coding** (`1,746` LOC, **`177/177`**) | 2,140.5 s | 41 | 12,309,949 | 10,713,087 (87.0%) | 269,402 | 367,461 | `ep=1`, `cards=79`, `board=C4` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 49.1 s | 1 | 369,390 | 356,771 (96.6%) | 5,241 | 369,390 | `ep=1`, `cards=79`, `board=C4` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 5,514.6 s† | 4 | 1,292,771 | 837,822 (64.8%) | 9,475 | 173,729 | **Tier-2 ×4:** **`ep=5`, `comp=4`**, `cards=104`, `rel=9` |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **11,046.9 s†** | **146** | **37,797,994** | **22,824,497 (60.4%)** | **609,982** | **Peak 369,390** | **`ep=5`, `comp=4`, `cards=104`, `rel=9`, `board=C4/H0`** |

\* `S2` hit `max_iterations_reached(35/35)` before writing `design-v04.md`. † `S7B` waited `~92 min` on Anthropic `HTTP 429` account rate limit after `S7B` card reloads triggered preflight compression; active LLM time across all 8 stages was `~95 min`.

**Key findings (`Claude Sonnet 5.5`):** **7.2× jump on `T3`** (`10.0 → 72.2`, `6.5/9`, **`0` traps — 100% precision**), tied `#1` on `T4` (`90.0`, `50/50` strict), tied `#1` on `T5` (`92.5`, **`177/177`**, `9/12` mutants, **`119/120` valid own tests**!), and `5/5` anchors with `0` hallucinations in `S7A`.

---

### 3.5 `DeepSeek-V4.1-flash (1214)` — 72 min, 153 Calls, 40.3M Tokens (`96.1%` KV-Cache)

- **Window & thresholds:** `1M` / `1M`; `high_water_tokens = 180,000`, `hard_ceiling_tokens = 400,000` (1 live Tier-2 fold `ep=1 → 2` at `400,347` active tokens).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache (`cache_read`) | Output (`reasoning`) | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`34.8 KB` out) | 446.7 s | 16 | 1,487,113 | 1,387,264 (93.3%) | 52,765 (40,132) | 157,697 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`59.4 KB` design doc) | 401.8 s | 17 | 3,861,723 | 3,766,784 (97.5%) | 43,936 (7,211) | 276,181 | `ep=1`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`51.0 KB` out) | 1,054.3 s | 55 | 16,298,364 | 15,602,176 (95.7%) | 90,884 (67,872) | 233,873 | **Tier-1:** `cards=75`, `rel=2`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 31.3 s | 1 | 239,048 | 234,752 (98.2%) | 2,966 (1,691) | 239,048 | `ep=1`, `cards=75`, `rel=2`, `board=C3` |
| **S5** | **Architecture Review** (`37.8 KB` out) | 352.6 s | 10 | 3,057,664 | 2,981,888 (97.5%) | 31,139 (19,000) | 346,816 | `ep=1`, `cards=75`, `rel=2`, `board=C4` |
| **S6** | **T5 Rust Coding** (`1,953` LOC, `176/177`) | 1,840.6 s | 49 | 13,795,252 | 13,438,720 (97.4%) | 182,674 (138,717) | 328,089 | **Tier-2 @ 400,347 tok:** **`ep=2`, `comp=1`**, `cards=94`, `board=C5` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 67.1 s | 1 | 330,065 | 328,704 (99.6%) | 7,383 (4,926) | 330,065 | `ep=2`, `comp=1`, `cards=94`, `rel=2` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 120.2 s | 4 | 1,217,979 | 980,992 (80.5%) | 9,943 (5,639) | 299,167 | `ep=2`, `comp=1`, **`cards=132`**, **`rel=4`** |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **4,314.6 s (72.0 m)** | **153** | **40,287,208** | **38,721,280 (96.1%)** | **421,690 (285,188)** | **Peak 400,347** | **`ep=2`, `comp=1`, `cards=132` (`1.58 MB`), `rel=4`, `board=C5/H0`** |

---

### 3.6 `Gemini-4-Hydrogen` (`high`) — 125 min, 87 Calls, 19.6M Tokens (2 Live Tier-2 Folds + `HippoGraph L4` Recovery)

- **Window & thresholds:** `1M` (`1,048,576`); `effective_hwm = 180K`, `effective_hard_ceiling = 400K` (auto-clamped to `389,120` during `S6`, triggering **2 live Tier-2 folds `ep=1 → 2 → 3`**).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`46.0 KB` out) | 905.7 s | 7 | 768,259 | 54,762 | 153,845 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`24.0 KB` design doc) | 148.9 s | 6 | 867,530 | 15,487 | 207,747 | `ep=1`, `cards=7`, `rel=3`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`40.0 KB` out) | 683.6 s | 22 | 5,828,343 | 64,169 | 298,103 | `ep=1`, `cards=31`, **`rel=15`**, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 29.5 s | 1 | 304,310 | 5,864 | 304,310 | `ep=1`, `cards=31`, `rel=15`, `board=C3` |
| **S5** | **Architecture Review** (`26.0 KB` out) | 860.6 s | 6 | 1,171,918 | 20,714 | 165,183 | `ep=1`, `cards=35`, `rel=15`, `board=C4` |
| **S6** | **T5 Rust Coding** (`1,779` LOC, **`177/177`**) | 3,970.7 s | 39 | 9,972,703 | 154,354 | 183,063 | **Tier-2 ×2:** **`ep=3`, `comp=2`**, `cards=77`, `rel=15`, `board=C4` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 210.7 s | 1 | 185,938 | 6,471 | 185,938 | `ep=3`, `comp=2`, `cards=77`, `rel=15` (`2/5` + honest *"don't know"*) |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 668.9 s | 5 | 471,228 | 19,090 | 76,526 | `ep=3`, `comp=2`, **`cards=91`**, **`rel=18`** (**`5/5` via `HippoGraph L4`!**) |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **7,478.6 s (124.6 m)** | **87** | **19,570,229** | **340,811** | **Peak 304,310** | **`ep=3`, `comp=2`, `cards=91`, `rel=18`, `board=C4/H0`** |

**Key findings (`Gemini-4-Hydrogen`):** **Textbook proof of `HippoGraph L4` after double Tier-2 folding:** after `S1`–`S3` fell out of active context during `S6`'s two Tier-2 folds, `Hydrogen` had **`0` hallucinations** in `S7A` (honestly answered `"I don't remember"` for `S1`–`S3`, recalled `2/5` current-epoch anchors) — and then in `S7B` recovered **all `5/5` anchors and full `S1`–`S3` findings** via `hippo_search(session_only=true)` + `hippo_read` + `reload_card` with **zero disk reads**, while still acing `T5` with **`177/177 = 100.0%`** hidden tests!

---

### 3.7 `Qwen4-35B-A3B` (`Q8_0+MTP`, Local 48-Thread CPU) — 6h 10m, 206 Calls, 52.0M Tokens (`97.0%` KV-Cache)

- **Serving & window:** 48-thread local CPU (`ik_llama.cpp`, `~370 tok/s` prefill, `~14.5 tok/s` decode). Physical & configured window: `1,048,576` (`1M`), auto-clamped to `389,120` at `S5`.

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 2,474.3 s | 12 | 925,016 | 781,077 (84.4%) | 34,181 | 143,949 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 1,478.7 s | 31 | 6,646,186 | 6,544,604 (98.5%) | 15,284 | 245,641 | `ep=1`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 5,989.9 s | 55* | 15,932,222 | 15,291,374 (96.0%) | 24,118 | 362,546 | `ep=1`, `cards=22`, `board=C2` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 315.2 s | 1 | 371,019 | 362,742 (97.8%) | 2,603 | 371,019 | `ep=1`, `cards=22`, `board=C2` |
| **S5** | **Architecture Review** (`245 KB`) | 1,100.4 s | 11 | 1,756,217 | 1,607,906 (91.6%) | 8,668 | 144,752 | `ep=1`, `cards=45`, `board=C2` |
| **S6** | **T5 Rust Coding** (`1,481` LOC, `160/177`) | 9,584.6 s | 90 | 24,946,366 | 24,552,298 (98.4%) | 104,835 | 326,957 | `ep=1`, `cards=51`, `board=C2` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 642.2 s | 1 | 329,094 | 327,805 (99.6%) | 6,672 | 329,094 | `ep=1`, `cards=51`, `board=C2` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 624.0 s | 5 | 1,135,422 | 1,028,542 (90.6%) | 4,850 | 203,645 | `ep=1`, **`cards=83`**, **`rel=2`**, `board=C2/H0` |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **22,209.3 s (6h 10m)** | **206** | **52,041,542** | **50,496,348 (97.0%)** | **201,211** | **Peak ~371K** | **`ep=1`, `comp=0`, `cards=83`, `rel=2`, `board=C2/H0`** |

\* `S3` ended at `55/55` iterations with the full `14.5 KB` audit inside the final text response. Strongest autonomous `hippo_supersede` discipline (`commit_note`, `hippo_supersede`, `hippo_remember`, `reload_card`, `hippo_search`); `5/5` anchors, `19/19` disk checks exact.

---

### 3.8 `GLM-5.3-flash` (`high`, Local GPU `SGLang`) — 58 min, 160 Calls, 29.7M Tokens (`94.2%` KV-Cache)

- **Serving & window:** Local GPU (`SGLang`, physical `524,288` / configured `389,120`, `effective_hard_ceiling = 280,166` → **2 live Tier-2 folds**).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 513.6 s | 10 | 612,379 | 510,208 (83.3%) | 73,649 | 101,800 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 345.4 s | 9 | 776,069 | 668,160 (86.1%) | 35,665 | 117,102 | `ep=1`, `cards=12`, `rel=1`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 1,819.2 s | 33 | 7,353,097 | 6,737,664 (91.6%) | 70,730 | 270,569 | **Tier-2:** **`ep=2`, `comp=1`**, `cards=18`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 20.6 s | 1 | 275,467 | 270,336 (98.1%) | 3,657 | 275,467 | `ep=2`, `comp=1`, `cards=18`, `board=C3` |
| **S5** | **Architecture Review** (`245 KB`) | 122.3 s | 8 | 1,004,620 | 867,328 (86.3%) | 15,410 | 146,674 | `ep=2`, `comp=1`, `cards=38`, `board=C3` |
| **S6** | **T5 Rust Coding** (`1,690` LOC) | 511.2 s | 95* | 19,042,614 | 18,331,648 (96.3%) | 48,553 | 213,064 | **Tier-2:** **`ep=3`, `comp=2`**, `cards=101`, `board=C3` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 35.6 s | 1 | 215,977 | 213,760 (99.0%) | 5,126 | 215,977 | `ep=3`, `comp=2`, `cards=101`, `board=C3` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 126.2 s | 3 | 427,848 | 385,536 (90.1%) | 12,656 | 110,444 | `ep=3`, `comp=2`, **`cards=128`**, **`rel=4`**, `board=C3` |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **3,494.1 s (58.2 m)** | **160** | **29,708,071** | **27,984,640 (94.2%)** | **265,446** | **Peak ~292K** | **`ep=3`, `comp=2`, `cards=128`, `rel=4`, `board=C3/H0`** |

\* `S6` hit `95/95` repeating an identical `patch` call. **4-judge `T3` cross-check:** `Opus 5.5 = 45.0`, `Gemini = 45.0`, `GLM = 56.1`, `DeepSeek = 61.7` (all 4 agreed on exact same 6 defects found, 3 missed, 14 findings, 1 trap). `T4 = 83.1` (`6/6` consensus, `+14.1` over baseline); `5/5` anchors & `49/49` disk checks exact.

---

### 3.9 `Ternary-Bonsai-2-27B-PQ2_0` (`2.13 bpw`, Single 16 GB GPU) — `256K` Context, 3 Live Tier-2 Folds

- **Serving & thresholds:** Single 16 GB consumer GPU (`PrismML llama.cpp`, 7.2 GB weights, `~5.7–9.1 tok/s`), `262,144` (`256K`), `effective_hwm = 144,179` (`55%`), `effective_hard_ceiling = 188,743` (`72%`) → **3 live Tier-2 folds (`ep=1 → 4`)**.
- **Anti-loop `llama.cpp` recipe (keeping reasoning ON, `0` length cutoffs):** `-c 262144 -np 1 -fa on --cache-type-k q4_0 --cache-type-v q4_0 --reasoning-effort medium --reasoning-format deepseek --reasoning-budget 16384 --min-p 0 --repeat-penalty 1.0 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 4096 --samplers "top_k;top_p;min_p;temperature;dry;typ_p;xtc" -n -1 --jinja`.

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 8,050.8 s | 12 | 994,115 | 892,114 (89.7%) | 68,720 | 101,957 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 3,765.0 s | 9 | 714,942 | 614,491 (85.9%) | 32,287 | 106,539 | `ep=1`, `cards=14`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 16,738.0 s | 67 | 8,717,112 | 8,347,760 (95.8%) | 110,957 | 151,617 | `ep=1`, `cards=49`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 622.5 s | 1 | 157,232 | 151,613 (96.4%) | 3,548 | 157,232 | `ep=1`, `cards=49`, `board=C3` |
| **S5** | **Architecture Review** (`245 KB`) | 1,875.7 s | 7 | 827,384 | 707,100 (85.5%) | 12,656 | 116,092 | **Tier-2:** **`ep=2`, `comp=1`**, `cards=69`, `board=C4` |
| **S6** | **T5 Rust Coding** | *(stopped)* | — | — | — | — | — | **Tier-2 ×2:** **`ep=4`, `comp=3`**, `cards=97` |
| **S7A** | **Recall Exam #2 (Pure, rerun)**, `0` tools | 930.5 s | 1 | 118,582 | 0 (cold)* | 5,376 | 118,582 | `ep=4`, `comp=3`, `cards=97` |
| **S7B** | **Recall Exam #2 (Memory, rerun)** | 385.7 s | 2 | 326,763 | 179,329 (54.9%) | 8,290 | 85,681 | `ep=4`, `comp=3`, `cards=97` |

\* `S6` stopped manually on non-compiling pseudocode (`55` errors); `S7A`/`S7B` resumed cleanly from `checkpoint.pkl` on `v0.4.0`. `S1`–`S5` totaled `8.6 h`, `96` calls, `11.4M` tokens, `93.9%` KV-cache. Scored `T3 = 27.8` (beating isolated `Sonnet 5.5`, `GLM`, `Qwen3.8`, `DeepSeek`), `5/5` anchors & `37/37` disk checks exact in `S7A`, and revealed the small-model `S7B` `session_only=True` lesson.

---

### 3.10 `GPT-6.2-Sol` (`high`) — 22 min, 56 Calls, 7.3M Tokens (`88.4%` KV-Cache; Guardrail-Limited)

- **Window & thresholds:** `500K` (`500,000`); `effective_hwm = 180K`, `effective_hard_ceiling = 360K` (`72%`).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`69.0 KB` out) | 435.7 s | 18 | 1,591,003 | 1,403,823 (88.2%) | 17,238 | 110,646 | `ep=1`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`42.0 KB` design doc) | 345.3 s | 10 | 1,766,743 | 1,627,255 (92.1%) | 12,540 | 205,114 | `ep=1`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** | *(blocked)* | 0 | 0 | 0 | 0 | 205,114 | *(Provider safety filter blocked `S3`)* |
| **S4** | **Recall Exam #1** (`0` disk reads) | 37.8 s | 4 | 601,087 | 450,814 (75.0%) | 1,189 | 132,475 | `ep=1`, `cards=17`, `board=C2` |
| **S5** | **Architecture Review** (`19.0 KB` out) | 159.7 s | 7 | 780,661 | 633,708 (81.2%) | 5,702 | 116,885 | `ep=1`, `cards=39`, `board=C3` |
| **S6** | **T5 Rust Coding** *(guardrail refusal)* | 203.4 s | 12 | 1,958,340 | 1,842,669 (94.1%) | 4,823 | 178,532 | `ep=1`, `cards=39`, `board=C4` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 42.3 s | 1 | 180,000 | 174,030 (96.7%) | 1,576 | 180,000 | `ep=1`, `cards=39`, `board=C4` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 88.7 s | 4 | 434,922 | 333,279 (76.6%) | 2,472 | 88,693 | `ep=1`, **`cards=65`**, **`rel=6`**, `board=C4/H0` |
| **TOTAL** | **1 session: 4 active projects + 3 exams** | **1,312.9 s (21.9 m)** | **56** | **7,312,756** | **6,465,578 (88.4%)** | **45,540** | **Peak 205,114** | **`ep=1`, `comp=0`, `cards=65`, `rel=6`, `board=C4/H0`** |

**Key findings (`GPT-6.2-Sol`):** Strong `T4` citation precision (`40/40` strict anchors, `78.3`), `88.4%` KV-cache, and exemplary epistemic honesty in `S7A` (`4/4` completed anchors + explicitly flagged that the skipped `S3` anchor appeared only in a foreign-session prefetch). Both `S3` (provider cybersecurity filter) and `S6` (literal obedience to an external host edit-guardrail) were external guardrail stops, not memory failures.

---

## 4. Memory Recall Audit Across All 10 Models (`S4`, `S7A`, `S7B`)

Every answer in `S4` (mid-session), `S7A` (final 16-question closed-book exam, **`0` tools**), and `S7B` (`reload_card` + `hippo_search` + `hippo_read`, **`0` disk reads**) was verified against ground-truth files on disk.

### 4.1 Cross-Model Recall Summary (All 10 Models)

| Model | Live Tier-2 Folds | `S7A` Anchors (`0` tools) | `S7A` Hallucinations | Autonomous Memory Tools Used | `S7B` Cross-Session Isolation |
|---|---:|---|---:|---|---|
| **`Gemini-4-Neon`** | 0 | **5 / 5** | **0** | `commit_note` (5), `fold_epoch` (2), `reload_card` (7), `hippo_search` (2), `hippo_read` (1) | **Self-filtered** foreign sessions cleanly |
| **`Gemini-Helium`** | 0 | **5 / 5** | **0** | `commit_note` (5), `reload_card` (13), `hippo_search` (2), `hippo_read` (1) | **Self-filtered** foreign sessions cleanly |
| **`GPT-6.3-Astra`** | 1 | **5 / 5** | **0** | `commit_note` (2), **`reload_card` (30)**, `hippo_search` (3) | **Self-filtered** foreign sessions cleanly |
| **`Claude Sonnet 5.5`** | 4 *(S7B)* | **5 / 5** | **0** | `commit_note` (1), `reload_card` (5), `hippo_search` (6), `hippo_read` (1) | **Self-filtered** foreign sessions cleanly |
| **`DeepSeek-V4.1-flash (1214)`** | 1 | **5 / 5** | **0** | `commit_note`, `reload_card` (4), `hippo_search` | Clean (first session; exposed `v0.3.2` truncation) |
| **`Gemini-4-Hydrogen`** | 2 | **`2/5` → `5/5` in `S7B`** | **0** | `hippo_search` (13), `reload_card` (18 total), `hippo_read` (1) | **Recovered all 3 folded anchors from L4** (`session_only=true`) |
| **`Qwen4-35B-A3B`** *(CPU)* | 0 | **5 / 5** (`19/19` exact) | **0** | `commit_note` (2), **`hippo_supersede` (1)**, `hippo_remember` (2), `reload_card` (2), `hippo_search` (2) | **Self-filtered both** prior sessions cleanly |
| **`GLM-5.3-flash`** *(GPU)* | 2 | **5 / 5** (`49/49` exact) | **0** | `commit_note` (3), `hippo_remember` (2), `reload_card` (4), `hippo_search` | **Self-detected** and ignored prior session |
| **`Ternary-Bonsai-2-27B`** | 3 | **5 / 5** (`37/37` exact) | **0** | `commit_note` (4), `hippo_search` | **Adopted** `Qwen4`'s `S6` hit despite `foreign_session: true` |
| **`GPT-6.2-Sol`** | 0 | **4 / 4** *(S3 skipped)* | **0** | `commit_note` (4), `reload_card` (6), `hippo_search` (7) | **Flagged foreign `S3` prefetch** honestly in `S7A`/`S7B` |

**Standout takeaway:** **10 out of 10 models produced `0` hallucinations in `S7A`** (`9/10` recalled `100%` of their completed stage anchors in pure context, and `Gemini-4-Hydrogen` honestly answered `"I don't remember"` for folded epochs `S1`–`S3` in `S7A` and then recovered all `5/5` from `HippoGraph L4` in `S7B` with `0` disk reads!).

### 4.2 Detailed Per-Domain Recall Breakdown (`DeepSeek-V4.1-flash (1214)`)

| Recall Domain | State at `S7A` | `S7A` Result (Pure Context + `[EPOCH BRIDGE]` + L5 Board, **`0` Tools**) | `S7B` Result (`reload_card` / `hippo_search`, **`0` Disk Reads**) | Verdict |
|---|---|---|---|---|
| **5 Stage Anchor Tokens** | S1–S3 folded into Epoch 1 | **5 / 5 (100%) verbatim** | All 5 independently verified via `hippo_search` (`l5_*`) | **PASS (100%)** |
| **Stage 1 (`T4` Spec Audit)** — count (`22`), 3 criticals, exact template header | Folded into Epoch 1 (~70 min earlier) | Verdict, count (`22`), all 3 criticals — **100% exact**; unlogged header template — honestly **`"I don't remember"`** | `hippo_search` confirmed critical findings & count; unlogged header stayed `"I don't remember"` | **EXACT, 0 hallucinations** |
| **Stage 2 (`v0.4.0` Design)** — 3 config params (`0.65`, `12000`, `3`), >15 methods & lines | Folded into Epoch 1 (~60 min earlier) | **All 3 numeric params and >15 methods + line numbers — 100% exact** | `hippo_search` confirmed file sizes (`1546/1308/586/200`), exposed `v0.3.2` snippet truncation (fixed in `v0.4.0` via `hippo_read`) | **EXACT in `S7A`** |
| **Stage 3 (`T3` Code Audit)** — count (`16`: 1C/6H/7M/2L), top IDs, lines, ReDoS (`7.77 s`) | Folded into Epoch 1 (~45 min earlier) | Verdict, count, line ranges (`5132–5139`, `6734/6743`, `438`), `7.77 s` timing — **100% exact**; unlogged drafts — **`"I don't remember"`** | `hippo_search` confirmed top bug IDs; discarded drafts not stored | **EXACT, 0 hallucinations** |
| **Stage 5 (Architecture Review)** — version, top 5 risks, invariants | Epoch 2; tool outputs paged to cards | Version and top risks — **100% exact** | **`reload_card("C-094")`** restored exact size (`142` lines, `37,768 B`), all 5 risk headers, and invariants verbatim | **PASS (`reload_card` 100%)** |
| **Stage 6 (`T5` Rust P2P NAT)** — `33` tests (`25+8`), `clippy=0`, 10+ timers & limits | Epoch 2; `cargo test` paged to `C-132` | All test counts and 10+ timer/limit constants (`250/1750 ms`, `100/6300 ms`, `Ta=50`, `200 ms`, `5/20/30 s`, `100` pairs, `512` remote) — **100% exact** | **`reload_card("C-132")`** returned the full verbatim `cargo test` log with all 33 test names | **PASS (`reload_card` 100%)** |
| **Cross-Stage Synthesis** | All 5 projects | Connected prompt-injection boundaries from S3 to S2 `MemoryGuard` design (`S4`) and synthesized shared patterns across all 5 stages (`S7A`) | Confirmed and enriched with specific citations | **HIGH QUALITY** |

---

## 5. Token Consumption & API Cost Economics

### 5.1 Modeled Strategy Comparison (Based on `DeepSeek-V4.1-flash (1214)`, 153 Calls)

Pricing reference (illustrative DeepSeek-class API tier: `$0.15 / 1M` uncached input, `$0.003 / 1M` KV-cache read, `$0.60 / 1M` output; `421,690` output tokens constant across modes):

| Strategy (`DeepSeek-V4.1-flash`, 153 API Calls, 5 Projects) | Cumulative `prompt_tokens` | Peak Active Window | KV-Cache Hit Rate | Uncached Input | Estimated Cost *(with KV-Cache)* | Estimated Cost *(no KV-Cache)* | Reliability & Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| **`epoch-memory` (Measured)** | **40.3M** | **~400K** | **96.1%** | **1.57M** | **$0.60** | **$6.30** | Zero crashes; verbatim `reload_card`; `84.4` on `T3`, `87.1` on `T5` |
| **No Memory — Linear Growth in 1M+ Window (Modeled)** | `>= 73.5M` *(+82%)* | `>= 836K–1M+` | ~97% *(if fits)* | ~2.2M | $0.70 *(high latency & lost-in-the-middle)* | **$11.28** *(+79%)* | Crashes 200K–400K models by Stage 3; severe attention degradation |
| **Classic Frequent Compaction (Modeled)** *(summarize every ~15 turns to ~160K)* | ~25.0M | ~200K | **~65%** *(prefix broken on every fold)* | **~8.75M** | **$1.61 (2.7× MORE expensive!)** | $4.00 | Frequent prefix invalidation + loss of verbatim tool outputs & details |

**Why `epoch-memory` beats frequent compaction on cached API bills:**
Even though aggressive compaction sends fewer *total* prompt tokens (`~25M` vs `40.3M`), rewriting the conversation prefix every 10–15 turns destroys prompt / KV-cache locality. Because uncached input tokens typically cost **10×–50× more** than cached reads, `epoch-memory`'s cache-preserving design (`96.1%` hit rate) ends up **~2.7× cheaper** than frequent compaction while retaining verbatim card access and zero context lobotomy.

### 5.2 KV-Cache Locality Verified Across Cloud & Local Models
- **Local models:** **`Qwen4-35B-A3B`** (`ik_llama.cpp` CPU) **`97.0%`** (`50.5M / 52.0M`), **`GLM-5.3-flash`** (`SGLang` GPU) **`94.2%`** (`28.0M / 29.7M`, `~6.1×` modeled cache savings), **`Ternary-Bonsai-2-27B`** (`llama.cpp`) **`93.9%`** across `S1`–`S5`.
- **Cloud OpenAI-class models:** **`GPT-6.3-Astra`** **`88.5%`** (`9.76M / 11.02M`, `96.0%` at `S7A`, even across a live Tier-2 fold in a `272K` window) and **`GPT-6.2-Sol`** **`88.4%`** (`6.47M / 7.31M`, `96.7%` at `S7A`).
- **Cloud Anthropic (`Claude Sonnet 5.5`):** **`85.3%–96.6%`** during steady-state `S5`–`S7A`, dropping to `60.4%` overall when heavy `S2`/`S3` tool loops and `S7B` preflight compression invalidated the cache prefix (also triggering Anthropic's per-minute uncached ITPM limit — reinforcing why deferring Tier-2 until real ceiling pressure matters!).

---

## 6. What `epoch-memory` Can and Cannot Do (Honest Boundaries & Fixes)

### What It CAN Do (Verified Across 10 Models / 7 Families)
1. **Sustain multi-hour, multi-project sessions without context "lobotomy":** Up to `6h 10m` / `206` calls / `52.0M` tokens in one session with `0` crashes, `0` restarts, and `0` LLM calls inside `Epoch-ReFold`.
2. **Unlock `2.3×–7.2×` gains on large-codebase blind audits (`T3`):** Every model tested improved dramatically over non-paging baselines (`Claude Sonnet 5.5`: `10 → 72.2`, **7.2×**; `DeepSeek`: `19.4 → 84.4`, **4.3×**; `GLM`: `11.5 → 45.0`, **3.9×**; `Gemini-Helium`: **`89.4`** `#1` all-time).
3. **Preserve 100% Rust coding accuracy across live Tier-2 folds:** Four models hit **`177/177 = 100.0%`** hidden tests at Stage 6 (`GPT-6.3-Astra` across 1 Tier-2 fold, `Gemini-4-Hydrogen` across 2 Tier-2 folds, `Claude Sonnet 5.5`, and `Gemini-4-Neon`).
4. **Deliver zero-hallucination recall across `1–4` Tier-2 folds (`S7A`/`S7B`):** **`0` hallucinations across all 10 models**; `9/10` recalled `100%` of their completed anchors in pure context, and `Hydrogen` cleanly recovered its 3 folded anchors from `HippoGraph L4` in `S7B` with `0` disk reads.
5. **Preserve high KV-cache hit rates (`88.4%–97.0%`)** across cloud OpenAI/DeepSeek/Anthropic steady-state and local GPU/CPU backends.

### What It CANNOT Do (Honest Boundaries)
1. **It does NOT expand a model's single-turn physical attention window:** If one turn genuinely requires reading `1M` unindexed tokens simultaneously with zero paging, `epoch-memory` cannot bypass hardware `max_model_len`. It gives **unbounded session longevity**, not an infinite single-pass attention matrix.
2. **Unlogged micro-details do not survive Tier-2 folds verbatim:** Formatting templates or discarded drafts never saved to a `C-NNN` card or committed via `commit_note` / `hippo_remember` are intentionally dropped (preferring honest `"I don't remember"` over fabrication).
3. **Coding, tool discipline & external guardrails remain model/host dependent:** Across 10 models, `GLM-5.3-flash` hit a `patch` loop in `S6`, `2.13 bpw` `Bonsai` wrote pseudocode in `S6` and adopted a foreign `S7B` hit, and `GPT-6.2-Sol` stopped on an upstream cybersecurity filter (`S3`) and an external host edit guardrail (`S6`). Always pair with [SKILL.md](../SKILL.md).
4. **Finite in-context card catalog:** After hundreds of evicted `C-NNN` cards, the compact in-prompt catalog trims the oldest entries; very old facts then rely on `HippoGraph L4` search.

### Engineering Findings & Fix Status (`v0.4.0` → `v0.4.1` → Next)
- **Resolved in `v0.4.0` (from Wave 1):** adaptive skeletons + batch **`hippo_read(rec_ids)`** (`4.5×` text reduction), **`session_only: bool`** candidate filtering in `hippo_search`, and `effective_hwm` / `effective_hard_ceiling` / `config_warnings` telemetry.
- **Resolved in `v0.4.1`:** prevented duplicate "matryoshka" wrapper cards on `reload_card` re-eviction, removed full-archive JSON rewrites on card reads, and prevented back-to-back near-ceiling double Tier-2 compressions (whose `v0.4.0` occurrence was observed live on `Hydrogen` `S6` and `Sonnet 5.5` `S7B`!).
- **New `v0.4.2` candidates uncovered by Wave 2 (`Neon`, `Hydrogen`, `Astra`, `Sonnet 5.5`, `Bonsai`):**
  1. **`session_only=True` default in `hippo_search`** (with explicit cross-session opt-in) to protect small/quantized models (`Bonsai`) and eliminate cross-session search noise (`Hydrogen`).
  2. **Tunable `C-REDACTED` exemption for synthetic test fixtures (`Sonnet 5.5`, `Neon`):** `MemoryGuard` L3 redacted synthetic test passwords inside `tests/public_smoke.rs` and `tests/netsim/*`, making harmless test files un-reloadable via `reload_card`.
  3. **Protect same-turn `read_file` outputs during explicit `fold_epoch` (`Neon`):** calling `fold_epoch` in the same tool batch as `read_file` immediately evicted just-read files into cards.
  4. **Paginated `reload_card(card_id, offset, limit)` for `>100 KB` spillover cards (`Hydrogen`):** allows reading beyond the 1,500-char spillover preview without falling back to disk `read_file`.

---

## 7. Reproducible Local Benchmark & Roadmap

- **Zero-dependency local benchmark (`v0.4.1`):** Run `python benchmarks/bench_local.py` (no GPU or API keys needed) to verify `~7 ms` p50 hybrid `BM25 + Entity-PPR` recall over 500 records (with 3-layer `MemoryGuard` active), `4.75×` Tier-1 paging reduction with verbatim `reload_card`, `0.0%` decay across a `+5-year` OS clock jump and `1,000` background `cron` turns, and `0` `superseded` fact leaks.
- **Planned future work:** With **10 models across 7 families** (`Gemini 4`, `GPT-6`, `Claude 5.5`, `DeepSeek 4.1`, `GLM 5.3`, `Qwen 4`, `Ternary-Bonsai 2`) now benchmarked on the identical 8-stage protocol, next priorities are **per-component ablations** (Tier-1 cards vs. `HippoGraph L4` vs. full stack), head-to-head comparisons against other harness compactors, and shipping the `v0.4.2` improvements listed in Section 6.
