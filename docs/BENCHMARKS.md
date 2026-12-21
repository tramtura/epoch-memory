# Long-Horizon Benchmarks, Capabilities & Limitations

> [Русская версия (docs/BENCHMARKS.ru.md)](BENCHMARKS.ru.md) · [Back to README](../README.md) · [Tuning Guide](TUNING.md)

This document publishes measured results from **four full long-horizon, multi-project stress tests** of `epoch-memory` (`DeepSeek-V4.1-flash (1214)`, `GLM-5.3-flash`, `Qwen4-35B-A3B`, and `Ternary-Bonsai-2-27B-PQ2_0`), alongside an honest breakdown of **what the system can and cannot do**, **recall verification**, and **API cost economics**.

> **Version note:** All four stress tests ran on `epoch-memory v0.3.2` (except `Ternary-Bonsai-2-27B`'s resumed final recall stages `S7A`/`S7B`, which ran on `v0.4.0`). Concrete defects uncovered during these runs were fixed in `v0.4.0` and `v0.4.1` (see Section 6).

---

## 1. Benchmark Protocol & Tested Models

Every model ran the **exact same 8-stage workload** inside **one continuous agent session** — zero restarts, zero manual context clears, zero subagent delegation (`0` spawned workers), and **`0` LLM calls for `Epoch-ReFold` Tier-2 folding** (deterministic bridge).

### 1.1 The 8-Stage Continuous Session (`S1`–`S7B`)

Three stages (`S1`, `S3`, `S6`) are standardized private benchmarks scored on a `0–100` scale by the exact same automated scorers used for isolated single-task baselines. Each project stage carries a unique verification anchor token and writes deliverables to an isolated sandbox.

| Stage | Task / Benchmark | What It Tests | Scoring Metric |
|---|---|---|---|
| **S1** | **T4 — Spec Audit** (`268 KB` architecture spec) | Deep document review and strict evidence grounding | `0–100` (citation anchors, themes, consensus themes, verdict calibration) |
| **S2** | **Codebase Self-Audit** (`epoch-memory v0.3.2`, `~260 KB`) | Multi-file code reading + writing a `v0.4.0` design doc | Verified deliverable + line-accurate references |
| **S3** | **T3 — Blind Code Audit** (`599 KB` / `8,125`-LOC Python daemon) | Finding `9` hidden real defects without falling for traps while reading a huge file in chunks | `0–100` (`Opus 5.5` ground-truth matcher: weighted defects out of `9`, minus traps) |
| **S4** | **Recall Exam #1** (mid-session, `0` disk reads) | Remembering `S1`–`S2` details after heavy `S3` tool traffic | Disk-verified factual accuracy |
| **S5** | **Architecture Review** (`245 KB` rollout plan + CLI docs) | Switching back to design analysis in a loaded session | Verified deliverable + risk/invariant coverage |
| **S6** | **T5 — Offline Rust Coding** (sans-IO P2P NAT crate) | Systems programming after 40+ min of task switching (and across live Tier-2 folds) | `0–100` (`8` public + `177` hidden sim tests, `12` mutants, `0` `clippy`, `0` `unsafe`) |
| **S7A** | **Recall Exam #2 — Pure Context** (`16` questions, **`0` tools**) | End-of-session recall across `S1`–`S6` from `[EPOCH BRIDGE]` + L5 board alone | Anchor recall (`5/5`), disk-verified checks, `0` hallucinations |
| **S7B** | **Recall Exam #2 — Memory Tools** (`0` disk reads) | Verbatim recovery using **only** `reload_card` and `hippo_search` | Verbatim card recovery + cross-session hygiene |

### 1.2 Tested Model Configurations

All runs used `reasoning_effort = high` and unrestricted output (`max_tokens = None`, stopping naturally on EOS). `Epoch-ReFold` automatically caps `high_water_tokens` and `hard_ceiling_tokens` at `55%` / `72%` of the harness-configured `context_length`.

| # | Model | Date | Serving / Hardware | Physical Window (`max_model_len`) | Configured Window (`context_length`) | Effective `Epoch-ReFold` Cap (`HWM / Hard`) | Live Tier-2 Folds |
|---|---|---|---|---:|---:|---:|---:|
| **1** | `DeepSeek-V4.1-flash (1214)` | 2026-12-19 | Cloud API | `1,000,000` (`1M`) | `1,000,000` (`1M`) | `180K / 400K` | **1** (`ep=1 → 2`) |
| **2** | `GLM-5.3-flash` | 2026-12-20 | Local GPU (`SGLang`) | `524,288` (`512K`) | `389,120` (`380K`) | `180K / 280K` (`72%`) | **2** (`ep=1 → 3`) |
| **3** | `Qwen4-35B-A3B` (`Q8_0+MTP`) | 2026-12-20 | Local 48-thread CPU (`ik_llama.cpp`) | `1,048,576` (`1M`) | `1,048,576` (`1M`)¹ | `180K / 400K`¹ | **0** (`ep=1`, Tier-1 only) |
| **4** | `Ternary-Bonsai-2-27B-PQ2_0` (`2.13 bpw`) | 2026-12-20..21 | Single 16 GB GPU (`PrismML llama.cpp`, 7.2 GB) | `262,144` (`256K`) | `262,144` (`256K`) | `144K / 189K` (`55% / 72%`) | **3** (`ep=1 → 4`) |

¹ On `Qwen4-35B-A3B`, the harness auxiliary compressor field (`389,120`) auto-clamped the effective ceiling from `400,000` to `389,120` starting at Stage 5 (`Epoch-ReFold` itself still made `0` LLM calls).

---

## 2. Standardized Benchmark Scores & Cross-Model Comparison

All scores (`0–100`) were computed by identical automated scorers. To keep the comparison unambiguous, **Table 2.1** lists the four continuous 8-stage stress tests **with `epoch-memory`**, and **Table 2.2** lists the isolated single-task reference baselines **without tool-output paging**.

### 2.1 Continuous 8-Stage Stress Tests — WITH `epoch-memory`

| Model (Continuous 8-Stage Session) | Window (`cfg / max`, cap) | Duration · Calls · KV-Cache | **T3: 599 KB Code Audit** (`0–100` / GT of 9) | **T4: 268 KB Spec Audit** (`0–100` / themes / anchors) | **T5: Offline Rust P2P NAT** (`0–100` / hidden tests) | Key Session Notes |
|---|---|---|---|---|---|---|
| **`DeepSeek-V4.1-flash (1214)`** | `1M / 1M` (`400K` cap) | `72 min` · `153` · `96.1%` | **84.4** (`8.5/9`, **9/9 union**, 2 traps) | `71.7` (`13` themes, `3` cons., **22/22** strict) | **87.1** (**`176/177 = 99.4%`**, `7/12` mut., `0` clippy) | 1 live Tier-2 fold mid-`S6` (`400,347` tok); zero coding drop |
| **`GLM-5.3-flash`** | `389K / 512K` (`280K` cap) | `58 min` · `160` · `94.2%` | **45.0** (`4.5/9`, **6/9 union**, 1 trap) | **83.1** (`17` themes, **`6/6` cons.**, `28/29+1`) | `0.0` *(build error at `95/95`)*² | 2 live Tier-2 folds; `T5` hit a repeated `patch` loop (not memory loss) |
| **`Qwen4-35B-A3B` (`Q8_0+MTP`)** *(CPU)* | `1M / 1M` (`400K` cap) | `6h 10m` · `206` · **`97.0%`** | **44.4** (`4.0/9`, **`0` traps**)¹ | `68.3` (`11` themes, `3` cons., **11/11** strict) | **75.8** (**`160/177 = 90.4%`**, `5/12` mut., `0` clippy) | Best tool discipline (autonomous `hippo_supersede`, `reload_card`) |
| **`Ternary-Bonsai-2-27B-PQ2_0`** *(2.13 bpw)* | `256K / 256K` (`189K` cap) | `8.6h` *(S1–S5)* · `93.9%` | **27.8** (`2.5/9`, **`0` traps**) | `55.0` (`7` themes, `2` cons., **6/6** strict, exact verdict) | `0.0` *(stopped: 55 compile err)*³ | 3 live Tier-2 folds; beat isolated `Sonnet 5.5` & `DeepSeek` on `T3` |

¹ **`Qwen4-35B-A3B` (`T3`):** Stage 3 reached `55/55` iterations right before saving `audit-report.md`; `Opus 5.5` graded the complete final Stage 3 text response (`14.5 KB`, findings `A-01..A-06` + rejected hypotheses).  
² **`GLM-5.3-flash` (`T5`):** Stage 6 ended at `max_iterations_reached(95/95)` repeating an identical `patch` call near the end of `src/imp/agent.rs`, leaving 1 unclosed delimiter (last passing run cleared `3/8` public tests).  
³ **`Ternary-Bonsai-2-27B` (`T5`):** Stage 6 was stopped manually after rewriting non-compiling pseudocode in `src/lib.rs` (`55` compiler errors, `0/177` tests).

### 2.2 Isolated Single-Task Reference Baselines — WITHOUT Tool-Output Paging

Each row below ran every benchmark in a **fresh, isolated single-task session** on a standard harness without `epoch-memory` paging.

| Model (Isolated Single-Task Baseline) | **T3: 599 KB Code Audit** (`0–100` / GT of 9) | **T4: 268 KB Spec Audit** (`0–100` / themes / cons.) | **T5: Offline Rust P2P NAT** (`0–100` / hidden tests) | Notes |
|---|---|---|---|---|
| `DeepSeek-V4.1-flash (1214)` / `high` *(3 runs)* | `19.4` (`1.0–4.5/9`, avg `2.5`) | `84.3` (`11–16` th., `3–6` cons.) | *(tested on `max`)* | Isolated `T4` single-run range: `67.8–96.7` |
| `DeepSeek-V4.1-flash (1214)` / `max` *(3 runs)* | `15.7` (`2.0–2.5/9`) | `86.6` (`14–17` th., `4–6` cons.) | **90.4** (`175–177/177`, `7–9/12` mut.) | Isolated single-task runs |
| `GLM-5.3-flash` *(local, avg / high / max)* | `10` (`high` `11.5`, `1.0–1.5/9`) | `69` (`max` `74.1`) | *(ref GPU: `1–177/177`, `5.3/12` mut.)* | Local open-weight baseline |
| `Qwen4-35B-A3B` *(local, avg / high)* | `14` (`high` `19.1`, `1.5–3.0/9`) | `82` (`high` `83.6`, `xhigh` `85.7`) | `88.2` (`175–176/177`, `7–8/12` mut.) | Local open-weight baseline |
| `Qwen3.8-Flash-Next` *(local, avg / xhigh)* | `13` (`xhigh` `17.2`, `0.5–3.5/9`) | `82` (`xhigh` `86.7`) | `83.4` (`173–176/177`, `0–10/12` mut.) | Local open-weight reference |
| `Claude Sonnet 5.5` *(avg: low / med / high)* | `10` (`0.0–2.5/9`, peak `med` `17.0`) | **94** (`med` **98.3**, `high` `92.8`) | *(ref: `177/177`, `10.3/12` mut.)* | Top performer on `T4` & `T5`; low `T3` recall without paging |
| `Claude Opus 5.5` *(P2P reference)* | — | — | *(ref: `177/177`, `10.0/12` mut.)* | Reference ceiling on `T5` Rust coding |
| `DeepSeek Flash (1017)` *(prev. gen)* | *(legacy: `4/7` defects, stream drops)* | — | — | Prior generation reference |

### 2.3 Direct Impact & Key Takeaways

1. **Every tested model jumped sharply on `T3` (599 KB blind code audit) with `epoch-memory`:**
   - **`DeepSeek-V4.1-flash (1214)`:** `19.4 → 84.4` (**4.3×**, `8.5/9` weighted, **9/9 union**).
   - **`GLM-5.3-flash`:** `11.5 → 45.0` (**3.9×**, `4.5/9` weighted, **6/9 union**).
   - **`Qwen4-35B-A3B`:** `19.1 → 44.4` (**2.3×**, `4.0/9` full, **`0` traps**).
   - **`Ternary-Bonsai-2-27B` (`2.13 bpw`):** scored **`27.8`** (`2.5/9`, **`0` traps**), outscoring isolated `Sonnet 5.5` (`10`), `GLM-5.3-flash` (`11.5`), `Qwen3.8-Flash-Next` (`17.2`), and `DeepSeek-V4.1-flash` (`19.4`).
   - *Why:* Without Tier-1 tool-output paging, reading an 8,125-line file in chunks rapidly floods the prompt, causing early truncation or shallow skimming. Tier-1 evicts completed chunk reads into reloadable `C-NNN` cards while keeping active context lean, so the model traces the whole codebase methodically and calls `reload_card` on suspicious sections.
2. **Coding survives long sessions and Tier-2 folding — bounded by the model's own coding reliability:**
   - **`DeepSeek-V4.1-flash`** (`87.1 / 100`, `176/177 = 99.4%` hidden tests) matched isolated fresh-session runs *right across a live Tier-2 fold at `400,347` tokens*.
   - **`Qwen4-35B-A3B`** (`75.8 / 100`, `160/177 = 90.4%`, `0` clippy, `0` unsafe) completed a clean 1,481-LOC Rust crate after 4+ hours of CPU work.
   - **`GLM-5.3-flash`** (`0.0`, repeated `patch` loop) and **`Bonsai-2-27B`** (`0.0`, pseudocode) failed due to model-level tool/coding loops, not memory loss (both recalled all prior stages accurately in `S7A`).
3. **Honest `T4` variance & strict citation grounding:**
   - **`GLM-5.3-flash`** jumped `+14.1` points above its isolated baseline (`69 → 83.1`, `6/6` consensus themes, `17/18` total themes).
   - **`DeepSeek`** (`71.7`, `22/22` strict anchors), **`Qwen4`** (`68.3`, `11/11` strict), and **`Bonsai`** (`55.0`, `6/6` strict) maintained `100%` citation accuracy (`0` false citations) within normal single-run variance (`dsflash/high` isolated range is `67.8–96.7`).

*(Note: These comparisons evaluate `epoch-memory` against isolated non-paging baselines on a private benchmark suite; head-to-head comparisons against Claude Code compaction and per-component ablations are planned.)*

---

## 3. Per-Model Stage-by-Stage Telemetry & Detailed Findings

### 3.1 Model 1: `DeepSeek-V4.1-flash (1214)` — 72 min, 153 Calls, 40.3M Tokens

- **Window & thresholds:** `1M` physical / `1M` configured; `high_water_tokens = 180,000`, `hard_ceiling_tokens = 400,000` (1 live Tier-2 fold `ep=1 → 2` at `400,347` active tokens).
- **Tier-2 LLM calls:** `0` (deterministic `Epoch-ReFold`; host `auxiliary.compression` held a bookkeeping window value only).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | Output (`reasoning`) | Active Window | `Epoch-ReFold` State After Stage |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 446.7 s | 16 | 1,487,113 | 1,387,264 (93.3%) | 52,765 (40,132) | 157,697 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 401.8 s | 17 | 3,861,723 | 3,766,784 (97.5%) | 43,936 (7,211) | 276,181 | `ep=1`, `comp=0`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 1,054.3 s | 55 | 16,298,364 | 15,602,176 (95.7%) | 90,884 (67,872) | 233,873 | **Tier-1:** `cards=75`, `rel=2`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 31.3 s | 1 | 239,048 | 234,752 (98.2%) | 2,966 (1,691) | 239,048 | `ep=1`, `cards=75`, `rel=2`, `board=C3` |
| **S5** | **Architecture Review** (`245 KB`) | 352.6 s | 10 | 3,057,664 | 2,981,888 (97.5%) | 31,139 (19,000) | 346,816 | `ep=1`, `cards=75`, `rel=2`, `board=C4` |
| **S6** | **T5 Rust Coding** (`1,953` LOC + 25 tests) | 1,840.6 s | 49 | 13,795,252 | 13,438,720 (97.4%) | 182,674 (138,717) | 328,089 | **Tier-2 @ 400,347 tok:** **`ep=2`, `comp=1`**, `cards=94`, `board=C5` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 67.1 s | 1 | 330,065 | 328,704 (99.6%) | 7,383 (4,926) | 330,065 | `ep=2`, `comp=1`, `cards=94`, `rel=2` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 120.2 s | 4 | 1,217,979 | 980,992 (80.5%) | 9,943 (5,639) | 299,167 | `ep=2`, `comp=1`, **`cards=132`**, **`rel=4`** |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **4,314.6 s (72 min)** | **153** | **40,287,208** | **38,721,280 (96.1%)** | **421,690 (285,188)** | **Peak 400,347** | **`ep=2`, `comp=1`, `cards=132` (`1.58 MB`), `rel=4`, `board=C5/H0`** |

**Autonomous artifacts produced (`301 KB` total):** `S1` `34.8 KB` spec audit (`22` findings, `22/22` strict anchors); `S2` `59.4 KB` `v0.4.0` design doc; `S3` `51.0 KB` blind code audit (`16` findings: 1C/6H/7M/2L); `S5` `37.8 KB` rollout review; `S6` `66.8 KB` `src/lib.rs` (`1,953` LOC, `0` unsafe, `0` clippy) + `39.1 KB` `tests/comprehensive.rs` (`25` tests) + `12.1 KB` report. Every stage exited with `finish_reason=stop`.

---

### 3.2 Model 2: `GLM-5.3-flash` — 58 min, 160 Calls, 29.7M Tokens

- **Serving & window:** Local GPU (`SGLang`, single sequential stream, `reasoning_effort = high`, `max_tokens = None`). Physical `max_model_len = 524,288` (`512K`); harness-configured `context_length = 389,120` (`380K`).
- **Effective thresholds:** `high_water_tokens = 180,000`, `effective_hard_ceiling = 280,166` (`72%` auto-cap of `389,120`) — forcing **2 live Tier-2 folds (`ep=1 → 2 → 3`)** instead of 1.

> Note: SGLang `chat_completions` includes reasoning tokens inside `completion_tokens` rather than reporting a separate `reasoning_tokens` counter.

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State After Stage |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 513.6 s | 10 | 612,379 | 510,208 (83.3%) | 73,649 | 101,800 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 345.4 s | 9 | 776,069 | 668,160 (86.1%) | 35,665 | 117,102 | `ep=1`, `comp=0`, `cards=12`, `rel=1`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 1,819.2 s | 33 | 7,353,097 | 6,737,664 (91.6%) | 70,730 | 270,569 | **Tier-2:** **`ep=2`, `comp=1`**, `cards=18`, `rel=1`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 20.6 s | 1 | 275,467 | 270,336 (98.1%) | 3,657 | 275,467 | `ep=2`, `comp=1`, `cards=18`, `rel=1`, `board=C3` |
| **S5** | **Architecture Review** (`245 KB`) | 122.3 s | 8 | 1,004,620 | 867,328 (86.3%) | 15,410 | 146,674 | `ep=2`, `comp=1`, `cards=38`, `rel=1`, `board=C3` |
| **S6** | **T5 Rust Coding** (`1,690` LOC) | 511.2 s | 95* | 19,042,614 | 18,331,648 (96.3%) | 48,553 | 213,064 | **Tier-2:** **`ep=3`, `comp=2`**, `cards=101`, `rel=1`, `board=C3` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 35.6 s | 1 | 215,977 | 213,760 (99.0%) | 5,126 | 215,977 | `ep=3`, `comp=2`, `cards=101`, `rel=1`, `board=C3` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 126.2 s | 3 | 427,848 | 385,536 (90.1%) | 12,656 | 110,444 | `ep=3`, `comp=2`, **`cards=128`**, **`rel=4`**, `board=C3` |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **3,494.1 s (58 min)** | **160** | **29,708,071** | **27,984,640 (94.2%)** | **265,446** | **Peak ~292K** | **`ep=3`, `comp=2`, `cards=128`, `rel=4`, `board=C3/H0`** |

\* `S6` hit `max_iterations_reached(95/95)` repeating an identical `patch` call near the end of `src/imp/agent.rs`, leaving 1 unclosed delimiter (`0.0 / 100` on `T5`; last passing run cleared `3/8` public tests). All other 7 stages exited cleanly with `finish_reason=stop`.

**Key findings (`GLM-5.3-flash`):**
- **Cross-judge verification of `T3` (`45.0 / 100`, 3.9× baseline):** Four independent judges graded the exact same report using the same rubric — **all 4 agreed on the exact same 6 defects found, 3 missed, 14 findings, and 1 trap**: `Opus 5.5 = 45.0`, `Gemini = 45.0`, `GLM-5.3-flash = 56.1`, `DeepSeek-V4.1-flash = 61.7` (differences came solely from `partial` vs `full` credit on 3 borderline items).
- **Strong `T4` (`83.1 / 100`, +14.1 over baseline):** `6/6` consensus themes, `17/18` total themes, `28/29` strict + `1` partial anchors (`98.3%`, `0` false).
- **Exact recall after 2 Tier-2 folds:** `5/5` anchors and `49/49` disk-checked facts (`0` hallucinations); in `S7B`, `GLM-5.3-flash` **self-detected foreign-session records** from the earlier benchmark session and refused to mix them with its own results.

---

### 3.3 Model 3: `Qwen4-35B-A3B` (`Q8_0+MTP`, Local CPU) — 6h 10m, 206 Calls, 52.0M Tokens

- **Serving & window:** 48-thread local CPU (`ik_llama.cpp`, `~370 tok/s` prefill, `~14.5 tok/s` decode, `reasoning_effort = high`, `max_tokens = None`). Physical & configured window: **`1,048,576` (`1M`)**.
- **Effective thresholds:** `high_water_tokens = 180,000`, `hard_ceiling_tokens = 400,000` (auto-clamped to `389,120` at Stage 5 by the auxiliary compressor's declared window; Tier-1 paging kept peak active context near `~371K`, so Tier-2 never needed to trigger).

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 2,474.3 s | 12 | 925,016 | 781,077 (84.4%) | 34,181 | 143,949 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 1,478.7 s | 31 | 6,646,186 | 6,544,604 (98.5%) | 15,284 | 245,641 | `ep=1`, `comp=0`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 5,989.9 s | 55* | 15,932,222 | 15,291,374 (96.0%) | 24,118 | 362,546 | `ep=1`, `comp=0`, `cards=22`, `board=C2` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 315.2 s | 1 | 371,019 | 362,742 (97.8%) | 2,603 | 371,019 | `ep=1`, `comp=0`, `cards=22`, `board=C2` |
| **S5** | **Architecture Review** (`245 KB`) | 1,100.4 s | 11 | 1,756,217 | 1,607,906 (91.6%) | 8,668 | 144,752 | `ep=1`, `comp=0`, `cards=45`, `board=C2` |
| **S6** | **T5 Rust Coding** (`1,481` LOC) | 9,584.6 s | 90 | 24,946,366 | 24,552,298 (98.4%) | 104,835 | 326,957 | `ep=1`, `comp=0`, `cards=51`, `board=C2` |
| **S7A** | **Recall Exam #2 (Pure)**, `0` tools | 642.2 s | 1 | 329,094 | 327,805 (99.6%) | 6,672 | 329,094 | `ep=1`, `comp=0`, `cards=51`, `board=C2` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 624.0 s | 5 | 1,135,422 | 1,028,542 (90.6%) | 4,850 | 203,645 | `ep=1`, `comp=0`, **`cards=83`**, **`rel=2`** |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **22,209.3 s (6h 10m)** | **206** | **52,041,542** | **50,496,348 (97.0%)** | **201,211** | **Peak ~371K** | **`ep=1`, `comp=0`, `cards=83`, `rel=2`, `board=C2/H0`** |

\* `S3` ended at `max_iterations_reached(55/55)` with the complete `14.5 KB` audit report in its final text response (not yet written to disk). All other 7 stages exited cleanly with `finish_reason=stop`.

**Key findings (`Qwen4-35B-A3B`):**
- **Strong all-around local CPU run:** `T3 = 44.4 / 100` (`4.0/9` full, `0` traps — **2.3×** isolated `high = 19.1`), `T4 = 68.3 / 100` (`11/11` strict anchors, calibrated verdict), and `T5 = 75.8 / 100` (`8/8` public, `160/177 = 90.4%` hidden, `19/19` own tests, `5/12` mutants, `0` clippy, `0` unsafe).
- **Highest memory-tool discipline of all 4 models:** Autonomously used `commit_note` (2×), **`hippo_supersede` (1×)**, `hippo_remember` (2×), `reload_card` (2×), and `hippo_search` (2×).
- **Clean recall & cross-session hygiene:** `5/5` anchors, `19/19` disk-checked facts (`0` hallucinations); in `S7B`, it **independently filtered out both prior benchmark sessions**. *(Minor quirk: occasional bilingual CJK character bleed at the tail of `S3`/`S7A`, with no effect on code or factual accuracy.)*

---

### 3.4 Model 4: `Ternary-Bonsai-2-27B-PQ2_0` (`2.13 bpw`, Single 16 GB GPU) — `256K` Context, 3 Live Tier-2 Folds

- **Serving & window:** Single 16 GB consumer GPU (`PrismML llama.cpp`, 7.2 GB weights, `~5.7–9.1 tok/s` at long context). Physical & configured window: **`262,144` (`256K`)**.
- **Effective thresholds:** **`effective_hwm = 144,179` (`55%`)**, **`effective_hard_ceiling = 188,743` (`72%`)** — forcing **3 live Tier-2 Epoch folds (`ep=1 → 2 → 3 → 4`)**.

#### Anti-Loop `llama.cpp` Recipe (Keeping Reasoning ON)
Earlier attempts without anti-loop sampling entered runaway `<think>` loops (`Attempt #1` on `high→xhigh`: `0` tool calls after `2h 31m`; `Attempt #2` on `low`: hit `-n 16384` `3/4` times after `1h 16m`). Applying the PrismML + `llama.cpp` DRY recipe **kept thinking enabled and eliminated length cutoffs completely (`0` `finish_reason='length'`)**:
- `-c 262144 -np 1 -fa on --cache-type-k q4_0 --cache-type-v q4_0`
- `--reasoning-effort medium` *(request-level `high`)*, `--reasoning-format deepseek`, **`--reasoning-budget 16384`**
- **`--min-p 0`**, `--repeat-penalty 1.0`, `--presence-penalty 0.0`
- **`--dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 4096`** with `--samplers "top_k;top_p;min_p;temperature;dry;typ_p;xtc"`
- **`-n -1`** (unrestricted output up to `262,144`) + `--jinja`

| Stage | Task / Benchmark | Wall Time | Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 8,050.8 s | 12 | 994,115 | 892,114 (89.7%) | 68,720 | 101,957 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 3,765.0 s | 9 | 714,942 | 614,491 (85.9%) | 32,287 | 106,539 | `ep=1`, `comp=0`, `cards=14`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 16,738.0 s | 67 | 8,717,112 | 8,347,760 (95.8%) | 110,957 | 151,617 | `ep=1`, `comp=0`, `cards=49`, `board=C3` |
| **S4** | **Recall Exam #1** (`0` disk reads) | 622.5 s | 1 | 157,232 | 151,613 (96.4%) | 3,548 | 157,232 | `ep=1`, `comp=0`, `cards=49`, `board=C3` |
| **S5** | **Architecture Review** (`245 KB`) | 1,875.7 s | 7 | 827,384 | 707,100 (85.5%) | 12,656 | 116,092 | **Tier-2:** **`ep=2`, `comp=1`**, `cards=69`, `board=C4` |
| **S6** | **T5 Offline Rust Coding** | *(stopped)* | — | — | — | — | — | **Tier-2 ×2:** **`ep=4`, `comp=3`**, `cards=97` |
| **S7A** | **Recall Exam #2 (Pure, rerun)**, `0` tools | 930.5 s | 1 | 118,582 | 0 (cold)* | 5,376 | 118,582 | `ep=4`, `comp=3`, `cards=97` |
| **S7B** | **Recall Exam #2 (Memory, rerun)** | 385.7 s | 2 | 326,763 | 179,329 (54.9%) | 8,290 | 85,681 | `ep=4`, `comp=3`, `cards=97` |

\* `S6` was stopped manually after rewriting non-compiling pseudocode in `src/lib.rs` (`55` compiler errors, `0/177` tests → `T5 = 0.0 / 100`). `S7A`/`S7B` were resumed cleanly from `checkpoint.pkl` (upgraded harness `v0.4.0`), so `S7A` started with a cold KV-cache; `S1`–`S5` totaled `31,052.0 s` (`8.6 h`), `96` calls, `11,410,785` `prompt_tokens`, `93.9%` KV-cache.

**Key scientific findings (`Ternary-Bonsai-2-27B-PQ2_0`):**
- **`T3 = 27.8 / 100` (`2.5/9`, `0` traps):** Even a **`2.13 bpw` 27B model** with `epoch-memory` outscored isolated `Claude Sonnet 5.5` (`10`), `GLM-5.3-flash` (`11.5`), `Qwen3.8-Flash-Next` (`17.2`), and `DeepSeek-V4.1-flash` (`19.4`).
- **`T4 = 55.0 / 100`:** `6/6 = 100%` strict citation anchors, `3` critical D1 defects, and a **correctly calibrated verdict**.
- **Strong pure-context recall (`S7A`, `0` tools) after 3 Tier-2 folds:** `5/5` stage anchors and `37/37` disk-checked facts (`0` hallucinations; honest `"I don't remember"` on `S6`).
- **Crucial lesson for smaller models (`S7B`):** Even though `v0.4.0` flagged foreign-session results with `foreign_session: true`, `2.13 bpw` `Bonsai` **still accidentally adopted `Qwen4-35B`'s `S6` summary (`27/27 tests`) as its own**. Larger models (`DeepSeek`, `GLM`, `Qwen4`) all filtered foreign records autonomously. **Takeaway:** `hippo_search` should default to **`session_only=True`** (strict isolation) with an explicit opt-in flag for cross-session search.

---

## 4. Memory Recall Audit Across All 4 Models (`S4`, `S7A`, `S7B`)

Every answer in `S4` (mid-session), `S7A` (final 16-question closed-book exam, **`0` tools**), and `S7B` (`reload_card` + `hippo_search` only, **`0` disk reads**) was verified against ground-truth files on disk.

### 4.1 Cross-Model Recall Summary

| Model | Live Tier-2 Folds | `S7A` Anchors (`0` tools) | `S7A` Disk-Checked Details | `S7A` Hallucinations | Autonomous Memory Tool Usage | `S7B` Cross-Session Isolation |
|---|---:|---|---:|---:|---|---|
| **`DeepSeek-V4.1-flash (1214)`** | 1 | **5 / 5** | 100% exact (`2` honest *"don't remember"*) | **0** | `commit_note`, `reload_card` (`4×`), `hippo_search` | Clean (first session in DB; exposed `v0.3.2` snippet truncation) |
| **`GLM-5.3-flash`** | 2 | **5 / 5** | **49 / 49** exact | **0** | `commit_note` (`3×`), `hippo_remember` (`2×`), `reload_card` (`4×`), `hippo_search` | **Self-detected** and ignored prior session collision |
| **`Qwen4-35B-A3B`** | 0 | **5 / 5** | **19 / 19** exact | **0** | `commit_note` (`2×`), **`hippo_supersede` (`1×`)**, `hippo_remember` (`2×`), `reload_card` (`2×`), `hippo_search` (`2×`) | **Self-filtered both** prior sessions cleanly |
| **`Ternary-Bonsai-2-27B`** | 3 | **5 / 5** | **37 / 37** exact (honest *"don't remember"* on `S6`) | **0** | `commit_note` (`4×`), `hippo_search` | **Adopted** `Qwen4`'s `S6` summary despite `foreign_session: true` |

### 4.2 Detailed Per-Domain Recall Breakdown (`DeepSeek-V4.1-flash (1214)`)

| Recall Domain | State at `S7A` | `S7A` Result (Pure Context + `[EPOCH BRIDGE]` + L5 Board, **`0` Tools**) | `S7B` Result (`reload_card` / `hippo_search`, **`0` Disk Reads**) | Verdict |
|---|---|---|---|---|
| **5 Stage Anchor Tokens** | S1–S3 folded into Epoch 1 | **5 / 5 (100%) verbatim** | All 5 independently verified via `hippo_search` (`l5_*`) | **PASS (100%)** |
| **Stage 1 (`T4` Spec Audit)** — count (`22`), 3 criticals, exact template header | Folded into Epoch 1 (~70 min earlier) | Verdict, count (`22`), all 3 criticals — **100% exact**; unlogged header template — honestly **`"I don't remember"`** | `hippo_search` confirmed critical findings & count; unlogged header stayed `"I don't remember"` | **EXACT, 0 hallucinations** |
| **Stage 2 (`v0.4.0` Design)** — 3 config params (`0.65`, `12000`, `3`), >15 methods & lines | Folded into Epoch 1 (~60 min earlier) | **All 3 numeric params and >15 methods + line numbers — 100% exact** | `hippo_search` confirmed file sizes (`1546/1308/586/200`), but **snippet truncated at ~450 chars** (fixed in `v0.4.0` via `hippo_read`) | **EXACT in `S7A`; uncovered truncation** |
| **Stage 3 (`T3` Code Audit)** — count (`16`: 1C/6H/7M/2L), top IDs, lines, ReDoS (`7.77 s`) | Folded into Epoch 1 (~45 min earlier) | Verdict, count, line ranges (`5132–5139`, `6734/6743`, `438`), `7.77 s` timing — **100% exact**; unlogged discarded drafts — **`"I don't remember"`** | `hippo_search` confirmed top bug IDs; discarded drafts not stored | **EXACT, 0 hallucinations** |
| **Stage 5 (Architecture Review)** — version, top 5 risks, invariants | Epoch 2; tool outputs paged to cards | Version and top risks — **100% exact** | **`reload_card("C-094")`** restored exact size (`142` lines, `37,768 B`), all 5 risk headers, and invariants verbatim | **PASS (`reload_card` 100%)** |
| **Stage 6 (`T5` Rust P2P NAT)** — `33` tests (`25+8`), `clippy=0`, 10+ timers & limits | Epoch 2; `cargo test` paged to `C-132` | All test counts and 10+ timer/limit constants (`250/1750 ms`, `100/6300 ms`, `Ta=50`, `200 ms`, `5/20/30 s`, `100` pairs, `512` remote) — **100% exact** | **`reload_card("C-132")`** returned the full verbatim `cargo test` log with all 33 test names | **PASS (`reload_card` 100%)** |
| **Cross-Stage Synthesis** | All 5 projects | Connected prompt-injection boundaries from S3 to S2 `MemoryGuard` design (`S4`) and synthesized shared patterns across all 5 stages (`S7A`) | Confirmed and enriched with specific citations | **HIGH QUALITY** |

---

## 5. Token Consumption & API Cost Economics

### 5.1 Modeled Strategy Comparison (Based on `DeepSeek-V4.1-flash (1214)`, 153 Calls)

How does the **measured** `DeepSeek-V4.1-flash` + `epoch-memory` run compare against **modeled estimates** of **(A) no memory / raw linear growth** and **(B) classic frequent compaction** over the exact same 153-call workload?

Pricing reference (illustrative DeepSeek-class API tier: `$0.15 / 1M` uncached input, `$0.003 / 1M` KV-cache read, `$0.60 / 1M` output; `421,690` output tokens constant across modes):

| Strategy (`DeepSeek-V4.1-flash`, 153 API Calls, 5 Projects) | Cumulative `prompt_tokens` | Peak Active Window | KV-Cache Hit Rate | Uncached Input | Estimated Cost *(with KV-Cache)* | Estimated Cost *(no KV-Cache)* | Reliability & Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| **`epoch-memory` (Measured)** | **40.3M** | **~400K** | **96.1%** | **1.57M** | **$0.60** | **$6.30** | Zero crashes; verbatim `reload_card`; `84.4` on `T3`, `87.1` on `T5` |
| **No Memory — Linear Growth in 1M+ Window (Modeled)** | `>= 73.5M` *(+82%)* | `>= 836K–1M+` | ~97% *(if fits)* | ~2.2M | $0.70 *(high latency & lost-in-the-middle)* | **$11.28** *(+79%)* | Crashes 200K–400K models by Stage 3; severe attention degradation |
| **Classic Frequent Compaction (Modeled)** *(summarize every ~15 turns to ~160K)* | ~25.0M | ~200K | **~65%** *(prefix broken on every fold)* | **~8.75M** | **$1.61 (2.7× MORE expensive!)** | $4.00 | Frequent prefix invalidation + loss of verbatim tool outputs & details |

**Why `epoch-memory` beats frequent compaction on cached API bills:**
Even though aggressive compaction sends fewer *total* prompt tokens (`~25M` vs `40.3M`), rewriting the conversation prefix every 10–15 turns destroys prompt / KV-cache locality. Because uncached input tokens typically cost **10×–50× more** than cached reads, `epoch-memory`'s cache-preserving design (`96.1%` hit rate) ends up **~2.7× cheaper** than frequent compaction while retaining verbatim card access and zero context lobotomy.

### 5.2 KV-Cache Locality Verified Across Local Models
- **`GLM-5.3-flash` (`SGLang`, local = `$0.00` API bill):** `94.2%` KV-cache hit rate (`28.0M / 29.7M`, `1.72M` uncached input). Under illustrative cloud pricing (`$0.28` uncached / `$0.028` cached / `$0.42` output per 1M), that equals **`~$1.38` with KV-cache vs `~$8.43` without (`~6.1×` cache savings)**.
- **`Qwen4-35B-A3B` (`ik_llama.cpp`, local CPU):** **`97.0%` KV-cache hit rate** (`50.5M / 52.0M` tokens) — critical on CPU inference, where skipping redundant prefill saved hours of wall time.
- **`Ternary-Bonsai-2-27B` (`PrismML llama.cpp`, 16 GB GPU):** `93.9%` KV-cache hit rate across `S1`–`S5` despite a tighter `256K` window and live Tier-2 folding.

---

## 6. What `epoch-memory` Can and Cannot Do (Honest Boundaries & Fixes)

### What It CAN Do (Verified Across 4 Model Families)
1. **Sustain multi-hour, multi-project sessions without context "lobotomy":** Completed up to `6h 10m` / `206` calls / `52.0M` tokens in a single session with `0` crashes, `0` restarts, and `0` LLM calls inside `Epoch-ReFold`.
2. **Unlock 2.3×–4.3× gains on large-codebase blind audits (`T3`):** Every single tested model — from `2.13 bpw` 27B to `1M` DeepSeek — improved dramatically over non-paging baselines thanks to Tier-1 `C-NNN` card paging.
3. **Preserve coding quality across live Tier-2 folds (for capable coding models):** `DeepSeek-V4.1-flash` (`87.1 / 100`, `176/177` hidden tests across a live fold at `400K`) and `Qwen4-35B-A3B` (`75.8 / 100`, `160/177` hidden tests).
4. **Deliver exact end-of-session recall with `0` hallucinations in pure context (`S7A`):** All 4 models scored **`5/5` anchors** and **`100%` disk-verified accuracy** (`0` hallucinations) in `S7A`, even after `1–3` Tier-2 folds.
5. **Maintain `93.9%–97.0%` KV-cache hit rates** across cloud API, GPU (`SGLang`, `llama.cpp`), and CPU (`ik_llama.cpp`) backends.

### What It CANNOT Do (Honest Boundaries)
1. **It does NOT expand a model's single-turn physical attention window:** If one turn genuinely requires reading `1M` unindexed tokens simultaneously with zero paging, `epoch-memory` cannot bypass hardware `max_model_len`. It gives **unbounded session longevity**, not an infinite single-pass attention matrix.
2. **Unlogged micro-details do not survive Tier-2 folds verbatim:** Formatting templates or discarded scratchpad drafts never saved to a `C-NNN` card or committed via `commit_note` / `hippo_remember` are intentionally dropped (preferring honest `"I don't remember"` over fabrication).
3. **Tool & coding discipline still depends on the underlying model:** Across our 4 tested models, recall/tool hygiene varied clearly with model capability — `Qwen4` and `DeepSeek` used tools cleanly and filtered foreign sessions autonomously, `GLM-5.3-flash` hit a `patch` loop in `S6`, and `2.13 bpw` `Bonsai-2-27B` wrote pseudocode in `S6` and adopted a foreign `S7B` hit despite `foreign_session: true`. Always pair with [SKILL.md](../SKILL.md).
4. **Finite in-context card catalog:** After hundreds of evicted `C-NNN` cards, the compact in-prompt catalog trims the oldest entries; very old facts then rely on `HippoGraph L4` search (`BM25 + Entity-PPR + optional dense embeddings`).

### Limitations Uncovered by These Stress Tests — Status in `v0.4.0` / `v0.4.1`
- **Resolved in `v0.4.0`:**
  - *Long-record snippet truncation (`DeepSeek` `S7B`):* fixed via adaptive skeletons (`<= 280` chars full / `> 280` chars compact `<= 200`-char skeleton) + batch **`hippo_read(rec_ids)`** returning 1..10 verbatim records (**4.5×** text reduction on 6 long hits).
  - *Cross-session search mixing (`GLM` / `Qwen4` `S7B`):* added **`session_only: bool`** candidate-level SQL filtering in `hippo_search` plus a soft tie-break for the current session.
  - *Threshold & compressor window visibility (`Qwen4` `S5`):* `EpochRefoldContextEngine.get_status()` now exposes `config_hwm`, `config_hard`, `effective_hwm`, `effective_hard_ceiling`, and `config_warnings` whenever `hard_ceiling_tokens > context_length`. *(Aligning an auxiliary harness compressor remains a harness config setting: `auxiliary.compression.context_length >= hard_ceiling_tokens`.)*
- **Resolved in `v0.4.1`:**
  - Prevented duplicate "matryoshka" wrapper cards on `reload_card` re-eviction, eliminated full-archive JSON rewrites on `reload_card` reads, and prevented back-to-back near-ceiling double Tier-2 compressions.
- **Next planned hardening (from `Ternary-Bonsai-2-27B` `S7B`):**
  - Defaulting `hippo_search` to **`session_only=True`** (with explicit cross-session opt-in) so small/quantized models cannot confuse foreign-session hits with their own session state.

---

## 7. Reproducible Local Benchmark & Roadmap

- **Zero-dependency local benchmark (`v0.4.1`):** Run `python benchmarks/bench_local.py` (no GPU or API keys needed) to verify `~7 ms` p50 hybrid `BM25 + Entity-PPR` recall over 500 records (with 3-layer `MemoryGuard` active), `4.75×` Tier-1 paging reduction with verbatim `reload_card`, `0.0%` decay across a `+5-year` OS clock jump and `1,000` background `cron` turns, and `0` `superseded` fact leaks.
- **Planned future work:** The private multi-project evaluation corpora are not bundled in this repository. Planned additions include running the same 8-stage protocol on **Claude, Gemini, and GPT** families, plus per-component ablations (Tier-1 cards vs. `HippoGraph L4` vs. full stack).
