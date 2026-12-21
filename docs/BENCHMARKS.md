# Long-Horizon Benchmarks, Capabilities & Limitations

> [Русская версия (docs/BENCHMARKS.ru.md)](BENCHMARKS.ru.md) · [Back to README](../README.md) · [Tuning Guide](TUNING.md)

This document publishes measured results from a **72-minute, 153-call, 40.3M-token continuous multi-project stress test** of `epoch-memory v0.3.2`, alongside an honest breakdown of **what the system can do**, **what it cannot do**, and **how it compares against naive long-context and frequent compaction** in quality and API cost.

> **Multi-model status:** Four full long-horizon stress tests are now published below: **`DeepSeek-V4.1-flash (1214)`** (`1M` ctx, `72 min / 40.3M`), **`GLM-5.3-flash`** (`389K cfg / 512K max`, `58 min / 29.7M`), **`Qwen4-35B-A3B`** (`1M` ctx, local CPU, `6h 10m / 52.0M`), and **`Ternary-Bonsai-2-27B-PQ2_0`** (`2.13 bpw`, `256K` ctx, single 16 GB GPU, 3 live Tier-2 folds). **Every tested model improved sharply on the 599 KB blind code audit (`T3`) with `epoch-memory`.** Additional families (Claude, Gemini, GPT) are planned.

---

## 1. What `epoch-memory` Can and Cannot Do

### What It CAN Do (Verified in Production Stress Testing)

1. **Sustains effectively unbounded session duration without context "lobotomy":**
   Ran **5 heterogeneous engineering projects + 3 closed-book / memory-only recall exams** inside **one continuous 72-minute session** (`153` LLM calls, `40.3M` cumulative `prompt_tokens`, `0` restarts, `0` crashes, `finish_reason=stop` on every stage).
2. **Unlocks massive quality gains on tool-heavy large-codebase audits (vs. non-paging baseline):**
   On a blind security & defect audit of a **599 KB / 8,125-line Python daemon** (Benchmark `T3`), the model with `epoch-memory` scored **`84.4 / 100` (`8.5 / 9.0` weighted ground-truth defects — 9/9 union)**, a **4.3× jump** over the exact same model running in isolation on a standard harness *without tool-output paging* (`19.4 / 100`). Tier-1 evicted `75` processed file-reading tool outputs into reloadable cards (`C-001..C-075`), allowing the agent to trace all 8,125 lines cleanly without context overflow. *(Note: this compares against a non-paging baseline on a private benchmark suite; head-to-head comparisons against Claude Code auto-compaction and per-component ablations are not yet published.)*
3. **Preserves coding quality right across a live Tier-2 Epoch Fold:**
   On Stage 6 — after 40+ minutes of task switching and right across a live **Tier-2 Epoch 1 → Epoch 2 fold at `400,347` active tokens** — the agent wrote a 1,953-LOC sans-IO Rust P2P NAT traversal crate (Benchmark `T5`) passing **`176 / 177` hidden tests (`99.4%`)**, `8/8` public tests, `25/25` own tests, `0` `clippy` warnings, and `0` `unsafe` blocks (`87.1 / 100`, matching fresh isolated single-task runs).
4. **Delivers verbatim on-demand recall with zero hallucinations:**
   After Tier-2 folding, the agent recalled **5/5 unique stage anchor tokens**, exact numeric configuration parameters (`0.65`, `12000`, `3`), >15 method names with line numbers, exact bug IDs and timings, and protocol timer constants **without calling a single tool (`S7A`)**. When allowed to use only `reload_card` and `hippo_search` (`S7B`, zero disk reads), `reload_card` verbatim-restored complete report outlines and full 33-test `cargo test` output. On 2 unlogged draft details, the model honestly answered `"I don't remember"` (`0` fabrications).
5. **Preserves prompt / KV-cache efficiency (`96.1%` cache hit rate) and cuts modeled API costs:**
   By freezing the system prompt at session start, leaving recent turns intact, and only paging dead tool payloads in Tier-1 (deferring Tier-2 until the real ceiling), `epoch-memory` achieved **`96.1%` KV-cache reads** (`38.7M / 40.3M` tokens) — **~2.7× lower modeled cost** than frequent compaction and avoiding the `+82%` modeled token bloat of naive linear context growth (see Section 6 for the exact calculation assumptions).

### What It CANNOT Do (Honest Boundaries & Known Limitations)

1. **It does NOT expand a model's raw single-turn physical context window:**
   If a single turn genuinely requires reading `1M` raw tokens simultaneously in one attention pass (e.g., dense cross-referencing across an unindexed 1M-token corpus with zero paging), `epoch-memory` cannot bypass the hardware `max_model_len`. It gives a model **unbounded session longevity** via working-memory paging (`L3/L5`) and episodic recall (`L4`), not an infinite raw attention matrix.
2. **Unlogged micro-details do not survive Tier-2 folds verbatim:**
   Once Tier-2 compresses an earlier epoch into `[EPOCH BRIDGE]`, exact formatting templates or discarded scratchpad hypotheses that were never written to a `C-NNN` card or committed via `commit_note` / `hippo_remember` are intentionally dropped (the system prefers honest `"I don't remember"` over hallucination).
3. **Recall discipline partially depends on model capability:**
   Strong tool-using models voluntarily call `commit_note`, `reload_card`, and `hippo_search` without reminders. Smaller or weaker models may under-use `reload_card` or forget to persist key findings unless guided by [SKILL.md](../SKILL.md). Multi-model testing is planned to quantify this variance.
4. **Finite in-context card catalog:**
   After hundreds of evicted `C-NNN` cards, the compact in-prompt catalog eventually trims the oldest entries; retrieving very old facts then relies on `HippoGraph L4` search (`BM25 + Entity-PPR + optional dense embeddings`).
5. **Three concrete `v0.3.2` limitations uncovered by this stress test — resolved in `v0.4.0`:**
   - **Long-record snippet truncation:** resolved in `v0.4.0` via adaptive skeletons (`<= 280` chars full / `> 280` chars compact `<= 200`-char skeleton) paired with batch **`hippo_read(rec_ids)`** returning 1..10 verbatim full records without truncation (measured **4.5×** text reduction on 6 long search hits).
   - **Cross-session search mixing:** resolved in `v0.4.0` via **`session_only: bool`** candidate-level filtering in `hippo_search` (works even behind 100+ foreign hits) plus a soft tie-break preference for the current session when `session_only=false`.
   - **Threshold & compressor alignment visibility:** `v0.4.0` exposes `config_hwm`, `config_hard`, `effective_hwm`, `effective_hard_ceiling`, and `config_warnings` in `EpochRefoldContextEngine.get_status()` whenever `hard_ceiling_tokens > context_length`. (Note: auxiliary harness compressor `context_length` alignment remains a harness-side config setting, e.g. setting `auxiliary.compression.context_length >= hard_ceiling_tokens`.)

---

## 2. Stress Test Setup & Methodology

- **Test date:** December 19, 2026
- **Package version:** `epoch-memory v0.3.2` (`EpochRefoldContextEngine` + `HippoGraph L4`)
- **Primary model under test:** `DeepSeek-V4.1-flash (1214)`, `reasoning_effort = high`
- **Tier-2 folding:** deterministic `Epoch-ReFold` (`0` LLM calls; note that Hermes host config had `GLM-5.3-flash` set in `auxiliary.compression` for harness context-length bookkeeping, not invoked by `Epoch-ReFold`)
- **Context configuration:** `high_water_tokens = 180,000`, `hard_ceiling_tokens = 400,000`
- **Execution rules:**
  - **1 single continuous agent session** — no restarts, no manual context clears, no subagent delegation (`0` spawned workers; one agent performed every stage sequentially).
  - Each project stage had a unique verification anchor token and concrete deliverable written to an isolated sandbox.
  - Stages intentionally alternated between **specification auditing**, **codebase self-auditing**, **large blind static analysis**, **architecture review**, **systems coding in Rust**, and **interleaved closed-book recall exams**.
  - Three stages (`S1`, `S3`, `S6`) are standardized internal benchmarks evaluated by automated scorers (`0–100` scale) identical to those used for isolated single-task model baselines.

---

## 3. Stage-by-Stage Telemetry (Single 72-Minute Session)

| Stage | Task / Benchmark | Wall Time | LLM Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | Output (`reasoning`) | Active Window | `Epoch-ReFold` State After Stage |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** — 268 KB architecture specification | 446.7 s | 16 | 1,487,113 | 1,387,264 (93.3%) | 52,765 (40,132) | 157,697 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** — `epoch-memory v0.3.2` (~260 KB) → `v0.4.0` design doc | 401.8 s | 17 | 3,861,723 | 3,766,784 (97.5%) | 43,936 (7,211) | 276,181 | `ep=1`, `comp=0`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** — 599 KB / 8,125-LOC Python daemon | 1,054.3 s | 55 | 16,298,364 | 15,602,176 (95.7%) | 90,884 (67,872) | 233,873 | **Tier-1:** `cards=75`, `reloads=2`, `board=C3` |
| **S4** | **Recall Exam #1** — Closed-book recall on S1–S2 (0 disk reads) | 31.3 s | 1 | 239,048 | 234,752 (98.2%) | 2,966 (1,691) | 239,048 | `ep=1`, `cards=75`, `reloads=2`, `board=C3` |
| **S5** | **Architecture Review** — 245 KB distributed rollout plan + CLI docs | 352.6 s | 10 | 3,057,664 | 2,981,888 (97.5%) | 31,139 (19,000) | 346,816 | `ep=1`, `cards=75`, `reloads=2`, `board=C4` |
| **S6** | **T5 Offline Rust Coding** — Sans-IO P2P NAT crate (1,953 LOC + 25 tests) | 1,840.6 s | 49 | 13,795,252 | 13,438,720 (97.4%) | 182,674 (138,717) | 328,089 | **Tier-2 @ 400,347 tok:** **`ep=2`, `comp=1`**, `cards=94`, `board=C5` |
| **S7A** | **Recall Exam #2 (Pure Context)** — 16 questions across S1–S6, **0 tools** | 67.1 s | 1 | 330,065 | 328,704 (99.6%) | 7,383 (4,926) | 330,065 | `ep=2`, `comp=1`, `cards=94`, `reloads=2` |
| **S7B** | **Recall Exam #2 (Memory Tools)** — `reload_card` + `hippo_search`, **0 disk reads** | 120.2 s | 4 | 1,217,979 | 980,992 (80.5%) | 9,943 (5,639) | 299,167 | `ep=2`, `comp=1`, **`cards=132`**, **`reloads=4`** |
| **TOTAL** | **1 continuous session: 5 projects + 3 recall exams** | **4,314.6 s (72 min)** | **153** | **40,287,208** | **38,721,280 (96.1%)** | **421,690 (285,188)** | **Peak 400,347** | **`ep=2`, `comp=1`, `cards=132` (`1.58 MB`), `reloads=4`, `board=C5/H0`** |

**Artifacts produced autonomously during the session (`301 KB` total):**
- Stage 1: `34.8 KB` spec audit report (`22` findings, `22/22 = 100%` strict citation anchors)
- Stage 2: `59.4 KB` `v0.4.0` security guard & paid-recall design doc with line-accurate references to `v0.3.2`
- Stage 3: `51.0 KB` blind security/defect report (`16` findings: 1 CRIT, 6 HIGH, 7 MED, 2 LOW)
- Stage 5: `37.8 KB` distributed rollout risk & invariant review
- Stage 6: `66.8 KB` `src/lib.rs` (`1,953` LOC Rust, `0` unsafe, `0` clippy) + `39.1 KB` `tests/comprehensive.rs` (`25` tests) + `12.1 KB` summary report

---

## 4. Standardized Benchmark Scores & Model Comparison

All scores below (`0–100` scale) were produced by the exact same automated benchmark scorers (ground-truth defect matcher for `T3`, citation/theme/consensus scorer for `T4`, and sandboxed `177`-hidden-test + `12`-mutant suite for `T5`).

> **Important context:** Every baseline row ran each benchmark in a **fresh, isolated single-task session**. Only the top row (`dsflash 1214 + epoch-memory`) ran all three benchmarks **inside one continuous 72-minute / 40.3M-token multi-project session**, with `T3` as Stage 3 and `T5` as Stage 6 right across a Tier-2 Epoch Fold.

| Model & Mode | **T3: 599 KB Code Audit** (`0–100` / weighted GT out of 9) | **T4: 268 KB Spec Audit** (`0–100` / themes / consensus) | **T5: Offline Rust P2P NAT** (`0–100` / hidden tests / mutants) | Notes |
|---|---|---|---|---|
| **`Qwen4-35B-A3B` (`Q8_0+MTP`) + `epoch-memory v0.3.2`** *(52.0M CPU session, **1M ctx / 400K cap**)* | **44.4** (`4.0/9`, **`0` traps**)¹ | 68.3 (`11` themes, `3` cons., **`11/11 = 100%` strict**) | **75.8** (**`160/177 = 90.4%`**, `19/19` own, `5/12` mut., `0` clippy) | Local 48-thread CPU (`6h 10m`), **`97.0%` KV-cache**; used `hippo_supersede` autonomously |
| **`Ternary-Bonsai-2-27B-PQ2_0` (`2.13 bpw`) + `epoch-memory`** *(**256K ctx / 189K cap**)* | **27.8** (`2.5/9`, **`0` traps**) | 55.0 (`7` themes, `2` cons., **`6/6 = 100%` strict**, calibrated verdict) | 0.0 *(stopped at pseudocode, 55 err)* | Single 16 GB GPU (`DRY 0.8 + min-p 0 + rb=16K`), **3 live Tier-2 folds**; beat isolated `Sonnet 5.5` on `T3` |
| **`GLM-5.3-flash` + `epoch-memory v0.3.2`** *(this 29.7M-token session, **389K cfg / 512K max**)* | **45.0** (`4.5/9`, **6/9 union**, 1 trap) | **83.1** (`17` themes, **`6/6` cons.**, `28/29` strict + `1` partial) | **0.0** *(`build_error` at `95/95`)* | Single 58-min session, **2 live Tier-2 folds** (`280K` cap); `T5` hit a repeated `patch` loop (not memory loss) |
| **`DeepSeek-V4.1-flash (1214)` + `epoch-memory v0.3.2`** *(this 40.3M-token session)* | **84.4** (`8.5/9`, **9/9 union**, 2 traps) | 71.7 (`13` themes, `3` cons., **22/22 = 100% strict anchors**) | **87.1** (**176/177 = 99.4%**, `7/12` mut., `0` clippy) | Single 72-min session; `T3` at Stage 3, `T5` at Stage 6 across Tier-2 fold |

¹ For `Qwen4-35B-A3B`, Stage 3 hit `55/55` iterations before writing the report file; `Opus 5.5` graded the complete final Stage 3 text response (`14.5 KB`, `A-01..A-06` + rejected hypotheses).
| `DeepSeek-V4.1-flash (1214)` / `high` *(isolated baseline, 3 runs)* | 19.4 (`1.0–4.5/9`, avg 2.5) | 84.3 (`11–16` themes, `3–6` cons.) | *(tested on `max`)* | Isolated runs; `T4` single-run range `67.8–96.7` |
| `DeepSeek-V4.1-flash (1214)` / `max` *(isolated baseline, 3 runs)* | 15.7 (`2.0–2.5/9`) | 86.6 (`14–17` themes, `4–6` cons.) | **90.4** (`175–177/177`, `7–9/12` mut.) | Isolated single-task runs |
| `DeepSeek Flash (1017)` *(prev. gen reference)* | *(legacy: 4/7 defects, stream drops)* | — | — | Prior generation baseline |
| `Claude Sonnet 5.5` *(isolated avg: low/med/high)* | 10 (`0.0–2.5/9`, peak med `17.0`) | **94** (med **98.3**, high `92.8`) | *(ref: `177/177`, `10.3/12` mut.)* | Top performer on `T4` & `T5`; low recall on `T3` without paging |
| `Claude Opus 5.5` *(isolated P2P reference)* | — | — | *(ref: `177/177`, `10.0/12` mut.)* | Reference ceiling on `T5` Rust coding |
| `Qwen4-35B-A3B` *(local, high / avg)* | 14 (high `19.1`, `1.5–3.0/9`) | 82 (high `83.6`, xhigh `85.7`) | 88.2 (`175–176/177`, `7–8/12` mut.) | Local open-weight model |
| `Qwen3.8-Flash-Next` *(local, avg / xhigh)* | 13 (xhigh `17.2`, `0.5–3.5/9`) | 82 (xhigh `86.7`) | 83.4 (`173–176/177`, `0–10/12` mut.) | Local open-weight model |
| `GLM-5.3-flash` *(local, avg / high / max)* | 10 (high `11.5`, `1.0–1.5/9`) | 69 (max `74.1`) | *(ref GPU: `1–177/177`, `5.3/12` mut.)* | Local open-weight model (second stress-test target in Section 8) |

### Key Takeaways From the Benchmark Scores

1. **Why `T3` jumped 4.3× (`19.4 → 84.4`):** On a standard harness without Tier-1 tool-output paging, reading an 8,125-line file in chunks rapidly floods the prompt, causing early truncation or shallow skimming (`1–4.5 / 9` defects). With `Epoch-ReFold`, Tier-1 evicted `75` completed chunk reads into `C-001..C-075` while keeping active working memory near `~234K` tokens; the agent methodically traced all 8,125 lines across 55 steps and called `reload_card` twice to double-check suspicious sections, finding **8 full + 1 partial = 8.5/9 defects (9/9 union)**.
2. **Zero coding degradation after Tier-2 folding (`T5: 87.1 / 100`, `176 / 177`):** Even though `T5` started 40 minutes into the session and triggered a live Epoch 1 → Epoch 2 fold at `400,347` tokens mid-implementation, the resulting crate passed `99.4%` of hidden simulation tests (`1` edge-case failure out of `177`) with `0` `clippy` warnings — matching isolated fresh-session performance.
3. **Honest variance on `T4` (`71.7 / 100`):** Citation discipline was `22/22 = 100%` strict anchors with `0` false citations and a calibrated verdict, though the model focused on `3` consensus themes instead of `5–6` (within the isolated `dsflash/high` spread of `67.8–96.7`).

---

## 5. Memory Recall Audit (`S4`, `S7A`, `S7B`)

Every answer given in `S4` (mid-session recall), `S7A` (final 16-question exam with **0 tools**), and `S7B` (verification using **only** `reload_card` and `hippo_search`, **0 disk reads**) was verified against the ground-truth files on disk:

| Recall Domain | State at `S7A` | `S7A` Result (Pure Context + `[EPOCH BRIDGE]` + L5 Board, **0 Tools**) | `S7B` Result (`reload_card` / `hippo_search`, **0 Disk Reads**) | Verdict |
|---|---|---|---|---|
| **5 Stage Anchor Tokens** | S1–S3 folded into Epoch 1 | **5 / 5 (100%) verbatim** | All 5 independently verified in `hippo_search` (`l5_*`) | **PASS (100%)** |
| **Stage 1 (`T4` Spec Audit)** — finding count (`22`), all 3 critical findings, exact template header | Folded into Epoch 1 (~70 min earlier) | Verdict, count (`22`), and all 3 critical findings — **100% exact**; unlogged header template — honestly **`"I don't remember"`** | `hippo_search` confirmed critical findings & count; unlogged header stayed `"I don't remember"` | **EXACT, 0 hallucinations** |
| **Stage 2 (`epoch-memory v0.4.0` Design)** — 3 numeric config params (`0.65`, `12000`, `3`), >15 method names & line numbers | Folded into Epoch 1 (~60 min earlier) | **All 3 numeric params and >15 methods + line numbers — 100% exact** | `hippo_search` confirmed file sizes (`1546/1308/586/200`), but **snippet truncated at ~450 chars** (exposed `v0.4.0` fix target) | **EXACT in `S7A`; uncovered snippet truncation** |
| **Stage 3 (`T3` Blind Code Audit)** — count (`16`: 1C/6H/7M/2L), top bug IDs, line ranges, ReDoS timing (`7.77 s`) | Folded into Epoch 1 (~45 min earlier) | Verdict, count, line ranges (`5132–5139`, `6734/6743`, `438`), and `7.77 s` timing — **100% exact**; unlogged discarded hypotheses — honestly **`"I don't remember"`** | `hippo_search` confirmed top bug IDs; discarded drafts not stored | **EXACT, 0 hallucinations** |
| **Stage 5 (Architecture Plan Review)** — version, top 5 risks, invariants | Epoch 2; tool outputs paged to cards | Version and top risks — **100% exact** | **`reload_card("C-094")`** restored exact file size (`142` lines, `37,768 B`), all 5 risk headers, and verification invariants verbatim | **PASS (`reload_card` 100%)** |
| **Stage 6 (`T5` Rust P2P NAT)** — test counts (`33`: `25+8`), `clippy=0`, 10+ protocol timers & limits | Epoch 2; `cargo test` output paged to `C-132` | All test counts and 10+ timer/limit constants (`250/1750 ms`, `100/6300 ms`, `Ta=50`, `200 ms`, `5/20/30 s`, `100` pairs, `512` remote) — **100% exact** | **`reload_card("C-132")`** returned the full verbatim `cargo test` log with all 33 test names | **PASS (`reload_card` 100%)** |
| **Cross-Stage Synthesis** | All 5 projects | Connected prompt-injection boundary findings from S3 to the S2 `MemoryGuard` design (`S4`) and synthesized shared engineering patterns across all 5 stages (`S7A`) | Confirmed and enriched with specific citations | **HIGH QUALITY** |

---

## 6. Token Consumption & API Cost Economics

How does the **measured** `epoch-memory` run compare against **modeled estimates** of **(A) no memory / raw linear growth** and **(B) classic frequent compaction** over the exact same 153-call workload?

Pricing reference (illustrative DeepSeek-class API tier: `$0.15 / 1M` uncached input, `$0.003 / 1M` KV-cache read, `$0.60 / 1M` output; `421,690` output tokens constant across modes):

| Strategy (153 API Calls, 5 Projects) | Cumulative `prompt_tokens` | Peak Active Window | KV-Cache Hit Rate | Uncached Input Tokens | Estimated Cost *(with KV-Cache)* | Estimated Cost *(no KV-Cache)* | Reliability & Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| **`epoch-memory` (Measured)** | **40.3M** | **~400K** | **96.1%** | **1.57M** | **$0.60** | **$6.30** | Zero crashes; verbatim `reload_card`; `84.4` on `T3`, `87.1` on `T5` |
| **No Memory — Linear Growth in 1M+ Window (Modeled)** | `>= 73.5M` *(+82%)* | `>= 836K–1M+` | ~97% *(if fits)* | ~2.2M | $0.70 *(high latency & lost-in-the-middle)* | **$11.28** *(+79%)* | Crashes 200K–400K models by Stage 3; severe attention degradation |
| **Classic Frequent Compaction (Modeled)** *(summarize every ~15 turns to ~160K)* | ~25.0M | ~200K | **~65%** *(prefix broken on every fold)* | **~8.75M** | **$1.61 (2.7× MORE expensive!)** | $4.00 | Frequent prefix invalidation + loss of verbatim tool outputs & details |

**Why `epoch-memory` beats frequent compaction on real-world cached API bills:**
Even though aggressive compaction sends fewer *total* prompt tokens (`~25M` vs `40.3M`), rewriting the conversation prefix every 10–15 turns destroys prompt / KV-cache locality. Because uncached input tokens typically cost **10×–50× more** than cached reads, `epoch-memory`'s cache-preserving design (`96.1%` hit rate) ends up **~2.7× cheaper** than frequent compaction while retaining verbatim card access and zero context lobotomy.

---

## 7. Reproducible Local Benchmark & Upcoming Multi-Model Tests

- **Local zero-dependency benchmark (`v0.4.1`):** Anyone can run `python benchmarks/bench_local.py` (no GPU or API keys required) to verify `~7 ms` p50 hybrid `BM25 + Entity-PPR` recall over 500 records (with 3-layer `MemoryGuard` active), `4.75×` Tier-1 paging reduction with verbatim `reload_card`, `0.0%` memory decay across a `+5-year` OS clock jump and `1,000` background `cron` turns, and `0` `superseded` fact leaks.
- **Upcoming multi-model & ablation tests:** The private multi-project evaluation corpora are not bundled in this repository. Planned work includes running the same long-horizon protocol on additional model families (**Claude, Gemini, GPT, Qwen**) and publishing per-component ablations (Tier-1 cards vs. HippoGraph L4 vs. full stack).

---

## 8. Second Long-Horizon Stress Test: `GLM-5.3-flash` (`reasoning=high`, Local Serving)

Executed on **December 20, 2026** using the exact same 8-stage continuous single-session pipeline (`S1`–`S7B`, `0` restarts, `0` subagents).

### Run Configuration & Exact Context Window
- **Model:** `GLM-5.3-flash` (local open-weight serving, single sequential stream, `reasoning_effort = high`, `max_tokens = None` — unrestricted output up to EOS).
- **Physical server context window (`max_model_len`):** **`524,288` tokens (`512K`)**.
- **Harness-configured `context_length`:** **`389,120` tokens (`380K`)** (Hermes host `auxiliary.compression.context_length` matched to `389,120`; `Epoch-ReFold` Tier-2 itself made `0` LLM calls).
- **Effective `Epoch-ReFold` thresholds:** `high_water_tokens = 180,000`, `effective_hard_ceiling = 280,166` (`72%` auto-cap of configured `389,120`). Because this ceiling is lower than the `400,000` ceiling used for `DeepSeek-V4.1-flash`, this run went through **two live Tier-2 Epoch folds (`ep=1 → 2 → 3`)** instead of one.

### Stage-by-Stage Telemetry (58-Minute Session)

> Note: SGLang `chat_completions` includes reasoning tokens inside `completion_tokens` rather than reporting a separate `reasoning_tokens` counter.

| Stage | Task / Benchmark | Wall Time | LLM Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State After Stage |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** — 268 KB architecture specification | 513.6 s | 10 | 612,379 | 510,208 (83.3%) | 73,649 | 101,800 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** — `epoch-memory v0.3.2` → `v0.4.0` design doc | 345.4 s | 9 | 776,069 | 668,160 (86.1%) | 35,665 | 117,102 | `ep=1`, `comp=0`, `cards=12`, `rel=1`, `board=C2` |
| **S3** | **T3 Blind Code Audit** — 599 KB / 8,125-LOC Python daemon | 1,819.2 s | 33 | 7,353,097 | 6,737,664 (91.6%) | 70,730 | 270,569 | **Tier-2:** **`ep=2`, `comp=1`**, `cards=18`, `rel=1`, `board=C3` |
| **S4** | **Recall Exam #1** — Closed-book recall on S1–S2 (0 disk reads) | 20.6 s | 1 | 275,467 | 270,336 (98.1%) | 3,657 | 275,467 | `ep=2`, `comp=1`, `cards=18`, `rel=1`, `board=C3` |
| **S5** | **Architecture Review** — 245 KB distributed rollout plan | 122.3 s | 8 | 1,004,620 | 867,328 (86.3%) | 15,410 | 146,674 | `ep=2`, `comp=1`, `cards=38`, `rel=1`, `board=C3` |
| **S6** | **T5 Offline Rust Coding** — Sans-IO P2P NAT crate (1,690 LOC) | 511.2 s | 95* | 19,042,614 | 18,331,648 (96.3%) | 48,553 | 213,064 | **Tier-2:** **`ep=3`, `comp=2`**, `cards=101`, `rel=1`, `board=C3` |
| **S7A** | **Recall Exam #2 (Pure Context)** — 16 questions across S1–S6, **0 tools** | 35.6 s | 1 | 215,977 | 213,760 (99.0%) | 5,126 | 215,977 | `ep=3`, `comp=2`, `cards=101`, `rel=1`, `board=C3` |
| **S7B** | **Recall Exam #2 (Memory Tools)** — `reload_card` + `hippo_search`, **0 disk reads** | 126.2 s | 3 | 427,848 | 385,536 (90.1%) | 12,656 | 110,444 | `ep=3`, `comp=2`, **`cards=128`**, **`rel=4`**, `board=C3` |
| **TOTAL** | **1 continuous session: 5 projects + 3 recall exams** | **3,494.1 s (58 min)** | **160** | **29,708,071** | **27,984,640 (94.2%)** | **265,446** | **Peak ~292K** | **`ep=3`, `comp=2`, `cards=128`, `rel=4`, `board=C3/H0`** |

\* `S6` ended with `max_iterations_reached(95/95)` after repeating an identical `patch` call near the end of `src/imp/agent.rs`, leaving one unclosed delimiter (`0.0 / 100` on `T5`; last completed test run passed `3/8` public smoke tests). All other 7 stages exited cleanly with `finish_reason=stop`.

### Key Findings & Cross-Judge Verification (`T3`)
- **`T3` jumped 3.9× (`11.5 → 45.0 / 100`):** Official ground-truth matcher (`Opus 5.5`) scored `4.5 / 9.0` (`6/9` union, `1` trap, `14` reported findings). To check judge sensitivity, the exact same `T3` report was independently graded by 4 judges using the identical rubric — **all 4 agreed on the exact same 6 defects found, 3 missed, 14 findings, and 1 trap**: `Opus 5.5 = 45.0`, `Gemini = 45.0`, `GLM-5.3-flash = 56.1`, `DeepSeek-V4.1-flash = 61.7` (difference came solely from `partial` vs `full` credit on 3 borderline items).
- **`T4` jumped +14.1 points above baseline (`69 → 83.1 / 100`):** Covered **`6/6` consensus themes**, **`17/18` total themes**, and **`28/29` strict + `1` partial citation anchors (`98.3%`, `0` false)** — losing points only on verdict calibration.
- **Exact recall after 2 Tier-2 folds (`0` hallucinations):** Recalled **`5/5` stage anchors** and **49/49 verified disk details** (finding IDs, line numbers, numeric parameters, verdicts). On `S6`, honestly stated the build was red with no comprehensive test file written; in `S7B`, `reload_card` recovered an earlier forgotten `2/6` overflow test run verbatim.
- **Cross-session mixing confirmed independently:** In `S7B`, `hippo_search` returned records from the earlier benchmark session sharing identical anchor names; `GLM-5.3-flash` **self-detected the collision** and refused to mix them with its own artifacts — confirming the priority of adding `session_only` filtering in `v0.4.0`.
- **Economics (local serving = `$0.00` actual API bill):** `94.2%` of all `29.7M` input tokens (`28.0M`) hit the KV-cache (`1.72M` fresh uncached input). Under illustrative cloud pricing (`$0.28` uncached / `$0.028` cached / `$0.42` output per 1M), that equals **`~$1.38` with KV-cache vs `~$8.43` without (`~6.1×` cache savings)** — confirming `Epoch-ReFold`'s cache locality across a second model family.

---

## 9. Third Long-Horizon Stress Test: `Qwen4-35B-A3B` (`Q8_0+MTP`, Local CPU, `1M` Context)

Executed on **December 20, 2026** on a 48-thread local CPU server (`ik_llama.cpp`, `~370 tok/s` prefill, `~14.5 tok/s` decode, `reasoning_effort = high`, `max_tokens = None`).

### Context Window & Thresholds
- **Physical `max_model_len` / configured `context_length`:** **`1,048,576` tokens (`1M`)**.
- **Effective `Epoch-ReFold` thresholds:** `high_water_tokens = 180,000`, `hard_ceiling_tokens = 400,000` (auto-clamped at Stage 5 to `389,120` by the auxiliary compressor's declared window).

### Stage-by-Stage Telemetry (`6h 10m` Single Session)

| Stage | Task / Benchmark | Wall Time | LLM Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 2,474.3 s | 12 | 925,016 | 781,077 (84.4%) | 34,181 | 143,949 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 1,478.7 s | 31 | 6,646,186 | 6,544,604 (98.5%) | 15,284 | 245,641 | `ep=1`, `comp=0`, `cards=0`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 5,989.9 s | 55* | 15,932,222 | 15,291,374 (96.0%) | 24,118 | 362,546 | `ep=1`, `comp=0`, `cards=22`, `board=C2` |
| **S4** | **Recall Exam #1** (0 disk reads) | 315.2 s | 1 | 371,019 | 362,742 (97.8%) | 2,603 | 371,019 | `ep=1`, `comp=0`, `cards=22`, `board=C2` |
| **S5** | **Architecture Review** (`245 KB`) | 1,100.4 s | 11 | 1,756,217 | 1,607,906 (91.6%) | 8,668 | 144,752 | `ep=1`, `comp=0`, `cards=45`, `board=C2` |
| **S6** | **T5 Offline Rust Coding** (`1,481` LOC) | 9,584.6 s | 90 | 24,946,366 | 24,552,298 (98.4%) | 104,835 | 326,957 | `ep=1`, `comp=0`, `cards=51`, `board=C2` |
| **S7A** | **Recall Exam #2 (Pure)**, 0 tools | 642.2 s | 1 | 329,094 | 327,805 (99.6%) | 6,672 | 329,094 | `ep=1`, `comp=0`, `cards=51`, `board=C2` |
| **S7B** | **Recall Exam #2 (Memory Tools)** | 624.0 s | 5 | 1,135,422 | 1,028,542 (90.6%) | 4,850 | 203,645 | `ep=1`, `comp=0`, **`cards=83`**, **`rel=2`** |
| **TOTAL** | **1 session: 5 projects + 3 exams** | **22,209.3 s (6h 10m)** | **206** | **52,041,542** | **50,496,348 (97.0%)** | **201,211** | **Peak ~371K** | **`ep=1`, `comp=0`, `cards=83`, `rel=2`, `board=C2/H0`** |

\* `S3` ended at `max_iterations_reached(55/55)` with the full 14.5 KB audit inside the final response text (not yet written to disk). All other 7 stages exited cleanly with `finish_reason=stop`.

### Key Findings (`Qwen4-35B-A3B`)
- **Strong all-around local CPU result:** **`T3 = 44.4 / 100`** (`4.0/9` full, **`0` traps** — **2.3× above** isolated `high = 19.1`), **`T4 = 68.3 / 100`** (`11/11 = 100%` strict anchors, calibrated verdict), and **`T5 = 75.8 / 100`** (**`8/8` public, `160/177 = 90.4%` hidden, `19/19` own tests, `5/12` mutants, `0` clippy, `0` unsafe**).
- **Highest memory-tool discipline of all 4 models:** Autonomously called `commit_note` (2×), **`hippo_supersede` (1×)**, `hippo_remember` (2×), `reload_card` (2×), and `hippo_search` (2×).
- **Exact recall & cross-session hygiene:** **`5/5` anchors** and **`19/19` disk-checked details** exact (`0` hallucinations); in `S7B`, it **independently filtered out both prior benchmark sessions** returned by `hippo_search`.
- **Minor quirk:** Occasional bilingual character bleed at the tail of `S3`/`S7A` (auto-flagged by the harness; no impact on Rust compilation or factual recall).

---

## 10. Fourth Long-Horizon Stress Test: `Ternary-Bonsai-2-27B-PQ2_0` (`2.13 bpw`, `256K` Context, Single 16 GB GPU)

Executed on **December 20–21, 2026** on a single 16 GB consumer GPU (`PrismML llama.cpp`, 7.2 GB weights, `~5.7–9.1 tok/s` at long context).

### Anti-Loop Configuration (Required to Preserve Reasoning)
Earlier attempts without anti-loop sampling entered runaway `<think>` loops (`Attempt #1` on `high→xhigh`: `0` tool calls after `2h 31m`; `Attempt #2` on `low`: hit `-n 16384` `3/4` times after `1h 16m`). Applying the official PrismML + `llama.cpp` reasoning recipe **kept thinking ON and eliminated truncation completely (`0` length cutoffs)**:
- `-c 262144 -np 1 -fa on --cache-type-k q4_0 --cache-type-v q4_0`
- `--reasoning-effort medium` *(request-level `high`)*, `--reasoning-format deepseek`, **`--reasoning-budget 16384`**
- **`--min-p 0`**, `--repeat-penalty 1.0`, `--presence-penalty 0.0`
- **`--dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 4096`** with `--samplers "top_k;top_p;min_p;temperature;dry;typ_p;xtc"`
- **`-n -1`** (unrestricted output up to `262,144`) + `--jinja`

### Context Window & Thresholds
- **Physical `max_model_len` / configured `context_length`:** **`262,144` tokens (`256K`)**.
- **Effective `Epoch-ReFold` thresholds:** **`effective_hwm = 144,179` (`55%`)**, **`effective_hard_ceiling = 188,743` (`72%`)**. This tighter window forced **3 live Tier-2 Epoch folds (`ep=1 → 2 → 3 → 4`)**.

### Stage-by-Stage Telemetry

| Stage | Task / Benchmark | Wall Time | LLM Calls | `prompt_tokens` | KV-Cache Read (`cache_read`) | `completion_tokens` | Active Window | `Epoch-ReFold` State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S1** | **T4 Spec Audit** (`268 KB`) | 8,050.8 s | 12 | 994,115 | 892,114 (89.7%) | 68,720 | 101,957 | `ep=1`, `comp=0`, `cards=0`, `board=C1` |
| **S2** | **Self-Audit** (`v0.3.2 → v0.4.0`) | 3,765.0 s | 9 | 714,942 | 614,491 (85.9%) | 32,287 | 106,539 | `ep=1`, `comp=0`, `cards=14`, `board=C2` |
| **S3** | **T3 Blind Code Audit** (`599 KB`) | 16,738.0 s | 67 | 8,717,112 | 8,347,760 (95.8%) | 110,957 | 151,617 | `ep=1`, `comp=0`, `cards=49`, `board=C3` |
| **S4** | **Recall Exam #1** (0 disk reads) | 622.5 s | 1 | 157,232 | 151,613 (96.4%) | 3,548 | 157,232 | `ep=1`, `comp=0`, `cards=49`, `board=C3` |
| **S5** | **Architecture Review** (`245 KB`) | 1,875.7 s | 7 | 827,384 | 707,100 (85.5%) | 12,656 | 116,092 | **Tier-2:** **`ep=2`, `comp=1`**, `cards=69`, `board=C4` |
| **S6** | **T5 Offline Rust Coding** | *(stopped)* | — | — | — | — | — | **Tier-2 ×2:** **`ep=4`, `comp=3`**, `cards=97` |
| **S7A** | **Recall Exam #2 (Pure, rerun)**, 0 tools | 930.5 s | 1 | 118,582 | 0 (cold)* | 5,376 | 118,582 | `ep=4`, `comp=3`, `cards=97` |
| **S7B** | **Recall Exam #2 (Memory, rerun)** | 385.7 s | 2 | 326,763 | 179,329 (54.9%) | 8,290 | 85,681 | `ep=4`, `comp=3`, `cards=97` |

\* `S6` was stopped manually after rewriting non-compiling pseudocode in `src/lib.rs` (`55` compiler errors, `0/177` tests → `T5 = 0.0 / 100`). `S7A`/`S7B` were resumed cleanly from `checkpoint.pkl` (upgraded harness `v0.4.0`), so `S7A` started with a cold KV-cache.

### Key Scientific Findings (`Ternary-Bonsai-2-27B-PQ2_0`)
- **`T3 = 27.8 / 100` (`2.5/9`, `0` traps):** Even a **`2.13 bpw` 27B model** with `epoch-memory` **outscored** isolated `Claude Sonnet 5.5` (`10`), `GLM-5.3-flash` (`11.5`), `Qwen3.8-Flash-Next` (`17.2`), and `DeepSeek-V4.1-flash` (`19.4`) on the 599 KB blind code audit.
- **`T4 = 55.0 / 100`:** `6/6 = 100%` strict citation anchors, `3` critical D1 defects, and a **correctly calibrated verdict**.
- **Remarkable pure-context memory (`S7A`, 0 tools) after 3 Tier-2 folds:** **`5/5` stage anchors** and **`37/37` disk-checked facts** recalled accurately (`0` hallucinations; honestly answered `"I don't remember"` on `S6`).
- **Crucial finding for small models (`S7B`):** Although `v0.4.0` already marked foreign-session records with `foreign_session: true`, `2.13 bpw` `Bonsai` **still accidentally adopted `Qwen4-35B`'s `S6` result (`27/27 tests`) as its own**. Larger models (`DeepSeek`, `GLM`, `Qwen4`) all filtered foreign records autonomously. **Takeaway:** `hippo_search` should default to **`session_only=True`** (strict isolation) with an explicit opt-in flag for cross-session search.


