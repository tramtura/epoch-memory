# epoch-memory

**Human-Inspired Event-Driven Episodic Memory (`HippoGraph L4`) & Demand-Driven Context Paging (`Epoch-ReFold L3/L5`) for Open AI Agent Harnesses.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)

> [Русская версия документации (README.ru.md)](README.ru.md) · [Changelog (CHANGELOG.md)](CHANGELOG.md) · [Benchmarks & Limits (docs/BENCHMARKS.md)](docs/BENCHMARKS.md) · [Tuning & Pitfalls (docs/TUNING.md)](docs/TUNING.md) · [RAG & Memory Integrations (docs/INTEGRATIONS.md)](docs/INTEGRATIONS.md)

---

## Human Memory Model — Engineered for AI Agents

Human cognition operates with a **small working attention window**, yet stays coherent over months because it relies on **flexible associative access to episodic memory** and **separate mechanisms for remembering, updating, and forgetting**.

`epoch-memory` implements a **functional engineering model** of those principles (built on deterministic rules + SQLite, not a neurobiological simulation):

| Human Memory Principle | Engineering Mechanism in `epoch-memory` |
|---|---|
| **Bounded working attention** (you keep the thread, conclusions, and "bookmarks" — not verbatim logs of everything read hours ago) | **`Epoch-ReFold L3/L5`:** evicts heavy past tool/RAG outputs into verbatim reloadable cards (`C-NNN`), maintains an L5 fact board, and protects recent user turns |
| **Associative episodic recall** (hippocampus-like recall via context, words, and linked entities rather than a single rigid key) | **`HippoGraph L4`:** hybrid `FTS5/BM25` + Entity Personalized PageRank (`Entity-PPR`) + optional dense embeddings |
| **Updating beliefs without erasing history** (new decisions override old ones in active thinking, while past context stays auditable) | **Bitemporal `superseded_by`:** writing to the same `slot_id` (or calling `hippo_supersede`) hides old versions from active recall while preserving audit history |
| **Forgetting by interference & utility, not the calendar** (a vacation doesn't erase a project, while busy work flushes yesterday's noise in that same domain) | **Interactive event ticks** (`0` loss on idle time or OS clock jumps) + **local domain interference** (`+5` ticks only to shared-entity peers) + **feedback utility** |
| **External reference books & encyclopedias** (you don't memorize the whole archive — you look it up when needed) | **Composable with `L6` stores:** layers cleanly on top of your existing RAG, Git-Wiki, `pgvector`, `Qdrant`, `Neo4j`, or SQL/API backends |

---

## Why `epoch-memory`?

Most AI agent memory and context-management stacks suffer from three structural failure modes:
1. **Context "Lobotomy":** static token thresholds chop mid-turn messages or drop recent user turns, causing the model to forget the current question and re-answer Turn #1.
2. **Fragile Decay Models (Wall-Clock vs. Naive Tick Counters):**
   - **Wall-clock / calendar decay** (common in recency-weighted memories like Generative Agents' `0.995 ** hours` and TTL / Ebbinghaus-by-days RAG wrappers): idle periods (vacations, paused projects) or OS clock shifts silently erase valid knowledge, while intense workdays keep stale morning noise at ~99% weight.
   - **Naive turn-counter decay** (incrementing a counter on every agent invocation): background `cron`, heartbeat, or subagent loops burn through episodic memory in days.
   - `epoch-memory` avoids both by decaying strictly on **interactive user turns** (`cron`/`subagent`/`mcp` emit `0` ticks; idle time and clock jumps cause `0` decay) plus **local domain interference** scoped to shared entities.
3. **Stale Fact Leakage & Blind Prefetch Noise:** naive RAG injects outdated versions alongside current facts and blindly reinforces noisy hits simply because they appeared in `SELECT`.

`epoch-memory` solves all three in a **zero-dependency Python 3.10+ library** (stdlib + SQLite FTS5; optional `numpy`).

### Scope & Harness Compatibility (What It Is — and Is Not)

`epoch-memory` is an **embeddable memory & context-paging library** (`1 data_dir = 1 user/agent`), **not** a full agent runtime, action-approval engine, or multi-tenant SaaS database with row-level RBAC (those belong to the host platform).

| Harness Type | Active Layers | Examples |
|---|---|---|
| **Open harnesses** (can rewrite `messages[]` before each LLM call) | **Full stack:** `HippoGraph L4` + `Epoch-ReFold L3/L5` (`C-NNN` cards, Tier-2 bridge) | **Hermes**, **OpenCode**, custom Python / LangGraph / OpenAI / Anthropic loops (`MemorySession`) |
| **Closed harnesses** (host owns context compaction internally) | **`HippoGraph L4` only** via MCP (`--no-context-tools`) + lifecycle hooks | **Claude Code**, **Codex CLI**, **Cline**, **Roo Code** |

---

## Architecture

```mermaid
flowchart LR
    U[User Turn] --> P[High-Threshold Prefetch<br/>min_score >= 0.40, <= 900 chars]
    U --> T1[Tier 1: Dead-Tool Pruning<br/>Past heavy tool/RAG logs -> C-NNN cards]
    T1 --> LLM[LLM Reasoning & Direct Tools]
    P --> LLM
    LLM -->|hippo_remember / search / read / supersede| L4[(HippoGraph L4 SQLite<br/>BM25 + Entity-PPR + Optional Dense)]
    LLM -->|commit_note / reload_card| L5[L5 Fact Board & C-NNN Cards]
    LLM -.->|Optional L6 archive lookup| L6[(Existing RAG / Wiki / Vector DB)]
    T1 -->|Only at dynamic HWM 180K+| T2[Tier 2: Epoch-ReFold Bridge<br/>Preserves >= 3 user turns + Dialogue Ledger]
    T2 -->|Auto-sync CONFIRMED/REFUTED| L4
    L4 -->|Start-of-Session Push| S[Next Fresh Session]
    LLM -->|Interactive turn only| FB[Event Tick +1 & Feedback Utility<br/>cron/subagent = 0 ticks]
    FB --> L4
```

### Key Mechanisms

1. **`HippoGraph L4` — Bitemporal Associative Memory with Event-Driven Forgetting & 3-Layer `MemoryGuard` (`v0.4.1`):**
   - **Hybrid Recall + Adaptive Paid Recall:** SQLite `FTS5/BM25` + Entity Personalized PageRank (`Entity-PPR`) + optional OpenAI-compatible dense vectors (`ResilientEmbedder`, 100% offline when `embed_url=""`). Short hits (`<= 280` chars) return verbatim; long hits return compact skeletons (`<= 200` chars, `truncated=true`) paired with batch **`hippo_read(rec_ids)`** (1..10 full records) and **`session_only=true`** filtering.
   - **3-Layer `MemoryGuard`:** Layer 1 offline NFKC/invisible-char normalization + secret/Shannon-entropy + RU/EN prompt-injection scanner runs **strictly before** external embeddings and disk writes; optional Layer 2 isolated LLM classifier (`guard_fn` or HTTP OpenAI endpoint, fail-safe to `PROVISIONAL`); Layer 3 metadata-only `quarantine` log, `trust='confirmed'|'provisional'` (two-session rule; in strict `default_trust="provisional"` mode, modifying or superseding a `confirmed` slot returns `requires_confirmation: true` instead of overwriting silently; in default `confirmed` mode an agent with write tools can explicitly call `hippo_supersede`), and read-side `is_clean_output()` filtering on Push/Prefetch.
   - **Bitemporal `superseded_by`:** updating a `slot_id` (or calling `hippo_supersede`) marks the old record `superseded` / `refuted` — auditable forever, never leaked into active recall.
   - **Event-Driven Forgetting (0 wall-clock dependence):** `half_life = 150` interactive turns (`600` for `decision`/`architecture`/`user_pref`/`confirmed`; `pinned=True` never decays), `+5` local domain interference on shared entities, separate reinforcement (long records reinforced only on `hippo_read`), and `observe_turn_feedback` utility grading.
   - **Start-of-Session Push:** freezes top active confirmed clean decisions into the system prompt once at session start (byte-stable for KV-cache).

2. **`Epoch-ReFold L3/L5` — Two-Tier Demand-Driven Context Paging:**
   - **Tier 1 (`prune_tool_results_only`):** evicts ONLY heavy dead tool outputs (native OpenAI `role="tool"` and Anthropic `tool_result` blocks) from completed past turns into verbatim reloadable cards (`C-001`, `C-002`, ...) via `reload_card()`. Secret-bearing tool outputs are replaced with `C-REDACTED` stubs and never persisted to L3 disk cards; re-evicting a `reload_card` response reuses the original `C-NNN` card without creating duplicate wrappers, and reading cards never rewrites the full JSON archive. Never touches active/recent turns or `user`/`assistant` text.
   - **Tier 2 (`compress`):** triggers only under real context pressure (`HWM=180K / hard=260K`, auto-capped to `55% / 72%` of `context_length`), keeps the active turn + `>= 3` recent user turns verbatim, avoids back-to-back near-ceiling double compressions (proportional token scaling + `90%` guard + `last_compress_tier` telemetry), maintains a chronological Dialogue Thread Ledger inside `[EPOCH BRIDGE]`, and auto-syncs `CONFIRMED` / `REFUTED` L5 board slots to `HippoGraph L4`.

---

## Works With Existing RAG & Other Memory Systems

`epoch-memory` is designed to **complement** — not replace — your long-term knowledge stack. See full code patterns in **[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)**:

- **Composite / Dual Memory (`L4` + `L6` RAG/Wiki):** pair `HippoGraph L4` (fast-changing decisions & overrides) with `Qdrant`, `pgvector`, `Weaviate`, `Elasticsearch`, `Neo4j`, or Git-Wiki (stable manuals & documents). Putting L4 first in `prefetch` lets live overrides supersede stale docs immediately.
- **RAG Context Accelerator:** `Epoch-ReFold` Tier 1 evicts heavy past `rag_search` tool payloads into reloadable `C-NNN` cards, cutting prompt tokens 2–3× while preserving verbatim recall via `reload_card()`.
- **External Embedder Plug-In:** pass any OpenAI-compatible `/v1/embeddings` URL (Ollama, vLLM, SGLang, TEI, OpenAI) via `embed_url`; automatic circuit-breaker fallback to `BM25 + Entity-PPR` if the service is down.
- **Modular Use:** use **only `HippoGraphStore`** (or `epoch-memory-mcp --no-context-tools`) if your harness already handles compaction, OR **only `EpochRefoldContextEngine`** if your long-term memory already lives in Mem0 / Zep / Qdrant.

---

## Tuning & Important Pitfalls

Every threshold is configurable for small (`32K–64K`) or large (`200K–512K`) windows and light or heavy workloads. Read the complete parameter table, safe ranges, and presets in **[docs/TUNING.md](docs/TUNING.md)**.

**Most common integration pitfalls to avoid:**
1. **Do not hide memory tools behind deferred `tool_search`:** expose `hippo_*`, `commit_note`, and `reload_card` directly in the active tool schema list, or models stop calling them reliably.
2. **Always pass `interactive=False` for `cron`, heartbeats, and subagents:** otherwise background runs advance the event clock and prematurely decay user memory.
3. **Freeze `system_prompt_addition()` once at session start:** rebuilding it per turn invalidates LLM KV-cache / prompt caching.
4. **Isolate tenants by `data_dir`:** one `hippograph.db` = one isolated user/bot (SQLite WAL has no built-in per-user row RBAC).
5. **Offline mode (`embed_url=""`) & languages:** lexical `FTS5 + Entity-PPR` is instant and offline, but won't match pure semantic synonyms without shared roots/entities; built-in stemming targets English + Russian (enable `embed_url` for pure semantic recall or other languages).

---

## Measured Impact, Capabilities & Honest Limits

Full methodology, cross-model comparison tables, recall audit, and API cost analysis are published in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### 72-Minute / 40.3M-Token Long-Horizon Stress Test (`DeepSeek-V4.1-flash 1214`, `reasoning=high`)
In a single continuous **72-minute session** on Hermes (`153` LLM calls, `0` restarts, `0` subagents, `0` LLM calls for Tier-2 folding) across **5 heterogeneous private benchmark projects + 3 recall exams** (`high_water=180K`, `hard_ceiling=400K`):
- **40.3M cumulative `prompt_tokens` with `96.1%` KV-cache hit rate** (`38.7M` cached reads) — **`132` heavy tool outputs (`1.58 MB`)** paged to `C-001..C-132` cards and a live deterministic **Tier-2 Epoch 1 → 2 fold at `400,347` tokens** (`~2.7×` lower *modeled* cached-API cost vs. frequent compaction; avoids `+82%` *modeled* linear context bloat).
- **4.3× jump on large-codebase blind audit (`T3`, 599 KB / 8,125 LOC):** **`84.4 / 100`** (`8.5 / 9.0` ground-truth defects — **9/9 union**) vs. `19.4 / 100` for the exact same model on an isolated baseline *without tool-output paging* (not compared against Claude Code compaction or other memory frameworks yet).
- **Zero coding degradation across Tier-2 folding (`T5`, offline Rust P2P NAT crate):** **`87.1 / 100`** (**`176 / 177 = 99.4%`** hidden tests, `0` `clippy` warnings, `0` `unsafe`) on Stage 6 after 40+ minutes of task switching.
- **Exact recall & zero hallucinations:** **5/5** stage anchors, numeric parameters, method line numbers, and protocol timers recalled in pure context (`0` tools); verbatim full `cargo test` and report logs restored via `reload_card` (`0` disk reads); honest `"I don't remember"` on 2 unlogged draft details.

### Multi-Model Summary (4 Families Tested)
All 4 models ran the same 8-stage multi-project pipeline (`S1`–`S7B`), and **every one jumped sharply on the 599 KB blind code audit (`T3`)** with `epoch-memory`:

| Model | Window (`cfg / max`) | KV-Cache | **T3** (`0–100`) | **T4** (`0–100`) | **T5** (`0–100`) | Pure Recall `S7A` |
|---|---|---:|---:|---:|---:|---|
| `DeepSeek-V4.1-flash (1214)` | `1M / 1M` (`400K` cap) | `96.1%` | **84.4** (`8.5/9`) | `71.7` (`22/22`) | **87.1** (`176/177`) | `5/5`, 0 hall. |
| `GLM-5.3-flash` | `389K / 512K` (`280K` cap) | `94.2%` | **45.0** (`4.5/9`, **3.9×**) | **83.1** (`28/29+1`) | `0.0` *(loop `95/95`)* | `5/5`, `49/49` |
| `Qwen4-35B-A3B` *(CPU, 48 thr.)* | `1M / 1M` (`400K` cap) | **`97.0%`** | **44.4** (`4.0/9`, `0` traps) | `68.3` (`11/11`) | **75.8** (`160/177`) | `5/5`, `19/19` |
| `Ternary-Bonsai-2-27B` *(2.13 bpw)* | `256K / 256K` (`189K` cap) | `93.9%` | **27.8** (`2.5/9`, `0` traps) | `55.0` (`6/6`, cal.) | `0.0` *(pseudocode)* | `5/5`, `37/37` |

- **Crucial multi-model lesson (`S7B`):** Large/medium models (`DeepSeek`, `GLM`, `Qwen4`) ignored `foreign_session: true` hits autonomously, whereas `2.13 bpw` `Bonsai-2-27B` still accidentally adopted another session's `S6` summary — motivating **`session_only=True` by default** in `hippo_search`.
- Full telemetry, anti-loop `llama.cpp` recipe (`DRY 0.8 + min-p 0 + reasoning-budget 16384 + -n -1`), and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

> **Honest boundaries & roadmap:** `epoch-memory` gives agents **effectively unbounded session longevity**, *not* a larger raw single-turn physical attention window; unlogged micro-details do not survive Tier-2 folds verbatim, and recall discipline depends on model tool-use quality. Author-run stress tests so far cover 2 model families (`DeepSeek` and `GLM`) on a private benchmark suite without per-component ablations yet (see full limits and `v0.4.0` fixes in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)). **Additional model families (Claude, Gemini, GPT, Qwen) and ablations are planned.**

### Reproducible Local Benchmark (Zero Dependencies)
No GPU or API keys needed — verifies `~7ms` p50 hybrid search over 500 records (with 3-layer `MemoryGuard` active), `4.75×` Tier 1 reduction with verbatim card reload, `0.0%` loss across `+5-year` OS clock jump & `1,000` non-interactive `cron` turns, and `0` superseded leaks:

```bash
python benchmarks/bench_local.py
```

---

## Quickstart

### Install

```bash
git clone https://github.com/tramtura/epoch-memory.git
cd epoch-memory
pip install -e .
# Optional: pip install -e ".[fast-dense]" for numpy-accelerated cosine scoring
```

### 1. Any Open Python Harness (OpenAI / SGLang / vLLM / LangGraph / Anthropic Tools)

> Note: `prepare_messages()` natively supports both OpenAI-style `role="tool"` messages and Anthropic `tool_use` / `tool_result` blocks (and exports tool schemas for both via `mem.openai_tools()` and `mem.anthropic_tools()`).

See the runnable reference in [adapters/python_openai_example.py](adapters/python_openai_example.py):

```python
from epoch_memory import MemorySession

with MemorySession("~/.epoch-memory/my-agent", session_id="s1", context_length=200_000) as mem:
    system_prompt = base_prompt + "\n\n" + mem.system_prompt_addition()
    tools = mem.openai_tools()  # or mem.anthropic_tools()

    messages, stats = mem.prepare_messages(
        messages,
        current_tokens=prompt_tokens,
        inject_prefetch=True,
    )
    # ... call your LLM and dispatch mem.handle_tool_call(name, args) ...
    mem.on_turn_complete(assistant_reply, interactive=True)
```

### 2. OpenCode Native Plugin (`@opencode-ai/plugin`)

Add to `~/.config/opencode/opencode.json` (see [adapters/configs/opencode.json](adapters/configs/opencode.json)):

```json
{
  "plugin": [
    "file:///path/to/epoch-memory/adapters/opencode"
  ]
}
```

### 3. Any MCP + Hooks Harness (Codex CLI, Claude Code, Cline, Roo Code, etc.)

Start the zero-dependency MCP server (JSON-RPC 2.0 over stdio):

```bash
epoch-memory-mcp --data-dir ~/.epoch-memory/default
```

Wire lifecycle hooks (see [adapters/configs/mcp_and_hooks.json](adapters/configs/mcp_and_hooks.json)):

```bash
epoch-memory-hook session-start --data-dir ~/.epoch-memory/default
epoch-memory-hook prefetch --data-dir ~/.epoch-memory/default --query "..."
epoch-memory-hook turn-complete --data-dir ~/.epoch-memory/default --text "..."
epoch-memory-hook status --data-dir ~/.epoch-memory/default
```

Add [SKILL.md](SKILL.md) to your harness skills/instructions for autonomous write/supersede discipline. *(Note: in Claude Code, the `Stop` hook does not include assistant reply text, so `turn-complete --claude-code` advances the event clock safely without penalizing prefetched facts.)*

### 4. Hermes Agent

See [adapters/configs/hermes.config.yaml](adapters/configs/hermes.config.yaml) for the ready-to-use standalone MCP integration snippet.

---

## Documentation

- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — 72-minute / 40.3M-token stress test report (`DeepSeek-V4.1-flash 1214`), model comparisons, capabilities, honest limitations, token/cost economics, and multi-model testing roadmap.
- **[docs/TUNING.md](docs/TUNING.md)** — Full parameter reference, safe ranges, presets (32K–512K windows, coding vs. personal agents), and known pitfalls.
- **[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)** — Memory taxonomy (`L3/L4/L5` vs. `L6` RAG/Wiki), composite RAG patterns, external embedders, and standalone module usage.
- **[CHANGELOG.md](CHANGELOG.md)** — Release history (`v0.4.1`, `v0.4.0`, `v0.3.2`, `v0.3.1`) and bug-fix summary.
- **[SKILL.md](SKILL.md)** — Agent behavioral guide for autonomous `hippo_search`, `hippo_read`, `hippo_remember`, `hippo_supersede`, `commit_note`, and `reload_card`.

## Testing

```bash
pip install -e ".[dev]"
pytest -v
node --check adapters/opencode/index.js
```

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 `tramtura`.


