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
| **Open harnesses** (can rewrite `messages[]` before each LLM call) | **Full stack:** `HippoGraph L4` + `Epoch-ReFold L3/L5` (`C-NNN` cards, Tier-2 bridge) | **Hermes** (built-in plugins), **OpenCode 1.x** (V1 plugin), custom Python / LangGraph / OpenAI / Anthropic loops (`MemorySession`) |
| **MCP + Hooks / Desktop hosts** (host manages context compaction internally) | **`HippoGraph L4` only** via native MCP (`--no-context-tools`) + optional lifecycle hooks | **OpenCode V2 / OpenCode Desktop** (native MCP), **Claude Code** (MCP + hooks), **Codex CLI**, **Cline**, **Roo Code**, standalone **Hermes** MCP |

| Capability | MCP Only (e.g. OpenCode V2/Desktop) | MCP + Compatible Hooks (e.g. Claude Code) | OpenCode 1.x (V1 Plugin) | Python `MemorySession` |
|---|:---:|:---:|:---:|:---:|
| `hippo_search` / `hippo_read` / `hippo_remember` / `hippo_supersede` | Yes | Yes | Yes | Yes |
| Automatic Start-of-Session Push | No *(available via MCP resource)* | Yes | Yes | Yes |
| Automatic per-turn `prefetch` & `turn-complete` tick | No | Yes | Yes | Yes |
| Automatic Tier-1 dead-tool eviction (`C-NNN` cards) | No | No | Yes | Yes |
| Tier-2 `[EPOCH BRIDGE]` folding | No | No | Host compaction + L5/L3 summary | Yes |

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

Full methodology, baseline comparisons, per-model telemetry, recall audit, and API cost analysis are published in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### 10-Model Long-Horizon Stress Test (7 Families, Same 8-Stage Continuous Session)
Each model ran **one continuous multi-project session** (`5` engineering tasks + `3` memory recall exams, `0` restarts, `0` subagents, `0` LLM calls inside `Epoch-ReFold` Tier-2):
- **`T3` (`0–100`)** — blind bug/security audit of a `599 KB` (`8,125`-line) codebase (finding `9` hidden defects without falling for traps).
- **`T4` (`0–100`)** — audit of a `268 KB` architecture spec (citation anchors, themes, verdict calibration).
- **`T5` (`0–100`)** — writing an offline Rust P2P NAT crate from scratch at Stage 6 (`177` hidden simulation tests, `0` `clippy` / `0` `unsafe`).
- **`S7A` Recall** — final 16-question closed-book exam across all 5 prior projects with **`0` tools**.

| Model | Window (`cap`) | KV-Cache | **T3: Code Audit** *(vs. isolated)* | **T4: Spec Audit** | **T5: Rust Coding** | **S7A** Pure Recall |
|---|---|---:|---|---|---|---|
| `Gemini-4-Neon` (`high`) | `1M` (`400K`) | `ACP*` | **84.4** (`8.5/9`, 9/9u) | **90.0** (`24/24` anc.) | **87.5** (**`177/177`**) | `5/5`, `0` hall. |
| `Gemini-Helium` (`high`) | `512K` (`377K`) | `ACP*` | **89.4** (`8.5/9`, `#1`!) | **90.0** (`29/29` anc.) | **81.3** (`174/177`) | `5/5`, `0` hall. |
| `GPT-6.3-Astra` (`high`) | `272K` (`196K`) | `88.5%` | **78.9** (`8.0/9`, 9/9u) | **88.3** (`75/75` anc.) | **92.5** (**`177/177`**, Tier-2!) | `5/5`, `0` hall. |
| `Claude Sonnet 5.5` (`high`) | `1M` (`400K`) | `60.4%`† | **72.2** *(vs. `10.0`, **7.2×**, 0 tr.)* | **90.0** (`50/50` anc.) | **92.5** (**`177/177`**, `9/12` m.) | `5/5`, `0` hall. |
| `DeepSeek-V4.1-flash (1214)` | `1M` (`400K`) | `96.1%` | **84.4** *(vs. `19.4`, **4.3×**)* | `71.7` (`22/22` anc.) | **87.1** (`176/177`, Tier-2!) | `5/5`, `0` hall. |
| `Gemini-4-Hydrogen` (`high`) | `1M` (`400K`) | `ACP*` | `33.9` (`3.5/9`) | `79.3` (`22/23` anc.) | **85.0** (**`177/177`**, 2× Tier-2!) | `2/5` → **`5/5` in S7B** |
| `Qwen4-35B-A3B` *(CPU, 48 thr.)* | `1M` (`400K`) | **`97.0%`** | **44.4** *(vs. `19.1`, **2.3×**)* | `68.3` (`11/11` anc.) | **75.8** (`160/177`) | `5/5`, `19/19` exact |
| `GLM-5.3-flash` *(GPU)* | `380K` (`280K`) | `94.2%` | **45.0** *(vs. `11.5`, **3.9×**)* | **83.1** (`6/6` cons.) | `0.0` *(patch loop `95/95`)* | `5/5`, `49/49` exact |
| `Ternary-Bonsai-2-27B` *(2.13b)* | `256K` (`189K`) | `93.9%` | **27.8** *(beat isol. `Sonnet 5.5`)* | `55.0` (`6/6` anc.) | `0.0` *(stopped: pseudocode)* | `5/5`, `37/37` exact |
| `GPT-6.2-Sol` (`high`) | `500K` (`360K`) | `88.4%` | *(blocked: safety filter)* | `78.3` (`40/40` anc.) | `0.4` *(host guardrail refusal)* | `4/4` *(honest on S3)* |

*\* `ACP*`: ACP bridge uses incremental session caching (`cache=hit`), without reporting OpenAI `cached_tokens`. † `Claude Sonnet 5.5` hit `85.3%–96.6%` KV-cache during `S5`–`S7A`.*

**Key findings across all 10 models (7 families):**
- **`2.3×–7.2×` leap on large-codebase blind audits (`T3`):** `Claude Sonnet 5.5` jumped **`10.0 → 72.2` (`7.2×`, `0` traps)**, `DeepSeek` jumped **`4.3×` (`84.4`)**, `GLM` jumped **`3.9×` (`45.0`)**, `Gemini-Helium` set a new record (**`89.4`**, 9/9 union), and even `2.13 bpw` `Bonsai-2-27B` (`27.8`) outscored isolated `Sonnet 5.5` (`10`) and `DeepSeek` (`19.4`).
- **Four models hit `177 / 177 = 100.0%` on `T5` Rust coding at Stage 6:** `GPT-6.3-Astra` (`92.5`, right across a live Tier-2 fold in a `272K` window), `Claude Sonnet 5.5` (`92.5`), `Gemini-4-Neon` (`87.5`, entire 8-stage run in `41 min`), and `Gemini-4-Hydrogen` (`85.0`, across **2 live Tier-2 folds**).
- **Zero hallucinations across all 10 models in `S7A` (`0` tools):** `9/10` recalled `100%` of their completed stage anchors in pure context, and `Gemini-4-Hydrogen` honestly answered `"I don't remember"` for folded epochs `S1`–`S3` in `S7A` before recovering **all `5/5`** from `HippoGraph L4` in `S7B` with `0` disk reads.
- **High KV-cache hit rate (`88.4%–97.0%`) & `~2.7×` lower modeled cached-API cost** vs. frequent compaction (`DeepSeek-V4.1-flash`); `S7B` across all 10 models also surfaced concrete `v0.4.2` hardening items (`session_only=True` default for small models, test-fixture `C-REDACTED` tuning, paginated `reload_card`).

> **Honest boundaries & roadmap:** `epoch-memory` gives agents **effectively unbounded session longevity**, *not* a larger raw single-turn physical attention window; unlogged micro-details do not survive Tier-2 folds verbatim, and tool/coding discipline still depends on the underlying model and host guardrails. Stress tests now cover **10 models across 7 families** (`Gemini 4`, `GPT-6`, `Claude 5.5`, `DeepSeek 4.1`, `GLM 5.3`, `Qwen 4`, `Ternary-Bonsai 2`) on a private benchmark suite without per-component ablations yet (see full telemetry, `llama.cpp` anti-loop recipe, and `v0.4.0`–`v0.4.2` details in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)). **Per-component ablations and head-to-head compactor comparisons are planned.**

### Reproducible Local Benchmark (Zero Dependencies)
No GPU or API keys needed — verifies `~7ms` p50 hybrid search over 500 records (with 3-layer `MemoryGuard` active), `4.75×` Tier 1 reduction with verbatim card reload, `0.0%` loss across `+5-year` OS clock jump & `1,000` non-interactive `cron` turns, and `0` superseded leaks:

```bash
python benchmarks/bench_local.py
```

---

## Quickstart

### Install (Python 3.10+, isolated `.venv` — works on PEP 668 systems without touching system Python)

**Windows (PowerShell):**

```powershell
git clone https://github.com/tramtura/epoch-memory.git
cd epoch-memory
py -3 -m venv .venv          # or: python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
# Verify CLI entrypoints (no activation needed):
.\.venv\Scripts\epoch-memory-mcp.exe --help
.\.venv\Scripts\epoch-memory-hook.exe --help
```

**macOS / Linux:**

```bash
git clone https://github.com/tramtura/epoch-memory.git
cd epoch-memory
python3 -m venv .venv         # on Debian/Ubuntu you may need: sudo apt install python3-venv
.venv/bin/python -m pip install .
# Optional: .venv/bin/python -m pip install ".[fast-dense]" for numpy-accelerated cosine scoring
# Verify CLI entrypoints (no activation needed):
.venv/bin/epoch-memory-mcp --help
.venv/bin/epoch-memory-hook --help
```

*(For development / running tests, use `pip install -e ".[dev]"` inside `.venv`.)*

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

### 2. OpenCode Desktop & CLI (Windows, macOS, Linux)

OpenCode Desktop and CLI both read the global XDG config file (not `%APPDATA%` on Windows; `$XDG_CONFIG_HOME/opencode/opencode.json` if overridden):
- **Windows:** `%USERPROFILE%\.config\opencode\opencode.json`
- **macOS / Linux:** `~/.config/opencode/opencode.json`

#### OpenCode V2 / OpenCode Desktop (Recommended — Native MCP)

> **Important:** OpenCode V2 does **not** run V1 `@opencode-ai/plugin` implementations (`adapters/opencode` targets OpenCode 1.x). For OpenCode V2 and OpenCode Desktop, connect `epoch-memory` as a native local MCP server — zero Node.js dependencies, works identically on Windows, macOS, and Linux, and does not rely on GUI `PATH` inheritance when you pass the absolute `.venv` executable path.

Merge the `mcp` section into your existing `opencode.json` (see [adapters/configs/opencode.json](adapters/configs/opencode.json); replace paths with your actual absolute paths, keep `"codemode": false` so memory tools stay directly visible to the model, and restart OpenCode Desktop):

**Windows (`%USERPROFILE%\.config\opencode\opencode.json`):**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "epoch-memory": {
        "type": "local",
        "command": [
          "C:/Users/Alice/epoch-memory/.venv/Scripts/epoch-memory-mcp.exe",
          "--data-dir",
          "C:/Users/Alice/.epoch-memory/opencode",
          "--no-context-tools"
        ],
        "codemode": false
      }
    }
  }
}
```

**macOS / Linux (`~/.config/opencode/opencode.json`):**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "epoch-memory": {
        "type": "local",
        "command": [
          "/home/alice/epoch-memory/.venv/bin/epoch-memory-mcp",
          "--data-dir",
          "/home/alice/.epoch-memory/opencode",
          "--no-context-tools"
        ],
        "codemode": false
      }
    }
  }
}
```

Add [SKILL.md](SKILL.md) to your OpenCode instructions/skills so the agent proactively calls `hippo_search`, `hippo_read`, `hippo_remember`, and `hippo_supersede`. Do not enable both the MCP server and the legacy V1 plugin at the same time (tools would collide).

#### OpenCode 1.x Legacy Native Plugin (V1 — `@opencode-ai/plugin`)

Only for **OpenCode 1.x** (provides Tier-1 tool pruning + Start-of-Session Push + per-turn prefetch; **does not load in OpenCode V2**):

```bash
cd adapters/opencode
npm install   # installs @opencode-ai/plugin peer dependency if not provided by host
```

Then add to your OpenCode 1.x `opencode.json` (on Windows use `file:///C:/Users/Alice/epoch-memory/adapters/opencode`):

```json
{
  "plugin": [
    "file:///path/to/epoch-memory/adapters/opencode"
  ]
}
```

The V1 adapter auto-detects `.venv` inside the repository, then system Python 3.10+ (`python` → `py -3` → `python3` on Windows; `python3` → `python` on macOS/Linux) with `windowsHide: true`, and raises a clear startup error if no Python 3.10+ is found (override via `EPOCH_MEMORY_PYTHON` or `options.pythonBin`).

### 3. MCP + Lifecycle Hooks (Claude Code, Codex CLI, Cline, Roo Code)

Start the zero-dependency MCP server using the absolute `.venv` binary (GUI apps do not inherit an activated virtualenv `PATH`):

```bash
/path/to/epoch-memory/.venv/bin/epoch-memory-mcp --data-dir /path/to/home/.epoch-memory/default --no-context-tools
```

[adapters/configs/mcp_and_hooks.json](adapters/configs/mcp_and_hooks.json) is a ready-to-adapt example for **Claude Code** (`mcpServers` + `SessionStart` / `UserPromptSubmit` / `Stop` hooks with `--claude-code`). Other MCP clients (Codex CLI, Cline, Roo Code) use their own config schemas and hook events — use the same `--data-dir` across MCP and hooks if you wire both:

```bash
/path/to/epoch-memory/.venv/bin/epoch-memory-hook session-start --data-dir /path/to/home/.epoch-memory/default
/path/to/epoch-memory/.venv/bin/epoch-memory-hook prefetch --data-dir /path/to/home/.epoch-memory/default --query "..."
/path/to/epoch-memory/.venv/bin/epoch-memory-hook turn-complete --data-dir /path/to/home/.epoch-memory/default --text "..."
/path/to/epoch-memory/.venv/bin/epoch-memory-hook status --data-dir /path/to/home/.epoch-memory/default
```

Add [SKILL.md](SKILL.md) to your harness skills/instructions for autonomous write/supersede discipline. *(Note: in Claude Code, the `Stop` hook does not include assistant reply text, so `turn-complete --claude-code` advances the event clock safely without penalizing prefetched facts.)*

### 4. Hermes Agent

See [adapters/configs/hermes.config.yaml](adapters/configs/hermes.config.yaml) for the standalone MCP snippet (install into `.venv` first and set absolute paths; standalone MCP exposes HippoGraph L4 tools alongside Hermes and does not automatically replace Hermes's built-in memory provider).

---

## Documentation

- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — 10-model long-horizon stress-test report across 7 families (`Gemini 4`, `GPT-6`, `Claude 5.5`, `DeepSeek`, `GLM`, `Qwen4`, `Ternary-Bonsai`), baseline comparisons, recall audit, capabilities, honest limitations, and token/cost economics.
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


