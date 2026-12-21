# Tuning, Configuration Reference & Pitfalls

> [Русская версия (docs/TUNING.ru.md)](TUNING.ru.md) · [Back to README](../README.md)

Every knob in `epoch-memory` is designed to be tuned for your model's context window, agent workload, and latency budget. This guide documents all configuration parameters across `HippoGraphStore`, `EpochRefoldContextEngine`, `MemorySession`, `ResilientEmbedder`, MCP/Hooks, and OpenCode, along with safe ranges, presets, and battle-tested pitfalls.

---

## 1. `HippoGraphStore` (Episodic Memory L4) Parameters

Pass these directly to `HippoGraphStore(...)` or through `MemorySession(...)`.

| Parameter | Default | Safe Range | What It Controls | What Breaks If You Push Too Far |
|---|---|---|---|---|
| `decay_half_life_ticks` | `150.0` | `50 – 400` | Interactive user turns until an operational record loses 50% strength | **< 30:** working notes vanish mid-week. **> 1000:** operational clutter never decays, degrading ranking. |
| `durable_multiplier` | `4.0` | `2.0 – 10.0` | Half-life multiplier for `decision`, `user_pref`, `architecture`, `confirmed` (`150 × 4 = 600` turns) | **1.0:** core decisions decay as fast as transient notes. **> 20:** effectively pins everything (defeats forgetting). |
| `domain_interference_step` | `5.0` | `0.0 – 15.0` | Extra local ticks added to older unpinned records sharing an entity when a new record is written | **0.0:** disables domain-specific forgetting (busy projects accumulate clutter). **> 25:** writing 4–5 notes on a topic rapidly wipes older unpinned notes on that topic. |
| `min_strength_threshold` | `0.08` | `0.03 – 0.15` | Strength floor below which `decay_sweep()` flips unpinned records to `status='decayed'` | **> 0.25:** aggressive sweeping hides still-useful context. **< 0.01:** stale records linger in active scans. |
| `prefetch_min_score` | `0.40` | `0.35 – 0.60` | Minimum hybrid score for automatic per-turn `prefetch` injection | **< 0.30:** noisy false-positive injections on casual turns. **> 0.65:** prefetch becomes nearly silent (model must call `hippo_search` manually). |
| `dense_min_cosine` | `0.45` | `0.35 – 0.65` | Minimum cosine similarity for dense vector candidates when `embed_url` is set | **< 0.30:** unrelated vectors enter candidate pool. **> 0.70:** paraphrases/synonyms stop matching. |
| `use_fts` | `True` | `True / False` | Uses SQLite `FTS5` (`unicode61 remove_diacritics 2`); auto-falls back to Python BM25 if SQLite lacks FTS5 | Set `False` only for debugging or exotic SQLite builds without FTS5. |
| `search_min_score` *(MemorySession)* | `0.18` | `0.15 – 0.40` | Minimum score for explicit `hippo_search` (`found: false` below floor; `0.0` when `include_inactive=true`). Note: in offline BM25+PPR mode a single-word overlap scores ~`0.30`; raise to `0.35–0.40` for stricter refusal of stray 1-word matches | **0.0:** disables honest refusal. **> 0.45:** explicit search misses weak valid associations. |
| `skeleton_threshold` / `skeleton_chars` | `280` / `200` | `200–500` / `140–300` | Adaptive recall boundary: records `<= skeleton_threshold` return verbatim; longer records return a head+tail skeleton `<= skeleton_chars` (call `hippo_read` for full text) | Too low forces extra `hippo_read` hops on short facts; too high bloats search results. |
| `default_trust` / `two_session_categories` | `"confirmed"` / `{"user_pref"}` | `"confirmed"` or `"provisional"` | Controls Layer 3 trust policy; `provisional` records are hidden from Push/Prefetch, cannot be pinned, and cannot overwrite an active `confirmed` slot until confirmed across a second session | Setting `"provisional"` globally increases safety against poisoned writes at the cost of needing two-session confirmation. |
| `recall_log_enabled` | `False` | `True / False` | Opt-in ring-buffered `recall_log` (max 2,000 events, skipped in `read_only=True`). Disabled by default to avoid unnecessary SQLite `PRAGMA data_version` cache invalidations on pure reads | Enabling on heavy multi-process workloads adds small writes per search/read. |

### Ranking & Feedback Mechanics (Fixed Structural Invariants)
- **Signal weights:** `(dense=0.35, lexical/BM25=0.35, entity-PPR=0.30)` when an embedder returns a non-zero vector; `(lexical=0.60, entity-PPR=0.40)` in offline / zero-vector fallback mode.
- **Strength modulation:** `final_score = raw_score * (0.35 + 0.65 * strength)` — strong memories win ties, while high-relevance older memories can still be recalled before sweeping.
- **Feedback utility (`observe_turn_feedback`):**
  - Automatic `prefetch` **never** increments `access_count`.
  - If the assistant's reply actually uses tokens from an injected memory, its `last_used_tick` resets and `access_count` increments (up to a cap of `10` reinforcements).
  - If a memory is injected and ignored for `3` or more consecutive turns (`_IGNORED_STREAK_GRACE = 3`, i.e. `ignored >= 3`), its effective half-life shrinks progressively down to `35%` (`_IGNORED_MIN_FACTOR = 0.35`).
- **Start-of-Session Push (`MemorySession`):** `push_limit=5`, `push_max_chars=900`, `prefetch_limit=3`, `prefetch_max_chars=900`. Only records with `strength >= 0.25` appear in startup highlights.

---

## 2. `EpochRefoldContextEngine` (Working Memory L3/L5) Parameters

Pass these directly to `EpochRefoldContextEngine(...)` or through `MemorySession(...)`.

| Parameter | Default | Safe Range | What It Controls | What Breaks If You Push Too Far |
|---|---|---|---|---|
| `context_length` | `200_000` (in `MemorySession`) | Real model window (`32_000 – 1_000_000`) | Effective Tier 2 thresholds automatically cap at `min(config_hwm, 55% * context_length)` and `min(config_hard, 72% * context_length)` | Setting `context_length` higher than the model's real window delays Tier 2 until provider HTTP 400 overflow. |
| `high_water_tokens` | `180_000` | `25% – 60%` of window | Soft threshold for Tier 2 warning (`[L8 TAMAS PRE-FOLD]`) and grace-period folding | Too low (`< 40K` on a `200K` model) folds too early and breaks KV prefix cache unnecessarily. |
| `hard_ceiling_tokens` | `260_000` | `65% – 72%` of window | Hard trigger for immediate Tier 2 epoch fold (auto-capped at `72%` of `context_length`) | **> 85% (without `context_length` cap):** leaves too little headroom for long tool outputs and reasoning tokens. |
| `soft_prune_tokens` | `65_000` | `20% – 40%` of window | Prompt token size above which Tier 1 (`prune_tool_results_only`) runs proactively even for smaller reclaims | Too low (`< 15K`) triggers Tier 1 frequently and invalidates KV-cache prefix too often. |
| `proactive_prune_min_reclaim_tokens` | `20_000` | `8_000 – 40_000` | Minimum tokens Tier 1 must reclaim to justify mutating earlier messages (protects KV-cache!) | **< 5_000:** constant micro-edits trash prompt caching for negligible token savings. **> 60_000:** dead tool logs pile up until Tier 2. |
| `card_min_chars` | `1_200` | `600 – 4_000` | Minimum size of a past `role="tool"` payload to evict into a reloadable `C-NNN` card | **< 400:** evicts tiny status messages (adds stub overhead). **> 8_000:** medium logs stay in history forever. |
| `protected_user_turns_for_prune` | `2` | `2 – 4` | Recent user turns whose tool outputs Tier 1 will **never** evict | **1:** evicts tool outputs from the immediately preceding turn that the user often references next. |
| `min_tail_user_messages` | `3` (hard floor `3`) | `3 – 6` | Minimum recent user turns preserved verbatim during Tier 2 folding | Enforced floor of `3` prevents multi-turn context "lobotomy". Setting `> 8` may leave too little middle history to fold. |
| `warn_grace_turns` | `2` (min `1`) | `1 – 4` | Number of responses after `[L8 TAMAS PRE-FOLD]` warning before Tier 2 folds (giving the model time to call `commit_note`) | Clamped to `>= 1`; setting `1` gives the model only one turn to pin findings before folding. |

---

## 3. `ResilientEmbedder`, MCP, Hooks & OpenCode Options

### `ResilientEmbedder` (Optional Dense Vectors)
Pass via `ResilientEmbedder(...)` directly or through `MemorySession(..., embed_url=..., embed_model=..., embed_api_key=..., embed_live_timeout=..., embed_cooldown_sec=..., embed_cache_size=..., embed_max_chars=...)`.

| Parameter | Default | Safe Range | Purpose |
|---|---|---|---|
| `embed_url` | `""` (disabled) | Any OpenAI-compatible `/v1` or `/v1/embeddings` or TEI `/embed` URL | Enables dense cosine signal alongside BM25 + Entity-PPR (`.../v1` auto-expands to `.../v1/embeddings`) |
| `model` / `embed_model` | `""` | Provider model ID (e.g., `nomic-embed-text`, `text-embedding-3-small`) | Required by OpenAI, Ollama, and OpenRouter `/v1/embeddings` endpoints |
| `api_key` / `embed_api_key` | `""` | Provider Bearer token (or env `EPOCH_MEMORY_EMBED_API_KEY`) | Sends `Authorization: Bearer <key>` header when non-empty |
| `live_timeout` | `2.5` sec | `1.0 – 5.0` sec | Timeout for `hippo_remember` / `hippo_search` embedding calls |
| `prefetch_embed_timeout` | `0.25` sec | `0.15 – 0.80` sec | Tight timeout for per-turn `prefetch` so a slow embedder never stalls chat |
| `cooldown_sec` | `30.0` sec | `10.0 – 120.0` sec | Circuit-breaker cooldown after any network/HTTP failure (instant zero-vector fallback) |
| `cache_size` | `512` | `128 – 4096` | In-memory LRU embedding cache entries |
| `max_chars` | `700` | `500 – 2000` | Text truncation before sending to the embedding endpoint |

### Environment Variables (MCP / Hooks / OpenCode)
- `EPOCH_MEMORY_HOME` — directory storing `hippograph.db`, `epoch_refold/`, and `hooks_state/` (default: `~/.epoch-memory`).
- `EPOCH_MEMORY_SESSION_ID` — session identifier for L5 board & grounding (`mcp_server.py`).
- `EPOCH_MEMORY_EMBED_URL` — optional embedding endpoint URL.
- `EPOCH_MEMORY_EMBED_MODEL` — optional embedding model name (required for OpenAI / Ollama / OpenRouter).
- `EPOCH_MEMORY_EMBED_API_KEY` — optional Bearer API key for the embedding endpoint.
- `EPOCH_MEMORY_GUARD_URL` — optional OpenAI-compatible `/chat/completions` URL for Layer 2 LLMGuard.
- `EPOCH_MEMORY_GUARD_MODEL` — optional model ID for Layer 2 LLMGuard.
- `EPOCH_MEMORY_GUARD_API_KEY` — optional Bearer API key for Layer 2 LLMGuard.
- `EPOCH_MEMORY_DEFAULT_TRUST` — default trust level (`confirmed` or `provisional`).
- `EPOCH_MEMORY_RECALL_LOG` — set to `1` to enable ring-buffered `recall_log` telemetry in SQLite.
- `EPOCH_MEMORY_READ_ONLY` — set to `1` to disable writes (`mcp_server.py`, `hooks_cli.py`, OpenCode).
- `EPOCH_MEMORY_PYTHON` — Python 3.10+ executable path override for the legacy OpenCode 1.x (V1) plugin (default: auto-detect repo `.venv`, then `python`/`py -3`/`python3` on Windows or `python3`/`python` on macOS/Linux).

OpenCode 1.x (V1) plugin options (`adapters/opencode/index.js`; for OpenCode V2 / Desktop use native MCP in `adapters/configs/opencode.json`): `pythonBin`, `dataDir`, `embedUrl`, `embedModel`, `embedApiKey`, `guardUrl`, `guardModel`, `guardApiKey`, `defaultTrust`, `recallLog`, `readOnly`, `pruneMinChars` (`1200`), `protectedUserTurns` (`2`), `minReclaimTokens` (`20000`).

> **Note on harness Tier-2 compressor alignment:** If your harness runs an auxiliary LLM compressor alongside `Epoch-ReFold`, keep `auxiliary.compression.context_length >= hard_ceiling_tokens` (and verify `EpochRefoldContextEngine.get_status()["effective_hard_ceiling"]` / `config_warnings`), so the ceiling is not silently clamped downward.

---

## 4. Recommended Presets

### A. Small/Medium Context Window (`32K – 64K` models, e.g. local 7B–32B)
```python
MemorySession(
    "~/.epoch-memory/local-small",
    context_length=64_000,
    high_water_tokens=35_000,
    hard_ceiling_tokens=46_000,
    soft_prune_tokens=20_000,
    proactive_prune_min_reclaim_tokens=8_000,
    prefetch_max_chars=600,
    push_max_chars=600,
)
```

### B. Large Context Window (`200K – 512K` frontier/reasoning models)
Use defaults! (`high_water_tokens=180_000`, `hard_ceiling_tokens=260_000`, `soft_prune_tokens=65_000`, `proactive_prune_min_reclaim_tokens=20_000`, `min_tail_user_messages=3`). Tier 1 handles 80–90% of long tool-heavy runs without ever invoking Tier 2.

### C. High-Volume Coding Agent (50–150 turns/day across multiple repos)
```python
MemorySession(
    "~/.epoch-memory/coder",
    decay_half_life_ticks=250.0,      # survive longer coding sprints
    durable_multiplier=4.0,           # architecture/decisions last ~1000 turns
    domain_interference_step=8.0,     # flush stale debug notes faster per active repo
    prefetch_min_score=0.45,          # stricter prefetch against code noise
)
```

### D. Low-Volume Personal Assistant (5–20 turns/week)
```python
MemorySession(
    "~/.epoch-memory/personal",
    decay_half_life_ticks=100.0,      # still lasts months during idle periods!
    durable_multiplier=6.0,           # user_pref / decisions stay strong (~600 turns)
    domain_interference_step=3.0,
    prefetch_min_score=0.38,
)
```

---

## 5. Known Pitfalls & Honest Limitations

These are real failure modes discovered during live multi-session testing — read them before shipping to production:

1. **Deferred / Lazy Tool Loading Breaks Autonomous Recall & Writing**
   - If your harness hides `hippo_search`, `hippo_read`, `hippo_remember`, `hippo_supersede`, `commit_note`, or `reload_card` behind a `tool_search` / deferred schema loader, most LLMs stop using them reliably.
   - **Fix:** Expose `epoch-memory` tools directly in the active tool list (all 7 schemas are tiny).

2. **Forgetting `interactive=False` on `cron` / Subagents / Heartbeats**
   - Every `on_turn_complete(..., interactive=True)` advances `meta.global_turn_tick` by `+1`. If a 15-minute cron monitor calls `interactive=True`, it emits `96` ticks/day and decays human episodic memory in 2–3 days.
   - **Fix:** Always pass `interactive=False` (or `--non-interactive` / `--platform cron` in `hooks_cli`) for automated background jobs, subagents, and MCP-only utility calls.

3. **Rebuilding `system_prompt_addition()` on Every Turn Destroys KV-Cache**
   - Modern LLM servers (SGLang, vLLM, Anthropic/OpenAI prompt caching) rely on a byte-identical prefix across turns.
   - **Fix:** Call `mem.system_prompt_addition()` **once at session start** and freeze it for the entire session. Per-turn dynamic `prefetch` is injected transiently onto the latest user message (prepended cleanly and automatically stripped on subsequent turns so it never accumulates in history).

4. **Single-Tenant SQLite Isolation (No Built-In Multi-User RBAC)**
   - `hippograph.db` is a single SQLite WAL database with no row-level user ACLs.
   - **Fix:** Give every user, bot, or isolated workspace its **own `data_dir`** (e.g., `~/.epoch-memory/bot-sales/`, `~/.epoch-memory/bot-ops/`).

5. **Offline Lexical Search Does Not Match Pure Semantic Synonyms**
   - With `embed_url=""`, retrieval uses `FTS5/BM25` + `Entity-PPR` (exact/stemmed words + shared files/ports/identifiers). It is instant and 100% offline, but querying `"deployment outage"` will not match a record written only as `"production crash"` unless they share an entity.
   - **Fix:** Point `embed_url` to any local or remote OpenAI-compatible `/v1/embeddings` server (Ollama, vLLM, SGLang, TEI, OpenAI). If the embedder goes down, `ResilientEmbedder` degrades gracefully back to BM25 + PPR.

6. **Stemmer & Stop-Words Are Tuned for English + Russian**
   - Built-in `_STOP` and suffix stemming (`_EN_SUFFIXES`, `_RU_SUFFIXES`) optimize recall for English and Russian technical text. For CJK, Arabic, German, or other languages, enable `embed_url` (or extend `_STOP` / token rules).

7. **Model Discipline Still Matters**
   - Memory tools alone do not guarantee that smaller models will consistently choose good `slot_id` keys or call `hippo_supersede`.
   - **Fix:** Always include [SKILL.md](../SKILL.md) (or `system_prompt_addition()`) in your agent's instructions, and rely on `Epoch-ReFold`'s automatic `CONFIRMED`/`REFUTED` L5→L4 sync as a safety net.

8. **Extreme Single-Turn Overshoot**
   - If a single user turn (plus its active tool outputs) already exceeds `70%` of the model's context window, `Epoch-ReFold` cannot keep `min_tail_user_messages=3` verbatim and automatically falls back to preserving only the active turn (`_TAIL_WINDOW_SHARE = 0.70`) so the request does not crash the model.
