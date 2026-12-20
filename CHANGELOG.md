# Changelog

All notable changes to `epoch-memory` are documented in this file.

## [v0.4.1] — 2026-12-21

### Fixed (`Epoch-ReFold` production audit fixes)
- **Prevented duplicate wrapper cards on `reload_card` re-eviction ("matryoshka card" bug):** re-evicting a canonical `reload_card("C-NNN")` response in Tier 1 (`prune_tool_results_only`, both OpenAI `role="tool"` and Anthropic `tool_result`) or Tier 2 (`_evict_to_cards`) now reuses the original `C-NNN` card instead of hashing the JSON envelope into a new duplicate card and evicting older originals past `_MAX_CARDS = 200`. Added pre-scan protection of reloaded/stubbed card IDs during Tier-2 eviction and a single canonical `_reload_card_payload()` helper.
- **Removed synchronous full-archive JSON rewrite on every `reload_card` read:** `_tool_reload_card()` no longer rewrites the multi-megabyte session JSON file on disk just to increment `reload_count`/`reloads` (counters persist on the next state save/compaction), eliminating heavy I/O stalls during batch reloads.
- **Prevented back-to-back near-ceiling double compression in `_compress()`:** unified proportional token scaling across English, Russian/CJK, and code, aligned `_pressure_relieved()` and `_emergency_tool_prune_ready()` with the `90%` near-ceiling threshold, verified actual `folded` size once before committing Tier 2 (falling back to emergency current-turn prune when the bridge keeps context `>= 90%` of hard ceiling), and calibrated `_tail_anchor()` with live `current_tokens` so stale `last_prompt_tokens` cannot block tail shrinking.

---

## [v0.4.0] — 2026-12-20

### Added
- **3-Layer `MemoryGuard` (`epoch_memory/guard.py`):**
  - **Layer 1 (Offline, zero-dependency):** NFKC + invisible-character normalization, named secret patterns (API keys, private keys, JWT, Bearer/Basic auth, URL credentials, Telegram Bot API URLs, XML/CLI/typed-assignment secrets, nested/log-prefixed JSON & JSONL decoding) + Shannon entropy check + RU/EN prompt-injection detection. Always runs **before** external embedders and SQLite/disk writes.
  - **Layer 2 (Optional isolated LLM classifier):** `guard_fn` callback or OpenAI-compatible `/chat/completions` HTTP endpoint with circuit-breaker cooldown and fail-safe degradation to `PROVISIONAL`.
  - **Layer 3 (Trust, quarantine & read-side filtering):** metadata-only `quarantine` table (never stores raw secret text), `trust = 'confirmed' | 'provisional'` with two-session confirmation for protected categories (`user_pref`), `provisional` writes never silently overwriting active `confirmed` slots, and read-side `is_clean_output()` sanitization on Start-of-Session Push, Prefetch, and legacy records.
- **Adaptive Paid Recall & `hippo_read`:** `hippo_search` returns short records (`<= 280` chars) verbatim and long records as compact skeletons (`<= 200` chars, `truncated=true`, `full_chars`) with estimated token cost (`cost_tokens_est`), paired with batch `hippo_read(rec_ids)` (1..10 verbatim records). Long records are reinforced only when explicitly read via `hippo_read`.
- **Session Isolation (`session_only: bool`) & Honest `degraded` Telemetry:** candidate-level SQL filtering for `hippo_search(..., session_only=true)` plus soft tie-break preference for the current session; explicit `degraded: true` flag when dense embedding fails or vector dimensions mismatch.
- **Opt-in `recall_log` telemetry** (`recall_log_enabled=False` by default) + `quarantine_stats()` / `recall_stats()` + MCP `hippograph://stats`.
- **Idempotent `v3 -> v4` SQLite migration** (safe under concurrent starts; `read_only=True` remains 100% compatible with unmigrated `v1–v3` databases).
- **`Epoch-ReFold` L3 secret redaction & compaction telemetry:** secret-bearing tool outputs are evicted to `C-REDACTED` stubs without writing secrets to L3 disk cards (while normal outputs remain 100% verbatim); added `last_compress_tier` (`1` vs `2`), anti-refetch stub wording, and `effective_hwm` / `effective_hard_ceiling` / `config_warnings` in `get_status()`.

### Fixed
- **OpenCode adapter (`adapters/opencode/index.js`) & `hooks_cli.py`:** fixed `session.deleted` payload ID extraction (`event.properties.info.id`), atomic SQLite `advance_turn_tick_once` deduplication, monotonic `prefetch_gen` initialization to prevent stale `last_user_text` leakage or tick collision after hook-state loss, and `ResilientEmbedder` auto-expansion of base `.../v1` URLs to `.../v1/embeddings`.
- **Two-session promotion & L5→L4 sync hardening:** two-session promotion matches `text + category` cleanly across differing session `evidence`/`title`; two-phase L5→L4 sync validates `(session_id, _board_gen)`, guards downgraded `HYPOTHESIS` retirements, and preserves pending approved notes across transient Layer-2 outages.

---

## [v0.3.2] — 2026-12-18

### Added & Fixed
- Cross-process exclusive file locking (`fcntl` / `msvcrt`) and atomic JSON persistence for L3/L5 session state.
- Native Anthropic `tool_use` / `tool_result` block handling in `Epoch-ReFold`.
- SQLite WAL hardening, bitemporal `superseded_by` consistency, and `OpenCode` + MCP + `hooks_cli` bridges.

## [v0.3.1] — 2026-12-17

### Fixed
- Isolated concurrent `session_board` slots per session, hardened Tier-2 refold anchors (`>= 3` user turns verbatim), and enforced `BOARD_RENDER_MAX_CHARS` budget.
