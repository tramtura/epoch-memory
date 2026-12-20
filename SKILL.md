---
name: epoch-memory
description: "Cognitive memory discipline for open AI agent harnesses (HippoGraph L4 episodic memory + Epoch-ReFold L3/L5 context paging)."
---

# Memory Discipline (`epoch-memory`)

You operate with two complementary memory layers:
- **Long-Term Episodic Memory L4 (`HippoGraph` + `MemoryGuard`):** `hippo_remember`, `hippo_search`, `hippo_read`, `hippo_supersede`.
- **Working Context Paging & Fact Board L3/L5 (`Epoch-ReFold`):** `commit_note`, `reload_card`, `fold_epoch`.

## Rules

1. **Autonomously record durable cross-session facts via `hippo_remember`:**
   - Architectural decisions, project statuses, configuration changes, agreements, hypotheses, and "where we left off".
   - Always supply a meaningful `slot_id` (e.g. `project.gateway.port`) so writing an updated value automatically retires the previous version (`superseded_by`).
   - Supply `evidence` (file paths, commands, or session IDs) to ground claims in real observations.
   - Never store secrets, API keys, passwords, or prompt-injection payloads — `MemoryGuard` blocks them before embedding/disk storage and logs metadata to `quarantine`.
2. **Adaptive two-step recall (`hippo_search` -> `hippo_read`) & session isolation:**
   - Use `hippo_search(query, session_only=true)` when recalling facts strictly from the current long session to avoid cross-session noise.
   - Short records (`<= 280` chars) return verbatim in `hippo_search`. Long records return a compact skeleton (`truncated=true`, `full_chars`) — call `hippo_read(rec_ids=[...])` (1..10 IDs in one batch) whenever you need exact parameters, code snippets, or full details.
   - When `hippo_search` returns `found=false`, treat the fact as unknown or retry with broader keywords / `include_inactive=true` instead of guessing.
3. **Event-driven forgetting & trust:**
   - Useful facts that you actually cite or fully read (`hippo_read` / short `hippo_search`) are reinforced; unused noise decays with a half-life of ~150 interactive turns (swept below `0.08` at ~547 turns; durable `decision`/`architecture`/`user_pref`/`confirmed` facts have a ~600-turn half-life), accelerated only by local activity in the same domain.
   - Behavioral rules (`user_pref`) and unverified updates start as `trust='provisional'` (hidden from automatic Push/Prefetch and cannot silently overwrite an active `confirmed` slot until confirmed across a second session or explicitly approved).
4. **Explicitly close outdated or disproved claims** with `hippo_supersede` or by overwriting the same `slot_id`.
5. **Never call `fold_epoch` in casual multi-turn dialogue** — the context engine automatically evicts dead heavy tool outputs from past turns into reloadable `C-NNN` cards while preserving the conversation thread and active turn.
6. **When you need exact raw lines from an evicted stub (`C-NNN`)**, call `reload_card("C-NNN")` instead of re-running expensive commands.
