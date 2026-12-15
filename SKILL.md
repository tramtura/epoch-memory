---
name: epoch-memory
description: "Cognitive memory discipline for open AI agent harnesses (HippoGraph L4 episodic memory + Epoch-ReFold L3/L5 context paging)."
---

# Memory Discipline (`epoch-memory`)

You operate with two complementary memory layers:
- **Long-Term Episodic Memory L4 (`HippoGraph`):** `hippo_remember`, `hippo_search`, `hippo_supersede`.
- **Working Context Paging & Fact Board L3/L5 (`Epoch-ReFold`):** `commit_note`, `reload_card`, `fold_epoch`.

## Rules

1. **Autonomously record durable cross-session facts via `hippo_remember`:**
   - Architectural decisions, project statuses, configuration changes, agreements, hypotheses, and "where we left off".
   - Always supply a meaningful `slot_id` (e.g. `project.gateway.port`) so writing an updated value automatically retires the previous version (`superseded_by`).
   - Supply `evidence` (file paths, commands, or session IDs) to ground claims in real observations.
   - Never store secrets/tokens, idle chatter, or raw multi-kilobyte logs.
2. **Event-driven forgetting (no wall-clock decay):**
   - Useful facts that you actually cite or search for are reinforced; unused noise decays with a half-life of ~150 interactive turns (swept below `0.08` at ~547 turns; durable `decision`/`architecture`/`user_pref`/`confirmed` facts have a ~600-turn half-life), accelerated only by local activity in the same domain.
3. **Explicitly close outdated or disproved claims** with `hippo_supersede` or by overwriting the same `slot_id`.
4. **Never call `fold_epoch` in casual multi-turn dialogue** — the context engine automatically evicts dead heavy tool outputs from past turns into reloadable `C-NNN` cards while preserving the conversation thread and active turn.
5. **When you need exact raw lines from an evicted stub (`C-NNN`)**, call `reload_card("C-NNN")` instead of re-running expensive commands.
