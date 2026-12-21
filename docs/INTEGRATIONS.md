# Integrating `epoch-memory` with RAG, Wiki & Other Memory Systems

> [Русская версия (docs/INTEGRATIONS.ru.md)](INTEGRATIONS.ru.md) · [Back to README](../README.md)

`epoch-memory` is **not** a replacement for your corporate RAG pipeline, Git-Wiki, vector database (`Qdrant`, `pgvector`, `Weaviate`, `Milvus`, `Elasticsearch`), or knowledge graph (`Neo4j`).

Instead, it models the **working and episodic layers (`L3 / L4 / L5`)** of human-like memory — sitting cleanly **in front of or alongside** your long-term semantic knowledge base (`L6`), procedural skills, and transactional SQL/ERP databases.

---

## 1. Memory Taxonomy: Where `epoch-memory` Fits

| Memory Type | Human Analogy | Typical Backing Store | Role in the Stack |
|---|---|---|---|
| **Working Context (`L3/L5`)** | Active attention + scratchpad + bookmarks | **`EpochRefoldContextEngine`** (cards `C-NNN` + L5 fact board) | Keeps the live context lean, evicts old heavy tool/RAG payloads without losing verbatim access, preserves recent dialogue turns |
| **Episodic Memory (`L4`)** | Hippocampus (recent decisions, corrections, "where we stopped") | **`HippoGraphStore`** (bitemporal SQLite + BM25 + Entity-PPR + optional vectors) | Fast cross-session recall of evolving decisions, user preferences, and overrides (`superseded_by`), with event-driven forgetting |
| **Semantic Archive (`L6`)** | Encyclopedias, textbooks, manuals, company docs | **External RAG / Wiki** (`pgvector`, `Qdrant`, `Weaviate`, `Elasticsearch`, Git-Wiki, Obsidian, Confluence) | Stable long-form documents, policies, codebases, manuals, and large corpora |
| **Procedural Memory** | Muscle memory & checklists | **Skills / Prompts / Tools** (`SKILL.md`, SOPs, MCP tools) | How to perform workflows, tool usage discipline |
| **Structured Operational State** | Ledgers & live telemetry | **SQL / ERP / CRM / APIs** (PostgreSQL, 1C, Jira, GitHub) | Live numbers, tickets, orders — always queried live, never cached as stale prose |

**Golden rule of separation:**
- Put **stable, curated long-form documentation** in your existing **RAG / Wiki (`L6`)**.
- Put **fast-changing operational decisions, corrections, active project state, and user preferences** in **`HippoGraph L4`**, so corrections take effect *immediately* via `superseded_by` without waiting for a RAG re-index!

---

## 2. Pattern A: Composite / Dual Memory (`HippoGraph L4` + Existing RAG / Wiki)

Combine `HippoGraphStore` with any existing vector RAG (`Qdrant`, `pgvector`, `LlamaIndex`, `LangChain`) or Git-Wiki in a single composite provider:
1. **Prefetch priority (`L4` first, `L6` second):** inject `HippoGraph` hits *before* RAG/Wiki chunks, so an operational override recorded 5 minutes ago ("We switched staging to port 8443") visibly supersedes a stale paragraph in last month's wiki doc.
2. **Separate tool families:** expose `hippo_*` for episodic read/write/supersede and `rag_search` / `wiki_read` for deep archival lookup.

```python
from epoch_memory import MemorySession

class CompositeMemoryProvider:
    """Pairs epoch-memory (L3/L4/L5) with an existing RAG / Wiki store (L6)."""

    def __init__(self, data_dir: str, session_id: str, rag_client) -> None:
        self.epoch = MemorySession(data_dir, session_id=session_id)
        self.rag = rag_client  # Qdrant / pgvector / LlamaIndex / Git-Wiki client

    def system_prompt_addition(self) -> str:
        # Freeze once at session start (KV-cache safe)
        return (
            self.epoch.system_prompt_addition()
            + "\n- Use `rag_search` for long-form docs/manuals; use `hippo_remember` / "
            "`hippo_supersede` for live project decisions and corrections."
        )

    def dual_prefetch(self, user_query: str) -> str:
        blocks = []
        # 1. Operational episodic memory first (overrides stale archive facts)
        l4_block = self.epoch.prefetch(user_query)
        if l4_block:
            blocks.append(l4_block)
        # 2. Existing semantic RAG / Wiki second (bounded char budget)
        rag_hits = self.rag.search(user_query, top_k=3)
        if rag_hits:
            lines = ["## Semantic Knowledge Base (RAG / Wiki)"]
            for hit in rag_hits:
                lines.append(f"- [{hit.source}] {hit.text[:280]}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
```

---

## 3. Pattern B: `Epoch-ReFold` as a Token & KV-Cache Accelerator for Existing RAG

A common failure mode in agentic RAG is **tool-output bloat**: on Turn 1 the agent runs `rag_search` and pulls 20K tokens of chunks; on Turn 3 it pulls another 25K tokens; by Turn 8 the context window is saturated with dead RAG excerpts from earlier sub-questions.

**How `Epoch-ReFold` fixes this out of the box:**
- **Tier 1 (`prune_tool_results_only`)** automatically detects heavy `role="tool"` outputs (including `rag_search` / `vector_query` / `read_file` responses) from past completed turns and replaces them in-place with compact stubs:
  ```text
  [Evicted to card C-004 | rag_search("billing retries") | 18420 chars — call reload_card("C-004") if you need the exact raw output]
  ```
- The model keeps its own synthesized reasoning, every user message stays untouched, prompt tokens drop **2–3×**, and if the agent later needs an exact quote or table from an earlier RAG result, it calls `reload_card("C-004")` on demand.
- You can even plug **only `EpochRefoldContextEngine`** into an existing LangGraph / LlamaIndex / Mem0 / Zep stack without enabling `HippoGraphStore`:

```python
from epoch_memory import EpochRefoldContextEngine

ctx = EpochRefoldContextEngine(
    context_length=128_000,
    soft_prune_tokens=45_000,
    proactive_prune_min_reclaim_tokens=15_000,
    card_min_chars=1200,
)
ctx.on_session_start("rag-session-42", data_home="~/.epoch-memory/rag-only")

# Before every LLM call:
pruned, n_pruned = ctx.prune_tool_results_only(messages, current_tokens=last_prompt_tokens)
if n_pruned:
    messages = pruned
if ctx.should_compress(last_prompt_tokens):
    messages = ctx.compress(messages, current_tokens=last_prompt_tokens)
else:
    warned = ctx.select_context(messages)
    if warned is not None:
        messages = warned
# After receiving LLM response usage:
# ctx.update_from_response({"prompt_tokens": usage.prompt_tokens})
```

---

## 4. Pattern C: Connecting Your Existing Embedding Server (`ResilientEmbedder`)

`HippoGraphStore` works 100% offline with zero external services (`FTS5/BM25` + `Entity-PPR`), or seamlessly plugs into **any OpenAI-compatible `/v1/embeddings` endpoint** — including:
- **Ollama** (`http://127.0.0.1:11434/v1/embeddings`)
- **vLLM / SGLang / llama.cpp server** (`http://127.0.0.1:8000/v1/embeddings`)
- **Hugging Face TEI** (`http://127.0.0.1:8080/v1/embeddings`)
- **OpenAI / LiteLLM / OpenRouter proxy**

```python
from epoch_memory import MemorySession

with MemorySession(
    "~/.epoch-memory/with-vectors",
    session_id="s1",
    embed_url="http://127.0.0.1:11434/v1/embeddings",
    embed_model="nomic-embed-text",   # required for OpenAI / Ollama / OpenRouter
    embed_api_key="",                 # optional Bearer token (or env EPOCH_MEMORY_EMBED_API_KEY)
    embed_live_timeout=2.5,           # explicit hippo_remember / hippo_search
    prefetch_embed_timeout=0.25,      # strict budget for automatic per-turn prefetch
) as mem:
    ...
```

**Fail-open guarantee:** if the embedding server restarts, times out, or returns an error, `ResilientEmbedder` opens its circuit breaker (`cooldown_sec=30.0`), returns a zero vector immediately, and `HippoGraphStore` shifts ranking weights cleanly from `(0.35 dense, 0.35 BM25, 0.30 PPR)` to `(0.60 BM25, 0.40 PPR)` — your agent never hangs or crashes.

---

## 5. Pattern D: Standalone `HippoGraphStore` (Keep Your Own Context Manager)

If your harness already manages context compaction (e.g., Claude Code, Codex CLI, OpenCode's native compaction, or a custom sliding window), you can use **only `HippoGraphStore`** directly in Python or via `epoch-memory-mcp --no-context-tools`:

```python
from epoch_memory import HippoGraphStore

store = HippoGraphStore("~/.epoch-memory/solo/hippograph.db")
store.remember(
    "Database migrations must run with --lock-timeout=5s in production.",
    slot_id="ops.db.migration_policy",
    category="decision",
    evidence=["postmortem-2026-04.md"],
)

hits = store.search("production migration lock timeout", limit=5)
# Advance event clock strictly on interactive user turns:
store.advance_turn_tick(1)
store.close()
```

Or via MCP with only L4 tools (`hippo_search`, `hippo_read`, `hippo_remember`, `hippo_supersede`):
```bash
epoch-memory-mcp --data-dir ~/.epoch-memory/solo --no-context-tools
```

---

## 6. Side-by-Side Comparison with Other Memory Stacks

| Capability | Plain Vector RAG (`Qdrant`/`pgvector`) | `Mem0` / `Zep` / `Graphiti` | `epoch-memory` |
|---|---|---|---|
| **Best suited for** | Large static document corpora | Cloud/server-backed user-profile & entity memory | Local-first episodic memory (`L4`) + demand-driven context paging (`L3/L5`) |
| **Mandatory dependencies** | Vector DB + embedder + chunker | External DB + LLM extraction calls | **Zero** (Python 3.10+ stdlib + SQLite FTS5) |
| **LLM calls inside compaction / write** | Often needed for summaries | Yes (extraction / graph updates) | **Zero** (deterministic Tier 1/2 paging, agent writes directly via tools) |
| **Forgetting clock** | None or calendar TTL | Wall-clock / timestamps | **Interactive event ticks + local domain interference** (`0` loss on idle/clock jump) |
| **Context-window paging (`C-NNN` cards)** | No | No | **Yes** (`Epoch-ReFold` Tier 1 + Tier 2 anti-lobotomy bridge) |
| **Works together with the others?** | — | — | **Yes — designed to layer directly on top of them** |
