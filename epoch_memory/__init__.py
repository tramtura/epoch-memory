"""epoch-memory: Event-driven episodic memory (HippoGraph) & demand-driven context paging (Epoch-ReFold)
for open AI agent harnesses.

Zero mandatory third-party dependencies (Python 3.10+ stdlib; optional numpy for faster cosine search):
- ``HippoGraphStore`` (L4): bitemporal associative memory (FTS5/BM25 + Entity-PPR + optional dense)
  with event-driven forgetting (interactive turns + local domain interference + feedback utility,
  zero wall-clock dependence) and Start-of-Session Push.
- ``EpochRefoldCore`` (L3/L5/L8): two-tier demand-driven context paging without lobotomy
  (Tier 1 dead-tool eviction to reloadable ``C-NNN`` cards, Tier 2 epochal folding with
  chronological Dialogue Thread Ledger, ``min_tail_user_messages >= 3``, and L5 -> L4 auto-sync).
- ``MemorySession``: unified drop-in facade for OpenAI/Anthropic/SGLang/vLLM/LangGraph/custom loops.
"""

from .epoch_refold import (
    COMMIT_NOTE_SCHEMA,
    EpochRefoldContextEngine,
    EpochRefoldContextEngine as EpochRefoldCore,
    FOLD_EPOCH_SCHEMA,
    RELOAD_CARD_SCHEMA,
)
from .guard import (
    GuardDecision,
    InjectionBlockedError,
    MemoryGuard,
    MemoryGuardError,
    SecretBlockedError,
    find_injection,
    find_secret,
    is_clean_output,
    normalize_for_scan,
)
from .hippograph import (
    ACTIVE,
    DECAYED,
    REFUTED,
    SUPERSEDED,
    TRUST_CONFIRMED,
    TRUST_PROVISIONAL,
    HippoGraphStore,
)
from .resilient_embedder import ResilientEmbedder
from .session import (
    HIPPO_READ_SCHEMA,
    HIPPO_REMEMBER_SCHEMA,
    HIPPO_SEARCH_SCHEMA,
    HIPPO_SUPERSEDE_SCHEMA,
    MemorySession,
)

__all__ = [
    "ACTIVE",
    "DECAYED",
    "REFUTED",
    "SUPERSEDED",
    "TRUST_CONFIRMED",
    "TRUST_PROVISIONAL",
    "HippoGraphStore",
    "ResilientEmbedder",
    "MemoryGuard",
    "GuardDecision",
    "MemoryGuardError",
    "SecretBlockedError",
    "InjectionBlockedError",
    "find_secret",
    "find_injection",
    "is_clean_output",
    "normalize_for_scan",
    "EpochRefoldCore",
    "EpochRefoldContextEngine",
    "MemorySession",
    "HIPPO_SEARCH_SCHEMA",
    "HIPPO_READ_SCHEMA",
    "HIPPO_REMEMBER_SCHEMA",
    "HIPPO_SUPERSEDE_SCHEMA",
    "COMMIT_NOTE_SCHEMA",
    "FOLD_EPOCH_SCHEMA",
    "RELOAD_CARD_SCHEMA",
]
__version__ = "0.4.1"
