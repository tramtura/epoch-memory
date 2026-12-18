"""EpochRefoldContextEngine v2 — demand-driven eviction without "lobotomy" (L3 cards + L5 board + L8 TAMAS).

Demand-driven two-tier context paging core (Tier 1 dead-tool eviction + Tier 2 anti-lobotomy epoch folding).

Tier 1 (``prune_tool_results_only``): dead, heavy tool outputs of PAST user turns move into reloadable ``C-NNN``
cards; every user/assistant message stays. The current and the previous user turn are never touched.
Tier 2 (``should_compress``/``compress``): only under real pressure (HWM 180K / hard 260K, scaled to the window)
the middle of the history folds into one ``[EPOCH BRIDGE]`` (board, card catalogue, chronological dialogue
thread). The current user turn and the last ``min_tail_user_messages`` (>= 3) user turns are verbatim, and in a
multi-turn dialogue ``msg[0]`` is not pinned to the head (it would be cloned on every fold).
CONFIRMED/REFUTED board slots are mirrored into HippoGraph L4 (fail-open). No LLM call is involved.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import fcntl as _fcntl
except ImportError:  # Windows
    _fcntl = None  # type: ignore[assignment]
try:
    import msvcrt as _msvcrt
except ImportError:  # POSIX
    _msvcrt = None  # type: ignore[assignment]

class ContextEngine:
    """Minimal standalone base class (zero harness dependencies)."""

    def __init__(self, context_length: int = 0) -> None:
        self.context_length = int(context_length or 0)
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0
        self.threshold_tokens = 0
        self.threshold_percent = 0.0

    def on_session_reset(self) -> None:
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0

    def get_status(self) -> Dict[str, Any]:
        return {
            "context_length": self.context_length,
            "last_prompt_tokens": self.last_prompt_tokens,
            "compression_count": self.compression_count,
            "threshold_tokens": self.threshold_tokens,
        }


def sanitize_memory_context(text: str, max_chars: int = 4000) -> str:
    cleaned = (text or "").strip()
    return cleaned[:max_chars]


def is_truthy_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "on", "y"}

logger = logging.getLogger(__name__)

STATE_VERSION = 1
BOARD_STATUSES = ("CONFIRMED", "HYPOTHESIS", "REFUTED")
BRIDGE_PREFIX = "[EPOCH BRIDGE"
BRIDGE_END = "\n\n--- [END EPOCH BRIDGE] ---\n\n"
PREFOLD_MARKER = "[L8 TAMAS PRE-FOLD]"
_MAX_CARDS = 200
_MAX_PHASE_SUMMARIES = 50
_MAX_BOARD_HISTORY = 100
_TRAIL_MAX = 60
_STUB_CATALOG_MAX = 40
CARD_STUB_PREFIX = "[Evicted to card C-"
_LEGACY_CARD_STUB_PREFIXES = (CARD_STUB_PREFIX, "[Выгружено в карточку C-")
_MIN_TAIL_USER_FLOOR = 3          # iron invariant: the last N user turns always stay verbatim
_SOFT_PRUNE_RECLAIM_FLOOR = 35_000  # below soft_prune_tokens a prune must reclaim at least this much
_STUB_OVERHEAD_CHARS = 180
_LEDGER_WINDOW = 12
_LEDGER_STORE_MAX = 200
_LEDGER_MAX_CHARS = 6_000
BOARD_RENDER_MAX_CHARS = 14_000
_TAIL_WINDOW_SHARE = 0.70         # a protected tail above this share of the window falls back to the current turn
_L4_DB_NAME = "hippograph.db"
_L4_SYNC_STATUSES = ("CONFIRMED", "REFUTED")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")

_BG_IMPORTANT_RE = re.compile(
    r"^\[IMPORTANT:\s+(?:(?:\d+\s+)?background (?:process(?:es)?|subagents?)|"
    r"Watch[- ]patterns?|MCP servers have been reloaded)\b",
    re.I,
)
_BG_PREFIXES = (
    "[EPOCH BRIDGE",
    "[ASYNC DELEGATION ",
    "[System: The active model ",
    "[System: The user has ",
    "[CONTEXT ",
    "[PRIOR CONTEXT",
    "[Your active task list was preserved",
    "[Planning state preserved",
    "Cronjob Response:",
)
_NUDGE_FLAGS = frozenset({
    "_declaration_guard_synthetic",
    "_autonomous_stop_synthetic",
    "_verification_stop_synthetic",
    "_pre_verify_synthetic",
    "_kanban_stop_synthetic",
    "_empty_recovery_synthetic",
    "_dropped_toolcall_nudge",
    "_length_continuation_nudge",
    "_thinking_prefill",
    "_empty_terminal_sentinel",
})
_FLAGLESS_NUDGE_TEXTS = frozenset({
    "Continue from the compressed conversation context above. "
    "This marker exists because no human user turn was available.",
    "Continue from the compressed conversation context above. This marker exists because the compacted "
    "transcript contained no preserved user turn.",
    "You've reached the maximum number of tool-calling iterations allowed. Please provide a final response "
    "summarizing what you've found and accomplished so far, without calling any more tools.",
    "Your previous turn indicated a tool call but none was included. Do not narrate a plan or "
    "restate intent — issue the actual tool call now to continue the task.",
    "You just executed tool calls but returned an empty response. Please process the tool "
    "results above and continue with the task.",
})
_LEDGER_LEGACY_RE = re.compile(
    r"^(?:Turn|Ход) #\d+ \| (?:User|Пользователь): «(?:"
    r"\[IMPORTANT:\s+(?:(?:\d+\s+)?background (?:process(?:es)?|subagents?)|"
    r"Watch[- ]patterns?|MCP servers have been reloaded)\b|"
    r"\[EPOCH BRIDGE|\[ASYNC DELEGATION |\[System: |\[CONTEXT |\[PRIOR CONTEXT|"
    r"\[Your active task list was preserved|\[Planning state preserved|Cronjob Response:)",
    re.I,
)
_WRAPPER_SURFACE_TAIL_RE = re.compile(
    r"\s*\[System: This conversation is now being answered on a different interface:[\s\S]*$"
)
_WRAPPER_BRIDGE_HEAD_RE = re.compile(r"^\[EPOCH BRIDGE[\s\S]*?--- \[END EPOCH BRIDGE\] ---\s*")
_WRAPPER_BRIDGE_TAIL_RE = re.compile(
    r"\s*\[EPOCH BRIDGE(?:(?!\[EPOCH BRIDGE)[\s\S])*?--- \[END EPOCH BRIDGE\] ---\s*$"
)
_WRAPPER_SKILLS_RELOAD_RE = re.compile(
    r"^\[USER INITIATED SKILLS RELOAD:(?:[\s\S]*?Use skills_list to see the updated catalog\.|[^\]]*)\]\s*"
)
_WRAPPER_LEADING_NOTE_RE = re.compile(
    r"^\[(?:System note:|Note: (?:model was just switched |the user interrupted your previous spoken reply|"
    r"this message (?:came from HUD mode|is a delegation from a live spoken conversation))|"
    r"Voice input — )[^\]]*\]\s*",
    re.DOTALL,
)
_WRAPPER_OOB_OPEN_RE = re.compile(r"^\[OUT-OF-BAND USER MESSAGE[^\]]*\]\s*", re.DOTALL)
_WRAPPER_OOB_CLOSE_RE = re.compile(r"\s*\[/OUT-OF-BAND USER MESSAGE\]\s*$")


def _strip_user_wrappers(text: str) -> str:
    cur = text or ""
    while True:
        prev = cur
        cur = _WRAPPER_SURFACE_TAIL_RE.sub("", cur)
        cur = _WRAPPER_BRIDGE_HEAD_RE.sub("", cur)
        cur = _WRAPPER_BRIDGE_TAIL_RE.sub("", cur)
        cur = _WRAPPER_SKILLS_RELOAD_RE.sub("", cur)
        cur = _WRAPPER_LEADING_NOTE_RE.sub("", cur)
        cur = _WRAPPER_OOB_OPEN_RE.sub("", cur)
        cur = _WRAPPER_OOB_CLOSE_RE.sub("", cur)
        if cur == prev:
            return cur


def _extract_user_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str))
    return ""


def _is_tool_result_msg(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    if message.get("role") == "tool":
        return True
    if message.get("role") == "user":
        content = message.get("content")
        return isinstance(content, list) and bool(content) and all(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        )
    return False


def _inspect_user_turn(
    msg: Any,
    predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Tuple[str, str]:
    if not isinstance(msg, dict) or msg.get("role") != "user" or _is_tool_result_msg(msg):
        return "non_user", ""
    content = msg.get("content")
    has_non_text = isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") not in ("text", "input_text", None) for b in content
    )
    stripped = _strip_user_wrappers(_extract_user_content_text(content).strip()).strip()
    dk = msg.get("display_kind")
    if (
        msg.get("_synthetic")
        or msg.get("_todo_snapshot_synthetic")
        or (isinstance(dk, str) and dk and dk not in {"steer", "skill_invocation", "auto_continue"})
        or (predicate is not None and predicate(msg))
        or (not has_non_text and not stripped)
        or (not has_non_text and (stripped.startswith(_BG_PREFIXES) or bool(_BG_IMPORTANT_RE.match(stripped))))
    ):
        return "bg", ""
    if any(msg.get(f) for f in _NUDGE_FLAGS) or (
        not has_non_text and (stripped.startswith("[System: ") or stripped in _FLAGLESS_NUDGE_TEXTS)
    ):
        return "nudge", ""
    return "", stripped

_PREFOLD_REMINDER = (
    f"{PREFOLD_MARKER} The working context is approaching its volume limit and will be folded automatically soon. "
    "Pin every conclusion you want to keep with commit_note(slot_id, status=CONFIRMED|HYPOTHESIS|REFUTED, "
    "title, location, summary, evidence_cards). You do not need fold_epoch for this: the engine folds on its own "
    "and your latest user turns stay verbatim. Evicted tool results stay recoverable via reload_card(card_id). "
    "Continue the task normally."
)

_ALLOWED_NEXT = {
    "system": {"user"},
    "user": {"assistant"},
    "assistant": {"user", "tool"},
    "tool": {"tool", "user", "assistant"},
}


@dataclass
class EvictedCard:
    card_id: str
    title: str
    content: str
    epoch_created: int
    summary_stub: str
    digest: str
    reload_count: int = 0


@dataclass
class BoardNote:
    slot_id: str
    status: str
    title: str
    location: str
    summary: str
    evidence: List[str]
    epoch_idx: int
    version: int = 1


# ---------------------------------------------------------------------------
# Message helpers (transaction-aware)
# ---------------------------------------------------------------------------

def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for b in content:
            if not isinstance(b, dict):
                continue
            if isinstance(b.get("text"), str):
                parts.append(b["text"])
            elif b.get("type") == "tool_result":
                sub = _text_of(b.get("content"))
                if sub:
                    parts.append(sub)
        return "\n".join(parts)
    return "" if content is None else str(content)


def _has_tool_calls(message: Dict[str, Any]) -> bool:
    if message.get("role") != "assistant":
        return False
    if message.get("tool_calls"):
        return True
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "tool_use" for b in content
    )


def _iter_tool_calls(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    tcs = [tc for tc in (message.get("tool_calls") or []) if isinstance(tc, dict)]
    if tcs:
        return tcs
    content = message.get("content")
    if isinstance(content, list):
        return [
            {"id": b.get("id", ""), "function": {"name": b.get("name", "tool"), "arguments": b.get("input", {})}}
            for b in content
            if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
    return []


def _txn_end(msgs: List[Dict[str, Any]], i: int) -> int:
    """Index just past the tool transaction starting at ``i`` (an assistant(tool_calls) owns its tool replies)."""
    if _has_tool_calls(msgs[i]):
        j = i + 1
        while j < len(msgs) and _is_tool_result_msg(msgs[j]):
            j += 1
        return j
    return i + 1


def _txn_start(msgs: List[Dict[str, Any]], i: int) -> int:
    """Smallest boundary index <= ``i``: never leave ``i`` on a tool reply separated from its assistant."""
    i = min(i, len(msgs))
    while 0 < i < len(msgs) and _is_tool_result_msg(msgs[i]):
        i -= 1
    return i


def _is_standalone_bridge(message: Dict[str, Any]) -> bool:
    text = message.get("content")
    return (message.get("role") in ("user", "assistant") and isinstance(text, str)
            and text.startswith(BRIDGE_PREFIX) and BRIDGE_END not in text
            and "The earlier part of this conversation was folded to save context." in text)


def _strip_prefold_reminder(message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Strip any transient ``[L8 TAMAS PRE-FOLD]`` reminder; returns ``None`` if the whole message was a standalone reminder."""
    content = message.get("content")
    if isinstance(content, str):
        if content == _PREFOLD_REMINDER:
            return None
        marker = f"\n\n{_PREFOLD_REMINDER}"
        if content.endswith(marker):
            return {**message, "content": content[: -len(marker)]}
    elif isinstance(content, list) and content:
        last = content[-1]
        if isinstance(last, dict) and last.get("type") == "text" and last.get("text") == _PREFOLD_REMINDER:
            rest = content[:-1]
            return None if not rest else {**message, "content": rest}
    return message


def _strip_merged_bridge(message: Dict[str, Any]) -> Dict[str, Any]:
    """Undo ``_merge_bridge`` (role-alternation fallback) so the old bridge is re-folded, not stacked."""
    content = message.get("content")
    if isinstance(content, str):
        if content.startswith(BRIDGE_PREFIX) and BRIDGE_END in content:
            return {**message, "content": content.split(BRIDGE_END, 1)[1]}
        cut = content.rfind("\n\n" + BRIDGE_PREFIX)
        if content.endswith(BRIDGE_END) and cut >= 0:
            return {**message, "content": content[:cut]}
    elif isinstance(content, list) and content:
        def is_bridge_block(block: Any) -> bool:
            text = block.get("text") if isinstance(block, dict) else None
            return isinstance(text, str) and text.startswith(BRIDGE_PREFIX) and text.endswith(BRIDGE_END)
        if is_bridge_block(content[0]):
            return {**message, "content": content[1:]}
        if is_bridge_block(content[-1]):
            return {**message, "content": content[:-1]}
    return message


def _merge_bridge(message: Dict[str, Any], bridge: str, *, prepend: bool) -> Dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        block = {"type": "text", "text": bridge + BRIDGE_END}
        return {**message, "content": [block, *content] if prepend else [*content, block]}
    base = _text_of(content)
    return {**message, "content": bridge + BRIDGE_END + base if prepend else f"{base}\n\n{bridge}{BRIDGE_END}"}


def _append_text(message: Dict[str, Any], text: str) -> Dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        return {**message, "content": [*content, {"type": "text", "text": text}]}
    return {**message, "content": f"{_text_of(content)}\n\n{text}"}


def _brief(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

COMMIT_NOTE_SCHEMA = {
    "name": "commit_note",
    "description": (
        "Session working fact board for multi-step investigations and coding (CONFIRMED/REFUTED notes "
        "auto-sync into HippoGraph L4 on compaction or session end). Reusing slot_id creates a new version."),
    "parameters": {
        "type": "object",
        "properties": {
            "slot_id": {"type": "string", "description": "Stable slot key for the finding."},
            "status": {"type": "string", "enum": list(BOARD_STATUSES)},
            "title": {"type": "string"},
            "location": {"type": "string", "description": "File, service, or URL."},
            "summary": {"type": "string", "description": "Self-contained finding summary."},
            "evidence_cards": {"type": "array", "items": {"type": "string"}, "description": "Card IDs (e.g. C-001)."},
            "persist": {"type": "boolean", "description": "Immediately sync CONFIRMED/REFUTED to HippoGraph L4."},
        },
        "required": ["slot_id", "status", "title"],
    },
}
FOLD_EPOCH_SCHEMA = {
    "name": "fold_epoch",
    "description": (
        "Do NOT call in regular chat — the engine evicts old tool logs automatically. Use only to explicitly "
        "close a large autonomous work phase."),
    "parameters": {
        "type": "object",
        "properties": {"phase_summary": {"type": "string", "description": "What was established and what comes next."}},
        "required": ["phase_summary"],
    },
}
RELOAD_CARD_SCHEMA = {
    "name": "reload_card",
    "description": "Restore the verbatim raw tool output from an evicted card by ID (e.g. C-001).",
    "parameters": {
        "type": "object",
        "properties": {"card_id": {"type": "string"}},
        "required": ["card_id"],
    },
}


def _real_user_indexes(
    msgs: List[Dict[str, Any]],
    synthetic_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> List[int]:
    return [
        i for i, m in enumerate(msgs)
        if not _is_standalone_bridge(m) and _inspect_user_turn(m, synthetic_fn)[0] == ""
    ]


def _replace_tool_text(content: Any, stub: str) -> Any:
    """Replace only text blocks with a card stub while preserving multimodal non-text blocks (e.g. images)."""
    if isinstance(content, list):
        non_text = [b for b in content if isinstance(b, dict) and b.get("type") not in ("text", "input_text", None)]
        if non_text:
            return [{"type": "text", "text": stub}, *non_text]
    return stub


def _count_multimodal_blocks(content: Any) -> int:
    if not isinstance(content, list):
        return 0
    count = 0
    for b in content:
        if not isinstance(b, dict):
            continue
        btype = b.get("type")
        if btype == "tool_result":
            count += _count_multimodal_blocks(b.get("content"))
        elif isinstance(btype, str) and btype not in ("text", "input_text", "tool_use"):
            count += 1
    return count


def _estimate_tokens(msgs: List[Dict[str, Any]]) -> int:
    """Rough token count (chars / 3, the conservative ratio for code/logs) used when no provider usage is known."""
    chars = 0
    for m in msgs:
        raw = m.get("content")
        chars += len(_text_of(raw)) + 16 + 6000 * _count_multimodal_blocks(raw)
        for tc in _iter_tool_calls(m):
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            chars += len(str(fn.get("arguments", "")))
    return chars // 3


def _call_label(tc: Any) -> str:
    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
    return f"{fn.get('name', 'tool')}({_brief(str(fn.get('arguments', '')), 80)})"


def _is_card_stub(text: str) -> bool:
    return any(text.startswith(prefix) for prefix in _LEGACY_CARD_STUB_PREFIXES)


def _card_stub(card: "EvictedCard", chars: int) -> str:
    return (f"{CARD_STUB_PREFIX}{card.card_id[2:]} | {_brief(card.title, 60)} | {chars} chars — "
            f'call reload_card("{card.card_id}") if you need the exact raw output]')


class EpochRefoldContextEngine(ContextEngine):
    """Epoch-triggered refold engine: Tier-1 dead-output eviction, Tier-2 volume-triggered fold, fact board, cards."""

    def __init__(self, *, context_length: int = 0, high_water_tokens: int = 180_000, hard_ceiling_tokens: int = 260_000,
                 protect_first_n: int = 2, protect_last_n: int = 6, card_min_chars: int = 1200,
                 warn_grace_turns: int = 2, min_tail_user_messages: int = _MIN_TAIL_USER_FLOOR,
                 proactive_prune_min_reclaim_tokens: int = 20_000, soft_prune_tokens: int = 65_000,
                 protected_user_turns_for_prune: int = 2, data_home: Optional[str] = None,
                 read_only: bool = False, prefold_warning: bool = True,
                 synthetic_user_fn: Optional[Callable[[Dict[str, Any]], bool]] = None) -> None:
        super().__init__(context_length=context_length)
        self.config_hwm = max(1, int(high_water_tokens))
        self.config_hard = max(self.config_hwm, int(hard_ceiling_tokens))
        self.protect_first_n = max(0, int(protect_first_n))
        self.protect_last_n = max(1, int(protect_last_n))
        self.card_min_chars = max(1, int(card_min_chars))
        self.warn_grace_turns = max(1, int(warn_grace_turns))
        self.min_tail_user_messages = max(_MIN_TAIL_USER_FLOOR, int(min_tail_user_messages))
        self.proactive_prune_min_reclaim_tokens = max(0, int(proactive_prune_min_reclaim_tokens))
        self.soft_prune_tokens = max(0, int(soft_prune_tokens))
        self.protected_user_turns_for_prune = max(1, int(protected_user_turns_for_prune))
        self._data_home = data_home
        self.read_only = bool(read_only)
        self.prefold_warning = bool(prefold_warning)
        self._synthetic_user_fn = synthetic_user_fn
        self._effective_hwm = self.config_hwm
        self._effective_hard_ceiling = self.config_hard
        self.threshold_tokens = self._effective_hwm if self.prefold_warning else self._effective_hard_ceiling
        self.session_id = ""
        self._l4_store: Any = None
        self._state_sig: Optional[Tuple[int, int]] = None
        self._lock_depth = 0
        self._thread_lock = threading.RLock()
        self._reset_epoch_state()
        if self.context_length > 0:
            self.update_model("", self.context_length)

    @property
    def name(self) -> str:
        return "epoch_refold"

    def _reset_epoch_state(self) -> None:
        self.epoch_idx = 1
        self.board: Dict[str, BoardNote] = {}
        self.board_history: List[Dict[str, Any]] = []
        self.cards: Dict[str, EvictedCard] = {}
        self._next_card_num: int = 1
        self.phase_summaries: List[str] = []
        self.action_trail: List[str] = []
        self.dialogue_ledger: List[str] = []
        self._ledger_turns = 0
        self._l4_synced: Dict[str, int] = {}
        self.reloads = 0
        self._explicit_fold_pending = False
        self._pending_phase_summary = ""
        self._warn_sent_in_epoch = False
        self._responses_seen = 0
        self._warn_at_response = 0
        self._state_sig = None

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_thread_lock", None)
        state.pop("_l4_store", None)
        state["_lock_depth"] = 0
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._thread_lock = threading.RLock()
        self._l4_store = None
        self._lock_depth = 0

    # -- thresholds ------------------------------------------------------------

    def update_model(self, model: str, context_length: int, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "") -> None:
        """Volume thresholds shrink to fit the window (55% / 72%) and never exceed the configured ones."""
        self.context_length = context_length
        hwm, hard = self.config_hwm, self.config_hard
        if context_length and context_length > 0:
            hwm = min(hwm, int(context_length * 0.55))
            hard = min(hard, int(context_length * 0.72))
        self._effective_hwm = max(1, hwm)
        self._effective_hard_ceiling = max(self._effective_hwm, hard)
        active_threshold = self._effective_hwm if self.prefold_warning else self._effective_hard_ceiling
        self.threshold_tokens = active_threshold
        if context_length and context_length > 0:
            self.threshold_percent = active_threshold / context_length

    def update_from_response(self, usage: Dict[str, Any]) -> None:
        with self._state_lock():
            self._reload_if_changed()
            self.last_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            self.last_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            self.last_total_tokens = int(usage.get("total_tokens", 0) or 0)
            self._responses_seen += 1
            if self.last_prompt_tokens >= self._effective_hwm or self._warn_sent_in_epoch:
                self._save_state()

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        tokens = self.last_prompt_tokens if prompt_tokens is None else prompt_tokens
        if self._explicit_fold_pending or tokens >= self._effective_hard_ceiling:
            return True
        grace_over = self._responses_seen - self._warn_at_response >= self.warn_grace_turns
        return self.prefold_warning and self._warn_sent_in_epoch and grace_over and tokens >= self._effective_hwm

    # -- L8 TAMAS soft warning -----------------------------------------------------

    def select_context(
        self,
        request_messages: List[Dict[str, Any]],
        *,
        conversation_messages: Optional[List[Dict[str, Any]]] = None,
        incoming_message: Optional[Dict[str, Any]] = None,
        budget_tokens: int = 0,
    ) -> Optional[List[Dict[str, Any]]]:
        """Once per epoch, past the high-water mark: the same request plus one trailing reminder. The persisted
        transcript is never touched and the reminder rides the tail, so the cached prefix stays intact."""
        if not self.prefold_warning:
            return None
        with self._state_lock():
            self._reload_if_changed()
            if (self._warn_sent_in_epoch or not request_messages
                    or not (self._effective_hwm <= self.last_prompt_tokens < self._effective_hard_ceiling)):
                return None
            self._warn_sent_in_epoch = True
            self._warn_at_response = self._responses_seen
            self._save_state()
        out = list(request_messages)
        last = out[-1]
        if last.get("role") == "user":  # strict alternation: fold into the final user turn instead of adding a second one
            out[-1] = _append_text(last, _PREFOLD_REMINDER)
        else:
            out.append({"role": "user", "content": _PREFOLD_REMINDER})
        return out

    # -- Tier 1: demand-driven eviction of dead tool outputs -------------------------

    def _prune_plan(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: Optional[int],
        *,
        include_current_turn: bool = False,
    ) -> Tuple[List[int], int]:
        """Indexes of heavy, not-yet-carded tool outputs strictly before the protected user turns (or across all
        turns when ``include_current_turn=True`` for emergency single-turn overflow), and reclaimable tokens."""
        if include_current_turn:
            boundary = len(messages)
        else:
            user_idxs = _real_user_indexes(messages, self._synthetic_user_fn)
            if not user_idxs:
                return [], 0
            turns = self.protected_user_turns_for_prune
            if current_tokens is not None and current_tokens > self._effective_hard_ceiling * 0.85:
                turns = 1  # emergency: only the current turn stays sacred
            boundary = user_idxs[-min(turns, len(user_idxs))]
        indexes: List[int] = []
        excess_chars = 0
        for i in range(boundary):
            m = messages[i]
            if not _is_tool_result_msg(m):
                continue
            if m.get("role") == "tool":
                text = _text_of(m.get("content"))
                if len(text) < self.card_min_chars or _is_card_stub(text):
                    continue
                indexes.append(i)
                excess_chars += len(text) - _STUB_OVERHEAD_CHARS
            else:
                gain = sum(
                    len(_text_of(b.get("content"))) - _STUB_OVERHEAD_CHARS
                    for b in m["content"]
                    if isinstance(b, dict) and b.get("type") == "tool_result"
                    and len(_text_of(b.get("content"))) >= self.card_min_chars
                    and not _is_card_stub(_text_of(b.get("content")))
                )
                if gain > 0:
                    indexes.append(i)
                    excess_chars += gain
        return indexes, max(0, excess_chars) // 3

    def prune_tool_results_only(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: Optional[int] = None,
        *,
        include_current_turn: bool = False,
        force: bool = False,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Move dead heavy tool outputs of past turns into ``C-NNN`` cards. Everything from the previous user turn
        on, and every user/assistant message, is untouched unless ``include_current_turn=True``. No-op returns the
        SAME list object; otherwise a NEW list whose evicted rows are shallow copies."""
        if self.read_only and self.session_id:
            return messages, 0  # stateless read-only sessions must not emit unpersisted C-NNN stubs
        with self._state_lock():
            self._reload_if_changed()
            indexes, reclaimable = self._prune_plan(messages, current_tokens, include_current_turn=include_current_turn)
            if not indexes:
                return messages, 0
            if not force:
                soft_limit = min(self.soft_prune_tokens, max(1, self._effective_hard_ceiling // 2))
                min_reclaim = min(self.proactive_prune_min_reclaim_tokens, max(0, soft_limit // 2))
                floor = min(_SOFT_PRUNE_RECLAIM_FLOOR, max(1, int(soft_limit * 0.55)))
                if reclaimable < min_reclaim:
                    return messages, 0
                if current_tokens is not None and current_tokens < soft_limit and reclaimable < floor:
                    return messages, 0
            snap = self._snapshot_state()
            titles = self._tool_titles(messages)
            known = {c.digest: c for c in self.cards.values()}
            keep_digests = set()
            for i in indexes:
                m = messages[i]
                if m.get("role") == "tool":
                    keep_digests.add(hashlib.sha1(_text_of(m.get("content")).encode("utf-8", "ignore")).hexdigest())
                else:
                    for b in m["content"]:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            bt = _text_of(b.get("content"))
                            if len(bt) >= self.card_min_chars and not _is_card_stub(bt):
                                keep_digests.add(hashlib.sha1(bt.encode("utf-8", "ignore")).hexdigest())
            keep_ids = self._referenced_card_ids(messages)
            out = list(messages)
            for i in indexes:
                m = messages[i]
                if m.get("role") == "tool":
                    text = _text_of(m.get("content"))
                    card = self._card_for(
                        text, titles.get(m.get("tool_call_id", ""), m.get("name") or "tool"), known,
                        keep_digests=keep_digests, keep_ids=keep_ids,
                    )
                    out[i] = {**m, "content": _replace_tool_text(m.get("content"), _card_stub(card, len(text)))}
                else:
                    new_blocks = []
                    for b in m["content"]:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            bt = _text_of(b.get("content"))
                            if len(bt) >= self.card_min_chars and not _is_card_stub(bt):
                                card = self._card_for(
                                    bt, titles.get(str(b.get("tool_use_id", "")), "tool"), known,
                                    keep_digests=keep_digests, keep_ids=keep_ids,
                                )
                                new_blocks.append({**b, "content": _replace_tool_text(b.get("content"), _card_stub(card, len(bt)))})
                                continue
                        new_blocks.append(b)
                    out[i] = {**m, "content": new_blocks}
            if not self.read_only and self._save_state() is False:
                self._restore_state(snap)
                return messages, 0
            return out, len(indexes)

    def _referenced_card_ids(self, messages: Sequence[Dict[str, Any]]) -> set:
        ids = {cid for n in self.board.values() for cid in n.evidence}
        for m in messages:
            if _is_tool_result_msg(m):
                t = _text_of(m.get("content"))
                if _is_card_stub(t) or "reload_card(" in t:
                    ids.update(re.findall(r"C-\d+", t))
        return ids

    @staticmethod
    def _tool_titles(messages: List[Dict[str, Any]]) -> Dict[str, str]:
        return {tc.get("id", ""): _call_label(tc) for m in messages if _has_tool_calls(m)
                for tc in _iter_tool_calls(m)}

    def _card_for(self, text: str, title: str, known: Dict[str, EvictedCard],
                  *, keep_digests: Optional[set] = None, keep_ids: Optional[set] = None) -> EvictedCard:
        """Card holding ``text`` verbatim; identical outputs share one card (``known`` maps digest -> card)."""
        digest = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()
        if digest in known:
            return known[digest]
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        card_id = f"C-{self._next_card_num:03d}"
        self._next_card_num += 1
        card = EvictedCard(card_id, title, text, self.epoch_idx,
                           f"{_brief(title, 60)} ({len(text)} chars): {_brief(first, 100)}", digest)
        self.cards[card_id] = known[digest] = card
        if len(self.cards) > _MAX_CARDS:
            protected = keep_digests or set()
            protected_ids = keep_ids or set()
            for oldest_key in list(self.cards):
                if len(self.cards) <= _MAX_CARDS:
                    break
                cand = self.cards[oldest_key]
                if cand.digest in protected or oldest_key in protected_ids or oldest_key == card_id:
                    continue
                evicted = self.cards.pop(oldest_key, None)
                if evicted is not None and known.get(evicted.digest) is evicted:
                    known.pop(evicted.digest, None)
        return card

    # -- Tier 2: epoch fold ------------------------------------------------------------

    def _tail_anchor(self, rest: List[Dict[str, Any]], user_idxs: List[int]) -> int:
        """First index of the protected tail in a multi-turn dialogue: the last ``min_tail_user_messages`` user
        turns (each starts one message early so the bridge sits before an assistant reply, never next to a user
        turn). If that tail eats more than 70% of the window, fall back towards just the current turn."""
        window = self.context_length or self._effective_hard_ceiling
        k = min(self.min_tail_user_messages, len(user_idxs))
        while True:
            anchor = user_idxs[-k]
            start = _txn_start(rest, anchor - 1) if anchor > 0 else 0
            if k == 1 or _estimate_tokens(rest[start:]) <= window * _TAIL_WINDOW_SHARE:
                return start
            k -= 1

    def _split(self, messages: List[Dict[str, Any]]) -> Tuple[list, list, list, list]:
        n_sys = 0
        while n_sys < len(messages) and messages[n_sys].get("role") == "system":
            n_sys += 1
        rest = []
        for m in messages[n_sys:]:
            if _is_standalone_bridge(m):
                continue
            cleaned = _strip_prefold_reminder(_strip_merged_bridge(m))
            if cleaned is not None:
                rest.append(cleaned)
        user_idxs = _real_user_indexes(rest, self._synthetic_user_fn)
        head_end = 0
        if len(user_idxs) < 2:  # single-task autonomous run: the task (first user turn) stays pinned at the head
            while head_end < min(self.protect_first_n, len(rest)):
                head_end = _txn_end(rest, head_end)
            if user_idxs:
                head_end = max(head_end, user_idxs[0] + 1)
        tail_start = _txn_start(rest, max(len(rest) - self.protect_last_n, head_end))
        if len(user_idxs) >= 2:  # multi-turn: the current turn and the last N user turns are never folded
            tail_start = min(tail_start, self._tail_anchor(rest, user_idxs))
        tail_start = max(tail_start, head_end)
        return list(messages[:n_sys]), rest[:head_end], rest[head_end:tail_start], rest[tail_start:]

    def _emergency_tool_prune_ready(self, messages: List[Dict[str, Any]], tokens: Optional[int] = None) -> bool:
        indexes, reclaimable = self._prune_plan(messages, tokens, include_current_turn=True)
        if not indexes:
            return False
        est = tokens if (tokens is not None and tokens > 0) else _estimate_tokens(messages)
        return est >= self.threshold_tokens or reclaimable >= max(
            self.proactive_prune_min_reclaim_tokens, _SOFT_PRUNE_RECLAIM_FLOOR
        )

    def has_content_to_compress(self, messages: List[Dict[str, Any]]) -> bool:
        if self._split(messages)[2]:
            return True
        est = max(self.last_prompt_tokens, _estimate_tokens(messages))
        return (self._explicit_fold_pending or est >= self._effective_hard_ceiling) and self._emergency_tool_prune_ready(
            messages, est
        )

    def _pressure_relieved(self, freed: int, remaining: int) -> bool:
        return (remaining < self._effective_hwm * 0.85
                or (freed >= self._effective_hwm * 0.25 and remaining < self._effective_hard_ceiling))

    def compress(self, messages: List[Dict[str, Any]], current_tokens: Optional[int] = None,
                 focus_topic: Optional[str] = None, force: bool = False, memory_context: str = "") -> List[Dict[str, Any]]:
        try:
            with self._state_lock():
                self._reload_if_changed()
                return self._compress(messages, current_tokens, focus_topic, force, memory_context)
        finally:
            self._sync_board_to_l4()

    def _compress(self, messages: List[Dict[str, Any]], current_tokens: Optional[int], focus_topic: Optional[str],
                  force: bool, memory_context: str) -> List[Dict[str, Any]]:
        tokens = current_tokens if current_tokens and current_tokens > 0 else (
            self.last_prompt_tokens if self.last_prompt_tokens > 0 else None)
        working, pruned_n = self.prune_tool_results_only(messages, current_tokens=tokens)
        freed = 0
        if pruned_n:
            freed = max(0, _estimate_tokens(messages) - _estimate_tokens(working))
            remaining = max(0, tokens - freed) if tokens else _estimate_tokens(working)
            if not (force or self._explicit_fold_pending) and self._pressure_relieved(freed, remaining):
                self._warn_sent_in_epoch = False
                self._save_state()
                return working  # Tier 1 was enough: not a single dialogue message is folded

        est_working = (
            max(0, tokens - freed)
            if (tokens is not None and pruned_n)
            else (tokens if tokens is not None else _estimate_tokens(working))
        )
        system, head, middle, tail = self._split(working)
        head, middle, tail, mode = self._plan_layout(system, head, middle, tail)
        post_fold = max(0, est_working - _estimate_tokens(middle))
        need_emergency = (
            (not middle and (force or self._explicit_fold_pending or est_working >= self._effective_hard_ceiling))
            or (bool(middle) and post_fold >= self._effective_hard_ceiling)
        )
        if need_emergency and (force or self._emergency_tool_prune_ready(working, est_working)):
            working, extra_n = self.prune_tool_results_only(
                working, current_tokens=est_working, include_current_turn=True, force=True
            )
            if extra_n:
                pruned_n += extra_n
                freed = max(0, _estimate_tokens(messages) - _estimate_tokens(working))
                est_working = max(0, tokens - freed) if tokens is not None else _estimate_tokens(working)
                if not (force or self._explicit_fold_pending) and self._pressure_relieved(freed, est_working):
                    self._warn_sent_in_epoch = False
                    self._save_state()
                    return working
                system, head, middle, tail = self._split(working)
                head, middle, tail, mode = self._plan_layout(system, head, middle, tail)

        if not middle:
            was_pending = self._explicit_fold_pending or bool(self._pending_phase_summary)
            pending_summary = self._pending_phase_summary.strip()
            if pending_summary:
                self.phase_summaries.append(f"[Epoch {self.epoch_idx}] {_brief(pending_summary, 600)}")
                del self.phase_summaries[:-_MAX_PHASE_SUMMARIES]
            self._explicit_fold_pending = False
            self._pending_phase_summary = ""
            if pruned_n:
                self._warn_sent_in_epoch = False
                self._save_state()
                return working
            if was_pending:
                self._save_state()
            return messages

        snap = self._snapshot_state()
        explicit = self._explicit_fold_pending
        self._extend_ledger(middle, tail)
        for m in middle:
            if _has_tool_calls(m):
                self.action_trail.extend(_call_label(tc) for tc in _iter_tool_calls(m))
        del self.action_trail[:-_TRAIL_MAX]
        if not (self.read_only and self.session_id):
            self._evict_to_cards(middle, keep_ids=self._referenced_card_ids([*head, *tail]))
        focus = (focus_topic or "").strip()
        raw_summary = (self._pending_phase_summary.strip() or (f"Focus: {focus}" if focus else "")
                       or self._auto_summary(head, middle, synthetic_fn=self._synthetic_user_fn))
        summary = _brief(raw_summary, 600)
        self.phase_summaries.append(f"[Epoch {self.epoch_idx}] {summary}")
        del self.phase_summaries[:-_MAX_PHASE_SUMMARIES]
        bridge = self._render_bridge(summary, memory_context)
        if mode == "merge_tail":
            body = [*head, _merge_bridge(tail[0], bridge, prepend=True), *tail[1:]]
        elif mode == "merge_head":
            body = [*head[:-1], _merge_bridge(head[-1], bridge, prepend=False), *tail]
        else:
            body = [*head, {"role": mode, "content": bridge}, *tail]
        folded = [*system, *body]

        # Never let an automatic (non-forced, non-explicit) fold enlarge the context (small middle vs large bridge).
        if not explicit and not force and _estimate_tokens(folded) >= _estimate_tokens(working):
            self._restore_state(snap)
            return working if pruned_n else messages

        self.compression_count += 1
        self.epoch_idx += 1
        self._warn_sent_in_epoch = False
        self._explicit_fold_pending = False
        self._pending_phase_summary = ""
        if not self.read_only and self._save_state() is False:
            self._restore_state(snap)
            return working if pruned_n else messages
        return folded

    @staticmethod
    def _plan_layout(system: list, head: list, middle: list, tail: list) -> Tuple[list, list, list, str]:
        """Pick the bridge role so roles keep alternating. If neither role fits, widen the protected tail one
        transaction at a time; if nothing fits at all, merge the bridge into the adjacent user message."""
        if not middle:
            return head, middle, tail, "user"
        prev = (head or system or [{"role": "system"}])[-1].get("role")
        mid, tl = middle, tail
        while mid:
            nxt = tl[0].get("role") if tl else None
            for role in ("user", "assistant"):
                if role in _ALLOWED_NEXT.get(prev, ()) and (nxt is None or nxt in _ALLOWED_NEXT[role]):
                    return head, mid, tl, role
            cut = _txn_start(mid, len(mid) - 1)
            tl, mid = [*mid[cut:], *tl], mid[:cut]
        if tail and tail[0].get("role") == "user":
            return head, middle, tail, "merge_tail"
        if head and head[-1].get("role") == "user":
            return head, middle, tail, "merge_head"
        return head, middle, tail, "user"

    def _evict_to_cards(self, middle: List[Dict[str, Any]], *, keep_ids: Optional[set] = None) -> None:
        names = self._tool_titles(middle)
        known = {c.digest: c for c in self.cards.values()}
        for m in middle:
            role = m.get("role")
            if role not in ("tool", "user"):
                continue
            if role == "user" and _is_tool_result_msg(m):
                for b in m["content"]:
                    if not isinstance(b, dict) or b.get("type") != "tool_result":
                        continue
                    sub_raw = b.get("content")
                    sub_non = (
                        [x for x in sub_raw if isinstance(x, dict) and x.get("type") not in ("text", "input_text", None)]
                        if isinstance(sub_raw, list) else []
                    )
                    sub_txt = _text_of(sub_raw)
                    t_title = names.get(str(b.get("tool_use_id", "")), "tool")
                    if sub_non:
                        mm_raw = json.dumps(sub_non, ensure_ascii=False)
                        if len(mm_raw) > 4000:
                            mm_raw = mm_raw[:4000] + "... [multimodal payload truncated; raw binary not verbatim-recoverable]"
                        payload = f"{sub_txt}\n[multimodal blocks]: {mm_raw}" if sub_txt else f"[multimodal blocks]: {mm_raw}"
                        self._card_for(payload, t_title, known, keep_ids=keep_ids)
                    elif len(sub_txt) >= self.card_min_chars and not _is_card_stub(sub_txt):
                        self._card_for(sub_txt, t_title, known, keep_ids=keep_ids)
                continue
            raw = m.get("content")
            non_text = (
                [b for b in raw if isinstance(b, dict) and b.get("type") not in ("text", "input_text", None)]
                if isinstance(raw, list) else []
            )
            text = _text_of(raw)
            if non_text:
                # Preserve non-text block metadata (truncated for huge binary data URIs) so multimodal tool/user outputs
                # folded in Tier 2 are not silently dropped or falsely claimed verbatim-recoverable.
                mm_raw = json.dumps(non_text, ensure_ascii=False)
                if len(mm_raw) > 4000:
                    mm_raw = mm_raw[:4000] + "... [multimodal payload truncated; raw binary not verbatim-recoverable]"
                payload = f"{text}\n[multimodal blocks]: {mm_raw}" if text else f"[multimodal blocks]: {mm_raw}"
                title = (
                    "user_multimodal"
                    if role == "user"
                    else names.get(m.get("tool_call_id", ""), m.get("name") or "tool")
                )
                self._card_for(payload, title, known, keep_ids=keep_ids)
                continue
            if role != "tool" or len(text) < self.card_min_chars or _is_card_stub(text):
                continue
            self._card_for(text, names.get(m.get("tool_call_id", ""), m.get("name") or "tool"), known, keep_ids=keep_ids)

    # -- dialogue thread ---------------------------------------------------------------

    def _extend_ledger(self, middle: List[Dict[str, Any]], tail: List[Dict[str, Any]]) -> None:
        """One chronological ledger line per folded human user turn: (user message -> its final assistant reply).
        Synthetic nudges keep the turn open; background notifications close the previous turn without logging."""
        seq = [*middle, *tail]
        pred = getattr(self, "_synthetic_user_fn", None)
        starts: List[Tuple[int, str, str]] = []
        for idx, msg in enumerate(seq):
            kind, stripped = _inspect_user_turn(msg, pred)
            if kind in ("", "bg"):
                starts.append((idx, kind, stripped))
        for pos, (i, kind, stripped) in enumerate(starts):
            if i >= len(middle):
                break
            if kind == "bg":
                continue
            end = starts[pos + 1][0] if pos + 1 < len(starts) else len(seq)
            reply = ""
            for m in seq[i + 1:end]:
                if m.get("role") == "assistant" and _text_of(m.get("content")).strip():
                    reply = _text_of(m.get("content"))
            self._ledger_turns += 1
            self.dialogue_ledger.append(
                f"Turn #{self._ledger_turns} | User: «{_brief(stripped, 180)}» -> "
                f"Assistant: «{_brief(reply, 220) or '(no text reply)'}»")
        del self.dialogue_ledger[:-_LEDGER_STORE_MAX]

    @staticmethod
    def _auto_summary(
        head: List[Dict[str, Any]],
        middle: List[Dict[str, Any]],
        *,
        synthetic_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> str:
        users = [s for m in middle for k, s in (_inspect_user_turn(m, synthetic_fn),) if k == "" and s]
        if users:
            topics = "; ".join(_brief(t, 80) for t in users[:5]) + (f"; … (+{len(users) - 5})" if len(users) > 5 else "")
            return f"Folded earlier dialogue turns ({len(users)}): {topics}."
        tools = sum(1 for m in middle if m.get("role") == "tool")
        task = next((s for m in head for k, s in (_inspect_user_turn(m, synthetic_fn),) if k == "" and s), "")
        return (f"Folded work phase: {len(middle)} messages, {tools} tool results"
                + (f"; task: «{_brief(task, 120)}»" if task else "") + ".")

    def _render_ledger(self) -> str:
        filtered = [ln for ln in self.dialogue_ledger if not _LEDGER_LEGACY_RE.match(ln)]
        if not filtered:
            return ""
        dropped = len(self.dialogue_ledger) - len(filtered)
        recent = filtered[-_LEDGER_WINDOW:]
        while len(recent) > 1 and sum(map(len, recent)) > _LEDGER_MAX_CHARS:
            recent = recent[1:]
        total = max(len(filtered), self._ledger_turns - dropped)
        return f"PREVIOUS DIALOGUE THREAD (last {len(recent)} of {total}):\n" + "\n".join(recent)

    def _format_board_line(self, note: BoardNote, mode: str) -> str:
        tag = " [L4]" if self._l4_synced.get(note.slot_id) == note.version else ""
        slot_label = _brief(note.slot_id, 120)
        if mode == "full":
            ev = f" (evidence: {', '.join(note.evidence[:3])})" if note.evidence else ""
            return f"- [{slot_label} | {note.location or '-'}] {note.title}: {_brief(note.summary, 700)}{ev}{tag}"
        return f"- [{slot_label}] {_brief(note.title, 80)}: {_brief(note.summary, 120)}{tag}"

    def _format_board_sections(self, modes: Dict[str, str]) -> str:
        sections = (
            ("CONFIRMED", "FACT BOARD — CONFIRMED"),
            ("HYPOTHESIS", "OPEN HYPOTHESES"),
            ("REFUTED", "REFUTED (do NOT treat these as true)"),
        )
        board_parts: List[str] = []
        for status, header in sections:
            notes = [n for n in self.board.values() if n.status == status]
            if not notes:
                continue
            goal = [n for n in notes if n.slot_id == "session.goal"]
            rest = [n for n in notes if n.slot_id != "session.goal"]
            omitted = sum(1 for n in rest if modes.get(n.slot_id) == "omitted")
            lines = [self._format_board_line(n, modes[n.slot_id]) for n in goal if modes.get(n.slot_id) != "omitted"]
            if omitted:
                lines.append(f"... (+{omitted} older slots omitted)")
            lines.extend(
                self._format_board_line(n, modes[n.slot_id]) for n in rest if modes.get(n.slot_id) != "omitted"
            )
            board_parts.append(f"{header} ({len(notes)}):\n" + "\n".join(lines))
        if not any(n.status == "CONFIRMED" for n in self.board.values()):
            board_parts.append("FACT BOARD — CONFIRMED: empty. Pin established findings with commit_note(status='CONFIRMED').")
        return "\n\n".join(board_parts)

    def _render_board(self) -> str:
        non_goal_keys = [k for k in self.board if k != "session.goal"]
        full_keys = set(non_goal_keys[-8:])
        if "session.goal" in self.board:
            full_keys.add("session.goal")
        modes = {k: ("full" if k in full_keys else "compact") for k in self.board}
        rendered = self._format_board_sections(modes)
        if len(rendered) <= BOARD_RENDER_MAX_CHARS:
            return rendered
        degrade_order = [
            k for k in non_goal_keys if self.board[k].status in ("CONFIRMED", "HYPOTHESIS")
        ] + [k for k in non_goal_keys if self.board[k].status == "REFUTED"]
        for k in degrade_order:
            if len(rendered) <= BOARD_RENDER_MAX_CHARS:
                return rendered
            if modes[k] == "full":
                modes[k] = "compact"
                rendered = self._format_board_sections(modes)
        for k in degrade_order:
            if len(rendered) <= BOARD_RENDER_MAX_CHARS:
                return rendered
            if modes[k] == "compact":
                modes[k] = "omitted"
                rendered = self._format_board_sections(modes)
        if len(rendered) > BOARD_RENDER_MAX_CHARS and modes.get("session.goal") == "full":
            modes["session.goal"] = "compact"
            rendered = self._format_board_sections(modes)
        return rendered if len(rendered) <= BOARD_RENDER_MAX_CHARS else rendered[:BOARD_RENDER_MAX_CHARS]

    def _render_bridge(self, summary: str, memory_context: str) -> str:
        parts = [f"{BRIDGE_PREFIX} — Epoch {self.epoch_idx}] The earlier part of this conversation was folded to save context. "
                 "The dialogue thread, fact board and card catalogue below are the record of it; the most recent "
                 "user turns are kept verbatim."]
        parts.append("PHASE SUMMARY:\n" + summary)
        ledger = self._render_ledger()
        if ledger:
            parts.append(ledger)
        if len(self.phase_summaries) > 1:
            parts.append("EARLIER PHASES:\n" + "\n".join(f"- {s}" for s in self.phase_summaries[-9:-1]))
        parts.append(self._render_board())
        if self.cards:
            cards = list(self.cards.values())
            lines = [f"- [{c.card_id}] {c.summary_stub}" for c in cards[-_STUB_CATALOG_MAX:]]
            older = len(cards) - len(lines)
            first_omitted = cards[0].card_id
            last_omitted = cards[older - 1].card_id if older > 0 else ""
            head = f"EVICTED TOOL RESULTS ({len(cards)}; verbatim via reload_card('{cards[-1].card_id}')):"
            parts.append(head + (f"\n({older} older cards omitted; ids {first_omitted}..{last_omitted})" if older else "") + "\n" + "\n".join(lines))
        if self.action_trail:
            parts.append("RECENT ACTIONS (already done, avoid repeating):\n" + "\n".join(f"- {a}" for a in self.action_trail[-30:]))
        if memory_context and memory_context.strip():
            parts.append("MEMORY CONTEXT:\n" + sanitize_memory_context(memory_context))
        return "\n\n".join(parts)

    # -- L5 board -> L4 HippoGraph --------------------------------------------------------

    def _home(self) -> str:
        if self._data_home:
            return str(Path(self._data_home).expanduser())
        return str(
            Path(os.environ.get("EPOCH_MEMORY_HOME") or "~/.epoch-memory").expanduser()
        )

    def _sync_board_to_l4(self, store: Any = None) -> int:
        """Mirror CONFIRMED/REFUTED board slots (once per slot version) into ``<data_home>/hippograph.db``.
        Fail-open: an unwritable DB never breaks compaction. Returns the number written."""
        if self.read_only:
            return 0
        with self._state_lock():
            self._reload_if_changed()
            pending = [
                n for n in self.board.values()
                if (n.status in _L4_SYNC_STATUSES and self._l4_synced.get(n.slot_id) != n.version)
                or (n.status == "HYPOTHESIS" and 0 < self._l4_synced.get(n.slot_id, 0) < n.version)
            ]
            if not pending:
                return 0
            if store is None:
                store = getattr(self, "_l4_store", None)
            owns_store = store is None
            written = 0
            synced_any = False
            try:
                if owns_store:
                    from .hippograph import HippoGraphStore
                    store = HippoGraphStore(Path(self._home()) / _L4_DB_NAME)
                for note in pending:
                    try:
                        if note.status == "HYPOTHESIS":
                            if self._retire_downgraded_note(store, note):
                                self._l4_synced.pop(note.slot_id, None)
                                synced_any = True
                            continue
                        status = self._remember_note(store, note)
                        if status == "written":
                            written += 1
                            self._l4_synced[note.slot_id] = note.version
                            synced_any = True
                        elif status == "exists":
                            self._l4_synced[note.slot_id] = note.version
                            synced_any = True
                    except Exception as note_exc:  # noqa: BLE001 - one bad note must not abort other valid notes
                        logger.debug("epoch_refold: skipped note %s during L5->L4 sync: %s", note.slot_id, note_exc)
            except Exception as exc:  # noqa: BLE001 - L4 is best-effort
                logger.debug("epoch_refold: L5->L4 sync skipped: %s", exc)
            finally:
                if owns_store and store is not None:
                    store.close()
            if synced_any:
                self._save_state()
            return written

    def _note_text_and_rec_id(self, slot_id: str, version: int, status: str, title: str, summary: str,
                              evidence: Sequence[str], location: str = "") -> Tuple[str, str]:
        text = f"{title}: {summary}" if (title and summary) else (title or summary)
        if evidence:
            text += f" (evidence: {', '.join(evidence)})"
        rec_id = "l5_" + hashlib.sha1(
            f"{self.session_id}|{slot_id}|{version}|{status}|{location}|{text}".encode("utf-8")
        ).hexdigest()[:16]
        return text, rec_id

    def _retire_downgraded_note(self, store: Any, note: BoardNote) -> bool:
        return store.retire_board_note(
            note.slot_id, session_id=self.session_id, reason="downgraded to hypothesis"
        ) != "pinned"

    def _remember_note(self, store: Any, note: BoardNote) -> str:
        refuted = note.status == "REFUTED"
        text, rec_id = self._note_text_and_rec_id(
            note.slot_id, note.version, note.status, note.title, note.summary, note.evidence, note.location
        )
        return store.sync_board_note(
            text,
            slot_id=note.slot_id,
            title=note.title,
            location=note.location,
            session_id=self.session_id,
            rec_id=rec_id,
            refuted=refuted,
            evidence=list(note.evidence),
        )

    # -- tools -----------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [COMMIT_NOTE_SCHEMA, FOLD_EPOCH_SCHEMA, RELOAD_CARD_SCHEMA]

    def handle_tool_call(self, name: str, args: Dict[str, Any], **kwargs) -> str:
        handler = {"commit_note": self._tool_commit_note, "fold_epoch": self._tool_fold_epoch,
                   "reload_card": self._tool_reload_card}.get(name)
        if handler is None:
            return json.dumps({"error": f"Unknown context engine tool: {name}"})
        try:
            return json.dumps(handler(args or {}), ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 - tools must always answer with JSON
            return json.dumps({"error": f"{name} failed: {exc}"})

    def _tool_commit_note(self, args: Dict[str, Any]) -> Dict[str, Any]:
        status = str(args.get("status", "")).strip().upper()
        if status not in BOARD_STATUSES:
            return {"error": f"status must be one of {', '.join(BOARD_STATUSES)}"}
        title = str(args.get("title", "")).strip()[:160]
        summary = str(args.get("summary", "")).strip()[:1400]
        if not title and not summary:
            return {"error": "title or summary must be non-empty"}
        with self._state_lock():
            self._reload_if_changed()
            slot = str(args.get("slot_id", "")).strip()
            if not slot:
                prefix = f"{self.session_id}:" if self.session_id else ""
                slot = f"{prefix}N-{len(self.board) + 1:02d}"
            raw_cards = args.get("evidence_cards") or []
            wanted = [str(c).strip().upper() for c in (raw_cards if isinstance(raw_cards, list) else [raw_cards]) if str(c).strip()]
            evidence = [c for c in wanted if c in self.cards]
            previous = self.board.get(slot)
            note = BoardNote(
                slot_id=slot, status=status, title=title,
                location=str(args.get("location", "")).strip()[:160], summary=summary,
                evidence=evidence, epoch_idx=self.epoch_idx, version=previous.version + 1 if previous else 1)
            if previous is not None:
                self.board_history.append({**asdict(previous), "superseded_by_version": note.version})
                del self.board_history[:-_MAX_BOARD_HISTORY]
            self.board.pop(slot, None)
            self.board[slot] = note
            self._save_state()
            result = {"ok": True, "slot_id": slot, "version": note.version, "status": status,
                      "superseded_previous": previous is not None, "evidence": evidence,
                      "unknown_cards": [c for c in wanted if c not in self.cards]}
            if is_truthy_value(args.get("persist", False)) and status in _L4_SYNC_STATUSES:
                self._sync_board_to_l4()
                result["persisted_to_l4"] = self._l4_synced.get(slot) == note.version
            return result

    def _tool_fold_epoch(self, args: Dict[str, Any]) -> Dict[str, Any]:
        with self._state_lock():
            self._reload_if_changed()
            self._explicit_fold_pending = True
            self._pending_phase_summary = str(args.get("phase_summary", "")).strip()
            self._save_state()
        return {"ok": True, "message": "Fold scheduled: the context is compacted at the next boundary. "
                                       "Keep working; pinned notes and evicted cards carry over."}

    def _tool_reload_card(self, args: Dict[str, Any]) -> Dict[str, Any]:
        with self._state_lock():
            self._reload_if_changed()
            card_id = str(args.get("card_id", "")).strip().upper()
            card = self.cards.get(card_id)
            if card is None:
                return {"error": f"card '{card_id}' not found", "available": list(self.cards)[-20:]}
            card.reload_count += 1
            self.reloads += 1
            if not self.read_only:
                self._save_state()
            return {"card_id": card.card_id, "title": card.title, "content": card.content}

    # -- session lifecycle & persistence ------------------------------------------

    def _snapshot_state(self) -> Dict[str, Any]:
        return {
            "epoch_idx": self.epoch_idx,
            "compression_count": self.compression_count,
            "board": {k: replace(v) for k, v in self.board.items()},
            "board_history": list(self.board_history),
            "cards": {k: replace(v) for k, v in self.cards.items()},
            "next_card_num": self._next_card_num,
            "phase_summaries": list(self.phase_summaries),
            "action_trail": list(self.action_trail),
            "dialogue_ledger": list(self.dialogue_ledger),
            "ledger_turns": self._ledger_turns,
            "l4_synced": dict(self._l4_synced),
            "reloads": self.reloads,
            "warn_sent_in_epoch": self._warn_sent_in_epoch,
            "explicit_fold_pending": self._explicit_fold_pending,
            "pending_phase_summary": self._pending_phase_summary,
        }

    def _restore_state(self, snap: Dict[str, Any]) -> None:
        self.epoch_idx = snap["epoch_idx"]
        self.compression_count = snap["compression_count"]
        self.board = snap["board"]
        self.board_history = snap["board_history"]
        self.cards = snap["cards"]
        self._next_card_num = snap["next_card_num"]
        self.phase_summaries = snap["phase_summaries"]
        self.action_trail = snap["action_trail"]
        self.dialogue_ledger = snap["dialogue_ledger"]
        self._ledger_turns = snap["ledger_turns"]
        self._l4_synced = snap["l4_synced"]
        self.reloads = snap["reloads"]
        self._warn_sent_in_epoch = snap["warn_sent_in_epoch"]
        self._explicit_fold_pending = snap["explicit_fold_pending"]
        self._pending_phase_summary = snap["pending_phase_summary"]

    @contextmanager
    def _state_lock(self) -> Iterator[None]:
        """Reentrant cross-process lock around load -> mutate -> save for shared session_id JSON files."""
        with self._thread_lock:
            fh = None
            if self._lock_depth == 0 and not self.read_only and self.session_id:
                path = self._state_path()
                if path is not None:
                    try:
                        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                        fh = open(path.with_suffix(".lock"), "a+b")
                        if _fcntl is not None:
                            _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
                        elif _msvcrt is not None:
                            fh.seek(0)
                            _msvcrt.locking(fh.fileno(), _msvcrt.LK_LOCK, 1)
                    except OSError:
                        if fh is not None:
                            try:
                                fh.close()
                            except OSError:
                                pass
                            fh = None
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
                if fh is not None:
                    try:
                        if _fcntl is not None:
                            _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
                        elif _msvcrt is not None:
                            fh.seek(0)
                            _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                    try:
                        fh.close()
                    except OSError:
                        pass

    def _reload_if_changed(self) -> None:
        path = self._state_path()
        if path is None:
            return
        try:
            st = path.stat()
        except OSError:
            return
        if (st.st_mtime_ns, st.st_size) != self._state_sig:
            self._load_state()

    def _state_path(self) -> Optional[Path]:
        if not self.session_id:
            return None
        safe = _SAFE_FILENAME_RE.sub("_", self.session_id)[:64]
        digest = hashlib.sha1(self.session_id.encode("utf-8", "ignore")).hexdigest()[:10]
        return Path(self._home()) / "epoch_refold" / f"{safe}_{digest}.json"

    def _save_state(self) -> bool:
        if self.read_only:
            return False
        path = self._state_path()
        if path is None:
            return True
        state = {
            "version": STATE_VERSION, "epoch_idx": self.epoch_idx, "compression_count": self.compression_count,
            "board": [asdict(n) for n in self.board.values()], "board_history": self.board_history[-_MAX_BOARD_HISTORY:],
            "cards": [asdict(c) for c in self.cards.values()],
            "next_card_num": self._next_card_num,
            "phase_summaries": self.phase_summaries[-_MAX_PHASE_SUMMARIES:],
            "action_trail": self.action_trail, "reloads": self.reloads,
            "dialogue_ledger": self.dialogue_ledger, "ledger_turns": self._ledger_turns,
            "l4_synced": self._l4_synced,
            "warn_sent_in_epoch": self._warn_sent_in_epoch,
            "warn_at_response": self._warn_at_response,
            "responses_seen": self._responses_seen,
            "explicit_fold_pending": self._explicit_fold_pending,
            "pending_phase_summary": self._pending_phase_summary,
        }
        tmp = ""
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")  # mkstemp => mode 0600
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False)
            os.replace(tmp, path)
            st = path.stat()
            self._state_sig = (st.st_mtime_ns, st.st_size)
            return True
        except (OSError, ValueError) as exc:
            logger.warning("epoch_refold: could not persist session state to %s: %s", path, exc)
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            return False

    def _load_state(self) -> None:
        path = self._state_path()
        if path is None or not path.is_file():
            return
        try:
            st = path.stat()
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or state.get("version") != STATE_VERSION:
                return
            self.epoch_idx = int(state["epoch_idx"])
            self.compression_count = int(state.get("compression_count", 0))
            self.board = {n["slot_id"]: BoardNote(**n) for n in state.get("board", [])}
            self.board_history = list(state.get("board_history", []))[-_MAX_BOARD_HISTORY:]
            self.cards = {c["card_id"]: EvictedCard(**c) for c in state.get("cards", [])}
            max_seen = max((int(cid[2:]) for cid in self.cards if cid.startswith("C-") and cid[2:].isdigit()), default=0)
            self._next_card_num = max(int(state.get("next_card_num", 0) or 0), max_seen + 1)
            self.phase_summaries = list(state.get("phase_summaries", []))
            self.action_trail = list(state.get("action_trail", []))
            self.dialogue_ledger = [str(x) for x in state.get("dialogue_ledger", [])]
            self._ledger_turns = int(state.get("ledger_turns", len(self.dialogue_ledger)))
            self.reloads = int(state.get("reloads", 0))
            self._l4_synced = {str(k): int(v) for k, v in (state.get("l4_synced") or {}).items()}
            self._warn_sent_in_epoch = bool(state.get("warn_sent_in_epoch", False))
            self._warn_at_response = int(state.get("warn_at_response", 0))
            self._responses_seen = int(state.get("responses_seen", 0))
            self._explicit_fold_pending = bool(state.get("explicit_fold_pending", False))
            self._pending_phase_summary = str(state.get("pending_phase_summary", ""))
            self._state_sig = (st.st_mtime_ns, st.st_size)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logger.warning("epoch_refold: ignoring unreadable session state %s: %s", path, exc)
            self._reset_epoch_state()

    def on_session_start(self, session_id: str, **kwargs) -> None:
        super().on_session_reset()
        self._reset_epoch_state()
        self.session_id = session_id or ""
        if kwargs.get("data_home"):
            self._data_home = str(kwargs["data_home"])
        self._load_state()

    def on_session_end(self, session_id: str, messages: List[Dict[str, Any]]) -> None:
        self.session_id = self.session_id or session_id or ""
        self._sync_board_to_l4()

    def on_session_reset(self) -> None:
        with self._state_lock():
            super().on_session_reset()
            self._reset_epoch_state()
            if self.session_id and not self.read_only:
                self._save_state()
            else:
                path = self._state_path()
                if path is not None:
                    try:
                        st = path.stat()
                        self._state_sig = (st.st_mtime_ns, st.st_size)
                    except OSError:
                        self._state_sig = None

    def get_status(self) -> Dict[str, Any]:
        with self._state_lock():
            self._reload_if_changed()
            status = super().get_status()
            by_status = {s: sum(1 for n in self.board.values() if n.status == s) for s in BOARD_STATUSES}
            status.update(epoch_idx=self.epoch_idx, board_confirmed=by_status["CONFIRMED"],
                          board_hypothesis=by_status["HYPOTHESIS"], board_refuted=by_status["REFUTED"],
                          evicted_cards=len(self.cards), reloads=self.reloads)
            return status
