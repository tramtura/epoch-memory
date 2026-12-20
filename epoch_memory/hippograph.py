"""HippoGraphStore — persistent bitemporal memory: FTS5/BM25 + entity Personalized PageRank + dense.

Ranking uses a weighted sum of three normalised signals (dense, lexical BM25, entity PPR). Forgetting is
bitemporal: a replaced record is never deleted, it is flipped to ``superseded``/``refuted`` with
``superseded_by`` set, and every read path filters on ``status='active'`` in ONE place (``_fetch_candidates``),
so a stale fact cannot leak through any signal.

v3 forgets by EVENTS, never by the wall clock: ``meta.global_turn_tick`` advances once per interactive turn
(``advance_turn_tick``), and a record's ``strength`` = 0.5 ** ((tick - last_used_tick + domain_ticks) / half_life).
``domain_ticks`` is local pressure: every new active record bumps older records that share an entity, so a busy
domain forgets faster while a dormant one is untouched. Real use (``observe_turn_feedback`` / an explicit
``reinforce``) resets the clock; chronic neglect shortens the half-life. ``created_at``/``last_accessed_at`` are
human-readable metadata only: shifting the OS clock or idling for months loses nothing. ``decay_sweep()`` flips weak,
unpinned records to ``status='decayed'`` (kept in the table, hidden from default recall like any inactive record).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import threading
import time
import uuid
from array import array
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

try:  # numpy only accelerates the dense signal; the store works without it
    import numpy as np
except Exception:  # pragma: no cover - exercised only on numpy-less installs
    np = None

from .guard import (
    GuardDecision,
    MemoryGuard,
    _digest,
    is_clean_output,
    normalize_for_scan,
    raise_for_decision,
    safe_label,
)

logger = logging.getLogger(__name__)

ACTIVE, SUPERSEDED, REFUTED, DECAYED = "active", "superseded", "refuted", "decayed"
TRUST_CONFIRMED, TRUST_PROVISIONAL = "confirmed", "provisional"
INACTIVE_STATUSES = (SUPERSEDED, REFUTED)  # statuses a caller may SET via supersede(); DECAYED is sweep-only
CONFIRMED_CATEGORIES = frozenset({"confirmed", "decision", "checkpoint"})
DURABLE_CATEGORIES = frozenset({"decision", "user_pref", "architecture", "confirmed"})  # forgotten 4x slower
HIGHLIGHT_MIN_STRENGTH = 0.25

_SCHEMA_VERSION = 4
_RECALL_LOG_MAX_ROWS = 2000
_LEGACY_L5_WHERE = "rec_id GLOB 'l5_*' AND category='confirmed'"
_OWN_SLOT_WHERE = "slot_id=? AND status='active' AND (category!='session_board' OR session_id='' OR session_id=?)"
_RESERVED_BOARD_SLOT_RE = re.compile(r"^b:[0-9a-f]{16}(?:#r:.*)?$")
_MAX_SLOT_CHARS = 256
_MAX_CATEGORY_CHARS = 64
_MAX_EVIDENCE_ITEMS = 32
_MAX_EVIDENCE_ITEM_CHARS = 512
_INVALID_CONFIRM_SESSIONS = frozenset({"", "_anon"})
_SESSION_TIEBREAK_BONUS = 0.015
_STRENGTH_FLOOR_WEIGHT = 0.35  # score *= 0.35 + 0.65 * strength
_MAX_REINFORCED_ACCESSES = 10
_HIGHLIGHT_ITEM_CHARS = 320
_IGNORED_STREAK_GRACE = 3  # consecutive ignored injections before the half-life starts to shrink
_IGNORED_MIN_FACTOR = 0.35
_MIN_FEEDBACK_WORD_CHARS = 5
_TICK_KEY = "global_turn_tick"
_PPR_DAMPING = 0.85
_PPR_MAX_NODES = 3000
_PPR_HUB_FANOUT = 300
_INACTIVE_DEMOTION = 0.12
_CONFIRMED_BOOST = 1.15
_W_FULL = (0.35, 0.35, 0.30)  # dense, lexical, ppr — mirrors the reference
_W_NO_DENSE = (0.0, 0.60, 0.40)

# ---------------------------------------------------------------------------
# Text analysis
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[^\W_][\w\-./]*", re.UNICODE)
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
_SPLIT_RE = re.compile(r"[_\-./]+")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_STOP = frozenset(
    "как что это для или при под над без про все всё был была было были есть нет так уже еще ещё "
    "на по за из от до об во со ко не ни но да то же ли бы мы вы он она оно они их его её тут там где кто чем вот "
    "in on at to of by is it as be or an if do we he me my so no up "
    "the and for with that this from are was were has have not but you your can will into".split()
)
_RU_SUFFIXES = tuple(sorted(
    "ами ями ого его ому ему ыми ими ов ев ей ом ем ах ях ую юю ая яя ой ий ый ие ые ое ее ам ям ы и а я у ю е о ь".split(),
    key=len, reverse=True,
))
_EN_SUFFIXES = ("ing", "ed", "s")


def _stem(token: str) -> str:
    """Crude suffix stripping so «сервера/серверах» and «service/services» meet; identifiers are untouched."""
    if not token.isalpha():
        return token
    suffixes = _RU_SUFFIXES if _CYRILLIC_RE.search(token) else _EN_SUFFIXES
    if suffixes is _EN_SUFFIXES and len(token) <= 4:
        return token
    for suffix in suffixes:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3 and not token.endswith("ss"):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> List[str]:
    """Normalised, stemmed tokens; compound identifiers (``gap_report.py``) also yield their parts."""
    out: List[str] = []
    for match in _TOKEN_RE.finditer((text or "").lower().replace("ё", "е")):
        word = match.group(0).strip("_-./")
        if len(word) < 2 or word in _STOP:
            continue
        parts = [p for p in _SPLIT_RE.split(word) if len(p) >= 2 and p not in _STOP]
        out.append(_stem(word))
        for run in _CJK_RUN_RE.findall(word):
            if len(run) > 1:
                out.extend(run[i : i + 2] for i in range(len(run) - 1))
        if len(parts) > 1 or (parts and parts[0] != word):
            out.extend(_stem(p) for p in parts)
    return list(dict.fromkeys(out))


_ENTITY_PATTERNS = (
    re.compile(r"\b[А-ЯЁA-Z][а-яёa-z]+-\d+\b"),                                       # Лаванда-1, Node-7
    re.compile(r"\b[A-Za-z0-9_/\-]{1,200}\.(?:py|md|json|jsonl|yaml|yml|sh|conf|db|sql|ts|js|toml|ini)\b"),
    re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]+\.[a-zA-Z_][a-zA-Z0-9_]+\b"),                # module.attr (both sides >= 2 chars)
    re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b"),                                      # snake_case
    re.compile(r":\d{4,5}\b"),                                                          # :8000
    re.compile(r"`([^`\n]{2,60})`"),                                                    # `inline code`
)
_RU_COMPOUND_RE = re.compile(
    r"\b(сервис|узел|модуль|контур|шлюз|клиент|профиль|проект|база|служба|бот|service|node|module|project|bot)"
    r"\s+([А-ЯЁA-Zа-яёa-z0-9_\-]+)", re.IGNORECASE,
)


_COMPOUND_STOP = _STOP | frozenset(
    "running started stopped uses using used works working failed fails error errors check checked "
    "needs need wants want makes make does done been being should would could must may might "
    "which that then next here there also now well just only when where what whose whom "
    "который которая которое которые теперь снова сейчас здесь тогда потом также только уже "
    "работает запущен остановлен использует нужен должна должен может будет стали стал ".split()
)


def extract_entities(text: str) -> List[str]:
    """Deterministic, LLM-free entity extraction (identifiers, files, ports, ``<kind> <name>`` compounds)."""
    text = text or ""
    found = set()
    for idx, pattern in enumerate(_ENTITY_PATTERNS):
        for m in pattern.finditer(text):
            ent = (m.group(1) if pattern.groups else m.group(0)).strip().lower()
            if len(ent) < 2 or ent in _STOP:
                continue
            # Guard dotted pattern (idx == 2) against prose typos like "done.next" where either side is a stop word
            if idx == 2:
                left, _, right = ent.partition(".")
                if left in _COMPOUND_STOP or right in _COMPOUND_STOP:
                    continue
            found.add(ent)
    for m in _RU_COMPOUND_RE.finditer(text):
        kind = m.group(1).lower()
        raw_name = m.group(2).strip("_-./")
        name = raw_name.lower()
        if len(name) < 3 or name in _COMPOUND_STOP:
            continue
        # Only accept proper/technical identifiers (digit, _, -, ., or uppercase letter) to prevent prose compounds
        is_identifier = any(ch.isdigit() or ch in "_-." for ch in raw_name) or any(ch.isupper() for ch in raw_name)
        if not is_identifier:
            continue
        found.add(f"{kind} {name}")
        found.add(name)
    return sorted(e for e in found if len(e) >= 2 and e not in _STOP)


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------

def _chunks(seq: Sequence[Any], size: int = 500) -> Iterator[Sequence[Any]]:
    for start in range(0, len(seq), size):
        yield seq[start : start + size]


def _as_vec(vec: Optional[Sequence[float]]) -> List[float]:
    """Normalize optional Python/NumPy vector to unit L2 length (returns [] on empty/zero/non-finite)."""
    if vec is None or len(vec) == 0:
        return []
    vals = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in vals):
        return []
    norm = math.sqrt(sum(x * x for x in vals))
    if not (norm > 0.0 and math.isfinite(norm)):
        return []
    return [x / norm for x in vals]


def _pack(vec: Optional[Sequence[float]]) -> Optional[bytes]:
    vals = _as_vec(vec)
    if not vals:
        return None
    arr = array("f", vals)
    if not all(math.isfinite(x) for x in arr) or not any(arr):
        return None
    return arr.tobytes()


def _unpack(blob: Optional[bytes]) -> Optional[array]:
    if not blob or len(blob) % 4:
        return None
    vec = array("f")
    vec.frombytes(blob)
    if not vec or not all(math.isfinite(x) for x in vec):
        return None
    norm = math.sqrt(sum(x * x for x in vec))
    if not (norm > 0.0 and math.isfinite(norm)):
        return None
    if abs(norm - 1.0) > 1e-4:
        return array("f", (x / norm for x in vec))
    return vec


def _raw_evidence(evidence: Any) -> List[str]:
    """First _MAX_EVIDENCE_ITEMS non-empty raw strings without per-item truncation (safe for Layer 1 scan)."""
    if not evidence:
        return []
    out: List[str] = []
    for item in ([evidence] if isinstance(evidence, str) else evidence):
        value = str(item).strip()
        if value:
            out.append(value)
            if len(out) == _MAX_EVIDENCE_ITEMS:
                break
    return out


def _clean_evidence(items: Sequence[str]) -> List[str]:
    """Canonical bounded evidence list from already-extracted raw strings (avoids double pass)."""
    return [item[:_MAX_EVIDENCE_ITEM_CHARS].rstrip() for item in items]


def _clean_categories(exclude_categories: Any) -> Tuple[str, ...]:
    if isinstance(exclude_categories, str):
        cat = exclude_categories.strip()
        return (cat,) if cat else ()
    return tuple(c.strip() for c in (exclude_categories or ()) if isinstance(c, str) and c.strip())


def _fts_query(tokens: Iterable[str]) -> str:
    return " OR ".join('"' + t.replace('"', "") + '"' for t in tokens if t)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

_RECORDS_DDL = """
CREATE TABLE IF NOT EXISTS records (
    rec_id           TEXT PRIMARY KEY,
    slot_id          TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','superseded','refuted','decayed')),
    superseded_by    TEXT,
    reason           TEXT NOT NULL DEFAULT '',
    category         TEXT NOT NULL DEFAULT 'general',
    title            TEXT NOT NULL DEFAULT '',
    location         TEXT NOT NULL DEFAULT '',
    text             TEXT NOT NULL,
    entities_json    TEXT NOT NULL DEFAULT '[]',
    vec              BLOB,
    created_at       REAL NOT NULL,
    updated_at       REAL NOT NULL,
    session_id       TEXT NOT NULL DEFAULT '',
    access_count     INTEGER NOT NULL DEFAULT 0,
    last_accessed_at REAL NOT NULL DEFAULT 0,
    pinned           INTEGER NOT NULL DEFAULT 0,
    created_tick     INTEGER NOT NULL DEFAULT 0,
    last_used_tick   INTEGER NOT NULL DEFAULT 0,
    domain_ticks     REAL NOT NULL DEFAULT 0.0,
    ignored_streak   INTEGER NOT NULL DEFAULT 0,
    evidence_json    TEXT NOT NULL DEFAULT '[]',
    trust            TEXT NOT NULL DEFAULT 'confirmed',
    auto_confirmable INTEGER NOT NULL DEFAULT 0
);
"""
_Q_REASONS = ("secret", "injection", "llm_block", "too_large")
_RECALL_OPS = ("search", "read", "prefetch", "push")
_QUARANTINE_DDL = f"""
CREATE TABLE IF NOT EXISTS quarantine (
    q_id         TEXT PRIMARY KEY,
    created_at   REAL NOT NULL,
    created_tick INTEGER NOT NULL DEFAULT 0,
    session_id   TEXT NOT NULL DEFAULT '',
    op           TEXT NOT NULL DEFAULT 'remember',
    reason       TEXT NOT NULL CHECK(reason IN ({', '.join(repr(r) for r in _Q_REASONS)})),
    scope        TEXT NOT NULL DEFAULT 'act',
    pattern      TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    content_len  INTEGER NOT NULL,
    slot_id      TEXT NOT NULL DEFAULT ''
);
"""
_RECALL_LOG_DDL = f"""
CREATE TABLE IF NOT EXISTS recall_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_tick   INTEGER NOT NULL DEFAULT 0,
    session_id     TEXT NOT NULL DEFAULT '',
    op             TEXT NOT NULL CHECK(op IN ({', '.join(repr(o) for o in _RECALL_OPS)})),
    hits_count     INTEGER NOT NULL DEFAULT 0,
    injected_chars INTEGER NOT NULL DEFAULT 0,
    degraded       INTEGER NOT NULL DEFAULT 0
);
"""
_INDEX_STMTS: Tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_records_status ON records(status)",
    "CREATE INDEX IF NOT EXISTS idx_records_session ON records(session_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_records_active_slot ON records(slot_id) WHERE slot_id != '' AND status = 'active'",
    "CREATE TABLE IF NOT EXISTS entity_edges (entity TEXT NOT NULL, rec_id TEXT NOT NULL, PRIMARY KEY (entity, rec_id)) WITHOUT ROWID",
    "CREATE INDEX IF NOT EXISTS idx_edges_rec ON entity_edges(rec_id)",
)
# Columns added after v1; ALTER TABLE ADD COLUMN upgrades an old database in place.
_V2_COLUMNS = (
    ("access_count", "INTEGER NOT NULL DEFAULT 0"),
    ("last_accessed_at", "REAL NOT NULL DEFAULT 0"),
    ("pinned", "INTEGER NOT NULL DEFAULT 0"),
)
# Columns added in v3 (event-driven decay); same in-place ALTER TABLE upgrade as v2.
_V3_COLUMNS = (
    ("created_tick", "INTEGER NOT NULL DEFAULT 0"),
    ("last_used_tick", "INTEGER NOT NULL DEFAULT 0"),
    ("domain_ticks", "REAL NOT NULL DEFAULT 0.0"),
    ("ignored_streak", "INTEGER NOT NULL DEFAULT 0"),
    ("evidence_json", "TEXT NOT NULL DEFAULT '[]'"),
)
# Columns added in v4 (trust & two-session confirmation).
_V4_COLUMNS = (
    ("trust", "TEXT NOT NULL DEFAULT 'confirmed'"),
    ("auto_confirmable", "INTEGER NOT NULL DEFAULT 0"),
)
_RECORD_COLUMN_NAMES = (
    "rec_id, slot_id, status, superseded_by, reason, category, title, location, text, entities_json, vec, "
    "created_at, updated_at, session_id, access_count, last_accessed_at, pinned, "
    "created_tick, last_used_tick, domain_ticks, ignored_streak, evidence_json, trust, auto_confirmable")
_FTS_DDL = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5("
    "rec_id UNINDEXED, title, text, entities, tokenize='unicode61 remove_diacritics 2')"
)
_COLUMNS = ", ".join(c for c in _RECORD_COLUMN_NAMES.split(", ") if c != "vec")


def _eff_title(title: str, text: str) -> str:
    return (title or (text.splitlines()[0] if text else ""))[:120].strip()


def _guard_meta(
    content: str, title: str, location: str, evidence: Optional[Sequence[str]], *ids: str
) -> Tuple[str, str, List[str], List[str]]:
    """Return canonical ``(eff_title, eff_loc, clean_ev, raw_extra)`` so Layer 1 sees both raw & canonical values."""
    eff_title = _eff_title(title, content)
    eff_loc = (location or "").strip()[:200]
    raw_ev = _raw_evidence(evidence)
    clean_ev = _clean_evidence(raw_ev)
    extra = list(ids)
    if title and title != eff_title:
        extra.append(title)
    if location and location != eff_loc:
        extra.append(location)
    extra.extend(r for r, c in zip(raw_ev, clean_ev) if r != c)
    return eff_title, eff_loc, clean_ev, extra


class HippoGraphStore:
    """Thread-safe SQLite store (WAL, one RLock-guarded connection)."""

    def __init__(self, db_path: str | Path, *, embedder: Any = None, use_fts: bool = True,
                 dense_min_cosine: float = 0.45, clock=time.time, decay_half_life_ticks: float = 150.0,
                 durable_multiplier: float = 4.0, domain_interference_step: float = 5.0,
                 min_strength_threshold: float = 0.08, prefetch_min_score: float = 0.40,
                 read_only: bool = False, guard: Optional[MemoryGuard] = None,
                 recall_log_enabled: bool = False) -> None:
        self.db_path = ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).expanduser())
        self.read_only = bool(read_only)
        self.embedder = embedder
        self.guard = guard if guard is not None else MemoryGuard()
        self.recall_log_enabled = bool(recall_log_enabled)
        self.dense_min_cosine = float(dense_min_cosine)
        self.decay_half_life_ticks = float(decay_half_life_ticks)
        self.durable_multiplier = float(durable_multiplier)
        self.domain_interference_step = float(domain_interference_step)
        self.min_strength_threshold = float(min_strength_threshold)
        self.prefetch_min_score = float(prefetch_min_score)
        self._clock = clock  # stamps human-readable metadata only; never read by the forgetting maths
        self._lock = threading.RLock()
        self._rec_ents: Dict[str, set] = {}
        self._ent_recs: Dict[str, set] = {}
        self._vecs: Dict[str, array] = {}
        self._vecs_loaded = False
        self._dense_index: Dict[int, Tuple[List[str], Any]] = {}
        self._data_version: int = 0
        self._has_trust_col = True
        self._has_meta_table = True
        self._has_entity_edges = True
        self._has_quarantine_table = False
        self._has_recall_log_table = False
        self._select_cols = _COLUMNS
        self._want_fts = bool(use_fts)

        self._maintain_fts = False
        if self.read_only:
            def _open_memory() -> None:
                # Truly read-only: never create files or directories when DB does not yet exist or lacks schema
                self._conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
                self._conn.row_factory = sqlite3.Row
                self.db_path = ":memory:"
                with self._lock:
                    self._migrate_schema()
                    self.fts_enabled = False
                    if use_fts:
                        self._init_fts()
                    self._conn.execute("PRAGMA query_only=ON")
                    self._detect_schema_capabilities()
                    self._data_version = 0
                    self._load_graph()

            if self.db_path == ":memory:" or not Path(self.db_path).is_file():
                _open_memory()
            else:
                db_file = Path(self.db_path).resolve()
                uri = db_file.as_uri() + "?mode=ro"

                def _open_ro(conn_uri: str, *, busy_ms: int) -> bool:
                    self._conn = sqlite3.connect(conn_uri, uri=True, check_same_thread=False, isolation_level=None)
                    self._conn.row_factory = sqlite3.Row
                    with self._lock:
                        self._conn.execute("PRAGMA query_only=ON")
                        if busy_ms > 0:
                            self._conn.execute(f"PRAGMA busy_timeout={busy_ms}")
                        self._conn.execute("BEGIN DEFERRED")
                        try:
                            # Первый SELECT фиксирует единый SQLite read-snapshot, затем проверяем user_version,
                            # наличие схемы, data_version и граф сущностей из этого же snapshot.
                            tables = {
                                r[0]
                                for r in self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                            }
                            cur_uv = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
                            self._check_schema_version(cur_uv)
                            if "records" not in tables:
                                self._end_tx(commit=True)
                                self._conn.close()
                                return False
                            self._data_version = self._read_data_version()
                            self._detect_schema_capabilities()
                            self.fts_enabled = bool(use_fts and "records_fts" in tables and self._fts_is_complete())
                            self._load_graph()
                        except BaseException:
                            self._end_tx(commit=False)
                            try:
                                self._conn.close()
                            except Exception:
                                pass
                            raise
                        else:
                            self._end_tx(commit=True)
                    return True

                try:
                    opened = _open_ro(uri, busy_ms=5000)
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    wal_file = Path(str(db_file) + "-wal")
                    has_nonempty_wal = wal_file.is_file() and wal_file.stat().st_size > 0
                    # Fallback на immutable=1 ТОЛЬКО для физически read-only каталога (не database is locked и не при непустом -wal)
                    if ("unable to open" in msg or "readonly" in msg) and not has_nonempty_wal:
                        opened = _open_ro(uri + "&immutable=1", busy_ms=0)
                    else:
                        raise
                if not opened:
                    _open_memory()
            return

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False, isolation_level=None)
        if self.db_path != ":memory:":
            try:
                Path(self.db_path).chmod(0o600)
            except OSError:
                pass
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=5000")
            # Переключение DELETE -> WAL при одновременном старте нескольких процессов может словить
            # мгновенный SQLite lock-upgrade deadlock (без ожидания busy_timeout) — повторяем с паузой.
            for _attempt in range(8):
                try:
                    cur_jm = str(self._conn.execute("PRAGMA journal_mode").fetchone()[0] or "").lower()
                    if cur_jm != "wal":
                        self._conn.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc).lower() or _attempt == 7:
                        raise
                    time.sleep(0.05 * (_attempt + 1))
            self._conn.execute("PRAGMA synchronous=NORMAL")
            cur_uv = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            if cur_uv > _SCHEMA_VERSION:
                self._conn.close()
                self._check_schema_version(cur_uv)
            self._detect_schema_capabilities()
            if cur_uv != _SCHEMA_VERSION or not (
                self._has_trust_col
                and self._has_quarantine_table
                and self._has_recall_log_table
                and self._has_entity_edges
            ):
                self._migrate_schema()
                self._detect_schema_capabilities()
            self.fts_enabled = False
            # Фиксируем data_version ДО _detect_existing_fts()/_load_graph(), чтобы параллельное создание
            # records_fts другим процессом при use_fts=False гарантированно обнаружилось при следующей записи.
            self._data_version = self._read_data_version()
            self._detect_existing_fts()
            if use_fts:
                self._init_fts()
        self._load_graph()

    def _detect_schema_capabilities(self) -> None:
        """Inspect columns/tables on this connection so v1/v2/v3 databases work safely under read_only=True."""
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(records)")}
        tables = {row[0] for row in self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self._has_trust_col = "trust" in cols
        self._has_meta_table = "meta" in tables
        self._has_quarantine_table = "quarantine" in tables
        self._has_recall_log_table = "recall_log" in tables
        self._has_entity_edges = "entity_edges" in tables
        defaults = {
            "evidence_json": "'[]'",
            "domain_ticks": "0.0",
            "trust": "'confirmed'",
        }
        self._select_cols = ", ".join(
            c if c in cols else f"{defaults.get(c, '0')} AS {c}"
            for c in _COLUMNS.split(", ")
        ) if cols else _COLUMNS

    def _read_data_version(self) -> int:
        if self.db_path == ":memory:":
            return 0
        row = self._conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row else 0

    def _sync_external_changes(self) -> None:
        """Reload in-memory graph and vector caches if another process committed to the SQLite file."""
        if self.db_path == ":memory:":
            return
        cur_ver = self._read_data_version()
        if cur_ver != self._data_version:
            self._resync()
            self._data_version = cur_ver

    # -- setup ---------------------------------------------------------------

    def _end_tx(self, *, commit: bool) -> None:
        if not self._conn.in_transaction:
            return
        if commit:
            try:
                self._conn.execute("COMMIT")
                return
            except sqlite3.Error:
                pass
        try:
            self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    @contextmanager
    def _read_snapshot(self) -> Iterator[None]:
        """Execute multi-statement reads inside a single SQLite snapshot (works for both RO and RW WAL connections)."""
        if self._conn.in_transaction:
            self._sync_external_changes()
            yield
            return
        self._conn.execute("BEGIN DEFERRED")
        try:
            # Фиксируем read-snapshot до проверки data_version, чтобы между data_version и SELECT не вклинилась миграция/запись
            self._conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            self._sync_external_changes()
            yield
        finally:
            self._end_tx(commit=True)

    @staticmethod
    def _check_schema_version(cur_uv: int) -> None:
        if cur_uv > _SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema version {cur_uv} is newer than supported version {_SCHEMA_VERSION}"
            )

    def _migrate_schema(self) -> None:
        """Bring a new or v1/v2/v3 database to v4 atomically inside a single BEGIN IMMEDIATE transaction
        (tables, columns, CHECK rebuild, indexes, entity_edges backfill, and user_version all commit together)."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cur_uv = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            self._check_schema_version(cur_uv)
            had_edges = (
                self._conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_edges'"
                ).fetchone()
                is not None
            )
            self._conn.execute(_RECORDS_DDL.strip().rstrip(";"))
            self._conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self._conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, '0')", (_TICK_KEY,))
            self._conn.execute(_QUARANTINE_DDL.strip().rstrip(";"))
            self._conn.execute(_RECALL_LOG_DDL.strip().rstrip(";"))
            have = {row["name"] for row in self._conn.execute("PRAGMA table_info(records)")}
            for name, ddl in _V2_COLUMNS + _V3_COLUMNS + _V4_COLUMNS:
                if name not in have:
                    self._conn.execute(f"ALTER TABLE records ADD COLUMN {name} {ddl}")
            if "last_accessed_at" not in have:
                self._conn.execute("UPDATE records SET last_accessed_at = MAX(created_at, updated_at)")
            self._conn.execute(f"UPDATE records SET category='session_board' WHERE {_LEGACY_L5_WHERE}")
            table_sql = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='records'"
            ).fetchone()[0]
            if "'decayed'" not in table_sql:
                self._conn.execute("DROP INDEX IF EXISTS idx_records_status")
                self._conn.execute("DROP INDEX IF EXISTS idx_records_session")
                self._conn.execute("DROP INDEX IF EXISTS uq_records_active_slot")
                self._conn.execute("ALTER TABLE records RENAME TO records_v1")
                self._conn.execute(_RECORDS_DDL.strip().rstrip(";"))  # not executescript: that would COMMIT mid-rebuild
                self._conn.execute(
                    f"INSERT INTO records ({_RECORD_COLUMN_NAMES}) SELECT {_RECORD_COLUMN_NAMES} FROM records_v1"
                )
                self._conn.execute("DROP TABLE records_v1")
            for stmt in _INDEX_STMTS:
                self._conn.execute(stmt)
            if not had_edges:
                edge_rows = [
                    (e, r["rec_id"])
                    for r in self._conn.execute("SELECT rec_id, entities_json FROM records").fetchall()
                    for e in json.loads(r["entities_json"] or "[]")
                    if e
                ]
                if edge_rows:
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO entity_edges (entity, rec_id) VALUES (?,?)", edge_rows
                    )
            if cur_uv < _SCHEMA_VERSION:
                self._conn.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
            self._conn.execute("COMMIT")
        except BaseException:
            self._end_tx(commit=False)
            raise

    def _detect_existing_fts(self) -> None:
        """Keep an existing ``records_fts`` table in sync on writes even when this instance searches without FTS."""
        if not self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records_fts'"
        ).fetchone():
            return
        try:
            self._conn.execute("SELECT 1 FROM records_fts LIMIT 1").fetchone()
            self._maintain_fts = True
        except sqlite3.OperationalError:
            self._maintain_fts = False

    def _fts_is_complete(self) -> bool:
        try:
            n_rec, n_fts = self._conn.execute(
                "SELECT (SELECT COUNT(*) FROM records), (SELECT COUNT(*) FROM records_fts)"
            ).fetchone()
            return n_rec == n_fts
        except sqlite3.OperationalError:
            return False

    def _init_fts(self) -> None:
        if self._maintain_fts and self._fts_is_complete():
            self.fts_enabled = True
            return
        prev_maintain = self._maintain_fts
        try:
            with self._tx():
                self._conn.execute(_FTS_DDL)
                self._maintain_fts = True
                # Создаём и наполняем records_fts атомарно в одной транзакции, чтобы read_only не увидел пустую таблицу.
                n_rec, n_fts = self._conn.execute(
                    "SELECT (SELECT COUNT(*) FROM records), (SELECT COUNT(*) FROM records_fts)"
                ).fetchone()
                if n_rec != n_fts:
                    self._conn.execute("DELETE FROM records_fts")
                    for row in self._conn.execute("SELECT rec_id, title, text, entities_json FROM records").fetchall():
                        self._fts_insert(row["rec_id"], row["title"], row["text"],
                                         json.loads(row["entities_json"] or "[]"))
        except sqlite3.OperationalError as exc:
            self._maintain_fts = prev_maintain
            logger.info("hippograph: FTS5 unavailable (%s); using Python BM25 fallback", exc)
            return
        self.fts_enabled = True

    def _resync(self) -> None:
        """Drop every cache derived from the tables (after a rolled-back write the caches may be ahead of the DB)."""
        self._vecs.clear()
        self._vecs_loaded = False
        self._dense_index.clear()
        self._detect_schema_capabilities()
        if self.read_only:
            has_fts = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records_fts'"
            ).fetchone() is not None
            self.fts_enabled = bool(self._want_fts and has_fts and self._fts_is_complete())
        elif not self._maintain_fts:
            self._detect_existing_fts()
        self._load_graph()

    def _load_graph(self) -> None:
        with self._lock:
            self._rec_ents.clear()
            self._ent_recs.clear()
            if not self._has_entity_edges:
                for r in self._conn.execute("SELECT rec_id, entities_json FROM records WHERE status='active'"):
                    self._graph_add(r["rec_id"], json.loads(r["entities_json"] or "[]"))
                return
            rows = self._conn.execute(
                "SELECT e.entity, e.rec_id FROM entity_edges e JOIN records r ON r.rec_id = e.rec_id "
                "WHERE r.status = 'active'").fetchall()
            for row in rows:
                self._graph_add(row["rec_id"], [row["entity"]])

    def _graph_add(self, rec_id: str, entities: Iterable[str]) -> None:
        for ent in entities:
            self._rec_ents.setdefault(rec_id, set()).add(ent)
            self._ent_recs.setdefault(ent, set()).add(rec_id)

    def _graph_remove(self, rec_id: str) -> None:
        for ent in self._rec_ents.pop(rec_id, ()):
            members = self._ent_recs.get(ent)
            if members is not None:
                members.discard(rec_id)
                if not members:
                    del self._ent_recs[ent]

    def _fts_insert(self, rec_id: str, title: str, text: str, entities: Sequence[str]) -> None:
        if self._maintain_fts:
            self._conn.execute(
                "INSERT INTO records_fts (rec_id, title, text, entities) VALUES (?,?,?,?)",
                (rec_id, " ".join(tokenize(title)), " ".join(tokenize(text)), " ".join(tokenize(" ".join(entities)))))

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._sync_external_changes()
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                self._end_tx(commit=False)
                try:
                    ver = self._read_data_version()
                    self._resync()
                    self._data_version = ver
                except Exception as resync_exc:  # noqa: BLE001 - never mask original DB error
                    logger.debug("hippograph rollback resync failed: %s", resync_exc)
                raise

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error as exc:  # pragma: no cover
                logger.debug("hippograph close failed: %s", exc)

    # -- quarantine & recall telemetry ---------------------------------------

    def _safe_meta_id(self, value: str) -> str:
        raw = (value or "").strip()
        if not raw:
            return ""
        return safe_label(raw, fallback=f"[redacted:{_digest(raw)[:12]}]")[:160]

    def _record_quarantine(
        self,
        decision: GuardDecision,
        *,
        op: str,
        session_id: str = "",
        slot_id: str = "",
        scope: str = "act",
    ) -> str:
        """Log blocked event metadata (never raw content) outside any rolled-back write tx."""
        if self.read_only or not self._has_quarantine_table:
            return ""
        q_id = f"q{uuid.uuid4().hex[:12]}"
        reason = decision.reason if decision.reason in _Q_REASONS else "injection"
        force_redact = decision.reason in ("llm_block", "secret")
        red = lambda v: f"[redacted:{_digest(v)[:12]}]" if (force_redact and v) else self._safe_meta_id(v)
        safe_slot = red(slot_id)
        safe_sid = red(session_id)
        try:
            with self._tx():
                self._conn.execute(
                    "INSERT INTO quarantine (q_id, created_at, created_tick, session_id, op, reason, scope, "
                    "pattern, content_hash, content_len, slot_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        q_id,
                        self._clock(),
                        self.current_tick(),
                        safe_sid,
                        op,
                        reason,
                        scope,
                        (decision.pattern or reason)[:120],
                        decision.content_hash,
                        int(decision.content_len),
                        safe_slot,
                    ),
                )
                self._conn.execute(
                    "DELETE FROM quarantine WHERE q_id NOT IN "
                    "(SELECT q_id FROM quarantine ORDER BY rowid DESC LIMIT 1000)"
                )
            return q_id
        except sqlite3.Error as exc:
            logger.debug("hippograph quarantine log skipped: %s", exc)
            return ""

    def _block(self, decision: GuardDecision, *, op: str, session_id: str = "", slot_id: str = "", scope: str = "act") -> None:
        q_id = self._record_quarantine(decision, op=op, session_id=session_id, slot_id=slot_id, scope=scope)
        raise_for_decision(decision, quarantine_id=q_id)

    def quarantine_stats(self) -> Dict[str, int]:
        out = {r: 0 for r in _Q_REASONS}
        out["total"] = 0
        with self._lock:
            self._sync_external_changes()
            if not self._has_quarantine_table:
                return out
            rows = self._conn.execute("SELECT reason, COUNT(*) AS n FROM quarantine GROUP BY reason").fetchall()
        for r in rows:
            if r["reason"] in out:
                out[r["reason"]] = int(r["n"])
        out["total"] = sum(out[k] for k in _Q_REASONS)
        return out

    def log_recall(
        self,
        op: str,
        *,
        session_id: str = "",
        hits_count: int = 0,
        injected_chars: int = 0,
        degraded: bool = False,
    ) -> None:
        """Optional ring-buffered recall telemetry (off by default; skipped in read_only)."""
        if not self.recall_log_enabled or self.read_only or not self._has_recall_log_table:
            return
        if op not in _RECALL_OPS:
            return
        try:
            with self._tx():
                self._conn.execute(
                    "INSERT INTO recall_log (created_tick, session_id, op, hits_count, injected_chars, degraded) "
                    "VALUES (?,?,?,?,?,?)",
                    (
                        self.current_tick(),
                        self._safe_meta_id(session_id),
                        op,
                        max(0, int(hits_count)),
                        max(0, int(injected_chars)),
                        1 if degraded else 0,
                    ),
                )
                self._conn.execute(
                    "DELETE FROM recall_log WHERE id NOT IN "
                    "(SELECT id FROM recall_log ORDER BY id DESC LIMIT ?)",
                    (_RECALL_LOG_MAX_ROWS,),
                )
        except sqlite3.Error as exc:
            logger.debug("hippograph recall_log skipped: %s", exc)

    def recall_stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "enabled": self.recall_log_enabled,
            "window_limit": _RECALL_LOG_MAX_ROWS,
            "window_events": 0,
            "searches": 0,
            "misses": 0,
            "reads": 0,
            "prefetches": 0,
            "pushes": 0,
            "degraded": 0,
            "injected_chars": 0,
        }
        with self._lock:
            self._sync_external_changes()
            if not self._has_recall_log_table:
                return out
            rows = self._conn.execute(
                "SELECT op, COUNT(*) AS n, SUM(CASE WHEN hits_count=0 THEN 1 ELSE 0 END) AS z, "
                "COALESCE(SUM(degraded), 0) AS deg, COALESCE(SUM(injected_chars), 0) AS chars "
                "FROM recall_log GROUP BY op"
            ).fetchall()
        op_keys = {"search": "searches", "read": "reads", "prefetch": "prefetches", "push": "pushes"}
        for r in rows:
            n = int(r["n"])
            out["window_events"] += n
            out["degraded"] += int(r["deg"])
            out["injected_chars"] += int(r["chars"])
            key = op_keys.get(r["op"])
            if key:
                out[key] = n
            if r["op"] == "search":
                out["misses"] = int(r["z"])
        return out

    # -- writes --------------------------------------------------------------

    @staticmethod
    def _needs_confirm_reply(
        rec_id: str, trust: str, *, status: str, retryable: bool = False, **extra: Any
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {"rec_id": rec_id, "status": status, "trust": trust, "requires_confirmation": True, **extra}
        if retryable:
            out["retryable"] = True
        return out

    @staticmethod
    def _raise_foreign_board_slot(slot_id: str, holder_id: str) -> None:
        safe_slot = safe_label(slot_id)
        safe_holder = safe_label(holder_id)
        raise ValueError(
            f"slot '{safe_slot}' is held by another session's board note ({safe_holder}); "
            f"retire it explicitly via supersede('{safe_holder}') first"
        )

    @staticmethod
    def _same_slot_fields(
        row: sqlite3.Row,
        content: str,
        eff_title: str,
        eff_loc: str,
        clean_ev: List[str],
        status: str,
        *,
        category: Optional[str] = None,
    ) -> bool:
        return (
            status == ACTIVE
            and (category is None or (normalize_for_scan(row["category"] or "").lower() or "general") == category)
            and row["text"] == content
            and (row["title"] or "").strip() == eff_title
            and (row["location"] or "") == eff_loc
            and json.loads(row["evidence_json"] or "[]") == clean_ev
        )

    @staticmethod
    def _slot_reply(rec_id: str, trust: str, *, status: str = ACTIVE, duplicate: bool = False, **extra: Any) -> Dict[str, Any]:
        return {"rec_id": rec_id, "superseded": [], "duplicate": duplicate, "status": status, "trust": trust, **extra}

    @classmethod
    def _confirmed_slot_reply(cls, rec_id: str, same_fields: bool, *, retryable: bool = False) -> Dict[str, Any]:
        if same_fields:
            return cls._slot_reply(rec_id, TRUST_CONFIRMED, duplicate=True)
        return cls._needs_confirm_reply(
            "", TRUST_PROVISIONAL, status="blocked_by_confirmed", retryable=retryable,
            superseded=[], duplicate=False, existing_rec_id=rec_id,
        )

    @staticmethod
    def _check_slot(slot_id: str, *, required: bool = False) -> str:
        clean = (slot_id or "").strip()
        if required and not clean:
            raise ValueError("slot_id is required")
        if len(clean) > _MAX_SLOT_CHARS:
            raise ValueError(f"slot_id exceeds {_MAX_SLOT_CHARS} characters")
        if clean and _RESERVED_BOARD_SLOT_RE.match(clean):
            raise ValueError("slot_id uses reserved internal board namespace")
        return clean

    def _is_auto_confirmable(
        self,
        decision: GuardDecision,
        *,
        effective_trust: str,
        explicit_trust: Optional[str],
        scope: str,
        category: str,
        session_id: str = "",
    ) -> bool:
        return (
            effective_trust == TRUST_PROVISIONAL
            and decision.reason == "policy"
            and explicit_trust != TRUST_PROVISIONAL
            and scope != "env"
            and self.guard.default_trust != TRUST_PROVISIONAL
            and category != "session_board"
            and (session_id or "").strip() not in _INVALID_CONFIRM_SESSIONS
        )

    def _check_reason(self, reason: str, *, op: str, session_id: str, slot_id: str, scope: str) -> str:
        clean = (reason or "").strip()
        if clean:
            dec = self.guard.check_write(clean, scope=scope, run_llm=False)
            if dec.action == "BLOCK":
                self._block(dec, op=op, session_id=session_id, slot_id=slot_id, scope=scope)
        return clean

    def _require_writable(self) -> None:
        if self.read_only:
            raise sqlite3.OperationalError("attempt to write a readonly database")

    def remember(self, content: str, *, slot_id: str = "", title: str = "", category: str = "general",
                 status: str = ACTIVE, location: str = "", session_id: str = "",
                 rec_id: str = "", vec: Optional[Sequence[float]] = None, pinned: bool = False,
                 evidence: Optional[Sequence[str]] = None, apply_interference: bool = True,
                 scope: str = "act", user_context: str = "", trust: Optional[str] = None) -> Dict[str, Any]:
        """Store a fact. Runs MemoryGuard strictly BEFORE embedder & SQLite.
        A provisional record never silently overwrites an active confirmed fact in the same slot."""
        self._require_writable()
        content = (content or "").strip()
        if not content:
            raise ValueError("content is required")
        if status not in (ACTIVE, REFUTED):
            raise ValueError("status must be 'active' or 'refuted' when remembering")
        if trust is not None and trust not in (TRUST_CONFIRMED, TRUST_PROVISIONAL):
            raise ValueError("trust must be 'confirmed' or 'provisional'")
        session_id = (session_id or "").strip()
        rec_id = (rec_id or "").strip()
        clean_slot = self._check_slot(slot_id)
        raw_cat = str(category or "").strip()
        clean_cat = normalize_for_scan(raw_cat or "general").lower() or "general"
        if len(clean_cat) > _MAX_CATEGORY_CHARS:
            raise ValueError(f"category exceeds {_MAX_CATEGORY_CHARS} characters")
        if not re.fullmatch(r"[a-z0-9_.-]+", clean_cat):
            raise ValueError("category must match [a-z0-9_.-]+")
        if rec_id.startswith("l5_") and clean_cat == "confirmed":
            clean_cat = "session_board"
        # Определяем наследование защищённой категории и pinned ДО Layer 2, чтобы классификатор оценивал фактические поля
        pre_slot: Optional[sqlite3.Row] = None
        foreign_holder: Optional[str] = None
        eff_cat = clean_cat
        if clean_slot:
            with self._lock, self._read_snapshot():
                pre_slot = self._conn.execute(
                    f"SELECT rec_id, category, trust, pinned, text, title, location, evidence_json FROM records "
                    f"WHERE {_OWN_SLOT_WHERE} LIMIT 1",
                    (clean_slot, session_id),
                ).fetchone()
                if pre_slot is None and status == ACTIVE:
                    holder = self._conn.execute(
                        "SELECT rec_id FROM records WHERE slot_id=? AND status='active' LIMIT 1", (clean_slot,)
                    ).fetchone()
                    if holder is not None:
                        foreign_holder = str(holder["rec_id"])
            if pre_slot is not None:
                pre_cat_low = normalize_for_scan(pre_slot["category"] or "").lower()
                if pre_cat_low in self.guard.two_session_categories:
                    eff_cat = pre_cat_low
        eff_pinned_pre = bool(pinned or (pre_slot is not None and pre_slot["pinned"]))
        eff_title, eff_loc, clean_ev, raw_extra = _guard_meta(content, title, location, evidence, rec_id, session_id)
        if raw_cat and raw_cat != clean_cat:
            raw_extra.append(raw_cat)
        # Если слот занят чужой доской, прогоняем офлайн Layer 1 (для карантина атак) и выходим ДО сетевого Layer 2 и embedder
        decision = self.guard.check_write(
            content,
            title=eff_title,
            location=eff_loc,
            evidence=clean_ev,
            slot_id=clean_slot,
            category=eff_cat,
            pinned=eff_pinned_pre,
            scope=scope,
            user_context=user_context,
            run_llm=(foreign_holder is None),
            extra_fields=raw_extra,
        )
        if decision.action == "BLOCK":
            self._block(decision, op="remember", session_id=session_id, slot_id=clean_slot, scope=scope)
        if foreign_holder is not None:
            self._raise_foreign_board_slot(clean_slot, foreign_holder)
        effective_trust = (
            TRUST_PROVISIONAL
            if (decision.action == "PROVISIONAL" or trust == TRUST_PROVISIONAL)
            else TRUST_CONFIRMED
        )
        is_llm_err = decision.reason == "llm_error"
        if effective_trust == TRUST_PROVISIONAL and pre_slot is not None and pre_slot["trust"] == TRUST_CONFIRMED:
            # Заведомый ответ dup/requires_confirmation — не тратим сетевой вызов embedder
            return self._confirmed_slot_reply(
                pre_slot["rec_id"],
                self._same_slot_fields(pre_slot, content, eff_title, eff_loc, clean_ev, status, category=eff_cat),
                retryable=is_llm_err,
            )
        auto_ok = self._is_auto_confirmable(
            decision, effective_trust=effective_trust, explicit_trust=trust, scope=scope,
            category=eff_cat, session_id=session_id,
        )
        vec_list = self._embed(content, vec)
        with self._tx():
            existing_slot: Optional[sqlite3.Row] = None
            if clean_slot:
                existing_slot = self._conn.execute(
                    f"SELECT {self._select_cols}, vec IS NOT NULL AS has_vec FROM records WHERE {_OWN_SLOT_WHERE} LIMIT 1",
                    (clean_slot, session_id),
                ).fetchone()
                ex_cat_low = (
                    normalize_for_scan(existing_slot["category"] or "").lower()
                    if existing_slot is not None else ""
                )
                tx_cat = ex_cat_low if (ex_cat_low in self.guard.two_session_categories) else clean_cat
                eff_pinned_tx = bool(pinned or (existing_slot is not None and existing_slot["pinned"]))
                if tx_cat != eff_cat or eff_pinned_tx != eff_pinned_pre:
                    raise RuntimeError(f"slot '{safe_label(clean_slot)}' changed concurrently during remember; retry")
                if existing_slot is not None:
                    ex_trust = existing_slot["trust"]
                    same_fields = self._same_slot_fields(
                        existing_slot, content, eff_title, eff_loc, clean_ev, status, category=eff_cat
                    )
                    if (
                        effective_trust == TRUST_CONFIRMED
                        and ex_trust == TRUST_CONFIRMED
                        and same_fields
                        and (not rec_id or rec_id == existing_slot["rec_id"])
                    ):
                        if pinned and not existing_slot["pinned"]:
                            self._conn.execute("UPDATE records SET pinned=1 WHERE rec_id=?", (existing_slot["rec_id"],))
                        return self._slot_reply(existing_slot["rec_id"], TRUST_CONFIRMED, duplicate=True)
                    if effective_trust == TRUST_PROVISIONAL:
                        if ex_trust == TRUST_CONFIRMED:
                            return self._confirmed_slot_reply(existing_slot["rec_id"], same_fields, retryable=is_llm_err)
                        # Правило 2 сессий: сравниваем контент и категорию (evidence/title могут отличаться между сессиями)
                        same_text = status == ACTIVE and existing_slot["text"] == content and ex_cat_low == eff_cat
                        ex_sid = (existing_slot["session_id"] or "").strip()
                        ex_valid = int(existing_slot["auto_confirmable"] or 0) == 1 and ex_sid not in _INVALID_CONFIRM_SESSIONS
                        if same_text and ex_valid and auto_ok and session_id != ex_sid:
                            now = self._clock()
                            blob = _pack(vec_list)
                            self._conn.execute(
                                "UPDATE records SET trust=?, auto_confirmable=0, pinned=MAX(pinned, ?), "
                                "vec=COALESCE(vec, ?), updated_at=? WHERE rec_id=?",
                                (TRUST_CONFIRMED, 1 if pinned else 0, blob, now, existing_slot["rec_id"]),
                            )
                            if blob is not None and not existing_slot["has_vec"]:
                                self._cache_vec(existing_slot["rec_id"], blob)
                            if apply_interference:
                                self._apply_domain_interference(
                                    existing_slot["rec_id"], json.loads(existing_slot["entities_json"] or "[]")
                                )
                            return self._slot_reply(existing_slot["rec_id"], TRUST_CONFIRMED, promoted=True)
                        # Не разрушаем живую 2-сессионную цепочку при повторе из той же сессии или при llm_cooldown,
                        # но анонимная/невалидная цепочка (ex_valid=False) перезапускается первой валидной сессией.
                        if same_text and (not auto_ok or ex_valid):
                            return self._slot_reply(
                                existing_slot["rec_id"], TRUST_PROVISIONAL, duplicate=True,
                                **({"retryable": True} if is_llm_err else {}),
                            )
            res = self._insert(content, slot_id=clean_slot, title=eff_title, category=eff_cat, status=status,
                               location=eff_loc, session_id=session_id, rec_id=rec_id, vec=vec_list, pinned=eff_pinned_pre,
                               evidence=clean_ev, apply_interference=apply_interference, trust=effective_trust,
                               auto_confirmable=auto_ok)
            if is_llm_err:
                res["retryable"] = True
            return res

    def _embed(self, text: str, pre: Optional[Sequence[float]] = None) -> List[float]:
        if pre is not None:
            return _as_vec(pre)
        if not text or self.embedder is None:
            return []
        try:
            return _as_vec(self.embedder.embed(text))
        except Exception:  # noqa: BLE001 - запись не должна падать из-за сбоя пользовательского эмбеддера
            return []

    def _foreign_slot_taken(self, slot_id: str, sid: str) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM records WHERE slot_id=? AND status='active' "
            "AND (category!='session_board' OR (session_id!='' AND session_id!=?)) LIMIT 1",
            (slot_id, sid),
        ).fetchone() is not None

    @staticmethod
    def _board_slot_keys(slot_id: str, sid: str) -> Tuple[str, str, Tuple[str, ...]]:
        key_hash = hashlib.sha1(f"{sid}|{slot_id}".encode("utf-8")).hexdigest()[:16]
        board_slot = f"b:{key_hash}"
        rec_prefix = f"{board_slot}#r:"
        cand_slots = tuple(dict.fromkeys((slot_id, board_slot)))
        return board_slot, rec_prefix, cand_slots

    @classmethod
    def _in_board_ns(
        cls,
        c_slot: str,
        slot_id: str,
        sid: str,
        *,
        board_slot: str = "",
        rec_prefix: str = "",
    ) -> bool:
        if not board_slot:
            board_slot, rec_prefix, _ = cls._board_slot_keys(slot_id, sid)
        return c_slot in (slot_id, board_slot) or c_slot.startswith(rec_prefix)

    def _active_board_rows(
        self,
        slot_id: str,
        sid: str,
        l4_slot: str = "",
        *,
        keys: Optional[Tuple[str, str, Tuple[str, ...]]] = None,
    ) -> List[sqlite3.Row]:
        board_slot, rec_prefix, cand_slots = keys if keys is not None else self._board_slot_keys(slot_id, sid)
        marks = ",".join("?" * len(cand_slots))
        tail_slots = (l4_slot,) if l4_slot else cand_slots
        tail_marks = ",".join("?" * len(tail_slots))
        return self._conn.execute(
            "SELECT rec_id, pinned, trust FROM records WHERE status='active' AND category='session_board' AND "
            f"(((slot_id IN ({marks}) OR substr(slot_id, 1, ?) = ?) AND session_id=?) "
            f"OR (slot_id IN ({tail_marks}) AND session_id=''))",
            (*cand_slots, len(rec_prefix), rec_prefix, sid, *tail_slots),
        ).fetchall()

    @staticmethod
    def _board_rows_block_reason(rows: List[sqlite3.Row], effective_trust: str) -> Optional[str]:
        if any(int(r["pinned"] or 0) == 1 for r in rows):
            return "pinned"
        if effective_trust == TRUST_PROVISIONAL and any(r["trust"] == TRUST_CONFIRMED for r in rows):
            return "requires_confirmation"
        return None

    def retire_board_note(
        self,
        slot_id: str,
        *,
        session_id: str = "",
        reason: str = "downgraded to hypothesis",
        provisional: bool = False,
    ) -> str:
        """Retire every active L4 ``session_board`` record for ``(session_id, slot_id)`` under BEGIN IMMEDIATE."""
        self._require_writable()
        slot_id = self._check_slot(slot_id)
        if not slot_id:
            return "none"
        sid = (session_id or "").strip() or "_anon"
        clean_reason = self._check_reason(reason, op="retire_board_note", session_id=sid, slot_id=slot_id, scope="act")
        with self._tx():
            rows = self._active_board_rows(slot_id, sid)
            if not rows:
                return "none"
            eff_trust = (
                TRUST_PROVISIONAL
                if (provisional or self.guard.policy_provisional("session_board"))
                else TRUST_CONFIRMED
            )
            blocked = self._board_rows_block_reason(rows, eff_trust)
            if blocked is not None:
                return blocked
            now = self._clock()
            for r in rows:
                self._mark(r["rec_id"], SUPERSEDED, None, clean_reason, now)
            return "retired"

    def sync_board_note(
        self,
        text: str,
        *,
        slot_id: str,
        title: str = "",
        location: str = "",
        session_id: str = "",
        rec_id: str = "",
        refuted: bool = False,
        evidence: Optional[Sequence[str]] = None,
        scope: str = "act",
        user_context: str = "",
        precomputed_vec: Optional[Sequence[float]] = None,
        precomputed_trust: Optional[str] = None,
    ) -> str:
        """Atomically mirror a session fact-board slot into L4 under BEGIN IMMEDIATE without TOCTOU or cross-session clobbering."""
        self._require_writable()
        content = (text or "").strip()
        if not content:
            raise ValueError("content is required")
        slot_id = self._check_slot(slot_id, required=True)
        title = (title or "").strip()
        location = (location or "").strip()
        rec_id = (rec_id or "").strip() or f"l5_{uuid.uuid4().hex[:16]}"
        sid = (session_id or "").strip() or "_anon"
        if precomputed_trust is not None and precomputed_trust not in (TRUST_CONFIRMED, TRUST_PROVISIONAL):
            raise ValueError("precomputed_trust must be 'confirmed' or 'provisional'")
        eff_title, eff_loc, clean_ev, raw_extra = _guard_meta(content, title, location, evidence, rec_id, sid)
        # Офлайн Layer 1 всегда страхует sync_board_note даже при переданном precomputed_trust
        decision = self.guard.check_write(
            content,
            title=eff_title,
            location=eff_loc,
            evidence=clean_ev,
            slot_id=slot_id,
            category="session_board",
            pinned=False,
            scope=scope,
            user_context=user_context if precomputed_trust is None else "",
            run_llm=precomputed_trust is None,
            extra_fields=raw_extra,
        )
        if decision.action == "BLOCK":
            self._block(decision, op="sync_board_note", session_id=sid, slot_id=slot_id, scope=scope)
        base_trust = TRUST_CONFIRMED if precomputed_trust is None else precomputed_trust
        effective_trust = TRUST_PROVISIONAL if decision.action == "PROVISIONAL" else base_trust
        board_keys = self._board_slot_keys(slot_id, sid)
        board_slot, rec_prefix, _ = board_keys
        vec = self._embed(content, precomputed_vec)
        with self._tx():
            ex = self._conn.execute(
                "SELECT status, category, session_id, slot_id, text, title, location, evidence_json, trust "
                "FROM records WHERE rec_id=?",
                (rec_id,),
            ).fetchone()
            if ex is not None:
                same_identity = (
                    ex["category"] == "session_board"
                    and ex["session_id"] == sid
                    and self._same_slot_fields(ex, content, eff_title, eff_loc, clean_ev, ACTIVE)
                    and self._in_board_ns(ex["slot_id"], slot_id, sid, board_slot=board_slot, rec_prefix=rec_prefix)
                )
                if not same_identity:
                    raise ValueError(f"rec_id '{safe_label(rec_id)}' already belongs to a different record")
                if not refuted:
                    if ex["status"] != ACTIVE:
                        return "inactive"
                    if ex["trust"] != effective_trust:
                        return "requires_confirmation"
                    return "exists"
                if ex["status"] == REFUTED:
                    return "inactive" if self._active_board_rows(slot_id, sid, keys=board_keys) else "exists"
                raise ValueError(f"rec_id '{safe_label(rec_id)}' already exists with status '{ex['status']}'")
            own_board = self._conn.execute(
                "SELECT 1 FROM records WHERE (slot_id=? OR substr(slot_id, 1, ?) = ?) "
                "AND status='active' AND category='session_board' AND session_id=? LIMIT 1",
                (board_slot, len(rec_prefix), rec_prefix, sid),
            ).fetchone()
            if self._foreign_slot_taken(slot_id, sid) or own_board:
                if self._foreign_slot_taken(board_slot, sid):
                    l4_slot = f"{rec_prefix}{rec_id}"
                    if self._foreign_slot_taken(l4_slot, sid):
                        raise ValueError("reserved board slot is already occupied")
                else:
                    l4_slot = board_slot
            else:
                l4_slot = slot_id
            rows = self._active_board_rows(slot_id, sid, l4_slot, keys=board_keys)
            blocked = self._board_rows_block_reason(rows, effective_trust)
            if blocked is not None:
                return blocked
            now = self._clock()
            old_status = REFUTED if refuted else SUPERSEDED
            reason = "refuted on session board" if refuted else "replaced by newer board note"
            for r in rows:
                self._mark(r["rec_id"], old_status, rec_id, reason, now)
            self._insert(
                content,
                slot_id=l4_slot,
                title=eff_title,
                category="session_board",
                status=REFUTED if refuted else ACTIVE,
                location=eff_loc,
                session_id=sid,
                rec_id=rec_id,
                vec=vec or (),
                evidence=clean_ev,
                apply_interference=False,
                trust=effective_trust,
            )
            return "written"

    def _insert(self, content: str, *, slot_id: str, title: str, category: str, status: str, location: str,
                session_id: str, rec_id: str, vec: Sequence[float], pinned: bool = False,
                evidence: Optional[Sequence[str]] = None, apply_interference: bool = True,
                trust: str = TRUST_CONFIRMED, auto_confirmable: bool = False) -> Dict[str, Any]:
        rec_id = rec_id or f"h{uuid.uuid4().hex[:12]}"
        session_id = (session_id or "").strip()
        eff_cat = category or "general"
        clean_ev = list(evidence or ())
        existing = self._conn.execute(
            "SELECT status, trust, slot_id, category, session_id, text, title, location, evidence_json "
            "FROM records WHERE rec_id=?",
            (rec_id,),
        ).fetchone()
        if existing is not None:
            if existing["status"] == ACTIVE and status == REFUTED:
                raise ValueError("use supersede() to refute an existing record")
            same_rec = (
                (existing["slot_id"] or "") == slot_id
                and (existing["category"] or "general") == eff_cat
                and (existing["session_id"] or "") == session_id
                and self._same_slot_fields(existing, content, (title or "").strip(), location, clean_ev, ACTIVE)
            )
            if not same_rec:
                raise ValueError(f"rec_id '{safe_label(rec_id)}' already belongs to a different record")
            return {
                "rec_id": rec_id,
                "superseded": [],
                "duplicate": True,
                "status": existing["status"],
                "trust": existing["trust"],
            }
        now = self._clock()
        entities = extract_entities(f"{title}\n{content}")
        superseded: List[str] = []
        if status in (ACTIVE, REFUTED) and slot_id:
            old_status = REFUTED if status == REFUTED else SUPERSEDED
            old_reason = "refuted by newer version of slot" if status == REFUTED else "replaced by newer version of slot"
            for row in self._conn.execute(
                    f"SELECT rec_id FROM records WHERE {_OWN_SLOT_WHERE}",
                    (slot_id, session_id)).fetchall():
                self._mark(row["rec_id"], old_status, rec_id, old_reason, now)
                superseded.append(row["rec_id"])
            if status == ACTIVE:
                holder = self._conn.execute(
                    "SELECT rec_id FROM records WHERE slot_id=? AND status='active' LIMIT 1", (slot_id,)
                ).fetchone()
                if holder is not None:
                    self._raise_foreign_board_slot(slot_id, str(holder["rec_id"]))
        blob = _pack(vec)
        tick = self.current_tick()
        eff_pinned = 0 if trust == TRUST_PROVISIONAL else (1 if pinned else 0)
        eff_auto = 1 if (trust == TRUST_PROVISIONAL and auto_confirmable) else 0
        self._conn.execute(
            f"INSERT INTO records ({_RECORD_COLUMN_NAMES})"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?,0.0,0,?,?,?)",
            (rec_id, slot_id, status, None, "", eff_cat, title, location, content,
             json.dumps(entities, ensure_ascii=False), blob, now, now, session_id, now, eff_pinned,
             tick, tick, json.dumps(clean_ev, ensure_ascii=False), trust, eff_auto))
        self._conn.executemany("INSERT OR IGNORE INTO entity_edges (entity, rec_id) VALUES (?,?)",
                               [(e, rec_id) for e in entities])
        self._fts_insert(rec_id, title, content, entities)
        if status == ACTIVE:
            self._graph_add(rec_id, entities)
            if apply_interference and trust == TRUST_CONFIRMED:
                self._apply_domain_interference(rec_id, entities)
        self._cache_vec(rec_id, blob)
        return {"rec_id": rec_id, "superseded": superseded, "duplicate": False, "status": status, "trust": trust}

    def _cache_vec(self, rec_id: str, blob: Optional[bytes]) -> None:
        if blob is not None:
            unpacked = _unpack(blob)
            if unpacked is not None:
                self._vecs[rec_id] = unpacked
            self._dense_index.clear()

    def _apply_domain_interference(self, new_rec_id: str, entities: Sequence[str]) -> None:
        """Local forgetting pressure: every other unpinned ACTIVE record sharing >= 1 entity with the new one ages by
        ``domain_interference_step`` ticks. Dormant domains (no shared entity) are untouched."""
        if not entities or self.domain_interference_step <= 0:
            return
        neighbours: set = set()
        for chunk in _chunks(list(entities)):
            marks = ",".join("?" * len(chunk))
            neighbours.update(row[0] for row in self._conn.execute(
                f"SELECT DISTINCT rec_id FROM entity_edges WHERE entity IN ({marks})", chunk))
        neighbours.discard(new_rec_id)
        for chunk in _chunks(sorted(neighbours)):
            marks = ",".join("?" * len(chunk))
            self._conn.execute(
                f"UPDATE records SET domain_ticks = domain_ticks + ? WHERE status='active' AND pinned=0 "
                f"AND rec_id IN ({marks})", [self.domain_interference_step, *chunk])

    def _mark(self, rec_id: str, status: str, superseded_by: Optional[str], reason: str, now: float) -> None:
        self._conn.execute(
            "UPDATE records SET status=?, superseded_by=?, reason=?, updated_at=? WHERE rec_id=?",
            (status, superseded_by, reason, now, rec_id))
        self._graph_remove(rec_id)

    def _clean_keep_meta(self, row: Any) -> Tuple[str, str, List[str]]:
        """Extract custom title/location/evidence to inherit on supersede, skipping auto-titles and dirty legacy fields."""
        old_text = (row["text"] or "").strip()
        auto_title = _eff_title("", old_text)
        cand_title = row["title"] if (row["title"] and row["title"] != auto_title) else ""
        keep_title = cand_title if is_clean_output(cand_title) else ""
        keep_loc = row["location"] if is_clean_output(row["location"] or "") else ""
        keep_ev = [e for e in json.loads(row["evidence_json"] or "[]") if is_clean_output(str(e or ""))]
        return keep_title, keep_loc, keep_ev

    def _active_target(self, target: str, session_id: str, cols: str) -> Optional[sqlite3.Row]:
        """Resolve an active supersede target by explicit rec_id (never falling back to slot_id when that rec_id
        already exists in any status) or by own/shared slot_id."""
        if not target:
            return None
        by_id = self._conn.execute(f"SELECT {cols} FROM records WHERE rec_id=?", (target,)).fetchone()
        if by_id is not None:
            return by_id if by_id["status"] == ACTIVE else None
        return self._conn.execute(
            f"SELECT {cols} FROM records WHERE {_OWN_SLOT_WHERE} LIMIT 1",
            (target, session_id),
        ).fetchone()

    def supersede(self, target: str, *, status: str = SUPERSEDED, reason: str = "",
                  replacement_content: str = "", session_id: str = "",
                  scope: str = "act", user_context: str = "", force: bool = False) -> Dict[str, Any]:
        """Deactivate an ACTIVE record addressed by ``rec_id`` or ``slot_id`` (never deletes it).
        With ``replacement_content`` the replacement is scanned by MemoryGuard BEFORE embedding or DB writes."""
        self._require_writable()
        if status not in INACTIVE_STATUSES:
            raise ValueError("status must be 'superseded' or 'refuted'")
        if scope not in ("act", "env"):
            raise ValueError(f"unknown guard scope: {scope!r}")
        session_id = (session_id or "").strip()
        target = (target or "").strip()
        if target:
            t_dec = self.guard.check_query(target)
            if t_dec.action == "BLOCK":
                self._block(t_dec, op="supersede", session_id=session_id, slot_id=target, scope=scope)
        safe_target = safe_label(target)
        replacement_text = (replacement_content or "").strip()
        clean_reason = self._check_reason(reason, op="supersede", session_id=session_id, slot_id=target, scope=scope)
        rep_trust = TRUST_CONFIRMED
        rep_auto_ok = False
        rep_llm_err = False
        preview_rec_id: Optional[str] = None
        if replacement_text:
            # Считываем метаданные целевой записи до guard/embedder (чтобы знать rec_id/category/slot_id/trust)
            with self._lock, self._read_snapshot():
                preview = self._active_target(
                    target, session_id,
                    "rec_id, status, slot_id, title, text, category, location, pinned, evidence_json, trust",
                )
            if preview is None:
                raise KeyError(f"no active record or slot '{safe_target}'")
            if (preview["category"] or "") == "session_board":
                raise ValueError("board notes are replaced via commit_note; retire without replacement_content")
            preview_rec_id = preview["rec_id"]
            preview_keep_title, preview_loc, preview_ev = self._clean_keep_meta(preview)
            eff_rep_title = _eff_title(preview_keep_title, replacement_text)
            decision = self.guard.check_write(
                replacement_text,
                title=eff_rep_title,
                location=preview_loc,
                evidence=preview_ev,
                slot_id=preview["slot_id"],
                category=preview["category"],
                pinned=bool(preview["pinned"]),
                scope=scope,
                user_context=user_context,
                extra_fields=(session_id,),
            )
            if decision.action == "BLOCK":
                self._block(decision, op="supersede", session_id=session_id, slot_id=preview["slot_id"], scope=scope)
            rep_trust = TRUST_CONFIRMED if force else (TRUST_PROVISIONAL if decision.action == "PROVISIONAL" else TRUST_CONFIRMED)
            rep_llm_err = not force and decision.reason == "llm_error"
            rep_auto_ok = self._is_auto_confirmable(
                decision, effective_trust=rep_trust, explicit_trust=None, scope=scope,
                category=preview["category"] or "", session_id=session_id,
            )
            if not force and rep_trust == TRUST_PROVISIONAL and preview["trust"] == TRUST_CONFIRMED:
                return self._needs_confirm_reply(
                    preview["rec_id"], preview["trust"], status=ACTIVE, retryable=rep_llm_err, replacement=None
                )
        # Embed outside BEGIN IMMEDIATE so an HTTP embedder never holds the SQLite write lock.
        vec = self._embed(replacement_text)
        with self._tx():
            row = self._active_target(target, session_id, self._select_cols)
            if row is None:
                raise KeyError(f"no active record or slot '{safe_target}'")
            if preview_rec_id is not None and (
                row["rec_id"] != preview_rec_id or row["pinned"] != preview["pinned"]
            ):
                raise RuntimeError(f"target '{safe_target}' changed concurrently during supersede; retry")
            result: Dict[str, Any] = {"rec_id": row["rec_id"], "status": status, "replacement": None}
            ex_trust = row["trust"]
            row_cat = row["category"] or ""
            needs_confirm = (
                not force
                and ex_trust == TRUST_CONFIRMED
                and (
                    rep_trust == TRUST_PROVISIONAL
                    if replacement_text
                    else self.guard.policy_provisional(row_cat, scope=scope)
                )
            )
            if needs_confirm:
                return self._needs_confirm_reply(
                    row["rec_id"], ex_trust, status=ACTIVE, retryable=rep_llm_err, replacement=None
                )
            if replacement_text:
                # Переиспользуем уже проверенные preview-метаданные (rec_id совпал, поля записи неизменяемы)
                # Free the slot first so the unique active-slot index admits the replacement.
                new_id = f"h{uuid.uuid4().hex[:12]}"
                self._mark(row["rec_id"], status, new_id, clean_reason, self._clock())
                new = self._insert(replacement_text, slot_id=row["slot_id"], title=eff_rep_title,
                                   category=row["category"], status=ACTIVE, location=preview_loc,
                                   session_id=session_id, rec_id=new_id, vec=vec,
                                   pinned=bool(row["pinned"]),
                                   evidence=preview_ev,
                                   trust=rep_trust,
                                   auto_confirmable=rep_auto_ok)
                result["replacement"] = new["rec_id"]
                result["trust"] = rep_trust
                if rep_llm_err:
                    result["retryable"] = True
            else:
                self._mark(row["rec_id"], status, None, clean_reason, self._clock())
        return result

    def confirm(self, rec_id: str, *, session_id: str = "", force: bool = False, pinned: bool = False) -> Dict[str, Any]:
        """Promote a provisional ACTIVE record to confirmed (either via a distinct valid session or force=True)."""
        self._require_writable()
        rid = (rec_id or "").strip()
        if not rid:
            raise ValueError("rec_id is required")
        safe_rid = safe_label(rid)
        with self._tx():
            row = self._conn.execute(
                f"SELECT {self._select_cols} FROM records WHERE rec_id=?", (rid,)
            ).fetchone()
            if row is None:
                raise KeyError(f"no record '{safe_rid}'")
            cur_trust = row["trust"]
            if row["status"] != ACTIVE:
                return {"rec_id": rid, "trust": cur_trust, "promoted": False, "reason": "inactive"}
            if cur_trust == TRUST_CONFIRMED:
                return {"rec_id": rid, "trust": TRUST_CONFIRMED, "promoted": False, "already_confirmed": True}
            if not force:
                if self.guard.default_trust == TRUST_PROVISIONAL or not int(row["auto_confirmable"] or 0):
                    return {"rec_id": rid, "trust": TRUST_PROVISIONAL, "promoted": False, "reason": "requires_force"}
                sid = (session_id or "").strip()
                orig_sid = (row["session_id"] or "").strip()
                if (
                    sid in _INVALID_CONFIRM_SESSIONS
                    or orig_sid in _INVALID_CONFIRM_SESSIONS
                    or sid == orig_sid
                ):
                    return {"rec_id": rid, "trust": TRUST_PROVISIONAL, "promoted": False, "reason": "same_or_invalid_session"}
            self._conn.execute(
                "UPDATE records SET trust=?, auto_confirmable=0, pinned=MAX(pinned, ?), updated_at=? WHERE rec_id=?",
                (TRUST_CONFIRMED, 1 if pinned else 0, self._clock(), rid),
            )
            self._apply_domain_interference(rid, json.loads(row["entities_json"] or "[]"))
            return {"rec_id": rid, "trust": TRUST_CONFIRMED, "promoted": True}

    # -- reads ---------------------------------------------------------------

    def get(self, rec_id: str) -> Optional[Dict[str, Any]]:
        found, _ = self.get_many([rec_id])
        return found[0] if found else None

    def get_many(self, rec_ids: Sequence[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Batch-fetch full records preserving caller order and deduplicating IDs."""
        items = (rec_ids,) if isinstance(rec_ids, str) else (rec_ids or ())
        clean_ids = list(dict.fromkeys(str(r or "").strip() for r in items if str(r or "").strip()))
        if not clean_ids:
            return [], []
        by_id: Dict[str, Dict[str, Any]] = {}
        with self._lock, self._read_snapshot():
            for chunk in _chunks(clean_ids):
                marks = ",".join("?" * len(chunk))
                for row in self._conn.execute(
                    f"SELECT {self._select_cols} FROM records WHERE rec_id IN ({marks})", chunk
                ):
                    by_id[row["rec_id"]] = self._public(row)
        found = [by_id[rid] for rid in clean_ids if rid in by_id]
        missing = [rid for rid in clean_ids if rid not in by_id]
        return found, missing

    def stats(self) -> Dict[str, int]:
        with self._lock:
            self._sync_external_changes()
            rows = self._conn.execute("SELECT status, COUNT(*) AS n FROM records GROUP BY status").fetchall()
        out = {ACTIVE: 0, SUPERSEDED: 0, REFUTED: 0, DECAYED: 0}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    @staticmethod
    def _eff_category(row: Any) -> str:
        """Virtual category normalisation for legacy v3 l5_* board notes under read_only=True."""
        cat = row["category"] or "general"
        if str(row["rec_id"]).startswith("l5_") and cat == "confirmed":
            return "session_board"
        return cat

    def _is_clean_record(self, rec: Any) -> bool:
        ev = (
            rec["evidence"]
            if isinstance(rec, dict) and "evidence" in rec
            else json.loads(rec["evidence_json"] or "[]")
        )
        return all(
            is_clean_output(str(v or ""))
            for v in (
                rec["rec_id"], rec["text"], rec["title"], rec["category"], rec["slot_id"],
                rec["location"], rec["session_id"], rec["reason"], rec["superseded_by"], *ev,
            )
        )

    @classmethod
    def _public(cls, row: sqlite3.Row) -> Dict[str, Any]:
        keys = ("rec_id", "slot_id", "status", "superseded_by", "reason", "category", "title", "location", "text",
                "created_at", "updated_at", "session_id", "access_count", "last_accessed_at", "pinned",
                "created_tick", "last_used_tick", "domain_ticks", "ignored_streak")
        out = {k: row[k] for k in keys}
        out["category"] = cls._eff_category(row)
        out["evidence"] = json.loads(row["evidence_json"] or "[]")
        out["trust"] = row["trust"] or TRUST_CONFIRMED
        return out

    def search(self, query: str, **kwargs: Any) -> List[Dict[str, Any]]:
        """Hybrid recall. ``include_inactive=False`` (default) can never return superseded/refuted/decayed records.
        Scans query for secrets strictly BEFORE calling any external embedder and filters dirty legacy records."""
        hits, _ = self._search_with_meta(query, only_clean=True, **kwargs)
        return hits

    def _search_with_meta(
        self,
        query: str,
        *,
        limit: int = 6,
        include_inactive: bool = False,
        query_vec: Optional[Sequence[float]] = None,
        embed_timeout: Optional[float] = None,
        reinforce: bool = False,
        min_score: float = 0.0,
        exclude_categories: Sequence[str] = (),
        session_id: str = "",
        session_only: bool = False,
        trust_filter: Optional[str] = None,
        record_quarantine: bool = True,
        only_clean: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        meta: Dict[str, Any] = {"degraded": False}
        if not (query or "").strip() or limit <= 0:
            return [], meta
        q_dec = self.guard.check_query(query)
        if q_dec.action == "BLOCK":
            self._block(q_dec, op="search", session_id=session_id, scope="act") if record_quarantine else raise_for_decision(q_dec)
        cur_sid = (session_id or "").strip()
        if session_only and not cur_sid:
            return [], meta
        filter_sid: Optional[str] = cur_sid if session_only else None
        q_tokens = tokenize(query)
        if query_vec is None:
            if self.embedder is not None and getattr(self.embedder, "enabled", True):
                try:
                    try:
                        raw_emb = (
                            self.embedder.embed(query, timeout=embed_timeout)
                            if embed_timeout is not None
                            else self.embedder.embed(query)
                        )
                    except TypeError:
                        if embed_timeout is None:
                            raise
                        raw_emb = self.embedder.embed(query)
                    q_vec = _as_vec(raw_emb)
                except Exception:  # noqa: BLE001 - custom host embedder failure degrades cleanly to BM25+PPR
                    q_vec = []
                if not q_vec:
                    meta["degraded"] = True
            else:
                q_vec = []
        else:
            q_vec = _as_vec(query_vec)
            if len(query_vec) and not q_vec:
                meta["degraded"] = True
        if not q_tokens and not q_vec:
            return [], meta
        exclude_cats = _clean_categories(exclude_categories)
        with self._lock, self._read_snapshot():
            if trust_filter and not self._has_trust_col and trust_filter != TRUST_CONFIRMED:
                return [], meta
            excl_clauses, excl_params = self._filter_sql("", exclude_cats, filter_sid, trust_filter)
            vis_clauses, vis_params = self._where_clauses((excl_clauses, excl_params), include_inactive)
            visible_ids: Optional[Set[str]] = (
                {
                    r[0]
                    for r in self._conn.execute(
                        f"SELECT rec_id FROM records WHERE {' AND '.join(vis_clauses)}",
                        vis_params,
                    )
                }
                if vis_clauses
                else None
            )
            fts_filter = self._filter_sql("r", exclude_cats, filter_sid, trust_filter) if self.fts_enabled else None
            lexical = (
                self._lexical(
                    q_tokens,
                    include_inactive,
                    plain_filter=(excl_clauses, excl_params),
                    fts_filter=fts_filter,
                )
                if q_tokens
                else {}
            )
            dense, dim_mismatch = self._dense(q_vec, visible_ids=visible_ids)
            if dim_mismatch:
                meta["degraded"] = True
            q_ents = {
                e for e in (set(extract_entities(query)) | set(q_tokens))
                if self._entity_has_visible(e, visible_ids)
            }
            # In pure semantic/CJK recall (no lexical hits and no query entities), avoid self-seeding PPR from
            # dense hits so an entity-bearing weak hit cannot outrank a high-cosine entity-free exact match.
            ppr = {} if (dense and not lexical and not q_ents) else self._ppr(
                q_ents, lexical, dense, visible_ids=visible_ids
            )
            candidates = set(lexical) | set(dense) | set(ppr)
            rows = self._fetch_candidates(
                candidates,
                include_inactive,
                filter_sql=(excl_clauses, excl_params),
            )
            tick = self.current_tick()
        if not rows:
            return [], meta
        if dense and not lexical and not ppr:
            w_dense, w_lex, w_ppr = (1.0, 0.0, 0.0)
        else:
            w_dense, w_lex, w_ppr = _W_FULL if dense else _W_NO_DENSE
        q_set = set(q_tokens)
        hits = []
        for rec_id, row in rows.items():
            lex_score = lexical.get(rec_id, 0.0)
            ppr_score = ppr.get(rec_id, 0.0)
            # Dampen accidental 1-word matches on multi-word queries (>= 2 tokens) when neither dense vectors nor
            # any query entity support the record (prevents max-norm + self-seeded PPR from inflating stray words).
            if lex_score > 0.0 and len(q_set) >= 2 and dense.get(rec_id, 0.0) == 0.0:
                rec_ents = set(json.loads(row["entities_json"] or "[]"))
                if not (q_ents & rec_ents):
                    doc_tokens = set(tokenize(f"{row['title']} {row['text']}")) | rec_ents
                    if len(q_set & doc_tokens) <= 1:
                        lex_score *= 0.50
                        ppr_score *= 0.15
            score = w_dense * dense.get(rec_id, 0.0) + w_lex * lex_score + w_ppr * ppr_score
            if self._eff_category(row) in CONFIRMED_CATEGORIES:
                score *= _CONFIRMED_BOOST
            strength = self.compute_strength(row, tick)
            if row["status"] != ACTIVE:
                score *= _INACTIVE_DEMOTION
            else:
                score *= _STRENGTH_FLOOR_WEIGHT + (1.0 - _STRENGTH_FLOOR_WEIGHT) * strength
            hit = self._public(row)
            hit.update(score=round(score, 6), strength=round(strength, 4),
                       why=f"bm25={lex_score:.2f} ppr={ppr_score:.2f} "
                           f"dense={dense.get(rec_id, 0.0):.2f}")
            hits.append(hit)
        if min_score > 0:
            hits = [h for h in hits if h["score"] >= min_score]
        if cur_sid and not session_only:
            # Мягкий приоритет записей текущей сессии при близких оценках без искажения score/порога
            hits.sort(
                key=lambda h: (
                    -round(h["score"] + (_SESSION_TIEBREAK_BONUS if h.get("session_id") == cur_sid else 0.0), 6),
                    -h["score"],
                    h["rec_id"],
                )
            )
        else:
            hits.sort(key=lambda h: (-h["score"], h["rec_id"]))
        if only_clean:
            clean_hits: List[Dict[str, Any]] = []
            for h in hits:
                if self._is_clean_record(h):
                    clean_hits.append(h)
                    if len(clean_hits) >= limit:
                        break
            hits = clean_hits
        else:
            hits = hits[:limit]
        if reinforce and not include_inactive and not self.read_only:
            reinforce_ids = [h["rec_id"] for h in hits if self._is_reinforceable(h)]
            if reinforce_ids:
                self._reinforce(reinforce_ids, tick)
        return hits, meta

    # -- event clock ------------------------------------------------------------------

    def current_tick(self) -> int:
        """Interactive turns seen so far (``meta.global_turn_tick``). The ONLY time axis of forgetting."""
        if not self._has_meta_table:
            return 0
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (_TICK_KEY,)).fetchone()
        return int(row[0]) if row else 0

    def advance_turn_tick(self, delta: int = 1) -> int:
        """Atomically add ``delta`` interactive turns and return the new tick. Call ONLY for live interactive
        turns: cron, subagent and MCP sessions must not age anyone's memory."""
        delta = int(delta)
        if delta < 0 or delta > 1_000_000_000:
            raise ValueError("delta must be between 0 and 1_000_000_000")
        if delta == 0:
            return self.current_tick()
        with self._tx():
            self._conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, '0')", (_TICK_KEY,))
            self._conn.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT) WHERE key=?",
                               (delta, _TICK_KEY))
            return int(self._conn.execute("SELECT value FROM meta WHERE key=?", (_TICK_KEY,)).fetchone()[0])

    def advance_turn_tick_once(self, session_id: str, gen: int, delta: int = 1) -> Tuple[int, bool]:
        """Atomically deduplicate ``(session_id, gen)`` and advance ``global_turn_tick`` inside one SQLite tx."""
        delta = int(delta)
        gen = int(gen)
        if delta < 0 or delta > 1_000_000_000:
            raise ValueError("delta must be between 0 and 1_000_000_000")
        sid_key = f"completed_gens:{hashlib.sha1((session_id or '').encode('utf-8')).hexdigest()[:16]}"
        with self._tx():
            self._conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, '0')", (_TICK_KEY,))
            row_g = self._conn.execute("SELECT value FROM meta WHERE key=?", (sid_key,)).fetchone()
            seen: List[int] = []
            if row_g:
                try:
                    seen = [int(x) for x in json.loads(row_g[0])]
                except (ValueError, TypeError):
                    seen = []
            if gen in seen:
                cur = int(self._conn.execute("SELECT value FROM meta WHERE key=?", (_TICK_KEY,)).fetchone()[0])
                return cur, False
            seen.append(gen)
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (sid_key, json.dumps(seen[-64:])),
            )
            if delta > 0:
                self._conn.execute(
                    "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT) WHERE key=?",
                    (delta, _TICK_KEY),
                )
            cur = int(self._conn.execute("SELECT value FROM meta WHERE key=?", (_TICK_KEY,)).fetchone()[0])
            return cur, True

    # -- forgetting (event-driven Ebbinghaus decay) -------------------------------------

    def compute_strength(self, rec: Any, current_tick: Optional[int] = None, *, now: Optional[float] = None) -> float:
        """Memory strength in (0, 1]: ``0.5 ** (elapsed / effective_half_life)`` with ``elapsed`` = ticks since the
        last real use + the record's domain interference. Pinned => 1.0. Durable categories fade ``durable_multiplier``x
        slower; each past use (up to 10) stretches the half-life by 50%; 3+ ignored injections in a row shrink it.
        ``now`` is accepted for signature compatibility and ignored: wall-clock time never affects strength."""
        if int(rec["pinned"] or 0) == 1:
            return 1.0
        cur = self.current_tick() if current_tick is None else int(current_tick)
        half_life = self.decay_half_life_ticks * (
            self.durable_multiplier if self._eff_category(rec) in DURABLE_CATEGORIES else 1.0
        )
        eff_half_life = half_life * (1.0 + 0.5 * min(int(rec["access_count"] or 0), _MAX_REINFORCED_ACCESSES))
        ignored = int(rec["ignored_streak"] or 0)
        if ignored >= _IGNORED_STREAK_GRACE:
            eff_half_life *= max(_IGNORED_MIN_FACTOR, 0.8 ** (ignored - (_IGNORED_STREAK_GRACE - 1)))
        elapsed = max(0.0, float(cur - int(rec["last_used_tick"] or 0)) + float(rec["domain_ticks"] or 0.0))
        return 0.5 ** (elapsed / max(1.0, eff_half_life))

    @staticmethod
    def _is_reinforceable(rec: Dict[str, Any]) -> bool:
        return (
            rec.get("status", ACTIVE) == ACTIVE
            and (rec.get("category") or "general") != "session_board"
            and (rec.get("trust") or TRUST_CONFIRMED) == TRUST_CONFIRMED
        )

    def _reinforce(self, rec_ids: List[str], tick: Optional[int] = None) -> Dict[str, int]:
        if not rec_ids:
            return {}
        try:
            with self._tx():
                return self._mark_used(rec_ids, self.current_tick() if tick is None else tick)
        except sqlite3.Error as exc:  # a locked DB must not fail a recall
            logger.debug("hippograph reinforcement skipped: %s", exc)
            return {}

    def _mark_used(self, rec_ids: Iterable[str], tick: int) -> Dict[str, int]:
        sql = (
            "UPDATE records SET access_count = access_count + 1, last_used_tick = MAX(last_used_tick, ?), "
            "domain_ticks = 0.0, ignored_streak = 0, last_accessed_at = MAX(last_accessed_at, ?) "
            "WHERE rec_id = ? AND status = 'active' AND category != 'session_board' AND trust = 'confirmed'"
        )
        now = self._clock()
        updated: List[str] = []
        for rid in rec_ids:
            if self._conn.execute(sql, (tick, now, rid)).rowcount > 0:
                updated.append(rid)
        if not updated:
            return {}
        counts: Dict[str, int] = {}
        for chunk in _chunks(updated):
            marks = ",".join("?" * len(chunk))
            for row in self._conn.execute(
                f"SELECT rec_id, access_count FROM records WHERE rec_id IN ({marks})", chunk
            ):
                counts[row["rec_id"]] = int(row["access_count"] or 0)
        return counts

    def observe_turn_feedback(self, injected_rec_ids: List[str], assistant_text: str, *,
                              query: str = "", current_tick: Optional[int] = None) -> Dict[str, int]:
        """Score blindly injected facts by whether the assistant's answer actually used NEW information from them.
        Words and entities already present in the user's ``query`` are excluded when novel markers exist, preventing
        false reinforcement when the assistant merely echoes the user's topic while ignoring an irrelevant memory."""
        counts = {"used": 0, "ignored": 0}
        ids = list(dict.fromkeys(injected_rec_ids or []))
        if not ids or not (assistant_text or "").strip():
            return counts
        text = (assistant_text or "").lower()
        words = self._feedback_words(text)
        q_low = (query or "").lower()
        q_words = self._feedback_words(q_low)
        q_ents = set(extract_entities(query))
        cur = self.current_tick() if current_tick is None else int(current_tick)
        with self._tx():
            rows = self._fetch_candidates(
                ids,
                include_inactive=False,
                filter_sql=self._filter_sql("", ("session_board",), trust_filter=TRUST_CONFIRMED),
            )
            used: List[str] = []
            ignored: List[str] = []
            for rec_id in ids:
                row = rows.get(rec_id)
                if row is None:
                    continue
                (used if self._was_used(row, text, words, q_words, q_ents, q_low) else ignored).append(rec_id)
            self._mark_used(used, cur)
            self._conn.executemany("UPDATE records SET ignored_streak = ignored_streak + 1 WHERE rec_id = ?",
                                   [(rid,) for rid in ignored])
        counts["used"], counts["ignored"] = len(used), len(ignored)
        return counts

    @staticmethod
    def _feedback_words(text: str) -> Set[str]:
        low = (text or "").lower().replace("ё", "е")
        words = set(re.findall(r"\w+", low))
        for run in _CJK_RUN_RE.findall(low):
            if len(run) >= 2:
                words.update(run[i : i + 2] for i in range(len(run) - 1))
        return words

    @staticmethod
    def _contains_token(text: str, token: str) -> bool:
        tok = (token or "").replace("ё", "е")
        return bool(tok) and bool(re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", text.replace("ё", "е")))

    @classmethod
    def _was_used(cls, row: sqlite3.Row, text: str, words: set,
                  query_words: Optional[set] = None, query_ents: Optional[set] = None,
                  query_low: str = "") -> bool:
        q_words = query_words or set()
        q_ents = query_ents or set()
        slot = (row["slot_id"] or "").lower()
        slot_in_query = (slot in q_words) or (bool(query_low) and cls._contains_token(query_low, slot))
        if slot and not slot_in_query and cls._contains_token(text, slot):
            return True
        all_ents = [e for e in json.loads(row["entities_json"] or "[]") if e and e not in _STOP]
        novel_ents = [e for e in all_ents if e not in q_ents and e not in q_words]
        if novel_ents and any(cls._contains_token(text, ent) for ent in novel_ents):
            return True
        all_markers = {
            w for w in cls._feedback_words(f"{row['title']} {row['text']}")
            if (len(w) >= _MIN_FEEDBACK_WORD_CHARS or _CJK_RUN_RE.fullmatch(w)) and w not in _STOP
        }
        novel_markers = all_markers - q_words
        novel_hits = novel_markers & words
        if len(novel_hits) >= 2:
            return True
        if any(any(ch.isdigit() for ch in w) for w in novel_hits):
            return True
        if len(novel_markers) == 1 and novel_hits:
            return True
        if not novel_markers:
            if all_ents and any(cls._contains_token(text, ent) for ent in all_ents):
                return True
            return len(all_markers & words) >= 2
        return False

    def decay_sweep(self, current_tick: Optional[int] = None, *, now: Optional[float] = None) -> int:
        """Flip every unpinned ACTIVE record whose strength fell below ``min_strength_threshold`` to ``decayed``
        (never deleted: still visible with ``include_inactive=True``). Returns how many were decayed. ``now`` only
        stamps ``updated_at``; strength depends on ticks alone."""
        stamp = self._clock() if now is None else now
        with self._tx():
            cur = self.current_tick() if current_tick is None else int(current_tick)
            rows = self._conn.execute(
                "SELECT rec_id, category, access_count, pinned, last_used_tick, domain_ticks, ignored_streak "
                "FROM records WHERE status='active' AND pinned=0").fetchall()
            stale = [r["rec_id"] for r in rows if self.compute_strength(r, cur) < self.min_strength_threshold]
            for rec_id in stale:
                self._mark(rec_id, DECAYED, None, "decayed: strength below threshold", stamp)
        return len(stale)

    def recent_highlights(
        self,
        limit: int = 5,
        max_chars: int = 900,
        *,
        exclude_categories: Sequence[str] = ("session_board",),
    ) -> List[Dict[str, Any]]:
        """Newest still-strong (>= 0.25) ACTIVE confirmed clean records for Start-of-Session push."""
        if limit <= 0 or max_chars <= 0:
            return []
        exclude_cats = _clean_categories(exclude_categories)
        with self._lock, self._read_snapshot():
            clauses, params = self._filter_sql("", exclude_cats, trust_filter=TRUST_CONFIRMED)
            extra_sql = (" AND " + " AND ".join(clauses)) if clauses else ""
            tick = self.current_tick()
            rows = self._conn.execute(
                f"SELECT {self._select_cols} FROM records WHERE status='active'{extra_sql} "
                f"ORDER BY created_tick DESC, rowid DESC LIMIT ?",
                (*params, max(50, limit * 10)),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        budget = max_chars
        for row in rows:
            strength = self.compute_strength(row, tick)
            if strength < HIGHLIGHT_MIN_STRENGTH or not self._is_clean_record(row):
                continue
            text = " ".join(row["text"].split())[:min(_HIGHLIGHT_ITEM_CHARS, budget)]
            out.append({**self._public(row), "text": text, "strength": round(strength, 4)})
            budget -= len(text)
            if len(out) >= limit or budget <= 0:
                break
        return out

    def _filter_sql(
        self,
        alias: str,
        exclude_cats: Tuple[str, ...] = (),
        filter_session_id: Optional[str] = None,
        trust_filter: Optional[str] = None,
    ) -> Tuple[List[str], List[Any]]:
        """Shared SQL WHERE clause builder for pre-normalised category/session/trust filters."""
        pfx = f"{alias}." if alias else ""
        clauses: List[str] = []
        params: List[Any] = []
        if exclude_cats:
            eff_cat_sql = (
                f"CASE WHEN {pfx}rec_id GLOB 'l5_*' AND {pfx}category='confirmed' "
                f"THEN 'session_board' ELSE {pfx}category END"
                if not self._has_trust_col
                else f"{pfx}category"
            )
            clauses.append(f"{eff_cat_sql} NOT IN ({','.join('?' * len(exclude_cats))})")
            params.extend(exclude_cats)
        if filter_session_id is not None:
            clauses.append(f"{pfx}session_id=?")
            params.append(filter_session_id)
        if trust_filter is not None and self._has_trust_col:
            clauses.append(f"{pfx}trust=?")
            params.append(trust_filter)
        return clauses, params

    @staticmethod
    def _where_clauses(
        filter_sql: Optional[Tuple[List[str], List[Any]]],
        include_inactive: bool,
        alias: str = "",
    ) -> Tuple[List[str], List[Any]]:
        clauses, params = (list(filter_sql[0]), list(filter_sql[1])) if filter_sql is not None else ([], [])
        if not include_inactive:
            clauses.insert(0, f"{alias}status='active'")
        return clauses, params

    def _fetch_candidates(
        self,
        rec_ids: Iterable[str],
        include_inactive: bool,
        filter_sql: Optional[Tuple[List[str], List[Any]]] = None,
    ) -> Dict[str, sqlite3.Row]:
        """THE status/trust/session gate: every signal funnels through here, so disallowed records cannot leak."""
        ids = list(rec_ids)
        clauses, extra_params = self._where_clauses(filter_sql, include_inactive)
        extra_sql = (" AND " + " AND ".join(clauses)) if clauses else ""
        out: Dict[str, sqlite3.Row] = {}
        for chunk in _chunks(ids):
            marks = ",".join("?" * len(chunk))
            for row in self._conn.execute(
                f"SELECT {self._select_cols} FROM records WHERE rec_id IN ({marks}){extra_sql}",
                (*chunk, *extra_params),
            ):
                out[row["rec_id"]] = row
        return out

    # lexical (BM25) ---------------------------------------------------------

    def _lexical(
        self,
        q_tokens: List[str],
        include_inactive: bool,
        n: int = 100,
        plain_filter: Optional[Tuple[List[str], List[Any]]] = None,
        fts_filter: Optional[Tuple[List[str], List[Any]]] = None,
    ) -> Dict[str, float]:
        if self.fts_enabled:
            try:
                return self._lexical_fts(q_tokens, include_inactive, n, filter_sql=fts_filter)
            except sqlite3.OperationalError as exc:
                logger.debug("hippograph FTS query failed (%s); Python BM25 fallback", exc)
        return self._lexical_python(q_tokens, include_inactive, n, filter_sql=plain_filter)

    def _lexical_fts(
        self,
        q_tokens: List[str],
        include_inactive: bool,
        n: int,
        filter_sql: Optional[Tuple[List[str], List[Any]]] = None,
    ) -> Dict[str, float]:
        clauses, extra_params = self._where_clauses(filter_sql, include_inactive, alias="r.")
        extra_sql = (" AND " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(
            "SELECT f.rec_id AS rec_id, bm25(records_fts, 0.0, 2.0, 1.0, 1.5) AS s FROM records_fts f "
            f"JOIN records r ON r.rec_id = f.rec_id WHERE records_fts MATCH ?{extra_sql} "
            "ORDER BY s LIMIT ?",
            (_fts_query(q_tokens), *extra_params, n),
        ).fetchall()
        return self._normalise({r["rec_id"]: -float(r["s"]) for r in rows})

    def _lexical_python(
        self,
        q_tokens: List[str],
        include_inactive: bool,
        n: int,
        filter_sql: Optional[Tuple[List[str], List[Any]]] = None,
    ) -> Dict[str, float]:
        clauses, params = self._where_clauses(filter_sql, include_inactive)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        docs = []
        for row in self._conn.execute(f"SELECT rec_id, title, text, entities_json FROM records{where}", params):
            toks = tokenize(row["title"]) * 2 + tokenize(row["text"]) + tokenize(" ".join(json.loads(row["entities_json"])))
            docs.append((row["rec_id"], toks))
        if not docs:
            return {}
        df: Dict[str, int] = {}
        for _, toks in docs:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        avg_dl = max(1.0, sum(len(t) for _, t in docs) / len(docs))
        k1, b, total = 1.5, 0.75, len(docs)
        scores: Dict[str, float] = {}
        for rec_id, toks in docs:
            counts: Dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            s = 0.0
            for q in q_tokens:
                tf = counts.get(q, 0)
                if tf:
                    idf = math.log((total - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
                    s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks) / avg_dl))
            if s > 0:
                scores[rec_id] = s
        top = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:n])
        return self._normalise(top)

    @staticmethod
    def _normalise(scores: Dict[str, float]) -> Dict[str, float]:
        peak = max(scores.values(), default=0.0)
        if peak <= 0:
            return {k: 0.0 for k in scores} if scores else {}
        return {k: max(0.0, v) / peak for k, v in scores.items()}

    # dense ------------------------------------------------------------------

    def _ensure_vecs(self) -> None:
        if self._vecs_loaded:
            return
        for row in self._conn.execute("SELECT rec_id, vec FROM records WHERE vec IS NOT NULL"):
            vec = _unpack(row["vec"])
            if vec is not None:
                self._vecs[row["rec_id"]] = vec
        self._vecs_loaded = True

    def _dense(
        self,
        query_vec: Sequence[float],
        n: int = 50,
        visible_ids: Optional[Set[str]] = None,
    ) -> Tuple[Dict[str, float], bool]:
        """Cosine of unit vectors. Returns ``(scores, dim_mismatch_degraded)``."""
        if len(query_vec) == 0 or not any(query_vec):
            return {}, False
        self._ensure_vecs()
        dim = len(query_vec)
        if dim not in self._dense_index:
            ids = [rid for rid, v in self._vecs.items() if len(v) == dim]
            self._dense_index[dim] = (ids, np.asarray([self._vecs[i] for i in ids], dtype=np.float32)
                                      if np is not None and ids else None)
        ids, matrix = self._dense_index[dim]
        mismatch = any(
            len(v) != dim and (visible_ids is None or rid in visible_ids)
            for rid, v in self._vecs.items()
        )
        visible_same_dim = any(visible_ids is None or rid in visible_ids for rid in ids)
        if not visible_same_dim:
            return {}, mismatch
        if matrix is not None and np is not None:
            sims = matrix @ np.asarray(query_vec, dtype=np.float32)
            pairs = zip(ids, (float(x) for x in sims))
        else:
            pairs = ((rid, sum(a * b for a, b in zip(self._vecs[rid], query_vec))) for rid in ids)
        floor = self.dense_min_cosine
        kept = sorted(
            (
                (rid, s)
                for rid, s in pairs
                if math.isfinite(s) and s >= floor and (visible_ids is None or rid in visible_ids)
            ),
            key=lambda kv: -kv[1],
        )[:n]
        return {rid: min(1.0, s) for rid, s in kept}, mismatch

    # entity graph PPR ---------------------------------------------------------

    def _entity_has_visible(self, ent: str, visible_ids: Optional[Set[str]]) -> bool:
        recs = self._ent_recs.get(ent)
        if not recs:
            return False
        if visible_ids is None:
            return True
        return any(r in visible_ids for r in recs)

    def _visible_entity_neighbours(self, ent: str, visible_ids: Optional[Set[str]]) -> List[str]:
        recs = sorted(self._ent_recs.get(ent, ()))
        if visible_ids is not None:
            recs = [r for r in recs if r in visible_ids]
        return [f"R:{r}" for r in recs[:_PPR_HUB_FANOUT]]

    def _ppr(
        self,
        q_ents: Set[str],
        lexical: Dict[str, float],
        dense: Dict[str, float],
        visible_ids: Optional[Set[str]] = None,
    ) -> Dict[str, float]:
        """HippoRAG-2 style Personalized PageRank (damping 0.85) over the bipartite record<->entity graph of
        ACTIVE records, restricted to the neighbourhood of the seeds to stay in single-digit milliseconds."""
        if not self._ent_recs:
            return {}
        seeds: Dict[str, float] = {}
        for ent in q_ents:
            recs = self._ent_recs.get(ent)
            if not recs:
                continue
            deg = sum(1 for r in recs if r in visible_ids) if visible_ids is not None else len(recs)
            if not deg:
                continue
            seeds[f"E:{ent}"] = 1.0 / math.sqrt(deg)
        anchors = sorted({**lexical, **dense}.items(), key=lambda kv: -kv[1])[:5]
        for rank, (rec_id, _) in enumerate(anchors):
            if rec_id in self._rec_ents and (visible_ids is None or rec_id in visible_ids):
                seeds[f"R:{rec_id}"] = seeds.get(f"R:{rec_id}", 0.0) + 0.25 / (rank + 1)
        if not seeds:
            return {}
        total = sum(seeds.values())
        seeds = {k: v / total for k, v in seeds.items()}

        adjacency = self._local_subgraph(seeds, visible_ids=visible_ids)
        rank_vec = dict(seeds)
        for _ in range(30):
            nxt = {node: (1 - _PPR_DAMPING) * seeds.get(node, 0.0) for node in adjacency}
            dangling = 0.0
            for node, mass in rank_vec.items():
                neighbours = adjacency.get(node)
                if not neighbours:
                    dangling += mass
                    continue
                share = _PPR_DAMPING * mass / len(neighbours)
                for nb in neighbours:
                    nxt[nb] += share
            for node, p in seeds.items():
                nxt[node] = nxt.get(node, 0.0) + _PPR_DAMPING * dangling * p
            delta = sum(abs(nxt[n] - rank_vec.get(n, 0.0)) for n in nxt)
            rank_vec = nxt
            if delta < 1e-5:
                break
        scores = {
            n[2:]: s
            for n, s in rank_vec.items()
            if n.startswith("R:") and (visible_ids is None or n[2:] in visible_ids)
        }
        scores = self._normalise(dict(sorted(scores.items(), key=lambda kv: -kv[1])[:50]))
        return {k: v for k, v in scores.items() if v >= 0.05}

    def _local_subgraph(
        self,
        seeds: Dict[str, float],
        visible_ids: Optional[Set[str]] = None,
    ) -> Dict[str, List[str]]:
        adjacency: Dict[str, List[str]] = {}
        frontier = list(seeds)
        for _ in range(3):
            nxt: List[str] = []
            seen_nxt: Set[str] = set()
            for node in frontier:
                if node in adjacency:
                    continue
                if len(adjacency) >= _PPR_MAX_NODES:
                    break
                if node.startswith("E:"):
                    neighbours = self._visible_entity_neighbours(node[2:], visible_ids)
                else:
                    neighbours = [f"E:{e}" for e in sorted(self._rec_ents.get(node[2:], ()))]
                adjacency[node] = neighbours
                for nb in neighbours:
                    if nb not in adjacency and nb not in seen_nxt:
                        seen_nxt.add(nb)
                        nxt.append(nb)
            frontier = nxt[: max(0, _PPR_MAX_NODES - len(adjacency))]
            if len(adjacency) >= _PPR_MAX_NODES or not frontier:
                break
        for node in frontier:  # frontier leaves keep an (empty) entry so mass can land on them
            if len(adjacency) >= _PPR_MAX_NODES:
                break
            adjacency.setdefault(node, [])
        for node, neighbours in list(adjacency.items()):  # undirected, restricted to the subgraph
            adjacency[node] = [nb for nb in neighbours if nb in adjacency]
        return adjacency
