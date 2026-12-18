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

logger = logging.getLogger(__name__)

ACTIVE, SUPERSEDED, REFUTED, DECAYED = "active", "superseded", "refuted", "decayed"
INACTIVE_STATUSES = (SUPERSEDED, REFUTED)  # statuses a caller may SET via supersede(); DECAYED is sweep-only
CONFIRMED_CATEGORIES = frozenset({"confirmed", "decision", "checkpoint"})
DURABLE_CATEGORIES = frozenset({"decision", "user_pref", "architecture", "confirmed"})  # forgotten 4x slower
HIGHLIGHT_MIN_STRENGTH = 0.25

_SCHEMA_VERSION = 3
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
    re.compile(r"\b[A-Za-z0-9_/\-]+\.(?:py|md|json|jsonl|yaml|yml|sh|conf|db|sql|ts|js|toml|ini)\b"),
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

def _pack(vec: Sequence[float]) -> Optional[bytes]:
    if not vec or not any(vec):
        return None
    return array("f", vec).tobytes()


def _unpack(blob: Optional[bytes]) -> Optional[array]:
    if not blob or len(blob) % 4:
        return None
    vec = array("f")
    vec.frombytes(blob)
    return vec


def _clean_evidence(evidence: Any) -> List[str]:
    """Evidence pointers as a flat list of non-empty strings (a bare string is one pointer)."""
    if not evidence:
        return []
    items = [evidence] if isinstance(evidence, str) else list(evidence)
    return [str(e).strip() for e in items if str(e).strip()]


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
    evidence_json    TEXT NOT NULL DEFAULT '[]'
);
"""
_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS idx_records_status ON records(status);
CREATE UNIQUE INDEX IF NOT EXISTS uq_records_active_slot ON records(slot_id) WHERE slot_id != '' AND status = 'active';
CREATE TABLE IF NOT EXISTS entity_edges (
    entity TEXT NOT NULL,
    rec_id TEXT NOT NULL,
    PRIMARY KEY (entity, rec_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_edges_rec ON entity_edges(rec_id);
"""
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
_RECORD_COLUMN_NAMES = (
    "rec_id, slot_id, status, superseded_by, reason, category, title, location, text, entities_json, vec, "
    "created_at, updated_at, session_id, access_count, last_accessed_at, pinned, "
    "created_tick, last_used_tick, domain_ticks, ignored_streak, evidence_json")
_FTS_DDL = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5("
    "rec_id UNINDEXED, title, text, entities, tokenize='unicode61 remove_diacritics 2')"
)
_COLUMNS = ("rec_id, slot_id, status, superseded_by, reason, category, title, location, text, "
            "entities_json, created_at, updated_at, session_id, access_count, last_accessed_at, pinned, "
            "created_tick, last_used_tick, domain_ticks, ignored_streak, evidence_json")


class HippoGraphStore:
    """Thread-safe SQLite store (WAL, one RLock-guarded connection)."""

    def __init__(self, db_path: str | Path, *, embedder: Any = None, use_fts: bool = True,
                 dense_min_cosine: float = 0.45, clock=time.time, decay_half_life_ticks: float = 150.0,
                 durable_multiplier: float = 4.0, domain_interference_step: float = 5.0,
                 min_strength_threshold: float = 0.08, prefetch_min_score: float = 0.40,
                 read_only: bool = False) -> None:
        self.db_path = ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).expanduser())
        self.read_only = bool(read_only)
        self.embedder = embedder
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

        self._maintain_fts = False
        if self.read_only:
            if self.db_path == ":memory:" or not Path(self.db_path).is_file():
                # Truly read-only: never create files or directories when DB does not yet exist
                self._conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
                self._conn.row_factory = sqlite3.Row
                self.db_path = ":memory:"
                with self._lock:
                    self._conn.executescript(_RECORDS_DDL)
                    self._conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                    self._conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, '0')", (_TICK_KEY,))
                    self._conn.executescript(_INDEX_DDL)
                    self.fts_enabled = False
                    if use_fts:
                        self._init_fts()
                    self._conn.execute("PRAGMA query_only=ON")
            else:
                uri = Path(self.db_path).resolve().as_uri() + "?mode=ro"
                try:
                    self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False, isolation_level=None)
                    self._conn.row_factory = sqlite3.Row
                    with self._lock:
                        self._conn.execute("PRAGMA query_only=ON")
                        self._conn.execute("PRAGMA busy_timeout=5000")
                        fts_row = self._conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records_fts'"
                        ).fetchone()
                        self.fts_enabled = bool(use_fts and fts_row is not None)
                except sqlite3.OperationalError:
                    # Physically read-only directory (e.g. 0555) holding a WAL DB cannot create -shm; fall back to immutable=1
                    if getattr(self, "_conn", None) is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                    self._conn = sqlite3.connect(uri + "&immutable=1", uri=True, check_same_thread=False, isolation_level=None)
                    self._conn.row_factory = sqlite3.Row
                    with self._lock:
                        self._conn.execute("PRAGMA query_only=ON")
                        fts_row = self._conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records_fts'"
                        ).fetchone()
                        self.fts_enabled = bool(use_fts and fts_row is not None)
            self._data_version = self._read_data_version()
            self._load_graph()
            return

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        if self.db_path != ":memory:":
            try:
                Path(self.db_path).chmod(0o600)
            except OSError:
                pass
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_RECORDS_DDL)
            self._migrate_schema()
            self._conn.executescript(_INDEX_DDL)
            self.fts_enabled = False
            if use_fts:
                self._init_fts()
            else:
                self._detect_existing_fts()
            cur_uv = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if int(cur_uv) != _SCHEMA_VERSION:
                self._conn.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
        self._data_version = self._read_data_version()
        self._load_graph()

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

    def _migrate_schema(self) -> None:
        """Bring a v1/v2 database to v3 in place under a single BEGIN IMMEDIATE transaction so concurrent openers
        never race on ALTER TABLE ADD COLUMN or the CHECK-constraint rebuild."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self._conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, '0')", (_TICK_KEY,))
            have = {row["name"] for row in self._conn.execute("PRAGMA table_info(records)")}
            for name, ddl in _V2_COLUMNS + _V3_COLUMNS:
                if name not in have:
                    self._conn.execute(f"ALTER TABLE records ADD COLUMN {name} {ddl}")
            if "last_accessed_at" not in have:
                self._conn.execute("UPDATE records SET last_accessed_at = MAX(created_at, updated_at)")
            if self._conn.execute(
                r"SELECT 1 FROM records WHERE rec_id LIKE 'l5\_%' ESCAPE '\' AND category='confirmed' LIMIT 1"
            ).fetchone():
                self._conn.execute(
                    r"UPDATE records SET category='session_board' WHERE rec_id LIKE 'l5\_%' ESCAPE '\' AND category='confirmed'"
                )
            table_sql = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='records'"
            ).fetchone()[0]
            if "'decayed'" not in table_sql:
                self._conn.execute("DROP INDEX IF EXISTS idx_records_status")
                self._conn.execute("DROP INDEX IF EXISTS uq_records_active_slot")
                self._conn.execute("ALTER TABLE records RENAME TO records_v1")
                self._conn.execute(_RECORDS_DDL.strip().rstrip(";"))  # not executescript: that would COMMIT mid-rebuild
                self._conn.execute(
                    f"INSERT INTO records ({_RECORD_COLUMN_NAMES}) SELECT {_RECORD_COLUMN_NAMES} FROM records_v1"
                )
                self._conn.execute("DROP TABLE records_v1")
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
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

    def _init_fts(self) -> None:
        try:
            self._conn.execute(_FTS_DDL)
        except sqlite3.OperationalError as exc:
            logger.info("hippograph: FTS5 unavailable (%s); using Python BM25 fallback", exc)
            return
        self.fts_enabled = True
        self._maintain_fts = True
        # Self-heal an index that diverged from records (e.g. a database written while FTS5 was missing).
        n_rec = self._conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        n_fts = self._conn.execute("SELECT COUNT(*) FROM records_fts").fetchone()[0]
        if n_rec != n_fts:
            with self._tx():
                self._conn.execute("DELETE FROM records_fts")
                for row in self._conn.execute("SELECT rec_id, title, text, entities_json FROM records").fetchall():
                    self._fts_insert(row["rec_id"], row["title"], row["text"],
                                     json.loads(row["entities_json"] or "[]"))

    def _resync(self) -> None:
        """Drop every cache derived from the tables (after a rolled-back write the caches may be ahead of the DB)."""
        self._vecs.clear()
        self._vecs_loaded = False
        self._dense_index.clear()
        self._load_graph()

    def _load_graph(self) -> None:
        with self._lock:
            self._rec_ents.clear()
            self._ent_recs.clear()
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
                if self._conn.in_transaction:
                    try:
                        self._conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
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

    # -- writes --------------------------------------------------------------

    def remember(self, content: str, *, slot_id: str = "", title: str = "", category: str = "general",
                 status: str = ACTIVE, location: str = "", session_id: str = "",
                 rec_id: str = "", vec: Optional[Sequence[float]] = None, pinned: bool = False,
                 evidence: Optional[Sequence[str]] = None, apply_interference: bool = True) -> Dict[str, Any]:
        """Store a fact. A new ACTIVE record in an occupied ``slot_id`` atomically supersedes the old one, starts
        its event clock at the current tick and applies domain interference to older records sharing an entity.
        An explicit ``rec_id`` makes the call idempotent (``duplicate=True`` when it already exists)."""
        content = (content or "").strip()
        if not content:
            raise ValueError("content is required")
        if status not in (ACTIVE, REFUTED):
            raise ValueError("status must be 'active' or 'refuted' when remembering")
        if vec is None:
            vec = self.embedder.embed(content) if self.embedder is not None else []
        with self._tx():
            return self._insert(content, slot_id=slot_id.strip(), title=title, category=category, status=status,
                                location=location, session_id=session_id, rec_id=rec_id, vec=vec or (), pinned=pinned,
                                evidence=evidence, apply_interference=apply_interference)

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

    def _active_board_rows(self, slot_id: str, sid: str, l4_slot: str = "") -> List[sqlite3.Row]:
        board_slot, rec_prefix, cand_slots = self._board_slot_keys(slot_id, sid)
        marks = ",".join("?" * len(cand_slots))
        if l4_slot:
            return self._conn.execute(
                f"SELECT rec_id, pinned FROM records WHERE status='active' AND category='session_board' AND "
                f"(((slot_id IN ({marks}) OR substr(slot_id, 1, ?) = ?) AND session_id=?) "
                f"OR (slot_id=? AND session_id=''))",
                (*cand_slots, len(rec_prefix), rec_prefix, sid, l4_slot),
            ).fetchall()
        return self._conn.execute(
            f"SELECT rec_id, pinned FROM records WHERE status='active' AND category='session_board' AND "
            f"(((slot_id IN ({marks}) OR substr(slot_id, 1, ?) = ?) AND session_id=?) "
            f"OR (slot_id IN ({marks}) AND session_id=''))",
            (*cand_slots, len(rec_prefix), rec_prefix, sid, *cand_slots),
        ).fetchall()

    def retire_board_note(self, slot_id: str, *, session_id: str = "", reason: str = "downgraded to hypothesis") -> str:
        """Retire every active L4 ``session_board`` record for ``(session_id, slot_id)`` under BEGIN IMMEDIATE."""
        slot_id = (slot_id or "").strip()
        if not slot_id:
            return "none"
        sid = (session_id or "").strip() or "_anon"
        with self._tx():
            rows = self._active_board_rows(slot_id, sid)
            if not rows:
                return "none"
            if any(int(r["pinned"] or 0) == 1 for r in rows):
                return "pinned"
            now = self._clock()
            for r in rows:
                self._mark(r["rec_id"], SUPERSEDED, None, reason, now)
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
    ) -> str:
        """Atomically mirror a session fact-board slot into L4 under BEGIN IMMEDIATE without TOCTOU or cross-session clobbering."""
        content = (text or "").strip()
        if not content:
            raise ValueError("content is required")
        slot_id = (slot_id or "").strip()
        if not slot_id:
            raise ValueError("slot_id is required")
        title = (title or "").strip()
        location = (location or "").strip()
        rec_id = (rec_id or "").strip() or f"l5_{uuid.uuid4().hex[:16]}"
        sid = (session_id or "").strip() or "_anon"
        board_slot, rec_prefix, _ = self._board_slot_keys(slot_id, sid)
        expected_status = REFUTED if refuted else ACTIVE
        vec = self.embedder.embed(content) if self.embedder is not None else []
        with self._tx():
            ex = self._conn.execute("SELECT status FROM records WHERE rec_id=?", (rec_id,)).fetchone()
            if ex is not None:
                if ex["status"] == expected_status:
                    return "exists"
                rec_id = f"{rec_id}_{uuid.uuid4().hex[:6]}"
            own_board = self._conn.execute(
                "SELECT 1 FROM records WHERE (slot_id=? OR substr(slot_id, 1, ?) = ?) "
                "AND status='active' AND category='session_board' AND session_id=? LIMIT 1",
                (board_slot, len(rec_prefix), rec_prefix, sid),
            ).fetchone()
            if self._foreign_slot_taken(slot_id, sid) or own_board:
                l4_slot = f"{rec_prefix}{rec_id}" if self._foreign_slot_taken(board_slot, sid) else board_slot
            else:
                l4_slot = slot_id
            rows = self._active_board_rows(slot_id, sid, l4_slot)
            if any(int(r["pinned"] or 0) == 1 for r in rows):
                return "pinned"
            now = self._clock()
            old_status = REFUTED if refuted else SUPERSEDED
            reason = "refuted on session board" if refuted else "replaced by newer board note"
            for r in rows:
                self._mark(r["rec_id"], old_status, rec_id, reason, now)
            self._insert(
                content,
                slot_id=l4_slot,
                title=title,
                category="session_board",
                status=REFUTED if refuted else ACTIVE,
                location=location,
                session_id=sid,
                rec_id=rec_id,
                vec=vec or (),
                evidence=evidence,
                apply_interference=False,
            )
            return "written"

    def _insert(self, content: str, *, slot_id: str, title: str, category: str, status: str, location: str,
                session_id: str, rec_id: str, vec: Sequence[float], pinned: bool = False,
                evidence: Optional[Sequence[str]] = None, apply_interference: bool = True) -> Dict[str, Any]:
        rec_id = rec_id or f"h{uuid.uuid4().hex[:12]}"
        existing = self._conn.execute("SELECT status FROM records WHERE rec_id=?", (rec_id,)).fetchone()
        if existing is not None:
            return {"rec_id": rec_id, "superseded": [], "duplicate": True, "status": existing["status"]}
        now = self._clock()
        title = (title or content.splitlines()[0])[:120].strip()
        entities = extract_entities(f"{title}\n{content}")
        superseded: List[str] = []
        if status in (ACTIVE, REFUTED) and slot_id:
            old_status = REFUTED if status == REFUTED else SUPERSEDED
            old_reason = "refuted by newer version of slot" if status == REFUTED else "replaced by newer version of slot"
            for row in self._conn.execute(
                    "SELECT rec_id FROM records WHERE slot_id=? AND status='active' "
                    "AND (category!='session_board' OR session_id='' OR session_id=?)",
                    (slot_id, session_id)).fetchall():
                self._mark(row["rec_id"], old_status, rec_id, old_reason, now)
                superseded.append(row["rec_id"])
            if status == ACTIVE and self._conn.execute("SELECT 1 FROM records WHERE slot_id=? AND status='active' LIMIT 1", (slot_id,)).fetchone():
                raise ValueError(f"slot '{slot_id}' is held by another session's board note")
        blob = _pack(vec)
        tick = self.current_tick()
        self._conn.execute(
            "INSERT INTO records (rec_id, slot_id, status, superseded_by, reason, category, title, location, text,"
            " entities_json, vec, created_at, updated_at, session_id, access_count, last_accessed_at, pinned,"
            " created_tick, last_used_tick, domain_ticks, ignored_streak, evidence_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?,0.0,0,?)",
            (rec_id, slot_id, status, None, "", category or "general", title, location.strip()[:200], content,
             json.dumps(entities, ensure_ascii=False), blob, now, now, session_id, now, 1 if pinned else 0,
             tick, tick, json.dumps(_clean_evidence(evidence), ensure_ascii=False)))
        self._conn.executemany("INSERT OR IGNORE INTO entity_edges (entity, rec_id) VALUES (?,?)",
                               [(e, rec_id) for e in entities])
        self._fts_insert(rec_id, title, content, entities)
        if status == ACTIVE:
            self._graph_add(rec_id, entities)
            if apply_interference:
                self._apply_domain_interference(rec_id, entities)
        if blob is not None:
            unpacked = _unpack(blob)
            if unpacked is not None:
                self._vecs[rec_id] = unpacked
            self._dense_index.clear()
        return {"rec_id": rec_id, "superseded": superseded, "duplicate": False, "status": status}

    def _apply_domain_interference(self, new_rec_id: str, entities: Sequence[str]) -> None:
        """Local forgetting pressure: every other unpinned ACTIVE record sharing >= 1 entity with the new one ages by
        ``domain_interference_step`` ticks. Dormant domains (no shared entity) are untouched."""
        if not entities or self.domain_interference_step <= 0:
            return
        neighbours: set = set()
        for start in range(0, len(entities), 500):
            chunk = list(entities[start:start + 500])
            marks = ",".join("?" * len(chunk))
            neighbours.update(row[0] for row in self._conn.execute(
                f"SELECT DISTINCT rec_id FROM entity_edges WHERE entity IN ({marks})", chunk))
        neighbours.discard(new_rec_id)
        ids = sorted(neighbours)
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ",".join("?" * len(chunk))
            self._conn.execute(
                f"UPDATE records SET domain_ticks = domain_ticks + ? WHERE status='active' AND pinned=0 "
                f"AND rec_id IN ({marks})", [self.domain_interference_step, *chunk])

    def _mark(self, rec_id: str, status: str, superseded_by: Optional[str], reason: str, now: float) -> None:
        self._conn.execute(
            "UPDATE records SET status=?, superseded_by=?, reason=?, updated_at=? WHERE rec_id=?",
            (status, superseded_by, reason, now, rec_id))
        self._graph_remove(rec_id)

    def supersede(self, target: str, *, status: str = SUPERSEDED, reason: str = "",
                  replacement_content: str = "", session_id: str = "") -> Dict[str, Any]:
        """Deactivate an ACTIVE record addressed by ``rec_id`` or ``slot_id`` (never deletes it).
        With ``replacement_content`` the new version is written in the same transaction and linked."""
        if status not in INACTIVE_STATUSES:
            raise ValueError("status must be 'superseded' or 'refuted'")
        target = (target or "").strip()
        replacement_text = (replacement_content or "").strip()
        # Embed outside BEGIN IMMEDIATE so an HTTP embedder never holds the SQLite write lock.
        vec = self.embedder.embed(replacement_text) if (replacement_text and self.embedder is not None) else []
        with self._tx():
            row = self._conn.execute(
                "SELECT rec_id, slot_id, title, text, category, location, pinned, evidence_json FROM records "
                "WHERE (rec_id=? OR (slot_id=? AND slot_id!='')) "
                "AND (category!='session_board' OR session_id='' OR session_id=?) AND status='active' "
                "ORDER BY (rec_id=?) DESC LIMIT 1", (target, target, session_id, target)).fetchone()
            if row is None:
                raise KeyError(f"no active record or slot '{target}'")
            result: Dict[str, Any] = {"rec_id": row["rec_id"], "status": status, "replacement": None}
            replacement_id = None
            if replacement_text:
                # Preserve explicit custom titles, but regenerate auto-derived titles from the new content
                # so the retired fact never leaks into the replacement record's title/FTS/entities.
                old_text = (row["text"] or "").strip()
                auto_title = old_text.splitlines()[0][:120].strip() if old_text else ""
                keep_title = row["title"] if (row["title"] and row["title"] != auto_title) else ""
                # Free the slot first so the unique active-slot index admits the replacement.
                self._mark(row["rec_id"], status, None, reason, self._clock())
                new = self._insert(replacement_text, slot_id=row["slot_id"], title=keep_title,
                                   category=row["category"], status=ACTIVE, location=row["location"],
                                   session_id=session_id, rec_id="", vec=vec,
                                   pinned=bool(row["pinned"]),
                                   evidence=json.loads(row["evidence_json"] or "[]"))
                replacement_id = new["rec_id"]
                result["replacement"] = replacement_id
                self._conn.execute("UPDATE records SET superseded_by=? WHERE rec_id=?", (replacement_id, row["rec_id"]))
            else:
                self._mark(row["rec_id"], status, None, reason, self._clock())
        return result

    # -- reads ---------------------------------------------------------------

    def get(self, rec_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(f"SELECT {_COLUMNS} FROM records WHERE rec_id=?", (rec_id,)).fetchone()
        return self._public(row) if row else None

    def stats(self) -> Dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS n FROM records GROUP BY status").fetchall()
        out = {ACTIVE: 0, SUPERSEDED: 0, REFUTED: 0, DECAYED: 0}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    @staticmethod
    def _public(row: sqlite3.Row) -> Dict[str, Any]:
        keys = ("rec_id", "slot_id", "status", "superseded_by", "reason", "category", "title", "location", "text",
                "created_at", "updated_at", "session_id", "access_count", "last_accessed_at", "pinned",
                "created_tick", "last_used_tick", "domain_ticks", "ignored_streak")
        out = {k: row[k] for k in keys}
        out["evidence"] = json.loads(row["evidence_json"] or "[]")
        return out

    def search(self, query: str, *, limit: int = 6, include_inactive: bool = False,
               query_vec: Optional[Sequence[float]] = None, embed_timeout: Optional[float] = None,
               reinforce: bool = False, min_score: float = 0.0,
               exclude_categories: Sequence[str] = ()) -> List[Dict[str, Any]]:
        """Hybrid recall. ``include_inactive=False`` (default) can never return superseded/refuted/decayed records.
        Active scores are weighted by memory strength. ``min_score`` drops weak hits (blind prefetch uses a high
        bar). Only a deliberate lookup passes ``reinforce=True``: injected-but-unused facts must not be rewarded."""
        if not (query or "").strip() or limit <= 0:
            return []
        q_tokens = tokenize(query)
        if query_vec is None:
            query_vec = self.embedder.embed(query, timeout=embed_timeout) if self.embedder is not None else []
        if not q_tokens and not (query_vec and any(query_vec)):
            return []
        exclude_cats = _clean_categories(exclude_categories)
        with self._lock:
            self._sync_external_changes()
            excluded_ids: Optional[Set[str]] = None
            if exclude_cats:
                marks = ",".join("?" * len(exclude_cats))
                excluded_ids = {
                    r[0] for r in self._conn.execute(f"SELECT rec_id FROM records WHERE category IN ({marks})", exclude_cats)
                }
            lexical = self._lexical(q_tokens, include_inactive, exclude_categories=exclude_cats) if q_tokens else {}
            dense = self._dense(query_vec or (), include_inactive, excluded_ids=excluded_ids)
            q_ents = {
                e for e in (set(extract_entities(query)) | set(q_tokens))
                if self._entity_has_visible(e, excluded_ids)
            }
            # In pure semantic/CJK recall (no lexical hits and no query entities), avoid self-seeding PPR from
            # dense hits so an entity-bearing weak hit cannot outrank a high-cosine entity-free exact match.
            ppr = {} if (dense and not lexical and not q_ents) else self._ppr(
                query, q_tokens, lexical, dense, excluded_ids=excluded_ids
            )
            candidates = set(lexical) | set(dense) | set(ppr)
            rows = self._fetch_candidates(candidates, include_inactive, exclude_categories=exclude_cats)
            tick = self.current_tick()
        if not rows:
            return []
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
            if row["category"] in CONFIRMED_CATEGORIES:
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
        hits.sort(key=lambda h: (-h["score"], h["rec_id"]))
        hits = hits[:limit]
        if reinforce and not include_inactive and not self.read_only:
            reinforce_ids = [h["rec_id"] for h in hits if h.get("category") != "session_board"]
            if reinforce_ids:
                self._reinforce(reinforce_ids, tick)
        return hits

    # -- event clock ------------------------------------------------------------------

    def current_tick(self) -> int:
        """Interactive turns seen so far (``meta.global_turn_tick``). The ONLY time axis of forgetting."""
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

    # -- forgetting (event-driven Ebbinghaus decay) -------------------------------------

    def compute_strength(self, rec: Any, current_tick: Optional[int] = None, *, now: Optional[float] = None) -> float:
        """Memory strength in (0, 1]: ``0.5 ** (elapsed / effective_half_life)`` with ``elapsed`` = ticks since the
        last real use + the record's domain interference. Pinned => 1.0. Durable categories fade ``durable_multiplier``x
        slower; each past use (up to 10) stretches the half-life by 50%; 3+ ignored injections in a row shrink it.
        ``now`` is accepted for signature compatibility and ignored: wall-clock time never affects strength."""
        if int(rec["pinned"] or 0) == 1:
            return 1.0
        cur = self.current_tick() if current_tick is None else int(current_tick)
        half_life = self.decay_half_life_ticks * (self.durable_multiplier if rec["category"] in DURABLE_CATEGORIES else 1.0)
        eff_half_life = half_life * (1.0 + 0.5 * min(int(rec["access_count"] or 0), _MAX_REINFORCED_ACCESSES))
        ignored = int(rec["ignored_streak"] or 0)
        if ignored >= _IGNORED_STREAK_GRACE:
            eff_half_life *= max(_IGNORED_MIN_FACTOR, 0.8 ** (ignored - (_IGNORED_STREAK_GRACE - 1)))
        elapsed = max(0.0, float(cur - int(rec["last_used_tick"] or 0)) + float(rec["domain_ticks"] or 0.0))
        return 0.5 ** (elapsed / max(1.0, eff_half_life))

    def _reinforce(self, rec_ids: List[str], tick: int) -> None:
        if not rec_ids:
            return
        try:
            with self._tx():
                self._mark_used(rec_ids, tick)
        except sqlite3.Error as exc:  # a locked DB must not fail a recall
            logger.debug("hippograph reinforcement skipped: %s", exc)

    def _mark_used(self, rec_ids: Iterable[str], tick: int) -> None:
        self._conn.executemany(
            "UPDATE records SET access_count = access_count + 1, last_used_tick = MAX(last_used_tick, ?), "
            "domain_ticks = 0.0, ignored_streak = 0, last_accessed_at = MAX(last_accessed_at, ?) "
            "WHERE rec_id = ? AND status = 'active'",
            [(tick, self._clock(), rid) for rid in rec_ids])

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
            rows = self._fetch_candidates(ids, include_inactive=False)
            used: List[str] = []
            ignored: List[str] = []
            for rec_id in ids:
                row = rows.get(rec_id)
                if row is None:
                    continue
                (used if self._was_used(row, text, words, q_words, q_ents) else ignored).append(rec_id)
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
                  query_words: Optional[set] = None, query_ents: Optional[set] = None) -> bool:
        q_words = query_words or set()
        q_ents = query_ents or set()
        slot = (row["slot_id"] or "").lower()
        if slot and slot not in q_words and cls._contains_token(text, slot):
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
        """Newest still-strong (>= 0.25) ACTIVE records for the Start-of-Session push; ``max_chars`` caps the
        total text so the push stays a few lines."""
        if limit <= 0 or max_chars <= 0:
            return []
        exclude_cats = _clean_categories(exclude_categories)
        cat_clause = f" AND category NOT IN ({','.join('?' * len(exclude_cats))})" if exclude_cats else ""
        with self._lock:
            tick = self.current_tick()
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM records WHERE status='active'{cat_clause} "
                f"ORDER BY created_tick DESC, rowid DESC LIMIT ?",
                (*exclude_cats, max(50, limit * 10)),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        budget = max_chars
        for row in rows:
            strength = self.compute_strength(row, tick)
            if strength < HIGHLIGHT_MIN_STRENGTH:
                continue
            text = " ".join(row["text"].split())[:min(_HIGHLIGHT_ITEM_CHARS, budget)]
            out.append({**self._public(row), "text": text, "strength": round(strength, 4)})
            budget -= len(text)
            if len(out) >= limit or budget <= 0:
                break
        return out

    def _fetch_candidates(
        self,
        rec_ids: Iterable[str],
        include_inactive: bool,
        exclude_categories: Sequence[str] = (),
    ) -> Dict[str, sqlite3.Row]:
        """THE status gate: every signal funnels through here, so inactive records cannot leak."""
        ids = list(rec_ids)
        exclude_cats = _clean_categories(exclude_categories)
        cat_clause = f" AND category NOT IN ({','.join('?' * len(exclude_cats))})" if exclude_cats else ""
        out: Dict[str, sqlite3.Row] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ",".join("?" * len(chunk))
            gate = "" if include_inactive else " AND status='active'"
            for row in self._conn.execute(
                f"SELECT {_COLUMNS} FROM records WHERE rec_id IN ({marks}){gate}{cat_clause}",
                (*chunk, *exclude_cats),
            ):
                out[row["rec_id"]] = row
        return out

    # lexical (BM25) ---------------------------------------------------------

    def _lexical(
        self,
        q_tokens: List[str],
        include_inactive: bool,
        n: int = 100,
        exclude_categories: Sequence[str] = (),
    ) -> Dict[str, float]:
        if self.fts_enabled:
            try:
                return self._lexical_fts(q_tokens, include_inactive, n, exclude_categories=exclude_categories)
            except sqlite3.OperationalError as exc:
                logger.debug("hippograph FTS query failed (%s); Python BM25 fallback", exc)
        return self._lexical_python(q_tokens, include_inactive, n, exclude_categories=exclude_categories)

    def _lexical_fts(
        self,
        q_tokens: List[str],
        include_inactive: bool,
        n: int,
        exclude_categories: Sequence[str] = (),
    ) -> Dict[str, float]:
        gate = "" if include_inactive else " AND r.status='active'"
        exclude_cats = _clean_categories(exclude_categories)
        cat_clause = f" AND r.category NOT IN ({','.join('?' * len(exclude_cats))})" if exclude_cats else ""
        rows = self._conn.execute(
            "SELECT f.rec_id AS rec_id, bm25(records_fts, 0.0, 2.0, 1.0, 1.5) AS s FROM records_fts f "
            f"JOIN records r ON r.rec_id = f.rec_id WHERE records_fts MATCH ?{gate}{cat_clause} ORDER BY s LIMIT ?",
            (_fts_query(q_tokens), *exclude_cats, n),
        ).fetchall()
        return self._normalise({r["rec_id"]: -float(r["s"]) for r in rows})

    def _lexical_python(
        self,
        q_tokens: List[str],
        include_inactive: bool,
        n: int,
        exclude_categories: Sequence[str] = (),
    ) -> Dict[str, float]:
        clauses: List[str] = []
        params: List[Any] = []
        if not include_inactive:
            clauses.append("status='active'")
        exclude_cats = _clean_categories(exclude_categories)
        if exclude_cats:
            clauses.append(f"category NOT IN ({','.join('?' * len(exclude_cats))})")
            params.extend(exclude_cats)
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
        include_inactive: bool,
        n: int = 50,
        excluded_ids: Optional[Set[str]] = None,
    ) -> Dict[str, float]:
        """Cosine of unit vectors (the embedder normalises). Zero/absent query vector => no dense signal."""
        if not query_vec or not any(query_vec):
            return {}
        self._ensure_vecs()
        dim = len(query_vec)
        if dim not in self._dense_index:
            ids = [rid for rid, v in self._vecs.items() if len(v) == dim]
            self._dense_index[dim] = (ids, np.asarray([self._vecs[i] for i in ids], dtype=np.float32)
                                      if np is not None and ids else None)
        ids, matrix = self._dense_index[dim]
        if not ids:
            return {}
        if matrix is not None and np is not None:
            sims = matrix @ np.asarray(query_vec, dtype=np.float32)
            pairs = zip(ids, (float(x) for x in sims))
        else:
            pairs = ((rid, sum(a * b for a, b in zip(self._vecs[rid], query_vec))) for rid in ids)
        floor = self.dense_min_cosine
        excl = excluded_ids or ()
        active_ids: Optional[Set[str]] = None
        if not include_inactive:
            active_ids = {r[0] for r in self._conn.execute("SELECT rec_id FROM records WHERE status='active'")}
        kept = sorted(
            (
                (rid, s)
                for rid, s in pairs
                if s >= floor and rid not in excl and (active_ids is None or rid in active_ids)
            ),
            key=lambda kv: -kv[1],
        )[:n]
        return {rid: min(1.0, s) for rid, s in kept}

    # entity graph PPR ---------------------------------------------------------

    def _entity_has_visible(self, ent: str, excluded_ids: Optional[Set[str]]) -> bool:
        recs = self._ent_recs.get(ent)
        if not recs:
            return False
        if not excluded_ids:
            return True
        return any(r not in excluded_ids for r in recs)

    def _visible_entity_neighbours(self, ent: str, excluded_ids: Optional[Set[str]]) -> List[str]:
        recs = sorted(self._ent_recs.get(ent, ()))
        if excluded_ids:
            recs = [r for r in recs if r not in excluded_ids]
        return [f"R:{r}" for r in recs[:_PPR_HUB_FANOUT]]

    def _ppr(
        self,
        query: str,
        q_tokens: List[str],
        lexical: Dict[str, float],
        dense: Dict[str, float],
        excluded_ids: Optional[Set[str]] = None,
    ) -> Dict[str, float]:
        """HippoRAG-2 style Personalized PageRank (damping 0.85) over the bipartite record<->entity graph of
        ACTIVE records, restricted to the neighbourhood of the seeds to stay in single-digit milliseconds."""
        if not self._ent_recs:
            return {}
        excl = excluded_ids or ()
        seeds: Dict[str, float] = {}
        for ent in set(extract_entities(query)) | {t for t in q_tokens if t in self._ent_recs}:
            recs = self._ent_recs.get(ent)
            if not recs:
                continue
            deg = sum(1 for r in recs if r not in excl) if excl else len(recs)
            if not deg:
                continue
            seeds[f"E:{ent}"] = 1.0 / math.sqrt(deg)
        anchors = sorted({**lexical, **dense}.items(), key=lambda kv: -kv[1])[:5]
        for rank, (rec_id, _) in enumerate(anchors):
            if rec_id in self._rec_ents and rec_id not in excl:
                seeds[f"R:{rec_id}"] = seeds.get(f"R:{rec_id}", 0.0) + 0.25 / (rank + 1)
        if not seeds:
            return {}
        total = sum(seeds.values())
        seeds = {k: v / total for k, v in seeds.items()}

        adjacency = self._local_subgraph(seeds, excluded_ids=excluded_ids)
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
        scores = {n[2:]: s for n, s in rank_vec.items() if n.startswith("R:") and n[2:] not in excl}
        scores = self._normalise(dict(sorted(scores.items(), key=lambda kv: -kv[1])[:50]))
        return {k: v for k, v in scores.items() if v >= 0.05}

    def _local_subgraph(
        self,
        seeds: Dict[str, float],
        excluded_ids: Optional[Set[str]] = None,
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
                    neighbours = self._visible_entity_neighbours(node[2:], excluded_ids)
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
