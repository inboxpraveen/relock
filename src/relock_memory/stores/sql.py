"""SQL ledger shared by the SQLite and Postgres stores.

Tables (all prefixed ``relock_``):

* ``items``        - one row per memory item, pointing at its current version
* ``versions``     - every version ever written; a partial unique index keeps
                     exactly one ``active`` version per item
* ``episodes``     - reconsolidation windows (open -> closed)
* ``retrievals``   - the retrieval trace: which item versions were reactivated
* ``expectations`` - structured predictions made before acting
* ``errors``       - prediction errors with their admission status and weight
* ``events``       - an append-only audit log of every gate decision
"""

from __future__ import annotations

import logging
import os
import threading
import weakref
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from sys import intern
from typing import Any

from .._util import clean_text, dumps, loads, new_id, now, ts
from ..types import Clause, ConflictError, Item, NotFoundError, StoreError

log = logging.getLogger("relock_memory")

SCHEMA_VERSION = 2
"""v2 adds ``relock_items.rev``: the revision that last changed the item, so caches refresh
only what changed. A v1 database is migrated in place when it is opened."""

_DDL = """
CREATE TABLE IF NOT EXISTS relock_meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS relock_items (
    id TEXT PRIMARY KEY,
    key TEXT UNIQUE,
    current_version INTEGER NOT NULL,
    archived {bool} NOT NULL DEFAULT {false},
    created_at {ts} NOT NULL,
    updated_at {ts} NOT NULL,
    rev INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS relock_versions (
    item_id TEXT NOT NULL REFERENCES relock_items(id),
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    title TEXT NOT NULL,
    kind TEXT NOT NULL,
    clauses {json} NOT NULL,
    clause_seq INTEGER NOT NULL,
    tags {json} NOT NULL,
    tools {json} NOT NULL,
    meta {json} NOT NULL,
    alpha {real} NOT NULL,
    beta {real} NOT NULL,
    confirmations INTEGER NOT NULL DEFAULT 0,
    failures INTEGER NOT NULL DEFAULT 0,
    parent_version INTEGER,
    superseded_by INTEGER,
    change_kind TEXT NOT NULL,
    delta {json},
    reason TEXT,
    episode_id TEXT,
    evidence {json} NOT NULL,
    author TEXT,
    created_at {ts} NOT NULL,
    PRIMARY KEY (item_id, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS relock_versions_one_active
    ON relock_versions (item_id) WHERE status = 'active';
CREATE TABLE IF NOT EXISTS relock_episodes (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    status TEXT NOT NULL,
    meta {json} NOT NULL,
    started_at {ts} NOT NULL,
    ended_at {ts}
);
CREATE TABLE IF NOT EXISTS relock_retrievals (
    id TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL REFERENCES relock_episodes(id),
    item_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    query TEXT NOT NULL,
    rank INTEGER NOT NULL,
    score {real} NOT NULL,
    at {ts} NOT NULL
);
CREATE INDEX IF NOT EXISTS relock_retrievals_episode ON relock_retrievals (episode_id);
CREATE TABLE IF NOT EXISTS relock_expectations (
    id TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL REFERENCES relock_episodes(id),
    item_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    statement TEXT NOT NULL,
    clause_ids {json} NOT NULL,
    tool TEXT,
    check_spec TEXT,
    auto {bool} NOT NULL DEFAULT {false},
    status TEXT NOT NULL,
    matched {bool},
    outcome {json},
    signal {json},
    created_at {ts} NOT NULL,
    resolved_at {ts}
);
CREATE INDEX IF NOT EXISTS relock_expectations_episode ON relock_expectations (episode_id);
CREATE TABLE IF NOT EXISTS relock_errors (
    id TEXT PRIMARY KEY,
    expectation_id TEXT NOT NULL REFERENCES relock_expectations(id),
    episode_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    source TEXT NOT NULL,
    error_class TEXT NOT NULL,
    weight {real} NOT NULL,
    authoritative {bool} NOT NULL DEFAULT {false},
    diff {json} NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    resolved_ref TEXT,
    created_at {ts} NOT NULL
);
CREATE TABLE IF NOT EXISTS relock_events (
    id TEXT PRIMARY KEY,
    at {ts} NOT NULL,
    type TEXT NOT NULL,
    episode_id TEXT,
    item_id TEXT,
    version INTEGER,
    data {json} NOT NULL
);
CREATE INDEX IF NOT EXISTS relock_events_item ON relock_events (item_id, at);
CREATE INDEX IF NOT EXISTS relock_events_episode ON relock_events (episode_id, at);
CREATE INDEX IF NOT EXISTS relock_events_at ON relock_events (at);
CREATE INDEX IF NOT EXISTS relock_events_type ON relock_events (type, at);
CREATE INDEX IF NOT EXISTS relock_episodes_started ON relock_episodes (started_at);
CREATE INDEX IF NOT EXISTS relock_errors_episode ON relock_errors (episode_id);
CREATE INDEX IF NOT EXISTS relock_errors_expectation ON relock_errors (expectation_id);
CREATE INDEX IF NOT EXISTS relock_versions_episode ON relock_versions (episode_id);
"""

# Created after migrations, since they index columns a v1 database lacks.
_DDL_LATE = """
CREATE INDEX IF NOT EXISTS relock_items_rev ON relock_items (rev);
CREATE INDEX IF NOT EXISTS relock_items_updated ON relock_items (updated_at);
"""

INDEX_SET = 1
"""Which set of indexes the database has, recorded apart from the schema version: older relock
versions refuse a newer schema but work with any indexes, so replicas can be upgraded one by one."""

# Reading an item's evidence must not slow down as failures without a known fix pile up. Queries
# repeat the WHERE of the partial indexes literally, so that both databases can use them.
_DECLINED = "type IN ('declined', 'invalid_edit', 'rewriter_error')"
_DDL_INDEXES = f"""
CREATE INDEX IF NOT EXISTS relock_errors_recent ON relock_errors (item_id, version, status, created_at, id);
CREATE INDEX IF NOT EXISTS relock_errors_reviewed ON relock_errors (item_id, version, status, resolved_ref)
    WHERE status = 'pending' AND resolved_ref IS NOT NULL;
CREATE INDEX IF NOT EXISTS relock_errors_authoritative ON relock_errors (item_id, version, status, created_at)
    WHERE status = 'pending' AND authoritative;
CREATE INDEX IF NOT EXISTS relock_events_declined ON relock_events (item_id, version, at) WHERE {_DECLINED};
DROP INDEX IF EXISTS relock_errors_item;
"""

_VERSION_COLS = (
    "item_id, version, status, title, kind, clauses, clause_seq, tags, tools, meta, alpha, beta, "
    "confirmations, failures, parent_version, superseded_by, change_kind, delta, reason, episode_id, "
    "evidence, author, created_at"
)

_INSERT_EVENT = ("INSERT INTO relock_events (id, at, type, episode_id, item_id, version, data) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?)")


def _chunks(seq: Sequence[str], n: int) -> Iterator[list[str]]:
    for i in range(0, len(seq), n):
        yield list(seq[i:i + n])


_STORES: weakref.WeakSet[SQLStore] = weakref.WeakSet()
_INHERITED: list[Any] = []  # the parent's connections, kept so that the child never closes them


def _stores_after_fork() -> None:
    for store in list(_STORES):
        store._after_fork()


if hasattr(os, "register_at_fork"):  # pre-fork servers (gunicorn --preload), multiprocessing "fork"
    os.register_at_fork(after_in_child=_stores_after_fork)


class SQLStore:
    """Dialect-neutral implementation. Subclasses provide a connection and type names.

    The base class shares one connection behind a lock (SQLite: an in-memory database
    exists only on its connection). :class:`~relock_memory.stores.postgres.PostgresStore`
    overrides :meth:`_acquire` / :meth:`_release` with a connection pool.
    """

    placeholder = "?"
    for_update = ""
    """Suffix that locks selected rows until commit (SQLite write transactions are exclusive already)."""
    skip_locked = ""
    """Suffix that locks selected rows, leaving out any that another transaction holds."""
    types: dict[str, str] = {"bool": "INTEGER", "false": "0", "ts": "TEXT", "json": "TEXT", "real": "REAL"}
    driver_errors: tuple[type[BaseException], ...] = ()
    """The driver's exceptions; they are re-raised as :class:`StoreError` (cause chained)."""
    integrity_errors: tuple[type[BaseException], ...] = ()
    """Unique-key violations; re-raised as :class:`ConflictError` (a concurrent writer won).
    Other constraint failures (a missing referenced row, say) are a :class:`StoreError`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conn: Any = None
        _STORES.add(self)

    # ------------------------------------------------------------------ plumbing
    def _connect(self) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def _open_connection(self) -> Any:
        try:
            return self._connect()
        except Exception as e:
            if isinstance(e, (*self.driver_errors, OSError)):
                raise StoreError(f"{self!r}: cannot connect: {type(e).__name__}: {e}") from e
            raise

    def _acquire(self) -> Any:
        self._lock.acquire()
        try:
            if self._conn is None:
                self._conn = self._open_connection()
            return self._conn
        except BaseException:
            self._lock.release()
            raise

    def _acquire_read(self, long: bool) -> Any:
        """A connection for a read-only transaction (dialect hook); the shared one by default.
        ``long``: it may read much of a table, so it must not keep writers waiting."""
        return self._acquire()

    def _after_fork(self) -> None:
        """Make the store usable in a forked child. Connections can't be shared with the parent:
        both would speak on one socket, or break SQLite's file locks. They are set aside without
        closing them, which would end the parent's session too, and the child opens its own."""
        self._lock = threading.RLock()
        if self._conn is not None:
            _INHERITED.append(self._conn)
            self._conn = None

    def _release(self, conn: Any, *, broken: bool) -> None:
        try:
            if broken:
                self._discard(conn)
                if self._conn is conn:
                    self._conn = None
        finally:
            self._lock.release()

    @staticmethod
    def _discard(conn: Any) -> None:
        try:
            conn.close()
        except Exception:  # already dead
            pass

    def _is_disconnect(self, exc: BaseException, conn: Any) -> bool:
        """Whether ``exc`` means the connection itself is unusable (dialect hook)."""
        return False

    def _translate(self, exc: Exception, broken: bool) -> None:
        """Re-raise a driver exception as a relock error; return to re-raise it unchanged."""
        if isinstance(exc, self.integrity_errors) and self._is_conflict(exc):
            raise ConflictError(f"{self!r}: a concurrent write won: {type(exc).__name__}: {exc}") from exc
        if isinstance(exc, self.driver_errors):
            if broken:
                log.warning("relock store %r lost its database connection (%s: %s); it was discarded and "
                            "the next call reconnects", self, type(exc).__name__, exc)
                raise StoreError(f"{self!r}: database connection lost ({type(exc).__name__}: {exc}). "
                                 "The connection was discarded and the next call reconnects. A write that "
                                 "failed while committing may or may not have been applied.") from exc
            raise StoreError(f"{self!r}: {type(exc).__name__}: {exc}") from exc

    def _is_conflict(self, exc: BaseException) -> bool:
        """Whether an integrity error is a unique-key clash (dialect hook)."""
        return True

    def _sql(self, sql: str) -> str:
        return sql if self.placeholder == "?" else sql.replace("?", self.placeholder)

    @contextmanager
    def _tx(self, write: bool = True, *, long: bool = False) -> Iterator[Any]:
        """One transaction on one connection. Store methods never nest transactions."""
        conn = self._acquire() if write else self._acquire_read(long)
        broken = False
        cur = None
        try:
            cur = conn.cursor()
            self._begin(cur, write)
            yield cur
            conn.commit()
        except BaseException as e:
            broken = self._is_disconnect(e, conn)
            if not broken:
                try:
                    conn.rollback()
                except Exception:
                    broken = True
            if isinstance(e, Exception):
                self._translate(e, broken)
            raise
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            self._release(conn, broken=broken)

    def _begin(self, cur: Any, write: bool) -> None:
        """Hook for dialects that need an explicit BEGIN."""

    def _init_lock(self, cur: Any) -> None:
        """Hook: serialise schema creation when several processes start at once."""

    def _has_column(self, cur: Any, table: str, column: str) -> bool:
        cur.execute(f"PRAGMA table_info({table})")
        return any(r[1] == column for r in cur.fetchall())

    def _exec(self, cur: Any, sql: str, params: Sequence[Any] = ()) -> Any:
        cur.execute(self._sql(sql), self._params(params))
        return cur

    def _exec_many(self, cur: Any, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        if rows:
            cur.executemany(self._sql(sql), [self._params(r) for r in rows])

    @staticmethod
    def _params(params: Sequence[Any]) -> tuple[Any, ...]:
        # Text that the database can't store (NUL, lone surrogates) is replaced, never fatal:
        # it arrives in tool errors and user content.
        return tuple(clean_text(p) if isinstance(p, str) else p for p in params)

    def _rows(self, cur: Any) -> list[dict[str, Any]]:
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def _table_exists(self, cur: Any, table: str) -> bool:
        self._exec(cur, "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,))
        return cur.fetchone() is not None

    def _schema_version(self, cur: Any) -> int | None:
        if not self._table_exists(cur, "relock_meta"):
            return None
        self._exec(cur, "SELECT v FROM relock_meta WHERE k = 'schema_version'")
        row = cur.fetchone()
        return None if row is None else int(row[0])

    def init(self) -> None:
        """Create or upgrade the schema. A database that is already current is left untouched,
        so replicas restarting under traffic take no table locks."""
        with self._tx() as cur:
            self._init_lock(cur)
            version = self._schema_version(cur)
            if version == SCHEMA_VERSION:
                self._create_indexes(cur)
                return
            if version is not None and version > SCHEMA_VERSION:
                raise StoreError(f"{self!r}: the database uses relock schema v{version}, newer than this "
                                 f"relock-memory supports (v{SCHEMA_VERSION}). Upgrade relock-memory.")
            for stmt in (s.strip() for s in _DDL.format(**self.types).split(";")):
                if stmt:
                    cur.execute(stmt)
            if version is None:
                self._exec(cur, "INSERT INTO relock_meta (k, v) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
                self._exec(cur, "INSERT INTO relock_meta (k, v) VALUES ('revision', '0')")
            else:
                self._migrate(cur, version)
            for stmt in (s.strip() for s in _DDL_LATE.split(";")):
                if stmt:
                    cur.execute(stmt)
            self._create_indexes(cur)

    def _create_indexes(self, cur: Any) -> None:
        self._exec(cur, "SELECT v FROM relock_meta WHERE k = 'indexes'")
        row = cur.fetchone()
        if row is not None and int(row[0]) >= INDEX_SET:
            return
        for stmt in (s.strip() for s in _DDL_INDEXES.split(";")):
            if stmt:
                cur.execute(stmt)
        if row is None:
            self._exec(cur, "INSERT INTO relock_meta (k, v) VALUES ('indexes', ?)", (str(INDEX_SET),))
        else:
            self._exec(cur, "UPDATE relock_meta SET v = ? WHERE k = 'indexes'", (str(INDEX_SET),))

    def _migrate(self, cur: Any, from_version: int) -> None:
        if from_version < 2 and not self._has_column(cur, "relock_items", "rev"):
            cur.execute("ALTER TABLE relock_items ADD COLUMN rev INTEGER NOT NULL DEFAULT 0")
        self._exec(cur, "UPDATE relock_meta SET v = ? WHERE k = 'schema_version'", (str(SCHEMA_VERSION),))
        log.info("relock store %r migrated from schema v%d to v%d", self, from_version, SCHEMA_VERSION)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _bump(self, cur: Any, *item_ids: str) -> None:
        """Advance the content revision and stamp it on the changed items (same transaction).

        Bumps serialise on the meta row, so revisions become visible in order: a reader that
        sees revision R also sees every change stamped R or lower.
        """
        self._exec(cur, "UPDATE relock_meta SET v = CAST(CAST(v AS INTEGER) + 1 AS TEXT) WHERE k = 'revision'")
        self._exec(cur, "SELECT v FROM relock_meta WHERE k = 'revision'")
        rev = int(cur.fetchone()[0])
        for chunk in _chunks(item_ids, 500):
            self._exec(cur, f"UPDATE relock_items SET rev = ? WHERE id IN ({', '.join('?' * len(chunk))})", (rev, *chunk))

    def revision(self) -> int:
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT v FROM relock_meta WHERE k = 'revision'")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    # ------------------------------------------------------------------ items
    def _item_from(self, row: dict[str, Any]) -> Item:
        return Item(
            id=row["item_id"],
            version=int(row["version"]),
            title=row["title"],
            # A process may hold many thousands of items: values that repeat share one string.
            clauses=tuple(Clause(intern(c["id"]), c["text"]) for c in loads(row["clauses"])),
            key=row.get("key"),
            kind=intern(row["kind"]),
            tags=tuple(map(intern, loads(row["tags"]))),
            tools=tuple(map(intern, loads(row["tools"]))),
            meta=loads(row["meta"]) or {},
            status=intern(row["status"]),
            alpha=float(row["alpha"]),
            beta=float(row["beta"]),
            confirmations=int(row["confirmations"]),
            failures=int(row["failures"]),
            parent_version=row["parent_version"],
            superseded_by=row["superseded_by"],
            change_kind=intern(row["change_kind"]),
            delta=loads(row["delta"]),
            reason=row["reason"],
            episode_id=row["episode_id"],
            evidence=tuple(loads(row["evidence"]) or ()),
            author=intern(row["author"]) if row["author"] else row["author"],
            clause_seq=int(row["clause_seq"]),
            created_at=ts(row["created_at"]) or "",
            archived=bool(row.get("archived", False)),
        )

    def _version_params(self, item: Item) -> tuple[Any, ...]:
        return (
            item.id, item.version, item.status, item.title, item.kind,
            dumps([c.to_dict() for c in item.clauses]), item.clause_seq, dumps(list(item.tags)),
            dumps(list(item.tools)), dumps(item.meta), item.alpha, item.beta, item.confirmations,
            item.failures, item.parent_version, item.superseded_by, item.change_kind,
            dumps(item.delta) if item.delta is not None else None, item.reason, item.episode_id,
            dumps(list(item.evidence)), item.author, item.created_at or now(),
        )

    def create_item(self, item: Item, *, event: dict[str, Any] | None = None) -> Item:
        self.create_items([item], events=[event] if event is not None else [])
        return item

    def create_items(self, items: Sequence[Item], *, events: Sequence[dict[str, Any]] = ()) -> None:
        """Create several items with their events in one transaction: all of them, or none."""
        with self._tx() as cur:
            taken = self._existing_keys(cur, [i.key for i in items if i.key is not None])
            if taken:
                raise ConflictError(f"an item with key {min(taken)!r} already exists")
            # Version rows reference the item's; all get the revision this transaction makes.
            times = [i.created_at or now() for i in items]
            self._exec_many(cur, "INSERT INTO relock_items (id, key, current_version, archived, created_at, "
                                 "updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                            [(i.id, i.key, i.version, False, t, t) for i, t in zip(items, times)])
            self._exec_many(cur, f"INSERT INTO relock_versions ({_VERSION_COLS}) VALUES ({', '.join('?' * 23)})",
                            [self._version_params(i) for i in items])
            self._bump(cur, *(i.id for i in items))
            self._insert_events(cur, events)

    def existing_keys(self, keys: Sequence[str]) -> set[str]:
        """Which of these keys an item (archived or not) already has."""
        with self._tx(write=False) as cur:
            return self._existing_keys(cur, keys)

    def _existing_keys(self, cur: Any, keys: Sequence[str]) -> set[str]:
        found: set[str] = set()
        for chunk in _chunks(keys, 500):
            self._exec(cur, f"SELECT key FROM relock_items WHERE key IN ({', '.join('?' * len(chunk))})", chunk)
            found.update(r[0] for r in cur.fetchall())
        return found

    def get_many(self, refs: Sequence[str]) -> list[Item]:
        """The current version of each item, in the order given."""
        by_ref: dict[str, Item] = {}
        with self._tx(write=False) as cur:
            for chunk in _chunks(list(dict.fromkeys(refs)), 400):
                marks = ", ".join("?" * len(chunk))
                self._exec(cur, self._select_versions(f"v.version = i.current_version AND (i.id IN ({marks}) "
                                                      f"OR i.key IN ({marks}))"), (*chunk, *chunk))
                found = [self._item_from(r) for r in self._rows(cur)]
                by_ref.update((i.key, i) for i in found if i.key is not None and i.key not in by_ref)
                by_ref.update((i.id, i) for i in found)  # an id wins over a key that equals it
        missing = [r for r in refs if r not in by_ref]
        if missing:
            raise NotFoundError(f"no memory item {missing[0]!r}")
        return [by_ref[r] for r in refs]

    def _select_versions(self, where: str) -> str:
        return (f"SELECT v.*, i.key AS key, i.archived AS archived FROM relock_versions v "
                f"JOIN relock_items i ON i.id = v.item_id WHERE {where}")

    def resolve(self, ref: str) -> str:
        """Map an id or key to an item id."""
        with self._tx(write=False) as cur:
            return self._resolve(cur, ref)

    def _resolve(self, cur: Any, ref: str) -> str:
        # An id wins over a key that happens to equal it.
        self._exec(cur, "SELECT id FROM relock_items WHERE id = ? OR key = ? "
                        "ORDER BY CASE WHEN id = ? THEN 0 ELSE 1 END LIMIT 1", (ref, ref, ref))
        row = cur.fetchone()
        if row is None:
            raise NotFoundError(f"no memory item {ref!r}")
        return row[0]

    def get(self, ref: str, version: int | None = None) -> Item:
        with self._tx(write=False) as cur:
            item_id = self._resolve(cur, ref)
            if version is None:
                self._exec(cur, self._select_versions("v.item_id = ? AND v.version = i.current_version"), (item_id,))
            else:
                self._exec(cur, self._select_versions("v.item_id = ? AND v.version = ?"), (item_id, version))
            rows = self._rows(cur)
        if not rows:
            raise NotFoundError(f"{ref!r} has no version {version}")
        return self._item_from(rows[0])

    def active(self, include_archived: bool = False) -> list[Item]:
        where = "v.status = 'active'" + ("" if include_archived else " AND i.archived = ?")
        params: tuple[Any, ...] = () if include_archived else (False,)
        with self._tx(write=False, long=True) as cur:
            self._exec(cur, self._select_versions(where) + " ORDER BY v.item_id", params)
            return [self._item_from(r) for r in self._rows(cur)]

    def changed_since(self, revision: int, updated_since: str,
                      known: Mapping[str, int] | None = None) -> list[Item]:
        """Current versions of items changed after ``revision`` (or updated since ``updated_since``).

        Archived items are included (``archived=True``) so caches can drop them.

        Writers from relock < 0.3 advance the revision without stamping it on the item, so their
        changes are found by time. That search runs only when a revision has no item stamped
        with it. ``known`` maps the caller's unarchived items to their versions: items found by
        time alone are read in full only if they differ from it.
        """
        known = known or {}
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT v FROM relock_meta WHERE k = 'revision'")
            latest = int(cur.fetchone()[0])
            self._exec(cur, "SELECT COUNT(DISTINCT rev) FROM relock_items WHERE rev > ? AND rev <= ?",
                       (revision, latest))  # bounded: on Postgres a newer change can commit in between
            if int(cur.fetchone()[0]) == latest - revision:
                self._exec(cur, "SELECT id, current_version, archived, rev FROM relock_items WHERE rev > ?", (revision,))
            else:
                self._exec(cur, "SELECT id, current_version, archived, rev FROM relock_items "
                                "WHERE rev > ? OR updated_at >= ?", (revision, updated_since))
            ids = [r[0] for r in cur.fetchall()
                   if int(r[3]) > revision or known.get(r[0]) != (None if r[2] else int(r[1]))]
            items = []
            for chunk in _chunks(ids, 500):
                self._exec(cur, self._select_versions("v.version = i.current_version AND i.id IN "
                                                      f"({', '.join('?' * len(chunk))})"), chunk)
                items.extend(self._item_from(r) for r in self._rows(cur))
            return items

    def history(self, ref: str) -> list[Item]:
        with self._tx(write=False, long=True) as cur:
            item_id = self._resolve(cur, ref)
            self._exec(cur, self._select_versions("v.item_id = ?") + " ORDER BY v.version", (item_id,))
            return [self._item_from(r) for r in self._rows(cur)]

    def commit_version(self, new: Item, *, expected_current: int, stale_reason: str,
                       event: dict[str, Any] | None = None, review_id: str | None = None,
                       explained: Sequence[str] = ()) -> Item:
        """Atomically supersede ``expected_current`` with ``new`` (compare-and-swap).

        Pending errors against the superseded version are marked ``stale`` unless
        they were consumed as evidence for this rewrite. Evidence reserved for a
        review can only be consumed by that exact approval. ``explained`` names other items'
        expectations about the same tool calls: their pending errors are cancelled, since this
        rewrite accounts for the failure.
        """
        with self._tx() as cur:
            self._commit_version(cur, new, expected_current, stale_reason, review_id)
            why = f"explained by the rewrite of {new.ref} to v{new.version}"
            for chunk in _chunks(explained, 500):
                # Rows a concurrent rewrite of that item holds are skipped: waiting could deadlock.
                self._exec(cur, "UPDATE relock_errors SET status = 'cancelled', reason = ? WHERE id IN (SELECT id "
                                f"FROM relock_errors WHERE expectation_id IN ({', '.join('?' * len(chunk))}) "
                                f"AND status = 'pending' AND resolved_ref IS NULL{self.skip_locked})", (why, *chunk))
            self._bump(cur, new.id)
            if event is not None:
                self._insert_event(cur, event)
        return new

    def commit_versions(self, changes: Sequence[tuple[Item, int, str]], *, events: Sequence[dict[str, Any]]) -> None:
        """Commit several ``(new version, expected current version, stale reason)`` in one
        transaction. If any item changed meanwhile, nothing is written."""
        with self._tx() as cur:
            for new, expected, why in sorted(changes, key=lambda c: c[0].id):  # one lock order: no deadlocks
                self._commit_version(cur, new, expected, why, None)
            self._bump(cur, *(new.id for new, _, _ in changes))
            self._insert_events(cur, events)

    def _commit_version(self, cur: Any, new: Item, expected_current: int, stale_reason: str,
                        review_id: str | None) -> None:
        self._exec(cur, "UPDATE relock_items SET current_version = ?, updated_at = ? "
                        "WHERE id = ? AND current_version = ? AND archived = ?",
                   (new.version, now(), new.id, expected_current,
                    False if new.change_kind == "reconsolidate" else new.archived))
        if cur.rowcount != 1:
            raise ConflictError(f"{new.id} is no longer at version {expected_current} or its archive state changed")
        if new.change_kind == "reconsolidate" and review_id is None:
            # A review can arrive while an automatic rewriter is running.
            self._require_no_review(cur, new.id, expected_current)
        self._exec(cur, "UPDATE relock_versions SET status = 'superseded', superseded_by = ? "
                        "WHERE item_id = ? AND version = ?", (new.version, new.id, expected_current))
        self._exec(cur, f"INSERT INTO relock_versions ({_VERSION_COLS}) VALUES ({', '.join('?' * 23)})",
                   self._version_params(new))
        if new.evidence:
            self._transition_evidence(cur, new.id, expected_current, new.evidence, review_id,
                                      "consumed", f"v{new.version}")
        self._exec(cur, "UPDATE relock_errors SET status = 'stale', reason = ? "
                        "WHERE item_id = ? AND version = ? AND status = 'pending'",
                   (stale_reason, new.id, expected_current))

    def counters(self, refs: Sequence[tuple[str, int]]) -> dict[tuple[str, int], dict[str, Any]]:
        """Current confidence counters for a few ``(item_id, version)`` pairs."""
        if not refs:
            return {}
        rows = []
        with self._tx(write=False) as cur:
            # Large HTTP pages can exceed SQLite's expression depth and parameter limits.
            for offset in range(0, len(refs), 400):
                chunk = refs[offset:offset + 400]
                cond = " OR ".join(["(item_id = ? AND version = ?)"] * len(chunk))
                self._exec(cur, f"SELECT item_id, version, alpha, beta, confirmations, failures "
                                f"FROM relock_versions WHERE {cond}", [x for ref in chunk for x in ref])
                rows.extend(cur.fetchall())
        return {(r[0], int(r[1])): {"alpha": float(r[2]), "beta": float(r[3]), "confirmations": int(r[4]),
                                    "failures": int(r[5])} for r in rows}

    def next_version_number(self, item_id: str) -> int:
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT MAX(version) FROM relock_versions WHERE item_id = ?", (item_id,))
            row = cur.fetchone()
            return int(row[0] or 0) + 1

    def bump_confidence(self, item_id: str, version: int, *, d_alpha: float = 0.0, d_beta: float = 0.0,
                        d_confirm: int = 0, d_fail: int = 0) -> None:
        with self._tx() as cur:
            self._bump_confidence(cur, item_id, version, d_alpha, d_beta, d_confirm, d_fail)

    def _bump_confidence(self, cur: Any, item_id: str, version: int, d_alpha: float, d_beta: float,
                         d_confirm: int, d_fail: int) -> None:
        self._exec(cur, "UPDATE relock_versions SET alpha = alpha + ?, beta = beta + ?, "
                        "confirmations = confirmations + ?, failures = failures + ? "
                        "WHERE item_id = ? AND version = ?",
                   (d_alpha, d_beta, d_confirm, d_fail, item_id, version))

    def set_archived(self, ref: str, archived: bool, *, event: dict[str, Any] | None = None) -> None:
        item_id = self.resolve(ref)
        with self._tx() as cur:
            self._exec(cur, "UPDATE relock_items SET archived = ?, updated_at = ? WHERE id = ?",
                       (archived, now(), item_id))
            self._bump(cur, item_id)
            if event is not None:
                self._insert_event(cur, event)

    # ------------------------------------------------------------------ episodes
    # Each of these writes its audit event in the same transaction: the trail can't miss a step,
    # and a step costs one commit (one round trip to wait for) instead of two.
    def create_episode(self, episode_id: str, task: str, meta: dict[str, Any], *,
                       event: dict[str, Any] | None = None) -> None:
        with self._tx() as cur:
            self._exec(cur, "INSERT INTO relock_episodes (id, task, status, meta, started_at) VALUES (?, ?, 'open', ?, ?)",
                       (episode_id, task, dumps(meta), now()))
            if event is not None:
                self._insert_event(cur, event)

    def close_episode(self, episode_id: str, *, event: dict[str, Any] | None = None) -> None:
        with self._tx() as cur:
            self._exec(cur, "UPDATE relock_episodes SET status = 'closed', ended_at = ? WHERE id = ?",
                       (now(), episode_id))
            self._exec(cur, "UPDATE relock_expectations SET status = 'void', resolved_at = ? "
                            "WHERE episode_id = ? AND status = 'open'", (now(), episode_id))
            if event is not None:
                self._insert_event(cur, event)

    def get_episode(self, episode_id: str) -> dict[str, Any]:
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT * FROM relock_episodes WHERE id = ?", (episode_id,))
            rows = self._rows(cur)
        if not rows:
            raise NotFoundError(f"no episode {episode_id!r}")
        r = rows[0]
        r["meta"] = loads(r["meta"])
        r["started_at"], r["ended_at"] = ts(r["started_at"]), ts(r["ended_at"])
        return r

    def add_retrievals(self, episode_id: str, query: str, hits: Sequence[tuple[str, int, int, float]], *,
                       event: dict[str, Any] | None = None) -> None:
        if not hits and event is None:
            return
        t = now()
        with self._tx() as cur:
            self._exec_many(cur, "INSERT INTO relock_retrievals (id, episode_id, item_id, version, query, rank, "
                                 "score, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            [(new_id("ret"), episode_id, item_id, version, query, rank, float(score), t)
                             for item_id, version, rank, score in hits])
            if event is not None:
                self._insert_event(cur, event)

    def retrieved(self, episode_id: str) -> dict[str, int]:
        """Item id -> most recently recalled version within the episode."""
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT item_id, MAX(version) FROM relock_retrievals WHERE episode_id = ? GROUP BY item_id",
                       (episode_id,))
            return {r[0]: int(r[1]) for r in cur.fetchall()}

    # ------------------------------------------------------------------ expectations
    def add_expectation(self, e: dict[str, Any], *, event: dict[str, Any] | None = None) -> None:
        with self._tx() as cur:
            self._exec(cur, "INSERT INTO relock_expectations (id, episode_id, item_id, version, statement, clause_ids, "
                            "tool, check_spec, auto, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)",
                       (e["id"], e["episode_id"], e["item_id"], e["version"], e["statement"],
                        dumps(list(e.get("clause_ids") or ())), e.get("tool"), e.get("check_spec"),
                        bool(e.get("auto")), now()))
            if event is not None:
                self._insert_event(cur, event)

    def get_expectation(self, expectation_id: str) -> dict[str, Any]:
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT * FROM relock_expectations WHERE id = ?", (expectation_id,))
            rows = self._rows(cur)
        if not rows:
            raise NotFoundError(f"no expectation {expectation_id!r}")
        r = rows[0]
        for k in ("clause_ids", "outcome", "signal"):
            r[k] = loads(r[k])
        r["auto"] = bool(r["auto"])
        r["matched"] = None if r["matched"] is None else bool(r["matched"])
        return r

    def resolve_expectation(self, expectation_id: str, *, matched: bool, outcome: dict[str, Any],
                            signal: dict[str, Any], event: dict[str, Any] | None = None,
                            error: dict[str, Any] | None = None, cancel: Sequence[str] = (),
                            restore: Sequence[str] = ()) -> None:
        """Commit the observation, evidence, counters and audit entry as one unit.

        ``cancel`` names pending errors that a confirmation damps. ``restore`` names errors an earlier
        confirmation cancelled that count again, unless their version was superseded since.
        """
        with self._tx() as cur:
            self._exec(cur, "UPDATE relock_expectations SET status = ?, matched = ?, outcome = ?, signal = ?, "
                            "resolved_at = ? WHERE id = ? AND status = 'open'",
                       ("confirmed" if matched else "violated", matched, dumps(outcome), dumps(signal), now(),
                        expectation_id))
            if cur.rowcount != 1:
                raise ConflictError(f"expectation {expectation_id} is no longer open")
            if error is not None:
                self._add_error(cur, error)
                if error["status"] == "pending":
                    self._bump_confidence(cur, error["item_id"], error["version"], 0.0, 1.0, 0, 1)
                for chunk in _chunks(restore, 500):
                    self._exec(cur, "UPDATE relock_errors SET status = 'pending', resolved_ref = NULL, reason = ? "
                                    f"WHERE id IN ({', '.join('?' * len(chunk))}) AND status = 'cancelled' "
                                    "AND EXISTS (SELECT 1 FROM relock_items i WHERE i.id = relock_errors.item_id "
                                    "AND i.current_version = relock_errors.version)",
                               ("counted again: the tool failed later in the task whose success had cancelled it",
                                *chunk))
            if event is not None:
                if event["type"] == "confirm":
                    # Lock items before counters, in the same order as a version commit.
                    event["data"]["cancelled"] = self._set_error_status(
                        cur, cancel, "cancelled", "later prediction confirmed (flake damping)", "pending")
                    self._bump_confidence(cur, event["item_id"], event["version"], 1.0, 0.0, 1, 0)
                self._insert_event(cur, event)

    # ------------------------------------------------------------------ prediction errors
    def add_error(self, e: dict[str, Any]) -> None:
        with self._tx() as cur:
            self._add_error(cur, e)

    def _add_error(self, cur: Any, e: dict[str, Any]) -> None:
        if self.for_update and e["status"] == "pending":
            # Serialize the version check with concurrent commits on Postgres. Otherwise
            # both transactions can miss the other and leave superseded evidence pending.
            self._exec(cur, "SELECT id FROM relock_items WHERE id = ?" + self.for_update, (e["item_id"],))
        self._exec(cur, "INSERT INTO relock_errors (id, expectation_id, episode_id, item_id, version, source, "
                        "error_class, weight, authoritative, diff, status, reason, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (e["id"], e["expectation_id"], e["episode_id"], e["item_id"], e["version"], e["source"],
                    e["error_class"], float(e["weight"]), bool(e.get("authoritative")), dumps(e["diff"]),
                    e["status"], e.get("reason"), now()))
        if e["status"] == "pending":
            # Evidence against a version that a rewrite (in any process) already superseded can
            # never be used; storing it as pending would keep it, and its episode, forever.
            self._exec(cur, "UPDATE relock_errors SET status = 'stale', reason = ? WHERE id = ? AND NOT EXISTS "
                            "(SELECT 1 FROM relock_items i WHERE i.id = ? AND i.current_version = ?)",
                       (f"v{e['version']} was superseded before this error was stored", e["id"], e["item_id"],
                        e["version"]))

    def errors(self, item_id: str, version: int | None = None, status: str | None = None) -> list[dict[str, Any]]:
        where, params = ["item_id = ?"], [item_id]
        if version is not None:
            where.append("version = ?")
            params.append(version)
        if status is not None:
            where.append("status = ?")
            params.append(status)
        with self._tx(write=False, long=True) as cur:
            self._exec(cur, f"SELECT * FROM relock_errors WHERE {' AND '.join(where)} ORDER BY created_at, id", params)
            return self._errors_from(cur)

    def _errors_from(self, cur: Any) -> list[dict[str, Any]]:
        rows = self._rows(cur)
        for r in rows:
            r["diff"] = loads(r["diff"])
            r["authoritative"] = bool(r["authoritative"])
            r["created_at"] = ts(r["created_at"])
        return rows

    def recent_pending(self, item_id: str, version: int, limit: int, *, before: dict[str, Any] | None = None,
                       episode_id: str | None = None) -> list[dict[str, Any]]:
        """The newest ``limit`` pending errors of a version, newest first.

        ``before`` continues after the last error of an earlier page; ``episode_id`` keeps one
        episode's. The caller adds :meth:`authoritative_pending`, which no limit may hide.
        """
        where, params = "item_id = ? AND version = ? AND status = 'pending'", [item_id, version]
        if episode_id is not None:
            where += " AND episode_id = ?"
            params.append(episode_id)
        if before is not None:
            where += " AND (created_at < ? OR (created_at = ? AND id < ?))"
            params += [before["created_at"], before["created_at"], before["id"]]
        with self._tx(write=False) as cur:
            # relock_errors_recent yields this order, so a long backlog is neither sorted nor read.
            # The limit is written out: SQLite plans a query with a bound one again on every call.
            self._exec(cur, f"SELECT * FROM relock_errors WHERE {where} ORDER BY created_at DESC, id DESC "
                            f"LIMIT {int(limit)}", params)
            return self._errors_from(cur)

    def authoritative_pending(self, item_id: str, version: int) -> list[dict[str, Any]]:
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT * FROM relock_errors WHERE item_id = ? AND version = ? AND status = 'pending' "
                            "AND authoritative", (item_id, version))
            return self._errors_from(cur)

    def open_review(self, item_id: str, version: int) -> str | None:
        """Id of the proposal awaiting review for this version, if any."""
        with self._tx(write=False) as cur:
            self._exec(cur, "SELECT resolved_ref FROM relock_errors WHERE item_id = ? AND version = ? "
                            "AND status = 'pending' AND resolved_ref IS NOT NULL LIMIT 1", (item_id, version))
            row = cur.fetchone()
            return row[0] if row else None

    def failing(self) -> list[dict[str, Any]]:
        """Pending evidence per item, against the versions in use: ``item_id``, ``version``, ``errors``,
        ``weight``, ``first_at`` and ``last_at``."""
        with self._tx(write=False, long=True) as cur:
            self._exec(cur, "SELECT r.item_id, r.version, COUNT(*) AS errors, SUM(r.weight) AS weight, "
                            "MIN(r.created_at) AS first_at, MAX(r.created_at) AS last_at FROM relock_errors r "
                            "JOIN relock_items i ON i.id = r.item_id AND i.current_version = r.version "
                            "WHERE r.status = 'pending' AND i.archived = ? GROUP BY r.item_id, r.version", (False,))
            rows = self._rows(cur)
        for r in rows:
            r["errors"], r["weight"] = int(r["errors"]), float(r["weight"])
            r["first_at"], r["last_at"] = ts(r["first_at"]), ts(r["last_at"])
        return rows

    def errors_by_ids(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        rows = []
        with self._tx(write=False) as cur:
            for chunk in _chunks(list(dict.fromkeys(ids)), 500):
                marks = ", ".join("?" * len(chunk))
                self._exec(cur, f"SELECT * FROM relock_errors WHERE id IN ({marks})", chunk)
                rows.extend(self._errors_from(cur))
        rows.sort(key=lambda r: (r["created_at"], r["id"]))
        return rows

    def set_error_status(self, ids: Sequence[str], status: str, reason: str | None = None, *,
                         only_from: str | None = None) -> list[str]:
        """Set the status of these errors and return the ids that changed.

        With ``only_from``, only errors currently in that status change, so an error that a
        concurrent rewrite consumed (or another process cancelled) is left as it is.
        """
        if not ids:
            return []
        with self._tx() as cur:
            return self._set_error_status(cur, ids, status, reason, only_from)

    def _set_error_status(self, cur: Any, ids: Sequence[str], status: str, reason: str | None,
                          only_from: str | None) -> list[str]:
        guard, params = ("", ()) if only_from is None else (" AND status = ?", (only_from,))
        changed: set[str] = set()
        for chunk in _chunks(ids, 500):
            marks = ", ".join("?" * len(chunk))
            # Match commit_version's lock order before touching any reserved errors.
            if self.for_update:
                self._exec(cur, f"SELECT id FROM relock_items WHERE id IN (SELECT item_id FROM relock_errors "
                                f"WHERE id IN ({marks})) ORDER BY id{self.for_update}", chunk)
            self._exec(cur, f"SELECT id, resolved_ref FROM relock_errors WHERE id IN ({marks}){guard} "
                            f"ORDER BY id{self.for_update}",
                       (*chunk, *params))
            rows = cur.fetchall()
            if rows:
                changed.update(r[0] for r in rows)
                self._exec(cur, f"UPDATE relock_errors SET status = ?, reason = ? WHERE id IN ({marks}){guard}",
                           (status, reason, *chunk, *params))
                # Flake damping invalidates the whole proposal. Remaining errors may
                # support a fresh proposal, but the old review id can never apply it.
                for ref in {r[1] for r in rows if r[1] and r[1].startswith("evt_")}:
                    self._exec(cur, "UPDATE relock_errors SET resolved_ref = NULL "
                                    "WHERE status = 'pending' AND resolved_ref = ?", (ref,))
        return [i for i in ids if i in changed]

    # ------------------------------------------------------------------ events
    @staticmethod
    def make_event(type_: str, *, episode_id: str | None = None, item_id: str | None = None,
                   version: int | None = None, data: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"id": new_id("evt"), "at": now(), "type": type_, "episode_id": episode_id,
                "item_id": item_id, "version": version, "data": data or {}}

    def _insert_event(self, cur: Any, ev: dict[str, Any]) -> None:
        self._exec(cur, _INSERT_EVENT, self._event_params(ev))

    @staticmethod
    def _event_params(ev: dict[str, Any]) -> tuple[Any, ...]:
        return (ev["id"], ev["at"], ev["type"], ev["episode_id"], ev["item_id"], ev["version"], dumps(ev["data"]))

    def _insert_events(self, cur: Any, events: Sequence[dict[str, Any]]) -> None:
        self._exec_many(cur, _INSERT_EVENT, [self._event_params(ev) for ev in events])

    def add_event(self, type_: str, **kw: Any) -> dict[str, Any]:
        ev = self.make_event(type_, **kw)
        with self._tx() as cur:
            self._insert_event(cur, ev)
        return ev

    # A review is an immutable event. The pending errors reserved for it point
    # to that event in resolved_ref until approval, rejection or invalidation.
    def _transition_evidence(self, cur: Any, item_id: str, version: int, ids: Sequence[str],
                             review_id: str | None, status: str, ref: str, reason: str | None = None) -> None:
        guard = "resolved_ref IS NULL" if review_id is None else "resolved_ref = ?"
        params = () if review_id is None else (review_id,)
        for chunk in _chunks(ids, 500):
            marks = ", ".join("?" * len(chunk))
            self._exec(cur, f"UPDATE relock_errors SET status = ?, resolved_ref = ?, reason = COALESCE(?, reason) "
                            f"WHERE item_id = ? AND version = ? AND status = 'pending' AND {guard} AND id IN ({marks})",
                       (status, ref, reason, item_id, version, *params, *chunk))
            if cur.rowcount != len(chunk):
                raise ConflictError(f"{item_id}: evidence changed or was already reviewed")

    def _require_no_review(self, cur: Any, item_id: str, version: int) -> None:
        self._exec(cur, "SELECT 1 FROM relock_errors WHERE item_id = ? AND version = ? "
                        "AND status = 'pending' AND resolved_ref IS NOT NULL LIMIT 1", (item_id, version))
        if cur.fetchone():
            raise ConflictError(f"{item_id} already has an open review")

    def request_review(self, event: dict[str, Any]) -> None:
        item_id, version = event["item_id"], event["version"]
        with self._tx() as cur:
            self._exec(cur, "SELECT id FROM relock_items WHERE id = ? AND current_version = ? AND archived = ?"
                       + self.for_update, (item_id, version, False))
            if not cur.fetchone():
                raise ConflictError(f"{item_id} changed before review")
            self._require_no_review(cur, item_id, version)
            self._transition_evidence(cur, item_id, version, event["data"]["evidence"], None, "pending", event["id"])
            self._insert_event(cur, event)

    def reviews(self, review_id: str | None = None) -> list[dict[str, Any]]:
        where = "AND e.id = ?" if review_id is not None else ""
        with self._tx(write=False, long=True) as cur:
            self._exec(cur, "SELECT e.*, i.archived, (SELECT COUNT(*) FROM relock_errors w "
                            "WHERE w.item_id = e.item_id AND w.version = e.version AND w.status = 'pending' "
                            "AND w.resolved_ref IS NULL) AS waiting_errors "
                            "FROM relock_events e JOIN relock_items i ON i.id = e.item_id "
                            f"WHERE e.type = 'review_requested' {where} AND i.current_version = e.version "
                            "AND EXISTS (SELECT 1 FROM relock_errors r WHERE r.item_id = e.item_id "
                            "AND r.version = e.version AND r.status = 'pending' AND r.resolved_ref = e.id) "
                            "ORDER BY e.at, e.id", () if review_id is None else (review_id,))
            rows = self._rows(cur)
        for row in rows:
            row["at"], row["data"], row["archived"] = ts(row["at"]), loads(row["data"]), bool(row["archived"])
        return rows

    def reject_review(self, review: dict[str, Any], event: dict[str, Any]) -> None:
        with self._tx() as cur:
            if self.for_update:
                self._exec(cur, "SELECT id FROM relock_items WHERE id = ?" + self.for_update, (review["item_id"],))
            self._transition_evidence(cur, review["item_id"], review["version"], review["data"]["evidence"],
                                      review["id"], "cancelled", review["id"], "rejected in review")
            self._insert_event(cur, event)

    def events(self, *, item_id: str | None = None, episode_id: str | None = None, type_: str | None = None,
               limit: int = 100) -> list[dict[str, Any]]:
        where, params = [], []
        if item_id:
            where.append("item_id = ?")
            params.append(item_id)
        if episode_id:
            where.append("episode_id = ?")
            params.append(episode_id)
        if type_:
            where.append("type = ?")
            params.append(type_)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self._tx(write=False, long=True) as cur:
            self._exec(cur, f"SELECT * FROM relock_events {clause} ORDER BY at DESC, id DESC LIMIT ?",
                       (*params, int(limit)))
            rows = self._rows(cur)
        for r in rows:
            r["data"] = loads(r["data"])
            r["at"] = ts(r["at"])
        return rows

    def last_decline(self, item_id: str, version: int, *, since: str) -> dict[str, Any] | None:
        """The last time, at or after ``since``, that the rewriter gave no usable edit for a version."""
        with self._tx(write=False) as cur:
            self._exec(cur, f"SELECT * FROM relock_events WHERE item_id = ? AND version = ? AND at >= ? "
                            f"AND {_DECLINED} ORDER BY at DESC, id DESC LIMIT 1", (item_id, version, since))
            rows = self._rows(cur)
        if not rows:
            return None
        rows[0]["data"], rows[0]["at"] = loads(rows[0]["data"]), ts(rows[0]["at"])
        return rows[0]

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        queries = {
            "items": "SELECT COUNT(*) FROM relock_items WHERE archived = ?",
            "versions": "SELECT COUNT(*) FROM relock_versions",
            "rewrites": "SELECT COUNT(*) FROM relock_versions WHERE change_kind = 'reconsolidate'",
            "rollbacks": "SELECT COUNT(*) FROM relock_versions WHERE change_kind = 'rollback'",
            "episodes": "SELECT COUNT(*) FROM relock_episodes",
            "episodes_open": "SELECT COUNT(*) FROM relock_episodes WHERE status = 'open'",
            "expectations": "SELECT COUNT(*) FROM relock_expectations",
            "retrievals": "SELECT COUNT(*) FROM relock_retrievals",
            "events": "SELECT COUNT(*) FROM relock_events",
            "errors_pending": "SELECT COUNT(*) FROM relock_errors WHERE status = 'pending'",
            "errors_blocked": "SELECT COUNT(*) FROM relock_errors WHERE status = 'blocked'",
            "errors_consumed": "SELECT COUNT(*) FROM relock_errors WHERE status = 'consumed'",
        }
        with self._tx(write=False, long=True) as cur:
            for name, q in queries.items():
                self._exec(cur, q, (False,) if "archived" in q else ())
                out[name] = int(cur.fetchone()[0])
        return out

    # ------------------------------------------------------------------ retention
    # An episode's audit detail may go only if nothing depends on it: no version was written in it
    # and none of its errors is evidence a version cites (consumed) or may still cite (pending).
    # A close-time review may rely entirely on earlier episodes' evidence. Its own
    # event and task must survive until the reservation ends, even with keep_events=().
    _UNREFERENCED = ("NOT EXISTS (SELECT 1 FROM relock_versions v WHERE v.episode_id = e.id) AND NOT EXISTS "
                     "(SELECT 1 FROM relock_errors r WHERE r.episode_id = e.id AND r.status IN ('pending', 'consumed')) "
                     "AND NOT EXISTS (SELECT 1 FROM relock_events x JOIN relock_errors r ON r.item_id = x.item_id "
                     "AND r.version = x.version AND r.status = 'pending' AND r.resolved_ref = x.id "
                     "WHERE x.episode_id = e.id AND x.type = 'review_requested')")
    _STALE_OPEN = ("(e.status = 'open' AND e.started_at < ? AND NOT EXISTS "
                   "(SELECT 1 FROM relock_events x WHERE x.episode_id = e.id AND x.at >= ?))")
    _ROUTINE_EVENTS = ("expect", "confirm", "confirm_ignored")

    def prune(self, cutoff: str, *, keep_events: Sequence[str], exclude: Collection[str] = (),
              dry_run: bool = False, batch: int = 500) -> dict[str, int]:
        """Delete audit detail of episodes that ended before ``cutoff``; see :meth:`Memory.prune`."""
        keep = list(keep_events) or ["-"]
        keep_in = ", ".join("?" * len(keep))
        counts = dict.fromkeys(("episodes_abandoned", "episodes", "expectations", "errors", "retrievals", "events",
                                "expectations_trimmed", "events_trimmed"), 0)

        with self._tx(write=False, long=True) as cur:
            self._exec(cur, f"SELECT e.id FROM relock_episodes e WHERE {self._STALE_OPEN}", (cutoff, cutoff))
            abandoned = [r[0] for r in cur.fetchall() if r[0] not in exclude]
        counts["episodes_abandoned"] = len(abandoned)
        if dry_run:
            return self._prune_counts(cutoff, keep, keep_in, abandoned, counts)

        # Episodes a crashed process left open, idle since the cutoff (none open in this process).
        for chunk in _chunks(abandoned, batch):
            marks = ", ".join("?" * len(chunk))
            with self._tx() as cur:
                self._exec(cur, f"UPDATE relock_episodes SET status = 'abandoned' WHERE status = 'open' "
                                f"AND id IN ({marks})", chunk)
                self._exec(cur, f"UPDATE relock_expectations SET status = 'void', resolved_at = ? "
                                f"WHERE status = 'open' AND episode_id IN ({marks})", (now(), *chunk))

        ended = "e.status <> 'open' AND COALESCE(e.ended_at, e.started_at) < ?"
        after = ""
        while True:  # whole episodes, one batch per transaction, continuing where the last one ended
            with self._tx() as cur:
                self._exec(cur, f"SELECT e.id FROM relock_episodes e WHERE {ended} AND e.id > ? "
                                f"AND {self._UNREFERENCED} ORDER BY e.id LIMIT {int(batch)}", (cutoff, after))
                ids = [r[0] for r in cur.fetchall()]
                if not ids:
                    break
                after = ids[-1]
                marks = ", ".join("?" * len(ids))
                for table, key in (("errors", "errors"), ("expectations", "expectations"),
                                   ("retrievals", "retrievals")):
                    self._exec(cur, f"DELETE FROM relock_{table} WHERE episode_id IN ({marks})", ids)
                    counts[key] += max(cur.rowcount, 0)
                self._exec(cur, f"DELETE FROM relock_events WHERE episode_id IN ({marks}) AND type NOT IN ({keep_in})",
                           (*ids, *keep))
                counts["events"] += max(cur.rowcount, 0)
                self._exec(cur, f"DELETE FROM relock_episodes WHERE id IN ({marks})", ids)
                counts["episodes"] += max(cur.rowcount, 0)

        after = ""
        while True:  # episodes that must stay: drop only per-call detail nothing cites
            with self._tx() as cur:
                self._exec(cur, f"SELECT e.id FROM relock_episodes e WHERE {ended} AND e.id > ? "
                                f"ORDER BY e.id LIMIT {int(batch)}", (cutoff, after))
                ids = [r[0] for r in cur.fetchall()]
                if not ids:
                    break
                after = ids[-1]
                marks = ", ".join("?" * len(ids))
                self._exec(cur, f"DELETE FROM relock_expectations WHERE episode_id IN ({marks}) AND status <> 'open' "
                                "AND NOT EXISTS (SELECT 1 FROM relock_errors r "
                                "WHERE r.expectation_id = relock_expectations.id)", ids)
                counts["expectations_trimmed"] += max(cur.rowcount, 0)
                routine = [t for t in self._ROUTINE_EVENTS if t not in keep]
                if routine:
                    self._exec(cur, f"DELETE FROM relock_events WHERE episode_id IN ({marks}) "
                                    f"AND type IN ({', '.join('?' * len(routine))})", (*ids, *routine))
                    counts["events_trimmed"] += max(cur.rowcount, 0)

        with self._tx() as cur:  # events outside any episode
            self._exec(cur, f"DELETE FROM relock_events WHERE episode_id IS NULL AND at < ? AND type NOT IN ({keep_in})",
                       (cutoff, *keep))
            counts["events"] += max(cur.rowcount, 0)
        return counts

    def _prune_counts(self, cutoff: str, keep: list[str], keep_in: str, abandoned: list[str],
                      counts: dict[str, int]) -> dict[str, int]:
        """What :meth:`prune` would delete, without deleting anything."""
        # Episodes prune would mark abandoned count as ended (open ones in this process don't).
        idle = f" OR e.id IN ({', '.join('?' * len(abandoned))})" if abandoned else ""
        ended = f"(e.status <> 'open'{idle}) AND COALESCE(e.ended_at, e.started_at) < ?"
        params: tuple[Any, ...] = (*abandoned, cutoff)
        gone = f"SELECT e.id FROM relock_episodes e WHERE {ended} AND {self._UNREFERENCED}"
        kept = f"SELECT e.id FROM relock_episodes e WHERE {ended} AND NOT ({self._UNREFERENCED})"
        routine = [t for t in self._ROUTINE_EVENTS if t not in keep] or ["-"]
        voided = f" OR x.episode_id IN ({', '.join('?' * len(abandoned))})" if abandoned else ""
        queries = {
            "episodes": (f"SELECT COUNT(*) FROM ({gone}) g", params),
            "errors": (f"SELECT COUNT(*) FROM relock_errors WHERE episode_id IN ({gone})", params),
            "expectations": (f"SELECT COUNT(*) FROM relock_expectations WHERE episode_id IN ({gone})", params),
            "retrievals": (f"SELECT COUNT(*) FROM relock_retrievals WHERE episode_id IN ({gone})", params),
            "events": (f"SELECT COUNT(*) FROM relock_events WHERE type NOT IN ({keep_in}) AND "
                       f"(episode_id IN ({gone}) OR (episode_id IS NULL AND at < ?))", (*keep, *params, cutoff)),
            # An abandoned episode's open expectations are voided first, so they are trimmed too.
            "expectations_trimmed": (f"SELECT COUNT(*) FROM relock_expectations x WHERE x.episode_id IN ({kept}) "
                                     f"AND (x.status <> 'open'{voided}) AND NOT EXISTS (SELECT 1 FROM "
                                     "relock_errors r WHERE r.expectation_id = x.id)", (*params, *abandoned)),
            "events_trimmed": (f"SELECT COUNT(*) FROM relock_events WHERE type IN ({', '.join('?' * len(routine))}) "
                               f"AND episode_id IN ({kept})", (*routine, *params)),
        }
        with self._tx(write=False, long=True) as cur:
            for name, (q, qp) in queries.items():
                self._exec(cur, q, qp)
                counts[name] = int(cur.fetchone()[0])
        return counts

    # ------------------------------------------------------------------ export
    def rewrite_counts(self, item_id: str | None = None) -> list[dict[str, Any]]:
        """One snapshot of live rewrites and their parent counters. Avoid loading prompts or errors."""
        where = "AND i.id = ?" if item_id else ""
        with self._tx(write=False, long=True) as cur:
            self._exec(cur, "SELECT i.id AS item_id, i.key, v.version, v.parent_version, v.created_at, "
                            "p.confirmations AS before_ok, p.failures AS before_fail, "
                            "v.confirmations AS after_ok, v.failures AS after_fail "
                            "FROM relock_items i JOIN relock_versions v "
                            "ON v.item_id = i.id AND v.version = i.current_version "
                            "JOIN relock_versions p ON p.item_id = i.id AND p.version = v.parent_version "
                            f"WHERE i.archived = ? AND v.change_kind = 'reconsolidate' {where} "
                            "ORDER BY v.created_at DESC, i.id", (False, item_id) if item_id else (False,))
            return self._rows(cur)

    def iter_rewrites(self) -> list[dict[str, Any]]:
        """Every reconsolidation with its parent version and evidence (for distillation datasets)."""
        with self._tx(write=False, long=True) as cur:
            self._exec(cur, self._select_versions("v.change_kind = 'reconsolidate'") + " ORDER BY v.created_at")
            rows = [self._item_from(r) for r in self._rows(cur)]
        return [{"item": r} for r in rows]
