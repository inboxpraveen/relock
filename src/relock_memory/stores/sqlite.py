"""SQLite store: the zero-setup default (``relock.db`` next to your agent)."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Any

from ..types import StoreError
from .sql import _INHERITED, SQLStore

MAX_IDLE_READERS = 8


class SQLiteStore(SQLStore):
    placeholder = "?"
    types = {"bool": "INTEGER", "false": "0", "ts": "TEXT", "json": "TEXT", "real": "REAL"}
    driver_errors = (sqlite3.Error,)
    integrity_errors = (sqlite3.IntegrityError,)

    def __init__(self, path: str | os.PathLike[str] = "relock.db", *, timeout: float = 30.0,
                 uri: bool | None = None) -> None:
        """
        Args:
            path: a file path, ``":memory:"``, or a SQLite ``file:`` URI.
            timeout: seconds to wait for another process's write lock.
            uri: open ``path`` as a URI; by default, when it starts with ``file:``.
        """
        super().__init__()
        self._readers: list[Any] = []  # idle read connections
        self._readers_lock = threading.Lock()
        self._generation = 0  # advanced by close(): connections in use then are closed on return
        self._reading: dict[int, int] = {}  # id(connection in use) -> its generation
        self._wal = False
        self.path = os.fsdecode(path) if isinstance(path, (os.PathLike, bytes)) else path
        self.timeout = timeout
        self.uri = self.path.startswith("file:") if uri is None else uri
        if not self.uri and self.path not in ("", ":memory:"):
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            except OSError as e:  # a file where a directory should be, no permission...
                raise StoreError(f"{self!r}: cannot create the database's directory: "
                                 f"{type(e).__name__}: {e}") from e
        self.init()

    def __repr__(self) -> str:
        return f"SQLiteStore({self.path!r})"

    def database_path(self) -> str:
        """Actual file backing the connection, including file: URIs. Empty for in-memory stores."""
        with self._tx(write=False) as cur:
            cur.execute("PRAGMA database_list")
            return next(path for _, name, path in cur.fetchall() if name == "main")

    # A plain file in WAL mode is read on connections of its own. On the one shared connection a
    # recall would wait for every write in this process, including one that is itself waiting up
    # to ``timeout`` for another process's lock. In-memory databases exist on one connection only,
    # and what a URI's options allow isn't ours to assume, so those keep sharing it.
    # A short read still takes the shared connection when nobody is using it: its page cache is
    # warm, while any write makes the other connections read their pages again.
    def _acquire_read(self, long: bool) -> Any:
        if not self._wal or (not long and self._conn is not None and self._lock.acquire(blocking=False)):
            if not self._wal:
                return self._acquire()
            try:
                return self._acquire()  # reentrant: it now holds the lock twice
            finally:
                self._lock.release()
        with self._readers_lock:
            generation = self._generation
            conn = self._readers.pop() if self._readers else None
        if conn is None:
            conn = self._open_connection()
        with self._readers_lock:
            self._reading[id(conn)] = generation
        return conn

    def _release(self, conn: Any, *, broken: bool) -> None:
        with self._readers_lock:
            generation = self._reading.pop(id(conn), None)
            keep = not broken and generation == self._generation and len(self._readers) < MAX_IDLE_READERS
            if generation is not None and keep:
                self._readers.append(conn)
        if generation is None:
            super()._release(conn, broken=broken)
        elif not keep:
            self._discard(conn)

    def close(self) -> None:
        """Close every connection; reads in progress finish first. The store reopens on next use."""
        with self._readers_lock:
            self._generation += 1
            idle, self._readers = self._readers, []
        for conn in idle:
            self._discard(conn)
        super().close()

    def _after_fork(self) -> None:
        # In memory, a private copy of the database came along with the process: keep using it.
        if self.path == "" or ":memory:" in self.path or "mode=memory" in self.path:
            self._lock = threading.RLock()
            return
        super()._after_fork()
        _INHERITED.extend(self._readers)
        self._readers, self._reading, self._readers_lock = [], {}, threading.Lock()

    def _connect(self) -> Any:
        conn = sqlite3.connect(self.path or ":memory:", timeout=self.timeout, check_same_thread=False,
                               isolation_level=None, uri=self.uri)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            if self.path not in ("", ":memory:"):
                self._enable_wal(conn)
                conn.execute("PRAGMA synchronous = NORMAL")
        except BaseException:
            conn.close()
            raise
        return conn

    def _enable_wal(self, conn: Any) -> None:
        # Switching to WAL needs a moment of exclusive access and does not wait on the busy
        # timeout, so processes opening a new file together retry here. WAL then persists.
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
                    conn.execute("PRAGMA journal_mode = WAL")
                mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                self._wal = mode == "wal" and not self.uri  # some network file systems refuse WAL
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or time.monotonic() > deadline:
                    raise
                time.sleep(0.02)

    def _is_conflict(self, exc: BaseException) -> bool:
        # sqlite3 raises IntegrityError for every constraint; only unique keys mean a lost race.
        return "UNIQUE constraint failed" in str(exc)

    def _begin(self, cur: Any, write: bool) -> None:
        # Writes take the write lock up front, so two writers never deadlock upgrading a read
        # lock. Reads stay deferred, so they don't queue behind writers in other processes.
        cur.execute("BEGIN IMMEDIATE" if write else "BEGIN")
