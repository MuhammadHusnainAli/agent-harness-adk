"""SQLite memory. No driver to install — it is in the standard library.

The right default when you want memory that survives a restart but do not want
to run a database. One file, indexed, and it handles millions of records before
you need anything bigger.
"""

from __future__ import annotations

import asyncio
import random
import sqlite3
import time
from pathlib import Path
from typing import Any, ClassVar

from ._sql import SQLMemoryStore

__all__ = ["SQLiteMemory"]


class SQLiteMemory(SQLMemoryStore):
    """A single SQLite file. `:memory:` gives a throwaway in-process database."""

    paramstyle: ClassVar[str] = "qmark"
    float_type: ClassVar[str] = "REAL"
    key_type: ClassVar[str] = "TEXT"

    def __init__(self, path: str | Path = ".harness/memory.db", *,
                 table: str = "agent_memory", timeout: float = 10.0,
                 **options: Any) -> None:
        super().__init__(str(path), table=table, **options)
        self.path = str(path)
        self.timeout = timeout
        self._conn: sqlite3.Connection | None = None
        # One connection, one lock: sqlite3 objects are not safe to share across
        # threads, and every call here hops to a worker thread.
        self._lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.path != ":memory:":
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, timeout=self.timeout,
                                         check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            # WAL lets readers and a writer work at once; NORMAL is the usual
            # durability/throughput trade for an append-heavy workload.
            if self.path != ":memory:":
                self._wal(self._conn)
            self._conn.execute("PRAGMA synchronous=NORMAL")
        return self._conn

    def _wal(self, conn: sqlite3.Connection) -> None:
        """Switch to WAL. Several processes opening a new file at once race
        for it, and SQLite answers the loser "locked" at once rather than
        waiting out the busy timeout — so wait here instead."""
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or time.monotonic() > deadline:
                    conn.close()
                    self._conn = None
                    raise
                time.sleep(random.uniform(0.005, 0.03))

    def _run(self, sql: str, params: tuple[Any, ...],
             fetch: bool) -> tuple[list[dict], int]:
        conn = self._connect()
        cursor = conn.execute(sql, params)
        rows = [dict(r) for r in cursor.fetchall()] if fetch else []
        changed = cursor.rowcount
        conn.commit()
        cursor.close()
        return rows, changed

    async def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        async with self._lock:
            return (await asyncio.to_thread(self._run, sql, params, False))[1]

    async def _fetch(self, sql: str,
                     params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        async with self._lock:
            return (await asyncio.to_thread(self._run, sql, params, True))[0]

    async def _upsert_doc(self, key: str, name: str, namespace: str, text: str,
                          updated: float) -> None:
        # SQLite has a real upsert, so skip the portable two-step.
        await self._execute(
            f"INSERT INTO {self.docs_table} "
            f"(doc_key, name, namespace, text, updated) VALUES (?, ?, ?, ?, ?) "
            f"ON CONFLICT(doc_key) DO UPDATE SET text = excluded.text, "
            f"updated = excluded.updated",
            (key, name, namespace, text, updated))

    async def aclose(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await asyncio.to_thread(self._conn.close)
                self._conn = None
                self._ready = False
