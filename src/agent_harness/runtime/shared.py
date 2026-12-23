"""Limits that hold across processes: rate, spend and circuit state in one place.

    harness = Harness(shared="redis://cache:6379/0",
                      budget=Budget(max_usd=50), budget_period=86_400,
                      rate_limit=RateLimit(requests_per_minute=600))

One process keeps its rate limiter, its spend and its circuit breakers in
memory, and that is the default. Ten replicas doing the same keep ten separate
limits: ten times the requests per minute, ten times the budget, and a dead
provider found out ten times over. With `shared=`, all three are kept in a
store every replica reads and writes:

- **requests and tokens per minute** — the same sliding window the in-process
  limiter keeps, so the limit holds in any 60 seconds, not on average;
- **spend** — a running total of dollars and tokens, with a hold placed on
  each call before it is made, sized at what a call has cost so far. A replica
  can only start a call the others' calls in flight leave room for, so the
  ceiling is crossed by at most about one call, however many replicas there are;
- **circuit breakers** — one per provider endpoint. The failures any replica
  sees count for all of them, and one replica probes a recovering provider
  while the others wait.

The store is anything with a compare-and-set: `SharedState` is three methods.
SQL (SQLite, PostgreSQL, MySQL) and Redis ship, on the same drivers and
connection handling the session stores use — `shared=True` keeps the limits
in the database the chats are in.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import urlparse

from ..errors import BudgetExceeded, ConfigurationError, HarnessError
from ..llm_providers.resilience import CircuitBreaker
from ..types import Usage, new_id
from .budget import Budget, RateLimit

__all__ = [
    "SharedState",
    "MemorySharedState",
    "SQLSharedState",
    "RedisSharedState",
    "SharedWindow",
    "SharedBudget",
    "SharedCircuitBreaker",
    "shared_state",
]

R = TypeVar("R")
Doc = dict[str, Any]


# ----------------------------------------------------------------------
# the store
# ----------------------------------------------------------------------
class SharedState(ABC):
    """Small JSON documents under keys, each with a version.

    `write` stores a document only if what is held is still at the version it
    was read at — that refusal is what lets several processes change one
    counter without losing each other's changes. Everything here is built on
    `update`, which reads, edits and writes again until the write goes in.
    """

    #: Close the connection with the harness? False when it is borrowed from
    #: the session store, which closes it itself.
    owns_connection: bool = True

    @abstractmethod
    async def read(self, key: str) -> tuple[Doc | None, int]:
        """The document and its version. (None, 0) when there is none; an
        expired one may come back as (None, its version)."""

    @abstractmethod
    async def write(self, key: str, value: Doc, *, expect: int,
                    ttl: float | None = None) -> bool:
        """Store `value` if the key is still at version `expect` (0: not held).
        `ttl` seconds after this write it may be forgotten. False means another
        process wrote first."""

    @abstractmethod
    async def delete(self, key: str) -> None: ...

    async def update(self, key: str, edit: Callable[[Doc | None], tuple[Doc | None, R]],
                     *, ttl: float | None = None, attempts: int = 64) -> R:
        """Read, `edit`, write — again if another process wrote in between.

        `edit(doc)` gets a copy and returns (the new document, the answer).
        A new document of None leaves the stored one alone, so a read that
        decides nothing costs no write.
        """
        for attempt in range(attempts):
            held, version = await self.read(key)
            fresh, answer = edit(json.loads(json.dumps(held)) if held else None)
            if fresh is None:
                return answer
            if await self.write(key, fresh, expect=version, ttl=ttl):
                return answer
            # Lost the race: step aside for a moment so the winners get through.
            await asyncio.sleep(random.uniform(0, 0.002 * min(attempt + 1, 10)))
        raise HarnessError(f"shared state {key!r} kept changing; gave up after "
                           f"{attempts} attempts")

    async def aclose(self) -> None:  # noqa: B027 - optional
        return None


class MemorySharedState(SharedState):
    """In this process. The default — and what the tests share between tasks."""

    def __init__(self) -> None:
        self._held: dict[str, tuple[str, int, float | None]] = {}

    async def read(self, key: str) -> tuple[Doc | None, int]:
        held = self._held.get(key)
        if held is None:
            return None, 0
        text, version, expires = held
        if expires is not None and time.time() >= expires:
            return None, version
        return json.loads(text), version

    async def write(self, key: str, value: Doc, *, expect: int,
                    ttl: float | None = None) -> bool:
        held = self._held.get(key)
        if (held[1] if held else 0) != expect:
            return False
        self._held[key] = (json.dumps(value), expect + 1,
                           time.time() + ttl if ttl else None)
        return True

    async def delete(self, key: str) -> None:
        self._held.pop(key, None)


class SQLSharedState(SharedState):
    """Documents in a table, over any of the SQL memory backends.

    A write is one statement that only matches the version it expects, and it
    went in if it changed a row. A driver that cannot count rows is asked for
    the mark the write left instead.
    """

    def __init__(self, database: Any, *, table: str = "agent_shared_state") -> None:
        if not table.replace("_", "").isalnum():
            raise ValueError(f"not a table name: {table!r}")
        self.db = database
        self.table = table
        self._ready = False

    async def _ensure(self) -> None:
        if self._ready:
            return
        db = self.db
        await db._execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
            skey {db.key_type} PRIMARY KEY,
            version INTEGER NOT NULL,
            rev {db.key_type} NOT NULL,
            expires {db.float_type},
            value {db.text_type} NOT NULL
        )""")
        self._ready = True

    async def read(self, key: str) -> tuple[Doc | None, int]:
        await self._ensure()
        rows = await self.db._fetch(
            self.db._q(f"SELECT value, version, expires FROM {self.table} "
                       "WHERE skey = ?"), (key,))
        if not rows:
            return None, 0
        row = rows[0]
        version = int(row["version"])
        if row.get("expires") is not None and time.time() >= float(row["expires"]):
            return None, version
        try:
            return json.loads(row["value"]), version
        except (TypeError, ValueError):
            return None, version

    async def write(self, key: str, value: Doc, *, expect: int,
                    ttl: float | None = None) -> bool:
        await self._ensure()
        db, t = self.db, self.table
        rev = new_id("rev")
        expires = time.time() + ttl if ttl else None
        text = json.dumps(value, separators=(",", ":"))
        if expect == 0:
            try:
                await db._execute(
                    db._q(f"INSERT INTO {t} (skey, version, rev, expires, value) "
                          "VALUES (?, ?, ?, ?, ?)"), (key, 1, rev, expires, text))
            except Exception:
                # Somebody created it first — or a real failure, which shows as
                # there being nothing there.
                if not await db._fetch(db._q(f"SELECT rev FROM {t} WHERE skey = ?"),
                                       (key,)):
                    raise
                return False
            return True
        else:
            changed = await db._execute(
                db._q(f"UPDATE {t} SET version = ?, rev = ?, expires = ?, value = ? "
                      "WHERE skey = ? AND version = ?"),
                (expect + 1, rev, expires, text, key, expect))
            # The row count is the answer. Reading our mark back is not: another
            # process may have written on top of a write that did go in.
            if changed is not None:
                return changed == 1
        rows = await db._fetch(db._q(f"SELECT rev FROM {t} WHERE skey = ?"), (key,))
        return bool(rows) and rows[0]["rev"] == rev

    async def delete(self, key: str) -> None:
        await self._ensure()
        await self.db._execute(self.db._q(f"DELETE FROM {self.table} WHERE skey = ?"),
                               (key,))

    async def aclose(self) -> None:
        if self.owns_connection:
            await self.db.aclose()
        self._ready = False


# KEYS: the document. ARGV: expected version, the document, ttl in ms (0: none).
_REDIS_WRITE = """
local held = redis.call('HGET', KEYS[1], 'version')
if (held == false and ARGV[1] == '0') or (held == ARGV[1]) then
  redis.call('HSET', KEYS[1], 'version', tostring(tonumber(ARGV[1]) + 1),
             'value', ARGV[2])
  if tonumber(ARGV[3]) > 0 then
    redis.call('PEXPIRE', KEYS[1], ARGV[3])
  else
    redis.call('PERSIST', KEYS[1])
  end
  return 1
end
return 0
"""


class RedisSharedState(SharedState):
    """Documents in Redis hashes, over the Redis memory backend's client. The
    version check and the write are one Lua script, atomic on the server."""

    def __init__(self, redis: Any, *, prefix: str | None = None) -> None:
        self.redis = redis
        self.prefix = (prefix or redis.prefix).rstrip(":")

    def _key(self, key: str) -> str:
        return f"{self.prefix}:shared:{key}"

    async def read(self, key: str) -> tuple[Doc | None, int]:
        client = await self.redis._ensure()
        row = await client.hgetall(self._key(key))
        if not row or "value" not in row:
            return None, 0
        try:
            return json.loads(row["value"]), int(row.get("version") or 0)
        except (TypeError, ValueError):
            return None, int(row.get("version") or 0)

    async def write(self, key: str, value: Doc, *, expect: int,
                    ttl: float | None = None) -> bool:
        client = await self.redis._ensure()
        done = await client.eval(_REDIS_WRITE, 1, self._key(key), str(expect),
                                 json.dumps(value, separators=(",", ":")),
                                 str(int((ttl or 0) * 1000)))
        return int(done) == 1

    async def delete(self, key: str) -> None:
        client = await self.redis._ensure()
        await client.delete(self._key(key))

    async def aclose(self) -> None:
        if self.owns_connection:
            await self.redis.aclose()


def shared_state(target: Any, **options: Any) -> SharedState:
    """A shared store from a connection string, a session store or a memory
    backend you already have.

        shared_state("redis://cache:6379/0")
        shared_state("postgresql://user:pass@host/agents", table="limits")
        shared_state(harness.sessions)      # the chats' database and connections
    """
    if isinstance(target, SharedState):
        return target
    from ..runtime.session import SessionStore

    borrowed = isinstance(target, SessionStore)
    if borrowed:
        backend = getattr(target, "db", None) or getattr(target, "redis", None)
        if backend is None:
            raise ConfigurationError(
                f"{type(target).__name__} cannot hold shared limits; keep the "
                "sessions in SQL or Redis, or pass shared= a URL of its own")
        target = backend
    elif isinstance(target, str):
        scheme = urlparse(target).scheme.lower()
        if scheme == "memory":
            return MemorySharedState()
        from ..memory.providers import memory_provider

        table = options.pop("table", None)
        prefix = options.pop("prefix", None)
        target = memory_provider(target, **options)
        options = {k: v for k, v in (("table", table), ("prefix", prefix)) if v}
    if hasattr(target, "_execute") and hasattr(target, "_fetch"):
        state: SharedState = SQLSharedState(target, **options)
    elif type(target).__name__ == "RedisMemory" or (
            hasattr(target, "_ensure") and hasattr(target, "prefix")
            and not hasattr(target, "_execute")):
        state = RedisSharedState(target, **options)
    else:
        raise ConfigurationError(
            f"{type(target).__name__} cannot hold shared limits; use SQL (SQLite, "
            "PostgreSQL, MySQL) or Redis — or write a SharedState")
    state.owns_connection = not borrowed
    return state


# ----------------------------------------------------------------------
# what is kept in it
# ----------------------------------------------------------------------
class SharedWindow:
    """Requests and tokens per minute, as one sliding window for every process.

    The document holds the time of each request, and of each batch of tokens,
    in the last `window` seconds — what `RateGuard` keeps in memory, kept where
    everyone can see it.
    """

    def __init__(self, state: SharedState, limit: RateLimit, *, key: str = "rate",
                 window: float = 60.0) -> None:
        self.state = state
        self.limit = limit
        self.key = key
        self.window = window

    def _prune(self, doc: Doc | None, now: float) -> Doc:
        doc = doc or {}
        cutoff = now - self.window
        return {"r": [t for t in doc.get("r", []) if t >= cutoff],
                "t": [p for p in doc.get("t", []) if p[0] >= cutoff]}

    async def take(self, estimated_tokens: int = 0) -> float:
        """Take a place in the window. 0.0 when taken; otherwise how long to
        wait before trying again, and nothing was taken."""
        def edit(doc: Doc | None) -> tuple[Doc | None, float]:
            now = time.time()
            doc = self._prune(doc, now)
            waits: list[float] = []
            rpm = self.limit.requests_per_minute
            if rpm is not None and len(doc["r"]) >= rpm:
                waits.append(min(doc["r"]) + self.window - now)
            tpm = self.limit.tokens_per_minute
            if tpm is not None and doc["t"]:
                if sum(n for _, n in doc["t"]) + estimated_tokens > tpm:
                    waits.append(min(t for t, _ in doc["t"]) + self.window - now)
            delay = max([w for w in waits if w > 0], default=0.0)
            if delay > 0:
                return None, delay
            doc["r"].append(now)
            if estimated_tokens and tpm is not None:
                doc["t"].append([now, estimated_tokens])
            return doc, 0.0

        return await self.state.update(self.key, edit, ttl=self.window * 2)

    async def record(self, tokens: int) -> None:
        """Add what a call actually used to the token window."""
        if self.limit.tokens_per_minute is None or not tokens:
            return

        def edit(doc: Doc | None) -> tuple[Doc | None, None]:
            now = time.time()
            doc = self._prune(doc, now)
            doc["t"].append([now, tokens])
            return doc, None

        await self.state.update(self.key, edit, ttl=self.window * 2)

    async def count(self) -> dict[str, int]:
        doc = self._prune((await self.state.read(self.key))[0], time.time())
        return {"requests": len(doc["r"]), "tokens": sum(n for _, n in doc["t"])}


class SharedBudget:
    """One spend ceiling for every process: dollars and tokens, and holds.

    Before a call, `admit()` places a hold sized at what a call has cost on
    average so far. A call may start only if what has been spent, plus every
    hold still out, plus its own, stays inside the ceiling — except when
    nothing else is in flight, when it may be the call that crosses it, as a
    single process's call may. After the call, `settle()` swaps the hold for
    what it really cost. A hold from a process that died lapses after
    `hold_for` seconds.

    `period` makes it a budget per period — `86_400` is per day (UTC days,
    counted from the epoch) — by keeping one total per period.
    """

    def __init__(self, state: SharedState, budget: Budget, *, key: str = "budget",
                 period: float | None = None, hold_for: float = 900.0) -> None:
        if budget.max_usd is None and budget.max_tokens is None:
            raise ConfigurationError(
                "a shared budget needs max_usd or max_tokens; the other ceilings "
                "belong to one run")
        if period is not None and period <= 0:
            raise ConfigurationError("budget_period must be a positive number of seconds")
        self.state = state
        self.budget = budget
        self.key = key
        self.period = period
        self.hold_for = hold_for

    def _key(self) -> str:
        if self.period is None:
            return self.key
        return f"{self.key}:{int(time.time() // self.period)}"

    @property
    def _ttl(self) -> float | None:
        return self.period * 2 if self.period is not None else None

    @staticmethod
    def _held(doc: Doc, now: float) -> Doc:
        holds = {k: v for k, v in (doc.get("held") or {}).items() if v[2] > now}
        return {"usd": float(doc.get("usd", 0.0)), "tokens": int(doc.get("tokens", 0)),
                "calls": int(doc.get("calls", 0)), "held": holds}

    async def admit(self) -> str:
        """Place a hold for one call, or raise `BudgetExceeded`. Returns the
        ticket to `settle` with."""
        ticket = new_id("hold")
        b = self.budget

        def edit(doc: Doc | None) -> tuple[Doc | None, str]:
            now = time.time()
            doc = self._held(doc or {}, now)
            calls = doc["calls"]
            guess_usd = doc["usd"] / calls if calls else 0.0
            guess_tokens = doc["tokens"] // calls if calls else 0
            out_usd = sum(h[0] for h in doc["held"].values())
            out_tokens = sum(h[1] for h in doc["held"].values())
            alone = not doc["held"]
            for kind, limit, spent, out, guess in (
                    ("usd", b.max_usd, doc["usd"], out_usd, guess_usd),
                    ("tokens", b.max_tokens, doc["tokens"], out_tokens, guess_tokens)):
                if limit is None:
                    continue
                if spent >= limit or (not alone and spent + out + guess > limit):
                    what = (f"${spent:.4f} of ${limit:.4f}" if kind == "usd"
                            else f"{spent} of {limit} tokens")
                    raise BudgetExceeded(
                        f"shared spend ceiling reached: {what} across every process"
                        + (f", with {len(doc['held'])} calls in flight"
                           if doc["held"] else ""),
                        kind=kind, limit=limit, spent=spent, shared=True)
            doc["held"][ticket] = [guess_usd, guess_tokens, now + self.hold_for]
            return doc, ticket

        return await self.state.update(self._key(), edit, ttl=self._ttl)

    async def settle(self, ticket: str, usage: Usage | None) -> None:
        """Release a hold, and charge what the call cost (None: nothing)."""
        def edit(doc: Doc | None) -> tuple[Doc | None, None]:
            doc = self._held(doc or {}, time.time())
            doc["held"].pop(ticket, None)
            if usage is not None:
                doc["usd"] += usage.cost_usd
                doc["tokens"] += usage.total_tokens
                doc["calls"] += max(usage.calls, 1)
            return doc, None

        await self.state.update(self._key(), edit, ttl=self._ttl)

    async def spent(self) -> dict[str, Any]:
        """What this period has spent so far, across every process."""
        doc = self._held((await self.state.read(self._key()))[0] or {}, time.time())
        return {"usd": round(doc["usd"], 6), "tokens": doc["tokens"],
                "calls": doc["calls"], "in_flight": len(doc["held"]),
                "max_usd": self.budget.max_usd, "max_tokens": self.budget.max_tokens}

    async def reset(self) -> None:
        """Start this period's total again, for every process."""
        await self.state.delete(self._key())


class SharedCircuitBreaker(CircuitBreaker):
    """A circuit breaker whose state every process shares.

    The same three states as `CircuitBreaker`. The probe a half-open circuit
    lets through is a lease: one process holds it for `reset_timeout` seconds,
    so a process that died mid-probe does not keep the circuit shut.

    The synchronous methods act on this process's last view of the shared
    state, so `state` is cheap to read for a dashboard; the provider itself
    uses the `a…` methods, which read and write the store.
    """

    def __init__(self, state: SharedState, key: str, failure_threshold: int = 5,
                 reset_timeout: float = 30.0) -> None:
        super().__init__(failure_threshold, reset_timeout)
        self.shared = state
        self.key = key

    def _see(self, doc: Doc | None) -> None:
        doc = doc or {}
        self.failures = int(doc.get("failures", 0))
        self.opened_at = float(doc.get("opened", 0.0))

    @property
    def state(self) -> Any:
        if not self.opened_at:
            return "closed"
        return ("open" if time.time() - self.opened_at < self.reset_timeout
                else "half_open")

    def retry_in(self) -> float:
        if not self.opened_at:
            return 0.0
        return max(0.0, self.reset_timeout - (time.time() - self.opened_at))

    async def aallow(self) -> bool:
        def edit(doc: Doc | None) -> tuple[Doc | None, bool]:
            self._see(doc)
            doc = doc or {}
            opened = float(doc.get("opened", 0.0))
            if not opened:
                return None, True
            now = time.time()
            if now - opened < self.reset_timeout:
                return None, False
            if float(doc.get("probe", 0.0)) > now:
                return None, False                   # another process is probing
            doc["probe"] = now + self.reset_timeout
            return doc, True

        return await self.shared.update(self.key, edit)

    async def arecord(self, ok: bool) -> None:
        def edit(doc: Doc | None) -> tuple[Doc | None, None]:
            doc = doc or {}
            if ok:
                if not doc.get("failures") and not doc.get("opened"):
                    self._see(doc)
                    return None, None               # healthy and known to be
                doc = {"failures": 0, "opened": 0.0, "probe": 0.0}
            else:
                now = time.time()
                opened = float(doc.get("opened", 0.0))
                failures = int(doc.get("failures", 0)) + 1
                half_open = bool(opened) and now - opened >= self.reset_timeout
                if half_open or failures >= self.failure_threshold:
                    opened = now
                doc = {"failures": failures, "opened": opened, "probe": 0.0}
            self._see(doc)
            return doc, None

        await self.shared.update(self.key, edit)

    async def arelease(self) -> None:
        def edit(doc: Doc | None) -> tuple[Doc | None, None]:
            if not doc or not doc.get("probe"):
                return None, None
            doc["probe"] = 0.0
            return doc, None

        await self.shared.update(self.key, edit)

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        self.failures, self.opened_at = 0, 0.0

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.time()

    async def reset_shared(self) -> None:
        """Close the circuit for every process."""
        await self.shared.delete(self.key)
        self.record_success()
