"""Runs that outlive the process: a queue of runs, workers that take them, and
a run that carries on elsewhere when its worker dies.

    harness = Harness(sessions="postgresql://…", jobs=True)
    job = await harness.jobs.submit("support", "Order 4182 was charged twice.")

    # in each worker process — as many as you like
    await Worker(harness.jobs, {"support": support_agent}).serve()

    done = await harness.jobs.wait(job.id)
    done.result["output"]

A run started with `agent.run()` belongs to the process that started it: kill
the process and the run is gone. A run submitted to the queue belongs to the
queue. A worker claims it, holds it under a lease it renews with heartbeats,
and writes the run into the job record twice a step — when the step starts, and
when the model has chosen its tools. If the worker dies, its lease runs out,
another worker claims the run and carries it on from what was written last:

- from the start of a step, nothing finished is done again;
- from a chosen set of tools, the model is not asked again — only those tools
  run, again. That step, the one in flight, is the only one that can run twice.

A claim is a write the store refuses to a second taker, the same way an
approval is taken. Every later write from the worker — a heartbeat, a
checkpoint, the result — carries the claim's token, so a worker that was only
slow, and whose run has since been taken over, is refused at its next write
and stops, instead of finishing the run a second time beside its successor.

Stores: in-process, a SQL table (SQLite, PostgreSQL, MySQL) and Redis (hashes,
sorted sets for what is due and whose lease is out, and a stream that wakes
idle workers). `jobs=True` keeps them in the database the sessions are in.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import socket
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..errors import ConfigurationError, JobError, SessionConflict
from ..types import Message, Usage, new_id
from .approvals import change_record

__all__ = [
    "Job",
    "JobStore",
    "MemoryJobStore",
    "SQLJobStore",
    "RedisJobStore",
    "JobQueue",
    "Worker",
    "LeaseLost",
    "JobCancelled",
    "job_store",
]

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]
_FINAL = ("done", "failed", "cancelled")


class LeaseLost(BaseException):  # noqa: N818 - a signal, not an error to handle
    """This worker no longer holds the run: its lease ran out and another took
    it. Raised through the run so nothing more is done or saved by this one.
    A BaseException, so no handler meant for the run's own errors catches it."""


class JobCancelled(BaseException):  # noqa: N818 - a signal, as above
    """Somebody cancelled the run while it was running."""


class Job(BaseModel):
    """One queued run: what to do, who holds it, and how far it has got."""

    id: str = Field(default_factory=lambda: new_id("job"))
    #: The agent to run it, by name — each worker knows which agents it has.
    agent: str
    task: str
    #: The conversation it runs in. Given one, the run continues it.
    session_id: str = Field(default_factory=lambda: new_id("ses"))
    run_id: str = Field(default_factory=lambda: new_id("run"))
    user_id: str | None = None
    tenant_id: str | None = None
    status: JobStatus = "queued"
    #: How many times a worker has started it. A worker that died counts.
    attempts: int = 0
    max_attempts: int = 3
    #: Ceilings for this run (a `Budget`, as data) — a schedule's, say. They
    #: sit under the harness's own, which still applies.
    budget: dict[str, Any] | None = None
    created: float = Field(default_factory=time.time)
    updated: float = Field(default_factory=time.time)
    #: Not before this — a delayed job, or one waiting to be tried again.
    available_at: float = Field(default_factory=time.time)
    #: Who holds it, under which claim, and until when.
    worker: str = ""
    token: str = ""
    lease_until: float = 0.0
    cancel_requested: bool = False
    #: The run as last written: the stage and step it had reached, the
    #: conversation, what it had spent, a mode's notebook.
    checkpoint: dict[str, Any] | None = None
    #: How it ended: stop reason, answer, error, session, cost.
    result: dict[str, Any] = Field(default_factory=dict)
    error: str = ""
    #: Every worker that held it, and how each one let go.
    history: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    version: int = 0

    @property
    def finished(self) -> bool:
        return self.status in _FINAL

    def owned_by(self, user_id: str | None, tenant_id: str | None) -> bool:
        return ((not self.user_id or not user_id or self.user_id == user_id)
                and (not self.tenant_id or not tenant_id
                     or self.tenant_id == tenant_id))

    def summary(self) -> dict[str, Any]:
        """Everything but the conversation."""
        return {"id": self.id, "agent": self.agent, "task": self.task[:200],
                "status": self.status, "attempts": self.attempts,
                "worker": self.worker, "session_id": self.session_id,
                "run_id": self.run_id, "user_id": self.user_id,
                "tenant_id": self.tenant_id, "created": self.created,
                "updated": self.updated,
                "step": (self.checkpoint or {}).get("step", 0),
                "result": {k: v for k, v in self.result.items() if k != "output"},
                "error": self.error}

    def _payload(self) -> str:
        return self.model_dump_json(exclude={"version"})


# ----------------------------------------------------------------------
# stores
# ----------------------------------------------------------------------
class JobStore(ABC):
    """Where queued runs are kept. `save` must refuse a stale write with
    `SessionConflict` — that refusal is what makes a claim count once."""

    owns_connection: bool = True

    @abstractmethod
    async def load(self, job_id: str) -> Job | None: ...

    @abstractmethod
    async def create(self, job: Job) -> Job: ...

    @abstractmethod
    async def save(self, job: Job) -> Job: ...

    @abstractmethod
    async def due(self, now: float, *, limit: int = 20) -> list[str]:
        """Ids worth trying to claim: queued and available, or running with
        a lease that has run out. Oldest first."""

    @abstractmethod
    async def list(self, *, limit: int = 200) -> list[Job]:
        """The newest first."""

    async def delete(self, job_id: str) -> None:  # noqa: B027 - optional
        return None

    async def wait(self, timeout: float) -> None:
        """Until there may be something new to claim, or `timeout`."""
        await asyncio.sleep(timeout)

    async def change(self, job_id: str, edit: Callable[[Job], Any]) -> Job:
        return await change_record(self.load, self.save, job_id, edit,
                                   error=JobError, what="job")

    async def aclose(self) -> None:  # noqa: B027 - optional
        return None


class MemoryJobStore(JobStore):
    """In this process, gone with it. For tests, and for workers as tasks."""

    def __init__(self) -> None:
        self._held: dict[str, Job] = {}
        self._new = asyncio.Event()

    async def load(self, job_id: str) -> Job | None:
        held = self._held.get(job_id)
        return held.model_copy(deep=True) if held is not None else None

    async def create(self, job: Job) -> Job:
        if job.id in self._held:
            raise SessionConflict(f"job {job.id} already exists", session_id=job.id)
        job.version = 1
        self._held[job.id] = job.model_copy(deep=True)
        self._new.set()
        return job

    async def save(self, job: Job) -> Job:
        held = self._held.get(job.id)
        if held is None or held.version != job.version:
            raise SessionConflict(f"job {job.id} was saved by someone else",
                                  session_id=job.id)
        job.version += 1
        self._held[job.id] = job.model_copy(deep=True)
        if job.status == "queued":
            self._new.set()
        return job

    async def due(self, now: float, *, limit: int = 20) -> list[str]:
        rows = [j for j in self._held.values()
                if (j.status == "queued" and j.available_at <= now)
                or (j.status == "running" and j.lease_until < now)]
        rows.sort(key=lambda j: j.available_at)
        return [j.id for j in rows[:limit]]

    async def list(self, *, limit: int = 200) -> list[Job]:
        rows = sorted(self._held.values(), key=lambda j: -j.created)[:limit]
        return [j.model_copy(deep=True) for j in rows]

    async def delete(self, job_id: str) -> None:
        self._held.pop(job_id, None)

    async def wait(self, timeout: float) -> None:
        self._new.clear()
        try:
            await asyncio.wait_for(self._new.wait(), timeout)
        except asyncio.TimeoutError:
            pass


class SQLJobStore(JobStore):
    """Queued runs in a table, over any of the SQL memory backends.

    What a worker asks — what is due, whose lease ran out — is answered from
    indexed columns; the job itself is one JSON document beside them. A save
    only matches the version it expects, and went in if it changed a row, as in
    the SQL session store.
    """

    def __init__(self, database: Any, *, table: str = "agent_jobs") -> None:
        if not table.replace("_", "").isalnum():
            raise ValueError(f"not a table name: {table!r}")
        self.db = database
        self.table = table
        self._ready = False

    async def _ensure(self) -> None:
        if self._ready:
            return
        db, t = self.db, self.table
        await db._execute(f"""CREATE TABLE IF NOT EXISTS {t} (
            id {db.key_type} PRIMARY KEY,
            status {db.key_type} NOT NULL,
            available {db.float_type} NOT NULL,
            lease {db.float_type} NOT NULL,
            created {db.float_type} NOT NULL,
            version INTEGER NOT NULL,
            rev {db.key_type} NOT NULL,
            payload {db.text_type} NOT NULL
        )""")
        columns = f"{t} (status, available)"
        for statement in (f"CREATE INDEX IF NOT EXISTS {t}_due_idx ON {columns}",
                          f"CREATE INDEX {t}_due_idx ON {columns}"):
            try:
                await db._execute(statement)
                break
            except Exception:  # noqa: S112 - the next form, or it already exists
                continue
        self._ready = True

    @staticmethod
    def _job(row: dict[str, Any]) -> Job | None:
        try:
            found = Job(**json.loads(row["payload"]))
        except (TypeError, ValueError):
            return None
        found.version = int(row["version"])
        return found

    async def load(self, job_id: str) -> Job | None:
        await self._ensure()
        rows = await self.db._fetch(
            self.db._q(f"SELECT payload, version FROM {self.table} WHERE id = ?"),
            (job_id,))
        return self._job(rows[0]) if rows else None

    async def _write(self, job: Job, expect: int) -> bool:
        await self._ensure()
        db, t = self.db, self.table
        rev = new_id("rev")
        values = (job.status, job.available_at, job.lease_until, job.created,
                  expect + 1, rev, job._payload())
        if expect == 0:
            try:
                await db._execute(
                    db._q(f"INSERT INTO {t} (id, status, available, lease, created, "
                          "version, rev, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"),
                    (job.id, *values))
            except Exception:
                if not await db._fetch(db._q(f"SELECT rev FROM {t} WHERE id = ?"),
                                       (job.id,)):
                    raise
                return False
            return True
        else:
            changed = await db._execute(
                db._q(f"UPDATE {t} SET status = ?, available = ?, lease = ?, "
                      "created = ?, version = ?, rev = ?, payload = ? "
                      "WHERE id = ? AND version = ?"), (*values, job.id, expect))
            # The row count is the answer. Reading our mark back is not: another
            # process may have written on top of a write that did go in.
            if changed is not None:
                return changed == 1
        rows = await db._fetch(db._q(f"SELECT rev FROM {t} WHERE id = ?"), (job.id,))
        return bool(rows) and rows[0]["rev"] == rev

    async def create(self, job: Job) -> Job:
        if not await self._write(job, 0):
            raise SessionConflict(f"job {job.id} already exists", session_id=job.id)
        job.version = 1
        return job

    async def save(self, job: Job) -> Job:
        if not await self._write(job, job.version):
            raise SessionConflict(f"job {job.id} was saved by someone else",
                                  session_id=job.id)
        job.version += 1
        return job

    async def due(self, now: float, *, limit: int = 20) -> list[str]:
        await self._ensure()
        rows = await self.db._fetch(
            self.db._q(f"SELECT id FROM {self.table} WHERE "
                       "(status = 'queued' AND available <= ?) OR "
                       "(status = 'running' AND lease < ?) "
                       "ORDER BY available LIMIT ?"), (now, now, int(limit)))
        return [r["id"] for r in rows]

    async def list(self, *, limit: int = 200) -> list[Job]:
        await self._ensure()
        rows = await self.db._fetch(
            self.db._q(f"SELECT payload, version FROM {self.table} "
                       "ORDER BY created DESC LIMIT ?"), (int(limit),))
        return [j for j in map(self._job, rows) if j is not None]

    async def delete(self, job_id: str) -> None:
        await self._ensure()
        await self.db._execute(self.db._q(f"DELETE FROM {self.table} WHERE id = ?"),
                               (job_id,))

    async def aclose(self) -> None:
        if self.owns_connection:
            await self.db.aclose()
        self._ready = False


# KEYS: the job, what is due, whose lease is out, every job.
# ARGV: expected version, payload, status, available, lease, created, id.
_REDIS_SAVE = """
local held = redis.call('HGET', KEYS[1], 'version')
if (held == false and ARGV[1] == '0') or (held == ARGV[1]) then
  redis.call('HSET', KEYS[1], 'version', tostring(tonumber(ARGV[1]) + 1),
             'payload', ARGV[2])
  redis.call('ZADD', KEYS[4], ARGV[6], ARGV[7])
  if ARGV[3] == 'queued' then
    redis.call('ZADD', KEYS[2], ARGV[4], ARGV[7])
    redis.call('ZREM', KEYS[3], ARGV[7])
  elseif ARGV[3] == 'running' then
    redis.call('ZADD', KEYS[3], ARGV[5], ARGV[7])
    redis.call('ZREM', KEYS[2], ARGV[7])
  else
    redis.call('ZREM', KEYS[2], ARGV[7])
    redis.call('ZREM', KEYS[3], ARGV[7])
  end
  return 1
end
return 0
"""


class RedisJobStore(JobStore):
    """Queued runs in Redis, over the Redis memory backend's client.

    Each job is a hash. Two sorted sets say what is due (scored by when it is
    available) and whose lease is out (scored by when it ends), so finding work
    is two range reads; the version check, the write and both sets change in
    one Lua script. A stream carries a line for each job queued, so an idle
    worker blocks on it rather than polling.
    """

    def __init__(self, redis: Any, *, prefix: str | None = None) -> None:
        self.redis = redis
        self.prefix = (prefix or redis.prefix).rstrip(":")
        self._seen = "$"

    def _keys(self, job_id: str) -> tuple[str, str, str, str]:
        p = self.prefix
        return (f"{p}:job:{job_id}", f"{p}:jobs:due", f"{p}:jobs:leases",
                f"{p}:jobs:all")

    @property
    def _stream(self) -> str:
        return f"{self.prefix}:jobs:wake"

    async def load(self, job_id: str) -> Job | None:
        client = await self.redis._ensure()
        row = await client.hgetall(self._keys(job_id)[0])
        if not row or "payload" not in row:
            return None
        try:
            found = Job(**json.loads(row["payload"]))
        except (TypeError, ValueError):
            return None
        found.version = int(row.get("version") or 0)
        return found

    async def _write(self, job: Job, expect: int) -> bool:
        client = await self.redis._ensure()
        done = await client.eval(
            _REDIS_SAVE, 4, *self._keys(job.id), str(expect), job._payload(),
            job.status, repr(job.available_at), repr(job.lease_until),
            repr(job.created), job.id)
        if int(done) == 1 and job.status == "queued":
            await client.xadd(self._stream, {"job": job.id}, maxlen=1000,
                              approximate=True)
        return int(done) == 1

    async def create(self, job: Job) -> Job:
        if not await self._write(job, 0):
            raise SessionConflict(f"job {job.id} already exists", session_id=job.id)
        job.version = 1
        return job

    async def save(self, job: Job) -> Job:
        if not await self._write(job, job.version):
            raise SessionConflict(f"job {job.id} was saved by someone else",
                                  session_id=job.id)
        job.version += 1
        return job

    async def due(self, now: float, *, limit: int = 20) -> list[str]:
        client = await self.redis._ensure()
        _, due, leases, _ = self._keys("")
        ready = await client.zrangebyscore(due, "-inf", repr(now), start=0, num=limit)
        lapsed = await client.zrangebyscore(leases, "-inf", f"({now!r}",
                                            start=0, num=limit)
        return [*ready, *(i for i in lapsed if i not in ready)][:limit]

    async def list(self, *, limit: int = 200) -> list[Job]:
        client = await self.redis._ensure()
        ids = await client.zrevrange(self._keys("")[3], 0, limit - 1)
        found = [await self.load(i) for i in ids]
        return [j for j in found if j is not None]

    async def delete(self, job_id: str) -> None:
        client = await self.redis._ensure()
        key, due, leases, every = self._keys(job_id)
        await client.delete(key)
        for index in (due, leases, every):
            await client.zrem(index, job_id)

    async def wait(self, timeout: float) -> None:
        client = await self.redis._ensure()
        got = await client.xread({self._stream: self._seen}, count=1,
                                 block=max(1, int(timeout * 1000)))
        for _, entries in got or []:
            if entries:
                self._seen = entries[-1][0]

    async def aclose(self) -> None:
        if self.owns_connection:
            await self.redis.aclose()


def job_store(target: Any, **options: Any) -> JobStore:
    """A job store from a connection string, a session store or a memory
    backend you already have.

        job_store("redis://cache:6379/0")
        job_store("postgresql://user:pass@host/agents", table="runs")
        job_store(harness.sessions)          # beside the chats
    """
    if isinstance(target, JobStore):
        return target
    from urllib.parse import urlparse

    from .session import FileSessionStore, InMemorySessionStore, SessionStore

    borrowed = isinstance(target, SessionStore)
    if isinstance(target, InMemorySessionStore):
        return MemoryJobStore()
    if isinstance(target, FileSessionStore):
        # Chats as files: the queue is a SQLite file beside them, where a claim
        # is safe between processes.
        target = f"sqlite:///{target.root.parent / 'jobs.db'}"
        borrowed = False
    if borrowed:
        backend = getattr(target, "db", None) or getattr(target, "redis", None)
        if backend is None:
            raise ConfigurationError(
                f"{type(target).__name__} cannot hold a job queue; keep the "
                "sessions in SQL or Redis, or pass jobs= a URL of its own")
        target = backend
    elif isinstance(target, str):
        if urlparse(target).scheme.lower() == "memory":
            return MemoryJobStore()
        from ..memory.providers import memory_provider

        keep = {k: options.pop(k) for k in ("table", "prefix") if k in options}
        target = memory_provider(target, **options)
        options = keep
    if hasattr(target, "_execute") and hasattr(target, "_fetch"):
        store: JobStore = SQLJobStore(target, **options)
    elif type(target).__name__ == "RedisMemory" or (
            hasattr(target, "_ensure") and hasattr(target, "prefix")
            and not hasattr(target, "_execute")):
        store = RedisJobStore(target, **options)
    else:
        raise ConfigurationError(
            f"{type(target).__name__} cannot hold a job queue; use SQL (SQLite, "
            "PostgreSQL, MySQL) or Redis — or write a JobStore")
    store.owns_connection = not borrowed
    return store


# ----------------------------------------------------------------------
# the queue
# ----------------------------------------------------------------------
class JobQueue:
    """Where runs wait for a worker, and where workers report back.

    ``store``         where the jobs are kept
    ``lease``         seconds a claim holds without a heartbeat. A worker that
                      stops beating for this long loses the run to another.
    ``max_attempts``  how many times a run may be started — a worker dying
                      counts — before it is marked failed
    ``retry_delay``   seconds before a run that raised is tried again,
                      doubling with each attempt
    """

    def __init__(self, store: JobStore | None = None, *, lease: float = 60.0,
                 max_attempts: int = 3, retry_delay: float = 5.0,
                 audit: Callable[..., Any] | None = None) -> None:
        if lease <= 0:
            raise ConfigurationError("lease must be a positive number of seconds")
        self.store = store or MemoryJobStore()
        self.lease = lease
        self.max_attempts = max(1, max_attempts)
        self.retry_delay = retry_delay
        self.audit = audit
        #: Schedules whose runs come to this queue (`Schedules`). Workers fire
        #: them as they wait for work.
        self.schedules: Any = None

    def _note(self, actor: str, action: str, job: Job, decision: str,
              **detail: Any) -> None:
        if self.audit is None:
            return
        try:
            self.audit(actor, action, target=job.id, decision=decision,
                       run_id=job.run_id, agent=job.agent, **detail)
        except Exception:  # noqa: S110 - an audit sink must not lose a job
            pass

    # ---- the caller's side --------------------------------------------------
    async def submit(self, agent: str, task: str, *, session_id: str | None = None,
                     user_id: str | None = None, tenant_id: str | None = None,
                     delay: float = 0.0, max_attempts: int | None = None,
                     metadata: dict[str, Any] | None = None,
                     budget: Any = None) -> Job:
        """Queue a run of `agent` on `task`. A `session_id` continues that
        conversation; without one the run starts a new one."""
        if not str(agent).strip() or not str(task).strip():
            raise JobError("a job needs an agent and a task")
        now = time.time()
        job = Job(agent=agent, task=task, user_id=user_id, tenant_id=tenant_id,
                  available_at=now + max(0.0, delay),
                  max_attempts=max_attempts or self.max_attempts,
                  metadata=dict(metadata or {}),
                  budget=(budget.model_dump(exclude_none=True)
                          if hasattr(budget, "model_dump") else budget),
                  **({"session_id": session_id} if session_id else {}))
        saved = await self.store.create(job)
        self._note(user_id or "caller", "job_submitted", saved, "queued")
        return saved

    async def get(self, job_id: str, *, user_id: str | None = None,
                  tenant_id: str | None = None) -> Job:
        job = await self.store.load(job_id)
        if job is None or not job.owned_by(user_id, tenant_id):
            raise JobError(f"no job {job_id!r}")
        return job

    async def list(self, *, status: str | None = None, agent: str | None = None,
                   user_id: str | None = None, tenant_id: str | None = None,
                   limit: int = 200) -> list[Job]:
        rows = await self.store.list(limit=limit)
        return [j for j in rows if j.owned_by(user_id, tenant_id)
                and (status is None or j.status == status)
                and (agent is None or j.agent == agent)]

    async def cancel(self, job_id: str, *, by: str = "") -> Job:
        """Cancel a run. One still queued never starts; one running stops at
        its next step, and keeps nothing of that step."""
        def stop(job: Job) -> Any:
            if job.finished:
                raise JobError(f"job {job.id} is already {job.status}")
            if job.status == "queued":
                job.status = "cancelled"
                job.history.append({"event": "cancelled", "by": by, "at": time.time()})
            else:
                job.cancel_requested = True
            return None

        cancelled = await self.store.change(job_id, stop)
        self._note(by or "caller", "job_cancelled", cancelled, cancelled.status)
        return cancelled

    async def wait(self, job_id: str, *, timeout: float | None = None,
                   poll: float = 0.2) -> Job:
        """The job once it has finished — done, failed or cancelled."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            job = await self.get(job_id)
            if job.finished:
                return job
            if deadline is not None and time.monotonic() >= deadline:
                raise asyncio.TimeoutError(f"job {job_id} is still {job.status}")
            await asyncio.sleep(poll)

    # ---- the worker's side ----------------------------------------------------
    async def claim(self, worker: str, *, agents: Any = None) -> Job | None:
        """Take one run that is due — new, waiting to be tried again, or left
        by a worker whose lease ran out. Only one taker gets each."""
        now = time.time()
        for job_id in await self.store.due(now):
            taken: list[Job] = []

            def take(job: Job, taken: list[Job] = taken) -> Any:
                now = time.time()
                if agents is not None and job.agent not in agents:
                    return False
                lapsed = job.status == "running" and job.lease_until < now
                if not ((job.status == "queued" and job.available_at <= now)
                        or lapsed):
                    return False
                if lapsed:
                    job.history.append({"event": "lease_lapsed", "worker": job.worker,
                                        "at": now})
                if job.cancel_requested:
                    job.status, job.worker, job.token = "cancelled", "", ""
                    return None
                if job.attempts >= job.max_attempts:
                    job.status = "failed"
                    job.error = job.error or (
                        f"started {job.attempts} times and never finished — its "
                        "worker stopped each time")
                    job.worker, job.token = "", ""
                    return None
                job.status, job.worker, job.token = "running", worker, new_id("claim")
                job.attempts += 1
                job.lease_until = now + self.lease
                job.history.append({"event": "claimed", "worker": worker, "at": now,
                                    "attempt": job.attempts,
                                    "from_step": (job.checkpoint or {}).get("step", 0)})
                taken.append(job)
                return None

            try:
                record = await self.store.change(job_id, take)
            except JobError:
                continue                         # gone, or it kept changing: next
            if taken and record.token == taken[-1].token:
                self._note(worker, "job_claimed", record, "running",
                           attempt=record.attempts,
                           from_step=(record.checkpoint or {}).get("step", 0))
                return record
            if record.status == "failed" and not taken:
                self._note("system", "job_failed", record, "failed", error=record.error)
        return None

    def _holding(self, job: Job, action: Callable[[Job], Any]) -> Callable[[Job], Any]:
        """An edit that only goes in while this claim still holds the job."""
        def edit(record: Job) -> Any:
            if record.token != job.token or record.status != "running":
                raise LeaseLost(f"job {job.id} is no longer held by {job.worker}")
            return action(record)
        return edit

    async def _held_change(self, job: Job, action: Callable[[Job], Any]) -> Job:
        record = await self.store.change(job.id, self._holding(job, action))
        job.version = record.version
        return record

    async def heartbeat(self, job: Job) -> Job:
        """Renew the lease. Raises `LeaseLost` if the run was taken over, and
        `JobCancelled` if somebody cancelled it."""
        def renew(record: Job) -> None:
            record.lease_until = time.time() + self.lease

        record = await self._held_change(job, renew)
        if record.cancel_requested:
            raise JobCancelled(job.id)
        return record

    async def checkpoint(self, job: Job, state: dict[str, Any]) -> Job:
        """Write how far the run has got, and renew the lease."""
        def keep(record: Job) -> None:
            record.checkpoint = state
            record.lease_until = time.time() + self.lease

        record = await self._held_change(job, keep)
        if record.cancel_requested:
            raise JobCancelled(job.id)
        return record

    async def finish(self, job: Job, result: dict[str, Any], *,
                     status: JobStatus = "done", error: str = "") -> Job:
        def close(record: Job) -> None:
            record.status, record.result, record.error = status, result, error
            record.lease_until, record.token = 0.0, ""
            record.history.append({"event": status, "worker": job.worker,
                                   "at": time.time()})
            # The conversation is in the session now; the job keeps how it ended.
            record.checkpoint = None

        record = await self._held_change(job, close)
        self._note(job.worker, f"job_{status}", record, status,
                   **({"error": error[:200]} if error else {}))
        return record

    async def fail(self, job: Job, error: str, *, retry: bool = True) -> Job:
        """A run that raised. Tried again later from its last checkpoint while
        attempts are left; otherwise marked failed."""
        def again(record: Job) -> None:
            now = time.time()
            record.error = error
            record.history.append({"event": "raised", "worker": job.worker,
                                   "at": now, "error": error[:300]})
            record.lease_until, record.token, record.worker = 0.0, "", ""
            if retry and record.attempts < record.max_attempts:
                record.status = "queued"
                record.available_at = now + self.retry_delay * 2 ** (record.attempts - 1)
            else:
                record.status = "failed"

        record = await self._held_change(job, again)
        self._note(job.worker, "job_raised", record, record.status, error=error[:200])
        return record

    async def release(self, job: Job) -> Job:
        """Give a run back unfinished — a worker shutting down — so another
        picks it up from its last checkpoint at once. Not counted as an attempt."""
        def back(record: Job) -> None:
            record.status, record.worker, record.token = "queued", "", ""
            record.lease_until, record.available_at = 0.0, time.time()
            record.attempts = max(0, record.attempts - 1)
            record.history.append({"event": "released", "worker": job.worker,
                                   "at": time.time()})

        return await self._held_change(job, back)


# ----------------------------------------------------------------------
# the worker
# ----------------------------------------------------------------------
@dataclass
class _Pickup:
    """What a run picked up from a checkpoint looks like to the agent loop —
    the same shape a run picked up from an approval has."""

    id: str
    step: int
    usage: Usage
    session_version: int
    #: True: the checkpoint is the model's choice of tools, so the step is
    #: finished by running them. False: the step starts afresh.
    finish: bool
    done: list[Any] = field(default_factory=list)
    calls: list[Any] = field(default_factory=list)
    waited_for: str = "another worker"
    #: The depth the run was working at, when its mode chose one.
    depth: str = ""


AgentSource = Mapping[str, Any] | Callable[[Job], Any]


class Worker:
    """Takes runs off a queue and runs them, as many at once as `concurrency`.

        worker = Worker(harness.jobs, {"support": support, "billing": billing})
        await worker.serve()                 # until stop() or cancelled

    ``agents``       the agents this worker can run, by name — or a function
                     `make(job) -> Agent`, for an agent built per job (per user,
                     say). A worker only claims runs for agents it has.
    ``heartbeat``    seconds between lease renewals; a third of the lease by
                     default
    ``poll``         seconds to wait for work when there is none
    ``tick``         seconds between looks at the queue's schedules, to queue
                     the runs that are due; 0 leaves schedules to someone else
    """

    def __init__(self, queue: JobQueue, agents: AgentSource, *, name: str | None = None,
                 concurrency: int = 1, heartbeat: float | None = None,
                 poll: float = 1.0, tick: float = 1.0) -> None:
        self.queue = queue
        self.agents = agents
        self.name = name or f"{socket.gethostname()}:{os.getpid()}:{new_id('w')[-6:]}"
        self.concurrency = max(1, concurrency)
        self.heartbeat_every = heartbeat or queue.lease / 3
        self.poll = poll
        self._running: dict[str, asyncio.Task[Any]] = {}
        self._stopping = asyncio.Event()
        self.finished = 0
        self.tick_every = tick
        self._ticked = 0.0

    def _names(self) -> Any:
        return set(self.agents) if isinstance(self.agents, Mapping) else None

    async def _agent(self, job: Job) -> Any:
        if isinstance(self.agents, Mapping):
            agent = self.agents.get(job.agent)
            if agent is None:
                raise JobError(f"worker {self.name} has no agent {job.agent!r}")
            return agent
        made = self.agents(job)
        return await made if inspect.isawaitable(made) else made

    async def run_one(self) -> Job | None:
        """Claim one run and carry it to the end. None if nothing was due."""
        job = await self.queue.claim(self.name, agents=self._names())
        if job is None:
            return None
        return await self._carry(job)

    async def serve(self, *, max_jobs: int | None = None) -> None:
        """Keep taking runs until `stop()` — or `max_jobs` have finished."""
        while not self._stopping.is_set():
            if max_jobs is not None and self.finished >= max_jobs:
                break
            await self.tick()
            if len(self._running) < self.concurrency:
                job = await self.queue.claim(self.name, agents=self._names())
                if job is not None:
                    task = asyncio.create_task(self._carry(job))
                    self._running[job.id] = task
                    task.add_done_callback(lambda _t, i=job.id: self._running.pop(i, None))
                    continue
            waits = [asyncio.create_task(self.queue.store.wait(self.poll)),
                     asyncio.create_task(self._stopping.wait()),
                     *self._running.values()]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for extra in waits[:2]:
                    extra.cancel()
        if self._running:
            await asyncio.gather(*self._running.values(), return_exceptions=True)

    async def tick(self) -> list[Job]:
        """Queue the scheduled runs that are due — at most every `tick`
        seconds. Every worker does it; each run is queued once."""
        schedules = getattr(self.queue, "schedules", None)
        if schedules is None or not self.tick_every:
            return []
        now = time.monotonic()
        if now - self._ticked < self.tick_every:
            return []
        self._ticked = now
        try:
            return await schedules.tick()
        except Exception:  # noqa: BLE001 - a bad schedule must not stop the worker
            return []

    async def stop(self, *, release: bool = True) -> None:
        """Stop taking runs. With `release`, runs in progress are given back to
        the queue at once, to carry on elsewhere from their last checkpoint;
        without it, they are left to finish."""
        self._stopping.set()
        if release:
            for task in list(self._running.values()):
                task.cancel()
            if self._running:
                await asyncio.gather(*self._running.values(), return_exceptions=True)

    async def _carry(self, job: Job) -> Job | None:
        """Run a claimed job to its end, with heartbeats beside it."""
        current = {"job": job}
        run = asyncio.create_task(self._execute(job, current))

        async def beat() -> None:
            while True:
                await asyncio.sleep(self.heartbeat_every)
                try:
                    current["job"] = await self.queue.heartbeat(current["job"])
                except (LeaseLost, JobCancelled) as exc:
                    current["lost"] = exc
                    run.cancel()
                    return
                except Exception:  # noqa: S112 - one missed beat is not fatal
                    continue

        beating = asyncio.create_task(beat())
        try:
            return await run
        except JobCancelled:
            return await self._close_cancelled(current["job"])
        except LeaseLost:
            return None                          # taken over: not ours to report
        except asyncio.CancelledError:
            lost = current.get("lost")
            if isinstance(lost, JobCancelled):
                return await self._close_cancelled(current["job"])
            if lost is not None:
                return None                      # taken over: not ours to report
            if self._stopping.is_set():
                try:
                    await asyncio.shield(self.queue.release(current["job"]))
                except (LeaseLost, Exception):  # noqa: S110
                    pass
                return None
            raise
        finally:
            beating.cancel()
            self.finished += 1

    async def _close_cancelled(self, job: Job) -> Job | None:
        try:
            return await self.queue.finish(job, {"stop_reason": "cancelled"},
                                           status="cancelled")
        except LeaseLost:
            return None

    async def _execute(self, job: Job, current: dict[str, Any]) -> Job | None:
        from .session import Session

        try:
            agent = await self._agent(job)
        except Exception as exc:
            return await self.queue.fail(job, f"{type(exc).__name__}: {exc}",
                                         retry=False)
        sessions = agent.harness.sessions
        point = job.checkpoint
        session_id = (point or {}).get("session_id") or job.session_id
        try:
            session = await sessions.load(session_id)
        except ConfigurationError:
            session = Session(id=session_id, agent=agent.name, user_id=job.user_id,
                              tenant_id=job.tenant_id)
        if not session.owned_by(job.user_id, job.tenant_id):
            return await self.queue.fail(
                job, f"session {session_id} belongs to someone else", retry=False)

        async def keep(*, stage: str, step: int, history: list[Message], usage: Usage,
                       notebook: Any, session: Any, depth: str = "") -> None:
            state = {"stage": stage, "step": step, "depth": depth,
                     "messages": [m.model_dump(mode="json") for m in history],
                     "usage": usage.model_dump(mode="json"),
                     "notebook": notebook.dump() if notebook is not None else None,
                     "session_id": session.id,
                     "session_version": session.version}
            current["job"] = await self.queue.checkpoint(current["job"], state)

        options: dict[str, Any] = {"session": session, "run_id": job.run_id,
                                   "_durable": keep}
        if job.budget:
            from .budget import Budget, BudgetGuard

            # The job's ceilings and the agent's own, the stricter of each,
            # under the harness's.
            mine = agent.budget.model_dump(exclude_none=True) if agent.budget else {}
            merged = dict(mine)
            for key, value in job.budget.items():
                held = mine.get(key)
                merged[key] = (min(held, value) if isinstance(held, (int, float))
                               and isinstance(value, (int, float))
                               and not isinstance(value, bool) else value)
            options["guard"] = BudgetGuard(Budget(**merged), parent=agent.harness.guard)
        if point:
            from ..modes import Notebook

            options["messages"] = [Message(**m) for m in point.get("messages") or []]
            if point.get("notebook"):
                options["notebook"] = Notebook.load(point["notebook"])
            options["_resume"] = _Pickup(
                id=job.id, step=int(point.get("step") or 1),
                usage=Usage(**(point.get("usage") or {})),
                session_version=int(point.get("session_version") or 0),
                finish=point.get("stage") == "decided",
                depth=str(point.get("depth") or ""))
        result = None
        try:
            async for event in agent._drive(job.task, **options):
                if event.type == "run_end":
                    result = event.data.get("result")
        except (LeaseLost, JobCancelled):
            raise
        except Exception as exc:
            return await self.queue.fail(current["job"], f"{type(exc).__name__}: {exc}")
        if result is None:  # pragma: no cover - the loop always emits run_end
            return await self.queue.fail(current["job"], "the run produced no result")
        approval = getattr(getattr(result, "approval", None), "id", "")
        summary = {"stop_reason": result.stop_reason, "output": result.output,
                   "error": result.error, "session_id": result.session_id,
                   "steps": result.steps, "cost_usd": result.cost_usd,
                   "usage": result.usage.model_dump(mode="json"),
                   **({"approval": approval} if approval else {}),
                   **({"warnings": result.warnings} if result.warnings else {})}
        return await self.queue.finish(
            current["job"], summary, status="failed" if result.error else "done",
            error=result.error or "")
