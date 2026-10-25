"""Runs on a timetable: cron, RRULE or a single time — queued as jobs when due.

    harness = Harness(sessions="postgresql://…", jobs=True)
    await harness.schedules.add("reporter", "Write the daily summary.",
                                cron="0 9 * * 1-5", timezone="Europe/London",
                                budget=Budget(max_usd=0.50), max_total_usd=20)

    await Worker(harness.jobs, {"reporter": reporter}).serve()   # also fires them

A schedule is a record in the session database. It does not run anything
itself: when it is due, it is turned into an ordinary queued job, and the
workers that already run queued jobs run it — so a scheduled run has every
property a queued run has. Every worker looks at the schedules as it waits for
work; a schedule is fired by taking it in a write the store refuses to a second
taker, so ten workers fire it once.

What happens when it could not fire on time (every worker was down) is the
`missed` policy; what happens when it is due while its last run is still going
is the `overlap` policy; and what it may spend — per run and in all — is its
budget. When it has spent its `max_total_usd`, it stops.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..errors import ConfigurationError, HarnessError
from ..types import new_id
from .approvals import change_record
from .recurrence import Recurrence, recurrence
from .session import Session, SessionStore

__all__ = ["Schedule", "ScheduleStore", "MemoryScheduleStore", "SessionScheduleStore",
           "Schedules", "ScheduleError"]

UTC = timezone.utc
Missed = Literal["skip", "run_once", "run_all"]
Overlap = Literal["skip", "allow", "replace"]


class ScheduleError(HarnessError):
    """A schedule could not be found, made or changed."""


class Schedule(BaseModel):
    """A run to queue on a timetable, and how it has gone so far."""

    id: str = Field(default_factory=lambda: new_id("sch"))
    name: str = ""
    agent: str
    task: str
    #: One of the three: a cron expression, an RFC 5545 RRULE, or one time.
    cron: str | None = None
    rrule: str | None = None
    at: float | None = None
    timezone: str = "UTC"
    #: Where an RRULE counts from, when it has no DTSTART of its own.
    start: float | None = None
    user_id: str | None = None
    tenant_id: str | None = None
    #: Every run continues this conversation. None: each run has its own.
    session_id: str | None = None
    #: Not run after this time, or more than this many times.
    end: float | None = None
    max_runs: int | None = None
    #: An occurrence this many seconds late still counts as on time.
    grace: float = 300.0
    missed: Missed = "run_once"
    overlap: Overlap = "skip"
    #: Ceilings for each run (a `Budget`, as data), and for all runs together.
    budget: dict[str, Any] | None = None
    max_total_usd: float | None = None
    enabled: bool = True
    #: Why it is not enabled any more, when it stopped by itself.
    stopped: str = ""
    next_run: float | None = None
    last_run: float | None = None
    runs: int = 0
    skipped: int = 0
    spent_usd: float = 0.0
    #: Its jobs still being counted (not yet finished), and the latest one.
    open_jobs: list[str] = Field(default_factory=list)
    last_job: str = ""
    #: The last few things that happened: fired, skipped, missed, stopped.
    history: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created: float = Field(default_factory=time.time)
    updated: float = Field(default_factory=time.time)
    version: int = 0

    def recurrence(self) -> Recurrence | None:
        if self.at is not None:
            return None
        start = (datetime.fromtimestamp(self.start or self.created, UTC)
                 if self.rrule else None)
        return recurrence(cron=self.cron, rrule=self.rrule, timezone=self.timezone,
                          start=start)

    def after(self, moment: float) -> float | None:
        """When it is due next after `moment`, within its end and its count."""
        if self.max_runs is not None and self.runs >= self.max_runs:
            return None
        if self.at is not None:
            return self.at if self.at > moment and self.runs == 0 else None
        rule = self.recurrence()
        found = rule.next_after(datetime.fromtimestamp(moment, UTC)) if rule else None
        if found is None:
            return None
        when = found.timestamp()
        return None if self.end is not None and when > self.end else when

    def upcoming(self, count: int = 5, *, now: float | None = None) -> list[datetime]:
        """The next `count` times it is due, in its own time zone."""
        from .recurrence import zone

        out, moment = [], (now or time.time())
        while len(out) < count:
            nxt = self.after(moment)
            if nxt is None:
                break
            out.append(datetime.fromtimestamp(nxt, zone(self.timezone)))
            moment = nxt
        return out

    def owned_by(self, user_id: str | None, tenant_id: str | None) -> bool:
        return ((not self.user_id or not user_id or self.user_id == user_id)
                and (not self.tenant_id or not tenant_id or self.tenant_id == tenant_id))

    def note(self, event: str, **detail: Any) -> None:
        self.history.append({"event": event, "at": time.time(), **detail})
        del self.history[:-50]

    def summary(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"history", "version"})


# ----------------------------------------------------------------------
# stores
# ----------------------------------------------------------------------
class ScheduleStore(ABC):
    """Where schedules are kept. `save` refuses a stale write — what makes a
    schedule fire once however many workers look at it."""

    @abstractmethod
    async def load(self, schedule_id: str) -> Schedule | None: ...

    @abstractmethod
    async def save(self, schedule: Schedule) -> Schedule:
        """Store it if it is still at the version it was loaded at (0: new).
        Raises `SessionConflict` otherwise."""

    @abstractmethod
    async def list(self, *, limit: int = 1000) -> list[Schedule]: ...

    @abstractmethod
    async def delete(self, schedule_id: str) -> None: ...

    async def change(self, schedule_id: str, edit: Callable[[Schedule], Any]) -> Schedule:
        return await change_record(self.load, self.save, schedule_id, edit,
                                   error=ScheduleError, what="schedule")


class MemoryScheduleStore(ScheduleStore):
    """In this process. For tests."""

    def __init__(self) -> None:
        self._held: dict[str, Schedule] = {}

    async def load(self, schedule_id: str) -> Schedule | None:
        held = self._held.get(schedule_id)
        return held.model_copy(deep=True) if held is not None else None

    async def save(self, schedule: Schedule) -> Schedule:
        from ..errors import SessionConflict

        held = self._held.get(schedule.id)
        if (held.version if held is not None else 0) != schedule.version:
            raise SessionConflict(f"schedule {schedule.id} was saved by someone else",
                                  session_id=schedule.id)
        schedule.version += 1
        self._held[schedule.id] = schedule.model_copy(deep=True)
        return schedule

    async def list(self, *, limit: int = 1000) -> list[Schedule]:
        rows = sorted(self._held.values(), key=lambda s: s.created)[:limit]
        return [s.model_copy(deep=True) for s in rows]

    async def delete(self, schedule_id: str) -> None:
        self._held.pop(schedule_id, None)


class SessionScheduleStore(ScheduleStore):
    """Schedules kept in a session store — whichever database the chats are
    in. Each is one row under an agent name of its own, versioned as a chat is."""

    AGENT = "#schedules"

    def __init__(self, sessions: SessionStore, *, prefix: str = "schedule_") -> None:
        self.sessions = sessions
        self.prefix = prefix

    async def load(self, schedule_id: str) -> Schedule | None:
        try:
            session = await self.sessions.load(f"{self.prefix}{schedule_id}")
        except ConfigurationError:
            return None
        return self._schedule(session)

    @staticmethod
    def _schedule(session: Session) -> Schedule | None:
        held = session.metadata.get("schedule")
        if not isinstance(held, dict):
            return None
        try:
            return Schedule(**held, version=session.version)
        except (TypeError, ValueError):
            return None

    async def save(self, schedule: Schedule) -> Schedule:
        saved = await self.sessions.save(Session(
            id=f"{self.prefix}{schedule.id}", agent=self.AGENT,
            title=(schedule.name or schedule.task)[:120], user_id=schedule.user_id,
            tenant_id=schedule.tenant_id, version=schedule.version,
            created=schedule.created,
            metadata={"schedule": schedule.model_dump(mode="json", exclude={"version"})}))
        schedule.version = saved.version
        return schedule

    async def list(self, *, limit: int = 1000) -> list[Schedule]:
        rows = await self.sessions.list(limit=limit, agent=self.AGENT)
        return [s for s in map(self._schedule, rows) if s is not None]

    async def delete(self, schedule_id: str) -> None:
        await self.sessions.delete(f"{self.prefix}{schedule_id}")


# ----------------------------------------------------------------------
# the book
# ----------------------------------------------------------------------
class Schedules:
    """Schedules, and the tick that queues what is due.

    ``store``  where the schedules are kept
    ``queue``  the `JobQueue` their runs go to
    """

    def __init__(self, store: ScheduleStore, queue: Any, *,
                 audit: Callable[..., Any] | None = None,
                 max_catch_up: int = 100) -> None:
        self.store = store
        self.queue = queue
        self.audit = audit
        self.max_catch_up = max_catch_up

    def _note(self, actor: str, action: str, schedule: Schedule, decision: str,
              **detail: Any) -> None:
        if self.audit is None:
            return
        try:
            self.audit(actor, action, target=schedule.id, decision=decision,
                       agent=schedule.agent, **detail)
        except Exception:  # noqa: S110 - an audit sink must not stop a schedule
            pass

    # ---- people --------------------------------------------------------------
    async def add(self, agent: str, task: str, *, cron: str | None = None,
                  rrule: str | None = None, at: datetime | float | None = None,
                  timezone: str = "UTC", start: datetime | float | None = None,
                  name: str = "", user_id: str | None = None,
                  tenant_id: str | None = None, session_id: str | None = None,
                  end: datetime | float | None = None, max_runs: int | None = None,
                  missed: Missed = "run_once", overlap: Overlap = "skip",
                  grace: float = 300.0, budget: Any = None,
                  max_total_usd: float | None = None,
                  metadata: dict[str, Any] | None = None) -> Schedule:
        """Add a schedule. Exactly one of `cron`, `rrule` and `at`.

        ``missed``   when it could not fire on time: "skip" the runs it missed,
                     "run_once" for all of them together, or "run_all" — one
                     run each (up to `max_catch_up`)
        ``overlap``  when it is due and its last run is still queued or
                     running: "skip" this one, "allow" both, or "replace" —
                     cancel the last and start this one
        ``grace``    seconds late an occurrence may be and still be on time
        ``budget``   ceilings for each run; ``max_total_usd`` for all of them —
                     reached, the schedule stops
        """
        given = [x for x in (cron, rrule, at) if x is not None]
        if len(given) != 1:
            raise ConfigurationError("a schedule needs exactly one of cron=, rrule= or at=")
        if not str(agent).strip() or not str(task).strip():
            raise ConfigurationError("a schedule needs an agent and a task")
        stamp = lambda v: v.timestamp() if isinstance(v, datetime) else v  # noqa: E731
        schedule = Schedule(
            name=name, agent=agent, task=task, cron=cron, rrule=rrule, at=stamp(at),
            timezone=timezone, start=stamp(start), user_id=user_id,
            tenant_id=tenant_id, session_id=session_id, end=stamp(end),
            max_runs=max_runs, missed=missed, overlap=overlap, grace=grace,
            budget=(budget.model_dump(exclude_none=True)
                    if hasattr(budget, "model_dump") else budget),
            max_total_usd=max_total_usd, metadata=dict(metadata or {}))
        schedule.recurrence()                  # a bad expression fails here, not later
        schedule.next_run = schedule.after(time.time() - 1e-6)
        if schedule.next_run is None:
            raise ConfigurationError("this schedule would never run")
        await self.store.save(schedule)
        self._note(user_id or "caller", "schedule_added", schedule, "ok",
                   next_run=schedule.next_run)
        return schedule

    async def get(self, schedule_id: str, *, user_id: str | None = None,
                  tenant_id: str | None = None) -> Schedule:
        found = await self.store.load(schedule_id)
        if found is None or not found.owned_by(user_id, tenant_id):
            raise ScheduleError(f"no schedule {schedule_id!r}")
        return found

    async def list(self, *, agent: str | None = None, user_id: str | None = None,
                   tenant_id: str | None = None,
                   enabled: bool | None = None) -> list[Schedule]:
        return [s for s in await self.store.list()
                if s.owned_by(user_id, tenant_id) and (agent is None or s.agent == agent)
                and (enabled is None or s.enabled == enabled)]

    async def pause(self, schedule_id: str) -> Schedule:
        def off(s: Schedule) -> None:
            s.enabled = False
            s.note("paused")
        return await self.store.change(schedule_id, off)

    async def resume(self, schedule_id: str) -> Schedule:
        """Turn it back on, due from now — what it missed while paused is not run."""
        def on(s: Schedule) -> None:
            if s.stopped:
                raise ScheduleError(f"schedule {s.id} stopped: {s.stopped}")
            s.enabled = True
            s.next_run = s.after(time.time())
            s.note("resumed")
        return await self.store.change(schedule_id, on)

    async def delete(self, schedule_id: str) -> None:
        await self.store.delete(schedule_id)

    async def run_now(self, schedule_id: str) -> Any:
        """Queue a run now, outside the timetable — under the same budget."""
        schedule = await self.get(schedule_id)
        job = await self._submit(schedule, time.time(), "run now")
        def counted(s: Schedule) -> None:
            s.open_jobs.append(job.id)
            s.last_job = job.id
            s.note("run_now", job=job.id)
        await self.store.change(schedule_id, counted)
        return job

    # ---- the tick ------------------------------------------------------------
    async def tick(self, now: float | None = None) -> list[Any]:
        """Queue every run that is due. Safe to call from every worker at once:
        each schedule is taken in a write only one of them gets. Returns the
        jobs queued."""
        now = time.time() if now is None else now
        queued: list[Any] = []
        for schedule in await self.store.list():
            if schedule.open_jobs:
                await self._count(schedule.id)
            if schedule.enabled and schedule.next_run is not None \
                    and schedule.next_run <= now:
                queued.extend(await self._fire(schedule.id, now))
        return queued

    async def _count(self, schedule_id: str) -> None:
        """Add what finished runs cost; stop a schedule that has spent its all."""
        finished: dict[str, float] = {}
        held = await self.store.load(schedule_id)
        if held is None:
            return
        for job_id in held.open_jobs:
            try:
                job = await self.queue.get(job_id)
            except Exception:
                finished[job_id] = 0.0           # gone: nothing more to count
                continue
            if job.finished:
                finished[job_id] = float(job.result.get("cost_usd") or 0.0)
        if not finished:
            return

        def add(s: Schedule) -> Any:
            fresh = [j for j in s.open_jobs if j in finished]
            if not fresh:
                return False
            s.spent_usd = round(s.spent_usd + sum(finished[j] for j in fresh), 8)
            s.open_jobs = [j for j in s.open_jobs if j not in finished]
            if (s.max_total_usd is not None and s.spent_usd >= s.max_total_usd
                    and s.enabled):
                s.enabled, s.stopped = False, (
                    f"spent ${s.spent_usd:.4f} of its ${s.max_total_usd:.4f}")
                s.note("stopped", reason=s.stopped)
            return None

        changed = await self.store.change(schedule_id, add)
        if changed.stopped and not changed.enabled:
            self._note("system", "schedule_stopped", changed, "budget",
                       spent=changed.spent_usd)

    async def _fire(self, schedule_id: str, now: float) -> list[Any]:
        plan: dict[str, Any] = {}

        def take(s: Schedule) -> Any:
            # A write refused to this process is tried again from the top: what
            # an earlier try planned must not survive into a later one.
            plan.clear()
            if not s.enabled or s.next_run is None or s.next_run > now:
                return False                     # someone else fired it first
            due: list[float] = []
            moment = s.next_run - 1e-6
            while len(due) < self.max_catch_up + 1:
                nxt = s.after(moment)
                if nxt is None or nxt > now:
                    break
                due.append(nxt)
                moment = nxt
            if not due:
                due = [s.next_run]
            on_time = [t for t in due if now - t <= s.grace]
            missed = len(due) - len(on_time)
            if s.missed == "skip":
                fires = due[-1:] if on_time else []
            elif s.missed == "run_once":
                fires = due[-1:]
            else:
                fires = due[: self.max_catch_up]
            if s.max_runs is not None:
                fires = fires[: max(0, s.max_runs - s.runs)]
            if s.max_total_usd is not None and s.spent_usd >= s.max_total_usd:
                fires = []
            if missed:
                s.note("missed", count=missed, policy=s.missed)
            s.runs += len(fires)
            s.last_run = fires[-1] if fires else s.last_run
            s.next_run = s.after(max(now, due[-1]))
            if s.next_run is None and s.enabled:
                s.enabled, s.stopped = False, "it has no more times to run"
                s.note("finished")
            plan["fires"], plan["missed"] = fires, missed
            plan["schedule"] = s.model_copy(deep=True)
            return None

        try:
            await self.store.change(schedule_id, take)
        except ScheduleError:
            return []
        if "fires" not in plan:
            return []
        schedule: Schedule = plan["schedule"]
        queued, skipped = [], 0
        for when in plan["fires"]:
            job = await self._overlapping(schedule)
            if job is not None:
                skipped += 1
                continue
            job = await self._submit(schedule, when, "on schedule")
            queued.append(job)
            schedule.last_job = job.id

        def record(s: Schedule) -> None:
            s.open_jobs.extend(j.id for j in queued)
            if queued:
                s.last_job = queued[-1].id
            s.skipped += skipped
            # A run that was skipped did not run.
            s.runs -= skipped
            for job in queued:
                s.note("fired", job=job.id)
            if skipped:
                s.note("skipped", count=skipped, reason="its last run is still going")

        await self.store.change(schedule_id, record)
        for job in queued:
            self._note("system", "schedule_fired", schedule, "queued", job=job.id)
        return queued

    async def _overlapping(self, schedule: Schedule) -> Any:
        """The run still going that stops this one, under the overlap policy —
        None when this one may go."""
        if schedule.overlap == "allow" or not schedule.last_job:
            return None
        try:
            last = await self.queue.get(schedule.last_job)
        except Exception:
            return None
        if last.finished:
            return None
        if schedule.overlap == "replace":
            try:
                await self.queue.cancel(last.id, by=f"schedule {schedule.id}")
            except Exception:  # noqa: S110 - it finished in the meantime
                pass
            return None
        return last

    async def _submit(self, schedule: Schedule, when: float, why: str) -> Any:
        return await self.queue.submit(
            schedule.agent, schedule.task, session_id=schedule.session_id,
            user_id=schedule.user_id, tenant_id=schedule.tenant_id,
            budget=schedule.budget,
            metadata={"schedule": schedule.id, "due": when, "why": why,
                      **schedule.metadata})
