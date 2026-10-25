"""The harness core: the shared services every agent in a run depends on.

One `Harness` is created per application (or per run) and passed down to every
sub-agent, so tracing, spend, permissions, caching and workspaces are consistent
across the whole tree instead of being re-invented per agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigurationError
from .guardrails import Guardrails
from .llm_providers.base import Provider
from .memory.base import InMemoryStore, MemoryStore
from .runtime.audit import AuditTrail
from .runtime.budget import Budget, BudgetGuard, RateGuard, RateLimit
from .runtime.cache import ResultCache
from .runtime.checkpoints import Checkpointer
from .runtime.control import StopController
from .runtime.deliverables import DeliverableStore
from .runtime.health import ServiceHealth
from .runtime.hooks import HookEngine
from .runtime.journal import RunJournal
from .runtime.permissions import PolicyGate
from .runtime.replay import Replayer
from .runtime.router import ModelRouter
from .runtime.scheduler import ConcurrencyScheduler
from .runtime.session import InMemorySessionStore, SessionStore
from .runtime.tracing import Tracer, jsonl_exporter
from .runtime.workspace import WorkspaceBroker
from .spec import SpecCompiler

__all__ = ["Harness"]


def _file_jobs(path: Path) -> Any:
    from .runtime.jobs import JobQueue, job_store

    return JobQueue(job_store(f"sqlite:///{path}"))


def _file_approvals(path: Path) -> Any:
    from .runtime.approvals import Approvals, FileApprovalStore

    return Approvals(FileApprovalStore(path))


@dataclass
class Harness:
    """Shared runtime services. Everything has a working default."""

    provider: Provider | str | None = None
    router: ModelRouter = field(default_factory=ModelRouter)
    hooks: HookEngine = field(default_factory=HookEngine)
    policy: PolicyGate = field(default_factory=PolicyGate)
    guardrails: Guardrails = field(default_factory=Guardrails)
    tracer: Tracer = field(default_factory=Tracer)
    journal: RunJournal = field(default_factory=RunJournal)
    cache: ResultCache = field(default_factory=ResultCache)
    scheduler: ConcurrencyScheduler = field(default_factory=ConcurrencyScheduler)
    sessions: SessionStore = field(default_factory=InMemorySessionStore)
    checkpoints: Checkpointer = field(default_factory=lambda: Checkpointer(every=0))
    memory_store: MemoryStore = field(default_factory=InMemoryStore)
    workspaces: WorkspaceBroker = field(default_factory=WorkspaceBroker)
    deliverables: DeliverableStore = field(default_factory=DeliverableStore)
    audit: AuditTrail = field(default_factory=AuditTrail)
    health: ServiceHealth = field(default_factory=ServiceHealth)
    control: StopController = field(default_factory=StopController)
    budget: Budget = field(default_factory=Budget)
    rate_limit: RateLimit = field(default_factory=RateLimit)
    #: An `agent_harness.governance.Governance`, or None. Typed loosely so the
    #: governance package is only imported by those who use it.
    governance: Any = None
    #: Something that turns speech into text and text into speech — an
    #: `agent_harness.voice.OpenAISpeech`, say. A voice agent speaks through it,
    #: and a recording attached for a model that cannot listen is transcribed
    #: by it.
    speech: Any = None
    #: Where a run that needs a person's approval is kept until it is given —
    #: an `Approvals`, an `ApprovalStore`, or True for "in the session store".
    #: With one, a tool that asks and has no approver pauses the run instead of
    #: being refused, and `agent.resume_approval(id)` carries it on.
    approvals: Any = None
    #: Where the limits every replica must share are kept: the requests and
    #: tokens per minute, `budget`'s `max_usd` and `max_tokens`, and each
    #: provider's circuit breaker. A `SharedState`, a URL ("redis://…",
    #: "postgresql://…", "sqlite:///limits.db"), or True for the database the
    #: sessions are in. None: each process keeps its own.
    shared: Any = None
    #: With `shared`, the budget is a total per this many seconds — 86_400 is
    #: per day. None: one total until it is reset.
    budget_period: float | None = None
    #: Keys in the shared store start with this, so harnesses that should not
    #: share limits can share a store.
    shared_scope: str = "harness"
    #: Where runs queued for a worker are kept — a `JobQueue`, a `JobStore`, a
    #: URL, or True for the database the sessions are in. With one,
    #: `agent.submit(task)` queues a run and `Worker` processes carry it out,
    #: picking a run up from its last step if the worker running it dies.
    jobs: Any = None
    _guard: BudgetGuard | None = field(default=None, repr=False)
    _rate: RateGuard | None = field(default=None, repr=False)
    _ledger: Any = field(default=None, repr=False)
    _schedules: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # A connection string is as good as a store: "postgresql://…",
        # "redis://…", "azure://container". Resolved here, connected on first use.
        if isinstance(self.sessions, str):
            from .sessions import session_provider

            self.sessions = session_provider(self.sessions)
        if isinstance(self.memory_store, str):
            from .memory import memory_provider

            self.memory_store = memory_provider(self.memory_store)
        if self.approvals is not None and self.approvals is not False:
            from .runtime.approvals import Approvals, ApprovalStore, SessionApprovalStore

            if self.approvals is True:
                from .runtime.session import FileSessionStore

                # Beside the chats: in the same database — or, for chats kept as
                # files, in a directory next to theirs, where a claim is safe
                # between processes.
                self.approvals = (
                    _file_approvals(self.sessions.root.parent / "approvals")
                    if isinstance(self.sessions, FileSessionStore)
                    else Approvals(SessionApprovalStore(self.sessions)))
            elif isinstance(self.approvals, ApprovalStore):
                self.approvals = Approvals(self.approvals)
            if self.approvals.audit is None:
                self.approvals.audit = self.audit.record
        else:
            self.approvals = None
        if self.shared is not None and self.shared is not False:
            from .runtime.shared import shared_state

            if self.shared is True:
                if isinstance(self.sessions, InMemorySessionStore):
                    raise ConfigurationError(
                        "shared=True keeps the limits where the sessions are, and "
                        "these sessions are in this process only — pass sessions= "
                        "a database, or shared= a URL of its own")
                self.shared = shared_state(self.sessions)
            else:
                self.shared = shared_state(self.shared)
        else:
            self.shared = None
        if self.jobs is not None and self.jobs is not False:
            from .runtime.jobs import JobQueue, job_store

            if not isinstance(self.jobs, JobQueue):
                self.jobs = JobQueue(job_store(
                    self.sessions if self.jobs is True else self.jobs))
            if self.jobs.audit is None:
                self.jobs.audit = self.audit.record
            # Workers fire the schedules kept beside the jobs as they wait.
            _ = self.schedules
        else:
            self.jobs = None
        if self.governance is not None:
            self.governance.attach(self)

    @property
    def guard(self) -> BudgetGuard:
        """The run-wide budget guard. Sub-agents get children of this."""
        if self._guard is None:
            self._guard = BudgetGuard(self.budget)
        return self._guard

    def reset_budget(self, budget: Budget | None = None) -> BudgetGuard:
        self._guard = BudgetGuard(budget or self.budget)
        return self._guard

    @property
    def rate(self) -> RateGuard:
        """Throughput limiter shared by every agent on this harness."""
        if self._rate is None:
            self._rate = RateGuard(self.rate_limit, state=self.shared,
                                   key=f"{self.shared_scope}:rate")
        return self._rate

    @property
    def ledger(self) -> Any:
        """The budget every replica shares — a `SharedBudget` — or None when the
        limits are not shared or the budget has no `max_usd` or `max_tokens`."""
        if self.shared is None or (self.budget.max_usd is None
                                   and self.budget.max_tokens is None):
            return None
        if self._ledger is None or self._ledger.budget is not self.budget:
            from .runtime.shared import SharedBudget

            self._ledger = SharedBudget(self.shared, self.budget,
                                        key=f"{self.shared_scope}:budget",
                                        period=self.budget_period)
        return self._ledger

    @property
    def schedules(self) -> Any:
        """Runs on a timetable — cron, RRULE or one time — kept where the
        sessions are and queued on `jobs` when due. Workers fire them."""
        if self.jobs is None:
            raise ConfigurationError(
                "schedules run through the job queue — pass jobs=True (or a store) "
                "to the Harness")
        if self._schedules is None:
            from .runtime.schedules import Schedules, SessionScheduleStore

            self._schedules = Schedules(SessionScheduleStore(self.sessions), self.jobs,
                                        audit=self.audit.record)
            self.jobs.schedules = self._schedules
        return self._schedules

    def adopt(self, provider: Any) -> Any:
        """Give a provider the shared circuit breaker for its endpoint, so its
        failures count for every replica. A no-op when nothing is shared."""
        if self.shared is None or not isinstance(provider, Provider):
            return provider
        from .llm_providers.resilience import CircuitBreaker
        from .runtime.shared import SharedCircuitBreaker

        circuit = getattr(provider, "circuit", None)
        if type(circuit) is CircuitBreaker:
            where = getattr(provider, "base_url", "") or ""
            provider.circuit = SharedCircuitBreaker(
                self.shared, f"{self.shared_scope}:circuit:{provider.name}:{where}",
                circuit.failure_threshold, circuit.reset_timeout)
        return provider

    @property
    def replayer(self) -> Replayer:
        """Re-run a recorded run, whole or from any prior step."""
        return Replayer(self.checkpoints)

    @property
    def compiler(self) -> SpecCompiler:
        """Turn a sub-agent blueprint into the payload a provider accepts."""
        return SpecCompiler(router=self.router)

    def stop(self, reason: str = "", *, mode: str = "drain",
             requested_by: str = "human") -> Any:
        """Stop every run on this harness. A human is always in charge."""
        state = self.control.stop(reason, mode=mode, requested_by=requested_by)
        self.audit.record(requested_by, "stop", decision=mode, reason=reason)
        return state

    # ---- ready-made configurations ------------------------------------
    @classmethod
    def local(cls, root: str | Path = ".harness", *, trace: bool = True,
              **kwargs: Any) -> Harness:
        """Everything persisted under one directory — the usual production shape."""
        base = Path(root)
        base.mkdir(parents=True, exist_ok=True)
        from .memory.base import FileStore
        from .runtime.session import FileSessionStore

        tracer = Tracer([jsonl_exporter(base / "traces.jsonl")] if trace else [])
        # Anything named here replaces its file-backed default — chats in
        # Postgres and everything else on disk is `Harness.local(sessions=url)`.
        parts: dict[str, Any] = {
            "tracer": tracer,
            "journal": lambda: RunJournal(base / "journal.jsonl"),
            "sessions": lambda: FileSessionStore(base / "sessions"),
            "checkpoints": lambda: Checkpointer(base / "checkpoints", every=1),
            "memory_store": lambda: FileStore(base / "memory"),
            "cache": lambda: ResultCache(path=base / "cache"),
            "workspaces": lambda: WorkspaceBroker(base / "workspaces"),
            "deliverables": lambda: DeliverableStore(base / "deliverables"),
            "audit": lambda: AuditTrail(base / "audit.jsonl"),
            "approvals": lambda: _file_approvals(base / "approvals"),
            "jobs": lambda: _file_jobs(base / "jobs.db"),
        }
        built = {name: (make() if callable(make) and name != "tracer" else make)
                 for name, make in parts.items() if name not in kwargs}
        return cls(**built, **kwargs)

    @classmethod
    def on(cls, url: str, **kwargs: Any) -> Harness:
        """Memory and chat sessions in one database, on one connection pool.

            Harness.on("postgresql://user:pass@host/agents")
            Harness.on("mongodb://host:27017/agents")

        The usual shape for a service with more than one replica: nothing that
        has to be shared lives on a local disk.
        """
        from .memory import memory_provider
        from .sessions import session_provider

        store = memory_provider(url)
        # A run paused for approval, or queued for a worker, is kept beside the
        # chats, in the same database.
        kwargs.setdefault("approvals", True)
        kwargs.setdefault("jobs", True)
        return cls(memory_store=store, sessions=session_provider(store), **kwargs)

    @classmethod
    def testing(cls, provider: Provider | None = None, **kwargs: Any) -> Harness:
        """No disk, no network, no tracing noise."""
        from .llm_providers.fake import FakeProvider

        return cls(provider=provider or FakeProvider(), tracer=Tracer(enabled=False),
                   **kwargs)

    def report(self) -> dict[str, Any]:
        """One glance at the run: spend, cache, concurrency, guardrails."""
        return {
            "budget": self.guard.report(),
            "rate": self.rate.stats(),
            "cache": self.cache.stats(),
            "scheduler": self.scheduler.stats(),
            "guardrails": self.guardrails.report(),
            "health": self.health.snapshot(self.scheduler),
            "control": self.control.report(),
            "deliverables": self.deliverables.manifest(),
            "audit_entries": len(self.audit),
            "journal_entries": len(self.journal.entries),
            "spans": len(self.tracer.spans),
            **({"governance": self.governance.summary()}
               if self.governance is not None else {}),
        }

    async def aclose(self) -> None:
        from .llm_providers import close_all

        if isinstance(self.provider, Provider):
            await self.provider.aclose()
        await close_all()
        await self.workspaces.aclose()
        await self.sessions.aclose()
        if self.shared is not None:
            await self.shared.aclose()
        if self.jobs is not None:
            await self.jobs.store.aclose()
        if self.speech is not None and hasattr(self.speech, "aclose"):
            await self.speech.aclose()
