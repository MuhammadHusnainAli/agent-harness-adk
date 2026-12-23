"""Limits that hold across processes: one rate window, one budget, one circuit.

The store contract runs against the in-process store, SQLite and a stand-in for
the Redis client everywhere, and against real servers when their URLs are set:

    AH_TEST_REDIS_URL=redis://127.0.0.1:56379/0
    AH_TEST_POSTGRES_URL=postgresql://postgres:pw@127.0.0.1:55432/agents
    AH_TEST_MYSQL_URL=mysql://root:pw@127.0.0.1:53306/agents

The point of it — three processes holding one budget and one requests-per-minute
limit — runs for real over a SQLite file.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import httpx
import pytest

from agent_harness import (
    Agent,
    AnthropicProvider,
    Budget,
    FakeProvider,
    Harness,
    ProviderUnavailableError,
    RateLimit,
)
from agent_harness.errors import BudgetExceeded, ConfigurationError
from agent_harness.llm_providers.base import CompletionRequest
from agent_harness.runtime.budget import RateGuard
from agent_harness.runtime.shared import (
    _REDIS_WRITE,
    MemorySharedState,
    RedisSharedState,
    SharedBudget,
    SharedCircuitBreaker,
    SharedWindow,
    SQLSharedState,
    shared_state,
)
from agent_harness.types import Message, ModelResponse, Usage

# --- a stand-in for the Redis client: the commands the store uses, nothing more --------

class FakeRedisClient:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.expires: dict[str, float] = {}

    def _alive(self, key: str) -> dict[str, str] | None:
        if key in self.expires and time.time() >= self.expires[key]:
            self.hashes.pop(key, None)
            self.expires.pop(key, None)
        return self.hashes.get(key)

    async def hgetall(self, key: str) -> dict[str, str]:
        return dict(self._alive(key) or {})

    async def eval(self, script: str, numkeys: int, key: str, *argv: str) -> int:
        assert script == _REDIS_WRITE and numkeys == 1
        expect, value, ttl_ms = argv
        held = (self._alive(key) or {}).get("version")
        if not ((held is None and expect == "0") or held == expect):
            return 0
        self.hashes[key] = {"version": str(int(expect) + 1), "value": value}
        if int(ttl_ms) > 0:
            self.expires[key] = time.time() + int(ttl_ms) / 1000
        else:
            self.expires.pop(key, None)
        return 1

    async def delete(self, key: str) -> None:
        self.hashes.pop(key, None)
        self.expires.pop(key, None)


class FakeRedisMemory:
    prefix = "agent-memory"

    def __init__(self) -> None:
        self.client = FakeRedisClient()

    async def _ensure(self) -> FakeRedisClient:
        return self.client

    async def aclose(self) -> None:
        return None


# --- the contract every store keeps -------------------------------------------------------

async def exercise(state) -> None:
    key = f"contract:{time.time_ns()}"
    assert await state.read(key) == (None, 0)
    assert await state.write(key, {"n": 1}, expect=0)
    assert not await state.write(key, {"n": 9}, expect=0)       # already there
    assert await state.read(key) == ({"n": 1}, 1)
    assert not await state.write(key, {"n": 9}, expect=5)       # a stale version
    assert await state.write(key, {"n": 2}, expect=1)
    assert await state.read(key) == ({"n": 2}, 2)

    # Many writers at once lose nothing: each increment lands exactly once.
    def bump(doc):
        doc = doc or {"n": 0}
        doc["n"] += 1
        return doc, doc["n"]

    seen = await asyncio.gather(*(state.update(key, bump) for _ in range(25)))
    assert sorted(seen) == list(range(3, 28))
    assert (await state.read(key))[0] == {"n": 27}

    # An edit that decides nothing writes nothing.
    version = (await state.read(key))[1]
    assert await state.update(key, lambda doc: (None, "looked")) == "looked"
    assert (await state.read(key))[1] == version

    # A document with a lifetime is forgotten after it.
    brief = f"{key}:brief"
    await state.update(brief, lambda doc: ({"n": 1}, None), ttl=0.2)
    assert (await state.read(brief))[0] == {"n": 1}
    await asyncio.sleep(0.3)
    assert (await state.read(brief))[0] is None
    await state.update(brief, lambda doc: ({"n": 2}, None))      # and taken up again
    assert (await state.read(brief))[0] == {"n": 2}

    await state.delete(key)
    await state.delete(brief)
    assert (await state.read(key))[0] is None


@pytest.mark.parametrize("kind", ["memory", "sqlite", "redis-standin"])
async def test_every_store_keeps_the_contract(kind, tmp_path):
    state = {"memory": lambda: MemorySharedState(),
             "sqlite": lambda: shared_state(f"sqlite:///{tmp_path / 'limits.db'}"),
             "redis-standin": lambda: RedisSharedState(FakeRedisMemory())}[kind]()
    try:
        await exercise(state)
    finally:
        await state.aclose()


def overtake(db, table):
    """Another process writes to every row right after our next update."""
    real = db._execute

    async def execute(sql, params=()):
        changed = await real(sql, params)
        if sql.startswith("UPDATE"):
            db._execute = real
            await real(f"UPDATE {table} SET version = version + 1, rev = 'theirs'")
        return changed

    db._execute = execute


async def test_a_write_that_is_written_over_at_once_still_went_in(tmp_path):
    from agent_harness.runtime.jobs import Job, job_store
    from agent_harness.runtime.session import Session
    from agent_harness.sessions import session_provider

    # Taking it for a lost race would make the change twice: one call, two charges.
    state = shared_state(f"sqlite:///{tmp_path / 'limits.db'}")
    await state.write("k", {"n": 0}, expect=0)
    overtake(state.db, state.table)
    edits = []
    await state.update("k", lambda doc: (edits.append(1) or {"n": doc["n"] + 1}, None))
    assert len(edits) == 1 and (await state.read("k")) == ({"n": 1}, 3)
    await state.aclose()

    jobs = job_store(f"sqlite:///{tmp_path / 'jobs.db'}")
    job = await jobs.create(Job(agent="a", task="t"))
    overtake(jobs.db, jobs.table)
    assert (await jobs.save(job)).version == 2
    await jobs.aclose()

    chats = session_provider(f"sqlite:///{tmp_path / 'chats.db'}")
    session = Session(id="s", agent="a", version=1)
    assert await chats._write(session, 0)
    overtake(chats.db, chats.table)
    session.version = 2
    assert await chats._write(session, 1)
    assert not await chats._write(session, 1)              # a stale version
    await chats.aclose()


@pytest.mark.parametrize("variable, driver", [
    ("AH_TEST_REDIS_URL", "redis"), ("AH_TEST_POSTGRES_URL", "asyncpg"),
    ("AH_TEST_MYSQL_URL", "aiomysql")])
async def test_a_real_database_keeps_the_contract(variable, driver):
    url = os.environ.get(variable)
    if not url:
        pytest.skip(f"set {variable} to run against a real server")
    pytest.importorskip(driver)
    state = shared_state(url)
    try:
        await exercise(state)
        budget = SharedBudget(state, Budget(max_usd=0.05), key=f"live:{time.time_ns()}")
        for _ in range(5):
            await budget.settle(await budget.admit(), Usage(cost_usd=0.01, calls=1))
        with pytest.raises(BudgetExceeded):
            await budget.admit()
        await budget.reset()
    finally:
        await state.aclose()


def test_a_store_from_whatever_names_one(tmp_path):
    from agent_harness.sessions import session_provider

    assert isinstance(shared_state("memory://"), MemorySharedState)
    built = shared_state(f"sqlite:///{tmp_path / 'a.db'}", table="limits")
    assert isinstance(built, SQLSharedState) and built.table == "limits"
    assert built.owns_connection
    sessions = session_provider(f"sqlite:///{tmp_path / 'b.db'}")
    borrowed = shared_state(sessions)
    assert borrowed.db is sessions.db and not borrowed.owns_connection
    assert isinstance(shared_state("redis://h:6379/0"), RedisSharedState)
    with pytest.raises(ConfigurationError, match="cannot hold shared limits"):
        shared_state(session_provider("mongodb://h/db"))
    with pytest.raises(ConfigurationError, match="cannot hold shared limits"):
        shared_state(session_provider(str(tmp_path / "files")))


# --- the rate window ------------------------------------------------------------------------

async def test_the_window_is_one_for_every_limiter_that_shares_it():
    state = MemorySharedState()
    limit = RateLimit(requests_per_minute=3)
    first, second = (SharedWindow(state, limit, window=0.3) for _ in range(2))
    assert [await first.take(), await second.take(), await first.take()] == [0, 0, 0]
    delay = await second.take()
    assert 0 < delay <= 0.3                            # the fourth waits, whoever asks
    assert (await first.count())["requests"] == 3
    await asyncio.sleep(delay + 0.01)
    assert await second.take() == 0


async def test_tokens_per_minute_are_shared_too():
    state = MemorySharedState()
    window = SharedWindow(state, RateLimit(tokens_per_minute=100), window=0.3)
    assert await window.take(60) == 0
    await window.record(30)                            # what the call really used
    assert (await window.count())["tokens"] == 90
    assert await window.take(20) > 0
    assert await window.take(10) == 0


async def test_a_rate_guard_on_shared_state_paces_across_guards():
    state = MemorySharedState()
    guards = [RateGuard(RateLimit(requests_per_minute=2), window=0.2, state=state)
              for _ in range(2)]
    started = time.monotonic()
    await asyncio.gather(*(g.acquire() for g in guards * 2))      # four, two allowed
    assert time.monotonic() - started >= 0.15
    assert sum(g.waits for g in guards) >= 2
    assert guards[0].stats()["shared"] is True


# --- the budget -----------------------------------------------------------------------------

def cost(usd: float, tokens: int = 10) -> Usage:
    return Usage(input_tokens=tokens, cost_usd=usd, calls=1)


async def test_one_budget_for_every_process():
    state = MemorySharedState()
    budget = Budget(max_usd=0.03)
    here, there = SharedBudget(state, budget), SharedBudget(state, budget)
    for ledger in (here, there, here):
        await ledger.settle(await ledger.admit(), cost(0.01))
    with pytest.raises(BudgetExceeded, match=r"\$0.0300 of \$0.0300 across every process"):
        await there.admit()
    assert (await here.spent())["calls"] == 3


async def test_a_lone_call_may_cross_the_ceiling_but_calls_in_flight_may_not_pile_on():
    state = MemorySharedState()
    ledger = SharedBudget(state, Budget(max_usd=0.05))
    for _ in range(4):
        await ledger.settle(await ledger.admit(), cost(0.01))     # 0.04 spent
    first = await ledger.admit()            # alone: may be the call that crosses
    # Another would bring spent + in flight + its own to 0.06: refused while the
    # first is out, however many replicas ask.
    with pytest.raises(BudgetExceeded, match="with 1 calls in flight"):
        await ledger.admit()
    await ledger.settle(first, cost(0.01))
    with pytest.raises(BudgetExceeded):
        await ledger.admit()
    assert (await ledger.spent())["usd"] == pytest.approx(0.05)


async def test_a_hold_from_a_process_that_died_lapses():
    state = MemorySharedState()
    ledger = SharedBudget(state, Budget(max_usd=0.02), hold_for=0.1)
    await ledger.settle(await ledger.admit(), cost(0.01))
    await ledger.admit()                                   # never settled
    with pytest.raises(BudgetExceeded):
        await ledger.admit()
    await asyncio.sleep(0.15)
    await ledger.admit()


async def test_a_budget_per_period_and_a_reset():
    state = MemorySharedState()
    daily = SharedBudget(state, Budget(max_tokens=20), period=0.2)
    await daily.settle(await daily.admit(), cost(0, tokens=20))
    with pytest.raises(BudgetExceeded, match="20 of 20 tokens"):
        await daily.admit()
    await asyncio.sleep(0.25)                              # a new period
    await daily.settle(await daily.admit(), cost(0, tokens=20))
    await daily.reset()
    assert (await daily.spent())["tokens"] == 0
    with pytest.raises(ConfigurationError, match="needs max_usd or max_tokens"):
        SharedBudget(state, Budget(max_steps=3))


# --- the circuit ------------------------------------------------------------------------------

async def test_failures_anywhere_open_the_circuit_everywhere():
    state = MemorySharedState()
    here, there = (SharedCircuitBreaker(state, "c", failure_threshold=2,
                                        reset_timeout=0.1) for _ in range(2))
    await here.arecord(False)
    await there.arecord(False)                              # two, from two processes
    assert not await here.aallow() and not await there.aallow()
    assert here.state == "open" and 0 < here.retry_in() <= 0.1

    await asyncio.sleep(0.12)
    # Half open: one process probes; the other waits for the answer.
    assert await there.aallow()
    assert not await here.aallow()
    await there.arecord(True)
    assert await here.aallow() and here.state == "closed"


async def test_a_probe_that_never_finished_is_given_back():
    state = MemorySharedState()
    here, there = (SharedCircuitBreaker(state, "c", failure_threshold=1,
                                        reset_timeout=0.1) for _ in range(2))
    await here.arecord(False)
    await asyncio.sleep(0.12)
    assert await here.aallow()
    await here.arelease()                                   # cancelled mid-call
    assert await there.aallow()
    await there.arecord(False)                              # the probe failed
    assert not await here.aallow()
    await here.reset_shared()
    assert await there.aallow()


ANTHROPIC_OK = {"model": "claude-opus-5", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "hi"}],
                "usage": {"input_tokens": 3, "output_tokens": 1}}


def counting(status: int):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if status == 200:
            return httpx.Response(200, json=ANTHROPIC_OK)
        return httpx.Response(status, json={"error": {"message": "down"}})

    return calls, httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_a_provider_on_one_replica_trips_the_circuit_for_another():
    state = MemorySharedState()
    request = CompletionRequest(model="claude-opus-5", messages=[Message.user("x")])
    failing, client_a = counting(503)
    healthy, client_b = counting(200)
    a = Harness.testing(shared=state).adopt(AnthropicProvider(
        api_key="k", client=client_a, max_retries=0))
    b = Harness.testing(shared=state).adopt(AnthropicProvider(
        api_key="k", client=client_b, max_retries=0))
    assert isinstance(a.circuit, SharedCircuitBreaker) and a.circuit.key == b.circuit.key
    for _ in range(a.circuit.failure_threshold):
        with pytest.raises(ProviderUnavailableError):
            await a.complete(request)
    # Replica B never saw a failure, and still does not call the dead endpoint.
    with pytest.raises(ProviderUnavailableError, match="circuit is open"):
        await b.complete(request)
    assert healthy == [] and b.health()["circuit"] == "open"
    assert len(failing) == a.circuit.failure_threshold


def test_nothing_is_adopted_or_shared_unless_asked():
    harness = Harness.testing()
    provider = AnthropicProvider(api_key="k")
    assert harness.adopt(provider).circuit.__class__.__name__ == "CircuitBreaker"
    assert harness.shared is None and harness.ledger is None
    assert harness.rate.shared is None
    with pytest.raises(ConfigurationError, match="in this process only"):
        Harness(shared=True)


async def test_shared_true_keeps_the_limits_beside_the_chats(tmp_path):
    harness = Harness.on(f"sqlite:///{tmp_path / 'agents.db'}", shared=True,
                         budget=Budget(max_usd=1), budget_period=3600)
    assert harness.shared.db is harness.sessions.db
    assert harness.ledger.period == 3600 and harness.rate.shared is not None
    await harness.ledger.settle(await harness.ledger.admit(), cost(0.5))
    assert (await harness.ledger.spent())["usd"] == 0.5
    await harness.aclose()


# --- through an agent -------------------------------------------------------------------------

def priced(usd: float):
    def reply(request):
        return ModelResponse(message=Message.assistant("ok"), stop_reason="end_turn",
                             usage=Usage(input_tokens=5, output_tokens=5, calls=1,
                                         cost_usd=usd), model="fake", provider="fake")
    return reply


async def test_two_harnesses_stop_at_one_shared_budget():
    state = MemorySharedState()
    agents = [Agent("a", memory=False, harness=Harness.testing(
        FakeProvider([priced(0.01)], loop=True), shared=state, budget=Budget(max_usd=0.05)))
        for _ in range(2)]
    stops = []
    for n in range(8):
        result = await agents[n % 2].run("go")
        stops.append(result.stop_reason)
    assert stops.count("end_turn") == 5 and stops[-1] == "budget"
    ledger = agents[0].harness.ledger
    assert (await ledger.spent())["usd"] == pytest.approx(0.05)
    assert "[The budget shared by every process is exceeded — usd 0.05 of 0.05." in (
        await agents[1].run("go")).output


# --- three processes ----------------------------------------------------------------------------

SPENDER = """
import asyncio, sys
from agent_harness import Agent, Budget, FakeProvider, Harness
from agent_harness.types import Message, ModelResponse, Usage

class Slow(FakeProvider):
    async def complete(self, req):
        await asyncio.sleep(0.005)
        return await super().complete(req)

def reply(req):
    return ModelResponse(message=Message.assistant("ok"), stop_reason="end_turn",
                         usage=Usage(input_tokens=5, output_tokens=5, calls=1,
                                     cost_usd=0.01), model="fake", provider="fake")

async def main():
    provider = Slow([reply], loop=True)
    harness = Harness.testing(provider, shared=sys.argv[1], budget=Budget(max_usd=0.3))
    agent = Agent("spender", memory=False, harness=harness)
    while (await agent.run("go")).stop_reason != "budget":
        pass
    print(len(provider.requests))
    await harness.aclose()

print("ready", flush=True)
sys.stdin.readline()
asyncio.run(main())
"""

PACER = """
import asyncio, json, sys, time
from agent_harness import RateLimit
from agent_harness.runtime.budget import RateGuard
from agent_harness.runtime.shared import shared_state

async def main():
    guard = RateGuard(RateLimit(requests_per_minute=4), window=0.5,
                      state=shared_state(sys.argv[1]), key="pace")
    taken = []
    for _ in range(6):
        await guard.acquire()
        taken.append(time.time())
    print(json.dumps(taken))

print("ready", flush=True)
sys.stdin.readline()
asyncio.run(main())
"""


async def run_three(script: str, url: str) -> list[str]:
    workers = [await asyncio.create_subprocess_exec(
        sys.executable, "-c", script, url,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
        for _ in range(3)]
    # Python starts slowly and unevenly: all three are up before any may begin.
    for w in workers:
        assert (await w.stdout.readline()).strip() == b"ready"
    said = await asyncio.gather(*(w.communicate(b"go\n") for w in workers))
    assert all(w.returncode == 0 for w in workers), [e.decode()[-500:] for _, e in said]
    return [out.decode().strip() for out, _ in said]


async def test_three_processes_hold_one_budget(tmp_path):
    url = f"sqlite:///{tmp_path / 'limits.db'}"
    calls = [int(n) for n in await run_three(SPENDER, url)]
    # $0.30 at $0.01 a call is 30 calls. Crossing it by one call at most —
    # never once per process.
    assert 30 <= sum(calls) <= 31, calls
    assert all(n > 0 for n in calls)                    # every process took part
    state = shared_state(url)
    spent = await SharedBudget(state, Budget(max_usd=0.3), key="harness:budget").spent()
    assert spent["calls"] == sum(calls) and spent["in_flight"] == 0
    await state.aclose()


async def test_three_processes_hold_one_requests_per_minute_limit(tmp_path):
    url = f"sqlite:///{tmp_path / 'limits.db'}"
    taken = sorted(t for out in await run_three(PACER, url) for t in json.loads(out))
    assert len(taken) == 18
    # At most four in any half-second window — measured a little short of the
    # window, since a time is printed just after it was taken.
    for n, start in enumerate(taken):
        inside = [t for t in taken[n:] if t < start + 0.45]
        assert len(inside) <= 4, (start, inside)
    # 18 requests at 4 a window cannot be done in under four windows.
    assert taken[-1] - taken[0] >= 1.5
