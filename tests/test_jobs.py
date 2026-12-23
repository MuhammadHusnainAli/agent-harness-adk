"""Runs that outlive the process: queued, claimed once, carried on by another
worker from the last step when the one running it dies.

The store contract runs against the in-process store, SQLite and a stand-in for
the Redis client, and against a real server when its URL is set:

    AH_TEST_REDIS_URL=redis://127.0.0.1:56379/0
    AH_TEST_POSTGRES_URL=postgresql://postgres:pw@127.0.0.1:55432/agents

The point of it — a worker process killed mid-run, the run finished by another
— runs for real over SQLite.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import pytest

from agent_harness import Agent, FakeProvider, Harness, tool, tool_call
from agent_harness.errors import ConfigurationError, JobError, SessionConflict
from agent_harness.runtime.jobs import (
    _REDIS_SAVE,
    Job,
    JobCancelled,
    JobQueue,
    LeaseLost,
    MemoryJobStore,
    RedisJobStore,
    SQLJobStore,
    Worker,
    job_store,
)
from agent_harness.types import ToolResultBlock

# --- a stand-in for the Redis client: the commands the store uses ------------------------

class FakeRedisClient:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.stream: list[tuple[str, dict]] = []

    async def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    async def eval(self, script, numkeys, job, due, leases, every, *argv):
        assert script == _REDIS_SAVE and numkeys == 4
        expect, payload, status, available, lease, created, job_id = argv
        held = self.hashes.get(job, {}).get("version")
        if not ((held is None and expect == "0") or held == expect):
            return 0
        self.hashes[job] = {"version": str(int(expect) + 1), "payload": payload}
        self.zsets.setdefault(every, {})[job_id] = float(created)
        for key in (due, leases):
            self.zsets.setdefault(key, {}).pop(job_id, None)
        if status == "queued":
            self.zsets[due][job_id] = float(available)
        elif status == "running":
            self.zsets[leases][job_id] = float(lease)
        return 1

    async def zrangebyscore(self, key, low, high, start=0, num=None):
        exclusive = high.startswith("(")
        top = float(high.lstrip("("))
        rows = sorted((s, m) for m, s in self.zsets.get(key, {}).items()
                      if (s < top if exclusive else s <= top))
        return [m for _, m in rows][start:start + num if num else None]

    async def zrevrange(self, key, start, stop):
        rows = sorted(self.zsets.get(key, {}).items(), key=lambda kv: -kv[1])
        return [m for m, _ in rows][start:stop + 1]

    async def zrem(self, key, member):
        self.zsets.get(key, {}).pop(member, None)

    async def delete(self, key):
        self.hashes.pop(key, None)

    async def xadd(self, key, fields, maxlen=None, approximate=True):
        self.stream.append((f"{len(self.stream) + 1}-0", fields))

    async def xread(self, streams, count=None, block=None):
        await asyncio.sleep(min(block or 0, 50) / 1000)
        return []


class FakeRedisMemory:
    prefix = "agent-memory"

    def __init__(self) -> None:
        self.client = FakeRedisClient()

    async def _ensure(self):
        return self.client

    async def aclose(self):
        return None


# --- the contract every store keeps --------------------------------------------------------

async def exercise(store) -> None:
    job = await store.create(Job(agent="a", task="t"))
    assert job.version == 1
    with pytest.raises(SessionConflict):
        await store.create(Job(id=job.id, agent="a", task="t"))
    loaded = await store.load(job.id)
    assert loaded.task == "t" and loaded.version == 1
    stale = loaded.model_copy(deep=True)
    loaded.status, loaded.lease_until = "running", time.time() + 60
    await store.save(loaded)
    with pytest.raises(SessionConflict):
        await store.save(stale)                       # the first to save wins
    now = time.time()
    assert job.id not in await store.due(now)         # running, lease in force
    loaded.lease_until = now - 1
    await store.save(loaded)
    assert job.id in await store.due(now)             # lease ran out: due again
    later = await store.create(Job(agent="a", task="later", available_at=now + 60))
    assert later.id not in await store.due(now)
    assert later.id in await store.due(now + 61)
    assert [j.id for j in await store.list()][:2] == [later.id, job.id]
    loaded.status = "done"
    await store.save(loaded)
    assert job.id not in await store.due(now + 61)
    await store.delete(job.id)
    assert await store.load(job.id) is None
    await store.wait(0.01)


@pytest.mark.parametrize("kind", ["memory", "sqlite", "redis-standin"])
async def test_every_store_keeps_the_contract(kind, tmp_path):
    store = {"memory": MemoryJobStore,
             "sqlite": lambda: job_store(f"sqlite:///{tmp_path / 'jobs.db'}"),
             "redis-standin": lambda: RedisJobStore(FakeRedisMemory())}[kind]()
    try:
        await exercise(store)
    finally:
        await store.aclose()


@pytest.mark.parametrize("variable, driver", [
    ("AH_TEST_REDIS_URL", "redis"), ("AH_TEST_POSTGRES_URL", "asyncpg")])
async def test_a_real_database_keeps_the_contract(variable, driver):
    url = os.environ.get(variable)
    if not url:
        pytest.skip(f"set {variable} to run against a real server")
    pytest.importorskip(driver)
    store = job_store(url, **({"prefix": f"t{time.time_ns()}"} if "redis" in url
                              else {"table": f"jobs_{time.time_ns()}"}))
    try:
        await exercise(store)
    finally:
        await store.aclose()


def test_a_store_from_whatever_names_one(tmp_path):
    from agent_harness.sessions import session_provider

    assert isinstance(job_store("memory://"), MemoryJobStore)
    sessions = session_provider(f"sqlite:///{tmp_path / 'a.db'}")
    beside = job_store(sessions)
    assert isinstance(beside, SQLJobStore) and beside.db is sessions.db
    assert not beside.owns_connection
    files = job_store(session_provider(str(tmp_path / "chats")))
    assert isinstance(files, SQLJobStore) and files.owns_connection
    assert isinstance(job_store("redis://h:6379/0"), RedisJobStore)
    with pytest.raises(ConfigurationError, match="cannot hold a job queue"):
        job_store(session_provider("mongodb://h/db"))


# --- the queue ------------------------------------------------------------------------------

async def test_a_run_is_claimed_once_however_many_ask():
    queue = JobQueue(lease=5)
    job = await queue.submit("a", "do it")
    got = await asyncio.gather(*(queue.claim(f"w{n}") for n in range(6)))
    taken = [j for j in got if j is not None]
    assert len(taken) == 1 and taken[0].id == job.id
    held = await queue.get(job.id)
    assert held.status == "running" and held.attempts == 1 and held.token


async def test_a_lapsed_lease_is_taken_over_and_the_slow_worker_is_refused():
    queue = JobQueue(lease=0.1)
    await queue.submit("a", "do it")
    first = await queue.claim("slow")
    assert await queue.claim("other") is None          # still held
    await asyncio.sleep(0.15)
    second = await queue.claim("other")
    assert second.id == first.id and second.attempts == 2
    for late in (queue.heartbeat(first), queue.checkpoint(first, {"step": 9}),
                 queue.finish(first, {})):
        with pytest.raises(LeaseLost):
            await late
    await queue.checkpoint(second, {"step": 2})
    done = await queue.finish(second, {"output": "ok"})
    assert done.status == "done" and done.result == {"output": "ok"}
    assert [h["event"] for h in done.history] == [
        "claimed", "lease_lapsed", "claimed", "done"]


async def test_a_run_that_keeps_losing_its_worker_is_failed():
    queue = JobQueue(lease=0.05, max_attempts=2)
    job = await queue.submit("a", "do it")
    for _ in range(2):
        assert await queue.claim("w") is not None
        await asyncio.sleep(0.07)
    assert await queue.claim("w") is None
    failed = await queue.get(job.id)
    assert failed.status == "failed" and "started 2 times" in failed.error


async def test_a_run_that_raised_is_tried_again_later_then_failed():
    queue = JobQueue(retry_delay=0.05, max_attempts=2)
    job = await queue.submit("a", "do it")
    held = await queue.claim("w")
    again = await queue.fail(held, "boom")
    assert again.status == "queued" and again.available_at > time.time()
    assert await queue.claim("w") is None              # not yet
    await asyncio.sleep(0.06)
    held = await queue.claim("w")
    assert (await queue.fail(held, "boom")).status == "failed"
    assert (await queue.get(job.id)).error == "boom"


async def test_cancel_release_and_who_may_see_a_job():
    queue = JobQueue()
    waiting = await queue.submit("a", "never", user_id="ada")
    assert (await queue.cancel(waiting.id)).status == "cancelled"
    with pytest.raises(JobError, match="already cancelled"):
        await queue.cancel(waiting.id)
    with pytest.raises(JobError, match="no job"):
        await queue.get(waiting.id, user_id="bob")

    running = await queue.submit("a", "stop me")
    held = await queue.claim("w")
    await queue.cancel(running.id)
    with pytest.raises(JobCancelled):
        await queue.heartbeat(held)

    given = await queue.submit("a", "give back")
    held = await queue.claim("w", agents={"a"})
    back = await queue.release(held)
    assert back.status == "queued" and back.attempts == 0
    assert await queue.claim("w", agents={"b"}) is None    # not an agent it has
    with pytest.raises(asyncio.TimeoutError):
        await queue.wait(given.id, timeout=0.05)


# --- a worker carrying runs -----------------------------------------------------------------

def tool_results(request) -> int:
    return sum(isinstance(b, ToolResultBlock) for m in request.messages for b in m.content)


def scripted(steps: list[str], answer: str = "All done.", log: list | None = None):
    """A model that calls `steps[n]` once it has n tool results, then answers —
    the same decision whichever process asks."""
    def decide(request):
        n = tool_results(request)
        if log is not None:
            log.append(n)
        return tool_call(steps[n], step=n + 1) if n < len(steps) else answer
    return decide


async def test_a_worker_runs_a_queued_job_in_its_own_session():
    harness = Harness.testing(FakeProvider([scripted(["note"])], loop=True), jobs=True)

    @tool
    def note(step: int) -> str:
        """Write a note."""
        return f"noted {step}"

    agent = Agent("clerk", tools=[note], harness=harness, memory=False)
    job = await agent.submit("Note it down.")
    assert job.status == "queued" and job.agent == "clerk"
    worker = Worker(harness.jobs, {"clerk": agent})
    done = await worker.run_one()
    assert done.status == "done" and done.result["output"] == "All done."
    assert done.result["steps"] == 2 and done.checkpoint is None
    session = await harness.sessions.load(job.session_id)
    assert [m.role for m in session.messages] == ["user", "assistant", "user", "assistant"]
    assert await worker.run_one() is None                       # nothing left
    assert "job_claimed" in [e.action for e in harness.audit.entries]


async def test_a_run_whose_worker_died_is_finished_by_another_from_its_last_step():
    ran: list[str] = []
    asked: list[int] = []
    hang = asyncio.Event()

    @tool
    def fetch(step: int) -> str:
        """Fetch."""
        ran.append("fetch")
        return "fetched"

    @tool
    async def write(step: int) -> str:
        """Write — the first time, the worker dies in the middle of it."""
        ran.append("write")
        if ran.count("write") == 1:
            hang.set()
            await asyncio.sleep(3600)
        return "written"

    model = FakeProvider([scripted(["fetch", "write"], log=asked)], loop=True)
    harness = Harness.testing(model, jobs=JobQueue(lease=0.2))
    agent = Agent("clerk", tools=[fetch, write], harness=harness, memory=False)
    job = await agent.submit("Fetch, then write.")

    first = Worker(harness.jobs, {"clerk": agent}, heartbeat=3600)
    dying = asyncio.create_task(first.run_one())
    await hang.wait()
    dying.cancel()                         # gone mid-tool, lease not given back
    with pytest.raises(asyncio.CancelledError):
        await dying
    held = await harness.jobs.get(job.id)
    assert held.status == "running" and held.checkpoint["stage"] == "decided"
    assert held.checkpoint["step"] == 2

    await asyncio.sleep(0.25)              # the lease runs out
    done = await Worker(harness.jobs, {"clerk": agent}).run_one()
    assert done.status == "done" and done.result["output"] == "All done."
    # fetch ran once. write — the step in flight — ran twice. The model was
    # asked once per step: the second worker did not ask again what to do in step 2.
    assert ran == ["fetch", "write", "write"]
    assert asked == [0, 1, 2]
    assert done.attempts == 2 and done.result["steps"] == 3
    session = await harness.sessions.load(job.session_id)
    assert len(session.messages) == 6


async def test_a_slow_worker_whose_run_was_taken_over_stops_at_its_next_step():
    release = asyncio.Event()
    calls: list[str] = []

    @tool
    async def think(step: int) -> str:
        """Think — slowly, for the first worker."""
        calls.append("think")
        if len(calls) == 1:
            await release.wait()
        return "thought"

    model = FakeProvider([scripted(["think"])], loop=True)
    harness = Harness.testing(model, jobs=JobQueue(lease=0.1))
    agent = Agent("clerk", tools=[think], harness=harness, memory=False)
    job = await agent.submit("Think.")
    slow = asyncio.create_task(
        Worker(harness.jobs, {"clerk": agent}, heartbeat=3600).run_one())
    while not calls:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.15)
    done = await Worker(harness.jobs, {"clerk": agent}).run_one()
    assert done.status == "done"
    release.set()
    assert await slow is None              # refused at its next write; reports nothing
    final = await harness.jobs.get(job.id)
    assert final.status == "done" and final.version == done.version


async def test_cancelling_a_running_job_stops_it_at_its_next_step():
    harness = Harness.testing(FakeProvider([scripted(["step"] * 5)], loop=True),
                              jobs=JobQueue())
    queue = harness.jobs

    @tool
    async def step(step: int) -> str:
        """A step."""
        if step == 2:
            await queue.cancel(job.id)
        return "ok"

    agent = Agent("clerk", tools=[step], harness=harness, memory=False)
    job = await agent.submit("Five steps.")
    done = await Worker(queue, {"clerk": agent}).run_one()
    assert done.status == "cancelled" and done.result == {"stop_reason": "cancelled"}


async def test_a_worker_shutting_down_gives_its_runs_back():
    started = asyncio.Event()

    @tool
    async def long(step: int) -> str:
        """A long tool."""
        started.set()
        await asyncio.sleep(3600)
        return "never"

    harness = Harness.testing(FakeProvider([scripted(["long"])], loop=True),
                              jobs=JobQueue())
    agent = Agent("clerk", tools=[long], harness=harness, memory=False)
    job = await agent.submit("Go long.")
    worker = Worker(harness.jobs, {"clerk": agent}, poll=0.01)
    serving = asyncio.create_task(worker.serve())
    await started.wait()
    await worker.stop()
    await serving
    back = await harness.jobs.get(job.id)
    assert back.status == "queued" and back.attempts == 0
    assert back.checkpoint["stage"] == "decided"         # picked up from there


async def test_serve_runs_jobs_side_by_side_and_stops_when_asked():
    harness = Harness.testing(FakeProvider(["Done."], loop=True), jobs=JobQueue())
    agent = Agent("clerk", harness=harness, memory=False)
    jobs = [await agent.submit(f"Job {n}.") for n in range(5)]
    worker = Worker(harness.jobs, lambda job: agent, concurrency=3, poll=0.01)
    await asyncio.wait_for(worker.serve(max_jobs=5), 5)
    for job in jobs:
        assert (await harness.jobs.get(job.id)).status == "done"


def test_no_queue_no_submit():
    agent = Agent("clerk", harness=Harness.testing(), memory=False)
    with pytest.raises(ConfigurationError, match="no job queue"):
        asyncio.run(agent.submit("x"))


# --- a worker process killed mid-run -------------------------------------------------------

WORKER = """
import asyncio, json, os, sys
from pathlib import Path
from agent_harness import Agent, FakeProvider, Harness, tool, tool_call
from agent_harness.runtime.jobs import JobQueue, Worker, job_store
from agent_harness.types import ToolResultBlock

root, crash = Path(sys.argv[1]), sys.argv[2] == "crash"
log = root / "log.jsonl"

def note(what):
    with log.open("a") as fh:
        fh.write(json.dumps({"pid": os.getpid(), "what": what}) + "\\n")

def decide(request):
    n = sum(isinstance(b, ToolResultBlock) for m in request.messages for b in m.content)
    note(f"model:{n}")
    return tool_call("step", n=n + 1) if n < 4 else "Finished all four."

@tool
def step(n: int) -> str:
    \"\"\"One step of the work.\"\"\"
    note(f"tool:{n}")
    if crash and n == 3:
        os.kill(os.getpid(), 9)          # the worker dies, mid-tool
    return f"step {n} done"

async def main():
    harness = Harness(provider=FakeProvider([decide], loop=True),
                      sessions=f"sqlite:///{root / 'agents.db'}",
                      jobs=JobQueue(job_store(f"sqlite:///{root / 'agents.db'}"), lease=1.0))
    agent = Agent("clerk", tools=[step], harness=harness, memory=False)
    if sys.argv[2] == "submit":
        print((await agent.submit("Do the four steps.")).id)
        return
    worker = Worker(harness.jobs, {"clerk": agent}, heartbeat=0.3, poll=0.1)
    for _ in range(100):               # until the dead worker's lease runs out
        done = await worker.run_one()
        if done is not None:
            print(json.dumps(done.status))
            return
        await asyncio.sleep(0.1)

asyncio.run(main())
"""


async def run(script: str, *args: str) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", script, *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    return proc.returncode, out.decode().strip(), err.decode()


async def test_a_worker_process_killed_mid_run_and_another_finishes_it(tmp_path):
    code, job_id, err = await run(WORKER, str(tmp_path), "submit")
    assert code == 0, err
    code, _, err = await run(WORKER, str(tmp_path), "crash")
    assert code == -9, err                                   # killed, mid-tool
    code, out, err = await run(WORKER, str(tmp_path), "finish")
    assert code == 0 and out == '"done"', err

    lines = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    pids = list(dict.fromkeys(x["pid"] for x in lines))
    assert len(pids) == 2
    by = {pid: [x["what"] for x in lines if x["pid"] == pid] for pid in pids}
    # The first worker: three steps decided, tools 1–3 started, killed in tool 3.
    assert by[pids[0]] == ["model:0", "tool:1", "model:1", "tool:2", "model:2", "tool:3"]
    # The second: tool 3 again — the step in flight — and on from there. The
    # model is not asked again what step 3 is.
    assert by[pids[1]] == ["tool:3", "model:3", "tool:4", "model:4"]

    harness = Harness(sessions=f"sqlite:///{tmp_path / 'agents.db'}", jobs=True)
    job = await harness.jobs.get(job_id)
    assert job.status == "done" and job.attempts == 2
    assert job.result["output"] == "Finished all four." and job.result["steps"] == 5
    assert [h["event"] for h in job.history] == [
        "claimed", "lease_lapsed", "claimed", "done"]
    assert job.history[2]["from_step"] == 3
    session = await harness.sessions.load(job.session_id)
    results = [b.content for m in session.messages for b in m.content
               if isinstance(b, ToolResultBlock)]
    assert results == [f"step {n} done" for n in range(1, 5)]   # each step once
    await harness.aclose()

