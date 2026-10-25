"""A queued run that survives its worker dying.

A run is submitted to a queue in a SQLite file instead of being run here. A
worker takes it and gets two steps in — then dies in the middle of the third,
without a word to anyone. Its lease runs out; a second worker takes the run and
carries it on from the third step: the first two are not done again, and the
model is not asked again what the third step is. Only the tool that was running
when the first worker died runs a second time.

Runs with no API key, against a scripted provider and a SQLite file.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from agent_harness import (
    Agent,
    FakeProvider,
    Harness,
    JobQueue,
    Worker,
    job_store,
    tool,
    tool_call,
)
from agent_harness.types import ToolResultBlock

DONE: list[str] = []            # what the tools actually did, in order
DIED = asyncio.Event()


def model(request):
    """Asks for the next chapter until three are written, then answers."""
    written = sum(isinstance(b, ToolResultBlock)
                  for m in request.messages for b in m.content)
    if written < 3:
        return tool_call("write_chapter", number=written + 1)
    return "The report is written: three chapters."


@tool
async def write_chapter(number: int) -> str:
    """Write one chapter of the report.

    Args:
        number: which chapter.
    """
    DONE.append(f"chapter {number}")
    if number == 3 and not DIED.is_set():
        DIED.set()
        await asyncio.sleep(3600)        # the worker dies here, mid-chapter
    return f"chapter {number} written"


async def main() -> None:
    root = Path(tempfile.mkdtemp())
    database = f"sqlite:///{root / 'agents.db'}"
    # The chats and the queue in one file. A worker that stops renewing its
    # lease for half a second loses the run (a minute is the default).
    harness = Harness(provider=FakeProvider([model], loop=True), sessions=database,
                      jobs=JobQueue(job_store(database), lease=0.5))
    writer = Agent("writer", tools=[write_chapter], harness=harness, memory=False)

    job = await writer.submit("Write the quarterly report, a chapter at a time.")
    print(f"queued {job.id}")

    first = Worker(harness.jobs, {"writer": writer}, name="worker-1", heartbeat=60)
    running = asyncio.create_task(first.run_one())
    await DIED.wait()
    running.cancel()                     # gone: no release, no goodbye
    held = await harness.jobs.get(job.id)
    print(f"worker-1 died in step {held.checkpoint['step']} "
          f"({held.checkpoint['stage']}); the run is still '{held.status}'")

    await asyncio.sleep(0.6)             # its lease runs out
    done = await Worker(harness.jobs, {"writer": writer}, name="worker-2").run_one()
    print(f"worker-2 finished it: {done.result['output']!r}")
    print(f"what the tools did: {DONE}")
    print("who held it: " + " → ".join(
        f"{h['event']}{' by ' + h['worker'] if h.get('worker') else ''}"
        for h in done.history))
    await harness.aclose()


if __name__ == "__main__":
    asyncio.run(main())
