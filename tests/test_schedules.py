"""Runs on a timetable: cron and RRULE worked out in-library, schedules kept in
the session database, fired once into the job queue however many workers look."""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timezone

import pytest

from agent_harness import Agent, Budget, FakeProvider, Harness
from agent_harness.errors import ConfigurationError
from agent_harness.runtime.jobs import JobQueue, Worker
from agent_harness.runtime.recurrence import Cron, RRule
from agent_harness.types import Message, ModelResponse, Usage

UTC = timezone.utc


def at(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


def times(rule, start, n=4) -> list[str]:
    return [t.strftime("%Y-%m-%d %H:%M %z") for t in rule.upcoming(start, n)]


# --- cron ---------------------------------------------------------------------------------------

def test_cron_fields_lists_ranges_steps_and_names():
    assert times(Cron("*/20 9-10 * * *"), at(2026, 10, 26, 9, 5), 4) == [
        "2026-10-26 09:20 +0000", "2026-10-26 09:40 +0000",
        "2026-10-26 10:00 +0000", "2026-10-26 10:20 +0000"]
    assert times(Cron("0 9 * jan,jul mon-fri"), at(2026, 10, 26), 2) == [
        "2027-01-01 09:00 +0000", "2027-01-04 09:00 +0000"]
    assert times(Cron("@daily"), at(2026, 10, 26, 12), 1) == ["2026-10-27 00:00 +0000"]
    assert times(Cron("0 0 29 2 *"), at(2026, 1, 1), 2) == [
        "2028-02-29 00:00 +0000", "2032-02-29 00:00 +0000"]
    # Both days restricted: either one runs (Oct 30 is a Friday, Nov 1 the 1st).
    assert times(Cron("0 0 1 * fri"), at(2026, 10, 29), 3) == [
        "2026-10-30 00:00 +0000", "2026-11-01 00:00 +0000", "2026-11-06 00:00 +0000"]
    assert times(Cron("0 0 * * 7"), at(2026, 10, 26), 1) == ["2026-11-01 00:00 +0000"]


def test_cron_keeps_to_the_wall_clock_across_a_change_of_clocks():
    london = Cron("30 1 * * *", "Europe/London")
    # 28 March 2027: 01:00–02:00 does not happen. That day has no 01:30.
    assert times(london, at(2027, 3, 26, 12), 3) == [
        "2027-03-27 01:30 +0000", "2027-03-29 01:30 +0100", "2027-03-30 01:30 +0100"]
    # 25 October 2026: 01:30 happens twice. It runs once.
    assert times(london, at(2026, 10, 24, 12), 3) == [
        "2026-10-25 01:30 +0100", "2026-10-26 01:30 +0000", "2026-10-27 01:30 +0000"]
    nine = Cron("0 9 * * *", "America/New_York")
    assert [t.astimezone(UTC).hour for t in nine.upcoming(at(2026, 10, 31), 3)] == [
        13, 14, 14]                                   # 9am local, before and after


@pytest.mark.parametrize("bad, message", [
    ("* * * *", "five fields"), ("60 * * * *", "outside 0–59"),
    ("* * * foo *", "not a number"), ("*/0 * * * *", "bad step"),
    ("5-1 * * * *", "outside")])
def test_a_bad_cron_expression_is_refused_with_why(bad, message):
    with pytest.raises(ConfigurationError, match=message):
        Cron(bad)
    with pytest.raises(ConfigurationError, match="unknown time zone"):
        Cron("* * * * *", "Mars/Olympus")


# --- RRULE ---------------------------------------------------------------------------------------

def test_rrule_frequencies_and_by_rules():
    start = at(2026, 1, 1, 17)
    assert times(RRule("FREQ=MONTHLY;BYDAY=-1FR", start=start), at(2026, 10, 1), 3) == [
        "2026-10-30 17:00 +0000", "2026-11-27 17:00 +0000", "2026-12-25 17:00 +0000"]
    assert times(RRule("FREQ=YEARLY;BYMONTH=11;BYDAY=4TH", start=start),
                 at(2026, 1, 2), 2) == ["2026-11-26 17:00 +0000", "2027-11-25 17:00 +0000"]
    assert times(RRule("FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1", start=start),
                 at(2026, 10, 1), 3) == [
        "2026-10-30 17:00 +0000", "2026-11-30 17:00 +0000", "2026-12-31 17:00 +0000"]
    assert times(RRule("FREQ=MONTHLY;BYMONTHDAY=-1", start=start), at(2026, 1, 2), 2) == [
        "2026-01-31 17:00 +0000", "2026-02-28 17:00 +0000"]
    assert times(RRule("FREQ=DAILY;INTERVAL=2;BYHOUR=8,20;BYMINUTE=30",
                       start=at(2026, 10, 20)), at(2026, 10, 26, 9), 3) == [
        "2026-10-26 20:30 +0000", "2026-10-28 08:30 +0000", "2026-10-28 20:30 +0000"]
    assert times(RRule("FREQ=HOURLY;INTERVAL=6", start=at(2026, 10, 1, 0, 15)),
                 at(2026, 10, 26, 10), 2) == ["2026-10-26 12:15 +0000",
                                              "2026-10-26 18:15 +0000"]


def test_rrule_count_until_and_dtstart():
    rule = RRule("DTSTART:20261026T090000Z\nRRULE:FREQ=WEEKLY;BYDAY=MO,WE,FR;COUNT=4")
    assert times(rule, at(2026, 10, 1), 10) == [
        "2026-10-26 09:00 +0000", "2026-10-28 09:00 +0000",
        "2026-10-30 09:00 +0000", "2026-11-02 09:00 +0000"]   # four, then none
    until = RRule("FREQ=DAILY;UNTIL=20261028T000000Z", start=at(2026, 10, 25, 9))
    assert times(until, at(2026, 10, 1), 10) == [
        "2026-10-25 09:00 +0000", "2026-10-26 09:00 +0000", "2026-10-27 09:00 +0000"]
    local = RRule("DTSTART;TZID=Europe/London:20261026T090000\nRRULE:FREQ=DAILY",
                  timezone="Europe/London")
    assert times(local, at(2026, 10, 26), 1) == ["2026-10-26 09:00 +0000"]


@pytest.mark.parametrize("bad, message", [
    ("FREQ=SOMETIMES", "needs FREQ"), ("FREQ=DAILY;BYDAY=2MO", "an ordinal is for"),
    ("FREQ=DAILY;COUNT=2;UNTIL=20270101T000000Z", "COUNT or UNTIL"),
    ("FREQ=DAILY;BYWEEKNO=3", "not supported"), ("FREQ=DAILY;INTERVAL=0", "at least 1")])
def test_a_bad_rrule_is_refused_with_why(bad, message):
    with pytest.raises(ConfigurationError, match=message):
        RRule(bad, start=at(2026, 1, 1))


# --- schedules -------------------------------------------------------------------------------------

def book(**harness):
    harness = Harness.testing(FakeProvider(["done"], loop=True), jobs=True, **harness)
    return harness, harness.schedules


async def test_a_schedule_is_queued_when_due_and_only_once():
    harness, schedules = book()
    s = await schedules.add("reporter", "Write the summary.", cron="*/10 * * * *",
                            budget=Budget(max_usd=0.5))
    due = s.next_run
    assert await schedules.tick(now=due - 1) == []
    queued = await schedules.tick(now=due + 1)
    assert len(queued) == 1
    job = queued[0]
    assert (job.agent, job.task, job.budget) == ("reporter", "Write the summary.",
                                                  {"max_usd": 0.5, "on_exceed": "stop"})
    assert job.metadata["schedule"] == s.id and job.metadata["due"] == due
    assert await schedules.tick(now=due + 2) == []            # not again
    held = await schedules.get(s.id)
    assert held.runs == 1 and held.next_run == due + 600 and held.last_job == job.id


async def test_many_ticking_at_once_fire_it_once():
    harness, schedules = book()
    s = await schedules.add("reporter", "Go.", cron="* * * * *")
    results = await asyncio.gather(*(schedules.tick(now=s.next_run + 1) for _ in range(8)))
    assert sum(len(r) for r in results) == 1
    assert len(await harness.jobs.list()) == 1


@pytest.mark.parametrize("policy, expected", [("skip", 0), ("run_once", 1), ("run_all", 6)])
async def test_runs_missed_while_nobody_was_ticking(policy, expected):
    harness, schedules = book()
    s = await schedules.add("reporter", "Go.", cron="*/10 * * * *", missed=policy,
                            overlap="allow", grace=60)
    # Every worker down for an hour: six occurrences went by.
    later = s.next_run + 3000 + 300
    queued = await schedules.tick(now=later)
    assert len(queued) == expected
    held = await schedules.get(s.id)
    assert held.history[0] == {**held.history[0], "event": "missed", "policy": policy}
    assert held.next_run > later                     # due again in the future only


async def test_a_run_that_is_late_but_within_grace_is_on_time():
    harness, schedules = book()
    s = await schedules.add("reporter", "Go.", cron="*/10 * * * *", missed="skip", grace=120)
    assert len(await schedules.tick(now=s.next_run + 90)) == 1


@pytest.mark.parametrize("policy", ["skip", "allow", "replace"])
async def test_what_happens_when_the_last_run_is_still_going(policy):
    harness, schedules = book()
    s = await schedules.add("reporter", "Go.", cron="*/10 * * * *", overlap=policy)
    first = (await schedules.tick(now=s.next_run + 1))[0]
    second = await schedules.tick(now=s.next_run + 601)
    status = (await harness.jobs.get(first.id)).status
    if policy == "skip":
        assert second == [] and status == "queued"
        assert (await schedules.get(s.id)).skipped == 1
    elif policy == "allow":
        assert len(second) == 1 and status == "queued"
    else:
        assert len(second) == 1 and status == "cancelled"


async def test_one_time_and_the_ends_of_a_schedule():
    harness, schedules = book()
    when = time.time() + 30
    once = await schedules.add("reporter", "Remind me.", at=when)
    assert len(await schedules.tick(now=when + 1)) == 1
    held = await schedules.get(once.id)
    assert not held.enabled and held.stopped == "it has no more times to run"
    assert await schedules.tick(now=when + 100) == []

    twice = await schedules.add("reporter", "Go.", cron="*/10 * * * *", max_runs=2,
                                overlap="allow")
    for n in range(4):
        await schedules.tick(now=twice.next_run + 600 * n + 1)
    assert (await schedules.get(twice.id)).runs == 2
    with pytest.raises(ConfigurationError, match="never run"):
        await schedules.add("reporter", "Go.", at=time.time() - 10)
    with pytest.raises(ConfigurationError, match="exactly one"):
        await schedules.add("reporter", "Go.", cron="* * * * *", at=time.time() + 5)


async def test_pause_resume_and_run_now():
    harness, schedules = book()
    s = await schedules.add("reporter", "Go.", cron="*/10 * * * *")
    await schedules.pause(s.id)
    assert await schedules.tick(now=s.next_run + 1) == []
    resumed = await schedules.resume(s.id)
    assert resumed.enabled and resumed.next_run > time.time()  # not what it missed
    job = await schedules.run_now(s.id)
    assert job.metadata["why"] == "run now"
    assert (await schedules.get(s.id)).open_jobs == [job.id]


# --- budgets ------------------------------------------------------------------------------------

def priced(usd: float):
    def reply(request):
        return ModelResponse(message=Message.assistant("ok"), stop_reason="end_turn",
                             usage=Usage(input_tokens=5, output_tokens=5, calls=1,
                                         cost_usd=usd), model="fake", provider="fake")
    return reply


async def test_each_run_has_its_budget_and_the_schedule_stops_at_its_total():
    harness = Harness.testing(FakeProvider([priced(0.3)], loop=True), jobs=JobQueue())
    reporter = Agent("reporter", harness=harness, memory=False)
    schedules = harness.schedules
    worker = Worker(harness.jobs, {"reporter": reporter})

    capped = await schedules.add("reporter", "Go.", cron="*/10 * * * *",
                                 budget=Budget(max_usd=0.1))
    await schedules.tick(now=capped.next_run + 1)
    done = await worker.run_one()
    assert done.result["stop_reason"] == "budget"            # this run's ceiling
    await schedules.pause(capped.id)

    total = await schedules.add("reporter", "Go.", cron="*/10 * * * *",
                                max_total_usd=0.5, overlap="allow")
    for n in range(3):
        await schedules.tick(now=total.next_run + 600 * n + 1)
        await worker.run_one()
    await schedules.tick(now=total.next_run + 1800 + 1)       # counts what was spent
    held = await schedules.get(total.id)
    assert held.spent_usd == pytest.approx(0.6) and not held.enabled
    assert held.stopped == "spent $0.6000 of its $0.5000"
    assert held.runs == 2                                   # the third never queued


# --- workers fire them --------------------------------------------------------------------------

async def test_a_worker_serving_the_queue_fires_and_runs_schedules():
    harness = Harness.testing(FakeProvider(["Summary written."], loop=True), jobs=True)
    reporter = Agent("reporter", harness=harness, memory=False)
    s = await reporter.schedule("Write the summary.", at=time.time() + 0.2)
    worker = Worker(harness.jobs, {"reporter": reporter}, poll=0.05, tick=0.05)
    await asyncio.wait_for(worker.serve(max_jobs=1), 5)
    [job] = await harness.jobs.list()
    assert job.status == "done" and job.result["output"] == "Summary written."
    assert job.metadata["schedule"] == s.id


async def test_schedules_live_in_the_session_database(tmp_path):
    url = f"sqlite:///{tmp_path / 'agents.db'}"
    first = Harness(sessions=url, jobs=True)
    s = await first.schedules.add("reporter", "Go.", rrule="FREQ=DAILY;BYHOUR=9;BYMINUTE=0",
                                  timezone="Europe/London",
                                  start=datetime(2026, 1, 1, tzinfo=UTC))
    await first.aclose()
    again = Harness(sessions=url, jobs=True)
    held = await again.schedules.get(s.id)
    assert held.rrule and [t.hour for t in held.upcoming(2)] == [9, 9]
    assert await again.sessions.list(agent="reporter") == []   # not among the chats
    await again.aclose()


def test_no_queue_no_schedules():
    with pytest.raises(ConfigurationError, match="job queue"):
        _ = Harness.testing().schedules


TICK = """
import asyncio, sys
from agent_harness import Harness

async def main():
    harness = Harness(sessions=sys.argv[1], jobs=True)
    queued = await harness.schedules.tick(now=float(sys.argv[2]))
    print(len(queued))

asyncio.run(main())
"""


async def test_processes_ticking_at_once_fire_it_once(tmp_path):
    url = f"sqlite:///{tmp_path / 'agents.db'}"
    harness = Harness(sessions=url, jobs=True)
    s = await harness.schedules.add("reporter", "Go.", cron="*/10 * * * *")
    workers = [await asyncio.create_subprocess_exec(
        sys.executable, "-c", TICK, url, str(s.next_run + 1),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE) for _ in range(5)]
    said = [await w.communicate() for w in workers]
    counts = [int(out.decode().strip() or -1) for out, _ in said]
    assert sorted(counts) == [0, 0, 0, 0, 1], [e.decode()[-300:] for _, e in said]
    assert len(await harness.jobs.list()) == 1
    await harness.aclose()

