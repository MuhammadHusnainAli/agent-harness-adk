"""Research follow-ups: the second question about a report keeps its sources —
the same numbers, the same ledger — instead of starting the research again."""

from __future__ import annotations

from agent_harness import Agent, FakeProvider, Harness, modes, tool, tool_call
from agent_harness.types import ToolResultBlock

PAGES = {
    "https://example.com/q3": "Q3 revenue was 4.2M, up 12% on Q2.",
    "https://example.com/costs": "Q3 costs were 3.1M. See also https://example.com/hiring",
    "https://example.com/hiring": "Headcount rose from 40 to 46 in Q3.",
}
read: list[str] = []


@tool
def fetch(url: str) -> str:
    """Fetch a page.

    Args:
        url: the page to read.
    """
    read.append(url)
    return PAGES.get(url, "not found")


def todos(*items):
    return tool_call("todo_write", todos=[{"content": c, "status": s} for c, s in items])


FIRST = [
    todos(("Revenue", "in_progress"), ("Costs", "pending")),
    [tool_call("fetch", url="https://example.com/q3"),
     tool_call("fetch", url="https://example.com/costs")],
    [tool_call("record_source", ref="https://example.com/q3", finding="revenue 4.2M"),
     tool_call("record_source", ref="https://example.com/costs", finding="costs 3.1M")],
    todos(("Revenue", "done"), ("Costs", "done")),
    "Revenue was 4.2M [1] against costs of 3.1M [2].",
]


def results(result) -> list[str]:
    return [b.content for m in result.messages[-6:] for b in m.content
            if isinstance(b, ToolResultBlock)]


def analyst(script, **mode):
    read.clear()
    harness = Harness.testing(FakeProvider(script))
    return Agent("analyst", tools=[fetch], harness=harness, memory=False,
                 mode=modes.research("fast", min_sources=1, **mode))


async def test_a_follow_up_cites_the_same_numbers_without_reading_again():
    agent = analyst([*FIRST, "Revenue grew faster than costs: 4.2M [1] against 3.1M [2]."])
    report = await agent.run("How did Q3 go?")
    assert [s.id for s in report.sources] == [1, 2]
    fetched = list(read)

    follow = await agent.run("Did revenue grow faster than costs?")
    assert follow.ok and follow.violations == []
    # The same ledger: the numbers mean what they meant, and nothing was read again.
    assert [(s.id, s.ref) for s in follow.sources] == [
        (1, "https://example.com/q3"), (2, "https://example.com/costs")]
    assert read == fetched
    assert follow.output.endswith(
        "## Sources\n- [1] https://example.com/q3\n- [2] https://example.com/costs")
    assert follow.session_id == report.session_id
    assert "the sources already recorded in this conversation keep their numbers" in (
        agent.assembler.mode)


async def test_a_new_source_in_a_follow_up_takes_the_next_number():
    agent = analyst([
        *FIRST,
        tool_call("fetch", url="https://example.com/hiring"),
        tool_call("record_source", ref="https://example.com/hiring",
                  finding="headcount 40 → 46"),
        "Costs rose with headcount, 40 to 46 [3], to 3.1M [2].",
    ])
    await agent.run("How did Q3 go?")
    follow = await agent.run("Why did costs rise?")
    assert [s.id for s in follow.sources] == [1, 2, 3]
    assert "Recorded as [3]" in results(follow)[-1]


async def test_a_source_read_in_the_first_turn_can_be_recorded_in_a_follow_up():
    # The costs page named the hiring page in the first turn; it was never fetched.
    agent = analyst([
        *FIRST,
        tool_call("record_source", ref="https://example.com/hiring",
                  finding="cited by the costs page"),
        "The costs page points to hiring [3].",
    ])
    await agent.run("How did Q3 go?")
    follow = await agent.run("Where does the costs page point?")
    assert "Recorded as [3]" in results(follow)[-1]         # not refused as unread


async def test_a_new_report_starts_its_own_ledger():
    agent = analyst([*FIRST, *FIRST])
    await agent.run("How did Q3 go?")
    agent.new_session()
    fresh = await agent.run("How did Q3 go, again from scratch?")
    assert [s.id for s in fresh.sources] == [1, 2]
    assert len(fresh.messages) == len(FIRST) * 2

    # And with follow_ups=False, every run is a report of its own.
    agent = analyst([*FIRST, *FIRST], follow_ups=False)
    first = await agent.run("How did Q3 go?")
    second = await agent.run("How did Q3 go?")
    # It starts clean: none of the first report's conversation, its own ledger.
    assert len(second.messages) == len(first.messages)
    assert [s.id for s in second.sources] == [1, 2]
