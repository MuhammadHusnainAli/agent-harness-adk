"""Cowork with `confirm_plan`: the first todo list is put to the person, and
nothing is done until they say yes."""

from __future__ import annotations

import pytest

from agent_harness import Agent, FakeProvider, Harness, Workspace, modes, tool, tool_call
from agent_harness.errors import ConfigurationError
from agent_harness.types import ToolResultBlock

PLAN = tool_call("todo_write", todos=[
    {"content": "Draft the summary", "status": "pending"},
    {"content": "Check the figures", "status": "pending"}])
DONE = tool_call("todo_write", todos=[
    {"content": "Draft the summary", "status": "done"},
    {"content": "Check the figures", "status": "done"}])


def results(result) -> list[str]:
    return [b.content for m in result.messages for b in m.content
            if isinstance(b, ToolResultBlock)]


class Desk:
    """A tool that does the work, and remembers each time it did."""

    def __init__(self) -> None:
        self.done: list[str] = []
        desk = self

        @tool
        def draft(text: str) -> str:
            """Write the draft."""
            desk.done.append(text)
            return "drafted"

        self.tool = draft


def colleague(tmp_path, script, *, harness=None, **mode):
    desk = Desk()
    harness = harness or Harness.testing(FakeProvider(script))
    agent = Agent("colleague", tools=[desk.tool], harness=harness, memory=False,
                  mode=modes.cowork("fast", confirm_plan=True, **mode),
                  workspace=Workspace(tmp_path / "work"))
    return agent, desk


async def test_the_plan_is_shown_and_work_starts_once_it_is_approved(tmp_path):
    asked: list[tuple[str, list[str]]] = []
    agent, desk = colleague(
        tmp_path, [PLAN, tool_call("draft", text="Q3"), DONE, "Summary drafted."],
        ask=lambda q, o: asked.append((q, o)) or "yes")
    result = await agent.run("Summarise Q3.")

    assert result.output.startswith("Summary drafted.") and desk.done == ["Q3"]
    [(question, options)] = asked                      # asked once: the first list
    assert question.startswith("Here is my plan. Shall I go ahead?")
    assert "Draft the summary" in question and options == ["Yes", "No"]
    assert results(result)[0].endswith("The person approved this plan. Go ahead with it.")
    assert "Your first todo list is shown to the person" in agent.assembler.mode


async def test_nothing_is_done_before_a_yes_and_a_no_is_read_as_what_to_change(tmp_path):
    answers = iter(["Check the figures first", "yes"])
    agent, desk = colleague(
        tmp_path,
        [[PLAN, tool_call("draft", text="too soon")],     # acts in the same step
         tool_call("todo_write", todos=[
             {"content": "Check the figures", "status": "pending"},
             {"content": "Draft the summary", "status": "pending"}]),
         tool_call("draft", text="Q3"), DONE, "Done."],
        ask=lambda q, o: next(answers))
    result = await agent.run("Summarise Q3.")

    plan, early, revised = results(result)[:3]
    assert "They said: Check the figures first" in plan
    assert early.startswith("Not yet: the person has not approved your plan")
    assert revised.endswith("The person approved this plan. Go ahead with it.")
    assert desk.done == ["Q3"]                          # never the early one


async def test_with_nobody_here_the_plan_waits_in_the_store(tmp_path):
    def build(script):
        harness = Harness.local(tmp_path / "state", provider=FakeProvider(script))
        return colleague(tmp_path, script, harness=harness)

    agent, desk = build([PLAN])
    paused = await agent.run("Summarise Q3.")
    assert paused.stop_reason == "approval" and desk.done == []
    [question] = paused.approval.questions
    assert question.tool == "todo_write" and question.options == ["Yes", "No"]
    assert paused.output.startswith("Waiting for an answer: colleague asks: Here is my plan")

    agent, desk = build([tool_call("draft", text="Q3"), DONE, "Summary drafted."])
    result = await agent.answer(paused.approval.id, "yes")
    assert result.output.startswith("Summary drafted.") and desk.done == ["Q3"]
    assert results(result)[0] == "The person approved this plan. Go ahead with it."


async def test_a_stored_no_is_feedback_and_the_plan_is_asked_about_again(tmp_path):
    def build(script):
        harness = Harness.local(tmp_path / "state", provider=FakeProvider(script))
        return colleague(tmp_path, script, harness=harness)

    agent, _ = build([PLAN])
    paused = await agent.run("Summarise Q3.")
    agent, desk = build([PLAN])                          # revised, and put again
    again = await agent.answer(paused.approval.id, "Add a section on costs")
    assert results(again)[0].startswith("The person did not approve the plan")
    assert "They said: Add a section on costs" in results(again)[0]
    assert again.stop_reason == "approval" and desk.done == []


async def test_each_new_turn_asks_again(tmp_path):
    asked: list[str] = []
    agent, _ = colleague(tmp_path, [PLAN, DONE, "First done.", PLAN, DONE, "Second done."],
                         ask=lambda q, o: asked.append(q) or "ok")
    await agent.run("First task.")
    await agent.run("Second task.")
    assert len(asked) == 2


async def test_no_answer_in_time_is_not_a_yes_unless_that_is_the_default(tmp_path):
    import asyncio

    async def slow(question, options):
        await asyncio.sleep(5)
        return "yes"

    agent, desk = colleague(tmp_path, [PLAN, tool_call("draft", text="Q3"), "Stopped."],
                            ask=slow, ask_timeout=0.05)
    result = await agent.run("Summarise Q3.")
    assert "No answer came about the plan" in results(result)[0] and desk.done == []

    agent, desk = colleague(tmp_path, [PLAN, tool_call("draft", text="Q3"), DONE, "Ok."],
                            ask=slow, ask_timeout=0.05, ask_default="yes")
    await agent.run("Summarise Q3.")
    assert desk.done == ["Q3"]


def test_confirm_plan_needs_someone_to_confirm_it(tmp_path):
    with pytest.raises(ConfigurationError, match="confirm_plan needs someone"):
        colleague(tmp_path, [])
    # Off by default: the plan is simply written, and work goes on.
    plain = Agent("c", harness=Harness.testing(FakeProvider([])), memory=False,
                  mode="cowork", workspace=Workspace(tmp_path / "w"))
    assert plain.mode.confirm_plan is False
