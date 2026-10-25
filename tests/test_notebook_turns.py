"""A cowork conversation keeps its todo list from one turn to the next."""

from __future__ import annotations

from agent_harness import Agent, FakeProvider, Harness, Workspace, modes, tool_call
from agent_harness.modes import Notebook
from agent_harness.types import Source, Todo


def todos(*items):
    return tool_call("todo_write", todos=[{"content": c, "status": s, **(
        {"note": "not needed"} if s == "skipped" else {})} for c, s in items])


async def test_the_next_turn_starts_with_the_list_the_last_one_ended_with(tmp_path):
    harness = Harness.testing(FakeProvider([
        todos(("Draft the outline", "done"), ("Write section two", "pending")),
        "Outline done; section two is next.",
        "Done.", "Done.",                       # sent back twice: the item is open
        "Section two still waits, as you can see.",
    ]))
    agent = Agent("colleague", harness=harness, memory=False,
                  mode=modes.cowork("fast"), workspace=Workspace(tmp_path))
    first = await agent.run("Start the report.")
    assert [t.status for t in first.todos] == ["done", "pending"]
    assert first.violations                       # delivered with the item still open

    second = await agent.run("Where are we?")
    # Not an empty list: the open item came along, and still holds the run to it.
    assert [(t.content, t.status) for t in second.todos] == [
        ("Draft the outline", "done"), ("Write section two", "pending")]
    assert any("still open: Write section two" in v for v in second.violations)


async def test_the_list_survives_the_process(tmp_path):
    harness = Harness.local(tmp_path, provider=FakeProvider([
        todos(("Read the notes", "done"), ("Write the summary", "in_progress")),
        "Notes read.", "Done.", "Done."]))
    agent = Agent("colleague", harness=harness, memory=False, mode="cowork",
                  workspace=Workspace(tmp_path / "work"))
    first = await agent.run("Summarise the notes.")
    stored = (await harness.sessions.load(first.session_id)).metadata["notebook"]
    assert [t["status"] for t in stored["todos"]] == ["done", "in_progress"]
    assert "evidence" not in stored             # the messages already hold what was read
    await harness.aclose()

    # --- another process, the same conversation ------------------------------------
    harness = Harness.local(tmp_path, provider=FakeProvider([
        todos(("Read the notes", "done"), ("Write the summary", "done")),
        "Summary written."]))
    agent = Agent("colleague", harness=harness, memory=False, mode="cowork",
                  workspace=Workspace(tmp_path / "work"))
    await agent.resume(first.session_id)
    seen = []
    async for event in agent.stream("Finish it."):
        if event.type == "run_end":
            second = event.data["result"]
        seen.append(event.type)
    assert second.output.startswith("Summary written.") and not second.violations
    assert [t.status for t in second.todos] == ["done", "done"]
    stored = (await harness.sessions.load(second.session_id)).metadata["notebook"]
    assert [t["status"] for t in stored["todos"]] == ["done", "done"]


async def test_questions_are_counted_per_turn(tmp_path):
    asked = []
    ask = tool_call("ask_user", question="Which format?")
    harness = Harness.testing(FakeProvider([ask, "Word it is.", ask, "PDF then."]))
    agent = Agent("colleague", harness=harness, memory=False,
                  mode=modes.cowork("fast", ask=lambda q, o: asked.append(q) or "Word",
                                    max_questions=1),
                  workspace=Workspace(tmp_path))
    await agent.run("Write it up.")
    await agent.run("And the appendix?")
    assert asked == ["Which format?", "Which format?"]


async def test_a_run_that_is_not_a_conversation_starts_clean(tmp_path):
    # Research without follow-ups keeps no thread: each run is its own report.
    harness = Harness.testing(FakeProvider(["First.", "Second."]))
    agent = Agent("analyst", harness=harness, memory=False,
                  mode=modes.research("fast", min_sources=0, follow_ups=False))
    await agent.run("One question.")
    log = agent._log
    log.metadata["notebook"] = Notebook(ledger=True).dump()
    log.metadata["notebook"]["sources"] = [{"id": 1, "ref": "https://a.example"}]
    second = await agent.run("Another question.")
    assert second.sources == []


async def test_a_list_kept_by_another_mode_is_not_taken_up(tmp_path):
    harness = Harness.testing(FakeProvider(["Hello.", "Hello again."]))
    agent = Agent("colleague", harness=harness, memory=False, mode="cowork",
                  workspace=Workspace(tmp_path))
    await agent.run("Hi.")
    kept = Notebook(ledger=True)                       # a research ledger
    kept.todos = [Todo(content="Find sources", status="pending")]
    agent._thread.metadata["notebook"] = kept.dump()
    result = await agent.run("Hi again.")
    assert result.todos == [] and not result.violations


def test_a_notebook_round_trips():
    notebook = Notebook(ledger=True, tracking=True)
    notebook.write_todos([Todo(content="Read", status="done")])
    notebook.sources.append(Source(id=1, ref="https://a.example", finding="x"))
    notebook.saw("read https://a.example")
    notebook.questions = 2
    back = Notebook.load(notebook.dump())
    assert back.dump() == notebook.dump()
    assert back.mentions("https://a.example")
    assert "evidence" not in notebook.dump(evidence=False)
