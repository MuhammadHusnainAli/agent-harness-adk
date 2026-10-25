"""`ask_user` that outlives the process: a question stored as a pause, answered later."""

from __future__ import annotations

import asyncio
import time

import pytest

from agent_harness import (
    Agent,
    ApprovalError,
    FakeProvider,
    Harness,
    Trace,
    Workspace,
    modes,
    tool,
    tool_call,
)
from agent_harness.runtime.approvals import match_option
from agent_harness.types import ToolResultBlock


def make(root, script, **mode):
    """A harness on `root` and a cowork agent on it — as a new process would build them."""
    harness = Harness.local(root, provider=FakeProvider(script))
    agent = Agent("writer", harness=harness, memory=False,
                  mode=modes.cowork("fast", **mode), workspace=Workspace(root / "work"))
    return harness, agent


def results(result) -> list[str]:
    return [b.content for m in result.messages for b in m.content
            if isinstance(b, ToolResultBlock)]


ASK = tool_call("ask_user", question="Which format?", options=["PDF", "Word"])


# --- the point of it -------------------------------------------------------------------

async def test_a_question_stops_the_run_and_an_answer_in_another_process_carries_it_on(
        tmp_path):
    harness, agent = make(tmp_path, [ASK, "not reached"])
    assert "ask_user" in agent.tools
    assert "You cannot ask questions" not in agent.assembler.mode
    events = []
    async for event in agent.stream("Write up the quarter."):
        events.append(event.type)
        if event.type == "run_end":
            paused = event.data["result"]

    assert paused.stop_reason == "approval" and paused.error is None
    assert paused.output == "Waiting for an answer: writer asks: Which format? (PDF / Word)."
    assert events[-2:] == ["approval_required", "run_end"]
    [asked] = paused.approval.questions
    assert (asked.kind, asked.question, asked.options) == (
        "question", "Which format?", ["PDF", "Word"])
    await harness.aclose()

    # --- later: a new harness, a new agent ----------------------------------------
    harness, agent = make(tmp_path, ["Written up as a Word file."])
    [waiting] = await harness.approvals.pending()
    assert waiting.id == paused.approval.id
    with pytest.raises(ApprovalError, match="still waiting for an answer on: Which format"):
        await agent.resume_approval(paused.approval.id)

    result = await agent.answer(paused.approval.id, "word")      # matched to the option
    assert result.stop_reason == "end_turn" and result.output == "Written up as a Word file."
    assert result.run_id == paused.run_id and results(result) == ["Word"]
    # The model saw the answer as the result of the call it made — it was not asked again.
    assert len(harness.provider.requests) == 1
    record = await harness.approvals.get(paused.approval.id)
    assert record.status == "resumed" and record.calls[0].answer == "Word"
    assert "question_answered" in [e.action for e in harness.audit.entries]


async def test_an_answer_is_held_to_the_options_offered(tmp_path):
    harness, agent = make(tmp_path, [ASK])
    paused = await agent.run("Write it up.")
    desk = harness.approvals
    with pytest.raises(ApprovalError, match=r"'Excel' is not one of the options: 1\. PDF, 2\. Word"):
        await desk.answer(paused.approval.id, "Excel", by="ada")
    with pytest.raises(ApprovalError, match="cannot be empty"):
        await desk.answer(paused.approval.id, "  ", by="ada")
    with pytest.raises(ApprovalError, match="answer it with answer"):
        await desk.approve(paused.approval.id, by="ada")
    answered = await desk.answer(paused.approval.id, "1", by="ada")     # by number
    assert answered.calls[0].answer == "PDF" and answered.status == "approved"
    with pytest.raises(ApprovalError, match="already approved"):
        await desk.answer(paused.approval.id, "Word", by="ada")


async def test_a_question_that_allows_another_answer_takes_one(tmp_path):
    ask = tool_call("ask_user", question="Which format?", options=["PDF", "Word"],
                    allow_other=True)
    harness, agent = make(tmp_path, [ask, "Done as Markdown."])
    paused = await agent.run("Write it up.")
    result = await agent.answer(paused.approval.id, "Markdown, please")
    assert results(result) == ["Markdown, please"]


async def test_a_declined_question_tells_the_agent_to_assume(tmp_path):
    harness, agent = make(tmp_path, [ASK, "I went with PDF."])
    paused = await agent.run("Write it up.")
    await harness.approvals.deny(paused.approval.id, by="ada", note="your call")
    result = await agent.resume_approval(paused.approval.id)
    assert results(result) == [
        "ada chose not to answer: your call. Make the reasonable assumption and say "
        "what you assumed."]


# --- time ---------------------------------------------------------------------------------

async def test_an_unanswered_question_expires_and_the_default_answer_is_used(tmp_path):
    harness, agent = make(tmp_path, [ASK], ask_timeout=0.05, ask_default="PDF")
    paused = await agent.run("Write it up.")
    assert paused.approval.expires == pytest.approx(paused.approval.created + 0.05)
    await asyncio.sleep(0.08)

    harness, agent = make(tmp_path, ["Written as a PDF."], ask_timeout=0.05,
                          ask_default="PDF")
    with pytest.raises(ApprovalError, match="expired without an answer"):
        await harness.approvals.answer(paused.approval.id, "Word", by="ada")
    result = await agent.resume_approval(paused.approval.id)
    assert results(result) == ["No answer came in time. Go ahead with the default: PDF"]


async def test_an_asker_in_process_is_timed_out_and_the_default_used(tmp_path):
    async def slow(question, options):
        await asyncio.sleep(5)
        return "Word"

    harness = Harness.testing(FakeProvider([ASK, "Went with PDF."]))
    agent = Agent("writer", harness=harness, memory=False,
                  mode=modes.cowork("fast", ask=slow, ask_timeout=0.05, ask_default="PDF"))
    started = time.monotonic()
    result = await agent.run("Write it up.")
    assert time.monotonic() - started < 2
    assert results(result) == ["No answer came in time. Go ahead with the default: PDF"]

    def sleepy(question, options):            # a sync asker is waited for in a thread
        time.sleep(0.3)
        return "Word"

    harness = Harness.testing(FakeProvider([ASK, "Went on."]))
    agent = Agent("writer", harness=harness, memory=False,
                  mode=modes.cowork("fast", ask=sleepy, ask_timeout=0.05))
    result = await agent.run("Write it up.")
    assert results(result) == [
        "(no answer) — make the reasonable assumption and say what you assumed."]


async def test_an_asker_in_process_is_held_to_the_options_and_asked_again():
    answers = iter(["Excel", "2"])
    asked = []

    def ask(question, options):
        asked.append(question)
        return next(answers)

    harness = Harness.testing(FakeProvider([ASK, "Done."]))
    agent = Agent("writer", harness=harness, memory=False,
                  mode=modes.cowork("fast", ask=ask))
    result = await agent.run("Write it up.")
    assert results(result) == ["Word"] and len(asked) == 2

    harness = Harness.testing(FakeProvider([ASK, "Done."]))
    agent = Agent("writer", harness=harness, memory=False,
                  mode=modes.cowork("fast", ask=lambda q, o: "Excel", ask_default="PDF"))
    result = await agent.run("Write it up.")
    assert results(result) == [
        "The answer 'Excel' is not one of the options offered (PDF, Word). No answer "
        "came in time. Go ahead with the default: PDF"]


# --- who may, and where it does not pause ----------------------------------------------------

async def test_only_the_agent_and_person_the_run_is_for_may_answer(tmp_path):
    harness = Harness.local(tmp_path, provider=FakeProvider([ASK, "Done."]))
    harness.approvals.self_approval = False      # does not stop people answering their own

    def writer(user):
        return Agent("writer", harness=harness, memory=False, mode="cowork",
                     trace=Trace(user_id=user, tenant_id="acme"))

    paused = await writer("ada").run("Write it up.")
    with pytest.raises(ApprovalError, match="no approval"):
        await writer("bob").answer(paused.approval.id, "PDF")
    assert (await harness.approvals.get(paused.approval.id)).status == "pending"
    result = await writer("ada").answer(paused.approval.id, "PDF")
    assert result.stop_reason == "end_turn"
    assert (await harness.approvals.get(paused.approval.id)).calls[0].by == "ada"


async def test_without_approvals_there_is_still_no_one_to_ask():
    agent = Agent("writer", harness=Harness.testing(FakeProvider(["Hi."])), memory=False,
                  mode="cowork")
    assert "ask_user" not in agent.tools
    # Chat and research do not ask, even where they could pause.
    harness = Harness(approvals=True, provider=FakeProvider(["Hi."]))
    assert "ask_user" not in Agent("c", harness=harness, mode="chat").tools
    assert "ask_user" in Agent("w", harness=harness, mode="cowork").tools


async def test_a_question_and_a_tool_call_in_one_step_are_each_decided(tmp_path):
    sent = []

    @tool(permission="ask")
    def send(to: str) -> str:
        """Send the report."""
        sent.append(to)
        return f"sent to {to}"

    step = [ASK, tool_call("send", to="cfo")]
    harness = Harness.local(tmp_path, provider=FakeProvider([step]))
    agent = Agent("writer", harness=harness, memory=False, mode="cowork", tools=[send])
    paused = await agent.run("Write it up and send it.")
    assert paused.output.startswith("Waiting for approval: writer wants to run "
                                    'send(to="cfo") and asks: Which format?')

    harness = Harness.local(tmp_path, provider=FakeProvider(["Sent the Word file."]))
    agent = Agent("writer", harness=harness, memory=False, mode="cowork", tools=[send])
    await harness.approvals.approve(paused.approval.id, by="maria")    # the tool only
    assert (await harness.approvals.get(paused.approval.id)).status == "pending"
    result = await agent.answer(paused.approval.id, "Word")
    assert sent == ["cfo"] and results(result) == ["Word", "sent to cfo"]


def test_options_are_matched_by_text_or_number():
    assert match_option(" pdf. ", ["PDF", "Word"]) == "PDF"
    assert match_option("2", ["PDF", "Word"]) == "Word"
    assert match_option("3", ["PDF", "Word"]) is None
    assert match_option("Excel", ["PDF", "Word"]) is None
    assert match_option("anything", []) is None


def test_the_cli_answers_a_question(tmp_path, capsys):
    from agent_harness import cli

    harness, agent = make(tmp_path, [ASK])
    paused = asyncio.run(agent.run("Write it up."))
    state = ["--state", str(tmp_path)]
    assert cli.main(["approvals", "show", paused.approval.id, *state]) == 0
    assert "[pending] Which format? (PDF / Word)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="needs --text and --by"):
        cli.main(["approvals", "answer", paused.approval.id, "--by", "ada", *state])
    assert cli.main(["approvals", "answer", paused.approval.id, "--text", "word",
                     "--by", "ada", *state]) == 0
    assert "is approved" in capsys.readouterr().out
    assert cli.main(["approvals", "show", paused.approval.id, *state]) == 0
    assert "→ Word  by ada" in capsys.readouterr().out
