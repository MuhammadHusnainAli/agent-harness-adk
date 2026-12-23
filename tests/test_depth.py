"""Depth: `auto` chooses it per task, a depth sets what a run may spend, and a
research report's figures are cited."""

from __future__ import annotations

from dataclasses import replace

import pytest

from agent_harness import Agent, Budget, FakeProvider, Harness, modes, tool, tool_call
from agent_harness.modes import SPEND, choose_depth, uncited_figures
from agent_harness.types import Message, ModelResponse, Usage


@tool
def fetch(url: str) -> str:
    """Fetch a page.

    Args:
        url: the page to read.
    """
    return "Q3 revenue was 4.2M. Q3 costs were 3.1M."


# --- a depth sets what a run may spend ------------------------------------------------------

def test_a_named_depth_carries_its_spend_and_an_unnamed_one_does_not():
    harness = Harness.testing(FakeProvider([]))
    fast = Agent("a", mode="research", depth="fast", tools=[fetch], harness=harness)
    assert (fast.budget.max_usd, fast.budget.max_seconds) == SPEND["research"]["fast"]
    deep = Agent("b", mode="cowork", depth="deep", harness=harness, workspace=False)
    assert deep.budget.max_usd == SPEND["cowork"]["deep"][0] > fast.budget.max_usd
    # No depth named: no ceilings of its own, as before.
    assert Agent("c", mode="chat", harness=harness).budget is None


def test_what_the_agent_sets_wins_and_the_rest_is_filled_in():
    harness = Harness.testing(FakeProvider([]))
    agent = Agent("a", mode="chat", depth="fast", harness=harness,
                  budget=Budget(max_usd=2.0, max_steps=4))
    assert agent.budget.max_usd == 2.0                       # said: kept
    assert agent.budget.max_seconds == SPEND["chat"]["fast"][1]   # unsaid: filled
    assert agent.budget.max_steps == 4
    own = modes.chat("fast", max_usd=0.01, max_seconds=5)
    assert (own.max_usd, own.max_seconds) == (0.01, 5)


async def test_a_fast_run_stops_at_the_fast_ceiling():
    def pricey(request):
        return ModelResponse(message=Message.assistant("ok"), stop_reason="end_turn",
                             usage=Usage(input_tokens=5, output_tokens=5, calls=1,
                                         cost_usd=0.2), model="fake", provider="fake")

    harness = Harness.testing(FakeProvider([pricey], loop=True))
    agent = Agent("a", mode="chat", depth="fast", harness=harness, memory=False)
    result = await agent.run("Hi?")
    assert result.stop_reason == "budget" and result.budget_exceeded == "usd"


# --- auto ------------------------------------------------------------------------------------

def test_the_rules_settle_what_they_can():
    assert choose_depth("What is the capital of France?")[0] == "fast"
    assert choose_depth("Write a comprehensive analysis of the EV battery market")[0] == "deep"
    assert choose_depth("Just tell me quickly: is it open on Sundays")[0] == "fast"
    assert choose_depth("x " * 200)[0] == "deep"
    level, why = choose_depth("Summarise the attached notes for the team meeting tomorrow")
    assert level is None and why == "the rules could not tell"


async def test_auto_picks_a_depth_per_run_and_says_why():
    harness = Harness.testing(FakeProvider(["Paris.", "A long answer."]))
    agent = Agent("a", mode="chat", depth="auto", harness=harness, memory=False)
    assert agent.mode.auto and agent.depth == "auto" and agent.budget is None

    quick = await agent.run("What is the capital of France?")
    assert (quick.depth, quick.depth_reason) == ("fast", "a short question (6 words)")
    deep = await agent.run("Give me a thorough history of Paris.")
    assert deep.depth == "deep" and "thorough" in deep.depth_reason
    assert len(harness.provider.requests) == 2               # no extra call: the rules knew


async def test_auto_asks_a_cheap_model_only_when_the_rules_cannot_tell():
    harness = Harness.testing(FakeProvider(["deep", "Here is the summary."]))
    agent = Agent("a", mode="chat", depth="auto", harness=harness, memory=False)
    result = await agent.run("Summarise the attached notes for the team meeting tomorrow")
    assert result.depth == "deep"
    assert result.depth_reason == "the rules could not tell; the model said deep"
    first = harness.provider.requests[0]
    assert first.max_tokens == 5 and "How much work does this task need?" in (
        first.messages[0].text)
    assert result.usage.calls == 2                         # the choice is paid for too

    unclear = Agent("b", mode="chat", depth="auto", memory=False,
                    harness=Harness.testing(FakeProvider(["no idea", "ok"])))
    result = await unclear.run("Summarise the attached notes for the team meeting tomorrow")
    assert result.depth == "balanced" and "unclear" in result.depth_reason

    rules_only = replace(modes.research("auto", min_sources=0, follow_ups=False),
                         auto_ask=False)
    told = Agent("c", memory=False, harness=Harness.testing(FakeProvider(["ok"])),
                 mode=rules_only)
    result = await told.run("Summarise the attached notes for the team meeting tomorrow")
    assert result.depth == "balanced" and "balanced by default" in result.depth_reason


async def test_the_depth_chosen_sets_the_run_steps_spend_and_instructions():
    harness = Harness.testing(FakeProvider(["ok"]))
    agent = Agent("a", memory=False, harness=harness, tools=[fetch],
                  mode=modes.research("auto", min_sources=1, follow_ups=False))
    result = await agent.run("Quickly: what was Q3 revenue")
    assert result.depth == "fast"
    system = harness.provider.requests[0].system
    assert "This report needs at least 1 source." in system
    # Said outright, a step ceiling is kept whatever the depth.
    fixed = Agent("b", memory=False, harness=Harness.testing(FakeProvider(["ok"])),
                  mode="chat", depth="auto", max_steps=3)
    assert fixed.max_steps == 3 and fixed._said["max_steps"]


def test_auto_works_from_a_mapping_and_a_built_mode():
    from agent_harness.modes import resolve_mode

    built = resolve_mode({"name": "cowork", "depth": "auto", "python": True})
    assert built.auto and built.at("deep").python and built.at("deep").depth == "deep"
    assert resolve_mode(built, "auto") is built
    with pytest.raises(Exception, match="depth must be one of"):
        modes.chat("sideways")


# --- figures need citations --------------------------------------------------------------------

def test_a_figure_or_a_date_with_no_citation_is_found():
    assert uncited_figures("Revenue was 4.2M [1] against costs of 3.1M [2].") == []
    assert uncited_figures("Revenue was 4.2M. Costs rose [2].") == ["Revenue was 4.2M."]
    assert uncited_figures("Q3 went well [1]. GPT-4 is a model.") == []
    assert uncited_figures("It shipped in 2024.") == ["It shipped in 2024."]
    assert uncited_figures("1. Revenue grew [1].\n2. Costs fell [2].") == []
    assert uncited_figures("Done [1].\n\n## Sources\n- [1] https://x.com/2024/9") == []


async def test_a_research_report_with_an_uncited_figure_is_sent_back():
    script = [
        tool_call("fetch", url="https://example.com/q3"),
        tool_call("record_source", ref="https://example.com/q3", finding="revenue 4.2M"),
        "Revenue was 4.2M [1]. Costs were 3.1M.",             # the costs figure: bare
        "Revenue was 4.2M [1]. Costs were 3.1M [1].",
    ]
    harness = Harness.testing(FakeProvider(script))
    agent = Agent("analyst", tools=[fetch], harness=harness, memory=False,
                  mode=modes.research("fast", min_sources=1, follow_ups=False))
    result = await agent.run("How did Q3 go?")
    assert result.violations == []
    assert result.output.startswith("Revenue was 4.2M [1]. Costs were 3.1M [1].")
    sent_back = harness.provider.requests[-1].messages[-1].text
    assert "a figure or a date with no citation" in sent_back
    assert "“Costs were 3.1M.”" in sent_back          # named, so it can be fixed
