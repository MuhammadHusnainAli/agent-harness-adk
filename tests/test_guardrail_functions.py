"""Your own functions as guardrails, on the way in and on the way out."""

from __future__ import annotations

import json
import re

import pytest
from pydantic import BaseModel

from agent_harness import (
    Agent,
    AgentGuardrails,
    Blueprint,
    Budget,
    FakeProvider,
    GuardContext,
    Harness,
    guardrail,
    tool,
    tool_call,
)
from agent_harness.errors import ConfigurationError, GuardrailTripped
from agent_harness.guardrails import Custom, NoPII
from agent_harness.types import Message, ModelResponse, TextBlock

CARD = "4242424242424242"


def build(script, guardrails, **kw):
    provider = FakeProvider(script)
    harness = kw.pop("harness", None) or Harness.testing(provider)
    return Agent("support", "Help.", provider=provider, model="claude-sonnet-5",
                 harness=harness, memory=False, guardrails=guardrails, **kw), provider


def no_cards(text):
    return re.sub(r"\d{16}", "[card]", text)


def no_secret(text):
    return (False, "it names the secret") if "SECRET" in text else None


def everything(result, harness):
    """Everything a run leaves behind, as one string."""
    return "".join([result.model_dump_json(), str(harness.audit.entries),
                    str([s.model_dump_json() for s in harness.sessions._held.values()]
                        if hasattr(harness.sessions, "_held") else "")])


# --- on the way in ---------------------------------------------------------------

async def test_an_input_function_rewrites_what_the_model_sees():
    agent, provider = build(["ok"], {"input": no_cards})
    result = await agent.run(f"charge {CARD}")
    assert provider.requests[0].messages[-1].text == "charge [card]"
    assert CARD not in everything(result, agent.harness)


async def test_a_refused_input_reaches_nothing():
    agent, provider = build(["ok"], {"input": [no_secret]})
    result = await agent.run("the SECRET is 1")
    assert not provider.requests
    assert result.error == ("GuardrailTripped: guardrail 'no_secret' refused this input: "
                            "it names the secret")
    assert result.stop_reason == "error" and result.output == ""
    assert result.violations == ["it names the secret"]
    assert "SECRET is 1" not in everything(result, agent.harness)
    assert any(e.action == "guardrail" and e.target == "input"
               for e in agent.harness.audit.entries)


async def test_input_functions_come_before_the_model_that_picks_a_depth():
    agent, provider = build(["balanced", "ok"], {"input": [no_secret]}, mode="chat",
                            depth="auto")
    await agent.run("please think about the SECRET for a while and tell me more of it")
    assert not provider.requests


async def test_functions_run_in_order_and_see_the_context():
    seen = []

    async def second(text, ctx: GuardContext):
        seen.append((text, ctx.agent, ctx.where, ctx.task))
        return text + "!"

    agent, provider = build(["fine"], {"input": [no_cards, second], "output": second})
    result = await agent.run(CARD)
    assert provider.requests[0].messages[-1].text == "[card]!"
    assert result.output == "fine!"
    assert seen == [("[card]", "support", "input", CARD),
                    ("fine", "support", "output", "[card]!")]


async def test_what_came_with_the_task_stays_with_it():
    agent, provider = build(["ok"], {"input": no_cards})
    from agent_harness.types import attach
    picture = attach(b"\x89PNG\r\n\x1a\n" + b"0" * 32, "image/png")
    await agent.run(Message.user(CARD, attachments=[picture]))
    sent = provider.requests[0].messages[-1]
    assert len(sent.media) == 1 and "[card]" in sent.text


# --- on the way out --------------------------------------------------------------

async def test_an_output_function_rewrites_the_answer_everywhere():
    agent, _ = build([f"your card is {CARD}"], {"output": no_cards})
    result = await agent.run("?")
    assert result.output == "your card is [card]"
    assert CARD not in everything(result, agent.harness)


async def test_a_refused_answer_is_put_right_and_not_kept():
    agent, provider = build(["the SECRET", "all good"], {"output": [no_secret]})
    result = await agent.run("?")
    assert result.ok and result.output == "all good" and result.violations == []
    assert "it names the secret" in provider.requests[1].messages[-1].text
    assert "the SECRET" not in everything(result, agent.harness)


async def test_an_answer_refused_to_the_end_is_withheld():
    agent, provider = build(["the SECRET"] * 9,
                            AgentGuardrails(output=no_secret, max_retries=1))
    result = await agent.run("?")
    assert len(provider.requests) == 2
    assert "refused this output" in result.error and result.output == ""
    assert "the SECRET" not in everything(result, agent.harness)
    assert result.messages[-1].text == "[withheld by guardrail no_secret]"


async def test_nothing_is_streamed_before_the_functions_have_passed_it():
    agent, _ = build(["the SECRET", "all good"], {"output": [no_secret]})
    events = [e async for e in agent.stream("?")]
    assert [e.text for e in events if e.type == "text"] == ["all good"]
    assert not any("the SECRET" in e.model_dump_json() for e in events)

    plain, _ = build(["all good"], {"input": [no_secret]})      # input only: live tokens
    assert "".join([e.text async for e in plain.stream("?") if e.type == "text"]) == "all good"


async def test_warn_reports_and_delivers():
    agent, _ = build(["the SECRET"], AgentGuardrails(
        input=no_secret, output=no_secret, on_violation="warn"))
    result = await agent.run("SECRET?")
    assert result.ok and result.output == "the SECRET"
    assert result.violations == ["it names the secret"] * 2


async def test_structured_data_follows_the_rewritten_text():
    class Card(BaseModel):
        number: str

    agent, _ = build([json.dumps({"number": CARD})], {"output": no_cards},
                     output_type=Card)
    result = await agent.run("?")
    assert result.data.number == "[card]"

    agent, _ = build([json.dumps({"number": CARD})], {"output": lambda t: "gone"},
                     output_type=Card)
    result = await agent.run("?")
    assert "OutputContractError" in result.error


async def test_unfinished_work_is_checked_too():
    @tool
    def look() -> str:
        """Look."""
        return "x"

    said = Message.assistant([TextBlock(text="so far: the SECRET"), tool_call("look")])
    for kw in ({"max_steps": 1}, {"budget": Budget(max_steps=1)}):
        script = [ModelResponse(message=said, stop_reason="tool_use")] * 9
        agent, _ = build(script, {"output": [no_secret]}, tools=[look], **kw)
        result = await agent.run("?")
        assert "SECRET" not in result.output, kw
        assert any("withheld" in w for w in result.warnings), (kw, result.error)


# --- broken guards do not pass ------------------------------------------------------

async def test_a_guard_that_fails_refuses_without_asking_again():
    def broken(text):
        raise ValueError(f"cannot read {text}")

    for where, calls in (("input", 0), ("output", 1)):
        agent, provider = build(["the SECRET"] * 9, {where: broken})
        result = await agent.run("the SECRET")
        assert "itself failed (ValueError)" in result.error, where
        assert "the SECRET" not in result.error
        assert len(provider.requests) == calls


async def test_a_function_may_refuse_by_raising_and_must_answer_sensibly():
    def refuse(text):
        raise GuardrailTripped("not on a Sunday")

    agent, _ = build(["x"], {"input": refuse})
    assert "not on a Sunday" in (await agent.run("?")).error
    agent, _ = build(["x"], {"input": lambda text: 7})
    assert "returned int" in (await agent.run("?")).error


def test_what_is_not_a_function_is_refused_at_once():
    for wrong in (NoPII, 7):
        with pytest.raises(ConfigurationError):
            AgentGuardrails(input=wrong)


# --- the shipped checks, and async rules -----------------------------------------------

async def test_a_shipped_check_can_stand_in_the_same_lists():
    agent, provider = build(["ok"], {"input": [NoPII()]})
    result = await agent.run(f"my card is {CARD}")
    assert not provider.requests and "GuardrailTripped" in result.error


async def test_an_async_completion_rule_is_awaited():
    # It used to pass whatever it said: a coroutine is truthy.
    async def never(ctx):
        return False, "no"

    for rule in (never, Custom(never), lambda ctx: never(ctx)):
        agent, _ = build(["x"], AgentGuardrails(rule, on_violation="fail"))
        assert "did not meet" in ((await agent.run("?")).error or ""), rule


async def test_an_answer_the_text_rules_block_is_not_handed_back():
    key = "-----BEGIN RSA PRIVATE KEY-----\nabc"
    agent, _ = build([key], None)
    result = await agent.run("?")
    assert "GuardrailTripped" in result.error
    assert "PRIVATE KEY" not in result.output + str([m.text for m in result.messages])


# --- the other ways in -------------------------------------------------------------------

async def test_a_sub_agent_has_its_own():
    helper, provider = build(["the card is " + CARD], {"input": no_cards, "output": no_cards})
    lead, _ = build([tool_call("delegate", agent_name="support", task=f"use {CARD}"),
                     "done"], None, subagents=[helper])
    lead.name = "lead"
    result = await lead.run("go")
    assert CARD not in provider.requests[0].messages[-1].text
    assert CARD not in result.children[0].output


async def test_one_text_can_be_checked_by_hand():
    agent, _ = build([], {"input": no_cards, "output": no_secret})
    assert await agent.guard_text(CARD, "input") == "[card]"
    with pytest.raises(GuardrailTripped):
        await agent.guard_text("SECRET", "output")


async def test_a_batch_goes_through_them_both_ways():
    class Batching(FakeProvider):
        async def batch_submit(self, requests):
            self.sent = [r.messages[-1].text for _, r in requests]
            return "b1"

        async def batch_results(self, batch_id):
            def say(text):
                return ModelResponse(message=Message.assistant(text), stop_reason="end_turn")
            return {"0": say(f"paid with {CARD}"), "1": say("the SECRET")}

    provider = Batching([])
    agent = Agent("support", provider=provider, model="claude-sonnet-5", memory=False,
                  harness=Harness.testing(provider),
                  guardrails={"input": no_cards, "output": [no_cards, no_secret]})
    job = await agent.batch([f"charge {CARD}", "x"])
    assert provider.sent == ["charge [card]", "x"]
    results = await job.results()
    assert results["0"].output == "paid with [card]"
    assert results["1"].output == "" and "refused this output" in results["1"].error


async def test_what_is_refused_is_in_no_file(tmp_path):
    def left_behind(folder):
        return [f.name for f in folder.rglob("*") if f.is_file() and b"SECRET" in f.read_bytes()]

    cases = {"in": (["ok"], {"input": no_secret}, "the SECRET"),
             "retried": (["the SECRET", "fine"], {"output": no_secret}, "?"),
             "refused": (["the SECRET"] * 5, {"output": no_secret}, "?"),
             "rewritten": (["the SECRET"], {"output": lambda t: t.replace("SECRET", "x")}, "?")}
    for name, (script, rails, task) in cases.items():
        folder = tmp_path / name
        harness, provider = Harness.local(folder), FakeProvider(script)
        agent = Agent("support", provider=provider, model="claude-sonnet-5",
                      harness=harness, guardrails=rails)
        result = await agent.run(task)
        await harness.aclose()
        assert left_behind(folder) == [], name
        steps = await harness.checkpoints.history(result.run_id)
        assert [c.step for c in steps] == list(range(1, len(provider.requests) + 1)), name


@guardrail
def hide_cards(text):
    return text.replace(CARD, "[card]")


async def test_a_function_goes_by_its_name():
    agent, provider = build([f"card {CARD}"], {
        "input": ["hide_cards", "no_injection"], "output": "no_pii", "max_retries": 0})
    result = await agent.run(CARD)
    assert provider.requests[0].messages[-1].text == "[card]"
    assert result.output == "" and "no_pii" in result.error


def test_names_are_checked_when_the_agent_is_built():
    with pytest.raises(ConfigurationError, match="no input guardrail named 'no_crads'.*hide_cards"):
        AgentGuardrails(input=["no_crads"])
    with pytest.raises(ConfigurationError, match="already exists"):
        guardrail(lambda text: None, name="hide_cards")
    with pytest.raises(ConfigurationError, match="already exists"):
        guardrail(name="no_pii")(hide_cards)
    assert guardrail(hide_cards) is hide_cards          # the same one again is fine
    # Only a file a person wrote may import: a sub-agent's spec may not.
    with pytest.raises(ConfigurationError, match="no input guardrail named 'os:system'"):
        AgentGuardrails.from_dict({"input": ["os:system"]})


async def test_a_blueprint_names_functions_too():
    blueprint = Blueprint.model_validate({
        "agents": {"support": {"instructions": "x", "guardrails": "strict"}},
        "guardrails": {"strict": {"input": ["hide_cards"], "output": "textwrap:dedent"}}})
    rails = blueprint.build("support", harness=Harness.testing(FakeProvider())).guardrails
    assert [g.name for g in rails.input + rails.output] == ["hide_cards", "dedent"]


async def test_a_handoff_carries_the_text_the_functions_passed():
    provider = FakeProvider([tool_call("handoff", agent_name="billing", reason="a refund"), "done"])
    harness = Harness.testing(provider)
    common = {"provider": provider, "model": "claude-sonnet-5", "harness": harness,
              "memory": False}
    billing = Agent("billing", "Refunds.", **common)
    agent = Agent("support", "Help.", handoffs=[billing],
                  guardrails={"input": [no_cards]}, **common)
    result = await agent.run(f"refund {CARD}")
    assert result.active_agent == "billing"
    assert CARD not in everything(result, harness)
    assert CARD not in harness.journal.render()


async def test_an_object_with_a_name_is_a_function_too():
    class Redactor:
        name = "redactor"

        def __call__(self, text, ctx):
            return f"{ctx.where}: {no_cards(text)}"

    agent, provider = build(["ok"], {"input": Redactor()})
    await agent.run(CARD)
    assert provider.requests[0].messages[-1].text == "input: [card]"
