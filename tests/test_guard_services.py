"""Guardrails that live in a service of your own, over REST and gRPC."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from agent_harness import (
    Agent,
    AgentGuardrails,
    Blueprint,
    FakeProvider,
    GRPCGuard,
    GuardContext,
    Harness,
    HTTPGuard,
    guardrail,
)
from agent_harness.errors import ConfigurationError
from agent_harness.guardrails.functions import GuardFunction

URL = "https://guards.internal/v1/pii"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("agent_harness.llm_providers.resilience.RetryPolicy.backoff",
                        lambda self, attempt: 0.0)


def service(*answers, **options):
    """An `HTTPGuard` on a scripted service, and the requests it got. The last
    answer is given for good."""
    seen, left = [], list(answers)

    def handle(request):
        seen.append(request)
        answer = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(
            200, json=answer)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return HTTPGuard(URL, client=client, **options), seen


async def ask(guard, text="hello", **ctx):
    return await GuardFunction(guard)(text, GuardContext(**ctx))


def why(outcome):
    return outcome.violations[0].detail


# --- REST ------------------------------------------------------------------------

async def test_a_service_guards_both_ways_beside_a_lambda():
    guard, seen = service({"allowed": True, "text": "clean"}, {"allowed": True, "text": None},
                          token="t0ken")
    provider = FakeProvider(["fine"])
    agent = Agent("support", "Help.", provider=provider, model="claude-sonnet-5",
                  harness=Harness.testing(provider), memory=False,
                  guardrails={"input": [lambda t: t.replace("4242", "[card]"), guard],
                              "output": [guard]})
    result = await agent.run("my 4242")
    assert provider.requests[0].messages[-1].text == "clean" and result.output == "fine"
    came, went = (json.loads(r.content) for r in seen)
    # What the guard before it took out is not sent, not even as the task.
    assert came == {"text": "my [card]", "where": "input", "agent": "support",
                    "run_id": result.run_id, "user_id": None, "tenant_id": None}
    assert (went["where"], went["text"], went["task"]) == ("output", "fine", "clean")
    assert seen[0].headers["authorization"] == "Bearer t0ken"
    assert "t0ken" not in repr(guard)


async def test_a_refusal_says_why():
    guard, _ = service({"allowed": False, "reason": "it names a customer"})
    outcome = await ask(guard)
    assert outcome.violations[0].check == "pii" and why(outcome) == "it names a customer"
    assert not outcome.broken


async def test_a_service_that_speaks_another_way_is_described():
    guard, seen = service(
        {"results": [{"flagged": True, "category": "violence"}]},
        {"results": [{"flagged": False}]}, name="moderation",
        request={"input": "{text}", "meta": {"who": "user {user_id}", "org": "{tenant_id}"}},
        refused="results.0.flagged", reason="results.0.category")
    assert why(await ask(guard, "a {agent}", user_id="u1")) == "violence"
    # Only the template is filled in, never the text that went into it.
    assert json.loads(seen[0].content) == {
        "input": "a {agent}", "meta": {"who": "user u1", "org": None}}
    assert not (await ask(guard)).violations

    guard, seen = service(
        {"score": 0.9}, request=lambda text, ctx: {"q": text, "in": ctx.where},
        verdict=lambda answer: (answer["score"] < 0.5, "too risky"))
    assert why(await ask(guard)) == "too risky"
    assert json.loads(seen[0].content) == {"q": "hello", "in": "input"}

    guard, _ = service({"redacted": "h***"}, allowed=None, replacement="redacted")
    assert (await ask(guard)).text == "h***"


async def test_headers_can_be_made_for_each_call():
    count = iter(range(9))

    async def fresh():
        return {"X-Token": f"n{next(count)}"}

    guard, seen = service({"allowed": True}, headers=fresh)
    await ask(guard)
    await ask(guard)
    assert [r.headers["x-token"] for r in seen] == ["n0", "n1"]


async def test_an_outage_is_tried_again():
    guard, seen = service(httpx.Response(503), httpx.ConnectError("no"), {"allowed": True})
    assert not (await ask(guard)).violations and len(seen) == 3
    guard, seen = service(httpx.Response(429, headers={"retry-after": "60"}))
    assert "answered 429" in why(await ask(guard)) and len(seen) == 1    # too long to wait


async def test_an_outage_that_lasts_refuses_unless_told_otherwise(caplog):
    guard, seen = service(httpx.Response(503, text="hello"), retries=1)
    outcome = await ask(guard)
    assert outcome.broken and "it answered 503" in why(outcome) and len(seen) == 2
    guard, _ = service(httpx.Response(503), retries=0, on_error="allow")
    outcome = await ask(guard)
    assert outcome.text == "hello" and not outcome.violations
    assert "pii let a text through unchecked: it answered 503" in caplog.text


async def test_a_slow_service_is_an_outage():
    async def slow(request):
        await asyncio.sleep(30)

    client = httpx.AsyncClient(transport=httpx.MockTransport(slow))
    guard = HTTPGuard(URL, client=client, timeout=0.02, retries=0)
    assert "no answer in 0.02s" in why(await ask(guard))


@pytest.mark.parametrize("answer, said", [
    (httpx.Response(401), "answered 401"),
    (httpx.Response(302, headers={"location": "https://elsewhere"}), "answered 302"),
    (httpx.Response(200, text="<html>"), "not JSON"),
    ({"ok": True}, "no true or false at 'allowed'"),
    ({"allowed": "yes"}, "no true or false at 'allowed'"),
    ({"allowed": True, "text": 7}, "is not text"),
])
async def test_what_is_wrong_for_good_refuses_even_when_outages_pass(answer, said):
    guard, seen = service(answer, on_error="allow")
    outcome = await ask(guard)
    assert outcome.broken and said in why(outcome) and len(seen) == 1


def test_mistakes_show_when_it_is_built():
    for wrong, said in ((lambda: HTTPGuard("guards.internal/pii"), "needs an http"),
                        (lambda: HTTPGuard(URL, on_error="ignore"), "on_error"),
                        (lambda: HTTPGuard(URL, timeout=0), "timeout"),
                        (lambda: HTTPGuard(URL, allowed=None, replacement=None), "how to read"),
                        (lambda: GRPCGuard("x", None, request=str), "stub")):
        with pytest.raises(ConfigurationError, match=said):
            wrong()
    assert HTTPGuard("https://guards.internal").name == "guards.internal"


# --- in a file -------------------------------------------------------------------

def test_a_blueprint_names_services_by_address(monkeypatch):
    def rails(place):
        return Blueprint.model_validate({"agents": {"support": {
            "instructions": "x", "guardrails": {"input": place}}}}).build(
                "support", harness=Harness.testing(FakeProvider())).guardrails

    service = {"url": URL, "name": "company_pii", "token_env": "GUARD_TOKEN",
               "headers_env": {"X-Key": "GUARD_KEY"}, "refused": "flagged", "timeout": 2}
    monkeypatch.setenv("GUARD_KEY", "k")
    with pytest.raises(ConfigurationError, match="GUARD_TOKEN is not set"):
        rails(service)
    monkeypatch.setenv("GUARD_TOKEN", "t")
    built = rails([URL, service, "no_pii"])
    assert [g.name for g in built.input] == ["pii", "company_pii", "no_pii"]
    assert built.input[1].fn._headers == {"X-Key": "k"} and built.input[1].fn._token == "t"
    with pytest.raises(ConfigurationError, match="no option 'timout'"):
        rails({"url": URL, "timout": 2})


def test_a_sub_agents_spec_may_not_say_where_to_send_text():
    for place in (URL, [URL], {"url": URL}, [{"url": URL}]):
        with pytest.raises(ConfigurationError, match="register it"):
            AgentGuardrails.from_dict({"input": place})
    guardrail(HTTPGuard(URL), name="spec_pii")
    assert AgentGuardrails.from_dict({"input": "spec_pii"}).input[0].name == "spec_pii"


# --- gRPC ------------------------------------------------------------------------

class RpcError(Exception):
    def __init__(self, name):
        super().__init__("hello")
        self.name = name

    def code(self):
        return SimpleNamespace(name=self.name)


def stub(*answers, seen):
    left = list(answers)

    def call(message, timeout=None, metadata=None):
        seen.append((message, timeout, metadata))
        answer = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(**answer)

    async def later(message, timeout=None, metadata=None):
        return call(message, timeout, metadata)

    return call, later


@pytest.mark.parametrize("kind", [0, 1], ids=["grpc", "grpc.aio"])
async def test_a_grpc_method_is_a_guardrail(kind):
    seen = []
    method = stub(RpcError("UNAVAILABLE"), {"allowed": True, "reason": "", "text": ""},
                  {"allowed": True, "text": "h***"}, {"allowed": False, "reason": "rude"},
                  seen=seen)[kind]
    guard = GRPCGuard("tone", method, request=lambda text, ctx: (text, ctx.where),
                      metadata=[("k", "v")])
    assert (await ask(guard)).text == "hello"           # an unset field is not a text
    assert seen == [(("hello", "input"), 5.0, [("k", "v")])] * 2
    assert (await ask(guard)).text == "h***"
    assert why(await ask(guard)) == "rude"


async def test_a_grpc_failure_refuses():
    for code, tries, passes in (("UNAVAILABLE", 3, True), ("UNAUTHENTICATED", 1, False)):
        seen = []
        method = stub(RpcError(code), seen=seen)[1]
        outcome = await ask(GRPCGuard("tone", method, request=lambda text: text))
        assert outcome.broken and code in why(outcome) and len(seen) == tries
        assert "hello" not in why(outcome)
        outcome = await ask(GRPCGuard("tone", method, request=lambda text: text,
                                      on_error="allow"))
        assert bool(outcome.violations) is not passes
