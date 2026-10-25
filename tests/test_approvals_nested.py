"""Approvals everywhere: a request three levels down stops the whole tree, and
one resume carries the whole tree on — in sub-agents, handoff chains, workflow
steps and orchestrator tasks, and for governance's own `require_approval`."""

from __future__ import annotations

import asyncio
import sys

import pytest

from agent_harness import (
    Agent,
    ApprovalError,
    FakeProvider,
    Harness,
    tool,
    tool_call,
)
from agent_harness.types import ToolResultBlock


class Till:
    """Tools that write down what they did, so a test sees what ran and how often."""

    def __init__(self) -> None:
        self.refunds: list[tuple[str, float]] = []
        self.lookups: list[str] = []
        till = self

        @tool(permission="ask")
        def refund(order_id: str, amount: float) -> str:
            """Refund an order. Costs real money."""
            till.refunds.append((order_id, amount))
            return f"refunded {amount:g} on {order_id}"

        @tool
        def lookup(order_id: str) -> str:
            """Look an order up."""
            till.lookups.append(order_id)
            return f"order {order_id}: charged twice, 40 each"

        self.tools = [refund, lookup]


def results(messages) -> list[str]:
    return [b.content for m in messages for b in m.content if isinstance(b, ToolResultBlock)]


def tree(root, till, lead: list, manager: list, clerk: list):
    """lead → manager → clerk, as a new process would build them."""
    harness = Harness.local(root, provider=FakeProvider([]))
    models = {name: FakeProvider(script) for name, script in
              (("lead", lead), ("manager", manager), ("clerk", clerk))}
    clerk_agent = Agent("clerk", "Refunds orders.", tools=till.tools, harness=harness,
                        memory=False, provider=models["clerk"])
    manager_agent = Agent("manager", "Runs the refunds desk.", subagents=[clerk_agent],
                          harness=harness, memory=False, provider=models["manager"])
    lead_agent = Agent("lead", subagents=[manager_agent], harness=harness, memory=False,
                       provider=models["lead"])
    return harness, lead_agent, models


# --- the point of it --------------------------------------------------------------------------

async def test_an_approval_three_levels_down_survives_a_restart_and_resumes_the_tree(tmp_path):
    till = Till()
    harness, lead, models = tree(
        tmp_path, till,
        lead=[tool_call("delegate", agent_name="manager", task="Sort out order 4182.")],
        manager=[tool_call("delegate", agent_name="clerk", task="Refund order 4182.")],
        clerk=[[tool_call("lookup", order_id="4182"),
                tool_call("refund", order_id="4182", amount=40)]])
    paused = await lead.run("Order 4182 was charged twice.")

    assert paused.stop_reason == "approval" and paused.error is None
    approval = paused.approval
    assert approval.describe() == (
        'lead → manager → clerk wants to run refund(order_id="4182", amount=40)')
    [(path, call)] = [(p, c) for p, c in approval.leaves() if c.status == "pending"]
    assert path == ("lead", "manager", "clerk") and call.tool == "refund"
    assert till.lookups == ["4182"] and till.refunds == []
    await harness.aclose()

    # --- a new process: new harness, new agents, the same directory --------------------
    harness, lead, models = tree(tmp_path, till, lead=["The double charge is refunded."],
                                 manager=["The clerk refunded it."],
                                 clerk=["Refunded 40 on order 4182."])
    [waiting] = await harness.approvals.pending()
    assert waiting.id == approval.id and waiting.summary()["calls"][0]["path"] == [
        "lead", "manager", "clerk"]
    with pytest.raises(ApprovalError, match="still waiting for an answer on: refund"):
        await lead.resume_approval(approval.id)
    await harness.approvals.approve(approval.id, by="maria")
    result = await lead.resume_approval(approval.id)

    assert result.stop_reason == "end_turn"
    assert result.output == "The double charge is refunded."
    # The refund ran once, as approved; the lookup that had run was not run again.
    assert till.refunds == [("4182", 40.0)] and till.lookups == ["4182"]
    # Every level was asked once after the pause — none chose its call again.
    assert [len(models[n].requests) for n in ("lead", "manager", "clerk")] == [1, 1, 1]
    # Each level got the level below's answer as the result of its own call.
    assert results(result.messages) == ["The clerk refunded it."]
    manager_run = result.children[-1]
    assert results(manager_run.messages) == ["Refunded 40 on order 4182."]
    clerk_run = manager_run.children[-1]
    assert results(clerk_run.messages) == [
        "order 4182: charged twice, 40 each", "refunded 40 on 4182"]
    record = await harness.approvals.get(approval.id)
    assert record.status == "resumed" and record.outcome["stop_reason"] == "end_turn"


async def test_a_no_three_levels_down_is_read_by_the_agent_that_asked(tmp_path):
    till = Till()
    harness, lead, _ = tree(
        tmp_path, till,
        lead=[tool_call("delegate", agent_name="manager", task="Refund 4182.")],
        manager=[tool_call("delegate", agent_name="clerk", task="Refund 4182.")],
        clerk=[tool_call("refund", order_id="4182", amount=900)])
    paused = await lead.run("Refund 4182 in full.")
    harness, lead, models = tree(tmp_path, till, lead=["Not refunded."],
                                 manager=["Finance said no."], clerk=["Declined."])
    await harness.approvals.deny(paused.approval.id, by="omar", note="over the limit")
    result = await lead.resume_approval(paused.approval.id)
    assert till.refunds == []
    clerk_run = result.children[-1].children[-1]
    assert results(clerk_run.messages) == [
        "Not permitted: declined by omar: over the limit"]


async def test_a_sub_agent_that_stops_again_stops_the_tree_again(tmp_path):
    till = Till()
    harness, lead, _ = tree(
        tmp_path, till,
        lead=[tool_call("delegate", agent_name="manager", task="Refund both.")],
        manager=[tool_call("delegate", agent_name="clerk", task="Refund both.")],
        clerk=[tool_call("refund", order_id="1", amount=1)])
    first = await lead.run("Refund orders 1 and 2.")
    harness, lead, _ = tree(tmp_path, till, lead=["Both refunded."],
                            manager=["Both done."],
                            clerk=[tool_call("refund", order_id="2", amount=2),
                                   "Both refunded."])
    await harness.approvals.approve(first.approval.id, by="maria")
    second = await lead.resume_approval(first.approval.id)
    assert second.stop_reason == "approval" and till.refunds == [("1", 1.0)]
    assert "lead → manager → clerk wants to run refund(order_id=\"2\"" in (
        second.approval.describe())
    await harness.approvals.approve(second.approval.id, by="maria")
    done = await lead.resume_approval(second.approval.id)
    assert done.output == "Both refunded." and till.refunds == [("1", 1.0), ("2", 2.0)]


async def test_a_specialist_written_at_run_time_is_built_again_to_carry_on(tmp_path):
    till = Till()
    spec_json = ('{"name": "refunder", "description": "Refunds orders.", '
                 '"instructions": "Refund what you are asked to.", '
                 '"tools": ["refund"]}')

    def make(script):
        # The lead's provider is the whole tree's: the factory that writes the
        # spec, and the specialist built from it, draw from the same script.
        harness = Harness.local(tmp_path, provider=FakeProvider([]))
        lead = Agent("lead", tools=till.tools, harness=harness, memory=False,
                     provider=FakeProvider(script), runtime_agents=True)
        return harness, lead

    harness, lead = make([tool_call("spawn_agent", task="Refund order 7."), spec_json,
                          tool_call("refund", order_id="7", amount=7)])
    paused = await lead.run("Refund order 7.")
    assert paused.stop_reason == "approval"
    assert paused.approval.calls[0].spec["name"] == "refunder"

    # A new process has never seen "refunder": it is built again from its spec,
    # without asking the factory for a new one.
    harness, lead = make(["Refunded order 7.", "Refunded."])
    await harness.approvals.approve(paused.approval.id, by="maria")
    result = await lead.resume_approval(paused.approval.id)
    assert result.output == "Refunded." and till.refunds == [("7", 7.0)]
    assert "refunder" in lead._subagents


async def test_without_a_store_a_sub_agent_is_refused_as_before():
    till = Till()
    harness = Harness.testing(FakeProvider([]))
    clerk = Agent("clerk", "Refunds.", tools=till.tools, harness=harness, memory=False,
                  provider=FakeProvider([tool_call("refund", order_id="2", amount=2),
                                         "I could not."]))
    lead = Agent("lead", subagents=[clerk], harness=harness, memory=False,
                 provider=FakeProvider([
                     tool_call("delegate", agent_name="clerk", task="Refund order 2."),
                     "The clerk could not."]))
    result = await lead.run("Have order 2 refunded.")
    assert result.stop_reason == "end_turn" and till.refunds == []



# --- a conversation that was handed on ---------------------------------------------------------

def desk(root, till, triage: list, billing: list):
    harness = Harness.local(root, provider=FakeProvider([]))
    models = {"triage": FakeProvider(triage), "billing": FakeProvider(billing)}
    billing_agent = Agent("billing", "Handles refunds.", tools=till.tools,
                          harness=harness, memory=False, mode="chat",
                          provider=models["billing"])
    triage_agent = Agent("triage", harness=harness, memory=False, mode="chat",
                         handoffs=[billing_agent], provider=models["triage"])
    return harness, triage_agent, models


async def test_a_conversation_handed_on_stops_where_it_is_and_resumes_from_the_entry(
        tmp_path):
    till = Till()
    harness, triage, _ = desk(
        tmp_path, till,
        triage=[tool_call("handoff", agent_name="billing", reason="a refund")],
        billing=[tool_call("refund", order_id="4182", amount=40)])
    paused = await triage.run("I was charged twice for 4182.")
    assert paused.stop_reason == "approval"
    assert paused.approval.agent == "billing"
    assert paused.approval.origin == {"kind": "agent", "entry": "triage"}
    assert paused.approval.describe() == (
        'billing wants to run refund(order_id="4182", amount=40)')

    harness, triage, models = desk(tmp_path, till, triage=[],
                                   billing=["Refunded 40.", "You're welcome."])
    await harness.approvals.approve(paused.approval.id, by="maria")
    result = await triage.resume_approval(paused.approval.id)   # asked of triage
    assert result.output == "Refunded 40." and result.agent == "billing"
    assert till.refunds == [("4182", 40.0)] and models["triage"].requests == []
    # The conversation is still billing's: the next turn goes straight there.
    await triage.resume(paused.session_id)
    again = await triage.run("Thanks!")
    assert again.output == "You're welcome." and models["triage"].requests == []


# --- a workflow's steps --------------------------------------------------------------------

def refunds_flow(root, till, clerk_script: list):
    from agent_harness import Workflow

    harness = Harness.local(root, provider=FakeProvider([]))
    clerk = Agent("clerk", "Refunds.", tools=till.tools, harness=harness, memory=False,
                  provider=FakeProvider(clerk_script))
    flow = Workflow({
        "name": "refunds",
        "inputs": {"order": {"required": True}},
        "steps": [
            {"id": "find", "tool": "lookup", "args": {"order_id": "{{ inputs.order }}"}},
            {"id": "mark", "set": {"seen": "{{ inputs.order }}"}},
            {"id": "settle", "agent": "clerk",
             "input": "Refund {{ inputs.order }}: {{ steps.find.output }}"},
            {"id": "close", "tool": "lookup", "args": {"order_id": "{{ state.seen }}-closed"}},
        ],
        "output": "{{ steps.settle.output }}",
    }, agents=[clerk], tools=till.tools, harness=harness)
    return harness, flow, clerk


async def test_a_workflow_step_that_stops_stops_the_workflow_and_resumes_it(tmp_path):
    till = Till()
    harness, flow, _ = refunds_flow(tmp_path, till,
                                    [tool_call("refund", order_id="4182", amount=40)])
    paused = await flow.run({"order": "4182"})
    assert paused.status == "paused" and paused.approval is not None
    assert paused.approval.describe() == (
        'refunds → clerk wants to run refund(order_id="4182", amount=40)')
    assert till.lookups == ["4182"]
    await harness.aclose()

    harness, flow, clerk = refunds_flow(tmp_path, till, ["Refunded 40 on 4182."])
    await harness.approvals.approve(paused.approval.id, by="maria")
    done = await flow.resume_approval(paused.approval.id)
    assert done.status == "done" and done.output == "Refunded 40 on 4182."
    # `find` ran once, before the pause; `close` once, after it. The clerk was
    # asked once more — to answer, not to choose the refund again.
    assert till.lookups == ["4182", "4182-closed"]
    assert till.refunds == [("4182", 40.0)] and len(clerk.provider.requests) == 1
    assert done.state == {"seen": "4182"} and done.run_id == paused.run_id
    with pytest.raises(ApprovalError, match="already resumed"):
        await flow.resume_approval(paused.approval.id)


async def test_a_tool_step_that_asks_stops_once_per_pass_of_a_foreach(tmp_path):
    from agent_harness import Workflow

    till = Till()

    def build():
        harness = Harness.local(tmp_path, provider=FakeProvider([]))
        return harness, Workflow({
            "name": "batch",
            "inputs": {"orders": {"required": True}},
            "steps": [{"id": "each", "foreach": "{{ inputs.orders }}", "as": "order",
                       "steps": [{"id": "pay", "tool": "refund",
                                  "args": {"order_id": "{{ order }}", "amount": 5}}]}],
        }, tools=till.tools, harness=harness)

    harness, flow = build()
    first = await flow.run({"orders": ["1", "2"]})
    assert first.status == "paused"
    assert first.approval.calls[0].id == "/each[0]/pay"

    harness, flow = build()
    await harness.approvals.approve(first.approval.id, by="maria")
    second = await flow.resume_approval(first.approval.id)
    assert second.status == "paused" and second.approval.calls[0].id == "/each[1]/pay"
    assert till.refunds == [("1", 5.0)]

    harness, flow = build()
    await harness.approvals.deny(second.approval.id, by="omar", note="not this one")
    third = await flow.resume_approval(second.approval.id)
    assert third.status == "failed" and "declined by omar: not this one" in third.error
    assert till.refunds == [("1", 5.0)]                   # once, and never the second


# --- an orchestrator's tasks -------------------------------------------------------------------

def boss_model(seen: list):
    """Plans two tasks; the refund task's worker refunds; everything else answers."""
    import json

    plan = {"goal": "Settle order 4182", "definition_of_done": ["refunded"],
            "tasks": [{"id": "t1", "statement": "Refund order 4182", "depends_on": []},
                      {"id": "t2", "statement": "Draft the apology", "depends_on": []},
                      {"id": "t3", "statement": "Send the apology",
                       "depends_on": ["t1", "t2"]}]}

    def respond(request):
        text = request.messages[0].text
        answered = [b for m in request.messages for b in m.content
                    if isinstance(b, ToolResultBlock)]
        seen.append(text.splitlines()[1] if text.startswith("## Your task") else text[:30])
        if "costed plan" in text:
            return json.dumps(plan)
        if "specification for a brand-new sub-agent" in text:
            return json.dumps({"name": "clerk_x", "description": "Does it.",
                               "instructions": "Do it.", "tools": ["refund"]})
        if "Review this deliverable" in text:
            return json.dumps({"accepted": True, "score": 1, "summary": "fine"})
        if "Consolidate these sub-agent results" in text:
            return "ALL SETTLED"
        if text.startswith("## Your task\nRefund order 4182") and not answered:
            return tool_call("refund", order_id="4182", amount=40)
        return "done"
    return respond


def boss(root, till, seen):
    from agent_harness import Orchestrator

    harness = Harness.local(root, provider=FakeProvider([boss_model(seen)], loop=True))
    return harness, Orchestrator("boss", harness=harness, tools=till.tools,
                                 check_tasks=False, critics=1)


async def test_an_orchestrator_task_that_stops_stops_the_job_and_resumes_it(tmp_path):
    till = Till()
    seen: list[str] = []
    harness, manager = boss(tmp_path, till, seen)
    paused = await manager.run("Settle order 4182.", job_id="job_4182")
    assert paused.stop_reason == "approval" and paused.error is None
    assert paused.approval.origin == {"kind": "orchestrator", "job_id": "job_4182"}
    [(path, call)] = paused.approval.leaves()
    worker = paused.approval.calls[0].child.agent       # whoever was staffed for t1
    assert path == ("boss", worker) and call.describe() == (
        'refund(order_id="4182", amount=40)')
    standing = await manager.job("job_4182")
    assert standing["status"] == "waiting"
    assert {t["id"]: t["status"] for t in standing["plan"]["tasks"]} == {
        "t1": "waiting", "t2": "done", "t3": "pending"}     # t2 went on meanwhile
    with pytest.raises(ApprovalError, match="waiting for approval"):
        await manager.resume("job_4182")

    # --- a new process ----------------------------------------------------------
    after: list[str] = []
    harness, manager = boss(tmp_path, till, after)
    await harness.approvals.approve(paused.approval.id, by="maria")
    done = await manager.resume_approval(paused.approval.id)
    assert done.stop_reason == "end_turn" and done.output == "ALL SETTLED"
    assert till.refunds == [("4182", 40.0)]
    # Not planned again, and t2 not done again. t1's worker carried on first,
    # built from the spec it was staffed with — the one spec written now is t3's.
    assert "Draft the apology" not in after and not any("costed" in s for s in after)
    assert after[0] == "Refund order 4182"
    assert sum("specification" in s for s in after) == 1
    assert (await manager.job("job_4182"))["status"] == "done"


# --- governance's require_approval ------------------------------------------------------------

async def test_a_governance_approval_outlives_the_process_and_keeps_its_quorum(tmp_path):
    from agent_harness import Trace
    from agent_harness.governance import Governance

    paid: list[float] = []

    @tool(tags=["payments"])
    def pay(amount: float) -> str:
        """Send money."""
        paid.append(amount)
        return f"paid {amount}"

    def build(script):
        gov = Governance({"rules": [{"id": "four-eyes", "on": "tool",
                                     "match": {"tags": ["payments"]},
                                     "effect": "require_approval", "approvers": 2}]})
        harness = Harness.local(tmp_path, provider=FakeProvider(script), governance=gov)
        return harness, Agent("payer", tools=[pay], harness=harness, memory=False,
                              trace=Trace(user_id="ada", tenant_id="acme"))

    harness, agent = build([tool_call("pay", amount=500)])
    started = asyncio.get_running_loop().time()
    paused = await agent.run("Pay the invoice.")
    # Not waited for in the process: stopped, and stored.
    assert asyncio.get_running_loop().time() - started < 5
    assert paused.stop_reason == "approval" and paid == []
    [call] = paused.approval.calls
    assert (call.needs, call.self_approval, call.rules) == (2, False, ["four-eyes"])

    harness, agent = build(["Paid."])
    desk = harness.approvals
    with pytest.raises(ApprovalError, match="separation of duties"):
        await desk.approve(paused.approval.id, by="ada")       # the requester
    await desk.approve(paused.approval.id, by="maria")
    assert (await desk.get(paused.approval.id)).status == "pending"   # one of two
    with pytest.raises(ApprovalError, match="already approved"):
        await desk.approve(paused.approval.id, by="maria")
    decided = await desk.approve(paused.approval.id, by="omar")
    assert decided.status == "approved"
    assert decided.calls[0].approved_by == ["maria", "omar"]

    result = await agent.resume_approval(paused.approval.id)
    assert result.output == "Paid." and paid == [500.0]
    rows = [e for e in harness.audit.entries if e.action == "governance.tool"]
    assert any("approved by maria, omar" in str(e.detail) or e.decision != "deny"
               for e in rows)


# --- the file session store, between processes -------------------------------------------------

RACE = """
import asyncio, sys, time
from pathlib import Path
from agent_harness.runtime.session import FileSessionStore
from agent_harness.errors import SessionConflict

async def main():
    root = Path(sys.argv[1])
    store = FileSessionStore(root / "sessions")
    held = await store.load("chat")              # every writer holds version 1
    held.title = sys.argv[2]
    (root / f"ready-{sys.argv[2]}").touch()
    while not (root / "go").exists():            # then all save at once
        time.sleep(0.001)
    try:
        await store.save(held)
        print("saved")
    except SessionConflict:
        print("refused")

asyncio.run(main())
"""


async def test_the_file_session_store_refuses_a_stale_save_from_another_process(tmp_path):
    from agent_harness.runtime.session import FileSessionStore, Session

    store = FileSessionStore(tmp_path / "sessions")
    for attempt in range(5):
        await store.delete("chat")
        for stale in tmp_path.glob("ready-*"):
            stale.unlink()
        (tmp_path / "go").unlink(missing_ok=True)
        await store.save(Session(id="chat", agent="a"))
        writers = [await asyncio.create_subprocess_exec(
            sys.executable, "-c", RACE, str(tmp_path), f"w{attempt}-{n}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            for n in range(8)]
        while len(list(tmp_path.glob("ready-*"))) < 8:
            await asyncio.sleep(0.01)
        (tmp_path / "go").touch()
        said = [(await w.communicate()) for w in writers]
        answers = sorted(out.decode().strip() for out, _ in said)
        # Eight processes held version 1 and saved at once: exactly one gets in.
        assert answers == ["refused"] * 7 + ["saved"], (
            answers, [e.decode()[-300:] for _, e in said])
        assert (await store.load("chat")).version == 2


# --- the point of it, across real processes -----------------------------------------------------

TREE = """
import asyncio, json, sys
from pathlib import Path
from agent_harness import Agent, FakeProvider, Harness, tool, tool_call

root, act = Path(sys.argv[1]), sys.argv[2]
log = root / "log.txt"

@tool(permission="ask")
def refund(order_id: str, amount: float) -> str:
    \"\"\"Refund an order.\"\"\"
    log.open("a").write(f"refund {order_id}\\n")
    return f"refunded {amount:g}"

@tool
def lookup(order_id: str) -> str:
    \"\"\"Look an order up.\"\"\"
    log.open("a").write(f"lookup {order_id}\\n")
    return "charged twice"

first = act == "start"
scripts = {
    "lead": [tool_call("delegate", agent_name="manager", task="Sort 4182.")] if first
            else ["Sorted."],
    "manager": [tool_call("delegate", agent_name="clerk", task="Refund 4182.")] if first
               else ["Clerk refunded it."],
    "clerk": [[tool_call("lookup", order_id="4182"),
               tool_call("refund", order_id="4182", amount=40)]] if first
             else ["Refunded."],
}
harness = Harness.local(root, provider=FakeProvider([]))
clerk = Agent("clerk", "Refunds.", tools=[refund, lookup], harness=harness, memory=False,
              provider=FakeProvider(scripts["clerk"]))
manager = Agent("manager", "Desk.", subagents=[clerk], harness=harness, memory=False,
                provider=FakeProvider(scripts["manager"]))
lead = Agent("lead", subagents=[manager], harness=harness, memory=False,
             provider=FakeProvider(scripts["lead"]))

async def main():
    if first:
        result = await lead.run("Order 4182 was charged twice.")
        print(json.dumps({"stop": result.stop_reason, "id": result.approval.id}))
    else:
        await harness.approvals.approve(sys.argv[3], by="maria")
        result = await lead.resume_approval(sys.argv[3])
        print(json.dumps({"stop": result.stop_reason, "output": result.output}))

asyncio.run(main())
"""


async def test_three_levels_down_across_two_processes(tmp_path):
    import json

    async def run(*args):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", TREE, str(tmp_path), *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await proc.communicate()
        assert proc.returncode == 0, err.decode()[-800:]
        return json.loads(out.decode())

    paused = await run("start")
    assert paused["stop"] == "approval"
    done = await run("resume", paused["id"])          # a different process
    assert done == {"stop": "end_turn", "output": "Sorted."}
    assert (tmp_path / "log.txt").read_text().splitlines() == [
        "lookup 4182", "refund 4182"]                  # each once
