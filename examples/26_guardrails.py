"""Your own functions as guardrails, on what comes in and what goes out.

    python examples/26_guardrails.py

A function takes the text and returns nothing (let it through), a string (use
this instead) or `(False, "why")` (refuse it).
"""

from __future__ import annotations

import asyncio
import re

from agent_harness import Agent, FakeProvider, GuardContext, Harness


def no_cards(text: str) -> str:
    """Rewrites: a card number never reaches the model, or the customer."""
    return re.sub(r"\b\d{16}\b", "[card]", text)


def on_topic(text: str):
    """Refuses, and says why."""
    if "lawsuit" in text.lower():
        return False, "legal questions go to a person"


async def no_promises(text: str, ctx: GuardContext):
    """Async, and with the context: which agent, whose run, what was asked."""
    if "guarantee" in text.lower():
        return False, f"{ctx.agent} may not promise anything"


async def main() -> None:
    provider = FakeProvider([
        "We guarantee it arrives on Friday.",                       # refused, sent back
        "It should arrive on Friday. Charged to 4242424242424242.",  # rewritten
    ])
    agent = Agent("support", "Answer order questions.", provider=provider,
                  model="claude-sonnet-5", harness=Harness.testing(provider), memory=False,
                  guardrails={"input": [no_cards, on_topic],
                              "output": [no_cards, no_promises]})

    result = await agent.run("Card 4242424242424242: when does my order arrive?")
    print("the model saw: ", provider.requests[0].messages[0].text)
    print("sent back with:", provider.requests[1].messages[-1].text.splitlines()[1])
    print("the answer:    ", result.output)

    refused = await agent.run("I am filing a lawsuit.")
    print("refused:       ", refused.error)
    print("model calls:   ", len(provider.requests))


if __name__ == "__main__":
    asyncio.run(main())
