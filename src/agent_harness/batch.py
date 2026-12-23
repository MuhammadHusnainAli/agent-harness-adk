"""Bulk work through a provider's batch API: cheaper, and not now.

    job = await summariser.batch({"q3": "Summarise Q3.", "q4": "Summarise Q4."})
    job.id                           # keep it — the batch can be picked up anywhere
    done = await job.wait()          # minutes to a day; polls the provider
    results = await job.results()    # {"q3": RunResult, "q4": RunResult}

Claude's Message Batches, OpenAI's Batch API and Gemini's batch mode each take a
set of requests and answer them within their window — usually a day — at about
half the price. Each request here is one turn of the agent: its instructions,
its model, the task. No tools are run, because nobody is there to run them in
between; for work that needs tools, queue it (`agent.submit`).

Every request goes through the same checks as one sent now: the input
guardrails, and the `model_egress` hook — so governance, residency and
redaction apply to a batch as they do to a call. What the answers cost is
charged to the harness's budget when they are read.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import ConfigurationError, PermissionDenied, ProviderError
from .llm_providers.base import BatchStatus, CompletionRequest
from .types import Message, ModelResponse, RunResult, Usage, new_id

__all__ = ["BatchJob", "submit_batch"]


class BatchJob:
    """One batch at a provider, as seen from an agent."""

    def __init__(self, agent: Any, batch_id: str, *, keys: Sequence[str] = (),
                 run_id: str = "") -> None:
        self.agent = agent
        self.id = batch_id
        self.keys = list(keys)
        self.run_id = run_id or new_id("batch")
        self._read = False

    @classmethod
    def load(cls, agent: Any, batch_id: str) -> BatchJob:
        """A batch submitted before — in this process or another."""
        return cls(agent, batch_id)

    @property
    def provider(self) -> Any:
        return self.agent.provider

    async def status(self) -> BatchStatus:
        return await self.provider.batch_status(self.id)

    async def wait(self, *, poll: float = 60.0, timeout: float | None = None) -> BatchStatus:
        """Until the provider is done with it — or `timeout` seconds."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            status = await self.status()
            if status.finished:
                return status
            if deadline is not None and time.monotonic() >= deadline:
                raise asyncio.TimeoutError(f"batch {self.id} is still running")
            await asyncio.sleep(poll)

    async def cancel(self) -> BatchStatus:
        return await self.provider.batch_cancel(self.id)

    async def results(self) -> dict[str, RunResult]:
        """Each task's answer as a `RunResult`, by its key. An answer the
        provider could not give has `error` set. Charged to the budget once."""
        agent = self.agent
        raw = await self.provider.batch_results(self.id)
        out: dict[str, RunResult] = {}
        total = Usage()
        for key, answer in raw.items():
            result = RunResult(agent=agent.name, run_id=f"{self.run_id}:{key}")
            if isinstance(answer, ModelResponse):
                result.usage = answer.usage
                result.stop_reason = answer.stop_reason
                try:
                    result.output = await agent.guard_text(
                        answer.text, "output", label=agent.name, run_id=result.run_id,
                        result=result)
                except Exception as exc:  # a guardrail that trips is this answer's error
                    result.error = f"{type(exc).__name__}: {exc}"
                    result.stop_reason = "error"
                total += answer.usage
            else:
                result.error = f"{type(answer).__name__}: {answer}"
                result.stop_reason = "error"
            out[key] = result
        if not self._read:
            self._read = True
            agent.harness.guard.usage += total          # paid for: it counts
            agent.harness.audit.record(agent.name, "batch_read", target=self.id,
                                       decision="ok", answers=len(out),
                                       cost_usd=total.cost_usd)
        return out


async def submit_batch(agent: Any, tasks: Mapping[str, str] | Sequence[str], *,
                       model: str | None = None) -> BatchJob:
    """Send `tasks` to the agent's provider as one batch. A mapping keeps your
    keys; a list is keyed "0", "1", ..."""
    items = (list(tasks.items()) if isinstance(tasks, Mapping)
             else [(str(n), t) for n, t in enumerate(tasks)])
    if not items:
        raise ConfigurationError("a batch needs at least one task")
    provider = agent.provider
    model = model or agent.model
    run_id = new_id("batch")
    requests: list[tuple[str, CompletionRequest]] = []
    for key, task in items:
        text = await agent.guard_text(str(task), "input", label="task", run_id=run_id)
        system = await agent.assembler.build(query=text)
        request = CompletionRequest(
            model=model, messages=[Message.user(text)], system=system,
            max_tokens=agent.max_tokens, temperature=agent.temperature,
            thinking=agent.thinking, effort=agent.effort, stop=agent.stop,
            response_schema=(agent.output_type.model_json_schema()
                             if agent.output_type else None),
            **agent.model_options)
        # The same gate a call made now goes through: residency, redaction, deny.
        egress = await agent.hooks.emit("model_egress", agent=agent.name, run_id=run_id,
                                        step=0, request=request, provider=provider,
                                        model=model)
        if egress.blocked:
            raise PermissionDenied(f"task {key!r} may not be sent to {model}: "
                                   f"{egress.reason}", tool=model, reason=egress.reason)
        requests.append((str(key), egress.replacement if egress.replaced else request))
    try:
        batch_id = await provider.batch_submit(requests)
    except ProviderError:
        raise
    agent.harness.audit.record(agent.name, "batch_submitted", target=batch_id,
                               decision="ok", tasks=len(requests), model=model,
                               provider=getattr(provider, "name", ""))
    return BatchJob(agent, batch_id, keys=[k for k, _ in requests], run_id=run_id)
