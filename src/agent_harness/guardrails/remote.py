"""Guardrails that live in a service of your own, over REST or gRPC.

    pii = HTTPGuard("https://guards.internal/v1/pii", token=os.environ["GUARD_TOKEN"])
    toxicity = GRPCGuard("toxicity", stub.Check,
                         request=lambda text, ctx: pb.CheckRequest(text=text))

    Agent("support", guardrails={"input": [pii, on_topic], "output": [pii, toxicity]})

They stand in the same lists as your functions, and do the same three things: let
the text through, replace it, or refuse it. An `HTTPGuard` posts

    {"text": ..., "where": "input", "agent": ..., "run_id": ..., "user_id": ...,
     "tenant_id": ...}                    # and "task", on the way out

and reads `{"allowed": true}`, `{"allowed": false, "reason": "..."}` or
`{"allowed": true, "text": "use this instead"}`. A service that already speaks
another way is described, not rewritten:

    HTTPGuard(url, request={"input": "{text}"}, refused="results.0.flagged",
              reason="results.0.category")

**When the service is down** the call is tried again, then the text is refused.
`on_error="allow"` lets it through instead, with a warning in the log. That is only
for an outage: a wrong address, a refused key or an answer that makes no sense
still refuses, because it would otherwise switch the guard off for good.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

from ..errors import ConfigurationError
from .functions import GuardContext, ServiceFailed, _wants_context

__all__ = ["HTTPGuard", "GRPCGuard"]

log = logging.getLogger("agent_harness.guardrails")

_MISSING: Any = object()
_FIELD = re.compile(r"\{(text|where|agent|task|run_id|user_id|tenant_id)\}")

#: The gRPC codes that mean the service is in trouble, not that the call was wrong.
_OUTAGES = frozenset({"UNKNOWN", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "INTERNAL",
                      "UNAVAILABLE"})


class _Outage(Exception):
    """The service could not answer now. Worth another try."""

    def __init__(self, said: str, wait: float | None = None) -> None:
        super().__init__(said)
        self.wait = wait


def _dig(answer: Any, path: str) -> Any:
    """`results.0.flagged`, through mappings, lists and message fields."""
    for part in path.split("."):
        if isinstance(answer, Mapping):
            answer = answer.get(part, _MISSING)
        elif part.isdigit():
            try:
                answer = answer[int(part)]
            except (IndexError, KeyError, TypeError):
                return _MISSING
        else:
            answer = getattr(answer, part, _MISSING)
        if answer is _MISSING:
            return _MISSING
    return answer


def _fields(text: str, ctx: GuardContext) -> dict[str, Any]:
    # On the way in, `ctx.task` is what was asked before the guards ahead of this
    # one rewrote it. What they took out does not leave the process.
    return {"text": text, "where": ctx.where, "agent": ctx.agent, "run_id": ctx.run_id,
            "user_id": ctx.user_id, "tenant_id": ctx.tenant_id,
            "task": ctx.task if ctx.where == "output" else text}


def _fill(template: Any, fields: dict[str, Any]) -> Any:
    if isinstance(template, Mapping):
        return {k: _fill(v, fields) for k, v in template.items()}
    if isinstance(template, (list, tuple)):
        return [_fill(v, fields) for v in template]
    if not isinstance(template, str):
        return template
    whole = _FIELD.fullmatch(template)
    if whole:
        return fields[whole[1]]
    return _FIELD.sub(lambda m: str(fields[m[1]] or ""), template)


async def _settle(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class _ServiceGuard:
    """What every guard that asks a service has: trying again, and reading the answer."""

    def __init__(self, name: str, *, verdict: Callable[[Any], Any] | None,
                 allowed: str | None, refused: str | None, reason: str | None,
                 replacement: str | None, timeout: float, retries: int,
                 on_error: Literal["block", "allow"]) -> None:
        from ..llm_providers.resilience import RetryPolicy

        if on_error not in ("block", "allow"):
            raise ConfigurationError(
                f"{name}: on_error must be 'block' or 'allow' — got {on_error!r}")
        if timeout <= 0 or retries < 0:
            raise ConfigurationError(
                f"{name}: timeout must be above 0, and retries not below 0")
        if verdict is None and not (allowed or refused or replacement):
            raise ConfigurationError(
                f"{name}: nothing says how to read the answer; give `allowed`, "
                "`refused`, `replacement` or `verdict`")
        self.name = name
        self.verdict = verdict
        self.allowed, self.refused = allowed, refused
        self.reason, self.replacement = reason, replacement
        self.timeout, self.on_error = timeout, on_error
        self.retry = RetryPolicy(max_retries=retries, initial_delay=0.2, max_delay=2.0,
                                 max_retry_after=5.0)

    async def _ask(self, text: str, ctx: GuardContext) -> Any:
        """One try. Raises `_Outage` or `ServiceFailed`."""
        raise NotImplementedError

    async def __call__(self, text: str, ctx: GuardContext) -> Any:
        attempt = 0
        while True:
            try:
                try:
                    answer = await asyncio.wait_for(self._ask(text, ctx), self.timeout)
                except (asyncio.TimeoutError, TimeoutError):
                    raise _Outage(f"no answer in {self.timeout:g}s") from None
                break
            except _Outage as exc:
                wait = exc.wait if exc.wait is not None else self.retry.backoff(attempt)
                if attempt < self.retry.max_retries and wait <= self.retry.max_retry_after:
                    attempt += 1
                    await asyncio.sleep(wait)
                    continue
                if self.on_error == "allow":
                    log.warning("guardrail %s let a text through unchecked: %s",
                                self.name, exc)
                    return None
                raise ServiceFailed(str(exc)) from None
        if self.verdict is not None:
            return await _settle(self.verdict(answer))
        return self._read(answer)

    def _read(self, answer: Any) -> Any:
        says = self.refused or self.allowed
        if says:
            found = _dig(answer, says)
            if not isinstance(found, bool):
                raise ServiceFailed(f"its answer has no true or false at {says!r}")
            if found is bool(self.refused):
                why = _dig(answer, self.reason) if self.reason else None
                return False, "" if why in (None, _MISSING) else str(why)[:500]
        new = _dig(answer, self.replacement) if self.replacement else None
        if new == "" and not isinstance(answer, (Mapping, list)):
            new = None              # a message field nobody set reads as ""
        if new is None or new is _MISSING:
            if says:
                return None
            raise ServiceFailed(f"its answer has no text at {self.replacement!r}")
        if not isinstance(new, str):
            raise ServiceFailed(f"what it has at {self.replacement!r} is not text")
        return new


class HTTPGuard(_ServiceGuard):
    """A guardrail behind a REST endpoint.

    Args:
        url: where to POST. The last part of it names the guard, unless `name` does.
        token: sent as `Authorization: Bearer …`.
        headers: sent with every call. A function (it may be async) is called each
            time, for a token that expires.
        request: the JSON to send: a function of `(text, ctx)`, or a mapping where
            `{text}`, `{where}`, `{agent}`, `{task}`, `{run_id}`, `{user_id}` and
            `{tenant_id}` are filled in.
        allowed: where the answer says it may pass, as a dotted path. `None` for a
            service that only rewrites.
        refused: where it says it may not, for a service that flags. Used instead of
            `allowed`.
        reason, replacement: where it says why, and what to use instead.
        verdict: a function of the parsed answer, returning what a guardrail returns.
            It takes the place of the four paths.
        timeout: seconds for each try.
        retries: how often to try again when the service is down or throttling.
        on_error: `"block"` or `"allow"`, once it is still down after that.
        client: your own `httpx.AsyncClient`, for mTLS or a proxy.
    """

    def __init__(self, url: str, *, name: str = "", token: str | None = None,
                 headers: Mapping[str, str]
                 | Callable[[], Mapping[str, str] | Awaitable[Mapping[str, str]]]
                 | None = None,
                 request: Mapping[str, Any] | Callable[..., Any] | None = None,
                 allowed: str | None = "allowed", refused: str | None = None,
                 reason: str | None = "reason", replacement: str | None = "text",
                 verdict: Callable[[Any], Any] | None = None, timeout: float = 5.0,
                 retries: int = 2, on_error: Literal["block", "allow"] = "block",
                 client: Any = None) -> None:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ConfigurationError(
                f"a guard service needs an http:// or https:// address — got {url!r}")
        super().__init__(
            name or parts.path.rstrip("/").rpartition("/")[2] or parts.hostname,
            verdict=verdict, allowed=allowed, refused=refused, reason=reason,
            replacement=replacement, timeout=timeout, retries=retries, on_error=on_error)
        self.url = url
        self._token, self._headers, self._request = token, headers, request
        self._given, self._client, self._loop = client, None, None

    def _http(self) -> Any:
        if self._given is not None:
            return self._given
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            import httpx

            # No redirects: they would carry the text to an address nobody chose.
            self._client = httpx.AsyncClient(timeout=self.timeout, follow_redirects=False)
            self._loop = loop
        return self._client

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None and self._loop is asyncio.get_running_loop():
            await client.aclose()

    async def _body(self, text: str, ctx: GuardContext) -> Any:
        if callable(self._request):
            return await _settle(self._request(text, ctx) if _wants_context(self._request)
                                 else self._request(text))
        fields = _fields(text, ctx)
        if self._request is not None:
            return _fill(self._request, fields)
        if ctx.where != "output":
            del fields["task"]
        return fields

    async def _ask(self, text: str, ctx: GuardContext) -> Any:
        import httpx

        from ..llm_providers.resilience import retry_after

        given = self._headers() if callable(self._headers) else self._headers
        headers = dict(await _settle(given) or {})
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            reply = await self._http().post(self.url, json=await self._body(text, ctx),
                                            headers=headers)
        except httpx.TransportError as exc:
            raise _Outage(f"it could not be reached ({type(exc).__name__})") from None
        status = reply.status_code
        if self.retry.should_retry_status(status):
            raise _Outage(f"it answered {status}", retry_after(
                reply.headers, rate_limited=status == 429))
        if not 200 <= status < 300:
            raise ServiceFailed(f"it answered {status}")
        try:
            return reply.json()
        except ValueError:
            raise ServiceFailed("its answer is not JSON") from None

    def __repr__(self) -> str:
        return f"<HTTPGuard {self.name}>"       # never the token


def _is_async(method: Any) -> bool:
    return (inspect.iscoroutinefunction(method)
            or inspect.iscoroutinefunction(vars(type(method)).get("__call__"))
            or type(method).__module__.startswith("grpc.aio"))


class GRPCGuard(_ServiceGuard):
    """A guardrail behind a gRPC method, called through your own generated stub.

        GRPCGuard("toxicity", stub.Check,
                  request=lambda text, ctx: pb.CheckRequest(text=text),
                  refused="is_toxic")

    The stub may come from `grpc.aio` or from plain `grpc`, which runs in a thread.
    The channel is yours, and so are its TLS and credentials. This library does not
    install or import `grpcio`.

    Args:
        name: what it is called in reports.
        method: a unary method of the stub.
        request: a function of `(text, ctx)` that builds the request message.
        metadata: sent with every call: pairs, or a function that returns them.

    The rest is as in `HTTPGuard`, with the paths naming fields of the reply. In
    proto3 a false nobody set and a false that was meant look the same, so prefer
    `allowed` over `refused` where the service has both.
    """

    def __init__(self, name: str, method: Callable[..., Any], *,
                 request: Callable[..., Any],
                 metadata: Sequence[tuple[str, str]] | Callable[[], Any] | None = None,
                 allowed: str | None = "allowed", refused: str | None = None,
                 reason: str | None = "reason", replacement: str | None = "text",
                 verdict: Callable[[Any], Any] | None = None, timeout: float = 5.0,
                 retries: int = 2, on_error: Literal["block", "allow"] = "block") -> None:
        if not callable(method) or not callable(request):
            raise ConfigurationError(
                f"{name}: give a method of your stub, and a function that builds its request")
        super().__init__(name, verdict=verdict, allowed=allowed, refused=refused,
                         reason=reason, replacement=replacement, timeout=timeout,
                         retries=retries, on_error=on_error)
        self.method, self._request, self._metadata = method, request, metadata

    async def _ask(self, text: str, ctx: GuardContext) -> Any:
        message = await _settle(self._request(text, ctx) if _wants_context(self._request)
                                else self._request(text))
        options: dict[str, Any] = {"timeout": self.timeout}
        if self._metadata is not None:
            options["metadata"] = await _settle(
                self._metadata() if callable(self._metadata) else self._metadata)
        try:
            if _is_async(self.method):
                return await self.method(message, **options)
            return await _settle(await asyncio.to_thread(self.method, message, **options))
        except Exception as exc:
            code = getattr(exc, "code", None)
            status = getattr(code() if callable(code) else None, "name", None)
            if status is None:
                raise
            if status in _OUTAGES:
                raise _Outage(f"it answered {status}") from None
            raise ServiceFailed(f"it answered {status}") from None

    def __repr__(self) -> str:
        return f"<GRPCGuard {self.name}>"


def guard_from_config(config: str | Mapping[str, Any]) -> HTTPGuard:
    """A guard service as a file names it: its address, or a mapping with `url` and
    the options of `HTTPGuard`. Secrets are named (`token_env`, `headers_env`), never
    written in the file."""
    import os

    options = {"url": config} if isinstance(config, str) else dict(config)
    url = options.pop("url", None)
    if not isinstance(url, str):
        raise ConfigurationError("a guard service needs a `url`")

    def secret(variable: Any) -> str:
        value = os.environ.get(str(variable))
        if not value:
            raise ConfigurationError(f"the environment variable {variable} is not set")
        return value

    token = options.pop("token_env", None)
    named = options.pop("headers_env", None) or {}
    known = {"name", "headers", "request", "allowed", "refused", "reason", "replacement",
             "timeout", "retries", "on_error"}
    unknown = sorted(set(options) - known)
    if unknown:
        raise ConfigurationError(
            f"a guard service has no option {unknown[0]!r}; it takes url, token_env, "
            f"headers_env, {', '.join(sorted(known))}")
    options["headers"] = {**(options.get("headers") or {}),
                          **{header: secret(variable) for header, variable in named.items()}}
    return HTTPGuard(url, token=secret(token) if token else None, **options)
