"""Your own functions as guardrails, on what comes in and on what goes out.

    def no_cards(text):
        return re.sub(r"\\b\\d{16}\\b", "[card]", text)      # a string: use this instead

    def on_topic(text):
        if "lawsuit" in text:
            return False, "legal questions go to a person"   # refused, and why

    agent = Agent("support", guardrails={"input": [no_cards, on_topic],
                                         "output": [no_cards]})

A function takes the text and returns:

| it returns | what happens |
|---|---|
| `None` or `True` | the text goes on as it is |
| a string | that string goes on in its place |
| `False` or `(False, "why")` | the text is refused |

It may be `async`, and it may take a second argument, a `GuardContext`. The
functions run in order, each on what the one before it returned. One that raises,
or returns anything else, refuses the text: a guard that is broken is not a
guard that passed. The checks this library ships (`NoPII()`, an `LLMGuard`) can
stand in the same lists, and so can a service of yours: see `guardrails.remote`.

A function marked `@guardrail` can also be given by name, in code and in a
blueprint or a sub-agent's spec. So can the shipped detectors:

    @guardrail
    def no_cards(text): ...

    Agent("support", guardrails={"input": ["no_cards", "no_injection"]})
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ..errors import ConfigurationError, GuardrailTripped
from .checks import Check, CompletionContext, Violation

__all__ = ["GuardContext", "GuardOutcome", "GuardFunction", "as_guards", "guardrail",
           "guardrail_names", "withheld"]

log = logging.getLogger("agent_harness.guardrails")


@dataclass
class GuardContext:
    """Where the text comes from. The second argument, for a function that takes one."""

    agent: str = ""
    where: Literal["input", "output"] = "input"
    #: What the agent was asked. On the way in, the text itself.
    task: str = ""
    run_id: str = ""
    user_id: str | None = None
    tenant_id: str | None = None
    #: The run so far, on the way out: its tool calls, cost and messages.
    result: Any = None


@dataclass
class GuardOutcome:
    """What the functions made of a text."""

    text: str
    violations: list[Violation] = field(default_factory=list)
    #: A function failed rather than refused: answering again will not help.
    broken: bool = False


class ServiceFailed(Exception):
    """A guard service did not do its job. Its message never quotes the text."""


def withheld(name: str) -> str:
    """What stands in a conversation where a refused text was."""
    return f"[withheld by guardrail {name}]"


def _wants_context(fn: Callable[..., Any]) -> bool:
    try:
        named = [p for p in inspect.signature(fn).parameters.values()
                 if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError):         # some builtins do not say
        return False
    if len(named) < 2:
        return False
    return named[1].default is inspect.Parameter.empty or named[1].name in ("ctx", "context")


class GuardFunction:
    """One function, or one shipped check, on the text."""

    def __init__(self, fn: Any, name: str = "") -> None:
        if not callable(fn):
            raise ConfigurationError(
                f"a guardrail must be a function that takes the text, got {fn!r}")
        if isinstance(fn, type):
            raise ConfigurationError(
                f"{fn.__name__} is a class; pass an instance of it, {fn.__name__}()")
        self.fn = fn
        # A check takes the finished run, alone; two arguments are a text and where from.
        self._context = _wants_context(fn)
        self.is_check = isinstance(fn, Check) and not self._context
        self.name = str(name or getattr(fn, "name", "") or getattr(fn, "__name__", "")
                        or type(fn).__name__)

    async def __call__(self, text: str, ctx: GuardContext) -> GuardOutcome:
        try:
            if self.is_check:
                made = self.fn(CompletionContext(agent=ctx.agent, output=text,
                                                 result=ctx.result))
            else:
                made = self.fn(text, ctx) if self._context else self.fn(text)
            if inspect.isawaitable(made):
                made = await made
        except GuardrailTripped as exc:         # refusing by raising is refusing
            return GuardOutcome(text, [Violation(self.name, str(exc))])
        except ServiceFailed as exc:
            log.warning("guardrail %s failed: %s", self.name, exc)
            return self._broken(text, f"the guardrail {self.name} itself failed ({exc})")
        except Exception as exc:
            # Only the kind of error is passed on: its message may quote the text.
            log.warning("guardrail %s failed", self.name, exc_info=exc)
            return self._broken(text, f"the guardrail {self.name} itself failed "
                                      f"({type(exc).__name__})")
        if isinstance(made, Violation):
            return GuardOutcome(text, [made])
        why = ""
        if isinstance(made, tuple) and len(made) == 2 and isinstance(made[0], bool):
            made, why = made[0], str(made[1])
        if made is None or made is True:
            return GuardOutcome(text)
        if isinstance(made, str):
            return GuardOutcome(made)
        if made is False:
            return GuardOutcome(text, [Violation(
                self.name, why or f"the {self.name} guardrail refused this")])
        return self._broken(text, f"the guardrail {self.name} returned "
                                  f"{type(made).__name__}; it may return None, True, "
                                  "False, (False, why) or a string")

    def _broken(self, text: str, detail: str) -> GuardOutcome:
        return GuardOutcome(text, [Violation(self.name, detail)], broken=True)


#: Functions that may be given by name. Filled by `guardrail`.
_NAMED: dict[str, Any] = {}


def _shipped() -> dict[str, Any]:
    from .standard import NoInjection, NoPII, NoRepetition, NoSecrets, NotToxic

    return {"no_pii": NoPII, "no_secrets": NoSecrets, "no_injection": NoInjection,
            "not_toxic": NotToxic, "no_repetition": NoRepetition}


def _same(a: Any, b: Any) -> bool:
    """The same function, or the same one again after its module was reloaded."""
    def where(f: Any) -> tuple[Any, Any]:
        return getattr(f, "__module__", None), getattr(f, "__qualname__", None)
    return a is b or (where(a) == where(b) and None not in where(a))


def guardrail(fn: Any = None, *, name: str = "") -> Any:
    """Let a function be given by name. Works as `@guardrail`, as
    `@guardrail(name="cards")`, and as a call: `guardrail(check, name="cards")`.

    The function comes back unchanged. A name that is taken is refused, so one
    module cannot quietly replace another's guardrail.
    """
    if fn is None:
        return lambda f: guardrail(f, name=name)
    guard = GuardFunction(fn, name)
    taken = _NAMED.get(guard.name)
    if guard.name in _shipped() or (
            taken is not None and not _same(getattr(taken, "fn", None), fn)):
        raise ConfigurationError(f"a guardrail named {guard.name!r} already exists; "
                                 "give this one another with name=")
    _NAMED[guard.name] = guard
    return fn


def guardrail_names() -> list[str]:
    """Every name that can stand in an `input` or `output` list."""
    return sorted({*_NAMED, *_shipped()})


#: A sub-agent's spec can be written by a model, so it may not say where to send text.
_NO_SERVICE = ("a guard service is given as HTTPGuard(url) in code, or by its url in a "
               "blueprint; to use one here, register it with guardrail(HTTPGuard(url), "
               "name=...) and give that name")


def _by_name(name: str, where: str) -> GuardFunction:
    if name in _NAMED:
        return _NAMED[name]
    if name in _shipped():
        return GuardFunction(_shipped()[name]())
    if name.startswith(("http://", "https://")):
        raise ConfigurationError(_NO_SERVICE)
    raise ConfigurationError(
        f"there is no {where} guardrail named {name!r}. Mark the function with "
        f"@guardrail, and import the module it is in. Known: "
        f"{', '.join(guardrail_names())}")


def as_guards(items: Any, where: str) -> list[GuardFunction]:
    """One function, or several, as a list of guards."""
    if items is None:
        return []
    if isinstance(items, Mapping):
        items = [items]
    if isinstance(items, str) or callable(items) or not isinstance(items, Iterable):
        items = [items]
    items = list(items)
    if any(isinstance(i, Mapping) for i in items):
        raise ConfigurationError(_NO_SERVICE)
    return [_by_name(i, where) if isinstance(i, str)
            else i if isinstance(i, GuardFunction) else GuardFunction(i) for i in items]
