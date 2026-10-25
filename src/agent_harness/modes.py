"""Modes: what kind of work an agent does, and how hard it works at it.

    Agent("helper", mode="chat")
    Agent("analyst", mode="research", depth="deep", tools=[search, http_fetch])
    Agent("colleague", mode="cowork", workspace=Workspace("./project"))

An agent with no mode is the plain loop, exactly as you configured it. A mode is
a way of working laid over that loop:

- **chat** — a conversation. The agent keeps the thread between calls, so the
  second `run()` is the second turn rather than a stranger's first.
- **research** — a report someone can check. The agent plans the questions,
  records every source it relies on in a ledger, and cites by number. A citation
  to something it never recorded, or a source it never actually read, is refused.
  A follow-up question keeps the same ledger and the same numbers.
- **cowork** — a task handed over and carried through. The agent keeps a todo
  list, works in a workspace, may ask you a question, spins up helpers for the
  parts that can run side by side, and hands back the files it produced.

`depth` is the second dial — `fast`, `balanced` or `deep`. It sets how many
steps the agent may take, how many sources a report needs, how many helpers it
may start, and — when you name one — which model tier does the work and what a
run may spend (`SPEND`). `auto` chooses one per run, from the task.

A mode only fills in what you left unset: `Agent(mode="cowork", max_steps=10)`
takes ten steps. To tune a mode itself, build it:

    from agent_harness import modes

    Agent("analyst", mode=modes.research("deep", min_sources=12))
    Agent("colleague", mode=modes.cowork(ask=my_question_handler, python=True))
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from .errors import ConfigurationError, ToolError
from .tools import Tool, ToolContext
from .types import Artifact, Source, Todo

__all__ = [
    "Mode",
    "Notebook",
    "MODES",
    "DEPTHS",
    "chat",
    "research",
    "cowork",
    "voice",
    "resolve_mode",
    "register_mode",
    "citations",
    "AskPending",
    "choose_depth",
    "uncited_figures",
    "SPEND",
    "depth_budget",
]

DEPTHS: tuple[str, ...] = ("fast", "balanced", "deep")

#: What each depth may spend by default, per run: (USD, seconds). Applied only
#: when a depth is named, and only to ceilings the agent's budget left unset.
SPEND: dict[str, dict[str, tuple[float, float]]] = {
    "chat": {"fast": (0.05, 60), "balanced": (0.25, 180), "deep": (1.0, 600)},
    "research": {"fast": (0.25, 300), "balanced": (1.5, 900), "deep": (6.0, 2700)},
    "cowork": {"fast": (0.5, 600), "balanced": (3.0, 1800), "deep": (15.0, 5400)},
    "voice": {"fast": (0.05, 30), "balanced": (0.15, 60), "deep": (0.5, 120)},
}

_DEPTH_ALIASES = {
    "quick": "fast", "light": "fast",
    "standard": "balanced", "normal": "balanced", "medium": "balanced",
    "default": "balanced",
    "slow": "deep", "thorough": "deep", "extended": "deep",
}

_MODE_ALIASES = {
    "deep_research": "research", "deep-research": "research",
    "deepresearch": "research", "co-work": "cowork", "co_work": "cowork",
}

#: Tools carrying this tag belong to the agent that owns the run — its todo
#: list, its line to the person. A sub-agent never inherits them.
LEAD = "lead"

# Evidence is kept by reference, so this bounds what a very long run can pin.
_EVIDENCE_CHARS = 4_000_000
_MAX_TODOS = 60
_MAX_FILE_CHARS = 400_000
_MAX_FILES = 200

Asker = Callable[[str, list[str]], Any]

#: How many times an in-process asker is asked again when its answer is not one
#: of the options.
_ASK_ATTEMPTS = 2


@dataclass(frozen=True)
class AskPending:
    """What `ask_user` returns when nobody in this process can answer: the run
    stops at this step, and the question is stored as an approval."""

    question: str
    options: tuple[str, ...] = ()
    allow_other: bool = False
    default: str = ""

    def __str__(self) -> str:
        return "Waiting for an answer."


# ---------------------------------------------------------------------------
# citations
# ---------------------------------------------------------------------------
_FENCED = re.compile(r"```.*?```", re.DOTALL)
_CITE = re.compile(r"(?<!\w)\[(\d{1,4}(?:\s*[,;–-]\s*\d{1,4})*)\]")
_HAS_SOURCE_LIST = re.compile(
    r"^\s{0,3}(?:#{1,6}\s*|\*\*)?(?:sources|references|bibliography)\b",
    re.IGNORECASE | re.MULTILINE,
)


def citations(text: str) -> set[int]:
    """The source numbers a text cites: `[3]`, `[1, 2]` and `[4-6]` all count.

    Code fences are skipped, and so is an index like `rows[0]` — a bracket
    hard against a word is not a citation.
    """
    found: set[int] = set()
    for group in _CITE.findall(_FENCED.sub(" ", text or "")):
        for part in re.split(r"[,;]", group):
            ends = [int(n) for n in re.split(r"[–-]", part) if n.strip().isdigit()]
            if len(ends) == 2 and 0 < ends[1] - ends[0] <= 50:
                found.update(range(ends[0], ends[1] + 1))
            else:
                found.update(ends)
    return found


def _normalise(ref: str) -> str:
    """A reference as it is compared: case, a trailing slash and a fragment
    are not what makes two sources different."""
    text = " ".join(str(ref).split()).casefold().rstrip(".,;")
    if "://" in text:
        text = text.split("#", 1)[0].rstrip("/")
    return text


_FIGURE = re.compile(
    r"(?<![\w.\[/])(?<!\w-)[$\u20ac\u00a3]?\d[\d,]*(?:\.\d+)?\s*"
    r"(?:%|percent\b|[kmb]n?\b|million\b|billion\b|thousand\b)?", re.IGNORECASE)
_LIST_MARK = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def uncited_figures(text: str) -> list[str]:
    """The sentences that state a number or a date and cite nothing.

    A citation anywhere in the sentence covers it. Code, headings, the source
    list, list numbering and names with a digit in them ("Q3", "GPT-4") are
    not figures.
    """
    body = _FENCED.sub(" ", text or "")
    head = _HAS_SOURCE_LIST.search(body)
    if head:
        body = body[:head.start()]
    body = _LIST_MARK.sub("", body)
    out: list[str] = []
    for sentence in _SENTENCE.split(body):
        sentence = sentence.strip()
        if not sentence or sentence.startswith("#") or citations(sentence):
            continue
        if _FIGURE.search(_CITE.sub(" ", sentence)):
            out.append(sentence if len(sentence) <= 90 else sentence[:87] + "...")
    return out


_DEEP_WORDS = ("comprehensive", "in depth", "in-depth", "thorough", "exhaustive",
               "detailed", "deep dive", "everything", "systematic", "literature",
               "due diligence", "full report", "end to end", "end-to-end")
_DEEP_HINTS = ("compare", "comparison", "analyse", "analyze", "analysis", "evaluate",
               "investigate", "research", "report", "assess", "strategy", "trade-off",
               "tradeoff", "pros and cons", "across", "survey", "market", "plan",
               "review", "audit", "migrate", "refactor", "build")
_FAST_WORDS = ("quick", "quickly", "briefly", "in short", "one line", "one word",
               "tl;dr", "tldr", "yes or no", "just tell me", "short answer")
_FAST_STARTS = ("what is", "what's", "who is", "who's", "when is", "when did",
                "where is", "define", "how many", "how much", "is it", "is there",
                "does", "do you", "can you tell me", "convert", "spell", "translate")


def choose_depth(task: str) -> tuple[str | None, str]:
    """A depth for `task` by rule — or None when the rules cannot tell, with
    the reason either way. Cheap and deterministic; the model is asked only
    when this says None."""
    text = " ".join(str(task or "").split()).casefold()
    words = len(text.split())
    deep = [w for w in _DEEP_WORDS if w in text]
    if deep:
        return "deep", f"asked for {deep[0]!r} work"
    fast = [w for w in _FAST_WORDS if w in text]
    if fast:
        return "fast", f"asked for {fast[0]!r}"
    hints = [w for w in _DEEP_HINTS if re.search(rf"\b{re.escape(w)}", text)]
    if words > 150:
        return "deep", f"a long brief ({words} words)"
    if len(hints) >= 2 and words > 25:
        return "deep", f"a {', '.join(hints[:2])} task"
    if words <= 12 and not hints and (text.startswith(_FAST_STARTS)
                                      or text.endswith("?")):
        return "fast", f"a short question ({words} words)"
    if words <= 6 and not hints:
        return "fast", f"a short request ({words} words)"
    return None, "the rules could not tell"


def depth_budget(budget: Any, mode: Mode | None) -> Any:
    """`budget` with the mode's spend ceilings filled in where it left them
    unset — so `fast` is cheap as well as quick. Ceilings you set win."""
    if mode is None or (mode.max_usd is None and mode.max_seconds is None):
        return budget
    from .runtime.budget import Budget

    base = budget or Budget()
    fill = {k: v for k, v in (("max_usd", mode.max_usd),
                              ("max_seconds", mode.max_seconds))
            if v is not None and getattr(base, k) is None}
    return base.model_copy(update=fill) if fill else budget


def _auto(factory: Callable[..., Mode], options: dict[str, Any]) -> Mode:
    """A mode whose depth is chosen per run. Built at `balanced` until then,
    with no tier and no spend ceilings of its own — those come with the depth."""
    base = factory(None, **options)
    return replace(base, depth="auto", tier=None, auto=True, factory=factory,
                   options=dict(options), max_usd=options.get("max_usd"),
                   max_seconds=options.get("max_seconds"))


def _wants_auto(depth: str | None) -> bool:
    return depth is not None and str(depth).strip().lower() == "auto"


def _spend(name: str, level: str, tier: str | None, max_usd: float | None,
           max_seconds: float | None) -> tuple[float | None, float | None]:
    """The spend ceilings a mode carries: what was asked for, or — when a depth
    was named — that depth's defaults."""
    usd, seconds = SPEND[name][level] if tier is not None else (None, None)
    return (max_usd if max_usd is not None else usd,
            max_seconds if max_seconds is not None else seconds)


# ---------------------------------------------------------------------------
# the notebook
# ---------------------------------------------------------------------------
class Notebook:
    """What a mode keeps while it works: the todo list and the source ledger.

    One per run. Sub-agents get a `child()` — their own todo list, but the same
    ledger, so a source a helper records has one number across the whole run
    and the lead can cite it as it was handed back.
    """

    def __init__(self, *, sources: list[Source] | None = None,
                 evidence: list[str] | None = None, ledger: bool = False,
                 tracking: bool = False) -> None:
        self.todos: list[Todo] = []
        self.sources: list[Source] = sources if sources is not None else []
        self._evidence: list[str] = evidence if evidence is not None else []
        #: This run keeps a source ledger, so its helpers write in it too.
        self.ledger = ledger
        #: Keep what tools returned, so a recorded source can be checked against it.
        self.tracking = tracking
        self.questions = 0
        #: The person said yes to the plan (`confirm_plan`). For this run only.
        self.plan_confirmed = False
        #: Bumped on every change, so the loop knows when to report progress.
        self.revision = 0

    def child(self) -> Notebook:
        return Notebook(sources=self.sources, evidence=self._evidence,
                        ledger=self.ledger, tracking=self.tracking)

    # ---- todos ---------------------------------------------------------
    def write_todos(self, items: Iterable[Todo]) -> list[Todo]:
        self.todos[:] = list(items)
        self.revision += 1
        return self.todos

    def open_todos(self) -> list[Todo]:
        return [t for t in self.todos if t.open]

    def todo_summary(self) -> str:
        if not self.todos:
            return "no items"
        counts = {status: sum(1 for t in self.todos if t.status == status)
                  for status in ("done", "in_progress", "pending", "skipped")}
        parts = [f"{n} {status.replace('_', ' ')}" for status, n in counts.items() if n]
        return f"{len(self.todos)} items · " + " · ".join(parts)

    # ---- evidence and sources -------------------------------------------
    def saw(self, *texts: str) -> None:
        """Remember what the run has read — tool arguments and tool results."""
        if not self.tracking:
            return
        for text in texts:
            if text:
                self._evidence.append(text)
        total = sum(len(t) for t in self._evidence)
        while total > _EVIDENCE_CHARS and len(self._evidence) > 1:
            total -= len(self._evidence.pop(0))

    def mentions(self, ref: str) -> bool:
        """Did anything this run read actually mention `ref`?"""
        needle = _normalise(ref)
        if len(needle) < 3:
            return False
        needles = {needle, needle.split("://", 1)[-1]}
        if needle.split("://", 1)[-1].startswith("www."):
            needles.add(needle.split("://", 1)[-1][4:])
        for text in self._evidence:
            lowered = text.casefold()
            if any(n in lowered for n in needles):
                return True
        return False

    def find(self, ref: str) -> Source | None:
        key = _normalise(ref)
        return next((s for s in self.sources if _normalise(s.ref) == key), None)

    def record(self, ref: str, finding: str = "", *, title: str = "",
               agent: str = "") -> Source:
        """Add a source to the ledger, or return the number it already has."""
        existing = self.find(ref)
        if existing is not None:
            if finding and finding not in existing.finding:
                existing.finding = f"{existing.finding}\n{finding}".strip()
            if title and not existing.title:
                existing.title = title
            self.revision += 1
            return existing
        source = Source(id=len(self.sources) + 1, ref=" ".join(ref.split()),
                        title=title.strip(), finding=finding.strip(), agent=agent)
        self.sources.append(source)
        self.revision += 1
        return source

    # ---- what must outlive compaction -------------------------------------
    def pins(self) -> list[str]:
        """The state a long run cannot afford to lose when its context is
        compacted: what is left to do, and which number means which source."""
        out: list[str] = []
        if self.todos:
            out.append("Your todo list: " + "; ".join(t.line() for t in self.todos))
        if self.sources:
            out.append("Sources recorded so far: " + "; ".join(
                f"{s.line()}{f' ({s.finding[:160]})' if s.finding else ''}"
                for s in self.sources))
        return out

    # ---- kept between runs -------------------------------------------------
    def dump(self, *, evidence: bool = True) -> dict[str, Any]:
        """The notebook as plain data, to be stored. Without `evidence` it is
        the todo list and the ledger only — what a conversation carries to its
        next turn, where what was read is in the messages, not worth a copy."""
        held: dict[str, Any] = {
            "todos": [t.model_dump(mode="json") for t in self.todos],
            "sources": [s.model_dump(mode="json") for s in self.sources],
            "ledger": self.ledger, "tracking": self.tracking,
            "questions": self.questions, "plan_confirmed": self.plan_confirmed}
        if evidence:
            held["evidence"] = list(self._evidence)
        return held

    @classmethod
    def load(cls, held: dict[str, Any]) -> Notebook:
        """A notebook back from `dump`."""
        notebook = cls(sources=[Source(**s) for s in held.get("sources") or []],
                       evidence=list(held.get("evidence") or []),
                       ledger=bool(held.get("ledger")),
                       tracking=bool(held.get("tracking")))
        notebook.todos = [Todo(**t) for t in held.get("todos") or []]
        notebook.questions = int(held.get("questions") or 0)
        notebook.plan_confirmed = bool(held.get("plan_confirmed"))
        return notebook

    def progress(self) -> dict[str, Any]:
        return {"todos": [t.model_dump() for t in self.todos],
                "sources": len(self.sources), "summary": self.todo_summary()}


# ---------------------------------------------------------------------------
# the mode
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Mode:
    """A way of working, resolved at one depth. Build one with `chat()`,
    `research()` or `cowork()`; `dataclasses.replace` changes a single field."""

    name: str
    depth: str = "balanced"
    description: str = ""
    #: The model tier this depth asks for. Only set when a depth was named —
    #: an agent that did not ask for one keeps the router's own choice.
    tier: str | None = None
    max_steps: int = 20
    #: How many specialists the agent may spin up for itself. 0 turns it off.
    helpers: int = 0
    workspace: bool = False
    #: Consecutive runs continue one conversation.
    conversational: bool = False
    #: Keeps a todo list, and may not finish with items still open.
    todos: bool = False
    #: Keeps a source ledger, and may only cite what is in it.
    sources: bool = False
    min_sources: int = 0
    #: A source may only be recorded if something the run read mentions it.
    verify_sources: bool = True
    #: Answers `ask_user`. Without one the agent has no way to ask, and is told so.
    ask: Asker | None = field(default=None, compare=False)
    max_questions: int = 5
    #: Works for a person who may be asked things. With no `ask`, a harness that
    #: keeps approvals stores the question and the run waits for the answer.
    asks: bool = False
    #: Seconds to wait for an answer. In process, the asker is given up on; a
    #: stored question expires. Either way the agent gets `ask_default`.
    ask_timeout: float | None = None
    #: The answer when none came in time. "" tells the agent to assume.
    ask_default: str = ""
    #: The first todo list of a run is put to the person, and nothing but the
    #: plan may be done until they say yes.
    confirm_plan: bool = False
    #: Default spend ceilings for a run at this depth. Filled into the agent's
    #: budget where it left them unset.
    max_usd: float | None = None
    max_seconds: float | None = None
    #: Every figure or date in the answer must carry a citation.
    cite_figures: bool = False
    #: `depth="auto"`: the depth is chosen per run, from the task. `factory`
    #: and `options` are how to build the mode at the depth chosen.
    auto: bool = False
    #: With `auto`, may a cheap model call settle a task the rules cannot?
    auto_ask: bool = True
    factory: Callable[..., Mode] | None = field(default=None, compare=False, repr=False)
    options: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    documents: bool = False
    python: bool = False
    #: Files written in the workspace during a run come back as artefacts.
    collect_files: bool = False
    #: The finished answer is kept as this artefact.
    report: str = ""
    #: How many times an unfinished answer is sent back before it is delivered
    #: with `result.violations` saying what is missing.
    retries: int = 2
    #: (tool this line needs, the line). "" always applies; "!name" applies
    #: only when the agent does not have that tool.
    guidance: tuple[tuple[str, str], ...] = ()
    opening: str = ""
    closing: str = ""
    wrap_up: str = "This is your last step. Answer now with what you have."

    def __post_init__(self) -> None:
        if self.depth not in DEPTHS and not (self.auto and self.depth == "auto"):
            raise ConfigurationError(
                f"depth must be one of {', '.join(DEPTHS)} — got {self.depth!r}")
        if self.max_steps < 1:
            raise ConfigurationError(f"{self.name}: max_steps must be at least 1")
        if not 0 <= self.helpers <= 100:
            raise ConfigurationError(
                f"{self.name}: helpers must be between 0 and 100 — got {self.helpers}")
        if self.ask_timeout is not None and self.ask_timeout <= 0:
            raise ConfigurationError(f"{self.name}: ask_timeout must be positive")
        if self.min_sources < 0 or self.retries < 0:
            raise ConfigurationError(
                f"{self.name}: min_sources and retries cannot be negative")

    def __str__(self) -> str:
        return self.name

    def at(self, depth: str) -> Mode:
        """This mode, built at `depth` — what an `auto` mode runs as once the
        depth for a task is chosen."""
        if self.factory is None:
            return self
        return self.factory(depth, **self.options)

    @property
    def keeps_notebook(self) -> bool:
        return self.todos or self.sources

    # ---- what the model is told -------------------------------------------
    def prompt(self, tool_names: Iterable[str] = ()) -> str:
        """The operating instructions, for the tools this agent actually has."""
        have = set(tool_names)
        lines: list[str] = []
        for needs, text in self.guidance:
            if needs.startswith("!"):
                if needs[1:] in have:
                    continue
            elif needs and needs not in have:
                continue
            lines.append(text)
        body = "\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1))
        return "\n\n".join(p for p in (self.opening, body, self.closing) if p)

    # ---- the tools a mode adds ---------------------------------------------
    def tools(self, workspace: Any = None, *, durable: bool = False) -> list[Tool]:
        """The tools this mode adds. `durable`: the harness keeps approvals, so
        a question with nobody here to answer can be stored and answered later."""
        built: list[Tool] = []
        if self.todos:
            built.append(_todo_tool(self))
        if self.sources:
            built.append(_source_tool(self))
        if self.ask is not None or (durable and self.asks):
            built.append(_ask_tool(self))
        if workspace is not None and self.documents:
            from .toolkits.documents import make_document_tool

            built.append(make_document_tool(workspace))
        if workspace is not None and self.python:
            from .toolkits.compute import make_python_tool

            built.append(make_python_tool(workspace))
        return built

    # ---- has it finished? ----------------------------------------------------
    def holds(self, tool: Tool, notebook: Notebook | None) -> str:
        """Why `tool` may not run yet — "" when it may. With `confirm_plan`,
        only the mode's own tools run before the person has said yes."""
        if (not self.confirm_plan or notebook is None or notebook.plan_confirmed
                or "mode" in tool.tags):
            return ""
        return ("Not yet: the person has not approved your plan. Write it with "
                "`todo_write` — it is shown to them — and act once they say yes.")

    def unmet(self, output: str, notebook: Notebook | None) -> list[str]:
        """What this mode still requires of an answer. Empty means done."""
        if notebook is None:
            return []
        problems: list[str] = []
        if self.todos:
            left = notebook.open_todos()
            if left:
                names = "; ".join(t.content for t in left[:8])
                more = f" (and {len(left) - 8} more)" if len(left) > 8 else ""
                problems.append(
                    f"items on your todo list are still open: {names}{more} — "
                    "finish them, or mark each one `skipped` with a note saying why")
        if self.sources:
            ids = {s.id for s in notebook.sources}
            cited = citations(output)
            unknown = sorted(cited - ids)
            if unknown:
                problems.append(
                    f"you cite {', '.join(f'[{n}]' for n in unknown)} but no such "
                    "source is recorded — cite only the numbers `record_source` "
                    "gave you")
            if len(ids) < self.min_sources:
                problems.append(
                    f"{len(ids)} of the {self.min_sources} sources this report "
                    "needs are recorded — read more and record each with "
                    "`record_source`, or say in the report what could not be found")
            elif ids and not cited & ids:
                problems.append(
                    "the report cites none of the sources you recorded — put [n] "
                    "straight after each claim that source supports")
        if self.cite_figures:
            bare = uncited_figures(output)
            if bare:
                quoted = "; ".join(f"\u201c{b}\u201d" for b in bare[:3])
                more = f" (and {len(bare) - 3} more)" if len(bare) > 3 else ""
                problems.append(
                    f"these give a figure or a date with no citation: {quoted}{more} "
                    "— put [n] after each, from a source you recorded, or take the "
                    "figure out if no source supports it")
        return problems

    @staticmethod
    def feedback(problems: Iterable[str]) -> str:
        """The message the agent is given so it can finish properly."""
        body = "\n".join(f"- {p}" for p in problems)
        return f"That is not finished yet:\n{body}\n\nPut it right, then answer again."

    # ---- handing it over -----------------------------------------------------
    def close(self, output: str, notebook: Notebook | None) -> str:
        """The answer as it is delivered: a report gains its source list."""
        if not (self.sources and notebook and notebook.sources and output):
            return output
        if _HAS_SOURCE_LIST.search(_FENCED.sub(" ", output)):
            return output
        cited = citations(output)
        rows = [s for s in notebook.sources if s.id in cited]
        heading = "Sources" if rows else "Sources consulted"
        listing = "\n".join(f"- {s.line()}" for s in rows or notebook.sources)
        return f"{output.rstrip()}\n\n## {heading}\n{listing}"

    async def artifacts(self, output: str, *, agent: str, workspace: Any = None,
                        before: dict[str, tuple[int, int]] | None = None
                        ) -> list[Artifact]:
        """What the run leaves behind: the report, and the files it wrote."""
        out: list[Artifact] = []
        if self.report and output:
            out.append(Artifact(name=self.report, content=output,
                                media_type="text/markdown", produced_by=agent))
        if self.collect_files and workspace is not None and before is not None:
            out.extend(await _collect(workspace, before, agent))
        return out


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
def _notebook(ctx: ToolContext | None, tool: str) -> Notebook:
    notebook = ctx.state.get("notebook") if ctx is not None else None
    if notebook is None:
        raise ToolError(f"{tool} only works inside a run of an agent with a mode",
                        tool=tool)
    return notebook


_YES = {"yes", "y", "ok", "okay", "approve", "approved", "go", "go ahead", "sure",
        "lgtm", "looks good", "confirm", "confirmed", "proceed"}


def plan_answer(answer: str, notebook: Notebook) -> str:
    """What the agent is told once the person has answered about its plan —
    and, for a yes, the plan is confirmed."""
    said = " ".join(str(answer or "").split()).strip().rstrip(".!").casefold()
    if said in _YES:
        notebook.plan_confirmed = True
        notebook.revision += 1
        return "The person approved this plan. Go ahead with it."
    if not said:
        return ("No answer came about the plan, so it is not approved. Do not act "
                "on it: hand over saying the plan is waiting for a yes.")
    return (f"The person did not approve the plan as it stands. They said: "
            f"{answer.strip()}\nRevise the list with `todo_write` — it will be "
            "shown to them again — and do nothing else until they approve it.")


def _plan_question(notebook: Notebook) -> str:
    listing = "\n".join(t.line() for t in notebook.todos)
    return f"Here is my plan. Shall I go ahead?\n{listing}"


def _todo_tool(mode: Mode | None = None) -> Tool:
    async def todo_write(todos: list[dict[str, Any]],
                         ctx: ToolContext | None = None) -> Any:
        notebook = _notebook(ctx, "todo_write")
        if len(todos) > _MAX_TODOS:
            raise ToolError(f"a todo list holds at most {_MAX_TODOS} items — group "
                            "the small ones", tool="todo_write")
        items: list[Todo] = []
        for n, raw in enumerate(todos, 1):
            if not isinstance(raw, dict):
                raise ToolError(f"item {n} must be an object with `content` and "
                                "`status`", tool="todo_write")
            content = str(raw.get("content") or "").strip()
            status = str(raw.get("status") or "pending").strip().lower()
            status = {"completed": "done", "complete": "done", "doing": "in_progress",
                      "in-progress": "in_progress", "todo": "pending",
                      "cancelled": "skipped", "canceled": "skipped"}.get(status, status)
            note = str(raw.get("note") or "").strip()
            if not content:
                raise ToolError(f"item {n} has no `content`", tool="todo_write")
            if status not in ("pending", "in_progress", "done", "skipped"):
                raise ToolError(
                    f"item {n}: status must be pending, in_progress, done or "
                    f"skipped — got {status!r}", tool="todo_write")
            if status == "skipped" and not note:
                raise ToolError(
                    f"item {n} is skipped without a `note` — say why it was not "
                    "done", tool="todo_write")
            items.append(Todo(content=content, status=status, note=note))
        notebook.write_todos(items)
        listing = "\n".join(t.line() for t in notebook.todos)
        written = f"{notebook.todo_summary()}\n{listing}".strip()
        if mode is None or not mode.confirm_plan or notebook.plan_confirmed:
            return written
        # The plan is put to the person before anything else is done.
        question = _plan_question(notebook)
        if mode.ask is None:
            if ctx is not None and ctx.state.get("pausable"):
                return AskPending(question, ("Yes", "No"), True, mode.ask_default)
            return (f"{written}\n\nThere is nobody to approve this plan right now, "
                    "so it may not be acted on. Hand over saying it is waiting "
                    "for a yes.")
        answer = await _put(mode, question, ["Yes", "No"])
        if answer is None:
            answer = mode.ask_default
        return f"{written}\n\n{plan_answer(answer or '', notebook)}"

    tool = Tool(
        todo_write,
        name="todo_write",
        description=(
            "Write your todo list: the whole list, every time. Call it before you "
            "start to lay out the steps, then again whenever something changes — "
            "an item started, finished, added or dropped. You may not finish while "
            "an item is still pending or in progress."
        ),
        parameters={
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "Every item on the list, in order.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string",
                                        "description": "What is to be done, in one "
                                                       "line."},
                            "status": {"type": "string",
                                       "enum": ["pending", "in_progress", "done",
                                                "skipped"]},
                            "note": {"type": "string",
                                     "description": "The outcome, or why it was "
                                                    "skipped. Required when "
                                                    "skipped."},
                        },
                        "required": ["content", "status"],
                    },
                },
            },
            "required": ["todos"],
        },
        tags=["builtin", "mode", LEAD],
    )
    # A stored question about the plan, answered after a pause, is read here.
    tool.answered = plan_answer  # type: ignore[attr-defined]
    return tool


def _source_tool(mode: Mode) -> Tool:
    def record_source(ref: str, finding: str, title: str = "",
                      ctx: ToolContext | None = None) -> str:
        notebook = _notebook(ctx, "record_source")
        ref = " ".join(str(ref).split())
        if not ref:
            raise ToolError("a source needs a `ref` — its URL, title, file path or "
                            "id", tool="record_source")
        if not str(finding).strip():
            raise ToolError("say what this source established in `finding`",
                            tool="record_source")
        if (mode.verify_sources and notebook.tracking
                and notebook.find(ref) is None and not notebook.mentions(ref)):
            raise ToolError(
                f"nothing you have read in this run mentions {ref!r}. Record a "
                "source only after a tool has returned it, and give the URL, "
                "title or id exactly as it appeared.", tool="record_source")
        source = notebook.record(ref, str(finding), title=title,
                                 agent=ctx.agent if ctx else "")
        return (f"Recorded as [{source.id}] — cite it as [{source.id}]. "
                f"{len(notebook.sources)} sources recorded so far.")

    return Tool(
        record_source,
        name="record_source",
        description=(
            "Record a source you have actually read and what it established. It "
            "returns the number to cite it by: put [n] after each claim it "
            "supports. Recording the same source again returns the same number."
        ),
        parameters={
            "type": "object",
            "properties": {
                "ref": {"type": "string",
                        "description": "The URL, document title, file path or id, "
                                       "exactly as it appeared in what you read."},
                "finding": {"type": "string",
                            "description": "What this source established — the "
                                           "fact, figure or quotation you will "
                                           "rely on."},
                "title": {"type": "string",
                          "description": "A readable title, if the ref is a URL "
                                         "or an id."},
            },
            "required": ["ref", "finding"],
        },
        tags=["builtin", "mode", "research"],
    )


def _no_answer(mode: Mode) -> str:
    if mode.ask_default:
        return (f"No answer came in time. Go ahead with the default: "
                f"{mode.ask_default}")
    return "(no answer) — make the reasonable assumption and say what you assumed."


async def _put(mode: Mode, question: str, options: list[str]) -> str | None:
    """Ask the in-process asker once. None if it did not answer in time."""
    assert mode.ask is not None
    if mode.ask_timeout is None:
        answer = mode.ask(question, options)
        if inspect.isawaitable(answer):
            answer = await answer
        return str(answer or "").strip()
    try:
        if inspect.iscoroutinefunction(mode.ask):
            answer = await asyncio.wait_for(mode.ask(question, options),
                                            mode.ask_timeout)
        else:
            # A sync asker (input(), say) cannot be interrupted: it is waited
            # for in a thread, and left behind if it overruns.
            answer = await asyncio.wait_for(
                asyncio.to_thread(mode.ask, question, options), mode.ask_timeout)
            if inspect.isawaitable(answer):
                answer = await asyncio.wait_for(answer, mode.ask_timeout)
    except asyncio.TimeoutError:
        return None
    return str(answer or "").strip()


def _ask_tool(mode: Mode) -> Tool:
    from .runtime.approvals import match_option

    async def ask_user(question: str, options: list[str] | None = None,
                       allow_other: bool = False,
                       ctx: ToolContext | None = None) -> Any:
        notebook = _notebook(ctx, "ask_user")
        question = str(question).strip()
        if not question:
            raise ToolError("there is no question to ask", tool="ask_user")
        offered = [" ".join(str(o).split()) for o in options or [] if str(o).strip()]
        if notebook.questions >= mode.max_questions:
            return (f"You have asked {mode.max_questions} questions, which is the "
                    "limit for one run. Decide this one yourself and say what you "
                    "assumed.")
        if mode.ask is None:
            if not (ctx is not None and ctx.state.get("pausable")):
                return ("There is nobody to ask right now. Make the reasonable "
                        "assumption and say what you assumed.")
            notebook.questions += 1
            # Nobody here to answer: the run stops, and the question is stored.
            return AskPending(question, tuple(offered), allow_other, mode.ask_default)
        notebook.questions += 1
        for _ in range(_ASK_ATTEMPTS):
            answer = await _put(mode, question, offered)
            if not answer:
                return _no_answer(mode)
            if not offered or allow_other:
                return match_option(answer, offered) or answer
            chosen = match_option(answer, offered)
            if chosen is not None:
                return chosen
        return (f"The answer {answer!r} is not one of the options offered "
                f"({', '.join(offered)}). " + _no_answer(mode))

    return Tool(
        ask_user,
        name="ask_user",
        description=(
            "Ask the person you are working for one question and wait for the "
            "answer. Use it only for a decision that is theirs to make and that "
            "changes what you do next — never for something you can look up or "
            "reasonably assume."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string",
                             "description": "One clear question, with the context "
                                            "needed to answer it."},
                "options": {"type": "array", "items": {"type": "string"},
                            "description": "The choices, if there are only a few. "
                                           "The answer will be one of them."},
                "allow_other": {"type": "boolean",
                                "description": "Accept an answer that is not one "
                                               "of the options."},
            },
            "required": ["question"],
        },
        tags=["builtin", "mode", "human", LEAD],
    )


async def _collect(workspace: Any, before: dict[str, tuple[int, int]],
                   agent: str) -> list[Artifact]:
    """Every file the run created or changed in its workspace, as an artefact.

    From a sandbox the file is brought down to this machine, so the artefact
    outlives the sandbox it was written in.
    """
    import mimetypes

    out: list[Artifact] = []
    for relative in (await workspace.achanged(before))[:_MAX_FILES]:
        media_type = mimetypes.guess_type(relative)[0] or "text/plain"
        content = ""
        try:
            path = str(await workspace.materialize(relative))
        except (ToolError, OSError):
            # Too large to bring down, or gone again: say where it is instead.
            uri = getattr(workspace, "uri", None)
            path = uri(relative) if uri else str(workspace.root / relative)
        else:
            try:
                from pathlib import Path

                if Path(path).stat().st_size <= _MAX_FILE_CHARS:
                    content = Path(path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # Not text: the path is what is worth handing back.
                media_type = (mimetypes.guess_type(relative)[0]
                              or "application/octet-stream")
        out.append(Artifact(name=relative, content=content, path=path,
                            media_type=media_type, produced_by=agent))
    return out


# ---------------------------------------------------------------------------
# the three modes
# ---------------------------------------------------------------------------
def _depth(value: str | None) -> tuple[str, str | None]:
    """(the depth to work at, the tier it asks for).

    No depth named means balanced work on whatever model the router picks —
    naming one is what asks for a tier.
    """
    if value is None:
        return "balanced", None
    name = str(value).strip().lower().replace("-", "_")
    name = _DEPTH_ALIASES.get(name, name)
    if name not in DEPTHS:
        raise ConfigurationError(
            f"depth must be one of {', '.join(DEPTHS)} — got {value!r}")
    return name, name


def chat(depth: str | None = None, *, max_steps: int | None = None,
         max_usd: float | None = None, max_seconds: float | None = None) -> Mode:
    """A conversation: quick turns, and the thread kept between them."""
    if _wants_auto(depth):
        return _auto(chat, {"max_steps": max_steps, "max_usd": max_usd,
                            "max_seconds": max_seconds})
    level, tier = _depth(depth)
    usd, seconds = _spend("chat", level, tier, max_usd, max_seconds)
    return Mode(
        name="chat", depth=level, tier=tier, max_usd=usd, max_seconds=seconds,
        description="A conversation that keeps its thread between turns.",
        max_steps=max_steps or {"fast": 6, "balanced": 12, "deep": 20}[level],
        conversational=True,
        opening=("You are in a conversation. Answer the message in front of you, "
                 "directly, at the length it deserves — a short question gets a "
                 "short answer."),
        guidance=(
            ("", "Earlier turns are context. Do not ask for what you were already "
                 "told, and do not repeat what you already said."),
            ("", "If a request is ambiguous in a way that changes the answer, ask "
                 "one question instead of guessing."),
            ("", "Reach for a tool when it gets you a fact you do not have. Do not "
                 "turn a question into a project."),
        ),
    )


def research(depth: str | None = None, *, min_sources: int | None = None,
             verify_sources: bool = True, helpers: int | None = None,
             max_steps: int | None = None, report: str = "report.md",
             follow_ups: bool = True, max_usd: float | None = None,
             max_seconds: float | None = None) -> Mode:
    """A cited report: plan the questions, read, record sources, cite by number.

    Args:
        depth: `fast` (a quick answer from a couple of sources), `balanced`, or
            `deep` (many sources, helpers reading in parallel).
        min_sources: how many recorded sources the report needs.
        verify_sources: refuse a source nothing in the run actually mentioned.
        helpers: how many specialists it may spin up to read in parallel.
        max_steps: the step ceiling, if the depth's own is not right.
        report: the artefact the finished report is kept as; "" keeps none.
        follow_ups: the next run is a follow-up about the same report — the
            same conversation, the same numbered sources. `agent.new_session()`
            starts a new report. False: every run is a report of its own.
        max_usd, max_seconds: spend ceilings for a run, instead of the depth's.
    """
    if _wants_auto(depth):
        return _auto(research, {k: v for k, v in locals().items() if k != "depth"})
    level, tier = _depth(depth)
    usd, seconds = _spend("research", level, tier, max_usd, max_seconds)
    table = {"fast": (12, 2, 0), "balanced": (30, 4, 3), "deep": (60, 8, 6)}
    steps, sources, parallel = table[level]
    need = sources if min_sources is None else min_sources
    return Mode(
        name="research", depth=level, tier=tier, max_usd=usd, max_seconds=seconds,
        cite_figures=True,
        description="A cited report built from sources the agent read and recorded.",
        max_steps=max_steps or steps,
        helpers=parallel if helpers is None else helpers,
        todos=True, sources=True, min_sources=need, verify_sources=verify_sources,
        report=report, conversational=follow_ups,
        opening=("You are doing research. The deliverable is a report someone else "
                 "can check, so every claim in it has to lead back to something you "
                 "read."),
        guidance=(
            ("", "Plan first: break the request into the questions the report must "
                 "answer and write them down with `todo_write`. Mark each one done "
                 "when you have the evidence for it."),
            ("", "Read before you write. Use your tools to find sources and read "
                 "them; do not answer from memory, and do not stop at the first "
                 "source that agrees with you."),
            ("spawn_agent", "Questions that do not depend on each other can be "
                            "researched side by side: `spawn_agent` one specialist "
                            "per question, in the same turn. Tell each to record "
                            "its sources and cite them by number."),
            ("", "Each time a source gives you something the report will rely on, "
                 "call `record_source` with the reference exactly as it appeared "
                 "and what it established. It returns the number to cite."),
            ("", "Cite by number: [n] straight after the claim it supports. Never "
                 "cite a number you were not given, and never state a figure, a "
                 "date or a quotation without one."),
            ("", "Where sources disagree, say so and cite both. Where you found "
                 "nothing, say that — do not fill the gap."),
            ("", "A follow-up question is about the same report: the sources "
                 "already recorded in this conversation keep their numbers. Answer "
                 "from them where they hold the answer, cite them by the same "
                 "numbers, and read and record only what is new — do not start "
                 "the research again."),
        ),
        closing=("Write the report itself: the answer first, then the evidence for "
                 "it. Do not add a list of sources at the end — it is appended from "
                 "what you recorded." + (
                     f" This report needs at least {need} "
                     f"source{'' if need == 1 else 's'}." if need else "")),
        wrap_up=("This is your last step, and you cannot call tools in it. Write "
                 "the report now from the sources you have recorded, cite them by "
                 "number, and say plainly what you could not establish."),
    )


def cowork(depth: str | None = None, *, ask: Asker | None = None,
           documents: bool = True, python: bool = False,
           helpers: int | None = None, max_steps: int | None = None,
           max_questions: int = 5, ask_timeout: float | None = None,
           ask_default: str = "", confirm_plan: bool = False,
           max_usd: float | None = None, max_seconds: float | None = None) -> Mode:
    """A task handed over and carried through: a plan, a workspace, files back.

    Args:
        depth: `fast` (a short task, alone), `balanced`, or `deep` (a long task,
            with helpers working in parallel).
        ask: `ask(question, options)` — sync or async — answers the agent's
            questions. Without it, on a harness that keeps approvals, a
            question stops the run until `agent.answer(id, text)`; on one
            that does not, the agent cannot ask and is told to assume.
        documents: give it `parse_document` for PDFs, DOCX, CSV and the rest.
        python: give it `run_python` in the workspace. Every run asks for
            approval, so the harness needs an approver.
        helpers: how many specialists it may spin up to work in parallel.
        max_steps: the step ceiling, if the depth's own is not right.
        max_questions: how many times it may ask in one run.
        ask_timeout: seconds to wait for an answer before going on without one.
        ask_default: the answer it goes on with then; "" means it assumes.
        confirm_plan: put the first todo list of each run to the person, and do
            nothing else until they say yes. Anything but yes is read to the
            agent as what to change. Needs `ask`, or a harness that keeps
            approvals.
        max_usd, max_seconds: spend ceilings for a run, instead of the depth's.
    """
    if _wants_auto(depth):
        return _auto(cowork, {k: v for k, v in locals().items() if k != "depth"})
    level, tier = _depth(depth)
    usd, seconds = _spend("cowork", level, tier, max_usd, max_seconds)
    table = {"fast": (25, 0), "balanced": (60, 3), "deep": (120, 8)}
    steps, parallel = table[level]
    return Mode(
        name="cowork", depth=level, tier=tier, max_usd=usd, max_seconds=seconds,
        description="A task carried through in a workspace, with files handed back.",
        max_steps=max_steps or steps,
        helpers=parallel if helpers is None else helpers,
        workspace=True, conversational=True, todos=True,
        ask=ask, asks=True, max_questions=max_questions, ask_timeout=ask_timeout,
        ask_default=ask_default, confirm_plan=confirm_plan,
        documents=documents, python=python,
        collect_files=True,
        opening=("You are working alongside a person on a task they have handed "
                 "over. Carry it through to a finished result — do not hand back a "
                 "plan and stop."),
        guidance=(
            ("", "Lay out the steps with `todo_write` before you take the first "
                 "one, and keep the list true as you go: mark an item in progress "
                 "when you start it and done when it is done, and add what you "
                 "discover along the way."),
            ("fs_write", "Work in the workspace. What you were given is there "
                         "(`fs_list`, `fs_read`), and what you produce goes there "
                         "(`fs_write`). A deliverable is a file, not a paragraph "
                         "describing one."),
            ("parse_document", "`parse_document` reads PDFs, Word files, "
                               "spreadsheets and the like."),
            ("run_python", "`run_python` is for anything that should be computed "
                           "rather than estimated."),
            ("shell", "`shell` runs commands in the workspace: install what you "
                      "need, run what you wrote, and read the output rather than "
                      "assuming it worked."),
            ("spawn_agent", "Parts that do not depend on each other can run side "
                            "by side: `spawn_agent` one specialist per part, in the "
                            "same turn, and check what each hands back."),
            *((("", "Your first todo list is shown to the person for approval. "
                    "Write it, then wait: do nothing else until they say yes, and "
                    "if they ask for changes, write the list again."),)
              if confirm_plan else ()),
            ("ask_user", "`ask_user` is for a decision that is the person's to "
                         "make and that changes what you do next. Do not ask for "
                         "what you can look up or reasonably assume."),
            ("!ask_user", "You cannot ask questions in this run. Where something "
                          "is unclear, make the reasonable assumption and say what "
                          "you assumed."),
            ("", "If an action is refused or needs an approval you do not get, do "
                 "not work around it. Say what was blocked."),
            ("", "Check your own work before you call it done: re-read what you "
                 "wrote, and run what can be run."),
        ),
        closing=("Finish with a short hand-over: what you did, the files that hold "
                 "it, what you assumed, and anything still open."),
        wrap_up=("This is your last step, and you cannot call tools in it. Hand "
                 "over now: what is finished, which files hold it, and exactly "
                 "what is still open."),
    )


def voice(depth: str | None = None, *, max_steps: int | None = None,
          max_usd: float | None = None, max_seconds: float | None = None) -> Mode:
    """Spoken conversation: answers written for the ear, and kept short.

    For an agent behind a `VoiceAgent` or a `RealtimeAgent`. The thread is kept
    by whichever of those is running it, because only it knows how much of an
    answer was actually heard before the person spoke over it.
    """
    if _wants_auto(depth):
        return _auto(voice, {"max_steps": max_steps, "max_usd": max_usd,
                             "max_seconds": max_seconds})
    level, tier = _depth(depth if depth is not None else "fast")
    tier = tier if depth is not None else None
    usd, seconds = _spend("voice", level, tier, max_usd, max_seconds)
    return Mode(
        name="voice", depth=level, tier=tier, max_usd=usd, max_seconds=seconds,
        description="Spoken conversation: short, plain, written for the ear.",
        max_steps=max_steps or {"fast": 6, "balanced": 10, "deep": 16}[level],
        opening=("You are speaking aloud with someone, and everything you write "
                 "will be read out by a voice. Write for the ear."),
        guidance=(
            ("", "Answer in one or two short sentences, then stop. If there is "
                 "more, offer it rather than say it."),
            ("", "No lists, headings, markdown, emoji or code — none of it can be "
                 "spoken. Say numbers, dates and amounts the way a person would "
                 "say them."),
            ("", "Ask one question at a time, and only when the answer changes "
                 "what you do."),
            ("", "When you need a tool, say a few words first so the silence is "
                 "explained, then call it."),
            ("", "What you hear was transcribed and may be slightly wrong. If "
                 "something does not make sense, say what you heard and ask."),
            ("", "If you are interrupted, do not start over. Answer what was "
                 "just said."),
        ),
        wrap_up=("This is your last step. Say what you have in a sentence, and "
                 "what you could not do."),
    )


#: The modes an agent can be built in, by name.
MODES: dict[str, Callable[..., Mode]] = {
    "chat": chat,
    "research": research,
    "cowork": cowork,
    "voice": voice,
}


def register_mode(name: str, factory: Callable[..., Mode]) -> None:
    """Add a mode of your own. `factory(depth)` returns the `Mode`."""
    key = str(name).strip().lower()
    if not key:
        raise ConfigurationError("a mode needs a name")
    MODES[key] = factory


def resolve_mode(mode: str | Mode | None, depth: str | None = None) -> Mode | None:
    """Whatever `Agent(mode=..., depth=...)` was given, as a `Mode` or None."""
    if mode is None or mode == "":
        if depth is not None:
            raise ConfigurationError(
                f"depth={depth!r} needs a mode — pass mode=\"chat\", \"research\" "
                "or \"cowork\"")
        return None
    if isinstance(mode, Mode):
        if depth is None or (mode.auto and _wants_auto(depth)) or (
                not _wants_auto(depth) and _depth(depth)[0] == mode.depth):
            return mode
        raise ConfigurationError(
            f"this {mode.name} mode was built at depth {mode.depth!r}; pass the "
            f"depth to the mode itself — modes.{mode.name}({depth!r})")
    if isinstance(mode, dict):
        options = dict(mode)
        name = options.pop("name", None)
        if not name:
            raise ConfigurationError("a mode given as a mapping needs a `name`")
        factory = _factory(name)
        level = options.pop("depth", depth)
        try:
            return factory(level, **options)
        except TypeError as exc:
            raise ConfigurationError(f"{name} mode: {exc}") from None
    if not isinstance(mode, str):
        raise ConfigurationError(
            f"mode must be a name, a Mode or a mapping — got {type(mode).__name__}")
    return _factory(mode)(depth)


def _factory(name: str) -> Callable[..., Mode]:
    key = str(name).strip().lower().replace(" ", "_")
    key = _MODE_ALIASES.get(key, key)
    if key not in MODES:
        raise ConfigurationError(
            f"unknown mode {name!r}; known: {', '.join(sorted(MODES))}")
    return MODES[key]
