"""Tools the provider runs: its own web search, its own code sandbox, and its
native computer-use tool.

    from agent_harness import hosted

    Agent("analyst", model="claude-sonnet-5",
          tools=[hosted.web_search(max_uses=5), hosted.code_execution()])
    Agent("operator", model="claude-sonnet-5",
          tools=[hosted.computer(BrowserComputer(), width=1280, height=800)])

The library's own `web_search` and `computer_tool` work on every model; these
are the providers' versions, for when you want theirs — a search the provider
grounds its answer in, code run in its sandbox, a model trained on its own
computer-use actions. They are opt-in, and a provider that does not have one
refuses the request rather than quietly running without it.

Search and code run on the provider's side: what they did comes back as
`ProviderBlock`s in the conversation, and nothing here runs them. Computer use
is different: the model asks for clicks and keystrokes in its own vocabulary,
and they are carried out here, on the `Computer` you give — each provider's
actions translated to the same few, under the same permission gate as any tool.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Literal

from .errors import ConfigurationError, ToolError
from .tools import Tool, ToolContext

__all__ = ["HostedTool", "web_search", "code_execution", "computer", "native_action",
           "COMPUTER"]

#: The name a native computer-use call has in the conversation, whichever
#: provider made it.
COMPUTER = "computer"

Kind = Literal["web_search", "code_execution", "computer"]


@dataclass(frozen=True)
class HostedTool:
    """One of the provider's own tools, with its options."""

    kind: Kind
    options: dict[str, Any] = field(default_factory=dict)
    #: For computer use: the `Computer` the actions are carried out on.
    backend: Any = field(default=None, compare=False, repr=False)

    @property
    def name(self) -> str:
        return f"hosted:{self.kind}"


def web_search(*, max_uses: int | None = None, allowed_domains: list[str] | None = None,
               blocked_domains: list[str] | None = None,
               user_location: dict[str, str] | None = None,
               version: str | None = None) -> HostedTool:
    """The provider's own web search: Claude's `web_search`, OpenAI's
    `web_search`, Gemini's `google_search`. `max_uses` caps searches per
    request (Claude); the domain lists narrow it where the provider can."""
    if allowed_domains and blocked_domains:
        raise ConfigurationError("give allowed_domains or blocked_domains, not both")
    return HostedTool("web_search", {k: v for k, v in {
        "max_uses": max_uses, "allowed_domains": allowed_domains,
        "blocked_domains": blocked_domains, "user_location": user_location,
        "version": version}.items() if v is not None})


def code_execution(*, version: str | None = None) -> HostedTool:
    """Code run in the provider's sandbox: Claude's code execution, OpenAI's
    code interpreter, Gemini's code execution."""
    return HostedTool("code_execution", {"version": version} if version else {})


def computer(backend: Any, *, width: int = 1280, height: int = 800,
             environment: str = "browser", version: str | None = None) -> HostedTool:
    """The provider's native computer-use tool, carried out on `backend` — a
    `BrowserComputer`, a `DesktopComputer`, or any `Computer`. `width` and
    `height` are the screen the model is told it is looking at."""
    if backend is None:
        raise ConfigurationError("hosted.computer needs a Computer to act on")
    return HostedTool("computer", {"width": width, "height": height,
                                   "environment": environment,
                                   **({"version": version} if version else {})},
                      backend=backend)


# ----------------------------------------------------------------------
# computer use: every provider's actions, as the same few
# ----------------------------------------------------------------------
_KEYS = {"CTRL": "ctrl", "CONTROL": "ctrl", "CMD": "super", "META": "super",
         "SUPER": "super", "ALT": "alt", "OPTION": "alt", "SHIFT": "shift",
         "ENTER": "Return", "RETURN": "Return", "ESC": "Escape", "ESCAPE": "Escape",
         "SPACE": "space", "TAB": "Tab", "BACKSPACE": "BackSpace", "DELETE": "Delete",
         "ARROWUP": "Up", "ARROWDOWN": "Down", "ARROWLEFT": "Left",
         "ARROWRIGHT": "Right", "UP": "Up", "DOWN": "Down", "LEFT": "Left",
         "RIGHT": "Right", "PAGEUP": "Prior", "PAGEDOWN": "Next", "HOME": "Home",
         "END": "End"}


def _keys(parts: list[str]) -> str:
    return "+".join(_KEYS.get(str(p).upper(), str(p).lower() if len(str(p)) == 1
                              else str(p)) for p in parts if str(p))


def native_action(provider: str, name: str, args: dict[str, Any], *,
                  width: int = 1280, height: int = 800) -> dict[str, Any]:
    """A provider's computer-use action as one of ours:

        {"action": "click", "x": .., "y": .., "button": "left", "count": 1}
        move · drag (x, y, to_x, to_y) · type (text) · key (keys) ·
        scroll (x, y, direction, amount) · screenshot · wait (seconds) ·
        open (url) · back · forward

    Gemini's coordinates are on a 0–999 grid, and come back here as pixels.
    """
    a = dict(args or {})
    if provider == "anthropic":
        kind = a.get("action", "")
        x, y = (a.get("coordinate") or [None, None])[:2]
        clicks = {"left_click": ("left", 1), "right_click": ("right", 1),
                  "middle_click": ("middle", 1), "double_click": ("left", 2),
                  "triple_click": ("left", 3)}
        if kind in clicks:
            button, count = clicks[kind]
            return {"action": "click", "x": x, "y": y, "button": button, "count": count}
        if kind == "mouse_move":
            return {"action": "move", "x": x, "y": y}
        if kind == "left_click_drag":
            sx, sy = (a.get("start_coordinate") or [x, y])[:2]
            return {"action": "drag", "x": sx, "y": sy, "to_x": x, "to_y": y}
        if kind == "type":
            return {"action": "type", "text": a.get("text", "")}
        if kind == "key":
            return {"action": "key", "keys": _keys(str(a.get("text", "")).split("+"))}
        if kind == "scroll":
            return {"action": "scroll", "x": x, "y": y,
                    "direction": a.get("scroll_direction", "down"),
                    "amount": int(a.get("scroll_amount") or 3)}
        if kind == "wait":
            return {"action": "wait", "seconds": float(a.get("duration") or 1)}
        if kind in ("screenshot", "cursor_position"):
            return {"action": "screenshot"}
        return {"action": "unsupported", "what": kind}
    if provider == "openai":
        kind = a.get("type", "")
        if kind in ("click", "double_click"):
            button = {"wheel": "middle"}.get(a.get("button", "left"), a.get("button", "left"))
            return {"action": "click", "x": a.get("x"), "y": a.get("y"),
                    "button": button if button in ("left", "right", "middle") else "left",
                    "count": 2 if kind == "double_click" else 1}
        if kind == "move":
            return {"action": "move", "x": a.get("x"), "y": a.get("y")}
        if kind == "drag":
            path = a.get("path") or []
            if len(path) >= 2:
                return {"action": "drag", "x": path[0].get("x"), "y": path[0].get("y"),
                        "to_x": path[-1].get("x"), "to_y": path[-1].get("y")}
        if kind == "type":
            return {"action": "type", "text": a.get("text", "")}
        if kind == "keypress":
            return {"action": "key", "keys": _keys(list(a.get("keys") or []))}
        if kind == "scroll":
            sx, sy = int(a.get("scroll_x") or 0), int(a.get("scroll_y") or 0)
            direction = ("down" if sy > 0 else "up") if sy else (
                "right" if sx > 0 else "left")
            return {"action": "scroll", "x": a.get("x"), "y": a.get("y"),
                    "direction": direction,
                    "amount": max(1, round(max(abs(sx), abs(sy)) / 100))}
        if kind == "wait":
            return {"action": "wait", "seconds": 1.0}
        if kind == "screenshot":
            return {"action": "screenshot"}
        return {"action": "unsupported", "what": kind}
    if provider == "gemini":
        def px(value: Any, size: int) -> int | None:
            return None if value is None else round(int(value) / 1000 * size)

        x, y = px(a.get("x"), width), px(a.get("y"), height)
        if name == "click_at":
            return {"action": "click", "x": x, "y": y, "button": "left", "count": 1}
        if name == "hover_at":
            return {"action": "move", "x": x, "y": y}
        if name == "type_text_at":
            return {"action": "type_at", "x": x, "y": y, "text": a.get("text", ""),
                    "enter": a.get("press_enter", True),
                    "clear": a.get("clear_before_typing", True)}
        if name == "key_combination":
            return {"action": "key", "keys": _keys(str(a.get("keys", "")).split("+"))}
        if name == "scroll_document":
            return {"action": "scroll", "x": width // 2, "y": height // 2,
                    "direction": a.get("direction", "down"), "amount": 5}
        if name == "scroll_at":
            return {"action": "scroll", "x": x, "y": y,
                    "direction": a.get("direction", "down"),
                    "amount": max(1, int(a.get("magnitude") or 800) // 100)}
        if name == "drag_and_drop":
            return {"action": "drag", "x": x, "y": y,
                    "to_x": px(a.get("destination_x"), width),
                    "to_y": px(a.get("destination_y"), height)}
        if name == "navigate":
            return {"action": "open", "url": a.get("url", "")}
        if name == "search":
            return {"action": "open", "url": "https://www.google.com"}
        if name in ("go_back", "go_forward"):
            return {"action": name[3:]}
        if name == "wait_5_seconds":
            return {"action": "wait", "seconds": 5.0}
        if name == "open_web_browser":
            return {"action": "screenshot"}
        return {"action": "unsupported", "what": name}
    raise ConfigurationError(f"{provider} has no native computer use here")


#: Gemini's computer-use functions: a call to one of these is a computer action.
GEMINI_COMPUTER = frozenset({
    "open_web_browser", "wait_5_seconds", "go_back", "go_forward", "search",
    "navigate", "click_at", "hover_at", "type_text_at", "key_combination",
    "scroll_document", "scroll_at", "drag_and_drop"})


def computer_executor(hosted: HostedTool) -> Tool:
    """The tool that carries out native computer-use actions on the backend.
    Never offered to the model as a function — the provider's own tool is —
    but run, like any tool, under the permission gate and the audit trail."""
    backend = hosted.backend
    lock = asyncio.Lock()

    async def computer(action: str, x: int | None = None, y: int | None = None,
                       to_x: int | None = None, to_y: int | None = None,
                       text: str = "", keys: str = "", direction: str = "down",
                       amount: int = 3, button: str = "left", count: int = 1,
                       seconds: float = 1.0, url: str = "", enter: bool = False,
                       clear: bool = False, what: str = "",
                       ctx: ToolContext | None = None) -> Any:
        async with lock:
            if action == "unsupported":
                raise ToolError(f"the computer action {what!r} is not supported here",
                                tool=COMPUTER)
            if action in ("click", "move", "drag", "scroll", "type_at") and (
                    x is None or y is None):
                raise ToolError(f"{action} needs a position", tool=COMPUTER)
            if action == "click":
                await backend.click(int(x), int(y), button=button, count=int(count))
            elif action == "move":
                await backend.move(int(x), int(y))
            elif action == "drag":
                await backend.drag(int(x), int(y), int(to_x), int(to_y))
            elif action == "type":
                await backend.type(text)
            elif action == "type_at":
                await backend.click(int(x), int(y))
                if clear:
                    await backend.key("ctrl+a")
                    await backend.key("Delete")
                await backend.type(text)
                if enter:
                    await backend.key("Return")
            elif action == "key":
                await backend.key(keys)
            elif action == "scroll":
                await backend.scroll(int(x), int(y), direction, int(amount))
            elif action == "wait":
                await asyncio.sleep(min(float(seconds), 30.0))
            elif action == "open":
                await backend.open(url)
            elif action in ("back", "forward"):
                await backend.key("alt+Left" if action == "back" else "alt+Right")
            elif action != "screenshot":
                raise ToolError(f"unknown computer action {action!r}", tool=COMPUTER)
            shot = await backend.screenshot()
            return [f"{action} done", shot]

    return Tool(computer, name=COMPUTER,
                description="Native computer use, carried out on this machine's "
                            "Computer. Offered to the model as its provider's own tool.",
                tags=["hosted", "computer"], permission="allow")
