"""OpenAI's Responses API: where its hosted tools live.

Chat Completions has no web search, code interpreter or computer use; the
Responses API does. A request to OpenAI that carries a hosted tool is sent
here instead, encoded as Responses input items and decoded back into the same
blocks every other adapter produces. Everything OpenAI ran itself comes back
as `ProviderBlock`s and goes back to it verbatim; a computer action comes back
as a call the agent carries out.
"""

from __future__ import annotations

import json
from typing import Any

from ..errors import ConfigurationError
from ..types import (
    DocumentBlock,
    ImageBlock,
    MediaBlock,
    Message,
    ProviderBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from .base import CompletionRequest, media_data, media_note

__all__ = ["responses_payload", "responses_decode", "hosted_specs"]


def hosted_specs(req: CompletionRequest) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tool in req.hosted:
        o = tool.options
        if tool.kind == "web_search":
            if o.get("blocked_domains"):
                raise ConfigurationError("OpenAI's web search takes allowed_domains, "
                                         "not blocked_domains")
            spec: dict[str, Any] = {"type": o.get("version") or "web_search"}
            if o.get("allowed_domains"):
                spec["filters"] = {"allowed_domains": list(o["allowed_domains"])}
            if o.get("user_location"):
                spec["user_location"] = {"type": "approximate", **o["user_location"]}
        elif tool.kind == "code_execution":
            spec = {"type": o.get("version") or "code_interpreter",
                    "container": {"type": "auto"}}
        else:
            spec = {"type": o.get("version") or "computer_use_preview",
                    "display_width": o.get("width", 1280),
                    "display_height": o.get("height", 800),
                    "environment": o.get("environment", "browser")}
        out.append(spec)
    return out


def _media(block: MediaBlock) -> dict[str, Any]:
    if block.file_id and block.file_provider == "openai":
        return {"type": "input_file", "file_id": block.file_id}
    if isinstance(block, ImageBlock):
        if block.url and not block.inline:
            return {"type": "input_image", "image_url": block.url}
        data = media_data(block)
        if data is not None:
            return {"type": "input_image",
                    "image_url": f"data:{block.media_type};base64,{data}"}
    if isinstance(block, DocumentBlock) and block.media_type == "application/pdf":
        data = media_data(block) if block.inline else None
        if data is not None:
            return {"type": "input_file", "filename": block.name or "document.pdf",
                    "file_data": f"data:application/pdf;base64,{data}"}
    return {"type": "input_text", "text": media_note(block)}


def _items(req: CompletionRequest) -> list[dict[str, Any]]:
    computer_calls = {b.id for m in req.messages for b in m.content
                      if isinstance(b, ToolUseBlock)
                      and (getattr(b, "native", None) or {}).get("kind") == "computer_call"}
    out: list[dict[str, Any]] = []
    for msg in req.messages:
        if msg.role == "system":
            out.append({"role": "system", "content": msg.text})
            continue
        if msg.role == "assistant":
            text: list[str] = []
            for block in msg.content:
                if isinstance(block, TextBlock) and block.text:
                    text.append(block.text)
                    continue
                if text:
                    out.append({"role": "assistant", "content": [
                        {"type": "output_text", "text": "\n".join(text)}]})
                    text = []
                if isinstance(block, ProviderBlock):
                    if block.provider == "openai" and block.resend:
                        out.append(dict(block.data))
                elif isinstance(block, ToolUseBlock):
                    native = getattr(block, "native", None) or {}
                    if native.get("provider") == "openai" and native.get("item"):
                        out.append(dict(native["item"]))      # as OpenAI sent it
                    else:
                        out.append({"type": "function_call", "call_id": block.id,
                                    "name": block.name,
                                    "arguments": json.dumps(block.input)})
            if text:
                out.append({"role": "assistant", "content": [
                    {"type": "output_text", "text": "\n".join(text)}]})
            continue
        shots = [b for b in msg.content if isinstance(b, ImageBlock)]
        used: set[int] = set()
        parts: list[dict[str, Any]] = []
        for block in msg.content:
            if isinstance(block, ToolResultBlock):
                if block.tool_use_id in computer_calls:
                    shot = next((s for s in shots if id(s) not in used), None)
                    data = media_data(shot) if shot is not None else None
                    if data is not None:
                        used.add(id(shot))
                        out.append({"type": "computer_call_output",
                                    "call_id": block.tool_use_id, "output": {
                                        "type": "computer_screenshot",
                                        "image_url": f"data:{shot.media_type};base64,{data}"}})
                        continue
                out.append({"type": "function_call_output", "call_id": block.tool_use_id,
                            "output": block.content or ("error" if block.is_error else "")})
            elif isinstance(block, TextBlock):
                parts.append({"type": "input_text", "text": block.text})
            elif isinstance(block, MediaBlock) and id(block) not in used:
                parts.append(_media(block))
            elif isinstance(block, ThinkingBlock | ProviderBlock):
                continue
        if parts:
            out.append({"role": "user", "content": parts})
    return out


def responses_payload(provider: Any, req: CompletionRequest) -> dict[str, Any]:
    plan = provider.plan_parameters(req)
    payload: dict[str, Any] = {"model": req.model, "input": _items(req),
                               "max_output_tokens": plan.get("max_tokens", req.max_tokens)}
    if req.system:
        payload["instructions"] = req.system
    tools = [{"type": "function", "name": t.name, "description": t.description,
              "parameters": t.parameters, "strict": False} for t in req.tools]
    tools += hosted_specs(req)
    if tools:
        payload["tools"] = tools
        if req.tool_choice == "any":
            payload["tool_choice"] = "required"
        elif req.tool_choice in ("auto", "none"):
            payload["tool_choice"] = req.tool_choice
        elif isinstance(req.tool_choice, dict) and req.tool_choice.get("name"):
            payload["tool_choice"] = {"type": "function", "name": req.tool_choice["name"]}
        if req.parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = req.parallel_tool_calls
    if any(t.kind == "computer" for t in req.hosted):
        payload["truncation"] = "auto"           # computer use requires it
    for name in ("temperature", "top_p"):
        if name in plan:
            payload[name] = plan.get(name)
    if plan.get("effort"):
        payload["reasoning"] = {"effort": plan.get("effort")}
    if req.response_schema:
        payload["text"] = {"format": {"type": "json_schema", "name": "response",
                                      "schema": req.response_schema, "strict": False}}
    if req.user:
        payload["user"] = req.user
    payload.update(req.extra)
    return payload


def _readable(item: dict[str, Any]) -> str:
    kind = item.get("type", "")
    if kind == "web_search_call":
        action = item.get("action") or {}
        sources = [s.get("url", "") for s in action.get("sources") or []
                   if isinstance(s, dict)]
        return "\n".join([f"search: {action.get('query', '')}".strip(), *sources])
    if kind == "code_interpreter_call":
        logs = [o.get("logs", "") for o in item.get("outputs") or []
                if isinstance(o, dict) and o.get("logs")]
        return "\n".join([item.get("code") or "", *logs]).strip()
    if kind == "reasoning":
        return " ".join(s.get("text", "") for s in item.get("summary") or []
                        if isinstance(s, dict))
    return ""


def responses_decode(raw: dict[str, Any], req: CompletionRequest) -> tuple[
        Message, str, Usage]:
    """(the message, its stop reason, its usage) from a Responses API answer."""
    from ..hosted import COMPUTER, native_action

    computer = next((t for t in req.hosted if t.kind == "computer"), None)
    blocks: list[Any] = []
    calls = 0
    searches = 0
    for item in raw.get("output") or []:
        kind = item.get("type")
        if kind == "message":
            text, cited = [], []
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    text.append(part.get("text", ""))
                    cited += [a for a in part.get("annotations") or []
                              if a.get("type") == "url_citation"]
                elif part.get("type") == "refusal":
                    text.append(f"[refused] {part.get('refusal', '')}")
            if text:
                blocks.append(TextBlock(text="".join(text)))
            if cited:
                blocks.append(ProviderBlock(
                    provider="openai", kind="url_citations", data={"annotations": cited},
                    text="\n".join(f"{a.get('title', '')} — {a.get('url', '')}"
                                   .strip(" —") for a in cited), resend=False))
        elif kind == "function_call":
            calls += 1
            try:
                args = json.loads(item.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            blocks.append(ToolUseBlock(id=item.get("call_id") or item.get("id", ""),
                                       name=item.get("name", ""), input=args,
                                       native={"provider": "openai", "kind": "function",
                                               "item": item}))
        elif kind == "computer_call" and computer is not None:
            calls += 1
            o = computer.options
            action = native_action("openai", "", item.get("action") or {},
                                   width=o.get("width", 1280), height=o.get("height", 800))
            if item.get("pending_safety_checks"):
                # Nothing here acknowledges OpenAI's safety checks on a person's
                # behalf: the action is refused, with why.
                action = {"action": "unsupported", "what": "an action OpenAI flagged: "
                          + "; ".join(c.get("message", c.get("code", ""))
                                      for c in item["pending_safety_checks"])}
            blocks.append(ToolUseBlock(id=item.get("call_id", ""), name=COMPUTER,
                                       input=action,
                                       native={"provider": "openai",
                                               "kind": "computer_call", "item": item}))
        else:
            if kind == "web_search_call":
                searches += 1
            blocks.append(ProviderBlock(provider="openai", kind=kind or "", data=item,
                                        text=_readable(item)))
    u = raw.get("usage") or {}
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    usage = Usage(input_tokens=max(u.get("input_tokens", 0) - cached, 0),
                  output_tokens=u.get("output_tokens", 0), cache_read_tokens=cached,
                  calls=1, hosted_calls=searches)
    status = raw.get("status", "completed")
    reason = (raw.get("incomplete_details") or {}).get("reason", "")
    stop = ("tool_use" if calls else "max_tokens" if reason == "max_output_tokens"
            else "error" if status == "failed" else "end_turn")
    return Message(role="assistant", content=blocks), stop, usage
