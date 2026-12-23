"""Anthropic Messages API adapter.

The stream assembler here is shared by Bedrock and Vertex, which serve the same
event format over a different transport — so all three stream, and all three
keep thinking signatures intact for the next turn.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any, ClassVar

from ..errors import ProviderError
from ..types import (
    DocumentBlock,
    ImageBlock,
    MediaBlock,
    Message,
    ModelResponse,
    ProviderBlock,
    StreamEvent,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from .base import (
    BatchStatus,
    CompletionRequest,
    Provider,
    ProviderField,
    media_data,
    media_note,
    normalise_model,
    sse_events,
)
from .parameters import ParameterPlan, nearest_effort
from .resilience import classify

# These take `thinking: {"type": "adaptive"}`; older ones still want budget_tokens.
_ADAPTIVE_THINKING = ("claude-opus-5", "claude-opus-4", "claude-sonnet-5", "claude-fable",
                      "claude-mythos", "claude-sonnet-4-6")

_STOP_MAP = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop_sequence",
    # A long hosted search or code run stopped part-way: send the turn back as
    # it is and the model carries on.
    "pause_turn": "pause_turn",
    "refusal": "error",
}


#: What an SSE `error` event's type means, as the HTTP status it would have had.
_STREAM_ERROR_STATUS = {
    "overloaded_error": 529, "api_error": 500, "rate_limit_error": 429,
    "timeout_error": 504, "authentication_error": 401, "permission_error": 403,
    "not_found_error": 404, "request_too_large": 413, "invalid_request_error": 400,
}


def _adaptive(model: str) -> bool:
    """Models that size their own thinking — on any platform's spelling of the id."""
    return normalise_model(model).startswith(_ADAPTIVE_THINKING)


#: Claude's effort levels. `none` is handled by switching thinking off.
_EFFORTS = ("low", "medium", "high", "xhigh", "max")

#: The tool versions and the beta flags that switch them on. A hosted tool's
#: `version=` picks a newer one without waiting for a release.
_HOSTED = {
    "web_search": ("web_search_20250305", None),
    "code_execution": ("code_execution_20250825", "code-execution-2025-08-25"),
    "computer": ("computer_20250124", "computer-use-2025-01-24"),
}
_FILES_BETA = "files-api-2025-04-14"
#: Dollars per web search, on top of the tokens.
_SEARCH_PRICE = 0.01


def _readable(block: dict[str, Any]) -> str:
    """What a server tool block found, as text a person (or a source check) can read."""
    kind = block.get("type", "")
    if kind == "server_tool_use":
        return f"{block.get('name', 'tool')}: {json.dumps(block.get('input') or {})}"
    content = block.get("content")
    if isinstance(content, list):
        lines = [f"{r.get('title') or ''} — {r.get('url') or ''}".strip(" —")
                 for r in content if isinstance(r, dict)]
        return "\n".join(line for line in lines if line)
    if isinstance(content, dict):
        out = [str(content.get(k)) for k in ("stdout", "stderr") if content.get(k)]
        if content.get("error_code"):
            out.append(f"error: {content['error_code']}")
        return "\n".join(out)
    return ""


class AnthropicStream:
    """Folds Anthropic stream events into StreamEvents and, at the end, a response.

    Transport-agnostic: the direct API feeds it from SSE, Bedrock from its binary
    event stream, Vertex from SSE again.
    """

    def __init__(self, provider: AnthropicProvider, model: str,
                 computer: Any = None) -> None:
        self.provider = provider
        self.model = model
        self.computer = computer
        self.blocks: dict[int, dict[str, Any]] = {}
        self.usage = Usage(calls=1)
        self.stop_reason = "end_turn"
        self.stop_detail = ""

    def feed(self, data: dict[str, Any]) -> list[StreamEvent]:
        etype = data.get("type")
        out: list[StreamEvent] = []
        if etype == "message_start":
            msg = data.get("message") or {}
            self.model = msg.get("model") or self.model
            self.usage = AnthropicProvider._usage(msg)
        elif etype == "content_block_start":
            slot = dict(data.get("content_block") or {})
            slot["_json"] = ""
            self.blocks[data.get("index", len(self.blocks))] = slot
        elif etype == "content_block_delta":
            delta = data.get("delta") or {}
            slot = self.blocks.setdefault(data.get("index", 0),
                                          {"type": "text", "text": "", "_json": ""})
            kind = delta.get("type")
            if kind == "text_delta":
                slot["text"] = slot.get("text", "") + delta.get("text", "")
                out.append(StreamEvent(type="text", text=delta.get("text", "")))
            elif kind == "thinking_delta":
                slot["thinking"] = slot.get("thinking", "") + delta.get("thinking", "")
                out.append(StreamEvent(type="thinking", text=delta.get("thinking", "")))
            elif kind == "signature_delta":
                # Without it the thinking block cannot be sent back next turn.
                slot["signature"] = slot.get("signature", "") + delta.get("signature", "")
            elif kind == "input_json_delta":
                slot["_json"] = slot.get("_json", "") + delta.get("partial_json", "")
        elif etype == "message_delta":
            delta = data.get("delta") or {}
            if delta.get("stop_reason"):
                self.stop_reason = _STOP_MAP.get(delta["stop_reason"], "end_turn")
            detail = delta.get("stop_details") or {}
            if isinstance(detail, dict) and detail.get("explanation"):
                self.stop_detail = detail["explanation"]
            u = data.get("usage") or {}
            # These counts are cumulative, so they replace rather than add.
            if "output_tokens" in u:
                self.usage.output_tokens = u["output_tokens"] or 0
            if u.get("input_tokens") is not None:
                self.usage.input_tokens = u["input_tokens"]
            if u.get("cache_read_input_tokens") is not None:
                self.usage.cache_read_tokens = u["cache_read_input_tokens"]
            if u.get("cache_creation_input_tokens") is not None:
                self.usage.cache_write_tokens = u["cache_creation_input_tokens"]
            searches = (u.get("server_tool_use") or {}).get("web_search_requests")
            if searches is not None:
                self.usage.hosted_calls = int(searches)
                self.usage.hosted_cost_usd = round(int(searches) * _SEARCH_PRICE, 8)
        elif etype == "error":
            raise self.provider._stream_error(data.get("error") or {})
        return out

    def finish(self) -> list[StreamEvent]:
        final: list[Any] = []
        out: list[StreamEvent] = []
        for _, slot in sorted(self.blocks.items()):
            if slot.get("_json"):
                try:
                    slot["input"] = json.loads(slot["_json"])
                except json.JSONDecodeError:
                    slot["input"] = {}
            slot.pop("_json", None)
            for block in AnthropicProvider._decode_blocks([slot], computer=self.computer):
                final.append(block)
                if isinstance(block, ToolUseBlock):
                    out.append(StreamEvent(type="tool_call", data={
                        "id": block.id, "name": block.name, "input": block.input}))
        if self.stop_reason == "error":
            final.append(TextBlock(text=f"[refused] {self.stop_detail or 'request refused'}"))
        response = self.provider._finish(
            message=Message(role="assistant", content=final), stop_reason=self.stop_reason,
            usage=self.usage, model=self.model, raw={})
        out.append(StreamEvent(type="step_end",
                               data={"response": response.model_dump(mode="json")}))
        return out


class AnthropicProvider(Provider):
    name: ClassVar[str] = "anthropic"
    env_key: ClassVar[str] = "ANTHROPIC_API_KEY"
    default_model: ClassVar[str] = "claude-opus-5"
    BASE_URL: ClassVar[str] = "https://api.anthropic.com"
    api_version: ClassVar[str] = "2023-06-01"

    display_name: ClassVar[str] = "Anthropic"
    description: ClassVar[str] = "Claude models through the Anthropic Messages API."
    docs_url: ClassVar[str] = "https://docs.anthropic.com/en/api/messages"
    fields: ClassVar[tuple[ProviderField, ...]] = (
        ProviderField(name="api_key", type="secret", required=True,
                      env=("ANTHROPIC_API_KEY",), example="sk-ant-...",
                      description="An Anthropic API key from console.anthropic.com."),
        ProviderField(name="base_url", type="url", default="https://api.anthropic.com",
                      description="Override for a proxy or gateway."),
    )
    modalities: ClassVar[frozenset[str]] = frozenset({"image", "document"})
    capabilities: ClassVar[frozenset[str]] = frozenset({
        "streaming", "tools", "vision", "thinking", "json_schema", "prompt_caching",
        "list_models"})
    parameters: ClassVar[frozenset[str]] = frozenset({"temperature", "top_p", "top_k"})
    hosted_tools: ClassVar[frozenset[str]] = frozenset(
        {"web_search", "code_execution", "computer"})

    def _plan(self, req: CompletionRequest, plan: ParameterPlan) -> None:
        """Claude's rules, which the API enforces with a 400 if broken."""
        model = normalise_model(req.model)
        adaptive = _adaptive(req.model)

        effort = plan.get("effort")
        if effort == "none":
            plan.drop("effort", "'none' means no thinking, and Claude's lowest effort "
                                "is 'low'")
            if plan.get("thinking"):
                plan.drop("thinking", "effort='none' switches thinking off")
        elif effort is not None and effort not in _EFFORTS:
            plan.adjust("effort", nearest_effort(effort, _EFFORTS),
                        f"Claude's effort levels are {', '.join(_EFFORTS)}")

        # A budget on its own is a request to think.
        if "thinking_budget" in plan and plan.get("thinking") is None \
                and "effort" not in plan.dropped:
            plan.set("thinking", True)
        forced = req.tool_choice == "any" or isinstance(req.tool_choice, dict)
        if plan.get("thinking") and forced:
            plan.drop("thinking", "Claude cannot think when tool_choice forces a tool")
        if plan.get("thinking") is False:
            plan.values.pop("thinking")          # off is the default: nothing to send
        thinking = bool(plan.get("thinking"))

        if thinking and adaptive:
            plan.drop("thinking_budget", f"{model} sizes its own thinking — use effort")
        elif thinking:
            max_tokens = plan.get("max_tokens", req.max_tokens)
            budget = plan.get("thinking_budget")
            if budget is None:
                plan.set("thinking_budget", max(1024, min(max_tokens - 1, max_tokens // 2)))
            elif budget < 1024:
                plan.adjust("thinking_budget", 1024, "Claude's minimum thinking budget "
                                                     "is 1024")
            budget = plan.get("thinking_budget")
            if budget >= max_tokens:
                plan.adjust("max_tokens", budget + 1024,
                            "max_tokens must exceed the thinking budget")
        else:
            plan.drop("thinking_budget", "thinking is off")

        if adaptive:
            for name in ("temperature", "top_p", "top_k"):
                plan.drop(name, f"{model} rejects sampling settings")
        elif thinking:
            plan.drop("temperature", "not allowed with extended thinking")
            plan.drop("top_k", "not allowed with extended thinking")
            top_p = plan.get("top_p")
            if top_p is not None and top_p < 0.95:
                plan.adjust("top_p", 0.95, "with extended thinking top_p must be 0.95–1")
        else:
            temperature = plan.get("temperature")
            if temperature is not None and temperature > 1.0:
                plan.adjust("temperature", 1.0, "Claude's temperature range is 0–1")
            if "temperature" in plan and "top_p" in plan:
                plan.drop("top_p", "Claude takes temperature or top_p, not both — "
                                   "temperature was kept")

    def _auth_headers(self) -> dict[str, str]:
        self._require_key()
        return {"x-api-key": self.api_key, "anthropic-version": self.api_version}

    # ---- encoding -----------------------------------------------------
    @staticmethod
    def _encode_block(block: Any) -> dict[str, Any] | None:
        if isinstance(block, ProviderBlock):
            # Claude's own search and code results go back as Claude sent them.
            return dict(block.data) if block.provider == "anthropic" and block.resend \
                else None
        if isinstance(block, TextBlock):
            return {"type": "text", "text": block.text}
        if isinstance(block, ThinkingBlock):
            redacted = getattr(block, "redacted", None)
            if redacted:
                return {"type": "redacted_thinking", "data": redacted}
            if not block.signature:
                return None     # unsigned thinking (another vendor's) is rejected
            return {"type": "thinking", "thinking": block.thinking,
                    "signature": block.signature}
        if isinstance(block, ToolUseBlock):
            native = getattr(block, "native", None)
            if isinstance(native, dict) and native.get("provider") == "anthropic":
                # A computer action, back in Claude's own words.
                return {"type": "tool_use", "id": block.id, "name": block.name,
                        "input": native.get("input") or {}}
            return {"type": "tool_use", "id": block.id, "name": block.name,
                    "input": block.input}
        if isinstance(block, ToolResultBlock):
            return {"type": "tool_result", "tool_use_id": block.tool_use_id,
                    "content": block.content, "is_error": block.is_error}
        if isinstance(block, (ImageBlock, DocumentBlock)) and (
                isinstance(block, ImageBlock) or block.media_type == "application/pdf"):
            kind = "image" if isinstance(block, ImageBlock) else "document"
            if block.file_id and block.file_provider == "anthropic":
                return {"type": kind, "source": {"type": "file", "file_id": block.file_id}}
            if block.url and not block.inline:
                return {"type": kind, "source": {"type": "url", "url": block.url}}
            data = media_data(block)
            if data is not None:
                return {"type": kind, "source": {
                    "type": "base64", "media_type": block.media_type, "data": data}}
        if isinstance(block, MediaBlock):
            return {"type": "text", "text": media_note(block)}
        return {"type": "text", "text": str(block)}

    def _encode_messages(self, messages: list[Message]) -> tuple[list[dict], list[str]]:
        """Anthropic keeps the system prompt out of the message list."""
        out: list[dict[str, Any]] = []
        systems: list[str] = []
        for msg in messages:
            if msg.role == "system":
                systems.append(msg.text)
                continue
            role = "assistant" if msg.role == "assistant" else "user"
            blocks = [e for e in (self._encode_block(b) for b in msg.content) if e]
            if not blocks:
                continue
            # Consecutive same-role turns are legal but merging keeps the cache prefix tidy.
            if out and out[-1]["role"] == role:
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": role, "content": blocks})
        return out, systems

    def _payload(self, req: CompletionRequest, *, stream: bool = False) -> dict[str, Any]:
        messages, inline_systems = self._encode_messages(req.messages)
        system_parts = [p for p in ([req.system] + inline_systems) if p]
        payload: dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        hosted = self._hosted_tools(req)
        if req.tools or hosted:
            payload["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in req.tools
            ] + hosted
            if req.tool_choice == "any":
                payload["tool_choice"] = {"type": "any"}
            elif req.tool_choice == "none":
                payload["tool_choice"] = {"type": "none"}
            elif isinstance(req.tool_choice, dict) and req.tool_choice.get("name"):
                payload["tool_choice"] = {"type": "tool", "name": req.tool_choice["name"]}
            elif req.tool_choice == "auto":
                payload["tool_choice"] = {"type": "auto"}
        plan = self.plan_parameters(req)
        payload["max_tokens"] = plan.get("max_tokens", req.max_tokens)
        if plan.get("stop"):
            payload["stop_sequences"] = plan.get("stop")
        if plan.get("thinking"):
            if _adaptive(req.model):
                payload["thinking"] = {"type": "adaptive", "display": "summarized"}
            else:
                payload["thinking"] = {"type": "enabled",
                                       "budget_tokens": plan.get("thinking_budget")}
        for key in ("temperature", "top_p", "top_k"):
            if key in plan:
                payload[key] = plan.get(key)
        if "effort" in plan:
            payload["output_config"] = {"effort": plan.get("effort")}
        if req.response_schema:
            oc = payload.setdefault("output_config", {})
            oc["format"] = {"type": "json_schema", "schema": req.response_schema}
        if req.parallel_tool_calls is False and req.tools:
            payload.setdefault("tool_choice", {"type": "auto"})
            payload["tool_choice"]["disable_parallel_tool_use"] = True
        if req.cache:
            payload["cache_control"] = {"type": "ephemeral"}
        if req.speed:
            payload["speed"] = req.speed
        if req.user or req.metadata:
            payload["metadata"] = {**req.metadata,
                                   **({"user_id": req.user} if req.user else {})}
        if stream:
            payload["stream"] = True
        payload.update(req.extra)
        return payload

    def _hosted_tools(self, req: CompletionRequest) -> list[dict[str, Any]]:
        """Claude's own tools, in its tool list beside the functions."""
        if not req.hosted:
            return []
        self.check_hosted(req)
        out: list[dict[str, Any]] = []
        for tool in req.hosted:
            o = tool.options
            version = o.get("version") or _HOSTED[tool.kind][0]
            if tool.kind == "web_search":
                spec: dict[str, Any] = {"type": version, "name": "web_search"}
                for key in ("max_uses", "allowed_domains", "blocked_domains"):
                    if o.get(key) is not None:
                        spec[key] = o[key]
                if o.get("user_location"):
                    spec["user_location"] = {"type": "approximate", **o["user_location"]}
            elif tool.kind == "code_execution":
                spec = {"type": version, "name": "code_execution"}
            else:
                spec = {"type": version, "name": "computer",
                        "display_width_px": o.get("width", 1280),
                        "display_height_px": o.get("height", 800)}
            out.append(spec)
        return out

    def _betas(self, req: CompletionRequest) -> dict[str, str]:
        """The beta flags this request needs: hosted tools, files by reference."""
        flags = [_HOSTED[t.kind][1] for t in req.hosted if _HOSTED[t.kind][1]]
        if any(getattr(b, "file_id", None) and getattr(b, "file_provider", "") ==
               "anthropic" for m in req.messages for b in m.content):
            flags.append(_FILES_BETA)
        return {"anthropic-beta": ",".join(dict.fromkeys(flags))} if flags else {}

    # ---- decoding -----------------------------------------------------
    @staticmethod
    def _decode_blocks(raw_blocks: list[dict[str, Any]], *,
                       computer: Any = None) -> list[Any]:
        from ..hosted import COMPUTER, native_action

        blocks: list[Any] = []
        for b in raw_blocks:
            kind = b.get("type")
            if kind == "tool_use" and computer is not None and b.get("name") == COMPUTER:
                o = computer.options
                blocks.append(ToolUseBlock(
                    id=b.get("id", ""), name=COMPUTER,
                    input=native_action("anthropic", COMPUTER, b.get("input") or {},
                                        width=o.get("width", 1280),
                                        height=o.get("height", 800)),
                    native={"provider": "anthropic", "input": b.get("input") or {}}))
                continue
            if kind == "server_tool_use" or (kind or "").endswith("_tool_result"):
                # Claude ran it. Kept to be sent back, never run here.
                blocks.append(ProviderBlock(provider="anthropic", kind=kind, data=b,
                                            text=_readable(b)))
                continue
            if kind == "text":
                blocks.append(TextBlock(text=b.get("text", "")))
            elif kind == "thinking":
                blocks.append(ThinkingBlock(thinking=b.get("thinking", ""),
                                            signature=b.get("signature") or None))
            elif kind == "redacted_thinking":
                # Encrypted, but it must go back verbatim or the next turn fails.
                blocks.append(ThinkingBlock(thinking="", redacted=b.get("data", "")))
            elif kind == "tool_use":
                blocks.append(ToolUseBlock(id=b.get("id", ""), name=b.get("name", ""),
                                           input=b.get("input") or {}))
        return blocks

    @staticmethod
    def _usage(raw: dict[str, Any]) -> Usage:
        u = raw.get("usage") or {}
        searches = int((u.get("server_tool_use") or {}).get("web_search_requests") or 0)
        return Usage(
            input_tokens=u.get("input_tokens") or 0,
            output_tokens=u.get("output_tokens") or 0,
            cache_read_tokens=u.get("cache_read_input_tokens") or 0,
            cache_write_tokens=u.get("cache_creation_input_tokens") or 0,
            calls=1, hosted_calls=searches,
            hosted_cost_usd=round(searches * _SEARCH_PRICE, 8),
        )

    @staticmethod
    def _computer(req: CompletionRequest) -> Any:
        return next((t for t in req.hosted if t.kind == "computer"), None)

    def _decode(self, raw: dict[str, Any], req: CompletionRequest,
                latency_ms: float) -> ModelResponse:
        if raw.get("type") == "error":
            raise self._stream_error(raw.get("error") or {})
        blocks = self._decode_blocks(raw.get("content") or [],
                                     computer=self._computer(req))
        stop = _STOP_MAP.get(raw.get("stop_reason") or "end_turn", "end_turn")
        if stop == "error":
            detail = (raw.get("stop_details") or {}).get("explanation", "request refused")
            blocks.append(TextBlock(text=f"[refused] {detail}"))
        return self._finish(
            message=Message(role="assistant", content=blocks),
            stop_reason=stop,
            usage=self._usage(raw),
            model=raw.get("model") or req.model,
            raw=raw,
            latency_ms=latency_ms,
        )

    def _stream_error(self, error: dict[str, Any]) -> ProviderError:
        kind = str(error.get("type") or "api_error")
        return classify(self.name, _STREAM_ERROR_STATUS.get(kind, 500),
                        body=json.dumps({"error": error}), policy=self._policy())

    # ---- transport ----------------------------------------------------
    def _messages_path(self, req: CompletionRequest, stream: bool) -> str:
        return "/v1/messages"

    async def complete(self, req: CompletionRequest) -> ModelResponse:
        started = time.perf_counter()
        raw = await self._post(self._messages_path(req, False), self._payload(req),
                               timeout=req.timeout, headers=self._betas(req))
        return self._decode(raw, req, (time.perf_counter() - started) * 1000)

    async def _raw_events(self, req: CompletionRequest) -> AsyncIterator[dict[str, Any]]:
        """Decoded stream events, before assembly. Bedrock overrides this."""
        lines = self._stream_lines(self._messages_path(req, True),
                                   self._payload(req, stream=True), timeout=req.timeout,
                                   headers=self._betas(req))
        async for _, data in sse_events(lines):
            if data and data != "[DONE]":
                yield json.loads(data)

    async def _stream(self, req: CompletionRequest) -> AsyncIterator[StreamEvent]:
        state = AnthropicStream(self, req.model, computer=self._computer(req))
        async for data in self._raw_events(req):
            for event in state.feed(data):
                yield event
        for event in state.finish():
            yield event

    # ---- files --------------------------------------------------------------
    def uploads(self, block: MediaBlock) -> bool:
        return type(self).name == "anthropic" and self.accepts(block)

    async def upload(self, block: MediaBlock) -> MediaBlock:
        """Into the Files API; sent by reference from then on."""
        raw = await self._multipart(
            "/v1/files", {}, filename=block.name or f"upload.{block.type}",
            data=block.read(), media_type=block.media_type,
            headers={"anthropic-beta": _FILES_BETA})
        return block.model_copy(update={"file_id": raw["id"],
                                        "file_provider": "anthropic", "data": ""})

    # ---- batches ------------------------------------------------------------
    _BATCH_STATE = {"in_progress": "running", "canceling": "running", "ended": "done"}

    def _batch(self, raw: dict[str, Any]) -> BatchStatus:
        counts = {k: int(v) for k, v in (raw.get("request_counts") or {}).items()}
        state = self._BATCH_STATE.get(raw.get("processing_status", ""), "running")
        if state == "done" and counts.get("canceled") and not counts.get("succeeded"):
            state = "cancelled"
        return BatchStatus(id=raw.get("id", ""), provider=self.name, state=state,
                           counts=counts, raw=raw)

    def _direct(self) -> None:
        """The Files and Batches APIs are Anthropic's own, not Bedrock's or Vertex's."""
        if type(self).name != "anthropic":
            from ..errors import ConfigurationError

            raise ConfigurationError(f"{self.name} has no batch API here — use the "
                                     "Anthropic API directly")

    async def batch_submit(self, requests: list[tuple[str, CompletionRequest]]) -> str:
        self._direct()
        body = {"requests": [{"custom_id": key, "params": self._payload(req)}
                             for key, req in requests]}
        flags = {f for _, req in requests for f in
                 self._betas(req).get("anthropic-beta", "").split(",") if f}
        raw = await self._post("/v1/messages/batches", body,
                               headers={"anthropic-beta": ",".join(sorted(flags))}
                               if flags else None)
        return raw["id"]

    async def batch_status(self, batch_id: str) -> BatchStatus:
        self._direct()
        return self._batch(await self._get(f"/v1/messages/batches/{batch_id}"))

    async def batch_cancel(self, batch_id: str) -> BatchStatus:
        self._direct()
        return self._batch(await self._post(f"/v1/messages/batches/{batch_id}/cancel", {}))

    async def batch_results(self, batch_id: str) -> dict[str, ModelResponse | ProviderError]:
        status = await self.batch_status(batch_id)
        url = status.raw.get("results_url") or f"/v1/messages/batches/{batch_id}/results"
        out: dict[str, ModelResponse | ProviderError] = {}
        for line in (await self._text(url)).splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            result = row.get("result") or {}
            key = row.get("custom_id", "")
            if result.get("type") == "succeeded":
                message = result.get("message") or {}
                out[key] = self._batched(self._decode(
                    message, CompletionRequest(model=message.get("model", "")), 0.0))
            else:
                error = (result.get("error") or {}).get("error") or result.get("error") \
                    or {"type": result.get("type", "errored")}
                out[key] = self._stream_error(error if isinstance(error, dict)
                                              else {"message": str(error)})
        return out

    async def list_models(self) -> list[str]:
        models: list[str] = []
        params: dict[str, str] = {"limit": "1000"}
        while True:
            raw = await self._get("/v1/models", params=params)
            models.extend(m["id"] for m in raw.get("data") or [] if m.get("id"))
            if not raw.get("has_more") or not raw.get("last_id"):
                return models
            params = {"limit": "1000", "after_id": raw["last_id"]}

    async def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        raise NotImplementedError(
            "Anthropic has no embeddings endpoint — use OpenAI/Gemini or a local embedder"
        )
