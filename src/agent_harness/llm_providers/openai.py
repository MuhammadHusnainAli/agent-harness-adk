"""OpenAI Chat Completions adapter.

Also the base for everything that speaks the same wire format — Azure OpenAI and
the presets in `compatible.py` (Groq, Together, OpenRouter, DeepSeek, Mistral,
xAI, Ollama, vLLM, ...) — so they all share this encoding, streaming and retry path.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any, ClassVar

from ..errors import ProviderError
from ..types import (
    AudioBlock,
    DocumentBlock,
    ImageBlock,
    MediaBlock,
    Message,
    ModelResponse,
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
    _events_from,
    media_data,
    media_note,
    sse_events,
)
from .parameters import SAMPLING_PARAMETERS, ParameterPlan, nearest_effort
from .resilience import classify

_STOP_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "error",
}

# Reasoning models reject sampling and `stop`, and want `max_completion_tokens`.
_REASONING = ("o1", "o3", "o4", "gpt-5")

#: The reasoning levels each OpenAI model family takes.
_OPENAI_EFFORTS: dict[str, tuple[str, ...]] = {
    "gpt-5": ("minimal", "low", "medium", "high"),
    "o1": ("low", "medium", "high"),
    "o3": ("low", "medium", "high"),
    "o4": ("low", "medium", "high"),
}


class OpenAIProvider(Provider):
    name: ClassVar[str] = "openai"
    env_key: ClassVar[str] = "OPENAI_API_KEY"
    default_model: ClassVar[str] = "gpt-4.1"
    BASE_URL: ClassVar[str] = "https://api.openai.com/v1"
    embedding_model: ClassVar[str] = "text-embedding-3-small"

    display_name: ClassVar[str] = "OpenAI"
    description: ClassVar[str] = "GPT and o-series models through the Chat Completions API."
    docs_url: ClassVar[str] = "https://platform.openai.com/docs/api-reference/chat"
    fields: ClassVar[tuple[ProviderField, ...]] = (
        ProviderField(name="api_key", type="secret", required=True,
                      env=("OPENAI_API_KEY",), example="sk-...",
                      description="An OpenAI API key from platform.openai.com."),
        ProviderField(name="base_url", type="url", default="https://api.openai.com/v1",
                      description="Any OpenAI-compatible endpoint."),
        ProviderField(name="organization", env=("OPENAI_ORG_ID",),
                      description="Bill a specific organisation."),
        ProviderField(name="project", env=("OPENAI_PROJECT_ID",),
                      description="Bill a specific project."),
    )
    modalities: ClassVar[frozenset[str]] = frozenset({"image", "document"})
    capabilities: ClassVar[frozenset[str]] = frozenset({
        "streaming", "tools", "vision", "thinking", "json_schema", "embeddings",
        "list_models"})

    #: False for local servers (Ollama, vLLM) that run without a key.
    key_required: ClassVar[bool] = True
    #: Ask for token usage at the end of a stream. Some servers reject the option.
    stream_usage: ClassVar[bool] = True
    #: Models that take `max_completion_tokens` and `reasoning_effort`.
    reasoning_prefixes: ClassVar[tuple[str, ...]] = _REASONING
    #: How `effort` reaches the wire: "reasoning_effort", "openrouter", or "" for never.
    effort_style: ClassVar[str] = "reasoning_effort"
    #: Model-family prefix → the reasoning levels it takes. Matched against the id
    #: and against its last path segment, so "openai/gpt-oss-120b" finds "gpt-oss".
    effort_families: ClassVar[dict[str, tuple[str, ...]]] = _OPENAI_EFFORTS
    parameters: ClassVar[frozenset[str]] = frozenset({
        "temperature", "top_p", "frequency_penalty", "presence_penalty", "seed"})
    #: OpenAI's own tools, through its Responses API. Servers that only speak
    #: the Chat Completions wire format (Azure, the compatible presets) have none.
    hosted_tools: ClassVar[frozenset[str]] = frozenset(
        {"web_search", "code_execution", "computer"})
    #: Payload keys this server does not accept, dropped before sending.
    drop_params: ClassVar[frozenset[str]] = frozenset()
    #: Payload keys this server spells differently: {"seed": "random_seed"}.
    rename_params: ClassVar[dict[str, str]] = {}

    def __init__(self, api_key: str | None = None, *, organization: str | None = None,
                 project: str | None = None, **kw: Any) -> None:
        super().__init__(api_key, **kw)
        import os

        self.organization = organization or (
            os.environ.get("OPENAI_ORG_ID", "") if type(self).name == "openai" else "")
        self.project = project or (
            os.environ.get("OPENAI_PROJECT_ID", "") if type(self).name == "openai" else "")

    # ---- generation parameters ------------------------------------------------
    def _effort_levels(self, model: str) -> tuple[str, ...] | None:
        """The reasoning levels this model takes, or None if it takes none."""
        names = (model, model.rsplit("/", 1)[-1])
        best: tuple[str, tuple[str, ...]] | None = None
        for prefix, levels in self.effort_families.items():
            if any(n.startswith(prefix) for n in names) and (
                    best is None or len(prefix) > len(best[0])):
                best = (prefix, levels)
        return best[1] if best else None

    def _plan(self, req: CompletionRequest, plan: ParameterPlan) -> None:
        model = req.model
        if model.startswith(self.reasoning_prefixes):
            for name in ("temperature", "top_p", "frequency_penalty", "presence_penalty",
                         "seed", "top_k", "min_p", "repetition_penalty"):
                plan.drop(name, f"{model} is a reasoning model and rejects sampling "
                                "settings")
            plan.drop("stop", f"{model} is a reasoning model and rejects stop sequences")

        effort, thinking = plan.get("effort"), plan.get("thinking")
        if self.effort_style == "openrouter":
            levels: tuple[str, ...] | None = ("minimal", "low", "medium", "high")
            if thinking is False and effort is None:
                plan.set("effort", "none")
            elif effort not in (None, "none"):
                mapped = nearest_effort(effort, levels)
                if mapped != effort:
                    plan.adjust("effort", mapped, f"OpenRouter's levels are "
                                                  f"{', '.join(levels)}")
            if "thinking_budget" in plan and plan.get("effort") not in (None, "none"):
                plan.drop("effort", "thinking_budget was given — OpenRouter takes one "
                                    "or the other")
            plan.values.pop("thinking", None)
            return

        levels = self._effort_levels(model) if self.effort_style else None
        if levels is None:
            plan.drop("effort", f"{model} has no reasoning effort setting")
            if thinking:
                plan.drop("thinking", f"{model} has no thinking switch")
            plan.values.pop("thinking", None)
            plan.drop("thinking_budget", f"{model} has no thinking budget")
            return
        if effort is None and thinking is False:
            plan.set("effort", levels[0])
            plan.adjusted["effort"] = (f"thinking=False → {levels[0]!r}, the least "
                                       f"reasoning {model} allows")
        elif effort is not None:
            mapped = nearest_effort(effort, levels)
            if mapped != effort:
                plan.adjust("effort", mapped, f"{model} takes {', '.join(levels)}")
        plan.values.pop("thinking", None)       # expressed through the effort
        plan.drop("thinking_budget", f"{model} takes an effort level, not a token budget")

    def _reasoning_payload(self, plan: ParameterPlan, payload: dict[str, Any]) -> None:
        effort = plan.get("effort")
        if self.effort_style == "openrouter":
            reasoning: dict[str, Any] = {}
            if effort == "none":
                reasoning["enabled"] = False
            elif effort:
                reasoning["effort"] = effort
            if "thinking_budget" in plan and effort != "none":
                reasoning["max_tokens"] = plan.get("thinking_budget")
            if reasoning:
                payload["reasoning"] = reasoning
        elif self.effort_style == "reasoning_effort" and effort:
            payload["reasoning_effort"] = effort

    def _auth_headers(self) -> dict[str, str]:
        if not self.api_key and not self.key_required:
            return {}
        self._require_key()
        headers = {"authorization": f"Bearer {self.api_key}"}
        if getattr(self, "organization", ""):
            headers["openai-organization"] = self.organization
        if getattr(self, "project", ""):
            headers["openai-project"] = self.project
        return headers

    # ---- encoding -----------------------------------------------------
    def _encode_messages(self, req: CompletionRequest) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if req.system:
            out.append({"role": "system", "content": req.system})
        for msg in req.messages:
            if msg.role == "system":
                out.append({"role": "system", "content": msg.text})
                continue

            # Tool results become their own `tool` messages, one per result.
            results = [b for b in msg.content if isinstance(b, ToolResultBlock)]
            for res in results:
                out.append({"role": "tool", "tool_call_id": res.tool_use_id,
                            "content": res.content or ("error" if res.is_error else "")})

            parts: list[dict[str, Any]] = []
            text_chunks: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in msg.content:
                if isinstance(block, TextBlock):
                    text_chunks.append(block.text)
                    parts.append({"type": "text", "text": block.text})
                elif isinstance(block, ThinkingBlock):
                    continue  # provider-specific; never replay across vendors
                elif isinstance(block, ToolUseBlock):
                    tool_calls.append({
                        "id": block.id, "type": "function",
                        "function": {"name": block.name,
                                     "arguments": json.dumps(block.input)},
                    })
                elif isinstance(block, MediaBlock):
                    part = self._encode_media(block, req.model)
                    parts.append(part)
                    if part["type"] == "text":
                        text_chunks.append(part["text"])

            if msg.role == "assistant":
                if not text_chunks and not tool_calls:
                    continue
                entry: dict[str, Any] = {"role": "assistant",
                                         "content": "\n".join(text_chunks) or None}
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                out.append(entry)
            else:
                if not parts:
                    continue
                has_media = any(p["type"] != "text" for p in parts)
                out.append({"role": "user",
                            "content": parts if has_media else "\n".join(text_chunks)})
        return out

    _AUDIO_FORMATS: ClassVar[dict[str, str]] = {
        "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
        "audio/mpeg": "mp3", "audio/mp3": "mp3"}

    def accepts(self, block: MediaBlock, model: str = "") -> bool:
        if block.type not in self.modalities and block.type != "audio":
            return False
        if block.type == "audio":
            # Only the audio models listen, and only to WAV or MP3 they are sent.
            return ("audio" in self.modalities or "audio" in model) and (
                block.inline and block.media_type in self._AUDIO_FORMATS)
        if block.type == "document":
            return block.media_type == "application/pdf" and block.inline
        return True

    def _encode_media(self, block: MediaBlock, model: str = "") -> dict[str, Any]:
        if block.file_id and block.file_provider == "openai" and isinstance(
                block, DocumentBlock):
            return {"type": "file", "file": {"file_id": block.file_id}}
        if not self.accepts(block, model):
            return {"type": "text", "text": media_note(block)}
        if isinstance(block, ImageBlock) and block.url and not block.inline:
            return {"type": "image_url", "image_url": {"url": block.url}}
        data = media_data(block) if block.inline else None
        if data is None:
            return {"type": "text", "text": media_note(block)}
        if isinstance(block, ImageBlock):
            return {"type": "image_url", "image_url": {
                "url": f"data:{block.media_type};base64,{data}"}}
        if isinstance(block, AudioBlock) and block.media_type in self._AUDIO_FORMATS:
            return {"type": "input_audio", "input_audio": {
                "data": data, "format": self._AUDIO_FORMATS[block.media_type]}}
        if isinstance(block, DocumentBlock) and block.media_type == "application/pdf":
            return {"type": "file", "file": {
                "filename": block.name or "document.pdf",
                "file_data": f"data:application/pdf;base64,{data}"}}
        return {"type": "text", "text": media_note(block)}

    def _payload(self, req: CompletionRequest, *, stream: bool = False) -> dict[str, Any]:
        reasoning = req.model.startswith(self.reasoning_prefixes)
        payload: dict[str, Any] = {
            "model": req.model,
            "messages": self._encode_messages(req),
        }
        plan = self.plan_parameters(req)
        payload["max_completion_tokens" if reasoning else "max_tokens"] = plan.get(
            "max_tokens", req.max_tokens)
        if req.tools:
            payload["tools"] = [
                {"type": "function",
                 "function": {"name": t.name, "description": t.description,
                              "parameters": t.parameters}}
                for t in req.tools
            ]
            if req.tool_choice == "any":
                payload["tool_choice"] = "required"
            elif req.tool_choice in ("auto", "none"):
                payload["tool_choice"] = req.tool_choice
            elif isinstance(req.tool_choice, dict) and req.tool_choice.get("name"):
                payload["tool_choice"] = {
                    "type": "function", "function": {"name": req.tool_choice["name"]}
                }
        for name in SAMPLING_PARAMETERS:
            if name in plan:
                payload[name] = plan.get(name)
        self._reasoning_payload(plan, payload)
        if req.parallel_tool_calls is not None and req.tools:
            payload["parallel_tool_calls"] = req.parallel_tool_calls
        if req.user:
            payload["user"] = req.user
        if plan.get("stop"):
            payload["stop"] = plan.get("stop")
        if req.response_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": req.response_schema,
                                "strict": False},
            }
        if stream:
            payload["stream"] = True
            if self.stream_usage:
                payload["stream_options"] = {"include_usage": True}
        for key in self.drop_params:
            payload.pop(key, None)
        for old, new in self.rename_params.items():
            if old in payload:
                payload[new] = payload.pop(old)
        payload.update(req.extra)
        return payload

    # ---- decoding -----------------------------------------------------
    @staticmethod
    def _usage(raw: dict[str, Any]) -> Usage:
        u = raw.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return Usage(
            input_tokens=max(u.get("prompt_tokens", 0) - cached, 0),
            output_tokens=u.get("completion_tokens", 0),
            cache_read_tokens=cached,
            calls=1,
        )

    def _decode(self, raw: dict[str, Any], req: CompletionRequest,
                latency_ms: float = 0.0) -> ModelResponse:
        if raw.get("error"):
            raise self._body_error(raw["error"])
        choices = raw.get("choices") or []
        if not choices:
            raise ProviderError(f"{self.name} returned no choices", provider=self.name,
                                body=json.dumps(raw)[:2000])
        choice = choices[0]
        msg = choice.get("message") or {}
        blocks: list[Any] = []
        # DeepSeek, vLLM and OpenRouter return the reasoning alongside the answer.
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            blocks.append(ThinkingBlock(thinking=reasoning))
        if msg.get("content"):
            blocks.append(TextBlock(text=msg["content"]))
        elif msg.get("refusal"):
            blocks.append(TextBlock(text=f"[refused] {msg['refusal']}"))
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            blocks.append(_tool_use(call.get("id"), fn.get("name", ""), fn.get("arguments")))
        stop = _STOP_MAP.get(choice.get("finish_reason") or "stop", "end_turn")
        if msg.get("refusal") and not msg.get("content"):
            stop = "error"
        if any(isinstance(b, ToolUseBlock) for b in blocks) and stop == "end_turn":
            stop = "tool_use"     # some compatible servers say "stop" after a tool call
        return self._finish(
            message=Message(role="assistant", content=blocks),
            stop_reason=stop,
            usage=self._usage(raw),
            model=raw.get("model") or req.model,
            raw=raw,
            latency_ms=latency_ms,
        )

    def _body_error(self, error: Any) -> ProviderError:
        """An error delivered inside a 200 — mid-stream, or by a lenient proxy."""
        err = error if isinstance(error, dict) else {"message": str(error)}
        code = str(err.get("code") or err.get("type") or "")
        status = err.get("status") if isinstance(err.get("status"), int) else None
        if status is None:
            status = (429 if "rate_limit" in code else 400 if code in (
                "invalid_request_error", "context_length_exceeded") else 500)
        return classify(self.name, status, body=json.dumps({"error": err}),
                        policy=self._policy())

    # ---- transport ----------------------------------------------------
    def _chat_path(self, req: CompletionRequest) -> str:
        return "/chat/completions"

    def _own(self) -> bool:
        """OpenAI's own API, not a server that speaks its wire format."""
        return type(self).name == "openai"

    async def complete(self, req: CompletionRequest) -> ModelResponse:
        started = time.perf_counter()
        if req.hosted:
            return await self._respond(req, started)
        raw = await self._post(self._chat_path(req), self._payload(req), timeout=req.timeout)
        return self._decode(raw, req, (time.perf_counter() - started) * 1000)

    async def _respond(self, req: CompletionRequest, started: float) -> ModelResponse:
        """A request with hosted tools: through the Responses API, where they are."""
        from .openai_responses import responses_payload

        self.check_hosted(req)
        raw = await self._post("/responses", responses_payload(self, req),
                               timeout=req.timeout)
        if raw.get("error"):
            raise self._body_error(raw["error"])
        return self._decoded_response(raw, req, (time.perf_counter() - started) * 1000)

    def _decoded_response(self, raw: dict[str, Any], req: CompletionRequest,
                          latency_ms: float = 0.0) -> ModelResponse:
        from .openai_responses import responses_decode

        message, stop, usage = responses_decode(raw, req)
        return self._finish(message=message, stop_reason=stop, usage=usage,
                            model=raw.get("model") or req.model, raw=raw,
                            latency_ms=latency_ms)

    async def _stream(self, req: CompletionRequest) -> AsyncIterator[StreamEvent]:
        if req.hosted:
            # Not streamed: the answer arrives whole, and is handed on as events.
            for event in _events_from(await self.complete(req)):
                yield event
            return
        async for event in self._chat_stream(req):
            yield event

    async def _chat_stream(self, req: CompletionRequest) -> AsyncIterator[StreamEvent]:
        text = ""
        thinking = ""
        calls: dict[int, dict[str, Any]] = {}
        usage = Usage(calls=1)
        stop_reason = "end_turn"
        model = req.model

        lines = self._stream_lines(self._chat_path(req), self._payload(req, stream=True),
                                   timeout=req.timeout)
        async for _, chunk in sse_events(lines):
            if not chunk:
                continue
            if chunk.strip() == "[DONE]":
                break
            data = json.loads(chunk)
            if data.get("error"):
                raise self._body_error(data["error"])
            model = data.get("model") or model
            if data.get("usage"):
                usage = self._usage(data)
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    thinking += reasoning
                    yield StreamEvent(type="thinking", text=reasoning)
                if delta.get("content"):
                    text += delta["content"]
                    yield StreamEvent(type="text", text=delta["content"])
                for call in delta.get("tool_calls") or []:
                    idx = call.get("index", len(calls))
                    slot = calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                    if call.get("id"):
                        slot["id"] = call["id"]
                    fn = call.get("function") or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"]
                if choice.get("finish_reason"):
                    stop_reason = _STOP_MAP.get(choice["finish_reason"], "end_turn")

        blocks: list[Any] = [ThinkingBlock(thinking=thinking)] if thinking else []
        if text:
            blocks.append(TextBlock(text=text))
        for _, slot in sorted(calls.items()):
            block = _tool_use(slot["id"], slot["name"], slot["args"])
            blocks.append(block)
            yield StreamEvent(type="tool_call",
                              data={"id": block.id, "name": block.name, "input": block.input})
        if calls and stop_reason == "end_turn":
            stop_reason = "tool_use"

        response = self._finish(message=Message(role="assistant", content=blocks),
                                stop_reason=stop_reason, usage=usage, model=model, raw={})
        yield StreamEvent(type="step_end", data={"response": response.model_dump(mode="json")})

    # ---- files --------------------------------------------------------------
    def uploads(self, block: MediaBlock) -> bool:
        return self._own() and isinstance(block, DocumentBlock) and \
            block.media_type == "application/pdf"

    async def upload(self, block: MediaBlock) -> MediaBlock:
        """Into OpenAI's file store; sent by reference from then on."""
        raw = await self._multipart("/files", {"purpose": "user_data"},
                                    filename=block.name or "document.pdf",
                                    data=block.read(), media_type=block.media_type)
        return block.model_copy(update={"file_id": raw["id"], "file_provider": "openai",
                                        "data": ""})

    # ---- batches ------------------------------------------------------------
    _BATCH_STATE = {"validating": "running", "in_progress": "running",
                    "finalizing": "running", "cancelling": "running",
                    "completed": "done", "failed": "failed", "expired": "expired",
                    "cancelled": "cancelled"}

    def _batches(self) -> None:
        if not self._own():
            from ..errors import ConfigurationError

            raise ConfigurationError(f"{self.name} has no batch API here")

    def _batch(self, raw: dict[str, Any]) -> BatchStatus:
        return BatchStatus(id=raw.get("id", ""), provider=self.name,
                           state=self._BATCH_STATE.get(raw.get("status", ""), "running"),
                           counts={k: int(v) for k, v in
                                   (raw.get("request_counts") or {}).items()}, raw=raw)

    async def batch_submit(self, requests: list[tuple[str, CompletionRequest]]) -> str:
        """The requests as a JSONL file, then a batch over it. Requests with
        hosted tools go to the Responses API; one batch is one endpoint."""
        from .openai_responses import responses_payload

        self._batches()
        hosted = {bool(req.hosted) for _, req in requests}
        if len(hosted) > 1:
            from ..errors import ConfigurationError

            raise ConfigurationError("one OpenAI batch is for one endpoint: split the "
                                     "requests with hosted tools from those without")
        endpoint = "/v1/responses" if hosted.pop() else "/v1/chat/completions"
        lines = [json.dumps({"custom_id": key, "method": "POST", "url": endpoint,
                             "body": (responses_payload(self, req) if req.hosted
                                      else self._payload(req))})
                 for key, req in requests]
        upload = await self._multipart("/files", {"purpose": "batch"},
                                       filename="batch.jsonl",
                                       data="\n".join(lines).encode(),
                                       media_type="application/jsonl")
        raw = await self._post("/batches", {"input_file_id": upload["id"],
                                            "endpoint": endpoint,
                                            "completion_window": "24h"})
        return raw["id"]

    async def batch_status(self, batch_id: str) -> BatchStatus:
        self._batches()
        return self._batch(await self._get(f"/batches/{batch_id}"))

    async def batch_cancel(self, batch_id: str) -> BatchStatus:
        self._batches()
        return self._batch(await self._post(f"/batches/{batch_id}/cancel", {}))

    async def batch_results(self, batch_id: str) -> dict[str, ModelResponse | ProviderError]:
        status = await self.batch_status(batch_id)
        responses = status.raw.get("endpoint") == "/v1/responses"
        out: dict[str, ModelResponse | ProviderError] = {}
        for file_key in ("output_file_id", "error_file_id"):
            file_id = status.raw.get(file_key)
            if not file_id:
                continue
            for line in (await self._text(f"/files/{file_id}/content")).splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row.get("custom_id", "")
                response = row.get("response") or {}
                body = response.get("body") or {}
                if row.get("error") or int(response.get("status_code") or 200) >= 400:
                    error = row.get("error") or body.get("error") or {}
                    out[key] = self._body_error(error or {"message": "failed"})
                    continue
                req = CompletionRequest(model=body.get("model", ""))
                out[key] = self._batched(self._decoded_response(body, req) if responses
                                         else self._decode(body, req))
        return out

    def _embeddings_path(self, model: str) -> str:
        return "/embeddings"

    async def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        name = model or self.embedding_model
        raw = await self._post(self._embeddings_path(name), {"model": name, "input": texts})
        rows = sorted(raw.get("data") or [], key=lambda d: d.get("index", 0))
        return [row["embedding"] for row in rows]

    async def list_models(self) -> list[str]:
        raw = await self._get("/models")
        return sorted(m["id"] for m in raw.get("data") or [] if m.get("id"))


def _tool_use(call_id: str | None, name: str, arguments: Any) -> ToolUseBlock:
    """Some compatible servers omit the call id; mint one so the result can match."""
    if call_id:
        return ToolUseBlock(id=call_id, name=name, input=_parse_args(arguments))
    return ToolUseBlock(name=name, input=_parse_args(arguments))


def _parse_args(arguments: Any) -> dict[str, Any]:
    """Tool arguments arrive as a JSON string — or, from some servers, already parsed."""
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}
