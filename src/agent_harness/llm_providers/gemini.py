"""Google Gemini (Generative Language API) adapter.

Decoding and streaming are shared with Gemini on Vertex AI, which serves the same
format behind a different URL and auth.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any, ClassVar

from ..errors import ProviderError
from ..types import (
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

_STOP_MAP = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "error",
    "RECITATION": "error",
    "BLOCKLIST": "error",
    "PROHIBITED_CONTENT": "error",
    "SPII": "error",
    "IMAGE_SAFETY": "error",
    "MALFORMED_FUNCTION_CALL": "error",
    "OTHER": "end_turn",
}

#: google.rpc status names, as the HTTP status they stand for.
_RPC_STATUS = {"RESOURCE_EXHAUSTED": 429, "UNAVAILABLE": 503, "INTERNAL": 500,
               "DEADLINE_EXCEEDED": 504, "INVALID_ARGUMENT": 400, "NOT_FOUND": 404,
               "PERMISSION_DENIED": 403, "UNAUTHENTICATED": 401}

# Gemini takes an OpenAPI subset and 400s on stray JSON Schema keywords.
_SCHEMA_DROP = {"$schema", "additionalProperties", "definitions", "$defs", "title",
                "default", "examples", "exclusiveMinimum", "exclusiveMaximum",
                "const", "allOf", "oneOf", "not", "patternProperties"}


#: Effort as a Gemini 2.5 thinking budget, in tokens.
_EFFORT_BUDGET = {"none": 0, "minimal": 512, "low": 1024, "medium": 8192, "high": 16384,
                  "xhigh": 24576, "max": 32768}


def _budget_range(model: str) -> tuple[int, int, bool]:
    """(lowest, highest, can switch off) for a Gemini 2.5 model's thinking budget."""
    if "pro" in model:
        return 128, 32768, False
    if "lite" in model:
        return 512, 24576, True
    return 1, 24576, True


def _clean_schema(schema: Any) -> Any:
    if isinstance(schema, dict):
        out = {k: _clean_schema(v) for k, v in schema.items() if k not in _SCHEMA_DROP}
        if out.get("type") == "object" and "properties" not in out:
            out["properties"] = {}
        return out
    if isinstance(schema, list):
        return [_clean_schema(v) for v in schema]
    return schema


class GeminiProvider(Provider):
    name: ClassVar[str] = "gemini"
    env_key: ClassVar[str] = "GEMINI_API_KEY"
    default_model: ClassVar[str] = "gemini-2.5-pro"
    BASE_URL: ClassVar[str] = "https://generativelanguage.googleapis.com/v1beta"
    embedding_model: ClassVar[str] = "gemini-embedding-001"

    display_name: ClassVar[str] = "Google Gemini"
    description: ClassVar[str] = "Gemini models through the Generative Language API (AI Studio)."
    docs_url: ClassVar[str] = "https://ai.google.dev/api/generate-content"
    fields: ClassVar[tuple[ProviderField, ...]] = (
        ProviderField(name="api_key", type="secret", required=True,
                      env=("GEMINI_API_KEY", "GOOGLE_API_KEY"), example="AIza...",
                      description="A Gemini API key from aistudio.google.com."),
        ProviderField(name="base_url", type="url",
                      default="https://generativelanguage.googleapis.com/v1beta",
                      description="Override for a proxy or gateway."),
    )
    modalities: ClassVar[frozenset[str]] = frozenset(
        {"image", "audio", "video", "document"})
    hosted_tools: ClassVar[frozenset[str]] = frozenset(
        {"web_search", "code_execution", "computer"})

    capabilities: ClassVar[frozenset[str]] = frozenset({
        "streaming", "tools", "vision", "thinking", "json_schema", "embeddings",
        "list_models"})

    parameters: ClassVar[frozenset[str]] = frozenset({
        "temperature", "top_p", "top_k", "seed", "frequency_penalty", "presence_penalty"})

    def _plan(self, req: CompletionRequest, plan: ParameterPlan) -> None:
        """Gemini 2.5 thinks in token budgets, Gemini 3 in levels, earlier models not
        at all — `effort` and `thinking` become whichever this model takes."""
        model = normalise_model(req.model).split("/")[-1]
        effort, thinking = plan.get("effort"), plan.get("thinking")
        budget = plan.get("thinking_budget")
        if effort == "none" and thinking:
            plan.drop("thinking", "effort='none' switches thinking off")
            thinking = None

        if model.startswith("gemini-3"):
            levels = (("low", "high") if "pro" in model
                      else ("minimal", "low", "medium", "high"))
            if budget is not None:
                plan.drop("effort", "thinking_budget was given; Gemini takes one or the "
                                    "other")
            elif effort is not None or thinking is False:
                wanted = effort or "none"
                level = nearest_effort(wanted, levels)
                plan.values.pop("effort", None)
                plan.set("thinking_level", level)
                why = (f"{model} cannot switch thinking off; its lowest level is "
                       f"{level!r}" if wanted == "none" else f"{model} takes "
                       f"{', '.join(levels)}")
                plan.adjusted["effort"] = f"{wanted!r} → thinkingLevel {level!r}" + (
                    f": {why}" if level != wanted else "")
            return

        if not model.startswith("gemini-2.5"):
            for name in ("effort", "thinking_budget"):
                plan.drop(name, f"{model} does not think")
            if thinking:
                plan.drop("thinking", f"{model} does not think")
            return

        lowest, highest, can_disable = _budget_range(model)
        if budget is None:
            if effort is not None:
                budget = _EFFORT_BUDGET[effort]
                plan.values.pop("effort")
                plan.adjusted["effort"] = f"{effort!r} → thinkingBudget {budget}"
            elif thinking is False:
                budget = 0
            if budget is not None:
                plan.set("thinking_budget", budget)
        elif effort is not None:
            plan.drop("effort", "thinking_budget was given; Gemini takes one or the other")
        if budget is None or budget == -1:           # -1: let the model decide
            return
        if budget == 0 and not can_disable:
            plan.adjust("thinking_budget", lowest,
                        f"{model} cannot switch thinking off; {lowest} is its minimum")
        elif budget != 0 and not lowest <= budget <= highest:
            plan.adjust("thinking_budget", min(max(budget, lowest), highest),
                        f"{model} takes a thinking budget of {lowest}–{highest}")

    def __init__(self, api_key: str | None = None, **kw: Any) -> None:
        super().__init__(api_key, **kw)
        if not self.api_key:
            import os
            self.api_key = os.environ.get("GOOGLE_API_KEY", "")

    def _auth_headers(self) -> dict[str, str]:
        self._require_key()
        return {"x-goog-api-key": self.api_key}

    # ---- encoding -----------------------------------------------------
    @staticmethod
    def _tool_names(messages: list[Message]) -> dict[str, str]:
        """Gemini's functionResponse is keyed by name, not by call id."""
        return {b.id: (getattr(b, "native", None) or {}).get("name") or b.name
                for m in messages for b in m.content if isinstance(b, ToolUseBlock)}

    def _encode_contents(self, req: CompletionRequest) -> tuple[list[dict], list[str]]:
        names = self._tool_names(req.messages)
        contents: list[dict[str, Any]] = []
        systems: list[str] = []
        for msg in req.messages:
            if msg.role == "system":
                systems.append(msg.text)
                continue
            role = "model" if msg.role == "assistant" else "user"
            parts: list[dict[str, Any]] = []
            # A computer action's screenshot goes inside its function response.
            computer_ids = {b.id for m in req.messages for b in m.content
                            if isinstance(b, ToolUseBlock) and (getattr(
                                b, "native", None) or {}).get("provider") == "gemini"}
            shots = [b for b in msg.content if isinstance(b, ImageBlock)]
            taken: set[int] = set()
            for block in msg.content:
                part: dict[str, Any] | None = None
                if isinstance(block, ProviderBlock):
                    if block.provider == "gemini" and block.resend:
                        parts.append(dict(block.data))
                    continue
                if isinstance(block, TextBlock):
                    if block.text:
                        part = {"text": block.text}
                elif isinstance(block, ThinkingBlock):
                    continue
                elif isinstance(block, ToolUseBlock):
                    native = getattr(block, "native", None) or {}
                    part = {"functionCall": (
                        {"name": native["name"], "args": native.get("args") or {}}
                        if native.get("provider") == "gemini"
                        else {"name": block.name, "args": block.input})}
                if part is not None:
                    # Thinking models need their signature back on the next turn.
                    signature = getattr(block, "thought_signature", None)
                    if signature:
                        part["thoughtSignature"] = signature
                    parts.append(part)
                elif isinstance(block, ToolResultBlock):
                    response: dict[str, Any] = {
                        "name": names.get(block.tool_use_id, "tool"),
                        "response": {"output": block.content,
                                     "error": block.is_error or None},
                    }
                    if block.tool_use_id in computer_ids and shots:
                        shot = next((b for b in shots if id(b) not in taken), None)
                        data = media_data(shot) if shot is not None else None
                        if data is not None:
                            taken.add(id(shot))
                            response["parts"] = [{"inlineData": {
                                "mimeType": shot.media_type, "data": data}}]
                    parts.append({"functionResponse": response})
                elif isinstance(block, MediaBlock) and id(block) in taken:
                    continue
                elif isinstance(block, MediaBlock):
                    # Gemini takes every kind the same way: the bytes inline, or
                    # a URI it can fetch (a Files API upload, a YouTube link).
                    data = media_data(block) if block.inline else None
                    if block.file_id and block.file_provider == "gemini" and block.url:
                        parts.append({"fileData": {"mimeType": block.media_type,
                                                   "fileUri": block.url}})
                    elif data is not None and self.accepts(block):
                        parts.append({"inlineData": {"mimeType": block.media_type,
                                                     "data": data}})
                    elif block.url and not block.inline and self.accepts(block):
                        parts.append({"fileData": {"mimeType": block.media_type,
                                                   "fileUri": block.url}})
                    else:
                        parts.append({"text": media_note(block)})
            if not parts:
                continue
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        return contents, systems

    def _payload(self, req: CompletionRequest, *, stream: bool = False) -> dict[str, Any]:
        contents, inline_systems = self._encode_contents(req)
        system_parts = [p for p in ([req.system] + inline_systems) if p]
        plan = self.plan_parameters(req)
        gen: dict[str, Any] = {"maxOutputTokens": plan.get("max_tokens", req.max_tokens)}
        for field, key in (("temperature", "temperature"), ("top_p", "topP"),
                           ("top_k", "topK"), ("seed", "seed"),
                           ("frequency_penalty", "frequencyPenalty"),
                           ("presence_penalty", "presencePenalty")):
            if field in plan:
                gen[key] = plan.get(field)
        if plan.get("stop"):
            gen["stopSequences"] = plan.get("stop")
        if req.response_mime_type:
            gen["responseMimeType"] = req.response_mime_type
        if req.response_schema:
            gen["responseMimeType"] = "application/json"
            gen["responseSchema"] = _clean_schema(req.response_schema)
        if "thinking_budget" in plan or "thinking_level" in plan or plan.get("thinking"):
            config: dict[str, Any] = {"includeThoughts": bool(plan.get("thinking"))}
            if "thinking_level" in plan:
                config["thinkingLevel"] = plan.get("thinking_level")
            elif "thinking_budget" in plan:
                config["thinkingBudget"] = plan.get("thinking_budget")
            gen["thinkingConfig"] = config

        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen}
        if req.safety_settings:
            payload["safetySettings"] = req.safety_settings
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        hosted = self._hosted_tools(req)
        if req.tools or hosted:
            payload["tools"] = ([{"functionDeclarations": [
                {"name": t.name, "description": t.description,
                 "parameters": _clean_schema(t.parameters)}
                for t in req.tools
            ]}] if req.tools else []) + hosted
            mode = {"any": "ANY", "none": "NONE"}.get(str(req.tool_choice), "AUTO")
            cfg: dict[str, Any] = {"mode": mode}
            if isinstance(req.tool_choice, dict) and req.tool_choice.get("name"):
                cfg = {"mode": "ANY", "allowedFunctionNames": [req.tool_choice["name"]]}
            payload["toolConfig"] = {"functionCallingConfig": cfg}
        payload.update(req.extra)
        return payload

    def _hosted_tools(self, req: CompletionRequest) -> list[dict[str, Any]]:
        if not req.hosted:
            return []
        self.check_hosted(req)
        out: list[dict[str, Any]] = []
        for tool in req.hosted:
            if tool.kind == "web_search":
                out.append({"google_search": {}})
            elif tool.kind == "code_execution":
                out.append({"code_execution": {}})
            else:
                environment = str(tool.options.get("environment", "browser")).upper()
                out.append({"computer_use": {"environment": f"ENVIRONMENT_{environment}"}})
        return out

    # ---- decoding -----------------------------------------------------
    @staticmethod
    def _usage(raw: dict[str, Any]) -> Usage:
        u = raw.get("usageMetadata") or {}
        cached = u.get("cachedContentTokenCount", 0)
        return Usage(
            input_tokens=max(u.get("promptTokenCount", 0) - cached, 0),
            output_tokens=u.get("candidatesTokenCount", 0),
            cache_read_tokens=cached,
            calls=1,
        )

    @staticmethod
    def _decode_parts(parts: list[dict[str, Any]], *, computer: Any = None) -> list[Any]:
        from ..hosted import COMPUTER, GEMINI_COMPUTER, native_action

        blocks: list[Any] = []
        for part in parts:
            extra = ({"thought_signature": part["thoughtSignature"]}
                     if part.get("thoughtSignature") else {})
            if "executableCode" in part or "codeExecutionResult" in part:
                # Gemini ran it. Kept to be sent back, never run here.
                kind = "executableCode" if "executableCode" in part else "codeExecutionResult"
                body = part[kind]
                blocks.append(ProviderBlock(
                    provider="gemini", kind=kind, data=part,
                    text=str(body.get("code") or body.get("output") or "")))
                continue
            call = part.get("functionCall") or {}
            if computer is not None and call.get("name") in GEMINI_COMPUTER:
                o = computer.options
                blocks.append(ToolUseBlock(
                    **({"id": call["id"]} if call.get("id") else {}), name=COMPUTER,
                    input=native_action("gemini", call["name"], call.get("args") or {},
                                        width=o.get("width", 1280),
                                        height=o.get("height", 800)),
                    native={"provider": "gemini", "name": call["name"],
                            "args": call.get("args") or {}}, **extra))
                continue
            if "functionCall" in part:
                call = part["functionCall"]
                blocks.append(ToolUseBlock(**({"id": call["id"]} if call.get("id") else {}),
                                           name=call.get("name", ""),
                                           input=call.get("args") or {}, **extra))
            elif part.get("text"):
                if part.get("thought"):
                    blocks.append(ThinkingBlock(thinking=part["text"]))
                else:
                    blocks.append(TextBlock(text=part["text"], **extra))
            elif extra and blocks:
                # A bare signature part belongs to the block before it.
                blocks[-1].thought_signature = extra["thought_signature"]
        return blocks

    def _decode(self, raw: dict[str, Any], req: CompletionRequest,
                latency_ms: float = 0.0) -> ModelResponse:
        if raw.get("error"):
            raise self._body_error(raw["error"])
        candidates = raw.get("candidates") or []
        if not candidates:
            reason = (raw.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ProviderError(f"{self.name} returned nothing: {reason}", provider=self.name,
                                body=json.dumps(raw)[:2000])
        cand = candidates[0]
        blocks = self._decode_parts((cand.get("content") or {}).get("parts") or [],
                                    computer=self._computer(req))
        grounding = self._grounding(cand)
        if grounding is not None:
            blocks.append(grounding)
        stop = _STOP_MAP.get(cand.get("finishReason") or "STOP", "end_turn")
        if any(isinstance(b, ToolUseBlock) for b in blocks):
            stop = "tool_use"
        usage = self._usage(raw)
        if grounding is not None:
            usage.hosted_calls = len(grounding.data.get("webSearchQueries") or []) or 1
        return self._finish(
            message=Message(role="assistant", content=blocks),
            stop_reason=stop,
            usage=usage,
            model=raw.get("modelVersion") or req.model,
            raw=raw,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _computer(req: CompletionRequest) -> Any:
        return next((t for t in req.hosted if t.kind == "computer"), None)

    @staticmethod
    def _grounding(cand: dict[str, Any]) -> ProviderBlock | None:
        """What Google Search found for this answer — kept to read and cite,
        never sent back."""
        meta = cand.get("groundingMetadata")
        if not meta:
            return None
        lines = [f"{(c.get('web') or {}).get('title', '')} — "
                 f"{(c.get('web') or {}).get('uri', '')}".strip(" —")
                 for c in meta.get("groundingChunks") or []]
        return ProviderBlock(provider="gemini", kind="grounding", data=meta,
                             text="\n".join(x for x in lines if x), resend=False)

    def _body_error(self, error: Any) -> ProviderError:
        err = error if isinstance(error, dict) else {"message": str(error)}
        status = err.get("code") if isinstance(err.get("code"), int) else _RPC_STATUS.get(
            str(err.get("status")), 500)
        return classify(self.name, status, body=json.dumps({"error": err}),
                        policy=self._policy())

    # ---- transport ----------------------------------------------------
    def _model_path(self, model: str, stream: bool) -> str:
        name = model.removeprefix("models/")
        return f"/models/{name}:{'streamGenerateContent' if stream else 'generateContent'}"

    async def complete(self, req: CompletionRequest) -> ModelResponse:
        started = time.perf_counter()
        raw = await self._post(self._model_path(req.model, False), self._payload(req),
                               timeout=req.timeout)
        return self._decode(raw, req, (time.perf_counter() - started) * 1000)

    async def _stream(self, req: CompletionRequest) -> AsyncIterator[StreamEvent]:
        blocks: list[Any] = []
        usage = Usage(calls=1)
        stop_reason = "end_turn"
        model = req.model

        lines = self._stream_lines(self._model_path(req.model, True),
                                   self._payload(req, stream=True),
                                   params={"alt": "sse"}, timeout=req.timeout)
        async for _, chunk in sse_events(lines):
            if not chunk:
                continue
            data = json.loads(chunk)
            if isinstance(data, list):          # a JSON array rather than SSE framing
                data = data[0] if data else {}
            if data.get("error"):
                raise self._body_error(data["error"])
            model = data.get("modelVersion") or model
            if data.get("usageMetadata"):
                usage = self._usage(data)  # Gemini reports cumulative totals
            for cand in data.get("candidates") or []:
                found = self._decode_parts((cand.get("content") or {}).get("parts") or [],
                                           computer=self._computer(req))
                grounding = self._grounding(cand)
                if grounding is not None:
                    found.append(grounding)
                for block in found:
                    blocks.append(block)
                    if isinstance(block, TextBlock):
                        yield StreamEvent(type="text", text=block.text)
                    elif isinstance(block, ThinkingBlock):
                        yield StreamEvent(type="thinking", text=block.thinking)
                    elif isinstance(block, ToolUseBlock):
                        yield StreamEvent(type="tool_call",
                                          data={"id": block.id, "name": block.name,
                                                "input": block.input})
                if cand.get("finishReason"):
                    stop_reason = _STOP_MAP.get(cand["finishReason"], "end_turn")

        if any(isinstance(b, ToolUseBlock) for b in blocks):
            stop_reason = "tool_use"
        # Merge the text fragments back into one block so history stays compact.
        merged: list[Any] = []
        for block in blocks:
            if (type(block) is TextBlock and merged and type(merged[-1]) is TextBlock
                    and not getattr(merged[-1], "thought_signature", None)):
                signature = getattr(block, "thought_signature", None)
                merged[-1] = TextBlock(text=merged[-1].text + block.text,
                                       **({"thought_signature": signature}
                                          if signature else {}))
            elif (type(block) is ThinkingBlock and merged
                    and type(merged[-1]) is ThinkingBlock):
                merged[-1] = ThinkingBlock(thinking=merged[-1].thinking + block.thinking)
            else:
                merged.append(block)
        response = self._finish(message=Message(role="assistant", content=merged),
                                stop_reason=stop_reason, usage=usage, model=model, raw={})
        yield StreamEvent(type="step_end", data={"response": response.model_dump(mode="json")})

    # ---- files --------------------------------------------------------------
    def uploads(self, block: MediaBlock) -> bool:
        return type(self).name == "gemini" and self.accepts(block)

    async def upload(self, block: MediaBlock, *, wait: float = 120.0) -> MediaBlock:
        """Into the Files API — resumable, so a large file goes up in one stream
        — and waited for until Gemini has it ready. Files are kept 48 hours."""
        data = block.read()
        upload_root = self.base_url.replace("/v1beta", "/upload/v1beta")
        resp, release = await self._request(
            "POST", f"{upload_root}/files", payload={"file": {"display_name": block.label}},
            stream=True, headers={
                "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(data)),
                "X-Goog-Upload-Header-Content-Type": block.media_type})
        try:
            target = resp.headers.get("x-goog-upload-url")
        finally:
            await resp.aclose()
            release()
        if not target:
            raise ProviderError(f"{self.name} gave no upload address", provider=self.name)
        raw = await self._request("POST", target, content=data,
                                  content_type=block.media_type, headers={
                                      "X-Goog-Upload-Offset": "0",
                                      "X-Goog-Upload-Command": "upload, finalize"})
        held = raw.get("file") or raw
        deadline = time.monotonic() + wait
        while held.get("state") == "PROCESSING" and time.monotonic() < deadline:
            await asyncio.sleep(1.0)
            held = await self._get(f"/{held['name']}")
        if held.get("state") == "FAILED":
            raise ProviderError(f"{self.name} could not take {block.label!r}",
                                provider=self.name, body=json.dumps(held)[:2000])
        return block.model_copy(update={
            "file_id": held.get("name"), "file_provider": "gemini",
            "url": held.get("uri"), "data": "", "path": None})

    # ---- batches ------------------------------------------------------------
    @staticmethod
    def _batch_state(raw: dict[str, Any]) -> str:
        state = str((raw.get("metadata") or {}).get("state") or raw.get("state") or "")
        for suffix, ours in (("SUCCEEDED", "done"), ("FAILED", "failed"),
                             ("CANCELLED", "cancelled"), ("EXPIRED", "expired")):
            if state.endswith(suffix):
                return ours
        return "running"

    def _direct(self) -> None:
        if type(self).name != "gemini":
            from ..errors import ConfigurationError

            raise ConfigurationError(f"{self.name} has no batch API here — use the "
                                     "Gemini API (AI Studio) directly")

    async def batch_submit(self, requests: list[tuple[str, CompletionRequest]]) -> str:
        self._direct()
        models = {req.model for _, req in requests}
        if len(models) != 1:
            from ..errors import ConfigurationError

            raise ConfigurationError("a Gemini batch is for one model; split the "
                                     f"requests by model ({', '.join(sorted(models))})")
        model = models.pop().removeprefix("models/")
        body = {"batch": {"display_name": "agent-harness", "input_config": {"requests": {
            "requests": [{"request": self._payload(req), "metadata": {"key": key}}
                         for key, req in requests]}}}}
        raw = await self._post(f"/models/{model}:batchGenerateContent", body)
        return str(raw.get("name", "")).removeprefix("batches/")

    async def batch_status(self, batch_id: str) -> BatchStatus:
        self._direct()
        raw = await self._get(f"/batches/{batch_id}")
        stats = (raw.get("metadata") or {}).get("batchStats") or raw.get("batchStats") or {}
        return BatchStatus(id=batch_id, provider=self.name, state=self._batch_state(raw),
                           counts={k: int(v) for k, v in stats.items()
                                   if str(v).isdigit()}, raw=raw)

    async def batch_cancel(self, batch_id: str) -> BatchStatus:
        self._direct()
        await self._post(f"/batches/{batch_id}:cancel", {})
        return await self.batch_status(batch_id)

    async def batch_results(self, batch_id: str) -> dict[str, ModelResponse | ProviderError]:
        status = await self.batch_status(batch_id)
        raw = status.raw
        holder = (raw.get("response") or {}).get("inlinedResponses") or \
            ((raw.get("metadata") or {}).get("output") or {}).get("inlinedResponses") or {}
        rows = holder.get("inlinedResponses") if isinstance(holder, dict) else holder
        model = str((raw.get("metadata") or {}).get("model") or "").removeprefix("models/")
        out: dict[str, ModelResponse | ProviderError] = {}
        for n, row in enumerate(rows or []):
            key = str((row.get("metadata") or {}).get("key") or n)
            if row.get("error"):
                out[key] = self._body_error(row["error"])
                continue
            try:
                out[key] = self._batched(self._decode(
                    row.get("response") or {}, CompletionRequest(model=model)))
            except ProviderError as exc:
                out[key] = exc
        return out

    async def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        name = (model or self.embedding_model).removeprefix("models/")
        payload = {"requests": [
            {"model": f"models/{name}", "content": {"parts": [{"text": t}]}} for t in texts
        ]}
        raw = await self._post(f"/models/{name}:batchEmbedContents", payload)
        return [e.get("values", []) for e in raw.get("embeddings") or []]

    async def list_models(self) -> list[str]:
        models: list[str] = []
        params: dict[str, str] = {"pageSize": "1000"}
        while True:
            raw = await self._get("/models", params=params)
            models.extend(m["name"].removeprefix("models/")
                          for m in raw.get("models") or [] if m.get("name"))
            token = raw.get("nextPageToken")
            if not token:
                return models
            params = {"pageSize": "1000", "pageToken": token}
