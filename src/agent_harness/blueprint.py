"""Declare a whole agent tree in one file, then build it.

    # agents.yaml
    version: v2
    defaults:
      model: claude-opus-5
      memory: true

    prompts:
      house_style: Answer in plain sentences. Cite the order.

    subagents:
      researcher:
        description: Finds things out, read-only.
        instructions: Cite every claim.
        tools: [lookup]
        tier: fast
        budget: {max_input_tokens: 10000, max_output_tokens: 2000}
        guardrails: {require_citation: true}

    agents:
      support:
        mode: chat
        instructions: "{house_style}"
        tools: [order_status, lookup]
        subagents: [researcher]
        handoffs: [billing]
        guardrails: strict
        versions:
          v1: {instructions: Answer order questions., tools: [order_status]}
          v2: {instructions: "{house_style}"}
      billing:
        description: Refunds and invoices.
        tools: [lookup]
        handoffs: [support]

    guardrails:
      strict:
        require_tools: [order_status]
        no_placeholders: true

```python
blueprint = Blueprint.from_file("agents.yaml")
agent = blueprint.build("support", tools=[order_status, lookup])
```

Tools cannot come from a file — they are code. Either hand them in, or let the
file name them as import paths (`myapp.tools:order_status`) and they are
imported. Everything else — prompts, sub-agents, handoffs, budgets, guardrails,
versions — is declaration, and belongs in the file where it can be reviewed and
diffed.
"""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from .errors import ConfigurationError
from .runtime.budget import Budget
from .subagents import SubAgentSpec
from .tools import Tool, ToolRegistry
from .versioning import AgentVersion

__all__ = ["Blueprint", "AgentEntry"]


class AgentEntry(BaseModel):
    """One agent, as declared in the file."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    instructions: str = ""
    description: str = ""
    model: str | None = None
    mode: str | dict[str, Any] | None = None
    depth: str | None = None
    tier: str | None = None
    effort: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    thinking: bool | None = None
    thinking_budget: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    max_steps: int | None = None
    tools: list[str] | None = None
    skills: str | list[str] | None = None
    subagents: list[str] = Field(default_factory=list)
    #: Other agents in this file it may hand the conversation to: a name, or
    #: {agent: billing, history: text, sticky: false, description: ...}.
    handoffs: list[str | dict[str, Any]] = Field(default_factory=list)
    memory: bool | None = None
    trace: dict[str, Any] | str | None = None
    budget: dict[str, Any] | Budget | None = None
    guardrails: str | dict[str, Any] | None = None
    identity: dict[str, Any] | None = None
    runtime_agents: bool | str | None = None
    max_runtime_agents: int | None = None
    compact_at: int | float | None = None
    #: true for a folder; a sandbox by name or URL ("docker", "e2b://template");
    #: or a mapping — {sandbox: daytona, image: python:3.12-slim}.
    workspace: bool | str | dict[str, Any] | None = None
    allow_shell: bool | None = None
    output_schema: dict[str, Any] | None = None
    version: str | None = None
    versions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: An agent served somewhere else over A2A, instead of one built here: its
    #: URL, or {url: ..., token_env: PRICING_TOKEN, timeout: 120}.
    a2a: str | dict[str, Any] | None = None
    #: The environment variable holding this agent's own API key, for when it
    #: is served over MCP (`Blueprint.mcp_server`).
    mcp_key_env: str | None = None


class Blueprint(BaseModel):
    """A file's worth of declarations, and the agents it can build."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    version: str = "v1"
    defaults: dict[str, Any] = Field(default_factory=dict)
    prompts: dict[str, str] = Field(default_factory=dict)
    guardrails: dict[str, dict[str, Any]] = Field(default_factory=dict)
    subagents: dict[str, SubAgentSpec] = Field(default_factory=dict)
    agents: dict[str, AgentEntry] = Field(default_factory=dict)
    memory: str | dict[str, Any] | None = None
    #: Where chats are kept: a URL, or {url: ..., table: ...}.
    sessions: str | dict[str, Any] | None = None
    #: Declared workflows over these agents, by name. See `agent_harness.workflow`.
    workflows: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: APIs whose operations become tools, by name: an OpenAPI file or URL, or
    #: {spec: ..., base_url: ..., token_env: SHOP_TOKEN, include: [...], writes: ask}.
    openapi: dict[str, Any] = Field(default_factory=dict)
    _apis: list[Any] | None = PrivateAttr(default=None)
    path: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _name_from_key(cls, data: Any) -> Any:
        """In a file the name is the mapping key, so fill it in before parsing."""
        if not isinstance(data, dict):
            return data
        subagents = data.get("subagents")
        if isinstance(subagents, dict):
            data = {**data, "subagents": {
                key: ({"name": key, **spec} if isinstance(spec, dict) and
                      "name" not in spec else spec)
                for key, spec in subagents.items()
            }}
        return data

    # ---- loading -----------------------------------------------------------
    @classmethod
    def from_file(cls, path: str | Path) -> Blueprint:
        """Load a `.yaml`, `.yml` or `.json` file."""
        file = Path(path)
        if not file.is_file():
            raise ConfigurationError(f"no blueprint at {file}")
        return cls.from_text(file.read_text(encoding="utf-8"),
                             fmt=file.suffix.lstrip("."), path=str(file))

    @classmethod
    def from_text(cls, text: str, *, fmt: str = "yaml",
                  path: str | None = None) -> Blueprint:
        if fmt in {"json"}:
            data = json.loads(text)
        else:
            import yaml

            data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ConfigurationError("a blueprint must be a mapping at the top level")
        return cls(**data, path=path)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Blueprint:
        return cls(**data)

    def save(self, path: str | Path) -> Path:
        """Write it back out, in whichever format the extension asks for."""
        file = Path(path)
        blob = self.model_dump(mode="json", exclude_none=True, exclude={"path"})
        if file.suffix == ".json":
            file.write_text(json.dumps(blob, indent=2), encoding="utf-8")
        else:
            import yaml

            file.write_text(yaml.safe_dump(blob, sort_keys=False), encoding="utf-8")
        return file

    # ---- resolving ----------------------------------------------------------
    def render(self, text: str) -> str:
        """Substitute `{prompt_name}` references from the prompts section."""
        if not text or "{" not in text:
            return text
        from .prompts import Prompt

        try:
            return Prompt("_inline", text).render(**self.prompts)
        except ValueError:
            # Braces that are not placeholders — a JSON example in an agent's
            # instructions, say. Fill in the prompts by name; leave the rest.
            if not self.prompts:
                return text
            names = "|".join(re.escape(name) for name in self.prompts)
            return re.sub(r"\{(" + names + r")\}",
                          lambda m: self.prompts[m.group(1)], text)

    def api_toolkits(self) -> list[Any]:
        """The toolkits the `openapi:` section declares. Read once."""
        if self._apis is None:
            from .toolkits.openapi import toolkits_from_config

            base = Path(self.path).parent if self.path else None
            self._apis = toolkits_from_config(self.openapi, base)
        return self._apis

    def _registry(self, tools: Any) -> ToolRegistry:
        """The tools you passed, and the ones the file's APIs provide."""
        registry = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
        if not self.openapi:
            return registry
        return ToolRegistry([*registry, *(t for kit in self.api_toolkits() for t in kit)])

    def _guardrails(self, value: str | dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, dict):
            return _import_guards(value)
        if value not in self.guardrails:
            raise ConfigurationError(
                f"guardrails {value!r} are not defined; known: "
                f"{', '.join(sorted(self.guardrails)) or 'none'}")
        return _import_guards(self.guardrails[value])

    def _tools(self, wanted: list[str] | None,
               registry: ToolRegistry) -> list[Tool]:
        """Named tools, from the registry you passed or imported by path."""
        if wanted is None:
            return list(registry)
        out: list[Tool] = []
        missing: list[str] = []
        for name in wanted:
            if name in registry:
                out.append(registry.get(name))
            elif ":" in name or "." in name:
                out.append(_import_tool(name))
            else:
                missing.append(name)
        if missing:
            known = ", ".join(registry.names) or "none"
            raise ConfigurationError(
                f"the blueprint asks for tools that were not supplied: "
                f"{', '.join(missing)}. Pass them to build(tools=[...]), or give "
                f"an import path like 'myapp.tools:{missing[0]}'. Available: {known}")
        return out

    def _subagent(self, name: str) -> SubAgentSpec:
        if name not in self.subagents:
            raise ConfigurationError(
                f"sub-agent {name!r} is not declared; known: "
                f"{', '.join(sorted(self.subagents)) or 'none'}")
        spec = self.subagents[name].model_copy(deep=True)
        spec.instructions = self.render(spec.instructions)
        return spec

    # ---- building ------------------------------------------------------------
    def build(self, name: str, *, tools: Any = (), harness: Any = None,
              **overrides: Any) -> Any:
        """Build one declared agent — and, with it, every agent it can hand the
        conversation to, on the same harness."""
        return self._build(name, {}, tools=tools, harness=harness, **overrides)

    def _build(self, name: str, built: dict[str, Any], *, tools: Any = (),
               harness: Any = None, **overrides: Any) -> Any:
        from .agent import Agent
        from .handoff import Handoff

        if name in built:
            return built[name]

        if name not in self.agents:
            raise ConfigurationError(
                f"no agent {name!r} in this blueprint; declared: "
                f"{', '.join(sorted(self.agents)) or 'none'}")
        entry = self.agents[name]
        if entry.a2a is not None:
            built[name] = self._remote(name, entry, harness)
            return built[name]
        registry = self._registry(tools)

        kwargs: dict[str, Any] = {
            "instructions": self.render(entry.instructions),
            "description": entry.description,
            "tools": self._tools(entry.tools, registry),
            "subagents": [self._subagent(n) for n in entry.subagents],
        }
        for field in ("model", "mode", "depth", "tier", "effort", "temperature",
                      "max_tokens",
                      "thinking", "thinking_budget", "top_p", "top_k", "min_p",
                      "frequency_penalty", "presence_penalty", "repetition_penalty",
                      "seed", "max_steps", "runtime_agents", "max_runtime_agents",
                      "compact_at", "trace", "skills", "allow_shell", "identity"):
            value = getattr(entry, field)
            if value is not None:
                kwargs[field] = value
        if entry.memory is not None:
            kwargs["memory"] = entry.memory
        if entry.workspace is not None:
            kwargs["workspace"] = entry.workspace
        if entry.budget is not None:
            kwargs["budget"] = (entry.budget if isinstance(entry.budget, Budget)
                                else Budget(**entry.budget))
        rails = self._guardrails(entry.guardrails)
        if rails is not None:
            kwargs["guardrails"] = rails
        if entry.output_schema:
            from .subagents.builder import _model_from_schema

            kwargs["output_type"] = _model_from_schema(name, entry.output_schema)

        if entry.versions:
            kwargs["versions"] = {
                key: self._version(spec) for key, spec in entry.versions.items()
            }
            kwargs["version"] = entry.version or self.version

        # Defaults apply where neither the agent nor the caller said otherwise.
        for key, value in self.defaults.items():
            kwargs.setdefault(key, value)
        kwargs.update(overrides)
        if harness is not None:
            kwargs["harness"] = harness
        agent = built[name] = Agent(name, **kwargs)

        # Introduced after it is built, so two agents may hand off to each
        # other. What was said about this agent alone is not said of them —
        # only where they run and what they call.
        common = {key: overrides[key] for key in ("provider",) if key in overrides}
        for item in entry.handoffs:
            options = {"agent": item} if isinstance(item, str) else dict(item)
            target = options.pop("agent", None)
            if not target:
                raise ConfigurationError(
                    f"{name}: a handoff needs an `agent` — got {item!r}")
            if target not in self.agents:
                raise ConfigurationError(
                    f"{name} hands off to {target!r}, which is not an agent in this "
                    f"blueprint; declared: {', '.join(sorted(self.agents)) or 'none'}")
            agent.add_handoff(Handoff(
                self._build(target, built, tools=tools, harness=agent.harness,
                            **common), **options))
        return agent

    @staticmethod
    def _remote(name: str, entry: AgentEntry, harness: Any) -> Any:
        """An agent declared by where it is served, not by how it is built."""
        import os

        from .a2a import RemoteAgent

        options = {"url": entry.a2a} if isinstance(entry.a2a, str) else dict(entry.a2a)
        url = options.pop("url", None)
        if not url:
            raise ConfigurationError(f"{name}: `a2a` needs a `url`")
        # A secret is named, never written in the file.
        variable = options.pop("token_env", None)
        if variable:
            options["token"] = os.environ.get(variable)
            if not options["token"]:
                raise ConfigurationError(
                    f"{name}: the environment variable {variable} is not set")
        return RemoteAgent(url, name=name, description=entry.description,
                           harness=harness, identity=entry.identity, **options)

    def _version(self, spec: dict[str, Any]) -> AgentVersion:
        version = AgentVersion.of(dict(spec))
        if version.instructions:
            version.instructions = self.render(version.instructions)
        if version.subagents:
            version.subagents = [
                self._subagent(s) if isinstance(s, str) else s
                for s in version.subagents
            ]
        return version

    def build_all(self, *, tools: Any = (), harness: Any = None,
                  **overrides: Any) -> dict[str, Any]:
        """Every declared agent, sharing one harness."""
        from .harness import Harness

        shared = harness if harness is not None else Harness()
        built: dict[str, Any] = {}
        return {name: self._build(name, built, tools=tools, harness=shared,
                                  **overrides)
                for name in self.agents}

    def workflow(self, name: str, *, tools: Any = (), harness: Any = None,
                 agents: Any = None) -> Any:
        """Build one declared workflow, and the agents its steps name."""
        from .workflow import Workflow

        if name not in self.workflows:
            raise ConfigurationError(
                f"no workflow {name!r} in this blueprint; declared: "
                f"{', '.join(sorted(self.workflows)) or 'none'}")
        return Workflow({"name": name, **self.workflows[name]}, agents=agents,
                        tools=self._registry(tools), harness=harness, blueprint=self)

    def mcp_server(self, names: Any = None, *, tools: Any = (), harness: Any = None,
                   **options: Any) -> Any:
        """Serve this file's agents over MCP, each behind the key it names.

            agents:
              billing: {instructions: ..., mcp_key_env: BILLING_MCP_KEY}
              orders:  {instructions: ..., mcp_key_env: ORDERS_MCP_KEY}

        `names` chooses which agents; left out, every agent that names a key —
        or all of them, if you pass `api_key=` for a key that opens every one.
        """
        import os

        from .harness import Harness
        from .mcp import MCPAgentServer

        keyed = [n for n, entry in self.agents.items() if entry.mcp_key_env]
        chosen = list(names) if names is not None else (
            list(self.agents) if options.get("api_key") or options.get("auth")
            or not keyed else keyed)
        shared = harness if harness is not None else Harness()
        built: dict[str, Any] = {}
        api_keys: dict[str, Any] = dict(options.pop("api_keys", None) or {})
        for name in chosen:
            if name not in self.agents:
                raise ConfigurationError(
                    f"no agent {name!r} in this blueprint; declared: "
                    f"{', '.join(sorted(self.agents)) or 'none'}")
            variable = self.agents[name].mcp_key_env
            if variable and name not in api_keys:
                secret = os.environ.get(variable)
                if not secret:
                    raise ConfigurationError(
                        f"{name}: the environment variable {variable} is not set")
                api_keys[name] = secret
        served = {name: self._build(name, built, tools=tools, harness=shared)
                  for name in chosen}
        return MCPAgentServer(served, api_keys=api_keys or None, **options)

    def memory_store(self) -> Any:
        """The store the file declares, if it declares one."""
        if self.memory is None:
            return None
        from .memory import memory_provider

        if isinstance(self.memory, str):
            return memory_provider(self.memory)
        options = dict(self.memory)
        url = options.pop("url", None)
        if not url:
            raise ConfigurationError("a memory section needs a `url`")
        return memory_provider(url, **options)

    def session_store(self) -> Any:
        """The session store the file declares, if it declares one."""
        if self.sessions is None:
            return None
        from .sessions import session_provider

        if isinstance(self.sessions, str):
            return session_provider(self.sessions)
        options = dict(self.sessions)
        url = options.pop("url", None)
        if not url:
            raise ConfigurationError("a sessions section needs a `url`")
        return session_provider(url, **options)

    @property
    def names(self) -> list[str]:
        return sorted(self.agents)


def _import_tool(path: str) -> Tool:
    """Import a tool named as `package.module:name` or `package.module.name`."""
    found = _import(path)
    return found if isinstance(found, Tool) else Tool(found)


def _import_guards(rails: dict[str, Any]) -> dict[str, Any]:
    """`input` and `output` functions given as import paths, imported, and guard
    services given by url. Plain names are left for `AgentGuardrails`, which knows
    the registered ones."""
    from .guardrails.remote import guard_from_config

    def one(item: Any) -> Any:
        if isinstance(item, dict) or (
                isinstance(item, str) and item.startswith(("http://", "https://"))):
            return guard_from_config(item)
        return _import(item) if isinstance(item, str) and ":" in item else item

    out = dict(rails)
    for place in ("input", "output"):
        if place in out:
            items = out[place] or []
            out[place] = [one(i) for i in (
                [items] if isinstance(items, (str, dict)) else items)]
    return out


def _import(path: str) -> Any:
    module_name, _, attribute = path.partition(":")
    if not attribute:
        module_name, _, attribute = path.rpartition(".")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigurationError(f"cannot import {path!r}: {exc}") from exc
    found = getattr(module, attribute, None)
    if found is None:
        raise ConfigurationError(f"{module_name} has no {attribute!r}")
    return found
