"""Provider interface. A provider runs one agent invocation to completion.

Adding a new model vendor (OpenAI, Gemini, a raw API client, ...) means writing
one class with a `run` coroutine and registering it in `providers/__init__.py`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from ..config import Agent

OutcomeKind = Literal["done", "limit", "context", "error"]  # context: the conversation outgrew the model


@dataclass
class AgentSpec:
    """Everything a provider needs to start one agent invocation."""

    name: str
    agent: Agent
    system_prompt: str
    workdir: Path
    skill_dirs: list[Path] = field(default_factory=list)
    plugin_dir: Path | None = None  # generated folder that exposes skill_dirs to the agent
    mcp_server: dict | None = None  # Hadley's MCP server (delegate / plan tools), when the agent has any
    mcp_tools: list[str] = field(default_factory=list)  # names of the Hadley tools the agent may use
    mcp_servers: dict[str, dict] = field(default_factory=dict)  # the agent's own MCP servers (launch configs)
    inherit_mcp: bool = False  # also load the user's own MCP servers and connectors
    protected_dirs: list[Path] = field(default_factory=list)  # file tools are denied here (.hadley/)
    env: dict[str, str] = field(default_factory=dict)
    # shell command Claude Code runs after each tool call to hand the agent the user's messages
    inbox_command: str | None = None
    unset_env: list[str] = field(default_factory=list)  # hidden from the agent (e.g. an API key on a subscription)


@dataclass
class Outcome:
    kind: OutcomeKind
    session_id: str | None = None
    result: str | None = None
    error: str | None = None
    reset_at: float | None = None  # unix time the usage window reopens (kind == "limit")
    cost_usd: float = 0.0


EventSink = Callable[[str, str], Awaitable[None] | None]  # (kind, text)


class Provider(Protocol):
    name: str

    async def run(
        self, spec: AgentSpec, prompt: str, *, session_id: str | None, resume: bool, emit: EventSink
    ) -> Outcome:
        """Run until the agent finishes, fails or hits a usage limit.

        `session_id` names the conversation; with `resume=True` it continues an
        existing one. Cancelling the coroutine must stop the underlying process.
        """
        ...

    def check(self) -> tuple[bool, str]:
        """Is this provider usable on this machine? Returns (ok, message)."""
        ...
