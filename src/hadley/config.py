"""The project file (hadley.yaml): schema, loading and validation.

The project file is the portable definition of an agent tree. Send it (plus any
skill folders it references) to someone else and they get the exact same tree.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 1
HADLEY_DIR = ".hadley"  # everything Hadley keeps in a project lives in this folder
DEFAULT_FILENAME = "hadley.yaml"  # inside HADLEY_DIR

Effort = Literal["low", "medium", "high", "xhigh", "max"]
# How agents sign in. subscription: your Claude login (any API key in the environment is hidden
# from them, so nothing is billed by accident). api_key: ANTHROPIC_API_KEY, paid per use.
Auth = Literal["subscription", "api_key"]
AUTH_CHOICES: tuple[str, ...] = ("subscription", "api_key")
PermissionMode = Literal["acceptEdits", "auto", "bypassPermissions", "manual", "dontAsk", "plan"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Skill(_Strict):
    """A skill folder (containing SKILL.md) made available to an agent."""

    path: str
    purpose: str | None = None


# Default display names, given in file order to agents without an alias.
# The androids of the Alien films in release order; the root agent is Mother.
ANDROID_NAMES = [
    "Ash",  # Alien (1979)
    "Bishop",  # Aliens (1986)
    "Call",  # Alien Resurrection (1997)
    "David",  # Prometheus (2012)
    "Walter",  # Alien: Covenant (2017)
    "Andy",  # Alien: Romulus (2024)
    "Rook",  # Alien: Romulus (2024)
]
ROOT_ALIAS = "Mother"


class McpServer(_Strict):
    """An MCP server agents can use. `${VAR}` in any value is read from the environment."""

    type: Literal["stdio", "http", "sse"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self):
        if self.type == "stdio" and not self.command:
            raise ValueError("a stdio MCP server needs `command`")
        if self.type in ("http", "sse") and not self.url:
            raise ValueError(f"an {self.type} MCP server needs `url`")
        return self


RESERVED_MCP_NAMES = {"hadley"}
HADLEY_COMMAND = "hadley"  # `command: hadley` in mcp_servers runs Hadley's own servers (openai-mcp)
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MissingEnv(ValueError):
    pass


def mcp_launch_config(name: str, server: McpServer, environ: Mapping[str, str]) -> dict:
    """The server as a Claude Code MCP config entry, with ${VAR} filled in from `environ`."""
    missing: list[str] = []

    def fill(value: str) -> str:
        def sub(m):
            if m.group(1) not in environ:
                missing.append(m.group(1))
                return ""
            return environ[m.group(1)]

        return _VAR_RE.sub(sub, value)

    if server.type == "stdio":
        command, args = fill(server.command or ""), [fill(a) for a in server.args]
        if command == HADLEY_COMMAND:  # Hadley's own servers: run with this Python, PATH or not
            command, args = sys.executable, ["-m", "hadley", *args]
        out = {
            "type": "stdio",
            "command": command,
            "args": args,
            "env": {k: fill(v) for k, v in server.env.items()},
        }
    else:
        out = {
            "type": server.type,
            "url": fill(server.url or ""),
            "headers": {k: fill(v) for k, v in server.headers.items()},
        }
    if missing:
        names = ", ".join(sorted(set(missing)))
        raise MissingEnv(f"MCP server '{name}' needs environment variable(s) {names}, which are not set")
    return out


class Agent(_Strict):
    purpose: str = Field(description="What this agent is for. Shown to the agent and to its callers.")
    alias: str | None = Field(
        default=None, description="Display name. Default: Mother for the root, then Ash, Bishop, Call, ..."
    )
    instructions: str | None = Field(
        default=None, description="Extra instructions appended to the agent's system prompt."
    )
    provider: str = "claude-code"
    auth: Auth | None = Field(
        default=None,
        description="subscription (your Claude login) or api_key (ANTHROPIC_API_KEY, paid per use). "
        "Unset: the user's own setting (`hadley auth`).",
    )
    model: str | None = Field(default=None, description="Model alias or full id, e.g. opus, sonnet.")
    effort: Effort | None = None
    context_window: Literal["auto"] | int | None = Field(
        default=None,
        description="Auto-compact window: 'auto' or a token count (>= 100000).",
    )
    skills: list[str | Skill] = Field(default_factory=list)
    can_call: list[str] = Field(default_factory=list, description="Agents this agent may delegate to.")
    mcp: list[str] = Field(default_factory=list, description="MCP servers (from mcp_servers) this agent gets.")
    inherit_mcp: bool = Field(
        default=False,
        description="Also load your own Claude Code MCP servers and claude.ai connectors.",
    )
    permission_mode: PermissionMode | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    disallowed_tools: list[str] = Field(default_factory=list)

    @field_validator("context_window")
    @classmethod
    def _check_window(cls, v):
        if isinstance(v, int) and v < 100_000:
            raise ValueError("context_window must be 'auto' or at least 100000 tokens")
        return v

    @field_validator("skills")
    @classmethod
    def _normalize_skills(cls, v):
        return [Skill(path=s) if isinstance(s, str) else s for s in v]


class Limits(_Strict):
    max_depth: int = Field(default=4, ge=1, description="Max delegation depth below Mother.")
    max_jobs: int = Field(default=100, ge=1, description="Max agent invocations per run.")
    retries: int = Field(default=2, ge=0, description="Retries for a failed agent invocation.")
    max_report_chars: int = Field(
        default=6000,
        ge=500,
        description="Reports longer than this are cut before they reach the calling agent.",
    )
    on_usage_limit: Literal["pause", "fail"] = "pause"
    limit_retry_minutes: int = Field(default=15, ge=1, description="Wait time when a limit hit carries no reset time.")


class Project(_Strict):
    version: int = SCHEMA_VERSION
    name: str
    description: str | None = None
    goal: str | None = Field(default=None, description="The task handed to Mother (the root agent).")
    workdir: str = Field(
        default=".", description="Where agents work, relative to the project folder (the one holding .hadley/)."
    )
    interactive: bool = Field(
        default=True, description="Mother may pause the run to ask you a question when she is unsure."
    )
    plan_approval: bool = Field(
        default=False, description="Pause after Mother writes her plan until the user approves it."
    )
    root: str = Field(default="mother", description="The agent that receives the goal.")
    defaults: dict = Field(default_factory=dict, description="Default values applied to every agent.")
    limits: Limits = Field(default_factory=Limits)
    mcp_servers: dict[str, McpServer] = Field(default_factory=dict)
    agents: dict[str, Agent]

    @model_validator(mode="before")
    @classmethod
    def _apply_defaults(cls, data):
        if isinstance(data, dict) and isinstance(data.get("agents"), dict):
            defaults = data.get("defaults") or {}
            merged = {}
            for name, agent in data["agents"].items():
                agent = agent or {}
                merged[name] = {**defaults, **agent} if isinstance(agent, dict) else agent
            data = {**data, "agents": merged}
        return data

    @model_validator(mode="after")
    def _check_graph(self):
        for server in self.mcp_servers:
            if server in RESERVED_MCP_NAMES:
                raise ValueError(f"MCP server name '{server}' is reserved for Hadley")
        if self.version != SCHEMA_VERSION:
            raise ValueError(f"unsupported project version {self.version} (expected {SCHEMA_VERSION})")
        if self.root not in self.agents:
            raise ValueError(f"root agent '{self.root}' is not defined under agents")
        for name, agent in self.agents.items():
            if not name.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"agent name '{name}' may only contain letters, digits, - and _")
            for server in agent.mcp:
                if server not in self.mcp_servers:
                    raise ValueError(f"agent '{name}' uses MCP server '{server}', which is not under mcp_servers")
            for callee in agent.can_call:
                if callee not in self.agents:
                    raise ValueError(f"agent '{name}' can_call unknown agent '{callee}'")
                if callee == name:
                    raise ValueError(f"agent '{name}' cannot call itself")
        self._assign_aliases()
        return self

    def _assign_aliases(self) -> None:
        ids = {n.lower(): n for n in self.agents}
        seen: dict[str, str] = {}
        for name, a in self.agents.items():
            if a.alias is not None:
                a.alias = a.alias.strip()
                if not a.alias:
                    raise ValueError(f"agent '{name}': alias may not be empty")
                key = a.alias.lower()
                if key in seen:
                    raise ValueError(f"alias '{a.alias}' is used by both '{seen[key]}' and '{name}'")
                if key in ids and ids[key] != name:
                    raise ValueError(f"agent '{name}': alias '{a.alias}' is already the id of another agent")
                seen[key] = name

        def take(candidates):
            for c in candidates:
                if c.lower() not in seen and (c.lower() not in ids):
                    return c
            return None

        def pool():
            yield from ANDROID_NAMES
            n = 2
            while True:
                for base in ANDROID_NAMES:
                    yield f"{base}-{n}"
                n += 1

        order = [self.root] + [n for n in self.agents if n != self.root]
        for name in order:
            a = self.agents[name]
            if a.alias is not None:
                continue
            if name == self.root and ROOT_ALIAS.lower() not in seen and ids.get(ROOT_ALIAS.lower(), name) == name:
                a.alias = ROOT_ALIAS
            else:
                a.alias = take(pool())
            seen[a.alias.lower()] = name

    def label(self, name: str) -> str:
        """Human label for an agent: 'Bishop (coder)', or just 'Mother' when alias and id match."""
        a = self.agents.get(name)
        if a is None or not a.alias:
            return name
        return a.alias if a.alias.lower() == name.lower() else f"{a.alias} ({name})"

    def alias(self, name: str) -> str:
        a = self.agents.get(name)
        return a.alias if a and a.alias else name

    def resolve(self, name_or_alias: str) -> str | None:
        """Agent id for an id or an alias (case-insensitive)."""
        key = name_or_alias.strip().lower()
        for name, a in self.agents.items():
            if name.lower() == key or (a.alias and a.alias.lower() == key):
                return name
        return None

    # ---- helpers -------------------------------------------------------

    def reachable(self) -> set[str]:
        seen: set[str] = set()
        stack = [self.root]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(self.agents[cur].can_call)
        return seen

    @property
    def has_team(self) -> bool:
        """Mother needs a team to do the work (she plans alone, but never works alone)."""
        return bool(self.agents[self.root].can_call)

    def warnings(self) -> list[str]:
        out = []
        if not self.has_team:
            out.append("Mother has no team yet: you choose it after her plan (in `hadley run`)")
        unreachable = set(self.agents) - self.reachable()
        for name in sorted(unreachable):
            out.append(f"agent '{name}' is not reachable from root '{self.root}'")
        if self._has_cycle():
            out.append("the call graph has a cycle; limits.max_depth bounds it")
        return out

    def _has_cycle(self) -> bool:
        state: dict[str, int] = {}

        def visit(n: str) -> bool:
            state[n] = 1
            for c in self.agents[n].can_call:
                if state.get(c) == 1 or (c not in state and visit(c)):
                    return True
            state[n] = 2
            return False

        return any(visit(n) for n in self.agents if n not in state)

    def tree_lines(self) -> list[str]:
        """ASCII rendering of the call graph starting at the root."""
        lines: list[str] = []
        shown: set[str] = set()

        def walk(name: str, prefix: str, last: bool, path: tuple[str, ...], top: bool) -> None:
            a = self.agents[name]
            if name in shown:  # an agent several others can call: describe it once
                label = f"{self.label(name)} (see above)"
            else:
                meta = ", ".join(x for x in [a.model, a.effort] if x)
                if a.mcp:
                    meta = ", ".join(x for x in [meta, "mcp: " + " ".join(a.mcp)] if x)
                purpose = " ".join(a.purpose.split())
                purpose = purpose if len(purpose) <= 110 else purpose[:109] + "…"
                label = self.label(name) + (f" [{meta}]" if meta else "") + f" - {purpose}"
            if top:
                lines.append(label)
            else:
                lines.append(prefix + ("└── " if last else "├── ") + label)
            if name in path or name in shown:
                return
            shown.add(name)
            kids = a.can_call
            child_prefix = prefix if top else prefix + ("    " if last else "│   ")
            for i, k in enumerate(kids):
                if k in path or k == name:
                    lines.append(child_prefix + ("└── " if i == len(kids) - 1 else "├── ") + f"{self.label(k)} (cycle)")
                    continue
                walk(k, child_prefix, i == len(kids) - 1, path + (name,), False)

        walk(self.root, "", True, (), True)
        return lines


class LoadedProject(BaseModel):
    """A validated project plus where it came from.

    Layout:  <project>/.hadley/hadley.yaml   (skills and paths in it are relative to .hadley/)
             <project>/                       (default workdir)
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    project: Project
    path: Path  # the hadley.yaml file

    @property
    def hadley_dir(self) -> Path:
        return self.path.parent

    @property
    def project_dir(self) -> Path:
        return self.hadley_dir.parent

    @property
    def workdir(self) -> Path:
        return (self.project_dir / self.project.workdir).resolve()

    def skill_dir(self, skill: Skill) -> Path:
        return (self.hadley_dir / skill.path).resolve()


def find_project_file(path: str | Path | None) -> Path:
    """Locate .hadley/hadley.yaml.

    With no path, look in the current folder and its parents (like git). A folder
    argument means that project folder; a file argument is used as is.
    """
    if path:
        p = Path(path).expanduser()
        if p.is_file():
            return p.resolve()
        f = p / HADLEY_DIR / DEFAULT_FILENAME
        if f.is_file():
            return f.resolve()
        if p.name == HADLEY_DIR and (p / DEFAULT_FILENAME).is_file():
            return (p / DEFAULT_FILENAME).resolve()
        raise FileNotFoundError(f"no Hadley project in {p} (run `hadley init` there to create one)")
    here = Path.cwd().resolve()
    for d in (here, *here.parents):
        f = d / HADLEY_DIR / DEFAULT_FILENAME
        if f.is_file():
            return f
    raise FileNotFoundError("no Hadley project here or in any parent folder (run `hadley init` to create one)")


def parse_project(data: dict) -> Project:
    return Project.model_validate(data)


def load_project(path: str | Path | None = None) -> LoadedProject:
    file = find_project_file(path)
    with file.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{file}: top level must be a mapping")
    lp = LoadedProject(project=parse_project(data), path=file)
    for name, agent in lp.project.agents.items():
        for skill in agent.skills:
            d = lp.skill_dir(skill)
            if not (d / "SKILL.md").is_file():
                raise ValueError(f"agent '{name}': skill folder {d} has no SKILL.md")
    return lp


GOAL_PLACEHOLDER = "Describe what you want done."

_HEADER = (
    """\
# Hadley project file. Share the .hadley/ folder (this file plus any skill
# folders) and anyone gets the exact same agent tree.
version: 1
name: {name}
description: A short description of the project.

# The task you hand to Mother. Override with `hadley run --goal "..."`.
goal: |
  """
    + GOAL_PLACEHOLDER
    + """

workdir: .             # where agents work: the project folder (the one holding .hadley/)
plan_approval: false   # true: pause after Mother writes her plan until you approve it
interactive: true      # Mother may pause the run to ask you a question (false: she decides alone)
root: mother           # Mother: the agent that receives the task

defaults:
  provider: claude-code
  # How agents sign in is your own setting (`hadley auth`), not this file's: whoever
  # runs the project pays. Uncomment to make this project always use one way:
  # subscription (your Claude login) or api_key (paid per use; the key is never stored here).
  # auth: api_key
  # Unattended agents cannot answer permission prompts. bypassPermissions lets
  # them run any command as your user: run Hadley in a VM/container you trust.
  permission_mode: bypassPermissions

limits:
  max_depth: 4
  max_jobs: 100
  retries: 2
  on_usage_limit: pause   # pause until the usage window resets, or: fail

# MCP servers the agents can use. Each agent lists the ones it gets under `mcp:`.
# Agents get only those (plus Hadley's own tools), not your personal Claude Code
# servers and connectors, unless the agent sets `inherit_mcp: true`.
# ${{VAR}} values are read from the environment (or from Hadley's env file).
# mcp_servers:
#   playwright:
#     command: npx
#     args: ["@playwright/mcp@latest"]
"""
)


def fill_template(
    text: str, *, goal: str | None = None, plan_approval: bool | None = None, auth: str | None = None
) -> str:
    """Put the goal, the plan_approval choice and a sign-in override into a project file made from a
    template. Without `auth`, the project uses each user's own setting."""
    if auth is not None:
        if auth not in AUTH_CHOICES:
            raise ValueError(f"auth must be one of: {', '.join(AUTH_CHOICES)}")
        text = text.replace("  # auth: api_key\n", f"  auth: {auth}\n", 1)
    if goal and goal.strip():
        block = "\n".join(("  " + line) if line.strip() else "" for line in goal.strip().splitlines())
        marker = "goal: |\n  " + GOAL_PLACEHOLDER
        if marker not in text:
            raise ValueError("the project file has no goal placeholder")
        text = text.replace(marker, "goal: |\n" + block, 1)
    if plan_approval is not None:
        text = text.replace("plan_approval: false", f"plan_approval: {str(plan_approval).lower()}", 1)
    return text


TEMPLATES = {
    # Just Mother: research, analysis, writing, coding, whatever the goal needs.
    # A software team: Mother plans and delegates, specialists build, test and review.
    "coding": _HEADER
    + """
agents:
  mother:
    purpose: Plan the work, split it into tasks, delegate, check results, and report.
    instructions: |
      Break the goal into small, verifiable tasks and hand each one to the right agent.
      Review what comes back before moving on.
    model: opus
    effort: high
    can_call: [coder, reviewer, tester]

  coder:
    purpose: Implement one clearly scoped task in the project.
    model: sonnet
    effort: medium
    can_call: [tester]

  reviewer:
    purpose: Review recent changes for bugs and design problems; approve or list required fixes.
    model: opus
    effort: high

  tester:
    purpose: Write and run tests for a described change and report failures precisely.
    model: sonnet
    effort: medium
    # mcp: [playwright]   # e.g. let the tester drive a real browser (define it above)
""",
    # A research team: for investigating, comparing, analysing and writing, not coding.
    "research": _HEADER
    + """
agents:
  mother:
    purpose: Plan the investigation, split it into questions, delegate, check results, and report.
    instructions: |
      Break the goal into focused questions and hand each one to the right agent.
      Check every report before relying on it, and send follow-ups where evidence is thin.
    model: opus
    effort: high
    can_call: [researcher, writer, reviewer]

  researcher:
    purpose: Investigate one question in depth (web, documents, data) and report findings with sources.
    model: sonnet
    effort: medium

  writer:
    purpose: Turn findings into a clear document (report, comparison, summary) in the working directory.
    model: sonnet
    effort: medium

  reviewer:
    purpose: Check a document for errors, gaps and unsupported claims; list required fixes.
    model: opus
    effort: high
""",
}
HEADER = _HEADER  # the part of a project file above `agents:`

# What `hadley init` writes: Mother alone. She plans first; the team is chosen after the plan.
BASE_TEMPLATE = (
    _HEADER
    + """
agents:
  mother:
    purpose: Plan the work, delegate it to the team, check the results, and report.
    # alias: Mother        # display name; without one, agents are named after the
    #                      # androids of the Alien films: Ash, Bishop, Call, David, ...
    model: opus
    effort: high
    # Her team is chosen after the plan (you write it, or Mother proposes one). Example:
    # can_call: [coder, reviewer]

  # coder:
  #   purpose: Implement one clearly scoped task in the project.
  #   model: sonnet
  #   effort: medium
  #
  # reviewer:
  #   purpose: Review changes for bugs and design problems; approve or list required fixes.
  #   model: opus
  #   effort: high
"""
)
