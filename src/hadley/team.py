"""Let Mother propose the team that carries out her approved plan.

This is a one-off call to the `claude` CLI: Mother reads the task and the plan (and the
project's CLAUDE.md, since the call runs in the project folder), proposes the `agents:` section
of hadley.yaml, and Hadley checks it before showing it to the user.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import yaml

from .config import Project, parse_project

MARKER = "HADLEY_TEAM_PROPOSAL"
OPENAI_SERVER = "openai"  # the mcp_servers entry for `hadley openai-mcp`
OPENAI_DOCS = "https://github.com/josefjadrny/hadley#openai-as-a-tool"
OPENAI_SERVER_BLOCK = f"""mcp_servers:
  {OPENAI_SERVER}:            # OpenAI as a tool: {OPENAI_DOCS}
    command: hadley
    args: [openai-mcp]   # no model is set: the agent picks the newest fitting one with list_models
    env: {{OPENAI_API_KEY: "${{OPENAI_API_KEY}}"}}
"""
OPENAI_MODELS_PAGE = "https://developers.openai.com/api/docs/models"
OPENAI_NOTE = "You have OpenAI as a tool"  # starts the note in an agent's instructions
OLD_OPENAI_NOTE = "Mother gave you OpenAI as a tool"  # the same note before v0.14.2
MAX_LIVE_MODELS = 120  # newest first; enough to see every current family
TIMEOUT_SECONDS = 900  # checking OpenAI's offer live takes a few extra minutes

PROMPT = """[{marker}] You are Mother, the lead agent of Hadley, an orchestrator that runs a tree of
AI agents (each one a Claude Code session). You never do the work yourself: you plan, delegate to
your team, check results and report. The user approved your plan; propose the team that will
carry it out.

The task:
{goal}

The approved plan:
{plan}
{feedback}
Reply with only a YAML block, in this exact shape:

```yaml
agents:
  mother:
    purpose: <one line: what Mother does for this task>
    model: opus
    effort: high
    can_call: [<ids of the agents Mother delegates to>]
  <agent-id>:
    purpose: <the job this agent does, at most 15 words>
    model: <opus | sonnet | haiku>
    effort: <low | medium | high>
    can_call: [<optional: agents this one may hand work to>]
```

Rules:
- 2 to 6 agents besides Mother. Each has one clear job; no two agents do the same thing.
- Agent ids are short, lowercase, with letters, digits and hyphens (e.g. coder, level-designer).
- Use opus for judgment-heavy roles (design, review), sonnet for building and testing, haiku only
  for simple, repetitive jobs.
- Keep the tree shallow: Mother calls most agents directly. Let an agent call another only when
  it clearly needs to (e.g. a coder calling a tester).
- Include a role that checks the work (reviewer, tester or fact-checker).
- Keep it short: no instructions, MCP servers or tools (except `mcp: [openai]` with its `openai:` line, below); the user
  can add those later.
- No comments, no text outside the YAML block.

The best tool for each job, checked live. Every agent runs on Claude, but Hadley can give an
agent OpenAI as a tool (`mcp: [openai]`): the agent can then hand any part of its job to any
OpenAI model or API and use the result. Judge each role honestly: you are Claude, so guard
against preferring Claude out of habit. If you feel Claude may struggle to reach the goal in some
part of the work, check what OpenAI offers right now and pick from there:
{openai_live}
You may search the web and read OpenAI's pages (e.g. {openai_models_page}) to learn what the
listed models do. Your own memory of OpenAI's models and products is likely outdated: rely only
on what you checked now. Where Claude does a job well, keep it on Claude. Suggest OpenAI only for
the parts where it is clearly better: weigh quality first, then cost (OpenAI bills per call and
needs a key, while the user's Claude use may already be paid for). When OpenAI is the better
choice for part of the work, give the agent that does it `mcp: [openai]` and two lines:

```yaml
openai: <for the user: what OpenAI does here, which model or service you found now, why it beats Claude there>
agents:
  <agent-id>:
    mcp: [openai]
    openai: <for the agent: what to hand to OpenAI, which model, settings that keep it small and cheap>
```

The top-level line (above `agents:`) is for the user, who decides on it. The agent's own
`openai:` line is an order only it reads (e.g. size, quality, file format): no reasoning there.

Name an OpenAI model or service only if you saw it in the list or on OpenAI's pages just now.
"""


class TeamError(Exception):
    pass


def openai_live() -> str:
    """What Mother is told about OpenAI's current models: the live list when a key is set."""
    from . import apikey, paths
    from .openai_mcp import http_request

    key = paths.mcp_environ().get(apikey.OPENAI_KEY_VAR)
    if not key:
        return (
            "No OpenAI key is set, so Hadley could not list OpenAI's models. Check OpenAI's pages "
            "on the web instead; the user can add a key if you suggest OpenAI."
        )
    try:
        resp = http_request(key)("GET", "/models", None, None)
    except RuntimeError as e:
        return f"Hadley could not list OpenAI's models ({e}). Check OpenAI's pages on the web instead."
    models = sorted(
        (m for m in (resp.get("data") or []) if m.get("id")) if isinstance(resp, dict) else [],
        key=lambda m: -(m.get("created") or 0),
    )
    lines = [
        f"- {m['id']} ({time.strftime('%Y-%m-%d', time.gmtime(m['created']))})" if m.get("created") else f"- {m['id']}"
        for m in models[:MAX_LIVE_MODELS]
    ]
    more = f"\n(and {len(models) - MAX_LIVE_MODELS} older ones)" if len(models) > MAX_LIVE_MODELS else ""
    return "OpenAI's models available to the user's key right now, newest first:\n" + "\n".join(lines) + more


def _ask_claude(prompt: str, workdir: Path) -> str:
    binary = os.environ.get("HADLEY_CLAUDE_BIN") or "claude"
    cmd = [
        binary,
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--model",
        "opus",
        "--effort",
        "medium",
        "--strict-mcp-config",
        # read-only research: what OpenAI offers today (see PROMPT)
        "--allowedTools",
        "WebSearch,WebFetch",
    ]
    try:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=workdir, timeout=TIMEOUT_SECONDS)
    except FileNotFoundError as e:
        raise TeamError(f"`{binary}` not found: install Claude Code and sign in") from e
    except subprocess.TimeoutExpired as e:
        raise TeamError("Mother took too long to propose a team") from e
    result = None
    for line in proc.stdout.splitlines():
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if evt.get("type") == "result":
            result = evt
    if not result or result.get("is_error"):
        detail = (result or {}).get("result") or proc.stderr.strip() or f"claude exited with code {proc.returncode}"
        raise TeamError(f"Mother could not propose a team: {detail[:300]}")
    return result.get("result") or ""


def _parse_proposal(text: str) -> tuple[str, str | None]:
    """Mother's answer as (the `agents:` section, her reason for OpenAI or None)."""
    m = re.search(r"```(?:yaml|yml)?\s*\n(.*?)```", text, re.DOTALL)
    block = (m.group(1) if m else text).strip()
    data = yaml.safe_load(block)
    if not isinstance(data, dict) or not isinstance(data.get("agents"), dict):
        raise TeamError("the proposal is not an `agents:` section")
    if extra := sorted(set(data) - {"agents", "openai"}):
        raise TeamError(f"unexpected top-level key(s): {', '.join(extra)}")
    for aid, agent in data["agents"].items():
        if not isinstance(agent, dict):
            continue
        task = str(agent.pop("openai", None) or "").strip()  # never kept: not a project-file key
        if OPENAI_SERVER in (agent.get("mcp") or []):
            if not task:
                raise TeamError(f"agent {aid} uses openai, but has no `openai:` line saying what to hand to it")
            with_openai_note(agent, task)
    agents = yaml.safe_dump({"agents": data["agents"]}, sort_keys=False, allow_unicode=True, width=1000)
    reason = data.get("openai")
    return agents, (str(reason).strip() or None) if reason else None


def with_openai_note(agent: dict, task: str) -> dict:
    """Give an agent that got OpenAI Mother's order for it. Only the order: her reasoning was
    for the user, who decided on it, not for the agent."""
    note = (
        f"{OPENAI_NOTE}: {task.rstrip()} Check `list_models` before you rely on a model: "
        "what is current may have changed since."
    )
    agent["instructions"] = f"{agent['instructions'].strip()}\n\n{note}" if agent.get("instructions") else note
    return agent


def uses_openai(project: Project) -> bool:
    return any(OPENAI_SERVER in a.mcp for a in project.agents.values())


def without_openai(block: str, project_text: str) -> tuple[str, Project]:
    """The agents block with OpenAI taken away from every agent, and the project with it."""
    data = yaml.safe_load(block)
    for agent in data["agents"].values():
        if isinstance(agent, dict) and OPENAI_SERVER in (agent.get("mcp") or []):
            agent["mcp"] = [m for m in agent["mcp"] if m != OPENAI_SERVER]
            if not agent["mcp"]:
                del agent["mcp"]
            notes = (OPENAI_NOTE, OLD_OPENAI_NOTE)
            kept = [x for x in (agent.get("instructions") or "").split("\n\n") if not x.startswith(notes)]
            if kept:
                agent["instructions"] = "\n\n".join(kept)
            else:
                agent.pop("instructions", None)
    block = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=1000)
    return block, parse_project(yaml.safe_load(replace_agents(project_text, block)))


def with_openai_server(project_text: str) -> str:
    """The project file with the `openai` MCP server added, unless it is there already."""
    data = yaml.safe_load(project_text) or {}
    if OPENAI_SERVER in (data.get("mcp_servers") or {}):
        return project_text
    if "mcp_servers" in data:  # add an entry under the existing section
        m = re.search(r"^mcp_servers:[ \t]*(#.*)?\n", project_text, re.MULTILINE)
        if not m:
            raise TeamError("add the openai server to mcp_servers yourself (see the README)")
        entry = OPENAI_SERVER_BLOCK.split("\n", 1)[1]
        return project_text[: m.end()] + entry + project_text[m.end() :]
    m = re.search(r"^agents:", project_text, re.MULTILINE)
    at = m.start() if m else len(project_text)
    return project_text[:at] + OPENAI_SERVER_BLOCK + "\n" + project_text[at:]


def replace_agents(project_text: str, agents_block: str) -> str:
    """The project file with its `agents:` section (the rest of the file) replaced."""
    m = re.search(r"^agents:", project_text, re.MULTILINE)
    head = project_text[: m.start()] if m else project_text.rstrip() + "\n\n"
    return head + agents_block


def propose(
    goal: str,
    plan: str,
    project_text: str,
    workdir: Path,
    feedback: str | None = None,
    previous: str | None = None,
):
    """Ask Mother for a team. Returns (agents_block, project with that team, her reason for OpenAI
    or None). Retries once if the YAML is invalid."""
    extra = ""
    if previous and feedback:
        extra = f"\nYou proposed this team before:\n\n{previous}\nThe user wants changes: {feedback}\n"
    error = None
    live = openai_live()  # once per proposal: the list does not change between the two tries
    for _ in range(2):
        note = extra + (f"\nYour last answer was invalid: {error}. Fix it.\n" if error else "")
        prompt = PROMPT.format(
            marker=MARKER,
            goal=goal.strip(),
            plan=(plan or "(none)").strip(),
            feedback=note,
            openai_live=live,
            openai_models_page=OPENAI_MODELS_PAGE,
        )
        text = _ask_claude(prompt, workdir)
        try:
            block, reason = _parse_proposal(text)
            project: Project = parse_project(yaml.safe_load(with_openai_server(replace_agents(project_text, block))))
            if not project.has_team:
                raise TeamError("Mother has no team in it (her can_call is empty)")
            if uses_openai(project) and not reason:
                raise TeamError("an agent uses openai, but there is no top-level `openai:` reason")
            return block, project, reason if uses_openai(project) else None
        except (TeamError, ValueError, yaml.YAMLError) as e:
            error = str(e).splitlines()[0][:300]
    raise TeamError(f"Mother's proposal was not a valid team: {error}")
