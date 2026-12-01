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
from pathlib import Path

import yaml

from .config import Project, parse_project

MARKER = "HADLEY_TEAM_PROPOSAL"
TIMEOUT_SECONDS = 600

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
- Keep it short: no instructions, MCP servers or tools; the user can add those later.
- No comments, no text outside the YAML block.
"""


class TeamError(Exception):
    pass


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
        "low",
        "--strict-mcp-config",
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


def _agents_block(text: str) -> str:
    m = re.search(r"```(?:yaml|yml)?\s*\n(.*?)```", text, re.DOTALL)
    block = (m.group(1) if m else text).strip()
    if not block.startswith("agents:"):
        raise TeamError("the proposal is not an `agents:` section")
    return block + "\n"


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
    """Ask Mother for a team. Returns (agents_block, project with that team). Retries once if the
    YAML is invalid."""
    extra = ""
    if previous and feedback:
        extra = f"\nYou proposed this team before:\n\n{previous}\nThe user wants changes: {feedback}\n"
    error = None
    for _ in range(2):
        note = extra + (f"\nYour last answer was invalid: {error}. Fix it.\n" if error else "")
        prompt = PROMPT.format(marker=MARKER, goal=goal.strip(), plan=(plan or "(none)").strip(), feedback=note)
        text = _ask_claude(prompt, workdir)
        try:
            block = _agents_block(text)
            project: Project = parse_project(yaml.safe_load(replace_agents(project_text, block)))
            if not project.has_team:
                raise TeamError("Mother has no team in it (her can_call is empty)")
            return block, project
        except (TeamError, ValueError, yaml.YAMLError) as e:
            error = str(e).splitlines()[0][:300]
    raise TeamError(f"Mother's proposal was not a valid team: {error}")
