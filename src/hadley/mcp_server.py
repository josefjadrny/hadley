"""The `delegate` tool, served over MCP to every agent that may call other agents.

Claude Code starts one of these per delegating agent (`hadley mcp-serve --job N`).
It does not run agents itself: it records a child job in the database, waits
for the engine to finish it, and returns the child's report as the tool result.
The allowed callees come from the run's snapshot of the project file, so an
agent can only reach the agents listed in its `can_call`.
"""

from __future__ import annotations

import asyncio

from mcp.server.mcpserver import MCPServer

from .config import parse_project
from .store import JOB_FINAL, Store

POLL_SECONDS = 2.0


def finish_wait(store: Store, parent_id: int) -> None:
    """Put the parent back to running once none of its children is still active."""
    active = [c for c in store.children(parent_id) if c.status not in JOB_FINAL]
    parent = store.get_job(parent_id)
    if not active and parent and parent.status == "waiting":
        store.update_job(parent_id, status="running")


async def delegate_impl(store: Store, caller_job_id: int, agent: str, task: str) -> str:
    caller = store.get_job(caller_job_id)
    if caller is None:
        return "ERROR: Hadley could not find the calling job."
    run = store.get_run(caller.run_id)
    project = parse_project(run.config)
    me = project.agents[caller.agent]
    target = project.resolve(agent)
    if target is None or target not in me.can_call:
        allowed = ", ".join(project.label(n) for n in me.can_call) or "none"
        return f"ERROR: {project.label(caller.agent)} may not delegate to '{agent}'. Allowed: {allowed}."
    agent = target
    if caller.depth + 1 > project.limits.max_depth:
        return f"ERROR: max delegation depth ({project.limits.max_depth}) reached. Do this work yourself."
    if store.count_jobs(run.id) >= project.limits.max_jobs:
        return f"ERROR: this run reached its limit of {project.limits.max_jobs} agent invocations."
    if not task.strip():
        return "ERROR: task is empty."

    child = store.create_child_job(caller, agent, task)
    brief = " ".join(task.split())
    brief = brief if len(brief) <= 140 else brief[:139] + "…"
    store.add_event(run.id, caller.id, "delegate", f"→ {project.label(agent)} #{child.id}: {brief}")

    while True:
        await asyncio.sleep(POLL_SECONDS)
        child = store.get_job(child.id)
        if child.status in JOB_FINAL:
            break

    store.update_job(child.id, delivered=1)
    finish_wait(store, caller.id)
    if child.status == "done":
        return child.result or "(the agent returned an empty report)"
    return f"ERROR: {project.label(agent)} {child.status}: {child.error or 'no details'}"


def serve(job_id: int) -> None:
    store = Store()
    job = store.get_job(job_id)
    callees = []
    if job:
        project = parse_project(store.get_run(job.run_id).config)
        callees = [
            f"- {project.label(n)}: {project.agents[n].purpose.strip()}" for n in project.agents[job.agent].can_call
        ]

    mcp = MCPServer("hadley")

    @mcp.tool(
        description=(
            "Hand a self-contained task to another Hadley agent and wait for its report. "
            "`agent` is the agent's id or name. "
            "The agent sees only `task`, so include all context it needs. Agents you can call:\n" + "\n".join(callees)
        )
    )
    async def delegate(agent: str, task: str) -> str:
        return await delegate_impl(store, job_id, agent, task)

    mcp.run("stdio")
