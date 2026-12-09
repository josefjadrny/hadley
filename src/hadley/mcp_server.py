"""Hadley's tools for agents, served over MCP (`hadley mcp-serve --job N`).

- `delegate(agent, task)`: for agents with a `can_call` list. It does not run
  agents itself: it records a child job, waits for the engine to finish it and
  returns the child's report. Only agents listed in `can_call` are reachable.
- `plan_read()` / `plan_write(plan)`: for Mother (the root agent) only. The plan
  lives in .hadley/plan.md; other agents get no tool for it.
- `ask_user(question)`: for Mother, when the project is `interactive`. Hadley
  pauses the run until the user answers, then resumes Mother with the answer.

A `delegate` call also returns early when the user sends the caller a message
(`hadley tell`), so an agent waiting on a long task can still act on it.
"""

from __future__ import annotations

import asyncio
import os

from mcp.server.mcpserver import MCPServer

from . import inbox, project_files, prompts
from .config import parse_project
from .store import JOB_FINAL, Job, Run, Store

POLL_SECONDS = float(os.environ.get("HADLEY_DELEGATE_POLL", "2"))  # how often delegate checks on the child

APPROVAL_REASON = "waiting for plan approval: review with `hadley plan`, approve with `hadley resume`"
QUESTION_REASON = "Mother has a question: answer with `hadley answer`"
TEAM_REASON = "the plan is ready: approve it and choose the team with `hadley resume` (in a terminal)"
ASSIGN_REASON = "Mother assigned the steps: confirm with `hadley resume` (see `hadley plan`)"
NOT_READY = ("planning", "chosen", "assigning")  # team states in which Mother may not delegate


def finish_wait(store: Store, parent_id: int) -> None:
    """Put the parent back to running once none of its children is still active."""
    active = [c for c in store.children(parent_id) if c.status not in JOB_FINAL]
    parent = store.get_job(parent_id)
    if not active and parent and parent.status == "waiting":
        store.update_job(parent_id, status="running")


# Children whose delegate call is still waiting in this process (one `mcp-serve` per agent
# session), mapped to whether the caller has given up on that call. Claude Code may abandon a
# tool call (a timeout) without telling the server; the agent then goes on and calls another
# tool. A call that is still waiting when another call arrives counts as abandoned, so its
# report is not marked delivered: Hadley hands it over later (see `late_reports`).
_waiting: dict[int, bool] = {}


def _abandon_waiting() -> None:
    for child_id in _waiting:
        _waiting[child_id] = True


def late_reports(store: Store, caller_job_id: int) -> str:
    """Reports of the caller's finished children that never reached it; marks them delivered."""
    caller = store.get_job(caller_job_id)
    if caller is None:
        return ""
    run = store.get_run(caller.run_id)
    project = parse_project(run.config)
    notes = []
    for k in store.pending_children(caller_job_id):
        if k.status not in JOB_FINAL or (k.id in _waiting and not _waiting[k.id]):
            continue
        store.update_job(k.id, delivered=1)
        report = k.result and prompts.clip_report(k.result, project.limits.max_report_chars)
        notes.append(prompts.resume_after_child(project.label(k.agent), k.status, report, k.error))
    return "\n\n---\n\n".join(notes)


def _with_late(store: Store, job_id: int, text: str) -> str:
    late = late_reports(store, job_id)
    return f"{late}\n\n---\n\n{text}" if late else text


def _caller(store: Store, job_id: int) -> tuple[Job, Run] | None:
    job = store.get_job(job_id)
    if job is None:
        return None
    return job, store.get_run(job.run_id)


async def delegate_impl(store: Store, caller_job_id: int, agent: str, task: str) -> str:
    found = _caller(store, caller_job_id)
    if found is None:
        return "ERROR: Hadley could not find the calling job."
    caller, run = found
    project = parse_project(run.config)
    me = project.agents[caller.agent]
    target = project.resolve(agent)
    if target is None or target not in me.can_call:
        allowed = ", ".join(project.label(n) for n in me.can_call) or "none"
        return f"ERROR: {project.label(caller.agent)} may not delegate to '{agent}'. Allowed: {allowed}."
    agent = target
    if run.team_state == "planning":
        return "ERROR: your team is chosen after the plan. Write the plan with plan_write and end your turn."
    if run.team_state in NOT_READY:
        return "ERROR: the user has not confirmed who does which step yet. Write the assigned plan and end your turn."
    if project.plan_approval and run.plan_state not in ("approved", "active"):
        return (
            "ERROR: this project needs the user to approve the plan before work is delegated. "
            "Write your plan with plan_write first."
        )
    if caller.depth + 1 > project.limits.max_depth:
        return f"ERROR: max delegation depth ({project.limits.max_depth}) reached. Do this work yourself."
    if store.count_jobs(run.id) >= project.limits.max_jobs:
        return f"ERROR: this run reached its limit of {project.limits.max_jobs} agent invocations."
    if not task.strip():
        return "ERROR: task is empty."
    busy = [k for k in store.children(caller.id) if k.status not in JOB_FINAL]
    if busy:
        k = busy[0]
        return (
            f"ERROR: {project.label(k.agent)} is still working on #{k.id}, and only one agent works at a "
            "time. Do not hand the same work out again. End your turn: Hadley resumes you with its "
            "report when it finishes."
        )

    child = store.create_child_job(caller, agent, task)
    brief = " ".join(task.split())
    brief = brief if len(brief) <= 140 else brief[:139] + "…"
    store.add_event(run.id, caller.id, "delegate", f"→ {project.label(agent)} #{child.id}: {brief}")

    _waiting[child.id] = False
    message = None
    try:
        while True:
            await asyncio.sleep(POLL_SECONDS)
            child = store.get_job(child.id)
            if child.status in JOB_FINAL:
                break
            if not _waiting.get(child.id) and store.has_messages(run.id, caller.agent):
                # the user wrote while the caller waits: return now so it can act on the message;
                # the child keeps working and its report comes later (see `late_reports`)
                message = inbox.deliver(store, caller)
                if message:
                    break
    finally:
        abandoned = _waiting.pop(child.id, False)

    if abandoned:
        # the caller went on without this call: its report reaches the caller another way
        return f"(this call was abandoned; {project.label(agent)}'s report is handed over separately)"
    if message:
        return prompts.delegate_interrupted(project.label(agent), child.id, message)
    store.update_job(child.id, delivered=1)
    finish_wait(store, caller.id)
    if child.status == "done":
        if not child.result:
            return "(the agent returned an empty report)"
        return prompts.clip_report(child.result, project.limits.max_report_chars)
    return f"ERROR: {project.label(agent)} {child.status}: {child.error or 'no details'}"


def _root_only(store: Store, job_id: int) -> tuple[Job, Run] | str:
    found = _caller(store, job_id)
    if found is None:
        return "ERROR: Hadley could not find the calling job."
    job, run = found
    if job.parent_id is not None:
        return "ERROR: only Mother (the root agent) keeps the plan."
    return job, run


def plan_read_impl(store: Store, job_id: int) -> str:
    found = _root_only(store, job_id)
    if isinstance(found, str):
        return found
    _, run = found
    plan = project_files.read_plan(project_files.hadley_dir_of(run))
    return plan or "(no plan yet: write one with plan_write)"


def plan_write_impl(store: Store, job_id: int, plan: str) -> str:
    found = _root_only(store, job_id)
    if isinstance(found, str):
        return found
    job, run = found
    if not plan.strip():
        return "ERROR: the plan is empty."
    project_files.write_plan(project_files.hadley_dir_of(run), plan)
    steps = sum(1 for line in plan.splitlines() if line.lstrip().startswith(("- [", "* [")))
    store.add_event(run.id, job.id, "plan", f"plan updated ({steps} steps)" if steps else "plan updated")

    project = parse_project(run.config)
    needs_user = run.team_state in NOT_READY  # the plan before the team, or the assignments
    if (project.plan_approval or needs_user) and run.plan_state not in ("approved", "active"):
        reason = {"planning": TEAM_REASON}.get(run.team_state, ASSIGN_REASON if needs_user else APPROVAL_REASON)
        store.update_run(run.id, plan_state="pending", status="paused", paused_until=None, pause_reason=reason)
        store.add_event(run.id, None, "info", reason)
        return (
            "Plan saved. The user must approve it before work continues, so Hadley pauses the run "
            "now. End your turn with a one-line summary; you will be resumed after approval."
        )
    return "Plan saved."


def ask_user_impl(store: Store, job_id: int, question: str) -> str:
    found = _root_only(store, job_id)
    if isinstance(found, str):
        return found
    job, run = found
    if not parse_project(run.config).interactive:
        return "ERROR: this run is not interactive. Make a sensible assumption and note it in your report."
    question = question.strip()
    if not question:
        return "ERROR: the question is empty."
    store.update_run(
        run.id, question=question, answer=None, status="paused", paused_until=None, pause_reason=QUESTION_REASON
    )
    store.add_event(run.id, job.id, "ask", f"asks: {question}")
    return (
        "Question sent. Hadley pauses the run until the user answers. End your turn now with a one-line "
        "note; you will be resumed in this conversation with the answer."
    )


def tools_for(is_root: bool, can_call: list[str], interactive: bool = False) -> list[str]:
    """Names of the Hadley MCP tools an agent gets (for --allowedTools)."""
    tools = []
    if can_call:
        tools.append("mcp__hadley__delegate")
    if is_root:
        tools += ["mcp__hadley__plan_read", "mcp__hadley__plan_write"]
        if interactive:
            tools.append("mcp__hadley__ask_user")
    return tools


def serve(job_id: int) -> None:
    store = Store()
    mcp = MCPServer("hadley")
    job = store.get_job(job_id)
    if job is None:
        mcp.run("stdio")
        return
    run = store.get_run(job.run_id)
    project = parse_project(run.config)
    me = project.agents[job.agent]
    no_delegate = job.parent_id is None and run.team_state in NOT_READY

    if me.can_call and not no_delegate:
        callees = [f"- {project.label(n)}: {project.agents[n].purpose.strip()}" for n in me.can_call]

        @mcp.tool(
            description=(
                "Hand a self-contained task to another Hadley agent and wait for its report. "
                "`agent` is the agent's id or name. "
                "The agent sees only `task`, so include all context it needs. Agents you can call:\n"
                + "\n".join(callees)
            )
        )
        async def delegate(agent: str, task: str) -> str:
            _abandon_waiting()
            late = late_reports(store, job_id)
            out = await delegate_impl(store, job_id, agent, task)
            return f"{late}\n\n---\n\n{out}" if late else out

    if job.parent_id is None:

        @mcp.tool(description="Read your current plan (Markdown).")
        async def plan_read() -> str:
            _abandon_waiting()
            return _with_late(store, job_id, plan_read_impl(store, job_id))

        @mcp.tool(
            description=(
                "Replace your plan with `plan` (Markdown). Keep it short: the approach, then a "
                "checklist with one line per step, e.g. '- [ ] Design the data model (Ash)'. "
                "Tick steps off as they are done. The user reads this plan."
            )
        )
        async def plan_write(plan: str) -> str:
            _abandon_waiting()
            return _with_late(store, job_id, plan_write_impl(store, job_id, plan))

        if project.interactive:

            @mcp.tool(
                description=(
                    "Ask the user a question and pause until they answer. Use it only when the answer "
                    "changes the result and you cannot decide sensibly yourself. Put all your open "
                    "questions into one message, numbered. After calling it, end your turn."
                )
            )
            async def ask_user(question: str) -> str:
                _abandon_waiting()
                return _with_late(store, job_id, ask_user_impl(store, job_id, question))

    mcp.run("stdio")
