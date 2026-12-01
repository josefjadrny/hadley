"""Text Hadley gives to agents."""

from __future__ import annotations

from .config import HADLEY_DIR, Project


def system_prompt(project: Project, agent_name: str) -> str:
    a = project.agents[agent_name]
    is_root = agent_name == project.root
    parts = [
        f"# Hadley agent: {agent_name}",
        f"You are {project.alias(agent_name)}, the '{agent_name}' agent in the Hadley project '{project.name}'.",
    ]
    if project.description:
        parts.append(f"Project: {project.description.strip()}")
    parts.append(f"Your purpose: {a.purpose.strip()}")
    if a.instructions:
        parts.append(a.instructions.strip())
    if a.skills:
        lines = [f"- {s.path.rstrip('/').split('/')[-1]}" + (f": {s.purpose}" if s.purpose else "") for s in a.skills]
        parts.append("Skills you have:\n" + "\n".join(lines))
    if a.can_call:
        team = "\n".join(f"- {project.label(n)}: {project.agents[n].purpose.strip()}" for n in a.can_call)
        parts.append(
            "## Your team\n"
            "You can hand work to these agents with the `delegate` tool (agent, task). "
            "Pass the agent's id or its name:\n"
            f"{team}\n\n"
            "How to delegate well:\n"
            "- An agent sees only the task text you send, not this conversation. Make each task "
            "self-contained: the goal, the relevant files or decisions, and what 'done' means.\n"
            "- Delegation is sequential: the call returns when that agent finishes, with its report.\n"
            "- Check each report before relying on it. Send follow-up tasks when something is missing.\n"
            "- Ask for short reports. Anything long (designs, logs, findings) should be written to files "
            "in the working directory, so you can open just what you need.\n"
            "- Everyone works in the same working directory, so files written by one agent are "
            "visible to the next."
        )
    if is_root:
        plan = (
            "## Your plan\n"
            "You own the plan. Keep it with the `plan_read` and `plan_write` tools: a few lines on the "
            "approach, then a checklist with one line per step and who does it, e.g. "
            "'- [ ] Design the data model (Ash)'. Write it before you start the work, tick steps off "
            "and adjust it as reports come in. The user follows your progress through this plan. "
            "Only you have these tools: give other agents the parts they need in their task text.\n\n"
            "On a long project your older conversation gets summarised to save room, and details fade. "
            "The plan and the files in the working directory are the record of what is done, not your "
            "memory: whenever you are unsure what comes next, call `plan_read` first."
        )
        if project.plan_approval:
            plan += (
                "\n\nThis project requires the user's approval of the plan: write it with "
                "`plan_write` before doing or delegating any work. Hadley then pauses the run until "
                "the user approves, and the user may edit the plan."
            )
        parts.append(plan)
        if project.interactive:
            parts.append(
                "## Asking the user\n"
                "If something you cannot sensibly decide yourself changes the result (the scope, a key "
                "choice, access you lack), ask with `ask_user`. Put all your open questions into one "
                "message. Decide small things yourself and note those assumptions in the plan. Hadley "
                "pauses the run until the user answers, so end your turn after asking."
            )
        else:
            parts.append(
                "The user cannot answer questions during this run: make sensible assumptions and list "
                "them in your final report."
            )
        parts.append(
            "You received the project goal from the user, who is not watching live. Work until the "
            "goal is met or you are blocked, then end with a concise final report: what was built, "
            "where it is, how to run it, and anything left open."
        )
    else:
        parts.append(
            "Another agent gave you this task and is waiting for your answer. Do the task, then end "
            f"with a short report for that agent (well under {project.limits.max_report_chars} characters; "
            "longer reports are cut off): what you did, which files changed, results of any checks you "
            "ran, and open problems. Put anything long (designs, logs, full findings) in files in the "
            "working directory and name them in the report. If the task is unclear or impossible, say "
            "so in the report rather than guessing."
        )
    parts.append(
        f"The `{HADLEY_DIR}/` folder belongs to Hadley (its configuration and the plan). Do not read, "
        "change or delete anything in it."
    )
    return "\n\n".join(parts)


def resume_after_interrupt(is_root: bool) -> str:
    text = (
        "[Hadley] Your session was interrupted (a pause, a restart or a usage-limit window) and has "
        "now been resumed. Continue the task from where you stopped. If you were in the middle of a "
        "step, check the working directory to see what was already done."
    )
    if is_root:
        text += " Read your plan with `plan_read` first."
    return text


PLAN_APPROVED = (
    "[Hadley] The user approved your plan. They may have edited it, so read it with `plan_read` "
    "and follow that version. Go ahead with the work."
)


def from_plan(goal: str) -> str:
    return (
        f"{goal.rstrip()}\n\n"
        "[Hadley] The user has given you a plan, and it counts as approved. Read it with `plan_read`, "
        "check the working directory for what is already done, and carry it out. Keep the plan up to "
        "date as you go (tick steps off, add what you learn); you do not need approval again."
    )


def user_answered(question: str, answer: str) -> str:
    return (
        "[Hadley] The user answered your question.\n\n"
        f"Your question:\n{question.strip()}\n\nTheir answer:\n{answer.strip()}\n\nContinue your work."
    )


def resume_after_child(agent: str, status: str, result: str | None, error: str | None) -> str:
    if status == "done":
        body = f"It finished. Its report:\n\n{result or '(empty report)'}"
    else:
        body = f"It did not finish ({status}): {error or 'no details'}"
    return (
        "[Hadley] Your session was interrupted while you waited on a `delegate` call to "
        f"'{agent}'. That call's result is below, since the original tool call could not return "
        f"it.\n\n{body}\n\nContinue your work from here."
    )


RETRY_AFTER_ERROR = (
    "[Hadley] The previous attempt stopped with an error: {error}\n"
    "Continue the task. Check the working directory for work already done."
)


def fresh_start_after_overflow(task: str, is_root: bool) -> str:
    """Prompt for a new session after the previous one outgrew the model's context."""
    note = (
        "[Hadley] You worked on this task before, but that conversation grew too long for the model and "
        "could not continue, so this is a fresh start. Work already done is in the working directory: "
        "check it first and continue from there rather than starting over."
    )
    if is_root:
        note += " Read your plan with `plan_read` before anything else."
    return f"{task.rstrip()}\n\n{note}"


def clip_report(text: str, limit: int) -> str:
    """Keep a report within `limit` characters so it does not flood the caller's context."""
    if len(text) <= limit:
        return text
    return (
        text[:limit].rstrip() + f"\n\n[Hadley: report cut at {limit} of {len(text)} characters. Ask the agent to put "
        "details in files in the working directory.]"
    )
