"""Text Hadley gives to agents."""

from __future__ import annotations

from .config import Project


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
            "- Everyone works in the same working directory, so files written by one agent are "
            "visible to the next."
        )
    if is_root:
        parts.append(
            "You received the project goal from the user, who is not watching live. Work until the "
            "goal is met or you are blocked, then end with a concise final report: what was built, "
            "where it is, how to run it, and anything left open."
        )
    else:
        parts.append(
            "Another agent gave you this task and is waiting for your answer. Do the task, then end "
            "with a short report for that agent: what you did, which files changed, results of any "
            "checks you ran, and open problems. If the task is unclear or impossible, say so in the "
            "report rather than guessing."
        )
    return "\n\n".join(parts)


RESUME_AFTER_INTERRUPT = (
    "[Hadley] Your session was interrupted (a pause, a restart or a usage-limit window) and has "
    "now been resumed. Continue the task from where you stopped. If you were in the middle of a "
    "step, check the working directory to see what was already done."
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
