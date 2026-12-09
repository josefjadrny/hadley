"""Text Hadley gives to agents."""

from __future__ import annotations

from .config import HADLEY_DIR, Project


def system_prompt(project: Project, agent_name: str, planning: bool = False) -> str:
    """`planning`: Mother plans before her team is chosen; she gets no team section yet."""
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
    if a.can_call and not planning:
        team = "\n".join(f"- {project.label(n)}: {project.agents[n].purpose.strip()}" for n in a.can_call)
        parts.append(
            "## Your team\n"
            "You can hand work to these agents with the `delegate` tool (agent, task). "
            "Pass the agent's id or its name:\n"
            f"{team}\n\n"
            "How to delegate well:\n"
            "- An agent sees only the task text you send, not this conversation. Make each task "
            "self-contained: the goal, the relevant files or decisions, and what 'done' means.\n"
            "- Only one agent works at a time: a `delegate` call blocks until that agent finishes and "
            "returns its report. Never start a second `delegate` call before the first one returned, "
            "and do not work alongside the agent (no builds, tests or edits of your own meanwhile).\n"
            "- If a `delegate` call ever ends without the agent's report, the agent may still be "
            "working. Do not hand the same task out again and do not wait by polling files: end your "
            "turn, and Hadley resumes you with the report once the agent finishes.\n"
            "- Check each report before relying on it. Send follow-up tasks when something is missing.\n"
            "- Ask for short reports. Anything long (designs, logs, findings) should be written to files "
            "in the working directory, so you can open just what you need.\n"
            "- Everyone works in the same working directory, so files written by one agent are "
            "visible to the next."
        )
    if is_root and planning:
        parts.append(
            "## Plan first\n"
            "Right now you only plan. Your team is chosen after the user approves your plan, so do "
            "not start the work. Look at the working directory if it helps, ask the user with "
            "`ask_user` if something essential is unclear, then write the plan with `plan_write`: a "
            "few lines on the approach and a checklist of steps. Name the kind of work in each step "
            "(design, build, test, review…) but no agents yet. Hadley then pauses for the user's "
            "approval and the team; end your turn after writing the plan."
        )
    elif is_root:
        parts.append(
            "## You lead; your team does the work\n"
            "Do not do the work yourself (no writing code, documents or research of your own): hand "
            "every piece of it to your team with `delegate`. Your job is to plan, delegate, check the "
            "results (you may read files and run quick checks) and decide the next step."
        )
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
        if project.plan_approval and not planning:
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
    uses_openai = a.mcp and "openai" in a.mcp or any("openai" in project.agents[n].mcp for n in a.can_call)
    if uses_openai and not planning:
        parts.append(
            "## OpenAI key\n"
            "Hadley holds the OpenAI API key and passes it to the `openai` tools itself; no agent "
            "ever sees it. Never look for the key, ask the user for it or store it anywhere. If an "
            "`openai` tool reports a missing or refused key, stop that part and say so in your report."
        )
    parts.append(
        "## Clean up after yourself\n"
        "Before your report, stop every server, watcher and background process you started. Keep "
        "one running only if your task needs it to stay up (e.g. a preview server the next agent "
        "tests against); then list it in your report: what it is, its port and PID, and how to stop "
        "it. Before starting a server, check whether one is already running and reuse it."
        + (
            " Before your final report, check that nothing your team started is still running, "
            "except what the user asked to keep."
            if is_root and not planning
            else ""
        )
    )
    parts.append(
        "## Waiting for long commands\n"
        "To wait for a command you started in the background (a test suite, a build), wait for its "
        "background task to finish or watch its output for the final line. Do not wait in a loop on "
        "`pgrep -f <text>` or `ps | grep <text>`: the loop's own shell contains that text, so it always "
        "finds itself and never ends."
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


def team_ready(project: Project) -> str:
    team = "\n".join(
        f"- {project.label(n)}: {project.agents[n].purpose.strip()}" for n in project.agents[project.root].can_call
    )
    return (
        "[Hadley] The user approved your plan and chose your team:\n"
        f"{team}\n\n"
        "Read the plan with `plan_read` and assign each step to the right agent: write the plan "
        "again with `plan_write`, with the agent's name on every step, e.g. '- [ ] Build the "
        "terrain (Ash)'. Then end your turn: the user confirms who does what before the work "
        "starts. Do not delegate yet. From then on the team does the work; you plan, delegate, "
        "check and report."
    )


ASSIGNMENTS_CONFIRMED = (
    "[Hadley] The user confirmed who does which step. They may have edited the plan, so read it "
    "with `plan_read` and follow that version. Start delegating."
)


PLAN_APPROVED = (
    "[Hadley] The user approved your plan. They may have edited it, so read it with `plan_read` "
    "and follow that version. Go ahead with the work."
)


def plan_changes_requested(feedback: str) -> str:
    return (
        "[Hadley] The user did not approve your plan yet and asks for these changes:\n\n"
        f"{feedback.strip()}\n\n"
        "Read the plan with `plan_read` (they may have edited it), revise it, and save it again with "
        "`plan_write`. Then end your turn with a one-line summary of what you changed: the user "
        "reviews the new version. Do not start the work yet."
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


def delegate_interrupted(agent: str, child_id: int, message: str) -> str:
    return (
        f"{message}\n\n"
        f"[Hadley] This delegate call returned early so you can read the message. {agent} is still "
        f"working on #{child_id} and cannot read your messages. Do what the message needs from you now "
        f"(e.g. update the plan, or ask the user), but do not hand out the same task again and do not "
        f"do {agent}'s work yourself. Then end your turn: Hadley resumes you with {agent}'s report once "
        "it finishes."
    )


def resume_after_child(agent: str, status: str, result: str | None, error: str | None) -> str:
    if status == "done":
        body = f"It finished. Its report:\n\n{result or '(empty report)'}"
    else:
        body = f"It did not finish ({status}): {error or 'no details'}"
    return (
        f"[Hadley] The result of your `delegate` call to '{agent}' did not reach you through that "
        "call (your session was interrupted, the call was cut off, or you ended your turn while "
        f"the agent was still working), so here it is.\n\n{body}\n\nContinue your work from here."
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
