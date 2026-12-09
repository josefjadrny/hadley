"""Messages from the user to a working agent (`hadley tell`), and the hook that delivers them.

A message reaches its agent at the first of these moments:
- the agent finishes a tool call: Claude Code runs Hadley's PostToolUse hook
  (`python -m hadley.inbox --job N`), which adds the message to the agent's context;
- the agent is waiting in `delegate` for another agent: the call returns early with it
  (see `mcp_server.delegate_impl`);
- the agent starts or resumes a turn: the engine puts it in front of the prompt.

This module is run once per tool call, so it imports only the store.
"""

from __future__ import annotations

import contextlib
import json
import sys

from .store import Job, Message, Store

HOOK_EVENT = "PostToolUse"


def format_messages(msgs: list[Message]) -> str:
    if len(msgs) == 1:
        head = "[Hadley] The user sent you a message while you work:"
    else:
        head = f"[Hadley] The user sent you {len(msgs)} messages while you work, oldest first:"
    body = "\n\n---\n\n".join(m.text.strip() for m in msgs)
    return (
        f"{head}\n\n{body}\n\n"
        "Take it into account from now on. It is really from the user (sent with `hadley tell`); it "
        "needs no reply unless it asks for one."
    )


def deliver(store: Store, job: Job) -> str | None:
    """Take the job's agent's undelivered messages and return them as text for the agent."""
    msgs = store.take_messages(job.run_id, job.agent, job.id)
    if not msgs:
        return None
    for m in msgs:
        first = " ".join(m.text.split())
        store.add_event(job.run_id, job.id, "message", f"got your message: {first[:120]}")
    return format_messages(msgs)


def hook_output(text: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": HOOK_EVENT, "additionalContext": text}})


def main(argv: list[str] | None = None) -> int:
    """The hook: print the job's new messages for Claude Code, or nothing. Never fails the tool call."""
    argv = sys.argv[1:] if argv is None else argv
    with contextlib.suppress(OSError, ValueError):
        sys.stdin.read()  # the hook's input (the tool call); not needed
    try:
        job_id = int(argv[argv.index("--job") + 1])
        store = Store()
        job = store.get_job(job_id)
        if job is None or job.status not in ("running", "waiting"):
            return 0
        text = deliver(store, job)
    except Exception:  # noqa: BLE001 - a broken inbox must never break the agent's work
        return 0
    if text:
        print(hook_output(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
