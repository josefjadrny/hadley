#!/usr/bin/env python3
"""A stand-in for the `claude` CLI used by the tests.

It speaks the same stream-json output and really calls the Hadley delegate
tool over MCP. Behaviour is driven by the task text:

  DELEGATE <agent> <task...>   call delegate (one line per call)
  ABANDON <agent> <task...>    call delegate but give up on it after 0.5 s (like a tool timeout)
  RELEASE                      let a waiting SLEEP agent finish
  AWAIT_RELEASED               wait until that agent has finished
  SLEEP ...                    (task prefix) wait for RELEASE before answering
  PLAN <text>                  call plan_write with <text> (`|` becomes a newline)
  ASK <question>               call ask_user with <question>
  LIMIT_ONCE ...               (task prefix) first attempt hits a usage limit
  FAIL_ONCE ...                (task prefix) first attempt fails with an error
  OVERFLOW_ONCE ...            (task prefix) first session runs out of context
  LONG_REPORT ...              (task prefix) return a 10,000-character report
  LATE_NOTE ...                (task prefix) after the report, a second turn (a background
                               task finished late) answers with a short note
  AWAIT_MESSAGE                make tool calls until Hadley's PostToolUse hook hands over a
                               message from the user (like an agent busy with its own work)
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

STATE = Path(os.environ["FAKE_CLAUDE_STATE"])


def out(obj):
    print(json.dumps(obj), flush=True)


def arg(name):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else None


async def call_tool(mcp_config: dict, tool: str, args: dict, timeout: float | None = None) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    srv = mcp_config["mcpServers"]["hadley"]
    params = StdioServerParameters(command=srv["command"], args=srv["args"], env={**os.environ, **srv.get("env", {})})
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        if timeout is not None:
            from datetime import timedelta

            try:
                await s.call_tool(tool, args, read_timeout_seconds=timedelta(seconds=timeout))
            except Exception:
                return "call abandoned"
            return "call returned"
        res = await s.call_tool(tool, args)
        return "".join(getattr(c, "text", "") for c in res.content)


def run_hook(tool: str) -> str | None:
    """Run the PostToolUse hooks from --settings like Claude Code does; return their added context."""
    settings = json.loads(arg("--settings") or "{}")
    added = []
    for group in settings.get("hooks", {}).get("PostToolUse", []):
        for hook in group.get("hooks", []):
            p = subprocess.run(
                hook["command"], shell=True, input=json.dumps({"tool_name": tool}), capture_output=True, text=True
            )
            if p.stdout.strip():
                added.append(json.loads(p.stdout)["hookSpecificOutput"]["additionalContext"])
    return "\n".join(added) or None


TEAM = """```yaml
agents:
  mother:
    purpose: Lead the game build.
    model: opus
    effort: high
    can_call: [builder, checker{extra_call}]
  builder:
    purpose: Build the game.
    model: sonnet
    effort: medium
  checker:
    purpose: Test the game in a browser.
    model: sonnet
    effort: medium
{extra}```"""


def propose_team(prompt):
    """Answer `hadley init`'s "let Mother propose a team" call."""
    changed = "wants changes" in prompt
    extra = "  sound-designer:\n    purpose: Make the sounds.\n    model: sonnet\n" if changed else ""
    if "IMAGES" in prompt and "does not want OpenAI" not in prompt:  # a task that needs pictures
        extra += "  artist:\n    purpose: Paint the game art.\n    model: sonnet\n    mcp: [openai]\n"
        extra += "    openai: Make the sprites with img-1, low quality, as .webp.\n"
    text = TEAM.format(extra_call=", sound-designer" if changed else "", extra=extra)
    if "artist:" in extra:
        text = text.replace("can_call: [builder, checker", "can_call: [builder, checker, artist")
        text = text.replace("```yaml\n", "```yaml\nopenai: Claude cannot paint; OpenAI makes the sprites.\n")
    out({"type": "result", "subtype": "success", "is_error": False, "result": text})


def main():
    prompt = sys.stdin.read()
    if "HADLEY_TEAM_PROPOSAL" in prompt:
        propose_team(prompt)
        return
    sid = arg("--resume") or arg("--session-id")
    resumed = "--resume" in sys.argv
    sysprompt = arg("--append-system-prompt") or ""
    m = re.search(r"the '([^']+)' agent", sysprompt)
    agent = m.group(1) if m else "?"
    STATE.mkdir(parents=True, exist_ok=True)
    task_file = STATE / f"{sid}.task"
    if not resumed:
        task_file.write_text(prompt)
    task = task_file.read_text()
    with (STATE / "calls.log").open("a") as fh:
        servers = json.loads(arg("--mcp-config") or '{"mcpServers": {}}')["mcpServers"]
        record = {
            "agent": agent,
            "sid": sid,
            "resumed": resumed,
            "prompt": prompt,
            "mcp": sorted(servers),
            "mcp_configs": servers,
            "strict_mcp": "--strict-mcp-config" in sys.argv,
            "allowed": arg("--allowedTools") or "",
            "timeouts": [os.environ.get("MCP_TOOL_TIMEOUT"), os.environ.get("CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT")],
            "api_key": os.environ.get("ANTHROPIC_API_KEY"),
            "auth_token": os.environ.get("ANTHROPIC_AUTH_TOKEN"),
            "openai_key": os.environ.get("OPENAI_API_KEY"),
            "settings": json.loads(arg("--settings") or "{}"),
        }
        fh.write(json.dumps(record) + "\n")

    out({"type": "system", "subtype": "init", "session_id": sid})

    flag = STATE / f"{sid}.limited"
    if task.startswith("LIMIT_ONCE") and not flag.exists():
        flag.write_text("1")
        out(
            {
                "type": "rate_limit_event",
                "session_id": sid,
                "rate_limit_info": {
                    "status": "rejected",
                    "resetsAt": int(time.time()) + 3,  # far enough ahead that the engine really pauses
                    "rateLimitType": "five_hour",
                },
            }
        )
        out(
            {
                "type": "result",
                "subtype": "success",
                "is_error": True,
                "session_id": sid,
                "result": "You've hit your limit · resets soon",
            }
        )
        sys.exit(1)

    flag = STATE / f"{sid}.failed"
    if task.startswith("FAIL_ONCE") and not flag.exists():
        flag.write_text("1")
        out(
            {
                "type": "result",
                "subtype": "error_during_execution",
                "is_error": True,
                "session_id": sid,
                "result": "boom",
            }
        )
        sys.exit(1)

    flag = STATE / "overflowed"
    if task.startswith("OVERFLOW_ONCE") and not flag.exists():
        flag.write_text(sid)
        out(
            {
                "type": "result",
                "subtype": "success",
                "is_error": True,
                "session_id": sid,
                "result": "Prompt is too long",
            }
        )
        sys.exit(1)

    if task.startswith("SLEEP") and not resumed:
        deadline = time.time() + 30
        while not (STATE / "release").exists() and time.time() < deadline:
            time.sleep(0.1)
        (STATE / "released").write_text("1")

    reports = []
    mcp_cfg = arg("--mcp-config")
    allowed = arg("--allowedTools") or ""
    for line in [] if resumed else task.splitlines():  # a resumed agent does not redo its calls
        if line.startswith("PLAN "):
            if "mcp__hadley__plan_write" not in allowed:
                reports.append("no plan tool")
                continue
            reports.append(
                asyncio.run(call_tool(json.loads(mcp_cfg), "plan_write", {"plan": line[5:].replace("|", "\n")}))
            )
            if "pauses the run" in reports[-1]:
                break  # like Mother: end the turn and wait for approval
        if line.startswith("ASK "):
            if "mcp__hadley__ask_user" not in allowed:
                reports.append("no ask tool")
                continue
            reports.append(asyncio.run(call_tool(json.loads(mcp_cfg), "ask_user", {"question": line[4:]})))
            break  # like Mother: end the turn and wait for the answer
        if line == "AWAIT_MESSAGE":
            deadline = time.time() + 30
            while time.time() < deadline:
                got = run_hook("Bash")
                if got:
                    reports.append("hook: " + " ".join(got.split()))
                    break
                time.sleep(0.1)
        if line == "RELEASE":
            (STATE / "release").write_text("1")
        if line == "AWAIT_RELEASED":
            deadline = time.time() + 30
            while not (STATE / "released").exists() and time.time() < deadline:
                time.sleep(0.1)
            time.sleep(2)  # the engine records the job as done once its process exits
        if line.startswith("ABANDON "):
            _, callee, sub = line.split(" ", 2)
            args = {"agent": callee, "task": sub}
            reports.append(asyncio.run(call_tool(json.loads(mcp_cfg), "delegate", args, timeout=0.5)))
        if line.startswith("DELEGATE "):
            _, callee, sub = line.split(" ", 2)
            out(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "name": "mcp__hadley__delegate",
                                "input": {"agent": callee, "task": sub},
                            }
                        ]
                    },
                }
            )
            if "mcp__hadley__delegate" not in allowed:
                reports.append("no delegate tool")
                continue
            reports.append(asyncio.run(call_tool(json.loads(mcp_cfg), "delegate", {"agent": callee, "task": sub})))
            got = run_hook("mcp__hadley__delegate")
            if got:
                reports.append("hook: " + " ".join(got.split()))

    usage = {
        "input_tokens": 5,
        "cache_read_input_tokens": 40_000,
        "cache_creation_input_tokens": 9_995,
        "output_tokens": 0,
    }
    out(
        {
            "type": "assistant",
            "message": {
                "model": "fake-model",
                "usage": usage,
                "content": [{"type": "text", "text": f"{agent} working"}],
            },
        }
    )
    if reports:  # what the tool calls returned, for tests that look past the final result
        with (STATE / "reports.log").open("a") as fh:
            fh.write(json.dumps({"agent": agent, "sid": sid, "reports": reports}) + "\n")
    result = f"{agent} done: {task.splitlines()[0][:40]}"
    if reports:
        result += " | " + " | ".join(reports)
    if task.startswith("LONG_REPORT"):
        result += " " + "x" * 10_000
    if resumed:
        result += " | resumed with: " + " ".join(prompt.split())[:300]
    out(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "session_id": sid,
            "result": result,
            "total_cost_usd": 0.01,
            "modelUsage": {
                "fake-model": {"costUSD": 0.01, "contextWindow": 200_000},
                "fake-small": {"costUSD": 0.0001, "contextWindow": 100_000},
            },
        }
    )
    if task.startswith("LATE_NOTE"):
        out({"type": "assistant", "message": {"content": [{"type": "text", "text": "late note"}]}})
        out(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "session_id": sid,
                "result": "That notification is for an earlier command; nothing to redo.",
                "total_cost_usd": 0.02,
            }
        )


if __name__ == "__main__":
    main()
