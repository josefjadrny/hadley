#!/usr/bin/env python3
"""A stand-in for the `claude` CLI used by the tests.

It speaks the same stream-json output and really calls the Hadley delegate
tool over MCP. Behaviour is driven by the task text:

  DELEGATE <agent> <task...>   call delegate (one line per call)
  LIMIT_ONCE ...               (task prefix) first attempt hits a usage limit
  FAIL_ONCE ...                (task prefix) first attempt fails with an error
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

STATE = Path(os.environ["FAKE_CLAUDE_STATE"])


def out(obj):
    print(json.dumps(obj), flush=True)


def arg(name):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else None


async def call_delegate(mcp_config: dict, agent: str, task: str) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    srv = mcp_config["mcpServers"]["hadley"]
    params = StdioServerParameters(command=srv["command"], args=srv["args"], env={**os.environ, **srv.get("env", {})})
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        res = await s.call_tool("delegate", {"agent": agent, "task": task})
        return "".join(getattr(c, "text", "") for c in res.content)


def main():
    prompt = sys.stdin.read()
    sid = arg("--resume") or arg("--session-id")
    resumed = "--resume" in sys.argv
    sysprompt = arg("--append-system-prompt") or ""
    m = re.search(r"You are the '([^']+)' agent", sysprompt)
    agent = m.group(1) if m else "?"
    STATE.mkdir(parents=True, exist_ok=True)
    task_file = STATE / f"{sid}.task"
    if not resumed:
        task_file.write_text(prompt)
    task = task_file.read_text()
    with (STATE / "calls.log").open("a") as fh:
        fh.write(json.dumps({"agent": agent, "sid": sid, "resumed": resumed, "prompt": prompt}) + "\n")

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
                    "resetsAt": int(time.time()) + 1,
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

    reports = []
    mcp_cfg = arg("--mcp-config")
    for line in [] if resumed else task.splitlines():  # a resumed agent does not redo its calls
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
            if not mcp_cfg:
                reports.append("no delegate tool")
                continue
            reports.append(asyncio.run(call_delegate(json.loads(mcp_cfg), callee, sub)))

    out({"type": "assistant", "message": {"content": [{"type": "text", "text": f"{agent} working"}]}})
    result = f"{agent} done: {task.splitlines()[0][:40]}"
    if reports:
        result += " | " + " | ".join(reports)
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
        }
    )


if __name__ == "__main__":
    main()
