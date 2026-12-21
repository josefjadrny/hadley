"""Claude Code provider: runs the official `claude` CLI in headless mode.

Hadley never sees or stores credentials. It starts the unmodified `claude`
binary, which signs in through Anthropic's own flow (your subscription or your
ANTHROPIC_API_KEY), and reads its stream-json output.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import re
import shutil
import signal
import time

from .base import AgentSpec, EventSink, Outcome

# Delegated work can take hours (and may wait out a usage window), so the
# delegate tool call must not time out on the Claude Code side. Two limits apply:
# MCP_TOOL_TIMEOUT is the wall-clock limit per call (Claude Code caps it at
# 2^31-1 ms, about 24 days), and CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT cuts a
# stdio tool call off after 30 minutes without output unless set to 0 (off).
MCP_TOOL_TIMEOUT_MS = str(2**31 - 1)
MCP_TIMEOUT_ENV = {"MCP_TOOL_TIMEOUT": MCP_TOOL_TIMEOUT_MS, "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT": "0"}

_LIMIT_RE = re.compile(
    r"(usage limit|rate limit|hit your limit|limit reached|out of (extra )?usage|resets? at|resets \d)",
    re.IGNORECASE,
)
# The conversation no longer fits the model's context, even after compaction.
_CONTEXT_RE = re.compile(
    r"(prompt is too long|context (window|length) (exceeded|is full)|exceeds? the (model's )?context|"
    r"maximum context length|too many tokens|conversation (is )?too long)",
    re.IGNORECASE,
)
_EPOCH_RE = re.compile(r"\|(\d{10})\b")
# An API key whose account has no credit left: retrying cannot help.
_CREDIT_RE = re.compile(r"(credit balance is too low|insufficient (credit|funds)|billing)", re.IGNORECASE)
_AUTH_RE = re.compile(r"(not logged in|please run /login|invalid api key|authentication)", re.IGNORECASE)


def _short(value, n: int = 160) -> str:
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _context_report(message: dict) -> str | None:
    """A `usage` event for one assistant message: how full the context is now.

    Everything the model read (fresh, cached and cache-written input) plus what it
    wrote is in the context of the next turn.
    """
    u = message.get("usage")
    if not isinstance(u, dict):
        return None
    keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
    tokens = sum(int(u.get(k) or 0) for k in keys)
    if not tokens:
        return None
    return json.dumps({"model": message.get("model"), "tokens": tokens})


def _window_report(result: dict, answered: str | None = None) -> str | None:
    """A `usage` event with the context window, which the CLI reports only in `result`.

    `answered` is the model of the agent's last message. `modelUsage` covers the whole
    conversation, so after a model change the old one can still have the highest cost.
    """
    per_model = result.get("modelUsage")
    if not isinstance(per_model, dict) or not per_model:
        return None
    mine = {m: i for m, i in per_model.items() if answered and m.split("[")[0] == answered.split("[")[0]}
    # else: the agent's own model did most of the work; side calls (a small model for titles) did little
    model, info = max((mine or per_model).items(), key=lambda kv: float((kv[1] or {}).get("costUSD") or 0))
    model = answered or model
    window = (info or {}).get("contextWindow")
    return json.dumps({"model": model, "window": int(window)}) if window else None


class ClaudeCodeProvider:
    name = "claude-code"

    def __init__(self, binary: str | None = None):
        self.binary = binary or os.environ.get("HADLEY_CLAUDE_BIN") or "claude"

    def check(self) -> tuple[bool, str]:
        path = shutil.which(self.binary)
        if not path:
            return False, (
                f"`{self.binary}` not found. Install Claude Code "
                "(https://code.claude.com) and sign in by running `claude` once."
            )
        return True, f"claude CLI at {path}"

    def build_command(self, spec: AgentSpec, *, session_id: str | None, resume: bool) -> list[str]:
        a = spec.agent
        cmd = [self.binary, "-p", "--output-format", "stream-json", "--verbose"]
        if session_id:
            cmd += ["--resume", session_id] if resume else ["--session-id", session_id]
        if a.model:
            cmd += ["--model", a.model]
        if a.effort:
            cmd += ["--effort", a.effort]
        if a.context_window is not None:
            cmd += ["--autocompact", str(a.context_window)]
        if a.permission_mode:
            cmd += ["--permission-mode", a.permission_mode]
        if spec.system_prompt:
            cmd += ["--append-system-prompt", spec.system_prompt]
        allowed = list(a.allowed_tools)
        servers = dict(spec.mcp_servers)
        if spec.mcp_server:
            servers["hadley"] = spec.mcp_server
            allowed += spec.mcp_tools
        allowed += [f"mcp__{name}" for name in spec.mcp_servers]  # all tools of the agent's servers
        if servers:
            cmd += ["--mcp-config", json.dumps({"mcpServers": servers})]
        if not spec.inherit_mcp:
            cmd.append("--strict-mcp-config")  # only the servers above, not the user's own
        if allowed:
            cmd += ["--allowedTools", ",".join(allowed)]
        denied = list(a.disallowed_tools) + self.protect_rules(spec.protected_dirs)
        if denied:
            cmd += ["--disallowedTools", *denied]
        if spec.plugin_dir:
            cmd += ["--plugin-dir", str(spec.plugin_dir)]
        if spec.inbox_command:
            # added to the user's own settings, not replacing them
            hook = {"type": "command", "command": spec.inbox_command}
            cmd += ["--settings", json.dumps({"hooks": {"PostToolUse": [{"matcher": "*", "hooks": [hook]}]}})]
        return cmd

    @staticmethod
    def protect_rules(dirs) -> list[str]:
        """Claude Code permission rules that keep the file tools out of `dirs`.

        A `//` prefix makes the path absolute. This stops accidental reads and edits; it is
        not a sandbox, since a shell command could still reach the folder.
        """
        rules = []
        for d in dirs:
            pattern = "/" + str(d).rstrip("/") + "/**"
            rules += [f"Read({pattern})", f"Edit({pattern})", f"Write({pattern})"]
        return rules

    async def run(
        self, spec: AgentSpec, prompt: str, *, session_id: str | None, resume: bool, emit: EventSink
    ) -> Outcome:
        async def say(kind: str, text: str) -> None:
            r = emit(kind, text)
            if inspect.isawaitable(r):
                await r

        cmd = self.build_command(spec, session_id=session_id, resume=resume)
        env = {k: v for k, v in os.environ.items() if k not in spec.unset_env}
        env.update({**spec.env, **MCP_TIMEOUT_ENV})
        spec.workdir.mkdir(parents=True, exist_ok=True)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(spec.workdir),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,
            start_new_session=True,  # own process group, so we can stop its children too
        )
        assert proc.stdin and proc.stdout and proc.stderr
        proc.stdin.write(prompt.encode())
        await proc.stdin.drain()
        proc.stdin.close()

        stderr_chunks: list[bytes] = []

        async def read_stderr() -> None:
            while chunk := await proc.stderr.read(4096):
                stderr_chunks.append(chunk)
                del stderr_chunks[:-64]

        stderr_task = asyncio.create_task(read_stderr())
        sid = session_id
        answered: str | None = None  # the model of the agent's last message
        results: list[dict] = []
        rejected_reset: float | None = None
        limit_seen = False

        try:
            async for raw in proc.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    await say("raw", _short(line, 400))
                    continue
                t = evt.get("type")
                sid = evt.get("session_id") or sid
                if t == "system" and evt.get("subtype") == "init":
                    await say("session", sid or "")
                elif t == "assistant":
                    msg = evt.get("message") or {}
                    # a subagent's messages have their own model and context: not this agent's
                    if not evt.get("parent_tool_use_id") and (u := _context_report(msg)) is not None:
                        answered = msg.get("model") or answered
                        await say("usage", u)
                    for block in msg.get("content") or []:
                        bt = block.get("type")
                        if bt == "text" and block.get("text", "").strip():
                            await say("text", block["text"].strip())
                        elif bt == "tool_use":
                            name = block.get("name", "?")
                            if name != "mcp__hadley__delegate":  # Hadley logs delegations itself
                                await say("tool", f"{name} {_short(block.get('input') or {})}")
                elif t == "rate_limit_event":
                    info = evt.get("rate_limit_info") or {}
                    if info.get("status") == "rejected":
                        limit_seen = True
                        if info.get("resetsAt"):
                            rejected_reset = float(info["resetsAt"])
                        await say("limit", f"usage limit reached ({info.get('rateLimitType') or 'window'})")
                elif t == "result":
                    results.append(evt)
                    if (w := _window_report(evt, answered)) is not None:
                        await say("usage", w)
        except asyncio.CancelledError:
            await self._stop(proc)
            stderr_task.cancel()
            raise

        await proc.wait()
        await stderr_task
        stderr = b"".join(stderr_chunks).decode("utf-8", "replace").strip()
        return self._outcome(self._merge_results(results), sid, proc.returncode, stderr, limit_seen, rejected_reset)

    @staticmethod
    def _merge_results(results: list[dict]) -> dict | None:
        """Fold the `result` events of one `claude -p` process into one.

        A process normally emits one result. It emits more when a background task
        (a shell command, a subagent) finishes after the agent's answer: Claude Code
        wakes the agent for another turn, and that turn's short reply is the last
        result. The real report is the first successful one, so it leads and the
        later replies follow it as notes. Status (error, limit) comes from the last
        event; cost is the highest total seen.
        """
        if len(results) <= 1:
            return results[0] if results else None
        last = results[-1]
        texts = [
            (e.get("result") or "").strip()
            for e in results
            if not e.get("is_error") and e.get("subtype", "success") == "success"
        ]
        texts = [t for t in texts if t]
        merged = dict(last)
        if texts:
            report, notes = texts[0], [t for t in texts[1:] if t != texts[0]]
            merged["result"] = "\n\n".join(
                [report] + [f"[Later note from the agent, written after its report]\n{n}" for n in notes]
            )
        costs = [float(e.get("total_cost_usd") or 0.0) for e in results]
        merged["total_cost_usd"] = max(costs)
        return merged

    @staticmethod
    def _outcome(
        result_evt: dict | None,
        sid: str | None,
        code: int | None,
        stderr: str,
        limit_seen: bool,
        rejected_reset: float | None,
    ) -> Outcome:
        cost = float((result_evt or {}).get("total_cost_usd") or 0.0)
        text = (result_evt or {}).get("result") or ""
        is_error = bool((result_evt or {}).get("is_error")) or result_evt is None or code not in (0, None)
        if result_evt and not is_error and result_evt.get("subtype", "success") == "success":
            return Outcome("done", session_id=sid, result=text, cost_usd=cost)

        blob = f"{text}\n{stderr}"
        if not limit_seen and _CONTEXT_RE.search(blob):
            return Outcome("context", session_id=sid, error=_short(blob.strip(), 400), cost_usd=cost)
        if limit_seen or _LIMIT_RE.search(blob):
            reset = rejected_reset
            if reset is None and (m := _EPOCH_RE.search(blob)):
                reset = float(m.group(1))
            return Outcome("limit", session_id=sid, error=_short(blob.strip(), 400), reset_at=reset, cost_usd=cost)
        if _CREDIT_RE.search(blob):
            msg = (
                "The Anthropic API account has no credit left. Add credit at https://console.anthropic.com "
                "(Billing), then `hadley resume`."
            )
            return Outcome("error", session_id=sid, error=msg, cost_usd=cost)
        if _AUTH_RE.search(blob):
            msg = "Claude Code is not signed in. Run `claude` once and log in, then resume."
            return Outcome("error", session_id=sid, error=msg, cost_usd=cost)
        detail = text or stderr or f"claude exited with code {code}"
        sub = (result_evt or {}).get("subtype")
        if sub and sub != "success":
            detail = f"{sub}: {detail}"
        return Outcome("error", session_id=sid, error=_short(detail, 600), cost_usd=cost)

    @staticmethod
    async def _stop(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.time() + 10
        while proc.returncode is None and time.time() < deadline:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), 0.5)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
