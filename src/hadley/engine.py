"""The engine: picks up jobs from the store and runs them through providers.

Everything the engine knows is in the database, so it can be stopped at any
moment (reboot, Ctrl-C, `hadley pause`, a usage limit) and pick up where it left
off. A job whose process is gone is resumed in the same Claude session.

v1 runs delegation sequentially: within a run, at most one job is actively
working; its ancestors are `waiting` on their delegate calls. A job with an
unfinished child is never started or finished: it waits, and resumes with the
child's report once the child is done.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shlex
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from . import apikey, inbox, paths, project_files, prompts
from .config import Project, Skill, mcp_launch_config, parse_project
from .mcp_server import NOT_READY, TEAM_REASON, tools_for
from .providers import AgentSpec, Outcome, get_provider
from .store import JOB_FINAL, Job, Run, Store

API_RATE_LIMIT_WAIT = 120  # seconds before an agent on an API key tries again after a rate limit

Echo = Callable[[Run, Job | None, str, str], None]


class EngineLocked(RuntimeError):
    pass


# Locks are flock()s on files, so they vanish when their process dies.
# - one lock per run: whoever holds it (the daemon or a foreground `hadley run`) works on
#   that run. Several engines can run side by side, each on different runs.
# - one daemon lock: only one background service per HADLEY_HOME.


def try_lock(path: Path):
    fh = open(path, "a+")  # noqa: SIM115 - held open for as long as the lock is needed
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def _is_locked(path: Path) -> bool:
    if not path.exists():
        return False
    fh = try_lock(path)
    if fh is None:
        return True
    fh.close()
    return False


def acquire_daemon_lock():
    fh = try_lock(paths.daemon_lock_path())
    if fh is None:
        raise EngineLocked("the Hadley service (`hadley daemon`) is already running")
    return fh


def daemon_running() -> bool:
    return _is_locked(paths.daemon_lock_path())


def run_claimed(run_id: int) -> bool:
    """Is some Hadley process working on this run right now?"""
    return _is_locked(paths.run_lock_path(run_id))


def build_plugin_dir(run_id: int, agent_name: str, skills: list[Path]) -> Path | None:
    """Expose an agent's skill folders to Claude Code as a session-only plugin (in Hadley's state)."""
    if not skills:
        return None
    root = paths.run_dir(run_id) / "plugins" / agent_name
    (root / ".claude-plugin").mkdir(parents=True, exist_ok=True)
    (root / ".claude-plugin" / "plugin.json").write_text(
        json.dumps(
            {
                "name": f"hadley-{agent_name}",
                "version": "0.0.0",
                "description": f"Skills for the Hadley agent '{agent_name}'",
            },
            indent=2,
        )
    )
    # Copy (not link) the skills: agents are denied file access inside .hadley/, and Claude Code
    # resolves links, so a linked skill could load SKILL.md but not read its other files.
    # A fresh copy at every agent start also picks up edits to the skills.
    skills_dir = root / "skills"
    if skills_dir.is_symlink() or skills_dir.is_file():
        skills_dir.unlink()
    elif skills_dir.exists():
        shutil.rmtree(skills_dir)
    skills_dir.mkdir()
    for src in skills:
        shutil.copytree(src, skills_dir / src.name, symlinks=False)
    return root


def inbox_command(job_id: int) -> str:
    """The PostToolUse hook that hands an agent the user's messages (see `inbox`)."""
    return shlex.join(
        ["env", f"HADLEY_HOME={paths.home()}", sys.executable, "-m", "hadley.inbox", "--job", str(job_id)]
    )


class Engine:
    def __init__(
        self,
        store: Store | None = None,
        *,
        only_run: int | None = None,
        stop_when_idle: bool = False,
        echo: Echo | None = None,
        poll: float = 1.0,
        limit_grace: float = 60.0,
        retry_backoff: float = 10.0,
        run_lock=None,
    ):
        self.store = store or Store()
        self.only_run = only_run
        self.stop_when_idle = stop_when_idle
        self.echo = echo
        self.poll = poll
        self.limit_grace = limit_grace  # seconds to wait past a reported reset time
        self.retry_backoff = retry_backoff
        self.tasks: dict[int, asyncio.Task] = {}
        self.task_run: dict[int, int] = {}
        self.run_locks: dict[int, object] = {}  # runs this engine works on
        if run_lock is not None and only_run is not None:
            self.run_locks[only_run] = run_lock  # claimed by the caller before the run was visible
        self._stopping = False

    # ---- main loop -------------------------------------------------------

    async def serve(self) -> None:
        try:
            while not self._stopping:
                runs = [r for r in self._runs() if self._claim(r.id)]
                if self.only_run is not None and self.stop_when_idle and self._runs() and not runs:
                    break  # another process works on this run
                for run in runs:
                    self._tick(run)
                self._reap_inactive()
                self._release_finished()
                if self.stop_when_idle and not runs and not self.tasks:
                    break
                if self.only_run is not None and self.stop_when_idle:
                    r = self.store.get_run(self.only_run)
                    if r and r.status == "paused" and not self.tasks and r.paused_until is None:
                        self._log(r, None, "info", self._pause_text(r))
                        break  # manual pause: return control to the user
                await asyncio.sleep(self.poll)
        finally:
            await self.shutdown()

    def stop(self) -> None:
        self._stopping = True

    async def shutdown(self) -> None:
        tasks = list(self.tasks.values())
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for fh in self.run_locks.values():
            fh.close()
        self.run_locks.clear()

    def _claim(self, run_id: int) -> bool:
        if run_id in self.run_locks:
            return True
        fh = try_lock(paths.run_lock_path(run_id))
        if fh is None:
            return False
        self.run_locks[run_id] = fh
        return True

    def _release_finished(self) -> None:
        busy = set(self.task_run.values())
        for run_id in list(self.run_locks):
            run = self.store.get_run(run_id)
            if run_id not in busy and (run is None or run.status in ("done", "failed", "cancelled")):
                self.run_locks.pop(run_id).close()

    def _runs(self) -> list[Run]:
        if self.only_run is not None:
            r = self.store.get_run(self.only_run)
            return [r] if r and r.status in ("queued", "running", "paused") else []
        return self.store.list_runs(active_only=True, limit=1000)

    def _reap_inactive(self) -> None:
        """Stop processes of runs that were paused or cancelled from outside."""
        for job_id, task in list(self.tasks.items()):
            run = self.store.get_run(self.task_run[job_id])
            if run is None or run.status not in ("queued", "running"):
                task.cancel()

    # ---- per-run scheduling ---------------------------------------------

    def _tick(self, run: Run) -> None:
        now = time.time()
        if run.status == "paused":
            if run.paused_until is not None and now >= run.paused_until:
                self.store.update_run(run.id, status="running", paused_until=None, pause_reason=None)
                self._log(run, None, "info", "usage window reopened, resuming")
            return
        if run.status == "queued":
            self.store.update_run(run.id, status="running")
        if run.team_state == "planning" and run.plan_state in ("approved", "active"):
            # the plan is approved but nobody has chosen the team yet: wait for the user
            self.store.update_run(run.id, status="paused", paused_until=None, pause_reason=TEAM_REASON)
            self._log(run, None, "info", TEAM_REASON)
            return

        jobs = self.store.jobs_for_run(run.id)
        root = jobs[0]
        if root.status in JOB_FINAL:
            if not self.tasks_for(run.id):
                self._finish_run(run, root)
            return

        for j in jobs:
            if j.status in ("running", "waiting") and j.id not in self.tasks:
                self._recover_orphan(run, j)

        jobs = self.store.jobs_for_run(run.id)
        if any(j.status == "running" for j in jobs):
            return  # sequential: someone is already working
        for j in jobs:
            if j.status != "queued":
                continue
            if self._has_unfinished_children(j.id):
                # e.g. Mother after a usage-limit pause, while her delegate is still queued: the
                # child goes first, then she resumes with its report
                self.store.update_job(j.id, status="waiting")
                continue
            self._start(run, j)
            return

    def _has_unfinished_children(self, job_id: int) -> bool:
        return any(k.status not in JOB_FINAL for k in self.store.children(job_id))

    def tasks_for(self, run_id: int) -> list[int]:
        return [j for j, r in self.task_run.items() if r == run_id]

    def _recover_orphan(self, run: Run, job: Job) -> None:
        """A job is marked active but no process exists (restart, pause, crash)."""
        kids = self.store.children(job.id)
        if any(k.status not in JOB_FINAL for k in kids):
            if job.status != "waiting":
                self.store.update_job(job.id, status="waiting")
            return  # still waiting on a child; resume once it finishes
        undelivered = [k for k in kids if not k.delivered]
        if undelivered:
            project = parse_project(run.config)
            note = "\n\n---\n\n".join(
                prompts.resume_after_child(
                    project.label(k.agent),
                    k.status,
                    k.result and prompts.clip_report(k.result, project.limits.max_report_chars),
                    k.error,
                )
                for k in undelivered
            )
            for k in undelivered:
                self.store.update_job(k.id, delivered=1)
        else:
            note = prompts.resume_after_interrupt(job.parent_id is None)
        if job.session_id:
            self.store.update_job(job.id, status="queued", resume_note=note)
        else:
            self.store.update_job(job.id, status="queued")  # never started: fresh (keeps a fresh-start note)

    def _finish_run(self, run: Run, root: Job) -> None:
        status = "done" if root.status == "done" else "failed"
        self.store.update_run(run.id, status=status, result=root.result, error=root.error)
        try:
            project_files.archive_run(self.store.get_run(run.id))
        except OSError as e:
            self._log(run, None, "error", f"could not archive the run in .hadley/runs: {e}")
        self._log(run, None, "info", f"run {status}")

    @staticmethod
    def _pause_text(run: Run) -> str:
        if run.paused_until:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(run.paused_until))
            return f"paused ({run.pause_reason or 'paused'}) until {when}"
        if run.pause_reason and run.pause_reason != "paused by user":
            return f"paused: {run.pause_reason}"
        return "paused (resume with `hadley resume`)"

    # ---- running one job -------------------------------------------------

    def _start(self, run: Run, job: Job) -> None:
        task = asyncio.create_task(self._run_job(run, job))
        self.tasks[job.id] = task
        self.task_run[job.id] = run.id

        def _done(_t: asyncio.Task, job_id: int = job.id) -> None:
            self.tasks.pop(job_id, None)
            self.task_run.pop(job_id, None)

        task.add_done_callback(_done)

    def _spec(self, run: Run, project: Project, job: Job) -> AgentSpec:
        agent = project.agents[job.agent]
        hadley_dir = project_files.hadley_dir_of(run)
        skill_dirs = [(hadley_dir / s.path).resolve() for s in agent.skills if isinstance(s, Skill)]
        is_root = job.parent_id is None
        planning = is_root and run.team_state == "planning"
        no_delegate = is_root and run.team_state in NOT_READY
        tools = tools_for(is_root, [] if no_delegate else agent.can_call, project.interactive)
        server = None
        if tools:
            server = {
                "type": "stdio",
                "command": sys.executable,
                "args": ["-m", "hadley", "mcp-serve", "--job", str(job.id)],
                "env": {"HADLEY_HOME": str(paths.home())},
            }
        environ = paths.mcp_environ()
        auth = apikey.resolve(agent.auth)
        auth_set, auth_unset, problem = apikey.auth_env(auth, environ)
        if problem:
            raise ValueError(problem)
        self.store.set_job_auth(job.id, auth)  # so the cost shown says whether it was billed
        own_servers = {name: mcp_launch_config(name, project.mcp_servers[name], environ) for name in agent.mcp}
        for cfg in own_servers.values():
            if cfg.get("command") == sys.executable and cfg.get("args", [])[:2] == ["-m", "hadley"]:
                # Hadley's own servers (openai-mcp) record their usage against this job
                cfg["env"] = {**self._job_env(run, job), "HADLEY_HOME": str(paths.home()), **cfg["env"]}
        return AgentSpec(
            name=job.agent,
            agent=agent,
            system_prompt=prompts.system_prompt(project, job.agent, planning=planning),
            workdir=Path(run.workdir),
            skill_dirs=skill_dirs,
            plugin_dir=build_plugin_dir(run.id, job.agent, skill_dirs),
            mcp_server=server,
            mcp_tools=tools,
            mcp_servers=own_servers,
            inherit_mcp=agent.inherit_mcp,
            protected_dirs=[hadley_dir],
            env={**self._job_env(run, job), **auth_set},
            inbox_command=inbox_command(job.id),
            unset_env=[*auth_unset, *apikey.HIDDEN_FROM_AGENTS],
        )

    def _notes_for_mother(self, run: Run) -> list[str]:
        """Apply the user's decisions since Mother's last turn; return what to tell her, in order."""
        notes = []
        r = self.store.get_run(run.id)
        if r.plan_feedback:
            # the user did not approve the plan and said what to change: Mother revises it
            notes.append(prompts.plan_changes_requested(r.plan_feedback))
            self.store.update_run(r.id, plan_feedback=None, plan_state=None)
        if r.team_state == "assigning" and r.plan_state == "approved":
            # the user confirmed who does which step: the work starts
            notes.append(prompts.ASSIGNMENTS_CONFIRMED)
            self.store.update_run(r.id, plan_state="active", team_state="ready")
        elif r.plan_state == "approved":
            # the user approved Mother's plan (maybe after editing it)
            notes.append(prompts.PLAN_APPROVED)
            self.store.update_run(r.id, plan_state="active")
        if r.team_state == "chosen":
            # the user chose Mother's team after approving the plan: introduce it
            notes.append(prompts.team_ready(parse_project(r.config)))
            self.store.update_run(r.id, team_state="assigning")
        if r.answer is not None:
            # the user answered Mother's question
            notes.append(prompts.user_answered(r.question or "", r.answer))
            self.store.update_run(r.id, question=None, answer=None)
        return notes

    async def _run_job(self, run: Run, job: Job) -> None:
        # first move Mother's run state on (what the user decided while she waited), so her
        # tools and instructions below match it, and collect what she needs to be told
        notes = self._notes_for_mother(run) if job.parent_id is None else []
        run = self.store.get_run(run.id)
        project = parse_project(run.config)
        agent = project.agents.get(job.agent)
        problem = apikey.auth_env(apikey.resolve(agent.auth))[2] if agent else None
        if problem:
            # nothing is lost: the job waits until the user sets a key and resumes
            self.store.update_job(job.id, status="queued")
            self.store.update_run(run.id, status="paused", paused_until=None, pause_reason="no API key")
            self._log(run, job, "error", f"{problem}, then `hadley resume {run.id}`")
            return
        try:
            spec = self._spec(run, project, job)
            provider = get_provider(spec.agent.provider)
        except Exception as e:  # bad config should fail the job, not the engine
            self.store.update_job(job.id, status="failed", error=str(e), finished_at=time.time())
            self._log(run, job, "error", str(e))
            return

        if job.session_id:
            resume, session_id = True, job.session_id
            prompt = job.resume_note or prompts.resume_after_interrupt(job.parent_id is None)
        else:
            # a fresh session; resume_note holds the task plus a hand-off after a context overflow
            resume, session_id, prompt = False, str(uuid.uuid4()), job.resume_note or job.task
        message = inbox.deliver(self.store, job)  # what the user sent while the agent was not working
        prompt = "\n\n".join([*notes, *([message] if message else []), prompt])

        self.store.update_job(
            job.id,
            status="running",
            started_at=job.started_at or time.time(),
            attempts=job.attempts + 1,
            resume_note=None,
        )
        self._log(run, job, "start", ("resuming " if resume else "starting ") + project.label(job.agent))

        seen_session = False

        def emit(kind: str, text: str) -> None:
            nonlocal seen_session
            if not seen_session:
                # the session exists once the CLI produced output; from now on we resume it
                self.store.update_job(job.id, session_id=session_id)
                seen_session = True
            if kind == "usage":
                self._record_usage(job, text)
            elif kind != "session":
                self._log(run, job, kind, text)

        try:
            outcome = await provider.run(spec, prompt, session_id=session_id, resume=resume, emit=emit)
        except asyncio.CancelledError:
            raise  # paused/cancelled/shutdown: state stays as is, recovery handles it
        except Exception as e:
            outcome = Outcome("error", session_id=session_id if seen_session else None, error=repr(e))

        await self._handle_outcome(run, project, job, outcome, seen_session)

    async def _handle_outcome(self, run: Run, project: Project, job: Job, out: Outcome, seen_session: bool) -> None:
        job = self.store.get_job(job.id)
        cost = job.cost_usd + out.cost_usd
        sid = out.session_id if seen_session else None
        now = time.time()

        run_now = self.store.get_run(run.id)
        waiting_on_user = run_now.plan_state == "pending" or (run_now.question and run_now.answer is None)
        if out.kind == "done" and job.parent_id is None and (waiting_on_user or run_now.answer is not None):
            # Mother ended her turn after writing the plan or asking a question: wait for the user, then
            # resume her
            self.store.update_job(job.id, status="queued", cost_usd=cost, session_id=sid or job.session_id)
            return

        if out.kind == "done" and self.store.pending_children(job.id):
            # the agent ended its turn although a child is still working or its report never reached
            # it (a cut-off delegate call): wait for the child, then resume with the report
            self.store.update_job(job.id, status="waiting", cost_usd=cost, session_id=sid or job.session_id)
            names = ", ".join(project.alias(k.agent) for k in self.store.pending_children(job.id))
            self._log(run, job, "info", f"{project.alias(job.agent)} will continue with the report of {names}")
            return

        if out.kind == "done":
            self.store.update_job(
                job.id,
                status="done",
                result=out.result,
                error=None,
                cost_usd=cost,
                finished_at=now,
                session_id=sid or job.session_id,
            )
            self._log(run, job, "done", f"{project.alias(job.agent)} finished")
            return

        if out.kind == "limit" and project.limits.on_usage_limit == "pause":
            on_api = (
                apikey.resolve(project.agents[job.agent].auth) == "api_key" if job.agent in project.agents else False
            )
            # an API key has no usage window, only short rate limits (Claude Code already retried them)
            wait = API_RATE_LIMIT_WAIT if on_api else project.limits.limit_retry_minutes * 60
            until = (out.reset_at + self.limit_grace) if out.reset_at else now + wait
            self.store.update_job(
                job.id,
                status="queued",
                cost_usd=cost,
                resume_note=prompts.resume_after_interrupt(job.parent_id is None) if sid else job.resume_note,
                session_id=sid,
                attempts=max(0, job.attempts - 1),
            )
            reason = "API rate limit" if on_api else "usage limit"
            self.store.update_run(run.id, status="paused", paused_until=until, pause_reason=reason)
            self._log(run, job, "limit", self._pause_text(self.store.get_run(run.id)))
            return

        if out.kind == "context" and job.attempts <= project.limits.retries:
            # resuming would hit the same wall: start a new conversation from the task and the files
            self._log(run, job, "error", f"{project.alias(job.agent)} ran out of context; starting a fresh session")
            self.store.update_job(
                job.id,
                status="queued",
                cost_usd=cost,
                session_id=None,
                resume_note=prompts.fresh_start_after_overflow(job.task, job.parent_id is None),
            )
            return

        # error (or limit with on_usage_limit: fail)
        if out.kind == "error" and job.attempts <= project.limits.retries:
            self._log(run, job, "error", f"{out.error} (retrying, attempt {job.attempts + 1})")
            await asyncio.sleep(min(60.0, self.retry_backoff * job.attempts))
            note = prompts.RETRY_AFTER_ERROR.format(error=out.error) if sid else job.resume_note
            self.store.update_job(job.id, status="queued", cost_usd=cost, resume_note=note, session_id=sid)
            return
        self.store.update_job(
            job.id, status="failed", error=out.error, cost_usd=cost, finished_at=now, session_id=sid or job.session_id
        )
        self._log(run, job, "error", f"{project.alias(job.agent)} failed: {out.error}")

    @staticmethod
    def _job_env(run: Run, job: Job) -> dict[str, str]:
        return {"HADLEY_RUN_ID": str(run.id), "HADLEY_JOB_ID": str(job.id)}

    def _record_usage(self, job: Job, text: str) -> None:
        """Store a provider's `usage` report ({"model", "tokens", "window"}); it is not a log line."""
        try:
            u = json.loads(text)
            self.store.set_usage(job.id, model=u.get("model"), tokens=u.get("tokens"), window=u.get("window"))
        except (ValueError, TypeError, AttributeError):
            pass  # a bad report must never stop the agent

    # ---- logging ---------------------------------------------------------

    def _log(self, run: Run, job: Job | None, kind: str, text: str) -> None:
        self.store.add_event(run.id, job.id if job else None, kind, text)
        if self.echo:
            self.echo(run, job, kind, text)
