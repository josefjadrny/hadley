"""Command line interface."""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
import time
from pathlib import Path

import typer

from . import __version__, paths, project_files, prompts
from .config import (
    GOAL_PLACEHOLDER,
    HADLEY_DIR,
    TEMPLATES,
    MissingEnv,
    find_project_file,
    load_project,
    mcp_launch_config,
    parse_project,
)
from .engine import Engine, EngineLocked, acquire_daemon_lock, daemon_running, run_claimed, try_lock
from .providers import get_provider
from .store import JOB_FINAL, Job, Run, Store

app = typer.Typer(
    help="Hadley: run a tree of AI agents (Mother + specialists) from one portable YAML file.",
    no_args_is_help=True,
    add_completion=False,
)
service_app = typer.Typer(help="Run the engine as a background service that survives reboots.")
app.add_typer(service_app, name="service")

KIND_COLORS = {
    "text": None,
    "tool": typer.colors.BLUE,
    "delegate": typer.colors.MAGENTA,
    "start": typer.colors.CYAN,
    "done": typer.colors.GREEN,
    "error": typer.colors.RED,
    "limit": typer.colors.YELLOW,
    "plan": typer.colors.GREEN,
    "info": typer.colors.YELLOW,
}
STATUS_ICONS = {
    "queued": "·",
    "running": "▶",
    "waiting": "…",
    "paused": "‖",
    "done": "✓",
    "failed": "✗",
    "cancelled": "-",
}


def _err(msg: str) -> None:
    typer.secho(f"error: {msg}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _store() -> Store:
    return Store()


def _here() -> Path | None:
    """The project file of the current folder or a parent (like git), if there is one."""
    try:
        return find_project_file(None)
    except FileNotFoundError:
        return None


def _runs_in_scope(store: Store, all_projects: bool = False, limit: int = 20) -> tuple[list[Run], Path | None]:
    """Runs of the project in the current folder, or of all projects when outside one."""
    here = None if all_projects else _here()
    runs = store.list_runs(limit=100_000 if here else limit)
    if here:
        runs = [r for r in runs if Path(r.project_path) == here][:limit]
    return runs, here


def _resolve_run(store: Store, run_id: int | None) -> Run:
    if run_id is None:
        runs, here = _runs_in_scope(store, limit=1)
        if not runs:
            _err(f"no runs yet for {here.parent}" if here else "no runs yet (start one with `hadley run`)")
        return runs[0]
    run = store.get_run(run_id)
    if not run:
        _err(f"run {run_id} not found")
    return run


def _follow(store: Store, r: Run, lines: int = 200, follow: bool = True) -> None:
    agents = _job_names(store, r)
    last = 0
    for e in store.tail_events(r.id, lines):
        _fmt_event(e.kind, e.text, agents.get(e.job_id))
        last = e.id
    if not follow:
        return
    try:
        while True:
            evs = store.events(r.id, after_id=last)
            if evs:
                agents = _job_names(store, r)
            for e in evs:
                _fmt_event(e.kind, e.text, agents.get(e.job_id))
                last = e.id
            run_now = store.get_run(r.id)
            if run_now.status in ("done", "failed", "cancelled") and not evs:
                _print_summary(run_now)
                return
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def _fmt_event(kind: str, text: str, agent: str | None) -> None:
    who = f"{agent:>10} " if agent else " " * 11
    color = KIND_COLORS.get(kind)
    first, *rest = text.splitlines() or [""]
    typer.secho(f"{who}{kind:<8} {first}", fg=color)
    for line in rest:
        typer.secho(f"{' ' * 20}{line}", fg=color)


_ALIAS_CACHE: dict[int, dict[str, str]] = {}


def alias_of(run: Run, agent: str) -> str:
    """Display name of an agent in a run (from the run's snapshot of the project file)."""
    if run.id not in _ALIAS_CACHE:
        p = parse_project(run.config)
        _ALIAS_CACHE[run.id] = {n: p.alias(n) for n in p.agents}
    return _ALIAS_CACHE[run.id].get(agent, agent)


def _job_names(store: Store, run: Run) -> dict[int, str]:
    return {j.id: alias_of(run, j.agent) for j in store.jobs_for_run(run.id)}


def _echo(run: Run, job: Job | None, kind: str, text: str) -> None:
    _fmt_event(kind, text, alias_of(run, job.agent) if job else None)


def _run_engine_foreground(run_id: int, lock=None) -> None:
    lock = lock or try_lock(paths.run_lock_path(run_id))
    if lock is None:
        typer.echo(f"Run {run_id} is already being worked on by another Hadley process (e.g. the service).")
        typer.echo("Following its log; Ctrl-C stops following, not the run.\n")
        _follow(_store(), _store().get_run(run_id), lines=50)
        return
    engine = Engine(only_run=run_id, stop_when_idle=True, echo=_echo, run_lock=lock)
    loop = asyncio.new_event_loop()

    def _sigint(*_):
        typer.secho("\nstopping… (state is saved; continue with `hadley resume`)", fg=typer.colors.YELLOW)
        engine.stop()

    loop.add_signal_handler(signal.SIGINT, _sigint)
    loop.add_signal_handler(signal.SIGTERM, _sigint)
    try:
        loop.run_until_complete(engine.serve())
    finally:
        loop.close()
        lock.close()
    run = Store().get_run(run_id)
    _print_summary(run)


def _print_summary(run: Run) -> None:
    typer.echo()
    color = {"done": typer.colors.GREEN, "failed": typer.colors.RED}.get(run.status, typer.colors.YELLOW)
    typer.secho(f"run {run.id} ({run.name}): {run.status}", fg=color, bold=True)
    if run.status == "done" and run.result:
        typer.echo(run.result)
    elif run.status == "failed" and run.error:
        typer.echo(run.error)
    elif run.plan_state == "pending":
        typer.echo("Mother's plan is ready for your review:")
        typer.echo(f"  hadley plan {run.id}      read it (edit .hadley/plan.md if you like)")
        typer.echo(f"  hadley resume {run.id}    approve it and continue")
    elif run.status in ("running", "queued", "paused"):
        typer.echo(f"continue with: hadley resume {run.id}")


# ---- project commands ------------------------------------------------------


@app.command()
def init(
    directory: Path = typer.Argument(Path("."), help="Project folder (default: the current folder)."),
    name: str | None = typer.Option(None, help="Project name (default: folder name)."),
    template: str = typer.Option(
        "minimal", "--template", "-t", help=f"Starter tree: {', '.join(TEMPLATES)}. minimal = Mother only."
    ),
    force: bool = typer.Option(False, "--force", help="Replace an existing .hadley/ folder without asking."),
):
    """Create .hadley/hadley.yaml in a project folder (by default with Mother only)."""
    if template not in TEMPLATES:
        _err(f"unknown template '{template}' (choose from: {', '.join(TEMPLATES)})")
    directory = directory.expanduser().resolve()
    hd = directory / HADLEY_DIR
    existing = project_files.describe_existing(directory)
    if hd.exists():
        store = _store()
        active = [r for r in store.list_runs(active_only=True, limit=1000) if Path(r.project_path).parent == hd]
        if active:
            _err(f"run {active[0].id} of this project is still active. Cancel it first: hadley cancel {active[0].id}")
        if not force:
            typer.echo(f"{hd} already exists:")
            for item in existing or ["(empty)"]:
                typer.echo(f"  - {item}")
            if not typer.confirm("Drop it and start a new project? Everything listed above is deleted.", default=False):
                typer.echo("Nothing changed.")
                raise typer.Exit(0)
    directory.mkdir(parents=True, exist_ok=True)
    project_name = name or directory.name
    f = project_files.init_project(directory, TEMPLATES[template].format(name=project_name), wipe=True)
    typer.echo(f"created {f}")
    typer.echo("Next: write your task under `goal:`, then run `hadley validate` and `hadley run`.")
    typer.echo(f"Tip: add `{HADLEY_DIR}/` to your project's .gitignore to keep Hadley private,")
    typer.echo("     or commit it to share the team and the plan.")


def _mcp_env_problems(p) -> list[str]:
    environ = paths.mcp_environ()
    problems = []
    for name in sorted({m for a in p.agents.values() for m in a.mcp}):
        try:
            mcp_launch_config(name, p.mcp_servers[name], environ)
        except MissingEnv as e:
            problems.append(str(e))
    return problems


@app.command()
def validate(path: Path | None = typer.Argument(None, help="Project folder (default: this folder or a parent).")):
    """Check the project file and show its agent tree."""
    try:
        lp = load_project(path)
    except Exception as e:
        _err(str(e))
    p = lp.project
    typer.secho(f"✓ {lp.path} is valid", fg=typer.colors.GREEN)
    typer.echo(f"project: {p.name}    folder: {lp.project_dir}    workdir: {lp.workdir}")
    if p.plan_approval:
        typer.echo("plan approval: on (the run pauses after Mother writes her plan)")
    typer.echo()
    for line in p.tree_lines():
        typer.echo("  " + line)
    for w in p.warnings():
        typer.secho(f"warning: {w}", fg=typer.colors.YELLOW)
    for problem in _mcp_env_problems(p):
        typer.secho(f"✗ {problem} (set it, or add it to {paths.env_file()})", fg=typer.colors.RED)
    providers = {a.provider for a in p.agents.values()}
    for name in sorted(providers):
        try:
            ok, msg = get_provider(name).check()
        except ValueError as e:
            ok, msg = False, str(e)
        typer.secho(("✓ " if ok else "✗ ") + msg, fg=typer.colors.GREEN if ok else typer.colors.RED)


@app.command()
def run(
    path: Path | None = typer.Argument(None, help="Project folder (default: this folder or a parent)."),
    goal: str | None = typer.Option(None, "--goal", "-g", help="The task; overrides `goal:` in the file."),
    detach: bool = typer.Option(False, "--detach", "-d", help="Queue the run for the background service."),
    from_plan: bool = typer.Option(False, "--from-plan", help="Continue from the plan in .hadley/plan.md."),
):
    """Start a run: hand the task to Mother."""
    try:
        lp = load_project(path)
    except Exception as e:
        _err(str(e))
    p = lp.project
    text = (goal or p.goal or "").strip()
    if not text or text == GOAL_PLACEHOLDER:
        _err("no goal: set `goal:` in the project file or pass --goal")
    for name in {a.provider for a in p.agents.values()}:
        ok, msg = get_provider(name).check()
        if not ok:
            _err(msg)
    problems = _mcp_env_problems(p)
    if problems:
        _err("; ".join(problems) + f". Set them, or add them to {paths.env_file()}.")
    store = _store()
    busy = [x for x in store.list_runs(active_only=True, limit=1000) if Path(x.workdir) == lp.workdir]
    if busy:
        b = busy[0]
        _err(
            f"run {b.id} ({b.status}) is still active in {lp.workdir}. Two runs in one workdir would "
            f"overwrite each other's files. Wait for it, or stop it with `hadley cancel {b.id}`."
        )
    plan_file = project_files.plan_path(lp.hadley_dir)
    if from_plan and not plan_file.is_file():
        _err(f"no plan to continue from ({plan_file} does not exist)")
    if not from_plan and plan_file.is_file():
        # the previous run's plan is archived in .hadley/runs/; keep one loose copy just in case
        plan_file.replace(plan_file.with_name("plan.previous.md"))
        typer.echo("starting with a fresh plan (the previous one is in .hadley/plan.previous.md;")
        typer.echo("use --from-plan to continue from a plan instead)")
    lp.workdir.mkdir(parents=True, exist_ok=True)
    r, _ = store.create_run(
        name=p.name,
        project_path=str(lp.path),
        config=p.model_dump(mode="json"),
        goal=text,
        workdir=str(lp.workdir),
        root_agent=p.root,
        root_task=prompts.from_plan(text) if from_plan else None,
    )
    # claim the run at once, so a running service does not pick it up first
    lock = None if detach else try_lock(paths.run_lock_path(r.id))
    typer.secho(f"run {r.id} created for project '{p.name}' (workdir {lp.workdir})", fg=typer.colors.CYAN)
    if detach:
        if not daemon_running():
            typer.secho(
                "warning: the service is not running. Start it with `hadley service install` or `hadley daemon`.",
                fg=typer.colors.YELLOW,
            )
        typer.echo(f"queued. Follow with: hadley logs -f {r.id}")
        return
    _run_engine_foreground(r.id, lock)


# ---- run control -----------------------------------------------------------


@app.command()
def status(
    run_id: int | None = typer.Argument(None, help="Run id (default: list runs)."),
    all_projects: bool = typer.Option(False, "--all", "-a", help="List runs of all projects."),
):
    """List runs (of the project in this folder, or all), or show one run's job tree."""
    store = _store()
    if run_id is None:
        runs, here = _runs_in_scope(store, all_projects)
        if here:
            typer.secho(f"runs of {here.parent} (use --all for every project)\n", dim=True)
        if not runs:
            typer.echo("no runs yet")
        for r in runs:
            extra = ""
            if r.status == "paused" and r.paused_until:
                extra = f" until {time.strftime('%H:%M', time.localtime(r.paused_until))} ({r.pause_reason})"
            if r.status in ("queued", "running", "paused") and not run_claimed(r.id):
                extra += f"  ⚠ nothing is working on it: hadley resume {r.id}"
            started = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.created_at))
            typer.echo(f"{STATUS_ICONS.get(r.status, '?')} {r.id:>4}  {r.status:<9}{extra}  {started}  {r.name}")
        typer.echo(f"\nservice: {'running' if daemon_running() else 'not running'}")
        return
    r = _resolve_run(store, run_id)
    typer.secho(f"run {r.id} · {r.name} · {r.status}", bold=True)
    typer.echo(f"goal: {r.goal.strip().splitlines()[0][:100]}")
    typer.echo(f"workdir: {r.workdir}\n")
    for line in job_tree_lines(store.jobs_for_run(r.id), parse_project(r.config).label):
        typer.echo(line)
    cost = sum(j.cost_usd for j in store.jobs_for_run(r.id))
    if cost:
        typer.echo(f"\nAPI-equivalent cost: ${cost:.2f}")


def job_tree_lines(jobs: list[Job], label=lambda name: name) -> list[str]:
    by_parent: dict[int | None, list[Job]] = {}
    for j in jobs:
        by_parent.setdefault(j.parent_id, []).append(j)
    out: list[str] = []

    def walk(j: Job, prefix: str, last: bool, top: bool) -> None:
        task = " ".join(j.task.split())[:70]
        line = f"{STATUS_ICONS.get(j.status, '?')} {label(j.agent)} #{j.id} [{j.status}] {task}"
        out.append(line if top else prefix + ("└── " if last else "├── ") + line)
        kids = by_parent.get(j.id, [])
        nxt = prefix if top else prefix + ("    " if last else "│   ")
        for i, k in enumerate(kids):
            walk(k, nxt, i == len(kids) - 1, False)

    for root in by_parent.get(None, []):
        walk(root, "", True, True)
    return out


@app.command()
def plan(run_id: int | None = typer.Argument(None, help="Run id (default: latest run of this project).")):
    """Show Mother's plan."""
    store = _store()
    r = _resolve_run(store, run_id)
    text = project_files.plan_for_run(r)
    state = {"pending": "  (waiting for your approval: `hadley resume` approves)"}.get(r.plan_state or "", "")
    typer.secho(f"plan of run {r.id} · {r.name} · {r.status}{state}\n", bold=True)
    if not text:
        typer.echo("(Mother has not written a plan yet)")
        return
    typer.echo(text.rstrip())
    if r.plan_state == "pending":
        typer.echo(f"\nEdit it in {project_files.plan_path(project_files.hadley_dir_of(r))} if you like,")
        typer.echo(f"then approve with: hadley resume {r.id}")


@app.command()
def logs(
    run_id: int | None = typer.Argument(None, help="Run id (default: latest)."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Keep printing new events."),
    lines: int = typer.Option(200, "--lines", "-n", help="How many past events to show."),
):
    """Show what the agents of a run have been doing."""
    store = _store()
    _follow(store, _resolve_run(store, run_id), lines=lines, follow=follow)


@app.command()
def pause(run_id: int | None = typer.Argument(None, help="Run id (default: latest).")):
    """Pause a run. Agents are stopped and resumed later in the same session."""
    store = _store()
    r = _resolve_run(store, run_id)
    if r.status not in ("queued", "running", "paused"):
        _err(f"run {r.id} is {r.status}")
    store.update_run(r.id, status="paused", paused_until=None, pause_reason="paused by user")
    store.add_event(r.id, None, "info", "paused by user")
    typer.echo(f"run {r.id} paused")


@app.command()
def resume(
    run_id: int | None = typer.Argument(None, help="Run id (default: latest)."),
    detach: bool = typer.Option(False, "--detach", "-d", help="Leave it to the background service."),
):
    """Resume a paused or interrupted run (this also approves a plan waiting for approval)."""
    store = _store()
    r = _resolve_run(store, run_id)
    if r.status in ("done", "failed", "cancelled"):
        if r.status == "failed":
            _retry_failed(store, r)
        else:
            _err(f"run {r.id} is {r.status}")
    if r.plan_state == "pending":
        store.update_run(r.id, plan_state="approved")
        store.add_event(r.id, None, "info", "plan approved by user")
        typer.secho("plan approved", fg=typer.colors.GREEN)
    store.update_run(r.id, status="running", paused_until=None, pause_reason=None)
    store.add_event(r.id, None, "info", "resumed by user")
    if detach or daemon_running() or run_claimed(r.id):
        typer.echo(f"run {r.id} resumed. Follow with: hadley logs -f {r.id}")
        return
    _run_engine_foreground(r.id)


def _retry_failed(store: Store, r: Run) -> None:
    """Give a failed run another go: requeue failed jobs that have a session."""
    for j in store.jobs_for_run(r.id):
        if j.status == "failed":
            store.update_job(
                j.id,
                status="queued",
                attempts=0,
                finished_at=None,
                resume_note=f"[Hadley] The user asked to retry after this error: {j.error}. Continue the task."
                if j.session_id
                else None,
            )
    store.update_run(r.id, error=None)
    typer.echo(f"retrying failed jobs of run {r.id}")


@app.command()
def cancel(run_id: int = typer.Argument(..., help="Run id.")):
    """Cancel a run for good."""
    store = _store()
    r = _resolve_run(store, run_id)
    store.update_run(r.id, status="cancelled")
    for j in store.jobs_for_run(r.id):
        if j.status not in JOB_FINAL:
            store.update_job(j.id, status="cancelled", finished_at=time.time())
    store.add_event(r.id, None, "info", "cancelled by user")
    with contextlib.suppress(OSError):
        project_files.archive_run(store.get_run(r.id))
    typer.echo(f"run {r.id} cancelled")


# ---- engine / service ------------------------------------------------------


@app.command()
def daemon():
    """Run the engine in the foreground for all runs (what the service runs)."""
    try:
        lock = acquire_daemon_lock()
    except EngineLocked as e:
        _err(str(e))
    engine = Engine(
        echo=lambda run, job, kind, text: print(
            f"[run {run.id}] {alias_of(run, job.agent) if job else '-':>10} {kind:<8} "
            f"{text.splitlines()[0] if text else ''}",
            flush=True,
        )
    )
    loop = asyncio.new_event_loop()
    loop.add_signal_handler(signal.SIGTERM, engine.stop)
    loop.add_signal_handler(signal.SIGINT, engine.stop)
    print(f"hadley engine {__version__} started (state: {paths.home()})", flush=True)
    try:
        loop.run_until_complete(engine.serve())
    finally:
        loop.close()
        lock.close()


@service_app.command("install")
def service_install():
    """Install and start the engine as a user service (systemd / launchd)."""
    from . import service

    try:
        for m in service.install():
            typer.echo(m)
    except Exception as e:
        _err(str(e))


@service_app.command("uninstall")
def service_uninstall():
    """Stop and remove the service."""
    from . import service

    for m in service.uninstall():
        typer.echo(m)


@service_app.command("status")
def service_status():
    """Is the service running?"""
    from . import service

    typer.echo(service.status())


@app.command()
def tui(run_id: int | None = typer.Argument(None, help="Run to open (default: latest).")):
    """Live terminal dashboard: runs, agent tree and log."""
    from .tui import HadleyApp

    HadleyApp(run_id).run()


@app.command()
def doctor():
    """Check that everything Hadley needs is in place."""
    ok, msg = get_provider("claude-code").check()
    typer.secho(("✓ " if ok else "✗ ") + msg, fg=typer.colors.GREEN if ok else typer.colors.RED)
    typer.echo(f"✓ state directory: {paths.home()}")
    typer.echo("✓ service is running" if daemon_running() else "· service is not running")
    typer.echo(f"· python {sys.version.split()[0]}, hadley {__version__}")


@app.command("version")
def version():
    """Print the Hadley version."""
    typer.echo(__version__)


@app.command("mcp-serve", hidden=True)
def mcp_serve(job: int = typer.Option(..., help="Job id of the calling agent.")):
    """(internal) Serve the delegate tool to one agent over stdio."""
    from .mcp_server import serve

    serve(job)
