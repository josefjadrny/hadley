"""Command line interface."""

from __future__ import annotations

import asyncio
import signal
import sys
import time
from pathlib import Path

import typer

from . import __version__, paths
from .config import DEFAULT_FILENAME, GOAL_PLACEHOLDER, TEMPLATES, load_project, parse_project
from .engine import Engine, EngineLocked, acquire_engine_lock, engine_running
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


def _resolve_run(store: Store, run_id: int | None) -> Run:
    if run_id is None:
        runs = store.list_runs(limit=1)
        if not runs:
            _err("no runs yet (start one with `hadley run`)")
        return runs[0]
    run = store.get_run(run_id)
    if not run:
        _err(f"run {run_id} not found")
    return run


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


def _run_engine_foreground(run_id: int) -> None:
    try:
        lock = acquire_engine_lock()
    except EngineLocked:
        typer.echo(f"An engine is already running; it will process run {run_id}.")
        typer.echo(f"Follow it with: hadley logs -f {run_id}")
        return
    engine = Engine(only_run=run_id, stop_when_idle=True, echo=_echo)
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
    elif run.status in ("running", "queued", "paused"):
        typer.echo(f"continue with: hadley resume {run.id}")


# ---- project commands ------------------------------------------------------


@app.command()
def init(
    directory: Path = typer.Argument(Path("."), help="Where to create hadley.yaml."),
    name: str | None = typer.Option(None, help="Project name (default: folder name)."),
    template: str = typer.Option(
        "minimal", "--template", "-t", help=f"Starter tree: {', '.join(TEMPLATES)}. minimal = Mother only."
    ),
    force: bool = typer.Option(False, help="Overwrite an existing hadley.yaml."),
):
    """Create a starter hadley.yaml (by default with Mother only)."""
    if template not in TEMPLATES:
        _err(f"unknown template '{template}' (choose from: {', '.join(TEMPLATES)})")
    directory.mkdir(parents=True, exist_ok=True)
    f = directory / DEFAULT_FILENAME
    if f.exists() and not force:
        _err(f"{f} already exists (use --force to overwrite)")
    project_name = name or directory.resolve().name
    f.write_text(TEMPLATES[template].format(name=project_name))
    typer.echo(f"created {f}")
    typer.echo("Edit the goal and agents, then: hadley validate && hadley run")


@app.command()
def validate(path: Path | None = typer.Argument(None, help="Project file or folder.")):
    """Check a project file and show its agent tree."""
    try:
        lp = load_project(path)
    except Exception as e:
        _err(str(e))
    p = lp.project
    typer.secho(f"✓ {lp.path} is valid", fg=typer.colors.GREEN)
    typer.echo(f"project: {p.name}    workdir: {lp.workdir}\n")
    for line in p.tree_lines():
        typer.echo("  " + line)
    for w in p.warnings():
        typer.secho(f"warning: {w}", fg=typer.colors.YELLOW)
    providers = {a.provider for a in p.agents.values()}
    for name in sorted(providers):
        try:
            ok, msg = get_provider(name).check()
        except ValueError as e:
            ok, msg = False, str(e)
        typer.secho(("✓ " if ok else "✗ ") + msg, fg=typer.colors.GREEN if ok else typer.colors.RED)


@app.command()
def run(
    path: Path | None = typer.Argument(None, help="Project file or folder (default: ./hadley.yaml)."),
    goal: str | None = typer.Option(None, "--goal", "-g", help="Main prompt; overrides `goal:` in the file."),
    detach: bool = typer.Option(False, "--detach", "-d", help="Queue the run for the background service."),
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
    store = _store()
    lp.workdir.mkdir(parents=True, exist_ok=True)
    r, _ = store.create_run(
        name=p.name,
        project_path=str(lp.path),
        config=p.model_dump(mode="json"),
        goal=text,
        workdir=str(lp.workdir),
        root_agent=p.root,
    )
    typer.secho(f"run {r.id} created for project '{p.name}' (workdir {lp.workdir})", fg=typer.colors.CYAN)
    if detach:
        if not engine_running():
            typer.secho(
                "warning: no engine is running. Start one with `hadley service install` or `hadley daemon`.",
                fg=typer.colors.YELLOW,
            )
        typer.echo(f"queued. Follow with: hadley logs -f {r.id}")
        return
    _run_engine_foreground(r.id)


# ---- run control -----------------------------------------------------------


@app.command()
def status(run_id: int | None = typer.Argument(None, help="Run id (default: list runs).")):
    """List runs, or show the job tree of one run."""
    store = _store()
    if run_id is None:
        runs = store.list_runs(limit=20)
        if not runs:
            typer.echo("no runs yet")
        for r in runs:
            extra = ""
            if r.status == "paused" and r.paused_until:
                extra = f" until {time.strftime('%H:%M', time.localtime(r.paused_until))} ({r.pause_reason})"
            started = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.created_at))
            typer.echo(f"{STATUS_ICONS.get(r.status, '?')} {r.id:>4}  {r.status:<9}{extra}  {started}  {r.name}")
        typer.echo(f"\nengine: {'running' if engine_running() else 'not running'}")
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
def logs(
    run_id: int | None = typer.Argument(None, help="Run id (default: latest)."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Keep printing new events."),
    lines: int = typer.Option(200, "--lines", "-n", help="How many past events to show."),
):
    """Show what the agents of a run have been doing."""
    store = _store()
    r = _resolve_run(store, run_id)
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
    """Resume a paused or interrupted run."""
    store = _store()
    r = _resolve_run(store, run_id)
    if r.status in ("done", "failed", "cancelled"):
        if r.status == "failed":
            _retry_failed(store, r)
        else:
            _err(f"run {r.id} is {r.status}")
    store.update_run(r.id, status="running", paused_until=None, pause_reason=None)
    store.add_event(r.id, None, "info", "resumed by user")
    if detach or engine_running():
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
    typer.echo(f"run {r.id} cancelled")


# ---- engine / service ------------------------------------------------------


@app.command()
def daemon():
    """Run the engine in the foreground for all runs (what the service runs)."""
    try:
        lock = acquire_engine_lock()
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
    typer.echo("✓ engine is running" if engine_running() else "· engine is not running")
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
