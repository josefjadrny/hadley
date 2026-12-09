"""Command line interface."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import typer

from . import __version__, apikey, paths, project_files, prompts
from .config import (
    AUTH_CHOICES,
    BASE_TEMPLATE,
    GOAL_PLACEHOLDER,
    HADLEY_COMMAND,
    HADLEY_DIR,
    TEMPLATES,
    MissingEnv,
    fill_template,
    find_project_file,
    load_project,
    mcp_launch_config,
    parse_project,
)
from .engine import Engine, EngineLocked, acquire_daemon_lock, daemon_running, run_claimed, try_lock
from .providers import get_provider
from .store import JOB_FINAL, RUN_FINAL, Job, Run, Store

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
    "ask": typer.colors.MAGENTA,
    "message": typer.colors.MAGENTA,
    "info": typer.colors.YELLOW,
}
PLAN_GOAL = "Carry out the plan."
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


def _interactive() -> bool:
    """Can we ask the user something? (not in scripts, pipes or CI)"""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _ask(text: str) -> str:
    """Ask for a line of text with plain input(): with readline loaded, the arrow keys, Backspace
    and history work. (click's prompt confuses the line editor that uv's Python ships with.)"""
    with contextlib.suppress(ImportError):
        import readline  # noqa: F401
    try:
        return input(f"{text}: ").strip()
    except EOFError:
        return ""
    except KeyboardInterrupt:
        typer.echo()
        raise typer.Abort() from None


def _confirm(text: str, default: bool) -> bool:
    """Yes/no question; Enter takes the default."""
    while True:
        answer = _ask(f"{text} [{'Y/n' if default else 'y/N'}]").lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


def _open_question(r: Run) -> bool:
    return bool(r.question) and r.answer is None


def _show_question(r: Run) -> None:
    typer.secho(f"\n{alias_of(r, r.config.get('root', 'mother'))} has a question:", fg=typer.colors.MAGENTA, bold=True)
    for line in r.question.strip().splitlines():
        typer.echo(f"  {line}")
    typer.echo()


def _set_answer(store: Store, r: Run, text: str) -> None:
    store.update_run(r.id, answer=text.strip(), status="running", paused_until=None, pause_reason=None)
    store.add_event(r.id, None, "info", "the user answered: " + " ".join(text.split())[:200])


def _prompt_answer(store: Store, r: Run) -> bool:
    """Ask the user for the answer to Mother's question in the terminal. False if they skip it."""
    _show_question(r)
    text = _ask("Your answer (Enter to answer later)")
    if not text:
        return False
    _set_answer(store, r, text)
    return True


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
    store = _store()
    while True:
        lock = lock or try_lock(paths.run_lock_path(run_id))
        if lock is None:
            typer.echo(f"Run {run_id} is already being worked on by another Hadley process (e.g. the service).")
            typer.echo("Following its log; Ctrl-C stops following, not the run.\n")
            _follow(store, store.get_run(run_id), lines=50)
            return
        engine = Engine(only_run=run_id, stop_when_idle=True, echo=_echo, run_lock=lock)
        loop = asyncio.new_event_loop()
        stopped = False

        def _sigint(*_, engine=engine):
            nonlocal stopped
            stopped = True
            typer.secho("\nstopping… (state is saved; continue with `hadley resume`)", fg=typer.colors.YELLOW)
            engine.stop()

        loop.add_signal_handler(signal.SIGINT, _sigint)
        loop.add_signal_handler(signal.SIGTERM, _sigint)
        try:
            loop.run_until_complete(engine.serve())
        finally:
            loop.close()
            lock.close()
        lock = None
        r = store.get_run(run_id)
        if stopped or r.status != "paused" or not _interactive():
            break
        # the run waits for the user: ask right here instead of sending them to other commands
        if _open_question(r):
            if _prompt_answer(store, r):
                continue
        elif r.plan_state == "pending":
            decision = _review_plan(store, r)
            if decision == "changes":
                continue
            if decision == "approved":
                r = store.get_run(run_id)
                if r.team_state == "planning" and not _team_step(store, r):
                    break
                _announce_next(store.get_run(run_id))
                store.update_run(r.id, status="running", paused_until=None, pause_reason=None)
                continue
        elif r.team_state == "planning" and r.plan_state in ("approved", "active") and _team_step(store, r):
            _announce_next(store.get_run(run_id))
            store.update_run(r.id, status="running", paused_until=None, pause_reason=None)
            continue
        break
    _print_summary(store.get_run(run_id))


def _step(text: str) -> None:
    """Say what happens now (and what comes next), so the user always knows where the run is."""
    typer.secho(f"\n▸ {text}", fg=typer.colors.CYAN, bold=True)


def _announce_next(r: Run) -> None:
    """After the user's decision: what Mother does now, and what the user sees next."""
    if r.team_state == "chosen":
        _step("Mother assigns the plan's steps to her team. Next: you confirm who does what.")
    elif r.team_state == "assigning":
        _step("The work starts: Mother delegates the steps to her team.")
    else:
        _step("Mother carries out the plan.")


def _request_plan_changes(store: Store, r: Run, feedback: str) -> None:
    """The user did not approve the plan: Mother revises it with their feedback."""
    store.update_run(
        r.id, plan_feedback=feedback.strip(), plan_state=None, status="running", paused_until=None, pause_reason=None
    )
    store.add_event(r.id, None, "info", "the user asked for plan changes: " + " ".join(feedback.split())[:200])


def _review_plan(store: Store, r: Run) -> str:
    """Show the plan waiting for the user and ask about it. Returns "approved", "changes" (sent to
    Mother, who revises it) or "later" (nothing decided; the run keeps waiting)."""
    assigning = r.team_state == "assigning"
    typer.secho("\nWho does what:\n" if assigning else "\nMother's plan:\n", bold=True)
    typer.echo((project_files.plan_for_run(r) or "(empty plan)").rstrip())
    typer.echo()
    if _confirm("Start the work with this plan?" if assigning else "Approve this plan?", default=True):
        _approve_plan(store, r)
        return "approved"
    path = project_files.plan_path(project_files.hadley_dir_of(r))
    typer.echo(f"Tell Mother what to change, or press Enter to stop here (e.g. to edit {path} yourself).")
    feedback = _ask("What should Mother change?")
    if not feedback:
        typer.secho("The plan is not approved; the run waits for you.", fg=typer.colors.YELLOW)
        return "later"
    _request_plan_changes(store, r, feedback)
    _step("Mother is revising the plan with your feedback. Next: you review the new version here.")
    return "changes"


def _approve_plan(store: Store, r: Run) -> None:
    store.update_run(r.id, plan_state="approved")
    store.add_event(r.id, None, "info", "plan approved by user")
    typer.secho("plan approved", fg=typer.colors.GREEN)


def _print_summary(run: Run) -> None:
    typer.echo()
    color = {"done": typer.colors.GREEN, "failed": typer.colors.RED}.get(run.status, typer.colors.YELLOW)
    typer.secho(f"run {run.id} ({run.name}): {run.status}", fg=color, bold=True)
    if run.status == "done" and run.result:
        typer.echo(run.result)
    elif run.status == "failed" and run.error:
        typer.echo(run.error)
    elif _open_question(run):
        _show_question(run)
        typer.echo('answer with: hadley answer "…"   (or `hadley answer` to type it)')
    elif run.plan_state == "pending":
        what = "Mother assigned the steps to her team" if run.team_state == "assigning" else "Mother's plan is ready"
        then = {"planning": "choose the team", "assigning": "the work starts"}.get(run.team_state, "she continues")
        typer.echo(f"{what}; it waits for your review. Next, one of:")
        typer.echo(f"  hadley resume {run.id}                review it: approve it ({then}) or ask for changes")
        typer.echo(f'  hadley plan {run.id} --change "…"     ask Mother to change it')
        plan_file = project_files.plan_path(project_files.hadley_dir_of(run))
        typer.echo(f"  edit {plan_file} yourself, then hadley resume {run.id}")
        typer.echo(f"  hadley cancel {run.id}                drop the run")
    elif run.plan_feedback:
        typer.echo("Mother has not revised the plan yet. Continue (she revises it, then you review it):")
        typer.echo(f"  hadley resume {run.id}")
    elif run.team_state == "planning" and run.status == "paused":
        typer.echo("Mother's plan is approved. In a terminal, choose the team with:")
        typer.echo(f"  hadley resume {run.id}")
    elif run.status in ("running", "queued", "paused"):
        typer.echo(f"continue with: hadley resume {run.id}")


# ---- project commands ------------------------------------------------------


def _ask_secret(text: str) -> str:
    """Ask for a secret without echoing it."""
    import getpass

    try:
        return getpass.getpass(f"{text}: ").strip()
    except EOFError:
        return ""
    except KeyboardInterrupt:
        typer.echo()
        raise typer.Abort() from None


AUTH_NAMES = {"subscription": "Claude subscription", "api_key": "Anthropic API key"}


def _choose_auth(current: str = apikey.DEFAULT_AUTH) -> str:
    """Ask how agents sign in; Enter keeps `current`."""
    typer.echo()
    typer.secho("How should your agents sign in to Claude? (your setting, for all your projects)", bold=True)
    typer.echo("  1  Claude subscription  your `claude` login; usage counts against your plan's limits")
    typer.echo("  2  Anthropic API key    paid per token; no 5-hour windows, better for heavy or unattended use")
    default = "1" if current == "subscription" else "2"
    while True:
        answer = _ask(f"Choose 1 or 2 [{default}]").lower() or default
        if answer in ("1", "s", "subscription"):
            return "subscription"
        if answer in ("2", "a", "api", "api_key", "api key"):
            return "api_key"


def _setup_api_key(replace: bool = False) -> bool:
    """Make sure an API key is available, asking for one if needed. True when one is set."""
    key, source = apikey.current_key()
    if key and not replace:
        typer.echo(f"Using the API key {apikey.mask(key)} from {source}.")
        if source == "environment":
            typer.echo("  (The background service does not see your shell: store it with `hadley api-key` too.)")
        return True
    typer.echo("Create a key at https://console.anthropic.com/settings/keys (it starts with sk-ant-).")
    typer.echo(f"It is kept in {paths.env_file()}, readable by you only, and never in the project file.")
    while True:
        key = _ask_secret("Paste your API key (input is hidden; Enter to skip)")
        if not key:
            typer.secho("No key set. Set one later with `hadley api-key`; runs pause until then.", fg="yellow")
            return False
        ok, msg = apikey.check_key(key)
        if ok is False:
            typer.secho(f"✗ {msg}. Try again.", fg=typer.colors.RED)
            continue
        if ok is None:
            typer.secho(f"! {msg}; storing it anyway.", fg=typer.colors.YELLOW)
        apikey.save_key(key)
        typer.secho(f"✓ API key {apikey.mask(key)} stored", fg=typer.colors.GREEN)
        return True


def _auth_problems(p) -> list[str]:
    environ = paths.mcp_environ()
    modes = {apikey.resolve(a.auth) for a in p.agents.values()}
    return [problem for mode in sorted(modes) if (problem := apikey.auth_env(mode, environ)[2])]


def _auth_summary(p) -> str:
    """Which sign-in the project's agents use, and why (the project file, or the user's setting)."""
    modes = " + ".join(AUTH_NAMES[m] for m in sorted({apikey.resolve(a.auth) for a in p.agents.values()}))
    if any(a.auth for a in p.agents.values()):
        return f"{modes} (set in the project file)"
    mode, source = apikey.user_auth()
    return f"{modes} ({source}; change with `hadley auth`)" if mode else f"{modes} (default; change with `hadley auth`)"


@app.command()
def auth(
    mode: str | None = typer.Argument(
        None, help="subscription or api_key. Left out: show it (and ask, in a terminal)."
    ),
):
    """Choose how your agents sign in to Claude, for all your projects."""
    current, source = apikey.user_auth()
    if mode is None:
        typer.echo(
            f"Your agents sign in with: {AUTH_NAMES[current or apikey.DEFAULT_AUTH]} "
            f"({source or 'default, never chosen'})"
        )
        if not _interactive():
            return
        mode = _choose_auth(current or apikey.DEFAULT_AUTH)
    if mode not in AUTH_CHOICES:
        _err(f"unknown sign-in '{mode}' (choose from: {', '.join(AUTH_CHOICES)})")
    apikey.set_user_auth(mode)
    typer.secho(f"✓ your agents sign in with: {AUTH_NAMES[mode]}", fg=typer.colors.GREEN)
    if os.environ.get(apikey.AUTH_VAR):
        typer.secho(f"! ${apikey.AUTH_VAR} is set in your environment and wins over this setting.", fg="yellow")
    if mode == "api_key":
        if _interactive():
            _setup_api_key()
        elif not apikey.current_key()[0]:
            typer.secho("! no API key is set yet: run `hadley api-key` in a terminal.", fg="yellow")
    here = _here()
    if here:
        with contextlib.suppress(Exception):
            p = load_project(here.parent.parent).project
            if any(a.auth for a in p.agents.values()):
                typer.echo(f"Note: {here} sets `auth:` itself, which wins over your setting for that project.")


@app.command("api-key")
def api_key(
    remove: bool = typer.Option(False, "--remove", help="Delete the stored key."),
    show: bool = typer.Option(False, "--show", help="Only show which key is set (masked) and check it."),
):
    """Set, check or remove the Anthropic API key used when agents sign in with `api_key`."""
    if remove:
        typer.echo("API key removed." if apikey.remove_key() else "No key was stored.")
        if os.environ.get(apikey.API_KEY_VAR):
            typer.echo("ANTHROPIC_API_KEY is still set in your environment.")
        return
    key, source = apikey.current_key()
    if show or not _interactive():
        if not key:
            typer.echo("No API key is set. Run `hadley api-key` in a terminal to set one.")
            raise typer.Exit(0 if show else 1)
        ok, msg = apikey.check_key(key)
        mark, color = {True: ("✓", "green"), False: ("✗", "red"), None: ("!", "yellow")}[ok]
        typer.secho(f"{mark} {apikey.mask(key)} from {source}: {msg}", fg=color)
        return
    if key:
        typer.echo(f"Current key: {apikey.mask(key)} from {source}.")
    _setup_api_key(replace=True)


@app.command()
def init(
    directory: Path = typer.Argument(Path("."), help="Project folder (default: the current folder)."),
    name: str | None = typer.Option(None, help="Project name (default: folder name)."),
    template: str | None = typer.Option(
        None,
        "--template",
        "-t",
        help=f"Start with a ready-made team: {', '.join(TEMPLATES)}. Without it, you choose the team "
        "after Mother's plan.",
    ),
    force: bool = typer.Option(False, "--force", help="Replace an existing .hadley/ folder without asking."),
    goal: str | None = typer.Option(None, "--goal", "-g", help="The task for Mother (asked for if left out)."),
    plan_file: Path | None = typer.Option(
        None, "--plan", help="Your own plan (a Markdown file). It counts as approved; Mother carries it out."
    ),
    no_input: bool = typer.Option(False, "--no-input", help="Don't ask anything; just create the file."),
    auth: str | None = typer.Option(
        None,
        "--auth",
        help="Make this project always sign in one way (written into the project file): subscription "
        "or api_key. Left out: each user's own setting (`hadley auth`).",
    ),
):
    """Create .hadley/hadley.yaml in a project folder and hand Mother the task."""
    if template is not None and template not in TEMPLATES:
        _err(f"unknown template '{template}' (choose from: {', '.join(TEMPLATES)})")
    if auth is not None and auth not in AUTH_CHOICES:
        _err(f"unknown --auth '{auth}' (choose from: {', '.join(AUTH_CHOICES)})")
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
            if not _confirm("Drop it and start a new project? Everything listed above is deleted.", default=False):
                typer.echo("Nothing changed.")
                raise typer.Exit(0)
    if plan_file is not None and not plan_file.expanduser().is_file():
        _err(f"plan file not found: {plan_file}")
    ask = _interactive() and not no_input
    if ask and goal is None:
        typer.echo()
        goal = _ask("What should Mother do? Describe the task (Enter to write it into the file later)")
    if ask and plan_file is None:
        while True:
            given = _ask("Do you already have a plan? Path to a Markdown file (Enter: Mother writes the plan)")
            if not given or Path(given).expanduser().is_file():
                plan_file = Path(given) if given else None
                break
            typer.secho(f"no such file: {given}", fg=typer.colors.RED)
    if plan_file is not None and not goal:
        goal = PLAN_GOAL
    if ask and auth is None:
        mine, source = apikey.user_auth()
        if mine is None:
            # asked once, then it is the user's setting for every project
            mine = _choose_auth()
            apikey.set_user_auth(mine)
            typer.echo("Saved as your setting for all your projects; change it any time with `hadley auth`.")
        else:
            typer.echo(f"\nAgents sign in with: {AUTH_NAMES[mine]} ({source}; change with `hadley auth`)")
    if ask and apikey.resolve(auth) == "api_key":
        _setup_api_key()
    # asked in a terminal: you see Mother's plan and approve it with Enter before work starts
    approval = True if ask and plan_file is None else None

    directory.mkdir(parents=True, exist_ok=True)
    project_name = name or directory.name
    base = (TEMPLATES[template] if template else BASE_TEMPLATE).format(name=project_name)
    text = fill_template(base, goal=goal, plan_approval=approval, auth=auth)
    f = project_files.init_project(directory, text, wipe=True)
    if plan_file is not None:
        project_files.write_plan(f.parent, plan_file.expanduser().read_text())
    typer.secho(f"created {f}", fg=typer.colors.GREEN)
    if plan_file is not None:
        typer.echo(f"your plan is in {project_files.plan_path(f.parent)}")
    typer.echo(f"Tip: add `{HADLEY_DIR}/` to your project's .gitignore to keep Hadley private,")
    typer.echo("     or commit it to share the team and the plan.")
    if goal and ask:
        typer.echo()
        run(path=directory, goal=None, detach=False, from_plan=plan_file is not None, plan_file=None)
        return
    if not goal:
        typer.echo("Next: write your task under `goal:`, then run `hadley validate` and `hadley run`.")
    else:
        typer.echo("Start with: hadley run" + (" --from-plan" if plan_file is not None else ""))


def _with_timer(text: str, work):
    """Run `work()` while showing how long it has been running (in a terminal)."""
    import threading

    done = threading.Event()
    start = time.time()

    def tick():
        while not done.wait(1):
            s = int(time.time() - start)
            typer.secho(f"\r{text}… {s // 60}:{s % 60:02d}", fg=typer.colors.CYAN, nl=False)

    typer.echo()
    typer.secho(f"{text}…", fg=typer.colors.CYAN, nl=False)
    ticker = threading.Thread(target=tick, daemon=True)
    if _interactive():
        ticker.start()
    try:
        return work()
    finally:
        done.set()
        typer.echo()


NO_OPENAI = (
    "The user does not want OpenAI in this run: propose the team without `mcp: [openai]` and without "
    "the `openai:` line, so Claude does all of the work."
)


def _openai_key_works(key: str) -> tuple[bool | None, str]:
    """(True, ...) if OpenAI accepts the key, (False, reason) if it refuses, (None, reason) if unsure."""
    from .openai_mcp import http_request

    try:
        http_request(key)("GET", "/models", None)
        return True, "ok"
    except RuntimeError as e:
        return (False if " 401" in str(e) else None), str(e)


def _openai_decision(reason: str) -> bool:
    """Mother suggests OpenAI for part of the work: show why and ask. True to go ahead with it
    (an OpenAI key is then available), False for a team without it."""
    from .team import OPENAI_DOCS

    typer.secho("\nMother suggests OpenAI for part of this work:", bold=True)
    typer.echo(f"  {reason}")
    typer.echo("  The agents with `mcp: openai` call OpenAI as a tool; they and everyone else still run on")
    typer.echo(f"  Claude. OpenAI bills your key per call. How it works: {OPENAI_DOCS}")
    typer.echo("  The agent checks what OpenAI offers when it works, and reports anything it cannot do.")
    key, source = apikey.current_key(apikey.OPENAI_KEY_VAR)
    if key:
        typer.echo(f"  OpenAI key: {apikey.mask(key)} from {source}")
    else:
        typer.echo("  This needs an OpenAI API key: https://platform.openai.com/api-keys")
    if not _confirm("Use OpenAI for this? (n: Mother plans the team without it)", default=True):
        return False
    if key:
        if source == "environment":
            typer.echo("  (The background service does not see your shell: add it to Hadley's env file too.)")
        return True
    return _ask_openai_key()


def _ask_openai_key() -> bool:
    """Ask for an OpenAI key, check it and store it in Hadley's env file. False if none was given."""
    typer.echo(f"It is kept in {paths.env_file()}, readable by you only, and never in the project file.")
    while True:
        key = _ask_secret("Paste your OpenAI API key (input is hidden; Enter: go on without OpenAI)")
        if not key:
            return False
        ok, msg = _openai_key_works(key)
        if ok is False:
            typer.secho(f"✗ OpenAI refused the key: {msg}. Try again.", fg=typer.colors.RED)
            continue
        if ok is None:
            typer.secho(f"! could not check the key ({msg}); storing it anyway.", fg=typer.colors.YELLOW)
        apikey.save_key(key, apikey.OPENAI_KEY_VAR)
        typer.secho(f"✓ OpenAI key {apikey.mask(key)} stored", fg=typer.colors.GREEN)
        return True


def _proposed_team(r: Run, project_text: str) -> str | None:
    """Mother proposes the team for her approved plan; the user approves it or asks for changes.
    When she suggests OpenAI, the user decides on that first. Returns the agents block, or None if
    the user gives up on her proposal."""
    from .team import TeamError, propose, without_openai

    plan = project_files.plan_for_run(r) or ""
    block = feedback = None
    no_openai = False
    while True:
        try:
            block, project, openai_reason = _with_timer(
                "Mother is putting a team together for the plan",
                lambda fb=feedback, prev=block: propose(
                    r.goal, plan, project_text, Path(r.workdir), feedback=fb, previous=prev
                ),
            )
        except TeamError as e:
            typer.secho(str(e), fg=typer.colors.RED)
            return None
        if openai_reason and no_openai:  # suggested again although the user said no: take it out
            block, project = without_openai(block, project_text)
        typer.secho("\nMother's team:\n", bold=True)
        for line in project.tree_lines():
            typer.echo("  " + line)
        typer.echo()
        if openai_reason and not no_openai and not _openai_decision(openai_reason):
            no_openai = True
            feedback = NO_OPENAI
            continue
        if _confirm("Use this team?", default=True):
            return block
        feedback = _ask("What should change? (Enter: go back)")
        if not feedback:
            return None
        if no_openai:
            feedback += "\n" + NO_OPENAI


def _edit_file(path: Path) -> bool:
    """Open `path` in the user's editor. False if there is no editor to open."""
    import shlex
    import shutil
    import subprocess

    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    cmd = shlex.split(editor) if editor else next(([e] for e in ("nano", "vim", "vi") if shutil.which(e)), None)
    if not cmd:
        typer.secho(f"No editor found (set $EDITOR). Edit {path} yourself, then run `hadley resume`.", fg="yellow")
        return False
    subprocess.call([*cmd, str(path)])
    return True


def _team_step(store: Store, r: Run) -> bool:
    """After the plan: who carries it out? Show the project's team, or let the user write one or
    Mother propose one. Saves it in hadley.yaml and in the run. False if no team was chosen."""
    import yaml

    from .team import replace_agents, uses_openai, with_openai_server

    path = Path(r.project_path)
    while True:
        try:
            project = parse_project(yaml.safe_load(path.read_text()))
            problem = None
        except Exception as e:  # the user's edit may have broken the file
            project, problem = None, str(e)
        if problem:
            typer.secho(f"\n{path} has a problem: {problem}", fg=typer.colors.RED)
        elif project.has_team:
            typer.secho("\nThis team will carry out the plan:\n", bold=True)
            for line in project.tree_lines():
                typer.echo("  " + line)
            typer.echo()
            if _confirm("Use this team?", default=True):
                break
        typer.echo("\nWho should carry out the plan?")
        typer.echo("  1) Mother puts the team together (you approve it)")
        typer.echo("  2) I'll specify the team (opens hadley.yaml in your editor)")
        picked = _ask("Team [1-2, Enter = 1]") or "1"
        if picked == "1":
            block = _proposed_team(r, path.read_text())
            if block is not None:
                text = replace_agents(path.read_text(), block)
                project = parse_project(yaml.safe_load(with_openai_server(text)))
                path.write_text(with_openai_server(text) if uses_openai(project) else text)
                project = parse_project(yaml.safe_load(path.read_text()))
                break
        elif picked == "2":
            if not _edit_file(path):
                return False
        else:
            typer.secho("choose 1 or 2", fg=typer.colors.RED)
    if uses_openai(project) and not apikey.current_key(apikey.OPENAI_KEY_VAR)[0]:
        # settle the key now, not halfway through the run when an agent first needs it
        typer.secho(
            "\nThis team calls OpenAI, which needs an OpenAI API key: https://platform.openai.com/api-keys", bold=True
        )
        if not _ask_openai_key():
            typer.secho(
                "! no OpenAI key: the agents that use OpenAI cannot start until you add "
                f"OPENAI_API_KEY=... to {paths.env_file()}",
                fg=typer.colors.YELLOW,
            )
    # plan_state goes back to None: Mother writes the assigned plan, and the user confirms it
    store.update_run(
        r.id, config_json=json.dumps(project.model_dump(mode="json")), team_state="chosen", plan_state=None
    )
    names = ", ".join(project.label(n) for n in project.agents[project.root].can_call)
    store.add_event(r.id, None, "info", f"team chosen: {names}")
    return True


def _mcp_env_problems(p) -> list[str]:
    environ = paths.mcp_environ()
    problems = []
    for name in sorted({m for a in p.agents.values() for m in a.mcp}):
        try:
            mcp_launch_config(name, p.mcp_servers[name], environ)
        except MissingEnv as e:
            problems.append(str(e))
    return problems


SERVABLE = ("openai-mcp",)  # Hadley commands a project may run as an MCP server


def _hadley_server_problems(p) -> list[str]:
    """Check `command: hadley` MCP servers: a known command, valid options, the key passed in."""
    commands = typer.main.get_command(app).commands
    problems = []
    for name in sorted({m for a in p.agents.values() for m in a.mcp}):
        server = p.mcp_servers[name]
        if server.type != "stdio" or server.command != HADLEY_COMMAND:
            continue
        sub = server.args[0] if server.args else ""
        if sub not in SERVABLE:
            problems.append(f"MCP server '{name}': `hadley {sub}` is not a server (use one of: {', '.join(SERVABLE)})")
            continue
        try:
            commands[sub].make_context(sub, list(server.args[1:]))
        except Exception as e:  # a usage error from the bundled click
            message = e.format_message() if hasattr(e, "format_message") else str(e)
            problems.append(f"MCP server '{name}': {message}")
        if sub == "openai-mcp" and "OPENAI_API_KEY" not in server.env:
            problems.append(
                f"MCP server '{name}' needs `env: {{OPENAI_API_KEY: \"${{OPENAI_API_KEY}}\"}}`: "
                "agents never see the key themselves"
            )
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
    typer.echo(f"sign-in: {_auth_summary(p)}")
    for problem in _mcp_env_problems(p):
        typer.secho(f"✗ {problem} (set it, or add it to {paths.env_file()})", fg=typer.colors.RED)
    for problem in _hadley_server_problems(p) + _auth_problems(p):
        typer.secho(f"✗ {problem}", fg=typer.colors.RED)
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
    from_plan: bool = typer.Option(
        False, "--from-plan", help="Carry out the plan in .hadley/plan.md (counts as approved)."
    ),
    plan_file: Path | None = typer.Option(
        None, "--plan", help="Start from your own plan (a Markdown file). It counts as approved."
    ),
):
    """Start a run: hand the task to Mother."""
    try:
        lp = load_project(path)
    except Exception as e:
        _err(str(e))
    p = lp.project
    if plan_file is not None:
        if not plan_file.expanduser().is_file():
            _err(f"plan file not found: {plan_file}")
        plan_text = plan_file.expanduser().read_text()
        from_plan = True
    plan_path = project_files.plan_path(lp.hadley_dir)
    if not from_plan and plan_file is None and plan_path.is_file() and _interactive():
        from_plan = _confirm(
            f"A plan exists in {plan_path}. Carry it out? (No: Mother writes a fresh plan)", default=True
        )
    text = (goal or p.goal or "").strip()
    if (not text or text == GOAL_PLACEHOLDER) and from_plan:
        text = PLAN_GOAL
    if not text or text == GOAL_PLACEHOLDER:
        _err("no goal: set `goal:` in the project file or pass --goal")
    for name in {a.provider for a in p.agents.values()}:
        ok, msg = get_provider(name).check()
        if not ok:
            _err(msg)
    problems = _mcp_env_problems(p)
    if problems:
        _err("; ".join(problems) + f". Set them, or add them to {paths.env_file()}.")
    for problem in _hadley_server_problems(p):
        _err(problem)
    for problem in _auth_problems(p):
        if _interactive() and "api-key" in problem:
            typer.secho(f"! {problem}", fg=typer.colors.YELLOW)
            if _setup_api_key():
                continue
        _err(problem)
    store = _store()
    busy = [x for x in store.list_runs(active_only=True, limit=1000) if Path(x.workdir) == lp.workdir]
    if busy:
        b = busy[0]
        _err(
            f"run {b.id} ({b.status}) is still active in {lp.workdir}. Two runs in one workdir would "
            f"overwrite each other's files. Wait for it, or stop it with `hadley cancel {b.id}`."
        )
    if plan_file is not None:
        project_files.write_plan(lp.hadley_dir, plan_text)
    if from_plan and not plan_path.is_file():
        _err(f"no plan to continue from ({plan_path} does not exist)")
    if not from_plan and plan_path.is_file():
        # the previous run's plan is archived in .hadley/runs/; keep one loose copy just in case
        plan_path.replace(plan_path.with_name("plan.previous.md"))
        typer.echo("starting with a fresh plan (the previous one is in .hadley/plan.previous.md;")
        typer.echo("use --from-plan to continue from a plan instead)")
    # in a terminal, Mother plans first and you choose her team after the plan
    planning = not detach and _interactive()
    if not planning and not p.has_team:
        _err(
            "Mother has no team yet. Run `hadley run` in a terminal to choose it after her plan, "
            "or add agents to her can_call in the project file."
        )
    lp.workdir.mkdir(parents=True, exist_ok=True)
    r, _ = store.create_run(
        name=p.name,
        project_path=str(lp.path),
        config=p.model_dump(mode="json"),
        goal=text,
        workdir=str(lp.workdir),
        root_agent=p.root,
        root_task=prompts.from_plan(text) if from_plan else None,
        plan_state="active" if from_plan else None,
        team_state="planning" if planning else "ready",
    )
    # claim the run at once, so a running service does not pick it up first
    lock = None if detach else try_lock(paths.run_lock_path(r.id))
    typer.secho(f"run {r.id} created for project '{p.name}' (workdir {lp.workdir})", fg=typer.colors.CYAN)
    if planning and from_plan:
        _step("The plan is given. First: choose who carries it out.")
        if not _team_step(store, r):
            # the plan is given: the team comes next, before any work
            store.update_run(r.id, status="paused", pause_reason="choose the team: hadley resume")
            if lock:
                lock.close()
            _print_summary(store.get_run(r.id))
            return
        _announce_next(store.get_run(r.id))
    elif planning:
        _step("Mother writes the plan; nothing is changed yet. Next: you review it, then choose her team.")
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
            if _open_question(r):
                extra += "  ? Mother asks you something: hadley answer"
            elif r.status in ("queued", "running", "paused") and not run_claimed(r.id):
                extra += f"  ⚠ nothing is working on it: hadley resume {r.id}"
            started = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.created_at))
            typer.echo(f"{STATUS_ICONS.get(r.status, '?')} {r.id:>4}  {r.status:<9}{extra}  {started}  {r.name}")
        typer.echo(f"\nservice: {'running' if daemon_running() else 'not running'}")
        return
    r = _resolve_run(store, run_id)
    typer.secho(f"run {r.id} · {r.name} · {r.status}", bold=True)
    typer.echo(f"goal: {r.goal.strip().splitlines()[0][:100]}")
    typer.echo(f"workdir: {r.workdir}\n")
    if _open_question(r):
        _show_question(r)
    for line in job_tree_lines(store.jobs_for_run(r.id), parse_project(r.config).label):
        typer.echo(line)
    costs = store.run_costs().get(r.id, {})
    sub = costs.get("subscription", 0.0)
    billed = sum(costs.values()) - sub
    if billed:
        typer.echo(f"\ncost billed to your API key: ${billed:.2f}")
    if sub:
        typer.echo(f"{'' if billed else chr(10)}on your subscription (API-equivalent, not billed): ${sub:.2f}")
    vendor = store.vendor_usage_for_run(r.id)
    if vendor:
        typer.echo("\nbilled to other vendors:")
        for u in vendor:
            parts = [f"{u.calls} call{'s' if u.calls != 1 else ''}"]
            if u.input_tokens or u.output_tokens:
                parts.append(f"{u.input_tokens:,} in / {u.output_tokens:,} out tokens")
            if u.images:
                parts.append(f"{u.images} image{'s' if u.images != 1 else ''}")
            typer.echo(f"  {u.vendor} {u.model}: {', '.join(parts)}")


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
def plan(
    run_id: int | None = typer.Argument(None, help="Run id (default: latest run of this project)."),
    change: str | None = typer.Option(
        None, "--change", "-c", help="Don't approve the plan waiting for you: tell Mother what to change."
    ),
    detach: bool = typer.Option(False, "--detach", "-d", help="With --change: leave it to the background service."),
):
    """Show Mother's plan, or ask her to change it."""
    store = _store()
    r = _resolve_run(store, run_id)
    if change is not None:
        if r.plan_state != "pending":
            _err(f"run {r.id} has no plan waiting for your review")
        if not change.strip():
            _err("say what should change")
        _request_plan_changes(store, r, change)
        typer.secho("sent to Mother", fg=typer.colors.GREEN)
        if detach or daemon_running() or run_claimed(r.id):
            typer.echo(f"She revises the plan, then it waits for your review. Follow with: hadley logs -f {r.id}")
            return
        _step("Mother is revising the plan with your feedback. Next: you review the new version.")
        _run_engine_foreground(r.id)
        return
    text = project_files.plan_for_run(r)
    state = {"pending": "  (waiting for your review)"}.get(r.plan_state or "", "")
    typer.secho(f"plan of run {r.id} · {r.name} · {r.status}{state}\n", bold=True)
    if not text:
        typer.echo("(Mother has not written a plan yet)")
        return
    typer.echo(text.rstrip())
    if r.plan_state == "pending":
        typer.echo(f"\nApprove it (or ask for changes) with: hadley resume {r.id}")
        typer.echo(f'Ask Mother to change it:              hadley plan {r.id} --change "…"')
        typer.echo(f"Or edit {project_files.plan_path(project_files.hadley_dir_of(r))} yourself first.")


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
    """Resume a paused or interrupted run. A plan waiting for you is shown for approval (without a
    terminal, it is approved)."""
    store = _store()
    r = _resolve_run(store, run_id)
    if r.status in ("done", "failed", "cancelled"):
        if r.status == "failed":
            _retry_failed(store, r)
        else:
            _err(f"run {r.id} is {r.status}")
    if _open_question(r):
        if not _interactive():
            _err(f'Mother is waiting for your answer: hadley answer "…" (run {r.id})')
        if not _prompt_answer(store, r):
            typer.echo("Nothing changed. The run waits for your answer.")
            raise typer.Exit(0)
    for problem in _auth_problems(parse_project(r.config)):
        if not (_interactive() and _setup_api_key()):
            _err(problem)
    if r.plan_state == "pending":
        if not _interactive():
            _approve_plan(store, r)
        else:
            decision = _review_plan(store, r)
            if decision == "later":
                _print_summary(store.get_run(r.id))
                raise typer.Exit(0)
        r = store.get_run(r.id)
    if r.team_state == "planning" and r.plan_state in ("approved", "active"):
        if _interactive():
            if not _team_step(store, r):
                raise typer.Exit(0)
        else:
            lp = load_project(Path(r.project_path).parent.parent)
            if not lp.project.has_team:
                _err("choose Mother's team first: run `hadley resume` in a terminal, or add agents to her can_call")
            store.update_run(
                r.id,
                config_json=json.dumps(lp.project.model_dump(mode="json")),
                team_state="chosen",
                plan_state=None,
            )
    store.update_run(r.id, status="running", paused_until=None, pause_reason=None)
    store.add_event(r.id, None, "info", "resumed by user")
    if detach or daemon_running() or run_claimed(r.id):
        typer.echo(f"run {r.id} resumed. Follow with: hadley logs -f {r.id}")
        return
    _run_engine_foreground(r.id)


@app.command()
def answer(
    text: str | None = typer.Argument(None, help="Your answer (asked for if left out)."),
    run_id: int | None = typer.Option(None, "--run", "-r", help="Run id (default: latest of this project)."),
    detach: bool = typer.Option(False, "--detach", "-d", help="Leave the rest to the background service."),
):
    """Answer Mother's question; the run continues."""
    store = _store()
    r = _resolve_run(store, run_id)
    if not _open_question(r):
        _err(f"run {r.id} has no open question")
    if text is None:
        if not _interactive():
            _err('give the answer as an argument: hadley answer "…"')
        if not _prompt_answer(store, r):
            typer.echo("Nothing changed. The run waits for your answer.")
            return
    else:
        _set_answer(store, r, text)
    typer.secho("answer sent", fg=typer.colors.GREEN)
    if detach or daemon_running() or run_claimed(r.id):
        typer.echo(f"Mother continues. Follow with: hadley logs -f {r.id}")
        return
    _run_engine_foreground(r.id)


@app.command()
def tell(
    text: str = typer.Argument(..., help="Your message."),
    run_id: int | None = typer.Option(None, "--run", "-r", help="Run id (default: latest of this project)."),
    to: str | None = typer.Option(None, "--to", "-t", help="Agent id or name (default: Mother)."),
):
    """Send Mother (or another agent) a message while the run works. It reaches her within seconds."""
    store = _store()
    r = _resolve_run(store, run_id)
    if r.status in RUN_FINAL:
        _err(f"run {r.id} is {r.status}: nobody is left to read the message")
    text = text.strip()
    if not text:
        _err("the message is empty")
    project = parse_project(r.config)
    agent = project.root if to is None else project.resolve(to)
    if agent is None:
        names = ", ".join(project.label(n) for n in project.agents)
        _err(f"run {r.id} has no agent '{to}'. Its agents: {names}")
    store.add_message(r.id, agent, text)
    who = alias_of(r, agent)
    store.add_event(r.id, None, "message", f"you → {who}: {' '.join(text.split())}")
    typer.secho(f"message for {who} saved", fg=typer.colors.GREEN)
    typer.echo(_delivery_hint(store, r, agent, who))


def _delivery_hint(store: Store, r: Run, agent: str, who: str) -> str:
    """When the message will reach `agent`, as far as Hadley can tell now."""
    if r.status == "paused":
        return f"The run is paused: the message reaches {who} when it continues (`hadley resume {r.id}`)."
    if not (daemon_running() or run_claimed(r.id)):
        return f"No Hadley process works on run {r.id}: the message reaches {who} after `hadley resume {r.id}`."
    jobs = store.jobs_for_run(r.id)
    mine = [j for j in jobs if j.agent == agent and j.status in ("running", "waiting")]
    if not mine:
        return f"{who} is not working right now: the message is waiting for {who}'s next turn."
    job = mine[-1]
    busy = [k for k in jobs if k.parent_id == job.id and k.status not in JOB_FINAL]
    if busy:
        return f"{who} is waiting for {alias_of(r, busy[0].agent)} (#{busy[0].id}): the message arrives within seconds."
    return f"{who} is working: the message arrives after the current step, usually within seconds."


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
    mode, source = apikey.user_auth()
    typer.echo(
        f"· sign-in: {AUTH_NAMES[mode or apikey.DEFAULT_AUTH]} ({source or 'default'}; `hadley auth` changes it)"
    )
    key, source = apikey.current_key()
    typer.echo(f"· API key: {apikey.mask(key)} from {source}" if key else "· API key: none (`hadley api-key` sets one)")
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


@app.command("openai-mcp")
def openai_mcp(
    model: str | None = typer.Option(None, help="Model for `ask` when a call names none."),
    image_model: str | None = typer.Option(None, help="Model for `generate_image` when a call names none."),
    speech_model: str | None = typer.Option(None, help="Model for `speak` when a call names none."),
    transcribe_model: str | None = typer.Option(None, help="Model for `transcribe` when a call names none."),
    allow: list[str] = typer.Option(
        [], help="Only these models may be used (repeat, or comma-separated). Default: any model."
    ),
):
    """Serve OpenAI to an agent over stdio (use it in `mcp_servers`): ask models, make images and
    speech, transcribe, or call any OpenAI endpoint. No model is set by default: without one, the
    agent names a current model in each call."""
    from .openai_mcp import serve

    serve(model, image_model, allow, speech_model, transcribe_model)
