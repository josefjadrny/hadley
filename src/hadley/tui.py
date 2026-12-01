"""Terminal dashboard (`hadley tui`). Read-mostly: it shows the state in the
database and can pause/resume runs. Agents keep running when it is closed."""

from __future__ import annotations

import time

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, RichLog, Static, Tree

from .cli import STATUS_ICONS, alias_of
from .engine import daemon_running, run_claimed
from .store import Job, Run, Store

STATUS_STYLE = {
    "queued": "dim",
    "running": "bold cyan",
    "waiting": "yellow",
    "paused": "yellow",
    "done": "green",
    "failed": "bold red",
    "cancelled": "dim",
}
KIND_STYLE = {
    "tool": "blue",
    "delegate": "magenta",
    "start": "cyan",
    "done": "green",
    "error": "red",
    "limit": "yellow",
    "info": "yellow",
}


class HadleyApp(App):
    TITLE = "Hadley"
    CSS = """
    #runs { width: 44; border: round $primary; }
    #right { border: round $primary; }
    #tree { height: 40%; }
    #info { height: auto; padding: 0 1; }
    #log { border-top: solid $primary; }
    """
    BINDINGS = [
        ("p", "pause", "Pause"),
        ("r", "resume", "Resume"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self, run_id: int | None = None):
        super().__init__()
        self.store = Store()
        self.run_id = run_id
        self._last_event = 0
        self._tree_sig = None
        self._agents: dict[int, str] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            yield DataTable(id="runs", cursor_type="row")
            with Vertical(id="right"):
                yield Static(id="info")
                yield Tree("jobs", id="tree")
                yield RichLog(id="log", wrap=True, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#runs", DataTable)
        table.add_columns("", "id", "status", "project")
        self.refresh_all()
        self.set_interval(1.0, self.refresh_all)

    # ---- data -------------------------------------------------------------

    def refresh_all(self) -> None:
        runs = self.store.list_runs(limit=100)
        table = self.query_one("#runs", DataTable)
        cursor = table.cursor_row
        table.clear()
        for r in runs:
            table.add_row(
                STATUS_ICONS.get(r.status, "?"),
                str(r.id),
                Text(r.status, style=STATUS_STYLE.get(r.status, "")),
                r.name,
                key=str(r.id),
            )
        if self.run_id is None and runs:
            self.select_run(runs[0].id)
        if runs:
            table.move_cursor(row=min(cursor, len(runs) - 1))
        self.sub_title = "service running" if daemon_running() else "service not running (hadley service install)"
        self.refresh_run()

    def select_run(self, run_id: int) -> None:
        if run_id != self.run_id:
            self.run_id = run_id
            self._last_event = 0
            self._tree_sig = None
            self.query_one("#log", RichLog).clear()

    def refresh_run(self) -> None:
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if not run:
            return
        jobs = self.store.jobs_for_run(run.id)
        self._agents = {j.id: alias_of(run, j.agent) for j in jobs}
        pause = ""
        if run.status == "paused":
            until = time.strftime("%H:%M", time.localtime(run.paused_until)) if run.paused_until else "manual"
            pause = f"  ‖ {run.pause_reason or 'paused'} ({until})"
        cost = sum(j.cost_usd for j in jobs)
        self.query_one("#info", Static).update(
            Text.assemble(
                (f"run {run.id} · {run.name} · ", "bold"),
                (run.status, STATUS_STYLE.get(run.status, "")),
                pause,
                f"   jobs: {len(jobs)}" + (f"   cost: ${cost:.2f}" if cost else ""),
                "\n",
                (" ".join(run.goal.split())[:200], "dim"),
            )
        )
        sig = tuple((j.id, j.status) for j in jobs)
        if sig != self._tree_sig:
            self._tree_sig = sig
            self._render_tree(run, jobs)
        log = self.query_one("#log", RichLog)
        for e in self.store.events(run.id, after_id=self._last_event):
            who = self._agents.get(e.job_id, "")
            log.write(Text.assemble((f"{who:>10} ", "bold"), (f"{e.kind:<8} ", KIND_STYLE.get(e.kind, "")), e.text))
            self._last_event = e.id

    def _render_tree(self, run: Run, jobs: list[Job]) -> None:
        tree = self.query_one("#tree", Tree)
        tree.clear()
        tree.show_root = False
        nodes = {}
        for j in jobs:
            label = Text.assemble(
                f"{STATUS_ICONS.get(j.status, '?')} ",
                (alias_of(run, j.agent), "bold"),
                f" #{j.id} ",
                (j.status, STATUS_STYLE.get(j.status, "")),
                ("  " + " ".join(j.task.split())[:60], "dim"),
            )
            parent = nodes.get(j.parent_id, tree.root)
            nodes[j.id] = parent.add(label, expand=True)
        tree.root.expand_all()

    # ---- events -----------------------------------------------------------

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.select_run(int(event.row_key.value))
        self.refresh_run()

    def action_pause(self) -> None:
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if run and run.status in ("queued", "running"):
            self.store.update_run(run.id, status="paused", paused_until=None, pause_reason="paused by user")
            self.store.add_event(run.id, None, "info", "paused by user")
            self.notify(f"run {run.id} paused")

    def action_resume(self) -> None:
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if run and run.status == "paused":
            self.store.update_run(run.id, status="running", paused_until=None, pause_reason=None)
            self.store.add_event(run.id, None, "info", "resumed by user")
            if daemon_running() or run_claimed(run.id):
                self.notify(f"run {run.id} resumed")
            else:
                self.notify(
                    f"resumed, but nothing is working on it: run `hadley resume {run.id}` or start the service",
                    severity="warning",
                )
