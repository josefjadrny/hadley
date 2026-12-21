"""Terminal dashboard (`hadley tui`). Read-mostly: it shows the state in the
database and can pause/resume runs. Agents keep running when it is closed.

Layout, top to bottom: a compact strip of runs (hide it with `t`), the selected
run's summary with plan progress, the team (one row per agent: who, role, model,
effort, status, context use, cost, time and what it is doing right now), the job
tree beside the plan, and the log. Select an agent to show only its lines in the
log; select it again (or press `c`) to show everyone. Select a job in the tree to
see its whole task and its report where the plan is (and only its agent's log lines).
"""

from __future__ import annotations

import re
import time

from rich.console import Group
from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import DataTable, Footer, Header, RichLog, Static, Tree

from . import project_files
from .cli import STATUS_ICONS, alias_of
from .config import Project, parse_project
from .engine import daemon_running, run_claimed
from .store import Event, Job, Run, Store, Usage, VendorUsage

STATUS_STYLE = {
    "queued": "dim",
    "running": "bold cyan",
    "waiting": "yellow",
    "paused": "yellow",
    "done": "green",
    "failed": "bold red",
    "cancelled": "dim",
    "idle": "dim",
}
KIND_STYLE = {
    "tool": "blue",
    "delegate": "magenta",
    "start": "cyan",
    "done": "green",
    "error": "red",
    "limit": "yellow",
    "info": "yellow",
    "plan": "green",
    "ask": "magenta",
    "message": "magenta",
    "openai": "cyan",
}
STEP_RE = re.compile(r"^\s*[-*]\s*\[([ xX])\]\s*(.+)$", re.M)
# tool arguments that say best what a call does, most telling first
ARG_KEYS = ("description", "file_path", "query", "pattern", "url", "skill", "agent", "command")
REFRESH_SECONDS = 5.0  # how often the screen reads the database; every second kept a CPU core busy
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


# ---- small formatters (pure, tested) ------------------------------------------


def fmt_tokens(n: int | None) -> str:
    if not n:
        return "-"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
    return f"{n / 1000:.0f}k" if n >= 1000 else str(n)


def vendor_line(usage: list[VendorUsage]) -> Text | None:
    """Calls billed to other vendors (openai-mcp), one entry per model; None if there are none."""
    if not usage:
        return None
    line = Text.assemble(("billed to other vendors  ", "dim"))
    for i, u in enumerate(usage):
        if i:
            line.append("  ·  ", style="dim")
        line.append(f"{u.vendor} {u.model} ", style="cyan")
        parts = [f"{u.calls} call{'s' if u.calls != 1 else ''}"]
        if u.input_tokens or u.output_tokens:
            parts.append(f"{fmt_tokens(u.input_tokens)} in / {fmt_tokens(u.output_tokens)} out")
        if u.images:
            parts.append(f"{u.images} image{'s' if u.images != 1 else ''}")
        line.append(", ".join(parts))
    return line


SUB_MARK = "~"  # a cost made on the subscription: what it would cost on the API, not billed


def split_costs(costs: dict[str | None, float]) -> tuple[float, float]:
    """(billed, on the subscription). A job whose sign-in is not known (older ones) or changed
    between turns counts as billed: better to look pricier than to hide a bill."""
    sub = costs.get("subscription", 0.0)
    return sum(costs.values()) - sub, sub


def costs_by_auth(jobs: list[Job], auths: dict[int, str]) -> dict[str | None, float]:
    out: dict[str | None, float] = {}
    for j in jobs:
        out[auths.get(j.id)] = out.get(auths.get(j.id), 0.0) + j.cost_usd
    return out


def cost_cell(costs: dict[str | None, float], style: str = "") -> Text:
    """`$1.20` billed, `~$2.20` on the subscription, `$1.20 +~$2.20` both."""
    billed, sub = split_costs(costs)
    t = Text(style=style)
    if billed:
        t.append(f"${billed:.2f}")
    if sub:
        t.append((" +" if billed else "") + f"{SUB_MARK}${sub:.2f}", style="italic")
    return t


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def bar(fraction: float, width: int = 10, style: str | None = None) -> Text:
    """A meter; without a style it turns yellow past 60 % and red past 85 %."""
    f = min(max(fraction, 0.0), 1.0)
    full = round(f * width)
    style = style or ("green" if f < 0.6 else "yellow" if f < 0.85 else "bold red")
    return Text.assemble(("▰" * full, style), ("▱" * (width - full), "dim"))


def context_cell(usage: Usage | None, windows: dict[str, int]) -> Text:
    """Context use of a job: a meter when the model's window is known, else just the tokens."""
    if not usage or not usage.context_tokens:
        return Text("-", style="dim")
    window = usage.context_window or windows.get(usage.model or "")
    if not window:
        return Text(fmt_tokens(usage.context_tokens))
    f = usage.context_tokens / window
    return Text.assemble(bar(f, 8), f" {f:4.0%} ", (f"{fmt_tokens(usage.context_tokens)}/{fmt_tokens(window)}", "dim"))


def model_name(model: str) -> str:
    """An exact model id without the parts that say nothing here: `claude-opus-5-6` -> `opus-5-6`."""
    return re.sub(r"-\d{8}(?=$|\[)", "", model.removeprefix("claude-"))


def plan_steps(plan: str | None) -> list[tuple[bool, str]]:
    """Checklist lines of Mother's plan: (done, text)."""
    return [(m.group(1) != " ", m.group(2).strip()) for m in STEP_RE.finditer(plan or "")]


def cell_sig(value) -> object:
    """What a table cell shows, comparable: rich Text compares equal without its style."""
    if isinstance(value, Text):
        return (value.plain, str(value.style), tuple((sp.start, sp.end, str(sp.style)) for sp in value.spans))
    return value


def one_line(text: str, width: int) -> str:
    s = " ".join(text.split())
    return s if len(s) <= width else s[: max(width - 1, 1)] + "…"


def activity(event: Event | None, workdir: str = "") -> str:
    """What an event says the agent is doing, in a few words (paths relative to `workdir`)."""
    if event is None:
        return ""
    if event.kind == "tool":
        name, _, args = event.text.partition(" ")
        name = name.removeprefix("mcp__").replace("__", ":")
        for key in ARG_KEYS:
            if m := re.search(rf'"{key}":\s*"((?:[^"\\]|\\.)*)', args):
                value = m.group(1)
                if workdir and value.startswith(workdir.rstrip("/") + "/"):
                    value = value[len(workdir.rstrip("/")) + 1 :]
                return f"{name} · {value}"
        return name
    if event.kind == "delegate":
        return event.text.split(":", 1)[0]
    return event.text


# ---- the app ---------------------------------------------------------------------


class HadleyApp(App):
    TITLE = "Hadley"
    CSS = """
    #runs { height: auto; max-height: 7; border: round $primary-darken-2; }
    #runs.hidden { display: none; }
    #summary { height: auto; padding: 0 1; border: round $primary; }
    #agents { height: auto; max-height: 14; border: round $accent; }
    #middle { height: 1fr; min-height: 8; }
    #tree { width: 1fr; border: round $primary-darken-2; }
    #plan { width: 1fr; border: round $primary-darken-2; padding: 0 1; }
    #log { height: 1fr; min-height: 6; border: round $primary-darken-2; }
    """
    BINDINGS = [
        ("p", "pause", "Pause"),
        ("r", "resume", "Resume"),
        ("a", "approve", "Approve plan"),
        ("t", "toggle_runs", "Runs"),
        ("c", "clear_filter", "All agents · plan"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self, run_id: int | None = None):
        super().__init__()
        self.store = Store()
        self.run_id = run_id
        self._last_event = 0
        self._tree_sig = None
        self._plan_sig = None
        self._aliases: dict[int, str] = {}  # job id -> agent alias
        self._job_agent: dict[int, str] = {}  # job id -> agent id
        self._projects: dict[int, Project] = {}
        self._log_agent: str | None = None  # show only this agent's log lines
        self._detail_job: int | None = None  # the job shown in place of the plan
        self._shown_job: int | None = None
        self._summary_lines = 0
        self._table_cells: dict[str, dict[str, list]] = {}  # table id -> row key -> what each cell shows
        self._tick = 0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield DataTable(id="runs", cursor_type="row", zebra_stripes=True)
        yield Static(id="summary")
        yield DataTable(id="agents", cursor_type="row", zebra_stripes=True)
        with Horizontal(id="middle"):
            yield Tree("jobs", id="tree")
            with VerticalScroll(id="plan"):
                yield Static(id="plan_text")
        yield RichLog(id="log", wrap=True, markup=False, max_lines=2000)
        yield Footer()

    def on_mount(self) -> None:
        runs = self.query_one("#runs", DataTable)
        runs.border_title = "Runs · enter opens · t hides"
        runs.add_columns("", "run", "status", "project", "started", "jobs", "cost")
        agents = self.query_one("#agents", DataTable)
        agents.add_columns("", "agent", "role", "model", "effort", "status", "context", "cost", "time", "now")
        self.query_one("#tree", Tree).border_title = "Jobs · enter or click shows task and report"
        self.query_one("#plan", VerticalScroll).border_title = "Plan"
        self.query_one("#log", RichLog).border_title = "Log"
        if self.run_id is not None:  # `hadley tui RUN`: start with the run's latest lines too
            self._reload_log()
        self.refresh_all()
        self.set_interval(REFRESH_SECONDS, self.refresh_all)

    def project_of(self, run: Run) -> Project:
        # the config changes once, when the team is chosen: key on its text so that shows
        key = hash(run.config_json)
        if key not in self._projects:
            self._projects[key] = parse_project(run.config)
        return self._projects[key]

    # ---- data -------------------------------------------------------------

    def refresh_all(self) -> None:
        self._tick += 1
        runs = self.store.list_runs(limit=100)
        totals = self.store.run_totals()
        costs = self.store.run_costs()
        table = self.query_one("#runs", DataTable)
        rows = []
        for r in runs:
            n, _ = totals.get(r.id, (0, 0.0))
            opened = r.id == self.run_id
            rows.append(
                (
                    str(r.id),
                    [
                        Text("●" if opened else STATUS_ICONS.get(r.status, "?"), style="bold cyan" if opened else ""),
                        Text(str(r.id), style="bold" if opened else ""),
                        Text(r.status, style=STATUS_STYLE.get(r.status, "")),
                        Text(r.name, style="bold" if opened else ""),
                        time.strftime("%b %d %H:%M", time.localtime(r.created_at)),
                        str(n),
                        cost_cell(costs.get(r.id, {})),
                    ],
                )
            )
        self._sync_table(table, rows)
        on_sub = any(c.get("subscription") for c in costs.values())
        table.border_title = "Runs · enter opens · t hides" + (f" · {SUB_MARK}$ on subscription" if on_sub else "")
        if self.run_id is None and runs:
            self.select_run(runs[0].id)
        self.sub_title = "service running" if daemon_running() else "service not running (hadley service install)"
        self.refresh_run()

    def select_run(self, run_id: int) -> None:
        if run_id != self.run_id:
            self.run_id = run_id
            self._last_event = 0
            self._tree_sig = None
            self._plan_sig = None
            self._log_agent = None
            self._detail_job = None
            self._reload_log()  # the latest lines; replaying the whole history kept the CPU busy

    def refresh_run(self) -> None:
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if not run:
            return
        project = self.project_of(run)
        jobs = self.store.jobs_for_run(run.id)
        self._aliases = {j.id: alias_of(run, j.agent) for j in jobs}
        self._job_agent = {j.id: j.agent for j in jobs}
        plan = project_files.plan_for_run(run)
        self._render_summary(run, jobs, plan)
        self._render_agents(run, project, jobs)
        sig = tuple((j.id, j.status) for j in jobs)
        if sig != self._tree_sig:
            self._tree_sig = sig
            self._render_tree(run, jobs)
        detail = next((j for j in jobs if j.id == self._detail_job), None)
        if detail:
            usage = self.store.usage_for_run(run.id).get(detail.id)
            sig = ("job", detail.id, detail.status, detail.result, detail.error, usage and usage.model)
        else:
            sig = (run.id, run.plan_state, plan)
        if sig != self._plan_sig:
            self._plan_sig = sig
            if detail:
                self._render_job(run, detail)
            else:
                self._render_plan(run, plan)
        log = self.query_one("#log", RichLog)
        for e in self.store.events(run.id, after_id=self._last_event):
            self._write_event(log, e)
            self._last_event = e.id

    def _render_summary(self, run: Run, jobs: list[Job], plan: str | None) -> None:
        end = run.updated_at if run.status in ("done", "failed", "cancelled") else time.time()
        icon = STATUS_ICONS.get(run.status, "?")
        if run.status == "running":
            icon = SPINNER[self._tick % len(SPINNER)]
        style = STATUS_STYLE.get(run.status, "")
        auths = self.store.auth_for_run(run.id)
        billed, sub = split_costs(costs_by_auth(jobs, auths))
        line = Text.assemble(
            (f"{icon} {run.status}", style),
            ("  ·  elapsed ", "dim"),
            fmt_duration(end - run.created_at),
            ("  ·  cost ", "dim"),
            f"${billed:.2f}" if billed or not sub else "",
            (" API" if billed and sub else "", "dim"),
            (" + " if billed and sub else "", "dim"),
            (f"{SUB_MARK}${sub:.2f}" if sub else "", "italic"),
            (" subscription, not billed" if sub else "", "dim"),
            ("  ·  jobs ", "dim"),
            str(len(jobs)),
            ("  ·  working ", "dim"),
            str(sum(j.status == "running" for j in jobs)),
        )
        if run.status == "paused":
            until = time.strftime("%H:%M", time.localtime(run.paused_until)) if run.paused_until else "manual"
            line.append(f"   ‖ {run.pause_reason or 'paused'} (until {until})", style="yellow")
        parts = [line]
        if vendor := vendor_line(self.store.vendor_usage_for_run(run.id)):
            parts.append(vendor)
        steps = plan_steps(plan)
        if steps:
            done = sum(d for d, _ in steps)
            p = Text.assemble(("plan ", "dim"), bar(done / len(steps), 20, "green"), f" {done}/{len(steps)}")
            nxt = next((s for d, s in steps if not d), None)
            if nxt:
                p.append("   next: ", style="dim")
                p.append(one_line(nxt, max(self.size.width - 50, 30)))
            parts.append(p)
        if run.plan_state == "pending":
            parts.append(Text("The plan is waiting for your approval: press a", style="bold yellow"))
        if run.question and run.answer is None:
            parts.append(
                Text(f"? Mother asks: {one_line(run.question, 300)}   (answer with `hadley answer`)", "bold magenta")
            )
        if run.error and run.status == "failed":
            parts.append(Text(one_line(run.error, 300), style="red"))
        parts.append(Text(one_line(run.goal, max(self.size.width - 6, 40)), style="dim italic"))
        summary = self.query_one("#summary", Static)
        summary.border_title = f"run {run.id} · {run.name}"
        # each part is one line: a new layout is only needed when their number changes (a full
        # layout every second is what kept the CPU busy)
        summary.update(Group(*parts), layout=len(parts) != self._summary_lines)
        self._summary_lines = len(parts)

    def _render_agents(self, run: Run, project: Project, jobs: list[Job]) -> None:
        now = time.time()
        usage = self.store.usage_for_run(run.id)
        auths = self.store.auth_for_run(run.id)
        windows = self.store.known_windows()
        acts = self.store.last_activity(run.id)
        by_agent: dict[str, list[Job]] = {}
        for j in jobs:
            by_agent.setdefault(j.agent, []).append(j)
        now_width = max(self.size.width - 109, 24)

        table = self.query_one("#agents", DataTable)
        rows = []
        for name in [project.root] + [n for n in project.agents if n != project.root]:
            spec = project.agents[name]
            mine = by_agent.get(name, [])
            # the exact model of the agent's latest turn; an alias from the project file (`sonnet`)
            # says which one only once Claude Code has answered
            exact = next((u.model for j in reversed(mine) if (u := usage.get(j.id)) and u.model), None)
            active = [j for j in mine if j.status in ("running", "waiting", "queued")]
            job = active[-1] if active else (mine[-1] if mine else None)
            status = job.status if job else "idle"

            if job is None:
                doing = Text("not called yet", style="dim")
            elif status == "running":
                doing = Text(one_line(activity(acts.get(job.id), run.workdir) or "starting…", now_width))
            elif status == "waiting":
                kids = [c for c in jobs if c.parent_id == job.id and c.status in ("running", "queued", "waiting")]
                who = ", ".join(alias_of(run, c.agent) for c in kids)
                doing = Text(f"waiting for {who}" if who else "waiting", style="yellow")
            elif status == "failed":
                doing = Text(one_line(job.error or "failed", now_width), style="red")
            elif status == "done":
                doing = Text(f"finished {len(mine)} task{'s' if len(mine) != 1 else ''}", style="green")
            else:
                doing = Text(status, style="dim")

            if job and status in ("running", "waiting"):
                spent: float | None = now - (job.started_at or now)
            else:
                spent = sum((j.finished_at or now) - j.started_at for j in mine if j.started_at) if mine else None
            icon = SPINNER[self._tick % len(SPINNER)] if status == "running" else STATUS_ICONS.get(status, " ")
            style = STATUS_STYLE.get(status, "")
            dim = "dim" if job is None else ""
            rows.append(
                (
                    name,
                    [
                        Text(icon, style=style),
                        Text(spec.alias or name, style="dim bold" if dim else "bold"),
                        Text(name, style=dim),
                        Text(model_name(exact or spec.model or "default"), style=dim or "cyan"),
                        Text(spec.effort or "-", style=dim or "magenta"),
                        Text(status, style=style),
                        context_cell(usage.get(job.id) if job else None, windows),
                        # cost is booked when a turn ends, so a busy agent's first turn shows none yet
                        cost_cell(costs_by_auth(mine, auths), style=dim)
                        if any(j.cost_usd for j in mine)
                        else Text("-" if mine else "", style=dim),
                        Text(fmt_duration(spent) if mine else ""),
                        doing,
                    ],
                )
            )
        self._sync_table(table, rows)
        if self._log_agent:
            table.border_title = f"Team · log shows {project.alias(self._log_agent)} only · c shows everyone"
        else:
            table.border_title = "Team · enter filters the log by agent"

    def _sync_table(self, table: DataTable, rows: list[tuple[str, list]]) -> None:
        """Show `rows` (key, cells) in `table`. Only changed cells are updated: rebuilding a table
        every second makes Textual render every cell again and keeps a CPU core busy."""
        old = self._table_cells.get(table.id)
        sigs = {key: [cell_sig(c) for c in cells] for key, cells in rows}
        if old is None or list(old) != list(sigs):
            cursor = table.cursor_row
            table.clear()
            for key, cells in rows:
                table.add_row(*cells, key=key)
            if table.row_count:
                table.move_cursor(row=min(cursor, table.row_count - 1))
        else:
            columns = list(table.columns)
            for key, cells in rows:
                for col, cell, sig, was in zip(columns, cells, sigs[key], old[key], strict=True):
                    if sig != was:
                        # an alias grows into the exact model id; other columns keep their width
                        grows = str(table.columns[col].label) == "model"
                        table.update_cell(key, col, cell, update_width=grows)
        self._table_cells[table.id] = sigs

    def _render_tree(self, run: Run, jobs: list[Job]) -> None:
        tree = self.query_one("#tree", Tree)
        tree.clear()
        tree.show_root = False
        tree.auto_expand = False  # a click selects the job (filters the log); the arrow folds
        has_kids = {j.parent_id for j in jobs}
        nodes = {}
        for j in jobs:
            label = Text.assemble(
                (f"{STATUS_ICONS.get(j.status, '?')} ", STATUS_STYLE.get(j.status, "")),
                (alias_of(run, j.agent), "bold"),
                (f" #{j.id} ", "dim"),
                (j.status, STATUS_STYLE.get(j.status, "")),
                ("  " + one_line(j.task, 60), "dim"),
            )
            parent = nodes.get(j.parent_id, tree.root)
            if j.id in has_kids:
                nodes[j.id] = parent.add(label, data=j.id, expand=True)
            else:
                nodes[j.id] = parent.add_leaf(label, data=j.id)  # nothing to fold: no arrow
        tree.root.expand_all()

    def _render_plan(self, run: Run, plan: str | None) -> None:
        steps = plan_steps(plan)
        box = self.query_one("#plan", VerticalScroll)
        box.border_title = f"Plan {sum(d for d, _ in steps)}/{len(steps)}" if steps else "Plan"
        parts = []
        if run.plan_state == "pending":
            parts.append(Text("waiting for your approval: press a", style="bold yellow"))
        parts.append(Markdown(plan) if plan else Text("Mother has not written a plan yet.", style="dim"))
        self.query_one("#plan_text", Static).update(Group(*parts))

    def _render_job(self, run: Run, job: Job) -> None:
        """A job's whole task and its report, in place of the plan."""
        box = self.query_one("#plan", VerticalScroll)
        box.border_title = f"Job #{job.id} · c or click again shows the plan"
        end = job.finished_at or time.time()
        usage = self.store.usage_for_run(run.id).get(job.id)
        model = usage.model if usage else None
        head = Text.assemble(
            (f"{STATUS_ICONS.get(job.status, '?')} ", STATUS_STYLE.get(job.status, "")),
            (alias_of(run, job.agent), "bold"),
            (f" #{job.id} ", "dim"),
            (job.status, STATUS_STYLE.get(job.status, "")),
            ("  ·  ", "dim"),
            fmt_duration(end - job.started_at) if job.started_at else "not started",
            (f"  ·  ${job.cost_usd:.2f}" if job.cost_usd else "", "dim"),
            (f"  ·  {model}" if model else "", "cyan"),
        )
        parts = [head, Text("\nTask", style="bold underline"), Markdown(job.task)]
        parts.append(Text("\nReport", style="bold underline"))
        if job.result:
            parts.append(Markdown(job.result))
        elif job.error:
            parts.append(Text(job.error, style="red"))
        else:
            parts.append(Text("no report yet: the agent is still working", style="dim"))
        self.query_one("#plan_text", Static).update(Group(*parts))
        if self._shown_job != job.id:  # a new job starts at its top; a refresh keeps the place
            self._shown_job = job.id
            box.scroll_home(animate=False)

    def _write_event(self, log: RichLog, e: Event) -> None:
        if self._log_agent and self._job_agent.get(e.job_id) != self._log_agent:
            return
        log.write(
            Text.assemble(
                (time.strftime("%H:%M:%S ", time.localtime(e.ts)), "dim"),
                (f"{self._aliases.get(e.job_id, ''):>10} ", "bold"),
                (f"{e.kind:<8} ", KIND_STYLE.get(e.kind, "")),
                e.text,
            )
        )

    def _reload_log(self) -> None:
        log = self.query_one("#log", RichLog)
        log.clear()
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if run:
            jobs = self.store.jobs_for_run(run.id)
            self._aliases = {j.id: alias_of(run, j.agent) for j in jobs}
            self._job_agent = {j.id: j.agent for j in jobs}
        events = self.store.tail_events(self.run_id, 3000 if self._log_agent else 500)
        for e in events:
            self._write_event(log, e)
        self._last_event = events[-1].id if events else 0
        if self._log_agent and run:
            log.border_title = f"Log · {self.project_of(run).alias(self._log_agent)} only"
        else:
            log.border_title = "Log"

    # ---- events -----------------------------------------------------------

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "runs":
            self.select_run(int(event.row_key.value))
            self.refresh_all()
        elif event.data_table.id == "agents":
            self.toggle_log_agent(str(event.row_key.value))

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        job_id = event.node.data
        if job_id is None:
            return
        if self._detail_job == job_id:  # the same job again: back to the plan and the whole log
            self._detail_job = None
            self._log_agent = None
        else:
            self._detail_job = job_id
            self._log_agent = self._job_agent.get(job_id)
        self._plan_sig = None
        self._reload_log()
        self.refresh_run()

    def toggle_log_agent(self, agent: str) -> None:
        """Show only this agent's log lines; selecting it again shows everyone's."""
        self._log_agent = None if self._log_agent == agent else agent
        self._reload_log()
        self.refresh_run()

    def action_toggle_runs(self) -> None:
        self.query_one("#runs", DataTable).toggle_class("hidden")

    def action_clear_filter(self) -> None:
        if self._log_agent or self._detail_job:
            self._log_agent = None
            self._detail_job = None
            self._plan_sig = None
            self._reload_log()
            self.refresh_run()

    def action_pause(self) -> None:
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if run and run.status in ("queued", "running"):
            self.store.update_run(run.id, status="paused", paused_until=None, pause_reason="paused by user")
            self.store.add_event(run.id, None, "info", "paused by user")
            self.notify(f"run {run.id} paused")

    def action_approve(self) -> None:
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if not run or run.plan_state != "pending":
            self.notify("no plan is waiting for approval")
            return
        self.store.update_run(run.id, plan_state="approved", status="running", paused_until=None, pause_reason=None)
        self.store.add_event(run.id, None, "info", "plan approved by user")
        if daemon_running() or run_claimed(run.id):
            self.notify(f"plan of run {run.id} approved")
        else:
            self.notify(
                f"plan approved, but nothing is working on run {run.id}: run `hadley resume {run.id}`",
                severity="warning",
            )

    def action_resume(self) -> None:
        if self.run_id is None:
            return
        run = self.store.get_run(self.run_id)
        if run and run.question and run.answer is None:
            self.notify("Mother is waiting for your answer: run `hadley answer` in a terminal", severity="warning")
            return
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
