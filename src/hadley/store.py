"""SQLite-backed state: runs, jobs (agent invocations) and their event log.

Several processes share the database: the engine, the CLI, the TUI and one MCP
server per delegating agent. WAL mode plus a busy timeout keeps that safe.
The Store interface is small on purpose so another backend (e.g. Postgres) can
replace it later.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import paths

RUN_ACTIVE = ("queued", "running", "paused")
RUN_FINAL = ("done", "failed", "cancelled")
JOB_ACTIVE = ("queued", "running", "waiting")
JOB_FINAL = ("done", "failed", "cancelled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    project_path  TEXT NOT NULL,
    config_json   TEXT NOT NULL,
    goal          TEXT NOT NULL,
    workdir       TEXT NOT NULL,
    status        TEXT NOT NULL,
    paused_until  REAL,
    pause_reason  TEXT,
    plan_state    TEXT,
    question      TEXT,
    answer        TEXT,
    team_state    TEXT,
    plan_feedback TEXT,
    result        TEXT,
    error         TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES runs(id),
    parent_id    INTEGER REFERENCES jobs(id),
    agent        TEXT NOT NULL,
    task         TEXT NOT NULL,
    depth        INTEGER NOT NULL,
    status       TEXT NOT NULL,
    session_id   TEXT,
    resume_note  TEXT,
    result       TEXT,
    error        TEXT,
    attempts     INTEGER NOT NULL DEFAULT 0,
    cost_usd     REAL NOT NULL DEFAULT 0,
    delivered    INTEGER NOT NULL DEFAULT 0,
    created_at   REAL NOT NULL,
    started_at   REAL,
    finished_at  REAL
);
CREATE INDEX IF NOT EXISTS jobs_run ON jobs(run_id, status);
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id  INTEGER NOT NULL,
    job_id  INTEGER,
    ts      REAL NOT NULL,
    kind    TEXT NOT NULL,
    text    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
-- Live context use per job, kept apart from `jobs` so older Hadley versions that
-- read the same database never meet columns they do not know.
CREATE TABLE IF NOT EXISTS job_usage (
    job_id          INTEGER PRIMARY KEY,
    model           TEXT,
    context_tokens  INTEGER,
    context_window  INTEGER,
    updated_at      REAL NOT NULL
);
-- Calls agents made to other vendors through Hadley's own MCP servers (openai-mcp).
CREATE TABLE IF NOT EXISTS vendor_usage (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         INTEGER NOT NULL,
    job_id         INTEGER,
    ts             REAL NOT NULL,
    vendor         TEXT NOT NULL,
    model          TEXT NOT NULL,
    kind           TEXT NOT NULL,
    input_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    images         INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS vendor_usage_run ON vendor_usage(run_id);
-- How each job signed in: "subscription", "api_key", or "mixed" if that changed between turns.
-- On a subscription the cost Claude Code reports is what the turns would cost on the API, not a bill.
CREATE TABLE IF NOT EXISTS job_auth (
    job_id  INTEGER PRIMARY KEY,
    auth    TEXT NOT NULL
);
-- Messages the user sends to an agent while a run works (`hadley tell`). `to_agent` is an agent
-- id; a message is delivered once, to whichever job of that agent sees it first.
CREATE TABLE IF NOT EXISTS messages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        INTEGER NOT NULL,
    to_agent      TEXT NOT NULL,
    text          TEXT NOT NULL,
    created_at    REAL NOT NULL,
    delivered_at  REAL,
    job_id        INTEGER
);
CREATE INDEX IF NOT EXISTS messages_open ON messages(run_id, to_agent, delivered_at);
"""


@dataclass
class Run:
    id: int
    name: str
    project_path: str
    config_json: str
    goal: str
    workdir: str
    status: str
    paused_until: float | None
    pause_reason: str | None
    plan_state: str | None  # None, "pending" (waiting for approval), "approved", "active"
    question: str | None  # Mother's open question to the user
    answer: str | None  # the user's answer, until it is delivered to Mother
    # team_state: "planning" (Mother plans, no team yet) → "chosen" (tell her the team) → "assigning"
    # (she puts names on the steps; the user confirms) → "ready" (she delegates)
    team_state: str | None
    # the user's requested changes to the plan, until they are delivered to Mother
    plan_feedback: str | None
    result: str | None
    error: str | None
    created_at: float
    updated_at: float

    @property
    def config(self) -> dict:
        return json.loads(self.config_json)


@dataclass
class Job:
    id: int
    run_id: int
    parent_id: int | None
    agent: str
    task: str
    depth: int
    status: str
    session_id: str | None
    resume_note: str | None
    result: str | None
    error: str | None
    attempts: int
    cost_usd: float
    delivered: int
    created_at: float
    started_at: float | None
    finished_at: float | None


@dataclass
class Event:
    id: int
    run_id: int
    job_id: int | None
    ts: float
    kind: str
    text: str


@dataclass
class Message:
    id: int
    run_id: int
    to_agent: str
    text: str
    created_at: float
    delivered_at: float | None
    job_id: int | None  # the job it was delivered to


@dataclass
class Usage:
    job_id: int
    model: str | None
    context_tokens: int | None
    context_window: int | None
    updated_at: float


@dataclass
class VendorUsage:
    vendor: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    images: int


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = str(path or paths.db_path())
        self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a database was created."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(runs)")}
        if "plan_state" not in cols:
            self._conn.execute("ALTER TABLE runs ADD COLUMN plan_state TEXT")
        for col in ("question", "answer", "team_state", "plan_feedback"):
            if col not in cols:
                self._conn.execute(f"ALTER TABLE runs ADD COLUMN {col} TEXT")

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    # ---- runs ------------------------------------------------------------

    def create_run(
        self,
        *,
        name: str,
        project_path: str,
        config: dict,
        goal: str,
        workdir: str,
        root_agent: str,
        root_task: str | None = None,
        plan_state: str | None = None,
        team_state: str = "ready",
    ) -> tuple[Run, Job]:
        now = time.time()
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO runs(name, project_path, config_json, goal, workdir, status, plan_state,"
                " team_state, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (name, project_path, json.dumps(config), goal, workdir, "queued", plan_state, team_state, now, now),
            )
            run_id = cur.lastrowid
            cur = c.execute(
                "INSERT INTO jobs(run_id, parent_id, agent, task, depth, status, created_at) VALUES (?,?,?,?,?,?,?)",
                (run_id, None, root_agent, root_task or goal, 0, "queued", now),
            )
            job_id = cur.lastrowid
        return self.get_run(run_id), self.get_job(job_id)

    def get_run(self, run_id: int) -> Run | None:
        row = self._conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return Run(**dict(row)) if row else None

    def list_runs(self, *, active_only: bool = False, limit: int = 50) -> list[Run]:
        q = "SELECT * FROM runs"
        args: tuple[Any, ...] = ()
        if active_only:
            q += f" WHERE status IN ({','.join('?' * len(RUN_ACTIVE))})"
            args = RUN_ACTIVE
        q += " ORDER BY id DESC LIMIT ?"
        return [Run(**dict(r)) for r in self._conn.execute(q, args + (limit,))]

    def update_run(self, run_id: int, **fields: Any) -> None:
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        self._conn.execute(f"UPDATE runs SET {cols} WHERE id=?", (*fields.values(), run_id))

    # ---- jobs ------------------------------------------------------------

    def get_job(self, job_id: int) -> Job | None:
        row = self._conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return Job(**dict(row)) if row else None

    def jobs_for_run(self, run_id: int) -> list[Job]:
        rows = self._conn.execute("SELECT * FROM jobs WHERE run_id=? ORDER BY id", (run_id,))
        return [Job(**dict(r)) for r in rows]

    def count_jobs(self, run_id: int) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM jobs WHERE run_id=?", (run_id,)).fetchone()[0]

    def create_child_job(self, parent: Job, agent: str, task: str) -> Job:
        now = time.time()
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO jobs(run_id, parent_id, agent, task, depth, status, created_at) VALUES (?,?,?,?,?,?,?)",
                (parent.run_id, parent.id, agent, task, parent.depth + 1, "queued", now),
            )
            c.execute("UPDATE jobs SET status='waiting' WHERE id=?", (parent.id,))
            job_id = cur.lastrowid
        return self.get_job(job_id)

    def update_job(self, job_id: int, **fields: Any) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        self._conn.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*fields.values(), job_id))

    def children(self, job_id: int) -> list[Job]:
        rows = self._conn.execute("SELECT * FROM jobs WHERE parent_id=? ORDER BY id", (job_id,))
        return [Job(**dict(r)) for r in rows]

    def pending_children(self, job_id: int) -> list[Job]:
        """Children whose result has not reached the parent yet."""
        return [c for c in self.children(job_id) if not c.delivered]

    def run_totals(self) -> dict[int, tuple[int, float]]:
        """(job count, cost) per run, in one query."""
        rows = self._conn.execute("SELECT run_id, COUNT(*), COALESCE(SUM(cost_usd), 0) FROM jobs GROUP BY run_id")
        return {r[0]: (r[1], r[2]) for r in rows}

    def run_costs(self) -> dict[int, dict[str | None, float]]:
        """Cost per run, split by how the jobs signed in (None: not recorded, older jobs)."""
        rows = self._conn.execute(
            "SELECT j.run_id, a.auth, SUM(j.cost_usd) FROM jobs j LEFT JOIN job_auth a ON a.job_id = j.id "
            "WHERE j.cost_usd > 0 GROUP BY j.run_id, a.auth"
        )
        out: dict[int, dict[str | None, float]] = {}
        for run_id, auth, cost in rows:
            out.setdefault(run_id, {})[auth] = cost
        return out

    # ---- how jobs signed in ------------------------------------------------

    def set_job_auth(self, job_id: int, auth: str) -> None:
        self._conn.execute(
            "INSERT INTO job_auth(job_id, auth) VALUES (?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET auth=CASE WHEN auth=excluded.auth THEN auth ELSE 'mixed' END",
            (job_id, auth),
        )

    def auth_for_run(self, run_id: int) -> dict[int, str]:
        rows = self._conn.execute(
            "SELECT a.job_id, a.auth FROM job_auth a JOIN jobs j ON j.id = a.job_id WHERE j.run_id=?", (run_id,)
        )
        return {r[0]: r[1] for r in rows}

    # ---- context usage ---------------------------------------------------

    def set_usage(
        self, job_id: int, *, model: str | None = None, tokens: int | None = None, window: int | None = None
    ) -> None:
        """Record a job's context use; fields left as None keep their stored value."""
        self._conn.execute(
            "INSERT INTO job_usage(job_id, model, context_tokens, context_window, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET model=COALESCE(excluded.model, model), "
            "context_tokens=COALESCE(excluded.context_tokens, context_tokens), "
            "context_window=COALESCE(excluded.context_window, context_window), updated_at=excluded.updated_at",
            (job_id, model, tokens, window, time.time()),
        )

    def usage_for_run(self, run_id: int) -> dict[int, Usage]:
        rows = self._conn.execute(
            "SELECT u.* FROM job_usage u JOIN jobs j ON j.id = u.job_id WHERE j.run_id=?", (run_id,)
        )
        return {r["job_id"]: Usage(**dict(r)) for r in rows}

    def known_windows(self) -> dict[str, int]:
        """Context window per model id, learned from finished turns (the CLI reports it only then)."""
        rows = self._conn.execute(
            "SELECT model, context_window FROM job_usage WHERE model IS NOT NULL AND context_window IS NOT NULL "
            "ORDER BY updated_at"
        )
        return {r[0]: r[1] for r in rows}

    # ---- other vendors (openai-mcp) ----------------------------------------

    def add_vendor_usage(
        self,
        run_id: int,
        job_id: int | None,
        *,
        vendor: str,
        model: str,
        kind: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        images: int = 0,
    ) -> None:
        self._conn.execute(
            "INSERT INTO vendor_usage(run_id, job_id, ts, vendor, model, kind, input_tokens, output_tokens, images) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, job_id, time.time(), vendor, model, kind, input_tokens, output_tokens, images),
        )

    def vendor_usage_for_run(self, run_id: int) -> list[VendorUsage]:
        """Totals per vendor and model, most used first."""
        rows = self._conn.execute(
            "SELECT vendor, model, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(images) FROM vendor_usage "
            "WHERE run_id=? GROUP BY vendor, model ORDER BY COUNT(*) DESC, model",
            (run_id,),
        )
        return [VendorUsage(*r) for r in rows]

    # ---- messages from the user -------------------------------------------

    def add_message(self, run_id: int, to_agent: str, text: str) -> int:
        cur = self._conn.execute(
            "INSERT INTO messages(run_id, to_agent, text, created_at) VALUES (?,?,?,?)",
            (run_id, to_agent, text, time.time()),
        )
        return cur.lastrowid

    def has_messages(self, run_id: int, agent: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM messages WHERE run_id=? AND to_agent=? AND delivered_at IS NULL LIMIT 1", (run_id, agent)
        ).fetchone()
        return row is not None

    def take_messages(self, run_id: int, agent: str, job_id: int) -> list[Message]:
        """The agent's undelivered messages, oldest first, marked delivered to `job_id`.

        Atomic: the engine, the agent's hook and its delegate call may all look at once, and each
        message must reach the agent exactly once.
        """
        with self.tx() as c:
            rows = c.execute(
                "SELECT * FROM messages WHERE run_id=? AND to_agent=? AND delivered_at IS NULL ORDER BY id",
                (run_id, agent),
            ).fetchall()
            if rows:
                c.execute(
                    f"UPDATE messages SET delivered_at=?, job_id=? WHERE id IN ({','.join('?' * len(rows))})",
                    (time.time(), job_id, *(r["id"] for r in rows)),
                )
        return [Message(**dict(r)) for r in rows]

    def messages(self, run_id: int) -> list[Message]:
        rows = self._conn.execute("SELECT * FROM messages WHERE run_id=? ORDER BY id", (run_id,))
        return [Message(**dict(r)) for r in rows]

    # ---- events ----------------------------------------------------------

    def add_event(self, run_id: int, job_id: int | None, kind: str, text: str) -> None:
        self._conn.execute(
            "INSERT INTO events(run_id, job_id, ts, kind, text) VALUES (?,?,?,?,?)",
            (run_id, job_id, time.time(), kind, text),
        )

    def events(self, run_id: int, *, after_id: int = 0, job_id: int | None = None, limit: int = 500) -> list[Event]:
        q = "SELECT * FROM events WHERE run_id=? AND id>?"
        args: list[Any] = [run_id, after_id]
        if job_id is not None:
            q += " AND job_id=?"
            args.append(job_id)
        q += " ORDER BY id LIMIT ?"
        args.append(limit)
        return [Event(**dict(r)) for r in self._conn.execute(q, args)]

    def last_activity(
        self, run_id: int, kinds: tuple[str, ...] = ("tool", "text", "delegate", "limit", "ask")
    ) -> dict[int, Event]:
        """The latest event of each job among `kinds`: what an agent is doing right now."""
        marks = ",".join("?" * len(kinds))
        rows = self._conn.execute(
            f"SELECT e.* FROM events e JOIN (SELECT job_id, MAX(id) AS id FROM events WHERE run_id=? "
            f"AND job_id IS NOT NULL AND kind IN ({marks}) GROUP BY job_id) m ON m.id = e.id",
            (run_id, *kinds),
        )
        return {r["job_id"]: Event(**dict(r)) for r in rows}

    def tail_events(self, run_id: int, n: int = 100) -> list[Event]:
        rows = self._conn.execute(
            "SELECT * FROM events WHERE run_id=? ORDER BY id DESC LIMIT ?", (run_id, n)
        ).fetchall()
        return [Event(**dict(r)) for r in reversed(rows)]
