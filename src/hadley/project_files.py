"""Files Hadley keeps inside a project's .hadley/ folder.

    .hadley/
    ├── hadley.yaml        the team and the task (written by you)
    ├── skills/            skill folders referenced from hadley.yaml
    ├── plan.md            Mother's plan for the current or last run
    ├── runs/<id>/         archive per run: plan.md and report.md
    └── .gitignore         ignores runs/

Commit .hadley/ to share the team and the plan, or add it to your project's
.gitignore to keep Hadley private.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import DEFAULT_FILENAME, HADLEY_DIR
from .store import Run

PLAN_FILE = "plan.md"
REPORT_FILE = "report.md"
RUNS_DIR = "runs"
GITIGNORE = "# Per-run archive (plans and final reports). Remove this line to commit it.\nruns/\n"


def hadley_dir_of(run: Run) -> Path:
    return Path(run.project_path).parent


def plan_path(hadley_dir: Path) -> Path:
    return hadley_dir / PLAN_FILE


def run_archive_dir(hadley_dir: Path, run_id: int) -> Path:
    return hadley_dir / RUNS_DIR / str(run_id)


def read_plan(hadley_dir: Path) -> str | None:
    p = plan_path(hadley_dir)
    return p.read_text() if p.is_file() else None


def write_plan(hadley_dir: Path, text: str) -> None:
    p = plan_path(hadley_dir)
    tmp = p.with_suffix(".md.tmp")
    tmp.write_text(text.rstrip() + "\n")
    tmp.replace(p)


def archive_run(run: Run) -> Path | None:
    """Keep the plan and the final report of a finished run under .hadley/runs/<id>/.

    The plan of a done or cancelled run moves there, so the next run starts fresh. A failed run
    leaves its plan in place, so you can carry on from it (`hadley run --from-plan`).
    """
    hd = hadley_dir_of(run)
    if not hd.is_dir():
        return None
    dest = run_archive_dir(hd, run.id)
    dest.mkdir(parents=True, exist_ok=True)
    plan = read_plan(hd)
    if plan:
        (dest / PLAN_FILE).write_text(plan)
        if run.status in ("done", "cancelled"):
            plan_path(hd).unlink(missing_ok=True)
    report = run.result or run.error
    if report:
        (dest / REPORT_FILE).write_text(f"# Run {run.id}: {run.status}\n\n{report.rstrip()}\n")
    return dest


def plan_for_run(run: Run) -> str | None:
    """The plan of a run: the live plan while it is active, else its archived copy."""
    hd = hadley_dir_of(run)
    if run.status in ("queued", "running", "paused"):
        return read_plan(hd)
    archived = run_archive_dir(hd, run.id) / PLAN_FILE
    if archived.is_file():
        return archived.read_text()
    return None


def describe_existing(project_dir: Path) -> list[str]:
    """What an existing .hadley/ folder contains, for the `hadley init` prompt."""
    hd = project_dir / HADLEY_DIR
    if not hd.exists():
        return []
    out = []
    if (hd / DEFAULT_FILENAME).is_file():
        out.append(f"{DEFAULT_FILENAME} (the team and the task)")
    skills = hd / "skills"
    if skills.is_dir() and any(skills.iterdir()):
        out.append(f"skills/ ({sum(1 for _ in skills.iterdir())} skill folders)")
    if plan_path(hd).is_file():
        out.append(f"{PLAN_FILE} (Mother's plan)")
    runs = hd / RUNS_DIR
    if runs.is_dir() and any(runs.iterdir()):
        out.append(f"{RUNS_DIR}/ (archive of {sum(1 for _ in runs.iterdir())} runs)")
    known = {DEFAULT_FILENAME, "skills", PLAN_FILE, RUNS_DIR, ".gitignore"}
    other = [p.name for p in hd.iterdir() if p.name not in known]
    if other:
        out.append("other files: " + ", ".join(sorted(other)))
    return out


def init_project(project_dir: Path, template_text: str, *, wipe: bool = False) -> Path:
    hd = project_dir / HADLEY_DIR
    if wipe and hd.exists():
        shutil.rmtree(hd)
    hd.mkdir(parents=True, exist_ok=True)
    (hd / DEFAULT_FILENAME).write_text(template_text)
    (hd / ".gitignore").write_text(GITIGNORE)
    return hd / DEFAULT_FILENAME
