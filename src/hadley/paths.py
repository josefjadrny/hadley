"""Where Hadley keeps its state."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def home() -> Path:
    """State directory. Override with HADLEY_HOME."""
    env = os.environ.get("HADLEY_HOME")
    if env:
        p = Path(env).expanduser()
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "hadley"
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        p = Path(base) / "hadley"
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    return home() / "hadley.db"


def daemon_lock_path() -> Path:
    return home() / "daemon.lock"


def run_lock_path(run_id: int) -> Path:
    return run_dir(run_id) / "lock"


def run_dir(run_id: int) -> Path:
    p = home() / "runs" / str(run_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def log_dir() -> Path:
    p = home() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p
