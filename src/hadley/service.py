"""Install the engine as a user service (systemd on Linux, launchd on macOS),
so runs continue after a reboot."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import paths

LABEL = "dev.hadley.engine"
UNIT = "hadley.service"


def _command() -> list[str]:
    return [sys.executable, "-m", "hadley", "daemon"]


def _env() -> dict[str, str]:
    # Services start with a minimal PATH; keep the one where `claude` is found.
    env = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"), "HADLEY_HOME": str(paths.home())}
    # Secrets such as ANTHROPIC_API_KEY are deliberately not written to the unit file.
    if "HADLEY_CLAUDE_BIN" in os.environ:
        env["HADLEY_CLAUDE_BIN"] = os.environ["HADLEY_CLAUDE_BIN"]
    return env


# ---- systemd ---------------------------------------------------------------


def systemd_unit_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "systemd" / "user" / UNIT


def systemd_unit() -> str:
    env_lines = "\n".join(f'Environment="{k}={v}"' for k, v in _env().items())
    exec_start = " ".join(_command())
    return f"""[Unit]
Description=Hadley agent engine
After=network-online.target

[Service]
Type=simple
ExecStart={exec_start}
{env_lines}
Restart=on-failure
RestartSec=10
KillMode=mixed
TimeoutStopSec=30

[Install]
WantedBy=default.target
"""


# ---- launchd ---------------------------------------------------------------


def launchd_plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def launchd_plist() -> str:
    args = "\n".join(f"        <string>{a}</string>" for a in _command())
    env = "\n".join(f"        <key>{k}</key>\n        <string>{v}</string>" for k, v in _env().items())
    log = paths.log_dir() / "engine.log"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{args}
    </array>
    <key>EnvironmentVariables</key>
    <dict>
{env}
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>{log}</string>
    <key>StandardErrorPath</key>
    <string>{log}</string>
</dict>
</plist>
"""


# ---- actions ---------------------------------------------------------------


def _sh(*cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def install() -> list[str]:
    msgs = []
    if sys.platform == "darwin":
        p = launchd_plist_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            _sh("launchctl", "unload", str(p), check=False)
        p.write_text(launchd_plist())
        _sh("launchctl", "load", "-w", str(p))
        msgs.append(f"installed launchd agent {p}")
    elif shutil.which("systemctl"):
        p = systemd_unit_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(systemd_unit())
        _sh("systemctl", "--user", "daemon-reload")
        _sh("systemctl", "--user", "enable", "--now", UNIT)
        msgs.append(f"installed systemd user unit {p}")
        linger = _sh("loginctl", "show-user", os.environ.get("USER", ""), "--property=Linger", check=False)
        if "Linger=yes" not in linger.stdout:
            msgs.append(
                "note: the service starts when you log in. To start it at boot without logging in, run:\n"
                f"  sudo loginctl enable-linger {os.environ.get('USER', '$USER')}"
            )
    else:
        raise RuntimeError("no supported service manager found (need systemd or launchd)")
    return msgs


def uninstall() -> list[str]:
    if sys.platform == "darwin":
        p = launchd_plist_path()
        if p.exists():
            _sh("launchctl", "unload", "-w", str(p), check=False)
            p.unlink()
        return [f"removed {p}"]
    p = systemd_unit_path()
    _sh("systemctl", "--user", "disable", "--now", UNIT, check=False)
    if p.exists():
        p.unlink()
    _sh("systemctl", "--user", "daemon-reload", check=False)
    return [f"removed {p}"]


def status() -> str:
    if sys.platform == "darwin":
        r = _sh("launchctl", "list", LABEL, check=False)
        return "running" if r.returncode == 0 else "not installed / not running"
    r = _sh("systemctl", "--user", "is-active", UNIT, check=False)
    return r.stdout.strip() or "unknown"
