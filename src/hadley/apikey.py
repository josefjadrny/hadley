"""The Anthropic API key for projects with `auth: api_key`.

The key lives in Hadley's env file (readable by you alone), never in a project
file, so a shared .hadley/ folder never carries it. A key set in the real
environment wins over the stored one, the same as for MCP variables. The
background service reads the env file, so it works there too.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from . import paths

API_KEY_VAR = "ANTHROPIC_API_KEY"
# What else could sign Claude Code in other than the user's subscription login.
SUBSCRIPTION_HIDES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
_CHECK_URL = "https://api.anthropic.com/v1/models?limit=1"


def mask(key: str) -> str:
    """Enough of a key to recognise it, never enough to use it."""
    key = key.strip()
    return f"{key[:7]}…{key[-4:]}" if len(key) > 16 else "…"


def _read_lines() -> list[str]:
    f = paths.env_file()
    return f.read_text().splitlines() if f.is_file() else []


def _is_key_line(line: str) -> bool:
    name = line.strip().removeprefix("export ").partition("=")[0].strip()
    return name == API_KEY_VAR


def stored_key() -> str | None:
    """The key in Hadley's env file, if any."""
    for line in _read_lines():
        if _is_key_line(line) and not line.strip().startswith("#"):
            value = line.partition("=")[2].strip().strip("'\"")
            return value or None
    return None


def current_key() -> tuple[str | None, str]:
    """The key agents would get, and where it comes from ('environment', 'Hadley's env file' or '')."""
    if os.environ.get(API_KEY_VAR):
        return os.environ[API_KEY_VAR], "environment"
    key = stored_key()
    return (key, f"Hadley's env file ({paths.env_file()})") if key else (None, "")


def _write_lines(lines: list[str]) -> None:
    f = paths.env_file()
    tmp = f.with_name(f.name + ".tmp")
    # create it private from the first byte, then swap it in
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    os.chmod(tmp, 0o600)
    os.replace(tmp, f)


def save_key(key: str) -> None:
    """Store the key in Hadley's env file, replacing an earlier one."""
    key = key.strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("that does not look like an API key")
    lines = [line for line in _read_lines() if not _is_key_line(line)]
    lines.append(f"{API_KEY_VAR}={key}")
    _write_lines(lines)


def remove_key() -> bool:
    """Delete the stored key. True if there was one."""
    lines = _read_lines()
    kept = [line for line in lines if not _is_key_line(line)]
    if len(kept) == len(lines):
        return False
    _write_lines(kept)
    return True


def check_key(key: str, timeout: float = 10) -> tuple[bool | None, str]:
    """Ask Anthropic whether the key works (listing models is free).

    Returns (True, ...) when it works, (False, reason) when Anthropic refuses it,
    and (None, reason) when the check itself could not be made (offline, say).
    """
    req = urllib.request.Request(
        _CHECK_URL,
        headers={"x-api-key": key.strip(), "anthropic-version": "2023-06-01", "user-agent": "hadley"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return True, "the key works"
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode() or "{}").get("error", {}).get("message", "")
        except (ValueError, AttributeError):
            detail = ""
        if e.code in (401, 403):
            return False, detail or "Anthropic refused the key"
        return None, f"could not check the key (HTTP {e.code}{': ' + detail if detail else ''})"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return None, f"could not check the key ({getattr(e, 'reason', e)})"


def auth_env(auth: str | None, environ: dict[str, str] | None = None) -> tuple[dict[str, str], list[str], str | None]:
    """What an agent's process needs for its sign-in mode: (variables to set, variables to hide, problem).

    `environ` is the merged environment (real environment over Hadley's env file).
    """
    if auth == "subscription":
        return {}, list(SUBSCRIPTION_HIDES), None
    if auth == "api_key":
        env = paths.mcp_environ() if environ is None else environ
        key = env.get(API_KEY_VAR)
        if not key:
            return {}, [], "auth is api_key but no API key is set: run `hadley api-key` (or set ANTHROPIC_API_KEY)"
        # an auth token would win over the key in Claude Code; hide it so the key is really used
        return {API_KEY_VAR: key}, ["ANTHROPIC_AUTH_TOKEN"], None
    return {}, [], None
