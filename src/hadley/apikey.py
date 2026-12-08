"""How agents sign in, and the Anthropic API key used with `api_key`.

The sign-in mode is the user's own setting (`hadley auth`), since whoever runs a project pays for
it; a project file may override it with `auth:`.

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
# Keys agents never see, whatever their sign-in. An MCP server that needs one gets it through its
# own `env:` in the project file, so only that server holds it.
OPENAI_KEY_VAR = "OPENAI_API_KEY"
HIDDEN_FROM_AGENTS = (OPENAI_KEY_VAR,)
AUTH_VAR = "HADLEY_AUTH"  # overrides the stored setting (handy in scripts and CI)
AUTH_MODES = ("subscription", "api_key")
DEFAULT_AUTH = "subscription"  # nothing is billed per token unless the user chose so
_CHECK_URL = "https://api.anthropic.com/v1/models?limit=1"


def mask(key: str) -> str:
    """Enough of a key to recognise it, never enough to use it."""
    key = key.strip()
    return f"{key[:7]}…{key[-4:]}" if len(key) > 16 else "…"


def _read_lines() -> list[str]:
    f = paths.env_file()
    return f.read_text().splitlines() if f.is_file() else []


def _is_key_line(line: str, var: str = API_KEY_VAR) -> bool:
    name = line.strip().removeprefix("export ").partition("=")[0].strip()
    return name == var


def stored_key(var: str = API_KEY_VAR) -> str | None:
    """The key in Hadley's env file, if any."""
    for line in _read_lines():
        if _is_key_line(line, var) and not line.strip().startswith("#"):
            value = line.partition("=")[2].strip().strip("'\"")
            return value or None
    return None


def current_key(var: str = API_KEY_VAR) -> tuple[str | None, str]:
    """The key agents would get, and where it comes from ('environment', 'Hadley's env file' or '')."""
    if os.environ.get(var):
        return os.environ[var], "environment"
    key = stored_key(var)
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


def save_key(key: str, var: str = API_KEY_VAR) -> None:
    """Store the key in Hadley's env file, replacing an earlier one."""
    key = key.strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("that does not look like an API key")
    lines = [line for line in _read_lines() if not _is_key_line(line, var)]
    lines.append(f"{var}={key}")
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


def _settings_file():
    return paths.home() / "settings.json"


def _settings() -> dict:
    f = _settings_file()
    try:
        data = json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def user_auth() -> tuple[str | None, str]:
    """The user's own sign-in mode and where it comes from, or (None, "") when they never chose."""
    env = os.environ.get(AUTH_VAR, "").strip()
    if env in AUTH_MODES:
        return env, f"${AUTH_VAR}"
    stored = _settings().get("auth")
    if stored in AUTH_MODES:
        return stored, "your setting"
    return None, ""


def set_user_auth(mode: str) -> None:
    if mode not in AUTH_MODES:
        raise ValueError(f"auth must be one of: {', '.join(AUTH_MODES)}")
    data = _settings()
    data["auth"] = mode
    f = _settings_file()
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, f)


def resolve(project_auth: str | None) -> str:
    """The sign-in mode an agent really uses: the project file's override, else the user's setting,
    else subscription."""
    return project_auth or user_auth()[0] or DEFAULT_AUTH
