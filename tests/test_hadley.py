import asyncio
import json
import stat
import sys
from pathlib import Path

import pytest

from hadley.config import parse_project
from hadley.engine import Engine
from hadley.providers.claude_code import ClaudeCodeProvider
from hadley.store import Store

FAKE = Path(__file__).parent / "fake_claude.py"


def project_dict(**over):
    d = {
        "version": 1,
        "name": "demo",
        "root": "mother",
        "limits": {"retries": 1},
        "agents": {
            "mother": {"purpose": "lead", "can_call": ["coder"]},
            "coder": {"purpose": "code", "can_call": ["tester"]},
            "tester": {"purpose": "test"},
            "loner": {"purpose": "unused"},
        },
    }
    d.update(over)
    return d


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HADLEY_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_CLAUDE_STATE", str(tmp_path / "fake"))
    wrapper = tmp_path / "claude"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {FAKE} "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("HADLEY_CLAUDE_BIN", str(wrapper))
    return tmp_path


def make_run(tmp_path, goal, **over):
    store = Store()
    pf = tmp_path / "hadley.yaml"
    pf.write_text("placeholder")
    p = parse_project(project_dict(**over))
    run, _root = store.create_run(
        name=p.name,
        project_path=str(pf),
        config=p.model_dump(mode="json"),
        goal=goal,
        workdir=str(tmp_path / "ws"),
        root_agent=p.root,
    )
    return store, run


def calls(tmp_path):
    f = tmp_path / "fake" / "calls.log"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


async def drive(store, run_id, timeout=60):
    eng = Engine(store, only_run=run_id, stop_when_idle=True, poll=0.1, limit_grace=0, retry_backoff=0)
    await asyncio.wait_for(eng.serve(), timeout)


# ---- config -----------------------------------------------------------------


def test_config_defaults_and_tree():
    p = parse_project(project_dict(defaults={"model": "sonnet"}))
    assert p.agents["coder"].model == "sonnet"
    assert any("loner" in w for w in p.warnings())
    lines = p.tree_lines()
    assert lines[0].startswith("Mother")
    assert any("tester" in line for line in lines)


@pytest.mark.parametrize(
    "bad",
    [
        {"root": "nobody"},
        {"agents": {"mother": {"purpose": "x", "can_call": ["ghost"]}}},
        {"agents": {"mother": {"purpose": "x", "can_call": ["mother"]}}},
        {"agents": {"mother": {"purpose": "x", "context_window": 5000}}},
        {"agents": {"mother": {"purpose": "x", "unknown_field": 1}}},
    ],
)
def test_config_rejects(bad):
    with pytest.raises(ValueError):
        parse_project(project_dict(**bad))


def test_command_line_building():
    p = parse_project(
        project_dict(
            agents={
                "mother": {
                    "purpose": "lead",
                    "model": "opus",
                    "effort": "high",
                    "context_window": 200000,
                    "permission_mode": "bypassPermissions",
                    "allowed_tools": ["Bash"],
                }
            }
        )
    )
    from hadley.providers.base import AgentSpec

    spec = AgentSpec(
        name="mother",
        agent=p.agents["mother"],
        system_prompt="S",
        workdir=Path("."),
        delegate_mcp={"command": "x", "args": []},
    )
    cmd = ClaudeCodeProvider("claude").build_command(spec, session_id="abc", resume=False)
    assert cmd[:2] == ["claude", "-p"]
    for pair in [
        ("--model", "opus"),
        ("--effort", "high"),
        ("--autocompact", "200000"),
        ("--session-id", "abc"),
        ("--permission-mode", "bypassPermissions"),
    ]:
        i = cmd.index(pair[0])
        assert cmd[i + 1] == pair[1]
    assert "mcp__hadley__delegate" in cmd[cmd.index("--allowedTools") + 1]
    assert "Bash" in cmd[cmd.index("--allowedTools") + 1]
    resume = ClaudeCodeProvider("claude").build_command(spec, session_id="abc", resume=True)
    assert resume[resume.index("--resume") + 1] == "abc"


def test_limit_detection_from_text():
    o = ClaudeCodeProvider._outcome(
        {"type": "result", "is_error": True, "result": "Claude AI usage limit reached|1900000000"},
        "s",
        1,
        "",
        False,
        None,
    )
    assert o.kind == "limit" and o.reset_at == 1900000000
    o = ClaudeCodeProvider._outcome({"type": "result", "is_error": False, "result": "ok"}, "s", 0, "", False, None)
    assert o.kind == "done" and o.result == "ok"


# ---- engine end to end (fake claude) ---------------------------------------------


async def test_delegation_chain(env):
    store, run = make_run(env, "DELEGATE coder write the thing")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    assert "mother done" in r.result and "coder done: write the thing" in r.result
    jobs = store.jobs_for_run(run.id)
    assert [j.agent for j in jobs] == ["mother", "coder"]
    assert all(j.status == "done" for j in jobs)
    assert jobs[1].delivered == 1


async def test_delegate_not_allowed(env):
    store, run = make_run(env, "DELEGATE tester sneaky")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done"
    assert "may not delegate to 'tester'" in r.result
    assert len(store.jobs_for_run(run.id)) == 1


async def test_usage_limit_pauses_and_resumes_same_session(env):
    store, run = make_run(env, "DELEGATE coder LIMIT_ONCE do work")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    kinds = [e.kind for e in store.events(run.id)]
    assert "limit" in kinds
    coder_calls = [c for c in calls(env) if c["agent"] == "coder"]
    assert len(coder_calls) == 2
    assert coder_calls[1]["resumed"] and coder_calls[1]["sid"] == coder_calls[0]["sid"]
    # mother was stopped during the pause and resumed with the child's report
    mother_calls = [c for c in calls(env) if c["agent"] == "mother"]
    assert mother_calls[-1]["resumed"]
    assert "coder done" in mother_calls[-1]["prompt"]
    assert "coder done" in r.result


async def test_error_retry(env):
    store, run = make_run(env, "FAIL_ONCE solo task")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done"
    assert len(calls(env)) == 2 and calls(env)[1]["resumed"]


async def test_error_exhausts_retries(env):
    store, run = make_run(env, "FAIL_ONCE again", limits={"retries": 0})
    await drive(store, run.id)
    assert store.get_run(run.id).status == "failed"


async def test_recovery_after_restart(env):
    """Engine died while mother waited on coder, and coder finished afterwards."""
    store, run = make_run(env, "lead task")
    root = store.jobs_for_run(run.id)[0]
    # mother ran before (session exists in the fake) and is now waiting on a finished child
    (env / "fake").mkdir(exist_ok=True)
    (env / "fake" / "sess-1.task").write_text("lead task")
    store.update_job(root.id, status="waiting", session_id="sess-1")
    child = store.create_child_job(store.get_job(root.id), "coder", "x")
    store.update_job(child.id, status="done", result="CHILD REPORT")
    store.update_run(run.id, status="running")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    last = calls(env)[-1]
    assert last["resumed"] and "CHILD REPORT" in last["prompt"]
    assert store.get_job(child.id).delivered == 1


async def test_running_orphan_is_resumed(env):
    store, run = make_run(env, "solo")
    root = store.jobs_for_run(run.id)[0]
    (env / "fake").mkdir(exist_ok=True)
    (env / "fake" / "sess-2.task").write_text("solo")
    store.update_job(root.id, status="running", session_id="sess-2")
    store.update_run(run.id, status="running")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert calls(env)[-1]["resumed"] and "interrupted" in calls(env)[-1]["prompt"]


def test_skills_plugin_dir(env, tmp_path):
    from hadley.engine import build_plugin_dir

    sk = tmp_path / "skills" / "style"
    sk.mkdir(parents=True)
    (sk / "SKILL.md").write_text("---\nname: style\ndescription: d\n---\nbody")
    d = build_plugin_dir(1, "coder", [sk])
    assert (d / ".claude-plugin" / "plugin.json").exists()
    assert (d / "skills" / "style" / "SKILL.md").exists()
    assert build_plugin_dir(1, "x", []) is None


@pytest.mark.parametrize("template", ["minimal", "coding"])
def test_init_templates_are_valid(template):
    import yaml

    from hadley.config import TEMPLATES

    p = parse_project(yaml.safe_load(TEMPLATES[template].format(name="x")))
    assert p.root == "mother"
    if template == "minimal":
        assert list(p.agents) == ["mother"] and not p.agents["mother"].can_call


# ---- aliases ------------------------------------------------------------------


def test_default_aliases_follow_file_order():
    p = parse_project(project_dict())
    assert {n: a.alias for n, a in p.agents.items()} == {
        "mother": "Mother",
        "coder": "Ash",
        "tester": "Bishop",
        "loner": "Call",
    }
    assert p.label("mother") == "Mother" and p.label("coder") == "Ash (coder)"


def test_explicit_alias_is_kept_and_skipped_in_pool():
    d = project_dict()
    d["agents"]["tester"]["alias"] = "Ash"
    p = parse_project(d)
    assert p.agents["tester"].alias == "Ash"
    assert p.agents["coder"].alias == "Bishop"
    assert p.resolve("ash") == "tester" and p.resolve("CODER") == "coder"


def test_alias_pool_overflows_with_suffix():
    agents = {"mother": {"purpose": "m"}} | {f"a{i}": {"purpose": "x"} for i in range(9)}
    p = parse_project(project_dict(agents=agents))
    aliases = [a.alias for a in p.agents.values()]
    assert len(set(aliases)) == len(aliases)
    assert "Ash-2" in aliases


@pytest.mark.parametrize(
    "agents",
    [
        {"mother": {"purpose": "m", "alias": "Sam"}, "b": {"purpose": "x", "alias": "sam"}},
        {"mother": {"purpose": "m", "alias": "b"}, "b": {"purpose": "x"}},
        {"mother": {"purpose": "m", "alias": "  "}},
    ],
)
def test_bad_aliases_rejected(agents):
    with pytest.raises(ValueError):
        parse_project(project_dict(agents=agents))


async def test_delegate_by_alias(env):
    store, run = make_run(env, "DELEGATE Ash do it")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    assert [j.agent for j in store.jobs_for_run(run.id)] == ["mother", "coder"]
    texts = [e.text for e in store.events(run.id)]
    assert any("→ Ash (coder)" in t for t in texts)


# ---- several projects / engines ----------------------------------------------------


async def test_two_engines_work_on_different_runs_in_parallel(env):
    s1, r1 = make_run(env, "solo one")
    s2, r2 = make_run(env, "solo two")
    await asyncio.gather(drive(s1, r1.id), drive(s2, r2.id))
    assert s1.get_run(r1.id).status == "done" and s2.get_run(r2.id).status == "done"


async def test_engine_skips_run_claimed_by_another_process(env):
    from hadley import paths
    from hadley.engine import run_claimed, try_lock

    store, run = make_run(env, "solo")
    lock = try_lock(paths.run_lock_path(run.id))
    assert run_claimed(run.id)
    await drive(store, run.id, timeout=10)  # returns at once: someone else owns the run
    assert store.get_run(run.id).status == "queued"
    lock.close()
    assert not run_claimed(run.id)
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"


def _cli(args, cwd, monkeypatch):
    from typer.testing import CliRunner

    from hadley.cli import app

    monkeypatch.chdir(cwd)
    return CliRunner().invoke(app, args)


def test_run_refuses_busy_workdir_and_status_is_scoped_to_folder(env, monkeypatch):
    a, b = env / "proj-a", env / "proj-b"
    for d in (a, b):
        assert _cli(["init", str(d)], env, monkeypatch).exit_code == 0
        (d / "hadley.yaml").write_text((d / "hadley.yaml").read_text().replace("Describe what you want done.", "x"))
    store = Store()
    for d in (a, b):
        p = parse_project(__import__("yaml").safe_load((d / "hadley.yaml").read_text()))
        store.create_run(
            name=d.name,
            project_path=str((d / "hadley.yaml").resolve()),
            config=p.model_dump(mode="json"),
            goal="x",
            workdir=str((d / "workspace").resolve()),
            root_agent="mother",
        )
    res = _cli(["run", "-d"], a, monkeypatch)
    assert res.exit_code == 1 and "still active" in res.output

    res = _cli(["status"], a, monkeypatch)
    assert "proj-a" in res.output and "proj-b" not in res.output
    res = _cli(["status", "--all"], a, monkeypatch)
    assert "proj-a" in res.output and "proj-b" in res.output
