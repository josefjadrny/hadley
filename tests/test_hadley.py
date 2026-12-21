import asyncio
import json
import stat
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hadley.cli import app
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
    monkeypatch.setenv("HADLEY_DELEGATE_POLL", "0.1")  # the real 2 s wait only slows the tests down
    wrapper = tmp_path / "claude"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {FAKE} "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("HADLEY_CLAUDE_BIN", str(wrapper))
    return tmp_path


def make_run(tmp_path, goal, team_state="ready", **over):
    store = Store()
    (tmp_path / ".hadley").mkdir(exist_ok=True)
    pf = tmp_path / ".hadley" / "hadley.yaml"
    pf.write_text("placeholder")
    p = parse_project(project_dict(**over))
    run, _root = store.create_run(
        name=p.name,
        project_path=str(pf),
        config=p.model_dump(mode="json"),
        goal=goal,
        workdir=str(tmp_path / "ws"),
        root_agent=p.root,
        team_state=team_state,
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
        {"agents": {"mother": {"purpose": "x", "mcp": ["nope"]}}},
        {"mcp_servers": {"hadley": {"command": "x"}}},
        {"mcp_servers": {"web": {"type": "http"}}},
        {"mcp_servers": {"local": {"args": ["x"]}}},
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
                    "can_call": ["coder"],
                },
                "coder": {"purpose": "code"},
            }
        )
    )
    from hadley.providers.base import AgentSpec

    spec = AgentSpec(
        name="mother",
        agent=p.agents["mother"],
        system_prompt="S",
        workdir=Path("."),
        mcp_server={"command": "x", "args": []},
        mcp_tools=["mcp__hadley__delegate"],
        protected_dirs=[Path("/proj/.hadley")],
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
    denied = cmd[cmd.index("--disallowedTools") + 1 :]
    assert "Read(//proj/.hadley/**)" in denied and "Edit(//proj/.hadley/**)" in denied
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


def test_late_turn_does_not_replace_the_report():
    merge = ClaudeCodeProvider._merge_results
    report = {"type": "result", "is_error": False, "result": "full report", "total_cost_usd": 1.5}
    late = {"type": "result", "is_error": False, "result": "late note", "total_cost_usd": 1.6}
    m = merge([report, late])
    assert m["result"].startswith("full report") and "late note" in m["result"]
    assert m["total_cost_usd"] == 1.6
    assert merge([report]) is report and merge([]) is None
    assert merge([report, dict(report)])["result"] == "full report"  # a repeat is not added twice
    limited = {"type": "result", "is_error": True, "result": "You've hit your limit"}
    m = merge([report, limited])
    assert m["is_error"] and m["result"] == "full report"  # status from the last turn
    o = ClaudeCodeProvider._outcome(merge([report, late]), "s", 0, "", False, None)
    assert o.kind == "done" and o.result.startswith("full report")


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


def test_context_overflow_detection():
    o = ClaudeCodeProvider._outcome(
        {"type": "result", "is_error": True, "result": "Prompt is too long"}, "s", 1, "", False, None
    )
    assert o.kind == "context"


async def test_context_overflow_starts_a_fresh_session(env):
    store, run = make_run(env, "DELEGATE coder OVERFLOW_ONCE big job")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    coder = [c for c in calls(env) if c["agent"] == "coder"]
    assert len(coder) == 2
    assert not coder[1]["resumed"] and coder[1]["sid"] != coder[0]["sid"]
    assert coder[1]["prompt"].startswith("OVERFLOW_ONCE big job")
    assert "fresh start" in coder[1]["prompt"] and "plan_read" not in coder[1]["prompt"]
    assert any("ran out of context" in e.text for e in store.events(run.id))


async def test_mother_fresh_start_reads_plan(env):
    store, run = make_run(env, "OVERFLOW_ONCE lead it")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert "plan_read" in calls(env)[1]["prompt"]


async def test_long_report_is_cut(env):
    store, run = make_run(env, "DELEGATE coder LONG_REPORT write", limits={"retries": 1, "max_report_chars": 1000})
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    assert "report cut at 1000 of" in r.result
    assert len(store.jobs_for_run(run.id)[1].result) > 10_000  # full text kept for the user


async def test_report_survives_a_late_second_turn(env):
    store, run = make_run(env, "DELEGATE coder LATE_NOTE write")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    child = store.jobs_for_run(run.id)[1].result
    assert child.startswith("coder done: LATE_NOTE write"), child
    assert "Later note from the agent" in child and "earlier command" in child
    assert "coder done: LATE_NOTE" in r.result  # Mother got the real report


async def test_context_use_is_recorded_per_job(env):
    store, run = make_run(env, "DELEGATE coder write")
    await drive(store, run.id)
    usage = store.usage_for_run(run.id)
    jobs = store.jobs_for_run(run.id)
    assert {j.id for j in jobs} == set(usage)
    u = usage[jobs[1].id]
    assert (u.model, u.context_tokens, u.context_window) == ("fake-model", 50_000, 200_000)
    assert store.known_windows() == {"fake-model": 200_000}
    assert not [e for e in store.events(run.id) if e.kind == "usage"]  # not a log line
    acts = store.last_activity(run.id)
    assert acts[jobs[1].id].text == "coder working"


def test_tui_helpers():
    from hadley.store import Event, Usage
    from hadley.tui import activity, context_cell, fmt_duration, fmt_tokens, plan_steps

    assert [fmt_tokens(n) for n in (None, 900, 84_300, 1_000_000, 1_500_000)] == ["-", "900", "84k", "1M", "1.5M"]
    assert [fmt_duration(s) for s in (5, 125, 3725)] == ["5s", "2m05s", "1h02m"]
    steps = plan_steps("intro\n- [x] Design (Ash)\n- [ ] Build (Bishop)\n* [X] Ship")
    assert steps == [(True, "Design (Ash)"), (False, "Build (Bishop)"), (True, "Ship")]
    u = Usage(1, "m", 50_000, None, 0.0)
    assert context_cell(u, {}).plain == "50k"
    assert "25%" in context_cell(u, {"m": 200_000}).plain
    tool = Event(1, 1, 1, 0.0, "tool", 'Bash {"command": "npm test", "description": "Run the tests"}')
    assert activity(tool) == "Bash · Run the tests"
    assert activity(Event(1, 1, 1, 0.0, "tool", "mcp__hadley__plan_read {}")) == "hadley:plan_read"
    edit = Event(1, 1, 1, 0.0, "tool", 'Edit {"file_path": "/w/p/src/a.ts", "old_string": "x"}')
    assert activity(edit, "/w/p") == "Edit · src/a.ts"


async def test_tui_shows_the_team(env):
    from textual.widgets import DataTable

    from hadley.tui import HadleyApp

    store, run = make_run(env, "DELEGATE coder write")
    await drive(store, run.id)
    app = HadleyApp(run.id)
    async with app.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        team = app.query_one("#agents", DataTable)
        rows = [[str(c) for c in team.get_row_at(i)] for i in range(team.row_count)]
        assert [r[2] for r in rows] == ["mother", "coder", "tester", "loner"]
        coder = rows[1]
        assert coder[5] == "done" and "25%" in coder[6] and coder[9] == "finished 1 task"
        assert rows[3][9] == "not called yet"
        await pilot.press("t")
        assert app.query_one("#runs").has_class("hidden")


def test_window_report_keeps_the_model_that_answered():
    from hadley.providers.claude_code import _window_report

    # a conversation that moved to a newer model: the old one still has the highest cost
    result = {
        "modelUsage": {
            "claude-sonnet-5-5": {"costUSD": 9.0, "contextWindow": 200_000},
            "claude-sonnet-5-6[1m]": {"costUSD": 0.5, "contextWindow": 1_000_000},
        }
    }
    assert json.loads(_window_report(result, "claude-sonnet-5-6")) == {
        "model": "claude-sonnet-5-6",
        "window": 1_000_000,
    }
    assert json.loads(_window_report(result))["model"] == "claude-sonnet-5-5"


async def test_tui_shows_the_exact_model(env):
    from textual.widgets import DataTable

    from hadley.tui import HadleyApp, model_name

    assert model_name("claude-opus-5-6") == "opus-5-6"
    assert model_name("claude-haiku-4-5-20251001") == "haiku-4-5"
    assert model_name("claude-sonnet-4-5-20250929[1m]") == "sonnet-4-5[1m]"
    assert model_name("sonnet") == "sonnet"

    store, run = make_run(env, "DELEGATE coder write")
    await drive(store, run.id)
    coder = next(j for j in store.jobs_for_run(run.id) if j.agent == "coder")
    store.set_usage(coder.id, model="claude-sonnet-5-5")
    app = HadleyApp(run.id)
    async with app.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        team = app.query_one("#agents", DataTable)
        assert str(team.get_row("coder")[3]) == "sonnet-5-5"
        assert str(team.get_row("tester")[3]) == "default"  # not called yet: only the setting is known
        store.set_usage(coder.id, model="claude-sonnet-5-6-longer")  # the column grows with it
        app.refresh_all()
        await pilot.pause()
        assert str(team.get_row("coder")[3]) == "sonnet-5-6-longer"
        column = next(c for c in team.columns.values() if str(c.label) == "model")
        assert column.content_width >= len("sonnet-5-6-longer")


async def test_tui_job_tree_click_shows_task_and_report(env):
    import io

    from textual.widgets import Static, Tree

    from hadley.tui import HadleyApp

    store, run = make_run(env, "DELEGATE coder write the parser")
    await drive(store, run.id)
    app = HadleyApp(run.id)
    async with app.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        tree = app.query_one("#tree", Tree)
        (mother,) = tree.root.children
        (coder,) = mother.children
        assert mother.allow_expand and not coder.allow_expand  # only a job with sub-jobs folds

        def pane() -> str:
            from rich.console import Console

            console = Console(width=120, record=True, file=io.StringIO())
            console.print(app.query_one("#plan_text", Static).content)
            return console.export_text()

        tree.select_node(coder)
        await pilot.pause()
        assert app._log_agent == "coder" and "only" in app.query_one("#log").border_title
        assert "Job #" in app.query_one("#plan").border_title
        assert "write the parser" in pane() and "coder done: write the parser" in pane()  # task and report
        assert mother.is_expanded  # selecting does not fold anything
        tree.select_node(coder)  # again: back to the plan and everyone's log
        await pilot.pause()
        assert app._log_agent is None and app._detail_job is None
        assert app.query_one("#plan").border_title.startswith("Plan")
        tree.select_node(mother)
        await pilot.pause()
        assert "no report yet" not in pane() and app._log_agent == "mother"
        await pilot.press("c")
        assert app._detail_job is None and app._log_agent is None


async def test_tui_shows_openai_usage(env):
    from hadley.tui import HadleyApp, vendor_line

    store, run = make_run(env, "DELEGATE coder write")
    await drive(store, run.id)
    job = store.jobs_for_run(run.id)[0].id
    store.add_vendor_usage(
        run.id, job, vendor="openai", model="gpt-x", kind="ask", input_tokens=12400, output_tokens=2100
    )
    store.add_vendor_usage(run.id, job, vendor="openai", model="img-1", kind="image", images=1)
    store.add_vendor_usage(run.id, job, vendor="openai", model="img-1", kind="image", images=1)
    line = str(vendor_line(store.vendor_usage_for_run(run.id)))
    assert "openai img-1 2 calls, 2 images" in line and "openai gpt-x 1 call, 12k in / 2k out" in line
    assert vendor_line([]) is None
    app = HadleyApp(run.id)
    async with app.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        from rich.console import Console

        console = Console(width=180, color_system=None)
        with console.capture() as cap:
            console.print(app.query_one("#summary").content)
        assert "openai gpt-x 1 call" in cap.get()


def test_prompts_ask_for_short_reports():
    p = parse_project(project_dict())
    from hadley.prompts import system_prompt

    assert "longer reports are cut off" in system_prompt(p, "coder")
    assert "call `plan_read` first" in system_prompt(p, "mother")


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


async def test_delegate_calls_never_time_out(env):
    store, run = make_run(env, "solo")
    await drive(store, run.id)
    assert calls(env)[0]["timeouts"] == [str(2**31 - 1), "0"]


async def test_mother_ending_her_turn_waits_for_the_child(env):
    """A delegate call cut off on the client side: Mother ends her turn, gets the report later."""
    store, run = make_run(env, "ABANDON coder SLEEP slow work\nRELEASE")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    mother = [c for c in calls(env) if c["agent"] == "mother"]
    assert len(mother) == 2 and mother[1]["resumed"]
    assert "did not reach you" in mother[1]["prompt"] and "coder done: SLEEP slow work" in mother[1]["prompt"]
    coder = store.jobs_for_run(run.id)[1]
    assert coder.status == "done" and coder.delivered == 1
    assert any("continue with the report of" in e.text for e in store.events(run.id))


async def test_second_delegate_is_refused_while_the_first_runs(env):
    store, run = make_run(env, "ABANDON coder SLEEP slow work\nDELEGATE coder again\nRELEASE")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert len(store.jobs_for_run(run.id)) == 2  # refused: no duplicate job
    mother = [c for c in calls(env) if c["agent"] == "mother"]
    assert len(mother) == 2 and "coder done: SLEEP slow work" in mother[1]["prompt"]


async def test_late_report_comes_with_the_next_tool_call(env):
    store, run = make_run(env, "ABANDON coder SLEEP slow work\nRELEASE\nAWAIT_RELEASED\nDELEGATE coder second")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    first = [c for c in calls(env) if c["agent"] == "mother"]
    assert len(first) == 1  # nothing left to deliver after her turn
    assert "coder done: SLEEP slow work" in r.result and "coder done: second" in r.result
    assert all(j.delivered for j in store.jobs_for_run(run.id)[1:])


async def test_queued_parent_waits_for_its_unfinished_child(env):
    """After a usage-limit pause Mother is queued while her delegate is too: the child goes first."""
    store, run = make_run(env, "lead task")
    root = store.jobs_for_run(run.id)[0]
    (env / "fake").mkdir(exist_ok=True)
    (env / "fake" / "sess-3.task").write_text("lead task")
    store.update_job(root.id, status="waiting", session_id="sess-3")
    store.create_child_job(store.get_job(root.id), "coder", "review it")
    store.update_job(root.id, status="queued")
    store.update_run(run.id, status="running")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert [c["agent"] for c in calls(env)] == ["coder", "mother"]
    assert "coder done: review it" in calls(env)[-1]["prompt"]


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
    (sk / "reference.md").write_text("v1")
    d = build_plugin_dir(1, "coder", [sk])
    assert (d / ".claude-plugin" / "plugin.json").exists()
    copied = d / "skills" / "style"
    assert (copied / "SKILL.md").exists() and (copied / "reference.md").read_text() == "v1"
    # a real copy outside the skill folder (agents may not read .hadley/), refreshed on each start
    assert not copied.is_symlink() and copied.resolve() != sk.resolve()
    (sk / "reference.md").write_text("v2")
    build_plugin_dir(1, "coder", [sk])
    assert (copied / "reference.md").read_text() == "v2"
    assert build_plugin_dir(1, "x", []) is None


@pytest.mark.parametrize("template", ["coding", "research"])
def test_init_templates_are_valid(template):
    import yaml

    from hadley.config import BASE_TEMPLATE, TEMPLATES

    p = parse_project(yaml.safe_load(TEMPLATES[template].format(name="x")))
    assert p.root == "mother" and len(p.agents["mother"].can_call) == 3
    base = parse_project(yaml.safe_load(BASE_TEMPLATE.format(name="x")))
    assert not base.has_team and any("no team yet" in w for w in base.warnings())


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
    agents = {"mother": {"purpose": "m", "can_call": ["a0"]}} | {f"a{i}": {"purpose": "x"} for i in range(9)}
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


def _cli(args, cwd, monkeypatch, input=None):
    monkeypatch.chdir(cwd)
    return CliRunner().invoke(app, args, input=input)


def test_run_refuses_busy_workdir_and_status_is_scoped_to_folder(env, monkeypatch):
    a, b = env / "proj-a", env / "proj-b"
    for d in (a, b):
        assert _cli(["init", str(d)], env, monkeypatch).exit_code == 0
        f = d / ".hadley" / "hadley.yaml"
        f.write_text(f.read_text().replace("Describe what you want done.", "x"))
    store = Store()
    for d in (a, b):
        p = parse_project(__import__("yaml").safe_load((d / ".hadley" / "hadley.yaml").read_text()))
        store.create_run(
            name=d.name,
            project_path=str((d / ".hadley" / "hadley.yaml").resolve()),
            config=p.model_dump(mode="json"),
            goal="x",
            workdir=str(d.resolve()),
            root_agent="mother",
        )
    res = _cli(["run", "-d"], a, monkeypatch)
    assert res.exit_code == 1 and "still active" in res.output

    res = _cli(["status"], a, monkeypatch)
    assert "proj-a" in res.output and "proj-b" not in res.output
    res = _cli(["status", "--all"], a, monkeypatch)
    assert "proj-a" in res.output and "proj-b" in res.output
    # commands work from a subfolder too (the project is found like git finds a repo)
    (a / "src" / "deep").mkdir(parents=True)
    res = _cli(["status"], a / "src" / "deep", monkeypatch)
    assert "proj-a" in res.output and "proj-b" not in res.output


# ---- the .hadley/ folder --------------------------------------------------------


def test_init_creates_hadley_folder_and_asks_before_dropping(env, monkeypatch):
    proj = env / "repo"
    res = _cli(["init", str(proj)], env, monkeypatch)
    assert res.exit_code == 0
    hd = proj / ".hadley"
    assert (hd / "hadley.yaml").is_file() and "runs/" in (hd / ".gitignore").read_text()
    (hd / "plan.md").write_text("old plan")

    res = CliRunner().invoke(app, ["init", str(proj)], input="n\n")
    assert res.exit_code == 0 and "Nothing changed" in res.output and "plan.md" in res.output
    assert (hd / "plan.md").exists()

    res = CliRunner().invoke(app, ["init", str(proj), "-t", "research"], input="y\n")
    assert res.exit_code == 0
    assert not (hd / "plan.md").exists()
    assert "researcher:" in (hd / "hadley.yaml").read_text()

    res = CliRunner().invoke(app, ["init", str(proj), "--force"])  # no team yet: chosen after the plan
    assert res.exit_code == 0
    assert not parse_project(__import__("yaml").safe_load((hd / "hadley.yaml").read_text())).has_team


def test_find_project_walks_up(env, monkeypatch):
    from hadley.config import find_project_file

    (env / "p" / ".hadley").mkdir(parents=True)
    (env / "p" / ".hadley" / "hadley.yaml").write_text("x")
    (env / "p" / "a" / "b").mkdir(parents=True)
    monkeypatch.chdir(env / "p" / "a" / "b")
    assert find_project_file(None) == (env / "p" / ".hadley" / "hadley.yaml").resolve()
    assert find_project_file(env / "p") == (env / "p" / ".hadley" / "hadley.yaml").resolve()
    with pytest.raises(FileNotFoundError):
        find_project_file(env / "p" / "a")


# ---- the plan ---------------------------------------------------------------------


async def test_mother_writes_plan_and_run_is_archived(env):
    store, run = make_run(env, "PLAN - [ ] step one|- [ ] step two\nDELEGATE coder go")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    hd = env / ".hadley"
    assert not (hd / "plan.md").exists()  # moved to the archive: the next run starts fresh
    archived = hd / "runs" / str(run.id)
    assert "step two" in (archived / "plan.md").read_text()
    assert "mother done" in (archived / "report.md").read_text()
    assert any(e.kind == "plan" and "2 steps" in e.text for e in store.events(run.id))


async def test_only_mother_gets_plan_tools(env):
    from hadley.mcp_server import plan_write_impl, tools_for

    assert "mcp__hadley__plan_write" in tools_for(True, [])
    assert "mcp__hadley__plan_write" not in tools_for(False, ["x"])
    # a child that somehow calls the tool is refused
    store, run = make_run(env, "DELEGATE coder PLAN sneaky")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert "no plan tool" in store.jobs_for_run(run.id)[1].result
    root, child = store.jobs_for_run(run.id)
    assert "only Mother" in plan_write_impl(store, child.id, "x")
    assert not (env / ".hadley" / "plan.md").exists()


async def test_plan_approval_pauses_until_approved(env):
    store, run = make_run(env, "PLAN - [ ] build it\nDELEGATE coder build it", plan_approval=True)
    await drive(store, run.id)  # stops: waiting for approval
    r = store.get_run(run.id)
    assert r.status == "paused" and r.plan_state == "pending"
    assert [j.agent for j in store.jobs_for_run(run.id)] == ["mother"]  # nothing delegated yet

    # the user edits the plan and approves it (what `hadley resume` does)
    (env / ".hadley" / "plan.md").write_text("- [ ] build it, but smaller")
    store.update_run(run.id, plan_state="approved", status="running", pause_reason=None)
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done" and r.plan_state == "active"
    last = [c for c in calls(env) if c["agent"] == "mother"][-1]
    assert last["resumed"] and "approved your plan" in last["prompt"]


async def test_delegate_refused_before_plan_approval(env):
    from hadley.mcp_server import delegate_impl

    store, run = make_run(env, "x", plan_approval=True)
    root = store.jobs_for_run(run.id)[0]
    msg = await delegate_impl(store, root.id, "coder", "do it")
    assert "approve the plan" in msg


def test_from_plan_prompt_and_resume_notes():
    from hadley import prompts

    assert "plan_read" in prompts.from_plan("goal")
    assert "plan_read" in prompts.resume_after_interrupt(True)
    assert "plan_read" not in prompts.resume_after_interrupt(False)
    p = parse_project(project_dict())
    assert "plan_write" in prompts.system_prompt(p, "mother")
    child = prompts.system_prompt(p, "coder")
    assert "plan_write" not in child and ".hadley/" in child


# ---- MCP servers ------------------------------------------------------------------


def mcp_project(**agents_extra):
    d = project_dict()
    d["mcp_servers"] = {
        "browser": {"command": "npx", "args": ["@playwright/mcp@latest"], "env": {"TOKEN": "${FAKE_TOKEN}"}},
        "web": {
            "type": "http",
            "url": "https://example.test/mcp",
            "headers": {"Authorization": "Bearer ${FAKE_TOKEN}"},
        },
    }
    d["agents"]["coder"]["mcp"] = ["browser", "web"]
    for name, extra in agents_extra.items():
        d["agents"][name].update(extra)
    return d


def test_mcp_launch_config_fills_env():
    from hadley.config import MissingEnv, mcp_launch_config

    p = parse_project(mcp_project())
    cfg = mcp_launch_config("browser", p.mcp_servers["browser"], {"FAKE_TOKEN": "t0k"})
    assert cfg == {"type": "stdio", "command": "npx", "args": ["@playwright/mcp@latest"], "env": {"TOKEN": "t0k"}}
    web = mcp_launch_config("web", p.mcp_servers["web"], {"FAKE_TOKEN": "t0k"})
    assert web["headers"]["Authorization"] == "Bearer t0k"
    with pytest.raises(MissingEnv, match="FAKE_TOKEN"):
        mcp_launch_config("web", p.mcp_servers["web"], {})


def test_env_file_supplies_missing_variables(env, monkeypatch):
    from hadley import paths

    monkeypatch.delenv("FAKE_TOKEN", raising=False)
    paths.env_file().write_text("# comment\nexport FAKE_TOKEN='from-file'\nOTHER=1\n")
    assert paths.mcp_environ()["FAKE_TOKEN"] == "from-file"
    monkeypatch.setenv("FAKE_TOKEN", "from-shell")
    assert paths.mcp_environ()["FAKE_TOKEN"] == "from-shell"  # the real environment wins


def test_command_isolates_mcp_by_default():
    from hadley.providers.base import AgentSpec

    p = parse_project(mcp_project())
    base = dict(name="coder", system_prompt="S", workdir=Path("."))
    spec = AgentSpec(agent=p.agents["coder"], mcp_servers={"browser": {"type": "stdio", "command": "npx"}}, **base)
    cmd = ClaudeCodeProvider("claude").build_command(spec, session_id="s", resume=False)
    assert "--strict-mcp-config" in cmd
    assert "browser" in json.loads(cmd[cmd.index("--mcp-config") + 1])["mcpServers"]
    assert "mcp__browser" in cmd[cmd.index("--allowedTools") + 1]

    spec = AgentSpec(agent=p.agents["coder"], inherit_mcp=True, **base)
    assert "--strict-mcp-config" not in ClaudeCodeProvider("claude").build_command(spec, session_id="s", resume=False)


async def test_each_agent_gets_only_its_servers(env, monkeypatch):
    monkeypatch.setenv("FAKE_TOKEN", "t0k")
    d = mcp_project(tester={"inherit_mcp": True})
    d["agents"]["coder"]["can_call"] = ["tester"]
    store = Store()
    pf = env / ".hadley" / "hadley.yaml"
    pf.parent.mkdir(exist_ok=True)
    pf.write_text("x")
    p = parse_project(d)
    run, _ = store.create_run(
        name="demo",
        project_path=str(pf),
        config=p.model_dump(mode="json"),
        goal="DELEGATE coder DELEGATE tester check",
        workdir=str(env),
        root_agent="mother",
    )
    # the coder's task is "DELEGATE tester check": it hands work on to the tester
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    by_agent = {c["agent"]: c for c in calls(env)}
    assert by_agent["mother"]["mcp"] == ["hadley"] and by_agent["mother"]["strict_mcp"]
    assert by_agent["coder"]["mcp"] == ["browser", "hadley", "web"] and by_agent["coder"]["strict_mcp"]
    assert by_agent["coder"]["mcp_configs"]["browser"]["env"]["TOKEN"] == "t0k"
    assert by_agent["tester"]["mcp"] == [] and not by_agent["tester"]["strict_mcp"]  # inherits the user's


def test_run_refuses_when_mcp_env_missing(env, monkeypatch):
    monkeypatch.delenv("FAKE_TOKEN", raising=False)
    proj = env / "p"
    assert _cli(["init", str(proj), "--force"], env, monkeypatch).exit_code == 0
    f = proj / ".hadley" / "hadley.yaml"
    import yaml

    data = yaml.safe_load(f.read_text())
    data["goal"] = "x"
    data["mcp_servers"] = {"web": {"type": "http", "url": "https://x.test", "headers": {"A": "${FAKE_TOKEN}"}}}
    data["agents"]["mother"]["mcp"] = ["web"]
    f.write_text(yaml.safe_dump(data))
    res = _cli(["run", "-d"], proj, monkeypatch)
    assert res.exit_code == 1 and "FAKE_TOKEN" in res.output


# ---- talking to the user: questions, init prompts, own plans ------------------------


async def test_mother_asks_and_gets_the_answer(env):
    store, run = make_run(env, "ASK Which database?")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "paused" and r.question == "Which database?" and r.answer is None
    assert any(e.kind == "ask" for e in store.events(run.id))

    store.update_run(run.id, answer="Postgres", status="running")  # what `hadley answer` does
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    assert r.question is None and r.answer is None
    last = [c for c in calls(env) if c["agent"] == "mother"][-1]
    assert last["resumed"] and "Postgres" in last["prompt"] and "Which database?" in last["prompt"]


async def test_no_questions_when_not_interactive(env):
    store, run = make_run(env, "ASK anything?", interactive=False)
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done" and "no ask tool" in r.result


def test_fill_template():
    from hadley.config import TEMPLATES, fill_template

    text = fill_template(TEMPLATES["coding"].format(name="x"), goal="Build it.\nWith tests.", plan_approval=True)
    p = parse_project(__import__("yaml").safe_load(text))
    assert p.goal == "Build it.\nWith tests.\n" and p.plan_approval and p.interactive


def test_init_asks_for_the_task_and_starts(env, monkeypatch):
    import hadley.cli as cli

    monkeypatch.setattr(cli, "_interactive", lambda: True)
    d = env / "proj"
    res = _cli(["init", str(d)], env, monkeypatch, input="solo task from init\n\n1\n")
    assert res.exit_code == 0, res.output
    p = parse_project(__import__("yaml").safe_load((d / ".hadley" / "hadley.yaml").read_text()))
    assert p.goal.strip() == "solo task from init" and p.plan_approval and not p.has_team
    r = Store().list_runs(limit=1)[0]
    assert r.status == "done" and r.goal == "solo task from init"


def test_init_with_own_plan(env, monkeypatch):
    import hadley.cli as cli

    monkeypatch.setattr(cli, "_interactive", lambda: True)
    mine = env / "my-plan.md"
    mine.write_text("- [ ] step one\n- [ ] step two\n")
    d = env / "proj"
    res = _cli(
        ["init", str(d)], env, monkeypatch, input=f"\n{mine}\n1\n\ny\n"
    )  # no task, my plan, sign-in: subscription, team: Enter = Mother specifies, accept
    assert res.exit_code == 0, res.output
    r = Store().list_runs(limit=1)[0]
    assert (d / ".hadley" / "runs" / str(r.id) / "plan.md").read_text().startswith("- [ ] step one")
    assert r.goal == cli.PLAN_GOAL and r.team_state == "assigning" and r.status == "done"
    first = [c for c in calls(env) if c["agent"] == "mother"][0]
    assert "given you a plan" in first["prompt"] and "chose your team" in first["prompt"]
    assert "mcp__hadley__delegate" not in first["allowed"]  # not before the assignments are confirmed
    assert parse_project(__import__("yaml").safe_load((d / ".hadley" / "hadley.yaml").read_text())).has_team


def test_init_without_terminal_only_creates_the_file(env, monkeypatch):
    d = env / "proj"
    res = _cli(["init", str(d)], env, monkeypatch)
    assert res.exit_code == 0 and "write your task" in res.output
    assert Store().list_runs(limit=1) == []


def test_run_with_own_plan_file(env, monkeypatch):
    d = env / "proj"
    assert _cli(["init", str(d), "--goal", "build it", "-t", "coding"], env, monkeypatch).exit_code == 0
    mine = env / "p.md"
    mine.write_text("- [ ] do the thing\n")
    res = _cli(["run", "-d", "--plan", str(mine)], d, monkeypatch)
    assert res.exit_code == 0, res.output
    r = Store().list_runs(limit=1)[0]
    assert r.plan_state == "active" and (d / ".hadley" / "plan.md").read_text() == "- [ ] do the thing\n"


def test_answer_command(env, monkeypatch):
    d = env / "proj"
    assert _cli(["init", str(d), "--goal", "x", "-t", "coding"], env, monkeypatch).exit_code == 0
    assert _cli(["run", "-d"], d, monkeypatch).exit_code == 0
    store = Store()
    r = store.list_runs(limit=1)[0]
    res = _cli(["answer", "nope"], d, monkeypatch)
    assert res.exit_code == 1 and "no open question" in res.output
    store.update_run(r.id, question="Which colour?", status="paused", pause_reason="q")
    res = _cli(["status"], d, monkeypatch)
    assert "hadley answer" in res.output
    res = _cli(["answer", "blue", "-d"], d, monkeypatch)
    assert res.exit_code == 0, res.output
    r = store.get_run(r.id)
    assert r.answer == "blue" and r.status == "running"


def test_finished_run_moves_its_plan_to_the_archive(env):
    from hadley import project_files

    store, run = make_run(env, "PLAN - [x] one")
    project_files.write_plan(env / ".hadley", "- [x] one")
    store.update_run(run.id, status="done", result="ok")
    project_files.archive_run(store.get_run(run.id))
    assert not (env / ".hadley" / "plan.md").exists()
    assert (env / ".hadley" / "runs" / str(run.id) / "plan.md").read_text().startswith("- [x] one")

    project_files.write_plan(env / ".hadley", "- [ ] two")
    store.update_run(run.id, status="failed", error="boom")
    project_files.archive_run(store.get_run(run.id))
    assert (env / ".hadley" / "plan.md").exists()  # kept: a failed run can be continued


async def test_mother_plans_first_and_gets_her_team_after(env):
    store, run = make_run(env, "PLAN - [ ] build it|- [ ] test it\nDELEGATE coder go", team_state="planning")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "paused" and r.plan_state == "pending" and "choose the team" in r.pause_reason
    first = [c for c in calls(env) if c["agent"] == "mother"][0]
    assert "mcp__hadley__delegate" not in first["allowed"]

    # approved plan but no team yet: the run keeps waiting
    store.update_run(run.id, plan_state="approved", status="running")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "paused"

    # the user chose the team (what `hadley resume` / `hadley run` do): Mother hears about it
    store.update_run(run.id, team_state="chosen", plan_state=None, status="running")
    await drive(store, run.id)
    last = [c for c in calls(env) if c["agent"] == "mother"][-1]
    assert "chose your team" in last["prompt"] and "mcp__hadley__delegate" not in last["allowed"]
    assert store.get_run(run.id).team_state == "assigning"


async def test_assigned_plan_is_confirmed_before_the_work(env):
    store, run = make_run(env, "PLAN - [ ] build it (Ash)\nDELEGATE coder go", team_state="chosen")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "paused" and r.plan_state == "pending" and "assigned the steps" in r.pause_reason
    first = [c for c in calls(env) if c["agent"] == "mother"][0]
    assert "chose your team" in first["prompt"] and "mcp__hadley__delegate" not in first["allowed"]

    store.update_run(run.id, plan_state="approved", status="running")  # the user confirms
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    assert r.team_state == "ready" and r.plan_state == "active"
    last = [c for c in calls(env) if c["agent"] == "mother"][-1]
    assert "confirmed who does which step" in last["prompt"] and "mcp__hadley__delegate" in last["allowed"]


async def test_plan_changes_reach_mother_and_she_plans_again(env):
    from hadley.cli import _request_plan_changes

    store, run = make_run(env, "PLAN - [ ] build it\nDELEGATE coder go", team_state="planning")
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "paused" and r.plan_state == "pending"

    _request_plan_changes(store, r, "add a test step")  # the user said no, and what to change
    r = store.get_run(run.id)
    assert r.status == "running" and r.plan_state is None and r.plan_feedback == "add a test step"
    await drive(store, run.id)
    last = [c for c in calls(env) if c["agent"] == "mother"][-1]
    assert last["resumed"] and "add a test step" in last["prompt"] and "Do not start the work" in last["prompt"]
    assert "mcp__hadley__delegate" not in last["allowed"]
    assert store.get_run(run.id).plan_feedback is None


def test_rejected_plan_says_what_to_do_next(env, monkeypatch):
    import hadley.cli as cli

    monkeypatch.setattr(cli, "_interactive", lambda: True)
    store, run = make_run(env, "PLAN - [ ] build it", team_state="planning")
    store.update_run(run.id, plan_state="pending", status="paused", pause_reason="review")
    (env / ".hadley" / "plan.md").write_text("- [ ] build it\n")
    res = _cli(["resume", str(run.id)], env, monkeypatch, input="n\n\n")  # no, and no feedback
    assert res.exit_code == 0, res.output
    assert "waits for you" in res.output and f"hadley plan {run.id} --change" in res.output
    assert f"hadley resume {run.id}" in res.output and f"hadley cancel {run.id}" in res.output
    assert store.get_run(run.id).plan_state == "pending"


def test_plan_change_command(env, monkeypatch):
    store, run = make_run(env, "x", team_state="planning")
    res = _cli(["plan", str(run.id), "--change", "smaller"], env, monkeypatch)
    assert res.exit_code == 1 and "no plan waiting" in res.output
    store.update_run(run.id, plan_state="pending", status="paused")
    res = _cli(["plan", str(run.id), "--change", "smaller", "-d"], env, monkeypatch)
    assert res.exit_code == 0, res.output
    r = store.get_run(run.id)
    assert r.plan_feedback == "smaller" and r.plan_state is None and r.status == "running"


async def test_no_delegating_while_planning(env):
    store, run = make_run(env, "DELEGATE coder sneaky", team_state="planning")
    await drive(store, run.id)
    assert "no delegate tool" in store.get_run(run.id).result


def test_detached_run_needs_a_team(env, monkeypatch):
    d = env / "proj"
    assert _cli(["init", str(d), "-g", "x"], env, monkeypatch).exit_code == 0
    res = _cli(["run", "-d"], d, monkeypatch)
    assert res.exit_code == 1 and "no team yet" in res.output
    assert _cli(["init", str(d), "-g", "x", "-t", "coding", "--force"], env, monkeypatch).exit_code == 0
    assert _cli(["run", "-d"], d, monkeypatch).exit_code == 0


def test_team_step_i_specify_the_team(env, monkeypatch):
    import hadley.cli as cli
    from hadley.config import TEMPLATES
    from hadley.team import replace_agents

    monkeypatch.setattr(cli, "_interactive", lambda: True)

    def fake_editor(path):  # the user writes a team into hadley.yaml
        coding = TEMPLATES["coding"].format(name="x")
        path.write_text(replace_agents(path.read_text(), coding[coding.index("agents:") :]))
        return True

    monkeypatch.setattr(cli, "_edit_file", fake_editor)
    mine = env / "plan.md"
    mine.write_text("- [ ] build\n")
    d = env / "proj"
    # task, my plan, sign-in: subscription, team: 2 = I'll specify (editor), then accept the team shown
    res = _cli(["init", str(d)], env, monkeypatch, input=f"make it\n{mine}\n1\n2\ny\n")
    assert res.exit_code == 0, res.output
    assert "This team will carry out the plan" in res.output and "coder" in res.output
    r = Store().list_runs(limit=1)[0]
    assert r.status == "done" and parse_project(r.config).has_team


# ---- sign-in: subscription or API key ----------------------------------------------


def test_api_key_is_stored_privately_and_masked(env, monkeypatch):
    import os

    from hadley import apikey, paths

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert apikey.current_key() == (None, "")
    paths.env_file().write_text("FAKE_TOKEN=keep\n")
    apikey.save_key("sk-ant-api03-first-0000")
    apikey.save_key("sk-ant-api03-second-1234")
    f = paths.env_file()
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600
    assert f.read_text().count("ANTHROPIC_API_KEY=") == 1 and "FAKE_TOKEN=keep" in f.read_text()
    assert apikey.stored_key() == "sk-ant-api03-second-1234"
    assert apikey.mask("sk-ant-api03-second-1234") == "sk-ant-…1234"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-shell-9999")
    assert apikey.current_key()[1] == "environment"  # the real environment wins
    assert apikey.remove_key() and apikey.stored_key() is None and "FAKE_TOKEN=keep" in f.read_text()
    with pytest.raises(ValueError):
        apikey.save_key("  ")


def test_auth_env_per_mode(env, monkeypatch):
    from hadley.apikey import auth_env

    assert auth_env(None, {}) == ({}, [], None)
    set_, unset, problem = auth_env("subscription", {"ANTHROPIC_API_KEY": "k"})
    assert set_ == {} and "ANTHROPIC_API_KEY" in unset and "ANTHROPIC_AUTH_TOKEN" in unset and problem is None
    assert auth_env("api_key", {"ANTHROPIC_API_KEY": "k"}) == (
        {"ANTHROPIC_API_KEY": "k"},
        ["ANTHROPIC_AUTH_TOKEN"],
        None,
    )
    assert "hadley api-key" in auth_env("api_key", {})[2]


def test_check_key_reports_refusal_and_offline(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    from hadley.apikey import check_key

    def refuse(req, timeout):
        body = io.BytesIO(b'{"error": {"message": "invalid x-api-key"}}')
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, body)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert check_key("sk-bad") == (False, "invalid x-api-key")

    def offline(req, timeout):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    ok, msg = check_key("sk-any")
    assert ok is None and "no network" in msg


async def test_subscription_hides_a_key_from_the_agents(env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    store, run = make_run(env, "DELEGATE coder write", defaults={"auth": "subscription"})
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert all(c["api_key"] is None and c["auth_token"] is None for c in calls(env))


async def test_api_key_mode_passes_the_stored_key(env, monkeypatch):
    from hadley import apikey

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")  # would win over the key in Claude Code
    apikey.save_key("sk-ant-stored-5678")
    store, run = make_run(env, "DELEGATE coder write", defaults={"auth": "api_key"})
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert all(c["api_key"] == "sk-ant-stored-5678" and c["auth_token"] is None for c in calls(env))


async def test_api_key_mode_without_a_key_pauses_the_run(env, monkeypatch):
    from hadley import apikey

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    store, run = make_run(env, "DELEGATE coder write", defaults={"auth": "api_key"})
    await drive(store, run.id)
    r = store.get_run(run.id)
    assert r.status == "paused" and r.pause_reason == "no API key"
    assert store.jobs_for_run(run.id)[0].status == "queued" and not calls(env)
    apikey.save_key("sk-ant-late-0001")
    store.update_run(run.id, status="running", pause_reason=None)
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"


def test_credit_exhausted_is_a_clear_error():
    o = ClaudeCodeProvider._outcome(
        {"type": "result", "is_error": True, "result": "Credit balance is too low"}, "s", 1, "", False, None
    )
    assert o.kind == "error" and "console.anthropic.com" in o.error


def test_init_auth_option_writes_a_project_override(env, monkeypatch):
    import yaml

    proj = env / "paid"
    res = _cli(["init", str(proj), "--auth", "api_key"], env, monkeypatch)
    assert res.exit_code == 0, res.output
    data = yaml.safe_load((proj / ".hadley" / "hadley.yaml").read_text())
    assert data["defaults"]["auth"] == "api_key"
    assert all(a.auth == "api_key" for a in parse_project(data).agents.values())
    assert "sk-" not in (proj / ".hadley" / "hadley.yaml").read_text()

    res = _cli(["init", str(env / "free")], env, monkeypatch)  # no override: the user's setting applies
    data = yaml.safe_load((env / "free" / ".hadley" / "hadley.yaml").read_text())
    assert "auth" not in data["defaults"] and all(a.auth is None for a in parse_project(data).agents.values())
    res = _cli(["init", str(env / "bad"), "--auth", "free"], env, monkeypatch)
    assert res.exit_code == 1 and "unknown --auth" in res.output


def test_run_refuses_api_key_mode_without_a_key(env, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    proj = env / "paid"
    _cli(["init", str(proj), "--auth", "api_key", "--goal", "do it", "-t", "coding"], env, monkeypatch)
    res = _cli(["run", str(proj), "-d"], env, monkeypatch)
    assert res.exit_code == 1 and "hadley api-key" in res.output


def test_init_asks_how_to_sign_in_and_takes_a_key(env, monkeypatch):
    import yaml

    import hadley.cli as cli
    from hadley import apikey

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(apikey, "check_key", lambda key: (key.endswith("good"), "checked"))
    keys = iter(["sk-ant-bad", "sk-ant-api03-very-good"])
    monkeypatch.setattr(cli, "_ask_secret", lambda text: next(keys))
    d = env / "proj"
    res = _cli(["init", str(d)], env, monkeypatch, input="\n\n2\n")  # no task, no plan, sign-in: API key
    assert res.exit_code == 0, res.output
    assert "Try again" in res.output and "sk-ant-…good" in res.output
    assert apikey.stored_key() == "sk-ant-api03-very-good"
    # the choice is the user's, not the project's: the shared file stays without it
    assert "auth" not in yaml.safe_load((d / ".hadley" / "hadley.yaml").read_text())["defaults"]
    assert apikey.user_auth() == ("api_key", "your setting")

    # asked once: the next project only says which sign-in it uses
    res = _cli(["init", str(env / "two")], env, monkeypatch, input="\n\n")
    assert res.exit_code == 0, res.output
    assert "How should your agents sign in" not in res.output and "Anthropic API key (your setting" in res.output


def test_sign_in_resolves_project_then_user_then_subscription(env, monkeypatch):
    from hadley import apikey

    monkeypatch.delenv("HADLEY_AUTH", raising=False)
    assert apikey.user_auth() == (None, "") and apikey.resolve(None) == "subscription"
    assert _cli(["auth", "api_key"], env, monkeypatch).exit_code == 0
    assert apikey.resolve(None) == "api_key" and apikey.resolve("subscription") == "subscription"
    monkeypatch.setenv("HADLEY_AUTH", "subscription")
    assert apikey.user_auth() == ("subscription", "$HADLEY_AUTH")
    res = _cli(["auth", "free"], env, monkeypatch)
    assert res.exit_code == 1 and "unknown sign-in" in res.output


async def test_user_setting_signs_agents_in_with_the_key(env, monkeypatch):
    from hadley import apikey

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    apikey.save_key("sk-ant-stored-5678")
    apikey.set_user_auth("api_key")
    store, run = make_run(env, "DELEGATE coder write")  # the project file says nothing about auth
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert all(c["api_key"] == "sk-ant-stored-5678" for c in calls(env))


def _openai(tmp_path, reply=None, **kw):
    from hadley.openai_mcp import OpenAITools

    sent = []

    def request(method, path, body, files):
        sent.append((method, path, body, files))
        if isinstance(reply, Exception):
            raise reply
        return reply

    return OpenAITools(root=tmp_path, request=request, **kw), sent


def test_openai_ask_sends_model_images_and_follow_up(tmp_path):
    (tmp_path / "shot.png").write_bytes(b"PNG")
    reply = {
        "id": "resp_1",
        "model": "gpt-x",
        "output": [
            {"type": "reasoning"},
            {"type": "message", "content": [{"type": "output_text", "text": "Looks fine."}]},
        ],
    }
    tools, sent = _openai(tmp_path, reply)
    out = tools.ask(
        "Review this",
        model="gpt-x",
        instructions="Be brief",
        images=["shot.png"],
        effort="low",
        previous_response_id="resp_0",
    )
    assert out.startswith("Looks fine.") and "resp_1" in out
    method, path, body, _ = sent[0]
    assert (method, path) == ("POST", "/responses")
    assert body["model"] == "gpt-x" and body["instructions"] == "Be brief"
    assert body["reasoning"] == {"effort": "low"} and body["previous_response_id"] == "resp_0"
    image = body["input"][0]["content"][1]
    assert image["type"] == "input_image" and image["image_url"].startswith("data:image/png;base64,")


def test_openai_model_must_be_given(tmp_path):
    tools, sent = _openai(tmp_path, {})
    assert "no model given" in tools.ask("hi") and "--model" in tools.ask("hi")
    assert "--image-model" in tools.generate_image("a fox", "fox.png")
    assert not sent
    preset, sent = _openai(
        tmp_path, {"output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}, model="m-set"
    )
    assert preset.ask("hi").startswith("ok") and sent[0][2]["model"] == "m-set"


def test_openai_allow_list_and_missing_key(tmp_path):
    from hadley.openai_mcp import OpenAITools

    tools, sent = _openai(tmp_path, {}, allowed=["a", "b"])
    assert "not allowed" in tools.ask("hi", model="c")
    assert tools.list_models() == "Models you may use: a, b"
    assert not sent
    no_key = OpenAITools(root=tmp_path, request=None)
    assert "OPENAI_API_KEY" in no_key.ask("hi", model="a")
    assert "do not ask the user" in no_key.ask("hi", model="a")  # no questions once the run is going
    assert "OPENAI_API_KEY" in no_key.list_models()


def test_openai_generate_image_saves_inside_workdir(tmp_path):
    import base64

    reply = {"data": [{"b64_json": base64.b64encode(b"IMG").decode(), "revised_prompt": "a red fox"}]}
    tools, sent = _openai(tmp_path, reply, image_model="img-1")
    out = tools.generate_image("a fox", "assets/fox.webp", size="1024x1024")
    assert (tmp_path / "assets" / "fox.webp").read_bytes() == b"IMG"
    assert out.startswith("Saved assets/fox.webp") and "a red fox" in out
    method, path, body, files = sent[0]
    assert (method, path, files) == ("POST", "/images/generations", None)
    assert body["model"] == "img-1" and body["output_format"] == "webp" and body["size"] == "1024x1024"
    assert "output_compression" not in body
    tools.generate_image("a fox", "fox.webp", compression=80)
    assert sent[-1][2]["output_compression"] == 80
    assert "only for .webp and .jpg" in tools.generate_image("a fox", "fox.png", compression=80)


def test_openai_refuses_paths_outside_workdir_and_reports_errors(tmp_path):
    tools, sent = _openai(tmp_path, RuntimeError("OpenAI returned 400: bad size"))
    assert "outside the working folder" in tools.generate_image("x", "../a.png", model="m")
    assert "outside the working folder" in tools.generate_image("x", "/etc/a.png", model="m")
    assert "outside the working folder" in tools.ask("x", model="m", images=["/etc/passwd"])
    assert "does not exist" in tools.ask("x", model="m", images=["nope.png"])
    assert ".png" in tools.generate_image("x", "a.bmp", model="m")
    assert not sent
    assert tools.generate_image("x", "a.png", model="m") == "ERROR: OpenAI returned 400: bad size"
    assert not (tmp_path / "a.png").exists()
    assert tools.ask("x", model="m") == "ERROR: OpenAI returned 400: bad size"


def test_openai_mcp_in_project_checks_env():
    from hadley.config import mcp_launch_config

    p = parse_project(
        {
            "name": "x",
            "mcp_servers": {
                "openai": {"command": "hadley", "args": ["openai-mcp"], "env": {"OPENAI_API_KEY": "${OPENAI_API_KEY}"}}
            },
            "agents": {
                "mother": {"purpose": "p", "can_call": ["designer"]},
                "designer": {"purpose": "d", "mcp": ["openai"]},
            },
        }
    )
    cfg = mcp_launch_config("openai", p.mcp_servers["openai"], {"OPENAI_API_KEY": "sk-o"})
    assert cfg["args"] == ["-m", "hadley", "openai-mcp"] and cfg["env"] == {"OPENAI_API_KEY": "sk-o"}


def test_openai_references_use_the_edits_endpoint(tmp_path):
    import base64

    (tmp_path / "logo.png").write_bytes(b"LOGO")
    reply = {"data": [{"b64_json": base64.b64encode(b"NEW").decode()}]}
    tools, sent = _openai(tmp_path, reply, image_model="img-1")
    out = tools.generate_image("make it blue", "logo-blue.png", references=["logo.png"])
    assert out.startswith("Saved logo-blue.png") and (tmp_path / "logo-blue.png").read_bytes() == b"NEW"
    method, path, body, files = sent[0]
    assert (method, path) == ("POST", "/images/edits") and body["prompt"] == "make it blue"
    assert files == [("image[]", "logo.png", b"LOGO", "image/png")]
    assert "outside the working folder" in tools.generate_image("x", "a.png", references=["../x.png"])
    assert "does not exist" in tools.generate_image("x", "a.png", references=["missing.png"])


def test_openai_multipart_body():
    from hadley.openai_mcp import _multipart

    data, ctype = _multipart({"prompt": "hi", "n": 1}, [("image[]", "a.png", b"\x89PNG", "image/png")])
    boundary = ctype.split("boundary=")[1]
    assert ctype.startswith("multipart/form-data; ")
    assert b'name="prompt"\r\n\r\nhi\r\n' in data and b'name="n"\r\n\r\n1\r\n' in data
    assert b'filename="a.png"\r\nContent-Type: image/png\r\n\r\n\x89PNG\r\n' in data
    assert data.endswith(f"--{boundary}--\r\n".encode())


def test_openai_usage_is_recorded_for_the_job(env, tmp_path, monkeypatch):
    import base64
    import threading

    from hadley.openai_mcp import hadley_usage_sink

    store, run = make_run(env, "x")
    job = store.jobs_for_run(run.id)[0]
    monkeypatch.setenv("HADLEY_RUN_ID", str(run.id))
    monkeypatch.setenv("HADLEY_JOB_ID", str(job.id))
    reply = {
        "model": "gpt-x",
        "usage": {"input_tokens": 1200, "output_tokens": 300},
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        "data": [{"b64_json": base64.b64encode(b"I").decode()}],
    }
    tools, _ = _openai(tmp_path, reply, on_usage=hadley_usage_sink())
    tools.ask("a", model="gpt-x")
    tools.ask("b", model="gpt-x")
    worker = threading.Thread(target=tools.generate_image, args=("c", "c.png"), kwargs={"model": "img-1"})
    worker.start()  # the MCP server runs each call in a worker thread (asyncio.to_thread)
    worker.join()
    totals = {u.model: u for u in store.vendor_usage_for_run(run.id)}
    assert (totals["gpt-x"].calls, totals["gpt-x"].input_tokens, totals["gpt-x"].output_tokens) == (2, 2400, 600)
    assert (totals["img-1"].calls, totals["img-1"].images) == (1, 1)
    assert any(e.kind == "openai" and "1,200 in / 300 out" in e.text for e in store.events(run.id))
    out = CliRunner().invoke(app, ["status", str(run.id)]).output
    assert "openai gpt-x: 2 calls, 2,400 in / 600 out tokens" in out and "openai img-1: 1 call" in out
    monkeypatch.delenv("HADLEY_JOB_ID")
    assert hadley_usage_sink() is None  # outside a Hadley job nothing is recorded


def test_hadley_command_runs_with_this_python():
    from hadley.config import McpServer, mcp_launch_config

    cfg = mcp_launch_config("o", McpServer(command="hadley", args=["openai-mcp", "--model=m"]), {})
    assert cfg["command"] == sys.executable and cfg["args"] == ["-m", "hadley", "openai-mcp", "--model=m"]


async def test_openai_key_reaches_only_its_server(env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    d = project_dict()
    d["mcp_servers"] = {
        "openai": {"command": "hadley", "args": ["openai-mcp"], "env": {"OPENAI_API_KEY": "${OPENAI_API_KEY}"}}
    }
    d["agents"]["coder"]["mcp"] = ["openai"]
    store, run = make_run(env, "DELEGATE coder write", mcp_servers=d["mcp_servers"], agents=d["agents"])
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    assert all(c["openai_key"] is None for c in calls(env))  # no agent sees the key
    coder = next(c for c in calls(env) if "openai" in c["mcp"])
    srv = coder["mcp_configs"]["openai"]
    assert srv["command"] == sys.executable and srv["env"]["OPENAI_API_KEY"] == "sk-openai-secret"
    assert srv["env"]["HADLEY_RUN_ID"] == str(run.id) and srv["env"]["HADLEY_JOB_ID"]


def test_validate_checks_hadley_servers(tmp_path, monkeypatch):
    from hadley.cli import _hadley_server_problems

    def project(args, env=None):
        d = project_dict()
        d["mcp_servers"] = {"openai": {"command": "hadley", "args": args, "env": env or {}}}
        d["agents"]["coder"]["mcp"] = ["openai"]
        return parse_project(d)

    key = {"OPENAI_API_KEY": "${OPENAI_API_KEY}"}
    assert _hadley_server_problems(project(["openai-mcp", "--model=m", "--allow=a,b"], key)) == []
    assert "No such option" in _hadley_server_problems(project(["openai-mcp", "--modle=m"], key))[0]
    assert "not a server" in _hadley_server_problems(project(["run"], key))[0]
    assert "OPENAI_API_KEY" in _hadley_server_problems(project(["openai-mcp"]))[0]


# ---- Mother suggests OpenAI when the task needs it ------------------------------------


def test_team_proposal_with_openai_reason(tmp_path):
    import yaml

    from hadley.team import _parse_proposal, uses_openai, with_openai_server, without_openai

    block, reason = _parse_proposal(
        "```yaml\nopenai: Claude cannot paint.\nagents:\n  mother:\n    purpose: lead\n    can_call: [artist]\n"
        "  artist:\n    purpose: art\n    mcp: [openai]\n    openai: Paint with img-1.\n```"
    )
    assert reason == "Claude cannot paint." and block.startswith("agents:") and "openai:" not in block
    artist = yaml.safe_load(block)["agents"]["artist"]
    assert artist["instructions"].startswith("You have OpenAI as a tool: Paint with img-1.")
    assert "Claude cannot paint" not in artist["instructions"]  # the reason was for the user
    with pytest.raises(Exception, match="no `openai:` line"):
        _parse_proposal("agents:\n  mother: {purpose: p, can_call: [a]}\n  a: {purpose: a, mcp: [openai]}\n")
    with pytest.raises(Exception, match="unexpected top-level"):
        _parse_proposal("goal: x\nagents:\n  mother: {purpose: p}\n")

    base = "version: 1\nname: x\n# mcp_servers:\n#   playwright: {}\nagents:\n  mother: {purpose: p}\n"
    from hadley.team import replace_agents

    text = with_openai_server(replace_agents(base, block))
    p = parse_project(yaml.safe_load(text))
    assert uses_openai(p) and p.mcp_servers["openai"].args == ["openai-mcp"]
    assert "--model" not in text  # no model pinned: the agent picks a current one
    assert with_openai_server(text) == text  # added once
    other = "version: 1\nname: x\nmcp_servers:\n  web:\n    type: http\n    url: https://x.test\n" + block
    both = parse_project(yaml.safe_load(with_openai_server(other)))
    assert set(both.mcp_servers) == {"web", "openai"}

    stripped, project = without_openai(block, base)
    assert not uses_openai(project) and "mcp" not in yaml.safe_load(stripped)["agents"]["artist"]


def _team_cli(env, monkeypatch, answers):
    import hadley.cli as cli

    monkeypatch.setattr(cli, "_interactive", lambda: True)
    d = env / "proj"
    # task, no plan, sign-in: subscription, approve Mother's plan, team: Enter = Mother proposes,
    # then the answers about OpenAI and the team
    res = _cli(["init", str(d)], env, monkeypatch, input="PLAN - [ ] paint the IMAGES\n\n1\ny\n\n" + answers)
    assert res.exit_code == 0, res.output
    return res.output, (d / ".hadley" / "hadley.yaml").read_text()


def test_mother_suggests_openai_and_the_user_says_no(env, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out, text = _team_cli(env, monkeypatch, "n\ny\n")  # no OpenAI; then accept the new team
    assert "Mother suggests OpenAI" in out and "Claude cannot paint" in out and "#openai-as-a-tool" in out
    assert "platform.openai.com/api-keys" in out  # no key yet: where to get one
    p = parse_project(__import__("yaml").safe_load(text))
    assert "artist" not in p.agents and "openai" not in p.mcp_servers  # Mother planned again without it


def test_mother_suggests_openai_and_the_user_has_a_key(env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-1234567890")
    out, text = _team_cli(env, monkeypatch, "y\ny\n")
    assert "OpenAI key: sk-open" in out
    p = parse_project(__import__("yaml").safe_load(text))
    assert p.agents["artist"].mcp == ["openai"] and p.mcp_servers["openai"].env == {
        "OPENAI_API_KEY": "${OPENAI_API_KEY}"
    }


def test_mother_suggests_openai_and_the_user_pastes_a_key(env, monkeypatch):
    import hadley.cli as cli
    from hadley import apikey

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    keys = iter(["sk-bad", "sk-openai-good-123456"])
    monkeypatch.setattr(cli, "_ask_secret", lambda text: next(keys))
    monkeypatch.setattr(cli, "_openai_key_works", lambda k: (k != "sk-bad", "OpenAI returned 401: Incorrect API key"))
    out, text = _team_cli(env, monkeypatch, "y\ny\n")
    assert "refused the key" in out and "OpenAI key sk-open" in out
    assert apikey.stored_key(apikey.OPENAI_KEY_VAR) == "sk-openai-good-123456"
    assert apikey.stored_key() is None  # the Anthropic key slot is untouched
    assert "artist" in parse_project(__import__("yaml").safe_load(text)).agents


def test_a_declined_openai_suggestion_is_not_asked_again(env, monkeypatch):
    import hadley.team as team

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    real = team.propose

    def stubborn(*a, **kw):  # Mother keeps adding OpenAI although the user said no
        kw["feedback"] = None
        return real(*a, **kw)

    monkeypatch.setattr(team, "propose", stubborn)
    out, text = _team_cli(env, monkeypatch, "n\ny\n")
    assert out.count("Mother suggests OpenAI") == 1
    p = parse_project(__import__("yaml").safe_load(text))
    assert p.agents["artist"].mcp == [] and "openai" not in p.mcp_servers


def test_list_models_newest_first(tmp_path):
    reply = {"data": [{"id": "old", "created": 1600000000}, {"id": "new", "created": 1800000000}, {"id": "x"}]}
    tools, _ = _openai(tmp_path, reply)
    out = tools.list_models()
    assert out.index("new  (2027-01-15)") < out.index("old  (2020-09-13)") < out.index("x")


def test_openai_speak_saves_audio(tmp_path):
    from hadley.openai_mcp import Raw

    tools, sent = _openai(tmp_path, Raw(b"ID3audio", "audio/mpeg"), speech_model="tts-x")
    out = tools.speak("Welcome aboard", "audio/intro.mp3", voice="v1", instructions="calm")
    assert out.startswith("Saved audio/intro.mp3") and "voice v1" in out
    assert (tmp_path / "audio" / "intro.mp3").read_bytes() == b"ID3audio"
    method, path, body, files = sent[0]
    assert (method, path, files) == ("POST", "/audio/speech", None)
    assert body == {
        "model": "tts-x",
        "input": "Welcome aboard",
        "voice": "v1",
        "response_format": "mp3",
        "instructions": "calm",
    }
    assert "must end in" in tools.speak("x", "a.txt", voice="v1")
    assert "--speech-model" in _openai(tmp_path, None)[0].speak("x", "a.mp3", voice="v1")


def test_openai_transcribe_uploads_and_saves(tmp_path):
    from hadley.openai_mcp import Raw

    (tmp_path / "talk.m4a").write_bytes(b"AUDIO")
    tools, sent = _openai(tmp_path, {"text": "hello crew", "usage": {"input_tokens": 50, "output_tokens": 5}})
    out = tools.transcribe("talk.m4a", model="stt-x", language="en")
    assert out == "hello crew"
    method, path, fields, files = sent[0]
    assert (method, path) == ("POST", "/audio/transcriptions") and fields == {"model": "stt-x", "language": "en"}
    assert files == [("file", "talk.m4a", b"AUDIO", "audio/mp4")]

    subs, _ = _openai(tmp_path, Raw(b"1\n00:00:00,000 --> 00:00:01,000\nhello\n", "text/plain"))
    out = subs.transcribe("talk.m4a", model="stt-x", response_format="srt", save_to="talk.srt")
    assert out.startswith("Saved talk.srt") and "hello" in out
    assert (tmp_path / "talk.srt").read_text().startswith("1\n")
    assert "does not exist" in tools.transcribe("nope.mp3", model="stt-x")
    assert "outside the working folder" in tools.transcribe("../x.mp3", model="stt-x")


def test_openai_call_api_reaches_any_endpoint_safely(tmp_path):
    from hadley.openai_mcp import Raw

    tools, sent = _openai(tmp_path, {"id": "v1", "status": "queued", "blob": "A" * 5000})
    out = tools.call_api("post", "/v1/videos", {"model": "vid-x", "prompt": "a fox"})
    assert sent[0][:3] == ("POST", "/videos", {"model": "vid-x", "prompt": "a fox"})
    assert '"status": "queued"' in out and "5,000 characters left out" in out and "AAAA" not in out
    tools.call_api("GET", "videos/v1", {"ignored": 1})
    assert sent[1][:3] == ("GET", "/videos/v1", None)

    raw, _ = _openai(tmp_path, Raw(b"MP4DATA", "video/mp4"))
    out = raw.call_api("GET", "/videos/v1/content")
    saved = next((tmp_path / "openai-output").iterdir())
    assert saved.read_bytes() == b"MP4DATA" and saved.suffix == ".mp4" and "video/mp4" in out
    assert raw.call_api("GET", "/videos/v1/content", save_to="clips/fox.mp4").startswith("Saved clips/fox.mp4")

    (tmp_path / "in.png").write_bytes(b"PNG")
    tools.call_api("POST", "/images/edits", {"model": "m", "prompt": "p"}, files={"image[]": ["in.png"]})
    assert sent[-1][3] == [("image[]", "in.png", b"PNG", "image/png")]

    refused, none = _openai(tmp_path, {}, allowed=["ok"])
    assert "must be one of" in refused.call_api("DELETE", "/files/f1")
    assert "administration" in refused.call_api("GET", "/organization/users")
    assert "API path" in refused.call_api("GET", "https://evil.test/x")
    assert "not allowed" in refused.call_api("POST", "/responses", {"model": "other"})
    assert "outside the working folder" in refused.call_api("POST", "/x", {}, files={"f": "../etc"})
    assert "files need method POST" in refused.call_api("GET", "/x", None, files={"f": "in.png"})
    assert not none


def test_openai_usage_event_for_calls_without_tokens(env, tmp_path, monkeypatch):
    from hadley.openai_mcp import Raw, hadley_usage_sink

    store, run = make_run(env, "x")
    monkeypatch.setenv("HADLEY_RUN_ID", str(run.id))
    monkeypatch.setenv("HADLEY_JOB_ID", str(store.jobs_for_run(run.id)[0].id))
    tools, _ = _openai(tmp_path, Raw(b"a", "audio/mpeg"), on_usage=hadley_usage_sink())
    tools.speak("hi", "a.mp3", voice="v", model="tts-x")
    assert any(e.text == "OpenAI speech · tts-x · 1 call" for e in store.events(run.id))


def test_mother_checks_openai_live_with_a_key(env, monkeypatch):
    import hadley.openai_mcp as om
    from hadley.team import openai_live

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "No OpenAI key is set" in openai_live()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-o")

    def fake_http(key):
        assert key == "sk-o"
        return lambda *a: {"data": [{"id": "old-x", "created": 1600000000}, {"id": "new-y", "created": 1800000000}]}

    monkeypatch.setattr(om, "http_request", fake_http)
    live = openai_live()
    assert live.index("new-y (2027-01-15)") < live.index("old-x (2020-09-13)")

    def down(key):
        def fail(*a):
            raise RuntimeError("could not reach OpenAI: offline")

        return fail

    monkeypatch.setattr(om, "http_request", down)
    assert "could not list" in openai_live() and "offline" in openai_live()


def test_team_proposal_prompt_is_neutral_and_may_research(env, monkeypatch):
    import subprocess

    import hadley.team as team

    seen = {}

    def fake_run(cmd, input, **kw):
        seen["cmd"], seen["prompt"] = cmd, input
        text = "```yaml\nagents:\n  mother:\n    purpose: lead\n    can_call: [coder]\n  coder:\n    purpose: code\n```"
        result = json.dumps({"type": "result", "is_error": False, "result": text})
        return subprocess.CompletedProcess(cmd, 0, stdout=result + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(team, "openai_live", lambda: "LIVE-LIST-HERE")
    block, project, reason = team.propose("goal", "plan", "version: 1\nname: x\nagents: {}\n", env)
    assert reason is None and project.has_team
    assert "WebSearch,WebFetch" in seen["cmd"]
    prompt = seen["prompt"]
    assert "LIVE-LIST-HERE" in prompt and "preferring Claude out of habit" in prompt
    assert "Where Claude does a job well, keep it on Claude" in prompt and "clearly better" in prompt


def test_openai_agent_learns_why_it_has_openai(env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-1234567890")
    import hadley.team as team

    monkeypatch.setattr(team, "openai_live", lambda: "live")
    out, text = _team_cli(env, monkeypatch, "y\ny\n")
    p = parse_project(__import__("yaml").safe_load(text))
    assert p.agents["artist"].instructions.startswith("You have OpenAI as a tool: Make the sprites with img-1")
    assert "Claude cannot paint" not in p.agents["artist"].instructions
    assert "list_models" in p.agents["artist"].instructions


def test_stripped_openai_takes_the_note_too():
    import yaml

    from hadley.team import with_openai_note, without_openai

    block = (
        "agents:\n  mother: {purpose: p, can_call: [artist]}\n"
        "  artist:\n    purpose: a\n    instructions: Be bold.\n    mcp: [openai]\n"
    )
    data = yaml.safe_load(block)
    with_openai_note(data["agents"]["artist"], "Pictures.")
    noted = yaml.safe_dump(data)
    assert (
        "Be bold.\n\nYou have OpenAI as a tool: Pictures." in yaml.safe_load(noted)["agents"]["artist"]["instructions"]
    )
    stripped, _ = without_openai(noted, "version: 1\nname: x\nagents: {}\n")
    assert yaml.safe_load(stripped)["agents"]["artist"]["instructions"] == "Be bold."
    data["agents"]["artist"]["instructions"] = "Be bold.\n\nMother gave you OpenAI as a tool for this: x"
    old = yaml.safe_dump(data)
    stripped, _ = without_openai(old, "version: 1\nname: x\nagents: {}\n")  # pre-0.14.2 notes go too
    assert yaml.safe_load(stripped)["agents"]["artist"]["instructions"] == "Be bold."


async def test_tui_marks_subscription_cost(env):
    from hadley.tui import HadleyApp, cost_cell

    store, run = make_run(env, "DELEGATE coder write")
    await drive(store, run.id)
    jobs = store.jobs_for_run(run.id)
    assert {store.auth_for_run(run.id)[j.id] for j in jobs} == {"subscription"}  # recorded on each turn
    store.update_job(jobs[0].id, cost_usd=2.5)
    store.update_job(jobs[1].id, cost_usd=1.25)
    store.set_job_auth(jobs[1].id, "api_key")
    assert store.auth_for_run(run.id)[jobs[1].id] == "mixed"  # sign-in changed between turns
    assert str(cost_cell({"subscription": 2.5})) == "~$2.50"
    assert str(cost_cell({"api_key": 1.25, "subscription": 2.5})) == "$1.25 +~$2.50"
    assert str(cost_cell({None: 1.0})) == "$1.00"  # older jobs, sign-in unknown
    app = HadleyApp(run.id)
    async with app.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        from rich.console import Console

        console = Console(width=180, color_system=None)
        with console.capture() as cap:
            console.print(app.query_one("#summary").content)
        assert "$1.25 API + ~$2.50 subscription, not billed" in cap.get()
        assert "on subscription" in app.query_one("#runs").border_title


def test_prompt_says_hadley_holds_the_openai_key():
    from hadley.config import parse_project
    from hadley.prompts import system_prompt

    p = parse_project(
        {
            "name": "x",
            "root": "mother",
            "mcp_servers": {"openai": {"command": "hadley", "args": ["openai-mcp"]}},
            "agents": {
                "mother": {"purpose": "lead", "can_call": ["artist"]},
                "artist": {"purpose": "art", "mcp": ["openai"]},
                "tester": {"purpose": "test"},
            },
        }
    )
    assert "Never look for the key" in system_prompt(p, "mother")
    assert "Never look for the key" in system_prompt(p, "artist")
    assert "Never look for the key" not in system_prompt(p, "tester")
    assert "pgrep -f" in system_prompt(p, "tester")
    assert "Clean up after yourself" in system_prompt(p, "tester")
    assert "nothing your team started" in system_prompt(p, "mother")
    assert "nothing your team started" not in system_prompt(p, "artist")


# ---- messages from the user (`hadley tell`) ----------------------------------


def reports(tmp_path, agent):
    f = tmp_path / "fake" / "reports.log"
    lines = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return [r for x in lines if x["agent"] == agent for r in x["reports"]]


async def until(pred, timeout=20.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        assert loop.time() < end, "timed out"
        await asyncio.sleep(0.05)


def working(store, run_id, agent):
    return any(j.agent == agent and j.status == "running" for j in store.jobs_for_run(run_id))


async def test_message_reaches_mother_while_she_waits_for_a_child(env):
    store, run = make_run(env, "DELEGATE coder SLEEP slow work")

    async def user():
        await until(lambda: working(store, run.id, "coder"))
        store.add_message(run.id, "mother", "Measure the fps again, please.")
        await until(lambda: not store.has_messages(run.id, "mother"))
        (env / "fake" / "release").write_text("1")

    await asyncio.gather(drive(store, run.id), user())
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    mother_job, coder_job = store.jobs_for_run(run.id)[:2]
    # her delegate call came back early with the message while the coder kept working ...
    got = reports(env, "mother")
    assert any("Measure the fps again, please." in x and "still working on #" in x for x in got), got
    assert not any("coder done" in x for x in got)
    # ... and once the coder finished she was resumed with its report
    mother = [c for c in calls(env) if c["agent"] == "mother"]
    assert len(mother) == 2 and mother[1]["resumed"] and "coder done: SLEEP slow work" in mother[1]["prompt"]
    assert coder_job.status == "done" and coder_job.delivered == 1
    (m,) = store.messages(run.id)
    assert m.delivered_at and m.job_id == mother_job.id
    assert any(e.kind == "message" and e.job_id == mother_job.id for e in store.events(run.id))


async def test_message_reaches_a_working_agent_through_the_hook(env):
    store, run = make_run(env, "DELEGATE coder AWAIT_MESSAGE")

    async def user():
        await until(lambda: working(store, run.id, "coder"))
        store.add_message(run.id, "coder", "Use the GPU flags.")

    await asyncio.gather(drive(store, run.id), user())
    r = store.get_run(run.id)
    assert r.status == "done", r.error
    assert any(
        "hook: [Hadley] The user sent you a message" in x and "Use the GPU flags." in x for x in reports(env, "coder")
    )
    (m,) = store.messages(run.id)
    assert m.job_id == store.jobs_for_run(run.id)[1].id
    for c in calls(env):
        (hook,) = c["settings"]["hooks"]["PostToolUse"][0]["hooks"]
        assert "hadley.inbox" in hook["command"] and "--job" in hook["command"]


async def test_message_sent_before_a_turn_comes_with_its_prompt(env):
    store, run = make_run(env, "DELEGATE coder build it")
    store.add_message(run.id, "mother", "Hello Mother")
    store.add_message(run.id, "coder", "Hello coder")
    store.add_message(run.id, "coder", "And keep it small")
    await drive(store, run.id)
    assert store.get_run(run.id).status == "done"
    mother, coder = calls(env)[:2]
    assert "Hello Mother" in mother["prompt"] and "Hello coder" not in mother["prompt"]
    assert "2 messages" in coder["prompt"] and coder["prompt"].index("Hello coder") < coder["prompt"].index("keep it")
    assert "build it" in coder["prompt"]
    assert all(m.delivered_at for m in store.messages(run.id))


def test_inbox_hook_prints_each_message_once(env, monkeypatch, capsys):
    import io

    from hadley import inbox

    store, run = make_run(env, "x")
    job = store.jobs_for_run(run.id)[0]
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert inbox.main(["--job", str(job.id)]) == 0 and capsys.readouterr().out == ""
    store.add_message(run.id, "mother", "hi")
    assert inbox.main(["--job", str(job.id)]) == 0 and capsys.readouterr().out == ""  # queued: the engine hands it over
    store.update_job(job.id, status="running")
    inbox.main(["--job", str(job.id)])
    out = json.loads(capsys.readouterr().out)
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert "hi" in out["hookSpecificOutput"]["additionalContext"]
    inbox.main(["--job", str(job.id)])
    assert capsys.readouterr().out == ""
    assert inbox.main(["--job", "nope"]) == 0  # a broken call never fails the agent's tool call


def test_settings_carry_the_inbox_hook():
    from hadley.engine import inbox_command
    from hadley.providers import AgentSpec

    p = parse_project(project_dict())
    spec = AgentSpec(name="coder", agent=p.agents["coder"], system_prompt="s", workdir=Path("."))
    assert "--settings" not in ClaudeCodeProvider("claude").build_command(spec, session_id="a", resume=False)
    spec.inbox_command = inbox_command(7)
    cmd = ClaudeCodeProvider("claude").build_command(spec, session_id="a", resume=False)
    hooks = json.loads(cmd[cmd.index("--settings") + 1])["hooks"]["PostToolUse"]
    assert hooks[0]["matcher"] == "*" and hooks[0]["hooks"][0]["command"].endswith("-m hadley.inbox --job 7")


def test_tell_command(env, monkeypatch):
    d = env / "proj"
    assert _cli(["init", str(d), "--goal", "x", "-t", "coding"], env, monkeypatch).exit_code == 0
    assert _cli(["run", "-d"], d, monkeypatch).exit_code == 0
    store = Store()
    r = store.list_runs(limit=1)[0]
    res = _cli(["tell", "Use the GPU flags."], d, monkeypatch)
    assert res.exit_code == 0, res.output
    assert "saved" in res.output and f"hadley resume {r.id}" in res.output  # no engine works on it
    (m,) = store.messages(r.id)
    assert m.to_agent == parse_project(r.config).root and m.text == "Use the GPU flags." and not m.delivered_at
    assert any(e.kind == "message" and "Use the GPU flags." in e.text for e in store.events(r.id))
    res = _cli(["tell", "x", "--to", "ghost"], d, monkeypatch)
    assert res.exit_code == 1 and "has no agent 'ghost'" in res.output
    assert _cli(["tell", "   "], d, monkeypatch).exit_code == 1
    store.update_run(r.id, status="paused")
    assert "The run is paused" in _cli(["tell", "later"], d, monkeypatch).output
    store.update_run(r.id, status="done")
    res = _cli(["tell", "too late"], d, monkeypatch)
    assert res.exit_code == 1 and "is done" in res.output
