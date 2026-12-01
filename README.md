# Hadley

**Run a tree of AI agents from one portable YAML file.**

You describe a project and a team: a root agent (**Mother**) that owns the goal, and
specialists she can hand work to (a coder, a reviewer, a tester, …), each with its own
model, effort, context window and skills. You give Mother the main prompt ("build me a
CRM with…") and she plans, delegates and checks the results until the goal is met.

```
Mother [opus, high] - Own the goal. Plan, delegate, verify, report.
├── Ash (architect) [opus, high] - Produce a concise technical design.
├── Bishop (coder) [sonnet, medium] - Implement one scoped feature.
│   └── Call (tester) [sonnet, medium] - Run tests, report failures.
├── Call (tester) [sonnet, medium] - Run tests, report failures.
└── David (reviewer) [opus, high] - Review changes; approve or list fixes.
```

- **Portable**: the whole tree lives in `hadley.yaml`. Send it to someone and they get the same tree.
- **Enforced call graph**: an agent can only delegate to the agents listed in its `can_call`.
- **Survives usage limits**: when your plan's usage window runs out, the run pauses and resumes
  in the same agent sessions when the window resets.
- **Survives reboots**: all state is in SQLite. Install the engine as a user service and runs carry on.
- **Terminal first**: a CLI plus a live TUI dashboard. A web UI can be added on top of the same state.
- **Extensible**: providers are plugins. Claude Code ships first; others (OpenAI, Gemini, raw APIs) can follow.

> Status: early alpha (v0.1). Delegation is sequential for now: one agent works at a time.

## Install

You need Python 3.10+ and [Claude Code](https://code.claude.com), signed in (run `claude` once).

```bash
uv tool install git+https://github.com/<owner>/hadley     # or: pipx install git+https://github.com/<owner>/hadley
hadley doctor
```

From a checkout: `uv tool install --editable .`. An editable install follows the checkout, so a
`git pull` is all you need to update. A plain `uv tool install .` copies the code; update it
with `uv tool install --force .` (or `uv tool upgrade hadley` when installed from git).

## Quick start

```bash
hadley init my-project          # writes my-project/hadley.yaml with just Mother
$EDITOR my-project/hadley.yaml  # set the goal; add agents when you want a team
hadley validate my-project      # checks the file and prints the agent tree
hadley run my-project           # runs in the foreground and streams what agents do
```

Mother on her own can do anything the goal needs: research, analysis, writing or code. For a
ready-made software team (Mother, coder, reviewer, tester), use `hadley init my-crm -t coding`.

Press Ctrl-C at any time. State is saved, and `hadley resume` continues in the same sessions.

**Projects are folders.** Each folder with a `hadley.yaml` is a project, and you can have as many
as you like. Inside a project folder, `run`, `status`, `logs`, `pause` and `resume` work on that
project (`status --all` lists every project). Different projects can run at the same time, in
several terminals or through the service. One project folder runs one task at a time, because
two runs in the same workdir would overwrite each other's files.

To let runs continue in the background and after reboots:

```bash
hadley service install      # systemd user unit on Linux, launchd agent on macOS
hadley run my-project --detach  # queue it for the service
hadley tui                  # live dashboard (p = pause, r = resume, q = quit)
```

On Linux the user service starts when you log in. To start it at boot without logging in,
run `sudo loginctl enable-linger $USER`.

## Commands

| Command | What it does |
|---|---|
| `hadley init [dir] [-t minimal\|coding]` | Create a starter `hadley.yaml` (Mother only by default) |
| `hadley validate [path]` | Validate a project file and show its agent tree |
| `hadley run [path] [-g GOAL] [-d]` | Start a run (foreground, or `-d` for the service) |
| `hadley status [run] [-a]` | List this folder's runs (`-a`: all projects), or show one run's job tree |
| `hadley logs [run] [-f]` | Show or follow what agents did |
| `hadley pause [run]` / `resume [run]` | Pause or resume (resume also retries a failed run) |
| `hadley cancel run` | Cancel a run |
| `hadley tui [run]` | Terminal dashboard |
| `hadley daemon` | Run the engine in the foreground for all runs |
| `hadley service install\|uninstall\|status` | Manage the background service |
| `hadley doctor` | Check the setup |

## The project file

```yaml
version: 1
name: crm
description: A small self-hosted CRM.
goal: |
  Build a CRM web app with contacts, a deals pipeline and a dashboard.
workdir: ./workspace       # where agents work (relative to this file)
root: mother               # Mother: the agent that receives the task

defaults:                  # applied to every agent unless it overrides them
  provider: claude-code
  permission_mode: bypassPermissions

limits:
  max_depth: 4             # how deep delegation may go below Mother
  max_jobs: 100            # agent invocations per run
  retries: 2               # retries for a failed invocation
  on_usage_limit: pause    # pause until the window resets, or: fail
  limit_retry_minutes: 15  # wait when a limit hit carries no reset time

agents:
  mother:
    purpose: Plan, delegate, verify, report.      # required: shown to the agent and its callers
    alias: Mother                                 # optional display name (see below)
    instructions: Do not write code yourself.     # optional extra system prompt
    model: opus                                   # alias or full model id
    effort: high                                  # low | medium | high | xhigh | max
    context_window: auto                          # auto, or a token count >= 100000
    can_call: [coder, reviewer]
  coder:
    purpose: Implement one scoped task.
    model: sonnet
    skills:
      - path: ./skills/python-style               # a folder with SKILL.md
        purpose: House style for Python code.
    allowed_tools: ["Bash(npm *)"]                # optional, passed to the provider
    disallowed_tools: ["WebFetch"]
    can_call: [tester]
  reviewer:
    purpose: Review changes.
  tester:
    purpose: Run tests.
```

A full example is in [`examples/crm`](examples/crm).

Notes:

- Every agent has an id (the key under `agents`) and a display name, `alias`. Without an alias,
  the root agent is called **Mother** and the others are named, in file order, after the androids
  of the Alien films in release order: Ash, Bishop, Call, David, Walter, Andy, Rook (then Ash-2,
  ...). Names come from the file, so a shared project shows the same names everywhere. Agents can
  delegate by id or by name.
- `can_call` describes a graph, not only a tree: several agents may share the same reviewer.
  Cycles are allowed and are bounded by `limits.max_depth`.
- `context_window` maps to Claude Code's auto-compact window, which controls how much context an
  agent keeps before it summarises.
- Skills are folders with a `SKILL.md` and are shipped next to the project file, so a shared
  project carries its skills along. Each agent gets only its own skills.

## How it works

```
             hadley run / service
                    │
                ┌───▼────┐   SQLite: runs, jobs, events
                │ engine │◄──────────────────────────────┐
                └───┬────┘                               │
     spawns `claude -p` per job (headless, stream-json)  │
                    │                                    │
   mother ──delegate(agent, task)──► hadley MCP server ──┘  records a child job,
     ▲                                                      waits for the engine to
     └──────────── child's report ◄─────────────────────    finish it, returns the report
```

- Every agent invocation is a **job**. The engine runs each job with its provider, which for
  Claude Code means the official `claude` CLI in headless mode with the agent's model, effort,
  system prompt, skills and permissions.
- Agents that may delegate get one extra tool, `delegate(agent, task)`, served by Hadley over
  MCP. It checks `can_call` and the limits, records a child job and returns that agent's final
  report. The child sees only the task text, so callers are told to make tasks self-contained.
- On a usage limit, Claude Code reports when the window resets. Hadley marks the run paused
  until then, stops its processes and later resumes each agent with `--resume`, in the same
  conversation. A reboot or a crash is handled the same way: on start, the engine finds jobs
  whose process is gone and resumes them, passing along any child results they missed.

## Accounts, terms and safety

Hadley is a local tool that you run on your own machine with your own account.

- **Hadley never touches your credentials.** It runs the unmodified `claude` binary, which signs
  in through Anthropic's own flow (your Claude subscription or your `ANTHROPIC_API_KEY`).
  Hadley does not read, store or forward tokens, and there is no hosted version.
- **You are bound by your provider's terms.** Anthropic's
  [Claude Code legal and compliance](https://code.claude.com/docs/en/legal-and-compliance)
  page says subscription usage limits "assume ordinary, individual usage". For heavy or
  continuous automation, use an API key (Console billing) instead of a subscription. Do not
  share accounts or run Hadley for other people on your subscription.
- **Hadley respects usage limits.** When a limit is hit it waits for the window to reset. It
  never tries to work around a limit.
- **Agents act as your user.** Unattended agents cannot answer permission prompts, so the starter
  file uses `permission_mode: bypassPermissions`. That lets agents run any command your user can.
  Run Hadley in a VM, container or dedicated user account, or narrow permissions with
  `permission_mode`, `allowed_tools` and `disallowed_tools`.

Hadley is an independent open-source project and is not affiliated with or endorsed by Anthropic.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `HADLEY_HOME` | `~/.local/share/hadley` (Linux), `~/Library/Application Support/hadley` (macOS) | State directory (database, logs) |
| `HADLEY_CLAUDE_BIN` | `claude` | Path to the Claude Code binary |

## Development

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest          # uses a fake `claude` binary; no usage is spent
.venv/bin/ruff check src tests
```

To add a provider, implement the `Provider` protocol in `src/hadley/providers/base.py` (a `run`
coroutine that returns an `Outcome`: done, limit with a reset time, or error) and register it in
`providers/__init__.py`.

## Roadmap

- Parallel delegation with one git worktree per agent
- API-key providers (Anthropic Messages API, OpenAI, Gemini) and other CLIs (Codex, Gemini CLI)
- Web UI on top of the same state
- Budgets per run and per agent; approval gates for selected actions
- Optional database backends (Postgres)

## License

MIT
