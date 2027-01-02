# Development

The repo is a [`uv`](https://docs.astral.sh/uv/) project with a single `nexus_uav`
framework package. Install it and run the command-line tool:

```bash
uv sync                 # installs the framework
uv run nexus run --vehicle astro_max_base --scene empty --preset sitl   # fly a vehicle against PX4 SITL
```

## Pre-commit hooks

This project uses [pre-commit](https://pre-commit.com/) to run code quality checks
before each commit. The hooks enforce:

- **ruff**: lints and formats Python
- **uv-lock**: keeps `uv.lock` and `nexus-rl/uv.lock` in sync with the root `pyproject.toml`.
  A commit that touches only `nexus-rl/` skips it, so the pull request's `lint` check catches a
  stale lock there
- **typos**: catches common misspellings

### Setup

Install the hooks, a one-time step:

```bash
uvx pre-commit install
vale sync
```

`vale sync` downloads the pinned prose styles once so the `vale-added` pre-commit hook runs locally, see [Documentation](documentation.md#prose-lint).

### Usage

Hooks run automatically on `git commit`. To run them manually against all files:

```bash
uvx pre-commit run --all-files
```

If a hook modifies a file, for example when ruff auto-formats it, pre-commit aborts the
commit. Stage the changes and commit again.

## Import boundaries

[import-linter](https://import-linter.readthedocs.io/) enforces the module boundaries, with
the contracts in `.importlinter`, and CI runs it too:

```bash
uv run lint-imports
```

## Agent skills and Model Context Protocol (MCP) setup

Coding agents use upstream skills for Rerun, Newton, Warp, OpenUSD, `ovrtx`, `ovstage`, and Isaac Lab. Install or refresh the curated set locally with:

```bash
just setup-agents      # install into gitignored .agents/skills/ and .claude/skills/
just update-agents     # refresh installed skills from upstream GitHub sources
```

`scripts/setup_agent_skills.py` pairs `NVIDIA/skills` for Newton, `ovnewton`, Warp, and Omniverse OpenUSD guidance with the direct component repositories `NVIDIA-Omniverse/ovrtx`, `NVIDIA-Omniverse/ovstage`, `NVIDIA-Omniverse/usd-exchange`, and `isaac-sim/IsaacLab`, plus `rerun-io/rerun`. Those component skills stay in their own repositories rather than in `NVIDIA/skills`, and installing them locally keeps third-party proprietary skill files out of this Apache-2.0 repository. Project installs allow only the ignored agents `antigravity`, `claude-code`, and `codex`, and `--update` refreshes only curated skills already installed from matching upstream sources. Pass `--scope global` for user-level installs with any `--agents` or `--dry-run` to print the `npx` commands without running them.

The repository `.mcp.json` registers the Rerun viewer MCP server with `uv run --extra rerun rerun viewer-mcp`, because `rerun-sdk` is an optional extra in `pyproject.toml`. Clients that configure MCP servers outside the repository can run the pinned release globally, using JSON in Antigravity or `[mcp_servers.rerun]` in `~/.codex/config.toml` for Codex:

```json
{
  "mcpServers": {
    "rerun": {
      "command": "uvx",
      "args": ["--from", "rerun-sdk==0.41.0", "rerun", "viewer-mcp"]
    }
  }
}
```

```toml
[mcp_servers.rerun]
command = "uvx"
args = ["--from", "rerun-sdk==0.41.0", "rerun", "viewer-mcp"]
```

## Tests

```bash
uv run --extra policy pytest -q
```

Two markers say what a test needs beyond a CPU. A `gpu` test needs a CUDA device, and it skips on a machine with none. A `px4_sitl` test flies a real PX4 Software In The Loop (SITL) build from the PX4 tree on the machine. CI runs each set on its own leg in `.github/workflows/ci.yml`. `cpu-pytest` runs `-m "not gpu and not px4_sitl"`. `cpu-sitl` runs `-m px4_sitl --require px4_sitl` on a standard hosted CPU runner, so a `px4_sitl` test that skips fails the leg, see [What CI flies](#what-ci-flies). `gpu-pytest` runs `-m gpu --require gpu`, which fails a `gpu` test that skips. A test of the loop's side of the PX4 link, what the sim sends and when, flies the fake PX4 on `cpu-pytest`. Only a test of what PX4 itself does needs the real one. Mark a test that needs CUDA `gpu`, or only its CUDA parameter with `pytest.param("cuda:0", marks=pytest.mark.gpu)`, and give it no skip of its own: a test that skips for CUDA with no `gpu` marker fails. pytest runs with `--strict-markers`, so a misspelled marker fails the run.

The tests run in parallel. The worker count is one per logical CPU, or as many as the free memory holds at 3 GiB each: a worker's resident memory settles near 3 GiB over the suite. cpu-pytest prints its 25 slowest tests. gpu-pytest runs its tests in one process, `-n 0`. A PX4 instance's Hardware In The Loop (HIL) port is 4560 plus its number, and its offboard port is 14540 plus its number. Its gimbal link sends to 13280 plus its number, the port a run's gimbal controller binds. A test that binds or dials one of them carries `pytest.mark.xdist_group("px4_ports")`. So does every test that runs a vehicle with a gimbal controller. The tests of that group run on one worker, one at a time: each port is the machine's, and two workers would collide on it. Pass `-n 0` to run every test in one process, as when you debug with `pdb`.

### Peer fakes

A fake is a stand-in in this process that speaks a peer's or service's contract and starts no external process or renderer. `Px4Fake`, in `nexus_uav/_src/peers/px4_sitl/fake.py`, answers each `HIL_SENSOR` with one fixed `HIL_ACTUATOR_CONTROLS` over the Hardware In The Loop (HIL) lockstep. `CompanionFake`, in `nexus_uav/_src/peers/companion/fake.py`, records wired camera frames and optionally exchanges serial heartbeats without `mavp2p`, `mediamtx`, or `ffmpeg`. `RenderStageFake`, in `nexus_uav/_src/vehicle/sensors/rtx/fake.py`, answers each camera or lidar request with a synthetic frame or point cloud and needs no GPU.

A test substitutes an explicit peer with its fake directly through `peers=[...]`, and swaps a required
in-process service such as the RTX render stage through `Registry`:

```python
from nexus_uav import Registry, Sim
from nexus_uav.px4 import Px4Fake
from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

registry = Registry({"ovrtx": RenderStageFake})
with Sim("astro_max_fpv", scene="empty", preset="sitl", peers=[Px4Fake()], registry=registry) as sim:
    sim.run()
```

The controller, the sensors and the loop then run as they do against the real process or renderer. So a fake proves the loop's side of the link, its encoding, its stage order and its error paths, and nothing about the process behind it. A run against `Px4Fake` has no offboard link, so `sim.ports["offboard"]` raises and names the fake.

## Merging to main

A ruleset on `main` refuses a direct push. A change lands only by pull request, and only by squash merge, so each commit on `main` is one conventional commit that release-please reads. The branch must stay up to date with `main`, and two checks must pass: `pr-title` and `ci-gate`. `ci-gate` enforces every Tier 0 check plus every Tier 1 and Tier 2 leg that `scripts/ci/ci_scope.py` plans for the diff. If a fork pull request touches GPU-scoped paths, `ci-gate` fails closed until a maintainer runs Tier 2 GPU checks from a same-repo branch. GitHub deletes a pull request's branch once it merges. The repo administrator can merge a pull request past a red check, but can't push to `main` either.

## What CI flies

`scripts/ci/ci_scope.py` reads the changed files and enables only the affected Tier 1 CPU and Tier 2 GPU legs, with no manual `gpu` label. Docs-only pull requests and benchmark-data refreshes run only Tier 0 checks: `lint`, Vale, and `docs-build`. `lint` also runs the doc, API surface, tool, and license drift tests. Vale runs `vale-changed` on pull requests and `vale-all` on `main` pushes. Peer, PX4, and catalog changes run `cpu-sitl` on a hosted `ubuntu-latest` CPU runner with `--require px4_sitl`, caching `~/.cache/nexus/px4_sitl` and the Docker image across runs. Fork pull requests run Tier 0 and Tier 1 automatically. If the diff touches GPU-scoped paths, `ci-gate` fails closed so a maintainer runs Tier 2 GPU checks from a same-repo branch before merge. Because GitHub runs `pull_request` workflows from the pull request branch, maintainer approval and merge review guard edits to `.github/workflows/ci.yml` on external forks.

When a same-repo pull request touches examples, physics, core, build, vehicle, or guidance code, `gpu-examples-pr` flies every example at once on one GPU box. It gates each example on its correctness rows in `scripts/ci/examples_baselines.json`, so it pays for one box and still proves the change. Main flies each example on a box of its own via `gpu-examples-main`. It gates the same rows plus each `rtf` row, and it uploads the recordings the docs embed. The weekly schedule flies the benchmark matrix, one cell per box. The Real-Time Factor (RTF) gates run on main, because an RTF is only comparable when a flight has the box to itself. Flights that share a box share its CPUs, and each one's RTF drops. So a speed regression shows on the merge commit, not on the pull request.
