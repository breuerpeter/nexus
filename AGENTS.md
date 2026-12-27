# nexus

Open source, pluggable aerial robotics and flight-stack simulation built on Newton, Warp, and OpenUSD.
Read [ARCHITECTURE.md](ARCHITECTURE.md) before changing package boundaries, schemas, or core protocols.
Settled architecture decision records live under [`docs/decisions/`](docs/decisions/), and current contracts live under [`docs/design/`](docs/design/).
Native `AGENTS.md` loading works out of the box on tested baselines `Claude Code 2.1.336` and `codex-cli 0.166.0`.

## Non-goals and anti-drift rules

- Never rebuild physics solvers, stage sync, or ray tracers that Newton, `ovnewton`, `ovrtx`, or Isaac Lab already offer.
- Never add Omniverse Kit, streamed globe clients, or private downstream vendor names, addresses, or credentials.
- Never pull transport, container, renderer, or ML libraries into core protocols. Optional extras in [`pyproject.toml`](pyproject.toml) hold `px4`, `companion`, `rerun`, `rtx`, `optix`, `s3`, `policy`, `examples`, and `replay`. GPLv3 `evo` stays in the `ci` dependency group only.

## Current layout

See [ARCHITECTURE.md](ARCHITECTURE.md) and [001-workspace-split.md](docs/decisions/001-workspace-split.md) for planned boundaries and extras. Current tree:

| Path | Owns |
|---|---|
| [`__init__.py`](nexus_uav/__init__.py), [`sdk.py`](nexus_uav/sdk.py), [`px4.py`](nexus_uav/px4.py), [`companion.py`](nexus_uav/companion.py), [`serial_bridge.py`](nexus_uav/serial_bridge.py), [`app_container.py`](nexus_uav/app_container.py), [`ouster_udp.py`](nexus_uav/ouster_udp.py) | Lazy public API re-exports, import-light SDK, and peer namespaces |
| [`api/`](nexus_uav/_src/api/), [`cli/`](nexus_uav/_src/cli/) | Public `Sim` entry, argument parser, and the `nexus` command |
| [`core/`](nexus_uav/_src/core/), [`transform.py`](nexus_uav/_src/transform.py), [`diagnostics.py`](nexus_uav/_src/diagnostics.py) | `Component`, `RecordingSink`, stages, signals, clock, loop, registry, errors, canonical world-to-body transforms, and process diagnostics |
| [`usd/`](nexus_uav/_src/usd/) | No-code OpenUSD schema plugin and reader, see [`usd/AGENTS.md`](nexus_uav/_src/usd/AGENTS.md) |
| [`config/`](nexus_uav/_src/config/), [`assets/`](nexus_uav/_src/assets/) | Catalog, typed `LaunchConfig`, receipts, and content-addressed asset fetch |
| [`build/`](nexus_uav/_src/build/) | Launch resolution, Newton model build, component creation, and wiring |
| [`physics/`](nexus_uav/_src/physics/), [`scene/`](nexus_uav/_src/scene/) | Newton solver substeps, world loading, and scene defaults |
| [`vehicle/`](nexus_uav/_src/vehicle/), [`guidance/`](nexus_uav/_src/guidance/) | Sensors, estimators, commands, actuators, forces, controllers, and guidance. Only [`stage.py`](nexus_uav/_src/vehicle/sensors/rtx/stage.py) imports `ovnewton`, `ovrtx`, and `ovstage`. |
| [`peers/`](nexus_uav/_src/peers/) | Peers [`px4_sitl/`](nexus_uav/_src/peers/px4_sitl/), [`xrce_agent/`](nexus_uav/_src/peers/xrce_agent/), [`companion/`](nexus_uav/_src/peers/companion/), [`serial_bridge/`](nexus_uav/_src/peers/serial_bridge/), [`app_container/`](nexus_uav/_src/peers/app_container/), and [`ouster_udp/`](nexus_uav/_src/peers/ouster_udp/), see [`peers/AGENTS.md`](nexus_uav/_src/peers/AGENTS.md) |
| [`recording/`](nexus_uav/_src/recording/), [`logging/`](nexus_uav/_src/logging/) | Device signal histories via `Recorder` and Rerun block writes via `RerunRecordingSink` |
| [`examples/`](nexus_uav/examples/), [`nexus-rl/`](nexus-rl/) | Example controllers in [`examples/AGENTS.md`](nexus_uav/examples/AGENTS.md) and separate Isaac Lab `uv` project banned from importing `nexus_uav._src` |
| [`scripts/`](scripts/), [`docs/`](docs/) | Asset scripts in [`scripts/assets/AGENTS.md`](scripts/assets/AGENTS.md), CI scripts, and logo scripts in [`scripts/logo/README.md`](scripts/logo/README.md), plus MkDocs site configured by [`mkdocs.yml`](mkdocs.yml), [`docs/AGENTS.md`](docs/AGENTS.md), and [`docs/decisions/`](docs/decisions/) |

## Commands

Run verification recipes from [`justfile`](justfile), or use `uvx --from rust-just==1.59.0 just check` if `just` isn't installed:

- `just check`: runs `lint`, `imports`, `typecheck`, `vale`, and agent-doc drift tests.
- `just lint`: runs pre-commit hooks for ruff, typos, and lock files without Vale.
- `just imports`: verifies architectural import boundaries in [`.importlinter`](.importlinter).
- `just typecheck`: runs pinned `ty` static type checks on core protocol modules.
- `just test-unit`: runs fast CPU tests under [`tests/docs/`](tests/docs/), [`tests/suite/`](tests/suite/), and [`tests/core/`](tests/core/).
- `just test-cpu`: runs the CPU suite locally, skipping [`tests/packaging`](tests/packaging).
- `just docs-build`: builds the MkDocs site strictly from [`mkdocs.yml`](mkdocs.yml).
- `just vale`: checks Vale prose rules on lines added by this branch after running `vale sync` once.
- `just setup-agents` and `just update-agents`: install or refresh upstream Rerun and NVIDIA agent skills locally.

## Guardrails

- **Identity:** verify local `git config user.name`, `git config user.email`, and the authenticated GitHub user before pushing commits or opening pull requests.
- **Naming:** `nexus-uav` is the PyPI distribution, `nexus_uav` is the Python import, and `nexus` is the project and command. Write `nexus` lowercase in prose and never start a sentence with it.
- **Commits and releases:** use conventional `type(scope): description` subjects, with scope required in pull-request titles. `release-please` derives releases from conventional commits and updates [`pyproject.toml`](pyproject.toml) and lock files: `feat` bumps minor, `fix` bumps patch, and `bump-minor-pre-major` keeps breaking changes minor below `1.0.0`. Prefer clean breaks with no compatibility shims.
- **Boundaries:** enforced by [`.importlinter`](.importlinter). Core never imports `nexus_uav.examples`. Generic code never imports PX4 outside [`px4_sitl/`](nexus_uav/_src/peers/px4_sitl/) and [`controllers/px4/`](nexus_uav/_src/vehicle/controllers/px4/). Only [`stage.py`](nexus_uav/_src/vehicle/sensors/rtx/stage.py) imports `ovnewton`, `ovrtx`, and `ovstage`.
- **Prose:** `just vale` checks added Markdown and Python lines against [`.vale.ini`](.vale.ini). Add domain words with no plain rewrite to [`accept.txt`](.vale/styles/config/vocabularies/Names/accept.txt). A Python file starting with a shebang or leading comment defines its acronyms in a `# Acronyms:` comment after that header, because Vale skips a module docstring behind one.
- **Tests:** [`tests/`](tests/) mirrors [`nexus_uav/_src/`](nexus_uav/_src/) plus `ci`, `docs`, `examples`, `packaging`, and `suite`, checked by [`test_layout.py`](tests/suite/test_layout.py). Mark PX4 port tests and tests running a gimbal-controller vehicle, which binds User Datagram Protocol (UDP) `13280 + instance`, with `pytest.mark.xdist_group("px4_ports")`. Mark CUDA tests with `gpu` and real PX4 tests with `px4_sitl`.

## Operational gotchas

- **`uv` 0.9.22 packaging bug:** [`tests/packaging`](tests/packaging) fails locally when `uv build` extracts its own source archive. Pass `--ignore=tests/packaging` locally, as `just test-cpu` does.
- **Shared GPU host:** concurrent runs can hit port `4560` collisions, CUDA out-of-memory errors, or tight deadlines. Re-run failed tests alone with `-n 0`.
- **Stuck CUDA worker:** repeated `Warp CUDA error 700` with kernel `NVRM: Xid 31` spins past `kill` and holds port `4560`. Stop the worker with `kill -9` and re-run.
