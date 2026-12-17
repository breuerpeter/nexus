# nexus

Open source, pluggable aerial robotics and flight-stack simulation built on Newton, Warp, and OpenUSD.
Read [ARCHITECTURE.md](ARCHITECTURE.md) before changing package boundaries, schemas, or core protocols.
Settled architecture decision records live under `docs/decisions/`, and current contracts live under `docs/design/`.

## Non-goals and anti-drift rules

- Never rebuild physics solvers, stage sync, or ray tracers that Newton, `ovnewton`, `ovrtx`, or Isaac Lab already offer.
- Never add Omniverse Kit, streamed globe clients, or private downstream vendor names, addresses, or credentials.
- Never pull transport, container, renderer, or ML libraries into core protocols. Today `pymavlink`, `docker`, and `rerun-sdk` remain dependencies in `pyproject.toml` until Wave 2 moves them into separate packages, while `ovrtx` and `torch` stay optional extras and GPLv3 `evo` stays in the `ci` dependency group only.

## Current layout

See [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/decisions/001-workspace-split.md](docs/decisions/001-workspace-split.md) for the planned workspace split. Current tree covering all 15 `nexus_uav/_src/` folders, top-level modules, and scripts:

| Path | Owns |
|---|---|
| `nexus_uav/__init__.py`, `nexus_uav/px4.py` | Lazy public API re-exports and the one public namespace that names PX4 |
| `nexus_uav/_src/api/`, `nexus_uav/_src/cli/` | Public `Sim` entry, argument parser, and the `nexus` command |
| `nexus_uav/_src/core/`, `nexus_uav/_src/transform.py`, `nexus_uav/_src/diagnostics.py` | `Component`, stages, signals, clock, loop, registry, errors, canonical world-to-body transforms, and process diagnostics |
| `nexus_uav/_src/usd/` | No-code OpenUSD schema plugin and reader, see `nexus_uav/_src/usd/AGENTS.md` |
| `nexus_uav/_src/config/`, `nexus_uav/_src/assets/` | Catalog, typed `LaunchConfig`, receipts, and content-addressed asset fetch |
| `nexus_uav/_src/build/` | Launch resolution, Newton model build, component creation, and wiring |
| `nexus_uav/_src/physics/`, `nexus_uav/_src/scene/` | Newton solver substeps, world loading, and scene defaults |
| `nexus_uav/_src/vehicle/`, `nexus_uav/_src/guidance/` | Sensors, estimators, commands, actuators, forces, controllers, and guidance. Only `nexus_uav/_src/vehicle/sensors/rtx/stage.py` imports `ovrtx` and `ovstage`. |
| `nexus_uav/_src/peers/`, `nexus_uav/_src/rendering/` | External peers `nexus_uav/_src/peers/px4_sitl/` and `nexus_uav/_src/peers/xrce_agent/`, plus `nexus_uav/_src/peers/kit/` and `nexus_uav/_src/rendering/` retiring in Wave 0, see `nexus_uav/_src/peers/AGENTS.md` |
| `nexus_uav/_src/recording/`, `nexus_uav/_src/logging/` | Device signal histories via `Recorder` and Rerun block writes via `Logger` |
| `nexus_uav/examples/`, `nexus-rl/` | Example controllers in `nexus_uav/examples/AGENTS.md` and separate Isaac Lab `uv` project banned from importing `nexus_uav._src` |
| `scripts/`, `docs/` | Asset, CI, and heading scripts in `scripts/assets/AGENTS.md`, plus MkDocs site configured by `mkdocs.yml`, `docs/AGENTS.md`, and `docs/decisions/` |

## Commands

Run verification recipes from [justfile](justfile), or use `uvx --from rust-just just check` if `just` isn't installed:

- `just check`: runs `just lint`, `just imports`, `just vale`, and agent-doc drift tests.
- `just lint`: runs pre-commit hooks for ruff, typos, heading case, and lock files without Vale.
- `just imports`: verifies architectural import boundaries in `.importlinter`.
- `just test-unit`: runs fast CPU unit and contract tests under `tests/docs/`, `tests/suite/`, and `tests/core/`.
- `just test-cpu`: runs the full CPU suite while skipping `tests/packaging` locally.
- `just docs-build`: builds the MkDocs site strictly from `mkdocs.yml`.
- `just vale`: checks Vale prose rules on lines added by this branch after running `vale sync` once.

## Guardrails

- **Identity:** verify local `git config user.name`, `git config user.email`, and the authenticated GitHub user before pushing commits or opening pull requests.
- **Naming:** `nexus-uav` is the PyPI distribution, `nexus_uav` is the Python import, and `nexus` is the project and command. Write `nexus` lowercase in prose and never start a sentence with it.
- **Commits and releases:** use conventional `type(scope): description` subjects, with scope required in pull-request titles. `release-please` derives releases from conventional commits and updates `pyproject.toml` and lock files: `feat` bumps minor, `fix` bumps patch, and `bump-minor-pre-major` keeps breaking changes minor below `1.0.0`. Prefer clean breaks with no compatibility shims.
- **Boundaries:** core never imports `nexus_uav.examples`. Generic code never imports PX4. Only the render stage imports `ovrtx` and `ovstage`, enforced by `.importlinter`.
- **Prose:** `just vale` checks added Markdown and Python lines against `.vale.ini`. Add domain words with no plain rewrite to `.vale/styles/config/vocabularies/Names/accept.txt`. A Python file starting with a shebang or leading comment defines its acronyms in a `# Acronyms:` comment after that header, because Vale skips a module docstring behind one.
- **Tests:** `tests/` mirrors `nexus_uav/_src/` plus `ci`, `docs`, `examples`, `packaging`, and `suite`, checked by `tests/suite/test_layout.py`. Mark port tests with `pytest.mark.xdist_group("px4_ports")`, CUDA tests with `gpu`, and real PX4 tests with `px4_sitl`.

## Operational gotchas

- **`uv` 0.9.22 packaging bug:** `tests/packaging` fails locally when `uv build` extracts its own source archive. Pass `--ignore=tests/packaging` locally, as `just test-cpu` does.
- **Shared GPU host:** concurrent runs can hit port `4560` collisions, CUDA out-of-memory errors, or tight deadlines. Re-run failed tests alone with `-n 0`.
- **Stuck CUDA worker:** repeated `Warp CUDA error 700` with kernel `NVRM: Xid 31` spins past `kill` and holds port `4560`. Stop the worker with `kill -9` and re-run.
