# nexus

Open source, pluggable aerial robotics and flight-stack simulation built on Newton, Warp, and OpenUSD.
Read [ARCHITECTURE.md](ARCHITECTURE.md) before changing package boundaries, schemas, or core protocols.
Pure domain vocabulary lives in [GLOSSARY.md](GLOSSARY.md), settled decision records live under [`docs/adr/`](docs/adr/), and live system contracts live under [`docs/design/`](docs/design/) starting with [concepts.md](docs/design/concepts.md).

## Non-goals and anti-drift rules

- Never rebuild physics solvers, stage sync, or ray tracers that Newton, `ovnewton`, `ovrtx`, or Isaac Lab already offer.
- Never add Omniverse Kit, streamed globe clients, or private downstream vendor names, addresses, or credentials.
- Never pull transport, container, renderer, or ML libraries into core protocols. Optional extras in [`pyproject.toml`](pyproject.toml) hold `px4`, `companion`, `rerun`, `rtx`, `optix`, `s3`, `policy`, `examples`, `acados`, `replay`, `sim2real`, and `all`. GPLv3 `evo` stays in the `ci` dependency group only.

## Where things live

See [ARCHITECTURE.md](ARCHITECTURE.md) and [0001-workspace-split.md](docs/adr/0001-workspace-split.md) for live layers and extras:

- **Public namespaces:** [`__init__.py`](nexus_uav/__init__.py) for lazy API re-exports, [`sdk.py`](nexus_uav/sdk.py) for the import-light peer and artifact SDK, [`px4.py`](nexus_uav/px4.py), [`companion.py`](nexus_uav/companion.py), [`serial_bridge.py`](nexus_uav/serial_bridge.py), [`app_container.py`](nexus_uav/app_container.py), [`ouster_udp.py`](nexus_uav/ouster_udp.py), and [`sim2real.py`](nexus_uav/sim2real.py).
- **Scoped guides:** [`peers/AGENTS.md`](nexus_uav/_src/peers/AGENTS.md), [`usd/AGENTS.md`](nexus_uav/_src/usd/AGENTS.md), [`examples/AGENTS.md`](nexus_uav/examples/AGENTS.md), [`docs/AGENTS.md`](docs/AGENTS.md), [`scripts/assets/AGENTS.md`](scripts/assets/AGENTS.md), and separate-lock [`nexus-rl/README.md`](nexus-rl/README.md), which never imports `nexus_uav._src`.
- **Isolated optional runtimes:** only [`stage.py`](nexus_uav/_src/vehicle/sensors/rtx/stage.py) imports `ovnewton`, `ovrtx`, and `ovstage`, and only [`rerun_logging.py`](nexus_uav/_src/logging/rerun_logging.py) imports `rerun`.

## Commands

Run verification recipes from [`justfile`](justfile), or use `uvx --from rust-just==1.59.0 just check` if `just` isn't installed:

- `just check`: runs `lint`, `imports`, `typecheck`, `vale`, and agent-doc drift tests.
- `just lint`: runs pre-commit hooks for ruff, typos, and lock files without Vale.
- `just imports`: verifies architectural import boundaries in [`.importlinter`](.importlinter).
- `just typecheck`: runs pinned `ty` checks on core, scene loading, SDK, Hypertext Transfer Protocol (HTTP) control, and generic peer modules.
- `just test-unit`: runs fast CPU tests under [`tests/docs/`](tests/docs/), [`tests/suite/`](tests/suite/), and [`tests/core/`](tests/core/).
- `just test-cpu`: runs the CPU suite locally, skipping [`tests/packaging`](tests/packaging).
- `just test-sitl`: runs real PX4 Software In The Loop (SITL) tests on CPU with `--require px4_sitl -n 0`.
- `just docs-build`: builds the MkDocs site strictly from [`mkdocs.yml`](mkdocs.yml).
- `just vale`: checks Vale prose rules on lines added by this branch after running `vale sync` once.
- `just setup-agents` and `just update-agents`: install or refresh curated upstream Rerun and NVIDIA agent skills locally.

## Guardrails

- **Identity:** verify local `git config user.name`, `git config user.email`, and the authenticated GitHub user before pushing commits or opening pull requests.
- **Naming:** `nexus-uav` is the PyPI distribution, `nexus_uav` is the Python import, and `nexus` is the project and command. Write `nexus` lowercase in prose and never start a sentence with it.
- **Commits and releases:** use conventional `type(scope): description` subjects, with scope required in pull-request titles. `release-please` derives releases from conventional commits and updates [`pyproject.toml`](pyproject.toml) and lock files: `feat` bumps minor, `fix` bumps patch, and `bump-minor-pre-major` keeps breaking changes minor below `1.0.0`. Prefer clean breaks with no compatibility shims.
- **Boundaries:** enforced by [`.importlinter`](.importlinter), including `base-core-stays-free-of-optional-extras`, `rerun-only-in-rerun-logging`, `physics-never-imports-vehicle`, `no-kit`, `src-never-examples`, `ovrtx-only-in-the-render-stage`, and `no-px4-in-generic-code`, confining PX4 to [`px4_sitl/`](nexus_uav/_src/peers/px4_sitl/) and [`controllers/px4/`](nexus_uav/_src/vehicle/controllers/px4/).
- **Prose:** `just vale` checks added Markdown and Python lines against [`.vale.ini`](.vale.ini). Add domain words with no plain rewrite to [`accept.txt`](.vale/styles/config/vocabularies/Names/accept.txt). A Python file starting with a shebang or leading comment defines its acronyms in a `# Acronyms:` comment after that header, because Vale skips a module docstring behind one.
- **Tests:** [`tests/`](tests/) mirrors [`nexus_uav/_src/`](nexus_uav/_src/) plus `ci`, `docs`, `examples`, `packaging`, and `suite`, checked by [`test_layout.py`](tests/suite/test_layout.py). Mark PX4 port tests and tests running a gimbal-controller vehicle, which binds User Datagram Protocol (UDP) `13280 + instance`, with `pytest.mark.xdist_group("px4_ports")`. Mark CUDA tests with `gpu` and real PX4 tests with `px4_sitl`.

## Operational gotchas

- **`uv` 0.9.22 packaging bug:** [`tests/packaging`](tests/packaging) fails locally when `uv build` extracts its own source archive. Pass `--ignore=tests/packaging` locally, as `just test-cpu` does.
- **Shared GPU host:** concurrent runs can hit port `4560` collisions, CUDA out-of-memory errors, or tight deadlines. Re-run failed tests alone with `-n 0`.
- **Stuck CUDA worker:** repeated `Warp CUDA error 700` with kernel `NVRM: Xid 31` spins past `kill` and holds port `4560`. Stop the worker with `kill -9` and re-run.
