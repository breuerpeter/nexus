# Unified local verification recipes for humans and coding agents.

set positional-arguments
set shell := ["bash", "-euo", "pipefail", "-c"]

# Run all fast static checks and documentation drift guards.
check: lint imports typecheck vale
    uv run pytest tests/docs/test_agent_docs.py -q

# Run pre-commit hooks (ruff, typos, lockfiles) without Vale.
lint:
    SKIP=vale-added uvx pre-commit run -a

# Verify architectural import boundaries in .importlinter.
imports:
    uv run --locked lint-imports

# Run pinned ty static type checks on core, scene-ingest, SDK, HTTP control, and generic peer modules.
typecheck:
    uvx ty==1.5.0 check nexus_uav/_src/core/ nexus_uav/_src/scene/ingest.py nexus_uav/sdk.py nexus_uav/_src/cli/control.py nexus_uav/_src/peers/instance.py nexus_uav/_src/peers/pins.py nexus_uav/_src/peers/process.py nexus_uav/_src/peers/relay.py nexus_uav/_src/peers/companion/ nexus_uav/_src/peers/qemu_arm64/ nexus_uav/_src/peers/px4_sitl/native.py nexus_uav/_src/peers/serial_bridge/ nexus_uav/_src/peers/app_container/ nexus_uav/_src/peers/ouster_udp/

# Run fast CPU unit and contract tests on CPU only.
test-unit *args:
    CUDA_VISIBLE_DEVICES="" uv run --extra policy pytest tests/docs/ tests/suite/ tests/core/ -m "not gpu and not px4_sitl" -q "$@"

# Run the full CPU test suite on CPU only (skipping packaging locally for uv 0.9.22).
test-cpu *args:
    CUDA_VISIBLE_DEVICES="" uv run --extra policy pytest -m "not gpu and not px4_sitl" --ignore=tests/packaging -q "$@"

# Run real PX4 SITL tests on CPU only (requires Docker and a prepared local PX4 tree).
test-sitl *args:
    CUDA_VISIBLE_DEVICES="" uv run --extra policy pytest -m px4_sitl --require px4_sitl -n 0 -q "$@"

# Build the MkDocs documentation site strictly.
docs-build:
    uv run --locked --group docs mkdocs build --strict

# Check Vale prose rules on lines added by this branch.
vale:
    python3 scripts/ci/vale_added.py

# Install curated upstream Rerun and NVIDIA agent skills locally.
setup-agents *args:
    python3 scripts/setup_agent_skills.py "$@"

# Refresh locally installed agent skills from their upstream sources.
update-agents *args:
    python3 scripts/setup_agent_skills.py --update "$@"
