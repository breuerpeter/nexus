"""Plan which Tier 1 (CPU) and Tier 2 (GPU) CI legs a change needs, with no manual label.

Each pull request runs Tier 0 (lint, typecheck, import boundaries, base-only install, Vale, and
MkDocs build) unconditionally. This script reads the diff's repo-relative paths and decides which
heavier legs the change affects so docs-only, packaging-only, and peer-only changes never spin up
a paid GPU instance, while physics, vehicle, sensor, RL, and example changes automatically run
every affected leg without a manual ``gpu`` label.

Usage::

    python3 scripts/ci/ci_scope.py --changed <file>   # pull request changed paths, one per line
    python3 scripts/ci/ci_scope.py --all              # main push or manual dispatch
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

_DOCS_ONLY_EXACT = frozenset(
    {
        "AGENTS.md",
        "ARCHITECTURE.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "README.md",
        "THIRD_PARTY_NOTICES.txt",
        ".vale.ini",
        "mkdocs.yml",
    }
)
_DOCS_ONLY_PREFIXES = ("docs/", ".vale/")

_GLOBAL_TRIGGERS = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        ".github/workflows/ci.yml",
        ".github/workflows/gpu-runner.yml",
        "scripts/ci/ci_scope.py",
    }
)

_CPU_SITL_PREFIXES = (
    "nexus_uav/_src/peers/",
    "nexus_uav/_src/vehicle/controllers/px4/",
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/core/",
    "nexus_uav/_src/build/",
    "tests/peers/px4_sitl/",
)
_CPU_SITL_EXACT = frozenset(
    {
        "nexus_uav/px4.py",
        "nexus_uav/_src/config/catalog.yaml",
        "scripts/assets/author_quad_vehicle.py",
        "scripts/ci/px4_image_cache.sh",
        "tests/assets/test_quad_vehicle.py",
        "tests/peers/test_container_peer.py",
    }
)

_GPU_PYTEST_PREFIXES = (
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/vehicle/",
    "nexus_uav/_src/core/",
    "nexus_uav/_src/build/",
    "nexus_uav/_src/scene/",
    "nexus_uav/_src/recording/",
    "nexus_uav/_src/usd/",
)
_GPU_PYTEST_EXACT = frozenset(
    {
        "nexus_uav/_src/config/catalog.yaml",
    }
)
_NON_GPU_TEST_PREFIXES = (
    "tests/docs/",
    "tests/ci/",
    "tests/packaging/",
    "tests/peers/",
)

_GPU_RL_PREFIXES = (
    "nexus-rl/",
    "nexus_uav/examples/controllers/policy/",
    "nexus_uav/examples/_lib/",
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/vehicle/",
    "nexus_uav/_src/core/",
)
_GPU_RL_EXACT = frozenset(
    {
        "tests/examples/test_rl_plant_parity.py",
        "scripts/ci/run_rl_example.sh",
        "scripts/ci/check_rl_stats.py",
    }
)

_GPU_EXAMPLES_PREFIXES = (
    "nexus_uav/examples/",
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/vehicle/",
    "nexus_uav/_src/core/",
    "nexus_uav/_src/build/",
    "nexus_uav/_src/guidance/",
)
_GPU_EXAMPLES_EXACT = frozenset(
    {
        "scripts/ci/evaluate_examples.py",
        "scripts/ci/examples_baselines.json",
        "scripts/ci/px4_image_cache.sh",
        "scripts/ci/merge_eval_parts.py",
    }
)

_RTX_PREFIX = "nexus_uav/_src/vehicle/sensors/rtx/"


@dataclass(frozen=True)
class Scope:
    """Boolean plan of which Tier 1 and Tier 2 CI legs to run."""

    cpu_pytest: bool
    cpu_sitl: bool
    gpu_pytest: bool
    gpu_rl: bool
    gpu_examples: bool


def _normalize(paths: Iterable[str]) -> list[str]:
    result: list[str] = []
    for raw in paths:
        path = raw.strip()
        while path.startswith("./"):
            path = path[2:]
        if path:
            result.append(path)
    return result


def _is_docs_only(path: str) -> bool:
    if path in _DOCS_ONLY_EXACT:
        return True
    if path.startswith(_DOCS_ONLY_PREFIXES):
        return True
    return path.endswith(".md")


def _matches(path: str, prefixes: tuple[str, ...], exact: frozenset[str] = frozenset()) -> bool:
    return path in exact or path.startswith(prefixes)


def plan_scope(changed: Iterable[str]) -> Scope:
    """Compute the Tier 1 and Tier 2 CI legs required for ``changed`` repo-relative paths."""
    paths = _normalize(changed)
    if not paths:
        return Scope(cpu_pytest=False, cpu_sitl=False, gpu_pytest=False, gpu_rl=False, gpu_examples=False)
    if any(p in _GLOBAL_TRIGGERS for p in paths):
        return Scope(cpu_pytest=True, cpu_sitl=True, gpu_pytest=True, gpu_rl=True, gpu_examples=True)

    cpu_pytest = any(not _is_docs_only(p) for p in paths)
    cpu_sitl = any(_matches(p, _CPU_SITL_PREFIXES, _CPU_SITL_EXACT) for p in paths)
    gpu_pytest = any(
        _matches(p, _GPU_PYTEST_PREFIXES, _GPU_PYTEST_EXACT)
        or (p.startswith("tests/") and not p.startswith(_NON_GPU_TEST_PREFIXES))
        for p in paths
    )
    gpu_rl = any(not p.startswith(_RTX_PREFIX) and _matches(p, _GPU_RL_PREFIXES, _GPU_RL_EXACT) for p in paths)
    gpu_examples = any(
        not p.startswith(_RTX_PREFIX) and _matches(p, _GPU_EXAMPLES_PREFIXES, _GPU_EXAMPLES_EXACT) for p in paths
    )
    return Scope(
        cpu_pytest=cpu_pytest,
        cpu_sitl=cpu_sitl,
        gpu_pytest=gpu_pytest,
        gpu_rl=gpu_rl,
        gpu_examples=gpu_examples,
    )


def format_report(scope: Scope, count: int | None = None) -> str:
    """Render a compact Markdown summary of the planned CI legs."""
    header = "All legs (`--all`)" if count is None else f"Scoped from {count} changed file(s)"
    rows = [
        f"### CI scope: {header}",
        "",
        "| Leg | Tier | Run |",
        "|---|---|---|",
        f"| `cpu-pytest` | Tier 1 (CPU) | {'yes' if scope.cpu_pytest else 'skip'} |",
        f"| `cpu-sitl` | Tier 1 (CPU PX4) | {'yes' if scope.cpu_sitl else 'skip'} |",
        f"| `gpu-pytest` | Tier 2 (GPU) | {'yes' if scope.gpu_pytest else 'skip'} |",
        f"| `gpu-rl` | Tier 2 (GPU) | {'yes' if scope.gpu_rl else 'skip'} |",
        f"| `gpu-examples` | Tier 2 (GPU) | {'yes' if scope.gpu_examples else 'skip'} |",
    ]
    return "\n".join(rows) + "\n"


def main() -> int:
    """Command-line entry point printing scope JSON to stdout."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--changed", metavar="FILE", help="File with changed repo-relative paths, one per line")
    mode.add_argument("--all", action="store_true", help="Enable all Tier 1 and Tier 2 legs")
    args = parser.parse_args()

    if args.all:
        scope = Scope(cpu_pytest=True, cpu_sitl=True, gpu_pytest=True, gpu_rl=True, gpu_examples=True)
        report = format_report(scope, count=None)
    else:
        changed = Path(args.changed).read_text(encoding="utf-8").splitlines()
        normalized = _normalize(changed)
        scope = plan_scope(normalized)
        report = format_report(scope, count=len(normalized))

    payload = {**asdict(scope), "report": report}
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
