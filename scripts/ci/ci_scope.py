"""Plan which Tier 1 (CPU) and Tier 2 (GPU) CI legs a change needs, with no manual label.

Each pull request and main push runs Tier 0 (lint, typecheck, import boundaries, base-only
install, doc/surface/license tests, Vale, and MkDocs build) unconditionally. This script reads
the diff's repo-relative paths and decides which heavier legs the change affects so docs-only,
benchmark-refresh, and CPU-only changes never spin up a paid GPU instance, while physics,
vehicle, API, guidance, asset, RL, and example changes automatically run every affected leg
without a manual ``gpu`` label.

Usage::

    python3 scripts/ci/ci_scope.py --changed <file> [--base-ref <ref>] [--head-ref <ref>] [--repo-root <dir>]
    python3 scripts/ci/ci_scope.py --all
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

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
        "scripts/ci/discover_aws_runner_config.py",
    }
)

_RTX_PREFIX = "nexus_uav/_src/vehicle/sensors/rtx/"
_PX4_CONTROLLER_PREFIX = "nexus_uav/_src/vehicle/controllers/px4/"

_CPU_SITL_PREFIXES = (
    "nexus_uav/_src/api/",
    "nexus_uav/_src/assets/",
    "nexus_uav/_src/build/",
    "nexus_uav/_src/config/",
    "nexus_uav/_src/core/",
    "nexus_uav/_src/logging/",
    "nexus_uav/_src/peers/",
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/recording/",
    "nexus_uav/_src/scene/",
    "nexus_uav/_src/usd/",
    "nexus_uav/_src/vehicle/",
    "nexus_uav/examples/controllers/px4/",
    "tests/peers/px4_sitl/",
)
_CPU_SITL_EXACT = frozenset(
    {
        "nexus_uav/__init__.py",
        "nexus_uav/px4.py",
        "nexus_uav/sdk.py",
        "nexus_uav/_src/diagnostics.py",
        "nexus_uav/_src/transform.py",
        "nexus_uav/examples/_lib/observation.py",
        "nexus_uav/examples/_lib/origin.py",
        "nexus_uav/examples/_lib/policy_rates.py",
        "scripts/assets/author_quad_vehicle.py",
        "scripts/ci/px4_image_cache.sh",
        "tests/conftest.py",
        "tests/assets/test_quad_vehicle.py",
        "tests/peers/test_container_peer.py",
        "tests/usd/sensor_vehicle.py",
        "tests/vehicle/quad.py",
    }
)

_GPU_PYTEST_PREFIXES = (
    "nexus_uav/_src/api/",
    "nexus_uav/_src/assets/",
    "nexus_uav/_src/build/",
    "nexus_uav/_src/config/",
    "nexus_uav/_src/core/",
    "nexus_uav/_src/guidance/",
    "nexus_uav/_src/logging/",
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/recording/",
    "nexus_uav/_src/scene/",
    "nexus_uav/_src/usd/",
    "nexus_uav/_src/vehicle/",
    "nexus_uav/examples/_lib/",
    "nexus_uav/examples/controllers/pid/",
    "nexus_uav/examples/controllers/policy/",
    "tests/api/",
)
_GPU_PYTEST_EXACT = frozenset(
    {
        "nexus_uav/__init__.py",
        "nexus_uav/sdk.py",
        "nexus_uav/_src/diagnostics.py",
        "nexus_uav/_src/peers/px4_sitl/fake.py",
        "nexus_uav/_src/transform.py",
        "tests/conftest.py",
        "tests/recording/_flight.py",
        "tests/usd/sensor_vehicle.py",
        "tests/vehicle/quad.py",
        "tests/vehicle/sensors/test_sensors.py",
    }
)
_NON_GPU_FIXTURE_PREFIXES = (
    "tests/docs/",
    "tests/ci/",
    "tests/packaging/",
    "tests/peers/",
)
_SITL_FIXTURE_PREFIXES = (
    "tests/usd/",
    "tests/peers/",
)

_GPU_RL_PREFIXES = (
    "nexus-rl/",
    "nexus_uav/examples/controllers/policy/",
    "nexus_uav/examples/_lib/",
    "nexus_uav/_src/api/",
    "nexus_uav/_src/assets/",
    "nexus_uav/_src/build/",
    "nexus_uav/_src/config/",
    "nexus_uav/_src/core/",
    "nexus_uav/_src/guidance/",
    "nexus_uav/_src/logging/",
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/recording/",
    "nexus_uav/_src/scene/",
    "nexus_uav/_src/usd/",
    "nexus_uav/_src/vehicle/",
)
_GPU_RL_EXACT = frozenset(
    {
        "nexus_uav/__init__.py",
        "nexus_uav/sdk.py",
        "nexus_uav/_src/diagnostics.py",
        "nexus_uav/_src/transform.py",
        "tests/examples/test_rl_forest_avoidance.py",
        "tests/examples/test_rl_plant_parity.py",
        "tests/examples/test_rl_rotor_chain.py",
        "tests/usd/sensor_vehicle.py",
        "tests/usd/fixture_scene.usda",
        "tests/usd/fixture_vehicle.usda",
        "scripts/ci/evaluate_examples.py",
        "scripts/ci/run_rl_example.sh",
        "scripts/ci/check_rl_stats.py",
    }
)

_GPU_EXAMPLES_PREFIXES = (
    "nexus_uav/examples/",
    "nexus_uav/_src/api/",
    "nexus_uav/_src/assets/",
    "nexus_uav/_src/build/",
    "nexus_uav/_src/config/",
    "nexus_uav/_src/core/",
    "nexus_uav/_src/guidance/",
    "nexus_uav/_src/logging/",
    "nexus_uav/_src/physics/",
    "nexus_uav/_src/recording/",
    "nexus_uav/_src/scene/",
    "nexus_uav/_src/usd/",
    "nexus_uav/_src/vehicle/",
)
_GPU_EXAMPLES_EXACT = frozenset(
    {
        "nexus_uav/__init__.py",
        "nexus_uav/px4.py",
        "nexus_uav/sdk.py",
        "nexus_uav/_src/diagnostics.py",
        "nexus_uav/_src/transform.py",
        "nexus_uav/_src/peers/px4_sitl/offboard.py",
        "nexus_uav/_src/peers/px4_sitl/pin.ref",
        "scripts/ci/evaluate_examples.py",
        "scripts/ci/examples_baselines.json",
        "scripts/ci/px4_image_cache.sh",
        "scripts/ci/merge_eval_parts.py",
    }
)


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


def _source_has_marker(source: str, marker: str) -> bool:
    """Return True if Python's syntax tree references ``<...>.mark.<marker>`` or an imported ``mark.<marker>``."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    mark_aliases: set[str] = {"mark"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for alias in node.names:
                if alias.name == "mark":
                    mark_aliases.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == marker:
            parent = node.value
            if isinstance(parent, ast.Name) and parent.id in mark_aliases:
                return True
            if isinstance(parent, ast.Attribute) and parent.attr == "mark":
                return True
    return False


def _read_test_source(path: str, repo_root: Path, base_ref: str | None) -> str | None:
    candidate = repo_root / path
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8", errors="ignore")
    if base_ref:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{base_ref}:{path}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    return None


def _test_path_needs_gpu(path: str, repo_root: Path, base_ref: str | None) -> bool:
    if not path.startswith("tests/"):
        return False
    if not path.endswith(".py"):
        return not path.startswith(_NON_GPU_FIXTURE_PREFIXES)
    source = _read_test_source(path, repo_root, base_ref)
    if source is not None:
        return _source_has_marker(source, "gpu")
    return not path.startswith(_NON_GPU_FIXTURE_PREFIXES)


def _test_path_needs_sitl(path: str, repo_root: Path, base_ref: str | None) -> bool:
    if not path.startswith("tests/"):
        return False
    if not path.endswith(".py"):
        return path.startswith(_SITL_FIXTURE_PREFIXES)
    source = _read_test_source(path, repo_root, base_ref)
    if source is not None:
        return _source_has_marker(source, "px4_sitl")
    return False


_VERSION_ONLY_FILES = frozenset(
    {
        ".release-please-manifest.json",
        "pyproject.toml",
        "uv.lock",
        "nexus-rl/uv.lock",
    }
)
_VERSION_LINE_RE = re.compile(r'^[+-]version = "\d+\.\d+\.\d+[^"]*"$')
_MANIFEST_LINE_RE = re.compile(r'^[+-]\{"\.":"\d+\.\d+\.\d+[^"]*"\}$')


def _is_version_only_release_diff(
    code_paths: list[str],
    repo_root: Path,
    base_ref: str | None,
    head_ref: str | None,
) -> bool:
    """Return True when ``code_paths`` only bump the ``nexus-uav`` release version string."""
    if not base_ref or not head_ref or not set(code_paths).issubset(_VERSION_ONLY_FILES):
        return False
    for path in code_paths:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "-U1", base_ref, head_ref, "--", path],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return False
        lines = proc.stdout.splitlines()
        changed_lines = [line for line in lines if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
        if not changed_lines:
            continue
        if path == ".release-please-manifest.json":
            if not all(_MANIFEST_LINE_RE.match(line) for line in changed_lines):
                return False
            continue
        prev_context = ""
        for line in lines:
            if line.startswith("@@"):
                prev_context = ""
                continue
            if line.startswith(("+++", "---", "diff ", "index ")):
                continue
            if line.startswith(" "):
                prev_context = line
                continue
            if not _VERSION_LINE_RE.match(line) or prev_context.strip() != 'name = "nexus-uav"':
                return False
    return True


def plan_scope(
    changed: Iterable[str],
    *,
    repo_root: Path = ROOT,
    base_ref: str | None = None,
    head_ref: str | None = None,
) -> Scope:
    """Compute the Tier 1 and Tier 2 CI legs required for ``changed`` repo-relative paths."""
    paths = _normalize(changed)
    code_paths = [p for p in paths if not _is_docs_only(p)]
    if not code_paths:
        return Scope(cpu_pytest=False, cpu_sitl=False, gpu_pytest=False, gpu_rl=False, gpu_examples=False)
    if _is_version_only_release_diff(code_paths, repo_root, base_ref, head_ref):
        return Scope(cpu_pytest=True, cpu_sitl=False, gpu_pytest=False, gpu_rl=False, gpu_examples=False)
    if any(p in _GLOBAL_TRIGGERS for p in code_paths):
        return Scope(cpu_pytest=True, cpu_sitl=True, gpu_pytest=True, gpu_rl=True, gpu_examples=True)

    cpu_sitl = any(
        (not p.startswith(_RTX_PREFIX) and _matches(p, _CPU_SITL_PREFIXES, _CPU_SITL_EXACT))
        or _test_path_needs_sitl(p, repo_root, base_ref)
        for p in code_paths
    )
    gpu_pytest = any(
        _matches(p, _GPU_PYTEST_PREFIXES, _GPU_PYTEST_EXACT) or _test_path_needs_gpu(p, repo_root, base_ref)
        for p in code_paths
    )
    gpu_rl = any(
        not p.startswith((_RTX_PREFIX, _PX4_CONTROLLER_PREFIX))
        and (
            _matches(p, _GPU_RL_PREFIXES, _GPU_RL_EXACT)
            or (p.startswith("tests/examples/test_rl_") and _test_path_needs_gpu(p, repo_root, base_ref))
        )
        for p in code_paths
    )
    gpu_examples = any(
        not p.startswith(_RTX_PREFIX) and _matches(p, _GPU_EXAMPLES_PREFIXES, _GPU_EXAMPLES_EXACT) for p in code_paths
    )
    return Scope(
        cpu_pytest=True,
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
    parser.add_argument("--base-ref", default=None, help="Git ref used to inspect renamed or deleted test files")
    parser.add_argument("--head-ref", default=None, help="Git ref of the target commit for version-only diff checks")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to the repo holding this script, or cwd when standalone)",
    )
    args = parser.parse_args()

    repo_root = args.repo_root if args.repo_root is not None else (ROOT if (ROOT / "tests").is_dir() else Path.cwd())
    if args.all:
        scope = Scope(cpu_pytest=True, cpu_sitl=True, gpu_pytest=True, gpu_rl=True, gpu_examples=True)
        report = format_report(scope, count=None)
    else:
        changed = Path(args.changed).read_text(encoding="utf-8").splitlines()
        normalized = _normalize(changed)
        scope = plan_scope(normalized, repo_root=repo_root, base_ref=args.base_ref, head_ref=args.head_ref)
        report = format_report(scope, count=len(normalized))

    payload = {**asdict(scope), "report": report}
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
