"""Unit tests for ``scripts/ci/ci_scope.py`` diff-based Tier 1 and Tier 2 CI leg selection, including
Software In The Loop (SITL) and GPU legs.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ci_scope", ROOT / "scripts" / "ci" / "ci_scope.py")
assert _spec is not None and _spec.loader is not None
ci_scope = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ci_scope
_spec.loader.exec_module(ci_scope)


def test_docs_and_benchmark_refresh_skip_tier_1_and_tier_2() -> None:
    """Documentation, nested Markdown, Vale, and benchmark refresh edits skip all Tier 1/2 legs."""
    scope = ci_scope.plan_scope(
        [
            "docs/guide/quickstart.md",
            "docs/data/examples_bench.json",
            "AGENTS.md",
            "nexus-rl/README.md",
            "nexus_uav/examples/AGENTS.md",
            "nexus_uav/_src/usd/AGENTS.md",
            ".vale/styles/config/vocabularies/Names/accept.txt",
        ]
    )
    assert scope == ci_scope.Scope(
        cpu_pytest=False,
        cpu_sitl=False,
        gpu_pytest=False,
        gpu_rl=False,
        gpu_examples=False,
    )


def test_mixed_diff_filters_nested_docs_before_heavy_legs() -> None:
    """Nested README or AGENTS edits mixed with a peer edit never trigger GPU legs."""
    scope = ci_scope.plan_scope(
        [
            "nexus-rl/README.md",
            "nexus_uav/examples/AGENTS.md",
            "nexus_uav/_src/usd/AGENTS.md",
            "nexus_uav/_src/peers/px4_sitl/runner.py",
        ]
    )
    assert scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=False,
        gpu_rl=False,
        gpu_examples=False,
    )


def test_peer_only_runs_cpu_sitl_without_gpu() -> None:
    """Changes inside peer runners run CPU pytest and CPU PX4 SITL with zero GPU legs."""
    scope = ci_scope.plan_scope(["nexus_uav/_src/peers/px4_sitl/runner.py", "tests/peers/px4_sitl/test_px4_serial.py"])
    assert scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=False,
        gpu_rl=False,
        gpu_examples=False,
    )


def test_px4_pin_bump_runs_cpu_sitl_and_gpu_examples() -> None:
    """Updating the PX4 pin flies CPU SITL and the PX4 example baseline gate without RL or gpu-pytest."""
    scope = ci_scope.plan_scope(["nexus_uav/_src/peers/px4_sitl/pin.ref"])
    assert scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=False,
        gpu_rl=False,
        gpu_examples=True,
    )


def test_rtx_only_triggers_gpu_pytest_only() -> None:
    """RTX sensor edits run GPU pytest without spinning up unrelated RL, SITL, or example boxes."""
    scope = ci_scope.plan_scope(["nexus_uav/_src/vehicle/sensors/rtx/camera.py"])
    assert scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=False,
        gpu_pytest=True,
        gpu_rl=False,
        gpu_examples=False,
    )


def test_rl_only_triggers_gpu_rl_only() -> None:
    """Changes under nexus-rl run CPU pytest and GPU RL without GPU pytest or GPU examples."""
    scope = ci_scope.plan_scope(["nexus-rl/src/nexus_rl/tasks/direct/goto/goto_env.py"])
    assert scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=False,
        gpu_pytest=False,
        gpu_rl=True,
        gpu_examples=False,
    )


def test_api_sensors_transforms_assets_and_catalog_trigger_affected_legs() -> None:
    """Core runtime, API, sensor, asset, transform, and catalog edits cover SITL and GPU gates."""
    for path in (
        "nexus_uav/__init__.py",
        "nexus_uav/_src/api/sim.py",
        "nexus_uav/_src/api/rollout.py",
        "nexus_uav/_src/transform.py",
        "nexus_uav/_src/config/catalog.py",
        "nexus_uav/_src/config/catalog.yaml",
        "nexus_uav/_src/assets/resolver.py",
        "nexus_uav/_src/vehicle/sensors/sensors.py",
        "nexus_uav/_src/physics/physics.py",
    ):
        scope = ci_scope.plan_scope([path])
        assert scope == ci_scope.Scope(
            cpu_pytest=True,
            cpu_sitl=True,
            gpu_pytest=True,
            gpu_rl=True,
            gpu_examples=True,
        ), f"unexpected scope for {path}: {scope}"


def test_packaging_and_workflow_triggers_enable_all_legs() -> None:
    """Dependency lock, planner, and CI workflow edits trigger every Tier 1 and Tier 2 leg."""
    for trigger in (
        "pyproject.toml",
        "uv.lock",
        ".github/workflows/ci.yml",
        ".github/workflows/gpu-runner.yml",
        "scripts/ci/ci_scope.py",
    ):
        scope = ci_scope.plan_scope([trigger])
        assert scope == ci_scope.Scope(
            cpu_pytest=True,
            cpu_sitl=True,
            gpu_pytest=True,
            gpu_rl=True,
            gpu_examples=True,
        )


def test_cpu_only_tests_do_not_trigger_gpu_or_sitl() -> None:
    """Editing CPU-only tests never spins up a paid GPU runner or CPU SITL."""
    for path in (
        "tests/suite/test_layout.py",
        "tests/suite/test_tools.py",
        "tests/api/test_sim.py",
        "tests/examples/test_pid.py",
        "tests/ci/test_ci_scope.py",
    ):
        scope = ci_scope.plan_scope([path])
        assert scope == ci_scope.Scope(
            cpu_pytest=True,
            cpu_sitl=False,
            gpu_pytest=False,
            gpu_rl=False,
            gpu_examples=False,
        ), f"CPU-only test {path} unexpectedly triggered heavy legs: {scope}"


def test_every_gpu_and_px4_marked_test_file_in_repo_is_covered() -> None:
    """Every tracked test file containing a gpu or px4_sitl marker triggers its matching CI leg."""
    gpu_re = re.compile(r"\bpytest\.mark\.gpu\b")
    px4_re = re.compile(r"\bpytest\.mark\.px4_sitl\b")
    gpu_count = 0
    px4_count = 0
    for path in sorted((ROOT / "tests").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("tests/ci/"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if gpu_re.search(text):
            gpu_count += 1
            assert ci_scope.plan_scope([rel]).gpu_pytest is True, f"{rel} missed gpu_pytest"
        if px4_re.search(text):
            px4_count += 1
            assert ci_scope.plan_scope([rel]).cpu_sitl is True, f"{rel} missed cpu_sitl"
    assert gpu_count > 0
    assert px4_count > 0


def test_cli_outputs_json_for_changed_and_all(tmp_path: Path) -> None:
    """Command-line tool writes valid JSON for both --changed and --all modes."""
    changed = tmp_path / "changed.txt"
    changed.write_text("nexus_uav/_src/cli/main.py\n", encoding="utf-8")

    out_changed = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts" / "ci" / "ci_scope.py"), "--changed", str(changed)],
        text=True,
    )
    data = json.loads(out_changed)
    assert data["cpu_pytest"] is True
    assert data["cpu_sitl"] is False
    assert data["gpu_pytest"] is False
    assert data["gpu_rl"] is False
    assert data["gpu_examples"] is False
    assert "Scoped from 1 changed file(s)" in data["report"]

    out_all = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts" / "ci" / "ci_scope.py"), "--all"],
        text=True,
    )
    all_data = json.loads(out_all)
    assert all(all_data[k] is True for k in ("cpu_pytest", "cpu_sitl", "gpu_pytest", "gpu_rl", "gpu_examples"))
    assert "All legs" in all_data["report"]
