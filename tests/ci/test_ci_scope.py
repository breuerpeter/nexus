"""Unit tests for ``scripts/ci/ci_scope.py`` diff-based Tier 1 and Tier 2 CI leg selection, including
Software In The Loop (SITL) and GPU legs.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ci_scope", ROOT / "scripts" / "ci" / "ci_scope.py")
assert _spec is not None and _spec.loader is not None
ci_scope = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ci_scope
_spec.loader.exec_module(ci_scope)


def test_docs_only_skips_tier_1_and_tier_2() -> None:
    """Documentation and Vale edits skip CPU pytest, CPU SITL, and every GPU leg."""
    scope = ci_scope.plan_scope(
        ["docs/guide/quickstart.md", "AGENTS.md", ".vale/styles/config/vocabularies/Names/accept.txt"]
    )
    assert scope == ci_scope.Scope(
        cpu_pytest=False,
        cpu_sitl=False,
        gpu_pytest=False,
        gpu_rl=False,
        gpu_examples=False,
    )


def test_peer_only_runs_cpu_sitl_without_gpu() -> None:
    """Changes inside peers run CPU pytest and CPU PX4 SITL with zero GPU legs."""
    scope = ci_scope.plan_scope(["nexus_uav/_src/peers/px4_sitl/runner.py", "tests/peers/px4_sitl/test_px4_serial.py"])
    assert scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=False,
        gpu_rl=False,
        gpu_examples=False,
    )


def test_rtx_only_triggers_gpu_pytest_only() -> None:
    """RTX sensor edits run GPU pytest without spinning up unrelated RL or example GPU boxes."""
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


def test_physics_triggers_all_simulation_legs() -> None:
    """Core physics edits run CPU pytest, CPU SITL, and all three GPU legs."""
    scope = ci_scope.plan_scope(["nexus_uav/_src/physics/newton_physics.py"])
    assert scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=True,
        gpu_rl=True,
        gpu_examples=True,
    )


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


def test_px4_api_quad_asset_and_catalog_trigger_expected_legs() -> None:
    """PX4 API and open quad asset edits run CPU SITL, and catalog edits also run GPU pytest."""
    for path in ("nexus_uav/px4.py", "tests/assets/test_quad_vehicle.py", "scripts/assets/author_quad_vehicle.py"):
        scope = ci_scope.plan_scope([path])
        assert scope.cpu_pytest is True
        assert scope.cpu_sitl is True
        assert scope.gpu_rl is False
        assert scope.gpu_examples is False

    catalog_scope = ci_scope.plan_scope(["nexus_uav/_src/config/catalog.yaml"])
    assert catalog_scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=True,
        gpu_rl=False,
        gpu_examples=False,
    )


def test_cli_outputs_json_for_changed_and_all(tmp_path: Path) -> None:
    """Command-line tool writes valid JSON for both --changed and --all modes."""
    changed = tmp_path / "changed.txt"
    changed.write_text("nexus_uav/_src/config/catalog.py\n", encoding="utf-8")

    out_changed = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts" / "ci" / "ci_scope.py"), "--changed", str(changed)],
        text=True,
    )
    data = json.loads(out_changed)
    assert data["cpu_pytest"] is True
    assert data["cpu_sitl"] is False
    assert data["gpu_pytest"] is False
    assert "Scoped from 1 changed file(s)" in data["report"]

    out_all = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts" / "ci" / "ci_scope.py"), "--all"],
        text=True,
    )
    all_data = json.loads(out_all)
    assert all(all_data[k] is True for k in ("cpu_pytest", "cpu_sitl", "gpu_pytest", "gpu_rl", "gpu_examples"))
    assert "All legs" in all_data["report"]
