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


def _collected_test_files(marker: str) -> set[str]:
    """Ask pytest directly which test files carry ``marker`` (independent of ci_scope's parser)."""
    out = subprocess.check_output(
        [sys.executable, "-m", "pytest", "--collect-only", "-n", "0", "-m", marker, "-q", "--no-header"],
        cwd=ROOT,
        text=True,
    )
    files: set[str] = set()
    for line in out.splitlines():
        if "::" in line:
            files.add(line.split("::", 1)[0])
    return files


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
    assert ci_scope.plan_scope(["tests/examples/test_rl_forest_avoidance.py"]).gpu_rl is True
    assert ci_scope.plan_scope(["tests/examples/test_rl_dr_curriculum_gpu.py"]).gpu_rl is True
    assert ci_scope.plan_scope(["tests/examples/test_rl_curriculum.py"]).gpu_rl is False


def test_guidance_pid_diagnostics_logging_and_fake_trigger_gpu_pytest() -> None:
    """Guidance, Proportional Integral Derivative (PID), policy, diagnostics, logging, and PX4 fake edits exercise gpu-pytest."""
    for path in (
        "nexus_uav/_src/guidance/tracking.py",
        "nexus_uav/examples/controllers/pid/law.py",
        "nexus_uav/examples/controllers/pid/assembly.py",
        "nexus_uav/examples/controllers/policy/assembly.py",
        "nexus_uav/_src/diagnostics.py",
        "nexus_uav/_src/logging/rerun_logging.py",
        "nexus_uav/_src/peers/px4_sitl/fake.py",
    ):
        assert ci_scope.plan_scope([path]).gpu_pytest is True, f"{path} missed gpu_pytest"

    diag = ci_scope.plan_scope(["nexus_uav/_src/diagnostics.py"])
    assert diag == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=True,
        gpu_rl=True,
        gpu_examples=True,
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


def test_non_python_test_fixtures_trigger_consumer_legs() -> None:
    """Universal Scene Description (USD) and numpy test fixtures trigger GPU pytest, and USD fixtures also trigger CPU SITL."""
    for path in (
        "tests/vehicle/sensors/render_scene.usda",
        "tests/build/rotor_chain_main.npz",
    ):
        scope = ci_scope.plan_scope([path])
        assert scope.gpu_pytest is True
        assert scope.cpu_sitl is False

    for path in ("tests/usd/fixture_vehicle.usda", "tests/usd/fixture_scene.usda"):
        scope = ci_scope.plan_scope([path])
        assert scope.gpu_pytest is True
        assert scope.cpu_sitl is True


def test_px4_example_helpers_and_mission_plan_trigger_cpu_sitl() -> None:
    """Example mission, policy, observation, warning, and origin helpers imported by PX4 SITL tests trigger cpu-sitl."""
    for path in (
        "nexus_uav/examples/_lib/observation.py",
        "nexus_uav/examples/_lib/origin.py",
        "nexus_uav/examples/_lib/policy_rates.py",
        "nexus_uav/examples/controllers/px4/box.plan",
        "nexus_uav/examples/controllers/px4/mission.py",
        "nexus_uav/examples/controllers/px4/log_warnings.py",
        "tests/vehicle/quad.py",
    ):
        assert ci_scope.plan_scope([path]).cpu_sitl is True, f"{path} missed cpu_sitl"


def test_rl_parity_fixtures_and_eval_script_trigger_gpu_rl() -> None:
    """USD test fixtures, guidance, logging, and the example evaluator used by run_rl_example.sh trigger gpu-rl."""
    for path in (
        "tests/usd/sensor_vehicle.py",
        "tests/usd/fixture_scene.usda",
        "tests/usd/fixture_vehicle.usda",
        "nexus_uav/_src/guidance/mission.py",
        "nexus_uav/_src/logging/rerun_logging.py",
        "scripts/ci/evaluate_examples.py",
    ):
        assert ci_scope.plan_scope([path]).gpu_rl is True, f"{path} missed gpu_rl"


def test_offboard_client_and_device_isolation_targets_trigger_expected_gpu_legs() -> None:
    """OffboardClient edits trigger gpu-examples, and tests/api or test_sensors edits trigger gpu-pytest."""
    offboard_scope = ci_scope.plan_scope(["nexus_uav/_src/peers/px4_sitl/offboard.py"])
    assert offboard_scope.cpu_sitl is True
    assert offboard_scope.gpu_examples is True
    assert offboard_scope.gpu_rl is False

    for path in ("tests/api/test_sim.py", "tests/vehicle/sensors/test_sensors.py"):
        assert ci_scope.plan_scope([path]).gpu_pytest is True, f"{path} missed gpu_pytest"


def test_version_only_release_please_diff_skips_gpu_while_dependency_edit_runs_all(tmp_path: Path) -> None:
    """Version-only nexus-uav bumps run CPU pytest without GPU legs; dependency edits still trigger all legs."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "nexus-uav"\nversion = "0.14.0"\n', encoding="utf-8")
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "nexus-uav"\nversion = "0.14.0"\n', encoding="utf-8")
    (tmp_path / "nexus-rl").mkdir()
    (tmp_path / "nexus-rl" / "uv.lock").write_text(
        '[[package]]\nname = "nexus-uav"\nversion = "0.14.0"\n', encoding="utf-8"
    )
    (tmp_path / ".release-please-manifest.json").write_text('{".":"0.14.0"}\n', encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "nexus-uav"\nversion = "0.15.0"\n', encoding="utf-8")
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "nexus-uav"\nversion = "0.15.0"\n', encoding="utf-8")
    (tmp_path / "nexus-rl" / "uv.lock").write_text(
        '[[package]]\nname = "nexus-uav"\nversion = "0.15.0"\n', encoding="utf-8"
    )
    (tmp_path / ".release-please-manifest.json").write_text('{".":"0.15.0"}\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("# 0.15.0\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "release"], cwd=tmp_path, check=True)

    rel_scope = ci_scope.plan_scope(
        ["pyproject.toml", "uv.lock", "nexus-rl/uv.lock", ".release-please-manifest.json", "CHANGELOG.md"],
        repo_root=tmp_path,
        base_ref="HEAD~1",
        head_ref="HEAD",
    )
    assert rel_scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=False,
        gpu_pytest=False,
        gpu_rl=False,
        gpu_examples=False,
    )

    # An isolated third-party dependency change in nexus-rl/uv.lock rejects the version exemption and runs gpu-rl.
    (tmp_path / "nexus-rl" / "uv.lock").write_text(
        '[[package]]\nname = "filelock"\nversion = "3.17.0"\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "rl-dep"], cwd=tmp_path, check=True)
    rl_dep_scope = ci_scope.plan_scope(["nexus-rl/uv.lock"], repo_root=tmp_path, base_ref="HEAD~1", head_ref="HEAD")
    assert rl_dep_scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=False,
        gpu_pytest=False,
        gpu_rl=True,
        gpu_examples=False,
    )

    # A third-party package version change in uv.lock must still trigger all legs,
    # even when a second hunk follows a legitimate nexus-uav version bump.
    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname = "nexus-uav"\nversion = "0.15.0"\n\n[[package]]\nname = "warp-lang"\nversion = "1.20.1"\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "multi-base"], cwd=tmp_path, check=True)
    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname = "nexus-uav"\nversion = "0.16.0"\n\n[[package]]\nname = "warp-lang"\nversion = "1.20.2"\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "dep"], cwd=tmp_path, check=True)
    dep_scope = ci_scope.plan_scope(["uv.lock"], repo_root=tmp_path, base_ref="HEAD~1", head_ref="HEAD")
    assert dep_scope == ci_scope.Scope(
        cpu_pytest=True,
        cpu_sitl=True,
        gpu_pytest=True,
        gpu_rl=True,
        gpu_examples=True,
    )


def test_packaging_and_workflow_triggers_enable_all_legs() -> None:
    """Dependency lock, planner, runner discovery, and CI workflow edits trigger every Tier 1 and Tier 2 leg."""
    for trigger in (
        "pyproject.toml",
        "uv.lock",
        ".github/workflows/ci.yml",
        ".github/workflows/gpu-runner.yml",
        "scripts/ci/ci_scope.py",
        "scripts/ci/discover_aws_runner_config.py",
    ):
        scope = ci_scope.plan_scope([trigger])
        assert scope == ci_scope.Scope(
            cpu_pytest=True,
            cpu_sitl=True,
            gpu_pytest=True,
            gpu_rl=True,
            gpu_examples=True,
        )


def test_cpu_only_tests_do_not_trigger_gpu_or_sitl(tmp_path: Path) -> None:
    """Editing CPU-only tests never spins up a paid GPU runner or CPU SITL."""
    for rel in (
        "tests/suite/test_cpu_sample.py",
        "tests/examples/test_cpu_sample.py",
        "tests/ci/test_cpu_sample.py",
    ):
        file = tmp_path / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("def test_plain():\n    assert True\n", encoding="utf-8")
        scope = ci_scope.plan_scope([rel], repo_root=tmp_path)
        assert scope == ci_scope.Scope(
            cpu_pytest=True,
            cpu_sitl=False,
            gpu_pytest=False,
            gpu_rl=False,
            gpu_examples=False,
        ), f"CPU-only test {rel} unexpectedly triggered heavy legs: {scope}"


def test_unicode_paths_from_git_diff_plan_accurately(tmp_path: Path) -> None:
    """Unquoted UTF-8 paths from ``git -c core.quotepath=false diff`` plan docs and GPU tests accurately."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    base = tmp_path / "README.md"
    base.write_text("# Base\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)

    doc_file = tmp_path / "docs" / "café.md"
    doc_file.parent.mkdir(parents=True)
    doc_file.write_text("# Café\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "doc"], cwd=tmp_path, check=True)
    doc_diff = subprocess.check_output(
        ["git", "-c", "core.quotepath=false", "diff", "--name-only", "--no-renames", "HEAD~1", "HEAD"],
        cwd=tmp_path,
        text=True,
    ).splitlines()
    assert doc_diff == ["docs/café.md"]
    assert ci_scope.plan_scope(doc_diff, repo_root=tmp_path).cpu_pytest is False

    gpu_file = tmp_path / "tests" / "ci" / "test_café.py"
    gpu_file.parent.mkdir(parents=True)
    gpu_file.write_text("import pytest\n\n@pytest.mark.gpu\ndef test_u():\n    pass\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "gpu"], cwd=tmp_path, check=True)
    gpu_diff = subprocess.check_output(
        ["git", "-c", "core.quotepath=false", "diff", "--name-only", "--no-renames", "HEAD~1", "HEAD"],
        cwd=tmp_path,
        text=True,
    ).splitlines()
    assert gpu_diff == ["tests/ci/test_café.py"]
    assert ci_scope.plan_scope(gpu_diff, repo_root=tmp_path).gpu_pytest is True


def test_imported_mark_alias_in_ci_tests_is_detected(tmp_path: Path) -> None:
    """Syntax-tree marker inspection detects ``from pytest import mark`` even inside ``tests/ci/``."""
    ci_test = tmp_path / "tests" / "ci" / "test_custom_gpu.py"
    ci_test.parent.mkdir(parents=True)
    ci_test.write_text("from pytest import mark as m\n\n@m.gpu\ndef test_x():\n    pass\n", encoding="utf-8")
    scope = ci_scope.plan_scope(["tests/ci/test_custom_gpu.py"], repo_root=tmp_path)
    assert scope.gpu_pytest is True


def test_renamed_cpu_test_and_deleted_gpu_test_use_base_ref(tmp_path: Path) -> None:
    """Base-ref inspection distinguishes a renamed CPU-only test from a deleted GPU test."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    cpu_old = tmp_path / "tests" / "suite" / "test_old_cpu.py"
    gpu_old = tmp_path / "tests" / "ci" / "test_old_gpu.py"
    cpu_old.parent.mkdir(parents=True)
    gpu_old.parent.mkdir(parents=True)
    cpu_old.write_text("def test_cpu():\n    assert True\n", encoding="utf-8")
    gpu_old.write_text("import pytest\n\n@pytest.mark.gpu\ndef test_gpu():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)

    # Rename CPU test and delete GPU test in working tree.
    cpu_new = tmp_path / "tests" / "suite" / "test_new_cpu.py"
    cpu_old.rename(cpu_new)
    gpu_old.unlink()

    renamed_scope = ci_scope.plan_scope(
        ["tests/suite/test_new_cpu.py", "tests/suite/test_old_cpu.py"],
        repo_root=tmp_path,
        base_ref="HEAD",
    )
    assert renamed_scope.gpu_pytest is False

    deleted_gpu_scope = ci_scope.plan_scope(
        ["tests/ci/test_old_gpu.py"],
        repo_root=tmp_path,
        base_ref="HEAD",
    )
    assert deleted_gpu_scope.gpu_pytest is True


def test_pytest_collected_gpu_and_px4_files_are_all_covered() -> None:
    """Every test file pytest collects under ``-m gpu`` or ``-m px4_sitl`` triggers its matching leg."""
    gpu_files = _collected_test_files("gpu")
    px4_files = _collected_test_files("px4_sitl")
    assert gpu_files
    assert px4_files
    for rel in sorted(gpu_files):
        assert ci_scope.plan_scope([rel]).gpu_pytest is True, f"{rel} collected by -m gpu missed gpu_pytest"
    for rel in sorted(px4_files):
        assert ci_scope.plan_scope([rel]).cpu_sitl is True, f"{rel} collected by -m px4_sitl missed cpu_sitl"


def test_cli_outputs_json_for_changed_and_all(tmp_path: Path) -> None:
    """Command-line tool writes valid JSON for both --changed and --all modes."""
    changed = tmp_path / "changed.txt"
    changed.write_text("nexus_uav/_src/cli/main.py\n", encoding="utf-8")

    out_changed = subprocess.check_output(
        [
            sys.executable,
            str(ROOT / "scripts" / "ci" / "ci_scope.py"),
            "--changed",
            str(changed),
            "--repo-root",
            str(ROOT),
        ],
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
