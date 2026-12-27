"""The ``px4_sitl`` setup hook defers pin checks until a real-PX4 test runs and enforces its airframes."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]


def _pytest(*args: str, env_updates: Mapping[str, str | None]) -> subprocess.CompletedProcess[str]:
    """Run pytest in a fresh process with ``env_updates`` applied (``None`` unsets a variable)."""
    env = dict(os.environ, COLUMNS="1000")
    env.pop("PYTEST_ADDOPTS", None)
    for key, value in env_updates.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(_ROOT / "pyproject.toml"),
            "-o",
            "addopts=--strict-markers",
            "-p",
            "no:cacheprovider",
            *args,
        ],
        check=False,
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_stale_px4_ref_does_not_block_isolated_unit_tests(tmp_path: Path) -> None:
    """Isolated unit tests and deselected runs pass with a stale ``NEXUS_PX4_SITL_REF``, while real-PX4 setup fails."""
    stale_env = {"NEXUS_PX4_SITL_REF": str(tmp_path / "removed-px4-checkout")}

    unit = _pytest(
        "tests/peers/px4_sitl/test_qgc_plan.py::test_items_take_seq_from_file_order",
        "-q",
        env_updates=stale_env,
    )
    assert unit.returncode == 0, unit.stdout + unit.stderr
    assert "1 passed" in unit.stdout, unit.stdout

    deselected = _pytest(
        "tests/peers/px4_sitl/", "-m", "not px4_sitl and not gpu", "--collect-only", "-q", env_updates=stale_env
    )
    assert deselected.returncode == 0, deselected.stdout + deselected.stderr

    pytest.importorskip("pymavlink")
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    real = _pytest(
        "tests/peers/px4_sitl/test_px4_ulog.py::test_a_px4_run_the_sim_starts_names_the_ulog_px4_wrote_for_it",
        "-q",
        env_updates=stale_env,
    )
    assert real.returncode != 0, real.stdout + real.stderr
    assert "NEXUS_PX4_SITL_REF" in real.stdout, real.stdout


def test_px4_sitl_hook_skips_missing_tree_fails_under_require_and_checks_extra_airframes(tmp_path: Path) -> None:
    """Real-PX4 tests skip without a local tree, fail under ``--require px4_sitl``, and enforce extra airframes."""
    pytest.importorskip("pymavlink")
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir()
    missing_env = {"NEXUS_PX4_SITL_REF": None, "NEXUS_CACHE_DIR": str(empty_cache)}

    skipped = _pytest(
        "tests/peers/px4_sitl/test_px4_ulog.py::test_a_px4_run_the_sim_starts_names_the_ulog_px4_wrote_for_it",
        "tests/peers/px4_sitl/test_px4_instance_state.py::"
        "test_a_runs_px4_boots_with_a_parameter_an_earlier_run_on_its_airframe_and_instance_set",
        "-rs",
        "-q",
        env_updates=missing_env,
    )
    assert skipped.returncode == 0, skipped.stdout + skipped.stderr
    assert "2 skipped" in skipped.stdout, skipped.stdout
    assert "carrying the none_astro_max airframe" in skipped.stdout, skipped.stdout
    assert "carrying the none_astro_max and none_iris airframes" in skipped.stdout, skipped.stdout

    required = _pytest(
        "tests/peers/px4_sitl/test_px4_ulog.py::test_a_px4_run_the_sim_starts_names_the_ulog_px4_wrote_for_it",
        "--require",
        "px4_sitl",
        "-q",
        env_updates=missing_env,
    )
    assert required.returncode != 0, required.stdout + required.stderr
    assert "a px4_sitl test skipped under --require px4_sitl" in required.stdout, required.stdout

    partial_tree = tmp_path / "partial-px4"
    airframes = partial_tree / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes"
    airframes.mkdir(parents=True)
    (airframes / "80000_none_astro_max").write_text("#!/bin/sh\n")
    partial = _pytest(
        "tests/peers/px4_sitl/test_px4_instance_state.py::"
        "test_a_runs_px4_boots_with_a_parameter_an_earlier_run_on_its_airframe_and_instance_set",
        "-rs",
        "-q",
        env_updates={"NEXUS_PX4_SITL_REF": str(partial_tree)},
    )
    assert partial.returncode == 0, partial.stdout + partial.stderr
    assert "1 skipped" in partial.stdout, partial.stdout
    assert "carrying the none_astro_max and none_iris airframes" in partial.stdout, partial.stdout
