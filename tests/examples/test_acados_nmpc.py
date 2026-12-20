"""The `acados_nmpc` example on a machine that lacks acados: it names each missing part and its command."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest


def _run_example(tmp_path) -> subprocess.CompletedProcess:
    """Run the example as a user does, with no acados install where it looks and no CUDA device."""
    env = {**os.environ, "ACADOS_SOURCE_DIR": str(tmp_path), "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run(
        [sys.executable, "-m", "nexus_uav.examples", "acados_nmpc"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_with_no_acados_install_the_example_says_what_to_run_and_builds_no_sim(tmp_path):
    """With no acados install, the example says what to run and builds no sim: given
    `ACADOS_SOURCE_DIR` set to an empty directory and no CUDA device, when
    `python -m nexus_uav.examples acados_nmpc` runs, then it exits non-zero with a message that names the
    provision command, and no `ModuleNotFoundError` traceback.
    """
    run = _run_example(tmp_path)

    said = run.stdout + run.stderr
    assert (
        run.returncode != 0,
        "-m nexus_uav.examples acados_nmpc --provision" in said,
        "ModuleNotFoundError" in said,
    ) == (True, True, False)


@pytest.mark.skipif(importlib.util.find_spec("casadi") is not None, reason="this environment has the acados extra")
def test_with_the_acados_extra_not_installed_the_example_names_the_extra(tmp_path):
    """With the `acados` extra not installed, the example names the extra: given an environment
    without `casadi`, when `python -m nexus_uav.examples acados_nmpc` runs, then it exits non-zero with a
    message that names `nexus-uav[acados]`.
    """
    run = _run_example(tmp_path)

    assert (run.returncode != 0, "nexus-uav[acados]" in run.stdout + run.stderr) == (True, True)


def test_build_acados_loop_passes_declared_rotor_list_and_hover_spin(tmp_path, monkeypatch, warp_cpu):
    """``build_acados_loop`` hands ``AcadosNMPCController`` the declared ``Rotor`` list and sets hover velocities."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import numpy as np

    import nexus_uav.examples.controllers.acados_nmpc.controller as ctrl_mod
    from nexus_uav._src.build.assembly import build_scenario
    from nexus_uav._src.core.interfaces import Component
    from nexus_uav._src.physics.vehicle import VehicleUsd
    from nexus_uav._src.scene.world import GRAVITY
    from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, Rotor, rotor_of
    from nexus_uav.examples.controllers.acados_nmpc.assembly import build_acados_loop
    from tests.vehicle import quad

    captured: dict = {}

    class _StubController(Component):
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def stages(self):
            return []

    monkeypatch.setattr(ctrl_mod, "AcadosNMPCController", _StubController)

    path = quad.author(tmp_path / "quad.usda", odd_ct=2 * quad.LIFT_CT)
    cfg = build_scenario()
    cfg["physics"]["force_cpu"] = True
    loop = build_acados_loop(cfg, vehicle_usd=VehicleUsd({"usd_path": str(path)}), max_steps=1)
    try:
        state = loop.physics.reset()
        jqd = state.joint_qd.numpy()
        mass = float(loop.physics.model.body_mass.numpy().sum())
        declared = captured["rotors"]
        assert isinstance(declared, list)
        assert len(declared) == 4
        assert all(isinstance(r, Rotor) for r in declared)
        for rotor in declared:
            dof, _coord, _body, _base = rotor_of(loop.physics.model, rotor.body)
            expected = float(np.sqrt(mass * GRAVITY / len(declared) / rotor.propeller["ct"]) / RPM_PER_RADS)
            assert jqd[dof] == pytest.approx(expected, rel=1e-5)
    finally:
        loop.close()
