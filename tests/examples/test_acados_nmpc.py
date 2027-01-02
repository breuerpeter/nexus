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


@pytest.mark.usefixtures("warp_cpu")
def test_acados_nmpc_controller_rebinds_across_runs_and_records_receipt_config(tmp_path, monkeypatch):
    """Reusing one ``AcadosNMPCController`` rebuilds plant/solver state, re-applies pre-spin, and records tunables."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import numpy as np

    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.schema import ReferenceTrajectory
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav._src.vehicle.rotors import single_controller_rotors, vehicle_rotors
    from nexus_uav.examples.controllers.acados_nmpc.controller import AcadosNMPCController
    from tests.vehicle import quad

    class _NullRefGuidance(Component):
        role = "guidance"
        name = "null_ref"

        def __init__(self) -> None:
            self.setpoint = Signal("setpoint", ReferenceTrajectory)

        def stages(self) -> list[Stage]:
            return [Stage("guide", "host", lambda _t: self.setpoint.write(None), writes=(self.setpoint,))]

    built_solvers: list[dict] = []

    def _stub_solver(self, **kwargs):
        solver = {"call": len(built_solvers), **kwargs}
        built_solvers.append(solver)
        return solver

    monkeypatch.setattr(AcadosNMPCController, "_build_solver", _stub_solver)

    q1 = str(quad.author(tmp_path / "acados_q1.usda"))
    q2 = str(quad.author(tmp_path / "acados_q2.usda", odd_ct=2 * quad.LIFT_CT))
    ctrl = AcadosNMPCController(horizon=16, tf=0.8, pre_spin_hover=True)
    orig_setpoint = ctrl.setpoint
    orig_estimate = ctrl.estimate

    with nx.Sim(
        q1,
        scene="empty",
        components=[GroundTruthEstimator(), _NullRefGuidance(), ctrl],
        device="cpu",
        log=False,
    ) as sim1:
        assert ctrl.setpoint is orig_setpoint and ctrl.estimate is orig_estimate
        sim1.start()
        kf1 = ctrl.kf.copy()
        solver1 = ctrl._solver
        controls1 = ctrl.controls
        rotors1 = single_controller_rotors(sim1._orch.physics.vehicle_usd.stage_source(), consumer="test")
        dofs1 = vehicle_rotors(sim1._orch.physics.model, [r.joint for r in rotors1])[0][0]
        assert float(np.abs(sim1._orch.physics.state0.joint_qd.numpy()[dofs1]).min()) > 10.0
        ctrl._step = 11
        ctrl._first = False
        ctrl.track_err.append(0.42)
        ctrl.solve_time_total = 0.25

    with nx.Sim(
        q2,
        scene="empty",
        components=[GroundTruthEstimator(), _NullRefGuidance(), ctrl],
        device="cpu",
        log=False,
    ) as sim2:
        assert ctrl.setpoint is orig_setpoint and ctrl.estimate is orig_estimate and ctrl.controls is controls1
        assert ctrl._solver is not solver1
        assert len(built_solvers) == 2
        assert not np.allclose(ctrl.kf, kf1)
        assert ctrl._step == 0 and ctrl._first is True
        assert ctrl.track_err == [] and ctrl.solve_time_total == 0.0
        sim2.start()
        rotors2 = single_controller_rotors(sim2._orch.physics.vehicle_usd.stage_source(), consumer="test")
        dofs2 = vehicle_rotors(sim2._orch.physics.model, [r.joint for r in rotors2])[0][0]
        assert float(np.abs(sim2._orch.physics.state0.joint_qd.numpy()[dofs2]).min()) > 10.0

    ctrl_a = AcadosNMPCController(horizon=16, tf=0.8)
    ctrl_b = AcadosNMPCController(horizon=24, tf=1.2)
    with nx.Sim(
        q1,
        scene="empty",
        components=[GroundTruthEstimator(), _NullRefGuidance(), ctrl_a],
        device="cpu",
        log=False,
    ) as sim_a:
        decl_a = sim_a._orch.settings["declarations"]
    with nx.Sim(
        q1,
        scene="empty",
        components=[GroundTruthEstimator(), _NullRefGuidance(), ctrl_b],
        device="cpu",
        log=False,
    ) as sim_b:
        decl_b = sim_b._orch.settings["declarations"]

    assert decl_a != decl_b
    nmpc_a = next(d for d in decl_a if d.get("schema") == "python:controller")
    nmpc_b = next(d for d in decl_b if d.get("schema") == "python:controller")
    assert nmpc_a["values"]["horizon"] == 16 and nmpc_a["values"]["tf"] == pytest.approx(0.8)
    assert nmpc_b["values"]["horizon"] == 24 and nmpc_b["values"]["tf"] == pytest.approx(1.2)


def test_acados_nmpc_honors_explicit_drag_overrides_and_rejects_partial_plant(tmp_path, monkeypatch):
    """``AcadosNMPCController`` honors explicit drag overrides across ``bind()`` and rejects partial plant args."""
    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.schema import ReferenceTrajectory
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav.examples.controllers.acados_nmpc.controller import AcadosNMPCController

    # 1) Partial structural plant parameters fail loudly at construction.
    with pytest.raises(ValueError, match="partial explicit plant parameters"):
        AcadosNMPCController(mass=2.0)

    # 2) Explicit linear_drag / drag_area overrides survive bind(ctx) over Universal Scene Description (USD) drag.
    seen_drag: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

    def _fake_build_solver(self, *, linear_drag, drag_area, **_kwargs):
        seen_drag.append((tuple(linear_drag), tuple(drag_area)))
        return object()

    monkeypatch.setattr(AcadosNMPCController, "_build_solver", _fake_build_solver)

    class _NullRefGuidance(Component):
        role = "guidance"

        def __init__(self) -> None:
            self.setpoint = Signal("setpoint", ReferenceTrajectory)

        def stages(self) -> list[Stage]:
            return [Stage("guidance", "host", lambda _t: None, writes=(self.setpoint,))]

    ctrl = AcadosNMPCController(linear_drag=(0.1, 0.0, 0.0), drag_area=(0.02, 0.03, 0.04))
    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), _NullRefGuidance(), ctrl],
        device="cpu",
        log=False,
        run_dir=tmp_path / "run_acados_drag_override",
    ):
        assert seen_drag == [((0.1, 0.0, 0.0), (0.02, 0.03, 0.04))]
        assert ctrl.receipt_config()["linear_drag"] == [0.1, 0.0, 0.0]
        assert ctrl.receipt_config()["drag_area"] == [0.02, 0.03, 0.04]
