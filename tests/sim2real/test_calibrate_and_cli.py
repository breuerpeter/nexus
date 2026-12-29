"""CPU unit and integration tests for bounded analytical calibration and the ``nexus sim2real`` command-line tool."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import nexus_uav as nx
from nexus_uav._src.cli import main as cli_main
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav.sim2real import (
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    CalibrationBounds,
    CalibrationConfig,
    CalibrationParams,
    InstantaneousAeroDataset,
    ScorerConfig,
    analytical_body_force,
    build_calibration_layer_usda,
    extract_instantaneous_samples,
    fit_analytical_parameters,
    load_vehicle_spec,
    quat_ned_wxyz_to_nwu_xyzw,
    steady_state_rpm_from_command,
    warm_start_analytical_params,
)
from tests.sim2real._ulog_helpers import (
    author_nested_multirotor,
    rpy_to_ned_quat_wxyz,
    serialize_rollout_to_ulog,
)
from tests.usd import sensor_vehicle as sv
from tests.vehicle import quad


def test_calibration_params_bounds_validation_and_usda_roundtrip(tmp_path: Path) -> None:
    """``CalibrationParams`` and ``CalibrationBounds`` check inputs and round-trip through ``.usda``."""
    with pytest.raises(ValueError, match="drag_area_xy"):
        CalibrationParams(drag_area_xy=-0.01)
    with pytest.raises(ValueError, match="translational_lift"):
        CalibrationParams(translational_lift=float("nan"))
    with pytest.raises(ValueError, match="bounds"):
        CalibrationBounds(axial_inflow=(0.02, 0.01))

    nested_path = author_nested_multirotor(tmp_path / "nested.usda")
    nested_spec = load_vehicle_spec(nested_path)
    read_params = CalibrationParams.from_vehicle_spec(nested_spec)
    assert read_params.drag_area_xy == pytest.approx(0.03)
    assert read_params.drag_area_z == pytest.approx(0.18)
    assert read_params.linear_drag_z == pytest.approx(1.2)
    assert read_params.aero_h == pytest.approx(0.002)
    assert read_params.aero_hforce == pytest.approx(0.0009)
    assert read_params.translational_lift == pytest.approx(0.0004)
    assert read_params.axial_inflow == pytest.approx(0.0006)

    new_params = CalibrationParams(
        drag_area_xy=0.06,
        drag_area_z=0.22,
        linear_drag_z=0.85,
        aero_hforce=0.0014,
        translational_lift=0.0007,
        axial_inflow=0.0009,
        aero_h=0.001,
    )
    for label, veh_path in (("flat", quad.author(tmp_path / "flat.usda")), ("nested", nested_path)):
        spec = load_vehicle_spec(veh_path)
        layer_path = tmp_path / f"{label}_cal.usda"
        layer_path.write_text(build_calibration_layer_usda(new_params, spec), encoding="utf-8")
        reloaded = load_vehicle_spec(veh_path, layer=layer_path)
        np.testing.assert_allclose(reloaded.drag_area_m2, (0.06, 0.06, 0.22), atol=1e-5)
        np.testing.assert_allclose(reloaded.linear_drag_n_s_m, (0.0, 0.0, 0.85), atol=1e-5)
        assert reloaded.aero_hforce_kg_rad == pytest.approx(0.0014, rel=1e-5)
        assert reloaded.translational_lift_kg_rad == pytest.approx(0.0007, rel=1e-5)
        assert reloaded.axial_inflow_kg_rad == pytest.approx(0.0009, rel=1e-5)
        assert reloaded.aero_h_kg_m == pytest.approx(0.001, rel=1e-5)
        # Base vehicle mass and static ct remain untouched on a standard-density calibration overlay.
        assert reloaded.base_mass_kg == pytest.approx(spec.base_mass_kg, abs=1e-5)
        assert reloaded.ct0 == pytest.approx(spec.ct0, rel=1e-5)


def test_warm_start_recovers_all_six_analytical_parameters_and_checks_missing_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Convex Stage-1 least squares recovers drag, H-force, translational lift, and axial inflow accurately."""
    rng = np.random.default_rng(7)
    n = 400
    v_body = np.column_stack(
        [
            rng.uniform(-12.0, 12.0, size=n),
            rng.uniform(-10.0, 10.0, size=n),
            rng.uniform(-5.0, 5.0, size=n),
        ]
    )
    omega_sum = rng.uniform(900.0, 1800.0, size=n)
    static_thrust = rng.uniform(12.0, 35.0, size=n)
    mass = 1.5
    rho = 1.15

    truth = CalibrationParams(
        drag_area_xy=0.055,
        drag_area_z=0.19,
        linear_drag_z=0.75,
        aero_hforce=0.0012,
        translational_lift=0.0006,
        axial_inflow=0.0008,
        aero_h=0.0,
    )
    dummy = InstantaneousAeroDataset(
        log_name="synth",
        mass_kg=mass,
        rho_kg_m3=rho,
        v_body_frd=v_body,
        omega_sum_rad_s=omega_sum,
        specific_force_frd=np.zeros((n, 3)),
        static_thrust_n=static_thrust,
        rotor_count=4,
    )
    sf_true = analytical_body_force(dummy, truth) / mass
    ds = InstantaneousAeroDataset(
        log_name="synth",
        mass_kg=mass,
        rho_kg_m3=rho,
        v_body_frd=v_body,
        omega_sum_rad_s=omega_sum,
        specific_force_frd=sf_true,
        static_thrust_n=static_thrust,
        rotor_count=4,
    )
    recovered = warm_start_analytical_params([ds])
    assert recovered.drag_area_xy == pytest.approx(truth.drag_area_xy, abs=1e-4)
    assert recovered.drag_area_z == pytest.approx(truth.drag_area_z, abs=1e-4)
    assert recovered.linear_drag_z == pytest.approx(truth.linear_drag_z, abs=1e-3)
    assert recovered.aero_hforce == pytest.approx(truth.aero_hforce, abs=1e-5)
    assert recovered.translational_lift == pytest.approx(truth.translational_lift, abs=1e-5)
    assert recovered.axial_inflow == pytest.approx(truth.axial_inflow, abs=1e-5)

    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    with pytest.raises(MissingExtraError, match=r"nexus-uav\[sim2real\]"):
        warm_start_analytical_params([ds])


@pytest.mark.usefixtures("warp_cpu")
def test_analytical_calibration_reduces_train_and_held_out_error_and_runs_cli(tmp_path: Path) -> None:
    """End-to-end calibration improves rollout loss on train and held-out flights, and command-line subcommands run cleanly."""
    quad_path = quad.author(tmp_path / "quad.usda", diagonal=True)
    spec = load_vehicle_spec(quad_path)
    true_params = CalibrationParams(
        drag_area_xy=0.06,
        drag_area_z=0.18,
        linear_drag_z=0.45,
        aero_hforce=0.0001,
        translational_lift=0.0003,
        axial_inflow=0.0004,
    )
    layer_text = build_calibration_layer_usda(true_params, spec, rho_kg_m3=RHO_STD_KG_M3)

    def _make_flight(name: str, v0_nwu: tuple[float, float, float], pitch: float, throttle: float) -> Path:
        dt = 0.005
        steps = 120  # 0.6 s
        # Apply small front/rear and left/right differential throttle to counter rotor H-force pitching/rolling torque.
        dp = 0.0012 * v0_nwu[0]
        dr = 0.0012 * (-v0_nwu[1])
        base = np.array(
            [
                throttle - dp - dr,
                throttle + dp + dr,
                throttle - dp + dr,
                throttle + dp - dr,
            ],
            dtype=np.float32,
        )
        cmd = np.broadcast_to(base, (1, steps, 4)).copy()
        q0 = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.05, pitch, 0.0)).astype(np.float32)
        rpm0 = steady_state_rpm_from_command(cmd[0, 0], spec.nominal_bus_voltage_v, spec)
        init = nx.RolloutState(
            position=np.array([[0.0, 0.0, 20.0]], dtype=np.float32),
            orientation=q0[None, :],
            linear_velocity=np.array([v0_nwu], dtype=np.float32),
            angular_velocity=np.zeros((1, 3), dtype=np.float32),
            rotor_speeds=(rpm0 / RPM_PER_RAD_S)[None, :].astype(np.float32),
        )
        with tempfile.NamedTemporaryFile("w", suffix=".usda", encoding="utf-8", delete=False) as tf:
            tf.write(layer_text)
            lp = Path(tf.name)
        try:
            truth = nx.rollout_open_loop(
                quad_path,
                init,
                cmd,
                dt=dt,
                substeps=2,
                scene=sv.SCENE,
                device="cpu",
                layer=lp,
                bus_voltage=spec.nominal_bus_voltage_v,
            )
        finally:
            lp.unlink()
        return serialize_rollout_to_ulog(
            tmp_path / name,
            truth,
            cmd,
            spec=spec,
            include_hover_prefix=True,
        )

    train_a = _make_flight("train_a.ulg", (10.0, 2.0, -2.5), -0.20, 0.80)
    train_b = _make_flight("train_b.ulg", (-6.0, 8.0, 2.5), 0.15, 0.60)
    held_c = _make_flight("held_c.ulg", (8.0, -5.0, -1.8), -0.15, 0.72)

    # Verify analytical_body_force matches the rollout-extracted instantaneous dataset far better than zero aero.
    inst_a = extract_instantaneous_samples(train_a, spec=spec)
    sf_zero = analytical_body_force(inst_a, CalibrationParams()) / inst_a.mass_kg
    sf_pred = analytical_body_force(inst_a, true_params) / inst_a.mass_kg
    sf_err_zero = float(np.sqrt(np.mean(np.sum((sf_zero - inst_a.specific_force_frd) ** 2, axis=-1))))
    sf_err = float(np.sqrt(np.mean(np.sum((sf_pred - inst_a.specific_force_frd) ** 2, axis=-1))))
    assert sf_err < 0.15 * sf_err_zero and sf_err < 0.6

    # Reject duplicate / overlapping train and held-out splits.
    with pytest.raises(ValueError, match="both train_ulogs and held_out_ulogs"):
        fit_analytical_parameters([train_a], vehicle=quad_path, held_out_ulogs=[train_a], scene=sv.SCENE)

    cfg = CalibrationConfig(
        scorer=ScorerConfig(
            dt_s=0.005, substeps=2, horizons_s=(0.1, 0.25, 0.5), stride_s=0.2, max_windows=4, device="cpu"
        ),
        maxfev=8,
    )
    res = fit_analytical_parameters(
        [train_a, train_b],
        vehicle=quad_path,
        held_out_ulogs=[held_c],
        spec=spec,
        scene=sv.SCENE,
        config=cfg,
    )
    assert res.fitted_train_loss < 0.25 * res.baseline_train_loss
    held_key = next(iter(res.held_out_before))
    assert (
        res.held_out_after[held_key].horizons[-1].velocity_rmse_m_s
        < 0.25 * res.held_out_before[held_key].horizons[-1].velocity_rmse_m_s
    )

    # Command-line tool end-to-end: `nexus sim2real score` and `nexus sim2real calibrate`.
    score_json = tmp_path / "cli_score.json"
    score_md = tmp_path / "cli_score.md"
    cli_main(
        [
            "sim2real",
            "score",
            str(held_c),
            "--vehicle",
            str(quad_path),
            "--scene",
            str(sv.SCENE),
            "--horizons",
            "0.1,0.25,0.5",
            "--stride",
            "0.2",
            "--max-windows",
            "2",
            "--bus-voltage",
            "nominal",
            "--json-out",
            str(score_json),
            "--markdown-out",
            str(score_md),
        ]
    )
    assert score_json.is_file() and score_md.is_file()
    assert json.loads(score_json.read_text(encoding="utf-8"))["aggregates"]["all_scored"]["flight_count"] == 1

    cal_layer = tmp_path / "cli_cal.usda"
    cal_json = tmp_path / "cli_cal.json"
    cli_main(
        [
            "sim2real",
            "calibrate",
            "--vehicle",
            str(quad_path),
            "--scene",
            str(sv.SCENE),
            "--train",
            str(train_a),
            str(train_b),
            "--held-out",
            str(held_c),
            "--horizons",
            "0.1,0.25,0.5",
            "--stride",
            "0.2",
            "--max-windows",
            "2",
            "--maxfev",
            "0",
            "--layer-out",
            str(cal_layer),
            "--json-out",
            str(cal_json),
        ]
    )
    assert cal_layer.is_file() and cal_json.is_file()
    reloaded_cli = load_vehicle_spec(quad_path, layer=cal_layer)
    assert reloaded_cli.drag_area_m2[0] > 0.01

    # Command-line help stays import-light without loading pyulog, scipy, newton, or warp.
    probe = (
        "import sys\n"
        "for m in ('pyulog', 'scipy', 'newton', 'warp'): sys.modules[m] = None\n"
        "from nexus_uav._src.cli.main import _build_parser\n"
        "p, _ = _build_parser()\n"
        "args = p.parse_args(['sim2real', 'score', 'a.ulg', '--vehicle', 'quad'])\n"
        "assert args.command == 'sim2real' and args.sim2real_command == 'score'\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)

    # Missing optional sim2real dependency and unknown catalog vehicle both exit cleanly without a traceback.
    missing_extra = (
        "import sys\n"
        "sys.modules['pyulog'] = None\n"
        "from nexus_uav._src.cli.main import main\n"
        f"main(['sim2real', 'score', {str(held_c)!r}, '--vehicle', {str(quad_path)!r}, '--scene', {str(sv.SCENE)!r}])\n"
    )
    proc_missing = subprocess.run([sys.executable, "-c", missing_extra], capture_output=True, text=True, check=False)
    assert proc_missing.returncode != 0
    assert "Traceback" not in proc_missing.stderr
    assert "nexus:" in proc_missing.stderr and "nexus-uav[sim2real]" in proc_missing.stderr

    proc_unknown = subprocess.run(
        [sys.executable, "-m", "nexus_uav._src.cli.main", "sim2real", "score", str(held_c), "--vehicle", "no_such_veh"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_unknown.returncode != 0
    assert "Traceback" not in proc_unknown.stderr
    assert "nexus:" in proc_unknown.stderr
