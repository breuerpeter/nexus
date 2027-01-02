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
from nexus_uav._src.sim2real.calibrate import _rollout_loss
from nexus_uav.sim2real import (
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    CalibrationBounds,
    CalibrationConfig,
    CalibrationParams,
    HorizonMetrics,
    InstantaneousAeroDataset,
    RolloutEvaluation,
    ScorerConfig,
    analytical_body_force,
    build_calibration_layer_usda,
    extract_instantaneous_samples,
    fit_analytical_parameters,
    load_ulog,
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


def test_rollout_loss_is_order_independent_and_honors_all_requested_horizons() -> None:
    """``_rollout_loss`` weights every requested horizon cleanly and is invariant to horizon ordering."""
    hm_01 = HorizonMetrics(0.1, 0.01, 0.02, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 0.1, 0.2, None, None)
    hm_02 = HorizonMetrics(0.2, 0.02, 0.04, 0.2, 0.3, 0.8, 1.1, 2.0, 2.5, 0.2, 0.3, None, None)
    hm_04 = HorizonMetrics(0.4, 0.05, 0.08, 0.5, 0.7, 1.4, 1.9, 4.0, 5.0, 0.3, 0.4, None, None)
    hm_04_worse = HorizonMetrics(0.4, 0.05, 0.08, 1.5, 1.7, 2.4, 2.9, 4.0, 5.0, 0.3, 0.4, None, None)

    def _ev(hms: tuple[HorizonMetrics, ...]) -> RolloutEvaluation:
        return RolloutEvaluation("cand", "quad", "nominal", True, 4, 2, 2, 0.005, 2, hms, (), (), 0, 0)

    cfg = CalibrationConfig()
    # Order independence: (0.2, 0.4) compared to (0.4, 0.2) produce bit-for-bit same loss.
    assert _rollout_loss(_ev((hm_02, hm_04)), cfg) == _rollout_loss(_ev((hm_04, hm_02)), cfg)
    # Arbitrary horizon 0.4 s contributes meaningfully alongside 0.1 s.
    assert _rollout_loss(_ev((hm_01, hm_04_worse)), cfg) > _rollout_loss(_ev((hm_01, hm_04)), cfg)

    # Explicit horizon_weights work and reject missing horizons or empty horizon lists.
    cfg_w = CalibrationConfig(horizon_weights={0.1: 1.0, 0.4: 3.0})
    assert _rollout_loss(_ev((hm_01, hm_04)), cfg_w) > 0.0
    with pytest.raises(ValueError, match="missing a weight"):
        _rollout_loss(_ev((hm_01, hm_02)), cfg_w)
    with pytest.raises(ValueError, match="no horizons"):
        _rollout_loss(_ev(()), cfg)


@pytest.mark.usefixtures("warp_cpu")
def test_analytical_body_force_per_hub_yaw_velocity_matches_propeller(tmp_path: Path) -> None:
    """``analytical_body_force`` captures per-hub velocity ``omega x r_hub`` for a level quad yawing in place."""
    quad_path = quad.author(tmp_path / "quad_yaw.usda", diagonal=True)
    spec = load_vehicle_spec(quad_path)
    params = CalibrationParams(
        drag_area_xy=0.0,
        drag_area_z=0.0,
        linear_drag_z=0.0,
        aero_hforce=0.0005,
        translational_lift=0.001,
        axial_inflow=0.0,
        aero_h=0.0,
    )
    layer_path = tmp_path / "tl_only.usda"
    layer_path.write_text(build_calibration_layer_usda(params, spec), encoding="utf-8")
    dt = 0.005
    steps = 10
    cmd = np.full((1, steps, 4), 0.7, dtype=np.float32)
    q_level = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.0, 0.0, 0.0)).astype(np.float32)
    rpm0 = steady_state_rpm_from_command(cmd[0, 0], spec.nominal_bus_voltage_v, spec)
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 15.0]], dtype=np.float32),
        orientation=q_level[None, :],
        linear_velocity=np.zeros((1, 3), dtype=np.float32),
        angular_velocity=np.array([[0.0, 0.0, -3.0]], dtype=np.float32),  # +3 rad/s yaw in Forward Right Down (FRD)
        rotor_speeds=(rpm0 / RPM_PER_RAD_S)[None, :].astype(np.float32),
    )
    res = nx.rollout_open_loop(
        quad_path,
        init,
        cmd,
        dt=dt,
        substeps=2,
        scene=sv.SCENE,
        device="cpu",
        layer=layer_path,
        bus_voltage=spec.nominal_bus_voltage_v,
    )
    # Build instantaneous sample directly at step 0 with v_com = 0 and omega_z = 3 rad/s.
    omega_rot = np.asarray(res.rotor_speeds[0, :1], dtype=np.float64)
    rpm_rot = omega_rot * RPM_PER_RAD_S
    per_static = np.asarray(spec.per_rotor_ct0, dtype=np.float64)[None, :] * (rpm_rot**2)
    r_hub = np.asarray([r.position_frd_m for r in spec.rotors], dtype=np.float64)
    t_hat = np.asarray([r.thrust_dir_frd for r in spec.rotors], dtype=np.float64)
    ds_hub = InstantaneousAeroDataset(
        log_name="yaw_in_place",
        mass_kg=spec.base_mass_kg,
        rho_kg_m3=RHO_STD_KG_M3,
        v_body_frd=np.zeros((1, 3), dtype=np.float64),
        omega_sum_rad_s=np.sum(np.abs(omega_rot), axis=-1),
        specific_force_frd=np.asarray(res.specific_force[0, :1], dtype=np.float64),
        static_thrust_n=np.sum(per_static, axis=-1),
        rotor_count=4,
        omega_body_frd=np.array([[0.0, 0.0, 3.0]], dtype=np.float64),
        rotor_omega_rad_s=np.abs(omega_rot),
        rotor_hub_rel_com_frd_m=r_hub,
        rotor_thrust_dir_frd=t_hat,
        per_rotor_static_thrust_n=per_static,
    )
    f_per_hub = analytical_body_force(ds_hub, params)[0]
    f_no_tl = analytical_body_force(ds_hub, CalibrationParams())[0]
    # Per-hub tangential speed |omega_z * r_hub| = 3 * sqrt(0.2^2 + 0.2^2) ~ 0.8485 m/s adds real upward thrust (-Fz).
    assert -(f_per_hub[2] - f_no_tl[2]) > 0.5
    # Matches the actual Newton Propeller rollout specific force closely.
    f_sim_z = float(res.specific_force[0, 0, 2]) * spec.base_mass_kg
    assert f_per_hub[2] == pytest.approx(f_sim_z, abs=0.15)


@pytest.mark.usefixtures("warp_cpu")
def test_held_fixed_params_disjoint_path_vs_memory_and_component_factory_forwarding(tmp_path: Path) -> None:
    """Held-fixed authored Universal Scene Description (USD) params round-trip unchanged, split validation rejects path-and-memory overlap, and component factories forward cleanly."""
    veh_path = author_nested_multirotor(
        tmp_path / "authored_fixed.usda",
        cant_deg=0.0,
        linear_drag=(0.12, 0.12, 0.9),
        drag_area=(0.03, 0.03, 0.18),
        aero_h=(0.001, 0.003, 0.001, 0.003),
        aero_hforce=0.0005,
        translational_lift=0.0007,
        axial_inflow=0.0008,
    )
    spec = load_vehicle_spec(veh_path)

    dt = 0.005
    steps = 80
    cmd = np.full((1, steps, 4), 0.65, dtype=np.float32)
    q0 = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.0, -0.1, 0.0)).astype(np.float32)
    rpm0 = steady_state_rpm_from_command(cmd[0, 0], spec.nominal_bus_voltage_v, spec)
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 15.0]], dtype=np.float32),
        orientation=q0[None, :],
        linear_velocity=np.array([[5.0, 0.0, -1.0]], dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
        rotor_speeds=(rpm0 / RPM_PER_RAD_S)[None, :].astype(np.float32),
    )
    truth = nx.rollout_open_loop(
        veh_path, init, cmd, dt=dt, substeps=2, scene=sv.SCENE, device="cpu", bus_voltage=spec.nominal_bus_voltage_v
    )
    ulog_path = serialize_rollout_to_ulog(tmp_path / "train.ulg", truth, cmd, spec=spec, include_hover_prefix=True)

    # Reject the same ULog passed once by path in train and once as an in-memory ULog (without file_name) in held_out.
    u_mem = load_ulog(ulog_path)
    u_mem.file_name = "<in-memory>"
    with pytest.raises(ValueError, match="both train_ulogs and held_out_ulogs"):
        fit_analytical_parameters([ulog_path], vehicle=veh_path, held_out_ulogs=[u_mem], spec=spec, scene=sv.SCENE)

    # Reject a plain non-empty component sequence; run a callable factory during before, fit, and after.
    seen_runs = [0]

    class _CountForce(nx.Component):
        role = "force"
        name = "count_force"

        def bind(self, _ctx) -> None:
            seen_runs[0] += 1

        def stages(self):
            return [nx.Stage("noop", "host", lambda _tick: None)]

    cfg_fixed = CalibrationConfig(
        scorer=ScorerConfig(dt_s=dt, substeps=2, horizons_s=(0.1, 0.25), stride_s=0.1, max_windows=2, device="cpu"),
        optimize_translational_lift=False,
        optimize_axial_inflow=False,
        optimize_aero_h=False,
        maxfev=2,
    )
    with pytest.raises(ValueError, match="zero-argument factory"):
        fit_analytical_parameters(
            [ulog_path],
            vehicle=veh_path,
            spec=spec,
            scene=sv.SCENE,
            config=cfg_fixed,
            components=[_CountForce()],
        )

    res = fit_analytical_parameters(
        [ulog_path],
        vehicle=veh_path,
        spec=spec,
        scene=sv.SCENE,
        config=cfg_fixed,
        components=lambda: [_CountForce()],
    )
    # Invoked for train_before, >= 1 optimizer eval, and train_after.
    assert seen_runs[0] >= 3

    # Held-fixed authored USD params (including heterogeneous per-rotor aeroH and linearDrag XY) round-trip unchanged.
    assert res.params.translational_lift == pytest.approx(0.0007, rel=1e-6)
    assert res.params.axial_inflow == pytest.approx(0.0008, rel=1e-6)
    assert res.params.linear_drag_xy == pytest.approx(0.12, rel=1e-6)
    assert "translational_lift" not in res.active_params
    assert "axial_inflow" not in res.active_params
    assert "aero_h" not in res.active_params

    out_layer = tmp_path / "fixed_roundtrip.usda"
    out_layer.write_text(
        build_calibration_layer_usda(res.params, spec, active_params=res.active_params),
        encoding="utf-8",
    )
    reloaded = load_vehicle_spec(veh_path, layer=out_layer)
    assert reloaded.linear_drag_n_s_m[0] == pytest.approx(0.12, rel=1e-5)
    assert reloaded.linear_drag_n_s_m[1] == pytest.approx(0.12, rel=1e-5)
    assert reloaded.translational_lift_kg_rad == pytest.approx(0.0007, rel=1e-5)
    assert reloaded.axial_inflow_kg_rad == pytest.approx(0.0008, rel=1e-5)
    np.testing.assert_allclose([r.aero_h for r in reloaded.rotors], [0.001, 0.003, 0.001, 0.003], rtol=1e-5)


def test_warm_start_couples_3d_canted_forces_preserves_asymmetric_xy_drag_and_checks_pyulog_first(
    tmp_path: Path,
) -> None:
    """Warm start couples 3D canted rotor projections, respects per-axis fixed XY drag, and command-line handlers check ``pyulog`` before resolving vehicles."""
    rng = np.random.default_rng(19)
    n = 300
    v_body = np.column_stack(
        [
            rng.uniform(-10.0, 10.0, size=n),
            rng.uniform(-10.0, 10.0, size=n),
            rng.uniform(-4.0, 4.0, size=n),
        ]
    )
    omega_rot = rng.uniform(250.0, 450.0, size=(n, 4))
    static_j = 1.2e-6 * ((omega_rot * RPM_PER_RAD_S) ** 2)
    # Four rotors canted 15 degrees in the XZ plane so axial inflow projects strongly onto horizontal X force.
    tilt = np.radians(15.0)
    t_hat = np.tile(np.array([np.sin(tilt), 0.0, -np.cos(tilt)], dtype=np.float64), (4, 1))
    r_hub = np.array([[0.25, 0.25, 0.0], [-0.25, 0.25, 0.0], [-0.25, -0.25, 0.0], [0.25, -0.25, 0.0]])
    mass = 2.0
    rho = RHO_STD_KG_M3
    fixed_ax = 0.0015
    dx_auth, dy_auth = 0.4, 0.0
    truth = CalibrationParams(
        drag_area_xy=0.05,
        drag_area_z=0.16,
        linear_drag_z=0.65,
        aero_hforce=0.0009,
        translational_lift=0.0005,
        axial_inflow=fixed_ax,
        aero_h=0.0,
    )
    # Compute exact 3D force with asymmetric linear drag (0.4, 0.0) and canted rotor projections.
    dummy = InstantaneousAeroDataset(
        log_name="canted_asym",
        mass_kg=mass,
        rho_kg_m3=rho,
        v_body_frd=v_body,
        omega_sum_rad_s=np.sum(omega_rot, axis=-1),
        specific_force_frd=np.zeros((n, 3)),
        static_thrust_n=np.sum(static_j * np.cos(tilt), axis=-1),
        rotor_count=4,
        omega_body_frd=np.zeros((n, 3)),
        rotor_omega_rad_s=omega_rot,
        rotor_hub_rel_com_frd_m=r_hub,
        rotor_thrust_dir_frd=t_hat,
        per_rotor_static_thrust_n=static_j,
        authored_per_rotor_ax=np.full(4, fixed_ax),
        authored_linear_drag_xy=(dx_auth, dy_auth),
    )
    f_sym = analytical_body_force(dummy, truth)
    f_true = f_sym.copy()
    f_true[:, 0] -= dx_auth * v_body[:, 0]
    f_true[:, 1] -= dy_auth * v_body[:, 1]
    ds = InstantaneousAeroDataset(
        log_name="canted_asym",
        mass_kg=mass,
        rho_kg_m3=rho,
        v_body_frd=v_body,
        omega_sum_rad_s=np.sum(omega_rot, axis=-1),
        specific_force_frd=f_true / mass,
        static_thrust_n=np.sum(static_j * np.cos(tilt), axis=-1),
        rotor_count=4,
        omega_body_frd=np.zeros((n, 3)),
        rotor_omega_rad_s=omega_rot,
        rotor_hub_rel_com_frd_m=r_hub,
        rotor_thrust_dir_frd=t_hat,
        per_rotor_static_thrust_n=static_j,
        authored_per_rotor_ax=np.full(4, fixed_ax),
        authored_linear_drag_xy=(dx_auth, dy_auth),
    )
    rec = warm_start_analytical_params([ds], optimize_axial_inflow=False, linear_drag_xy=None)
    assert rec.drag_area_xy == pytest.approx(truth.drag_area_xy, abs=1e-4)
    assert rec.aero_hforce == pytest.approx(truth.aero_hforce, abs=1e-5)
    assert rec.drag_area_z == pytest.approx(truth.drag_area_z, abs=1e-4)
    assert rec.linear_drag_z == pytest.approx(truth.linear_drag_z, abs=1e-3)
    assert rec.translational_lift == pytest.approx(truth.translational_lift, abs=1e-5)
    assert rec.axial_inflow == pytest.approx(fixed_ax, abs=1e-6)

    # Score and calibrate subcommands check pyulog before resolving or fetching an uncached vehicle.
    dummy_log = tmp_path / "dummy.ulg"
    dummy_log.write_bytes(b"ULog")
    for argv in (
        ["sim2real", "score", str(dummy_log), "--vehicle", "no_such_remote_vehicle"],
        ["sim2real", "calibrate", "--vehicle", "no_such_remote_vehicle", "--train", str(dummy_log)],
    ):
        probe = f"import sys\nsys.modules['pyulog'] = None\nfrom nexus_uav._src.cli.main import main\nmain({argv!r})\n"
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        assert proc.returncode != 0
        assert "Traceback" not in proc.stderr
        assert "nexus-uav[sim2real]" in proc.stderr

    # Passing --batch-size 0 exits cleanly via ValueError instead of ZeroDivisionError.
    quad_path = quad.author(tmp_path / "cli_quad.usda", diagonal=True)
    proc_bs0 = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_uav._src.cli.main",
            "sim2real",
            "score",
            str(dummy_log),
            "--vehicle",
            str(quad_path),
            "--batch-size",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bs0.returncode != 0
    assert "ZeroDivisionError" not in proc_bs0.stderr
    assert "batch_size" in proc_bs0.stderr

    # Score with --rrd checks optional Rerun dependency up front before resolving or fetching vehicles.
    rrd_argv = [
        "sim2real",
        "score",
        str(dummy_log),
        "--vehicle",
        "no_such_remote_vehicle",
        "--rrd",
        str(tmp_path / "o.rrd"),
    ]
    rrd_probe = (
        f"import sys\nsys.modules['rerun'] = None\nfrom nexus_uav._src.cli.main import main\nmain({rrd_argv!r})\n"
    )
    proc_rrd = subprocess.run([sys.executable, "-c", rrd_probe], capture_output=True, text=True, check=False)
    assert proc_rrd.returncode != 0
    assert "Traceback" not in proc_rrd.stderr
    assert "nexus-uav[rerun]" in proc_rrd.stderr
