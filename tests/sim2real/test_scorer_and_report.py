"""CPU unit and integration tests for sim2real window slicing, open-loop scoring, and reporting."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

import nexus_uav as nx
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav.sim2real import (
    RPM_PER_RAD_S,
    ScorerConfig,
    body_com_offset_frd_m,
    build_benchmark_report,
    build_nuisance_layer_usda,
    evaluate_flight,
    extract_instantaneous_samples,
    flight_identifier,
    format_markdown_report,
    load_vehicle_spec,
    ned_to_nwu_vec,
    quat_geodesic_deg,
    quat_ned_wxyz_to_nwu_xyzw,
    quat_nwu_xyzw_to_ned_wxyz,
    quat_rotate_xyzw,
    score_windows,
    slice_flying_windows,
    split_flights,
    steady_state_rpm_from_command,
    velocity_at_com,
    write_comparison_rrd,
    write_json_report,
)
from tests.sim2real._ulog_helpers import (
    author_nested_multirotor,
    esc_topic_fields,
    rpy_to_ned_quat_wxyz,
    serialize_rollout_to_ulog,
    write_synthetic_ulog,
)
from tests.usd import sensor_vehicle as sv
from tests.vehicle import quad


def test_frame_transforms_velocity_com_and_stable_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """North East Down (NED) / North West Up (NWU) transforms round-trip and flight splits stay stable."""
    v_ned = np.array([[1.2, -3.4, -5.6], [-0.5, 2.0, 0.25]], dtype=np.float64)
    np.testing.assert_allclose(ned_to_nwu_vec(ned_to_nwu_vec(v_ned)), v_ned, atol=1e-12)

    q_east_nwu = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.0, 0.0, math.pi / 2.0))
    np.testing.assert_allclose(quat_rotate_xyzw(q_east_nwu, np.array([1.0, 0.0, 0.0])), [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(quat_rotate_xyzw(q_east_nwu, np.array([0.0, 0.0, 1.0])), [0.0, 0.0, -1.0], atol=1e-12)

    for angles in ((0.0, 0.0, 0.0), (0.35, -0.22, 1.4), (-0.5, 0.4, -2.1)):
        q_ned = rpy_to_ned_quat_wxyz(*angles)
        q_nwu = quat_ned_wxyz_to_nwu_xyzw(q_ned)
        q_back = quat_nwu_xyzw_to_ned_wxyz(q_nwu)
        assert abs(float(np.dot(q_ned, q_back))) == pytest.approx(1.0, abs=1e-12)
        assert float(quat_geodesic_deg(q_nwu, q_nwu)) == pytest.approx(0.0, abs=1e-6)

    # Center of Mass (CoM) lever-arm velocity shift: v_com = v_origin + omega x r_world.
    q_up = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.0, 0.0, 0.0))
    v_shifted = velocity_at_com(
        np.array([[0.0, 0.0, 0.0]]),
        q_up[None, :],
        np.array([[0.0, 0.0, 2.0]]),  # yaw rate +2 rad/s about world +Z
        (0.1, 0.0),  # +0.1 m forward (+X)
    )
    np.testing.assert_allclose(v_shifted[0], [0.0, 0.2, 0.0], atol=1e-12)

    # Relative/absolute path aliases map to one canonical ID and incremental additions preserve existing splits.
    sub = tmp_path / "logs"
    sub.mkdir()
    alias = sub / "flight.ulg"
    alias.write_bytes(b"ULog")
    monkeypatch.chdir(tmp_path)
    assert flight_identifier(Path("logs/flight.ulg")) == flight_identifier(alias)
    base_set = [tmp_path / f"f{i}.ulg" for i in range(10)]
    s_base = split_flights(base_set, held_out_fraction=0.25)
    s_more = split_flights([*base_set, tmp_path / "extra.ulg"], held_out_fraction=0.25)
    for fid, split in s_base.items():
        assert s_more[fid] == split


def test_nuisance_layer_composes_for_both_flat_and_nested_usd_hierarchies(tmp_path: Path) -> None:
    """``build_nuisance_layer_usda`` emits valid OpenUSD overlays for arbitrary prim hierarchies."""
    for name, veh_path in (
        ("flat", quad.author(tmp_path / "flat.usda")),
        ("nested", author_nested_multirotor(tmp_path / "nested.usda")),
    ):
        spec = load_vehicle_spec(veh_path)
        target_mass = spec.base_mass_kg + 0.35
        target_cg = (0.015, -0.01)
        target_rho = 1.08
        usda_text = build_nuisance_layer_usda(
            spec,
            total_mass_kg=target_mass,
            cg_offset_frd_m=target_cg,
            rho_kg_m3=target_rho,
        )
        layer_path = tmp_path / f"{name}_nuisance.usda"
        layer_path.write_text(usda_text, encoding="utf-8")

        reloaded = load_vehicle_spec(veh_path, layer=layer_path)
        assert reloaded.base_mass_kg == pytest.approx(target_mass, abs=1e-4)
        ratio = target_rho / 1.225
        assert reloaded.ct0 == pytest.approx(spec.ct0 * ratio, rel=1e-4)
        expected_com = body_com_offset_frd_m(spec, total_mass_kg=target_mass, cg_offset_frd_m=target_cg)
        assert expected_com is not None
        assert reloaded.base_com_frd_m[0] == pytest.approx(expected_com[0], abs=1e-4)
        assert reloaded.base_com_frd_m[1] == pytest.approx(expected_com[1], abs=1e-4)
        if name == "nested":
            assert reloaded.translational_lift_kg_rad == pytest.approx(spec.translational_lift_kg_rad * ratio, rel=1e-4)
            assert reloaded.axial_inflow_kg_rad == pytest.approx(spec.axial_inflow_kg_rad * ratio, rel=1e-4)


@pytest.mark.usefixtures("warp_cpu")
def test_end_to_end_scoring_nuisance_recovery_and_reporting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Open-loop scoring achieves near-zero error on matched physics, improves with nuisance overrides, and writes reports."""
    quad_path = quad.author(tmp_path / "quad.usda", diagonal=True)
    spec = load_vehicle_spec(quad_path)

    dt = 0.005
    steps = 160  # 0.8 s
    cmd = np.full((1, steps, 4), 0.72, dtype=np.float32)
    q0 = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.05, -0.1, 0.2)).astype(np.float32)
    rpm0 = steady_state_rpm_from_command(cmd[0, 0], spec.nominal_bus_voltage_v, spec)
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 10.0]], dtype=np.float32),
        orientation=q0[None, :],
        linear_velocity=np.array([[2.0, -0.5, 0.2]], dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
        rotor_speeds=(rpm0 / RPM_PER_RAD_S)[None, :].astype(np.float32),
    )
    truth = nx.rollout_open_loop(
        quad_path,
        init,
        cmd,
        dt=dt,
        substeps=2,
        scene=sv.SCENE,
        device="cpu",
        bus_voltage=spec.nominal_bus_voltage_v,
    )
    matched_ulog = serialize_rollout_to_ulog(
        tmp_path / "matched.ulg",
        truth,
        cmd,
        spec=spec,
        include_hover_prefix=True,
    )

    scorer_cfg = ScorerConfig(
        dt_s=dt, substeps=2, horizons_s=(0.1, 0.25, 0.5), stride_s=0.2, max_windows=4, device="cpu"
    )
    windows = slice_flying_windows(matched_ulog, spec=spec, scorer=scorer_cfg)
    assert windows is not None and windows.count >= 1

    ev, win_batch, trajs = evaluate_flight(
        matched_ulog,
        vehicle=quad_path,
        spec=spec,
        scene=sv.SCENE,
        scorer=scorer_cfg,
        bus_voltage_modes=("nominal",),
        include_nuisance_adjusted=True,
    )
    assert ev.skipped_reason is None
    assert "raw_nominal_vbus" in ev.rollouts
    h05 = ev.rollouts["raw_nominal_vbus"].horizons[-1]
    assert h05.horizon_s == pytest.approx(0.5)
    assert h05.position_rmse_m < 0.02
    assert h05.velocity_rmse_m_s < 0.05
    assert h05.attitude_rmse_deg < 0.5

    # Synthetic heavy-payload + low-density flight: nuisance overrides reduce velocity Root Mean Square Error (RMSE) over raw.
    heavy_mass = spec.base_mass_kg + 0.35
    low_rho = 1.02
    heavy_layer = build_nuisance_layer_usda(spec, total_mass_kg=heavy_mass, rho_kg_m3=low_rho)
    with tempfile.NamedTemporaryFile("w", suffix=".usda", encoding="utf-8", delete=False) as tf:
        tf.write(heavy_layer)
        heavy_layer_path = Path(tf.name)
    try:
        rpm_heavy0 = steady_state_rpm_from_command(cmd[0, 0], spec.nominal_bus_voltage_v, spec, low_rho)
        init_heavy = nx.RolloutState(
            position=init.position,
            orientation=init.orientation,
            linear_velocity=init.linear_velocity,
            angular_velocity=init.angular_velocity,
            rotor_speeds=(rpm_heavy0 / RPM_PER_RAD_S)[None, :].astype(np.float32),
        )
        truth_heavy = nx.rollout_open_loop(
            quad_path,
            init_heavy,
            cmd,
            dt=dt,
            substeps=2,
            scene=sv.SCENE,
            device="cpu",
            layer=heavy_layer_path,
            bus_voltage=spec.nominal_bus_voltage_v,
        )
    finally:
        heavy_layer_path.unlink()
    heavy_ulog = serialize_rollout_to_ulog(
        tmp_path / "heavy.ulg",
        truth_heavy,
        cmd,
        spec=spec,
        rho_kg_m3=low_rho,
        include_hover_prefix=True,
        hover_mass_kg=heavy_mass,
    )
    ev_heavy, _, _ = evaluate_flight(
        heavy_ulog,
        vehicle=quad_path,
        spec=spec,
        scene=sv.SCENE,
        scorer=scorer_cfg,
        bus_voltage_modes=("nominal",),
        include_nuisance_adjusted=True,
    )
    assert ev_heavy.skipped_reason is None
    raw_v = ev_heavy.rollouts["raw_nominal_vbus"].horizons[-1].velocity_rmse_m_s
    adj_v = ev_heavy.rollouts["nuisance_adjusted"].horizons[-1].velocity_rmse_m_s
    assert adj_v < 0.25 * raw_v

    # Report formatting, strict JSON export, and Rerun .rrd comparison export.
    report = build_benchmark_report([ev, ev_heavy], bare_payload_tol_kg=0.15)
    md = format_markdown_report(report)
    assert "# Sim2real Gap Baseline Report" in md
    assert "matched.ulg" in md and "heavy.ulg" in md
    json_path = write_json_report(report, tmp_path / "report.json")
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["aggregates"]["all_scored"]["flight_count"] == 2
    assert parsed["aggregates"]["inferred_bare_airframe"]["flight_count"] == 1
    assert parsed["aggregates"]["payload_loaded"]["flight_count"] == 1

    # Tier-1 Python force component passes cleanly through score_windows to rollout_open_loop.
    seen_steps = [0]

    class _ProbeForce(nx.Component):
        role = "force"
        name = "probe_force"

        def stages(self):
            return [nx.Stage("probe", "host", lambda _tick: seen_steps.__setitem__(0, seen_steps[0] + 1))]

    assert win_batch is not None
    ev_comp, _ = score_windows(
        win_batch,
        vehicle=quad_path,
        spec=spec,
        horizons_s=scorer_cfg.horizons_s,
        substeps=scorer_cfg.substeps,
        scene=sv.SCENE,
        bus_voltage_mode="nominal",
        components=[_ProbeForce()],
    )
    assert seen_steps[0] == win_batch.steps * scorer_cfg.substeps
    assert ev_comp.horizons[-1].velocity_rmse_m_s < 0.05

    rrd_path = write_comparison_rrd(
        tmp_path / "compare.rrd",
        win_batch,
        trajs["raw_nominal_vbus"],
        [0],
        label="raw_nominal_vbus",
    )
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0

    # Missing rerun raises MissingExtraError via nexus_uav._src.logging.
    import nexus_uav._src.logging.rerun_logging as rl

    monkeypatch.setattr(rl, "rr", None)
    with pytest.raises(MissingExtraError, match=r"nexus-uav\[rerun\]"):
        write_comparison_rrd(tmp_path / "fail.rrd", win_batch, trajs["raw_nominal_vbus"], [0])


def test_rotor_count_mismatch_checked_before_hover_without_crash(tmp_path: Path) -> None:
    """Scoring a 6-motor flight with Pulse Width Modulation (PWM) and ESC telemetry against a quad returns ``rotor_count_mismatch`` cleanly."""
    quad_path = quad.author(tmp_path / "quad.usda", diagonal=True)
    spec = load_vehicle_spec(quad_path)
    ts = (1_000_000 + np.arange(80, dtype=np.int64) * 10_000).astype(np.uint64)
    n = ts.size
    hex_log = write_synthetic_ulog(
        tmp_path / "hex_flight.ulg",
        params={
            "CA_ROTOR_COUNT": 6,
            **{f"PWM_MAIN_FUNC{i}": 100 + i for i in range(1, 7)},
            **{f"PWM_MAIN_MIN{i}": 1000.0 for i in range(1, 7)},
            **{f"PWM_MAIN_MAX{i}": 2000.0 for i in range(1, 7)},
        },
        topics=[
            (
                "vehicle_local_position",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("float", "z", 1),
                    ("float", "vx", 1),
                    ("float", "vy", 1),
                    ("float", "vz", 1),
                ],
                {
                    "timestamp": ts,
                    "z": np.full(n, -5.0, dtype=np.float32),
                    "vx": np.zeros(n, dtype=np.float32),
                    "vy": np.zeros(n, dtype=np.float32),
                    "vz": np.zeros(n, dtype=np.float32),
                },
            ),
            (
                "vehicle_angular_velocity",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"xyz[{i}]", 1) for i in range(3)]],
                {"timestamp": ts, **{f"xyz[{i}]": np.zeros(n, dtype=np.float32) for i in range(3)}},
            ),
            (
                "actuator_outputs",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(6)]],
                {"timestamp": ts, **{f"output[{i}]": np.full(n, 1500.0, dtype=np.float32) for i in range(6)}},
            ),
            (
                "esc_status",
                0,
                esc_topic_fields(6),
                {
                    "timestamp": ts,
                    **{f"esc[{i}].esc_rpm": np.full(n, 3500, dtype=np.int32) for i in range(6)},
                    **{f"esc[{i}].esc_voltage": np.full(n, 24.0, dtype=np.float32) for i in range(6)},
                    **{f"esc[{i}].esc_current": np.full(n, 5.0, dtype=np.float32) for i in range(6)},
                },
            ),
        ],
    )
    ev, win, trajs = evaluate_flight(hex_log, vehicle=quad_path, spec=spec, scene=sv.SCENE)
    assert ev.skipped_reason == "rotor_count_mismatch:6!=4"
    assert win is None and trajs == {}

    # Explicit mismatch override doesn't broadcast-crash inside hover estimation either.
    ev_override, _, _ = evaluate_flight(
        hex_log,
        vehicle=quad_path,
        spec=spec,
        scene=sv.SCENE,
        require_matching_rotor_count=False,
        require_free_flight=False,
    )
    assert ev_override.skipped_reason == "no_valid_flying_windows"


@pytest.mark.usefixtures("warp_cpu")
def test_vertical_com_offset_and_imu_lever_arm_acceleration(tmp_path: Path) -> None:
    """Scoring and extraction account for 3D CoM offset ``cz`` and Inertial Measurement Unit (IMU) lever-arm centripetal acceleration."""
    # Unit verification: cz = +0.1 m (Forward Right Down (FRD) down = NWU -Z) with roll rate +2 rad/s about +X -> v_y = +0.2 m/s.
    q_level = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.0, 0.0, 0.0))
    v_cz = velocity_at_com(
        np.array([[0.0, 0.0, 0.0]]),
        q_level[None, :],
        np.array([[2.0, 0.0, 0.0]]),
        (0.0, 0.0, 0.1),
    )
    np.testing.assert_allclose(v_cz[0], [0.0, 0.2, 0.0], atol=1e-12)

    # Integration verification: vehicle with cz = 0.1 m and IMU displaced by +0.1 m forward under steady 2 rad/s yaw.
    veh_path = author_nested_multirotor(
        tmp_path / "imu_com.usda",
        cant_deg=0.0,
        linear_drag=(0.0, 0.0, 0.0),
        drag_area=(0.0, 0.0, 0.0),
        aero_h=0.0,
        aero_hforce=0.0,
        translational_lift=0.0,
        axial_inflow=0.0,
        imu_position_frd_m=(0.1, 0.0, 0.0),
        base_com_frd_m=(0.0, 0.0, 0.1),
    )
    spec = load_vehicle_spec(veh_path)
    assert spec.base_com_frd_m == pytest.approx((0.0, 0.0, 0.1), abs=1e-5)
    assert spec.imu_position_frd_m == pytest.approx((0.1, 0.0, 0.0), abs=1e-5)

    dt = 0.005
    steps = 80
    # Level steady yaw at +2 rad/s in body FRD (= -2 rad/s in world NWU Z) with small roll rate +2 rad/s about X.
    cmd = np.full((1, steps, 4), 0.55, dtype=np.float32)
    rpm0 = steady_state_rpm_from_command(cmd[0, 0], spec.nominal_bus_voltage_v, spec)
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 15.0]], dtype=np.float32),
        orientation=q_level[None, :].astype(np.float32),
        linear_velocity=np.array([[0.0, 0.2, 0.0]], dtype=np.float32),
        angular_velocity=np.array([[2.0, 0.0, -2.0]], dtype=np.float32),
        rotor_speeds=(rpm0 / RPM_PER_RAD_S)[None, :].astype(np.float32),
    )
    truth = nx.rollout_open_loop(
        veh_path,
        init,
        cmd,
        dt=dt,
        substeps=2,
        scene=sv.SCENE,
        device="cpu",
        bus_voltage=spec.nominal_bus_voltage_v,
    )

    # Convert rollout CoM velocity back to body-origin velocity and add IMU lever-arm acceleration to specific force,
    # matching what PX4 logs in vehicle_local_position and vehicle_acceleration.
    q_nwu = np.asarray(truth.orientation[0], dtype=np.float64)
    w_nwu = np.asarray(truth.angular_velocity[0], dtype=np.float64)
    w_frd = np.asarray(truth.body_rate[0], dtype=np.float64)
    v_com_nwu = np.asarray(truth.linear_velocity[0], dtype=np.float64)
    com_3d = np.asarray(spec.base_com_frd_m, dtype=np.float64)
    r_com_world = quat_rotate_xyzw(q_nwu, np.broadcast_to(com_3d, v_com_nwu.shape))
    v_origin_nwu = v_com_nwu - np.cross(w_nwu, r_com_world)

    r_lever = np.asarray(spec.imu_position_frd_m, dtype=np.float64) - com_3d
    alpha_w = (w_nwu[1:] - w_nwu[:-1]) / dt
    # Rotate alpha_w to body FRD using conjugate quaternion.
    u_q = -q_nwu[1:, :3]
    w_q = q_nwu[1:, 3:4]
    t_q = 2.0 * np.cross(u_q, alpha_w)
    alpha_b = alpha_w + w_q * t_q + np.cross(u_q, t_q)
    r_b = np.broadcast_to(r_lever, w_frd[1:].shape)
    sf_imu = (
        np.asarray(truth.specific_force[0], dtype=np.float64)
        + np.cross(alpha_b, r_b)
        + np.cross(w_frd[1:], np.cross(w_frd[1:], r_b))
    )

    truth_at_sensors = nx.RolloutResult(
        time=truth.time,
        position=truth.position,
        orientation=truth.orientation,
        linear_velocity=v_origin_nwu[None, :, :].astype(np.float32),
        angular_velocity=truth.angular_velocity,
        body_rate=truth.body_rate,
        specific_force=sf_imu[None, :, :].astype(np.float32),
        rotor_speeds=truth.rotor_speeds,
    )
    ulog_path = serialize_rollout_to_ulog(
        tmp_path / "imu_com_flight.ulg",
        truth_at_sensors,
        cmd,
        spec=spec,
        include_hover_prefix=True,
    )
    scorer_cfg = ScorerConfig(dt_s=dt, substeps=2, horizons_s=(0.1, 0.25), stride_s=0.1, max_windows=2, device="cpu")
    windows = slice_flying_windows(ulog_path, spec=spec, scorer=scorer_cfg)
    assert windows is not None and windows.count >= 1
    ev, _ = score_windows(
        windows,
        vehicle=veh_path,
        spec=spec,
        horizons_s=scorer_cfg.horizons_s,
        substeps=scorer_cfg.substeps,
        scene=sv.SCENE,
        bus_voltage_mode="nominal",
    )
    # Without cz and IMU lever-arm compensation, velocity error would be ~0.2 m/s and SF error would be >= 0.4 m/s^2.
    assert ev.horizons[-1].velocity_rmse_m_s < 0.02
    assert ev.horizons[-1].specific_force_rmse_m_s2 < 0.05

    # Instantaneous extraction removes the IMU lever-arm term back to CoM specific force.
    ds = extract_instantaneous_samples(ulog_path, spec=spec)
    # Compare against the true CoM specific force (mean over rollout samples): error stays small.
    sf_com_truth = np.asarray(truth.specific_force[0], dtype=np.float64)
    assert abs(float(np.mean(ds.specific_force_frd[-steps:, 0] - sf_com_truth[:, 0]))) < 0.06


@pytest.mark.usefixtures("warp_cpu")
def test_component_factory_lifecycle_gimbal_rejection_and_zero_cache_leaks(tmp_path: Path) -> None:
    """Factory components work across batches/modes, multi-call paths reject plain sequences, gimbals fail cleanly, and cache stays clean."""
    quad_path = quad.author(tmp_path / "quad.usda", diagonal=True)
    spec = load_vehicle_spec(quad_path)
    dt = 0.005
    steps = 100
    cmd = np.full((1, steps, 4), 0.7, dtype=np.float32)
    q0 = quat_ned_wxyz_to_nwu_xyzw(rpy_to_ned_quat_wxyz(0.0, 0.0, 0.0)).astype(np.float32)
    rpm0 = steady_state_rpm_from_command(cmd[0, 0], spec.nominal_bus_voltage_v, spec)
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 10.0]], dtype=np.float32),
        orientation=q0[None, :],
        linear_velocity=np.zeros((1, 3), dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
        rotor_speeds=(rpm0 / RPM_PER_RAD_S)[None, :].astype(np.float32),
    )
    truth = nx.rollout_open_loop(
        quad_path, init, cmd, dt=dt, substeps=2, scene=sv.SCENE, device="cpu", bus_voltage=spec.nominal_bus_voltage_v
    )
    ulog_path = serialize_rollout_to_ulog(tmp_path / "multi.ulg", truth, cmd, spec=spec, include_hover_prefix=True)
    scorer_cfg = ScorerConfig(dt_s=dt, substeps=2, horizons_s=(0.1,), stride_s=0.1, max_windows=2, device="cpu")
    windows = slice_flying_windows(ulog_path, spec=spec, scorer=scorer_cfg)
    assert windows is not None and windows.count == 2

    created = [0]

    class _OneShotForce(nx.Component):
        role = "force"
        name = "one_shot_force"

        def __init__(self) -> None:
            created[0] += 1
            self._closed = False
            self._bound = False

        def bind(self, _ctx) -> None:
            if self._closed or self._bound:
                raise RuntimeError("reused stateful component")
            self._bound = True

        def stages(self):
            def _step(_tick) -> None:
                if self._closed:
                    raise RuntimeError("stepped closed component")

            return [nx.Stage("noop", "host", _step)]

        def close(self) -> None:
            self._closed = True

    # Factory gives same metrics for batch_size=1 (2 rollouts) and batch_size=2 (1 rollout).
    ev_b1, _ = score_windows(
        windows,
        vehicle=quad_path,
        spec=spec,
        horizons_s=(0.1,),
        substeps=2,
        batch_size=1,
        scene=sv.SCENE,
        bus_voltage_mode="nominal",
        components=lambda: [_OneShotForce()],
    )
    assert created[0] == 2
    ev_b2, _ = score_windows(
        windows,
        vehicle=quad_path,
        spec=spec,
        horizons_s=(0.1,),
        substeps=2,
        batch_size=2,
        scene=sv.SCENE,
        bus_voltage_mode="nominal",
        components=lambda: [_OneShotForce()],
    )
    assert created[0] == 3
    assert ev_b1.horizons[0].velocity_rmse_m_s == pytest.approx(ev_b2.horizons[0].velocity_rmse_m_s, abs=1e-6)

    # Plain sequence rejected on multi-batch score_windows and multi-mode evaluate_flight.
    with pytest.raises(ValueError, match="zero-argument factory"):
        score_windows(
            windows,
            vehicle=quad_path,
            spec=spec,
            horizons_s=(0.1,),
            substeps=2,
            batch_size=1,
            scene=sv.SCENE,
            bus_voltage_mode="nominal",
            components=[_OneShotForce()],
        )
    with pytest.raises(ValueError, match="zero-argument factory"):
        evaluate_flight(
            ulog_path,
            vehicle=quad_path,
            spec=spec,
            scene=sv.SCENE,
            scorer=scorer_cfg,
            bus_voltage_modes=("nominal", "battery"),
            components=[_OneShotForce()],
        )

    # rollout_open_loop rejects a non-rotor actuator vehicle (camera gimbal declaring NexusTorqueMotorAPI).
    gimbal_path = quad.declare_gimbal(quad.author(tmp_path / "quad_gimbal.usda", diagonal=True, camera=True))
    with pytest.raises(ValueError, match="NexusTorqueMotorAPI"):
        score_windows(
            windows,
            vehicle=gimbal_path,
            horizons_s=(0.1,),
            substeps=2,
            scene=sv.SCENE,
            bus_voltage_mode="nominal",
        )

    # Repeated score_windows calls with distinct ephemeral layer_usda strings leak zero directories in asset cache.
    cache_dir = tmp_path / "asset_cache"
    for mass_delta in (0.05, 0.10, 0.15, 0.20):
        layer_txt = build_nuisance_layer_usda(spec, total_mass_kg=spec.base_mass_kg + mass_delta)
        score_windows(
            windows,
            vehicle=quad_path,
            spec=spec,
            horizons_s=(0.1,),
            substeps=2,
            scene=sv.SCENE,
            cache_dir=cache_dir,
            layer_usda=layer_txt,
            bus_voltage_mode="nominal",
        )
    layered_dir = cache_dir / "layered"
    assert not layered_dir.exists() or len(list(layered_dir.iterdir())) == 0
