"""CPU unit tests for vehicle-agnostic ``VehicleSpec`` derivation, ULog config recovery, and hover estimation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav.sim2real import (
    GRAVITY_M_S2,
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    HoverGateConfig,
    estimate_hover,
    load_ulog,
    load_vehicle_spec,
    recover_flight_config,
    steady_state_rpm_from_command,
    thrust_to_normalized_pwm,
)
from tests.sim2real._ulog_helpers import author_nested_multirotor, esc_topic_fields, write_synthetic_ulog
from tests.vehicle import quad


def test_load_vehicle_spec_derives_flat_quad_generically(tmp_path: Path) -> None:
    """``load_vehicle_spec`` derives mass, inertia, rotor XY, cant, and propulsion directly from Universal Scene Description (USD) + Newton."""
    quad_path = quad.author(tmp_path / "quad.usda")
    spec = load_vehicle_spec(quad_path)

    assert spec.default_prim == "Vehicle"
    assert spec.body_path == "/Vehicle/body"
    assert spec.rotor_paths == ("/Vehicle/rotor_0", "/Vehicle/rotor_1", "/Vehicle/rotor_2", "/Vehicle/rotor_3")
    assert spec.rotor_channels == (0, 1, 2, 3)
    assert spec.rotor_names == ("rotor_0", "rotor_1", "rotor_2", "rotor_3")
    assert spec.rotor_count == 4
    assert spec.base_body_mass_kg == pytest.approx(1.0, abs=1e-5)
    assert spec.base_mass_kg == pytest.approx(1.08, abs=1e-5)
    assert spec.non_base_mass_kg == pytest.approx(0.08, abs=1e-5)
    assert spec.rotor_masses_kg == pytest.approx((0.02, 0.02, 0.02, 0.02), abs=1e-5)
    assert spec.rotor_cant_cos == pytest.approx((1.0, 1.0, 1.0, 1.0), abs=1e-5)
    np.testing.assert_allclose(
        spec.rotor_xy_frd_m,
        [(0.2, 0.2), (-0.2, -0.2), (0.2, -0.2), (-0.2, 0.2)],
        atol=1e-4,
    )
    assert all(val > 0.0 for val in spec.base_inertia_kg_m2)
    assert spec.ct0 == pytest.approx(quad.LIFT_CT, rel=1e-5)
    assert spec.cd0 == pytest.approx(0.05, rel=1e-5)
    assert spec.kv_rpm_per_v == pytest.approx(160.0, rel=1e-5)
    assert spec.resistance_ohm == pytest.approx(0.28, rel=1e-5)
    assert spec.idle_duty == pytest.approx(0.1, rel=1e-5)
    assert spec.max_duty == pytest.approx(1.0, rel=1e-5)
    assert spec.throttle_mode == "open_loop"
    assert spec.nominal_bus_voltage_v == pytest.approx(24.0, rel=1e-5)
    assert spec.battery_rotor_groups == ()


def test_load_vehicle_spec_derives_nested_canted_vehicle_and_layer_override(tmp_path: Path) -> None:
    """``load_vehicle_spec`` handles nested hierarchies, canted hubs, dual batteries, drag, and override layers."""
    veh_path = author_nested_multirotor(tmp_path / "nested.usda", cant_deg=5.0)
    spec = load_vehicle_spec(veh_path)

    assert spec.default_prim == "multirotor"
    assert spec.body_path == "/multirotor/Geometry/airframe"
    assert spec.rotor_paths == tuple(f"/multirotor/Geometry/airframe/rotor_{i}" for i in range(1, 5))
    assert spec.base_body_mass_kg == pytest.approx(2.4, abs=1e-5)
    assert spec.base_mass_kg == pytest.approx(3.0, abs=1e-5)
    assert spec.battery_rotor_groups == ((0, 2), (1, 3))
    assert spec.throttle_mode == "voltage_compensated"
    assert spec.bus_voltage_v == pytest.approx(24.0, rel=1e-5)
    assert spec.nominal_bus_voltage_v == pytest.approx(24.8, rel=1e-5)
    expected_cant = math.cos(math.radians(5.0))
    np.testing.assert_allclose(spec.rotor_cant_cos, [expected_cant] * 4, atol=1e-4)
    np.testing.assert_allclose(spec.linear_drag_n_s_m, (0.0, 0.0, 1.2), atol=1e-5)
    np.testing.assert_allclose(spec.drag_area_m2, (0.03, 0.03, 0.18), atol=1e-5)
    assert spec.aero_h_kg_m == pytest.approx(0.002, rel=1e-5)
    assert spec.aero_hforce_kg_rad == pytest.approx(0.0009, rel=1e-5)
    assert spec.translational_lift_kg_rad == pytest.approx(0.0004, rel=1e-5)
    assert spec.axial_inflow_kg_rad == pytest.approx(0.0006, rel=1e-5)

    # Layer override updates mass and drag cleanly through load_vehicle_spec(..., layer=...).
    override = tmp_path / "override.usda"
    override.write_text(
        '#usda 1.0\n(\n    defaultPrim = "multirotor"\n)\n'
        'over "multirotor"\n{\n    over "Geometry"\n    {\n        over "airframe"\n        {\n'
        "            float physics:mass = 2.9\n"
        "            float3 nexus:dragArea = (0.05, 0.05, 0.25)\n"
        "        }\n    }\n}\n",
        encoding="utf-8",
    )
    spec_over = load_vehicle_spec(veh_path, layer=override)
    assert spec_over.base_mass_kg == pytest.approx(3.5, abs=1e-5)
    np.testing.assert_allclose(spec_over.drag_area_m2, (0.05, 0.05, 0.25), atol=1e-5)


def test_recover_flight_config_and_missing_pyulog_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``recover_flight_config`` parses PX4 params, asymmetric battery packs, and density without vendor tables."""
    ts = np.arange(0, 5_000_000, 100_000, dtype=np.uint64)
    n = ts.size
    log_path = write_synthetic_ulog(
        tmp_path / "flight.ulg",
        params={
            "SYS_AUTOSTART": 4001,
            "SDLOG_PROFILE": 24,
            "CA_ROTOR_COUNT": 4,
            "PWM_MAIN_MIN1": 1050,
            "PWM_MAIN_MAX1": 1950,
            "PWM_MAIN_MAX2": 1950,
            "PWM_MAIN_MAX3": 1950,
            "PWM_MAIN_MAX4": 1950,
            "BAT2_CAPACITY": 8000.0,
            "THR_MDL_FAC": 0.65,
            "MPC_THR_HOVER": 0.42,
        },
        info={"ver_sw": "abc1234", "ver_hw": "PX4_FMU_V6X", "sys_uuid": "vehicle-01"},
        topics=[
            (
                "vehicle_air_data",
                0,
                [("uint64_t", "timestamp", 1), ("float", "rho", 1)],
                {"timestamp": ts, "rho": np.full(n, 1.135, dtype=np.float32)},
            ),
            (
                "battery_status",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("float", "voltage_v", 1),
                    ("float", "capacity", 1),
                    ("uint8_t", "cell_count", 1),
                ],
                {
                    "timestamp": ts,
                    "voltage_v": np.full(n, 22.8, dtype=np.float32),
                    "capacity": np.zeros(n, dtype=np.float32),
                    "cell_count": np.full(n, 6, dtype=np.uint8),
                },
            ),
            (
                "battery_status",
                1,
                [
                    ("uint64_t", "timestamp", 1),
                    ("float", "voltage_v", 1),
                    ("float", "capacity", 1),
                    ("uint8_t", "cell_count", 1),
                ],
                {
                    "timestamp": ts,
                    "voltage_v": np.full(n, 22.9, dtype=np.float32),
                    "capacity": np.full(n, 8000.0, dtype=np.float32),
                    "cell_count": np.zeros(n, dtype=np.uint8),
                },
            ),
        ],
    )
    cfg = recover_flight_config(log_path)
    assert cfg.sys_autostart == 4001
    assert cfg.high_rate_logging is True
    assert cfg.rotor_count == 4
    assert cfg.pwm_source == "PWM_MAIN"
    assert cfg.pwm_min_us == (1050.0, 1050.0, 1050.0, 1050.0)
    assert cfg.pwm_max_us == (1950.0, 1950.0, 1950.0, 1950.0)
    assert cfg.battery_pack_ids == (0, 1)
    assert cfg.battery_n_cells == (6, None)
    assert cfg.battery_capacity_mah == (None, 8000.0)
    assert cfg.battery_pack_summary == "6S-8000mAh"
    assert cfg.rho_source == "vehicle_air_data"
    assert cfg.rho_kg_m3 == pytest.approx(1.135, abs=1e-4)

    monkeypatch.setitem(sys.modules, "pyulog", None)
    with pytest.raises(MissingExtraError, match=r"nexus-uav\[sim2real\]"):
        load_ulog(log_path)


def test_hover_estimation_recovers_mass_cg_lag_and_flags_bench_runs(tmp_path: Path) -> None:
    """``estimate_hover`` recovers air-density-adjusted mass, CG offset, and lag while flagging bench tests."""
    veh_path = author_nested_multirotor(tmp_path / "nested.usda", cant_deg=5.0)
    spec = load_vehicle_spec(veh_path)

    # Check steady_state_rpm_from_command respects voltage_compensated compared to open_loop and THR_MDL_FAC inversion.
    u_cmd = np.array([0.4, 0.7], dtype=np.float64)
    rpm_hi_v = steady_state_rpm_from_command(u_cmd, 25.0, spec)
    rpm_lo_v = steady_state_rpm_from_command(u_cmd, 21.0, spec)
    # Voltage-compensated ESC holds the same rotor speed until bus voltage saturates.
    np.testing.assert_allclose(rpm_hi_v, rpm_lo_v, rtol=1e-6)
    assert thrust_to_normalized_pwm(np.array([0.5]), 0.0)[0] == pytest.approx(0.5)
    a = 0.7
    u_inv = float(thrust_to_normalized_pwm(np.array([0.5]), a)[0])
    assert a * u_inv * u_inv + (1.0 - a) * u_inv == pytest.approx(0.5, abs=1e-9)

    # Build a synthetic airborne hover ULog with known payload (+0.45 kg), CG (+20 mm, -12 mm), rho=1.05, and 30 ms lag.
    true_mass = spec.base_mass_kg + 0.45
    true_cg = (0.02, -0.012)
    rho = 1.05
    density_scale = rho / RHO_STD_KG_M3
    rx = np.asarray([xy[0] for xy in spec.rotor_xy_frd_m])
    ry = np.asarray([xy[1] for xy in spec.rotor_xy_frd_m])
    a_mat = np.vstack([np.ones(4), rx, ry])
    t_vert, *_ = np.linalg.lstsq(
        a_mat,
        np.array(
            [true_mass * GRAVITY_M_S2, true_mass * GRAVITY_M_S2 * true_cg[0], true_mass * GRAVITY_M_S2 * true_cg[1]]
        ),
        rcond=None,
    )
    ct_arr = np.asarray(spec.per_rotor_ct0)
    cant_arr = np.asarray(spec.rotor_cant_cos)
    rpm_base = np.sqrt(t_vert / (density_scale * ct_arr * cant_arr))

    dt_us = 10_000  # 100 Hz
    n = 500  # 5 s
    ts = (1_000_000 + np.arange(n, dtype=np.int64) * dt_us).astype(np.uint64)
    t_s = np.arange(n, dtype=np.float64) * 0.01
    lag_s = 0.03
    mod_cmd = 0.04 * np.sin(2.0 * math.pi * 0.8 * t_s)
    mod_rpm = 80.0 * np.sin(2.0 * math.pi * 0.8 * (t_s - lag_s))

    esc_data: dict[str, np.ndarray] = {"timestamp": ts}
    for i in range(4):
        rpm_i = rpm_base[i] + mod_rpm
        p_mech = spec.per_rotor_cd0[i] * density_scale * ct_arr[i] * (rpm_i**2) * (rpm_i / RPM_PER_RAD_S)
        esc_data[f"esc[{i}].esc_rpm"] = np.round(rpm_i).astype(np.int32)
        esc_data[f"esc[{i}].esc_voltage"] = np.full(n, 23.0, dtype=np.float32)
        esc_data[f"esc[{i}].esc_current"] = (p_mech / (0.6 * 23.0)).astype(np.float32)

    hover_log = write_synthetic_ulog(
        tmp_path / "hover.ulg",
        params={"CA_ROTOR_COUNT": 4, "PWM_MAIN_MIN1": 1000.0, "PWM_MAIN_MAX1": 2000.0},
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
                [("uint64_t", "timestamp", 1), ("float", "xyz[0]", 1), ("float", "xyz[1]", 1), ("float", "xyz[2]", 1)],
                {
                    "timestamp": ts,
                    "xyz[0]": np.zeros(n, dtype=np.float32),
                    "xyz[1]": np.zeros(n, dtype=np.float32),
                    "xyz[2]": np.zeros(n, dtype=np.float32),
                },
            ),
            ("esc_status", 0, esc_topic_fields(4), esc_data),
            (
                "actuator_outputs",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {
                    "timestamp": ts,
                    **{f"output[{i}]": (1500.0 + 1000.0 * mod_cmd).astype(np.float32) for i in range(4)},
                },
            ),
            (
                "vehicle_air_data",
                0,
                [("uint64_t", "timestamp", 1), ("float", "rho", 1)],
                {"timestamp": ts[::10], "rho": np.full(ts[::10].size, rho, dtype=np.float32)},
            ),
        ],
    )
    est = estimate_hover(hover_log, spec=spec)
    assert est.is_free_flight is True
    assert est.sample_count == n
    assert est.mass_kg == pytest.approx(true_mass, abs=0.02)
    assert est.payload_mass_kg == pytest.approx(0.45, abs=0.02)
    assert est.cg_offset_frd_m is not None
    assert est.cg_offset_frd_m[0] == pytest.approx(true_cg[0], abs=0.002)
    assert est.cg_offset_frd_m[1] == pytest.approx(true_cg[1], abs=0.002)
    assert est.command_to_rpm_lag_s == pytest.approx(lag_s, abs=0.01)
    assert est.command_to_rpm_corr is not None and est.command_to_rpm_corr > 0.95

    # Ground bench run (altitude 0.1 m, low rotor speed) triggers the non-free-flight flag.
    bench_log = write_synthetic_ulog(
        tmp_path / "bench.ulg",
        params={"CA_ROTOR_COUNT": 4},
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
                    "timestamp": ts[:50],
                    "z": np.full(50, -0.1, dtype=np.float32),
                    "vx": np.zeros(50, dtype=np.float32),
                    "vy": np.zeros(50, dtype=np.float32),
                    "vz": np.zeros(50, dtype=np.float32),
                },
            ),
            (
                "vehicle_angular_velocity",
                0,
                [("uint64_t", "timestamp", 1), ("float", "xyz[0]", 1), ("float", "xyz[1]", 1), ("float", "xyz[2]", 1)],
                {
                    "timestamp": ts[:50],
                    "xyz[0]": np.zeros(50, dtype=np.float32),
                    "xyz[1]": np.zeros(50, dtype=np.float32),
                    "xyz[2]": np.zeros(50, dtype=np.float32),
                },
            ),
            (
                "esc_status",
                0,
                esc_topic_fields(4),
                {
                    "timestamp": ts[:50],
                    **{f"esc[{i}].esc_rpm": np.full(50, 1500, dtype=np.int32) for i in range(4)},
                    **{f"esc[{i}].esc_voltage": np.full(50, 24.0, dtype=np.float32) for i in range(4)},
                    **{f"esc[{i}].esc_current": np.full(50, 2.0, dtype=np.float32) for i in range(4)},
                },
            ),
        ],
    )
    bench_est = estimate_hover(bench_log, spec=spec, gate=HoverGateConfig())
    assert bench_est.is_free_flight is False
    assert "low_max_altitude" in bench_est.anomalies
    assert bench_est.mass_kg is None
