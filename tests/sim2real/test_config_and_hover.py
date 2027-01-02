"""CPU unit tests for vehicle-agnostic ``VehicleSpec`` derivation, ULog config recovery, and hover estimation."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from nexus_uav._src.config.catalog import Catalog, load_catalog
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.sim2real.hover import (
    _airborne_valid_mask_at,
    _resolve_esc_channel_indices,
    extract_command_trace_us,
)
from nexus_uav.sim2real import (
    GRAVITY_M_S2,
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    HoverGateConfig,
    build_nuisance_layer_usda,
    estimate_hover,
    extract_command_trace,
    load_ulog,
    load_vehicle_spec,
    recover_flight_config,
    slice_flying_windows,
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


def test_pwm_function_mapping_swapped_and_ambiguous_prefers_actuator_motors(tmp_path: Path) -> None:
    """Swapped ``PWM_MAIN_FUNC`` maps physical Pulse Width Modulation (PWM) channels to logical motor order; missing or ambiguous mapping prefers ``actuator_motors``."""
    ts = (1_000_000 + np.arange(40, dtype=np.int64) * 10_000).astype(np.uint64)
    ramp = np.linspace(0.2, 0.8, ts.size)

    # Case 1: Swapped motor 1 & 2 on PWM_MAIN with distinct per-channel bounds.
    swapped_log = write_synthetic_ulog(
        tmp_path / "swapped_pwm.ulg",
        params={
            "CA_ROTOR_COUNT": 4,
            "PWM_MAIN_FUNC1": 102,  # physical ch 0 -> logical motor 1
            "PWM_MAIN_FUNC2": 101,  # physical ch 1 -> logical motor 0
            "PWM_MAIN_FUNC3": 103,  # physical ch 2 -> logical motor 2
            "PWM_MAIN_FUNC4": 104,  # physical ch 3 -> logical motor 3
            "PWM_MAIN_MIN1": 1100.0,
            "PWM_MAIN_MAX1": 1900.0,
            "PWM_MAIN_MIN2": 1000.0,
            "PWM_MAIN_MAX2": 2000.0,
            "PWM_MAIN_MIN3": 1000.0,
            "PWM_MAIN_MAX3": 2000.0,
            "PWM_MAIN_MIN4": 1000.0,
            "PWM_MAIN_MAX4": 2000.0,
        },
        topics=[
            (
                "actuator_outputs",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("uint32_t", "noutputs", 1),
                    *[("float", f"output[{i}]", 1) for i in range(4)],
                ],
                {
                    "timestamp": ts,
                    "noutputs": np.full(ts.size, 4, dtype=np.uint32),
                    # Physical ch 0 = logical motor 1 (0.75 * 800 + 1100 = 1700 microseconds -> u=0.75)
                    "output[0]": (1100.0 + 800.0 * (0.5 + 0.3 * ramp)).astype(np.float32),
                    # Physical ch 1 = logical motor 0 (0.25 * 1000 + 1000 = 1250 microseconds -> u=0.25)
                    "output[1]": (1000.0 + 1000.0 * (0.2 + 0.2 * ramp)).astype(np.float32),
                    "output[2]": (1000.0 + 1000.0 * (0.3 + 0.1 * ramp)).astype(np.float32),
                    "output[3]": (1000.0 + 1000.0 * (0.4 + 0.1 * ramp)).astype(np.float32),
                },
            ),
        ],
    )
    cfg_swap = recover_flight_config(swapped_log)
    assert cfg_swap.pwm_mapping_verified is True
    assert cfg_swap.pwm_mapping_ambiguous is False
    assert cfg_swap.pwm_output_indices == (1, 0, 2, 3)
    assert cfg_swap.pwm_min_us == (1000.0, 1100.0, 1000.0, 1000.0)
    assert cfg_swap.pwm_max_us == (2000.0, 1900.0, 2000.0, 2000.0)
    trace_swap = extract_command_trace(load_ulog(swapped_log), cfg_swap)
    assert trace_swap is not None
    _t, u_swap, src_swap = trace_swap
    assert src_swap == "actuator_outputs"
    np.testing.assert_allclose(u_swap[:, 0], 0.2 + 0.2 * ramp, atol=1e-4)
    np.testing.assert_allclose(u_swap[:, 1], 0.5 + 0.3 * ramp, atol=1e-4)

    # Case 2: Unmapped PWM (no function params) with actuator_motors present prefers logical-order actuator_motors.
    unmapped_log = write_synthetic_ulog(
        tmp_path / "unmapped_pwm.ulg",
        params={"CA_ROTOR_COUNT": 4, "PWM_MAIN_MIN1": 1000.0, "PWM_MAIN_MAX1": 2000.0},
        topics=[
            (
                "actuator_outputs",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {
                    "timestamp": ts,
                    "output[0]": (1000.0 + 1000.0 * (0.9 - 0.1 * ramp)).astype(np.float32),
                    "output[1]": (1000.0 + 1000.0 * (0.1 + 0.1 * ramp)).astype(np.float32),
                    "output[2]": (1000.0 + 1000.0 * (0.4 + 0.1 * ramp)).astype(np.float32),
                    "output[3]": (1000.0 + 1000.0 * (0.5 + 0.1 * ramp)).astype(np.float32),
                },
            ),
            (
                "actuator_motors",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"control[{i}]", 1) for i in range(4)]],
                {
                    "timestamp": ts,
                    "control[0]": (0.2 + 0.1 * ramp).astype(np.float32),
                    "control[1]": (0.6 + 0.1 * ramp).astype(np.float32),
                    "control[2]": (0.4 + 0.1 * ramp).astype(np.float32),
                    "control[3]": (0.5 + 0.1 * ramp).astype(np.float32),
                },
            ),
        ],
    )
    cfg_unmapped = recover_flight_config(unmapped_log)
    assert cfg_unmapped.pwm_mapping_verified is False
    trace_unmapped = extract_command_trace(load_ulog(unmapped_log), cfg_unmapped)
    assert trace_unmapped is not None and trace_unmapped[2] == "actuator_motors"
    np.testing.assert_allclose(trace_unmapped[1][:, 0], 0.2 + 0.1 * ramp, atol=1e-4)

    # Case 3: Incomplete PWM_*_FUNC mapping flags ambiguity and falls back to actuator_motors cleanly.
    ambig_log = write_synthetic_ulog(
        tmp_path / "ambig_pwm.ulg",
        params={"CA_ROTOR_COUNT": 4, "PWM_MAIN_FUNC1": 101, "PWM_MAIN_FUNC2": 102},
        topics=[
            (
                "actuator_motors",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"control[{i}]", 1) for i in range(4)]],
                {
                    "timestamp": ts,
                    **{f"control[{i}]": (0.3 + 0.05 * i + 0.1 * ramp).astype(np.float32) for i in range(4)},
                },
            ),
        ],
    )
    cfg_ambig = recover_flight_config(ambig_log)
    assert cfg_ambig.pwm_mapping_ambiguous is True
    trace_ambig = extract_command_trace(load_ulog(ambig_log), cfg_ambig)
    assert trace_ambig is not None and trace_ambig[2] == "actuator_motors"


def test_infer_rotor_count_without_ca_rotor_count_or_esc(tmp_path: Path) -> None:
    """Rotor count inference detects 6-rotor logs from ``actuator_motors`` and returns 0 when missing rather than hardcoding 4."""
    ts = (1_000_000 + np.arange(20, dtype=np.int64) * 10_000).astype(np.uint64)
    hex_log = write_synthetic_ulog(
        tmp_path / "hex_am.ulg",
        params={},
        topics=[
            (
                "actuator_motors",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"control[{i}]", 1) for i in range(8)]],
                {
                    "timestamp": ts,
                    **{f"control[{i}]": np.full(ts.size, 0.5, dtype=np.float32) for i in range(6)},
                    "control[6]": np.full(ts.size, np.nan, dtype=np.float32),
                    "control[7]": np.full(ts.size, np.nan, dtype=np.float32),
                },
            ),
        ],
    )
    assert recover_flight_config(hex_log).rotor_count == 6

    empty_log = write_synthetic_ulog(tmp_path / "empty_rotors.ulg", params={}, topics=[])
    assert recover_flight_config(empty_log).rotor_count == 0


def test_per_rotor_heterogeneous_aero_propulsion_and_battery_declaration_order(tmp_path: Path) -> None:
    """Nuisance layers preserve distinct per-rotor airflow coefficients, the Revolutions Per Minute (RPM) solver uses per-rotor constants, and batteries keep stage order."""
    veh_path = author_nested_multirotor(
        tmp_path / "hetero.usda",
        cant_deg=0.0,
        throttle_mode="open_loop",
        aero_h=(0.001, 0.004, 0.001, 0.004),
        ct=(1.2e-6, 1.8e-6, 1.2e-6, 1.8e-6),
        kv=(160.0, 220.0, 160.0, 220.0),
        battery_specs=(("BatteryB", (1, 3)), ("BatteryA", (0, 2))),
    )
    spec = load_vehicle_spec(veh_path)

    # Battery pack order matches USD declaration order (BatteryB before BatteryA), rather than alphabetical sort.
    assert spec.battery_rotor_groups == ((1, 3), (0, 2))
    assert tuple(r.aero_h for r in spec.rotors) == pytest.approx((0.001, 0.004, 0.001, 0.004), rel=1e-6)
    assert tuple(r.ct for r in spec.rotors) == pytest.approx((1.2e-6, 1.8e-6, 1.2e-6, 1.8e-6), rel=1e-6)

    # Nuisance overlay preserves distinct per-rotor aeroH and ct at standard density and scales each faithfully at rho=1.0.
    for target_rho in (RHO_STD_KG_M3, 1.0):
        layer_path = tmp_path / f"nuisance_{target_rho:.3f}.usda"
        layer_path.write_text(build_nuisance_layer_usda(spec, rho_kg_m3=target_rho), encoding="utf-8")
        reloaded = load_vehicle_spec(veh_path, layer=layer_path)
        ratio = target_rho / RHO_STD_KG_M3
        np.testing.assert_allclose(
            [r.aero_h for r in reloaded.rotors], [v * ratio for v in (0.001, 0.004, 0.001, 0.004)], rtol=1e-5
        )
        np.testing.assert_allclose(
            [r.ct for r in reloaded.rotors], [v * ratio for v in (1.2e-6, 1.8e-6, 1.2e-6, 1.8e-6)], rtol=1e-5
        )

    # steady_state_rpm_from_command uses each rotor's own kv/ct/cd rather than vehicle-wide means.
    rpms = steady_state_rpm_from_command(np.full(4, 0.6, dtype=np.float64), 24.0, spec)
    assert rpms[0] == pytest.approx(rpms[2], rel=1e-6)
    assert rpms[1] == pytest.approx(rpms[3], rel=1e-6)
    assert rpms[1] > rpms[0] * 1.15


def test_low_voltage_1s_vehicle_config_hover_and_measured_vbus(tmp_path: Path) -> None:
    """A 1S (3.8 V) vehicle derives a valid sub-5V operating floor across config recovery, hover, and measured-vbus window slicing."""
    veh_path = author_nested_multirotor(
        tmp_path / "micro_1s.usda",
        cant_deg=0.0,
        throttle_mode="open_loop",
        bus_voltage=3.8,
        nominal_voltage=3.8,
        ct=4e-8,
        kv=3000.0,
        battery_specs=(("Cell1S", (0, 1, 2, 3)),),
        battery_ocv_curve=((0.0, 3.2), (1.0, 4.2)),
    )
    spec = load_vehicle_spec(veh_path)
    assert spec.min_battery_ocv_v == pytest.approx(3.2, abs=1e-4)
    assert spec.min_valid_bus_voltage_v < 2.0

    dt_us = 10_000
    n = 250
    ts = (1_000_000 + np.arange(n, dtype=np.int64) * dt_us).astype(np.uint64)
    rpm_hov = math.sqrt((spec.base_mass_kg * GRAVITY_M_S2 / 4.0) / 4e-8)
    p_mech_each = 0.03 * 4e-8 * (rpm_hov**2) * (rpm_hov / RPM_PER_RAD_S)
    v_1s = 3.7
    i_each = p_mech_each / (0.65 * v_1s)

    log_1s = write_synthetic_ulog(
        tmp_path / "flight_1s.ulg",
        params={
            "CA_ROTOR_COUNT": 4,
            "BAT1_N_CELLS": 1,
            "PWM_MAIN_FUNC1": 101,
            "PWM_MAIN_FUNC2": 102,
            "PWM_MAIN_FUNC3": 103,
            "PWM_MAIN_FUNC4": 104,
            "PWM_MAIN_MIN1": 1000.0,
            "PWM_MAIN_MAX1": 2000.0,
        },
        topics=[
            (
                "vehicle_local_position",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("float", "x", 1),
                    ("float", "y", 1),
                    ("float", "z", 1),
                    ("float", "vx", 1),
                    ("float", "vy", 1),
                    ("float", "vz", 1),
                ],
                {
                    "timestamp": ts,
                    "x": np.zeros(n, dtype=np.float32),
                    "y": np.zeros(n, dtype=np.float32),
                    "z": np.full(n, -4.0, dtype=np.float32),
                    "vx": np.zeros(n, dtype=np.float32),
                    "vy": np.zeros(n, dtype=np.float32),
                    "vz": np.zeros(n, dtype=np.float32),
                },
            ),
            (
                "vehicle_attitude",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"q[{i}]", 1) for i in range(4)]],
                {
                    "timestamp": ts,
                    "q[0]": np.ones(n, dtype=np.float32),
                    "q[1]": np.zeros(n, dtype=np.float32),
                    "q[2]": np.zeros(n, dtype=np.float32),
                    "q[3]": np.zeros(n, dtype=np.float32),
                },
            ),
            (
                "vehicle_angular_velocity",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"xyz[{i}]", 1) for i in range(3)]],
                {"timestamp": ts, **{f"xyz[{i}]": np.zeros(n, dtype=np.float32) for i in range(3)}},
            ),
            (
                "vehicle_acceleration",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"xyz[{i}]", 1) for i in range(3)]],
                {
                    "timestamp": ts,
                    "xyz[0]": np.zeros(n, dtype=np.float32),
                    "xyz[1]": np.zeros(n, dtype=np.float32),
                    "xyz[2]": np.full(n, -GRAVITY_M_S2, dtype=np.float32),
                },
            ),
            (
                "actuator_outputs",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"output[{i}]": np.full(n, 1550.0, dtype=np.float32) for i in range(4)}},
            ),
            (
                "esc_status",
                0,
                esc_topic_fields(4),
                {
                    "timestamp": ts,
                    **{f"esc[{i}].esc_rpm": np.full(n, round(rpm_hov), dtype=np.int32) for i in range(4)},
                    **{f"esc[{i}].esc_voltage": np.full(n, v_1s, dtype=np.float32) for i in range(4)},
                    **{f"esc[{i}].esc_current": np.full(n, i_each, dtype=np.float32) for i in range(4)},
                },
            ),
            (
                "battery_status",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("float", "voltage_v", 1),
                    ("float", "current_a", 1),
                    ("uint8_t", "cell_count", 1),
                ],
                {
                    "timestamp": ts,
                    "voltage_v": np.full(n, v_1s, dtype=np.float32),
                    "current_a": np.full(n, 4.0 * i_each, dtype=np.float32),
                    "cell_count": np.ones(n, dtype=np.uint8),
                },
            ),
        ],
    )
    cfg_1s = recover_flight_config(log_1s)
    assert cfg_1s.battery_pack_ids == (0,)
    assert cfg_1s.battery_n_cells == (1,)
    hov_1s = estimate_hover(log_1s, config=cfg_1s, spec=spec)
    assert hov_1s.is_free_flight is True
    assert hov_1s.battery_power_efficiency is not None and hov_1s.battery_power_efficiency == pytest.approx(
        0.65, abs=0.02
    )
    win_1s = slice_flying_windows(log_1s, spec=spec, config=cfg_1s)
    assert win_1s is not None and win_1s.bus_voltage_v is not None
    assert float(np.median(win_1s.bus_voltage_v)) == pytest.approx(v_1s, abs=1e-3)


def test_pwm_bank_selection_ignores_wider_aux_servos_and_falls_back_on_ambiguous_bank(tmp_path: Path) -> None:
    """``extract_command_trace`` keeps main motors over wider auxiliary servos and falls back when bank identity is ambiguous."""
    ts = (1_000_000 + np.arange(40, dtype=np.int64) * 10_000).astype(np.uint64)
    ramp = np.linspace(0.0, 1.0, ts.size)

    # Main motors vary 1300..1600 microseconds (0.3..0.6); auxiliary servos vary wider 1000..2000 microseconds (0.0..1.0).
    bank_log = write_synthetic_ulog(
        tmp_path / "main_vs_aux.ulg",
        params={
            "CA_ROTOR_COUNT": 4,
            **{f"PWM_MAIN_FUNC{i}": 100 + i for i in range(1, 5)},
            **{f"PWM_MAIN_MIN{i}": 1000.0 for i in range(1, 5)},
            **{f"PWM_MAIN_MAX{i}": 2000.0 for i in range(1, 5)},
        },
        topics=[
            (
                "actuator_outputs",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"output[{i}]": (1300.0 + 300.0 * ramp).astype(np.float32) for i in range(4)}},
            ),
            (
                "actuator_outputs",
                1,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"output[{i}]": (1000.0 + 1000.0 * ramp).astype(np.float32) for i in range(4)}},
            ),
            (
                "actuator_motors",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"control[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"control[{i}]": (0.3 + 0.3 * ramp).astype(np.float32) for i in range(4)}},
            ),
        ],
    )
    cfg = recover_flight_config(bank_log, pwm_prefixes=("PWM_MAIN",))
    trace = extract_command_trace(load_ulog(bank_log), cfg)
    assert trace is not None and trace[2] == "actuator_outputs"
    np.testing.assert_allclose(trace[1][:, 0], 0.3 + 0.3 * ramp, atol=1e-4)

    # Custom PWM prefix with two PWM-range output banks and valid actuator_motors falls back to actuator_motors.
    custom_log = write_synthetic_ulog(
        tmp_path / "custom_bank.ulg",
        params={
            "CA_ROTOR_COUNT": 4,
            **{f"CUSTOM_PWM_FUNC{i}": 100 + i for i in range(1, 5)},
            **{f"CUSTOM_PWM_MIN{i}": 1000.0 for i in range(1, 5)},
            **{f"CUSTOM_PWM_MAX{i}": 2000.0 for i in range(1, 5)},
        },
        topics=[
            (
                "actuator_outputs",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"output[{i}]": (1050.0 + 900.0 * ramp).astype(np.float32) for i in range(4)}},
            ),
            (
                "actuator_outputs",
                1,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"output[{i}]": (1100.0 + 800.0 * ramp).astype(np.float32) for i in range(4)}},
            ),
            (
                "actuator_motors",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"control[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"control[{i}]": (0.4 + 0.2 * ramp).astype(np.float32) for i in range(4)}},
            ),
        ],
    )
    cfg_custom = recover_flight_config(custom_log, pwm_prefixes=("CUSTOM_PWM",))
    trace_custom = extract_command_trace(load_ulog(custom_log), cfg_custom)
    assert trace_custom is not None and trace_custom[2] == "actuator_motors"
    np.testing.assert_allclose(trace_custom[1][:, 0], 0.4 + 0.2 * ramp, atol=1e-4)


def test_esc_actuator_function_reordering_signed_rpm_and_bracketing_flags(tmp_path: Path) -> None:
    """Hover estimation honors ``actuator_function`` ordering, handles signed negative RPM, and checks bracketing validity flags."""
    veh_path = quad.author(tmp_path / "quad.usda", diagonal=True)
    spec = load_vehicle_spec(veh_path)
    # Build hover log with positive forward CG (+0.03 m), swapped ESC slots 0 & 1 via actuator_function, and signed RPM.
    true_cg = (0.03, 0.0)
    rx = np.asarray([xy[0] for xy in spec.rotor_xy_frd_m])
    ry = np.asarray([xy[1] for xy in spec.rotor_xy_frd_m])
    a_mat = np.vstack([np.ones(4), rx, ry])
    t_vert, *_ = np.linalg.lstsq(
        a_mat,
        np.array([spec.base_mass_kg * GRAVITY_M_S2, spec.base_mass_kg * GRAVITY_M_S2 * true_cg[0], 0.0]),
        rcond=None,
    )
    rpm_logical = np.sqrt(t_vert / np.asarray(spec.per_rotor_ct0))
    # Alternate spin signs matching signed PX4 ESC telemetry: [+, -, +, -].
    rpm_signed = rpm_logical * np.array([1.0, -1.0, 1.0, -1.0])
    v_logical = np.array([23.2, 24.4, 23.8, 24.0])
    p_mech = np.asarray(spec.per_rotor_cd0) * t_vert * (rpm_logical / RPM_PER_RAD_S)
    i_logical = p_mech / (0.65 * v_logical)

    n = 120
    ts = (1_000_000 + np.arange(n, dtype=np.int64) * 10_000).astype(np.uint64)
    # Swap logical motor 0 (front-right, +x) and logical motor 1 (rear-left, -x) in ESC slots 0 and 1.
    slot_to_motor = (1, 0, 2, 3)
    esc_fields: list[tuple[str, str, int]] = [("uint64_t", "timestamp", 1)]
    esc_data: dict[str, np.ndarray] = {"timestamp": ts}
    for slot, m_idx in enumerate(slot_to_motor):
        esc_fields.extend(
            [
                ("int32_t", f"esc[{slot}].esc_rpm", 1),
                ("float", f"esc[{slot}].esc_voltage", 1),
                ("float", f"esc[{slot}].esc_current", 1),
                ("uint8_t", f"esc[{slot}].actuator_function", 1),
            ]
        )
        esc_data[f"esc[{slot}].esc_rpm"] = np.full(n, round(rpm_signed[m_idx]), dtype=np.int32)
        esc_data[f"esc[{slot}].esc_voltage"] = np.full(n, v_logical[m_idx], dtype=np.float32)
        esc_data[f"esc[{slot}].esc_current"] = np.full(n, i_logical[m_idx], dtype=np.float32)
        esc_data[f"esc[{slot}].actuator_function"] = np.full(n, 101 + m_idx, dtype=np.uint8)

    esc_log = write_synthetic_ulog(
        tmp_path / "swapped_signed_esc.ulg",
        params={
            "PWM_MAIN_FUNC1": 101,
            "PWM_MAIN_FUNC2": 102,
            "PWM_MAIN_FUNC3": 103,
            "PWM_MAIN_FUNC4": 104,
            "PWM_MAIN_MIN1": 1000.0,
            "PWM_MAIN_MAX1": 2000.0,
        },
        topics=[
            (
                "vehicle_local_position",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("float", "x", 1),
                    ("float", "y", 1),
                    ("float", "z", 1),
                    ("float", "vx", 1),
                    ("float", "vy", 1),
                    ("float", "vz", 1),
                    ("uint8_t", "xy_valid", 1),
                    ("uint8_t", "z_valid", 1),
                    ("uint8_t", "v_xy_valid", 1),
                    ("uint8_t", "v_z_valid", 1),
                ],
                {
                    "timestamp": ts,
                    "x": np.zeros(n, dtype=np.float32),
                    "y": np.zeros(n, dtype=np.float32),
                    "z": np.full(n, -5.0, dtype=np.float32),
                    "vx": np.zeros(n, dtype=np.float32),
                    "vy": np.zeros(n, dtype=np.float32),
                    "vz": np.zeros(n, dtype=np.float32),
                    "xy_valid": np.ones(n, dtype=np.uint8),
                    "z_valid": np.ones(n, dtype=np.uint8),
                    "v_xy_valid": np.ones(n, dtype=np.uint8),
                    "v_z_valid": np.ones(n, dtype=np.uint8),
                },
            ),
            (
                "vehicle_attitude",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"q[{i}]", 1) for i in range(4)]],
                {
                    "timestamp": ts,
                    "q[0]": np.ones(n, dtype=np.float32),
                    "q[1]": np.zeros(n, dtype=np.float32),
                    "q[2]": np.zeros(n, dtype=np.float32),
                    "q[3]": np.zeros(n, dtype=np.float32),
                },
            ),
            (
                "vehicle_angular_velocity",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"xyz[{i}]", 1) for i in range(3)]],
                {"timestamp": ts, **{f"xyz[{i}]": np.zeros(n, dtype=np.float32) for i in range(3)}},
            ),
            (
                "vehicle_acceleration",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"xyz[{i}]", 1) for i in range(3)]],
                {
                    "timestamp": ts,
                    "xyz[0]": np.zeros(n, dtype=np.float32),
                    "xyz[1]": np.zeros(n, dtype=np.float32),
                    "xyz[2]": np.full(n, -GRAVITY_M_S2, dtype=np.float32),
                },
            ),
            (
                "actuator_outputs",
                0,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"output[{i}]": np.full(n, 1600.0, dtype=np.float32) for i in range(4)}},
            ),
            ("esc_status", 0, esc_fields, esc_data),
        ],
    )
    cfg = recover_flight_config(esc_log)
    assert cfg.rotor_count == 4
    est = estimate_hover(esc_log, config=cfg, spec=spec)
    assert est.is_free_flight is True
    assert est.mass_kg == pytest.approx(spec.base_mass_kg, abs=0.01)
    assert est.cg_offset_frd_m is not None
    # Swapped ESC slots without actuator_function decoding would invert the CG sign to -0.03 m.
    assert est.cg_offset_frd_m[0] == pytest.approx(true_cg[0], abs=0.002)
    assert est.per_rotor_rpm_median is not None
    np.testing.assert_allclose(est.per_rotor_rpm_median, rpm_logical, atol=2.0)
    assert est.per_rotor_power_mech_w is not None and all(p > 0.0 for p in est.per_rotor_power_mech_w)

    # Window slicing reorders ESC voltages and normalizes signed RPM magnitudes consistently.
    win = slice_flying_windows(esc_log, spec=spec, config=cfg)
    assert win is not None and win.rotor_rpm is not None and win.bus_voltage_v is not None
    np.testing.assert_allclose(win.rotor_rpm[0, 0], rpm_logical, atol=2.0)
    np.testing.assert_allclose(win.bus_voltage_v[0, 0], v_logical, atol=1e-3)

    # Bracketing estimator validity flags reject samples straddling a valid-to-invalid change.
    lp_u = load_ulog(esc_log)
    lp_topic = next(t for t in lp_u.data_list if t.name == "vehicle_local_position")
    vxy = lp_topic.data["v_xy_valid"].copy()
    vxy[10:] = 0
    lp_topic.data["v_xy_valid"] = vxy
    t_mid = (float(lp_topic.data["timestamp"][9]) + float(lp_topic.data["timestamp"][10])) * 0.5e-6
    t_before = (float(lp_topic.data["timestamp"][8]) + float(lp_topic.data["timestamp"][9])) * 0.5e-6
    mask = _airborne_valid_mask_at(np.array([t_before, t_mid]), lp_topic, None, None, 0.0, 1.0, 0.5)
    assert bool(mask[0]) is True and bool(mask[1]) is False


def test_single_aux_bank_rejected_causal_motor_timestamps_empty_esc_and_ca_bounds(tmp_path: Path) -> None:
    """Single mismatched auxiliary bank falls back to ``actuator_motors``, uses publication timestamps, ignores empty ``esc_status``, and bounds ``CA_ROTOR_COUNT``."""
    ts = (1_000_000 + np.arange(40, dtype=np.int64) * 10_000).astype(np.uint64)
    ts_sample = ts - np.uint64(5_000)
    ramp = np.linspace(0.0, 1.0, ts.size)

    # Single actuator_outputs instance with multi_id=1 (auxiliary servos) must not match verified PWM_MAIN bank;
    # fallback actuator_motors must use causal publication timestamp rather than timestamp_sample.
    single_aux_log = write_synthetic_ulog(
        tmp_path / "single_aux_main_params.ulg",
        params={
            "THR_MDL_FAC": 0.0,
            **{f"PWM_MAIN_FUNC{i}": 100 + i for i in range(1, 5)},
            **{f"PWM_MAIN_MIN{i}": 1000.0 for i in range(1, 5)},
            **{f"PWM_MAIN_MAX{i}": 2000.0 for i in range(1, 5)},
        },
        topics=[
            (
                "actuator_outputs",
                1,
                [("uint64_t", "timestamp", 1), *[("float", f"output[{i}]", 1) for i in range(4)]],
                {"timestamp": ts, **{f"output[{i}]": (1000.0 + 1000.0 * ramp).astype(np.float32) for i in range(4)}},
            ),
            (
                "actuator_motors",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("uint64_t", "timestamp_sample", 1),
                    *[("float", f"control[{i}]", 1) for i in range(4)],
                ],
                {
                    "timestamp": ts,
                    "timestamp_sample": ts_sample,
                    **{f"control[{i}]": (0.25 + 0.35 * ramp).astype(np.float32) for i in range(4)},
                },
            ),
            (
                "esc_status",
                0,
                [
                    ("uint64_t", "timestamp", 1),
                    ("uint8_t", "esc_count", 1),
                    *[("int32_t", f"esc[{i}].esc_rpm", 1) for i in range(8)],
                ],
                {
                    "timestamp": ts,
                    "esc_count": np.zeros(ts.size, dtype=np.uint8),
                    **{f"esc[{i}].esc_rpm": np.zeros(ts.size, dtype=np.int32) for i in range(8)},
                },
            ),
        ],
    )
    cfg = recover_flight_config(single_aux_log)
    # Empty 8-slot esc_status (esc_count=0) must not shadow 4 verified motor functions.
    assert cfg.rotor_count == 4
    ulog_obj = load_ulog(single_aux_log)
    esc_topic = next(t for t in ulog_obj.data_list if t.name == "esc_status")
    assert _resolve_esc_channel_indices(esc_topic, (0, 1, 2, 3)) is None

    trace = extract_command_trace_us(ulog_obj, cfg)
    assert trace is not None
    t_cmd_us, u_cmd, src = trace
    assert src == "actuator_motors"
    np.testing.assert_array_equal(t_cmd_us, ts.astype(np.int64))
    np.testing.assert_allclose(u_cmd[:, 0], 0.25 + 0.35 * ramp, atol=1e-5)

    # Unbounded or negative CA_ROTOR_COUNT fails cleanly before allocating count-sized lists.
    for bad_count in (-1, 13, 1_000_000):
        bad_log = write_synthetic_ulog(
            tmp_path / f"bad_ca_{bad_count}.ulg",
            params={"CA_ROTOR_COUNT": bad_count},
            topics=[
                (
                    "vehicle_local_position",
                    0,
                    [("uint64_t", "timestamp", 1), ("float", "z", 1)],
                    {"timestamp": ts, "z": np.full(ts.size, -5.0, dtype=np.float32)},
                ),
            ],
        )
        with pytest.raises(ValueError, match="CA_ROTOR_COUNT"):
            recover_flight_config(bad_log)


def test_hover_3d_canted_moment_balance_zero_cd_implicit_battery_and_json_spec(tmp_path: Path) -> None:
    """Covers 3D hover CG moment balance, zero ``nexus:cd`` power checks, implicit single-battery wiring, and JSON ``VehicleSpec.to_dict``."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    # 1. Single battery where only rotor 0 explicitly authors inputs:bus_voltage still wires rotors 1..3 implicitly,
    #    and rotors without nexus:cd (default 0.0) don't trip low_power_consistency_ratio.
    zero_cd_path = author_nested_multirotor(
        tmp_path / "implicit_bat_zero_cd.usda",
        cant_deg=0.0,
        battery_specs=(("MainBattery", ()),),
    )
    stage = Usd.Stage.Open(str(zero_cd_path))
    bat_prim = stage.GetPrimAtPath("/multirotor/Power/MainBattery")
    bat_prim.RemoveProperty("nexus:inputs:bus_current")
    for idx in range(4):
        rprim = stage.GetPrimAtPath(f"/multirotor/Geometry/airframe/rotor_{idx + 1}")
        rprim.RemoveProperty("nexus:inputs:bus_voltage")
        rprim.GetAttribute("nexus:cd").Set(0.0)
    # Only rotor 0 explicitly connects to MainBattery; rotors 1..3 rely on single-battery implicit wiring.
    r0 = stage.GetPrimAtPath("/multirotor/Geometry/airframe/rotor_1")
    r0.CreateRelationship("nexus:inputs:bus_voltage").SetTargets([Sdf.Path("/multirotor/Power/MainBattery")])
    stage.GetRootLayer().Save()

    spec_zero_cd = load_vehicle_spec(zero_cd_path)
    assert spec_zero_cd.battery_rotor_groups == ((0, 1, 2, 3),)
    assert all(cd == 0.0 for cd in spec_zero_cd.per_rotor_cd0)

    n = 40
    ts = (1_000_000 + np.arange(n, dtype=np.int64) * 20_000).astype(np.uint64)
    rpm_hov = math.sqrt(spec_zero_cd.base_mass_kg * GRAVITY_M_S2 / sum(spec_zero_cd.per_rotor_ct0))
    esc_fields = esc_topic_fields(4)
    esc_data = {
        "timestamp": ts,
        **{f"esc[{i}].esc_rpm": np.full(n, round(rpm_hov), dtype=np.int32) for i in range(4)},
        **{f"esc[{i}].esc_voltage": np.full(n, 24.0, dtype=np.float32) for i in range(4)},
        **{f"esc[{i}].esc_current": np.full(n, 10.0, dtype=np.float32) for i in range(4)},
    }
    zero_cd_log = write_synthetic_ulog(
        tmp_path / "zero_cd_hover.ulg",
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
                    "timestamp": ts,
                    "z": np.full(n, -10.0, dtype=np.float32),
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
            ("esc_status", 0, esc_fields, esc_data),
        ],
    )
    est_zero_cd = estimate_hover(zero_cd_log, spec=spec_zero_cd)
    assert est_zero_cd.is_free_flight is True
    assert "low_power_consistency_ratio" not in est_zero_cd.anomalies
    assert est_zero_cd.per_rotor_power_mech_w is None
    assert est_zero_cd.per_rotor_power_ratio is None

    # 2. Full 3D hover moment balance accounts for horizontal cant thrust at differing hub heights.
    canted_path = tmp_path / "canted_heights.usda"
    st_c = Usd.Stage.CreateNew(str(canted_path))
    UsdGeom.SetStageUpAxis(st_c, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st_c, 1.0)
    root_c = UsdGeom.Xform.Define(st_c, "/Craft").GetPrim()
    st_c.SetDefaultPrim(root_c)
    UsdPhysics.ArticulationRootAPI.Apply(root_c)
    body_g = UsdGeom.Cube.Define(st_c, "/Craft/body")
    body_g.GetSizeAttr().Set(0.2)
    bp = body_g.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(bp)
    UsdPhysics.CollisionAPI.Apply(bp)
    bm = UsdPhysics.MassAPI.Apply(bp)
    bm.GetMassAttr().Set(2.4)
    bm.GetDiagonalInertiaAttr().Set(Gf.Vec3f(0.04, 0.04, 0.07))
    # Front rotors mounted high (z_frd = -0.30) and pitched forward 20 deg; rear rotors low (z_frd = +0.10) upright.
    rotor_defs = [
        (0.30, 0.30, -0.30, 0.0, -20.0),
        (-0.30, 0.30, 0.10, 180.0, 0.0),
        (-0.30, -0.30, 0.10, 0.0, 0.0),
        (0.30, -0.30, -0.30, 180.0, 20.0),
    ]
    for idx, (rx, ry, rz, rot_x, rot_y) in enumerate(rotor_defs):
        rp_path = f"/Craft/rotor_{idx}"
        rg = UsdGeom.Cylinder.Define(st_c, rp_path)
        rg.GetRadiusAttr().Set(0.12)
        rg.GetHeightAttr().Set(0.01)
        rg.AddTranslateOp().Set(Gf.Vec3d(rx, ry, rz))
        if rot_y != 0.0:
            rg.AddRotateYOp().Set(rot_y)
        if rot_x != 0.0:
            rg.AddRotateXOp().Set(rot_x)
        rp = rg.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(rp)
        rm = UsdPhysics.MassAPI.Apply(rp)
        rm.GetMassAttr().Set(0.15)
        rm.GetDiagonalInertiaAttr().Set(Gf.Vec3f(8e-5, 8e-5, 1.5e-4))
        rp.AddAppliedSchema("NexusPropellerAPI")
        rp.CreateAttribute("nexus:ct", Sdf.ValueTypeNames.Float).Set(1.5e-6)
        rp.CreateAttribute("nexus:cd", Sdf.ValueTypeNames.Float).Set(0.03)
        rp.AddAppliedSchema("NexusEscAPI")
        rp.CreateAttribute("nexus:channel", Sdf.ValueTypeNames.Int).Set(idx)
        rp.CreateAttribute("nexus:idleDuty", Sdf.ValueTypeNames.Float).Set(0.08)
        rp.CreateAttribute("nexus:maxDuty", Sdf.ValueTypeNames.Float).Set(0.85)
        rp.CreateAttribute("nexus:busVoltage", Sdf.ValueTypeNames.Float).Set(24.0)
        rp.CreateAttribute("nexus:throttleMode", Sdf.ValueTypeNames.String).Set("voltage_compensated")
        rp.CreateAttribute("nexus:nominalVoltage", Sdf.ValueTypeNames.Float).Set(24.0)
        rp.AddAppliedSchema("NexusMotorAPI")
        rp.CreateAttribute("nexus:kv", Sdf.ValueTypeNames.Float).Set(240.0)
        rp.CreateAttribute("nexus:resistance", Sdf.ValueTypeNames.Float).Set(0.06)
        rp.CreateAttribute("nexus:currentLimit", Sdf.ValueTypeNames.Float).Set(60.0)
        j = UsdPhysics.RevoluteJoint.Define(st_c, f"/Craft/rotor_{idx}_joint")
        j.CreateBody0Rel().SetTargets(["/Craft/body"])
        j.CreateBody1Rel().SetTargets([rp_path])
        j.CreateAxisAttr("Z")
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(rx, ry, rz))
        j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        q_rot = Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), rot_y) * Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), rot_x)
        q_quat = q_rot.GetQuat()
        j.CreateLocalRot0Attr().Set(Gf.Quatf(float(q_quat.GetReal()), Gf.Vec3f(*q_quat.GetImaginary())))
        j.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    st_c.GetRootLayer().Save()

    spec_c = load_vehicle_spec(canted_path)
    pos_c = np.asarray([r.position_frd_m for r in spec_c.rotors], dtype=np.float64)
    tdir_c = np.asarray([r.thrust_dir_frd for r in spec_c.rotors], dtype=np.float64)
    assert abs(tdir_c[0, 0]) > 0.3
    z_cg_true = (
        spec_c.base_body_mass_kg * spec_c.base_com_frd_m[2] + spec_c.non_base_mass_moment_z_frd_kg_m
    ) / spec_c.base_mass_kg
    true_cg = (0.04, -0.025)
    # Solve exact 3D hover equilibrium: sum(Fz) = -mg, sum((r_i - r_cg) x F_i)_xy = 0, symmetric yaw balance.
    a_eq = np.array(
        [
            tdir_c[:, 2],
            (pos_c[:, 0] - true_cg[0]) * tdir_c[:, 2] - (pos_c[:, 2] - z_cg_true) * tdir_c[:, 0],
            (pos_c[:, 1] - true_cg[1]) * tdir_c[:, 2] - (pos_c[:, 2] - z_cg_true) * tdir_c[:, 1],
            np.array([1.0, -1.0, 1.0, -1.0]),
        ],
        dtype=np.float64,
    )
    b_eq = np.array([-spec_c.base_mass_kg * GRAVITY_M_S2, 0.0, 0.0, 0.0], dtype=np.float64)
    t_eq = np.linalg.solve(a_eq, b_eq)
    assert np.all(t_eq > 0.0)
    rpm_eq = np.sqrt(t_eq / np.asarray(spec_c.per_rotor_ct0, dtype=np.float64))
    # Confirm 2D XY-only formula errs by > 0.03 m on this canted geometry.
    fz_eq = t_eq * tdir_c[:, 2]
    xy_only_cg_x = float((fz_eq @ pos_c[:, 0]) / np.sum(fz_eq))
    assert abs(xy_only_cg_x - true_cg[0]) > 0.03

    esc_c_f = esc_topic_fields(4)
    p_mech_eq = np.asarray(spec_c.per_rotor_cd0) * t_eq * (rpm_eq / RPM_PER_RAD_S)
    esc_c_d = {
        "timestamp": ts,
        **{f"esc[{i}].esc_rpm": np.full(n, round(float(rpm_eq[i])), dtype=np.int32) for i in range(4)},
        **{f"esc[{i}].esc_voltage": np.full(n, 24.0, dtype=np.float32) for i in range(4)},
        **{f"esc[{i}].esc_current": np.full(n, float(p_mech_eq[i] / (0.6 * 24.0)), dtype=np.float32) for i in range(4)},
    }
    canted_log = write_synthetic_ulog(
        tmp_path / "canted_hover.ulg",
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
                    "timestamp": ts,
                    "z": np.full(n, -10.0, dtype=np.float32),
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
            ("esc_status", 0, esc_c_f, esc_c_d),
        ],
    )
    est_c = estimate_hover(canted_log, spec=spec_c)
    assert est_c.is_free_flight is True
    assert est_c.cg_offset_frd_m is not None
    assert est_c.cg_offset_frd_m[0] == pytest.approx(true_cg[0], abs=1e-3)
    assert est_c.cg_offset_frd_m[1] == pytest.approx(true_cg[1], abs=1e-3)

    # 3. VehicleSpec.to_dict() stays JSON-serializable even when loaded with a live Catalog object.
    live_cat = Catalog.from_dict({"vehicles": {"local_q": {"usd": {"path": str(zero_cd_path)}}}})
    spec_live_cat = load_vehicle_spec("local_q", catalog=live_cat)
    encoded_live = json.dumps(spec_live_cat.to_dict())
    decoded_live = json.loads(encoded_live)
    assert decoded_live["vehicle"] == "local_q"
    assert isinstance(decoded_live["catalog"], str)

    spec_default_cat = load_vehicle_spec(zero_cd_path, catalog=load_catalog())
    assert json.loads(json.dumps(spec_default_cat.to_dict()))["default_prim"] == "multirotor"
