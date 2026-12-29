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
    rpy_to_ned_quat_wxyz,
    serialize_rollout_to_ulog,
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
