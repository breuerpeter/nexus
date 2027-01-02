"""CPU unit tests for selectable multirotor action adapters without Isaac Lab."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import warp as wp

RL_SRC = str(Path(__file__).resolve().parents[2] / "nexus-rl/src")
if RL_SRC not in sys.path:
    sys.path.insert(0, RL_SRC)

from nexus_rl.action_adapters import ACTION_MODES, ActionAdapter, ActionModeCfg  # noqa: E402

from nexus_uav._src.vehicle.commands.esc import Escs  # noqa: E402
from nexus_uav.examples._lib import CtbrParams  # noqa: E402


def _quad_allocation(thrust_sign: float = -1.0) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric X-quad allocation matrix B and pseudo-inverse for 0.2 m arms and cd=0.05."""
    arm, cd = 0.2, 0.05
    pos = np.array([[arm, arm, 0.0], [-arm, -arm, 0.0], [arm, -arm, 0.0], [-arm, arm, 0.0]], dtype=np.float64)
    spins = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    B = np.zeros((4, 4), dtype=np.float64)
    B[0, :] = 1.0
    B[1, :] = thrust_sign * pos[:, 1]
    B[2, :] = thrust_sign * (-pos[:, 0])
    B[3, :] = cd * spins
    return B, np.linalg.pinv(B)


def _make_adapter(
    mode: str,
    *,
    thrust_sign: float = -1.0,
    rpm_max_host: np.ndarray | None = None,
    rate_gain: float = 10.0,
    omega_max: float = 6.0,
    **cfg_kw,
) -> tuple[ActionAdapter, np.ndarray]:
    B, B_inv = _quad_allocation(thrust_sign)
    kf_host = np.full(4, 2.0e-5, dtype=np.float64)
    lines_host = np.tile(np.array([1.0e-3, 0.0, 0.0], dtype=np.float64), (4, 1))
    rpm_arr = (
        np.asarray(rpm_max_host, dtype=np.float64)
        if rpm_max_host is not None
        else np.full(4, 1000.0 * 60.0 / (2.0 * math.pi), dtype=np.float64)
    )
    p = CtbrParams()
    p.thrust_to_weight, p.weight, p.thrust_sign = 2.0, 20.0, float(thrust_sign)
    p.omega_max, p.rate_gain, p.inertia, p.gyro_ff = float(omega_max), float(rate_gain), wp.vec3(0.02, 0.02, 0.04), 0.0
    adapter = ActionAdapter(
        ActionModeCfg(mode=mode, **cfg_kw),
        num_envs=2,
        num_rotors=4,
        B_inv=wp.array(B_inv.astype(np.float32), dtype=float, device="cpu"),
        B_inv_host=B_inv,
        kf=wp.array(kf_host.astype(np.float32), dtype=float, device="cpu"),
        lines=wp.array(lines_host.astype(np.float32), dtype=wp.vec3, device="cpu"),
        kf_host=kf_host,
        rpm_max_host=rpm_arr,
        ctbr_params=p,
        gravity=9.81,
        device="cpu",
    )
    return adapter, B


def _eval_cmd(adapter: ActionAdapter, act: np.ndarray, *, quat=None, lin_vel=None, omega=None) -> np.ndarray:
    a_np = np.asarray(act, dtype=np.float32)
    n, nr = adapter.num_envs, adapter.num_rotors
    a_2d = wp.array(a_np, dtype=float, device="cpu")
    a_v4 = wp.array(a_np, dtype=wp.vec4, device="cpu") if a_np.shape[1] == 4 else None
    q = wp.array(np.tile(np.array(quat or [1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1)), dtype=wp.quat, device="cpu")  # fmt: skip
    lv = wp.array(np.tile(np.array(lin_vel or [0.0, 0.0, 0.0], dtype=np.float32), (n, 1)), dtype=wp.vec3, device="cpu")
    om = wp.array(np.tile(np.array(omega or [0.0, 0.0, 0.0], dtype=np.float32), (n, 1)), dtype=wp.vec3, device="cpu")
    out = wp.zeros((n, nr), dtype=float, device="cpu")
    adapter.to_rotor_commands(a_2d, a_v4, q, lv, om, out)
    return out.numpy()


@pytest.mark.usefixtures("warp_cpu")
def test_action_adapters_match_hand_calculated_physics_and_limits() -> None:
    """All four action modes check cfg bounds and match analytical thrust, torque, and velocity mappings."""
    if importlib.util.find_spec("isaaclab") is None:
        assert "isaaclab" not in sys.modules
    assert set(ACTION_MODES) == {"ctbr", "srt", "force_torque", "velocity"}
    for kw in (
        {"mode": "invalid"}, {"max_torque_xy": 0.0}, {"max_torque_z": -0.1}, {"max_vel_xy": -1.0},
        {"max_vel_z": 0.0}, {"max_yaw_rate": 0.0}, {"vel_kp": 0.0}, {"att_kp": -1.0},
        {"max_tilt_rad": math.pi / 2}, {"max_tilt_rad": True},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            ActionModeCfg(**kw)

    # 1. Single-Rotor Thrust (SRT) uses achievable rpm_max ceiling and emits NaN (motor off) at action -1.0.
    srt, _ = _make_adapter("srt")
    assert srt.max_rotor_thrust_host.tolist() == pytest.approx([20.0] * 4, rel=1e-5)
    cmd_srt = _eval_cmd(srt, [[-1.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0]])
    assert math.isnan(float(cmd_srt[0, 0]))
    np.testing.assert_allclose(cmd_srt[0, 1:], [math.sqrt(0.5), 1.0, 1.0], atol=1e-5)
    # Nonzero ESC idle duty (0.05 on 16 V bus): action -1.0 switches 0.0 V via Escs.write rather than spinning at idle.
    escs = Escs(channels=[0, 1, 2, 3], idle_duty=[0.05] * 4, max_duty=[1.0] * 4, device="cpu")
    bus_wp = wp.array(np.full((2, 4), 16.0, dtype=np.float32), dtype=float, device="cpu")
    volt_wp = wp.zeros((2, 4), dtype=float, device="cpu")
    escs.write(wp.array(cmd_srt.astype(np.float32), dtype=float, device="cpu"), bus_wp, volt_wp)
    v_out = volt_wp.numpy()
    assert (
        float(v_out[0, 0]) == 0.0 and float(v_out[0, 1]) > 0.0 and float(v_out[0, 2]) == pytest.approx(16.0, abs=1e-4)
    )
    # Current-limited ceiling at 800 rad/s (12.8 N) keeps midpoint command at 6.4 N rather than curve-inverted 10 N.
    srt_lim, _ = _make_adapter("srt", rpm_max_host=np.full(4, 800.0 * 60.0 / (2.0 * math.pi)))
    assert srt_lim.max_rotor_thrust_host.tolist() == pytest.approx([12.8] * 4, rel=1e-5)
    cmd_lim = _eval_cmd(srt_lim, [[0.0, 1.0, -1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    assert math.isnan(float(cmd_lim[0, 2]))
    np.testing.assert_allclose(
        cmd_lim[0, [0, 1, 3]], [math.sqrt(6.4 / 2e-5) * 1e-3, 0.8, math.sqrt(6.4 / 2e-5) * 1e-3], atol=1e-5
    )

    # 2. Force-torque: collective=0 -> 20 N total; pure +tau_x rolls via B_inv; pure +tau_z yaws.
    ft, B = _make_adapter("force_torque", max_torque_xy=0.8, max_torque_z=0.2)
    cmd_ft = _eval_cmd(ft, [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    f_hover = (cmd_ft[0] / 1.0e-3) ** 2 * 2.0e-5
    np.testing.assert_allclose(B @ f_hover, [20.0, 0.0, 0.0, 0.0], atol=1e-4)
    f_roll_yaw = (cmd_ft[1] / 1.0e-3) ** 2 * 2.0e-5
    np.testing.assert_allclose(B @ f_roll_yaw, [20.0, 0.8, 0.0, 0.2], atol=1e-4)
    # Auto-derived torque limits from B_inv column headroom: symmetric [20]*4 -> (2.0, 0.5).
    ft_auto, _ = _make_adapter("force_torque")
    assert ft_auto.max_torque_xy == pytest.approx(2.0, rel=1e-5)
    assert ft_auto.max_torque_z == pytest.approx(0.5, rel=1e-5)
    # Asymmetric ceilings [6, 10, 10, 10] N bound rotor 0 headroom to 1 N -> tx = 0.5 * (1 / 1.25) = 0.4 N*m,
    # so full roll and pitch keep every allocated rotor thrust inside [0, max_thrust].
    ceilings = np.array([6.0, 10.0, 10.0, 10.0], dtype=np.float64)
    rpm_asym = np.sqrt(ceilings / 2.0e-5) * 60.0 / (2.0 * math.pi)
    ft_asym, B_asym = _make_adapter("force_torque", rpm_max_host=rpm_asym)
    assert ft_asym.max_torque_xy == pytest.approx(0.4, rel=1e-5)
    cmd_asym = _eval_cmd(ft_asym, [[0.0, -1.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0]])
    for row in cmd_asym:
        f_row = (row / 1.0e-3) ** 2 * 2.0e-5
        assert np.all(f_row >= -1e-4) and np.all(f_row <= ceilings + 1e-4)
        assert float((B_asym @ f_row)[0]) == pytest.approx(20.0, abs=1e-3)
    # Micro-quad torque limits stay unfloored below 1e-3 N*m, and zero hover authority rejects auto force_torque.
    B_micro = np.array(
        [[1.0, 1.0, 1.0, 1.0], [-0.05, 0.05, 0.05, -0.05], [0.05, -0.05, 0.05, -0.05], [0.005, 0.005, -0.005, -0.005]]
    )
    B_micro_inv = np.linalg.pinv(B_micro)
    kf_m = np.full(4, 1.0e-6, dtype=np.float64)
    lines_m = np.tile(np.array([1.0e-3, 0.0, 0.0], dtype=np.float64), (4, 1))
    rpm_m = np.full(4, math.sqrt(0.12 / 1.0e-6) * 60.0 / (2.0 * math.pi), dtype=np.float64)
    pm = CtbrParams()
    pm.thrust_to_weight, pm.weight, pm.thrust_sign = 2.0, 0.4, -1.0
    pm.omega_max, pm.rate_gain, pm.inertia, pm.gyro_ff = 6.0, 10.0, wp.vec3(1e-4, 1e-4, 2e-4), 0.0
    ft_micro = ActionAdapter(
        ActionModeCfg(mode="force_torque"),
        num_envs=1,
        num_rotors=4,
        B_inv=wp.array(B_micro_inv.astype(np.float32), dtype=float, device="cpu"),
        B_inv_host=B_micro_inv,
        kf=wp.array(kf_m.astype(np.float32), dtype=float, device="cpu"),
        lines=wp.array(lines_m.astype(np.float32), dtype=wp.vec3, device="cpu"),
        kf_host=kf_m,
        rpm_max_host=rpm_m,
        ctbr_params=pm,
        gravity=9.81,
        device="cpu",
    )
    assert ft_micro.max_torque_z == pytest.approx(0.0002, rel=1e-5)
    # Underpowered rotors (ceiling 0.08 N < 0.10 N hover) have zero symmetric margin -> force_torque raises ValueError.
    rpm_low = np.full(4, math.sqrt(0.08 / 1.0e-6) * 60.0 / (2.0 * math.pi), dtype=np.float64)
    with pytest.raises(ValueError, match="hover torque authority"):
        ActionAdapter(
            ActionModeCfg(mode="force_torque"),
            num_envs=1,
            num_rotors=4,
            B_inv=wp.array(B_micro_inv.astype(np.float32), dtype=float, device="cpu"),
            B_inv_host=B_micro_inv,
            kf=wp.array(kf_m.astype(np.float32), dtype=float, device="cpu"),
            lines=wp.array(lines_m.astype(np.float32), dtype=wp.vec3, device="cpu"),
            kf_host=kf_m,
            rpm_max_host=rpm_low,
            ctbr_params=pm,
            gravity=9.81,
            device="cpu",
        )
    # Rank-deficient allocation (yaw row = 0.25 * roll row) rejects auto force_torque even with positive hover margins.
    B_coupled = B.copy()
    B_coupled[3, :] = 0.25 * B_coupled[1, :]
    B_coupled_inv = np.linalg.pinv(B_coupled)
    kf_c = np.full(4, 2.0e-5, dtype=np.float64)
    lines_c = np.tile(np.array([1.0e-3, 0.0, 0.0], dtype=np.float64), (4, 1))
    rpm_c = np.full(4, 1000.0 * 60.0 / (2.0 * math.pi), dtype=np.float64)
    pc = CtbrParams()
    pc.thrust_to_weight, pc.weight, pc.thrust_sign = 2.0, 20.0, -1.0
    pc.omega_max, pc.rate_gain, pc.inertia, pc.gyro_ff = 6.0, 10.0, wp.vec3(0.02, 0.02, 0.04), 0.0
    with pytest.raises(ValueError, match="hover torque authority"):
        ActionAdapter(
            ActionModeCfg(mode="force_torque"),
            num_envs=1,
            num_rotors=4,
            B_inv=wp.array(B_coupled_inv.astype(np.float32), dtype=float, device="cpu"),
            B_inv_host=B_coupled_inv,
            kf=wp.array(kf_c.astype(np.float32), dtype=float, device="cpu"),
            lines=wp.array(lines_c.astype(np.float32), dtype=wp.vec3, device="cpu"),
            kf_host=kf_c,
            rpm_max_host=rpm_c,
            ctbr_params=pc,
            gravity=9.81,
            device="cpu",
        )

    # 3. Collective Thrust and Body Rates (CTBR) zero rates at rest matches collective hover thrust 20 N.
    ctbr, _ = _make_adapter("ctbr")
    cmd_ctbr = _eval_cmd(ctbr, [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(cmd_ctbr[0], cmd_ft[0], atol=1e-5)

    # 4. Velocity mode: zero velocity hovers symmetrically; +X velocity hits exact tilt-clamped pitch torque in Forward Right Down (FRD) and Forward Left Up (FLU).
    expected_clamped_tau_y = 0.02 * 10.0 * 6.0 * math.sin(0.6)
    for thrust_sign, quat_upright in ((-1.0, [1.0, 0.0, 0.0, 0.0]), (1.0, [0.0, 0.0, 0.0, 1.0])):
        vel, B_frame = _make_adapter("velocity", thrust_sign=thrust_sign)
        cmd_v = _eval_cmd(vel, [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], quat=quat_upright)
        f_hov = (cmd_v[0] / 1.0e-3) ** 2 * 2.0e-5
        np.testing.assert_allclose(B_frame @ f_hov, [20.0, 0.0, 0.0, 0.0], atol=1e-4)
        f_fwd = (cmd_v[1] / 1.0e-3) ** 2 * 2.0e-5
        # Front rotors are indices 0, 2 (+X); rear rotors are indices 1, 3 (-X). Nose-down tilt raises rear over front.
        assert (f_fwd[1] + f_fwd[3]) > (f_fwd[0] + f_fwd[2]) + 0.5
        # Commanded accel 2*5=10 m/s^2 exceeds g*tan(0.6)=6.71 m/s^2, so pitch torque clamps at I_yy*g_r*att_kp*sin(0.6).
        assert abs(float((B_frame @ f_fwd)[2])) == pytest.approx(expected_clamped_tau_y, rel=1e-3)
        # Doubling max_vel_xy further past the tilt threshold yields the same clamped pitch torque.
        vel_fast, _ = _make_adapter("velocity", thrust_sign=thrust_sign, max_vel_xy=10.0)
        cmd_fast = _eval_cmd(vel_fast, [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], quat=quat_upright)
        f_fast = (cmd_fast[0] / 1.0e-3) ** 2 * 2.0e-5
        assert abs(float((B_frame @ f_fast)[2])) == pytest.approx(expected_clamped_tau_y, rel=1e-3)
    # Velocity and CTBR reject non-positive inherited rate_gain or omega_max.
    for bad_p in ({"rate_gain": 0.0}, {"omega_max": 0.0}, {"rate_gain": -1.0}):
        with pytest.raises(ValueError):
            _make_adapter("velocity", **bad_p)
    # Inverted attitude (z_cur antiparallel to z_des) produces finite, non-zero roll recovery torque.
    vel_inv, B_inv_frd = _make_adapter("velocity", thrust_sign=-1.0)
    cmd_inv = _eval_cmd(vel_inv, [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], quat=[0.0, 0.0, 0.0, 1.0])
    assert np.all(np.isfinite(cmd_inv))
    f_inv = (cmd_inv[0] / 1.0e-3) ** 2 * 2.0e-5
    assert abs(float((B_inv_frd @ f_inv)[1])) > 1e-3
    # Pure yaw-rate command in velocity mode produces positive body-Z yaw torque.
    cmd_yaw = _eval_cmd(vel_inv, [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]], quat=[1.0, 0.0, 0.0, 0.0])
    f_yp = (cmd_yaw[0] / 1.0e-3) ** 2 * 2.0e-5
    f_ym = (cmd_yaw[1] / 1.0e-3) ** 2 * 2.0e-5
    assert float((B_inv_frd @ f_yp)[3]) > 0.1 and float((B_inv_frd @ f_ym)[3]) < -0.1
    # 6-rotor Single-Rotor Thrust (SRT) adapter executes all six rotor channels with distinct commands.
    ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    B6 = np.vstack([np.ones(6), -0.25 * np.sin(ang), 0.25 * np.cos(ang), 0.05 * np.where(np.arange(6) % 2 == 0, 1.0, -1.0)])  # fmt: skip
    B6_inv = np.linalg.pinv(B6)
    kf6 = np.full(6, 2.0e-5, dtype=np.float64)
    lines6 = np.tile(np.array([0.0, 1.0e-6, 0.0], dtype=np.float64), (6, 1))
    rpm6 = np.full(6, 1000.0 * 60.0 / (2.0 * math.pi), dtype=np.float64)
    p6 = CtbrParams()
    p6.thrust_to_weight, p6.weight, p6.thrust_sign = 2.0, 30.0, -1.0
    p6.omega_max, p6.rate_gain, p6.inertia, p6.gyro_ff = 6.0, 10.0, wp.vec3(0.03, 0.03, 0.06), 0.0
    hex_srt = ActionAdapter(
        ActionModeCfg(mode="srt"), num_envs=1, num_rotors=6,
        B_inv=wp.array(B6_inv.astype(np.float32), dtype=float, device="cpu"),
        B_inv_host=B6_inv,
        kf=wp.array(kf6.astype(np.float32), dtype=float, device="cpu"),
        lines=wp.array(lines6.astype(np.float32), dtype=wp.vec3, device="cpu"),
        kf_host=kf6, rpm_max_host=rpm6, ctbr_params=p6, gravity=9.81, device="cpu",
    )  # fmt: skip
    assert hex_srt.action_dim == 6 and hex_srt.max_rotor_thrust_host.tolist() == pytest.approx([20.0] * 6, rel=1e-5)
    hex_act = np.array([[-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]], dtype=np.float32)
    hex_cmd = _eval_cmd(hex_srt, hex_act)
    # With quadratic line (0, 1e-6, 0), action -1.0 emits NaN (motor off) and positive actions yield (a + 1) / 2.
    assert math.isnan(float(hex_cmd[0, 0]))
    np.testing.assert_allclose(hex_cmd[0, 1:], (hex_act[0, 1:] + 1.0) * 0.5, atol=1e-5)
    # Runtime ActionModeCfg snapshot rejects post-construction mutation and checks host array shapes/bounds.
    src_cfg = ActionModeCfg(mode="velocity", max_vel_xy=4.0)
    _, B4_inv = _quad_allocation(-1.0)
    kf4 = np.full(4, 2.0e-5, dtype=np.float64)
    lines4 = np.tile(np.array([1.0e-3, 0.0, 0.0], dtype=np.float64), (4, 1))
    rpm4 = np.full(4, 1000.0 * 60.0 / (2.0 * math.pi), dtype=np.float64)
    p4 = CtbrParams()
    p4.thrust_to_weight, p4.weight, p4.thrust_sign = 2.0, 20.0, -1.0
    p4.omega_max, p4.rate_gain, p4.inertia, p4.gyro_ff = 6.0, 10.0, wp.vec3(0.02, 0.02, 0.04), 0.0
    vel_imm = ActionAdapter(
        src_cfg, num_envs=1, num_rotors=4,
        B_inv=wp.array(B4_inv.astype(np.float32), dtype=float, device="cpu"),
        B_inv_host=B4_inv,
        kf=wp.array(kf4.astype(np.float32), dtype=float, device="cpu"),
        lines=wp.array(lines4.astype(np.float32), dtype=wp.vec3, device="cpu"),
        kf_host=kf4, rpm_max_host=rpm4, ctbr_params=p4, gravity=9.81, device="cpu",
    )  # fmt: skip
    src_cfg.mode = "srt"
    src_cfg.max_vel_xy = 99.0
    assert vel_imm.mode == "velocity" and vel_imm.cfg.max_vel_xy == pytest.approx(4.0)
    with pytest.raises(AttributeError):
        vel_imm.cfg.max_vel_xy = 1.0  # type: ignore[misc]
    for bad_kw in (
        {"num_envs": 0},
        {"num_rotors": 0},
        {"kf_host": np.zeros(4)},
        {"rpm_max_host": np.zeros(4)},
        {"B_inv_host": np.zeros((3, 4))},
        {"B_inv": wp.zeros((3, 4), dtype=float, device="cpu")},
        {"kf": wp.zeros(3, dtype=float, device="cpu")},
        {"lines": wp.zeros(3, dtype=wp.vec3, device="cpu")},
    ):
        kw = {
            "num_envs": 1,
            "num_rotors": 4,
            "B_inv": wp.array(B4_inv.astype(np.float32), dtype=float, device="cpu"),
            "B_inv_host": B4_inv,
            "kf": wp.array(kf4.astype(np.float32), dtype=float, device="cpu"),
            "lines": wp.array(lines4.astype(np.float32), dtype=wp.vec3, device="cpu"),
            "kf_host": kf4,
            "rpm_max_host": rpm4,
            "ctbr_params": p4,
            "gravity": 9.81,
            "device": "cpu",
            **bad_kw,
        }
        with pytest.raises(ValueError):
            ActionAdapter(ActionModeCfg(mode="srt"), **kw)
    # Device buffer shape mismatches raise ValueError before launching any Warp kernel.
    q1 = wp.zeros(1, dtype=wp.quat, device="cpu")
    v1 = wp.zeros(1, dtype=wp.vec3, device="cpu")
    with pytest.raises(ValueError, match="action_2d"):
        hex_srt.to_rotor_commands(
            wp.zeros((1, 4), dtype=float, device="cpu"), None, q1, v1, v1, wp.zeros((1, 6), dtype=float, device="cpu")
        )
    with pytest.raises(ValueError, match="out_cmd"):
        hex_srt.to_rotor_commands(
            wp.zeros((1, 6), dtype=float, device="cpu"), None, q1, v1, v1, wp.zeros((1, 4), dtype=float, device="cpu")
        )
    with pytest.raises(ValueError, match="action_vec4"):
        ctbr.to_rotor_commands(
            wp.zeros((2, 4), dtype=float, device="cpu"),
            None,
            wp.zeros(2, dtype=wp.quat, device="cpu"),
            wp.zeros(2, dtype=wp.vec3, device="cpu"),
            wp.zeros(2, dtype=wp.vec3, device="cpu"),
            wp.zeros((2, 4), dtype=float, device="cpu"),
        )
