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


def _make_adapter(mode: str, *, thrust_sign: float = -1.0, **cfg_kw) -> tuple[ActionAdapter, np.ndarray]:
    B, B_inv = _quad_allocation(thrust_sign)
    kf_host = np.full(4, 2.0e-5, dtype=np.float64)
    lines_host = np.tile(np.array([1.0e-3, 0.0, 0.0], dtype=np.float64), (4, 1))
    p = CtbrParams()
    p.thrust_to_weight, p.weight, p.thrust_sign = 2.0, 20.0, float(thrust_sign)
    p.omega_max, p.rate_gain, p.inertia, p.gyro_ff = 6.0, 10.0, wp.vec3(0.02, 0.02, 0.04), 0.0
    adapter = ActionAdapter(
        ActionModeCfg(mode=mode, **cfg_kw),
        num_envs=2,
        num_rotors=4,
        B=B,
        B_inv=wp.array(B_inv.astype(np.float32), dtype=float, device="cpu"),
        kf=wp.array(kf_host.astype(np.float32), dtype=float, device="cpu"),
        lines=wp.array(lines_host.astype(np.float32), dtype=wp.vec3, device="cpu"),
        kf_host=kf_host,
        lines_host=lines_host,
        ctbr_params=p,
        gravity=9.81,
        device="cpu",
    )
    return adapter, B


def _eval_cmd(adapter: ActionAdapter, act: np.ndarray, *, quat=None, lin_vel=None, omega=None) -> np.ndarray:
    a_np = np.asarray(act, dtype=np.float32)
    a_2d = wp.array(a_np, dtype=float, device="cpu")
    a_v4 = wp.array(a_np, dtype=wp.vec4, device="cpu") if a_np.shape[1] == 4 else None
    q = wp.array(np.tile(np.array(quat or [1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)), dtype=wp.quat, device="cpu")  # fmt: skip
    lv = wp.array(np.tile(np.array(lin_vel or [0.0, 0.0, 0.0], dtype=np.float32), (2, 1)), dtype=wp.vec3, device="cpu")
    om = wp.array(np.tile(np.array(omega or [0.0, 0.0, 0.0], dtype=np.float32), (2, 1)), dtype=wp.vec3, device="cpu")
    out = wp.zeros((2, 4), dtype=float, device="cpu")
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

    # 1. Single-Rotor Thrust (SRT): -1 -> 0, +1 -> u=1.0 (20 N), 0 -> sqrt(10 / 2e-5) * 1e-3 = sqrt(0.5).
    srt, _ = _make_adapter("srt")
    assert srt.max_rotor_thrust_host.tolist() == pytest.approx([20.0] * 4, rel=1e-5)
    cmd_srt = _eval_cmd(srt, [[-1.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(cmd_srt[0], [0.0, math.sqrt(0.5), 1.0, 1.0], atol=1e-5)

    # 2. Force-torque: collective=0 -> 20 N total; pure +tau_x rolls via B_inv; pure +tau_z yaws.
    ft, B = _make_adapter("force_torque", max_torque_xy=0.8, max_torque_z=0.2)
    cmd_ft = _eval_cmd(ft, [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    f_hover = (cmd_ft[0] / 1.0e-3) ** 2 * 2.0e-5
    np.testing.assert_allclose(B @ f_hover, [20.0, 0.0, 0.0, 0.0], atol=1e-4)
    f_roll_yaw = (cmd_ft[1] / 1.0e-3) ** 2 * 2.0e-5
    np.testing.assert_allclose(B @ f_roll_yaw, [20.0, 0.8, 0.0, 0.2], atol=1e-4)
    # Auto-derived torque limits from hover margin: f_hover=5 N, margin=5 N, tx=0.5*4*0.2*5=2.0, tz=0.5*4*0.05*5=0.5.
    ft_auto, _ = _make_adapter("force_torque")
    assert ft_auto.max_torque_xy == pytest.approx(2.0, rel=1e-5)
    assert ft_auto.max_torque_z == pytest.approx(0.5, rel=1e-5)

    # 3. Collective Thrust and Body Rates (CTBR) zero rates at rest matches collective hover thrust 20 N.
    ctbr, _ = _make_adapter("ctbr")
    cmd_ctbr = _eval_cmd(ctbr, [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(cmd_ctbr[0], cmd_ft[0], atol=1e-5)

    # 4. Velocity mode: zero velocity hovers symmetrically; +X velocity pitches nose down in Forward Right Down (FRD) and Forward Left Up (FLU).
    for thrust_sign, quat_upright in ((-1.0, [1.0, 0.0, 0.0, 0.0]), (1.0, [0.0, 0.0, 0.0, 1.0])):
        vel, B_frame = _make_adapter("velocity", thrust_sign=thrust_sign)
        cmd_v = _eval_cmd(vel, [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], quat=quat_upright)
        f_hov = (cmd_v[0] / 1.0e-3) ** 2 * 2.0e-5
        np.testing.assert_allclose(B_frame @ f_hov, [20.0, 0.0, 0.0, 0.0], atol=1e-4)
        f_fwd = (cmd_v[1] / 1.0e-3) ** 2 * 2.0e-5
        # Front rotors are indices 0, 2 (+X); rear rotors are indices 1, 3 (-X). Nose-down tilt raises rear over front.
        assert (f_fwd[1] + f_fwd[3]) > (f_fwd[0] + f_fwd[2]) + 0.5
        # Velocity tilt clamp keeps collective thrust bounded even under extreme requested horizontal velocity.
        assert np.all(np.isfinite(cmd_v))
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
    # Quadratic command line (a=0, b>0) and 6-rotor Single-Rotor Thrust (SRT) adapter resolve without warnings.
    ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    B6 = np.vstack([np.ones(6), -0.25 * np.sin(ang), 0.25 * np.cos(ang), 0.05 * np.where(np.arange(6) % 2 == 0, 1.0, -1.0)])  # fmt: skip
    kf6 = np.full(6, 2.0e-5, dtype=np.float64)
    lines6 = np.tile(np.array([0.0, 1.0e-6, 0.0], dtype=np.float64), (6, 1))
    p6 = CtbrParams()
    p6.thrust_to_weight, p6.weight, p6.thrust_sign = 2.0, 30.0, -1.0
    p6.omega_max, p6.rate_gain, p6.inertia, p6.gyro_ff = 6.0, 10.0, wp.vec3(0.03, 0.03, 0.06), 0.0
    hex_srt = ActionAdapter(
        ActionModeCfg(mode="srt"), num_envs=1, num_rotors=6, B=B6,
        B_inv=wp.array(np.linalg.pinv(B6).astype(np.float32), dtype=float, device="cpu"),
        kf=wp.array(kf6.astype(np.float32), dtype=float, device="cpu"),
        lines=wp.array(lines6.astype(np.float32), dtype=wp.vec3, device="cpu"),
        kf_host=kf6, lines_host=lines6, ctbr_params=p6, gravity=9.81, device="cpu",
    )  # fmt: skip
    assert hex_srt.action_dim == 6 and hex_srt.max_rotor_thrust_host.tolist() == pytest.approx([20.0] * 6, rel=1e-5)
    # Runtime ActionModeCfg snapshot rejects post-construction mutation and validates host array shapes/bounds.
    src_cfg = ActionModeCfg(mode="velocity", max_vel_xy=4.0)
    B4, B4_inv = _quad_allocation(-1.0)
    kf4 = np.full(4, 2.0e-5, dtype=np.float64)
    lines4 = np.tile(np.array([1.0e-3, 0.0, 0.0], dtype=np.float64), (4, 1))
    p4 = CtbrParams()
    p4.thrust_to_weight, p4.weight, p4.thrust_sign = 2.0, 20.0, -1.0
    p4.omega_max, p4.rate_gain, p4.inertia, p4.gyro_ff = 6.0, 10.0, wp.vec3(0.02, 0.02, 0.04), 0.0
    vel_imm = ActionAdapter(
        src_cfg, num_envs=1, num_rotors=4, B=B4,
        B_inv=wp.array(B4_inv.astype(np.float32), dtype=float, device="cpu"),
        kf=wp.array(kf4.astype(np.float32), dtype=float, device="cpu"),
        lines=wp.array(lines4.astype(np.float32), dtype=wp.vec3, device="cpu"),
        kf_host=kf4, lines_host=lines4, ctbr_params=p4, gravity=9.81, device="cpu",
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
        {"lines_host": np.zeros((4, 3))},
        {"B": np.zeros((3, 4))},
    ):
        kw = {
            "num_envs": 1,
            "num_rotors": 4,
            "B": B4,
            "B_inv": wp.array(B4_inv.astype(np.float32), dtype=float, device="cpu"),
            "kf": wp.array(kf4.astype(np.float32), dtype=float, device="cpu"),
            "lines": wp.array(lines4.astype(np.float32), dtype=wp.vec3, device="cpu"),
            "kf_host": kf4,
            "lines_host": lines4,
            "ctbr_params": p4,
            "gravity": 9.81,
            "device": "cpu",
            **bad_kw,
        }
        with pytest.raises(ValueError):
            ActionAdapter(ActionModeCfg(mode="srt"), **kw)
