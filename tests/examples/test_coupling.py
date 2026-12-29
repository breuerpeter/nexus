"""Single-body planner coupling: bus-voltage saturation and gradients in voltage-compensated mode.

PYTEST_DONT_REWRITE: this module defines a ``@wp.kernel``; pytest's assertion rewriting feeds Warp's
codegen an exec()-compiled module, which Warp refuses.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.vehicle.rotors import Rotor
from nexus_uav.examples._lib.coupling import rigid_body_wrench_world
from nexus_uav.examples._lib.mixer import build_rotor_mixer_from_layout

pytestmark = pytest.mark.usefixtures("warp_cpu")


@wp.kernel
def _sum_fz(body_f: wp.array(dtype=wp.spatial_vector), out: wp.array(dtype=float)):
    n = wp.tid()
    f = wp.spatial_top(body_f[n])
    wp.atomic_add(out, 0, f[2])


def test_coupling_clamps_saturated_voltage_compensated_commands_before_motor_lag() -> None:
    """Saturated voltage-compensated commands share spin-up trajectories and zero command gradient."""
    # nominal_voltage = 24.0 V, bus_voltage = 18.0 V, idle = 0.0, max = 1.0 -> saturation over u = 0.75.
    rotors = [
        Rotor(
            body=f"/Vehicle/rotor_{i}",
            joint=f"/Vehicle/rotor_{i}_joint",
            parent="/Vehicle/body",
            channel=i,
            esc={
                "idle_duty": 0.0,
                "max_duty": 1.0,
                "bus_voltage": 18.0,
                "efficiency": 1.0,
                "throttle_mode": "voltage_compensated",
                "nominal_voltage": 24.0,
            },
            motor={"kv": 160.0, "resistance": 0.28, "current_limit": 130.0},
            propeller={
                "ct": 4.0e-7,
                "cd": 0.05,
                "aero_h": 0.0,
                "aero_hforce": 0.0,
                "translational_lift": 0.0,
                "axial_inflow": 0.0,
            },
        )
        for i in range(4)
    ]
    offsets = np.array([[0.2, 0.2, -0.1], [-0.2, -0.2, -0.1], [0.2, -0.2, -0.1], [-0.2, 0.2, -0.1]], dtype=np.float64)
    spins = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    mixer = build_rotor_mixer_from_layout(offsets, spins, rotors=rotors)

    # Three rollouts: u = 0.5 (unsaturated), u = 0.8 (saturated), u = 1.0 (saturated).
    num_rollouts = 3
    nr = mixer.nr
    q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
    body_q = wp.array(
        [wp.transform(wp.vec3(0.0, 0.0, 5.0), q_frd) for _ in range(num_rollouts)],
        dtype=wp.transform,
    )
    body_qd = wp.zeros(num_rollouts, dtype=wp.spatial_vector)
    offsets_wp = wp.array(mixer.rotor_offsets.astype(np.float32), dtype=wp.vec3)
    spins_wp = wp.array(mixer.spins.astype(np.float32), dtype=float)
    B_wp = wp.array(mixer.B.astype(np.float32), dtype=float)
    kf_wp = wp.array(mixer.kf.astype(np.float32), dtype=float)
    omega_max_wp = wp.array(mixer.omega_max_motor.astype(np.float32), dtype=float)
    lines_wp = wp.array(mixer.lines.astype(np.float32), dtype=wp.vec3)

    alpha = 0.25
    rotor_inertia = 1.0e-4
    step_dt = 0.004
    cmd_host = np.array([[0.5] * nr, [0.8] * nr, [1.0] * nr], dtype=np.float32)

    # Multi-step spin-up from rest: saturated u = 0.8 and u = 1.0 match bit-for-bit on every step.
    omega_hist = [wp.zeros((num_rollouts, nr), dtype=float, requires_grad=True)]
    wrenches = []
    cmd = wp.array(cmd_host, dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)
    tape = wp.Tape()
    with tape:
        for _ in range(5):
            omega_next = wp.zeros((num_rollouts, nr), dtype=float, requires_grad=True)
            body_f = wp.zeros(num_rollouts, dtype=wp.spatial_vector, requires_grad=True)
            wp.launch(
                rigid_body_wrench_world,
                dim=num_rollouts,
                inputs=(
                    cmd,
                    body_q,
                    body_qd,
                    0,
                    offsets_wp,
                    spins_wp,
                    B_wp,
                    kf_wp,
                    omega_max_wp,
                    lines_wp,
                    alpha,
                    rotor_inertia,
                    step_dt,
                    -1.0,
                    0.0,
                    0.0,
                    nr,
                    omega_hist[-1],
                    omega_next,
                ),
                outputs=(body_f,),
            )
            omega_hist.append(omega_next)
            wrenches.append(body_f)
        wp.launch(_sum_fz, dim=num_rollouts, inputs=(wrenches[-1],), outputs=(loss,))
    tape.backward(loss=loss)

    for step_idx in range(1, len(omega_hist)):
        om = omega_hist[step_idx].numpy()
        # Both saturated commands stay below omega_max during transient spin-up and match identically.
        assert np.all(om[1] < mixer.omega_max_motor)
        np.testing.assert_array_equal(om[1], om[2])
        assert np.all(om[1] > om[0] + 5.0)
        wf = wrenches[step_idx - 1].numpy()
        np.testing.assert_array_equal(wf[1], wf[2])

    grad_cmd = cmd.grad.numpy()
    assert np.all(np.isfinite(grad_cmd))
    # Unsaturated u = 0.5 has strictly positive thrust gradient; saturated u = 0.8 and u = 1.0 have zero gradient.
    assert np.all(grad_cmd[0] > 0.5)
    np.testing.assert_array_equal(grad_cmd[1], np.zeros(nr, dtype=np.float32))
    np.testing.assert_array_equal(grad_cmd[2], np.zeros(nr, dtype=np.float32))


def test_coupling_clamps_current_limited_commands_and_matches_mixer_lines() -> None:
    """Current-limited commands clamp to ``omega_max_motor`` with zero gradient while unsaturated commands invert."""
    import math

    from nexus_uav._src.vehicle.rotors import RPM_PER_RADS

    kv, resistance, current_limit = 900.0, 0.15, 30.0
    ct, cd = 8.0e-8, 0.05
    rotors = [
        Rotor(
            body=f"/Vehicle/rotor_{i}",
            joint=f"/Vehicle/rotor_{i}_joint",
            parent="/Vehicle/body",
            channel=i,
            esc={
                "idle_duty": 0.0,
                "max_duty": 0.85,
                "bus_voltage": 16.0,
                "efficiency": 1.0,
                "throttle_mode": "voltage_compensated",
                "nominal_voltage": 18.5,
            },
            motor={"kv": kv, "resistance": resistance, "current_limit": current_limit},
            propeller={
                "ct": ct,
                "cd": cd,
                "aero_h": 0.0,
                "aero_hforce": 0.0,
                "translational_lift": 0.0,
                "axial_inflow": 0.0,
            },
        )
        for i in range(4)
    ]
    offsets = np.array([[0.2, 0.2, -0.1], [-0.2, -0.2, -0.1], [0.2, -0.2, -0.1], [-0.2, 0.2, -0.1]], dtype=np.float64)
    spins = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    mixer = build_rotor_mixer_from_layout(offsets, spins, rotors=rotors)

    ke = RPM_PER_RADS / kv
    omega_i_lim = math.sqrt(ke * current_limit / (cd * ct * RPM_PER_RADS**2))
    np.testing.assert_allclose(mixer.omega_max_motor, omega_i_lim, rtol=1e-6)

    # Current-limit saturation starts at u_i ~ 0.9165; rollouts test u = 0.7 (unsaturated), 0.95 and 1.0 (clamped).
    a, b, c = mixer.lines[0]
    u_sat = a * omega_i_lim + b * omega_i_lim * omega_i_lim - c
    assert 0.7 < u_sat < 0.95

    num_rollouts = 3
    nr = mixer.nr
    q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
    body_q = wp.array([wp.transform(wp.vec3(0.0, 0.0, 5.0), q_frd) for _ in range(num_rollouts)], dtype=wp.transform)
    body_qd = wp.zeros(num_rollouts, dtype=wp.spatial_vector)
    offsets_wp = wp.array(mixer.rotor_offsets.astype(np.float32), dtype=wp.vec3)
    spins_wp = wp.array(mixer.spins.astype(np.float32), dtype=float)
    B_wp = wp.array(mixer.B.astype(np.float32), dtype=float)
    kf_wp = wp.array(mixer.kf.astype(np.float32), dtype=float)
    omega_max_wp = wp.array(mixer.omega_max_motor.astype(np.float32), dtype=float)
    lines_wp = wp.array(mixer.lines.astype(np.float32), dtype=wp.vec3)

    cmd = wp.array(np.array([[0.7] * nr, [0.95] * nr, [1.0] * nr], dtype=np.float32), dtype=float, requires_grad=True)
    omega_hist = [wp.zeros((num_rollouts, nr), dtype=float, requires_grad=True)]
    wrenches = []
    loss = wp.zeros(1, dtype=float, requires_grad=True)
    tape = wp.Tape()
    with tape:
        for _ in range(5):
            omega_next = wp.zeros((num_rollouts, nr), dtype=float, requires_grad=True)
            body_f = wp.zeros(num_rollouts, dtype=wp.spatial_vector, requires_grad=True)
            wp.launch(
                rigid_body_wrench_world,
                dim=num_rollouts,
                inputs=(
                    cmd,
                    body_q,
                    body_qd,
                    0,
                    offsets_wp,
                    spins_wp,
                    B_wp,
                    kf_wp,
                    omega_max_wp,
                    lines_wp,
                    0.25,
                    1.0e-4,
                    0.004,
                    -1.0,
                    0.0,
                    0.0,
                    nr,
                    omega_hist[-1],
                    omega_next,
                ),
                outputs=(body_f,),
            )
            omega_hist.append(omega_next)
            wrenches.append(body_f)
        wp.launch(_sum_fz, dim=num_rollouts, inputs=(wrenches[-1],), outputs=(loss,))
    tape.backward(loss=loss)

    for step_idx in range(1, len(omega_hist)):
        om = omega_hist[step_idx].numpy()
        assert np.all(om[1] < mixer.omega_max_motor)
        np.testing.assert_array_equal(om[1], om[2])
        assert np.all(om[1] > om[0] + 10.0)
        np.testing.assert_array_equal(wrenches[step_idx - 1].numpy()[1], wrenches[step_idx - 1].numpy()[2])

    grad_cmd = cmd.grad.numpy()
    assert np.all(np.isfinite(grad_cmd))
    assert np.all(grad_cmd[0] > 0.5)
    np.testing.assert_array_equal(grad_cmd[1], np.zeros(nr, dtype=np.float32))
    np.testing.assert_array_equal(grad_cmd[2], np.zeros(nr, dtype=np.float32))
