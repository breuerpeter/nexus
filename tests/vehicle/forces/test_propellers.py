"""The unified **PropellerModel**, ``propeller.propeller_force``: the body-frame propeller force from a
motor speed Ω + the rotor's in-plane inflow ``(vx, vy)``: the airflow-aware ``kf·Ω²`` − forward-flight
loss + H-force. These pin the invariants the unified summed-wrench actuator relies on, model-free, on Warp
CPU with no asset: static thrust = ``kf·Ω²`` = ``ct·rpm²``; the forward-flight loss reduces axial thrust by
``aero_h·|v_hor|²``; the H-force opposes the in-plane inflow scaling with Ω; and at the shipped
``aero_h = aero_hforce = 0`` the model is exactly the quasi-static ``(0, 0, kf·Ω²)``.

PYTEST_DONT_REWRITE: this module defines a ``@wp.kernel``; pytest's assertion rewriting feeds warp
1.14's codegen an exec()-compiled module, which it refuses as "directly evaluating Warp code defined
as a string." The marker opts the module out, since kernel asserts here don't need introspection.
"""

import math

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.vehicle.forces.drag import STANDARD_AIR_DENSITY
from nexus_uav._src.vehicle.forces.propellers import RPM_PER_RADS, Propeller, Propellers, propeller_force

pytestmark = pytest.mark.usefixtures("warp_cpu")

CT = 3.463e-6  # N/min²
KF = CT * RPM_PER_RADS**2  # thrust = kf·Ω² == ct·rpm², with Ω in rad/s
OMEGA = 250.0  # rad/s
THRUST0 = CT * (OMEGA * RPM_PER_RADS) ** 2  # static thrust, scalar [N]


@wp.kernel
def _prop(
    omega: float,
    vx: float,
    vy: float,
    v_axial: float,
    kf: float,
    aero_h: float,
    aero_hforce: float,
    translational_lift: float,
    axial_inflow: float,
    air_density: float,
    out: wp.array(dtype=wp.vec3),
):
    out[0] = propeller_force(
        omega, vx, vy, kf, aero_h, aero_hforce, v_axial, translational_lift, axial_inflow, air_density
    )


@wp.kernel
def _prop_6arg(
    omega: float, vx: float, vy: float, kf: float, aero_h: float, aero_hforce: float, out: wp.array(dtype=wp.vec3)
):
    out[0] = propeller_force(omega, vx, vy, kf, aero_h, aero_hforce)


@wp.kernel
def _prop_array(
    omega: wp.array(dtype=float),
    vel: wp.array(dtype=wp.vec3),
    kf: float,
    aero_h: float,
    aero_hforce: float,
    translational_lift: float,
    axial_inflow: float,
    air_density: float,
    out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    v = vel[i]
    out[i] = propeller_force(
        omega[i], v[0], v[1], kf, aero_h, aero_hforce, v[2], translational_lift, axial_inflow, air_density
    )


@wp.kernel
def _prop_param_thrust(
    omega: float,
    vx: float,
    vy: float,
    v_axial: float,
    kf: float,
    aero_h: float,
    aero_hforce: float,
    translational_lift: wp.array(dtype=float),
    axial_inflow: wp.array(dtype=float),
    air_density: wp.array(dtype=float),
    out_thrust: wp.array(dtype=float),
):
    f = propeller_force(
        omega, vx, vy, kf, aero_h, aero_hforce, v_axial, translational_lift[0], axial_inflow[0], air_density[0]
    )
    out_thrust[0] = f[2]


@wp.kernel
def _weighted_vec3_loss(vals: wp.array(dtype=wp.vec3), loss: wp.array(dtype=float)):
    f = vals[wp.tid()]
    wp.atomic_add(loss, 0, 1.3 * f[0] - 0.7 * f[1] + 2.1 * f[2])


@wp.kernel
def _rotor_wrench_loss(
    body_f: wp.array(dtype=wp.spatial_vector),
    bodies: wp.array(dtype=wp.int32),
    loss: wp.array(dtype=float),
):
    bi = bodies[wp.tid()]
    f = wp.spatial_top(body_f[bi])
    tau = wp.spatial_bottom(body_f[bi])
    wp.atomic_add(loss, 0, 1.1 * f[0] - 0.6 * f[1] + 2.3 * f[2] + 0.5 * tau[2])


@wp.kernel
def _rotor_drag_z_loss(
    body_f: wp.array(dtype=wp.spatial_vector),
    bodies: wp.array(dtype=wp.int32),
    loss: wp.array(dtype=float),
):
    bi = bodies[wp.tid()]
    wp.atomic_add(loss, 0, wp.spatial_bottom(body_f[bi])[2])


@wp.func
def _legacy_propeller_force(
    omega: float, vx: float, vy: float, kf: float, aero_h: float, aero_hforce: float
) -> wp.vec3:
    """Verbatim pre-patch ``propeller_force`` equations for exact bit-for-bit regression checks."""
    f0 = kf * omega * omega
    vh2 = vx * vx + vy * vy
    thrust = wp.max(f0 - aero_h * vh2, 0.0)
    drag = -aero_hforce * wp.abs(omega)
    return wp.vec3(drag * vx, drag * vy, thrust)


@wp.kernel
def _legacy_propeller_wrench(
    kf: wp.array(dtype=float),
    cd: wp.array(dtype=float),
    aero_h: wp.array(dtype=float),
    aero_hforce: wp.array(dtype=float),
    thrust_scale: wp.array2d(dtype=float),
    drag_scale: wp.array2d(dtype=float),
    rotor_bases: wp.array2d(dtype=wp.int32),
    rotor_vel_dofs: wp.array2d(dtype=wp.int32),
    rotor_bodies: wp.array2d(dtype=wp.int32),
    joint_qd: wp.array(dtype=float),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Verbatim pre-patch ``_propeller_wrench`` kernel for exact bit-for-bit regression checks."""
    v, i = wp.tid()
    omega = joint_qd[rotor_vel_dofs[v, i]]
    bi = rotor_bodies[v, i]
    q_rot = wp.transform_get_rotation(body_q[bi])
    base_z_world = wp.quat_rotate(wp.transform_get_rotation(body_q[rotor_bases[v, i]]), wp.vec3(0.0, 0.0, 1.0))
    rotor_z_world = wp.quat_rotate(q_rot, wp.vec3(0.0, 0.0, 1.0))
    v_rot = wp.quat_rotate_inv(q_rot, wp.spatial_top(body_qd[bi]))
    f_b = _legacy_propeller_force(omega, v_rot[0], v_rot[1], kf[i] * thrust_scale[v, i], aero_h[i], aero_hforce[i])
    thrust_sign = -wp.sign(wp.dot(rotor_z_world, base_z_world))
    force_world = wp.quat_rotate(q_rot, wp.vec3(f_b[0], f_b[1], thrust_sign * f_b[2]))
    drag_world = -f_b[2] * (cd[i] * drag_scale[v, i]) * rotor_z_world
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=force_world, v=drag_world))


def _run(
    omega,
    vx,
    vy,
    *,
    v_axial=0.0,
    aero_h=0.0,
    aero_hforce=0.0,
    translational_lift=0.0,
    axial_inflow=0.0,
    air_density=STANDARD_AIR_DENSITY,
):
    out = wp.zeros(1, dtype=wp.vec3)
    wp.launch(
        _prop,
        dim=1,
        inputs=(
            float(omega),
            float(vx),
            float(vy),
            float(v_axial),
            KF,
            float(aero_h),
            float(aero_hforce),
            float(translational_lift),
            float(axial_inflow),
            float(air_density),
        ),
        outputs=(out,),
    )
    return out.numpy()[0]  # (h_x, h_y, thrust_mag)


def test_static_thrust_is_kf_omega_squared():
    """At zero inflow the propeller returns (0, 0, kf·Ω²) = (0, 0, ct·rpm²), the quasi-static map."""
    h_x, h_y, thrust = _run(OMEGA, 0.0, 0.0)
    assert math.isclose(thrust, THRUST0, rel_tol=1e-5), (thrust, THRUST0)
    assert h_x == 0.0 and h_y == 0.0


def test_airflow_off_is_quasi_static():
    """With aero_h = aero_hforce = 0, the shipped astro-max, any inflow leaves (0, 0, kf·Ω²) unchanged."""
    h_x, h_y, thrust = _run(OMEGA, 12.0, -7.0, aero_h=0.0, aero_hforce=0.0)
    assert math.isclose(thrust, THRUST0, rel_tol=1e-6)
    assert h_x == 0.0 and h_y == 0.0


def test_forward_flight_reduces_thrust():
    """In-plane inflow reduces axial thrust by aero_h·|v_hor|², the forward-flight thrust loss."""
    vx, vy, aero_h = 8.0, 6.0, 0.1
    _h_x, _h_y, thrust = _run(OMEGA, vx, vy, aero_h=aero_h)
    expected = THRUST0 - aero_h * (vx * vx + vy * vy)
    assert thrust < THRUST0
    assert math.isclose(thrust, expected, rel_tol=1e-4), (thrust, expected)


def test_forward_flight_loss_clamps_at_zero():
    """The loss never drives thrust negative: an inflow of 1e3 zeroes it, not below."""
    _h_x, _h_y, thrust = _run(OMEGA, 1e3, 0.0, aero_h=1.0)
    assert thrust == 0.0


def test_hforce_opposes_inplane_velocity():
    """The H-force opposes the in-plane inflow and equals −aero_hforce·|Ω|·v, component-wise."""
    vx, vy, k = 5.0, -3.0, 1e-4
    h_x, h_y, thrust = _run(OMEGA, vx, vy, aero_hforce=k)
    assert math.isclose(h_x, -k * OMEGA * vx, rel_tol=1e-4), h_x
    assert math.isclose(h_y, -k * OMEGA * vy, rel_tol=1e-4), h_y
    assert math.isclose(thrust, THRUST0, rel_tol=1e-5)  # axial thrust unchanged, since aero_h = 0


def test_hforce_scales_with_rotor_speed():
    """The H-force scales with |Ω|, so doubling |Ω| doubles |H|, and uses |Ω|, so it's sign-independent."""
    k, vx = 1e-4, 4.0
    h1 = _run(100.0, vx, 0.0, aero_hforce=k)[0]
    h2 = _run(200.0, vx, 0.0, aero_hforce=k)[0]
    h_neg = _run(-100.0, vx, 0.0, aero_hforce=k)[0]
    assert math.isclose(h2, 2.0 * h1, rel_tol=1e-5)
    assert math.isclose(h_neg, h1, rel_tol=1e-5)  # |Ω| ⇒ spin direction doesn't flip the H-force
    assert np.sign(h1) == -np.sign(vx)  # opposes +x inflow


def _two_vehicles():
    """Two one-rotor vehicles, the second flipped 180° about x, each rotor spinning at 200 rad/s about its
    airframe's z axis: the model, its state, and each rotor's velocity degree of freedom, body and airframe.
    """
    import newton

    builder = newton.ModelBuilder()
    rotors = []
    for i, att in enumerate((wp.quat_identity(), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi))):
        pose = wp.transform(wp.vec3(3.0 * i, 0.0, 1.0), att)
        base = builder.add_link(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        rotor = builder.add_link(xform=pose, mass=0.01, inertia=wp.mat33(np.eye(3) * 1e-4))
        free = builder.add_joint_free(base)
        spin = builder.add_joint_revolute(base, rotor, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([free, spin])
        rotors.append((spin, rotor, base))
    model = builder.finalize()
    starts = model.joint_qd_start.numpy()
    dofs = [int(starts[spin]) for spin, _, _ in rotors]
    qd = model.joint_qd.numpy()
    qd[dofs] = 200.0
    state = model.state()
    state.joint_qd.assign(qd)
    newton.eval_fk(model, model.joint_q, state.joint_qd, state)
    return state, dofs, [rotor for _, rotor, _ in rotors], [base for _, _, base in rotors]


def test_each_rotor_thrusts_off_its_own_airframe():
    """Each rotor thrusts off its own airframe, the rotors of many vehicles in one launch.

    Given two one-rotor vehicles, the second flipped 180° about x, each rotor spinning at 200 rad/s, and a
    thrust map of 1e-4 N·s², when the propellers add their forces, then the first rotor's force is
    (0, 0, -4) N and the flipped one's (0, 0, 4) N: each along its own airframe's thrust axis.
    """
    from nexus_uav._src.vehicle.forces.propellers import Propellers

    state, dofs, bodies, bases = _two_vehicles()
    propellers = Propellers(
        rotor_vel_dofs=wp.array([[d] for d in dofs], dtype=wp.int32),
        rotor_bodies=wp.array([[b] for b in bodies], dtype=wp.int32),
        rotor_bases=wp.array([[b] for b in bases], dtype=wp.int32),
        ct=[1e-4 / RPM_PER_RADS**2],
        cd=[0.0],
        aero_h=[0.0],
        aero_hforce=[0.0],
    )

    propellers.add(state)

    forces = state.body_f.numpy()[bodies, :3]
    np.testing.assert_allclose(forces, [[0.0, 0.0, -4.0], [0.0, 0.0, 4.0]], atol=1e-5)


def test_six_arg_overload_matches_default_ten_arg_call():
    """Calling ``propeller_force`` with six arguments matches ten-argument defaults bit-for-bit."""
    out6 = wp.zeros(1, dtype=wp.vec3)
    wp.launch(_prop_6arg, dim=1, inputs=(OMEGA, 7.0, -4.0, KF, 0.02, 5.0e-4), outputs=(out6,))
    ref = _run(OMEGA, 7.0, -4.0, aero_h=0.02, aero_hforce=5.0e-4)
    np.testing.assert_array_equal(out6.numpy()[0], ref)


def test_effective_translational_lift_increases_thrust_and_scales_with_density():
    """Translational lift adds ``(rho / rho_0) * k_tl * |omega| * |v_hor|`` and vanishes at zero horizontal speed."""
    k_tl = 9.26e-4
    vx, vy = 12.0, -5.0
    v_hor = math.hypot(vx, vy)  # 13.0 m/s

    # At rest in-plane, smoothing vanishes identically so hover thrust has zero bias.
    _, _, hover_t = _run(OMEGA, 0.0, 0.0, translational_lift=k_tl)
    assert math.isclose(hover_t, THRUST0, rel_tol=1e-6)

    # At standard sea-level density, thrust rises by k_tl * |omega| * |v_hor|.
    _, _, fwd_t = _run(OMEGA, vx, vy, translational_lift=k_tl)
    expected = THRUST0 + k_tl * OMEGA * v_hor
    assert fwd_t > THRUST0
    assert math.isclose(fwd_t, expected, rel_tol=1e-5), (fwd_t, expected)

    # Spin-sign independent: -omega produces the same translational lift gain.
    _, _, neg_om_t = _run(-OMEGA, vx, vy, translational_lift=k_tl)
    assert math.isclose(neg_om_t, expected, rel_tol=1e-5)

    # Air density scales total aerodynamic thrust and H-force linearly by rho / STANDARD_AIR_DENSITY.
    rho = 0.85
    sigma = rho / STANDARD_AIR_DENSITY
    k_hf = 1.1e-3
    hx, hy, alt_t = _run(OMEGA, vx, vy, aero_hforce=k_hf, translational_lift=k_tl, air_density=rho)
    assert math.isclose(alt_t, sigma * expected, rel_tol=1e-5)
    assert math.isclose(hx, -sigma * k_hf * OMEGA * vx, rel_tol=1e-5)
    assert math.isclose(hy, -sigma * k_hf * OMEGA * vy, rel_tol=1e-5)

    # Stopped rotor produces zero thrust even at high airspeed.
    h0x, h0y, t0 = _run(0.0, vx, vy, aero_hforce=k_hf, translational_lift=k_tl)
    assert (h0x, h0y, t0) == (0.0, 0.0, 0.0)


def test_axial_inflow_reduces_thrust_in_climb_and_increases_in_descent():
    """Positive axial inflow (climbing along thrust axis) reduces thrust and descent increases thrust."""
    k_ax = 1.285e-3
    v_climb = 6.0
    v_desc = -4.5

    _, _, climb_t = _run(OMEGA, 0.0, 0.0, v_axial=v_climb, axial_inflow=k_ax)
    expected_climb = THRUST0 - k_ax * OMEGA * v_climb
    assert climb_t < THRUST0
    assert math.isclose(climb_t, expected_climb, rel_tol=1e-5)

    _, _, desc_t = _run(OMEGA, 0.0, 0.0, v_axial=v_desc, axial_inflow=k_ax)
    expected_desc = THRUST0 - k_ax * OMEGA * v_desc
    assert desc_t > THRUST0
    assert math.isclose(desc_t, expected_desc, rel_tol=1e-5)

    # Spin-sign independent and density-scaled.
    rho = 1.47
    sigma = rho / STANDARD_AIR_DENSITY
    _, _, neg_climb_t = _run(-OMEGA, 0.0, 0.0, v_axial=v_climb, axial_inflow=k_ax, air_density=rho)
    assert math.isclose(neg_climb_t, sigma * expected_climb, rel_tol=1e-5)

    # Extreme climb velocity clamps thrust at zero rather than turning negative.
    _, _, clamped_t = _run(OMEGA, 0.0, 0.0, v_axial=1.0e4, axial_inflow=k_ax)
    assert clamped_t == 0.0


def test_cw_and_ccw_rotors_share_identical_translational_lift_and_axial_inflow_signs():
    """Both unflipped and 180-degree flipped rotors on an upright airframe agree on climb and forward thrust."""
    import newton

    # Upright Forward Right Down (FRD) airframe: rotated 180 deg about X so base +z points down and thrust points +Z.
    q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
    q_flipped = wp.quat_identity()  # flipped 180 deg relative to base for opposite spin direction
    builder = newton.ModelBuilder()
    base = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=2.0, inertia=wp.mat33(np.eye(3) * 0.02)
    )
    r0 = builder.add_link(
        xform=wp.transform(wp.vec3(0.2, 0.2, 2.0), q_frd), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
    )
    r1 = builder.add_link(
        xform=wp.transform(wp.vec3(-0.2, 0.2, 2.0), q_flipped), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
    )
    free = builder.add_joint_free(base)
    j0 = builder.add_joint_revolute(base, r0, axis=(0.0, 0.0, 1.0))
    j1 = builder.add_joint_revolute(base, r1, axis=(0.0, 0.0, 1.0))
    builder.add_articulation([free, j0, j1])
    model = builder.finalize()

    starts = model.joint_qd_start.numpy()
    dofs = [int(starts[j0]), int(starts[j1])]
    k_tl, k_ax, k_hf = 9.0e-4, 1.2e-3, 1.1e-3
    cd = 0.03
    rho = 1.05
    sigma = rho / STANDARD_AIR_DENSITY
    omega = 240.0
    props = Propellers(
        rotor_vel_dofs=wp.array([dofs], dtype=wp.int32),
        rotor_bodies=wp.array([[r0, r1]], dtype=wp.int32),
        rotor_bases=wp.array([[base, base]], dtype=wp.int32),
        ct=[CT, CT],
        cd=[cd, cd],
        aero_h=[0.0, 0.0],
        aero_hforce=[k_hf, k_hf],
        translational_lift=[k_tl, k_tl],
        axial_inflow=[k_ax, k_ax],
        air_density=rho,
    )

    for v_world in ((10.0, -4.0, 5.0), (10.0, -4.0, -5.0)):
        state = model.state()
        bq = np.array(
            [
                [0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
                [0.2, 0.2, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
                [-0.2, 0.2, 2.0, q_flipped[0], q_flipped[1], q_flipped[2], q_flipped[3]],
            ],
            dtype=np.float32,
        )
        bqd = np.tile(np.array([*v_world, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
        jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
        jqd[dofs] = omega
        state.body_q.assign(bq)
        state.body_qd.assign(bqd)
        state.joint_qd.assign(jqd)
        state.clear_forces()

        props.add(state)

        bf = state.body_f.numpy()
        v_hor = math.hypot(v_world[0], v_world[1])
        v_ax = v_world[2]  # thrust points along world +Z, so world +vz is positive climb inflow
        exp_t = sigma * (KF * omega * omega + k_tl * omega * v_hor - k_ax * omega * v_ax)
        exp_fx = -sigma * k_hf * omega * v_world[0]
        exp_fy = -sigma * k_hf * omega * v_world[1]

        # Both unflipped and flipped rotors produce the same world thrust and H-force.
        np.testing.assert_allclose(bf[r0, :3], [exp_fx, exp_fy, exp_t], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(bf[r1, :3], [exp_fx, exp_fy, exp_t], rtol=1e-5, atol=1e-5)
        # Reaction torques have equal size and opposite sign about world Z.
        np.testing.assert_allclose(bf[r0, 3:], [0.0, 0.0, cd * exp_t], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(bf[r1, 3:], [0.0, 0.0, -cd * exp_t], rtol=1e-5, atol=1e-5)


def test_propeller_force_tape_gradients_match_central_finite_differences():
    """Reverse-mode ``wp.Tape`` gradients match central finite differences and stay finite at zero horizontal speed."""
    aero_h, aero_hforce, k_tl, k_ax, rho = 0.02, 1.1e-3, 9.26e-4, 1.285e-3, 1.05

    def _eval_loss(omega_val: float, vel_val: tuple[float, float, float]) -> float:
        om_a = wp.array([omega_val], dtype=float)
        v_a = wp.array([wp.vec3(*vel_val)], dtype=wp.vec3)
        out = wp.zeros(1, dtype=wp.vec3)
        loss = wp.zeros(1, dtype=float)
        wp.launch(_prop_array, dim=1, inputs=(om_a, v_a, KF, aero_h, aero_hforce, k_tl, k_ax, rho), outputs=(out,))
        wp.launch(_weighted_vec3_loss, dim=1, inputs=(out,), outputs=(loss,))
        return float(loss.numpy()[0])

    # Check interior climbing and descending points against central finite differences.
    for omega_val, vel_val in ((250.0, (9.0, -6.0, 3.5)), (220.0, (-4.0, 7.0, -2.5))):
        om_a = wp.array([omega_val], dtype=float, requires_grad=True)
        v_a = wp.array([wp.vec3(*vel_val)], dtype=wp.vec3, requires_grad=True)
        out = wp.zeros(1, dtype=wp.vec3, requires_grad=True)
        loss = wp.zeros(1, dtype=float, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_prop_array, dim=1, inputs=(om_a, v_a, KF, aero_h, aero_hforce, k_tl, k_ax, rho), outputs=(out,))
            wp.launch(_weighted_vec3_loss, dim=1, inputs=(out,), outputs=(loss,))
        tape.backward(loss=loss)
        grad_om = float(om_a.grad.numpy()[0])
        grad_v = v_a.grad.numpy()[0]

        h_om = 5.0e-2
        fd_om = (_eval_loss(omega_val + h_om, vel_val) - _eval_loss(omega_val - h_om, vel_val)) / (2.0 * h_om)
        assert math.isclose(grad_om, fd_om, rel_tol=2e-3, abs_tol=1e-4), (grad_om, fd_om)

        h_v = 2.0e-2
        for axis in range(3):
            vp = list(vel_val)
            vm = list(vel_val)
            vp[axis] += h_v
            vm[axis] -= h_v
            fd_v = (_eval_loss(omega_val, tuple(vp)) - _eval_loss(omega_val, tuple(vm))) / (2.0 * h_v)
            assert math.isclose(float(grad_v[axis]), fd_v, rel_tol=2e-3, abs_tol=1e-4), (axis, grad_v[axis], fd_v)

    # Check exact zero horizontal velocity (v_hor = 0) and near-zero v_hor: finite gradients, never NaN.
    sigma = rho / STANDARD_AIR_DENSITY
    for omega_val, vel_val in (
        (250.0, (0.0, 0.0, 2.0)),
        (250.0, (0.0, 0.0, 0.0)),
        (250.0, (1.0e-7, 0.0, 0.0)),
        (0.0, (0.0, 0.0, 0.0)),
    ):
        om_a = wp.array([omega_val], dtype=float, requires_grad=True)
        v_a = wp.array([wp.vec3(*vel_val)], dtype=wp.vec3, requires_grad=True)
        out = wp.zeros(1, dtype=wp.vec3, requires_grad=True)
        loss = wp.zeros(1, dtype=float, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_prop_array, dim=1, inputs=(om_a, v_a, KF, aero_h, aero_hforce, k_tl, k_ax, rho), outputs=(out,))
            wp.launch(_weighted_vec3_loss, dim=1, inputs=(out,), outputs=(loss,))
        tape.backward(loss=loss)
        grad_om = float(om_a.grad.numpy()[0])
        grad_v = v_a.grad.numpy()[0]
        assert math.isfinite(grad_om) and np.all(np.isfinite(grad_v))
        if omega_val > 0.0 and vel_val[0] == 0.0 and vel_val[1] == 0.0:
            # At vx = vy = 0, d(v_hor)/dvx = 0, leaving only H-force and axial inflow derivatives.
            expected_dv = [
                1.3 * (-sigma * aero_hforce * omega_val),
                -0.7 * (-sigma * aero_hforce * omega_val),
                2.1 * (-sigma * k_ax * omega_val),
            ]
            np.testing.assert_allclose(grad_v, expected_dv, rtol=1e-5, atol=1e-5)


def test_propellers_kernel_tape_gradients_through_body_twist_and_rotor_speed():
    """``Propellers.add`` propagates finite, finite-difference-verified gradients into ``body_qd`` and ``joint_qd``."""
    import newton

    builder = newton.ModelBuilder()
    q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
    base = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)
    )
    rotor = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=0.01, inertia=wp.mat33(np.eye(3) * 1e-4)
    )
    free = builder.add_joint_free(base)
    spin = builder.add_joint_revolute(base, rotor, axis=(0.0, 0.0, 1.0))
    builder.add_articulation([free, spin])
    model = builder.finalize(requires_grad=True)

    dof = int(model.joint_qd_start.numpy()[spin])
    props = Propellers(
        rotor_vel_dofs=wp.array([[dof]], dtype=wp.int32),
        rotor_bodies=wp.array([[rotor]], dtype=wp.int32),
        rotor_bases=wp.array([[base]], dtype=wp.int32),
        ct=[CT],
        cd=[0.04],
        aero_h=[0.01],
        aero_hforce=[1.0e-3],
        translational_lift=[9.0e-4],
        axial_inflow=[1.3e-3],
        air_density=1.1,
    )
    bodies_1d = wp.array([rotor], dtype=wp.int32)

    def _run_loss(omega_val: float, v_world: tuple[float, float, float], record: bool):
        state = model.state(requires_grad=record)
        bq = np.tile(np.array([0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]], dtype=np.float32), (2, 1))
        bqd = np.zeros((2, 6), dtype=np.float32)
        bqd[rotor, :3] = v_world
        jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
        jqd[dof] = omega_val
        state.body_q.assign(bq)
        state.body_qd.assign(bqd)
        state.joint_qd.assign(jqd)
        state.clear_forces()
        loss = wp.zeros(1, dtype=float, requires_grad=record)
        if not record:
            props.add(state)
            wp.launch(_rotor_wrench_loss, dim=1, inputs=(state.body_f, bodies_1d), outputs=(loss,))
            return float(loss.numpy()[0]), None, None
        tape = wp.Tape()
        with tape:
            props.add(state)
            wp.launch(_rotor_wrench_loss, dim=1, inputs=(state.body_f, bodies_1d), outputs=(loss,))
        tape.backward(loss=loss)
        return (
            float(loss.numpy()[0]),
            float(state.joint_qd.grad.numpy()[dof]),
            state.body_qd.grad.numpy()[rotor, :3].copy(),
        )

    # Check interior points for both positive and negative spin against central finite differences.
    for om0, v0 in ((240.0, (8.0, -5.0, 3.0)), (-120.0, (8.0, -5.0, 3.0)), (-10.0, (20.0, 0.0, 0.0))):
        _, grad_om, grad_v = _run_loss(om0, v0, record=True)
        h_om = 5.0e-2
        fd_om = (_run_loss(om0 + h_om, v0, False)[0] - _run_loss(om0 - h_om, v0, False)[0]) / (2.0 * h_om)
        assert math.isclose(grad_om, fd_om, rel_tol=2e-3, abs_tol=1e-4)
        h_v = 2.0e-2
        for axis in range(3):
            vp, vm = list(v0), list(v0)
            vp[axis] += h_v
            vm[axis] -= h_v
            fd_v = (_run_loss(om0, tuple(vp), False)[0] - _run_loss(om0, tuple(vm), False)[0]) / (2.0 * h_v)
            assert math.isclose(float(grad_v[axis]), fd_v, rel_tol=2e-3, abs_tol=1e-4)

    # Check v_hor = 0 and omega = 0 produce finite, non-NaN gradients.
    for om_edge, v_edge in ((240.0, (0.0, 0.0, 2.0)), (0.0, (0.0, 0.0, 0.0)), (0.0, (20.0, 0.0, 2.0))):
        _, grad_om_edge, grad_v_edge = _run_loss(om_edge, v_edge, record=True)
        assert math.isfinite(grad_om_edge) and np.all(np.isfinite(grad_v_edge))

    # Exact C1 signed reaction-torque derivative through omega = 0 across all four activation branches.
    # For rotor with rotor_z_world = (0, 0, +1) (flipped relative to FRD base), drag_world_z = -signed_t * cd.
    q_up = wp.quat_identity()
    mb_drag = newton.ModelBuilder()
    b_d = mb_drag.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)
    )
    r_d = mb_drag.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_up), mass=0.01, inertia=wp.mat33(np.eye(3) * 1e-4)
    )
    j_fb = mb_drag.add_joint_free(b_d)
    j_rd = mb_drag.add_joint_revolute(b_d, r_d, axis=(0.0, 0.0, 1.0))
    mb_drag.add_articulation([j_fb, j_rd])
    m_drag = mb_drag.finalize(requires_grad=True)
    dof_d = int(m_drag.joint_qd_start.numpy()[j_rd])
    r_d_arr = wp.array([r_d], dtype=wp.int32)
    bq_d = np.array(
        [
            [0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
            [0.0, 0.0, 2.0, q_up[0], q_up[1], q_up[2], q_up[3]],
        ],
        dtype=np.float32,
    )

    def _eval_drag_z(p_obj: Propellers, omega_val: float, v_world: tuple[float, float, float], record: bool):
        st = m_drag.state(requires_grad=record)
        bqd = np.zeros((2, 6), dtype=np.float32)
        bqd[r_d, :3] = v_world
        jqd = np.zeros(m_drag.joint_dof_count, dtype=np.float32)
        jqd[dof_d] = omega_val
        st.body_q.assign(bq_d)
        st.body_qd.assign(bqd)
        st.joint_qd.assign(jqd)
        st.clear_forces()
        out_l = wp.zeros(1, dtype=float, requires_grad=record)
        if not record:
            p_obj.add(st)
            wp.launch(_rotor_drag_z_loss, dim=1, inputs=(st.body_f, r_d_arr), outputs=(out_l,))
            return float(out_l.numpy()[0]), None
        tp = wp.Tape()
        with tp:
            p_obj.add(st)
            wp.launch(_rotor_drag_z_loss, dim=1, inputs=(st.body_f, r_d_arr), outputs=(out_l,))
        tp.backward(loss=out_l)
        return float(out_l.numpy()[0]), float(st.joint_qd.grad.numpy()[dof_d])

    # Case 1: aero_h = 0, translational_lift = 0.001, v_hor = 20 m/s, cd = 0.05 -> d(tau_z)/d(omega) == -0.001 N*m/(rad/s).
    # Case 2: aero_h = 0, axial_inflow = 0.001, descent v_z = -5 m/s -> aero_lin = +0.005 > 0 -> d(tau_z)/d(omega) == -0.00025.
    # Case 3: aero_h = 0, axial_inflow = 0.001, climb v_z = +5 m/s -> aero_lin < 0 -> deadband around 0 -> derivative == 0.
    # Case 4: aero_h = 0.01, translational_lift = 0.001, v_hor = 20 m/s -> aero_quad > 0 -> deadband -> derivative == 0.
    # Case 5: default aero coefficients (all 0) -> quadratic omega * |omega| -> derivative == 0 at omega = 0.
    zero_cases = (
        (0.0, 1.0e-3, 0.0, (20.0, 0.0, 0.0), -0.05 * 1.0e-3 * 20.0),
        (0.0, 0.0, 1.0e-3, (0.0, 0.0, -5.0), -0.05 * 1.0e-3 * 5.0),
        (0.0, 0.0, 1.0e-3, (0.0, 0.0, 5.0), 0.0),
        (0.01, 1.0e-3, 0.0, (20.0, 0.0, 0.0), 0.0),
        (0.0, 0.0, 0.0, (20.0, 0.0, 0.0), 0.0),
    )
    for ah, ktl, kax, v_w, exp_slope in zero_cases:
        p_case = Propellers(
            rotor_vel_dofs=wp.array([[dof_d]], dtype=wp.int32),
            rotor_bodies=wp.array([[r_d]], dtype=wp.int32),
            rotor_bases=wp.array([[b_d]], dtype=wp.int32),
            ct=[8.0e-8],
            cd=[0.05],
            aero_h=[ah],
            aero_hforce=[0.0],
            translational_lift=[ktl],
            axial_inflow=[kax],
        )
        val0, grad0 = _eval_drag_z(p_case, 0.0, v_w, record=True)
        assert val0 == 0.0 and math.isfinite(grad0)
        assert math.isclose(grad0, exp_slope, rel_tol=1e-5, abs_tol=1e-7), (ah, ktl, kax, v_w, grad0, exp_slope)
        h_z = 1.0e-2
        fd_z = (_eval_drag_z(p_case, h_z, v_w, False)[0] - _eval_drag_z(p_case, -h_z, v_w, False)[0]) / (2.0 * h_z)
        assert math.isclose(grad0, fd_z, rel_tol=2e-3, abs_tol=1e-6), (grad0, fd_z)


def test_reverse_spin_drag_opposes_rotation_and_decelerates_unpowered_rotor(tmp_path):
    """Aerodynamic reaction drag opposes reverse spin for both default and non-zero airflow terms.

    With default zero airflow coefficients at standard sea-level density, forward-spinning and stopped
    rotors (``omega >= 0``) match prior thrust and drag torque bit-for-bit, while reverse-spinning rotors
    (``omega < 0``) experience opposing drag torque that dissipates rotational energy toward zero.
    """
    import newton

    import nexus_uav as nx
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    # 1. Direct Propellers check on unflipped and 180-degree flipped rotors at +10, -10, and 0 rad/s
    # for both default zero airflow coefficients and non-zero translational_lift.
    q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
    q_flipped = wp.quat_identity()
    builder = newton.ModelBuilder()
    base = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=2.0, inertia=wp.mat33(np.eye(3) * 0.02)
    )
    r0 = builder.add_link(
        xform=wp.transform(wp.vec3(0.2, 0.2, 2.0), q_frd), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
    )
    r1 = builder.add_link(
        xform=wp.transform(wp.vec3(-0.2, 0.2, 2.0), q_flipped), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
    )
    free = builder.add_joint_free(base)
    j0 = builder.add_joint_revolute(base, r0, axis=(0.0, 0.0, 1.0))
    j1 = builder.add_joint_revolute(base, r1, axis=(0.0, 0.0, 1.0))
    builder.add_articulation([free, j0, j1])
    model = builder.finalize()

    starts = model.joint_qd_start.numpy()
    dofs = [int(starts[j0]), int(starts[j1])]
    ct, cd = 8.0e-8, 0.05
    kf = ct * RPM_PER_RADS**2
    bq = np.array(
        [
            [0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
            [0.2, 0.2, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
            [-0.2, 0.2, 2.0, q_flipped[0], q_flipped[1], q_flipped[2], q_flipped[3]],
        ],
        dtype=np.float32,
    )
    bqd = np.tile(np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
    # r0 has rotor_z = (0, 0, -1), r1 has rotor_z = (0, 0, +1).
    for k_tl in (0.0, 1.0e-3):
        props = Propellers(
            rotor_vel_dofs=wp.array([dofs], dtype=wp.int32),
            rotor_bodies=wp.array([[r0, r1]], dtype=wp.int32),
            rotor_bases=wp.array([[base, base]], dtype=wp.int32),
            ct=[ct, ct],
            cd=[cd, cd],
            aero_h=[0.0, 0.0],
            aero_hforce=[0.0, 0.0],
            translational_lift=[k_tl, k_tl],
            axial_inflow=[0.0, 0.0],
        )
        for omega_val, expected_sign in ((10.0, 1.0), (-10.0, -1.0), (0.0, 0.0)):
            state = model.state()
            jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
            jqd[dofs] = omega_val
            state.body_q.assign(bq)
            state.body_qd.assign(bqd)
            state.joint_qd.assign(jqd)
            state.clear_forces()
            props.add(state)
            bf = state.body_f.numpy()
            exp_t = kf * omega_val * omega_val + k_tl * abs(omega_val) * 20.0
            exp_drag_mag = cd * exp_t
            # Drag opposes omega * rotor_z_world: r0 z is -Z so tau_z = +expected_sign * mag; r1 z is +Z so -expected_sign * mag.
            np.testing.assert_allclose(bf[r0, 3:], [0.0, 0.0, expected_sign * exp_drag_mag], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(bf[r1, 3:], [0.0, 0.0, -expected_sign * exp_drag_mag], rtol=1e-5, atol=1e-6)

    # 2. Unpowered rollout_open_loop at 20 m/s forward speed and omega = -10 rad/s decelerates monotonically toward 0
    # for both default zero airflow coefficients and non-zero translational_lift = 1e-3.
    pytest.importorskip("pxr")
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 20.0]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.array([[20.0, 0.0, 0.0]], dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
        rotor_speeds=np.full((1, 4), -10.0, dtype=np.float32),
    )
    cmds = np.full((1, 50, 4), np.nan, dtype=np.float32)  # disarmed -> 0 V motor terminal voltage
    for tag, k_tl in (("default", 0.0), ("etl", 1.0e-3)):
        usd = quad.author(
            tmp_path / f"quad_rev_spin_{tag}.usda",
            ct=ct,
            esc={"nexus:idleDuty": 0.0, "nexus:maxDuty": 0.85, "nexus:busVoltage": 16.0},
            motor_attrs={"nexus:kv": 900.0, "nexus:resistance": 0.15, "nexus:currentLimit": 30.0},
            propeller_attrs={"nexus:cd": cd, "nexus:translationalLift": k_tl},
        )
        res = nx.rollout_open_loop(usd, init, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
        speeds = res.rotor_speeds[0]  # (51, 4)
        # Every rotor decelerates from -10 rad/s monotonically toward 0 rather than accelerating backwards.
        assert np.all(np.diff(speeds, axis=0) > 0.0)
        assert np.all(speeds[-1] > -3.0) and np.all(speeds[-1] <= 0.0)


def test_propeller_validation_rejects_invalid_aero_coefficients_and_air_density():
    """``Propellers`` and ``Propeller`` reject negative, non-finite, or boolean aerodynamic parameters."""
    z = wp.zeros((1, 1), dtype=wp.int32)
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="translational_lift"):
            Propellers(rotor_vel_dofs=z, rotor_bodies=z, rotor_bases=z, ct=[1.0], cd=[0.0], aero_h=[0.0], aero_hforce=[0.0], translational_lift=[bad])  # fmt: skip
        with pytest.raises(ValueError, match="axial_inflow"):
            Propellers(rotor_vel_dofs=z, rotor_bodies=z, rotor_bases=z, ct=[1.0], cd=[0.0], aero_h=[0.0], aero_hforce=[0.0], axial_inflow=[bad])  # fmt: skip
        with pytest.raises(ValueError, match="air_density"):
            Propellers(rotor_vel_dofs=z, rotor_bodies=z, rotor_bases=z, ct=[1.0], cd=[0.0], aero_h=[0.0], aero_hforce=[0.0], air_density=bad)  # fmt: skip
        with pytest.raises(ValueError, match="translational_lift"):
            Propeller(None, "/Vehicle/rotor_0", ct=1.0, cd=0.0, translational_lift=bad)
        with pytest.raises(ValueError, match="axial_inflow"):
            Propeller(None, "/Vehicle/rotor_0", ct=1.0, cd=0.0, axial_inflow=bad)
    with pytest.raises(ValueError, match="length"):
        Propellers(rotor_vel_dofs=z, rotor_bodies=z, rotor_bases=z, ct=[1.0], cd=[0.0], aero_h=[0.0], aero_hforce=[0.0], translational_lift=[0.0, 0.0])  # fmt: skip


def test_usd_rollout_translational_lift_and_axial_inflow_and_backward_compatibility(tmp_path):
    """Propeller airflow terms authored in Universal Scene Description (USD) act in ``rollout_open_loop`` and match defaults bit-for-bit when zero."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import nexus_uav as nx
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    plain_usd = quad.author(tmp_path / "quad_plain.usda")
    zero_usd = quad.author(
        tmp_path / "quad_zero.usda",
        propeller_attrs={"nexus:translationalLift": 0.0, "nexus:axialInflow": 0.0},
    )
    etl_usd = quad.author(tmp_path / "quad_etl.usda", propeller_attrs={"nexus:translationalLift": 1.0e-3})
    ax_usd = quad.author(tmp_path / "quad_ax.usda", propeller_attrs={"nexus:axialInflow": 1.5e-3})

    # Upright Forward Right Down (FRD) orientation: rotated 180 deg about X so body -z points world +Z.
    init_fwd = nx.RolloutState(
        position=np.array([[0.0, 0.0, 20.0]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.array([[15.0, 0.0, 0.0]], dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
        rotor_speeds=np.full((1, 4), 250.0, dtype=np.float32),
    )
    init_climb = nx.RolloutState(
        position=np.array([[0.0, 0.0, 20.0]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.array([[0.0, 0.0, 8.0]], dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
        rotor_speeds=np.full((1, 4), 250.0, dtype=np.float32),
    )
    cmds = np.full((1, 20, 4), 0.6, dtype=np.float32)

    r_plain = nx.rollout_open_loop(plain_usd, init_fwd, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    r_zero = nx.rollout_open_loop(zero_usd, init_fwd, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    r_etl = nx.rollout_open_loop(etl_usd, init_fwd, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    r_plain_climb = nx.rollout_open_loop(plain_usd, init_climb, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    r_ax_climb = nx.rollout_open_loop(ax_usd, init_climb, cmds, dt=0.004, scene=sv.SCENE, device="cpu")

    # Explicit 0.0 attributes match unauthored schema defaults bit-for-bit.
    np.testing.assert_array_equal(r_plain.position, r_zero.position)
    np.testing.assert_array_equal(r_plain.linear_velocity, r_zero.linear_velocity)
    # Effective translational lift increases upward vertical velocity in forward flight.
    assert float(r_etl.linear_velocity[0, -1, 2]) > float(r_plain.linear_velocity[0, -1, 2]) + 0.5
    # Axial inflow reduces upward thrust while climbing.
    assert float(r_ax_climb.linear_velocity[0, -1, 2]) < float(r_plain_climb.linear_velocity[0, -1, 2]) - 0.3

    # rollout_open_loop rejects negative translationalLift, negative axialInflow, and bad ESC throttle modes.
    bad_tl = quad.author(tmp_path / "bad_tl.usda", propeller_attrs={"nexus:translationalLift": -0.1})
    with pytest.raises(ValueError, match="translational_lift"):
        nx.rollout_open_loop(bad_tl, init_fwd, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    bad_ax = quad.author(tmp_path / "bad_ax.usda", propeller_attrs={"nexus:axialInflow": -0.1})
    with pytest.raises(ValueError, match="axial_inflow"):
        nx.rollout_open_loop(bad_ax, init_fwd, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    bad_esc = quad.author(tmp_path / "bad_esc.usda", esc={"nexus:throttleMode": "voltage_compensated"})
    with pytest.raises(ValueError, match="nexus:nominalVoltage"):
        nx.rollout_open_loop(bad_esc, init_fwd, cmds, dt=0.004, scene=sv.SCENE, device="cpu")


def _check_bit_for_bit_default_parity(device: str) -> None:
    """Verify exact float32 bit-for-bit equality against pre-patch equations for ``omega >= 0``."""
    import newton

    from nexus_uav._src.vehicle.actuators.motor import Motors

    with wp.ScopedDevice(device):
        q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
        q_flipped = wp.quat_identity()
        builder = newton.ModelBuilder()
        base = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=2.0, inertia=wp.mat33(np.eye(3) * 0.02)
        )
        r0 = builder.add_link(
            xform=wp.transform(wp.vec3(0.2, 0.2, 2.0), q_frd), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
        )
        r1 = builder.add_link(
            xform=wp.transform(wp.vec3(-0.2, 0.2, 2.0), q_flipped), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
        )
        free = builder.add_joint_free(base)
        j0 = builder.add_joint_revolute(base, r0, axis=(0.0, 0.0, 1.0))
        j1 = builder.add_joint_revolute(base, r1, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([free, j0, j1])
        model = builder.finalize()

        starts = model.joint_qd_start.numpy()
        dofs = wp.array([[int(starts[j0]), int(starts[j1])]], dtype=wp.int32)
        bodies = wp.array([[r0, r1]], dtype=wp.int32)
        bases = wp.array([[base, base]], dtype=wp.int32)
        ct = [CT, CT * 0.73]
        cd = [0.05, 0.037]
        aero_h = [0.023, 0.0]
        aero_hforce = [1.13e-3, 0.0]
        thrust_scale = wp.array([[1.07, 0.91]], dtype=float)
        drag_scale = wp.array([[0.94, 1.12]], dtype=float)
        props = Propellers(
            rotor_vel_dofs=dofs,
            rotor_bodies=bodies,
            rotor_bases=bases,
            ct=ct,
            cd=cd,
            aero_h=aero_h,
            aero_hforce=aero_hforce,
            translational_lift=[0.0, 0.0],
            axial_inflow=[0.0, 0.0],
            air_density=STANDARD_AIR_DENSITY,
            thrust_scale=thrust_scale,
            drag_scale=drag_scale,
        )
        motors = Motors(rotor_vel_dofs=dofs, kv=[500.0, 500.0], resistance=[0.2, 0.2], current_limit=[40.0, 40.0])
        kf_wp = wp.array((np.asarray(ct, dtype=np.float64) * RPM_PER_RADS * RPM_PER_RADS).astype(np.float32), dtype=float)  # fmt: skip
        cd_wp = wp.array(np.asarray(cd, dtype=np.float32), dtype=float)
        ah_wp = wp.array(np.asarray(aero_h, dtype=np.float32), dtype=float)
        ahf_wp = wp.array(np.asarray(aero_hforce, dtype=np.float32), dtype=float)
        bq = np.array(
            [
                [0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
                [0.2, 0.2, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
                [-0.2, 0.2, 2.0, q_flipped[0], q_flipped[1], q_flipped[2], q_flipped[3]],
            ],
            dtype=np.float32,
        )
        voltage = wp.array([[12.5, 14.0]], dtype=float)
        cur_new = wp.zeros((1, 2), dtype=float)
        cur_ref = wp.zeros((1, 2), dtype=float)

        for om_pair, v_world in (
            ((247.3, 189.1), (11.7, -6.3, 4.2)),
            ((247.3, 189.1), (0.0, 0.0, 0.0)),
            ((12.5, 0.0), (35.0, -28.0, 3.0)),  # clamps thrust to 0 on rotor 0 via aero_h, stopped rotor 1
            ((0.0, 0.0), (15.0, 8.0, -4.0)),
        ):
            st_new, st_ref = model.state(), model.state()
            ctrl_new, ctrl_ref = model.control(), model.control()
            bqd = np.tile(np.array([*v_world, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
            jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
            jqd[int(starts[j0])] = om_pair[0]
            jqd[int(starts[j1])] = om_pair[1]
            for st, ctrl in ((st_new, ctrl_new), (st_ref, ctrl_ref)):
                st.body_q.assign(bq)
                st.body_qd.assign(bqd)
                st.joint_qd.assign(jqd)
                st.clear_forces()
                ctrl.joint_f.zero_()

            motors.step(voltage, st_new, ctrl_new, 0.004, cur_new)
            props.add(st_new)

            motors.step(voltage, st_ref, ctrl_ref, 0.004, cur_ref)
            wp.launch(
                _legacy_propeller_wrench,
                dim=(1, 2),
                inputs=(
                    kf_wp,
                    cd_wp,
                    ah_wp,
                    ahf_wp,
                    thrust_scale,
                    drag_scale,
                    bases,
                    dofs,
                    bodies,
                    st_ref.joint_qd,
                    st_ref.body_q,
                    st_ref.body_qd,
                ),
                outputs=(st_ref.body_f,),
            )
            wp.synchronize()
            assert np.array_equal(st_new.body_f.numpy(), st_ref.body_f.numpy()), (
                device,
                om_pair,
                v_world,
                st_new.body_f.numpy(),
                st_ref.body_f.numpy(),
            )
            assert np.array_equal(ctrl_new.joint_f.numpy(), ctrl_ref.joint_f.numpy())


def test_default_propellers_match_pre_patch_equations_bit_for_bit_on_cpu():
    """With default zero new airflow coefficients at sea-level density, CPU wrenches match pre-patch bit-for-bit."""
    _check_bit_for_bit_default_parity("cpu")


@pytest.mark.gpu
def test_default_propellers_match_pre_patch_equations_bit_for_bit_on_cuda():
    """With default zero new airflow coefficients at sea-level density, CUDA wrenches match pre-patch bit-for-bit."""
    _check_bit_for_bit_default_parity("cuda:0")


def _check_default_parameter_gradients(device: str) -> None:
    """Verify ``wp.Tape`` parameter gradients at defaults ``(0.0, 0.0, 1.225)`` match analytical values and finite differences."""
    import newton

    omega, vx, vy, v_axial, kf, aero_h, aero_hforce = 250.0, 10.0, 0.0, 2.0, 1.0e-4, 0.0, 0.0
    t0 = kf * omega * omega  # 6.25 N

    with wp.ScopedDevice(device):

        def _eval_t(tl: float, ax: float, rho: float) -> float:
            tl_a = wp.array([tl], dtype=float)
            ax_a = wp.array([ax], dtype=float)
            rho_a = wp.array([rho], dtype=float)
            out = wp.zeros(1, dtype=float)
            wp.launch(
                _prop_param_thrust,
                dim=1,
                inputs=(omega, vx, vy, v_axial, kf, aero_h, aero_hforce, tl_a, ax_a, rho_a),
                outputs=(out,),
            )
            wp.synchronize()
            return float(out.numpy()[0])

        tl_a = wp.array([0.0], dtype=float, requires_grad=True)
        ax_a = wp.array([0.0], dtype=float, requires_grad=True)
        rho_a = wp.array([STANDARD_AIR_DENSITY], dtype=float, requires_grad=True)
        out = wp.zeros(1, dtype=float, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(
                _prop_param_thrust,
                dim=1,
                inputs=(omega, vx, vy, v_axial, kf, aero_h, aero_hforce, tl_a, ax_a, rho_a),
                outputs=(out,),
            )
        tape.backward(loss=out)
        wp.synchronize()

        g_tl = float(tl_a.grad.numpy()[0])
        g_ax = float(ax_a.grad.numpy()[0])
        g_rho = float(rho_a.grad.numpy()[0])

        # Exact analytical slopes at defaults: dT/d(tl) = 2500, dT/d(ax) = -500, dT/d(rho) = T / 1.225.
        assert math.isclose(g_tl, omega * vx, rel_tol=1e-5)
        assert math.isclose(g_ax, -omega * v_axial, rel_tol=1e-5)
        assert math.isclose(g_rho, t0 / STANDARD_AIR_DENSITY, rel_tol=1e-5)

        h_coeff, h_rho = 1.0e-5, 1.0e-3
        fd_tl = (_eval_t(h_coeff, 0.0, STANDARD_AIR_DENSITY) - _eval_t(-h_coeff, 0.0, STANDARD_AIR_DENSITY)) / (
            2.0 * h_coeff
        )
        fd_ax = (_eval_t(0.0, h_coeff, STANDARD_AIR_DENSITY) - _eval_t(0.0, -h_coeff, STANDARD_AIR_DENSITY)) / (
            2.0 * h_coeff
        )
        fd_rho = (_eval_t(0.0, 0.0, STANDARD_AIR_DENSITY + h_rho) - _eval_t(0.0, 0.0, STANDARD_AIR_DENSITY - h_rho)) / (
            2.0 * h_rho
        )
        assert math.isclose(g_tl, fd_tl, rel_tol=2e-3)
        assert math.isclose(g_ax, fd_ax, rel_tol=2e-3)
        assert math.isclose(g_rho, fd_rho, rel_tol=2e-3)

        # Also verify Propellers.add propagates parameter gradients into _translational_lift and _axial_inflow at 0.0.
        q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
        builder = newton.ModelBuilder()
        base = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)
        )
        rotor = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=0.01, inertia=wp.mat33(np.eye(3) * 1e-4)
        )
        free = builder.add_joint_free(base)
        spin = builder.add_joint_revolute(base, rotor, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([free, spin])
        model = builder.finalize(requires_grad=True)
        dof = int(model.joint_qd_start.numpy()[spin])
        props = Propellers(
            rotor_vel_dofs=wp.array([[dof]], dtype=wp.int32),
            rotor_bodies=wp.array([[rotor]], dtype=wp.int32),
            rotor_bases=wp.array([[base]], dtype=wp.int32),
            ct=[kf / RPM_PER_RADS**2],
            cd=[0.05],
            aero_h=[0.0],
            aero_hforce=[0.0],
            translational_lift=[0.0],
            axial_inflow=[0.0],
            air_density=STANDARD_AIR_DENSITY,
        )
        props._translational_lift = wp.array([0.0], dtype=float, requires_grad=True)
        props._axial_inflow = wp.array([0.0], dtype=float, requires_grad=True)
        state = model.state(requires_grad=True)
        bq = np.tile(np.array([0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]], dtype=np.float32), (2, 1))
        bqd = np.zeros((2, 6), dtype=np.float32)
        bqd[rotor, :3] = (vx, vy, v_axial)
        jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
        jqd[dof] = omega
        state.body_q.assign(bq)
        state.body_qd.assign(bqd)
        state.joint_qd.assign(jqd)
        state.clear_forces()
        bodies_1d = wp.array([rotor], dtype=wp.int32)
        loss = wp.zeros(1, dtype=float, requires_grad=True)
        tape_w = wp.Tape()
        with tape_w:
            props.add(state)
            wp.launch(_rotor_wrench_loss, dim=1, inputs=(state.body_f, bodies_1d), outputs=(loss,))
        tape_w.backward(loss=loss)
        wp.synchronize()
        # _rotor_wrench_loss weighs f_z by 2.3 and tau_z by 0.5 (tau_z = +0.05 * T for q_frd rotor).
        scale = 2.3 + 0.5 * 0.05
        assert math.isclose(float(props._translational_lift.grad.numpy()[0]), scale * omega * vx, rel_tol=1e-4)
        assert math.isclose(float(props._axial_inflow.grad.numpy()[0]), -scale * omega * v_axial, rel_tol=1e-4)


def test_default_parameter_gradients_at_zero_and_sea_level_on_cpu():
    """``wp.Tape`` parameter gradients at defaults ``(0.0, 0.0, 1.225)`` are exact on CPU."""
    _check_default_parameter_gradients("cpu")


@pytest.mark.gpu
def test_default_parameter_gradients_at_zero_and_sea_level_on_cuda():
    """``wp.Tape`` parameter gradients at defaults ``(0.0, 0.0, 1.225)`` are exact on CUDA."""
    _check_default_parameter_gradients("cuda:0")


@pytest.mark.gpu
def test_cuda_translational_lift_and_axial_inflow_match_analytical_and_cpu():
    """CUDA ``propeller_force`` and ``Propellers.add`` match analytical equations and CPU across unflipped and flipped rotors."""
    import newton

    k_tl, k_ax, k_hf, aero_h = 9.26e-4, 1.285e-3, 1.1e-3, 0.02
    rho = 0.98
    sigma = rho / STANDARD_AIR_DENSITY
    cases = (
        (OMEGA, 0.0, 0.0, 0.0),
        (OMEGA, 12.0, -5.0, 0.0),
        (OMEGA, 8.0, -6.0, 4.5),
        (OMEGA, -4.0, 7.0, -3.5),
        (OMEGA, 0.0, 0.0, 1.0e4),
        (0.0, 10.0, -4.0, 3.0),
    )
    cpu_ref = [
        _run(
            om,
            vx,
            vy,
            v_axial=vz,
            aero_h=aero_h,
            aero_hforce=k_hf,
            translational_lift=k_tl,
            axial_inflow=k_ax,
            air_density=rho,
        )
        for om, vx, vy, vz in cases
    ]

    with wp.ScopedDevice("cuda:0"):
        om_arr = wp.array([c[0] for c in cases], dtype=float)
        v_arr = wp.array([wp.vec3(c[1], c[2], c[3]) for c in cases], dtype=wp.vec3)
        out = wp.zeros(len(cases), dtype=wp.vec3)
        wp.launch(
            _prop_array, dim=len(cases), inputs=(om_arr, v_arr, KF, aero_h, k_hf, k_tl, k_ax, rho), outputs=(out,)
        )
        wp.synchronize()
        gpu_vals = out.numpy()

        for idx, (om, vx, vy, vz) in enumerate(cases):
            v_hor = math.hypot(vx, vy)
            exp_t = max(
                sigma * (KF * om * om + k_tl * abs(om) * v_hor - k_ax * abs(om) * vz - aero_h * (vx * vx + vy * vy)),
                0.0,
            )
            exp_hx = -sigma * k_hf * abs(om) * vx
            exp_hy = -sigma * k_hf * abs(om) * vy
            np.testing.assert_allclose(gpu_vals[idx], [exp_hx, exp_hy, exp_t], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gpu_vals[idx], cpu_ref[idx], rtol=1e-5, atol=1e-5)

        # Articulated unflipped and flipped rotors on CUDA match analytical thrust, H-force, and reaction torque.
        q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
        q_flipped = wp.quat_identity()
        builder = newton.ModelBuilder()
        base = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=2.0, inertia=wp.mat33(np.eye(3) * 0.02)
        )
        r0 = builder.add_link(
            xform=wp.transform(wp.vec3(0.2, 0.2, 2.0), q_frd), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
        )
        r1 = builder.add_link(
            xform=wp.transform(wp.vec3(-0.2, 0.2, 2.0), q_flipped), mass=0.02, inertia=wp.mat33(np.eye(3) * 1e-4)
        )
        free = builder.add_joint_free(base)
        j0 = builder.add_joint_revolute(base, r0, axis=(0.0, 0.0, 1.0))
        j1 = builder.add_joint_revolute(base, r1, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([free, j0, j1])
        model = builder.finalize()

        starts = model.joint_qd_start.numpy()
        dofs = [int(starts[j0]), int(starts[j1])]
        cd = 0.03
        omega = 240.0
        props = Propellers(
            rotor_vel_dofs=wp.array([dofs], dtype=wp.int32),
            rotor_bodies=wp.array([[r0, r1]], dtype=wp.int32),
            rotor_bases=wp.array([[base, base]], dtype=wp.int32),
            ct=[CT, CT],
            cd=[cd, cd],
            aero_h=[0.0, 0.0],
            aero_hforce=[k_hf, k_hf],
            translational_lift=[k_tl, k_tl],
            axial_inflow=[k_ax, k_ax],
            air_density=rho,
        )
        for v_world in ((10.0, -4.0, 5.0), (10.0, -4.0, -5.0)):
            state = model.state()
            bq = np.array(
                [
                    [0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
                    [0.2, 0.2, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
                    [-0.2, 0.2, 2.0, q_flipped[0], q_flipped[1], q_flipped[2], q_flipped[3]],
                ],
                dtype=np.float32,
            )
            bqd = np.tile(np.array([*v_world, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
            jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
            jqd[dofs] = omega
            state.body_q.assign(bq)
            state.body_qd.assign(bqd)
            state.joint_qd.assign(jqd)
            state.clear_forces()

            props.add(state)
            wp.synchronize()
            bf = state.body_f.numpy()

            v_hor = math.hypot(v_world[0], v_world[1])
            exp_t = sigma * (KF * omega * omega + k_tl * omega * v_hor - k_ax * omega * v_world[2])
            exp_fx = -sigma * k_hf * omega * v_world[0]
            exp_fy = -sigma * k_hf * omega * v_world[1]
            np.testing.assert_allclose(bf[r0, :3], [exp_fx, exp_fy, exp_t], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(bf[r1, :3], [exp_fx, exp_fy, exp_t], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(bf[r0, 3:], [0.0, 0.0, cd * exp_t], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(bf[r1, 3:], [0.0, 0.0, -cd * exp_t], rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_cuda_propeller_tape_gradients_match_central_finite_differences():
    """CUDA ``wp.Tape`` gradients for ``propeller_force`` and ``Propellers.add`` match finite differences and stay finite at zero horizontal speed."""
    import newton

    aero_h, aero_hforce, k_tl, k_ax, rho = 0.02, 1.1e-3, 9.26e-4, 1.285e-3, 1.05
    sigma = rho / STANDARD_AIR_DENSITY

    with wp.ScopedDevice("cuda:0"):

        def _eval_loss(omega_val: float, vel_val: tuple[float, float, float]) -> float:
            om_a = wp.array([omega_val], dtype=float)
            v_a = wp.array([wp.vec3(*vel_val)], dtype=wp.vec3)
            out = wp.zeros(1, dtype=wp.vec3)
            loss = wp.zeros(1, dtype=float)
            wp.launch(_prop_array, dim=1, inputs=(om_a, v_a, KF, aero_h, aero_hforce, k_tl, k_ax, rho), outputs=(out,))
            wp.launch(_weighted_vec3_loss, dim=1, inputs=(out,), outputs=(loss,))
            wp.synchronize()
            return float(loss.numpy()[0])

        for omega_val, vel_val in ((250.0, (9.0, -6.0, 3.5)), (220.0, (-4.0, 7.0, -2.5))):
            om_a = wp.array([omega_val], dtype=float, requires_grad=True)
            v_a = wp.array([wp.vec3(*vel_val)], dtype=wp.vec3, requires_grad=True)
            out = wp.zeros(1, dtype=wp.vec3, requires_grad=True)
            loss = wp.zeros(1, dtype=float, requires_grad=True)
            tape = wp.Tape()
            with tape:
                wp.launch(
                    _prop_array, dim=1, inputs=(om_a, v_a, KF, aero_h, aero_hforce, k_tl, k_ax, rho), outputs=(out,)
                )
                wp.launch(_weighted_vec3_loss, dim=1, inputs=(out,), outputs=(loss,))
            tape.backward(loss=loss)
            wp.synchronize()
            grad_om = float(om_a.grad.numpy()[0])
            grad_v = v_a.grad.numpy()[0]

            h_om = 5.0e-2
            fd_om = (_eval_loss(omega_val + h_om, vel_val) - _eval_loss(omega_val - h_om, vel_val)) / (2.0 * h_om)
            assert math.isclose(grad_om, fd_om, rel_tol=2e-3, abs_tol=1e-4)

            h_v = 2.0e-2
            for axis in range(3):
                vp, vm = list(vel_val), list(vel_val)
                vp[axis] += h_v
                vm[axis] -= h_v
                fd_v = (_eval_loss(omega_val, tuple(vp)) - _eval_loss(omega_val, tuple(vm))) / (2.0 * h_v)
                assert math.isclose(float(grad_v[axis]), fd_v, rel_tol=2e-3, abs_tol=1e-4)

        for omega_val, vel_val in (
            (250.0, (0.0, 0.0, 2.0)),
            (250.0, (0.0, 0.0, 0.0)),
            (250.0, (1.0e-7, 0.0, 0.0)),
            (0.0, (0.0, 0.0, 0.0)),
        ):
            om_a = wp.array([omega_val], dtype=float, requires_grad=True)
            v_a = wp.array([wp.vec3(*vel_val)], dtype=wp.vec3, requires_grad=True)
            out = wp.zeros(1, dtype=wp.vec3, requires_grad=True)
            loss = wp.zeros(1, dtype=float, requires_grad=True)
            tape = wp.Tape()
            with tape:
                wp.launch(
                    _prop_array, dim=1, inputs=(om_a, v_a, KF, aero_h, aero_hforce, k_tl, k_ax, rho), outputs=(out,)
                )
                wp.launch(_weighted_vec3_loss, dim=1, inputs=(out,), outputs=(loss,))
            tape.backward(loss=loss)
            wp.synchronize()
            grad_om = float(om_a.grad.numpy()[0])
            grad_v = v_a.grad.numpy()[0]
            assert math.isfinite(grad_om) and np.all(np.isfinite(grad_v))
            if omega_val > 0.0 and vel_val[0] == 0.0 and vel_val[1] == 0.0:
                expected_dv = [
                    1.3 * (-sigma * aero_hforce * omega_val),
                    -0.7 * (-sigma * aero_hforce * omega_val),
                    2.1 * (-sigma * k_ax * omega_val),
                ]
                np.testing.assert_allclose(grad_v, expected_dv, rtol=1e-5, atol=1e-5)

        # Full Propellers.add kernel wp.Tape check on CUDA (interior point and zero horizontal velocity).
        builder = newton.ModelBuilder()
        q_frd = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
        base = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)
        )
        rotor = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=0.01, inertia=wp.mat33(np.eye(3) * 1e-4)
        )
        free = builder.add_joint_free(base)
        spin = builder.add_joint_revolute(base, rotor, axis=(0.0, 0.0, 1.0))
        builder.add_articulation([free, spin])
        model = builder.finalize(requires_grad=True)

        dof = int(model.joint_qd_start.numpy()[spin])
        props = Propellers(
            rotor_vel_dofs=wp.array([[dof]], dtype=wp.int32),
            rotor_bodies=wp.array([[rotor]], dtype=wp.int32),
            rotor_bases=wp.array([[base]], dtype=wp.int32),
            ct=[CT],
            cd=[0.04],
            aero_h=[0.01],
            aero_hforce=[1.0e-3],
            translational_lift=[9.0e-4],
            axial_inflow=[1.3e-3],
            air_density=1.1,
        )
        bodies_1d = wp.array([rotor], dtype=wp.int32)

        def _run_kernel(omega_val: float, v_world: tuple[float, float, float], record: bool):
            state = model.state(requires_grad=record)
            bq = np.tile(np.array([0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]], dtype=np.float32), (2, 1))
            bqd = np.zeros((2, 6), dtype=np.float32)
            bqd[rotor, :3] = v_world
            jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
            jqd[dof] = omega_val
            state.body_q.assign(bq)
            state.body_qd.assign(bqd)
            state.joint_qd.assign(jqd)
            state.clear_forces()
            loss = wp.zeros(1, dtype=float, requires_grad=record)
            if not record:
                props.add(state)
                wp.launch(_rotor_wrench_loss, dim=1, inputs=(state.body_f, bodies_1d), outputs=(loss,))
                wp.synchronize()
                return float(loss.numpy()[0]), None, None
            tape = wp.Tape()
            with tape:
                props.add(state)
                wp.launch(_rotor_wrench_loss, dim=1, inputs=(state.body_f, bodies_1d), outputs=(loss,))
            tape.backward(loss=loss)
            wp.synchronize()
            return (
                float(loss.numpy()[0]),
                float(state.joint_qd.grad.numpy()[dof]),
                state.body_qd.grad.numpy()[rotor, :3].copy(),
            )

        for om0, v0 in ((240.0, (8.0, -5.0, 3.0)), (-120.0, (8.0, -5.0, 3.0)), (-10.0, (20.0, 0.0, 0.0))):
            _, grad_om, grad_v = _run_kernel(om0, v0, record=True)
            h_om = 5.0e-2
            fd_om = (_run_kernel(om0 + h_om, v0, False)[0] - _run_kernel(om0 - h_om, v0, False)[0]) / (2.0 * h_om)
            assert math.isclose(grad_om, fd_om, rel_tol=2e-3, abs_tol=1e-4)
            h_v = 2.0e-2
            for axis in range(3):
                vp, vm = list(v0), list(v0)
                vp[axis] += h_v
                vm[axis] -= h_v
                fd_v = (_run_kernel(om0, tuple(vp), False)[0] - _run_kernel(om0, tuple(vm), False)[0]) / (2.0 * h_v)
                assert math.isclose(float(grad_v[axis]), fd_v, rel_tol=2e-3, abs_tol=1e-4)

        for om_edge, v_edge in ((240.0, (0.0, 0.0, 2.0)), (0.0, (0.0, 0.0, 0.0)), (0.0, (20.0, 0.0, 2.0))):
            _, grad_om_edge, grad_v_edge = _run_kernel(om_edge, v_edge, record=True)
            assert math.isfinite(grad_om_edge) and np.all(np.isfinite(grad_v_edge))

        # Exact C1 signed reaction-torque derivative through omega = 0 on CUDA across all activation branches.
        q_up = wp.quat_identity()
        mb_drag = newton.ModelBuilder()
        b_d = mb_drag.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_frd), mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)
        )
        r_d = mb_drag.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), q_up), mass=0.01, inertia=wp.mat33(np.eye(3) * 1e-4)
        )
        j_fb = mb_drag.add_joint_free(b_d)
        j_rd = mb_drag.add_joint_revolute(b_d, r_d, axis=(0.0, 0.0, 1.0))
        mb_drag.add_articulation([j_fb, j_rd])
        m_drag = mb_drag.finalize(requires_grad=True)
        dof_d = int(m_drag.joint_qd_start.numpy()[j_rd])
        r_d_arr = wp.array([r_d], dtype=wp.int32)
        bq_d = np.array(
            [
                [0.0, 0.0, 2.0, q_frd[0], q_frd[1], q_frd[2], q_frd[3]],
                [0.0, 0.0, 2.0, q_up[0], q_up[1], q_up[2], q_up[3]],
            ],
            dtype=np.float32,
        )

        def _eval_drag_z_cuda(p_obj: Propellers, omega_val: float, v_world: tuple[float, float, float], record: bool):
            st = m_drag.state(requires_grad=record)
            bqd = np.zeros((2, 6), dtype=np.float32)
            bqd[r_d, :3] = v_world
            jqd = np.zeros(m_drag.joint_dof_count, dtype=np.float32)
            jqd[dof_d] = omega_val
            st.body_q.assign(bq_d)
            st.body_qd.assign(bqd)
            st.joint_qd.assign(jqd)
            st.clear_forces()
            out_l = wp.zeros(1, dtype=float, requires_grad=record)
            if not record:
                p_obj.add(st)
                wp.launch(_rotor_drag_z_loss, dim=1, inputs=(st.body_f, r_d_arr), outputs=(out_l,))
                wp.synchronize()
                return float(out_l.numpy()[0]), None
            tp = wp.Tape()
            with tp:
                p_obj.add(st)
                wp.launch(_rotor_drag_z_loss, dim=1, inputs=(st.body_f, r_d_arr), outputs=(out_l,))
            tp.backward(loss=out_l)
            wp.synchronize()
            return float(out_l.numpy()[0]), float(st.joint_qd.grad.numpy()[dof_d])

        for ah, ktl, kax, v_w, exp_slope in (
            (0.0, 1.0e-3, 0.0, (20.0, 0.0, 0.0), -0.05 * 1.0e-3 * 20.0),
            (0.0, 0.0, 1.0e-3, (0.0, 0.0, -5.0), -0.05 * 1.0e-3 * 5.0),
            (0.0, 0.0, 1.0e-3, (0.0, 0.0, 5.0), 0.0),
            (0.01, 1.0e-3, 0.0, (20.0, 0.0, 0.0), 0.0),
            (0.0, 0.0, 0.0, (20.0, 0.0, 0.0), 0.0),
        ):
            p_case = Propellers(
                rotor_vel_dofs=wp.array([[dof_d]], dtype=wp.int32),
                rotor_bodies=wp.array([[r_d]], dtype=wp.int32),
                rotor_bases=wp.array([[b_d]], dtype=wp.int32),
                ct=[8.0e-8],
                cd=[0.05],
                aero_h=[ah],
                aero_hforce=[0.0],
                translational_lift=[ktl],
                axial_inflow=[kax],
            )
            val0, grad0 = _eval_drag_z_cuda(p_case, 0.0, v_w, record=True)
            assert val0 == 0.0 and math.isfinite(grad0)
            assert math.isclose(grad0, exp_slope, rel_tol=1e-5, abs_tol=1e-7)
            h_z = 1.0e-2
            fd_z = (_eval_drag_z_cuda(p_case, h_z, v_w, False)[0] - _eval_drag_z_cuda(p_case, -h_z, v_w, False)[0]) / (
                2.0 * h_z
            )
            assert math.isclose(grad0, fd_z, rel_tol=2e-3, abs_tol=1e-6)
