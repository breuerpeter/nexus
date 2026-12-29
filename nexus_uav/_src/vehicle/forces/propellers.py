"""The propellers: the force element of each rotor, and the propeller model it runs.

Each rotor's rigid body applies the ``NexusPropellerAPI`` schema in the vehicle's Universal Scene
Description (USD) file, and the registry builds it as :class:`Propeller`, one force element per rotor. The element turns
its rotor's solver-integrated speed Ω and the hub's airflow velocity into axial thrust and in-plane H-force,
through :func:`propeller_force`, plus reaction drag torque, and adds them to the rotor body's wrench in
``state.body_f`` in one device stage, ``propeller``. The revolute joint transmits the lift to the airframe and
the motor's reaction torque yaws it; putting the drag on the base would double-count the motor reaction, the
runaway-yaw lesson from the original conformed-actuator validation. :class:`Propellers` runs the same kernel
over the rotors of many vehicles at once, as the RL task and the gradient rollout step them.

The propeller model, :func:`propeller_force`: given a motor speed ``Ω``, the rotor hub's in-plane velocity
``(vx, vy)``, and the hub's axial velocity ``v_axial`` along the thrust axis (positive when climbing along
the thrust direction), it returns the in-plane H-force and scalar axial thrust scaled by
``sigma = air_density / STANDARD_AIR_DENSITY``:

* **axial thrust**
  ``= max(sigma · (kf·Ω² + translational_lift·|Ω|·v_hor − axial_inflow·|Ω|·v_axial − aero_h·|v_hor|²), 0)``,
  where ``v_hor = sqrt(vx² + vy² + eps) − sqrt(eps)`` is a smooth horizontal speed norm that vanishes
  identically at ``(vx, vy) = (0, 0)`` while keeping ``wp.Tape`` gradients finite at zero airspeed.
* **in-plane H-force** ``= −sigma · aero_hforce · |Ω| · (vx, vy)``: rotor in-plane drag, opposing horizontal
  motion and scaling with rotor speed.

Every run, every differentiable or RL rollout, and the sampling Model Predictive Control (MPC) planner's own
model run this one propeller model. With ``aero_h = aero_hforce = translational_lift = axial_inflow = 0`` at
``STANDARD_AIR_DENSITY``, it reduces **exactly** to ``(0, 0, kf·Ω²)``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.vehicle.forces.drag import STANDARD_AIR_DENSITY, _check_air_density
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, rotors_of

# Smoothing floor for |v_hor| = sqrt(vx^2 + vy^2 + eps) - sqrt(eps): zero at rest, finite gradient everywhere.
_VHOR_EPS = 1.0e-12
_VHOR_SQRT_EPS = 1.0e-6

__all__ = ["RPM_PER_RADS", "Propeller", "Propellers", "check_propeller_coeffs", "propeller_force"]


def check_propeller_coeffs(
    path: str,
    *,
    ct: Any,
    cd: Any,
    aero_h: Any,
    aero_hforce: Any,
    translational_lift: Any = 0.0,
    axial_inflow: Any = 0.0,
) -> tuple[float, float, float, float, float, float]:
    """Check finite non-negative propeller coefficients for one rotor.

    Args:
        path: Prim or diagnostic label named in error messages.
        ct: Static thrust coefficient in newtons per (revolution per minute) squared.
        cd: Reaction torque per unit thrust in meters.
        aero_h: Quadratic forward-flight thrust-loss coefficient in kilograms per meter.
        aero_hforce: In-plane rotor H-force drag coefficient in kilograms per radian.
        translational_lift: Effective translational lift coefficient in kilograms per radian.
        axial_inflow: Axial inflow thrust coefficient in kilograms per radian.

    Returns:
        Validated ``(ct, cd, aero_h, aero_hforce, translational_lift, axial_inflow)`` float tuple.

    Raises:
        ValueError: Any coefficient is boolean, non-numeric, non-finite, or negative.
    """
    out: list[float] = []
    for name, raw in (
        ("ct", ct),
        ("cd", cd),
        ("aero_h", aero_h),
        ("aero_hforce", aero_hforce),
        ("translational_lift", translational_lift),
        ("axial_inflow", axial_inflow),
    ):
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.integer, np.floating)):
            raise ValueError(f"{path}: propeller {name} must be a number, got {raw!r}")
        val = float(raw)
        if not (math.isfinite(val) and val >= 0.0):
            raise ValueError(f"{path}: propeller {name} must be finite and non-negative, got {val:g}")
        out.append(val)
    return (out[0], out[1], out[2], out[3], out[4], out[5])


@wp.func
def propeller_force(
    omega: float,
    vx: float,
    vy: float,
    kf: float,
    aero_h: float,
    aero_hforce: float,
    v_axial: float = 0.0,
    translational_lift: float = 0.0,
    axial_inflow: float = 0.0,
    air_density: float = STANDARD_AIR_DENSITY,
) -> wp.vec3:
    """Body-frame propeller force from rotor speed ``omega`` and hub airflow ``(vx, vy, v_axial)``.

    Returns ``(h_x, h_y, thrust_mag)``: in-plane H-force x and y and scalar axial thrust.
    ``kf = ct·RPM_PER_RADS²`` gives static thrust ``kf·Ω²`` at ``STANDARD_AIR_DENSITY``.
    ``v_axial`` is the rotor hub velocity along the thrust axis (positive when climbing into inflow).
    Reduces to ``(0, 0, kf·Ω²)`` when all airflow coefficients are 0 at standard air density.
    """
    abs_omega = wp.abs(omega)
    f0 = kf * omega * omega  # scalar static thrust [N], always >= 0
    vh2 = vx * vx + vy * vy  # in-plane airflow speed squared
    raw_thrust = f0 - aero_h * vh2  # exact pre-patch float32 order when new airflow terms are 0
    if translational_lift != 0.0 or axial_inflow != 0.0:
        v_hor = wp.sqrt(vh2 + _VHOR_EPS) - _VHOR_SQRT_EPS
        raw_thrust = raw_thrust + (translational_lift * v_hor - axial_inflow * v_axial) * abs_omega
    if air_density != STANDARD_AIR_DENSITY:
        sigma = air_density / STANDARD_AIR_DENSITY
        thrust = wp.max(sigma * raw_thrust, 0.0)
        drag = -sigma * aero_hforce * abs_omega  # H-force scales with rotor speed and opposes in-plane motion
    else:
        thrust = wp.max(raw_thrust, 0.0)
        drag = -aero_hforce * abs_omega
    return wp.vec3(drag * vx, drag * vy, thrust)


@wp.func
def _signed_thrust_at_zero(
    omega: float,
    vx: float,
    vy: float,
    v_axial: float,
    aero_h: float,
    translational_lift: float,
    axial_inflow: float,
    air_density: float,
) -> float:
    """Smooth ``omega = 0`` signed-thrust tangent for reaction drag torque when linear airflow lift is active."""
    if translational_lift == 0.0 and axial_inflow == 0.0:
        return 0.0
    vh2 = vx * vx + vy * vy
    if aero_h * vh2 != 0.0:
        return 0.0
    v_hor = wp.sqrt(vh2 + _VHOR_EPS) - _VHOR_SQRT_EPS
    aero_lin = translational_lift * v_hor - axial_inflow * v_axial
    if aero_lin > 0.0:
        return (air_density / STANDARD_AIR_DENSITY) * aero_lin * omega
    return 0.0


@wp.kernel
def _propeller_wrench(
    kf: wp.array(dtype=float),  # (nr,) ct·RPM_PER_RADS² of each propeller: static thrust = kf·Ω²
    cd: wp.array(dtype=float),  # (nr,) reaction-torque-per-thrust, the yaw allocation κ
    aero_h: wp.array(dtype=float),  # (nr,) quadratic forward-flight thrust loss; 0 = quasi-static
    aero_hforce: wp.array(dtype=float),  # (nr,) in-plane rotor H-force drag
    translational_lift: wp.array(dtype=float),  # (nr,) effective translational lift coefficient [kg/rad]
    axial_inflow: wp.array(dtype=float),  # (nr,) axial inflow thrust coefficient [kg/rad]
    air_density: float,  # ambient air density [kg/m^3]
    thrust_scale: wp.array2d(dtype=float),  # (vehicles, nr) per-environment thrust scale (1.0 = nominal)
    drag_scale: wp.array2d(dtype=float),  # (vehicles, nr) per-environment reaction drag scale (1.0 = nominal)
    rotor_bases: wp.array2d(dtype=wp.int32),  # (vehicles, nr) each rotor's airframe body, its thrust reference
    rotor_vel_dofs: wp.array2d(dtype=wp.int32),  # (vehicles, nr) Degrees Of Freedom (DOF) index in joint_qd
    rotor_bodies: wp.array2d(dtype=wp.int32),  # (vehicles, nr) body index of each rotor
    joint_qd: wp.array(dtype=float),  # solver-integrated generalized velocities; rotor Ω lives here
    body_q: wp.array(dtype=wp.transform),  # per-body poses
    body_qd: wp.array(dtype=wp.spatial_vector),  # per-body world twists, the rotor airflow
    body_f: wp.array(dtype=wp.spatial_vector),  # world per-body wrench: force top, torque bottom
):
    """Per-rotor airflow-aware thrust, H-force, and reaction drag from solver-integrated rotor speed Ω,
    batched over ``(vehicles, nr)`` and added into each rotor body's wrench in ``body_f``.
    """
    v, i = wp.tid()
    omega = joint_qd[rotor_vel_dofs[v, i]]  # rad/s, signed; thrust and H-force use |Ω|, drag opposes sign(Ω)
    bi = rotor_bodies[v, i]
    q_rot = wp.transform_get_rotation(body_q[bi])
    base_z_world = wp.quat_rotate(wp.transform_get_rotation(body_q[rotor_bases[v, i]]), wp.vec3(0.0, 0.0, 1.0))
    rotor_z_world = wp.quat_rotate(q_rot, wp.vec3(0.0, 0.0, 1.0))
    # rotor-z encodes the USD-authored spin direction; thrust always points "up" off the body.
    thrust_sign = -wp.sign(wp.dot(rotor_z_world, base_z_world))
    # Hub linear velocity in the rotor frame: (vx, vy) in-plane, thrust_sign * vz along the thrust axis.
    v_rot = wp.quat_rotate_inv(q_rot, wp.spatial_top(body_qd[bi]))
    v_axial = thrust_sign * v_rot[2]
    f_b = propeller_force(
        omega,
        v_rot[0],
        v_rot[1],
        kf[i] * thrust_scale[v, i],
        aero_h[i],
        aero_hforce[i],
        v_axial,
        translational_lift[i],
        axial_inflow[i],
        air_density,
    )
    force_world = wp.quat_rotate(q_rot, wp.vec3(f_b[0], f_b[1], thrust_sign * f_b[2]))
    # Matches -f_b[2] * cd * drag_scale * rotor_z_world for omega >= 0; opposes reverse spin for omega < 0.
    if omega > 0.0:
        signed_t = f_b[2]
    elif omega < 0.0:
        signed_t = -f_b[2]
    else:
        signed_t = _signed_thrust_at_zero(
            omega,
            v_rot[0],
            v_rot[1],
            v_axial,
            aero_h[i],
            translational_lift[i],
            axial_inflow[i],
            air_density,
        )
    drag_world = -signed_t * (cd[i] * drag_scale[v, i]) * rotor_z_world  # reaction drag opposes actual spin
    # Both on the rotor body: force in the top slot, w, torque in the bottom slot, v. Added, never assigned:
    # another force element on the body keeps its wrench.
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=force_world, v=drag_world))


def _scale_buffer(name: str, scale: wp.array | None, shape: tuple[int, int], device) -> wp.array:
    """Check an optional per-rotor ``(vehicles, nr)`` float32 scale buffer, defaulting to ones."""
    if scale is None:
        return wp.ones(shape, dtype=float, device=device)
    if not isinstance(scale, wp.array) or scale.shape != shape or scale.dtype != wp.float32:
        raise ValueError(f"Propellers {name} must be a float32 wp.array of shape {shape}")
    if scale.device != device:
        raise ValueError(f"Propellers {name} device {scale.device} does not match rotor arrays on {device}")
    return scale


class Propellers:
    """Batched propellers over ``(vehicles, nr)`` rotors: one shared 2-D Warp launch for both single-vehicle
    and multi-environment runs, each rotor carrying its own aerodynamic coefficients.

    Args:
        rotor_vel_dofs: ``(vehicles, nr)`` each rotor's velocity degree of freedom in ``state.joint_qd``.
        rotor_bodies: ``(vehicles, nr)`` each rotor's body index.
        rotor_bases: ``(vehicles, nr)`` each rotor's airframe body index, its thrust reference.
        ct: ``(nr,)`` each propeller's thrust coefficient [N/rpm²].
        cd: ``(nr,)`` each propeller's reaction-torque-per-thrust.
        aero_h: ``(nr,)`` each propeller's forward-flight thrust-loss coefficient; 0 = quasi-static.
        aero_hforce: ``(nr,)`` each propeller's in-plane rotor H-force coefficient.
        translational_lift: Optional ``(nr,)`` effective translational lift coefficients in kg/rad.
        axial_inflow: Optional ``(nr,)`` axial inflow thrust coefficients in kg/rad.
        air_density: Ambient air density in kg/m³. Defaults to :data:`STANDARD_AIR_DENSITY`.
        thrust_scale: Optional ``(vehicles, nr)`` float32 device array multiplying ``ct`` per rotor.
        drag_scale: Optional ``(vehicles, nr)`` float32 device array multiplying ``cd`` per rotor.
    """

    def __init__(
        self,
        *,
        rotor_vel_dofs: wp.array,
        rotor_bodies: wp.array,
        rotor_bases: wp.array,
        ct,
        cd,
        aero_h,
        aero_hforce,
        translational_lift=None,
        axial_inflow=None,
        air_density: float = STANDARD_AIR_DENSITY,
        thrust_scale: wp.array | None = None,
        drag_scale: wp.array | None = None,
    ):
        if (
            rotor_vel_dofs.ndim != 2
            or rotor_bodies.ndim != 2
            or rotor_bases.ndim != 2
            or not (rotor_vel_dofs.shape == rotor_bodies.shape == rotor_bases.shape)
            or rotor_vel_dofs.shape[0] < 1
            or rotor_vel_dofs.shape[1] < 1
        ):
            raise ValueError(
                "Propellers requires non-empty matching 2-D (vehicles, nr) index arrays; got "
                f"dofs={rotor_vel_dofs.shape}, bodies={rotor_bodies.shape}, bases={rotor_bases.shape}"
            )
        device = rotor_vel_dofs.device
        self.vehicles, self.nr = rotor_vel_dofs.shape
        tl_in = [0.0] * self.nr if translational_lift is None else list(translational_lift)
        ax_in = [0.0] * self.nr if axial_inflow is None else list(axial_inflow)
        if not (len(ct) == len(cd) == len(aero_h) == len(aero_hforce) == len(tl_in) == len(ax_in) == self.nr):
            raise ValueError(f"Propellers coefficients must each have length {self.nr}")
        validated = [
            check_propeller_coeffs(
                f"Propellers[{idx}]",
                ct=ct[idx],
                cd=cd[idx],
                aero_h=aero_h[idx],
                aero_hforce=aero_hforce[idx],
                translational_lift=tl_in[idx],
                axial_inflow=ax_in[idx],
            )
            for idx in range(self.nr)
        ]
        self.air_density = _check_air_density("Propellers", air_density)
        self._rotor_dofs = rotor_vel_dofs
        self._rotor_bodies = rotor_bodies
        self._rotor_bases = rotor_bases
        # thrust = kf·Ω², with Ω in rad/s: in double, then single
        kf = np.asarray([row[0] for row in validated], dtype=np.float64) * RPM_PER_RADS * RPM_PER_RADS
        self._kf = wp.array(kf.astype(np.float32), dtype=float, device=device)
        self._cd = wp.array(np.asarray([row[1] for row in validated], dtype=np.float32), dtype=float, device=device)
        self._aero_h = wp.array(np.asarray([row[2] for row in validated], dtype=np.float32), dtype=float, device=device)
        self._aero_hforce = wp.array(
            np.asarray([row[3] for row in validated], dtype=np.float32), dtype=float, device=device
        )
        self._translational_lift = wp.array(
            np.asarray([row[4] for row in validated], dtype=np.float32), dtype=float, device=device
        )
        self._axial_inflow = wp.array(
            np.asarray([row[5] for row in validated], dtype=np.float32), dtype=float, device=device
        )
        self.thrust_scale = _scale_buffer("thrust_scale", thrust_scale, (self.vehicles, self.nr), device)
        self.drag_scale = _scale_buffer("drag_scale", drag_scale, (self.vehicles, self.nr), device)

    def add(self, state) -> None:
        """Add each rotor's thrust, H-force, and reaction drag to its rotor body's wrench in ``state.body_f``."""
        wp.launch(
            _propeller_wrench,
            dim=(self.vehicles, self.nr),
            inputs=(
                self._kf,
                self._cd,
                self._aero_h,
                self._aero_hforce,
                self._translational_lift,
                self._axial_inflow,
                self.air_density,
                self.thrust_scale,
                self.drag_scale,
                self._rotor_bases,
                self._rotor_dofs,
                self._rotor_bodies,
                state.joint_qd,
                state.body_q,
                state.body_qd,
            ),
            outputs=(state.body_f,),
            device=self._rotor_dofs.device,
        )


class Propeller(Component):
    """The propeller of one rotor, which its rigid body declares with ``NexusPropellerAPI``: its thrust, H-force
    and reaction drag, from its rotor's solver-integrated speed, added to the rotor body's wrench across all
    ``num_envs`` copies.

    Args:
        model: The finalized articulated model, whose rotor joints really turn.
        path: The rotor's rigid body, the prim that applies the schema.
        ct: Thrust coefficient [N/rpm²], ``nexus:ct``, the vehicle USD authority.
        cd: Reaction-torque-per-thrust, ``nexus:cd``, the yaw allocation κ.
        aero_h: Forward-flight thrust-loss coefficient, ``nexus:aeroH``; 0 = quasi-static.
        aero_hforce: In-plane rotor H-force coefficient, ``nexus:aeroHforce``.
        translational_lift: Effective translational lift coefficient in kg/rad, ``nexus:translationalLift``.
        axial_inflow: Axial inflow thrust coefficient in kg/rad, ``nexus:axialInflow``.
        air_density: Ambient air density in kg/m³. Defaults to :data:`STANDARD_AIR_DENSITY`.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.
    """

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the propeller force element from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, num_envs=ctx.num_envs, **attrs)

    def __init__(
        self,
        model,
        path: str,
        *,
        ct: float,
        cd: float,
        aero_h: float = 0.0,
        aero_hforce: float = 0.0,
        translational_lift: float = 0.0,
        axial_inflow: float = 0.0,
        air_density: float = STANDARD_AIR_DENSITY,
        num_envs: int | None = None,
    ):
        c_ct, c_cd, c_ah, c_ahf, c_tl, c_ax = check_propeller_coeffs(
            path,
            ct=ct,
            cd=cd,
            aero_h=aero_h,
            aero_hforce=aero_hforce,
            translational_lift=translational_lift,
            axial_inflow=axial_inflow,
        )
        rho = _check_air_density(path, air_density)
        dofs, _coords, bodies, bases = rotors_of(model, path, num_envs=num_envs)
        self.num_envs = len(dofs)
        self.air_density = rho
        device = getattr(model, "device", None)
        self._propellers = Propellers(
            rotor_vel_dofs=wp.array(dofs[:, None], dtype=wp.int32, device=device),
            rotor_bodies=wp.array(bodies[:, None], dtype=wp.int32, device=device),
            rotor_bases=wp.array(bases[:, None], dtype=wp.int32, device=device),
            ct=[c_ct],
            cd=[c_cd],
            aero_h=[c_ah],
            aero_hforce=[c_ahf],
            translational_lift=[c_tl],
            axial_inflow=[c_ax],
            air_density=rho,
        )

    def stages(self) -> list[Stage]:
        """One device stage, ``propeller``, over the live state."""
        return [Stage("propeller", "device", lambda tick: self._propellers.add(tick.state))]
