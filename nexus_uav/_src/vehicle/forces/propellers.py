"""The propellers: the force element of each rotor, and the propeller model it runs.

Each rotor's rigid body applies the ``NexusPropellerAPI`` schema in the vehicle's Universal Scene
Description (USD) file, and the registry builds it as :class:`Propeller`, one force element per rotor. The element turns
its rotor's solver-integrated speed Ω and the hub's in-plane inflow into the airflow-aware thrust and H-force,
through :func:`propeller_force`, and the reaction drag torque, and adds them to the rotor body's wrench in
``state.body_f`` in one device stage, ``propeller``. The revolute joint transmits the lift to the airframe and
the motor's reaction torque yaws it; putting the drag on the base would double-count the motor reaction, the
runaway-yaw lesson from the original conformed-actuator validation. :class:`Propellers` runs the same kernel
over the rotors of many vehicles at once, as the RL task and the gradient rollout step them.

The propeller model, :func:`propeller_force`: given a motor speed ``Ω`` and the rotor hub's in-plane inflow
``(vx, vy)``, the airframe velocity at the rotor offset perpendicular to the thrust axis, it returns the
scalar axial thrust and the in-plane H-force, closed-form aerodynamic terms alongside the quasi-static
``kf·Ω²`` map:

* **axial thrust** ``= max(kf·Ω² − aero_h·|v_hor|², 0)``: the static thrust reduced by the forward-flight
  thrust loss. ``aero_h`` is that loss coefficient.
* **in-plane H-force** ``= −aero_hforce·|Ω|·v_hor``: rotor in-plane drag, opposing the horizontal inflow
  and scaling with rotor speed.

Every run, every differentiable or RL rollout, and the sampling Model Predictive Control (MPC) planner's own
model run this one propeller model. With ``aero_h = aero_hforce = 0`` it reduces **exactly** to ``kf·Ω²``,
so airflow is a capability
authored per-vehicle, off by default: ``f0 − 0·|v|² = f0`` and ``max(f0, 0) = f0`` since ``f0 ≥ 0``, and
the H-force is the zero vector, bit for bit the same as the quasi-static map.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, rotors_of

__all__ = ["RPM_PER_RADS", "Propeller", "Propellers", "propeller_force"]


@wp.func
def propeller_force(omega: float, vx: float, vy: float, kf: float, aero_h: float, aero_hforce: float) -> wp.vec3:
    """Body-frame propeller force from rotor speed ``omega`` plus in-plane inflow ``(vx, vy)``: returns
    ``(h_x, h_y, thrust_mag)``, the in-plane H-force x and y and the scalar axial thrust. ``kf = ct·
    RPM_PER_RADS²``, so ``kf·Ω²`` is the static thrust. Reduces to ``(0, 0, kf·Ω²)`` when the airflow
    coefficients are 0.
    """
    f0 = kf * omega * omega  # scalar static thrust [N], always ≥ 0
    vh2 = vx * vx + vy * vy  # in-plane inflow speed²
    thrust = wp.max(f0 - aero_h * vh2, 0.0)  # forward-flight thrust loss, a no-op at aero_h = 0
    drag = -aero_hforce * wp.abs(omega)  # H-force scales with rotor speed; opposes the in-plane inflow
    return wp.vec3(drag * vx, drag * vy, thrust)


@wp.kernel
def _propeller_wrench(
    kf: wp.array(dtype=float),  # (nr,) ct·RPM_PER_RADS² of each propeller: static thrust = kf·Ω²
    cd: wp.array(dtype=float),  # (nr,) reaction-torque-per-thrust, the yaw allocation κ
    aero_h: wp.array(dtype=float),  # (nr,) forward-flight thrust loss; 0 = quasi-static
    aero_hforce: wp.array(dtype=float),  # (nr,) in-plane rotor H-force, drag
    thrust_scale: wp.array2d(dtype=float),  # (vehicles, nr) per-environment thrust scale (1.0 = nominal)
    drag_scale: wp.array2d(dtype=float),  # (vehicles, nr) per-environment reaction drag scale (1.0 = nominal)
    rotor_bases: wp.array2d(dtype=wp.int32),  # (vehicles, nr) each rotor's airframe body, its thrust reference
    rotor_vel_dofs: wp.array2d(dtype=wp.int32),  # (vehicles, nr) Degrees Of Freedom (DOF) index in joint_qd
    rotor_bodies: wp.array2d(dtype=wp.int32),  # (vehicles, nr) body index of each rotor
    joint_qd: wp.array(dtype=float),  # solver-integrated generalized velocities; rotor Ω lives here
    body_q: wp.array(dtype=wp.transform),  # per-body poses
    body_qd: wp.array(dtype=wp.spatial_vector),  # per-body world twists, the rotor inflow
    body_f: wp.array(dtype=wp.spatial_vector),  # world per-body wrench: force top / torque bottom
):
    """Per-rotor airflow-aware thrust, H-force, and reaction drag from solver-integrated rotor speed Ω,
    batched over ``(vehicles, nr)`` and added into each rotor body's wrench in ``body_f``.
    """
    v, i = wp.tid()
    omega = joint_qd[rotor_vel_dofs[v, i]]  # rad/s, signed; Ω² terms are sign-independent
    bi = rotor_bodies[v, i]
    q_rot = wp.transform_get_rotation(body_q[bi])
    base_z_world = wp.quat_rotate(wp.transform_get_rotation(body_q[rotor_bases[v, i]]), wp.vec3(0.0, 0.0, 1.0))
    rotor_z_world = wp.quat_rotate(q_rot, wp.vec3(0.0, 0.0, 1.0))
    # In-plane inflow at the rotor: its world linear velocity in the rotor frame, x and y components.
    v_rot = wp.quat_rotate_inv(q_rot, wp.spatial_top(body_qd[bi]))
    f_b = propeller_force(omega, v_rot[0], v_rot[1], kf[i] * thrust_scale[v, i], aero_h[i], aero_hforce[i])
    # rotor-z encodes the USD-authored cw/ccw spin direction; thrust always points "up" off the body.
    thrust_sign = -wp.sign(wp.dot(rotor_z_world, base_z_world))
    force_world = wp.quat_rotate(q_rot, wp.vec3(f_b[0], f_b[1], thrust_sign * f_b[2]))
    drag_world = -f_b[2] * (cd[i] * drag_scale[v, i]) * rotor_z_world  # reaction drag torque opposes the spin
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
        thrust_scale: Optional ``(vehicles, nr)`` float32 device array multiplying ``ct`` per rotor.
        drag_scale: Optional ``(vehicles, nr)`` float32 device array multiplying ``cd`` per rotor.
    """

    def __init__(self, *, rotor_vel_dofs: wp.array, rotor_bodies: wp.array, rotor_bases: wp.array, ct, cd, aero_h, aero_hforce, thrust_scale: wp.array | None = None, drag_scale: wp.array | None = None):  # fmt: skip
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
        if not (len(ct) == len(cd) == len(aero_h) == len(aero_hforce) == self.nr):
            raise ValueError(f"Propellers coefficients must each have length {self.nr}")
        self._rotor_dofs = rotor_vel_dofs
        self._rotor_bodies = rotor_bodies
        self._rotor_bases = rotor_bases
        # thrust = kf·Ω², with Ω in rad/s: in double, then single
        kf = np.asarray(ct, dtype=np.float64) * RPM_PER_RADS * RPM_PER_RADS
        self._kf = wp.array(kf.astype(np.float32), dtype=float, device=device)
        self._cd = wp.array(np.asarray(cd, dtype=np.float32), dtype=float, device=device)
        self._aero_h = wp.array(np.asarray(aero_h, dtype=np.float32), dtype=float, device=device)
        self._aero_hforce = wp.array(np.asarray(aero_hforce, dtype=np.float32), dtype=float, device=device)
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
        num_envs: int | None = None,
    ):
        dofs, _coords, bodies, bases = rotors_of(model, path, num_envs=num_envs)
        self.num_envs = len(dofs)
        device = getattr(model, "device", None)
        self._propellers = Propellers(
            rotor_vel_dofs=wp.array(dofs[:, None], dtype=wp.int32, device=device),
            rotor_bodies=wp.array(bodies[:, None], dtype=wp.int32, device=device),
            rotor_bases=wp.array(bases[:, None], dtype=wp.int32, device=device),
            ct=[ct],
            cd=[cd],
            aero_h=[aero_h],
            aero_hforce=[aero_hforce],
        )

    def stages(self) -> list[Stage]:
        """One device stage, ``propeller``, over the live state."""
        return [Stage("propeller", "device", lambda tick: self._propellers.add(tick.state))]
