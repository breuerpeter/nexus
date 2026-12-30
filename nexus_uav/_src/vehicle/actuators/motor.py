"""The rotors' motors: each rotor's terminal voltage to the torque on its joint, as a first-order DC motor.

A brushless motor at voltage ``V`` and speed ``Ω`` makes the torque ``(Kt/R)·(V − Ke·Ω)``, where ``Ke`` in
V·s/rad and ``Kt`` in N·m/A are the one constant ``60 / (2π·kv)`` of the sheet's KV, and ``R`` is the winding
resistance line to line. Newton's actuator holds that law: an ``ActuatorControlPD`` with ``kd = Ke²/R`` and a speed
target ``V/Ke`` makes ``kd·(V/Ke − Ω)``, the same torque, and a ``ClampingMaxEffort`` at ``Kt·currentLimit`` caps
it at the drive train's continuous current. The motor builds that actuator in code from its own attributes, so
the vehicle's file declares no ``NewtonActuator`` prim on a rotor's joint, and the physics ``clear`` stage zeroes
``joint_f`` so every actuator of the model accumulates into it. The ESC's duty bounds the voltage, so the
motor needs no saturation line. The rotor speed is then a solver-integrated joint state that droops under the
propeller's load as a real drive's does, with no feedforward holding it up.

Each rotor's rigid body declares its motor with the ``NexusMotorAPI`` schema, beside its ESC's and its propeller's,
and the registry builds it as :class:`Motor`, an actuator with one device stage, ``motor``, which runs after the
command elements each substep whatever order the body lists the schemas in: it reads the
``voltage`` its ESC writes, the one on its own prim unless the schema's connection names another, writes the
actuator's target and its torque, and emits the ``current`` the motor draws, the applied torque over ``Kt``, for a
battery to sum. :class:`Motors` runs the same actuator over the rotors of many vehicles at once, as the RL task
and the gradient rollout step them.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from newton.actuators import Actuator, ActuatorControlPD, ClampingMaxEffort

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, rotors_of

# The attributes a motor's class takes, the rotor's or a joint's, each of which must be positive: the sheet's
# constants.
_ATTRIBUTES = {
    "kv": "nexus:kv",
    "resistance": "nexus:resistance",
    "current_limit": "nexus:currentLimit",
    "torque_constant": "nexus:torqueConstant",
}


def motor_constant(kv: float) -> float:
    """``Ke`` [V·s/rad], the back electromotive force constant of a motor of ``kv`` [rpm/V], which is ``Kt`` [N·m/A]."""
    return RPM_PER_RADS / float(kv)


def check_constants(path: str, **values: float) -> None:
    """Fail a motor constant that isn't positive.

    Args:
        path: The prim the error names.
        **values: The constants a motor's class takes, by keyword: ``kv``, ``resistance`` and ``current_limit``
            for the rotor's motor, ``torque_constant`` and ``current_limit`` for a torque motor.

    Raises:
        ValueError: A value isn't positive; the message names the prim and the attribute.
    """
    for keyword, value in values.items():
        if not value > 0.0:
            raise ValueError(f"{path}: {_ATTRIBUTES[keyword]} is {value:g}, and a motor's constant must be positive")


@wp.kernel
def _targets(
    voltage: wp.array2d(dtype=float),  # (vehicles, nr) each rotor's terminal voltage [V]
    ke: wp.array(dtype=float),  # (nr,) each motor's Ke [V·s/rad]
    kd_base: wp.array(dtype=float),  # (nr,) nominal damping Ke²/R [N·m·s/rad]
    effort_base: wp.array(dtype=float),  # (nr,) nominal effort clamp Kt·current_limit [N·m]
    torque_scale: wp.array2d(dtype=float),  # (vehicles, nr) per-environment motor torque multiplier
    rotor_vel_dofs: wp.array2d(dtype=wp.int32),  # (vehicles, nr) each rotor's velocity degree of freedom
    joint_f: wp.array(dtype=float),  # existing joint efforts before this actuator steps
    nr: int,  # rotors per vehicle, flat stride in actuator arrays
    target_qd: wp.array(dtype=float),  # the control's velocity targets
    joint_act: wp.array(dtype=float),  # the control's feedforward slot
    prev_joint_f: wp.array2d(dtype=float),  # (vehicles, nr) snapshot of joint_f before stepping
    kd: wp.array(dtype=float),  # (vehicles * nr,) actuator damping buffer updated in place
    max_effort: wp.array(dtype=float),  # (vehicles * nr,) actuator effort clamp buffer updated in place
):
    """Write each motor's speed target ``V/Ke``, zero feedforward, and scaled damping and effort clamp."""
    v, i = wp.tid()
    d = rotor_vel_dofs[v, i]
    idx = v * nr + i
    s = torque_scale[v, i]
    prev_joint_f[v, i] = joint_f[d]
    target_qd[d] = voltage[v, i] / ke[i]
    joint_act[d] = 0.0
    kd[idx] = kd_base[i] * s
    max_effort[idx] = effort_base[i] * s


@wp.kernel
def _current(
    joint_f: wp.array(dtype=float),  # the control's joint efforts after stepping, including this actuator's delta
    prev_joint_f: wp.array2d(dtype=float),  # (vehicles, nr) joint_f before this actuator's step
    ke: wp.array(dtype=float),  # (nr,) each motor's Kt [N·m/A], the same number as Ke
    rotor_vel_dofs: wp.array2d(dtype=wp.int32),  # (vehicles, nr)
    current: wp.array2d(dtype=float),  # (vehicles, nr) out: each motor's current [A]
):
    """The current a motor draws: its own applied torque delta over ``Kt``."""
    v, i = wp.tid()
    current[v, i] = (joint_f[rotor_vel_dofs[v, i]] - prev_joint_f[v, i]) / ke[i]


class Motors:
    """The motors of rotors the caller has found: one Newton actuator over every rotor of every vehicle, as the RL
    task steps many vehicles in one model, each rotor with its own constants.

    Args:
        rotor_vel_dofs: ``(vehicles, nr)`` each rotor's velocity degree of freedom in the control.
        kv: ``(nr,)`` each motor's velocity constant [rpm/V].
        resistance: ``(nr,)`` each motor's winding resistance, line to line [Ω].
        current_limit: ``(nr,)`` each drive train's continuous current [A].
        requires_grad: Give the actuator's buffers gradient support, for a recorded rollout.
        torque_scale: Optional ``(vehicles, nr)`` float32 device array multiplying motor damping and
            effort clamp per rotor. Defaults to ones.
    """

    def __init__(self, *, rotor_vel_dofs: wp.array, kv, resistance, current_limit, requires_grad: bool = False, torque_scale: wp.array | None = None):  # fmt: skip
        if rotor_vel_dofs.ndim != 2 or rotor_vel_dofs.shape[0] < 1 or rotor_vel_dofs.shape[1] < 1:
            raise ValueError(
                f"Motors requires a non-empty 2-D (vehicles, nr) rotor_vel_dofs array; got {rotor_vel_dofs.shape}"
            )
        device = rotor_vel_dofs.device
        self._rotor_dofs = rotor_vel_dofs
        self.vehicles, self.nr = rotor_vel_dofs.shape
        if not (len(kv) == len(resistance) == len(current_limit) == self.nr):
            raise ValueError(f"Motors constants must each have length {self.nr}")
        if (
            any(not (float(v) > 0.0) for v in kv)
            or any(not (float(v) > 0.0) for v in resistance)
            or any(not (float(v) > 0.0) for v in current_limit)
        ):
            raise ValueError("Motors kv, resistance, and current_limit must all be positive")
        shape = (self.vehicles, self.nr)
        if torque_scale is None:
            self.torque_scale = wp.ones(shape, dtype=float, device=device)
        elif not isinstance(torque_scale, wp.array) or torque_scale.shape != shape or torque_scale.dtype != wp.float32:
            raise ValueError(f"Motors torque_scale must be a float32 wp.array of shape {shape}")
        elif torque_scale.device != device:
            raise ValueError(f"Motors torque_scale device {torque_scale.device} does not match {device}")
        else:
            self.torque_scale = torque_scale
        ke = np.array([motor_constant(k) for k in kv], dtype=np.float64)  # each in double, then single
        kd = ke * ke / np.asarray(resistance, dtype=np.float64)
        effort = ke * np.asarray(current_limit, dtype=np.float64)
        self._ke = wp.array(ke.astype(np.float32), dtype=float, device=device)
        self._kd_base = wp.array(kd.astype(np.float32), dtype=float, device=device)
        self._effort_base = wp.array(effort.astype(np.float32), dtype=float, device=device)
        self._prev_joint_f = wp.zeros(shape, dtype=float, device=device, requires_grad=requires_grad)
        n = self.vehicles * self.nr
        tile = lambda a: wp.array(np.tile(a.astype(np.float32), self.vehicles), dtype=float, device=device)  # noqa: E731
        self.actuator = Actuator(
            wp.array(rotor_vel_dofs.numpy().reshape(-1).astype(np.uint32), dtype=wp.uint32, device=device),
            ActuatorControlPD(kp=wp.zeros(n, dtype=float, device=device), kd=tile(kd)),
            clamping=[ClampingMaxEffort(max_effort=tile(effort))],
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
            requires_grad=requires_grad,
        )

    def step(self, voltage: wp.array, state, control, dt: float, current: wp.array) -> None:
        """Write each motor's target from ``voltage``, ``(vehicles, nr)``, step the actuator so its torque joins
        ``control.joint_f``, and write each motor's current into ``current``, ``(vehicles, nr)``.
        """
        expected = (self.vehicles, self.nr)
        if voltage.shape != expected or current.shape != expected:
            raise ValueError(
                f"Motors.step expects shape {expected}; got voltage={voltage.shape}, current={current.shape}"
            )
        device = self._rotor_dofs.device
        c, a = control, self.actuator
        t_in = (voltage, self._ke, self._kd_base, self._effort_base, self.torque_scale, self._rotor_dofs, c.joint_f)
        t_out = (c.joint_target_qd, c.joint_act, self._prev_joint_f, a.control.kd, a.clamping[0].max_effort)
        wp.launch(_targets, dim=expected, inputs=(*t_in, self.nr), outputs=t_out, device=device)
        self.actuator.step(state, control, None, None, dt)
        wp.launch(
            _current,
            dim=(self.vehicles, self.nr),
            inputs=(control.joint_f, self._prev_joint_f, self._ke, self._rotor_dofs),
            outputs=(current,),
            device=device,
        )


@wp.kernel
def _zero_rows_1d(env_ids: wp.array(dtype=wp.int32), buf: wp.array(dtype=float)):
    """Zero indexed environment slots in a 1-D per-environment device array."""
    buf[env_ids[wp.tid()]] = 0.0


class Motor(Component):
    """The motor of one rotor, which its rigid body declares with ``NexusMotorAPI``: its ESC's terminal voltage to
    the torque on the rotor's joint, and the current it draws, batched across all ``num_envs`` copies.

    Args:
        model: The finalized articulated model, in which the motor finds its rotor's joint from its prim.
        path: The rotor's rigid body, the prim that applies the schema.
        kv: The velocity constant [rpm/V], ``nexus:kv``.
        resistance: The winding resistance, line to line [Ω], ``nexus:resistance``.
        current_limit: The continuous current [A], ``nexus:currentLimit``.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.

    Raises:
        ValueError: A constant isn't positive, or no revolute joint has the body as its child; the message names
            the prim.
    """

    role = "actuator"

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the rotor motor from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, num_envs=ctx.num_envs, **attrs)

    def __init__(
        self,
        model,
        path: str,
        *,
        kv: float = 0.0,
        resistance: float = 0.0,
        current_limit: float = 0.0,
        num_envs: int | None = None,
    ):
        check_constants(path, kv=kv, resistance=resistance, current_limit=current_limit)
        dofs, _coords, _bodies, _bases = rotors_of(model, path, num_envs=num_envs)
        self.path = str(path)
        self.num_envs = len(dofs)
        device = getattr(model, "device", None)
        self._motors = Motors(
            rotor_vel_dofs=wp.array(dofs[:, None], dtype=wp.int32, device=device),
            kv=[kv],
            resistance=[resistance],
            current_limit=[current_limit],
        )
        self.voltage = Signal("voltage", wp.float32, shape=(self.num_envs,))
        self.current = Signal("current", wp.float32, shape=(self.num_envs,))

    def on_reset(self, env_ids=None) -> None:
        """Zero drawn current for reset environments once wiring allocates the output buffer."""
        buf = self.current.buffer
        if buf is None:
            return
        ids = as_env_ids(env_ids, device=buf.device, num_envs=self.num_envs)
        if ids is None:
            buf.zero_()
        elif len(ids) > 0:
            wp.launch(_zero_rows_1d, dim=len(ids), inputs=(ids,), outputs=(buf,), device=buf.device)

    def _step(self, tick) -> None:
        """Step the motor across all environment copies of this rotor."""
        voltage = self.voltage.buffer.reshape((self.num_envs, 1))
        current = self.current.buffer.reshape((self.num_envs, 1))
        self._motors.step(voltage, tick.state, tick.control, tick.dt, current)

    def stages(self) -> list[Stage]:
        """One device stage, ``motor``, reading the voltage and writing the current."""
        return [Stage("motor", "device", self._step, reads=(self.voltage,), writes=(self.current,))]


__all__ = ["Motor", "Motors", "check_constants", "motor_constant"]
