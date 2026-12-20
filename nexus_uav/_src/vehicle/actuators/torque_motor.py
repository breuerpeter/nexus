"""The torque motors: each joint's current command to the torque on its joint, as a motor under a current drive.

A direct-drive brushless motor whose drive holds a commanded current ``I`` makes the torque ``Kt·I``, where ``Kt`` in
N·m/A is the motor's torque constant. The drive cancels the back electromotive force, so the torque doesn't fall
with speed as the rotor's voltage motor's does, and a negative command brakes. The drive is part of the motor: it
reads the controller's normalized command ``u`` on its channel and holds ``I = clamp(u, −1, 1)·currentLimit``, as
a real drive scales a signed command over its current limit. A NaN command is a controller's no output, and the
drive holds no current. One kernel does it all: it writes the current and adds the torque into
``control.joint_f``, which the physics ``clear`` stage zeroes at each substep's start. It builds no Newton
actuator.

A joint's prim declares its motor with the ``NexusTorqueMotorAPI`` schema, and the registry builds it as
:class:`TorqueMotor`, an actuator with one device stage, ``torque_motor``: it reads the ``controls`` a controller
writes, the vehicle's one controller's unless the schema's connection names another, and emits the ``current`` the
motor draws, for a battery to sum. :class:`TorqueMotors` runs the same kernel over the joints of many vehicles at
once.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.vehicle.rotors import _order_by_world, _prim_tail

from .motor import _zero_rows_1d, check_constants


@wp.kernel
def _drive(
    controls: wp.array2d(dtype=float),  # (vehicles, n) normalized [-1, 1] commands, NaN for none, a row per vehicle
    channels: wp.array(dtype=wp.int32),  # (nm,) the entry of its vehicle's row each motor reads
    kt: wp.array(dtype=float),  # (nm,) each motor's torque constant [N·m/A]
    current_limit: wp.array(dtype=float),  # (nm,) each motor's current at a command of 1 [A]
    joint_dofs: wp.array2d(dtype=wp.int32),  # (vehicles, nm) each joint's velocity degree of freedom
    joint_f: wp.array(dtype=float),  # the control's joint efforts, which the torque joins
    current: wp.array2d(dtype=float),  # (vehicles, nm) out: each motor's current [A]
):
    """Normalized command → the current the drive holds, that fraction of the limit → the torque, ``Kt`` times it.
    A NaN command, no output, holds no current.
    """
    v, i = wp.tid()
    c = controls[v, channels[i]]
    amps = 0.0
    if not wp.isnan(c):
        amps = wp.clamp(c, -1.0, 1.0) * current_limit[i]
    current[v, i] = amps
    wp.atomic_add(joint_f, joint_dofs[v, i], kt[i] * amps)


class TorqueMotors:
    """The motors of joints the caller has found, over every vehicle of the model at once: one row of commands per
    vehicle, each motor with its own constants.

    Args:
        joint_dofs: ``(vehicles, nm)`` each joint's velocity degree of freedom in the control.
        channels: ``(nm,)`` the entry of its vehicle's controls row each motor reads.
        torque_constant: ``(nm,)`` each motor's torque constant [N·m/A].
        current_limit: ``(nm,)`` each motor's current at a command of 1 [A].
    """

    def __init__(self, *, joint_dofs: wp.array, channels, torque_constant, current_limit):
        if joint_dofs.ndim != 2 or joint_dofs.shape[0] < 1 or joint_dofs.shape[1] < 1:
            raise ValueError(
                f"TorqueMotors requires a non-empty 2-D (vehicles, nm) joint_dofs array; got {joint_dofs.shape}"
            )
        device = joint_dofs.device
        self._joint_dofs = joint_dofs
        self.vehicles, self.nm = joint_dofs.shape
        ch = [int(c) for c in channels]
        if not (len(ch) == len(torque_constant) == len(current_limit) == self.nm):
            raise ValueError(f"TorqueMotors parameters must each have length {self.nm}")
        if any(c < 0 for c in ch):
            raise ValueError(f"TorqueMotors channels must be >= 0, got {ch}")
        if any(float(v) <= 0.0 for v in torque_constant) or any(float(v) <= 0.0 for v in current_limit):
            raise ValueError("TorqueMotors torque_constant and current_limit must all be positive")
        self._max_channel = max(ch)
        self._channels = wp.array(np.asarray(ch, dtype=np.int32), dtype=wp.int32, device=device)
        self._kt = wp.array(np.asarray(torque_constant, dtype=np.float32), dtype=float, device=device)
        self._current_limit = wp.array(np.asarray(current_limit, dtype=np.float32), dtype=float, device=device)

    def step(self, controls: wp.array, control, current: wp.array) -> None:
        """Add each motor's torque to ``control.joint_f`` from ``controls``, one row of normalized commands per
        vehicle, and write each motor's current into ``current``, ``(vehicles, nm)``.
        """
        if controls.ndim != 2 or controls.shape[0] != self.vehicles or controls.shape[1] <= self._max_channel:
            raise ValueError(
                f"TorqueMotors.step expects controls shape ({self.vehicles}, >{self._max_channel}); got {controls.shape}"
            )
        if current.shape != (self.vehicles, self.nm):
            raise ValueError(f"TorqueMotors.step expects current shape {(self.vehicles, self.nm)}; got {current.shape}")
        wp.launch(
            _drive,
            dim=(self.vehicles, self.nm),
            inputs=(controls, self._channels, self._kt, self._current_limit, self._joint_dofs),
            outputs=(control.joint_f, current),
            device=self._joint_dofs.device,
        )


def _joint_dofs(model, path: str, *, num_envs: int | None = None) -> np.ndarray:
    """Velocity degree-of-freedom indices for every environment copy of the joint at ``path``."""
    if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
        raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
    labels = [str(label) for label in model.joint_label]
    matched = [j for j, label in enumerate(labels) if label == path]
    if not matched:
        tail = _prim_tail(path)
        matched = [j for j, label in enumerate(labels) if label.endswith(tail)]
    if not matched:
        raise ValueError(f"{path}: the model has no joint of that path, and a torque motor sits on its joint's prim")
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    joint_worlds = model.joint_world.numpy() if getattr(model, "joint_world", None) is not None else None
    matched = _order_by_world(matched, joint_worlds, world_count, path, "joint")
    if num_envs is not None and len(matched) != num_envs:
        raise ValueError(f"{path}: found {len(matched)} matching joints for num_envs={num_envs}")
    dof_dims = model.joint_dof_dim.numpy()
    qd_starts = model.joint_qd_start.numpy()
    dofs = []
    for j in matched:
        linear, angular = (int(n) for n in dof_dims[j])
        if (linear, angular) != (0, 1):
            raise ValueError(
                f"{path}: the joint has {linear} linear and {angular} angular degrees of freedom, and a torque motor "
                "drives a joint of one angular degree of freedom"
            )
        dofs.append(int(qd_starts[j]))
    return np.asarray(dofs, dtype=np.int32)


class TorqueMotor(Component):
    """The motor of one joint, which the joint's prim declares with ``NexusTorqueMotorAPI``: the controller's
    normalized command on its channel to the torque on the joint, and the current it draws across ``num_envs`` copies.

    Args:
        model: The finalized articulated model, in which the motor finds its joint from its prim.
        path: The joint's prim, the one that applies the schema.
        torque_constant: The torque constant [N·m/A], ``nexus:torqueConstant``.
        current_limit: The current at a command of 1 [A], ``nexus:currentLimit``.
        channel: The entry of the controls the motor reads, ``nexus:channel``.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.

    Raises:
        ValueError: A constant isn't positive, ``channel`` is below 0, or the prim is no joint of the model with
            one angular degree of freedom; the message names the prim, and the attribute for a value.
    """

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the torque motor from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, num_envs=ctx.num_envs, **attrs)

    def __init__(
        self,
        model,
        path: str,
        *,
        torque_constant: float = 0.0,
        current_limit: float = 0.0,
        channel: int = 0,
        num_envs: int | None = None,
    ):
        check_constants(path, torque_constant=torque_constant, current_limit=current_limit)
        if int(channel) < 0:
            raise ValueError(
                f"{path}: nexus:channel is {channel}, and a torque motor reads an entry of the controls, 0 or above"
            )
        self.channel = int(channel)
        dofs = _joint_dofs(model, path, num_envs=num_envs)
        self.num_envs = len(dofs)
        device = getattr(model, "device", None)
        self._motors = TorqueMotors(
            joint_dofs=wp.array(dofs[:, None], dtype=wp.int32, device=device),
            channels=[self.channel],
            torque_constant=[torque_constant],
            current_limit=[current_limit],
        )
        # The controller's commands, of which this motor reads one: the builder checks that the controller writes
        # at least that many.
        self.controls = Signal("controls", wp.float32, shape=(self.num_envs, self.channel + 1))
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
        """Step the torque motor across all environment copies of this joint."""
        self._motors.step(self.controls.buffer, tick.control, self.current.buffer.reshape((self.num_envs, 1)))

    def stages(self) -> list[Stage]:
        """One device stage, ``torque_motor``, reading the controls and writing the current."""
        return [Stage("torque_motor", "device", self._step, reads=(self.controls,), writes=(self.current,))]


__all__ = ["TorqueMotor", "TorqueMotors"]
