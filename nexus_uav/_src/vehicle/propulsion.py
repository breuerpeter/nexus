"""Unified batched multirotor propulsion over ``(num_envs, num_rotors)`` tensors.

:class:`RotorPropulsion` composes the core Electronic Speed Controller (ESC), motor, and propeller
Warp kernels (:class:`~nexus_uav._src.vehicle.commands.Escs`,
:class:`~nexus_uav._src.vehicle.actuators.Motors`, and
:class:`~nexus_uav._src.vehicle.forces.Propellers`) into one batched component for arbitrary batch
sizes ``num_envs >= 1``. Single-vehicle runs and parallel reinforcement learning environments run
the same Warp kernels over ``(N, K)`` arrays with no duplicate propulsion math.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.usd.reader import read_stage
from nexus_uav._src.vehicle.actuators import Motors
from nexus_uav._src.vehicle.actuators.motor import check_constants
from nexus_uav._src.vehicle.commands import Escs
from nexus_uav._src.vehicle.forces import Propellers
from nexus_uav._src.vehicle.rotors import (
    RPM_PER_RADS,
    Rotor,
    command_lines,
    rotor_speeds,
    rotors,
    vehicle_rotors,
)


@wp.kernel
def _zero_rows_2d(env_ids: wp.array(dtype=wp.int32), buf: wp.array2d(dtype=float)):
    """Zero indexed environment rows in a 2-D ``(num_envs, num_rotors)`` device array."""
    idx, j = wp.tid()
    buf[env_ids[idx], j] = 0.0


class RotorPropulsion(Component):
    """Batched rotor propulsion executing ESC, motor, and propeller Warp kernels over ``(N, K)`` tensors.

    Reads the vehicle's declared rotors from a Universal Scene Description (USD) file, open stage,
    or :class:`~nexus_uav._src.vehicle.rotors.Rotor` sequence, matches all ``N`` environment copies
    in ``model``, and drives every copy's ``K`` rotors through the core ``Escs``, ``Motors``, and
    ``Propellers`` kernels.

    Supports both:

    * Direct batched stepping via :meth:`step` (such as from an external training loop's
      post-actuator hook) with :meth:`on_reset` for partial-environment resets.
    * Ring execution inside :class:`~nexus_uav._src.core.engine.TickEngine` via :meth:`stages`.

    Args:
        model: Finalized Newton model containing ``N >= 1`` copies of the vehicle.
        source: Vehicle USD path, open ``pxr.Usd.Stage``, parsed stage data, or sequence of
            declared :class:`~nexus_uav._src.vehicle.rotors.Rotor` objects in channel order.
        requires_grad: Enable gradient buffers on the underlying Newton motor actuators and
            propulsion scratch arrays. Each instance owns single-step buffers, so multi-step
            ``wp.Tape`` differentiation allocates one ``RotorPropulsion`` per recorded step.

    Raises:
        ValueError: The model doesn't hold every declared rotor joint the same positive number of
            times, rotors of one copy don't share an airframe parent, channels duplicate, constants
            aren't positive, or ``source`` declares no rotors.
    """

    name = "propulsion"

    def __init__(
        self,
        model: Any,
        source: str | Path | Sequence[Rotor] | Any,
        *,
        requires_grad: bool = False,
    ) -> None:
        if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            declared = tuple(source)
            if not declared or not all(isinstance(r, Rotor) for r in declared):
                raise ValueError("RotorPropulsion requires a non-empty sequence of Rotor objects")
        else:
            stage_src = source.stage_source() if callable(getattr(source, "stage_source", None)) else source
            data = read_stage(stage_src)
            batteries = [prim for prim, schema, _ in data.declarations if schema == "NexusBatteryAPI"]
            if batteries:
                raise ValueError(
                    f"{batteries[0]}: RotorPropulsion does not support NexusBatteryAPI ({batteries}); "
                    "use per-rotor Esc and Battery components"
                )
            drags = [prim for prim, schema, _ in data.declarations if schema == "NexusDragAPI"]
            if drags:
                raise ValueError(
                    f"{drags[0]}: RotorPropulsion does not support NexusDragAPI ({drags}); "
                    "use Sim or compose AirframeDrag separately"
                )
            declared = tuple(rotors(data))
            for r in declared:
                voltage_targets = data.connections.get(r.body, {}).get("voltage", ())
                if any(target != r.body for target in voltage_targets):
                    raise ValueError(
                        f"{r.body}: RotorPropulsion does not support cross-wired nexus:inputs:voltage "
                        f"({voltage_targets}); use per-rotor Esc and Motor components"
                    )

        channels = [int(r.channel) for r in declared]
        if len(set(channels)) != len(channels):
            raise ValueError(f"RotorPropulsion rotor channels must be unique, got {channels}")
        for r in declared:
            if int(r.channel) < 0:
                raise ValueError(f"{r.body}: ESC channel must be >= 0, got {r.channel}")
            check_constants(
                r.body,
                kv=float(r.motor["kv"]),
                resistance=float(r.motor["resistance"]),
                current_limit=float(r.motor["current_limit"]),
            )
            idle = float(r.esc["idle_duty"])
            hi = float(r.esc["max_duty"])
            bus_v = float(r.esc["bus_voltage"])
            if not (math.isfinite(idle) and math.isfinite(hi) and 0.0 <= idle < hi <= 1.0):
                raise ValueError(
                    f"{r.body}: ESC duty map must satisfy 0 <= idle_duty < max_duty <= 1, got ({idle:g}, {hi:g})"
                )
            if not (math.isfinite(bus_v) and bus_v > 0.0):
                raise ValueError(f"{r.body}: bus_voltage must be positive, got {r.esc['bus_voltage']}")
            for coeff_name in ("ct", "cd", "aero_h", "aero_hforce"):
                val = float(r.propeller[coeff_name])
                if not (math.isfinite(val) and val >= 0.0):
                    raise ValueError(f"{r.body}: propeller {coeff_name} must be finite and non-negative, got {val}")

        dofs, bodies, bases = vehicle_rotors(model, [rotor.joint for rotor in declared])
        if len(set(dofs.ravel().tolist())) != dofs.size or len(set(bodies.ravel().tolist())) != bodies.size:
            raise ValueError("RotorPropulsion rotor declarations must resolve to distinct joints and rigid bodies")
        if not np.all(bases == bases[:, :1]):
            raise ValueError("rotors of each vehicle copy must share one parent airframe body")
        device = model.device
        self.rotors: tuple[Rotor, ...] = declared
        self.num_envs, self.num_rotors = int(dofs.shape[0]), int(dofs.shape[1])
        self.rotor_dofs: np.ndarray = dofs
        self.rotor_bodies: np.ndarray = bodies
        self.rotor_bases: np.ndarray = bases
        self.bases: wp.array = wp.array(bases[:, 0], dtype=wp.int32, device=device)

        self.kf: np.ndarray = np.array([r.propeller["ct"] for r in declared], dtype=np.float64) * RPM_PER_RADS**2
        self.cd: np.ndarray = np.array([r.propeller["cd"] for r in declared], dtype=np.float64)
        self.rpm_max: np.ndarray = rotor_speeds(declared)
        self.command_lines: np.ndarray = command_lines(declared)

        self.escs = Escs(
            channels=channels,
            idle_duty=[r.esc["idle_duty"] for r in declared],
            max_duty=[r.esc["max_duty"] for r in declared],
            device=device,
        )
        self.motors = Motors(
            rotor_vel_dofs=wp.array(dofs, dtype=wp.int32, device=device),
            kv=[r.motor["kv"] for r in declared],
            resistance=[r.motor["resistance"] for r in declared],
            current_limit=[r.motor["current_limit"] for r in declared],
            requires_grad=requires_grad,
        )
        self.propellers = Propellers(
            rotor_vel_dofs=wp.array(dofs, dtype=wp.int32, device=device),
            rotor_bodies=wp.array(bodies, dtype=wp.int32, device=device),
            rotor_bases=wp.array(bases, dtype=wp.int32, device=device),
            ct=[r.propeller["ct"] for r in declared],
            cd=[r.propeller["cd"] for r in declared],
            aero_h=[r.propeller["aero_h"] for r in declared],
            aero_hforce=[r.propeller["aero_hforce"] for r in declared],
        )

        bus_host = np.tile(np.array([r.esc["bus_voltage"] for r in declared], dtype=np.float32), (self.num_envs, 1))
        self._bus = wp.array(bus_host, dtype=float, device=device, requires_grad=requires_grad)
        self._voltage = wp.zeros(
            (self.num_envs, self.num_rotors), dtype=float, device=device, requires_grad=requires_grad
        )
        self._current = wp.zeros(
            (self.num_envs, self.num_rotors), dtype=float, device=device, requires_grad=requires_grad
        )

        max_channel = max(channels)
        self.controls = Signal("controls", wp.float32, shape=(self.num_envs, max_channel + 1))
        self.bus_voltage = Signal("bus_voltage", wp.float32, shape=(self.num_envs, self.num_rotors), default=bus_host)
        self.voltage_signal = Signal("voltage", wp.float32, shape=(self.num_envs, self.num_rotors))
        self.current_signal = Signal("current", wp.float32, shape=(self.num_envs, self.num_rotors))

    @property
    def bus(self) -> wp.array:
        """Per-rotor bus voltage device array of shape ``(num_envs, num_rotors)`` in volts."""
        buf = self.bus_voltage.buffer
        if buf is None:
            return self._bus
        return buf[:, : self.num_rotors] if buf.shape[1] > self.num_rotors else buf

    @property
    def voltage(self) -> wp.array:
        """Per-rotor terminal voltage device array of shape ``(num_envs, num_rotors)`` in volts."""
        return self.voltage_signal.buffer if self.voltage_signal.buffer is not None else self._voltage

    @property
    def current(self) -> wp.array:
        """Per-rotor motor current device array of shape ``(num_envs, num_rotors)`` in amperes."""
        return self.current_signal.buffer if self.current_signal.buffer is not None else self._current

    def step(
        self,
        state: Any,
        control: Any,
        commands: wp.array,
        dt: float,
        *,
        zero_joint_f: bool = True,
    ) -> None:
        """Run one batched propulsion substep over ``(num_envs, num_rotors)`` on the device.

        Computes each rotor's terminal voltage from ``commands``, accumulates motor torque into
        ``control.joint_f``, records motor current, and adds propeller thrust, H-force, and
        reaction drag to ``state.body_f``.

        Args:
            state: Live ``newton.State`` holding generalized velocities and body poses.
            control: Live ``newton.Control`` whose ``joint_f`` receives motor torques.
            commands: Device array of normalized rotor commands with shape ``(num_envs, channels)``.
            dt: Physics substep duration in seconds.
            zero_joint_f: Zero ``control.joint_f`` before stepping motors. Pass ``True`` when
                invoked outside a loop whose ``clear`` stage already zeroed ``control.joint_f``.
        """
        if zero_joint_f:
            control.joint_f.zero_()
        self.escs.write(commands, self.bus, self.voltage)
        self.motors.step(self.voltage, state, control, dt, self.current)
        self.propellers.add(state)

    def on_reset(self, env_ids: Any = None) -> None:
        """Zero cached terminal voltage and motor current for the indexed environments.

        Args:
            env_ids: Optional 1-D integer sequence, NumPy array, PyTorch tensor, or Warp ``int32``
                array of environment indices to reset. ``None`` resets every environment.
        """
        buffers = [self._voltage, self._current]
        if self.voltage_signal.buffer is not None:
            buffers.append(self.voltage_signal.buffer)
        if self.current_signal.buffer is not None:
            buffers.append(self.current_signal.buffer)
        if env_ids is None:
            for buf in buffers:
                buf.zero_()
            return
        ids = as_env_ids(env_ids, device=self._voltage.device, num_envs=self.num_envs)
        if ids is None or len(ids) == 0:
            return
        for buf in buffers:
            buf_ids = ids if buf.device == ids.device else as_env_ids(ids, device=buf.device)
            wp.launch(
                _zero_rows_2d, dim=(len(buf_ids), self.num_rotors), inputs=(buf_ids,), outputs=(buf,), device=buf.device
            )

    def stages(self) -> list[Stage]:
        """Return ``esc``, ``motor``, and ``propeller`` device stages for ring execution."""
        return [
            Stage(
                "esc",
                "device",
                lambda tick: self.escs.write(self.controls.buffer, self.bus, self.voltage_signal.buffer),
                reads=(self.controls, self.bus_voltage),
                writes=(self.voltage_signal,),
            ),
            Stage(
                "motor",
                "device",
                lambda tick: self.motors.step(
                    self.voltage_signal.buffer, tick.state, tick.control, tick.dt, self.current_signal.buffer
                ),
                writes=(self.current_signal,),
            ),
            Stage(
                "propeller",
                "device",
                lambda tick: self.propellers.add(tick.state),
            ),
        ]


__all__ = ["RotorPropulsion"]
