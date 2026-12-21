"""The rotors' Electronic Speed Controllers (ESCs): the controller's command to each rotor's terminal voltage.

A brushless drive sets nothing but the fraction of its bus it switches onto the windings. The ESC reads the
controller's normalized command ``u`` on its channel and writes the terminal voltage ``V = d(u)·V_bus``, where
``d(u) = idleDuty + (maxDuty − idleDuty)·clamp(u, 0, 1)`` is the duty map its own attributes state: ``idleDuty``
is the idle a real drive spins at under command 0, and ``maxDuty`` below 1 holds back the top. A NaN command is
an autopilot's no output, as PX4 sends while disarmed, and switches nothing: the rotor stands still, as a real
drive does under the disarmed pulse below its start. ``V_bus`` is the
``bus_voltage`` signal, a battery's in flight, and the ESC's own ``busVoltage`` until a component writes it. The
rotor's motor, :class:`~nexus_uav._src.vehicle.actuators.motor.Motor` on the same body, turns the voltage into
torque in the actuator stage after it and emits its drawn ``current``; :class:`Esc` reads that ``current`` and
reflects it onto ``bus_current`` (``duty * max(I_motor, 0) / efficiency``), reading nothing of its propeller's.

Each rotor's rigid body declares its ESC with the ``NexusEscAPI`` schema, beside its motor's and its propeller's,
and the registry builds it as :class:`Esc`, a command element with one device stage, ``esc``, so a captured graph
replays it over the controls the controller writes. :class:`Escs` runs the same kernel over the rotors of many
vehicles at once, as the RL task and the gradient rollout step them.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids


@wp.kernel
def _zero_rows_1d(env_ids: wp.array(dtype=wp.int32), buf: wp.array(dtype=float)):
    """Zero indexed environment slots in a 1-D per-environment device array."""
    buf[env_ids[wp.tid()]] = 0.0


@wp.kernel
def _terminal_voltage(
    cmd: wp.array2d(dtype=float),  # (vehicles, n) normalized [0, 1] commands, NaN for none, one row per vehicle
    bus: wp.array2d(dtype=float),  # (vehicles, nr) the bus voltage each rotor's ESC switches [V]
    channels: wp.array(dtype=wp.int32),  # (nr,) the entry of its vehicle's row each rotor reads
    idle_duty: wp.array(dtype=float),  # (nr,) each ESC's duty at command 0
    max_duty: wp.array(dtype=float),  # (nr,) each ESC's duty at command 1
    voltage: wp.array2d(dtype=float),  # (vehicles, nr) out: each rotor's terminal voltage [V]
):
    """Normalized command → the duty the map gives → the terminal voltage, that fraction of the bus. A NaN command,
    no output, switches 0 V.
    """
    v, i = wp.tid()
    c = cmd[v, channels[i]]
    if wp.isnan(c):
        voltage[v, i] = 0.0
    else:
        u = wp.clamp(c, 0.0, 1.0)
        voltage[v, i] = (idle_duty[i] + (max_duty[i] - idle_duty[i]) * u) * bus[v, i]


@wp.kernel
def _reflect_bus_current(
    motor_current: wp.array(dtype=float),
    prev_duty: wp.array(dtype=float),
    efficiency: float,
    bus_current: wp.array(dtype=float),
):
    """Reflect the prior substep's motor phase current onto the DC bus using its producing duty."""
    v = wp.tid()
    bus_current[v] = prev_duty[v] * wp.max(motor_current[v], 0.0) / efficiency


@wp.kernel
def _apply_bus_voltage(
    cmd: wp.array2d(dtype=float),
    bus: wp.array2d(dtype=float),
    channels: wp.array(dtype=wp.int32),
    idle_duty: wp.array(dtype=float),
    max_duty: wp.array(dtype=float),
    prev_duty: wp.array(dtype=float),
    voltage: wp.array2d(dtype=float),
):
    """Compute rotor terminal voltage from settled bus voltage and latch producing duty for the next substep."""
    v = wp.tid()
    c = cmd[v, channels[0]]
    if wp.isnan(c):
        voltage[v, 0] = 0.0
        prev_duty[v] = 0.0
    else:
        u = wp.clamp(c, 0.0, 1.0)
        duty = idle_duty[0] + (max_duty[0] - idle_duty[0]) * u
        voltage[v, 0] = duty * bus[v, 0]
        prev_duty[v] = duty


class Escs:
    """The ESCs of rotors the caller has found: one row of commands per vehicle, as the RL task steps many
    vehicles in one model, each rotor with its own duty map.

    Args:
        channels: ``(nr,)`` the entry of its vehicle's command row each rotor reads.
        idle_duty: ``(nr,)`` each ESC's duty at command 0.
        max_duty: ``(nr,)`` each ESC's duty at command 1.
        device: The Warp device the arrays live on; the current one by default.
    """

    def __init__(self, *, channels, idle_duty, max_duty, device=None):
        ch = [int(c) for c in channels]
        idle = [float(v) for v in idle_duty]
        hi = [float(v) for v in max_duty]
        if not ch or not (len(ch) == len(idle) == len(hi)):
            raise ValueError("Escs requires non-empty channels, idle_duty, and max_duty of equal length")
        for c, lo, up in zip(ch, idle, hi, strict=True):
            if c < 0:
                raise ValueError(f"ESC channel must be >= 0, got {c}")
            if not 0.0 <= lo < up <= 1.0:
                raise ValueError(f"ESC duty map must satisfy 0 <= idle_duty < max_duty <= 1, got ({lo:g}, {up:g})")
        self.nr = len(ch)
        self._max_channel = max(ch)
        self._channels = wp.array(np.asarray(ch, dtype=np.int32), dtype=wp.int32, device=device)
        self._idle_duty = wp.array(np.asarray(idle, dtype=np.float32), dtype=float, device=device)
        self._max_duty = wp.array(np.asarray(hi, dtype=np.float32), dtype=float, device=device)

    def write(self, cmd: wp.array, bus: wp.array, voltage: wp.array) -> None:
        """Write each rotor's terminal voltage into ``voltage``, ``(vehicles, nr)``, from ``cmd``, one row of
        normalized commands per vehicle, and ``bus``, ``(vehicles, nr)``, the bus voltage each ESC switches.
        """
        if cmd.ndim != 2 or bus.ndim != 2 or voltage.ndim != 2:
            raise ValueError(
                f"Escs.write requires 2-D arrays; got cmd={cmd.shape}, bus={bus.shape}, voltage={voltage.shape}"
            )
        if cmd.shape[0] != bus.shape[0] or cmd.shape[0] != voltage.shape[0]:
            raise ValueError(
                f"Escs.write batch size mismatch: cmd={cmd.shape[0]}, bus={bus.shape[0]}, voltage={voltage.shape[0]}"
            )
        if bus.shape[1] < self.nr:
            raise ValueError(f"Escs.write expects at least {self.nr} bus columns; got bus={bus.shape}")
        if voltage.shape[1] != self.nr:
            raise ValueError(f"Escs.write expects {self.nr} voltage columns; got voltage={voltage.shape}")
        if cmd.shape[1] <= self._max_channel:
            raise ValueError(f"Escs.write needs > {self._max_channel} command channels; got {cmd.shape[1]}")
        wp.launch(
            _terminal_voltage,
            dim=(cmd.shape[0], self.nr),
            inputs=(cmd, bus, self._channels, self._idle_duty, self._max_duty),
            outputs=(voltage,),
            device=self._channels.device,
        )


class Esc(Component):
    """The ESC of one rotor, which its rigid body declares with ``NexusEscAPI``: the controller's normalized
    command on its channel to the terminal voltage its duty map switches onto the rotor's motor, and the reflected
    DC bus current drawn from the battery.

    Args:
        model: The finalized articulated model; used to infer the Warp device and ``world_count``.
        path: The rotor's rigid body, the prim that applies the schema.
        channel: The entry of the controls the ESC reads, ``nexus:channel``.
        idle_duty: The duty at command 0, ``nexus:idleDuty``.
        max_duty: The duty at command 1, ``nexus:maxDuty``.
        bus_voltage: The bus voltage [V] until a component writes the ``bus_voltage`` signal, ``nexus:busVoltage``.
        efficiency: Drive efficiency in ``(0, 1]`` used to reflect motor phase current onto ``bus_current``,
            ``nexus:efficiency``.
        num_envs: Expected number of parallel environments, or ``None`` to infer from ``model``.

    Raises:
        ValueError: ``channel`` is below 0, the duty map is outside ``0 <= idle_duty < max_duty <= 1``,
            ``bus_voltage`` isn't positive, ``efficiency`` is outside ``(0, 1]``, or ``num_envs`` is invalid or
            disagrees with ``model.world_count``; the message names the prim and the attribute.
    """

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the ESC from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, num_envs=ctx.num_envs, **attrs)

    def __init__(
        self,
        model,
        path: str,
        *,
        channel: int = 0,
        idle_duty: float = 0.0,
        max_duty: float = 1.0,
        bus_voltage: float = 0.0,
        efficiency: float = 1.0,
        num_envs: int | None = None,
    ):
        if int(channel) < 0:
            raise ValueError(
                f"{path}: nexus:channel is {channel}, and an ESC reads an entry of the controls, 0 or above"
            )
        if not 0.0 <= idle_duty < max_duty <= 1.0:
            raise ValueError(
                f"{path}: nexus:idleDuty is {idle_duty:g} and nexus:maxDuty {max_duty:g}, and a duty map runs from an "
                "idle at or above 0 to a max above it, at or below 1"
            )
        if not bus_voltage > 0.0:
            raise ValueError(f"{path}: nexus:busVoltage is {bus_voltage:g}, and the ESC's bus must be positive")
        if isinstance(efficiency, (bool, np.bool_)):
            raise ValueError(f"{path}: nexus:efficiency must be a number in (0, 1], got {efficiency!r}")
        eff = float(efficiency)
        if not (math.isfinite(eff) and 0.0 < eff <= 1.0):
            raise ValueError(f"{path}: nexus:efficiency is {eff:g}, and must lie in (0, 1]")
        raw_world_count = getattr(model, "world_count", None) if model is not None else None
        world_count = None if raw_world_count is None else max(int(raw_world_count), 1)
        resolved = (1 if world_count is None else world_count) if num_envs is None else num_envs
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {resolved!r}")
        if world_count is not None and world_count > 1 and resolved != world_count:
            raise ValueError(f"{path}: num_envs={resolved} does not match model.world_count={world_count}")
        self.path = str(path)
        self.num_envs = resolved
        self.channel = int(channel)
        self.efficiency = eff
        device = getattr(model, "device", None)
        self._escs = Escs(channels=[self.channel], idle_duty=[idle_duty], max_duty=[max_duty], device=device)
        self._prev_duty = wp.zeros(self.num_envs, dtype=float, device=self._escs._channels.device)
        # The controller's commands, of which this ESC reads one: the builder checks that the controller writes
        # at least that many, as PX4 streams 16 HIL_ACTUATOR_CONTROLS channels.
        self.controls = Signal("controls", wp.float32, shape=(self.num_envs, self.channel + 1))
        self.bus_voltage = Signal(
            "bus_voltage",
            wp.float32,
            shape=(self.num_envs,),
            default=np.full((self.num_envs,), float(bus_voltage), dtype=np.float32),
        )
        self.current = Signal(
            "current",
            wp.float32,
            shape=(self.num_envs,),
            default=np.zeros((self.num_envs,), dtype=np.float32),
        )
        self.voltage = Signal("voltage", wp.float32, shape=(self.num_envs,))
        self.bus_current = Signal("bus_current", wp.float32, shape=(self.num_envs,))

    def on_reset(self, env_ids=None) -> None:
        """Zero cached duty, output terminal voltage, and bus current for reset environments."""
        buf = self.voltage.buffer
        device = buf.device if buf is not None else self._escs._channels.device
        ids = as_env_ids(env_ids, device=device, num_envs=self.num_envs)
        for out in (self._prev_duty, self.voltage.buffer, self.bus_current.buffer):
            if out is None:
                continue
            if ids is None:
                out.zero_()
            elif len(ids) > 0:
                out_ids = ids if out.device == ids.device else as_env_ids(ids, device=out.device)
                wp.launch(_zero_rows_1d, dim=len(out_ids), inputs=(out_ids,), outputs=(out,), device=out.device)

    def stages(self) -> list[Stage]:
        """Two device stages: ``esc_current`` reflects prior motor current onto the bus, then ``esc`` applies the settled bus voltage."""
        return [
            Stage(
                "esc_current",
                "device",
                lambda tick: wp.launch(
                    _reflect_bus_current,
                    dim=self.num_envs,
                    inputs=(self.current.buffer, self._prev_duty, self.efficiency),
                    outputs=(self.bus_current.buffer,),
                    device=self._escs._channels.device,
                ),
                reads=(self.current,),
                writes=(self.bus_current,),
            ),
            Stage(
                "esc",
                "device",
                lambda tick: wp.launch(
                    _apply_bus_voltage,
                    dim=self.num_envs,
                    inputs=(
                        self.controls.buffer,
                        self.bus_voltage.buffer.reshape((self.num_envs, 1)),
                        self._escs._channels,
                        self._escs._idle_duty,
                        self._escs._max_duty,
                    ),
                    outputs=(self._prev_duty, self.voltage.buffer.reshape((self.num_envs, 1))),
                    device=self._escs._channels.device,
                ),
                reads=(self.controls, self.bus_voltage),
                writes=(self.voltage,),
            ),
        ]


__all__ = ["Esc", "Escs"]
