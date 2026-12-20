"""The rotor chain of many copies of one vehicle in one model: the plant the RL task trains on.

A run's loop steps the rotor chain around each solver step: each rotor's ESC sets its Newton motor's speed
target and drag feedforward, each propeller adds its rotor's thrust and drag to its body, and physics steps the
Newton motors into the rotor joints' torque. :class:`RotorChain` runs the same core parts in the same order for a
model that holds one copy of the vehicle per environment, as the RL task's model does, so training flies the
plant every run flies, each rotor with its own values.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from nexus_uav._src.vehicle.actuators import Motors
from nexus_uav._src.vehicle.commands import Escs
from nexus_uav._src.vehicle.forces import Propellers
from nexus_uav._src.vehicle.rotors import command_lines, rotor_speeds, vehicle_rotors

__all__ = ["RotorChain", "vehicle_rotors"]


class RotorChain:
    """The rotor chain of every copy of one vehicle in a model: the core's ESCs, propellers and Newton motors,
    stepped in the order a run steps them, each rotor with its own values.

    Args:
        model: The finalized model, one copy of the vehicle per environment, with each copy's Newton motors on
            ``model.actuators``.
        rotors: The rotors the vehicle's USD file declares, in channel order,
            :func:`~nexus_uav.examples._lib.single_body.rotors`: each with its joint, its channel and its ESC's,
            its motor's and its propeller's values. Each rotor's loaded speed at full command is in ``rpm_max``,
            and its command line, the command that holds a speed, in ``command_lines``.
    """

    def __init__(self, model, rotors):
        dofs, bodies, bases = vehicle_rotors(model, [rotor.joint for rotor in rotors])
        self.copies, self.nr = dofs.shape
        self.rotor_dofs, self.rotor_bodies, self.rotor_bases = dofs, bodies, bases  # each (copies, nr)
        self.bases = wp.array(bases[:, 0], dtype=wp.int32, device=model.device)  # each copy's airframe body
        values = {key: [rotor.propeller[key] for rotor in rotors] for key in ("ct", "cd", "aero_h", "aero_hforce")}
        self.rpm_max = rotor_speeds(rotors)  # each rotor's loaded speed at full command [rpm]
        self.command_lines = command_lines(rotors)  # (nr, 3) each rotor's u = a·Ω + b·Ω² − c
        self.command = Escs(
            channels=[rotor.channel for rotor in rotors],
            idle_duty=[rotor.esc["idle_duty"] for rotor in rotors],
            max_duty=[rotor.esc["max_duty"] for rotor in rotors],
            device=model.device,
        )
        # Each copy's bus, the ESCs' own, since no battery writes one; each rotor's voltage and current.
        bus = np.tile([rotor.esc["bus_voltage"] for rotor in rotors], (self.copies, 1))
        self.bus = wp.array(bus.astype(np.float32), dtype=float, device=model.device)
        self.voltage = wp.zeros((self.copies, self.nr), dtype=float, device=model.device)
        self.current = wp.zeros((self.copies, self.nr), dtype=float, device=model.device)
        self.motors = Motors(
            rotor_vel_dofs=wp.array(dofs, dtype=wp.int32, device=model.device),
            **{key: [rotor.motor[key] for rotor in rotors] for key in ("kv", "resistance", "current_limit")},
        )
        self.propellers = Propellers(
            rotor_vel_dofs=wp.array(dofs, dtype=wp.int32, device=model.device),
            rotor_bodies=wp.array(bodies, dtype=wp.int32, device=model.device),
            rotor_bases=wp.array(bases, dtype=wp.int32, device=model.device),
            **values,
        )

    def step(self, state, control, cmd: wp.array, dt: float) -> None:
        """Run the rotor chain before a solver step of ``dt``: each rotor's terminal voltage from ``cmd``, one row
        of normalized commands per copy, each motor's torque into ``control.joint_f``, zeroed first, then each
        propeller's force from its rotor's speed in ``state``. The motors keep no state, so a reset resets nothing.
        """
        control.joint_f.zero_()
        self.command.write(cmd, self.bus, self.voltage)
        self.motors.step(self.voltage, state, control, dt, self.current)
        self.propellers.add(state)
