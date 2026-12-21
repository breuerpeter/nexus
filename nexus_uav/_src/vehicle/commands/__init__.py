"""The command elements: each turns the controller's command or supply state into the signals actuators take.

A command element's stage runs once per physics substep, after the physics ``clear`` stage and before the
actuators' stages. The shipped ones are the rotor's Electronic Speed Controller (ESC),
:class:`~nexus_uav._src.vehicle.commands.esc.Esc`, one per rotor (turning the controller's normalized command on the
rotor's channel into the terminal voltage the rotor's motor takes and reflecting motor current onto ``bus_current``),
and the pack :class:`~nexus_uav._src.vehicle.commands.battery.Battery` (summing connected ESC bus currents and
publishing ``bus_voltage``, ``pack_current``, and ``state_of_charge``). A torque motor has no command element: its
drive is part of the motor, which reads its entry of the controls itself.
"""

from .battery import Battery
from .esc import Esc, Escs

__all__ = ["Battery", "Esc", "Escs"]
