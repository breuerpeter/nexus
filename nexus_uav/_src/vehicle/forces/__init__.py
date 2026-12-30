"""The force elements: each turns the current state into body wrenches and adds them to
``state.body_f``.

A force element runs once per physics substep, after the command elements and actuators and before
the physics ``step`` stage, and adds to the shared ``body_f`` buffer, never assigns: the physics
``clear`` stage zeroes it once per substep, so two elements on one body both act, whatever their
order. The shipped elements are :class:`~nexus_uav._src.vehicle.forces.propellers.Propeller` for
each rotor's thrust, H-force, and reaction drag,
:class:`~nexus_uav._src.vehicle.forces.drag.AirframeDrag` for body-frame linear and quadratic
aerodynamic drag, :class:`~nexus_uav._src.vehicle.forces.wind.WindField` for ambient wind and
gust drag, and :class:`~nexus_uav._src.vehicle.forces.tether.TetherForce` for a tethered
multirotor cable.
"""

from .drag import STANDARD_AIR_DENSITY, AirframeDrag, airframe_drag_force
from .propellers import Propeller, Propellers, propeller_force
from .tether import DEFAULT_GRAVITY, TetherForce, tether_force_world, tether_tension_magnitude
from .wind import WindField, gust_envelope

__all__ = [
    "DEFAULT_GRAVITY",
    "STANDARD_AIR_DENSITY",
    "AirframeDrag",
    "Propeller",
    "Propellers",
    "TetherForce",
    "WindField",
    "airframe_drag_force",
    "gust_envelope",
    "propeller_force",
    "tether_force_world",
    "tether_tension_magnitude",
]
