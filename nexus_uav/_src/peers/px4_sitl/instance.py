"""Whether a run's instance is free for PX4 on this machine.

The run claims one instance for every peer it starts, through :mod:`nexus_uav._src.peers.instance`, and asks
each peer's class whether the instance is free for it. PX4 numbers every link from its instance, so an
instance whose Hardware In The Loop (HIL) port or offboard port another process holds is busy for PX4.
"""

from __future__ import annotations

from nexus_uav._src.peers.instance import port_free

from . import HIL_PORT, OFFBOARD_PORT, PAYLOAD_PORT


def hil_free(instance: int) -> bool:
    """Whether no process listens on the HIL port of ``instance``, as the HIL server binds it: a connection in
    ``TIME_WAIT`` doesn't block it.
    """
    return port_free("0.0.0.0", HIL_PORT + instance, proto="tcp")


def offboard_free(instance: int) -> bool:
    """Whether no process holds the User Datagram Protocol (UDP) offboard port of ``instance``."""
    return port_free("0.0.0.0", OFFBOARD_PORT + instance, proto="udp")


def payload_free(instance: int) -> bool:
    """Whether no process holds the UDP onboard payload port of ``instance``, where battery telemetry arrives."""
    return port_free("0.0.0.0", PAYLOAD_PORT + instance, proto="udp")
