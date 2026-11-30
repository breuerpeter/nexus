"""The PX4 Software In The Loop (SITL) peer: one PX4 autopilot in a container.

:mod:`.runner` starts and stops the container, :mod:`.checkout` fetches the PX4 tree from the pin,
``pin.ref``, :mod:`.instance` claims the instance a run holds, :mod:`.fake` stands in for PX4 in a
test, :mod:`.offboard` is the host end of the offboard link, which a script opens through
``nexus_uav.px4``, :mod:`.qgc_plan` reads the mission plans it uploads, and ``image/`` is the build
context of the toolchain image.

PX4 numbers every link from its instance ``i``: it dials the sim's Hardware In The Loop (HIL)
server on ``HIL_PORT + i``, streams its offboard link to ``OFFBOARD_PORT + i`` and its
ground-station link from ``GCS_PORT + i``, and takes ``i + 1`` as its MAVLink system id. The
ground-station link exists only on a vehicle that wires no serial line to PX4. With a line, as a
companion computer's, the runner stops that link, and the line is the one path to a ground station.

The base ports below mirror PX4's own numbering at the pinned commit and aren't settings. PX4
reads none of them: the runner hands it only ``-i``, and no environment variable names a port. So
changing one moves only the host's end of a link, and they change only with the pin. The builder,
the controller and the offboard client read them here, so the host's ends follow PX4, and the
builder names the offboard link's address in the run's port map, ``sim.ports``, for the script
that opens it.
"""

import re

HIL_PORT = 4560
"""The TCP port of instance 0's HIL link: the sim listens, PX4 dials."""
OFFBOARD_PORT = 14540
"""The User Datagram Protocol (UDP) port instance 0 streams its offboard link to, where a script's client listens."""
GCS_PORT = 18570
"""The UDP port instance 0 sends its ground-station link from, on a vehicle that wires no serial line to PX4."""

_PARAM_NAME = re.compile(r"[A-Za-z0-9_]{1,16}")


def check_param(name: str, value: object) -> None:
    """Check one PX4 boot parameter: a name in PX4's identifier syntax and a number for its value.

    Both go into a shell line and a Universal Scene Description (USD) string, so a name or value outside that form never reaches either.

    Raises:
        ValueError: The name isn't 1 to 16 letters, digits and underscores, or the value isn't a number; the
            message names the entry.
    """
    if not _PARAM_NAME.fullmatch(str(name)):
        raise ValueError(f"the PX4 parameter name {name!r} isn't 1 to 16 letters, digits and underscores")
    try:
        float(str(value))
    except ValueError:
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't a number") from None


__all__ = ["GCS_PORT", "HIL_PORT", "OFFBOARD_PORT", "check_param"]
