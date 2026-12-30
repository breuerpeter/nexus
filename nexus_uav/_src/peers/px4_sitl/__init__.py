"""The PX4 Software In The Loop (SITL) peer: one PX4 autopilot in a container or on the native host.

:mod:`.runner` starts and stops PX4 on either backend, :mod:`.native` runs PX4 directly on the host through
:class:`~nexus_uav._src.peers.process.ProcessPeer` (default on macOS, selectable on Linux via ``NEXUS_PX4_BACKEND``),
:mod:`.checkout` fetches the PX4 tree from the pin, ``pin.ref``, :mod:`.instance` claims the instance a run holds,
:mod:`.fake` stands in for PX4 in a test, :mod:`.offboard` is the host end of the offboard link, which a script opens
through ``nexus_uav.px4``, :mod:`.qgc_plan` reads mission plans and builds geofence and rally items it uploads, and
``image/`` is the build context of the container toolchain image.

PX4 numbers every link from its instance ``i``: it dials the sim's Hardware In The Loop (HIL)
server on ``HIL_PORT + i``, streams its offboard link to ``OFFBOARD_PORT + i`` and its
ground-station link from ``GCS_PORT + i``, and takes ``i + 1`` as its MAVLink system id. When a
vehicle wires a serial line to PX4, :mod:`.runner` mounts a filtered ``px4-rc.mavlink`` that omits
the stock User Datagram Protocol (UDP) ground-station link to port 14550, so PX4 never opens it.
The offboard link stays active, and ``OffboardClient`` on it still sends ``MAV_TYPE_GCS``
heartbeats at 1 Hz.

The base ports below mirror PX4's own numbering at the pinned commit and aren't settings. PX4
numbers its own MAVLink links from ``-i``, and :mod:`.runner` passes ``PX4_UXRCE_DDS_PORT`` for the
Micro XRCE-DDS bridge and no MAVLink port constant. So changing one of the constants below moves
only what nexus binds or checks, and they change only with the pin. The builder, the controller and
the offboard client read them here, so the host's ends follow PX4, and the builder names the
offboard link's address in the run's port map, ``sim.ports``, for the script that opens it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

_SERIAL_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")

HIL_PORT = 4560
"""The TCP port of instance 0's HIL link: the sim listens, PX4 dials."""
OFFBOARD_PORT = 14540
"""The User Datagram Protocol (UDP) port instance 0 streams its offboard link to, where a script's client listens."""
GCS_PORT = 18570
"""The UDP port instance 0 sends its ground-station link from, on a vehicle that wires no serial line to PX4."""
PAYLOAD_PORT = 14280
"""The local UDP port instance 0 binds for its onboard payload link, where simulated battery telemetry arrives."""
SERIAL_SLOTS = (0, 1, 2)
"""The PX4 serial MAVLink parameter slots: ``MAV_0``, ``MAV_1``, and ``MAV_2``."""

_PARAM_NAME = re.compile(r"[A-Za-z0-9_]{1,16}")
# PX4 `MAVLINK_MODE` enum in `src/modules/mavlink/mavlink_main.h`: 0 (Normal) through 14 (Distance Sensor).
_MAV_MODES = range(15)
# `MAX_DATA_RATE` in PX4 `src/modules/mavlink/mavlink_main.cpp`, in bytes per second.
_MAV_RATE_MAX = 10_000_000
_SERIAL_MODE_PARAMS = frozenset({"MAV_0_MODE", "MAV_1_MODE", "MAV_2_MODE"})
_SERIAL_RATE_PARAMS = frozenset({"MAV_0_RATE", "MAV_1_RATE", "MAV_2_RATE"})


def _parse_int(name: str, value: object, *, low: int, high: int, label: str) -> int:
    """Parse ``value`` as a bounded exact integer (accepting integral floats such as ``2.0``) for ``name``."""
    if isinstance(value, bool):
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't an integer")
    raw = str(value).strip()
    try:
        parsed = Decimal(raw)
    except InvalidOperation:
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't an integer") from None
    if not parsed.is_finite():
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't an integer")
    if not (low <= parsed <= high):
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't a valid {label} ({low}..{high})")
    if parsed != parsed.to_integral_value():
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't an integer")
    return int(parsed)


def normalize_param(name: str, value: object) -> str:
    """Check one PX4 boot parameter and return its canonical string form.

    Integer serial MAVLink parameters (``MAV_0_MODE``, ``MAV_1_MODE``, ``MAV_2_MODE``, ``MAV_0_RATE``,
    ``MAV_1_RATE``, and ``MAV_2_RATE``) normalize integral floats such as ``2.0`` to ``"2"`` so Universal Scene
    Description (USD) layers and PX4's ``param set`` receive integers.
    """
    key = str(name)
    if not _PARAM_NAME.fullmatch(key):
        raise ValueError(f"the PX4 parameter name {name!r} isn't 1 to 16 letters, digits and underscores")
    if isinstance(value, bool):
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't a number")
    try:
        float(str(value))
    except ValueError:
        raise ValueError(f"the value {value!r} of the PX4 parameter {name} isn't a number") from None
    if key in _SERIAL_MODE_PARAMS:
        mode = _parse_int(key, value, low=_MAV_MODES.start, high=_MAV_MODES.stop - 1, label="MAVLink mode")
        return str(mode)
    if key in _SERIAL_RATE_PARAMS:
        rate = _parse_int(key, value, low=0, high=_MAV_RATE_MAX, label="MAVLink data rate")
        return str(rate)
    return str(value).strip()


def check_param(name: str, value: object) -> None:
    """Check one PX4 boot parameter: a name in PX4's identifier syntax and a valid number for its value.

    Both go into a shell line and a Universal Scene Description (USD) string, so a name or value outside that form
    never reaches either. For ``MAV_0_MODE``, ``MAV_1_MODE``, ``MAV_2_MODE``, ``MAV_0_RATE``, ``MAV_1_RATE``, and
    ``MAV_2_RATE``, the value must also fall within PX4's accepted integer range so broken serial-link parameters fail
    at build time.

    Raises:
        ValueError: The name isn't 1 to 16 letters, digits and underscores, the value isn't a number, or a serial
            MAVLink mode or rate parameter is out of range; the message names the entry.
    """
    normalize_param(name, value)


def parse_params(authored: Sequence[str] = ()) -> dict[str, str]:
    """The boot parameters ``params`` carries, each ``name=value``, checked and keyed by name.

    Raises:
        ValueError: An entry isn't ``name=value``, or its name or value fails :func:`check_param`; the message names it.
    """
    params = {}
    if not authored:
        return params
    if isinstance(authored, (str, bytes, Mapping)) or not isinstance(authored, Iterable):
        raise ValueError(f"Px4Sitl params must be a sequence of name=value strings, got {authored!r}")
    for entry in authored:
        if not isinstance(entry, str):
            raise ValueError(f"Px4Sitl params entry {entry!r} isn't name=value")
        name, sep, value = entry.partition("=")
        if not (sep and name.strip() and value.strip()):
            raise ValueError(f"Px4Sitl params entry {entry!r} isn't name=value")
        params[name.strip()] = normalize_param(name.strip(), value.strip())
    return params


@dataclass(frozen=True)
class SerialSlot:
    """One wired PX4 serial MAVLink slot binding: prim name, device path, and forwarding flag."""

    name: str
    path: str
    forward: bool = True


def bind_serial_slots(
    serial: Mapping[str, str] = (),
    serial_slots: Sequence[str] = (),
) -> dict[int, SerialSlot]:
    """Bind each wired serial line in ``serial`` to its PX4 MAVLink parameter slot: 0 (``MAV_0``), 1 (``MAV_1``), or
    2 (``MAV_2``).

    Each entry in ``serial_slots`` takes the form ``name=slot`` (forwarding on, emitting ``-f``) or
    ``name=slot:noforward`` (forwarding off, omitting ``-f``). Returns ``{slot: SerialSlot(name, path, forward)}``
    ordered by slot. Validation runs on ``serial_slots`` even when ``serial`` is empty. The helper skips
    ``serial_slots`` entries whose peer is inactive or not wired so remaining wired peers keep their assigned slot.
    When ``serial_slots`` is empty, one wired peer binds to slot 1 with forwarding on, while two or three wired peers
    fail and ask for explicit ``serial_slots``.

    Raises:
        ValueError: More than three serial lines reach PX4, a ``serial_slots`` entry isn't ``name=slot`` or
            ``name=slot:noforward`` with slot 0, 1, or 2, two entries share a peer label or slot, a wired peer isn't
            listed in ``serial_slots``, or two or more lines have no ``serial_slots``.
    """
    slots_by_name: dict[str, tuple[int, bool]] = {}
    names_by_slot: dict[int, str] = {}
    if serial_slots:
        if isinstance(serial_slots, (str, bytes, Mapping)) or not isinstance(serial_slots, Iterable):
            raise ValueError(f"Px4Sitl serial_slots must be a sequence of NAME=SLOT strings, got {serial_slots!r}")
    for entry in serial_slots or ():
        if not isinstance(entry, str):
            raise ValueError(f"Px4Sitl serial_slots entry {entry!r} isn't NAME=SLOT[:noforward]")
        name, sep, raw_spec = entry.partition("=")
        name, raw_spec = name.strip(), raw_spec.strip()
        if not (sep and name and raw_spec):
            raise ValueError(f"Px4Sitl serial_slots entry {entry!r} isn't NAME=SLOT[:noforward]")
        if not _SERIAL_LABEL_RE.fullmatch(name):
            raise ValueError(
                f"Px4Sitl serial_slots label {name!r} is invalid; use only ASCII letters, digits, '_' and '-'"
            )
        raw_slot, has_option, option = raw_spec.partition(":")
        if raw_slot not in ("0", "1", "2"):
            raise ValueError(f"Px4Sitl serial_slots entry {entry!r} has slot {raw_slot!r}, expected 0, 1, or 2")
        if has_option and option != "noforward":
            raise ValueError(f"Px4Sitl serial_slots entry {entry!r} has option {option!r}, expected 'noforward'")
        slot, forward = int(raw_slot), not has_option
        if name in slots_by_name:
            raise ValueError(f"Px4Sitl has duplicate serial_slots entries for {name!r}")
        if slot in names_by_slot:
            raise ValueError(
                f"Px4Sitl assigns slot {slot} in serial_slots to both {names_by_slot[slot]!r} and {name!r}"
            )
        slots_by_name[name] = (slot, forward)
        names_by_slot[slot] = name

    wired = dict(serial)
    for name in wired:
        if not isinstance(name, str) or not _SERIAL_LABEL_RE.fullmatch(name):
            raise ValueError(
                f"Px4Sitl serial peer label {name!r} is invalid; use only ASCII letters, digits, '_' and '-'"
            )
    if len(wired) > len(SERIAL_SLOTS):
        names = ", ".join(sorted(wired))
        raise ValueError(
            f"{len(wired)} serial lines reach PX4, {names}, and PX4 has the parameters of "
            f"{len(SERIAL_SLOTS)} serial MAVLink instances, MAV_0, MAV_1, and MAV_2; wire {len(SERIAL_SLOTS)} lines at most"
        )
    if not wired:
        return {}
    if slots_by_name:
        missing = [name for name in sorted(wired) if name not in slots_by_name]
        if missing:
            raise ValueError(
                f"serial line(s) {', '.join(missing)} have no entry in serial_slots; "
                "map each wired peer label to slot 0, 1, or 2"
            )
        return dict(
            sorted(
                (slots_by_name[name][0], SerialSlot(name, path, slots_by_name[name][1])) for name, path in wired.items()
            )
        )
    if len(wired) == 1:
        ((name, path),) = wired.items()
        return {1: SerialSlot(name, path, True)}
    names = sorted(wired)
    suggested = (1, 2) if len(names) == 2 else SERIAL_SLOTS
    example = ", ".join(f'"{name}={slot}"' for slot, name in zip(suggested, names, strict=True))
    slot_labels = "MAV_1 and MAV_2" if len(names) == 2 else "MAV_0, MAV_1, and MAV_2"
    raise ValueError(
        f"{len(names)} serial lines reach PX4, {', '.join(names)}, with no serial_slots; "
        f"pass serial_slots=[{example}] on Px4Sitl to bind {slot_labels} explicitly"
    )


def has_declared_battery(stage: Any) -> bool:
    """Return whether an open Universal Scene Description (USD) stage has an active ``NexusBatteryAPI`` prim."""
    if stage is None:
        return False
    from pxr import Usd

    return any("NexusBatteryAPI" in prim.GetAppliedSchemas() for prim in stage.Traverse(Usd.TraverseInstanceProxies()))


__all__ = [
    "GCS_PORT",
    "HIL_PORT",
    "OFFBOARD_PORT",
    "PAYLOAD_PORT",
    "SERIAL_SLOTS",
    "SerialSlot",
    "bind_serial_slots",
    "check_param",
    "has_declared_battery",
    "normalize_param",
    "parse_params",
]
