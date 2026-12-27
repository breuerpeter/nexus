"""Mission, geofence, and rally item builders plus QGroundControl ``.plan`` file loading.

A ``.plan`` is JSON, and its mission items are already in MAVLink's own vocabulary: each carries a
``command``, a ``frame`` and seven ``params``, where params 5, 6 and 7 are latitude, longitude and
altitude. So a plan needs translating, not interpreting: :class:`MissionItem` is a
``MISSION_ITEM_INT`` with its fields named, and the upload in ``OffboardClient`` puts them on the wire
verbatim. :func:`geofence_polygon`, :func:`geofence_circle`, and :func:`rally_point` construct the
matching :class:`MissionItem` entries for geofence and rally uploads. Nothing here converts through
the sim's world frame: the coordinates stay geodetic.

This module deliberately imports no pymavlink. It's pure JSON handling, so it tests without a
MAVLink stack and the enum values it names below are the wire constants, not imported symbols.
"""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass

_FLOAT32_MAX = float(struct.unpack("<f", b"\xff\xff\x7f\x7f")[0])

# The wire constants this module names in errors and docstrings, from the MAVLink common dialect.
NAV_WAYPOINT = 16
NAV_RETURN_TO_LAUNCH = 20
NAV_TAKEOFF = 22
NAV_FENCE_POLYGON_VERTEX_INCLUSION = 5001
NAV_FENCE_POLYGON_VERTEX_EXCLUSION = 5002
NAV_FENCE_CIRCLE_INCLUSION = 5003
NAV_FENCE_CIRCLE_EXCLUSION = 5004
NAV_RALLY_POINT = 5100
FRAME_GLOBAL = 0
FRAME_GLOBAL_RELATIVE_ALT = 3


@dataclass(frozen=True)
class MissionItem:
    """One mission item, in the shape ``MISSION_ITEM_INT`` carries it.

    Attributes:
        seq: Position in the mission, assigned from the item's index in the file.
        frame: MAV_FRAME for this item; ``3``, ``FRAME_GLOBAL_RELATIVE_ALT``, means ``z`` is
            the altitude in metres relative to the home position.
        command: MAV_CMD for this item, for example ``16`` for ``NAV_WAYPOINT``, ``22`` for
            ``NAV_TAKEOFF``, ``20`` for ``NAV_RETURN_TO_LAUNCH``.
        autocontinue: Whether PX4 proceeds to the next item on arrival.
        params: ``param1`` through ``param4``. A ``null`` in the file arrives as ``NaN``, which is
            how MAVLink spells "no value": ``param4`` NaN leaves the heading to PX4.
        x: Latitude in degrees times 1e7: the integer field, which is why the ``MISSION_ITEM_INT``
            variant exists.
        y: Longitude in degrees times 1e7.
        z: Altitude in metres, in this item's ``frame``.
    """

    seq: int
    frame: int
    command: int
    autocontinue: bool
    params: tuple[float, float, float, float]
    x: int
    y: int
    z: float


@dataclass(frozen=True)
class Plan:
    """A parsed ``.plan``: where the vehicle starts, and the items it flies.

    Attributes:
        home: ``plannedHomePosition`` as ``(lat [deg], lon [deg], alt [m])``. The altitude is height
            over mean sea level.
        items: The mission items in file order, with ``seq`` matching the index.
    """

    home: tuple[float, float, float]
    items: tuple[MissionItem, ...]


def _param(value) -> float:
    """A ``param1``–``param4`` field: JSON ``null`` becomes NaN, which MAVLink reads as no value."""
    return math.nan if value is None else float(value)


def _dege7(value) -> int:
    """A latitude/longitude field as the integer degE7 ``MISSION_ITEM_INT`` carries.

    ``null`` becomes ``0``, which is what a positionless item such as ``NAV_RETURN_TO_LAUNCH``
    stores in the file.
    """
    return 0 if value is None else round(float(value) * 1e7)


def read_plan(path: str | os.PathLike) -> Plan:
    """Read a QGroundControl ``.plan`` file.

    The items keep their file order and get a ``seq`` from their index, so the mission uploads as
    ``0..N-1`` with the first real item at ``seq`` 0. There is no implicit home item: PX4 takes the
    mission as sent, and this is what MAVSDK puts on the wire too.

    This reads the mission and nothing else: it skips ``geoFence`` and ``rallyPoints``.

    Args:
        path: Path to the ``.plan`` file.

    Returns:
        The parsed :class:`Plan`.

    Raises:
        ValueError: The file isn't a plan, meaning ``fileType`` isn't ``"Plan"``; it carries no
            ``mission`` object; an item isn't a ``"SimpleItem"``, since this reader doesn't handle a
            QGroundControl survey ``ComplexItem``; or an item doesn't carry exactly seven ``params``.
    """
    with open(path) as fh:
        doc = json.load(fh)

    if doc.get("fileType") != "Plan":
        raise ValueError(f"{path}: not a QGC .plan (fileType={doc.get('fileType')!r})")
    mission = doc.get("mission")
    if not isinstance(mission, dict):
        raise ValueError(f"{path}: no 'mission' object")

    items = []
    for seq, raw in enumerate(mission.get("items", [])):
        kind = raw.get("type")
        if kind != "SimpleItem":
            raise ValueError(f"{path}: item {seq} is a {kind!r}; only 'SimpleItem' is supported")
        params = raw.get("params", [])
        if len(params) != 7:
            raise ValueError(f"{path}: item {seq} has {len(params)} params, expected 7")
        items.append(
            MissionItem(
                seq=seq,
                frame=int(raw["frame"]),
                command=int(raw["command"]),
                autocontinue=bool(raw.get("autoContinue", True)),
                params=(_param(params[0]), _param(params[1]), _param(params[2]), _param(params[3])),
                x=_dege7(params[4]),
                y=_dege7(params[5]),
                z=0.0 if params[6] is None else float(params[6]),
            )
        )

    lat, lon, alt = mission.get("plannedHomePosition", [0.0, 0.0, 0.0])
    return Plan(home=(float(lat), float(lon), float(alt)), items=tuple(items))


def _check_finite_real(value: float, name: str) -> float:
    """Check ``value`` as a finite non-boolean real number and return it as ``float``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return out


def _check_finite_float32(value: float, name: str) -> float:
    """Check ``value`` as a finite 32-bit float suitable for MAVLink float wire fields."""
    out = _check_finite_real(value, name)
    if abs(out) > _FLOAT32_MAX:
        raise ValueError(f"{name} must be a finite 32-bit float, got {value!r}")
    return out


def _check_lat_lon(lat: float, lon: float) -> tuple[float, float]:
    """Check geodetic latitude and longitude in degrees."""
    lat_f = _check_finite_real(lat, "lat")
    lon_f = _check_finite_real(lon, "lon")
    if not (-90.0 <= lat_f <= 90.0):
        raise ValueError(f"lat must be in [-90, 90], got {lat_f!r}")
    if not (-180.0 <= lon_f <= 180.0):
        raise ValueError(f"lon must be in [-180, 180], got {lon_f!r}")
    return lat_f, lon_f


def _check_frame(frame: int) -> int:
    """Check a MAVLink uint8 ``MAV_FRAME`` enum value."""
    if isinstance(frame, bool) or not isinstance(frame, int) or not (0 <= frame <= 255):
        raise ValueError(f"frame must be an integer in 0..255, got {frame!r}")
    return frame


def geofence_polygon(
    vertices: Sequence[tuple[float, float]],
    *,
    inclusion: bool = True,
    frame: int = FRAME_GLOBAL,
) -> tuple[MissionItem, ...]:
    """Build MAVLink polygon geofence items from ``(lat, lon)`` vertices in degrees.

    Args:
        vertices: At least three ``(lat, lon)`` coordinate pairs in degrees.
        inclusion: ``True`` for an inclusion polygon (``NAV_FENCE_POLYGON_VERTEX_INCLUSION``),
            or ``False`` for an exclusion polygon (``NAV_FENCE_POLYGON_VERTEX_EXCLUSION``).
        frame: MAVLink ``MAV_FRAME`` integer. Defaults to ``FRAME_GLOBAL`` (``0``).

    Returns:
        A tuple of :class:`MissionItem` entries carrying ``param1 = len(vertices)`` and
        integer ``degE7`` coordinates, ready for :meth:`OffboardClient.upload_geofence`.

    Raises:
        ValueError: Fewer than three vertices, invalid coordinates, or an invalid ``frame``.
    """
    frame_i = _check_frame(frame)
    pts = list(vertices)
    if len(pts) < 3:
        raise ValueError(f"a polygon geofence needs at least 3 vertices, got {len(pts)}")
    command = NAV_FENCE_POLYGON_VERTEX_INCLUSION if inclusion else NAV_FENCE_POLYGON_VERTEX_EXCLUSION
    count = float(len(pts))
    items: list[MissionItem] = []
    for seq, vertex in enumerate(pts):
        if len(vertex) != 2:
            raise ValueError(f"polygon vertex {seq} must be a (lat, lon) pair, got {vertex!r}")
        lat, lon = _check_lat_lon(vertex[0], vertex[1])
        items.append(
            MissionItem(
                seq=seq,
                frame=frame_i,
                command=command,
                autocontinue=True,
                params=(count, 0.0, 0.0, 0.0),
                x=round(lat * 1e7),
                y=round(lon * 1e7),
                z=0.0,
            )
        )
    return tuple(items)


def geofence_circle(
    lat: float,
    lon: float,
    radius_m: float,
    *,
    inclusion: bool = True,
    frame: int = FRAME_GLOBAL,
) -> MissionItem:
    """Build a MAVLink circular geofence item.

    Args:
        lat: Circle center latitude in degrees.
        lon: Circle center longitude in degrees.
        radius_m: Circle radius in meters; must be positive.
        inclusion: ``True`` for an inclusion circle (``NAV_FENCE_CIRCLE_INCLUSION``),
            or ``False`` for an exclusion circle (``NAV_FENCE_CIRCLE_EXCLUSION``).
        frame: MAVLink ``MAV_FRAME`` integer. Defaults to ``FRAME_GLOBAL`` (``0``).

    Returns:
        A :class:`MissionItem` carrying ``param1 = radius_m`` and integer ``degE7``
        coordinates, ready for :meth:`OffboardClient.upload_geofence`.

    Raises:
        ValueError: Invalid coordinates, non-positive ``radius_m``, or an invalid ``frame``.
    """
    frame_i = _check_frame(frame)
    lat_f, lon_f = _check_lat_lon(lat, lon)
    radius = _check_finite_float32(radius_m, "radius_m")
    if radius <= 0.0:
        raise ValueError(f"radius_m must be positive, got {radius_m!r}")
    command = NAV_FENCE_CIRCLE_INCLUSION if inclusion else NAV_FENCE_CIRCLE_EXCLUSION
    return MissionItem(
        seq=0,
        frame=frame_i,
        command=command,
        autocontinue=True,
        params=(radius, 0.0, 0.0, 0.0),
        x=round(lat_f * 1e7),
        y=round(lon_f * 1e7),
        z=0.0,
    )


def rally_point(
    lat: float,
    lon: float,
    alt_m: float,
    *,
    frame: int = FRAME_GLOBAL_RELATIVE_ALT,
) -> MissionItem:
    """Build a MAVLink rally point (safe point) item.

    Args:
        lat: Rally point latitude in degrees.
        lon: Rally point longitude in degrees.
        alt_m: Rally point altitude in meters in ``frame``.
        frame: MAVLink ``MAV_FRAME`` integer. Defaults to ``FRAME_GLOBAL_RELATIVE_ALT`` (``3``).

    Returns:
        A :class:`MissionItem` with ``NAV_RALLY_POINT`` and integer ``degE7`` coordinates,
        ready for :meth:`OffboardClient.upload_rally_points`.

    Raises:
        ValueError: Invalid coordinates, non-finite ``alt_m``, or an invalid ``frame``.
    """
    frame_i = _check_frame(frame)
    lat_f, lon_f = _check_lat_lon(lat, lon)
    alt = _check_finite_float32(alt_m, "alt_m")
    return MissionItem(
        seq=0,
        frame=frame_i,
        command=NAV_RALLY_POINT,
        autocontinue=True,
        params=(0.0, 0.0, 0.0, 0.0),
        x=round(lat_f * 1e7),
        y=round(lon_f * 1e7),
        z=alt,
    )
