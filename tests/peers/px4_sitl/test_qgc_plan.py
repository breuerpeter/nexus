"""The QGroundControl ``.plan`` reader: JSON in, ``MISSION_ITEM_INT`` fields out.

No pymavlink here on purpose: the reader is pure JSON handling, so it tests without a MAVLink
stack and the command/frame numbers below are the wire constants written out.
"""

import json
import math
import pathlib

import pytest

import nexus_uav
from nexus_uav._src.peers.px4_sitl.qgc_plan import (
    FRAME_GLOBAL,
    FRAME_GLOBAL_RELATIVE_ALT,
    NAV_FENCE_CIRCLE_EXCLUSION,
    NAV_FENCE_CIRCLE_INCLUSION,
    NAV_FENCE_POLYGON_VERTEX_EXCLUSION,
    NAV_FENCE_POLYGON_VERTEX_INCLUSION,
    NAV_RALLY_POINT,
    geofence_circle,
    geofence_polygon,
    rally_point,
    read_plan,
)

BOX_PLAN = pathlib.Path(nexus_uav.__file__).parent / "examples" / "controllers" / "px4" / "box.plan"


def _item(command, *, lat=None, lon=None, alt=0.0, params=None, frame=3, auto=True):
    """One `.plan` SimpleItem, in the file's own shape, where params 5-7 are lat/lon/alt."""
    return {
        "AMSLAltAboveTerrain": None,
        "Altitude": alt,
        "AltitudeMode": 1,
        "autoContinue": auto,
        "command": command,
        "doJumpId": 1,
        "frame": frame,
        "params": params if params is not None else [0, 0, 0, None, lat, lon, alt],
        "type": "SimpleItem",
    }


def _plan(tmp_path, items, home=(47.5566, -122.1643, 0.0), **overrides):
    """Write a `.plan` carrying `items` and return its path."""
    doc = {
        "fileType": "Plan",
        "geoFence": {"circles": [], "polygons": [], "version": 2},
        "groundStation": "QGroundControl",
        "mission": {
            "cruiseSpeed": 15,
            "firmwareType": 12,
            "hoverSpeed": 5,
            "items": items,
            "plannedHomePosition": list(home),
            "vehicleType": 2,
            "version": 2,
        },
        "rallyPoints": {"points": [], "version": 2},
        "version": 1,
    }
    doc.update(overrides)
    path = tmp_path / "test.plan"
    path.write_text(json.dumps(doc))
    return path


def test_items_take_seq_from_file_order(tmp_path):
    # No implicit home item: the first real item is seq 0, which is what PX4 accepts.
    path = _plan(tmp_path, [_item(22, lat=47.0, lon=-122.0, alt=40.0), _item(16, lat=47.001, lon=-122.0, alt=40.0)])
    plan = read_plan(path)
    assert [i.seq for i in plan.items] == [0, 1]
    assert [i.command for i in plan.items] == [22, 16]


def test_lat_lon_become_dege7_integers(tmp_path):
    path = _plan(tmp_path, [_item(16, lat=47.5575009, lon=-122.1629651, alt=40.0)])
    (wp,) = read_plan(path).items
    assert wp.x == 475575009
    assert wp.y == -1221629651
    assert isinstance(wp.x, int) and isinstance(wp.y, int)
    assert wp.z == 40.0
    assert wp.frame == 3


def test_null_param_is_nan(tmp_path):
    # param4 null = "PX4 chooses the yaw"; NaN is how MAVLink spells no-value.
    path = _plan(tmp_path, [_item(16, lat=47.0, lon=-122.0, alt=40.0)])
    (wp,) = read_plan(path).items
    assert math.isnan(wp.params[3])
    assert wp.params[:3] == (0.0, 0.0, 0.0)


def test_positionless_item_reads_as_zero(tmp_path):
    # NAV_RETURN_TO_LAUNCH carries no fix; the file stores zeros/nulls there.
    path = _plan(tmp_path, [_item(20, params=[0, 0, 0, 0, None, None, None])])
    (rtl,) = read_plan(path).items
    assert (rtl.x, rtl.y, rtl.z) == (0, 0, 0.0)


def test_autocontinue_is_read(tmp_path):
    path = _plan(tmp_path, [_item(16, lat=47.0, lon=-122.0, auto=False)])
    assert read_plan(path).items[0].autocontinue is False


def test_home_position_is_read(tmp_path):
    path = _plan(tmp_path, [_item(16, lat=47.0, lon=-122.0)], home=(47.5566, -122.1643, 12.5))
    assert read_plan(path).home == (47.5566, -122.1643, 12.5)


def test_wrong_file_type_raises(tmp_path):
    path = _plan(tmp_path, [_item(16, lat=47.0, lon=-122.0)], fileType="Fence")
    with pytest.raises(ValueError, match=r"not a QGC \.plan"):
        read_plan(path)


def test_missing_mission_raises(tmp_path):
    path = tmp_path / "bare.plan"
    path.write_text(json.dumps({"fileType": "Plan", "version": 1}))
    with pytest.raises(ValueError, match="no 'mission' object"):
        read_plan(path)


def test_complex_item_raises(tmp_path):
    # A QGroundControl survey is a ComplexItem: it expands to many items in QGroundControl, and the
    # reader doesn't do that.
    survey = {"type": "ComplexItem", "complexItemType": "survey"}
    path = _plan(tmp_path, [survey])
    with pytest.raises(ValueError, match="only 'SimpleItem' is supported"):
        read_plan(path)


def test_short_params_raises(tmp_path):
    path = _plan(tmp_path, [_item(16, params=[0, 0, 0, 0, 47.0])])
    with pytest.raises(ValueError, match="has 5 params, expected 7"):
        read_plan(path)


# ---- the shipped box.plan, which px4_mission flies ----------------------------------------


def test_box_plan_is_takeoff_four_waypoints_and_rtl():
    plan = read_plan(BOX_PLAN)
    assert [i.command for i in plan.items] == [22, 16, 16, 16, 16, 20]
    assert [i.seq for i in plan.items] == [0, 1, 2, 3, 4, 5]
    assert plan.home == (47.5566, -122.1643, 0.0)  # the plan's home


def test_box_plan_sends_the_rtl_in_the_mission_frame():
    # Load-bearing, and a silent upload-killer: PX4 parses NAV_RETURN_TO_LAUNCH *only* in the
    # MAV_FRAME_MISSION branch, mavlink_mission.cpp:1602. Sent in a global frame it falls to
    # that switch's default at :1593 and PX4 refuses the *whole* mission with MAV_MISSION_UNSUPPORTED.
    plan = read_plan(BOX_PLAN)
    assert [i.frame for i in plan.items] == [3, 3, 3, 3, 3, 2]


def test_box_plan_flies_a_100m_box_at_40m():
    # The fixes, as the degE7 integers that go on the wire. Authored with the
    # Global Positioning System (GPS) kernel's constants, 111000 m/deg lat and 111000*cos(lat) m/deg
    # lon, so the box lands where it should in the sim world: _R_EARTH would put every corner ~0.3% out.
    plan = read_plan(BOX_PLAN)
    assert [(i.x, i.y) for i in plan.items] == [
        (475566000, -1221643000),  # takeoff, at home
        (475575009, -1221643000),  # north 100
        (475575009, -1221629651),  # north 100, east 100
        (475566000, -1221629651),  # east 100
        (475566000, -1221643000),  # back to home
        (0, 0),  # return to launch carries no fix
    ]
    assert [i.z for i in plan.items] == [40.0, 40.0, 40.0, 40.0, 40.0, 0.0]


def test_box_plan_leaves_the_waypoint_yaw_to_px4():
    for item in read_plan(BOX_PLAN).items[:5]:
        assert math.isnan(item.params[3])  # param4 NaN = PX4 chooses the heading


def test_geofence_polygon_builds_inclusion_and_exclusion_items():
    verts = [(47.3977, 8.5455), (47.3987, 8.5455), (47.3987, 8.5465), (47.3977, 8.5465)]
    inc = geofence_polygon(verts, inclusion=True)
    assert len(inc) == 4
    assert [it.seq for it in inc] == [0, 1, 2, 3]
    assert all(it.command == NAV_FENCE_POLYGON_VERTEX_INCLUSION for it in inc)
    assert all(it.frame == FRAME_GLOBAL for it in inc)
    assert all(it.params == (4.0, 0.0, 0.0, 0.0) for it in inc)
    assert (inc[0].x, inc[0].y, inc[0].z) == (473977000, 85455000, 0.0)

    exc = geofence_polygon(verts[:3], inclusion=False, frame=FRAME_GLOBAL_RELATIVE_ALT)
    assert len(exc) == 3
    assert all(it.command == NAV_FENCE_POLYGON_VERTEX_EXCLUSION for it in exc)
    assert all(it.frame == FRAME_GLOBAL_RELATIVE_ALT for it in exc)
    assert all(it.params[0] == 3.0 for it in exc)

    with pytest.raises(ValueError, match="at least 3 vertices"):
        geofence_polygon(verts[:2])
    with pytest.raises(ValueError, match="lat must be"):
        geofence_polygon([(91.0, 0.0), (47.0, 8.0), (47.1, 8.1)])
    with pytest.raises(ValueError, match="finite number"):
        geofence_polygon([(True, 0.0), (47.0, 8.0), (47.1, 8.1)])
    with pytest.raises(ValueError, match="frame"):
        geofence_polygon(verts[:3], frame=-1)
    with pytest.raises(ValueError, match="frame"):
        geofence_polygon(verts[:3], frame=256)


def test_geofence_circle_builds_inclusion_and_exclusion_items():
    inc = geofence_circle(47.397742, 8.545594, 75.5)
    assert (inc.command, inc.frame, inc.params, inc.x, inc.y, inc.z) == (
        NAV_FENCE_CIRCLE_INCLUSION,
        FRAME_GLOBAL,
        (75.5, 0.0, 0.0, 0.0),
        473977420,
        85455940,
        0.0,
    )
    exc = geofence_circle(47.397742, 8.545594, 25.0, inclusion=False)
    assert (exc.command, exc.params[0]) == (NAV_FENCE_CIRCLE_EXCLUSION, 25.0)

    for bad_radius in (0.0, -5.0, math.nan, math.inf, 1e40, True):
        with pytest.raises(ValueError):
            geofence_circle(47.0, 8.0, bad_radius)
    with pytest.raises(ValueError, match="lon must be"):
        geofence_circle(47.0, 181.0, 10.0)
    with pytest.raises(ValueError, match="frame"):
        geofence_circle(47.0, 8.0, 10.0, frame=256)


def test_rally_point_builds_nav_rally_point_item():
    pt = rally_point(47.398, 8.546, 35.0)
    assert (pt.command, pt.frame, pt.params, pt.x, pt.y, pt.z) == (
        NAV_RALLY_POINT,
        FRAME_GLOBAL_RELATIVE_ALT,
        (0.0, 0.0, 0.0, 0.0),
        473980000,
        85460000,
        35.0,
    )
    amsl = rally_point(47.398, 8.546, 510.0, frame=FRAME_GLOBAL)
    assert (amsl.frame, amsl.z) == (FRAME_GLOBAL, 510.0)

    with pytest.raises(ValueError, match="finite number"):
        rally_point(47.0, 8.0, math.nan)
    with pytest.raises(ValueError, match="32-bit float"):
        rally_point(47.0, 8.0, 1e40)
    with pytest.raises(ValueError, match="frame"):
        rally_point(47.0, 8.0, 20.0, frame=True)
    with pytest.raises(ValueError, match="frame"):
        rally_point(47.0, 8.0, 20.0, frame=256)
