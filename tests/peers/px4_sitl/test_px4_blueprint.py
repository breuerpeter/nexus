"""PX4 Software In The Loop (SITL) recording blueprint tab, comparison series, and optional-extra degradation."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import numpy as np
import pytest

from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.px4_sitl.runner import (
    ESTIMATE_POSITION_ENTITY,
    FLIGHT_MODE_ENTITY,
    SETPOINT_POSITION_ENTITY,
    Px4Sitl,
)
from tests.peers.px4_sitl import ulog_file


def _make_px4_peer(tmp_path: Path) -> Px4Sitl:
    return Px4Sitl(airframe="astro_max", pin=PeerPin(ref=str(tmp_path), source="test"), instance=0, log_dir=tmp_path / "run")  # fmt: skip


def _write_flight_ulog(path: Path) -> Path:
    """Write a synthetic ULog with known North-East-Down (NED) position, setpoint, and flight mode."""
    ts, xyz = ("uint64_t", "timestamp"), [("float", "x"), ("float", "y"), ("float", "z")]
    pos = ([ts, ("uint64_t", "timestamp_sample"), *xyz], [(1_000_000, 999_000, 1.5, -2.0, -3.0), (2_000_000, 1_999_000, 2.5, 1.0, -4.5)])  # fmt: skip
    sp = ([ts, *xyz], [(1_000_000, float("nan"), float("nan"), float("nan")), (2_000_000, 3.0, 0.5, -5.0)])
    st = ([ts, ("uint64_t", "armed_time"), ("uint8_t", "arming_state"), ("uint8_t", "nav_state")], [(1_000_000, 500_000, 2, 0), (2_000_000, 500_000, 2, 2)])  # fmt: skip
    ulog_file.write(path, topics={"vehicle_local_position": pos, "vehicle_local_position_setpoint": sp, "vehicle_status": st})  # fmt: skip
    return path


def test_px4_blueprint_tab_contains_truth_comparison_mode_and_ulog_views(tmp_path, rrd_layout):
    """Px4Sitl adds a PX4 tab with position comparison, Flight Mode, and ulog_rrd views in the .rrd blueprint."""
    pytest.importorskip("rerun")
    pytest.importorskip("ulog_rrd")
    from nexus_uav._src.logging.rerun_logging import RerunRecordingSink

    peer, rrd = _make_px4_peer(tmp_path), str(tmp_path / "px4_layout.rrd")
    sink = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    sink._body_labels = ["body_frd"]
    sink.register_blueprint_sources([peer])
    sink.show_recording(
        {
            "vehicle/body/body_frd": ("vehicle/body/body_frd", "NewtonPhysics", ["position"]),
            "vehicle/sensors/imu/imu": ("vehicle/sensors/imu", "ImuSensor", ["accel"]),
        }
    )
    sink.close()

    layout = rrd_layout(rrd)
    _top, bottom = sink._blueprint.root_container.contents
    assert [getattr(tab, "name", None) for tab in bottom.contents] == ["Physics", "Sensors", "PX4"]
    assert layout.shows("Scene", "/sim/model/shapes/shape_1")
    assert layout.shows("Scene", "/px4_sitl/logs/vehicle") and layout.shows("Scene", "/px4_sitl/logs/trail")
    hidden = ("/px4_sitl/logs/timeseries/vehicle_local_position/0", "/px4_sitl/logs/params/MPC_XY_VEL_MAX", f"/{ESTIMATE_POSITION_ENTITY}")  # fmt: skip
    assert all(not layout.shows("Scene", entity) for entity in hidden)
    assert layout.view("Position (Truth vs. PX4)")["contents"] == ["+ /sim/vehicle/body/body_frd/position", f"+ /{ESTIMATE_POSITION_ENTITY}", f"+ /{SETPOINT_POSITION_ENTITY}"]  # fmt: skip
    assert layout.view("Flight Mode")["origin"] == f"/{FLIGHT_MODE_ENTITY}"
    assert set(layout.origins("ULog")) == {"/px4_sitl/logs/vehicle", "/px4_sitl/logs", "/px4_sitl/logs/log"}
    assert peer.recording_file_only is True
    no_body_tab = peer.recording_blueprint_tabs(base_body=None)[0]
    pos_contents = no_body_tab["contents"][0]["contents"][0]["contents"]  # type: ignore[index]
    assert pos_contents == [f"+ /{ESTIMATE_POSITION_ENTITY}", f"+ /{SETPOINT_POSITION_ENTITY}"]


def test_px4_record_peers_appends_world_frame_comparison_series_beside_ulog(tmp_path, rrd_layout):
    """record_peers appends the ULog and North-West-Up (NWU) estimate, setpoint, and flight mode series."""
    pytest.importorskip("rerun")
    ulog_rrd = pytest.importorskip("ulog_rrd")
    import pyarrow as pa
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging.rerun_logging import RerunRecordingSink

    peer, rrd = _make_px4_peer(tmp_path), str(tmp_path / "flight.rrd")
    ulog = peer.dir / "2026-12-27" / "01_00_00.ulg"
    ulog.parent.mkdir(parents=True)
    _write_flight_ulog(ulog)

    sink = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    sink._body_labels, sink._origin = ["body_frd"], np.array([10.0, 20.0, 0.5], dtype=np.float32)
    sink.register_blueprint_sources([peer])
    sink.close()
    sink.record_peers([peer])

    logs = ulog_rrd.read(Path(rrd).read_bytes())
    assert len(logs) == 1 and logs[0].prefix == "px4_sitl/logs"
    assert rrd_layout(rrd).view("Flight Mode")["origin"] == f"/{FLIGHT_MODE_ENTITY}"

    series, names = {}, {}
    for chunk in RrdReader(rrd).stream():
        if not chunk.entity_path.startswith("/px4_sitl/comparison/"):
            continue
        batch = chunk.to_record_batch()
        if "SeriesLines:names" in batch.schema.names:
            names[chunk.entity_path] = batch.column("SeriesLines:names").to_pylist()[-1]
        if "Scalars:scalars" in batch.schema.names and not chunk.is_static:
            times = [ns / 1e9 for ns in batch.column("time").cast(pa.int64()).to_pylist()]
            pt, pv = series.get(chunk.entity_path, ([], []))
            series[chunk.entity_path] = (pt + times, pv + batch.column("Scalars:scalars").to_pylist())

    # Hand-worked world transform with origin=(10.0, 20.0, 0.5): (ox + x, oy - y, oz - z).
    (est_t, est_v), (sp_t, sp_v), (mode_t, mode_v) = (series[f"/{e}"] for e in (ESTIMATE_POSITION_ENTITY, SETPOINT_POSITION_ENTITY, FLIGHT_MODE_ENTITY))  # fmt: skip
    np.testing.assert_allclose([est_t, sp_t, mode_t], [[1.0, 2.0]] * 3, atol=1e-6)
    np.testing.assert_allclose(est_v, [[11.5, 22.0, 3.5], [12.5, 19.0, 5.0]], atol=1e-5)
    assert all(np.isnan(v) for v in sp_v[0])
    np.testing.assert_allclose(sp_v[1], [13.0, 19.5, 5.5], atol=1e-5)
    np.testing.assert_allclose(mode_v, [[0.0, 2.0], [2.0, 2.0]], atol=1e-6)
    assert names == {
        f"/{ESTIMATE_POSITION_ENTITY}": ["est_x", "est_y", "est_z"],
        f"/{SETPOINT_POSITION_ENTITY}": ["sp_x", "sp_y", "sp_z"],
        f"/{FLIGHT_MODE_ENTITY}": ["nav_state", "arming_state"],
    }

    # Verify trajectory_setpoint fallback when vehicle_local_position_setpoint is missing.
    import struct

    msg = lambda k, p: struct.pack("<HB", len(p), ord(k)) + p  # noqa: E731
    traj_peer = _make_px4_peer(tmp_path / "traj")
    traj_ulog = traj_peer.dir / "2026-12-27" / "02_00_00.ulg"
    traj_ulog.parent.mkdir(parents=True)
    traj_ulog.write_bytes(
        b"ULog\x01\x12\x35\x01"
        + struct.pack("<Q", 0)
        + msg("B", bytes(40))
        + msg("F", b"trajectory_setpoint:uint64_t timestamp;float[3] position;")
        + msg("A", struct.pack("<BH", 0, 0) + b"trajectory_setpoint")
        + msg("D", struct.pack("<HQfff", 0, 1_500_000, 1.0, -2.0, -3.0))
    )
    traj_series = traj_peer.recording_series(origin=(10.0, 20.0, 0.5))
    assert len(traj_series) == 1 and traj_series[0]["entity"] == SETPOINT_POSITION_ENTITY
    np.testing.assert_allclose(traj_series[0]["times"], [1.5], atol=1e-6)
    np.testing.assert_allclose(traj_series[0]["values"], [[11.0, 22.0, 3.5]], atol=1e-5)


@pytest.mark.parametrize("blocked", ["ulog_rrd", "rerun"])
def test_px4_blueprint_and_series_degrade_cleanly_without_optional_extras(tmp_path, monkeypatch, blocked):
    """When ulog_rrd or rerun isn't installed, Px4Sitl blueprint and series hooks return empty cleanly."""
    peer = _make_px4_peer(tmp_path)
    ulog = peer.dir / "2026-12-27" / "01_00_00.ulg"
    ulog.parent.mkdir(parents=True)
    _write_flight_ulog(ulog)
    for key in [k for k in sys.modules if k.split(".")[0] in (blocked, "ulog_rrd")]:
        monkeypatch.delitem(sys.modules, key, raising=False)
    real_import = builtins.__import__
    monkeypatch.setattr(
        builtins,
        "__import__",
        lambda n, *a, **kw: (_ for _ in ()).throw(ImportError(n))
        if n.split(".")[0] == blocked
        else real_import(n, *a, **kw),
    )
    assert peer.recording_blueprint_tabs(base_body="body_frd") == ()
    assert peer.recording_series(origin=(0.0, 0.0, 0.5)) == []
