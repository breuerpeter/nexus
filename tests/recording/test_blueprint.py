"""Generic blueprint layout extension and derived scalar series in Rerun recordings."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")
pytest.importorskip("rerun")

import rerun.blueprint as rrb
from rerun.chunk import RrdReader

from nexus_uav._src.logging.rerun_logging import RerunRecordingSink, _blueprint
from tests.recording import _flight

pytestmark = pytest.mark.usefixtures("warp_cpu")


class _CustomTabPeer:
    name = "custom_peer"
    stop, alive = staticmethod(lambda: None), staticmethod(lambda: True)
    recording_scene_exclusions = staticmethod(lambda: ("- /custom_peer/metrics/**",))

    def __init__(self) -> None:
        self.seen_base_bodies: list[str | None] = []

    def recording_blueprint_tabs(self, *, base_body: str | None = None) -> tuple[object, ...]:
        self.seen_base_bodies.append(base_body)
        truth = [f"+ /sim/vehicle/body/{base_body}/position"] if base_body else []
        series = {"kind": "time_series", "name": "CustomSeries", "origin": "/", "contents": [*truth, "+ /custom_peer/metrics/signal"]}  # fmt: skip
        log = rrb.TextLogView(origin="/custom_peer/logs", name="CustomLog")
        return ({"kind": "vertical", "name": "CustomTab", "row_shares": [2, 1], "contents": [series, log]},)

    def recording_series(self, *, origin: tuple[float, float, float] | None = None) -> list[dict]:
        oz = 0.0 if origin is None else origin[2]
        t, v = np.array([0.0, 0.5]), np.array([[1.0, oz], [2.0, oz + 1.0]])
        return [{"entity": "custom_peer/metrics/signal", "times": t, "values": v, "names": ["alpha", "beta"], "interpolation": "step_after"}]  # fmt: skip


def _read_series(rrd: str, entity: str) -> tuple[list, list, bool]:
    chunks = [c.to_record_batch() for c in RrdReader(rrd).stream() if c.entity_path == entity]
    rows = [r for b in chunks if "Scalars:scalars" in b.schema.names for r in b.column("Scalars:scalars").to_pylist()]
    names = [r for b in chunks if "SeriesLines:names" in b.schema.names for r in b.column("SeriesLines:names").to_pylist()]  # fmt: skip
    return rows, names, any("SeriesLines:interpolation_mode" in b.schema.names for b in chunks)


def test_default_blueprint_without_extra_tabs_keeps_only_standard_tabs(tmp_path, rrd_layout):
    """A run with no layout-contributing peer keeps Physics and Sensors with no PX4 tab."""
    rec = {
        "vehicle/body/body_frd": ("vehicle/body/body_frd", "NewtonPhysics", ["position"]),
        "vehicle/sensors/imu/imu": ("vehicle/sensors/imu", "ImuSensor", ["accel"]),
    }
    _top, bottom = _blueprint(recording=rec).root_container.contents
    assert [getattr(tab, "name", None) for tab in bottom.contents] == ["Physics", "Sensors"]

    loop, rrd = _flight.build(tmp_path, max_steps=2)
    loop.run()
    layout = rrd_layout(rrd)
    assert "/sim/vehicle/body/body/position" in layout.origins("Physics")
    with pytest.raises(ValueError):
        layout.origins("PX4")


def test_generic_peer_contributes_custom_tab_scene_exclusions_and_isolated_series(tmp_path, rrd_layout):
    """Peer tabs, exclusions, and valid series land even when a sibling peer returns broken layout or series."""
    peer = _CustomTabPeer()

    class _PartialBrokenPeer:
        stop, alive = staticmethod(lambda: None), staticmethod(lambda: True)
        recording_blueprint_tabs = staticmethod(
            lambda *, base_body=None: ({"kind": "time_series", "name": "HalfTab"}, {"kind": "bogus"})
        )
        recording_scene_exclusions = staticmethod(lambda: ("- /broken_peer/noise/**",))
        recording_series = staticmethod(
            lambda *, origin=None: [
                {"times": [0.0], "values": [1.0]},
                {"entity": "broken/mismatch", "times": [0.0, 1.0], "values": [1.0]},
            ]
        )

    loop, rrd = _flight.build(tmp_path, max_steps=2, peers=[_PartialBrokenPeer(), peer])
    loop.run()
    assert "body" in peer.seen_base_bodies

    layout = rrd_layout(rrd)
    assert layout.view("CustomSeries")["contents"] == ["+ /sim/vehicle/body/body/position", "+ /custom_peer/metrics/signal"]  # fmt: skip
    assert layout.view("CustomLog")["origin"] == "/custom_peer/logs"
    with pytest.raises(ValueError):
        layout.view("HalfTab")  # atomic per-source tab failure leaves no partial tabs behind
    assert not layout.shows("Scene", "/broken_peer/noise/a")  # exclusions still apply independently
    assert not layout.shows("Scene", "/custom_peer/metrics/signal") and layout.shows("Scene", "/custom_peer/vehicle")
    rows, names, has_mode = _read_series(rrd, "/custom_peer/metrics/signal")
    assert names == [["alpha", "beta"]] and has_mode
    np.testing.assert_allclose(rows, [[1.0, 5.0], [2.0, 6.0]], atol=1e-5)


def test_components_scope_derived_series_and_model_none_sink_preserves_base_origin(tmp_path, rrd_layout):
    """Named components stay scoped under ``/sim/<path>/`` and ``model=None`` sinks still track base origin."""

    class _ScopedController(_flight.Controller):
        def __init__(self, name: str, val: float, *, prebuilt: bool = False) -> None:
            super().__init__()
            self.name, self._val, self._prebuilt = name, val, prebuilt
            self.record_called = False

        def record(self, *args, **kwargs) -> None:
            self.record_called = True

        def recording_blueprint_tabs(self, *, base_body: str | None = None) -> tuple[object, ...]:
            if self._prebuilt:
                return (rrb.Vertical(rrb.TimeSeriesView(origin="error", name=f"Tab-{self.name}"), name=f"Box-{self.name}"),)  # fmt: skip
            return ({"kind": "time_series", "name": f"Tab-{self.name}", "origin": "error"},)

        def recording_series(self, *, origin: tuple[float, float, float] | None = None) -> list[dict]:
            return [{"entity": "error", "times": [0.0, 0.2], "values": [self._val, self._val + 1.0], "names": ["e"]}]

    c1, c2 = _ScopedController("primary", 1.0), _ScopedController("backup", 10.0, prebuilt=True)
    loop, rrd = _flight.build(tmp_path / "scoped", max_steps=2, controller=c1)
    loop.controllers.append(c2)
    loop.run()
    assert not c1.record_called and not c2.record_called
    layout = rrd_layout(rrd)
    assert layout.view("Tab-primary")["origin"] == "/sim/vehicle/controllers/primary/error"
    assert layout.view("Tab-backup")["origin"] == "/sim/vehicle/controllers/backup/error"
    assert np.allclose(_read_series(rrd, "/sim/vehicle/controllers/primary/error")[0], [[1.0], [2.0]], atol=1e-6)
    assert np.allclose(_read_series(rrd, "/sim/vehicle/controllers/backup/error")[0], [[10.0], [11.0]], atol=1e-6)
    assert all(c.entity_path.startswith(("/sim/", "/__")) for c in RrdReader(rrd).stream())

    # Legacy sinks implementing only record_peers(peers) still receive peers alongside series-producing controllers.
    recorded_peers: list[list] = []

    class _LegacySink:
        on_start = staticmethod(lambda *, settings=None, sensors=(): None)
        write_block = staticmethod(lambda histories, start, stop=None: None)
        log_frame = staticmethod(lambda path, frame, *, metadata=None: None)
        on_stop = staticmethod(lambda *, stats=None, sim_time=None: None)
        artifacts = staticmethod(lambda: {})

        def record_peers(self, peers):
            recorded_peers.append(list(peers))

    legacy_peer = _CustomTabPeer()
    loop_legacy, _ = _flight.build(tmp_path / "legacy", max_steps=2, controller=_ScopedController("c", 1.0), peers=[legacy_peer])  # fmt: skip
    loop_legacy.sink.close()
    loop_legacy.sink = _LegacySink()
    loop_legacy.run()
    assert recorded_peers == [[legacy_peer]]

    # Caller-supplied RerunRecordingSink(model=None) still receives base_body and derives origin from history.
    peer = _CustomTabPeer()
    loop2, _ = _flight.build(tmp_path / "nomodel", max_steps=2, peers=[peer])
    loop2.sink.close()
    rrd2 = str(tmp_path / "nomodel" / "custom.rrd")
    loop2.sink = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd2)
    loop2.run()
    assert rrd_layout(rrd2).view("CustomSeries")["contents"] == ["+ /sim/vehicle/body/body/position", "+ /custom_peer/metrics/signal"]  # fmt: skip
    np.testing.assert_allclose(
        _read_series(rrd2, "/custom_peer/metrics/signal")[0], [[1.0, 5.0], [2.0, 6.0]], atol=1e-5
    )

    # File-only layout sources stay excluded in serve mode so live sessions show no permanently empty tabs.
    class _FileOnlySource:
        recording_file_only = True
        recording_blueprint_tabs = staticmethod(
            lambda *, base_body=None: ({"kind": "time_series", "name": "FileOnly"},)
        )

    sink = RerunRecordingSink(model=None, serve=False, record_to_rrd=str(tmp_path / "serve_check.rrd"))
    sink._serve = True
    sink.register_blueprint_sources([_FileOnlySource()])
    assert sink._collect_layout_extensions() == ([], [])
    sink.close()
