"""The central Rerun recording, Logger: scene + events into one .rrd.

Real end-to-end in file mode, serve=False, on the Warp CPU backend; skipped if rerun/newton/pxr
are missing. File mode keeps the tests hermetic: no gRPC server/port, just an inspectable .rrd.
"""

import pytest

pytest.importorskip("rerun")
pytest.importorskip("newton")

from nexus_uav._src.logging import RerunRecordingSink

# A camera's entity, as the loop scopes it for a sensor named `fpv`.
FPV_ENTITY = "sim/vehicle/sensors/fpv"


def _rrd_entities(path: str) -> list[str]:
    # rerun 0.34 dropped the local dataframe API, ``rerun.recording.load_recording``; reading an
    # rrd now needs the catalog server + the optional datafusion dep. The bundled, version-matched
    # command-line tool still prints per-chunk entity paths, so parse those instead.
    import re
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "rerun", "rrd", "print", path], capture_output=True, text=True, check=True
    ).stdout
    return sorted(set(re.findall(r" - (/\S*) - data columns:", out)))


def test_recording_path_under_cache():
    """``recording_path`` keeps named recordings out of the working tree, in the newton cache."""
    from nexus_uav._src.logging import recording_path

    p = recording_path("demo")
    assert "recordings" in p and p.endswith("demo.rrd") and "/.cache/nexus/" in p


def test_scene_only_blueprint_has_no_logs_view():
    """The examples' blueprint shows only the 3D scene: no ``logs`` TextLog view."""
    import rerun.blueprint as rrb

    from nexus_uav._src.logging import scene_only_blueprint

    bp = scene_only_blueprint()
    assert isinstance(bp, rrb.Blueprint)
    # the standard layout references the "logs" entity in a TextLogView; the scene-only one must not
    assert "logs" not in repr(bp)


def test_single_blueprint_owned_by_rerunlogger(tmp_path):
    """Logger owns the blueprint. ViewerRerun's ctor would otherwise log its own ``origin="/"``
    blueprint as the rrd's ``default_blueprint``, on top of Logger's own, leaving two competing
    blueprints, and a viewer honouring the default re-introduces panels/entities the examples scoped
    out. Logger strips that, so the recording carries exactly one blueprint view.
    """
    import pathlib
    import re

    from nexus_uav._src.logging import scene_only_blueprint

    rrd = str(tmp_path / "one_bp.rrd")
    RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd, blueprint=scene_only_blueprint()).close()
    view_ids = set(re.findall(rb"/view/[0-9a-f-]{36}", pathlib.Path(rrd).read_bytes()))
    assert len(view_ids) == 1, f"expected one blueprint view, found {len(view_ids)}: {view_ids}"


def test_custom_blueprint_accepted(tmp_path):
    """``Logger(blueprint=...)`` plumbs through and still produces a valid recording."""
    from nexus_uav._src.logging import scene_only_blueprint

    rrd = str(tmp_path / "bp.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd, blueprint=scene_only_blueprint())
    from nexus_uav._src.core import logger

    logger.info("event with a custom blueprint")
    rl.close()

    assert "/sim/logs/test_rerun_logger" in _rrd_entities(rrd)


def test_a_scoped_view_logs_a_named_row_under_its_path_and_an_unnamed_row_at_the_path(tmp_path):
    """A scoped view of the Logger logs a named row under its path, and a row with an empty name at
    the path itself.
    """
    rrd = str(tmp_path / "scoped.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    scoped = rl.scoped("vehicle/controllers/standin")
    scoped.log_strip("horizon", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    scoped.log_points("", [[0.0, 0.0, 0.0]])
    rl.close()

    rows = [p for p in _rrd_entities(rrd) if p.startswith("/sim/vehicle/")]
    assert rows == ["/sim/vehicle/controllers/standin", "/sim/vehicle/controllers/standin/horizon"]


def test_blueprint_layout_and_eye_tracking():
    """The default layout is two rows: the top row's two equal columns are [the one-line
    Real Time Factor (RTF) readout over the eye-tracked Scene] and [the Logs|Settings tab container];
    the bottom row is the debug tab tree at *full* viewer width. Cameras are ordinary Sensors instance
    tabs, no special panel.
    """
    from nexus_uav._src.logging.rerun_logging import VEHICLE_SHAPE_ENTITY, _blueprint

    cameras = {"sim/vehicle/sensors/fpvcam": "RtxCameraSensor", "sim/vehicle/sensors/lr1cam": None}
    bp = _blueprint(cameras=cameras, has_settings=True)
    rows = bp.root_container.contents
    assert len(rows) == 2  # [RTF+Scene | Logs|Settings] over the full-width debug tabs
    assert list(bp.root_container.row_shares) == [1.0, 1.0]
    top, bottom = rows
    left, log_tabs = top.contents
    assert list(top.column_shares) == [1.0, 1.0]
    assert [getattr(v, "name", None) for v in log_tabs.contents] == ["Logs", "Settings"]
    rtf, scene = left.contents
    assert getattr(rtf, "name", None) == "RTF"
    assert list(left.row_shares) == [1.0, 8.0]  # ≈ one line of markdown over the scene
    assert getattr(scene, "name", None) == "Scene"
    # the 3D eye tracks the vehicle mesh
    eye = scene.properties["EyeControls3D"]
    assert VEHICLE_SHAPE_ENTITY in str(eye.tracking_entity.as_arrow_array().to_pylist())
    (sensors_tab,) = bottom.contents  # cameras land as instance tabs under Sensors
    assert getattr(sensors_tab, "name", None) == "Sensors"
    assert [getattr(v, "name", None) for v in sensors_tab.contents] == ["fpvcam (RtxCameraSensor)", "lr1cam"]
    assert [str(getattr(v, "origin", None)) for v in sensors_tab.contents] == [
        "sim/vehicle/sensors/fpvcam",
        "sim/vehicle/sensors/lr1cam",
    ]

    # no cameras/recording → the First Person View (FPV) placeholder in the bottom row; no settings → no Settings tab
    bp0 = _blueprint()
    top0, bottom0 = bp0.root_container.contents
    assert getattr(bottom0, "name", None) == "FPV"
    assert [getattr(v, "name", None) for v in top0.contents[1].contents] == ["Logs"]
    logs_contents = top0.contents[1].contents[0].contents
    assert "+ /sim/logs/**" in logs_contents
    assert "+ /real/logs/**" in logs_contents


def test_blueprint_recording_tabs_mirror_history_keys():
    """The debug tab tree derives from the histories' writer paths: group ▸ instance ▸ quantity
    mirrors the access surface, ``sim["vehicle/body/body_frd"]`` → Physics ▸ body_frd ▸ position …, with
    sensor instance tabs carrying the impl class, and a signal's quantities under its key.
    """
    from nexus_uav._src.logging.rerun_logging import _blueprint

    recording = {
        "vehicle/body/body_frd": ("vehicle/body/body_frd", "NewtonPhysics", ["position", "velocity"]),
        "vehicle/joints/rotor_1_joint": ("vehicle/joints/rotor_1_joint", "NewtonPhysics", ["q", "qd"]),
        "vehicle/sensors/imu/imu": ("vehicle/sensors/imu", "ImuSensor", ["time", "accel"]),
        "vehicle/controllers/px4/controls": ("vehicle/controllers/px4", "Px4Controller", ["controls"]),
    }
    bp = _blueprint(recording=recording, cameras={"sim/vehicle/sensors/fpvcam": "RtxCameraSensor"})
    _top, bottom = bp.root_container.contents  # the debug tabs are the full-width bottom row
    groups = {getattr(g, "name", None): g for g in bottom.contents}
    assert list(groups) == ["Physics", "Sensors", "Controllers"]
    body = groups["Physics"].contents[0]
    assert getattr(body, "name", None) == "body_frd"  # instance tab = the sim.physics[...] key
    assert [v.name for v in body.contents] == ["position", "velocity"]  # quantity tabs = the fields
    assert [str(v.origin) for v in body.contents] == [
        "sim/vehicle/body/body_frd/position",
        "sim/vehicle/body/body_frd/velocity",
    ]
    assert getattr(groups["Physics"].contents[1], "name", None) == "rotor_1_joint"
    # scalar sensors and the camera feed are SIBLING instance tabs under Sensors
    assert [getattr(v, "name", None) for v in groups["Sensors"].contents] == [
        "imu (ImuSensor)",
        "fpvcam (RtxCameraSensor)",
    ]
    imu = groups["Sensors"].contents[0]
    assert [str(v.origin) for v in imu.contents] == [
        "sim/vehicle/sensors/imu/imu/time",
        "sim/vehicle/sensors/imu/imu/accel",
    ]
    px4 = groups["Controllers"].contents[0]
    assert (getattr(px4, "name", None), [str(v.origin) for v in px4.contents]) == (
        "px4",
        ["sim/vehicle/controllers/px4/controls/controls"],
    )


def test_settings_markdown_is_one_flat_dotted_table():
    """The Settings tab renders one Setting|Value table, and the Profile tab reuses the renderer with a
    "Property" header: every leaf keyed by its fully dotted
    config path; scalar lists inline comma-separated; empty sections stay visible.
    """
    from nexus_uav._src.logging.rerun_logging import _settings_markdown

    md = _settings_markdown(
        {
            "scenario": {"physics": {"dt": 0.004, "solver": "mujoco"}, "seed": 42},
            "example": {"goal_w": [3.0, 0.0, 2.0], "mods": [{"key": "esc", "value": 2}]},
            "sensors": {},
        }
    )
    lines = md.splitlines()
    assert lines[0] == "| Setting | Value |" and lines[1] == "|---|---|"
    assert _settings_markdown({"rtf": 1.2}, key_header="Property").startswith("| Property | Value |")  # Profile tab
    assert "| scenario.physics.dt | 0.004 |" in lines  # nesting rides the dotted path
    assert "| scenario.physics.solver | mujoco |" in lines
    assert "| scenario.seed | 42 |" in lines
    assert "| example.goal_w | 3.0, 0.0, 2.0 |" in lines  # scalar list inline, comma-separated
    assert "| example.mods | key: esc, value: 2 |" in lines  # list of mappings, entries inlined
    assert "| sensors | (empty) |" in lines  # empty section stays visible
    assert all(line.startswith("|") for line in lines)  # nothing outside the one table


def test_settings_and_rtf_land_in_recording(tmp_path):
    """``settings=`` logs the one static run-settings doc; ``log_rtf`` logs the live readout, both
    under the ``run/`` namespace the right column's views read.
    """
    rrd = str(tmp_path / "run_docs.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd, settings={"runtime": {"dt": 0.004}, "seed": 42})
    rl.set_time(0.5)
    rl.log_rtf(1.23)
    rl.log_profile({"control_steps": 100, "rtf": 1.2, "profile": {"tick_p50_ms": 0.04}})
    assert rl._has_profile  # the rebuilt blueprint now carries the Profile tab
    rl.close()
    paths = _rrd_entities(rrd)
    assert any("run/settings" in p for p in paths), paths
    assert any("run/rtf" in p for p in paths), paths
    assert any("run/profile" in p for p in paths), paths


def test_default_blueprint_with_fpv_accepted(tmp_path):
    """A recording built with the default blueprint, with its FPV column, comes out without error."""
    import pathlib

    rrd = str(tmp_path / "fpv_bp.rrd")
    RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd).close()  # default _blueprint now has FPV col
    assert pathlib.Path(rrd).exists()


def test_log_image_lands_in_recording(tmp_path):
    """``log_image`` writes the frame to its entity in the recording."""
    import numpy as np

    rrd = str(tmp_path / "img.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    rl.log_image(FPV_ENTITY, np.zeros((8, 8, 3), dtype=np.uint8))
    rl.close()
    assert f"/{FPV_ENTITY}" in _rrd_entities(rrd)


def test_log_image_fault_isolated_and_warns_once(tmp_path, monkeypatch):
    """A broken ``rr.log`` must *not* raise out of ``log_image``, which is output-only, and warns exactly
    once, since the encode worker is fault-isolated; this mirrors the scene ``log`` fault-isolation.
    """
    import numpy as np
    import rerun as rr

    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=str(tmp_path / "broken.rrd"))

    calls = {"n": 0}

    def boom(entity, *a, **k):
        # Only break the FPV image path; the event-log handler also routes via rr.log, to sim/logs, and
        # must keep working so close() doesn't trip on it.
        if entity == FPV_ENTITY:
            calls["n"] += 1
            raise RuntimeError("rr.log is broken")

    monkeypatch.setattr(rr, "log", boom)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rl.log_image(FPV_ENTITY, rgb)  # must not raise
    rl.log_image(FPV_ENTITY, rgb)  # must not raise
    rl.close()

    assert calls["n"] == 1  # the worker stops after the first failure: warn once, feed off
    assert rl._img_log_warned is True  # warned, and the flag latches it to once


def test_log_image_no_logger_side_throttle(tmp_path, monkeypatch):
    """The producing *sensor* owns the frame rate, by sim-time decimation; the Logger must log every frame
    handed to it, since a second, logger-side throttle halved the effective fps.
    """
    import numpy as np
    import rerun as rr

    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=str(tmp_path / "dec.rrd"))
    n = {"c": 0}

    def count(entity, *a, **k):
        if entity == FPV_ENTITY:  # ignore the event-log handler's own rr.log calls to sim/logs
            n["c"] += 1

    monkeypatch.setattr(rr, "log", count)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rl.log_image(FPV_ENTITY, rgb)
    rl.log_image(FPV_ENTITY, rgb)
    rl.close()  # drains the encode worker
    assert n["c"] == 2  # both frames logged: no logger-side throttle


class _FakeHistory:
    """Three rows of a body's history: a three-column quantity, a quaternion and a scalar one."""

    fields = (("position", 3), ("orientation", 4), ("q", 1))
    source = "NewtonPhysics"
    path = "vehicle/body/body_frd"
    dt = 0.004

    def __init__(self, rows: int = 3):
        self.rows = rows

    def arrays(self, start=0, stop=None):
        import numpy as np

        stop = self.rows if stop is None else min(stop, self.rows)
        t = np.arange(start, stop) * self.dt
        pos = np.stack([t * 10.0, np.zeros_like(t), np.ones_like(t)], axis=1).astype(np.float32)
        quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(t), 1))
        return {"t": t, "position": pos, "orientation": quat, "q": np.zeros(len(t), dtype=np.float32)}


def _timed_rows(rrd: str, entity: str) -> int:
    from rerun.experimental import RrdReader

    return sum(
        c.to_record_batch().num_rows for c in RrdReader(rrd).stream() if c.entity_path == entity and not c.is_static
    )


def test_write_lands_one_series_entity_per_declared_quantity(tmp_path, rrd_entities):
    """Every declared field of every history lands at ``sim/<key>/<field>``."""
    rrd = str(tmp_path / "series.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    rl.write_block({"vehicle/body/body_frd": _FakeHistory()}, 0)
    rl.close()

    paths = rrd_entities(rrd)
    series = {"/sim/vehicle/body/body_frd/position", "/sim/vehicle/body/body_frd/q"}
    assert series <= set(paths), paths


def test_write_appends_each_block_after_the_one_before(tmp_path):
    """Two writes of consecutive row ranges leave every row in the series, in order: a run's recording
    grows block by block.
    """
    rrd = str(tmp_path / "blocks.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    h = _FakeHistory(rows=7)
    rl.write_block({"vehicle/body/body_frd": h}, 0, 4)
    rl.write_block({"vehicle/body/body_frd": h}, 4)
    rl.close()

    assert _timed_rows(rrd, "/sim/vehicle/body/body_frd/q") == 7


def test_write_draws_the_flown_path_as_one_segment_per_row(tmp_path):
    """The flown path is the base body's own rows: one segment per row after the first, across blocks."""
    from nexus_uav._src.logging.rerun_logging import TRAJECTORY_ENTITY

    rrd = str(tmp_path / "trail.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    h = _FakeHistory(rows=7)
    rl._body_labels = ["body_frd"]  # the model's one body, as a Logger built on a model would know it
    rl.write_block({"vehicle/body/body_frd": h}, 0, 4)
    rl.write_block({"vehicle/body/body_frd": h}, 4)
    rl.close()

    assert _timed_rows(rrd, f"/{TRAJECTORY_ENTITY}") == 6


def test_the_origin_is_where_the_base_body_started(tmp_path):
    """Where the vehicle started is the base body's first recorded position, known once the first
    block went out, and the same after every later block: an autopilot's frame has its origin there.
    """
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=str(tmp_path / "origin.rrd"))
    rl._body_labels = ["body_frd"]
    assert rl.origin is None
    rl.write_block({"vehicle/body/body_frd": _FakeHistory(rows=7)}, 0, 4)
    rl.write_block({"vehicle/body/body_frd": _FakeHistory(rows=7)}, 4)
    rl.close()

    assert rl.origin == (0.0, 0.0, 1.0)


def test_write_poses_a_body_whose_label_is_a_full_path(tmp_path):
    """Two bodies of one leaf name keep their full model labels as keys, slashes included, as the
    fixture with a mast does: the base body's rows still pose it at `sim/vehicle/body` and draw the
    trail.
    """
    from nexus_uav._src.logging.rerun_logging import TRAJECTORY_ENTITY

    rrd = str(tmp_path / "mast.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    rl._body_labels = ["/vehicle/body", "/vehicle/Mast/body"]  # what leaf_keys gives two bodies named body
    rl.write_block(
        {"vehicle/body//vehicle/body": _FakeHistory(rows=5), "vehicle/body//vehicle/Mast/body": _FakeHistory(rows=5)}, 0
    )
    rl.close()

    assert (_timed_rows(rrd, "/sim/vehicle/body"), _timed_rows(rrd, f"/{TRAJECTORY_ENTITY}")) == (5, 4)


@pytest.mark.usefixtures("warp_cpu")
def test_the_scene_is_logged_once_and_the_body_rides_the_rows_written(tmp_path):
    """The Logger logs each shape batch's mesh once, at construction, through ``extract_scene``;
    base-body shapes ride ``BODY_FRAME`` statically while each write poses ``sim/vehicle/body``.
    """
    pytest.importorskip("pxr")
    import newton
    from pxr import Usd, UsdGeom, UsdPhysics
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging.rerun_logging import BODY_FRAME
    from nexus_uav._src.physics.vehicle import VehicleUsd

    usd = str(tmp_path / "mini.usda")
    stage = Usd.Stage.CreateNew(usd)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    body = UsdGeom.Cube.Define(stage, "/Vehicle/body")
    body.GetSizeAttr().Set(0.2)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.5)
    stage.GetRootLayer().Save()

    mb = newton.ModelBuilder()
    VehicleUsd({"usd_path": usd}).build(mb)
    model = mb.finalize()

    rrd = str(tmp_path / "scene.rrd")
    rl = RerunRecordingSink(model, serve=False, record_to_rrd=rrd)
    rl.write_block({"vehicle/body/body": _FakeHistory(rows=5)}, 0)
    rl.close()

    meshes = 0
    static_shape_poses = 0
    timed_shape_poses = 0
    shape_parent_frames: list[str] = []
    body_rows = 0
    for c in RrdReader(rrd).stream():
        batch = c.to_record_batch()
        if "Mesh3D:vertex_positions" in batch.schema.names:
            meshes += batch.num_rows
        if c.entity_path.startswith("/sim/model/shapes/"):
            if "InstancePoses3D:translations" in batch.schema.names:
                if c.is_static:
                    static_shape_poses += batch.num_rows
                else:
                    timed_shape_poses += batch.num_rows
            if "Transform3D:parent_frame" in batch.schema.names:
                for row in batch.column("Transform3D:parent_frame").to_pylist():
                    if row:
                        shape_parent_frames.extend(row)
        if c.entity_path == "/sim/vehicle/body" and "Transform3D:translation" in batch.schema.names:
            body_rows += batch.num_rows

    assert (meshes, static_shape_poses, timed_shape_poses, shape_parent_frames, body_rows) == (
        1,
        1,
        0,
        [BODY_FRAME],
        5,
    )


def test_scene_view_keeps_vehicle_visible_without_visible_static_shapes(tmp_path, warp_cpu, rrd_layout):
    """Verify a model with only hidden static shapes doesn't exclude the vehicle at ``shape_0``."""
    import newton

    from nexus_uav._src.logging import RerunRecordingSink

    mb = newton.ModelBuilder()
    mb.add_shape_box(-1, hx=10.0, hy=10.0, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False))
    mb.add_shape_box(mb.add_body(), hx=0.2, hy=0.2, hz=0.1)

    rrd = str(tmp_path / "no_static.rrd")
    rl = RerunRecordingSink(mb.finalize(), serve=False, record_to_rrd=rrd)
    rl.on_start(settings={"mode": "test"})
    rl.log_profile({"steps": 1, "rtf": 1.0})
    rl.close()

    layout = rrd_layout(rrd)
    assert layout.view("Scene")["eye"] == "/sim/model/shapes/shape_0"
    assert "/sim/model/shapes/shape_0" not in layout.hidden("Scene")
    assert layout.shows("Scene", "/sim/model/shapes/shape_0")


def test_log_state_records_selected_visible_worlds_without_viewer(tmp_path, warp_cpu, rrd_layout):
    """``RerunRecordingSink(visible_worlds=...)`` tracks selected worlds in blueprint, ``log_state``, and ``write_block``."""
    import newton
    import numpy as np
    import warp as wp
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging import RerunRecordingSink

    vb = newton.ModelBuilder()
    vb.add_shape_box(vb.add_body(label="/drone/body"), hx=0.2, hy=0.2, hz=0.1)
    mb = newton.ModelBuilder()
    mb.replicate(vb, 4, spacing=(2.0, 0.0, 0.0))
    model = mb.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    init_body_q = state.body_q.numpy().copy()

    rrd = str(tmp_path / "swarm.rrd")
    rl = RerunRecordingSink(model, serve=False, record_to_rrd=rrd, visible_worlds=[1, 3])
    rl.log_state(0.0, state)
    moved = init_body_q.copy()
    moved[1, :3] += np.array([0.0, 0.5, 1.0], dtype=np.float32)
    moved[3, :3] += np.array([0.0, -0.5, 2.0], dtype=np.float32)
    state.body_q = wp.array(moved, dtype=wp.transform, device=state.body_q.device)
    rl.log_state(0.02, state)
    rl.close()

    layout = rrd_layout(rrd)
    assert layout.view("Scene")["eye"] == "/sim/model/shapes/shape_0"
    assert layout.shows("Scene", "/sim/model/shapes/shape_0")

    state_translations = []
    for c in RrdReader(rrd).stream():
        batch = c.to_record_batch()
        if c.entity_path == "/sim/model/shapes/shape_0" and "InstancePoses3D:translations" in batch.schema.names:
            for row in batch.column("InstancePoses3D:translations").to_pylist():
                if row:
                    state_translations.append(row)
    assert len(state_translations) == 2
    np.testing.assert_allclose(state_translations[0], [init_body_q[1, :3], init_body_q[3, :3]], atol=1e-5)
    np.testing.assert_allclose(state_translations[1], [moved[1, :3], moved[3, :3]], atol=1e-5)

    # write_block with explicit visible_worlds=[1, 3] reads the batched history once, poses worlds 1 and 3
    # in InstancePoses3D, and aligns scalars, base Transform3D, and debug axes on primary world 1.
    class _MultiWorldHistory:
        fields = (("position", 3), ("orientation", 4))
        row = "body/body"
        path = "vehicle"
        source = None
        num_envs = 4

        def __init__(self):
            self.calls = 0

        def arrays(self, start=0, stop=None, *, env=None):
            self.calls += 1
            pos_all = np.stack(
                [
                    np.array([[10.0 * e, 1.0, 2.0], [10.0 * e + 0.5, 1.0, 2.0]], dtype=np.float32)
                    for e in range(self.num_envs)
                ],
                axis=1,
            )
            quat_all = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (2, self.num_envs, 4)).copy()
            t_arr = np.array([0.0, 0.02], dtype=np.float64)
            if env is not None:
                return {"t": t_arr, "position": pos_all[:, env], "orientation": quat_all[:, env]}
            return {"t": t_arr, "position": pos_all, "orientation": quat_all}

    hist = _MultiWorldHistory()
    block_rrd = str(tmp_path / "swarm_block.rrd")
    rl_block = RerunRecordingSink(model, serve=False, record_to_rrd=block_rrd, visible_worlds=[1, 3])
    rl_block.write_block({"vehicle/body/body": hist}, 0)
    rl_block.close()
    assert hist.calls == 1

    block_translations = []
    scalar_positions = []
    base_translations = []
    for c in RrdReader(block_rrd).stream():
        batch = c.to_record_batch()
        if c.entity_path == "/sim/model/shapes/shape_0" and "InstancePoses3D:translations" in batch.schema.names:
            for row in batch.column("InstancePoses3D:translations").to_pylist():
                if row:
                    block_translations.append(row)
        if c.entity_path == "/sim/vehicle/body/body/position" and "Scalars:scalars" in batch.schema.names:
            scalar_positions.extend(batch.column("Scalars:scalars").to_pylist())
        if c.entity_path == "/sim/vehicle/body" and "Transform3D:translation" in batch.schema.names:
            base_translations.extend(batch.column("Transform3D:translation").to_pylist())
    assert len(block_translations) == 2
    np.testing.assert_allclose(block_translations[0], [[10.0, 1.0, 2.0], [30.0, 1.0, 2.0]], atol=1e-5)
    np.testing.assert_allclose(block_translations[1], [[10.5, 1.0, 2.0], [30.5, 1.0, 2.0]], atol=1e-5)
    np.testing.assert_allclose(scalar_positions[0], [10.0, 1.0, 2.0], atol=1e-5)
    np.testing.assert_allclose(base_translations[0], [[10.0, 1.0, 2.0]], atol=1e-5)


def test_visible_worlds_filters_unmappable_global_dynamic_bodies(tmp_path, warp_cpu):
    """``RerunRecordingSink(visible_worlds=...)`` drops dynamic bodies in global world -1 and keeps static ones."""
    import newton
    import numpy as np
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging import RerunRecordingSink

    vb = newton.ModelBuilder()
    vb.add_shape_box(vb.add_body(label="/drone/body"), hx=0.2, hy=0.2, hz=0.1)
    mb = newton.ModelBuilder()
    mb.add_shape_box(-1, hx=10.0, hy=10.0, hz=0.1)  # static global ground stays
    mb.add_shape_box(mb.add_body(label="/global/shared_box"), hx=0.2, hy=0.2, hz=0.1)  # same geo as drone
    mb.add_shape_sphere(mb.add_body(label="/global/orphan_ball"), radius=0.3)  # distinct dynamic world -1 mesh
    mb.replicate(vb, 2, spacing=(2.0, 0.0, 0.0))
    model = mb.finalize()

    class _TwoWorldHistory:
        fields = (("position", 3), ("orientation", 4))
        row = "body/body"
        path = "vehicle"
        source = None
        num_envs = 2

        def arrays(self, start=0, stop=None, *, env=None):
            pos_all = np.array([[[1.0, 2.0, 3.0], [10.0, 1.0, 2.0]]], dtype=np.float32)
            quat_all = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (1, 2, 4)).copy()
            t_arr = np.array([0.0], dtype=np.float64)
            if env is not None:
                return {"t": t_arr, "position": pos_all[:, env], "orientation": quat_all[:, env]}
            return {"t": t_arr, "position": pos_all, "orientation": quat_all}

    rrd = str(tmp_path / "global_prop.rrd")
    rl = RerunRecordingSink(model, serve=False, record_to_rrd=rrd, visible_worlds=[1])
    rl.write_block({"vehicle/body/body": _TwoWorldHistory()}, 0)
    rl.close()

    mesh_entities = set()
    dynamic_poses: dict[str, list] = {}
    for c in RrdReader(rrd).stream():
        batch = c.to_record_batch()
        if c.entity_path.startswith("/sim/model/shapes/"):
            if "Mesh3D:vertex_positions" in batch.schema.names:
                mesh_entities.add(c.entity_path)
            if not c.is_static and "InstancePoses3D:translations" in batch.schema.names:
                for row in batch.column("InstancePoses3D:translations").to_pylist():
                    if row:
                        dynamic_poses.setdefault(c.entity_path, []).append(row)

    # Only static ground (shape_0) and world-1 drone box (shape_1) remain; the sink drops the global sphere.
    assert mesh_entities == {"/sim/model/shapes/shape_0", "/sim/model/shapes/shape_1"}
    assert list(dynamic_poses) == ["/sim/model/shapes/shape_1"]
    assert len(dynamic_poses["/sim/model/shapes/shape_1"]) == 1
    np.testing.assert_allclose(dynamic_poses["/sim/model/shapes/shape_1"][0], [[10.0, 1.0, 2.0]], atol=1e-5)


def test_scene_eye_tracks_base_body_color_sub_entity(tmp_path, warp_cpu, rrd_layout):
    """When a dynamic batch splits by color, the Scene eye tracks the color sub-entity holding ``base``."""
    import newton

    from nexus_uav._src.logging import RerunRecordingSink

    mb = newton.ModelBuilder()
    b0 = mb.add_body(label="/other")
    b1 = mb.add_body(label="/base")
    mb.add_shape_box(b0, hx=0.2, hy=0.2, hz=0.1, color=(0.9, 0.1, 0.1))
    mb.add_shape_box(b1, hx=0.2, hy=0.2, hz=0.1, color=(0.1, 0.2, 0.9))

    rrd = str(tmp_path / "split_eye.rrd")
    RerunRecordingSink(mb.finalize(), serve=False, record_to_rrd=rrd, base=1).close()

    layout = rrd_layout(rrd)
    assert layout.view("Scene")["eye"] == "/sim/model/shapes/shape_0/color_1"


def test_device_output_camera_logs_pinhole_without_registering_empty_2d_feed_tab(tmp_path):
    """Cameras with ``image_feed=False`` log their 3D pinhole frustum without creating a ``Spatial2DView`` tab."""
    import numpy as np
    import rerun.blueprint as rrb

    class _CamTimeHistory:
        fields, source, path = (("camera_time", 1),), "WarpCameraSensor", "vehicle/sensors/fpvcam"

        def arrays(self, start=0, stop=None):
            t = np.array([0.0, 0.04], dtype=np.float64)
            return {"t": t, "camera_time": t}

    base = {
        "kind": "cameras",
        "source": "WarpCameraSensor",
        "width": 64,
        "height": 48,
        "focal_length_mm": 12.0,
        "h_aperture_mm": 36.0,
        "v_aperture_mm": None,
        "defer_frustum": False,
    }
    rrd = str(tmp_path / "device_cam.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    rl.on_start(
        sensors=[
            {**base, "path": "vehicle/sensors/fpvcam", "name": "fpvcam", "image_feed": False},
            {**base, "path": "vehicle/sensors/hostcam", "name": "hostcam", "image_feed": True},
        ]
    )
    assert "sim/vehicle/sensors/fpvcam" not in rl._cameras
    assert rl._cameras == {"sim/vehicle/sensors/hostcam": "WarpCameraSensor"}
    rl.write_block({"vehicle/sensors/fpvcam/camera_time": _CamTimeHistory()}, 0)
    _top, bottom = rl._blueprint.root_container.contents
    sensors_tab = next(g for g in bottom.contents if getattr(g, "name", None) == "Sensors")
    views = {getattr(v, "name", None): v for v in sensors_tab.contents}
    assert isinstance(views["fpvcam (WarpCameraSensor)"], rrb.Tabs)
    assert [v.name for v in views["fpvcam (WarpCameraSensor)"].contents] == ["camera_time"]
    assert isinstance(views["hostcam (WarpCameraSensor)"], rrb.Spatial2DView)
    rl.close()
    assert "/sim/vehicle/sensors/fpvcam" in _rrd_entities(rrd)


def test_base_shapes_ride_body_frame_and_dynamic_poses_stay_atomic_and_exact(tmp_path, warp_cpu):
    """Base shapes ride ``BODY_FRAME`` statically while non-base shapes keep exact world poses and debug axes compose cleanly."""
    import newton
    import numpy as np
    import warp as wp
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging.rerun_logging import BODY_FRAME, _quat_mul, _quat_rotate

    mb = newton.ModelBuilder()
    base = mb.add_body(label="/rig/base")
    limb = mb.add_body(label="/rig/limb")
    still = mb.add_body(label="/rig/still")
    mb.add_shape_box(base, hx=0.2, hy=0.2, hz=0.05)
    mb.add_shape_cylinder(limb, radius=0.05, half_height=0.02)
    mb.add_shape_sphere(still, radius=0.04)
    model = mb.finalize()

    class _ArrayHistory:
        fields = (("position", 3), ("orientation", 4))
        source = "NewtonPhysics"

        def __init__(self, path: str, t: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> None:
            self.path = path
            self._t, self._pos, self._quat = t, pos, quat

        def arrays(self, start=0, stop=None):
            sl = slice(start, stop)
            return {"t": self._t[sl], "position": self._pos[sl], "orientation": self._quat[sl]}

    # 12 ticks split into 3 blocks of 4 ticks:
    # - base flies near x=150 m (large world offset) and yaws continuously
    # - limb spins at fixed offset from base, keeping atomic (translation, quaternion) on every tick
    # - still is an independent body near the world origin (0, -0.2, 1.0) that shifts 5e-6 m in block 3.
    #   Keeping non-base shapes in world frame preserves that 5e-6 m step without float32 cancellation
    #   against base's x=150 m coordinate.
    n = 12
    t = np.arange(n, dtype=np.float64) * 0.004
    yaw = np.linspace(0.0, 0.4, n)
    base_q = np.column_stack([np.zeros(n), np.zeros(n), np.sin(yaw / 2), np.cos(yaw / 2)]).astype(np.float32)
    base_p = np.column_stack([np.full(n, 150.0) + t * 2.0, np.sin(t), np.ones(n)]).astype(np.float32)

    rel_limb_p = np.tile(np.array([0.3, 0.0, 0.0], dtype=np.float32), (n, 1))
    rel_limb_p[8:, 1] = np.linspace(0.05, 0.2, 4, dtype=np.float32)
    spin = t * 20.0
    rel_limb_q = np.column_stack([np.zeros(n), np.zeros(n), np.sin(spin / 2), np.cos(spin / 2)]).astype(np.float32)
    limb_p = (base_p + _quat_rotate(base_q.astype(np.float64), rel_limb_p.astype(np.float64))).astype(np.float32)
    limb_q = _quat_mul(base_q.astype(np.float64), rel_limb_q.astype(np.float64)).astype(np.float32)

    still_p = np.tile(np.array([0.0, -0.2, 1.0], dtype=np.float32), (n, 1))
    still_p[8:, 0] = np.float32(5e-6)
    still_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1))

    histories = {
        "vehicle/body/base": _ArrayHistory("vehicle/body/base", t, base_p, base_q),
        "vehicle/body/limb": _ArrayHistory("vehicle/body/limb", t, limb_p, limb_q),
        "vehicle/body/still": _ArrayHistory("vehicle/body/still", t, still_p, still_q),
    }

    rrd = str(tmp_path / "articulated.rrd")
    rl = RerunRecordingSink(model, serve=False, record_to_rrd=rrd)
    rl.write_block(histories, 0, 4)
    rl.write_block(histories, 4, 8)
    rl.write_block(histories, 8, 12)
    rl.close()

    timed_rows: dict[str, int] = {}
    parent_frames: dict[str, list[str]] = {}
    limb_poses: dict[int, tuple[list, list]] = {}
    still_poses: dict[int, tuple[list, list]] = {}
    for c in RrdReader(rrd).stream():
        batch = c.to_record_batch()
        ent = c.entity_path
        if "Transform3D:parent_frame" in batch.schema.names:
            for row in batch.column("Transform3D:parent_frame").to_pylist():
                if row:
                    parent_frames.setdefault(ent, []).extend(row)
        if c.is_static or not ent.startswith("/sim/model/shapes/"):
            continue
        has_tr = "InstancePoses3D:translations" in batch.schema.names
        has_qu = "InstancePoses3D:quaternions" in batch.schema.names
        # Rerun resets InstancePoses3D per row, so every timed pose chunk must carry both components.
        assert has_tr and has_qu, (ent, batch.schema.names)
        timed_rows[ent] = timed_rows.get(ent, 0) + batch.num_rows
        ts = batch.column("time").cast("int64").to_pylist()
        trs = batch.column("InstancePoses3D:translations").to_pylist()
        qus = batch.column("InstancePoses3D:quaternions").to_pylist()
        if ent == "/sim/model/shapes/shape_1":
            for ns, tr_v, qu_v in zip(ts, trs, qus, strict=True):
                limb_poses[ns] = (tr_v, qu_v)
        elif ent == "/sim/model/shapes/shape_2":
            for ns, tr_v, qu_v in zip(ts, trs, qus, strict=True):
                still_poses[ns] = (tr_v, qu_v)

    # Only the base-body shape rides BODY_FRAME statically (0 timed rows); non-base shapes stay in world frame.
    assert parent_frames == {"/sim/model/shapes/shape_0": [BODY_FRAME]}
    assert timed_rows == {"/sim/model/shapes/shape_1": 12, "/sim/model/shapes/shape_2": 12}

    for k in range(n):
        ns = round(t[k] * 1e9)
        tr_v, qu_v = limb_poses[ns]
        np.testing.assert_allclose(tr_v[0], limb_p[k], atol=1e-5)
        assert abs(float(np.dot(qu_v[0], limb_q[k]))) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(still_poses[0][0][0], [0.0, -0.2, 1.0], atol=1e-6)
    np.testing.assert_allclose(still_poses[round(t[8] * 1e9)][0][0], [5e-6, -0.2, 1.0], atol=1e-7)

    # Debug mode emits atomic (translation, quaternion) Transform3D rows under sim/vehicle/body/<label>
    # that compose with base to exact world poses.
    near_base_p = np.column_stack([np.zeros(n), np.zeros(n), np.ones(n)]).astype(np.float32)
    near_base_p[8:, 0] = np.linspace(0.1, 0.4, 4, dtype=np.float32)
    near_yaw = np.concatenate([np.zeros(8), np.linspace(0.1, 0.4, 4)])
    near_base_q = np.column_stack([np.zeros(n), np.zeros(n), np.sin(near_yaw / 2), np.cos(near_yaw / 2)]).astype(
        np.float32
    )
    dbg_limb_p = (near_base_p + _quat_rotate(near_base_q.astype(np.float64), rel_limb_p.astype(np.float64))).astype(
        np.float32
    )
    dbg_limb_q = _quat_mul(near_base_q.astype(np.float64), rel_limb_q.astype(np.float64)).astype(np.float32)
    dbg_rel_still_p = np.tile(np.array([0.0, -0.2, 0.0], dtype=np.float32), (n, 1))
    dbg_rel_still_p[8:, 0] = np.float32(5e-6)
    dbg_still_p = (
        near_base_p + _quat_rotate(near_base_q.astype(np.float64), dbg_rel_still_p.astype(np.float64))
    ).astype(np.float32)
    dbg_still_q = near_base_q.copy()
    dbg_histories = {
        "vehicle/body/base": _ArrayHistory("vehicle/body/base", t, near_base_p, near_base_q),
        "vehicle/body/limb": _ArrayHistory("vehicle/body/limb", t, dbg_limb_p, dbg_limb_q),
        "vehicle/body/still": _ArrayHistory("vehicle/body/still", t, dbg_still_p, dbg_still_q),
    }

    rrd_dbg = str(tmp_path / "articulated_debug.rrd")
    rl_dbg = RerunRecordingSink(model, serve=False, record_to_rrd=rrd_dbg, debug=True)
    rl_dbg.write_block(dbg_histories, 0, 4)
    rl_dbg.write_block(dbg_histories, 4, 8)
    rl_dbg.write_block(dbg_histories, 8, 12)
    rl_dbg.close()
    dbg_poses: dict[str, dict[int, tuple[list, list]]] = {}
    for c in RrdReader(rrd_dbg).stream():
        if c.is_static or not c.entity_path.startswith("/sim/vehicle/body/"):
            continue
        batch = c.to_record_batch()
        if "Transform3D:translation" in batch.schema.names or "Transform3D:quaternion" in batch.schema.names:
            assert "Transform3D:translation" in batch.schema.names and "Transform3D:quaternion" in batch.schema.names
            ent_map = dbg_poses.setdefault(c.entity_path, {})
            for ns, tr_v, qu_v in zip(
                batch.column("time").cast("int64").to_pylist(),
                batch.column("Transform3D:translation").to_pylist(),
                batch.column("Transform3D:quaternion").to_pylist(),
                strict=True,
            ):
                ent_map[ns] = (tr_v[0], qu_v[0])
    assert {k: len(v) for k, v in dbg_poses.items()} == {"/sim/vehicle/body/limb": 12, "/sim/vehicle/body/still": 12}
    for k in range(n):
        ns = round(t[k] * 1e9)
        l_tr, l_qu = dbg_poses["/sim/vehicle/body/limb"][ns]
        got_p = near_base_p[k] + _quat_rotate(near_base_q[k : k + 1].astype(np.float64), np.asarray([l_tr]))[0]
        got_q = _quat_mul(near_base_q[k : k + 1].astype(np.float64), np.asarray([l_qu]))[0]
        np.testing.assert_allclose(got_p, dbg_limb_p[k], atol=1e-5)
        assert abs(float(np.dot(got_q, dbg_limb_q[k]))) == pytest.approx(1.0, abs=1e-5)
    still_tr_t8, still_qu_t8 = dbg_poses["/sim/vehicle/body/still"][round(t[8] * 1e9)]
    got_still_p = near_base_p[8] + _quat_rotate(near_base_q[8:9].astype(np.float64), np.asarray([still_tr_t8]))[0]
    got_still_q = _quat_mul(near_base_q[8:9].astype(np.float64), np.asarray([still_qu_t8]))[0]
    np.testing.assert_allclose(got_still_p, dbg_still_p[8], atol=1e-6)
    assert abs(float(np.dot(got_still_q, dbg_still_q[8]))) == pytest.approx(1.0, abs=1e-5)

    # Mixed-body, mixed-color batch: matching boxes on base=0 (red) and limb=1 (blue) split into
    # shape_0 and child shape_0/color_1. Group 0 must not attach BODY_FRAME, or color_1 would inherit
    # BODY_FRAME and double-apply the base pose onto its world-space poses. Meanwhile an all-base
    # two-color batch (spheres on base=0) still rides BODY_FRAME statically with zero timed rows.
    mb_col = newton.ModelBuilder()
    cb0 = mb_col.add_body(label="/rig/base")
    cb1 = mb_col.add_body(label="/rig/limb")
    mb_col.add_shape_box(cb0, hx=0.2, hy=0.2, hz=0.1, color=(0.9, 0.1, 0.1))
    mb_col.add_shape_box(cb1, hx=0.2, hy=0.2, hz=0.1, color=(0.1, 0.2, 0.9))
    mb_col.add_shape_sphere(cb0, radius=0.05, color=(0.1, 0.9, 0.1))
    mb_col.add_shape_sphere(cb0, radius=0.05, color=(0.9, 0.9, 0.1))
    col_model = mb_col.finalize()

    id_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (2, 1))
    t_c = np.array([0.0, 0.004], dtype=np.float64)
    bp_c = np.array([[10.0, 0.0, 1.0], [11.0, 0.0, 1.0]], dtype=np.float32)
    lp_c = np.array([[20.0, 0.0, 1.0], [22.0, 0.0, 1.0]], dtype=np.float32)
    col_rrd = str(tmp_path / "mixed_color.rrd")
    rl_col = RerunRecordingSink(col_model, serve=False, record_to_rrd=col_rrd)
    rl_col.write_block(
        {
            "vehicle/body/base": _ArrayHistory("vehicle/body/base", t_c, bp_c, id_q),
            "vehicle/body/limb": _ArrayHistory("vehicle/body/limb", t_c, lp_c, id_q),
        },
        0,
        2,
    )
    col_state = col_model.state()
    col_state.body_q = wp.array(
        np.array([[12.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [25.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        dtype=wp.transform,
        device=col_state.body_q.device,
    )
    rl_col.log_state(0.008, col_state)
    rl_col.close()

    col_parents: dict[str, list[str]] = {}
    col_timed: dict[str, dict[int, list]] = {}
    for c in RrdReader(col_rrd).stream():
        batch = c.to_record_batch()
        ent = c.entity_path
        if "Transform3D:parent_frame" in batch.schema.names:
            for row in batch.column("Transform3D:parent_frame").to_pylist():
                if row:
                    col_parents.setdefault(ent, []).extend(row)
        if (
            not c.is_static
            and ent.startswith("/sim/model/shapes/")
            and "InstancePoses3D:translations" in batch.schema.names
        ):
            for ns, tr_v in zip(
                batch.column("time").cast("int64").to_pylist(),
                batch.column("InstancePoses3D:translations").to_pylist(),
                strict=True,
            ):
                col_timed.setdefault(ent, {})[ns] = tr_v
    assert col_parents == {
        "/sim/model/shapes/shape_1": [BODY_FRAME],
        "/sim/model/shapes/shape_1/color_1": [BODY_FRAME],
    }
    assert sorted(col_timed) == ["/sim/model/shapes/shape_0", "/sim/model/shapes/shape_0/color_1"]
    np.testing.assert_allclose(col_timed["/sim/model/shapes/shape_0"][0], [[10.0, 0.0, 1.0]], atol=1e-5)
    np.testing.assert_allclose(col_timed["/sim/model/shapes/shape_0/color_1"][0], [[20.0, 0.0, 1.0]], atol=1e-5)
    np.testing.assert_allclose(col_timed["/sim/model/shapes/shape_0"][8_000_000], [[12.0, 0.0, 1.0]], atol=1e-5)
    np.testing.assert_allclose(col_timed["/sim/model/shapes/shape_0/color_1"][8_000_000], [[25.0, 0.0, 1.0]], atol=1e-5)


def test_trail_logs_static_color_preserves_single_row_blocks_and_exact_nanosecond_steps(tmp_path):
    """Trajectory color logs once statically, 1-row blocks keep the trail, and timestamps have exact ns spacing."""
    import numpy as np
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging.rerun_logging import TRAJECTORY_ENTITY

    rrd = str(tmp_path / "trail_exact.rrd")
    rl = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd)
    rl._body_labels = ["body_frd"]
    rl.write_block({"vehicle/body/body_frd": _FakeHistory(rows=100)}, 0)
    rl.close()

    static_colors = 0
    timed_colors = 0
    timed_strips = 0
    time_ns: list[int] = []
    for c in RrdReader(rrd).stream():
        batch = c.to_record_batch()
        if c.entity_path == f"/{TRAJECTORY_ENTITY}":
            if "LineStrips3D:colors" in batch.schema.names:
                if c.is_static:
                    static_colors += batch.num_rows
                else:
                    timed_colors += batch.num_rows
            if not c.is_static and "LineStrips3D:strips" in batch.schema.names:
                timed_strips += batch.num_rows
        if c.entity_path == "/sim/vehicle/body/body_frd/q" and not c.is_static:
            time_ns.extend(batch.column("time").cast("int64").to_pylist())

    assert (static_colors, timed_colors, timed_strips) == (1, 0, 99)
    assert np.unique(np.diff(np.asarray(time_ns, dtype=np.int64))).tolist() == [4_000_000]

    # Single-row blocks (for example, Recorder(staging=1)) must keep the first point so segments start at row 1.
    rrd_one = str(tmp_path / "trail_single.rrd")
    rl_one = RerunRecordingSink(model=None, serve=False, record_to_rrd=rrd_one)
    rl_one._body_labels = ["body_frd"]
    h = _FakeHistory(rows=3)
    rl_one.write_block({"vehicle/body/body_frd": h}, 0, 1)
    rl_one.write_block({"vehicle/body/body_frd": h}, 1, 2)
    rl_one.write_block({"vehicle/body/body_frd": h}, 2, 3)
    rl_one.close()
    assert rl_one.origin == (0.0, 0.0, 1.0)
    assert _timed_rows(rrd_one, f"/{TRAJECTORY_ENTITY}") == 2


@pytest.mark.usefixtures("warp_cpu")
def test_recording_bytes_per_second_stays_bounded_with_zero_dropped_rows(tmp_path):
    """An airborne 250 Hz quadrotor flight stays under ``RECORDING_BYTES_PER_SECOND_BOUND`` with zero dropped rows.

    Flies a hermetic multi-shape quadrotor with six base-body shape batches, four visible
    spinning rotor discs, and four analytic sensors (Inertial Measurement Unit (IMU), magnetometer,
    barometer, Global Positioning System (GPS); no camera/lidar image streams or peer ULogs) across
    two full 4096-row staging drains (32.768 s). Verifies sustained airborne motion during the
    measured second block, exact entity and timestamp completeness on every Recorder series, atomic
    pose chunks on non-base shapes, ``rerun rrd verify``, and actual on-disk ``.rrd`` growth per
    simulated second across flushed steady-state blocks.
    """
    pytest.importorskip("pxr")
    import os
    import subprocess
    import sys

    import numpy as np
    import warp as wp
    from rerun.chunk import RrdReader

    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.logging.rerun_logging import RECORDING_BYTES_PER_SECOND_BOUND, TRAJECTORY_ENTITY
    from tests.usd import sensor_vehicle as sv

    class _AirborneController(Component):
        name = "fly"

        def __init__(self, **_kwargs) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))
            self.cmd = np.full((1, 4), 0.77, dtype=np.float32)

        def _act(self, _tick) -> None:
            self.controls.write(self.cmd)

        def stages(self) -> list[Stage]:
            return [Stage("act", "host", self._act, writes=(self.controls,))]

    def _update_flight_cmd(ctrl: _AirborneController, bq: np.ndarray, bqd: np.ndarray, t_s: float) -> None:
        pos = bq[:3].astype(np.float64)
        qx, qy, qz, qw = bq[3:7].astype(np.float64)
        rot = np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=np.float64,
        )
        vel = bqd[:3].astype(np.float64)
        w_b = rot.T @ bqd[3:6].astype(np.float64)
        b_up = -rot[:, 2]  # Forward Right Down (FRD) body: thrust points along -z_body
        z_ref = 3.0 + 1.0 * np.sin(0.5 * t_s)
        x_ref = 2.5 * np.sin(0.35 * t_s)
        y_ref = 2.5 * (1.0 - np.cos(0.35 * t_s))
        ax = np.clip(0.8 * (x_ref - pos[0]) - 1.2 * vel[0], -2.5, 2.5)
        ay = np.clip(0.8 * (y_ref - pos[1]) - 1.2 * vel[1], -2.5, 2.5)
        az = 9.81 + np.clip(1.6 * (z_ref - pos[2]) - 1.8 * vel[2], -4.0, 5.0)
        z_des = np.array([ax, ay, az])
        z_des = z_des / np.linalg.norm(z_des)
        e_b = rot.T @ np.cross(b_up, z_des)
        yaw_err = float(np.arctan2(rot[1, 0], rot[0, 0]))
        u_thr = 0.77 * np.sqrt(max(az / 9.81, 0.1)) / max(float(b_up[2]), 0.5)
        u_roll = 0.35 * e_b[0] - 0.10 * w_b[0]
        u_pitch = 0.35 * e_b[1] - 0.10 * w_b[1]
        u_yaw = -0.15 * yaw_err - 0.05 * w_b[2]
        mix = np.array(
            [
                u_thr - u_roll + u_pitch - u_yaw,
                u_thr - u_roll - u_pitch + u_yaw,
                u_thr + u_roll - u_pitch - u_yaw,
                u_thr + u_roll + u_pitch + u_yaw,
            ],
            dtype=np.float32,
        )
        ctrl.cmd = np.clip(mix, 0.05, 0.99)[None, :]

    controllers: list[_AirborneController] = []

    class _TrackedController(_AirborneController):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            controllers.append(self)

    # Realistic multi-part airframe (six base-body shape batches with frame, arms, motor pods, fins,
    # battery, and landing legs matching real quadrotors) plus four spinning rotor discs and sensors.
    arm_xy = ((0.2, 0.2), (-0.2, 0.2), (-0.2, -0.2), (0.2, -0.2))
    body_prims = "\n".join(
        [
            'def Cube "frame"\n{\n    double size = 0.25\n}',
            *(
                f'def Cube "arm_{i}"\n{{\n    double size = 0.04\n    double3 xformOp:translate = ({x * 0.5}, {y * 0.5}, 0)\n    uniform token[] xformOpOrder = ["xformOp:translate"]\n}}'
                for i, (x, y) in enumerate(arm_xy, 1)
            ),
            *(
                f'def Capsule "leg_{i}"\n{{\n    double radius = 0.015\n    double height = 0.2\n    double3 xformOp:translate = ({x}, {y}, -0.1)\n    uniform token[] xformOpOrder = ["xformOp:translate"]\n}}'
                for i, (x, y) in enumerate(arm_xy, 1)
            ),
            *(
                f'def Sphere "pod_{i}"\n{{\n    double radius = 0.035\n    double3 xformOp:translate = ({x}, {y}, 0.02)\n    uniform token[] xformOpOrder = ["xformOp:translate"]\n}}'
                for i, (x, y) in enumerate(arm_xy, 1)
            ),
            *(
                f'def Cone "fin_{i}"\n{{\n    double radius = 0.02\n    double height = 0.05\n    double3 xformOp:translate = ({x}, {y}, -0.02)\n    uniform token[] xformOpOrder = ["xformOp:translate"]\n}}'
                for i, (x, y) in enumerate(arm_xy, 1)
            ),
            'def Cylinder "battery"\n{\n    double radius = 0.05\n    double height = 0.14\n    double3 xformOp:translate = (0, 0, -0.06)\n    uniform token[] xformOpOrder = ["xformOp:translate"]\n}',
            *(
                f'over "rotor_{i}"\n{{\n    def Cylinder "prop"\n    {{\n        double radius = 0.12\n        double height = 0.01\n    }}\n}}'
                for i in (1, 2, 3, 4)
            ),
            sv.prim("imu", "NexusImuAPI"),
            sv.prim("mag", "NexusMagAPI"),
            sv.prim("baro", "NexusBaroAPI"),
            sv.prim("gps", "NexusGpsAPI"),
        ]
    )
    vehicle_path = sv.vehicle(tmp_path, body_prims)
    block_ticks = 4096
    ticks = 2 * block_ticks
    flushed_sizes: dict[int, int] = {}
    with nx.Sim(
        vehicle_path,
        scene=sv.SCENE,
        device="cpu",
        registry=sv.components(NexusPx4API_1=_TrackedController),
        log=True,
        run_dir=tmp_path / "run",
    ) as sim:
        rrd = str(sim.artifacts()["rrd"])
        ctrl = controllers[0]
        for step in range(ticks):
            st = sim._orch.physics.state0
            _update_flight_cmd(ctrl, st.body_q.numpy()[0], st.body_qd.numpy()[0], step * 0.004)
            assert sim.step()
            if step in (block_ticks - 1, ticks - 1):
                sim._orch.sink._writes.join()
                flushed_sizes[step] = os.path.getsize(rrd)
        expected_scalar_entities = {
            f"/sim/{key}/{field}"
            for key, hist in sim._orch.recorder.histories.items()
            for field, _ in getattr(hist, "fields", ())
        }
        body_pos = sim[f"vehicle/body/{sim.base_body}"].history()["position"]

    # Confirm sustained airborne motion during the measured second block itself (not just block 1).
    measured_pos = body_pos[block_ticks:]
    assert float(measured_pos[:, 2].min() - body_pos[0, 2]) > 0.5
    assert float(measured_pos[:, 2].max() - measured_pos[:, 2].min()) > 0.5
    assert float(np.linalg.norm(measured_pos[-1, :2] - measured_pos[0, :2])) > 0.5

    verify = subprocess.run(
        [sys.executable, "-m", "rerun", "rrd", "verify", rrd], check=False, capture_output=True, text=True
    )
    assert verify.returncode == 0, verify.stderr

    expected_times = [round(k * 0.004 * 1e9) for k in range(ticks + 1)]
    scalar_times: dict[str, list[int]] = {}
    body_pose_times: list[int] = []
    trail_times: list[int] = []
    timed_shape_entities: set[str] = set()
    for c in RrdReader(rrd).stream():
        if c.is_static:
            continue
        batch = c.to_record_batch()
        ts = batch.column("time").cast("int64").to_pylist() if "time" in batch.schema.names else []
        if "Scalars:scalars" in batch.schema.names:
            scalar_times.setdefault(c.entity_path, []).extend(ts)
        if c.entity_path == "/sim/vehicle/body" and "Transform3D:translation" in batch.schema.names:
            body_pose_times.extend(ts)
        if c.entity_path == f"/{TRAJECTORY_ENTITY}" and "LineStrips3D:strips" in batch.schema.names:
            trail_times.extend(ts)
        if c.entity_path.startswith("/sim/model/shapes/"):
            assert (
                "InstancePoses3D:translations" in batch.schema.names
                and "InstancePoses3D:quaternions" in batch.schema.names
            )
            timed_shape_entities.add(c.entity_path)

    # Zero dropped rows, zero dropped entities, and exact nanosecond timestamps across every series.
    assert set(scalar_times) == expected_scalar_entities
    for ent in sorted(expected_scalar_entities):
        assert scalar_times[ent] == expected_times, ent
    assert body_pose_times == expected_times
    assert trail_times == expected_times[1:]
    # Base-body shapes emit zero timed rows; only the single articulated rotor batch emits timed poses.
    assert len(timed_shape_entities) == 1, timed_shape_entities

    on_disk_bytes_per_sec = (flushed_sizes[ticks - 1] - flushed_sizes[block_ticks - 1]) / (block_ticks * 0.004)
    assert on_disk_bytes_per_sec <= RECORDING_BYTES_PER_SECOND_BOUND, (
        f"{on_disk_bytes_per_sec:.0f} B/s exceeded bound {RECORDING_BYTES_PER_SECOND_BOUND} B/s"
    )
