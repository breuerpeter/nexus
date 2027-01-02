"""The render stage binds the physics model through ovnewton, opts out of ovrtx startup telemetry before creating the
renderer, and isolates a colliding scene under a sibling root so vehicle paths stay aligned with Newton.

Pure CPU unit tests over lightweight stand-in `ovnewton`, `ovstage`, and `ovrtx` modules: proves the contract without
requiring a GPU or compiling shaders.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("pxr")

from nexus_uav._src.vehicle.sensors.rtx.stage import RenderStage


def _write_usda(path, root: str, body: str = "") -> str:
    path.write_text(f'#usda 1.0\n(\n    defaultPrim = "{root}"\n)\n\ndef Xform "{root}"\n{{\n{body}}}\n')
    return str(path)


def _fake_rtx_stack(monkeypatch, tmp_path):
    """Install lightweight stand-in `ovnewton`, `ovstage`, and `ovrtx` modules and record the call sequence."""
    events: list[tuple] = []

    class _Op:
        def wait(self):
            return None

    class _Query:
        def __init__(self, paths):
            self.paths = list(paths)

        def release(self):
            return _Op()

    class _Handle:
        def __init__(self, raw_id: int):
            self.raw_id = raw_id

    class _Stage:
        def __init__(self, name, config=None):
            events.append(("stage_init", name))

        def advance_write_floor(self, ordinal):
            events.append(("advance_write_floor", ordinal))
            return _Op()

        def query_from_path_list(self, listed):
            return _Query(listed)

        def write_attribute(self, query, attr, **kwargs):
            events.append(("write_attribute", tuple(query.paths), attr, kwargs.get("ordinal"), kwargs.get("tensors")))
            return _Op()

        def destroy(self):
            events.append(("stage_destroy",))

    class _PathDictionary:
        def __init__(self, stage):
            self._next = 1

        def intern_path(self, path):
            self._next += 1
            return _Handle(self._next)

        def intern_token(self, token):
            self._next += 1
            return _Handle(self._next)

        def create_path_list_from_strings(self, paths):
            return list(paths)

        def destroy_path_list(self, listed):
            return None

        def destroy(self):
            events.append(("paths_destroy",))

    class _RendererConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _Renderer:
        def __init__(self, config):
            events.append(("renderer_init", config.kwargs))

        def attach_ovstage(self, stage):
            events.append(("attach_ovstage_renderer",))

        def detach_ovstage(self):
            events.append(("detach_ovstage_renderer",))

        def step(self, *, render_products, delta_time, ordinal):
            events.append(("renderer_step", ordinal, delta_time))
            return {}

        def destroy(self):
            events.append(("renderer_destroy",))

    class _Binding:
        def __init__(self, stage, model, ordinal):
            self.model = model
            self.ordinal = ordinal

        def update_to_ovstage(self, state, *, ordinal):
            events.append(("update_to_ovstage", state, ordinal))

    pop = types.ModuleType("ovstage.population")
    pop.DEFAULT_TIME = float("nan")
    pop.Desc = lambda **kw: ("Desc", kw)
    pop.open_usd_with_desc = lambda stage, path, ordinal, time, descs: events.append(
        ("open_usd_with_desc", path, ordinal)
    )
    pop.add_usd_reference = lambda stage, path, target: events.append(("add_usd_reference", path, target))
    pop.add_usd_reference_from_string = lambda stage, text, target: events.append(("add_usd_ref_str", target))
    pop.apply_usd_changes = lambda stage, ordinal: events.append(("apply_usd_changes", ordinal))

    ovstage = types.ModuleType("ovstage")
    ovstage.Stage = _Stage
    ovstage.StageConfig = lambda **kw: SimpleNamespace(**kw)
    ovstage.HierarchyComputationModel = SimpleNamespace(GPU_INCREMENTAL="gpu_incremental")
    ovstage.PopulationDomain = SimpleNamespace(RENDERING=1)
    ovstage.AttributeSemantic = SimpleNamespace(MATRIX=1, RELATIONSHIP_PATH_ID=2, TOKEN_ID=3)
    ovstage.DLDataTypeCode = SimpleNamespace(kDLFloat=2)
    ovstage.DLDataType = lambda **kw: kw
    ovstage.make_dltensor = lambda arr, **kw: arr
    ovstage.PathDictionary = _PathDictionary
    ovstage.population = pop

    ovrtx = types.ModuleType("ovrtx")
    ovrtx.__file__ = str(tmp_path / "ovrtx" / "__init__.py")
    (tmp_path / "ovrtx").mkdir(parents=True, exist_ok=True)
    ovrtx.library_telemetry_opt_out = lambda: events.append(("telemetry_opt_out",))
    ovrtx.register_schema_paths = lambda: events.append(("ovrtx_register_schemas",))
    ovrtx.RendererConfig = _RendererConfig
    ovrtx.Renderer = _Renderer
    ovrtx.MotionBvh = SimpleNamespace(DISABLE="disable")
    ovrtx.TextureStreamingMode = SimpleNamespace(SYNCHRONOUS="sync")

    ovnewton = types.ModuleType("ovnewton")
    ovnewton.register_usd_schemas = lambda: events.append(("ovnewton_register_schemas",))
    ovnewton.population_desc = lambda: ("ovnewton_desc",)
    ovnewton.attach_ovstage = lambda stage, *, model, ordinal: (
        events.append(("ovnewton_attach_ovstage", model, ordinal)),
        _Binding(stage, model, ordinal),
    )[1]

    monkeypatch.setitem(sys.modules, "ovstage", ovstage)
    monkeypatch.setitem(sys.modules, "ovstage.population", pop)
    monkeypatch.setitem(sys.modules, "ovrtx", ovrtx)
    monkeypatch.setitem(sys.modules, "ovnewton", ovnewton)
    return events


def test_render_stage_opts_out_of_telemetry_and_syncs_poses_through_ovnewton(tmp_path, monkeypatch):
    """`RenderStage` opts out of ovrtx telemetry before creating the renderer and delegates pose sync to ovnewton."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    events = _fake_rtx_stack(monkeypatch, tmp_path)
    scene = _write_usda(tmp_path / "scene.usda", "World")
    vehicle = _write_usda(tmp_path / "vehicle.usda", "astro_max")

    stage = RenderStage(vehicle_file=vehicle, scene_file=scene)
    stage.start()
    try:
        names = [e[0] for e in events]
        assert names.index("telemetry_opt_out") < names.index("renderer_init")
        assert "ovnewton_register_schemas" in names
        renderer_cfg = next(e[1] for e in events if e[0] == "renderer_init")
        assert renderer_cfg["enable_crash_reporter"] is False
        assert renderer_cfg["cache_root_path"].endswith("/ovrtx")
        assert ("add_usd_reference", vehicle, "/astro_max") in events

        model = object()

        class _Sensor:
            path = "/astro_max/Cam"
            name = "cam"
            output = "color"
            width = 64
            height = 48
            rate = 25.0

            def __init__(self, m):
                self.model = m

            def due(self, now_ns):
                return True

            def emit(self, arrays, t):
                return None

        stage.add(_Sensor(model))
        assert ("ovnewton_attach_ovstage", model, 1) in events

        state = object()
        stage.tick(SimpleNamespace(sim_time=0.004, time_ns=4_000_000), state)
        update_idx = next(i for i, e in enumerate(events) if e[0] == "update_to_ovstage")
        assert events[update_idx] == ("update_to_ovstage", state, 3)
        assert events[update_idx + 1] == ("advance_write_floor", 3)
        assert events[update_idx + 2][0] == "renderer_step"
    finally:
        stage.stop()


def test_render_stage_isolates_colliding_scene_under_sibling_root(tmp_path, monkeypatch):
    """When vehicle and scene share a root prim name, the vehicle opens as root and the scene mounts under a free
    sibling root, which receives `scene_start` without shifting the vehicle.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    events = _fake_rtx_stack(monkeypatch, tmp_path)
    scene = _write_usda(tmp_path / "scene.usda", "World")
    vehicle = tmp_path / "vehicle.usda"
    vehicle.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n)\n\ndef Xform "World" {}\ndef Scope "NexusScene" {}\n'
    )

    stage = RenderStage(vehicle_file=str(vehicle), scene_file=scene, scene_start=(1.0, 2.0, 0.0))
    stage.start()
    try:
        assert ("open_usd_with_desc", str(vehicle), 1) in events
        assert ("add_usd_reference", scene, "/NexusScene_1") in events
        assert ("write_attribute", ("/NexusScene_1",), "omni:resetXformStack", 2) in [e[:4] for e in events]
        assert ("write_attribute", ("/NexusScene_1",), "omni:xform", 2) in [e[:4] for e in events]
    finally:
        stage.stop()


def test_render_stage_rejects_colliding_scene_without_default_prim(tmp_path, monkeypatch):
    """A scene that collides with the vehicle's default prim and has no default prim of its own fails loudly."""
    _fake_rtx_stack(monkeypatch, tmp_path)
    scene = tmp_path / "scene.usda"
    scene.write_text('#usda 1.0\n\ndef Xform "World" {}\n')
    vehicle = _write_usda(tmp_path / "vehicle.usda", "World")

    stage = RenderStage(vehicle_file=vehicle, scene_file=str(scene))
    with pytest.raises(ValueError, match="no defaultPrim to reference"):
        stage.start()


def test_render_stage_isolates_payload_backed_colliding_scene_root(tmp_path, monkeypatch):
    """A scene whose colliding top-level ``/World`` carries an unloaded payload still mounts under ``/NexusScene``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    events = _fake_rtx_stack(monkeypatch, tmp_path)
    payload = tmp_path / "scene_payload.usda"
    payload.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\n\ndef Xform "World" {}\n')
    scene = tmp_path / "scene.usda"
    scene.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n)\n\n'
        'def Xform "World" (\n    prepend payload = @./scene_payload.usda@\n)\n{}\n'
    )
    vehicle = _write_usda(tmp_path / "vehicle.usda", "World")

    stage = RenderStage(vehicle_file=vehicle, scene_file=str(scene), scene_start=(3.0, -4.0, 0.0))
    stage.start()
    try:
        assert ("open_usd_with_desc", vehicle, 1) in events
        assert ("add_usd_reference", str(scene), "/NexusScene") in events
        assert ("write_attribute", ("/NexusScene",), "omni:resetXformStack", 2) in [e[:4] for e in events]
        assert ("write_attribute", ("/NexusScene",), "omni:xform", 2) in [e[:4] for e in events]
    finally:
        stage.stop()

    # A colliding payload-backed scene lacking defaultPrim fails loudly too.
    scene_no_default = tmp_path / "scene_no_default.usda"
    scene_no_default.write_text(
        '#usda 1.0\n\ndef Xform "World" (\n    prepend payload = @./scene_payload.usda@\n)\n{}\n'
    )
    bad_stage = RenderStage(vehicle_file=vehicle, scene_file=str(scene_no_default))
    with pytest.raises(ValueError, match="no defaultPrim to reference"):
        bad_stage.start()


def test_render_stage_aligns_lidar_local_xform_to_z_up_and_leaves_cameras_alone(tmp_path, monkeypatch):
    """`RenderStage.add` writes the Z-up camera-inverse alignment onto a lidar prim's `omni:xform`, preserving
    its authored translation, and writes no `omni:xform` for a camera prim.
    """
    import numpy as np

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    events = _fake_rtx_stack(monkeypatch, tmp_path)
    scene = _write_usda(tmp_path / "scene.usda", "World")
    vehicle = _write_usda(tmp_path / "vehicle.usda", "astro_max")

    stage = RenderStage(vehicle_file=vehicle, scene_file=scene)
    stage.start()
    try:
        model = object()
        # Authored mount: translated to (0.1, -0.2, -1.5) and rotated +90 deg about Z (row-vector).
        mount = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.1, -0.2, -1.5, 1.0],
            ],
            dtype=np.float64,
        )

        class _Lidar:
            path = "/astro_max/body/Scan"
            name = "scan"
            output = "points"
            width = 128
            height = 128
            rate = 10.0

            def __init__(self):
                self.model = model
                self.mount = mount

            def due(self, now_ns):
                return False

            def emit(self, arrays, t):
                return None

        class _Camera:
            path = "/astro_max/body/Cam"
            name = "cam"
            output = "color"
            width = 64
            height = 48
            rate = 25.0

            def __init__(self):
                self.model = model
                self.mount = np.eye(4, dtype=np.float64)

            def due(self, now_ns):
                return False

            def emit(self, arrays, t):
                return None

        stage.add(_Lidar())
        stage.add(_Camera())

        xform_writes = [e for e in events if e[0] == "write_attribute" and e[2] == "omni:xform"]
        assert len(xform_writes) == 1
        assert xform_writes[0][1] == ("/astro_max/body/Scan",)
        written = np.asarray(xform_writes[0][4], dtype=np.float64).reshape(4, 4)
        # The aligned matrix keeps the translation row verbatim.
        assert np.allclose(written[3], [0.1, -0.2, -1.5, 1.0])
        # A sensor ray along +Z (which ovrtx maps to prim +Y = [0, 1, 0, 0]) lands on authored +Z = [0, 0, 1, 0].
        assert np.allclose(np.array([0.0, 1.0, 0.0, 0.0]) @ written, [0.0, 0.0, 1.0, 0.0])
        # A sensor ray along +X (which ovrtx maps to prim -Z = [0, 0, -1, 0]) lands on authored +X = [0, 1, 0, 0].
        assert np.allclose(np.array([0.0, 0.0, -1.0, 0.0]) @ written, [0.0, 1.0, 0.0, 0.0])
        # A sensor ray along +Y (which ovrtx maps to prim -X = [-1, 0, 0, 0]) lands on authored +Y = [-1, 0, 0, 0].
        assert np.allclose(np.array([-1.0, 0.0, 0.0, 0.0]) @ written, [-1.0, 0.0, 0.0, 0.0])
    finally:
        stage.stop()


def test_render_stage_counter_rotates_inheriting_lidar_descendants_only(tmp_path, monkeypatch):
    """`RenderStage.add` counter-rotates direct and scope-nested ``Xformable`` descendants of an ``OmniLidar`` so
    their composed world pose stays the same, while leaving ``resetXformStack`` children and grandchildren alone.
    """
    import numpy as np

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    events = _fake_rtx_stack(monkeypatch, tmp_path)
    scene = _write_usda(tmp_path / "scene.usda", "World")
    inst_asset = tmp_path / "inst_scope.usda"
    inst_asset.write_text(
        '#usda 1.0\n(\n    defaultPrim = "InstScope"\n)\n'
        'def Scope "InstScope"\n{\n'
        '    def Cube "Mount"\n    {\n'
        "        double3 xformOp:translate = (0, 0.3, 0)\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "    }\n}\n"
    )
    vehicle = tmp_path / "vehicle_children.usda"
    vehicle.write_text(
        '#usda 1.0\n(\n    defaultPrim = "astro_max"\n)\ndef Xform "astro_max"\n{\n'
        '    def Xform "body"\n    {\n'
        '        def OmniLidar "Scan"\n        {\n'
        "            double3 xformOp:translate = (0.1, -0.2, -1.5)\n"
        '            uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        '            def Cube "Housing"\n            {\n'
        "                double3 xformOp:translate = (0, 0, 0.1)\n"
        '                uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        '                def Cube "Cap"\n                {\n'
        "                    double3 xformOp:translate = (0, 0, 0.05)\n"
        '                    uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "                }\n"
        "            }\n"
        '            def Scope "Visuals"\n            {\n'
        '                def Cube "Lens"\n                {\n'
        "                    double3 xformOp:translate = (0.2, 0, 0)\n"
        '                    uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "                }\n"
        "            }\n"
        '            def Scope "InstVisuals" (\n'
        "                instanceable = true\n"
        f"                prepend references = @{inst_asset}@\n"
        "            )\n            {\n            }\n"
        '            def Cube "Detached"\n            {\n'
        "                double3 xformOp:translate = (1, 2, 3)\n"
        '                uniform token[] xformOpOrder = ["!resetXformStack!", "xformOp:translate"]\n'
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
    )

    stage = RenderStage(vehicle_file=str(vehicle), scene_file=scene)
    stage.start()
    try:
        mount = np.eye(4, dtype=np.float64)
        mount[3, :3] = [0.1, -0.2, -1.5]

        class _Lidar:
            path = "/astro_max/body/Scan"
            name = "scan"
            output = "points"
            width = 128
            height = 128
            rate = 10.0

            def __init__(self):
                self.model = object()
                self.mount = mount

            def due(self, now_ns):
                return False

            def emit(self, arrays, t):
                return None

        stage.add(_Lidar())

        writes = {
            e[1][0]: np.asarray(e[4], dtype=np.float64).reshape(4, 4)
            for e in events
            if e[0] == "write_attribute" and e[2] == "omni:xform"
        }
        assert set(writes) == {
            "/astro_max/body/Scan",
            "/astro_max/body/Scan/Housing",
            "/astro_max/body/Scan/Visuals/Lens",
            "/astro_max/body/Scan/InstVisuals/Mount",
        }
        lidar_m = writes["/astro_max/body/Scan"]
        # Housing local (0, 0, 0.1) composed with aligned lidar equals original (0.1, -0.2, -1.4) with identity rotation.
        housing_composed = writes["/astro_max/body/Scan/Housing"] @ lidar_m
        expected_housing = np.eye(4, dtype=np.float64)
        expected_housing[3, :3] = [0.1, -0.2, -1.4]
        assert np.allclose(housing_composed, expected_housing)
        # Scope-nested Lens local (0.2, 0, 0) composed with aligned lidar equals original (0.3, -0.2, -1.5).
        lens_composed = writes["/astro_max/body/Scan/Visuals/Lens"] @ lidar_m
        expected_lens = np.eye(4, dtype=np.float64)
        expected_lens[3, :3] = [0.3, -0.2, -1.5]
        assert np.allclose(lens_composed, expected_lens)
        # Instanced Scope child Mount local (0, 0.3, 0) composed with aligned lidar equals original (0.1, 0.1, -1.5).
        inst_composed = writes["/astro_max/body/Scan/InstVisuals/Mount"] @ lidar_m
        expected_inst = np.eye(4, dtype=np.float64)
        expected_inst[3, :3] = [0.1, 0.1, -1.5]
        assert np.allclose(inst_composed, expected_inst)
    finally:
        stage.stop()


def test_render_stage_warm_up_syncs_state_and_runs_once_before_first_tick(tmp_path, monkeypatch):
    """``RenderStage.warm_up`` is a no-op before sensors register, syncs initial state and runs 3 warm-up steps
    once products exist, is idempotent, and prevents extra warm-up steps on the first ``tick`` (#420).
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    events = _fake_rtx_stack(monkeypatch, tmp_path)
    scene = _write_usda(tmp_path / "scene.usda", "World")
    vehicle = _write_usda(tmp_path / "vehicle.usda", "astro_max")

    stage = RenderStage(vehicle_file=vehicle, scene_file=scene)
    stage.start()
    try:
        # No sensor products yet: warm_up must be a no-op and leave the stage unwarmed.
        events.clear()
        stage.warm_up(object())
        assert events == []

        class _Sensor:
            path = "/astro_max/Cam"
            name = "cam"
            output = "color"
            width = 64
            height = 48
            rate = 25.0

            def __init__(self, m):
                self.model = m

            def due(self, now_ns):
                return True

            def emit(self, arrays, t):
                return None

        stage.add(_Sensor(object()))
        events.clear()

        init_state = object()
        stage.warm_up(init_state)
        assert events == [
            ("update_to_ovstage", init_state, 2),
            ("advance_write_floor", 2),
            ("renderer_step", 2, 0.0),
            ("renderer_step", 2, 0.0),
            ("renderer_step", 2, 0.0),
        ]

        # Idempotent once warmed.
        events.clear()
        stage.warm_up(init_state)
        assert events == []

        # First tick executes only the single real render step at ordinal 3 (no lazy warm-up).
        tick_state = object()
        stage.tick(SimpleNamespace(sim_time=0.004, time_ns=4_000_000), tick_state)
        assert events == [
            ("update_to_ovstage", tick_state, 3),
            ("advance_write_floor", 3),
            ("renderer_step", 3, 0.004),
        ]
    finally:
        stage.stop()


def test_render_stage_reads_isolated_scene_metadata_when_open_scene_clears_default_prim(tmp_path, monkeypatch):
    """``RenderStage.start`` reads on-disk scene ``defaultPrim`` despite unsaved edits on an open ``Usd.Stage``."""
    import numpy as np
    from pxr import Usd

    from nexus_uav._src.usd.reader import open_stage

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    events = _fake_rtx_stack(monkeypatch, tmp_path)
    scene = _write_usda(tmp_path / "scene.usda", "World")
    vehicle = _write_usda(tmp_path / "vehicle.usda", "astro_max")

    # Open the scene in the shared Universal Scene Description (USD) layer registry and clear its defaultPrim.
    dirty_scene = Usd.Stage.Open(scene)
    dirty_scene.ClearDefaultPrim()
    assert not dirty_scene.GetDefaultPrim().IsValid()

    # Physics (via open_stage) and RenderStage both see the on-disk /World defaultPrim and apply scene_start.
    assert str(open_stage(scene, cache_dir=tmp_path / "cache").GetDefaultPrim().GetPath()) == "/World"
    stage = RenderStage(
        vehicle_file=vehicle,
        scene_file=scene,
        scene_start=(10.0, -5.0, 2.0),
        cache_dir=tmp_path / "cache",
    )
    stage.start()
    try:
        xform_writes = [ev for ev in events if ev[0] == "write_attribute" and ev[2] == "omni:xform"]
        reset_writes = [ev for ev in events if ev[0] == "write_attribute" and ev[2] == "omni:resetXformStack"]
        assert reset_writes and reset_writes[0][1] == ("/World",)
        assert xform_writes and xform_writes[0][1] == ("/World",)
        matrix = np.from_dlpack(xform_writes[0][4]).reshape(4, 4)
        assert np.allclose(matrix[3, :3], [-10.0, 5.0, -2.0])
        # Unsaved edit on the caller's open stage remains untouched.
        assert not dirty_scene.GetDefaultPrim().IsValid()
    finally:
        stage.stop()
