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
            events.append(("write_attribute", tuple(query.paths), attr, kwargs.get("ordinal")))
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
        assert ("write_attribute", ("/NexusScene_1",), "omni:resetXformStack", 2) in events
        assert ("write_attribute", ("/NexusScene_1",), "omni:xform", 2) in events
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
