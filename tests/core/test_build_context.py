"""Unified ``BuildContext`` contract and single-pass Universal Scene Description (USD) stage opening."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import nexus_uav as nx
from nexus_uav import BuildContext, TestCameraSensor


def test_build_context_is_exported_frozen_and_derives_prim_and_model_views():
    """Public ``nexus_uav`` exports frozen ``BuildContext`` with read-only mappings and scoped helpers."""
    ctx = BuildContext(
        stage="stage-sentinel",
        num_envs=4,
        run_instance=2,
        seed=99,
        inputs={"camera": ("/vehicle/body/cam_front", "/vehicle/body/cam_down")},
        serial={"autopilot": "/dev/pts/7"},
        pins={"px4_sitl": "pin-sentinel"},
        run_dir=Path("/tmp/run"),
        cache_dir=Path("/tmp/cache"),
        clean=False,
    )

    assert nx.BuildContext is BuildContext
    assert ctx.input_names == {"camera": ("cam_front", "cam_down")}

    with pytest.raises(FrozenInstanceError):
        ctx.seed = 123  # type: ignore[misc]
    with pytest.raises(TypeError):
        ctx.inputs["extra"] = ("/vehicle/x",)  # type: ignore[index]
    with pytest.raises(TypeError):
        ctx.serial["extra"] = "/dev/pts/8"  # type: ignore[index]
    with pytest.raises(TypeError):
        ctx.pins["extra"] = "bad"  # type: ignore[index]

    prim_ctx = ctx.for_prim("/vehicle/body/imu", instance_name="imu", seed=17, inputs={"clk": ["/vehicle/clk"]})
    assert prim_ctx.prim_path == "/vehicle/body/imu"
    assert prim_ctx.instance_name == "imu"
    assert prim_ctx.seed == 17
    assert prim_ctx.inputs == {"clk": ("/vehicle/clk",)}
    assert prim_ctx.serial == {}
    assert prim_ctx.stage == "stage-sentinel"
    assert prim_ctx.run_instance == 2

    model_ctx = prim_ctx.with_model("model-sentinel")
    assert model_ctx.model == "model-sentinel"
    assert model_ctx.prim_path == "/vehicle/body/imu"
    assert prim_ctx.model is None


def test_build_from_launch_opens_the_vehicle_usd_stage_exactly_once(tmp_path, monkeypatch, warp_cpu):
    """Building a full launch with Inertial Measurement Unit (IMU), rotors, CPU test camera, and controller opens the vehicle USD once."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from tests.usd import sensor_vehicle as sv

    camera = sv.prim(
        "Cam",
        "NexusCameraAPI",
        "int nexus:width = 8\nint nexus:height = 6\nfloat nexus:rate = 25",
        kind="Camera",
    )
    imu = sv.prim("Imu", "NexusImuAPI")
    vehicle_path = Path(sv.vehicle(tmp_path, imu + camera)).resolve()

    opened: list[Path] = []
    real_open = Usd.Stage.Open

    def _spy_open(path, *args, **kwargs):
        if isinstance(path, str | Path):
            opened.append(Path(path).resolve())
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Usd.Stage, "Open", _spy_open)

    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE)
    launch.runtime.device = "cpu"
    loop = build_from_launch(
        launch,
        components=sv.components(NexusCameraAPI=TestCameraSensor),
        run_dir=tmp_path / "run",
    )
    try:
        assert loop.step() is True
    finally:
        loop.close()

    assert opened.count(vehicle_path) == 1, f"expected 1 Usd.Stage.Open for {vehicle_path}, saw {opened}"


def test_build_loop_skips_rerun_sink_creation_when_connection_validation_fails(tmp_path, monkeypatch, warp_cpu):
    """Invalid vehicle connections raise before opening a Rerun recording sink."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav._src.logging as logging_mod
    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from tests.usd import sensor_vehicle as sv

    created: list[bool] = []

    def _fail_if_called(*args, **kwargs):
        created.append(True)
        raise AssertionError("Rerun sink should not be created before connection validation")

    monkeypatch.setattr(logging_mod, "build_rerun_sink", _fail_if_called)

    bad_ctrl = sv.prim(
        "BadCtrl",
        "StandInControllerAPI",
        "rel nexus:inputs:estimate = </vehicle/Nowhere>",
        kind="Scope",
    )
    vehicle_path = sv.vehicle(tmp_path, root=bad_ctrl)
    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE)
    launch.runtime.device = "cpu"
    launch.output.log = True

    with pytest.raises(ValueError, match="Nowhere"):
        build_from_launch(
            launch,
            components=sv.components(StandInControllerAPI=sv.Controller),
            run_dir=tmp_path / "bad_conn",
        )
    assert created == []
