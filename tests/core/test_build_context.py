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

    import nexus_uav._src.physics.vehicle as vehicle_mod
    import nexus_uav._src.usd.reader as reader_mod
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

    stage_reads = 0
    real_retired = reader_mod._retired

    def _spy_retired():
        nonlocal stage_reads
        stage_reads += 1
        return real_retired()

    rotor_scans = 0
    real_rotors = vehicle_mod.rotors

    def _spy_rotors(source, *args, **kwargs):
        nonlocal rotor_scans
        rotor_scans += 1
        return real_rotors(source, *args, **kwargs)

    monkeypatch.setattr(Usd.Stage, "Open", _spy_open)
    monkeypatch.setattr(reader_mod, "_retired", _spy_retired)
    monkeypatch.setattr(vehicle_mod, "rotors", _spy_rotors)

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
    assert stage_reads == 1, f"expected 1 fresh read_stage parse, saw {stage_reads}"
    assert rotor_scans == 1, f"expected 1 rotor scan, saw {rotor_scans}"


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

    # Case 1: missing target prim.
    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    bad_ctrl = sv.prim(
        "BadCtrl",
        "StandInControllerAPI",
        "rel nexus:inputs:estimate = </vehicle/Nowhere>",
        kind="Scope",
    )
    vehicle_path = sv.vehicle(missing_dir, root=bad_ctrl)
    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE)
    launch.runtime.device = "cpu"
    launch.output.log = True

    with pytest.raises(ValueError, match="Nowhere"):
        build_from_launch(
            launch,
            components=sv.components(StandInControllerAPI=sv.Controller),
            run_dir=tmp_path / "bad_conn_missing",
        )

    # Case 2: target prim exists with a component, but writes the wrong signal.
    wrong_dir = tmp_path / "wrong_sig"
    wrong_dir.mkdir()
    baro = sv.prim("Baro0", "NexusBaroAPI")
    wrong_sig = sv.prim(
        "WrongCtrl",
        "StandInControllerAPI",
        "rel nexus:inputs:estimate = </vehicle/body/Baro0>",
        kind="Scope",
    )
    vehicle_wrong = sv.vehicle(wrong_dir, baro, root=wrong_sig)
    launch_wrong = LaunchConfig().set_vehicle(str(vehicle_wrong)).set_scene(sv.SCENE)
    launch_wrong.runtime.device = "cpu"
    launch_wrong.output.log = True

    with pytest.raises(ValueError, match="writes no 'estimate'"):
        build_from_launch(
            launch_wrong,
            components=sv.components(StandInControllerAPI=sv.Controller),
            run_dir=tmp_path / "bad_conn_wrong_sig",
        )
    assert created == []


def test_scope_components_validate_before_declared_peers_start(tmp_path, warp_cpu):
    """Invalid scope components fail before declared peers start or wipe persisted stores."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from tests.usd import sensor_vehicle as sv

    started: list[bool] = []

    class _SpyPeer(Px4Fake):
        def start(self) -> None:
            started.append(True)
            super().start()

    bad_gimbal = sv.prim("GimbalController", "NexusGimbalControllerAPI", "float nexus:rateLimit = 0", kind="Scope")
    vehicle_path = sv.vehicle(tmp_path, root=bad_gimbal, px4=True)
    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE)
    launch.runtime.device = "cpu"
    launch.runtime.clean = True

    with pytest.raises(ValueError, match=r"rate_limit|rateLimit|joints|camera"):
        build_from_launch(
            launch,
            components=sv.components(NexusPx4SitlAPI=_SpyPeer),
            run_dir=tmp_path / "bad_scope",
        )
    assert started == []


def test_edited_local_vehicle_file_reloads_cleanly_while_previous_sim_stays_alive(tmp_path, warp_cpu):
    """Editing a local USD file in place reloads cleanly even before cyclic GC collects prior Newton visuals."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import gc

    from nexus_uav import Sim
    from tests.usd import sensor_vehicle as sv

    def _cam(width: int, height: int) -> str:
        return sv.prim(
            "Cam",
            "NexusCameraAPI",
            f"int nexus:width = {width}\nint nexus:height = {height}\nfloat nexus:rate = 25",
            kind="Camera",
        )

    vehicle_path = Path(sv.vehicle(tmp_path, _cam(8, 6)))
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        sim_one = Sim(
            str(vehicle_path),
            scene=sv.SCENE,
            device="cpu",
            registry=sv.components(NexusCameraAPI=TestCameraSensor),
            run_dir=tmp_path / "run_one",
        )
        with sim_one:
            sim_one.step()
            first_shape = sim_one.read("vehicle/sensors/cam/camera").pixels.shape

        # Overwrite the exact same path while sim_one remains alive and cyclic GC hasn't run.
        sv.vehicle(tmp_path, _cam(16, 12))
        with Sim(
            str(vehicle_path),
            scene=sv.SCENE,
            device="cpu",
            registry=sv.components(NexusCameraAPI=TestCameraSensor),
            run_dir=tmp_path / "run_two",
        ) as sim_two:
            sim_two.step()
            second_shape = sim_two.read("vehicle/sensors/cam/camera").pixels.shape
    finally:
        if was_enabled:
            gc.enable()

    assert first_shape == (6, 8, 3)
    assert second_shape == (12, 16, 3)


def test_every_declared_component_receives_deterministic_per_prim_seed(tmp_path, warp_cpu):
    """Force elements and scope roles both receive deterministic per-prim seeds from the run's SeedTree."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.seedtree import SeedTree
    from tests.usd import sensor_vehicle as sv

    seen_seeds: dict[str, int] = {}

    class _SeededForce(Component):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_seeds[ctx.prim_path] = ctx.seed
            return cls()

        def stages(self):
            return [Stage("seeded_force", "device", lambda tick: None)]

    class _SeededController(sv.Controller):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_seeds[ctx.prim_path] = ctx.seed
            return cls()

    vehicle_path = sv.vehicle(
        tmp_path,
        sv.prim("Lift", "StandInLiftAPI", kind="Xform"),
        root=sv.prim("SeedCtrl", "StandInControllerAPI", kind="Scope"),
    )
    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE)
    launch.runtime.device = "cpu"
    launch.runtime.seed = 12345

    loop = build_from_launch(
        launch,
        components=sv.components(StandInLiftAPI=_SeededForce, StandInControllerAPI=_SeededController),
        run_dir=tmp_path / "seeded_run",
    )
    loop.close()

    tree = SeedTree(12345)
    assert seen_seeds == {
        "/vehicle/body/Lift": tree.seed_for("/vehicle/body/Lift"),
        "/vehicle/SeedCtrl": tree.seed_for("/vehicle/SeedCtrl"),
    }
    assert all(seed != 0 for seed in seen_seeds.values())
