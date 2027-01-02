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

    import nexus_uav._src.usd.reader as reader_mod
    import nexus_uav._src.vehicle.rotors as rotors_mod
    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.usd.snapshot import layer_real_path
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
        elif real := layer_real_path(path):
            opened.append(Path(real).resolve())
        return real_open(path, *args, **kwargs)

    stage_reads = 0
    real_retired = reader_mod._retired

    def _spy_retired():
        nonlocal stage_reads
        stage_reads += 1
        return real_retired()

    rotor_scans = 0
    real_rotors = rotors_mod.rotors

    def _spy_rotors(source, *args, **kwargs):
        nonlocal rotor_scans
        rotor_scans += 1
        return real_rotors(source, *args, **kwargs)

    monkeypatch.setattr(Usd.Stage, "Open", _spy_open)
    monkeypatch.setattr(reader_mod, "_retired", _spy_retired)
    monkeypatch.setattr(rotors_mod, "rotors", _spy_rotors)

    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE)
    launch.runtime.device = "cpu"
    loop = build_from_launch(
        launch,
        components=sv.components(NexusCameraAPI=TestCameraSensor),
        extra_components=[sv.Controller()],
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

    # Case 3: physics body output type doesn't match reader's signal type (ImuSample against PoseTwist).
    body_dir = tmp_path / "wrong_body"
    body_dir.mkdir()
    imu_reader = sv.estimator(nx.Signal("imu", nx.ImuSample, shape=(1,)))
    wrong_body = sv.prim(
        "EstBad",
        "StandInEstimatorAPI",
        "rel nexus:inputs:imu = </vehicle/body/rotor_1>",
        kind="Scope",
    )
    vehicle_body = sv.vehicle(body_dir, root=wrong_body)
    launch_body = LaunchConfig().set_vehicle(str(vehicle_body)).set_scene(sv.SCENE)
    launch_body.runtime.device = "cpu"
    launch_body.output.log = True

    with pytest.raises(ValueError, match=r"writes no 'imu'|PoseTwist"):
        build_from_launch(
            launch_body,
            components=sv.components(StandInEstimatorAPI=imu_reader),
            extra_components=[sv.Controller()],
            run_dir=tmp_path / "bad_conn_body",
        )

    # Case 4: two writers targeted for a scalar (non-list) input.
    multi_dir = tmp_path / "multi_scalar"
    multi_dir.mkdir()
    imus = sv.prim("ImuA", "NexusImuAPI") + sv.prim("ImuB", "NexusImuAPI")
    multi_est = sv.prim(
        "EstMulti",
        "StandInEstimatorAPI",
        "rel nexus:inputs:imu = [</vehicle/body/ImuA>, </vehicle/body/ImuB>]",
        kind="Scope",
    )
    vehicle_multi = sv.vehicle(multi_dir, imus, root=multi_est)
    launch_multi = LaunchConfig().set_vehicle(str(vehicle_multi)).set_scene(sv.SCENE)
    launch_multi.runtime.device = "cpu"
    launch_multi.output.log = True

    with pytest.raises(ValueError, match="names one writer"):
        build_from_launch(
            launch_multi,
            components=sv.components(StandInEstimatorAPI=imu_reader),
            extra_components=[sv.Controller()],
            run_dir=tmp_path / "bad_conn_multi",
        )

    assert created == []


def test_build_loop_closes_owned_rerun_sink_when_loop_construction_raises(tmp_path, monkeypatch, warp_cpu):
    """If ``Loop(...)`` raises after ``build_loop`` opens an internal Rerun sink, ``build_loop`` closes that sink."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav._src.build.assembly as assembly_mod
    import nexus_uav._src.logging as logging_mod
    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from tests.usd import sensor_vehicle as sv

    closed: list[bool] = []

    class _FakeSink:
        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(logging_mod, "build_rerun_sink", lambda *args, **kwargs: _FakeSink())

    def _boom(*args, **kwargs):
        raise RuntimeError("loop init failed")

    monkeypatch.setattr(assembly_mod, "Loop", _boom)

    vehicle_path = sv.vehicle(tmp_path)
    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE)
    launch.runtime.device = "cpu"
    launch.output.log = True

    with pytest.raises(RuntimeError, match="loop init failed"):
        build_from_launch(launch, extra_components=[sv.Controller()], run_dir=tmp_path / "loop_boom")
    assert closed == [True]


@pytest.mark.xdist_group("px4_ports")
def test_scope_components_validate_before_declared_peers_start(tmp_path, warp_cpu):
    """Invalid vehicles, scope attributes, or authored target paths fail before configured peers start."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers import Peer
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from tests.usd import sensor_vehicle as sv

    started: list[bool] = []

    class _SpyPeer(Px4Fake):
        def start(self) -> None:
            started.append(True)
            super().start()

    # Case 1: invalid GimbalController constructor attribute.
    gimbal_dir = tmp_path / "bad_gimbal"
    gimbal_dir.mkdir()
    bad_gimbal = sv.prim("GimbalController", "NexusGimbalControllerAPI", "float nexus:rateLimit = 0", kind="Scope")
    vehicle_path = sv.vehicle(gimbal_dir, root=bad_gimbal)
    launch = LaunchConfig().set_vehicle(str(vehicle_path)).set_scene(sv.SCENE).set_preset("sitl")
    launch.runtime.device = "cpu"
    launch.runtime.clean = True

    with pytest.raises(ValueError, match=r"rate_limit|rateLimit|joints|camera"):
        build_from_launch(
            launch,
            components=sv.components(px4_sitl=_SpyPeer),
            run_dir=tmp_path / "bad_scope",
        )

    # Case 2: empty Pure Plant USD with no rigid bodies fails physics build before peer starts.
    no_body = tmp_path / "no_body.usda"
    no_body.write_text('#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n\ndef Xform "vehicle"\n{\n}\n')
    launch_no_body = LaunchConfig().set_vehicle(str(no_body)).set_scene(sv.SCENE).set_preset("sitl")
    launch_no_body.runtime.device = "cpu"
    launch_no_body.runtime.clean = True
    with pytest.raises(ValueError, match="floating base"):
        build_from_launch(
            launch_no_body,
            components=sv.components(px4_sitl=_SpyPeer),
            run_dir=tmp_path / "no_body_run",
        )

    # Case 3: scope connection targeting a missing prim fails before peer starts.
    missing_target_dir = tmp_path / "missing_target"
    missing_target_dir.mkdir()
    bad_est = sv.prim("EstBad", "StandInEstimatorAPI", "rel nexus:inputs:imu = </vehicle/Missing>", kind="Scope")
    vehicle_missing = sv.vehicle(missing_target_dir, root=bad_est)
    launch_missing = LaunchConfig().set_vehicle(str(vehicle_missing)).set_scene(sv.SCENE)
    launch_missing.runtime.device = "cpu"
    launch_missing.runtime.clean = True
    with pytest.raises(ValueError, match="Missing"):
        build_from_launch(
            launch_missing,
            components=sv.components(StandInEstimatorAPI=sv.estimator(nx.Signal("imu", nx.ImuSample, shape=(1,)))),
            extra_components=[sv.Controller()],
            peer_instances=[_SpyPeer()],
            run_dir=tmp_path / "missing_target_run",
        )

    # Case 4: explicit Peer subclass omitting from_usd raises TypeError naming class and prim.
    class _IncompletePeer(Peer):
        name = "px4_sitl"
        clock = "stepped"

        @staticmethod
        def check_pin(pin: str) -> str:
            return pin

        def start(self) -> None:
            started.append(True)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    valid_dir = tmp_path / "incomplete_peer"
    valid_dir.mkdir()
    vehicle_valid = sv.vehicle(valid_dir)
    launch_incomplete = LaunchConfig().set_vehicle(str(vehicle_valid)).set_scene(sv.SCENE).set_preset("sitl")
    launch_incomplete.runtime.device = "cpu"
    with pytest.raises(TypeError, match=r"_IncompletePeer.*from_usd"):
        build_from_launch(
            launch_incomplete,
            components=sv.components(px4_sitl=_IncompletePeer),
            run_dir=tmp_path / "incomplete_peer_run",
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
            components=[sv.Controller()],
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
            components=[sv.Controller()],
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
        role = "force"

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

    # Example-style assembly via elements() also derives deterministic per-prim seeds.
    from nexus_uav._src.build.assembly import build_physics, build_scenario, elements
    from nexus_uav._src.physics import VehicleUsd

    seen_seeds.clear()
    two_lifts = sv.prim("LiftA", "StandInLiftAPI", kind="Xform") + sv.prim("LiftB", "StandInLiftAPI", kind="Xform")
    ex_dir = tmp_path / "elements_seed"
    ex_dir.mkdir()
    ex_path = sv.vehicle(ex_dir, two_lifts)
    cfg = build_scenario()
    cfg["physics"]["force_cpu"] = True
    cfg["seed"] = 12345
    vusd = VehicleUsd({"usd_path": str(ex_path)})
    physics = build_physics("ex", cfg, vusd)
    elements(physics, vusd, components=sv.components(StandInLiftAPI=_SeededForce))
    assert seen_seeds == {
        "/vehicle/body/LiftA": tree.seed_for("/vehicle/body/LiftA"),
        "/vehicle/body/LiftB": tree.seed_for("/vehicle/body/LiftB"),
    }
    assert seen_seeds["/vehicle/body/LiftA"] != seen_seeds["/vehicle/body/LiftB"]


def test_build_context_deeply_freezes_vehicle_metadata_and_isolates_peer_kwargs(tmp_path, warp_cpu):
    """Nested ``ctx.vehicle_metadata`` containers are immutable and isolated from peer kwargs and ``TestedConfig``."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    from types import MappingProxyType

    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import Catalog, LaunchConfig
    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers import Peer
    from tests.usd import sensor_vehicle as sv

    # 1) Direct BuildContext freezes nested dicts, lists, and sets recursively.
    raw_meta = {"px4_params": ["MC_ROLL_P=6.5"], "nested": {"flags": {"a", "b"}}}
    direct_ctx = BuildContext(vehicle_metadata=raw_meta)
    assert isinstance(direct_ctx.vehicle_metadata, MappingProxyType)
    assert isinstance(direct_ctx.vehicle_metadata["px4_params"], tuple)
    assert isinstance(direct_ctx.vehicle_metadata["nested"], MappingProxyType)
    assert isinstance(direct_ctx.vehicle_metadata["nested"]["flags"], frozenset)
    with pytest.raises(TypeError):
        direct_ctx.vehicle_metadata["nested"]["x"] = 1  # type: ignore[index]

    # 2) In a real build, a component's bind(ctx) receives frozen metadata and mutating peer kwargs doesn't alter TestedConfig.
    veh = sv.vehicle(tmp_path)
    seen_peer_params: list[list[str]] = []

    class _MetaPeer(Peer):
        name = "meta_peer"
        clock = "stepped"
        uses_instance = False
        vehicle_metadata_kwargs = MappingProxyType({"px4_params": "params"})

        @classmethod
        def from_usd(cls, ctx, attrs):
            del ctx
            inst = cls()
            params = attrs.get("params")
            assert isinstance(params, list)
            params.append("MUTATED_BY_PEER=1")
            seen_peer_params.append(params)
            return inst

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _MetaCheckingController(Component):
        role = "controller"

        def __init__(self) -> None:
            import warp as wp

            self.controls = Signal("controls", wp.float32, shape=(1, 4))
            self.saw_frozen = False

        def bind(self, ctx) -> None:
            assert isinstance(ctx.vehicle_metadata["px4_params"], tuple)
            assert ctx.vehicle_metadata["px4_params"] == ("MC_ROLL_P=6.5",)
            assert isinstance(ctx.vehicle_metadata["nested"], MappingProxyType)
            self.saw_frozen = True

        def stages(self) -> list[Stage]:
            return [Stage("ctrl", "host", lambda _t: None, writes=(self.controls,))]

    cat = Catalog.from_dict(
        {
            "vehicles": {
                "meta_v": {
                    "usd": {"path": str(veh)},
                    "metadata": {"px4_params": ["MC_ROLL_P=6.5"], "nested": {"group": ["x"]}},
                }
            },
            "scenes": {"s": {"usd": {"path": str(sv.SCENE)}}},
            "presets": {"with_meta": {"peers": {"meta_peer": {}}}},
        }
    )
    ctrl = _MetaCheckingController()
    loop = build_from_launch(
        LaunchConfig(vehicle="meta_v", scene="s", preset="with_meta", runtime={"device": "cpu"}),
        catalog=cat,
        components=sv.components(meta_peer=_MetaPeer),
        extra_components=[ctrl],
        run_dir=tmp_path / "run_meta_frozen",
    )
    try:
        assert ctrl.saw_frozen is True
        assert seen_peer_params == [["MC_ROLL_P=6.5", "MUTATED_BY_PEER=1"]]
        assert loop.settings["vehicle_metadata"]["px4_params"] == ["MC_ROLL_P=6.5"]
    finally:
        loop.close()
