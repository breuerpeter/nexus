"""A declared peer takes a component's output over a link the vehicle wires: the peer's schema declares each
input as a relationship ``nexus:inputs:<signal>``, the vehicle targets the prims whose sensors write it, and the
loop hands the peer's end each writer's value, each tick, after the writers. No writer changes. A project's
companion peer takes a camera's frames this way, as the companion computer on the drone takes them over a USB
cable.

The docker daemon and the network are the system boundaries: the stand-in daemon of the pin tests records any
container a run starts, and every fetch fails at once on a cut network. Real builds on the Warp CPU backend of
the fixture vehicle in ``tests/usd/sensor_vehicle.py``, through ``Sim``, with the render stage sent to its fake.
Skipped without newton or pxr.
"""

import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

from typing import ClassVar

import nexus_uav as nx
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake
from tests.peers import test_pins as pins
from tests.usd import sensor_vehicle as sv

# A declared peer claims a PX4 instance, whose locks and ports are the machine's, so these runs share the one worker.
pytestmark = [pytest.mark.xdist_group("px4_ports"), pytest.mark.usefixtures("warp_cpu")]

# The stand-in docker daemon of the pin tests, with a home folder in the test's folder and the network cut.
daemon = pins.daemon

# The run's length: 1 s of sim time at the default 4 ms tick, over which a 25 Hz camera writes 23 frames, give or take one.
TICKS = 250
# The prims the stand-in peer's inputs target: the pin tests' camera `Cam`, 8 by 6 pixels, a second camera at twice
# its size, so a frame says which camera wrote it, and one quiet Inertial Measurement Unit (IMU), which writes a
# sample every tick on the device.
CAM, CAM_2, IMU_0 = "/vehicle/body/Cam", "/vehicle/body/Cam2", "/vehicle/body/Imu0"
CAMERA_2 = sv.prim(
    "Cam2", "NexusCameraAPI", "int nexus:width = 16\nint nexus:height = 12\nfloat nexus:rate = 25", kind="Camera"
)
IMU = sv.prim("Imu0", "NexusImuAPI", "float nexus:accNoise = 0\nfloat nexus:gyroNoise = 0")


def _companion(refuse: Exception | None = None, inputs: dict[str, str | list[str]] | None = None) -> type:
    """A stand-in class of a project's companion peer, ``companion``, wiring named physical sensors via
    ``peer_sensor_inputs()``: each value its end takes lands in ``took`` as ``(signal, writer, value)``.
    """
    normalized = {
        sig: (targets,) if isinstance(targets, str) else tuple(targets) for sig, targets in (inputs or {}).items()
    }

    class Companion(sv.radio()):
        name = "companion"
        took: ClassVar[list] = []

        def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
            return dict(normalized)

        def take(self, signal: str, writer: str, value) -> None:
            if refuse is not None:
                raise refuse
            type(self).took.append((signal, writer, value))

        def ports(self) -> dict:
            return {}

    return Companion


def _fly(
    path: str,
    registry: nx.Registry,
    run_dir,
    *,
    peers=(),
    components=None,
    ticks: int = TICKS,
) -> int:
    """Fly the Pure Plant vehicle at `path` in the fixture scene with explicit ``peers`` and ``components``."""
    n = 0
    comps = [sv.Controller()] if components is None else list(components)
    with nx.Sim(
        path, scene=sv.SCENE, device="cpu", registry=registry, components=comps, peers=peers, run_dir=run_dir
    ) as sim:
        while n < ticks and sim.step():
            n += 1
    return n


def _took(took: list, writer: str) -> list:
    """Each value `writer` gave the peer's end, in the order it came."""
    return [value for _, who, value in took if who == writer]


def _written(kept: list, column: int) -> list[float]:
    """The time of each value a stand-in estimator's `kept` holds in `column`, once, in the order it came."""
    times = []
    for row in kept:
        value = row[column]
        if value is not None and value.time not in times:
            times.append(value.time)
    return times


def test_every_frame_the_camera_writes_reaches_the_peers_link_in_order_with_the_sim_time_it_shows(daemon, tmp_path):
    """Every frame the camera writes reaches the peer's link, in order, with the sim time it shows."""
    peer_cls = _companion(inputs={"camera": CAM})
    reader = sv.estimator(nx.Signal("camera", nx.Image))
    path = sv.vehicle(tmp_path, pins.CAMERA, estimator="")
    registry = sv.components(StandInEstimatorAPI=reader, ovrtx=RenderStageFake)

    _fly(path, registry, tmp_path / "run", peers=[peer_cls()])

    frames = _took(peer_cls.took, "cam")
    seen = (
        len(frames) == 25,
        all(frame.pixels.shape[:2] == (6, 8) for frame in frames),
        [frame.time for frame in frames] == _written(reader.kept, 1),
    )
    assert seen == (True, True, True), (len(frames), peer_cls.took[:3], _written(reader.kept, 1)[:3])


def test_each_of_two_cameras_feeds_the_peer_told_apart_by_its_sensors_name(daemon, tmp_path):
    """Each of two cameras feeds the peer, told apart by its sensor's name."""
    peer_cls = _companion(inputs={"camera": [CAM, CAM_2]})
    path = sv.vehicle(tmp_path, pins.CAMERA + CAMERA_2)
    registry = sv.components(ovrtx=RenderStageFake)

    _fly(path, registry, tmp_path / "run", peers=[peer_cls()])

    cam, cam2 = _took(peer_cls.took, "cam"), _took(peer_cls.took, "cam2")
    seen = (
        {writer for _, writer, _ in peer_cls.took},
        len(cam) == 25,
        len(cam2) == 25,
        all(frame.pixels.shape[:2] == (6, 8) for frame in cam),
        all(frame.pixels.shape[:2] == (12, 16) for frame in cam2),
    )
    assert seen == ({"cam", "cam2"}, True, True, True, True), (len(cam), len(cam2))


def test_a_peer_wired_to_a_signal_a_device_stage_writes_reads_it_each_tick(daemon, tmp_path):
    """A peer wired to a signal a device stage writes reads it each tick."""
    peer_cls = _companion(inputs={"imu": IMU_0})
    reader = sv.estimator(nx.Signal("imu", nx.ImuSample, shape=(1,)))
    path = sv.vehicle(tmp_path, IMU, estimator="")
    registry = sv.components(StandInEstimatorAPI=reader)

    _fly(path, registry, tmp_path / "run", peers=[peer_cls()])

    times = [float(value.time) for signal, writer, value in peer_cls.took if (signal, writer) == ("imu", "imu0")]
    seen = (250 <= len(times) <= 251, times == [float(sample.time) for _, sample in reader.kept])
    assert seen == (True, True), (len(times), peer_cls.took[:3], reader.kept[:3])


def test_a_vehicle_whose_declared_peers_wire_no_input_flies_as_today(daemon, tmp_path):
    """A vehicle whose explicit peers wire no input flies cleanly."""
    reader = sv.estimator(nx.Signal("camera", nx.Image))
    path = sv.vehicle(tmp_path, pins.CAMERA, estimator="")
    registry = sv.components(StandInEstimatorAPI=reader, ovrtx=RenderStageFake)

    ran = _fly(path, registry, tmp_path / "run", peers=[Px4Fake()])

    frames = _written(reader.kept, 1)
    seen = (ran, len(frames) == 25, all(f.pixels.shape[:2] == (6, 8) for _, f in reader.kept if f is not None))
    assert seen == (TICKS, True, True), len(frames)


def test_a_frame_the_link_cant_take_fails_the_run_and_the_error_names_the_peer(daemon, tmp_path):
    """A frame the link can't take fails the run, and the error names the peer."""
    peer_cls = _companion(refuse=OSError("wire closed"), inputs={"camera": CAM})
    path = sv.vehicle(tmp_path, pins.CAMERA)
    registry = sv.components(ovrtx=RenderStageFake)

    with pytest.raises(nx.RunError) as raised:
        _fly(path, registry, tmp_path / "run", peers=[peer_cls()])

    assert ("companion" in str(raised.value), peer_cls.events) == (True, ["start", "stop"]), str(raised.value)


def test_the_build_makes_a_peer_with_each_inputs_writer_names_in_the_order_the_vehicle_lists_them(daemon, tmp_path):
    """The build binds a peer requesting sensor inputs with each input's writer names in order."""
    peer_cls = _companion(inputs={"camera": [CAM_2, CAM], "imu": IMU_0})
    path = sv.vehicle(tmp_path, pins.CAMERA + CAMERA_2 + IMU)
    registry = sv.components(ovrtx=RenderStageFake)

    _fly(path, registry, tmp_path / "run", peers=[peer_cls()], ticks=0)

    made = [run.get("inputs") for run in peer_cls.built]
    assert made == [{"camera": ("cam2", "cam"), "imu": ("imu0",)}], made


def test_the_writer_names_a_peer_is_made_with_are_the_names_take_hands_it(daemon, tmp_path):
    """The build binds the peer with the exact writer names `take` later receives."""
    peer_cls = _companion(inputs={"camera": [CAM_2, CAM]})
    path = sv.vehicle(tmp_path, pins.CAMERA + CAMERA_2)
    registry = sv.components(ovrtx=RenderStageFake)

    _fly(path, registry, tmp_path / "run", peers=[peer_cls()])

    made = set(peer_cls.built[0].get("inputs", {}).get("camera", ())) if peer_cls.built else set()
    took = {writer for signal, writer, _ in peer_cls.took if signal == "camera"}
    assert took == made, (took, made)


def test_a_peer_whose_prim_wires_no_input_is_made_without_its_inputs_writer_names(daemon, tmp_path):
    """A peer requesting no sensor inputs receives no `inputs` entry when bound."""
    peer_cls = sv.radio()
    path = sv.vehicle(tmp_path)
    registry = sv.components()

    _fly(path, registry, tmp_path / "run", peers=[peer_cls()], ticks=0)

    assert ["inputs" in run for run in peer_cls.built] == [False], peer_cls.built
