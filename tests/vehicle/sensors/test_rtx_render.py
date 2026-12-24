"""The RTX sensors render in process: a run of the fixture vehicle with a camera, a thermal camera or a lidar gets
its frames from the run's own renderer, and asks the docker daemon for no container.

Each test builds the fixture vehicle on CUDA in `render_scene.usda`, a gray ground with a red square at the
origin under a sun and a sky, and reads the sensor's signal after every tick. The docker client fails a test that
asks it for a container. A camera looks down: the base body's frame is Forward Right Down (FRD), so a prim rolled
180 degrees about the body's forward axis looks along the body's +Z, which points at the ground.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

from nexus_uav._src.core.errors import RunError
from tests.usd import sensor_vehicle as sv

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("no_docker")]

SCENE = str(Path(__file__).with_name("render_scene.usda"))
WIDTH, HEIGHT = 320, 240
# A camera rolled to face the ground.
LOOK_DOWN = 'float xformOp:rotateX = 180\nuniform token[] xformOpOrder = ["xformOp:rotateX"]'
CAMERA = sv.prim(
    "Cam", "NexusCameraAPI", f"int nexus:width = {WIDTH}\nint nexus:height = {HEIGHT}\nfloat nexus:rate = 25\n{LOOK_DOWN}",
    kind="Camera",
)  # fmt: skip
THERMAL = sv.prim(
    "Ir", "NexusThermalCameraAPI",
    f"int nexus:width = {WIDTH}\nint nexus:height = {HEIGHT}\nfloat nexus:rate = 25\n{LOOK_DOWN}",
    kind="Camera",
)  # fmt: skip
# A lidar 2 m over the base body, whose -Z is up, with the generic lidar schema and no frame rate of its own.
LIDAR = (
    'def OmniLidar "Scan" (\n    prepend apiSchemas = ["NexusLidarAPI", "OmniSensorGenericLidarCoreAPI"]\n)\n{\n'
    "    float nexus:rate = 10\n"
    "    double3 xformOp:translate = (0, 0, -2)\n"
    '    uniform token[] xformOpOrder = ["xformOp:translate"]\n}\n'
)


def _fly(vehicle, signal, ticks, *, fall_from=None, scene=SCENE):
    """Fly the fixture vehicle at `vehicle` for `ticks` ticks of 4 ms. Return each new value of `signal`, in order,
    with the sim time of the tick it arrived on, then the value it holds after the run closes, if new, with the time
    of the last tick; a value is new when its stamp is. Return beside them the error that ended a run its build
    refused, which renders nothing, or "".
    """
    try:
        loop = sv.build(vehicle, scene=scene, device="cuda", fall_from=fall_from)
    except RunError as exc:
        return [], str(exc)
    got, seen, now = [], set(), 0.0
    for _ in range(ticks):
        if not loop.step():
            break
        now = loop.clock.now().sim_time
        value = loop.signals[signal].read()
        if value is not None and value.time not in seen:
            seen.add(value.time)
            got.append((now, value))
    loop.close()
    value = loop.signals[signal].read()
    if value is not None and value.time not in seen:
        got.append((now, value))
    return got, ""


def _heights(vehicle, ticks, *, fall_from):
    """The base body's height after each of `ticks` ticks of a flight of the fixture vehicle at `vehicle`, by the
    tick's sim time.
    """
    loop = sv.build(vehicle, scene=SCENE, device="cuda", fall_from=fall_from)
    heights = {}
    for _ in range(ticks):
        if not loop.step():
            break
        heights[loop.clock.now().sim_time] = float(loop.signals["vehicle/body/body"].read().position[2])
    loop.close()
    return heights


def _difference(a, b) -> float:
    """The mean absolute difference of two frames' pixels, in 8-bit levels."""
    return float(np.abs(a.pixels.astype(np.float64) - b.pixels.astype(np.float64)).mean())


def test_a_run_of_a_camera_vehicle_renders_its_frames_in_process_at_the_declared_rate(tmp_path):
    """A run of a camera vehicle renders its frames in process: they reach the camera's signal at its declared rate,
    and no container starts.

    Given a camera at 25 Hz and 320x240 on the fixture vehicle, resting in a scene with geometry, and a docker
    daemon the run must not ask, when the run flies 1 s, 250 ticks of 4 ms, then the camera's signal holds 25
    frames, each 320x240 and none blank, its pixels not all one value.
    """
    frames, error = _fly(sv.vehicle(tmp_path, CAMERA), "vehicle/sensors/cam/camera", 250)
    sizes = [(frame.pixels.shape, bool(frame.pixels.std() > 5.0)) for _, frame in frames]

    assert sizes == [((HEIGHT, WIDTH, 3), True)] * 25, error


def test_a_frame_shows_the_tick_that_asked_for_it(tmp_path):
    """A frame shows the tick that asked for it, stamped with that tick's time.

    Given a camera at 25 Hz looking down from the fixture vehicle as it falls from 2 m, when the run renders, then
    every frame reaches the signal on the tick its stamp names, and its sixth frame, at
    0.204 s, matches within 3 levels a frame rendered with the vehicle starting at the height it fell to by then.
    """
    vehicle = sv.vehicle(tmp_path, CAMERA)
    frames, error = _fly(vehicle, "vehicle/sensors/cam/camera", 60, fall_from=(0.0, 0.0, 2.0))
    on_time = bool(frames) and all(t == frame.time for t, frame in frames)
    matches = False
    if len(frames) > 5:
        shown, frame = frames[5]
        height = _heights(vehicle, 60, fall_from=(0.0, 0.0, 2.0))[shown]
        still, _ = _fly(vehicle, "vehicle/sensors/cam/camera", 1, fall_from=(0.0, 0.0, height))
        matches = bool(still) and _difference(frame, still[0][1]) <= 3.0

    assert (on_time, matches) == (True, True), error


def test_a_thermal_cameras_frames_reach_its_signal_at_its_declared_rate(tmp_path):
    """A thermal camera's frames reach its signal at its declared rate.

    Given a thermal camera at 25 Hz on the fixture vehicle, resting in a scene with geometry, and a docker daemon
    the run must not ask, when the run flies 1 s, 250 ticks of 4 ms, then the thermal camera's signal holds 25
    frames.
    """
    frames, error = _fly(sv.vehicle(tmp_path, THERMAL), "vehicle/sensors/ir/thermal_camera", 250)

    assert len(frames) == 25, error


def test_a_lidar_scans_once_per_period_of_its_rate_in_the_world_frame_with_no_frame_rate_of_its_own(tmp_path):
    """A lidar completes one scan per period of its declared rate, even when its file authors no
    `omni:sensor:frameRate`. Its points are in the world frame, as today.

    Given a lidar at 10 Hz 2 m over the fixture vehicle's base body, resting on flat ground, whose prim authors no
    frame rate, when the run flies 1.12 s, 280 ticks of 4 ms, then the signal holds 10 scans, none empty, and every
    point's height is within 5 cm of the ground's, 0 m. The renderer hands each scan over a period after it completes:
    the scan the lidar starts at 4 ms completes at 104 ms and reaches the signal at 204 ms, and one a period after.
    """
    scans, error = _fly(sv.vehicle(tmp_path, LIDAR), "vehicle/sensors/scan/lidar", 280)
    held = [(len(scan.points) > 0, bool(np.all(np.abs(scan.points[:, 2]) < 0.05))) for _, scan in scans]

    assert held == [(True, True)] * 10, error


def test_a_world_rooted_vehicle_renders_in_a_world_rooted_scene(tmp_path):
    """A vehicle whose default prim is `/World` renders cleanly in a scene whose default prim is also `/World`.

    Given a copy of the fixture vehicle re-rooted to `/World` with a downward camera, flying in `render_scene.usda`
    whose default prim is `/World`, when the run renders at 2 m, then the frame matches the `/vehicle`-rooted
    vehicle's frame within 3 levels.
    """
    base = tmp_path / "world_base.usda"
    base.write_text(sv.BASE.read_text().replace('"vehicle"', '"World"').replace("</vehicle/", "</World/"))
    world_vehicle = tmp_path / "world_vehicle.usda"
    world_vehicle.write_text(
        f'#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n'
        f'    subLayers = [@{base}@]\n)\n\nover "World"\n{{\n    over "body"\n    {{\n{CAMERA}    }}\n}}\n'
    )
    plain, plain_err = _fly(sv.vehicle(tmp_path, CAMERA), "vehicle/sensors/cam/camera", 1, fall_from=(0.0, 0.0, 2.0))
    world, world_err = _fly(str(world_vehicle), "vehicle/sensors/cam/camera", 1, fall_from=(0.0, 0.0, 2.0))

    assert plain and world, f"plain={plain_err!r} world={world_err!r}"
    assert _difference(plain[0][1], world[0][1]) <= 3.0


def _room_scene(tmp_path: Path) -> str:
    """Write a Z-up room with walls at +-5 m on X and Y (z in [-1.5, 4.0]) and far floor and ceiling."""
    path = tmp_path / "room_scene.usda"
    path.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{
    def PhysicsScene "PhysicsScene" (
        prepend apiSchemas = ["NexusSceneAPI"]
    )
    {
        double3 nexus:geodeticOrigin = (47.747944, -122.163917, 5.02)
    }

    def DomeLight "Light"
    {
        float inputs:intensity = 1000
    }

    def Cube "WallPosX"
    {
        double size = 1
        double3 xformOp:translate = (5.05, 0, 1.25)
        float3 xformOp:scale = (0.1, 10, 5.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }

    def Cube "WallNegX"
    {
        double size = 1
        double3 xformOp:translate = (-5.05, 0, 1.25)
        float3 xformOp:scale = (0.1, 10, 5.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }

    def Cube "WallPosY"
    {
        double size = 1
        double3 xformOp:translate = (0, 5.05, 1.25)
        float3 xformOp:scale = (10, 0.1, 5.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }

    def Cube "WallNegY"
    {
        double size = 1
        double3 xformOp:translate = (0, -5.05, 1.25)
        float3 xformOp:scale = (10, 0.1, 5.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }

    def Cube "Floor"
    {
        double size = 1
        double3 xformOp:translate = (0, 0, -5.05)
        float3 xformOp:scale = (20, 20, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }

    def Cube "Ceiling"
    {
        double size = 1
        double3 xformOp:translate = (0, 0, 7.05)
        float3 xformOp:scale = (20, 20, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }
}
"""
    )
    return str(path)


def test_a_level_rotary_lidar_spins_about_its_prim_z_axis_and_rings_all_four_walls(tmp_path):
    """A level rotary lidar spins about its prim's Z axis, ringing all four walls instead of a vertical fan.

    Given a rotary lidar 1 m over the resting fixture vehicle's base body with no rotation of its own, inside a
    room with walls at +-5 m on X and Y and far floor and ceiling at z = -5 m and z = +7 m, when one scan
    completes, then all four walls receive hits in a horizontal band around the sensor's height and no ray hits
    the far floor or the far ceiling.
    """
    lidar = (
        'def OmniLidar "Scan" (\n    prepend apiSchemas = ["NexusLidarAPI", "OmniSensorGenericLidarCoreAPI"]\n)\n{\n'
        "    float nexus:rate = 10\n"
        "    double3 xformOp:translate = (0, 0, -1)\n"
        '    uniform token[] xformOpOrder = ["xformOp:translate"]\n}\n'
    )
    scans, error = _fly(sv.vehicle(tmp_path, lidar), "vehicle/sensors/scan/lidar", 80, scene=_room_scene(tmp_path))

    assert scans, error
    pts = scans[0][1].points
    assert len(pts) > 0
    pos_x = int(((pts[:, 0] > 4.9) & (np.abs(pts[:, 1]) < 4.5)).sum())
    neg_x = int(((pts[:, 0] < -4.9) & (np.abs(pts[:, 1]) < 4.5)).sum())
    pos_y = int(((pts[:, 1] > 4.9) & (np.abs(pts[:, 0]) < 4.5)).sum())
    neg_y = int(((pts[:, 1] < -4.9) & (np.abs(pts[:, 0]) < 4.5)).sum())
    floor_hits = int((pts[:, 2] < -4.5).sum())
    ceiling_hits = int((pts[:, 2] > 6.5).sum())
    # Default elevation spans [-15, +10] deg; on the FRD base body (+Z down) at z ~= 1.075 m,
    # hits on the 5 m walls (corners at 7.07 m) stay within z in [-0.3, +3.2] m.
    z_band = bool(np.all((pts[:, 2] > -0.5) & (pts[:, 2] < 3.5)))

    assert (pos_x > 1000, neg_x > 1000, pos_y > 1000, neg_y > 1000) == (True, True, True, True), (
        f"wall hits (+X={pos_x}, -X={neg_x}, +Y={pos_y}, -Y={neg_y})"
    )
    assert (floor_hits, ceiling_hits, z_band) == (0, 0, True), (
        f"floor={floor_hits}, ceiling={ceiling_hits}, z=[{pts[:, 2].min():.2f}, {pts[:, 2].max():.2f}]"
    )


def test_a_rotated_lidar_preserves_its_authored_mount_and_leaves_a_co_mounted_camera_unchanged(tmp_path):
    """A yawed lidar aims its azimuth zero along its authored +X axis and leaves a co-mounted camera unchanged.

    Given a narrow-sector lidar (azimuth 0..20 deg) translated to (0, 0, -1) and rotated +90 deg about its prim's
    Z axis on the FRD base body (so its +X points along body +Y = world -Y), mounted beside the downward camera,
    then its scan hits only the -Y wall at y = -5 m, and the camera frame in `render_scene.usda` matches a
    camera-only run within 3 levels.
    """
    yawed_lidar = (
        'def OmniLidar "Scan" (\n    prepend apiSchemas = ["NexusLidarAPI", "OmniSensorGenericLidarCoreAPI"]\n)\n{\n'
        "    float nexus:rate = 10\n"
        "    float omni:sensor:Core:validStartAzimuthDeg = 0\n"
        "    float omni:sensor:Core:validEndAzimuthDeg = 20\n"
        "    double3 xformOp:translate = (0, 0, -1)\n"
        "    float xformOp:rotateZ = 90\n"
        '    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]\n}\n'
    )
    veh = sv.vehicle(tmp_path, yawed_lidar + CAMERA)
    scans, scan_err = _fly(veh, "vehicle/sensors/scan/lidar", 80, scene=_room_scene(tmp_path))

    assert scans, scan_err
    pts = scans[0][1].points
    assert len(pts) > 100
    assert np.all(np.abs(pts[:, 1] + 5.0) < 0.05), (
        f"expected -Y wall at y=-5, got y in [{pts[:, 1].min():.2f}, {pts[:, 1].max():.2f}]"
    )
    assert np.all((pts[:, 2] > -0.5) & (pts[:, 2] < 3.5)), (
        f"unexpected z range [{pts[:, 2].min():.2f}, {pts[:, 2].max():.2f}]"
    )

    only_dir = tmp_path / "only"
    only_dir.mkdir()
    cam_only, cam_err = _fly(sv.vehicle(only_dir, CAMERA), "vehicle/sensors/cam/camera", 1, fall_from=(0.0, 0.0, 2.0))
    cam_with_lidar, both_err = _fly(veh, "vehicle/sensors/cam/camera", 1, fall_from=(0.0, 0.0, 2.0))
    assert cam_only and cam_with_lidar, f"cam_only={cam_err!r} both={both_err!r}"
    assert _difference(cam_only[0][1], cam_with_lidar[0][1]) <= 3.0


def test_a_lidar_child_mesh_keeps_its_authored_pose_on_the_render_stage(tmp_path):
    """Direct and instanced child housing meshes under an ``OmniLidar`` keep their authored poses on the render stage.

    Given an unrotated rotary lidar at ``(0, 0, -1)`` with a red child ``Cube`` offset along ``+Z`` by ``0.5 m``
    (directly below the lidar on the FRD body, outside the horizontal sweep, while rotating it to ``(-0.5, 0, 0)``
    places it straight into the horizontal beams), tested both as a direct child and through an ``instanceable``
    ``Scope`` reference, then no scan return hits the housing (all hits remain on the 5 m walls) and a downward
    camera in the lit room captures the visible red housing in the center region matching a plain ``Xform``.
    """
    housing = (
        '    def Cube "Housing"\n    {\n'
        "        double size = 0.2\n"
        "        double3 xformOp:translate = (0, 0, 0.5)\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "        color3f[] primvars:displayColor = [(0.9, 0.1, 0.1)]\n"
        "    }\n"
    )
    inst_asset = tmp_path / "inst_housing.usda"
    inst_asset.write_text(
        '#usda 1.0\n(\n    defaultPrim = "HousingScope"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        f'def Scope "HousingScope"\n{{\n{housing}}}\n'
    )
    inst_child = (
        '    def Scope "Inst" (\n'
        "        instanceable = true\n"
        f"        prepend references = @{inst_asset}@\n"
        "    )\n    {\n    }\n"
    )
    top_cam = (
        'def Camera "TopCam" (\n    prepend apiSchemas = ["NexusCameraAPI"]\n)\n{\n'
        "    float nexus:rate = 25\n    int nexus:width = 64\n    int nexus:height = 48\n"
        "    float focalLength = 18\n    float horizontalAperture = 24\n    float verticalAperture = 18\n"
        "    double3 xformOp:translate = (0, 0, -2.0)\n"
        "    float xformOp:rotateX = 180\n"
        '    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]\n}\n'
    )
    room = _room_scene(tmp_path)

    for tag, child_usda in (("direct", housing), ("instanced", inst_child)):
        lidar_with_housing = (
            'def OmniLidar "Scan" (\n    prepend apiSchemas = ["NexusLidarAPI", "OmniSensorGenericLidarCoreAPI"]\n)\n'
            "{\n    float nexus:rate = 10\n    double3 xformOp:translate = (0, 0, -1)\n"
            f'    uniform token[] xformOpOrder = ["xformOp:translate"]\n{child_usda}}}\n'
        )
        xform_with_housing = (
            'def Xform "Scan"\n{\n    double3 xformOp:translate = (0, 0, -1)\n'
            f'    uniform token[] xformOpOrder = ["xformOp:translate"]\n{child_usda}}}\n'
        )
        lidar_dir = tmp_path / f"with_lidar_{tag}"
        lidar_dir.mkdir()
        veh_lidar = sv.vehicle(lidar_dir, lidar_with_housing + top_cam)
        scans, scan_err = _fly(veh_lidar, "vehicle/sensors/scan/lidar", 80, scene=room)
        assert scans, scan_err
        pts = scans[0][1].points
        assert len(pts) > 1000
        # Uncompensated alignment rotates (0, 0, 0.5) to (-0.5, 0, 0) in body space, creating returns ~0.4 m away.
        horiz_range = np.hypot(pts[:, 0], pts[:, 1])
        assert float(horiz_range.min()) > 4.5, (
            f"{tag}: housing rotated into lidar sweep: min horiz range={horiz_range.min():.2f} m"
        )

        ref_dir = tmp_path / f"ref_xform_{tag}"
        ref_dir.mkdir()
        veh_ref = sv.vehicle(ref_dir, xform_with_housing + top_cam)
        cam_lidar, err_l = _fly(veh_lidar, "vehicle/sensors/topcam/camera", 1, scene=room, fall_from=(0.0, 0.0, 2.0))
        cam_ref, err_r = _fly(veh_ref, "vehicle/sensors/topcam/camera", 1, scene=room, fall_from=(0.0, 0.0, 2.0))
        assert cam_lidar and cam_ref, f"{tag}: cam_lidar={err_l!r} cam_ref={err_r!r}"
        # Confirm the lit camera actually captures the red housing at frame center, then compare that center crop.
        # Pre-connect warm-up settles three initial-pose frames in the closed room, leaving R-B > 20 across ~33
        # cube pixels compared to 0 across every gray background pixel.
        ref_center = cam_ref[0][1].pixels[18:30, 26:38, :3].astype(np.float32)
        lidar_center = cam_lidar[0][1].pixels[18:30, 26:38, :3].astype(np.float32)
        ref_red = (ref_center[:, :, 0] - ref_center[:, :, 2]) > 20.0
        lidar_red = (lidar_center[:, :, 0] - lidar_center[:, :, 2]) > 20.0
        assert int(ref_red.sum()) >= 24, f"{tag}: reference frame center does not show the red housing"
        assert int(lidar_red.sum()) >= 24, f"{tag}: lidar frame center lost the red housing"
        assert float(np.abs(lidar_center - ref_center).mean()) <= 3.0
        assert _difference(cam_lidar[0][1], cam_ref[0][1]) <= 3.0
