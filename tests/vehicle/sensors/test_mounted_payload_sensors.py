"""End-to-end runnable cross-airframe physical payload reference tests across distinct vehicle root prims."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import warp as wp

pytest.importorskip("newton")
pytest.importorskip("pxr")

import nexus_uav as nx
from nexus_uav._src.config import resolve
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.usd.reader import open_stage
from nexus_uav._src.vehicle.sensors.rtx.camera import RtxCameraSensor
from nexus_uav._src.vehicle.sensors.warp_camera import WarpCameraSensor
from tests.usd import sensor_vehicle as sv

pytestmark = [pytest.mark.usefixtures("warp_cpu")]


class _NoopController(Component):
    """Minimal host controller writing zero controls so mounted-sensor runs step cleanly on CPU."""

    name = "noop_ctrl"

    def __init__(self, **kwargs):
        self.controls = Signal("controls", wp.float32, shape=(1, 16))

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(**attrs)

    def stages(self):
        return [Stage("act", "host", lambda tick: None, writes=(self.controls,))]


def _write_vehicle_with_mount(
    path: Path,
    *,
    root_name: str,
    body_name: str,
    mount_translate: tuple[float, float, float],
    mount_rotate_z_deg: float,
) -> Path:
    """Write a minimal valid physical rigid-body vehicle Universal Scene Description (USD) file with a named
    ``PayloadMount`` Xform under its rigid body.
    """
    tx, ty, tz = mount_translate
    path.write_text(
        "#usda 1.0\n"
        "(\n"
        f'    defaultPrim = "{root_name}"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        ")\n\n"
        f'def Xform "{root_name}" (\n'
        '    prepend apiSchemas = ["PhysicsArticulationRootAPI"]\n'
        ")\n"
        "{\n"
        f'    def Xform "{body_name}" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    )\n"
        "    {\n"
        "        float physics:mass = 2.0\n"
        "        float3 physics:diagonalInertia = (0.05, 0.05, 0.08)\n"
        '        def Cube "hull" (\n'
        '            prepend apiSchemas = ["PhysicsCollisionAPI"]\n'
        "        )\n"
        "        {\n"
        "            double size = 0.2\n"
        "        }\n"
        '        def Xform "PayloadMount"\n'
        "        {\n"
        f"            double3 xformOp:translate = ({tx}, {ty}, {tz})\n"
        f"            float xformOp:rotateZ = {mount_rotate_z_deg}\n"
        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]\n'
        "        }\n"
        "    }\n"
        '    def Scope "Controller" (\n'
        '        prepend apiSchemas = ["NexusPx4API_1"]\n'
        "    )\n"
        "    {\n"
        "    }\n"
        "}\n"
    )
    return path


def _write_sensor_payload(path: Path) -> Path:
    """Write a reusable physical payload USD carrying both an Inertial Measurement Unit (IMU) site and a camera."""
    path.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "SensorPod"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        ")\n\n"
        'def Xform "SensorPod"\n'
        "{\n"
        "    double3 xformOp:translate = (0.1, 0.0, -0.05)\n"
        '    uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        '    def Sphere "PodImu" (\n'
        '        prepend apiSchemas = ["NexusImuAPI"]\n'
        "    )\n"
        "    {\n"
        "        double radius = 0.01\n"
        "        double3 xformOp:translate = (0.05, 0.0, 0.0)\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "        float nexus:rate = 100\n"
        "    }\n"
        '    def Camera "PodCam" (\n'
        '        prepend apiSchemas = ["NexusCameraAPI"]\n'
        "    )\n"
        "    {\n"
        "        double3 xformOp:translate = (0.2, 0.0, 0.0)\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "        float focalLength = 12.0\n"
        "        float horizontalAperture = 36.0\n"
        "        int nexus:width = 16\n"
        "        int nexus:height = 12\n"
        "        float nexus:rate = 50\n"
        "    }\n"
        "}\n"
    )
    return path


def test_cross_airframe_mounted_sensor_payload_builds_runs_and_composes_body_relative_pose(tmp_path, monkeypatch):
    """One reusable physical sensor payload mounts via OpenUSD ``mount:`` onto two vehicles with distinct
    root and body prim names, builds and steps cleanly, and composes the exact body-relative sensor pose.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj"
    proj.mkdir()

    alpha = _write_vehicle_with_mount(
        proj / "alpha.usda",
        root_name="AlphaDrone",
        body_name="airframe",
        mount_translate=(0.4, 0.1, -0.2),
        mount_rotate_z_deg=0.0,
    )
    beta = _write_vehicle_with_mount(
        proj / "beta.usda",
        root_name="BetaCraft",
        body_name="chassis",
        mount_translate=(0.0, 0.5, -0.1),
        mount_rotate_z_deg=90.0,
    )
    _write_sensor_payload(proj / "sensor_pod.usda")
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  alpha:\n    usd: {{ path: {alpha.name!r} }}\n"
        f"  beta:\n    usd: {{ path: {beta.name!r} }}\n"
        "layers:\n"
        "  sensor_pod:\n"
        "    path: sensor_pod.usda\n"
        "    mount: PayloadMount\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
    )
    monkeypatch.chdir(proj)

    reg = Registry({"NexusPx4API_1": _NoopController, "NexusCameraAPI": WarpCameraSensor})

    # Alpha: mount (0.4, 0.1, -0.2) rot 0 + pod (0.1, 0, -0.05) + cam (0.2, 0, 0) = (0.7, 0.1, -0.25)
    # Beta:  mount (0.0, 0.5, -0.1) rot +90 deg Z + pod (0.1, 0, -0.05) + cam (0.2, 0, 0) = (0.0, 0.8, -0.15)
    expectations = [
        ("alpha", "/AlphaDrone/airframe/PayloadMount/SensorPod/PodCam", np.array([0.7, 0.1, -0.25])),
        ("beta", "/BetaCraft/chassis/PayloadMount/SensorPod/PodCam", np.array([0.0, 0.8, -0.15])),
    ]
    for vehicle_name, expected_cam_path, expected_translation in expectations:
        with nx.Sim(
            vehicle_name,
            scene="flat",
            layers=["sensor_pod"],
            device="cpu",
            registry=reg,
            run_dir=tmp_path / f"run_{vehicle_name}",
        ) as sim:
            assert sim.step() is True
            assert sim.step() is True
            cam = next(s for s in sim._orch.sensors if isinstance(s, WarpCameraSensor))
            assert cam.path == expected_cam_path
            assert np.allclose(np.array(cam._local.ExtractTranslation()), expected_translation, atol=1e-5)
            # Also verify RtxMountedSensor resolves the same enclosing rigid body and composed mount pose.
            stage = open_stage(resolve(sim._launch).vehicle_usd_path)
            rtx_cam = RtxCameraSensor(sim._orch.physics.model, expected_cam_path, width=16, height=12, rate=50.0)
            assert rtx_cam.body == cam.body

            class _FakeStageLink:
                vehicle_stage = stage

                def add(self, sensor):
                    pass

            rtx_cam.connect({"ovrtx": _FakeStageLink()})
            assert np.allclose(rtx_cam.mount[3, :3], expected_translation, atol=1e-5)
