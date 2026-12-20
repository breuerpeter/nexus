"""Batched analytic sensors: Inertial Measurement Unit (IMU), magnetometer, barometer, and Global
Positioning System (GPS), ``build_sensors``, and ``GroundTruthEstimator`` in North East Down (NED)
and world frames.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.core import TickEngine
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.context import BuildContext
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
from nexus_uav._src.vehicle.estimators.ground_truth import GroundTruthEstimator
from nexus_uav._src.vehicle.sensors.declared import build_sensors, sensor_specs
from nexus_uav._src.vehicle.sensors.sensors import BaroSensor, GpsSensor, ImuSensor, MagSensor, site_indices
from tests.usd import sensor_vehicle as sv

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


@wp.kernel
def _apply_lift(
    body_indices: wp.array(dtype=wp.int32),
    lifts: wp.array(dtype=float),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    e = wp.tid()
    body_f[body_indices[e]] = wp.spatial_vector(0.0, 0.0, lifts[e], 0.0, 0.0, 0.0)


class _LiftForce(Component):
    name = "lift"

    def __init__(self, body_indices: wp.array, lifts: np.ndarray) -> None:
        self._idx = body_indices
        self._lifts = wp.array(lifts, dtype=float, device=body_indices.device)

    def stages(self) -> list[Stage]:
        return [
            Stage(
                "lift",
                "device",
                lambda tick: wp.launch(
                    _apply_lift,
                    dim=len(self._idx),
                    inputs=(self._idx, self._lifts),
                    outputs=(tick.state.body_f,),
                    device=self._idx.device,
                ),
            )
        ]


@pytest.mark.parametrize("device", DEVICES)
def test_batched_sensors_and_estimator_step_and_partial_reset(device: str, tmp_path) -> None:
    """IMU, Mag, Baro, GPS, and GroundTruthEstimator run batched on CPU/CUDA and reset cleanly per environment."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    num_envs = 4
    vehicle_path = sv.vehicle(
        tmp_path,
        "\n".join(
            [
                sv.prim("imu", "NexusImuAPI"),
                sv.prim("mag", "NexusMagAPI"),
                sv.prim("baro", "NexusBaroAPI"),
                sv.prim("gps", "NexusGpsAPI"),
            ]
        ),
    )
    cfg = {
        "physics": {"dt": 0.004, "solver": "mujoco", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}},
        "scene_usd_path": sv.SCENE,
    }

    with wp.ScopedDevice(device):
        physics = NewtonPhysics(
            vehicle_usd=VehicleUsd({"usd_path": vehicle_path}),
            cfg=cfg,
            num_envs=num_envs,
            env_spacing=(5.0, 5.0, 0.0),
        )
        ctx = BuildContext(model=physics.model, num_envs=num_envs)
        sensors = build_sensors(sensor_specs(vehicle_path), usd_path=vehicle_path, build_ctx=ctx)
        by_type = {type(s): s for s in sensors}
        imu, mag, baro, gps = by_type[ImuSensor], by_type[MagSensor], by_type[BaroSensor], by_type[GpsSensor]
        assert all(s.num_envs == num_envs for s in (imu, mag, baro, gps))
        estimator = GroundTruthEstimator(num_envs=num_envs)

        body_indices = physics.outputs._bodies[physics.base_index][1]
        lifts = np.array([0.0, 80.0, 160.0, 240.0], dtype=np.float32)
        engine = TickEngine(
            clock=Clock(0.004),
            physics=physics,
            forces=[_LiftForce(body_indices, lifts)],
            sensors=sensors,
            estimators=[estimator],
            num_envs=num_envs,
        )
        engine.build()
        engine.run_start()
        engine.capture()
        for _ in range(50):
            assert engine.step_once().answered is True

        # Per-environment sensor samples reflect each world's divergent trajectory.
        baro_samples = baro.out.read()
        gps_samples = gps.out.read()
        mag_samples = mag.out.read()
        imu_samples = imu.out.read()
        est_before = estimator.estimate.read()
        assert len(baro_samples) == len(gps_samples) == len(mag_samples) == len(imu_samples) == num_envs
        assert baro_samples[3].altitude > baro_samples[2].altitude > baro_samples[1].altitude > baro_samples[0].altitude
        assert baro_samples[3].pressure < baro_samples[0].pressure
        assert gps_samples[3].alt > gps_samples[0].alt
        assert gps_samples[3].velocity[2] < gps_samples[0].velocity[2]  # NED down velocity is negative when climbing
        assert np.linalg.norm(mag_samples[0].field) > 0.1
        assert est_before[3].position[2] > est_before[0].position[2]

        # Partial reset restores env 1 and 3 on estimator immediately and clears IMU finite-difference history.
        taken_env0_before = int(imu._taken.numpy()[0])
        engine.reset_envs([1, 3])
        assert estimator.estimate.read(env=1).position[2] == pytest.approx(5.0, abs=1e-4)
        assert estimator.estimate.read(env=1).linear_velocity[2] == pytest.approx(0.0, abs=1e-4)
        assert estimator.estimate.read(env=0).position[2] == pytest.approx(est_before[0].position[2], abs=1e-5)
        taken_after = imu._taken.numpy()
        assert (int(taken_after[0]), int(taken_after[1]), int(taken_after[3])) == (taken_env0_before, 0, 0)

        # Next tick after reset re-seeds env 1's finite difference with no discontinuity spike in specific force.
        assert engine.step_once().answered is True
        imu_env1 = imu.out.read(env=1)
        assert abs(float(imu_env1.accel[2])) < 20.0
        assert int(imu._taken.numpy()[1]) == 1

        # Direct out-of-range reset and invalid constructor arguments fail loudly.
        with pytest.raises(IndexError, match="out of range"):
            imu.on_reset([num_envs])
        with pytest.raises(IndexError, match="out of range"):
            estimator.on_reset([num_envs])
        with pytest.raises(ValueError, match="num_envs"):
            site_indices(physics.model, imu.path, num_envs=2)
        with pytest.raises(ValueError, match="num_envs"):
            GroundTruthEstimator(num_envs=True)
        with pytest.raises(IndexError, match="out of range"):
            GroundTruthEstimator(num_envs=2).on_reset([2])


@pytest.mark.usefixtures("warp_cpu")
def test_site_indices_discovers_exact_prefixed_and_renamed_clones_together() -> None:
    """Exact, prefixed, and renamed-root sensor sites in one model are all discovered."""
    newton = pytest.importorskip("newton")
    mb = newton.ModelBuilder()
    for root_prefix in ("/quad", "/env_1/quad", "/quad_1", "/scene", "/quad/payload"):
        body = mb.add_body(label=f"{root_prefix}/body")
        mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{root_prefix}/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
    model = mb.finalize()
    flags = model.shape_flags.numpy().copy()
    for i, lbl in enumerate(model.shape_label):
        if str(lbl).endswith("/imu"):
            flags[i] |= int(newton.ShapeFlags.SITE)
    model.shape_flags.assign(flags)
    sites, bodies = site_indices(model, "/quad/body/imu")
    assert sites.shape == (3,) and bodies.shape == (3,)
    assert len(set(bodies.tolist())) == 3
    matched_labels = {str(model.shape_label[int(s)]) for s in sites}
    assert matched_labels == {"/quad/body/imu", "/env_1/quad/body/imu", "/quad_1/body/imu"}

    # Root-replaced mounts such as /World/envs/env_k/Robot/... match via the root-stripped tail.
    rl_mb = newton.ModelBuilder()
    for env_idx in range(2):
        body = rl_mb.add_body(label=f"/World/envs/env_{env_idx}/Robot/body")
        rl_mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        rl_mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"/World/envs/env_{env_idx}/Robot/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
    rl_model = rl_mb.finalize()
    rl_flags = rl_model.shape_flags.numpy().copy()
    for i, lbl in enumerate(rl_model.shape_label):
        if str(lbl).endswith("/imu"):
            rl_flags[i] |= int(newton.ShapeFlags.SITE)
    rl_model.shape_flags.assign(rl_flags)
    rl_sites, rl_bodies = site_indices(rl_model, "/astro_max/body/imu")
    assert rl_sites.shape == (2,) and rl_bodies.shape == (2,)
