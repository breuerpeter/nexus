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
from nexus_uav._src.vehicle.sensors.sensors import (
    BaroSensor,
    GpsSensor,
    ImuSensor,
    MagSensor,
    site_index,
    site_indices,
)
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
        # Calling build_sensors with model=... alone derives num_envs from model.world_count.
        default_ctx_sensors = build_sensors(sensor_specs(vehicle_path), usd_path=vehicle_path, model=physics.model)
        assert [s.num_envs for s in default_ctx_sensors] == [num_envs] * 4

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
        assert all(np.linalg.norm(m.field) > 0.1 and float(m.time) == pytest.approx(0.2) for m in mag_samples)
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


def _mark_imu_sites(newton, model) -> None:
    """Flag every shape whose label ends with ``/imu`` as a Newton site."""
    flags = model.shape_flags.numpy().copy()
    for i, lbl in enumerate(model.shape_label):
        if str(lbl).endswith("/imu"):
            flags[i] |= int(newton.ShapeFlags.SITE)
    model.shape_flags.assign(flags)


@pytest.mark.usefixtures("warp_cpu")
def test_site_matching_rejects_partial_fallback_and_prefers_exact_site_index() -> None:
    """Missing vehicle sites reject payload fallback across worlds, and site_index prefers exact matches."""
    newton = pytest.importorskip("newton")

    # World 0 has /quad/body/imu while world 1 has only /quad/payload/body/imu: must fail, never bind payload.
    mb = newton.ModelBuilder()
    for world_idx, prefix in enumerate(("/quad", "/quad/payload")):
        mb.begin_world()
        body = mb.add_body(label=f"{prefix}/body")
        mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{prefix}/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
        mb.end_world()
        assert world_idx in (0, 1)
    model = mb.finalize()
    _mark_imu_sites(newton, model)
    with pytest.raises(ValueError, match="expected one site per world"):
        site_indices(model, "/quad/body/imu")

    # Single-world model with only unrelated /quad/payload/body/imu and /scene/body/imu must reject both.
    bad_mb = newton.ModelBuilder()
    for prefix in ("/quad/payload", "/scene"):
        body = bad_mb.add_body(label=f"{prefix}/body")
        bad_mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        bad_mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{prefix}/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
    bad_model = bad_mb.finalize()
    _mark_imu_sites(newton, bad_model)
    with pytest.raises(ValueError, match="no site of the model"):
        site_indices(bad_model, "/quad/body/imu")

    # Multi-world root-replaced mount with missing site in world 1 and a payload fallback must reject.
    rl_bad = newton.ModelBuilder()
    for label_prefix in ("/World/envs/env_0/Robot", "/World/envs/env_1/Robot/payload"):
        rl_bad.begin_world()
        body = rl_bad.add_body(label=f"{label_prefix}/body")
        rl_bad.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        rl_bad.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{label_prefix}/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
        rl_bad.end_world()
    rl_bad_model = rl_bad.finalize()
    _mark_imu_sites(newton, rl_bad_model)
    with pytest.raises(ValueError, match="no site of the model"):
        site_indices(rl_bad_model, "/astro_max/body/imu")

    # Multi-world root-replaced mount where Robot/body/imu is missing in world 1 while payload exists
    # in both worlds must reject (never discard the incomplete Robot group and pick payload).
    rl_ambig = newton.ModelBuilder()
    for world_idx in range(2):
        rl_ambig.begin_world()
        if world_idx == 0:
            body = rl_ambig.add_body(label=f"/World/envs/env_{world_idx}/Robot/body")
            rl_ambig.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
            rl_ambig.add_shape_sphere(
                body,
                radius=0.01,
                label=f"/World/envs/env_{world_idx}/Robot/body/imu",
                cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
            )
        payload = rl_ambig.add_body(label=f"/World/envs/env_{world_idx}/Robot/payload/body")
        rl_ambig.add_shape_box(payload, hx=0.1, hy=0.1, hz=0.05)
        rl_ambig.add_shape_sphere(
            payload,
            radius=0.01,
            label=f"/World/envs/env_{world_idx}/Robot/payload/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
        rl_ambig.end_world()
    rl_ambig_model = rl_ambig.finalize()
    _mark_imu_sites(newton, rl_ambig_model)
    with pytest.raises(ValueError, match="no site of the model"):
        site_indices(rl_ambig_model, "/quad/body/imu")

    # Prefixed and renamed-root clones (/World/quad_0/..., /World/quad_1/...) both match in Tier 1.
    prefixed_mb = newton.ModelBuilder()
    for root in ("/World/quad_0", "/World/quad_1"):
        prefixed_mb.begin_world()
        body = prefixed_mb.add_body(label=f"{root}/body")
        prefixed_mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        prefixed_mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{root}/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
        prefixed_mb.end_world()
    prefixed_model = prefixed_mb.finalize()
    _mark_imu_sites(newton, prefixed_model)
    p_sites, _p_bodies = site_indices(prefixed_model, "/quad/body/imu")
    assert p_sites.shape == (2,)

    # site_index preserves exact-match preference even when a clone sits earlier in shape_label.
    exact_mb = newton.ModelBuilder()
    for prefix in ("/quad_1", "/quad"):
        body = exact_mb.add_body(label=f"{prefix}/body")
        exact_mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        exact_mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{prefix}/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
    exact_model = exact_mb.finalize()
    _mark_imu_sites(newton, exact_model)
    idx = site_index(exact_model, "/quad/body/imu")
    assert str(exact_model.shape_label[idx]) == "/quad/body/imu"


@pytest.mark.usefixtures("warp_cpu")
def test_build_sensors_accepts_sensor_directly_on_renamed_rigid_root(tmp_path) -> None:
    """build_sensors accepts a sensor mounted directly on a rigid root prim cloned as /quad_0 and /quad_1."""
    newton = pytest.importorskip("newton")
    pytest.importorskip("pxr")
    usda = tmp_path / "rigid_root.usda"
    usda.write_text(
        '#usda 1.0\n(\n    defaultPrim = "quad"\n    upAxis = "Z"\n    metersPerUnit = 1\n)\n'
        'def Xform "quad" (\n    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n)\n{\n'
        "    float physics:mass = 1.0\n"
        '    def Sphere "imu" (\n        prepend apiSchemas = ["NexusImuAPI"]\n    )\n    {\n'
        "        double radius = 0.01\n"
        "    }\n}\n",
        encoding="utf-8",
    )
    mb = newton.ModelBuilder()
    for root in ("/quad_0", "/quad_1"):
        mb.begin_world()
        body = mb.add_body(label=root)
        mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{root}/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
        mb.end_world()
    model = mb.finalize()
    _mark_imu_sites(newton, model)
    built = build_sensors(sensor_specs(usda), usd_path=usda, model=model)
    assert len(built) == 1 and isinstance(built[0], ImuSensor)
    assert built[0].num_envs == 2

    # Same rigid-root sensor under root-replaced Isaac Lab mounts (/World/envs/env_k/Robot/imu).
    rl_root_mb = newton.ModelBuilder()
    for env_idx in range(2):
        rl_root_mb.begin_world()
        root = f"/World/envs/env_{env_idx}/Robot"
        body = rl_root_mb.add_body(label=root)
        rl_root_mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        rl_root_mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{root}/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
        rl_root_mb.end_world()
    rl_root_model = rl_root_mb.finalize()
    _mark_imu_sites(newton, rl_root_model)
    rl_built = build_sensors(sensor_specs(usda), usd_path=usda, model=rl_root_model)
    assert len(rl_built) == 1 and rl_built[0].num_envs == 2

    # Multi-body vehicle (/vehicle/body + /vehicle/Mast/body) under root-replaced mounts resolves /vehicle/body/imu.
    mast_vehicle = sv.vehicle(tmp_path, sv.prim("imu", "NexusImuAPI"), mast="")
    mast_mb = newton.ModelBuilder()
    for env_idx in range(2):
        mast_mb.begin_world()
        root = f"/World/envs/env_{env_idx}/Robot"
        body = mast_mb.add_body(label=f"{root}/body")
        mast_mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        mast_mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{root}/body/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
        mast = mast_mb.add_body(label=f"{root}/Mast/body")
        mast_mb.add_shape_box(mast, hx=0.05, hy=0.05, hz=0.05)
        mast_mb.end_world()
    mast_model = mast_mb.finalize()
    _mark_imu_sites(newton, mast_model)
    mast_built = build_sensors(sensor_specs(mast_vehicle), usd_path=mast_vehicle, model=mast_model)
    assert len(mast_built) == 1 and mast_built[0].num_envs == 2

    # Single-world model with three clones infers num_envs=3 when build_sensors receives model=... alone.
    single_mb = newton.ModelBuilder()
    for prefix in ("/quad", "/env_1/quad", "/quad_1"):
        body = single_mb.add_body(label=prefix)
        single_mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        single_mb.add_shape_sphere(
            body,
            radius=0.01,
            label=f"{prefix}/imu",
            cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=False),
        )
    single_model = single_mb.finalize()
    _mark_imu_sites(newton, single_model)
    single_built = build_sensors(sensor_specs(usda), usd_path=usda, model=single_model)
    assert len(single_built) == 1 and single_built[0].num_envs == 3


@pytest.mark.usefixtures("warp_cpu")
def test_batched_imu_nonzero_rate_partial_reset_and_independent_noise(tmp_path) -> None:
    """Nonzero-rate IMU holds samples between due ticks, resets per env, and draws independent noise matching env 0."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    vehicle_path = sv.vehicle(tmp_path, sv.prim("imu", "NexusImuAPI"))
    cfg = {
        "physics": {"dt": 0.004, "solver": "mujoco", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}},
        "scene_usd_path": sv.SCENE,
    }
    seed = 424242

    # 2-env batched run at 50 Hz (1 sample every 5 ticks at dt=0.004 s) with the same state and nonzero noise.
    phys2 = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": vehicle_path}), cfg=cfg, num_envs=2)
    imu2 = ImuSensor(phys2.model, f"{sv.BODY}/imu", seed=seed, acc_noise=0.2, gyro_noise=0.1, rate=50.0, num_envs=2)
    eng2 = TickEngine(clock=Clock(0.004), physics=phys2, sensors=[imu2], num_envs=2)
    eng2.build()
    eng2.run_start()

    # Single-env reference with the same seed.
    phys1 = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": vehicle_path}), cfg=cfg, num_envs=1)
    imu1 = ImuSensor(phys1.model, f"{sv.BODY}/imu", seed=seed, acc_noise=0.2, gyro_noise=0.1, rate=50.0, num_envs=1)
    eng1 = TickEngine(clock=Clock(0.004), physics=phys1, sensors=[imu1], num_envs=1)
    eng1.build()
    eng1.run_start()

    # run_start() emits sample 0 at t=0.0 s for both envs; env 0 matches single-env noise bit-for-bit, env 1 differs.
    s2_t0 = imu2.out.read()
    s1_t0 = imu1.out.read(env=0)
    assert tuple(imu2._taken.numpy().tolist()) == (1, 1)
    assert float(s2_t0[0].time) == pytest.approx(0.0)
    assert np.array_equal(np.asarray(s2_t0[0].gyro), np.asarray(s1_t0.gyro))
    assert np.array_equal(np.asarray(s2_t0[0].accel), np.asarray(s1_t0.accel))
    assert not np.allclose(np.asarray(s2_t0[0].gyro), np.asarray(s2_t0[1].gyro))

    # Ticks 1 and 2 (t=0.004 s and t=0.008 s): neither env is due (50 Hz period = 0.020 s); sample 0 stays held.
    for _ in range(2):
        assert eng2.step_once().answered and eng1.step_once().answered
        assert tuple(imu2._taken.numpy().tolist()) == (1, 1)
        assert float(imu2.out.read(env=0).time) == pytest.approx(0.0)

    # Partial reset of env 1 at t=0.008 s: tick 3 (t=0.012 s) emits sample 0 for env 1 immediately while env 0 holds.
    eng2.reset_envs([1])
    assert tuple(imu2._taken.numpy().tolist()) == (1, 0)
    assert eng2.step_once().answered and eng1.step_once().answered  # tick 3: t=0.012 s
    assert tuple(imu2._taken.numpy().tolist()) == (1, 1)
    assert float(imu2.out.read(env=0).time) == pytest.approx(0.0)
    assert float(imu2.out.read(env=1).time) == pytest.approx(0.012)

    # Tick 4 (t=0.016 s): neither env is due. Tick 5 (t=0.020 s): env 0 emits sample 1 matching single-env bit-for-bit;
    # env 1 holds its t=0.012 s sample.
    assert eng2.step_once().answered and eng1.step_once().answered  # tick 4: t=0.016 s
    assert tuple(imu2._taken.numpy().tolist()) == (1, 1)
    assert eng2.step_once().answered and eng1.step_once().answered  # tick 5: t=0.020 s
    assert tuple(imu2._taken.numpy().tolist()) == (2, 1)
    s2_t5 = imu2.out.read()
    s1_t5 = imu1.out.read(env=0)
    assert float(s2_t5[0].time) == pytest.approx(0.020)
    assert float(s2_t5[1].time) == pytest.approx(0.012)
    assert np.array_equal(np.asarray(s2_t5[0].gyro), np.asarray(s1_t5.gyro))
    assert np.array_equal(np.asarray(s2_t5[0].accel), np.asarray(s1_t5.accel))

    # Ticks 6 and 7 (t=0.024 s, t=0.028 s): neither env is due. Tick 8 (t=0.032 s = 0.012 + 0.020 s):
    # env 1 emits its second periodic sample while env 0 stays held at t=0.020 s.
    for _ in range(2):
        assert eng2.step_once().answered
        assert tuple(imu2._taken.numpy().tolist()) == (2, 1)
    assert eng2.step_once().answered  # tick 8: t=0.032 s
    assert tuple(imu2._taken.numpy().tolist()) == (2, 2)
    assert float(imu2.out.read(env=0).time) == pytest.approx(0.020)
    assert float(imu2.out.read(env=1).time) == pytest.approx(0.032)
