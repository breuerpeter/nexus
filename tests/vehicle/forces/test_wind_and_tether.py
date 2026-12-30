"""Tests for :class:`WindField` and :class:`TetherForce` physics force components.

PYTEST_DONT_REWRITE: defines a Warp kernel to verify :func:`tether_force_world` directly.
"""

from __future__ import annotations

import math

import newton
import numpy as np
import pytest
import warp as wp

from nexus_uav._src.core import Clock, TickEngine
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.physics.physics import NewtonPhysics
from nexus_uav._src.recording import Recorder
from nexus_uav._src.vehicle import forces as vf
from nexus_uav._src.vehicle.forces import DEFAULT_GRAVITY, STANDARD_AIR_DENSITY, TetherForce, WindField
from nexus_uav._src.vehicle.rotors import quat_to_R

pytestmark = pytest.mark.usefixtures("warp_cpu")


class _Idle(Component):
    name = "idle"
    controls = Signal("controls", wp.float32, shape=(1, 1))

    def stages(self) -> list[Stage]:
        return [Stage("idle", "device", lambda tick: None, writes=(self.controls,))]


@wp.kernel
def _eval_helpers(p: wp.vec3, v: wp.vec3, cfg: wp.vec4, f_out: wp.array(dtype=wp.vec3), g_out: wp.array(dtype=float)):
    f_out[0] = vf.tether_force_world(p, v, wp.vec3(0.0), cfg[0], cfg[1], cfg[2], cfg[3], DEFAULT_GRAVITY)
    g_out[0] = vf.gust_envelope(wp.float64(0.3), wp.float64(0.1), wp.float64(0.2), wp.float64(0.0))
    dt = wp.float64(1.0 / 1024.0)
    g_out[1] = vf.gust_envelope(wp.float64(976562.0e-9), dt, dt, wp.float64(0.0))


def _build_free_bodies(num_envs: int = 1, *, mass: float = 2.0, gravity=(0.0, 0.0, 0.0), device: str = "cpu"):
    root = newton.ModelBuilder()
    proto = root if num_envs == 1 else newton.ModelBuilder()
    root.gravity = proto.gravity = gravity
    proto.add_articulation(
        [proto.add_joint_free(proto.add_link(mass=mass, inertia=wp.mat33(np.eye(3) * 0.05), label="/Vehicle/body"))]
    )
    if num_envs > 1:
        root.replicate(proto, num_envs, spacing=(0.0, 0.0, 0.0))
    return root.finalize(device=device)


def _set_state(state, q, qd=None):
    state.body_q.assign(np.asarray(q, dtype=np.float32))
    state.body_qd.zero_() if qd is None else state.body_qd.assign(np.asarray(qd, dtype=np.float32))
    state.body_f.zero_()


def _run_engine(model, forces, dt: float, steps: int, *, spawn_z: float = 5.0, substeps: int = 1) -> Recorder:
    cfg = {"physics": {"dt": dt, "contacts": False, "solver": "mujoco", "spawn": {"pos": [0.0, 0.0, spawn_z]}}}
    phys, rec = NewtonPhysics(model=model, cfg=cfg, use_mujoco_cpu=False), Recorder()
    kw = {"clock": Clock(dt), "physics": phys, "forces": forces, "controllers": [_Idle()], "recorder": rec}
    eng = TickEngine(**kw, physics_substeps=substeps)
    eng.build()
    eng.run_start()
    for _ in range(steps):
        eng.step_once()
    return rec


def test_wind_steady_drag_and_gust_boundaries():
    """Steady wind drag matches body axes; implicit-time step gusts hit exact boundaries without float drift."""
    model = _build_free_bodies(1)
    state = model.state()
    q = wp.normalize(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(30.0)))
    pose = [[0.0, 0.0, 5.0, q[0], q[1], q[2], q[3]]]
    lin, area, steady = np.array([0.4, 0.6, 0.8]), np.array([0.2, 0.3, 0.5]), np.array([6.0, -4.0, 1.0])
    wind = WindField(model, "/Vehicle/body", steady=tuple(steady), linear_drag=tuple(lin), drag_area=tuple(area))
    np.testing.assert_allclose(wind.wind.read(), steady, rtol=1e-6)
    _set_state(state, pose)
    wind.add(state, dt=0.004)
    rot = quat_to_R(pose[0][3:])
    v_rel_b = rot.T @ (-steady)
    expected = rot @ (-lin * v_rel_b - 0.5 * STANDARD_AIR_DENSITY * area * np.abs(v_rel_b) * v_rel_b)
    got_f = state.body_f.numpy()[0]
    np.testing.assert_allclose(got_f, np.r_[expected, 0.0, 0.0, 0.0], rtol=1e-5, atol=1e-5)
    assert float(np.dot(got_f[:3], steady)) > 0.0
    _set_state(state, pose, [[*steady, 0.0, 0.0, 0.0]])
    wind.add(state, dt=0.004)
    np.testing.assert_allclose(state.body_f.numpy()[0, :3], np.zeros(3), atol=1e-6)

    g_kw = {"steady": (1, 0, 0), "gust_velocity": (0, 8, 0), "gust_start_s": 1.0, "gust_duration_s": 2.0}
    gust = WindField(model, "/Vehicle/body", gust_ramp_s=0.5, **g_kw)
    for t_val, gy in ((0.5, 0.0), (1.0, 0.0), (1.25, 4.0), (1.5, 8.0), (2.5, 8.0), (2.75, 4.0), (3.0, 0.0)):
        gust.add(state, dt=0.0, t=t_val)
        np.testing.assert_allclose(gust.wind.read(), [1.0, gy, 0.0], rtol=1e-5, atol=1e-5)

    # Integer-ns boundaries, 3-substep explicit->implicit handoff, negative-t guard, 1024 Hz rounding, and TickEngine.
    step = WindField(model, "/Vehicle/body", gust_velocity=(4, 0, 0), gust_start_s=0.1, gust_duration_s=0.2)
    vals = [float((step.add(state, dt=0.005), step.wind.read())[1][0]) for _ in range(62)]
    assert (vals[18], vals[19], vals[58], vals[59], vals[60]) == (0.0, 4.0, 4.0, 0.0, 0.0)
    p3, dt3 = 0.005, 0.005 / 3.0
    sw = WindField(model, "/Vehicle/body", gust_velocity=(4, 0, 0), gust_start_s=dt3, gust_duration_s=dt3)
    sw.add(state, dt=dt3, t=dt3, period=p3)
    with pytest.raises(ValueError):
        sw.add(state, dt=dt3, t=-0.01)
    assert (int(sw._step.numpy()[0]), int(sw._elapsed_ns.numpy()[0]), float(sw.wind.read()[0])) == (1, 1_666_667, 4.0)
    rest = [float((sw.add(state, dt=dt3, period=p3), sw.wind.read())[1][0]) for _ in range(2)]
    assert (*rest, int(sw._elapsed_ns.numpy()[0])) == (4.0, 0.0, 5_000_000)
    dt_h = 1.0 / 1024.0
    half_ns = WindField(model, "/Vehicle/body", gust_velocity=(3, 0, 0), gust_start_s=dt_h, gust_duration_s=dt_h)
    half_ns.add(state, dt=dt_h)
    assert float(half_ns.wind.read()[0]) == 3.0
    m_sub = _build_free_bodies(1)
    sub_w = WindField(m_sub, "/Vehicle/body", gust_velocity=(5, 0, 0), gust_start_s=0.004, gust_duration_s=0.004)
    rec = _run_engine(m_sub, [sub_w], 0.004, 2, substeps=3)
    np.testing.assert_allclose(rec.histories["vehicle/forces/wind/wind"].arrays()["wind"][:, 0], [0.0, 5.0, 0.0])


def test_wind_turbulence_seed_reset_and_batching():
    """Ornstein-Uhlenbeck turbulence is deterministic per env, distinct across envs, and restores steady wind on reset."""
    model = _build_free_bodies(4)
    state = model.state()
    _set_state(state, np.tile([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0], (4, 1)))
    steady = (1.5, -0.5, 0.0)
    kw = {"steady": steady, "turbulence_sigma": 2.0, "turbulence_tau": 0.5, "seed": 123, "num_envs": 4}
    w1, w2 = WindField(model, "/Vehicle/body", **kw), WindField(model, "/Vehicle/body", **kw)
    arr1 = np.stack([(w1.add(state, dt=0.01), w1.wind.read())[1] for _ in range(15)])
    np.testing.assert_array_equal(arr1, np.stack([(w2.add(state, dt=0.01), w2.wind.read())[1] for _ in range(15)]))
    assert np.std(arr1) > 0.2 and not np.allclose(arr1[-1, 0], arr1[-1, 1])
    w1.reset([0, 2])
    np.testing.assert_allclose(w1.wind.read(0), steady, atol=1e-6)
    np.testing.assert_array_equal(w1.wind.read(1), arr1[-1, 1])
    for k in range(5):
        w1.add(state, dt=0.01)
        w2.add(state, dt=0.01)
        np.testing.assert_array_equal(w1.wind.read()[[0, 2]], arr1[k, [0, 2]])
        np.testing.assert_array_equal(w1.wind.read()[[1, 3]], w2.wind.read()[[1, 3]])


def test_tether_slack_taut_unilateral_smooth_weight_and_torque():
    """Tether weight varies smoothly across anchor height, tension is unilateral, and torque matches ``r x F``."""
    model = _build_free_bodies(1)
    state = model.state()
    attach = (0.2, 0.0, -0.3)
    kw = {"attach_body": attach, "rest_length": 5.0, "stiffness": 100.0, "damping": 20.0, "linear_density": 0.04}
    tether = TetherForce(model, "/Vehicle/body", **kw)

    # Smooth cable weight across anchor height, slack vertically, taut with damping/torque, and unilateral clamp.
    _set_state(state, [[3.8, 0.0, 0.3 + 1.0e-5, 0.0, 0.0, 0.0, 1.0]])
    tether.add(state)
    assert tether.tension.read() == 0.0 and abs(float(state.body_f.numpy()[0, 2])) < 1.0e-5
    _set_state(state, [[-0.2, 0.0, 3.3, 0.0, 0.0, 0.0, 1.0]])
    tether.add(state)
    f_grav = np.array([0.0, 0.0, -0.5 * 0.04 * 3.0 * DEFAULT_GRAVITY])
    np.testing.assert_allclose(state.body_f.numpy()[0], np.r_[f_grav, np.cross(attach, f_grav)], rtol=1e-5, atol=1e-5)
    _set_state(state, [[3.8, 0.0, 5.3, 0.0, 0.0, 0.0, 1.0]], [[1.0, 0.0, 2.0, 0.0, 1.0, 0.0]])
    tether.add(state)
    p_a, v_a = np.array([4.0, 0.0, 5.0]), np.array([1.0, 0.0, 2.0]) + np.cross([0.0, 1.0, 0.0], attach)
    length = float(np.linalg.norm(p_a))
    u = p_a / length
    t_exp = 100.0 * (length - 5.0) + 20.0 * float(np.dot(v_a, u))
    f_exp = -t_exp * u + np.array([0.0, 0.0, -0.5 * 0.04 * 5.0 * (5.0 / length) * DEFAULT_GRAVITY])
    assert tether.tension.read() == pytest.approx(t_exp, rel=1e-5)
    np.testing.assert_allclose(state.body_f.numpy()[0], np.r_[f_exp, np.cross(attach, f_exp)], rtol=1e-5, atol=1e-5)
    out, g_out = wp.zeros(1, dtype=wp.vec3), wp.zeros(2, dtype=float)
    wp.launch(_eval_helpers, 1, (wp.vec3(*p_a), wp.vec3(*v_a), wp.vec4(5.0, 100.0, 20.0, 0.04)), (out, g_out))
    np.testing.assert_allclose(out.numpy()[0], state.body_f.numpy()[0, :3], rtol=1e-6, atol=1e-6)
    assert g_out.numpy().tolist() == [0.0, 1.0]
    _set_state(state, [[-0.2, 0.0, 5.35, 0.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, -2.0, 0.0, 0.0, 0.0]])
    tether.add(state)
    assert tether.tension.read() == pytest.approx(0.0, abs=1e-7)
    _set_state(state, [[-0.2, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]])
    tether.add(state)
    np.testing.assert_array_equal(state.body_f.numpy()[0], np.zeros(6))


def test_tether_arrests_free_fall_and_validates_params():
    """An overhead tether arrests a falling rigid body in ``TickEngine``, and invalid params raise ``ValueError``."""
    mass, stiffness, rest_length, anchor_z = 2.0, 400.0, 3.0, 10.0
    model = _build_free_bodies(1, mass=mass, gravity=(0.0, 0.0, -DEFAULT_GRAVITY))
    t_kw = {"anchor_world": (0, 0, anchor_z), "rest_length": rest_length, "stiffness": stiffness, "damping": 40.0}
    tether = TetherForce(model, "/Vehicle/body", **t_kw)
    wind = WindField(model, "/Vehicle/body", steady=(2.0, 0.0, 0.0), linear_drag=(0.5, 0.5, 0.5))
    rec = _run_engine(model, [wind, tether], 0.002, 1500, spawn_z=anchor_z)

    h = rec.histories
    pos, tension = h["vehicle/body/body"].arrays()["position"], h["vehicle/forces/tether/tension"].arrays()["tension"]
    wh = h["vehicle/forces/wind/wind"].arrays()["wind"]
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(tension))
    np.testing.assert_allclose(wh[[0, -1]], [[2, 0, 0], [2, 0, 0]], atol=1e-6)
    assert float(pos[-1, 2]) == pytest.approx(anchor_z - rest_length - (mass * DEFAULT_GRAVITY) / stiffness, abs=0.05)
    assert float(pos[-1, 0]) > 0.01 and float(tension[-1]) == pytest.approx(mass * DEFAULT_GRAVITY, rel=0.05)

    z2 = np.zeros((2, 3))
    w_bad = (("steady", (math.nan, 0, 0)), ("gust_duration_s", -1.0), ("turbulence_tau", 0.0), ("seed", True))
    t_bad = (("rest_length", 0.0), ("stiffness", -1.0), ("anchor_world", (0, 0)), ("anchor_world", (math.nan, 0, 0)))
    t_bad = (*t_bad, ("anchor_world", z2), ("env_origins", z2), ("attach_body", 5.0))
    for cls, items in ((WindField, (*w_bad, ("body_indices", 3))), (TetherForce, t_bad)):
        for k, v in items:
            with pytest.raises(ValueError):
                cls(model, "/Vehicle/body", **{k: v})
    with pytest.raises(ValueError, match="multiple"):
        wind.add(model.state(), dt=0.004, period=0.005)
    m1 = (("/Vehicle/body", [0, 0], "duplicates"), ("/Vehicle/body", [99], "out of range"))
    for path, bi, msg in (*m1, ("/Vehicle/missing", None, "TetherForce")):
        with pytest.raises(ValueError, match=msg):
            TetherForce(model, path, body_indices=bi)


@pytest.mark.gpu
def test_wind_and_tether_cpu_gpu_parity_and_cuda_graph_capture():
    """Batched ``num_envs=4`` wind and tether match between CPU and CUDA and capture into a CUDA graph."""
    q0, q3 = [0, 0, 0, 1], [0.1, -0.2, 0.3, 0.92736185]
    poses = np.array([[0, 0, 2, *q0], [4, 3, 6, *q0], [6, 0, 0.5, *q0], [-2, 5, 8, *q3]], np.float32)
    t0, t1 = [1, -0.5, 0.2, 0.1, 0, -0.1], [2, 1, 3, -0.2, 0.3, 0.1]
    twists = np.array([t0, t1, [-3, 0, -1, 0, 0, 0], [0.5, 2.5, -0.5, 0.2, -0.1, 0.4]], np.float32)
    origins = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [-1, 1, 0]], np.float32)
    w_kw = {"steady": (3, -1.5, 0.5), "gust_velocity": (0, 5, 0), "gust_start_s": 0.02, "gust_duration_s": 0.06}
    w_kw |= {"gust_ramp_s": 0.02, "turbulence_sigma": (1.2, 0.8, 0.4), "turbulence_tau": 0.5, "seed": 77}
    w_kw |= {"linear_drag": (0.3, 0.4, 0.6), "drag_area": (0.15, 0.2, 0.35), "num_envs": 4}
    t_kw = {"attach_body": (0.1, -0.05, -0.2), "rest_length": 5.0, "stiffness": 150.0, "damping": 12.0}
    t_kw |= {"linear_density": 0.05, "env_origins": origins, "num_envs": 4}

    def _run_on(device: str, *, capture: bool = False):
        with wp.ScopedDevice(device):
            model = _build_free_bodies(4, device=device)
            state = model.state()
            _set_state(state, poses, twists)
            wind, tether = WindField(model, "/Vehicle/body", **w_kw), TetherForce(model, "/Vehicle/body", **t_kw)

            def _step():
                state.body_f.zero_()
                wind.add(state, dt=0.005)
                tether.add(state)

            if capture:
                _step()
                wind.reset()
                tether.reset()
                wp.synchronize()
                with wp.ScopedCapture() as cap:
                    _step()
            for _ in range(10):
                wp.capture_launch(cap.graph) if capture else _step()
            wp.synchronize()
            return state.body_f.numpy().copy(), wind.wind.read().copy(), tether.tension.read().copy()

    cpu, gpu, cap = _run_on("cpu"), _run_on("cuda:0"), _run_on("cuda:0", capture=True)
    for g, c, tol in zip(gpu, cpu, (1e-4, 1e-5, 1e-5), strict=True):
        np.testing.assert_allclose(g, c, rtol=tol, atol=tol)
    for a, b in zip(cap, gpu, strict=True):
        np.testing.assert_array_equal(a, b)
