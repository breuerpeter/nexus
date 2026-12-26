"""Per-environment domain randomization scales on ``RotorPropulsion``, ``Propellers``, and ``Motors``."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import nexus_uav as nx
from nexus_uav._src.physics.vehicle import VehicleUsd
from nexus_uav._src.vehicle.actuators.motor import Motors, motor_constant
from nexus_uav._src.vehicle.forces.propellers import Propellers
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS
from tests.vehicle import quad

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
DT, OMEGA = 0.004, 250.0


def _quad_batch(tmp_path, num_envs: int, device: str):
    newton = pytest.importorskip("newton")
    pytest.importorskip("pxr")
    path = tmp_path / "quad.usda"
    quad.author(path)
    with wp.ScopedDevice(device):
        root, vb = newton.ModelBuilder(), newton.ModelBuilder()
        VehicleUsd({"usd_path": str(path), "spawn_pos": (0.0, 0.0, 2.0)}).build(vb)
        root.replicate(vb, num_envs, spacing=(3.0, 0.0, 0.0))
        model = root.finalize()
        prop, state = nx.RotorPropulsion(model, path), model.state()
        qd = state.joint_qd.numpy()
        qd[prop.rotor_dofs.ravel()] = OMEGA
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        return prop, state, model.control()


@pytest.mark.parametrize("device", DEVICES)
def test_per_env_scales_identity_scaling_and_reset(device: str, tmp_path) -> None:
    """Unit scales match analytical equations, targeted scaling isolates one env, and reset restores."""
    prop, state, ctrl = _quad_batch(tmp_path, 4, device)
    cmds_h = np.array([[0.2, 0.3, 0.4, 0.5], [0.6] * 4, [0.8, 0.7, 0.6, 0.5], [1.0] * 4], dtype=np.float32)
    exp_t = quad.LIFT_CT * (OMEGA * RPM_PER_RADS) ** 2
    ke = motor_constant(quad.MOTOR["nexus:kv"])
    exp_tau3 = (ke * ke / quad.MOTOR["nexus:resistance"]) * (24.0 / ke - OMEGA)
    with wp.ScopedDevice(device):
        cmds = wp.array(cmds_h, dtype=float)

        def snap():
            state.clear_forces()
            prop.step(state, ctrl, cmds, DT)
            bf = state.body_f.numpy()[prop.rotor_bodies].copy()
            return bf, ctrl.joint_f.numpy()[prop.rotor_dofs].copy(), prop.current.numpy().copy()

        bf, bt, bc = snap()
        np.testing.assert_allclose(np.linalg.norm(bf[1, :, :3], axis=-1), exp_t, rtol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(bf[1, :, 3:], axis=-1), exp_t * 0.05, rtol=1e-5)
        np.testing.assert_allclose(bt[3], exp_tau3, rtol=1e-5)
        prop.set_env_scales([1], thrust_scale=[1.25])
        prop.set_env_scales([2], drag_scale=[1.4])
        prop.set_env_scales([3], torque_scale=[0.8])
        sf, st, sc = snap()
        for a, b in ((sf[0], bf[0]), (st[0], bt[0]), (sf[2, :, :3], bf[2, :, :3]), (sf[3], bf[3])):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(sf[1], bf[1] * 1.25, rtol=1e-6)
        np.testing.assert_allclose(sf[2, :, 3:], bf[2, :, 3:] * 1.4, rtol=1e-6)
        np.testing.assert_allclose(st[3], bt[3] * 0.8, rtol=1e-6)
        np.testing.assert_allclose(sc[3], bc[3] * 0.8, rtol=1e-6)
        per_rotor = np.array([[0.9, 1.0, 1.1, 1.2]], dtype=np.float32)
        prop.set_env_scales(wp.array([0], dtype=wp.int32), thrust_scale=wp.array(per_rotor, dtype=float))
        np.testing.assert_allclose(snap()[0][0, :, :3], bf[0, :, :3] * per_rotor[0, :, None], rtol=1e-6)
        prop.reset_env_scales([1])
        fr = snap()[0]
        np.testing.assert_array_equal(fr[1], bf[1])
        np.testing.assert_allclose(fr[2, :, 3:], bf[2, :, 3:] * 1.4, rtol=1e-6)
        prop.reset_env_scales()
        fa, ta, _ = snap()
        np.testing.assert_array_equal(fa, bf)
        np.testing.assert_array_equal(ta, bt)


@pytest.mark.usefixtures("warp_cpu")
def test_scale_validation_atomicity_and_clamped_motor_scaling(tmp_path) -> None:
    """Invalid scales raise ValueError atomically, and clamped motor torque scales linearly."""
    prop, _, _ = _quad_batch(tmp_path, 2, "cpu")
    prop.set_env_scales([0], thrust_scale=[1.1], drag_scale=[1.2], torque_scale=[1.3])
    saved = [b.numpy().copy() for b in (prop.thrust_scale, prop.drag_scale, prop.torque_scale)]
    for bad in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            prop.set_env_scales([0], thrust_scale=[1.5], drag_scale=[bad])
        with pytest.raises(ValueError, match="finite and positive"):
            prop.set_env_scales([0], torque_scale=wp.array([bad], dtype=float))
    for cur, ref in zip((prop.thrust_scale, prop.drag_scale, prop.torque_scale), saved, strict=True):
        np.testing.assert_array_equal(cur.numpy(), ref)
    with pytest.raises(ValueError, match="shape"):
        prop.set_env_scales([0], thrust_scale=[1.0, 1.0])
    with pytest.raises(ValueError, match="duplicate"):
        prop.set_env_scales([1, 1], thrust_scale=[0.8, 1.2])
    with pytest.raises(ValueError, match="duplicate"):
        prop.reset_env_scales([0, 0])
    with pytest.raises(IndexError, match="out of range"):
        prop.set_env_scales([2], thrust_scale=[1.0])
    with pytest.raises(TypeError, match="numeric"):
        prop.set_env_scales([0], thrust_scale=np.array([True]))
    with pytest.raises(TypeError, match="numeric"):
        prop.set_env_scales([0, 1], thrust_scale=[True, 1.2])
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        with pytest.raises(TypeError, match="numeric"):
            prop.set_env_scales([0, 1], thrust_scale=[torch.tensor([True] * 4), [1.2] * 4])
    for cur, ref in zip((prop.thrust_scale, prop.drag_scale, prop.torque_scale), saved, strict=True):
        np.testing.assert_array_equal(cur.numpy(), ref)
    # Aliasing swap across destination buffers snapshots inputs before scattering.
    prop.set_env_scales(None, thrust_scale=prop.drag_scale, drag_scale=prop.thrust_scale)
    np.testing.assert_array_equal(prop.thrust_scale.numpy(), saved[1])
    np.testing.assert_array_equal(prop.drag_scale.numpy(), saved[0])
    # CPU bfloat16 tensor converts cleanly via float32 fallback.
    if torch is not None:
        prop.set_env_scales([1], thrust_scale=torch.tensor([1.125], dtype=torch.bfloat16))
        np.testing.assert_allclose(prop.thrust_scale.numpy()[1], 1.125, rtol=1e-6)
    prop.set_env_scales([], thrust_scale=np.empty((0,), dtype=np.float32))
    s = type("_S", (), {"joint_q": wp.zeros(3, dtype=float), "joint_qd": wp.zeros(2, dtype=float)})()
    c_keys = ("joint_target_q", "joint_target_qd", "joint_act", "joint_f")
    c = type("_C", (), {k: wp.zeros(3 if k.endswith("_q") else 2, dtype=float) for k in c_keys})()
    ke, ts = 60.0 / (2.0 * math.pi * 100.0), wp.array([[1.0], [0.75]], dtype=float)
    m = Motors(rotor_vel_dofs=wp.array([[0], [1]], dtype=wp.int32), kv=[100.0], resistance=[1.0], current_limit=[2.0], torque_scale=ts)  # fmt: skip
    m.step(wp.array([[24.0], [24.0]], dtype=float), s, c, DT, wp.zeros((2, 1), dtype=float))
    np.testing.assert_allclose(c.joint_f.numpy(), [ke * 2.0, ke * 1.5], rtol=1e-6)
    with pytest.raises(ValueError, match="thrust_scale"):
        z, zf, bs = wp.zeros((2, 1), dtype=wp.int32), [0.0], wp.ones((1, 1), dtype=float)
        Propellers(rotor_vel_dofs=z, rotor_bodies=z, rotor_bases=z, ct=[1.0], cd=zf, aero_h=zf, aero_hforce=zf, thrust_scale=bs)  # fmt: skip


@pytest.mark.gpu
def test_cuda_graph_capture_observes_in_place_scale_updates(tmp_path) -> None:
    """In-place scale updates take effect across replays of a captured CUDA graph with static pointers."""
    torch = pytest.importorskip("torch")
    prop, state, ctrl = _quad_batch(tmp_path, 4, "cuda:0")
    cmds = wp.array(np.full((4, 4), 0.7, dtype=np.float32), dtype=float, device="cuda:0")

    def live_ptrs() -> tuple[int, ...]:
        a = prop.motors.actuator
        return (
            prop.thrust_scale.ptr,
            prop.drag_scale.ptr,
            prop.torque_scale.ptr,
            a.control.kd.ptr,
            a.clamping[0].max_effort.ptr,
        )

    before_ptrs = live_ptrs()
    with wp.ScopedDevice("cuda:0"):
        state.clear_forces()
        prop.step(state, ctrl, cmds, DT)
        wp.synchronize()
        bf, bt = state.body_f.numpy()[prop.rotor_bodies].copy(), ctrl.joint_f.numpy()[prop.rotor_dofs].copy()
        with wp.ScopedCapture() as capture:
            state.clear_forces()
            prop.step(state, ctrl, cmds, DT)
        env_t = torch.tensor([1], dtype=torch.int32, device="cuda:0")
        t = lambda v: torch.tensor([v], device="cuda:0")  # noqa: E731
        prop.set_env_scales(env_t, thrust_scale=t(1.5), drag_scale=t(0.75), torque_scale=t(1.25))
        assert live_ptrs() == before_ptrs
        wp.capture_launch(capture.graph)
        wp.synchronize()
        rf, rt = state.body_f.numpy()[prop.rotor_bodies], ctrl.joint_f.numpy()[prop.rotor_dofs]
        np.testing.assert_allclose(rf[1, :, :3], bf[1, :, :3] * 1.5, rtol=1e-5)
        np.testing.assert_allclose(rf[1, :, 3:], bf[1, :, 3:] * 1.125, rtol=1e-5)
        np.testing.assert_allclose(rt[1], bt[1] * 1.25, rtol=1e-5)
        for u in (0, 2, 3):
            np.testing.assert_array_equal(rf[u], bf[u])
            np.testing.assert_array_equal(rt[u], bt[u])
        prop.reset_env_scales(env_t)
        assert live_ptrs() == before_ptrs
        wp.capture_launch(capture.graph)
        wp.synchronize()
        np.testing.assert_array_equal(state.body_f.numpy()[prop.rotor_bodies], bf)
        np.testing.assert_array_equal(ctrl.joint_f.numpy()[prop.rotor_dofs], bt)
