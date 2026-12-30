"""Tests for interactive loop controls, pose and twist resets, and transient external wrenches."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

newton, wp = pytest.importorskip("newton"), pytest.importorskip("warp")

from nexus_uav._src.core.clock import Clock  # noqa: E402
from nexus_uav._src.core.errors import RunError  # noqa: E402
from nexus_uav._src.core.interfaces import Component, Stage  # noqa: E402
from nexus_uav._src.core.loop import Loop, NotPausedError  # noqa: E402
from nexus_uav._src.physics import NewtonPhysics, VehicleUsd  # noqa: E402
from tests.core.test_loop_start import _LatePeerController  # noqa: E402


class _NoopCtrl(Component):
    name, stages = "ctrl", lambda self: [Stage("ctrl", "device", lambda _t: None)]


class _TrackedPeer:
    name, clock, stopped, dead = "peer", "lockstep", 0, False
    alive = lambda self: self.stopped == 0 and not self.dead  # noqa: E731

    def stop(self) -> None:
        self.stopped += 1


def _free_box_physics(device: str, dt: float = 0.004) -> NewtonPhysics:
    with wp.ScopedDevice(device):
        b = newton.ModelBuilder()
        b.add_shape_box(b.add_body(xform=(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0)), hx=0.1, hy=0.1, hz=0.1)
        b.gravity = (0.0, 0.0, -9.81)
        return NewtonPhysics(model=b.finalize(), cfg={"physics": {"dt": dt, "solver": "mujoco", "contacts": False, "spawn": {"pos": (0.0, 0.0, 2.0)}}})  # fmt: skip


def _mk_loop(dt: float = 0.01, *, rtf: float = 0.0, ctrl=None, peers=(), max_steps: int | None = 1000):
    clk = Clock(dt, rtf=rtf)
    return clk, Loop(clock=clk, physics=_free_box_physics("cpu", dt=dt), sensors=[], controllers=[ctrl or _NoopCtrl()], peers=peers, max_steps=max_steps)  # fmt: skip


def _capture_err(fn):
    try:
        fn()
    except BaseException as exc:
        return exc
    return None


def test_pause_step_resume_rtf_and_thread_safety(warp_cpu) -> None:
    """Pause/step/resume/set_rtf/stop work across run() and step-driven modes, preroll, free peers, and peer loss."""
    st_clk, st_loop = _mk_loop(max_steps=10)
    st_loop.pause()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert [f.result() for f in (pool.submit(st_loop.step, 1), pool.submit(st_loop.step, 1))] == [True, True]
    assert st_clk.now().step_index == 2
    st_loop.close()
    assert st_loop.step() is False

    sd_clk, sd_loop = _mk_loop(dt=0.004, max_steps=5000)
    sd_ready = threading.Event()
    sd_loop.on_tick = lambda _s, _t, n: sd_ready.set() if n >= 2 else None
    sd_t = threading.Thread(target=lambda: any(False for _ in iter(sd_loop.step, False)), daemon=True)
    sd_t.start()
    try:
        assert sd_ready.wait(timeout=5.0)
        sd_loop.reset_state((1.0, 0.0, 3.0))
        sd_loop.pause()
        s0 = sd_clk.now().step_index
        assert sd_loop.step(3) is True and sd_clk.now().step_index == s0 + 3
        sd_loop.apply_wrench((10.0, 0.0, 0.0), duration_s=0.01)
        assert sd_loop.step(2) is True
        sd_loop.resume()
    finally:
        sd_loop.stop()
        sd_t.join(timeout=5.0)
        assert not sd_t.is_alive()

    peer, ready = _TrackedPeer(), threading.Event()
    clock, loop = _mk_loop(rtf=0.001, peers=[peer])
    loop.on_tick = lambda _s, _t, n: ready.set() if n >= 1 else None
    t = threading.Thread(target=loop.run, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)
    time.sleep(0.03)  # ensure the loop thread is inside the 10 s throttle wait before waking it
    t_wake = time.monotonic()
    loop.set_rtf(1.0)
    loop.pause()
    assert time.monotonic() - t_wake < 1.0 and loop.paused and peer.stopped == 0
    frozen, t0 = clock.now().step_index, clock.now().sim_time
    assert loop.step(4) is True and clock.now().step_index == frozen + 4 and clock.now().sim_time == pytest.approx(t0 + 0.04, abs=1e-9)  # fmt: skip
    loop.on_tick = lambda _s, _t, _n: loop.resume()
    assert loop.step(1) is True and not loop.paused
    with pytest.raises(NotPausedError):
        loop.step(1)
    loop.on_tick = None
    loop.pause()
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            loop.set_rtf(bad)  # type: ignore[arg-type]
    loop.set_rtf(None)
    assert clock.rtf == 0.0
    loop.stop()
    t.join(timeout=5.0)
    assert not t.is_alive() and peer.stopped == 1 and loop.step() is False
    with pytest.raises(RuntimeError, match="ended"):
        loop.step(1)

    for max_s in (1, 10):
        clk, lp = _mk_loop(ctrl=_LatePeerController(), max_steps=max_s)
        lp.pause()
        assert lp.step(1) is True and clk.now().step_index == 1
        lp.close()
    free_peer, d_peer, err_box, d_ready = _TrackedPeer(), _TrackedPeer(), [], threading.Event()
    free_peer.clock = "free"
    _, lp_free = _mk_loop(rtf=1.0, peers=[free_peer])
    for bad in (None, 2.0, 0.5):
        with pytest.raises(ValueError, match="free"):
            lp_free.set_rtf(bad)
    lp_free.set_rtf(1.0)
    lp_free.close()
    _, lp_dead = _mk_loop(peers=[d_peer], max_steps=100)
    lp_dead.on_tick = lambda _s, _t, _n: d_ready.set()
    dt_t = threading.Thread(target=lambda: err_box.append(_capture_err(lp_dead.run)), daemon=True)
    dt_t.start()
    assert d_ready.wait(timeout=5.0)
    lp_dead.pause()
    d_peer.dead = True
    dt_t.join(timeout=5.0)
    assert not dt_t.is_alive() and isinstance(err_box[0], RunError)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_reset_state_and_apply_wrench_cpu_and_cuda(device: str, tmp_path) -> None:
    """reset_state handles offset base bodies and apply_wrench delivers exact world-frame fractional impulse."""
    dt, ready = 0.004, threading.Event()
    with wp.ScopedDevice(device):
        phys = _free_box_physics(device, dt=dt)
        loop = Loop(clock=Clock(dt), physics=phys, sensors=[], controllers=[_NoopCtrl()], max_steps=200)
        loop.on_tick = lambda _s, _t, _n: ready.set()
        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        try:
            assert ready.wait(timeout=5.0)
            loop.pause()
            assert (not device.startswith("cuda")) or (loop.engine.graphs is not None)
            loop.reset_state((1.5, -2.0, 4.0), (0.0, 0.0, 2.0, 2.0), (3.0, -1.0, 0.5), (0.0, 1.5, 2.5))
            sig = f"vehicle/body/{phys.base_body}"
            p0 = loop.signals[sig].read()
            np.testing.assert_allclose((*p0.position, *p0.orientation, *p0.linear_velocity, *p0.angular_velocity), (1.5, -2.0, 4.0, 0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5), 3.0, -1.0, 0.5, 0.0, 1.5, 2.5), atol=1e-4)  # fmt: skip
            assert loop.step(2) is True
            p1 = loop.signals[sig].read()
            assert p1.position[0] > 1.52 and p1.linear_velocity[0] == pytest.approx(3.0, abs=1e-3) and p1.angular_velocity[1] == pytest.approx(1.5, abs=1e-3) and p1.angular_velocity[2] == pytest.approx(2.5, abs=1e-3)  # fmt: skip
            loop.reset_state((0.0, 0.0, 5.0), (0.0, 0.0, 1.0, 1.0))
            b_idx, dur = phys.base_body_index, 4.5 * dt
            mass, i_yy = 1.0 / float(phys.model.body_inv_mass.numpy()[b_idx]), 1.0 / float(phys.model.body_inv_inertia.numpy()[b_idx][1, 1])  # fmt: skip
            loop.apply_wrench((20.0, 0.0, 0.0), (0.0, 1.2, 0.0), duration_s=dur)
            assert loop.step(5) is True
            w = loop.signals[sig].read()
            assert float(w.linear_velocity[0]) == pytest.approx(20.0 * dur / mass, rel=2e-2) and abs(float(w.linear_velocity[1])) < 1e-4  # fmt: skip
            assert float(w.angular_velocity[1]) == pytest.approx(1.2 * dur / i_yy, rel=2e-2) and abs(float(w.angular_velocity[0])) < 1e-4  # fmt: skip
            assert loop.step(5) is True
            c = loop.signals[sig].read()
            assert float(c.linear_velocity[0]) == pytest.approx(float(w.linear_velocity[0]), abs=1e-4) and float(c.angular_velocity[1]) == pytest.approx(float(w.angular_velocity[1]), abs=1e-4)  # fmt: skip
            for bad in (lambda: loop.reset_state((float("nan"), 0.0, 1.0)), lambda: loop.reset_state((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0)), lambda: loop.apply_wrench((1.0, 0.0, 0.0), duration_s=0.0)):  # fmt: skip
                with pytest.raises(ValueError):
                    bad()
        finally:
            loop.stop()
            t.join(timeout=5.0)
            assert not t.is_alive()
    if device == "cpu":
        pytest.importorskip("pxr")
        from tests.physics.test_generic_physics import _author_pendulum

        cfg = {"vehicle": {"usd_path": str(_author_pendulum(tmp_path / "pendulum.usda"))}, "physics": {"dt": dt, "solver": "mujoco", "contacts": False, "spawn": {"pos": (0.0, 0.0, 2.0)}}}  # fmt: skip
        pend = NewtonPhysics(vehicle_usd=VehicleUsd(cfg["vehicle"]), cfg=cfg, initial_joint_qd={6: 3.0})
        pend.set_base_index(1)
        pend.reset()
        pend.set_base_pose_twist((1.0, -2.0, 4.0), (0.0, 0.0, 1.0, 1.0), (2.0, -1.0, 0.5), (0.0, 1.5, 2.5))
        np.testing.assert_allclose((*pend.state0.body_q.numpy()[1], *pend.state0.body_qd.numpy()[1]), (1.0, -2.0, 4.0, 0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5), 2.0, -1.0, 0.5, 0.0, 1.5, 2.5), atol=1e-4)  # fmt: skip
