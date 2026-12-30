"""Tests for interactive loop controls, pose and twist resets, and transient external wrenches."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

newton, wp = pytest.importorskip("newton"), pytest.importorskip("warp")

from nexus_uav._src.core.clock import Clock  # noqa: E402
from nexus_uav._src.core.interfaces import Component, Stage  # noqa: E402
from nexus_uav._src.core.loop import Loop, NotPausedError  # noqa: E402
from nexus_uav._src.physics.physics import NewtonPhysics  # noqa: E402


class _NoopCtrl(Component):
    name = "ctrl"
    stages = lambda self: [Stage("ctrl", "device", lambda _t: None)]  # noqa: E731


class _TrackedPeer:
    name, stopped = "peer", 0
    alive = lambda self: self.stopped == 0  # noqa: E731

    def stop(self) -> None:
        self.stopped += 1


def _free_box_physics(device: str, dt: float = 0.004) -> NewtonPhysics:
    with wp.ScopedDevice(device):
        b = newton.ModelBuilder()
        b.add_shape_box(b.add_body(xform=(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0)), hx=0.1, hy=0.1, hz=0.1)
        b.gravity = (0.0, 0.0, -9.81)
        return NewtonPhysics(model=b.finalize(), cfg={"physics": {"dt": dt, "solver": "mujoco", "contacts": False, "spawn": {"pos": (0.0, 0.0, 2.0)}}})  # fmt: skip


def test_pause_step_resume_rtf_and_stop_while_paused(warp_cpu) -> None:
    """Pause freezes ticks without stopping peers, step(n) advances exact ticks, set_rtf re-anchors, and stop wakes."""
    st_clk = Clock(0.01)
    st_loop = Loop(clock=st_clk, physics=_free_box_physics("cpu", dt=0.01), sensors=[], controllers=[_NoopCtrl()], max_steps=10)  # fmt: skip
    st_loop.pause()
    assert st_loop.step(2) is True and st_clk.now().step_index == 2
    st_loop.close()
    peer, clock, ready = _TrackedPeer(), Clock(0.01, rtf=0.5), threading.Event()
    loop = Loop(clock=clock, physics=_free_box_physics("cpu", dt=0.01), sensors=[], controllers=[_NoopCtrl()], peers=[peer], max_steps=1000)  # fmt: skip
    loop.on_tick = lambda _s, _t, n: ready.set() if n >= 2 else None
    t = threading.Thread(target=loop.run, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)
    with pytest.raises(NotPausedError):
        loop.step(1)
    loop.pause()
    frozen, t0 = clock.now().step_index, clock.now().sim_time
    time.sleep(0.04)
    assert loop.paused and peer.stopped == 0 and clock.now().step_index == frozen
    assert loop.step(4) is True and clock.now().step_index == frozen + 4 and clock.now().sim_time == pytest.approx(t0 + 0.04, abs=1e-9)  # fmt: skip
    with pytest.raises(ValueError):
        loop.step(0)
    # Updating Real-Time Factor (RTF) clears stale wall-clock debt so resuming avoids catch-up bursts.
    clock._deadline = time.time() - 5.0
    loop.set_rtf(1.0)
    assert clock.rtf == 1.0 and clock._deadline is None
    loop.resume()
    w0, s0 = time.monotonic(), clock.now().step_index
    time.sleep(0.06)
    loop.pause()
    assert 1 <= (clock.now().step_index - s0) <= int((time.monotonic() - w0) / 0.01) + 4
    loop.set_rtf(None)
    assert clock.rtf == 0.0
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            loop.set_rtf(bad)  # type: ignore[arg-type]
    loop.stop()
    t.join(timeout=5.0)
    assert not t.is_alive() and peer.stopped == 1
    with pytest.raises(RuntimeError, match="ended"):
        loop.step(1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_reset_state_and_apply_wrench_cpu_and_cuda(device: str) -> None:
    """reset_state persists across ticks and apply_wrench accelerates for duration_s then leaves zero residual force."""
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
            loop.reset_state((0.0, 0.0, 3.0))
            assert loop.signals[sig].read().orientation[3] == pytest.approx(1.0, abs=1e-5)
            loop.apply_wrench((20.0, 0.0, 0.0), (0.0, 0.0, 2.0), duration_s=5 * dt)
            assert loop.step(5) is True
            w = loop.signals[sig].read()
            vx, wz = float(w.linear_velocity[0]), float(w.angular_velocity[2])
            assert vx > 0.01 and wz > 0.1 and loop.step(5) is True
            c = loop.signals[sig].read()
            assert float(c.linear_velocity[0]) == pytest.approx(vx, abs=1e-4) and float(c.angular_velocity[2]) == pytest.approx(wz, abs=1e-4)  # fmt: skip
            for bad in (lambda: loop.reset_state((float("nan"), 0.0, 1.0)), lambda: loop.reset_state((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0)), lambda: loop.apply_wrench((1.0, 0.0, 0.0), duration_s=0.0)):  # fmt: skip
                with pytest.raises(ValueError):
                    bad()
        finally:
            loop.stop()
            t.join(timeout=5.0)
            assert not t.is_alive()
