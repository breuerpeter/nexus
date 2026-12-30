"""Tests for interactive loop controls, pose and twist resets, and transient external wrenches."""

from __future__ import annotations

import os
import signal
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
from nexus_uav._src.core.schema import SimTime  # noqa: E402
from nexus_uav._src.physics import NewtonPhysics, VehicleUsd  # noqa: E402
from tests.core.test_loop_start import _LatePeerController  # noqa: E402


class _NoopCtrl(Component):
    name = "ctrl"

    def stages(self) -> list[Stage]:
        return [Stage("ctrl", "device", lambda _t: None)]


class _TrackedPeer:
    def __init__(self, *, clock: str = "lockstep") -> None:
        self.name = "peer"
        self.clock = clock
        self.stopped = 0
        self.dead = False

    def alive(self) -> bool:
        return self.stopped == 0 and not self.dead

    def stop(self) -> None:
        self.stopped += 1


def _free_box_physics(device: str, dt: float = 0.004, *, solver: str = "mujoco") -> NewtonPhysics:
    with wp.ScopedDevice(device):
        b = newton.ModelBuilder()
        b.add_shape_box(b.add_body(xform=(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0)), hx=0.1, hy=0.1, hz=0.1)
        b.gravity = (0.0, 0.0, -9.81)
        return NewtonPhysics(
            model=b.finalize(),
            cfg={"physics": {"dt": dt, "solver": solver, "contacts": False, "spawn": {"pos": (0.0, 0.0, 2.0)}}},
        )


def _mk_loop(
    dt: float = 0.01,
    *,
    rtf: float = 0.0,
    ctrl: Component | None = None,
    peers: tuple[object, ...] | list[object] = (),
    max_steps: int | None = 1000,
    physics_substeps: int = 1,
) -> tuple[Clock, Loop]:
    clk = Clock(dt, rtf=rtf)
    phys = _free_box_physics("cpu", dt=dt / physics_substeps)
    loop = Loop(
        clock=clk,
        physics=phys,
        sensors=[],
        controllers=[ctrl or _NoopCtrl()],
        peers=peers,  # type: ignore[arg-type]
        max_steps=max_steps,
        physics_substeps=physics_substeps,
    )
    return clk, loop


def _park_on_first_tick(loop: Loop) -> threading.Event:
    ready = threading.Event()

    def _hook(_s, _t, _n: int) -> None:
        if not ready.is_set():
            loop.pause()
            ready.set()

    loop.on_tick = _hook
    return ready


def _capture_err(fn):
    try:
        fn()
    except BaseException as exc:
        return exc
    return None


def test_stop_signals_persist_between_main_steps_and_survive_both_handoffs(warp_cpu) -> None:
    """Main-thread SIGTERM stays active between step() calls and survives main->worker and worker->main handoffs."""
    prev_term = signal.getsignal(signal.SIGTERM)
    _, sig_loop = _mk_loop(max_steps=5)
    try:
        assert sig_loop.step() is True
        assert signal.getsignal(signal.SIGTERM) is signal.default_int_handler
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGTERM)
    finally:
        sig_loop.close()
    assert signal.getsignal(signal.SIGTERM) == prev_term

    # Main-thread tick 1 followed by worker-thread exhaustion keeps signal restoration on the main thread.
    h_clk, h_loop = _mk_loop(max_steps=2)
    assert h_loop.step() is True
    h_loop.pause()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert pool.submit(h_loop.step, 1).result() is True
        assert pool.submit(h_loop.step).result() is False
    assert h_clk.now().step_index == 2
    h_loop.close()
    assert signal.getsignal(signal.SIGTERM) == prev_term

    # Worker-thread tick 1 followed by main-thread tick 2 installs SIGTERM/SIGHUP on main takeover.
    w_clk, w_loop = _mk_loop(max_steps=5)
    w_loop.pause()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(w_loop.step, 1).result() is True
        assert w_clk.now().step_index == 1
        assert w_loop.step(1) is True
        assert signal.getsignal(signal.SIGTERM) is signal.default_int_handler
    finally:
        w_loop.close()
    assert signal.getsignal(signal.SIGTERM) == prev_term


def test_cancelled_standalone_step_during_setup_and_preroll_and_close_exclusion(warp_cpu) -> None:
    """Cancelled setup steps (including preroll) exit cleanly, and close() excludes concurrent controls."""
    for preroll in (False, True):
        entered = threading.Event()
        release = threading.Event()

        class _GateCtrl(Component):
            name = "ctrl"

            def __init__(
                self,
                *,
                late: bool = preroll,
                on_enter: threading.Event = entered,
                on_release: threading.Event = release,
            ) -> None:
                self._late = late
                self._on_enter = on_enter
                self._on_release = on_release
                self._polls = 0

            @property
            def attached(self) -> bool:
                return (not self._late) or self._polls >= 2

            def connect(self, links) -> None:
                self._on_enter.set()
                assert self._on_release.wait(timeout=5.0)

            def stages(self) -> list[Stage]:
                def _ex(_t) -> bool:
                    self._polls += 1
                    return self.attached

                return [Stage("exchange", "host", _ex)]

        clk, loop = _mk_loop(ctrl=_GateCtrl(), max_steps=5)
        loop.pause()
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(loop.step, 1)
            assert entered.wait(timeout=5.0)
            loop.resume()
            pause_fut = pool.submit(loop.pause)
            deadline = time.monotonic() + 5.0
            while not loop.paused and time.monotonic() < deadline:
                time.sleep(0.005)
            release.set()
            pause_fut.result(timeout=5.0)
            assert fut.result(timeout=5.0) is False
        assert clk.now().step_index == 0
        assert loop.step(1) is True
        assert clk.now().step_index == 1
        loop.close()

    # Concurrent reset_state() and step(1) fail cleanly while close() blocks in component teardown.
    in_close = threading.Event()
    release_close = threading.Event()

    class _SlowCloseCtrl(Component):
        name = "ctrl"

        def close(self) -> None:
            in_close.set()
            assert release_close.wait(timeout=5.0)

        def stages(self) -> list[Stage]:
            return [Stage("ctrl", "device", lambda _t: None)]

    _, cloop = _mk_loop(ctrl=_SlowCloseCtrl(), max_steps=10)
    cloop.pause()
    assert cloop.step(1) is True
    with ThreadPoolExecutor(max_workers=1) as pool:
        close_fut = pool.submit(cloop.close)
        assert in_close.wait(timeout=5.0)
        with pytest.raises(RuntimeError):
            cloop.reset_state((1.0, 0.0, 3.0))
        with pytest.raises(RuntimeError):
            cloop.step(1)
        assert cloop.step() is False
        release_close.set()
        close_fut.result(timeout=5.0)


def test_pause_step_resume_rtf_and_thread_safety(warp_cpu) -> None:
    """Pause/step/resume/set_rtf/stop work across run(), step-driven, preroll, free peers, and peer loss."""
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
        assert sd_loop.step(3) is True
        assert sd_clk.now().step_index == s0 + 3
        sd_loop.apply_wrench((10.0, 0.0, 0.0), duration_s=0.01)
        assert sd_loop.step(2) is True
        sd_loop.resume()
    finally:
        sd_loop.stop()
        sd_t.join(timeout=5.0)
        assert not sd_t.is_alive()

    peer = _TrackedPeer()
    ready = threading.Event()
    clock, loop = _mk_loop(rtf=0.001, peers=[peer])
    loop.on_tick = lambda _s, _t, n: ready.set() if n >= 1 else None
    t = threading.Thread(target=loop.run, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)
    time.sleep(0.03)  # ensure the loop thread is inside the 10 s throttle wait
    s_throttled = clock.now().step_index
    t_act = time.monotonic()
    loop.apply_wrench((1.0, 0.0, 0.0), duration_s=0.01)
    assert time.monotonic() - t_act < 0.5
    assert clock.now().step_index == s_throttled
    t_wake = time.monotonic()
    loop.set_rtf(1.0)
    loop.pause()
    assert time.monotonic() - t_wake < 1.0
    assert loop.paused and peer.stopped == 0
    frozen, t0 = clock.now().step_index, clock.now().sim_time
    assert loop.step(4) is True
    assert clock.now().step_index == frozen + 4
    assert clock.now().sim_time == pytest.approx(t0 + 0.04, abs=1e-9)
    loop.on_tick = lambda _s, _t, _n: loop.resume()
    assert loop.step(1) is True
    assert not loop.paused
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
    assert not t.is_alive() and peer.stopped == 1
    assert loop.step() is False
    with pytest.raises(RuntimeError, match="ended"):
        loop.step(1)

    for max_s in (1, 10):
        clk, lp = _mk_loop(ctrl=_LatePeerController(), max_steps=max_s)
        lp.on_tick = lambda _s, _t, _n, target=lp: target.resume()
        lp.pause()
        assert lp.step(1) is True
        assert clk.now().step_index == 1
        lp.close()

    # Deterministic terminal-tick peer death: park cleanly after tick 1, then step(1) triggers tick 2 failure.
    tp = _TrackedPeer()
    tp_errs: list[BaseException | None] = []
    tp_ready = threading.Event()
    tp_clk, lp_term = _mk_loop(peers=[tp], max_steps=2)

    def _term_hook(_s, _t, n: int) -> None:
        if n == 1:
            lp_term.pause()
            tp_ready.set()
        else:
            tp.dead = True

    lp_term.on_tick = _term_hook
    tp_t = threading.Thread(target=lambda: tp_errs.append(_capture_err(lp_term.run)), daemon=True)
    tp_t.start()
    assert tp_ready.wait(timeout=5.0)
    lp_term.pause()  # wait until the worker parks at the tick-1 boundary before driving tick 2
    assert tp_clk.now().step_index == 1
    with pytest.raises(RuntimeError):
        lp_term.step(1)
    tp_t.join(timeout=5.0)
    assert not tp_t.is_alive()
    assert isinstance(tp_errs[0], RunError)

    free_peer = _TrackedPeer(clock="free")
    _, lp_free = _mk_loop(rtf=1.0, peers=[free_peer])
    for bad in (None, 2.0, 0.5):
        with pytest.raises(ValueError, match="free"):
            lp_free.set_rtf(bad)
    lp_free.set_rtf(1.0)
    lp_free.close()

    class _NoRtfClock:
        dt = 0.01

        def now(self) -> SimTime:
            return SimTime(0, 0)

        def advance(self) -> SimTime:
            return SimTime(0, 0)

        def throttle(self) -> None:
            return None

    lp_no_rtf = Loop(
        clock=_NoRtfClock(),  # type: ignore[arg-type]
        physics=_free_box_physics("cpu", dt=0.01),
        sensors=[],
        controllers=[_NoopCtrl()],
    )
    with pytest.raises(NotImplementedError):
        lp_no_rtf.set_rtf(1.0)
    lp_no_rtf.close()

    d_peer = _TrackedPeer()
    err_box: list[BaseException | None] = []
    _, lp_dead = _mk_loop(peers=[d_peer], max_steps=100)
    d_ready = _park_on_first_tick(lp_dead)
    dt_t = threading.Thread(target=lambda: err_box.append(_capture_err(lp_dead.run)), daemon=True)
    dt_t.start()
    assert d_ready.wait(timeout=5.0)
    lp_dead.pause()
    d_peer.dead = True
    dt_t.join(timeout=5.0)
    assert not dt_t.is_alive()
    assert isinstance(err_box[0], RunError)


def test_wrench_substep_exact_period_and_semi_implicit_preserves_other_envs(warp_cpu) -> None:
    """Three substeps over 0.004 s leave zero residual wrench, and SemiImplicit reset preserves env 1."""
    _, lp3 = _mk_loop(dt=0.004, max_steps=10, physics_substeps=3)
    lp3.pause()
    assert lp3.step(1) is True
    lp3.reset_state((0.0, 0.0, 5.0))
    lp3.apply_wrench((20.0, 0.0, 0.0), duration_s=0.004)
    assert lp3.step(1) is True
    sig = f"vehicle/body/{lp3.physics.base_body}"
    vx1 = float(lp3.signals[sig].read().linear_velocity[0])
    assert int(lp3.physics._ext_wrench_rem_ns.numpy()[0]) == 0
    assert lp3.step(1) is True
    assert float(lp3.signals[sig].read().linear_velocity[0]) == pytest.approx(vx1, abs=1e-6)
    lp3.close()

    # Replicated two-env SemiImplicit model: resetting env 0 preserves env 1 bodies and stored joint slices.
    vb = newton.ModelBuilder()
    vb.add_shape_box(vb.add_body(xform=(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0)), hx=0.1, hy=0.1, hz=0.1)
    vb.gravity = (0.0, 0.0, -9.81)
    b = newton.ModelBuilder()
    b.replicate(vb, 2, spacing=(3.0, 0.0, 0.0))
    b.gravity = (0.0, 0.0, -9.81)
    phys = NewtonPhysics(
        model=b.finalize(),
        cfg={"physics": {"dt": 0.01, "solver": "semi_implicit", "contacts": False}},
        num_envs=2,
    )
    phys.reset()
    for _ in range(10):
        phys.clear_forces(phys.state0)
        phys.step(phys.state0, 0.01)
    env1_q = phys.state0.body_q.numpy()[1].copy()
    env1_qd = phys.state0.body_qd.numpy()[1].copy()
    env1_jq = phys.state0.joint_q.numpy()[7:14].copy()
    env1_jqd = phys.state0.joint_qd.numpy()[6:12].copy()
    assert env1_q[2] < 1.98
    phys.set_base_pose_twist((5.0, 0.0, 4.0), linear_velocity=(1.0, 0.0, 0.0), env_id=0)
    np.testing.assert_allclose(phys.state0.body_q.numpy()[1], env1_q, atol=1e-6)
    np.testing.assert_allclose(phys.state0.body_qd.numpy()[1], env1_qd, atol=1e-6)
    np.testing.assert_allclose(phys.state0.joint_q.numpy()[7:14], env1_jq, atol=1e-6)
    np.testing.assert_allclose(phys.state0.joint_qd.numpy()[6:12], env1_jqd, atol=1e-6)
    np.testing.assert_allclose(phys.state0.body_q.numpy()[0, :3], (5.0, 0.0, 4.0), atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_reset_state_and_apply_wrench_cpu_and_cuda(device: str, tmp_path) -> None:
    """reset_state persists across steps (including offset + CoM bodies) and wrench delivers exact world impulse."""
    dt = 0.004
    with wp.ScopedDevice(device):
        phys = _free_box_physics(device, dt=dt)
        loop = Loop(clock=Clock(dt), physics=phys, sensors=[], controllers=[_NoopCtrl()], max_steps=200)
        ready = _park_on_first_tick(loop)
        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        try:
            assert ready.wait(timeout=5.0)
            loop.pause()
            assert (not device.startswith("cuda")) or (loop.engine.graphs is not None)
            loop.reset_state((1.5, -2.0, 4.0), (0.0, 0.0, 2.0, 2.0), (3.0, -1.0, 0.5), (0.0, 1.5, 2.5))
            sig = f"vehicle/body/{phys.base_body}"
            p0 = loop.signals[sig].read()
            np.testing.assert_allclose(
                (*p0.position, *p0.orientation, *p0.linear_velocity, *p0.angular_velocity),
                (1.5, -2.0, 4.0, 0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5), 3.0, -1.0, 0.5, 0.0, 1.5, 2.5),
                atol=1e-4,
            )
            assert loop.step(2) is True
            p1 = loop.signals[sig].read()
            assert p1.position[0] > 1.52
            assert p1.linear_velocity[0] == pytest.approx(3.0, abs=1e-3)
            assert p1.angular_velocity[1] == pytest.approx(1.5, abs=1e-3)
            assert p1.angular_velocity[2] == pytest.approx(2.5, abs=1e-3)
            loop.reset_state((0.0, 0.0, 5.0), (0.0, 0.0, 1.0, 1.0))
            b_idx = phys.base_body_index
            dur = 4.5 * dt
            mass = 1.0 / float(phys.model.body_inv_mass.numpy()[b_idx])
            i_yy = 1.0 / float(phys.model.body_inv_inertia.numpy()[b_idx][1, 1])
            loop.apply_wrench((20.0, 0.0, 0.0), (0.0, 1.2, 0.0), duration_s=dur)
            assert loop.step(5) is True
            w = loop.signals[sig].read()
            assert float(w.linear_velocity[0]) == pytest.approx(20.0 * dur / mass, rel=2e-2)
            assert abs(float(w.linear_velocity[1])) < 1e-4
            assert float(w.angular_velocity[1]) == pytest.approx(1.2 * dur / i_yy, rel=2e-2)
            assert abs(float(w.angular_velocity[0])) < 1e-4
            assert loop.step(5) is True
            c = loop.signals[sig].read()
            assert float(c.linear_velocity[0]) == pytest.approx(float(w.linear_velocity[0]), abs=1e-4)
            assert float(c.angular_velocity[1]) == pytest.approx(float(w.angular_velocity[1]), abs=1e-4)
            for bad in (
                lambda: loop.reset_state((float("nan"), 0.0, 1.0)),
                lambda: loop.reset_state((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0)),
                lambda: loop.apply_wrench((1.0, 0.0, 0.0), duration_s=0.0),
            ):
                with pytest.raises(ValueError):
                    bad()
        finally:
            loop.stop()
            t.join(timeout=5.0)
            assert not t.is_alive()

        # Offset base body (pendulum arm) and nonzero-CoM body (quad camera) persist across steps on CPU & CUDA.
        pytest.importorskip("pxr")
        from tests.physics.test_generic_physics import _author_pendulum
        from tests.vehicle import quad

        tag = device.replace(":", "_")
        pcfg = {
            "vehicle": {"usd_path": str(_author_pendulum(tmp_path / f"pend_{tag}.usda"))},
            "physics": {"dt": dt, "solver": "mujoco", "contacts": False, "spawn": {"pos": (0.0, 0.0, 2.0)}},
        }
        pend = NewtonPhysics(vehicle_usd=VehicleUsd(pcfg["vehicle"]), cfg=pcfg, initial_joint_qd={6: 3.0})
        pend.set_base_index(1)
        ploop = Loop(clock=Clock(dt), physics=pend, sensors=[], controllers=[_NoopCtrl()], max_steps=100)
        p_ready = _park_on_first_tick(ploop)
        pt = threading.Thread(target=ploop.run, daemon=True)
        pt.start()
        try:
            assert p_ready.wait(timeout=5.0)
            ploop.pause()
            assert (not device.startswith("cuda")) or (ploop.engine.graphs is not None)
            ploop.reset_state((1.0, -2.0, 4.0), (0.0, 0.0, 1.0, 1.0), (2.0, -1.0, 0.5), (0.0, 1.5, 2.5))
            psig = f"vehicle/body/{pend.base_body}"
            q0 = ploop.signals[psig].read()
            np.testing.assert_allclose(
                (*q0.position, *q0.orientation, *q0.linear_velocity, *q0.angular_velocity),
                (1.0, -2.0, 4.0, 0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5), 2.0, -1.0, 0.5, 0.0, 1.5, 2.5),
                atol=1e-4,
            )
            assert ploop.step(2) is True
            q1 = ploop.signals[psig].read()
            assert q1.position[0] > 1.01 and abs(q1.position[2] - 4.0) < 0.05
        finally:
            ploop.stop()
            pt.join(timeout=5.0)
            assert not pt.is_alive()

        qcfg = {
            "vehicle": {"usd_path": str(quad.author(tmp_path / f"quad_{tag}.usda", camera=True))},
            "physics": {"dt": dt, "solver": "mujoco", "contacts": False, "spawn": {"pos": (0.0, 0.0, 2.0)}},
        }
        qphys = NewtonPhysics(vehicle_usd=VehicleUsd(qcfg["vehicle"]), cfg=qcfg)
        qphys.set_base_index(qphys._body_keys.index("camera"))
        qloop = Loop(clock=Clock(dt), physics=qphys, sensors=[], controllers=[_NoopCtrl()], max_steps=100)
        q_ready = _park_on_first_tick(qloop)
        qt = threading.Thread(target=qloop.run, daemon=True)
        qt.start()
        try:
            assert q_ready.wait(timeout=5.0)
            qloop.pause()
            assert (not device.startswith("cuda")) or (qloop.engine.graphs is not None)
            qloop.reset_state((0.0, 0.0, 2.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            csig = f"vehicle/body/{qphys.base_body}"
            c0 = qloop.signals[csig].read()
            np.testing.assert_allclose((*c0.linear_velocity, *c0.angular_velocity), (0.0, 0.0, 0.0, 0.0, 0.0, 1.0), atol=1e-5)  # fmt: skip
            assert qloop.step(2) is True
            c1 = qloop.signals[csig].read()
            assert abs(float(c1.linear_velocity[0])) < 1e-3
            assert abs(float(c1.linear_velocity[1])) < 1e-3
            assert float(c1.angular_velocity[2]) == pytest.approx(1.0, abs=1e-2)
        finally:
            qloop.stop()
            qt.join(timeout=5.0)
            assert not qt.is_alive()
