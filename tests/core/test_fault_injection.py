"""Tests for signal fault injection (`sim.inject` and `FaultTable`, #465) over Global Positioning System (GPS) and other signals."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import nexus_uav as nx
from nexus_uav._src.core import Component, Loop
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.faults import FAULT_OFF, FAULT_OFFSET, FAULT_OK, FAULT_SET, FAULT_STUCK
from nexus_uav._src.core.interfaces import Stage
from nexus_uav._src.core.schema import GpsSample, Image, ImuSample, PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.recording import Recorder
from tests.conftest import sim_from_loop


@wp.kernel
def _write_gps_sample(
    time: wp.array(dtype=wp.float64),
    step_out: wp.array(dtype=wp.int32),
    out: wp.array(dtype=GpsSample),
    period_ticks: int,
):
    c = step_out[0]
    step_out[0] = c + 1
    if period_ticks > 1 and (c % period_ticks) != 0:
        return
    t = time[0]
    s = GpsSample()
    s.time = t
    s.lat = wp.float64(47.0) + t * wp.float64(1e-4)
    s.lon = wp.float64(-122.0)
    s.alt = wp.float64(100.0) + t * wp.float64(2.0)
    s.velocity = wp.vec3(1.0, 2.0, -0.5)
    s.ground_speed = wp.sqrt(5.0)
    s.fix_type = 3
    out[0] = s


@wp.kernel
def _write_imu_sample(time: wp.array(dtype=wp.float64), out: wp.array(dtype=ImuSample)):
    t = time[0]
    s = ImuSample()
    s.time = t
    s.accel = wp.vec3(wp.float32(t), 0.0, -9.81)
    s.gyro = wp.vec3(0.0, wp.float32(wp.float64(2.0) * t), 0.0)
    out[0] = s


@wp.kernel
def _write_pose(time: wp.array(dtype=wp.float64), out: wp.array(dtype=PoseTwist)):
    t = time[0]
    p = PoseTwist()
    p.position = wp.vec3(0.0, 0.0, wp.float32(wp.float64(10.0) + t))
    p.orientation = wp.quat_identity()
    p.linear_velocity = wp.vec3(0.0, 0.0, 1.0)
    p.angular_velocity = wp.vec3(0.0, 0.0, 0.0)
    out[0] = p


@wp.kernel
def _scale_bus(bus: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
    out[0] = bus[0] * wp.float32(0.5)


class _StubPhysics:
    base_body = "body"
    num_envs = 1

    def __init__(self) -> None:
        self.time = Signal("time", wp.float64, shape=(1,))
        self.body = Signal("body/body", PoseTwist, shape=(1,))

    def reset(self):
        return object()

    def stages(self) -> list[Stage]:
        return [
            Stage("clear", "device", lambda _tick: None),
            Stage("step", "device", lambda _tick: None),
            Stage(
                "state",
                "device",
                lambda _tick: wp.launch(_write_pose, dim=1, inputs=(self.time.buffer, self.body.buffer)),
                reads=(self.time,),
                writes=(self.body,),
            ),
        ]


class _FakeGps(Component):
    name = "gps"

    def __init__(self, *, period_ticks: int = 1) -> None:
        self.period_ticks = period_ticks
        self.time = Signal("time", wp.float64, shape=(1,))
        self.out = Signal("gps", GpsSample, shape=(1,))
        self._steps = wp.zeros(1, dtype=wp.int32)

    def stages(self) -> list[Stage]:
        return [
            Stage(
                "gps",
                "device",
                lambda _tick: wp.launch(
                    _write_gps_sample,
                    dim=1,
                    inputs=(self.time.buffer, self._steps, self.out.buffer, self.period_ticks),
                ),
                reads=(self.time,),
                writes=(self.out,),
            )
        ]


class _FakeImu(Component):
    name = "imu"

    def __init__(self) -> None:
        self.time = Signal("time", wp.float64, shape=(1,))
        self.out = Signal("imu", ImuSample, shape=(1,))

    def stages(self) -> list[Stage]:
        return [
            Stage(
                "imu",
                "device",
                lambda _tick: wp.launch(_write_imu_sample, dim=1, inputs=(self.time.buffer, self.out.buffer)),
                reads=(self.time,),
                writes=(self.out,),
            )
        ]


class _FakeEsc(Component):
    name = "esc"

    def __init__(self, bus_voltage: float = 22.2) -> None:
        self.bus_voltage = Signal(
            "bus_voltage",
            wp.float32,
            shape=(1,),
            default=np.array([bus_voltage], dtype=np.float32),
        )
        self.voltage = Signal("voltage", wp.float32, shape=(1,))

    def stages(self) -> list[Stage]:
        return [
            Stage(
                "esc",
                "device",
                lambda _tick: wp.launch(_scale_bus, dim=1, inputs=(self.bus_voltage.buffer, self.voltage.buffer)),
                reads=(self.bus_voltage,),
                writes=(self.voltage,),
            )
        ]


class _FakeCamera(Component):
    name = "cam"

    def __init__(self) -> None:
        self.out = Signal("camera", Image)
        self._count = 0

    def stages(self) -> list[Stage]:
        def _run(tick) -> None:
            self._count += 1
            frame = np.full((2, 2, 3), self._count, dtype=np.uint8)
            self.out.write(Image(time=float(tick.t.sim_time), pixels=frame))

        return [Stage("cam", "host", _run, writes=(self.out,))]


class _NoopController(Component):
    name = "ctrl"

    def __init__(self) -> None:
        self.controls = Signal("controls", wp.float32, shape=(1, 1))

    def stages(self) -> list[Stage]:
        return [Stage("ctrl", "device", lambda _tick: None, writes=(self.controls,))]


def _make_sim(
    *,
    gps_period: int = 1,
    camera: bool = False,
    staging: int | None = None,
    sink: object | None = None,
    extra_sensors: list[Component] | None = None,
    controller: Component | None = None,
) -> nx.Sim:
    sensors: list[Component] = [_FakeGps(period_ticks=gps_period), _FakeImu()]
    if camera:
        sensors.append(_FakeCamera())
    if extra_sensors:
        sensors.extend(extra_sensors)
    loop = Loop(
        clock=Clock(dt=0.1),
        physics=_StubPhysics(),
        commands=[_FakeEsc()],
        sensors=sensors,
        controllers=[controller or _NoopController()],
        recorder=Recorder() if staging is None else Recorder(staging=staging),
        sink=sink,
    )
    return sim_from_loop(loop)


@pytest.mark.usefixtures("warp_cpu")
def test_gps_offset_stuck_after_offset_off_and_ok_on_rate_decimated_sensor() -> None:
    """Rate-decimated GPS applies bias+rate without double-applying, latches clean on stuck, freezes time on off."""
    gps_path = "vehicle/sensors/gps/gps"
    with _make_sim(gps_period=2) as sim:
        sim.start()
        assert "faults/active" not in sim  # zero recorder overhead before first fault

        # Step a few clean ticks first.
        sim.step()
        sim.step()
        clean_before = sim.read(gps_path)
        t_inject = sim.time

        # Offset with constant bias + linear altitude drift rate.
        sim.inject(gps_path, "offset", bias={"alt": 5.0}, rate={"alt": -1.0})
        assert "faults/active" in sim
        sim.step()  # tick where GPS might or might not be due
        sim.step()  # next due tick guaranteed within 2 steps
        s1 = sim.read(gps_path)
        expected_alt = 100.0 + 2.0 * s1.time + 5.0 - 1.0 * max(0.0, s1.time - t_inject)
        assert s1.alt == pytest.approx(expected_alt, abs=1e-5)

        # Non-due tick must not double-apply the bias.
        sim.step()
        s2 = sim.read(gps_path)
        expected_alt_2 = 100.0 + 2.0 * s2.time + 5.0 - 1.0 * max(0.0, s2.time - t_inject)
        assert s2.alt == pytest.approx(expected_alt_2, abs=1e-5)

        # Switching offset -> stuck latches the clean sample, not the offset one, and advances time.
        clean_alt_at_latch = 100.0 + 2.0 * s2.time
        sim.inject(gps_path, "stuck")
        sim.step()
        sim.step()
        s_stuck = sim.read(gps_path)
        assert s_stuck.time > s2.time
        assert s_stuck.alt == pytest.approx(clean_alt_at_latch, abs=1e-5)

        # Off holds both values and sample time frozen.
        sim.inject(gps_path, "off")
        sim.step()
        frozen_t = sim.read(gps_path).time
        sim.step()
        sim.step()
        s_off = sim.read(gps_path)
        assert s_off.time == pytest.approx(frozen_t, abs=1e-9)

        # Mode 'ok' restores clean live samples immediately.
        sim.inject(gps_path, "ok")
        sim.step()
        sim.step()
        s_ok = sim.read(gps_path)
        assert s_ok.time > frozen_t
        assert s_ok.alt == pytest.approx(100.0 + 2.0 * s_ok.time, abs=1e-5)

        # Fault history is row-aligned from tick 0 through the end of the run.
        fault_rows = sim["faults/active"].history()
        body_rows = sim["vehicle/body/body"].history()
        assert len(fault_rows) == len(body_rows)
        modes = fault_rows[gps_path]
        assert modes[0] == FAULT_OK
        assert FAULT_OFFSET in modes
        assert FAULT_STUCK in modes
        assert FAULT_OFF in modes
        assert modes[-1] == FAULT_OK
        assert clean_before.alt == pytest.approx(100.0 + 2.0 * clean_before.time, abs=1e-5)


@pytest.mark.usefixtures("warp_cpu")
def test_unwritten_defaulted_input_bus_voltage_set_and_restore() -> None:
    """An unwritten defaulted input (ESC bus_voltage) switches to 0 V and restores cleanly."""
    bus_path = "vehicle/commands/esc/bus_voltage"
    volt_path = "vehicle/commands/esc/voltage"
    with _make_sim() as sim:
        sim.start()
        assert float(sim.read(volt_path)) == pytest.approx(11.1, abs=1e-4)

        sim.inject(bus_path, "set", value=0.0)
        sim.step()
        assert float(sim.read(bus_path)) == pytest.approx(0.0, abs=1e-6)
        assert float(sim.read(volt_path)) == pytest.approx(0.0, abs=1e-6)

        sim.inject(bus_path, "ok")
        sim.step()
        assert float(sim.read(bus_path)) == pytest.approx(22.2, abs=1e-4)
        assert float(sim.read(volt_path)) == pytest.approx(11.1, abs=1e-4)

        fault_modes = sim["faults/active"].history()[bus_path]
        assert FAULT_SET in fault_modes and fault_modes[-1] == FAULT_OK


@pytest.mark.usefixtures("warp_cpu")
def test_host_camera_signal_off_and_stuck() -> None:
    """Host signals (camera frames) support off (suppress writes) and stuck (frozen pixels, fresh time)."""
    cam_path = "vehicle/sensors/cam/camera"
    with _make_sim(camera=True) as sim:
        sim.start()
        sim.step()
        f1 = sim.read(cam_path)
        assert f1 is not None
        val1 = int(f1.pixels[0, 0, 0])

        sim.inject(cam_path, "stuck")
        sim.step()
        f_stuck = sim.read(cam_path)
        assert f_stuck.time > f1.time
        assert int(f_stuck.pixels[0, 0, 0]) == val1

        sim.inject(cam_path, "off")
        sim.step()
        f_off_a = sim.read(cam_path)
        sim.step()
        f_off_b = sim.read(cam_path)
        assert f_off_b.time == pytest.approx(f_off_a.time, abs=1e-9)
        assert int(f_off_b.pixels[0, 0, 0]) == int(f_off_a.pixels[0, 0, 0])

        sim.inject(cam_path, "ok")
        sim.step()
        f_ok = sim.read(cam_path)
        assert f_ok.time > f_off_b.time
        assert int(f_ok.pixels[0, 0, 0]) > val1

        # Mutating a published stuck frame's pixel buffer in place must not corrupt the private latch.
        sim.inject(cam_path, "stuck")
        sim.step()
        published = sim.read(cam_path)
        orig_val = int(published.pixels[0, 0, 0])
        published.pixels.fill(255)
        sim.step()
        assert int(sim.read(cam_path).pixels[0, 0, 0]) == orig_val

        # Cleared writerless signals defer restore to the next tick and preserve later Signal.write updates.
        bus_path = "vehicle/commands/esc/bus_voltage"
        sim.inject(bus_path, "set", value=10.0)
        sim.step()
        assert float(sim.read(bus_path)) == pytest.approx(10.0, abs=1e-5)
        sim.inject(bus_path, "ok")
        # Next-tick contract: before stepping, the buffer still reflects the prior tick's faulted value.
        assert float(sim.read(bus_path)) == pytest.approx(10.0, abs=1e-5)
        sim.step()
        assert float(sim.read(bus_path)) == pytest.approx(22.2, abs=1e-5)
        sim._orch.engine.signals[bus_path].write(np.array([20.0], dtype=np.float32))
        sim.step()
        assert float(sim.read(bus_path)) == pytest.approx(20.0, abs=1e-5)
        sim.inject(bus_path, "offset", bias=-2.0)
        sim.step()
        assert float(sim.read(bus_path)) == pytest.approx(18.0, abs=1e-5)
        sim.inject(bus_path, "ok")
        assert float(sim.read(bus_path)) == pytest.approx(18.0, abs=1e-5)
        sim.step()
        assert float(sim.read(bus_path)) == pytest.approx(20.0, abs=1e-5)


@pytest.mark.usefixtures("warp_cpu")
def test_inject_errors_unknown_path_plant_truth_and_unsupported_mode() -> None:
    """Unknown paths raise KeyError, plant truth raises ValueError, unsupported modes raise TypeError naming the type."""
    with _make_sim(camera=True) as sim:
        sim.start()
        with pytest.raises(KeyError):
            sim.inject("vehicle/sensors/missing/gps", "off")
        with pytest.raises(ValueError, match="plant truth"):
            sim.inject("vehicle/body/body", "off")
        with pytest.raises(ValueError, match="unknown fault mode"):
            sim.inject("vehicle/sensors/imu/imu", "explode")
        with pytest.raises(TypeError, match="ImuSample"):
            sim.inject("vehicle/sensors/imu/imu", "set", value=1.0)
        with pytest.raises(TypeError, match="ImuSample"):
            sim.inject("vehicle/sensors/imu/imu", "offset", bias={"accel": 1.0})
        with pytest.raises(TypeError, match="Image"):
            sim.inject("vehicle/sensors/cam/camera", "offset", bias=1.0)
        with pytest.raises(ValueError, match="bogus"):
            sim.inject("vehicle/sensors/gps/gps", "offset", rate={"bogus": 1.0})
        # Failed injections never mutate the ring or tap faults/active.
        assert "faults/active" not in sim


@pytest.mark.usefixtures("warp_cpu")
def test_clock_wired_defaulted_input_is_not_injectable() -> None:
    """Clock buffers stay in ``written_buffers`` so a defaulted ``time`` input can't mutate the run clock."""

    class _ClockReader(Component):
        name = "reader"

        def __init__(self) -> None:
            self.time = Signal("time", wp.float64, shape=(1,), default=np.array([0.0], dtype=np.float64))

        def stages(self) -> list[Stage]:
            return [Stage("reader", "device", lambda _tick: None, reads=(self.time,))]

    with _make_sim(extra_sensors=[_ClockReader()]) as sim:
        sim.start()
        with pytest.raises(KeyError):
            sim.inject("vehicle/sensors/reader/time", "set", value=99.0)


@pytest.mark.usefixtures("warp_cpu")
def test_late_fault_after_block_drain_flushes_all_rows_and_updates_rerun_blueprint(tmp_path) -> None:
    """First fault after a drained staging block writes rows ``[0, N)`` to the sink and updates the blueprint."""
    pytest.importorskip("rerun")
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging.rerun_logging import RerunRecordingSink

    rrd_path = tmp_path / "late_fault.rrd"
    sink = RerunRecordingSink(record_to_rrd=str(rrd_path), serve=False)
    gps_path = "vehicle/sensors/gps/gps"
    with _make_sim(staging=4, sink=sink) as sim:
        sim.start()
        # Step past block 0 drain (staging=4) so self._written > 0 before the first fault.
        for _ in range(5):
            sim.step()
        assert sim._orch._written >= 4
        sim.inject(gps_path, "off")
        for _ in range(3):
            sim.step()
        total_rows = len(sim[gps_path].history())
        assert len(sim["faults/active"].history()) == total_rows

    assert sink._recording is not None and "faults/active" in sink._recording
    entity = f"/sim/faults/active/{gps_path}"
    written_rows = sum(
        chunk.num_rows
        for chunk in RrdReader(str(rrd_path)).stream()
        if chunk.entity_path == entity and not chunk.is_static
    )
    assert written_rows == total_rows


@pytest.mark.gpu
def test_mid_run_cuda_graph_recapture_multi_segment_bus_and_host_camera() -> None:
    """On CUDA, first inject re-captures only changed segments, preserving untouched graphs, bus defaults, and host cameras."""
    gps_path = "vehicle/sensors/gps/gps"
    bus_path = "vehicle/commands/esc/bus_voltage"
    cam_path = "vehicle/sensors/cam/camera"
    with wp.ScopedDevice("cuda"):
        with _make_sim(camera=True) as sim:
            sim.start()
            assert sim._orch.engine.captured
            assert len([g for g in (sim._orch.engine.graphs or ()) if g is not None]) >= 2
            sim.step()
            sim.step()

            sim.inject(gps_path, "offset", bias={"alt": 10.0})
            graphs_after_gps = list(sim._orch.engine.graphs or ())
            sim.step()
            s1 = sim.read(gps_path)
            assert s1.alt == pytest.approx(100.0 + 2.0 * s1.time + 10.0, abs=1e-4)

            # Updating offset or switching to off/ok must reuse the exact same captured graph objects.
            sim.inject(gps_path, "offset", bias={"alt": -3.0})
            assert list(sim._orch.engine.graphs or ()) == graphs_after_gps
            sim.step()
            s2 = sim.read(gps_path)
            assert s2.alt == pytest.approx(100.0 + 2.0 * s2.time - 3.0, abs=1e-4)

            # Faulting another already-tapped sensor in segment 0 preserves the untouched second device segment.
            sim.inject("vehicle/sensors/imu/imu", "off")
            graphs_after_imu = list(sim._orch.engine.graphs or ())
            assert graphs_after_imu[-1] is graphs_after_gps[-1]

            # Faulting an unwritten defaulted input re-captures segment 0 and record, preserving pre-fault defaults.
            sim.inject(bus_path, "set", value=12.0)
            sim.step()
            assert float(sim.read("vehicle/commands/esc/voltage")) == pytest.approx(6.0, abs=1e-4)
            bus_hist = sim[bus_path].history()["bus_voltage"]
            assert np.allclose(bus_hist[:-1], 22.2, atol=1e-4)
            assert float(bus_hist[-1]) == pytest.approx(12.0, abs=1e-4)
            sim.inject(bus_path, "ok")
            sim.step()
            assert float(sim.read("vehicle/commands/esc/voltage")) == pytest.approx(11.1, abs=1e-4)

            # Host camera stuck/off/ok on CUDA preserves the captured device graphs.
            f_live = sim.read(cam_path)
            sim.inject(cam_path, "stuck")
            sim.step()
            f_stuck = sim.read(cam_path)
            assert f_stuck.time > f_live.time
            assert int(f_stuck.pixels[0, 0, 0]) == int(f_live.pixels[0, 0, 0])
            sim.inject(cam_path, "ok")
            sim.step()
            assert int(sim.read(cam_path).pixels[0, 0, 0]) > int(f_live.pixels[0, 0, 0])

            sim.inject(gps_path, "off")
            sim.step()
            t_frozen = sim.read(gps_path).time
            sim.step()
            assert sim.read(gps_path).time == pytest.approx(t_frozen, abs=1e-9)

            sim.inject(gps_path, "ok")
            sim.step()
            s_ok = sim.read(gps_path)
            assert s_ok.time > t_frozen
            assert s_ok.alt == pytest.approx(100.0 + 2.0 * s_ok.time, abs=1e-4)


@pytest.mark.usefixtures("warp_cpu")
def test_host_identity_preserved_unhashable_stage_capture_rollback_and_sink_prefix_errors(monkeypatch) -> None:
    """Covers host object identity across idle ticks, unhashable Stage callables, capture rollback, failed prefix flush, and struct overrides."""
    import dataclasses

    @dataclasses.dataclass
    class _MutableStageFn:
        count: int = 0

        def __call__(self, _tick) -> None:
            self.count += 1

    class _OnceWriter(Component):
        name = "plan"

        def __init__(self) -> None:
            self.out = Signal("ref", object)
            self._wrote = False
            self._fn = _MutableStageFn()

        def stages(self) -> list[Stage]:
            def _run(tick) -> None:
                self._fn(tick)
                if not self._wrote:
                    self._wrote = True
                    self.out.write({"id": 1})

            return [Stage("plan", "host", _run, writes=(self.out,))]

    class _UnhashableDevice(Component):
        name = "u"

        def __init__(self) -> None:
            self._fn = _MutableStageFn()

        def stages(self) -> list[Stage]:
            return [Stage("u", "device", self._fn)]

    ref_path = "vehicle/sensors/plan/ref"
    with _make_sim(extra_sensors=[_OnceWriter(), _UnhashableDevice()]) as sim:
        sim.start()
        sim.step()
        obj_initial = sim.read(ref_path)
        writes_initial = sim._orch.engine.signals[ref_path].buffer.writes
        sim.inject(ref_path, "off")
        sim.step()
        obj_off = sim.read(ref_path)
        assert obj_off == obj_initial
        assert obj_off is not obj_initial  # entering off publishes a detached snapshot immediately
        assert sim._orch.engine.signals[ref_path].buffer.writes == writes_initial
        sim.step()
        assert sim.read(ref_path) is obj_off
        sim.inject(ref_path, "ok")
        sim.step()
        obj_ok = sim.read(ref_path)
        assert obj_ok == obj_initial
        sim.step()
        assert sim.read(ref_path) is obj_ok
        assert obj_ok == obj_initial

        # Simulate a failed CUDA re-capture: rollback leaves the engine steppable and retryable.
        gps_path = "vehicle/sensors/gps/gps"
        orig_capture = sim._orch.engine._capture_segments

        def _fail_once(*args, **kwargs):
            raise RuntimeError("simulated capture failure")

        monkeypatch.setattr(sim._orch.engine, "_capture_segments", _fail_once)
        with pytest.raises(RuntimeError, match="simulated capture failure"):
            sim.inject(gps_path, "off")
        assert gps_path not in sim._orch.engine._fault_table.slots
        assert "faults/active" in sim  # already tapped from ref_path earlier
        monkeypatch.setattr(sim._orch.engine, "_capture_segments", orig_capture)
        sim.inject(gps_path, "off")
        sim.step()

    # Failed late-history prefix write still attempts ordinary block and avoids duplicating [0, 8) at teardown.
    calls: list[tuple[frozenset[str], int, int | None]] = []
    failed_once = False

    class _FlakySink:
        def on_start(self, *, settings=None, sensors=()) -> None:
            pass

        def write_block(self, histories, start: int, stop: int | None = None) -> None:
            nonlocal failed_once
            keys = frozenset(histories)
            calls.append((keys, start, stop))
            if not failed_once and keys == frozenset({"faults/active"}) and start == 0:
                failed_once = True
                raise RuntimeError("prefix write failed")

        def log_frame(self, path: str, frame, *, metadata=None) -> None:
            pass

        def on_stop(self, *, stats=None, sim_time=None) -> None:
            pass

        def artifacts(self) -> dict:
            return {}

    with _make_sim(staging=4, sink=_FlakySink()) as sim:
        sim.start()
        for _ in range(4):
            sim.step()
        sim.inject("vehicle/sensors/gps/gps", "off")
        # Step until block [4, 8) flushes: late prefix fails, ordinary [4, 8) still runs, error propagates.
        with pytest.raises(RuntimeError, match="prefix write failed"):
            for _ in range(5):
                sim.step()
    assert any(start == 4 and stop == 8 and "vehicle/sensors/gps/gps" in keys for keys, start, stop in calls)
    # Teardown must never re-submit the failed [0, 8) prefix for faults/active.
    assert sum(1 for keys, start, _ in calls if keys == frozenset({"faults/active"}) and start == 0) == 1

    # Structured field override rejects duplicate names and wrong widths.
    rec = Recorder()
    sig = Signal("gps", GpsSample, shape=(1,))
    sig.buffer = wp.zeros((1,), dtype=GpsSample)
    with pytest.raises(ValueError, match="duplicate"):
        rec.tap("s/gps", sig, fields=(("alt", 1), ("alt", 1)))
    with pytest.raises(ValueError, match="width"):
        rec.tap("s/gps", sig, fields=(("velocity", 1),))


@pytest.mark.usefixtures("warp_cpu")
@pytest.mark.xdist_group("px4_ports")
def test_px4_fake_gps_altitude_drift_preserves_hil_state_quaternion_and_plant_truth(tmp_path) -> None:
    """Issue #465 first case: GPS altitude drift moves HIL_GPS while HIL_STATE_QUATERNION and plant truth stay clean."""
    pytest.importorskip("pymavlink")
    from nexus_uav import Sim
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    with Sim(
        "astro_max_base",
        scene="empty",
        preset="sitl",
        device="cpu",
        log=False,
        peers=[Px4Fake()],
        run_dir=tmp_path / "run",
    ) as sim:
        sim.start()
        px4 = next(p for p in sim._orch.peers if isinstance(p, Px4Fake))
        for _ in range(15):
            sim.step()
        base_gps_alt = px4.last["HIL_GPS"].alt / 1000.0
        base_truth_alt = px4.last["HIL_STATE_QUATERNION"].alt / 1000.0
        assert base_gps_alt == pytest.approx(base_truth_alt, abs=0.05)

        sim.inject("vehicle/sensors/gps/gps", "offset", bias={"alt": 10.0}, rate={"alt": 2.0})
        t_inject = sim.time

        def _wait_fresh_gps() -> tuple[float, float, float, float]:
            prev_n = px4.received["HIL_GPS"]
            for _ in range(100):
                sim.step()
                if px4.received["HIL_GPS"] > prev_n:
                    gps_alt_m = px4.last["HIL_GPS"].alt / 1000.0
                    truth_alt_m = px4.last["HIL_STATE_QUATERNION"].alt / 1000.0
                    plant_z_m = float(sim[f"vehicle/body/{sim.base_body}"].history()["position"][-1, 2])
                    return float(px4.last["HIL_GPS"].time_usec) / 1e6, gps_alt_m, truth_alt_m, plant_z_m
            raise AssertionError("no fresh HIL_GPS received")

        t1, gps1, truth1, z1 = _wait_fresh_gps()
        for _ in range(125):  # >= 0.5 s -> >= 1.0 m extra altitude drift at 2.0 m/s
            sim.step()
        t2, gps2, truth2, z2 = _wait_fresh_gps()
        assert t2 - t1 >= 0.4
        drift1 = gps1 - truth1
        drift2 = gps2 - truth2
        assert drift1 == pytest.approx(10.0 + 2.0 * (t1 - t_inject), abs=0.15)
        assert drift2 == pytest.approx(10.0 + 2.0 * (t2 - t_inject), abs=0.15)
        assert (drift2 - drift1) == pytest.approx(2.0 * (t2 - t1), abs=0.15)
        origin_alt = float(sim._orch.controllers[0]._geodetic_origin[2])
        assert abs((truth1 - origin_alt) - z1) < 0.05
        assert abs((truth2 - origin_alt) - z2) < 0.05

        # Resetting environments via SessionRunner.reset_envs must accept env_ids on Px4MavlinkController.
        sim._orch.reset_envs()
        sim._orch.reset_envs([0])

        # Reasserting off must preserve the original latch without emitting a fresh HIL_GPS update.
        sim.inject("vehicle/sensors/gps/gps", "off")
        for _ in range(15):
            sim.step()
        gps_count_while_off = px4.received["HIL_GPS"]
        sim.inject("vehicle/sensors/gps/gps", "off")
        for _ in range(15):
            sim.step()
        assert px4.received["HIL_GPS"] == gps_count_while_off


@pytest.mark.gpu
@pytest.mark.xdist_group("px4_ports")
def test_cuda_mid_run_recapture_beside_rtx_camera_and_live_viewer(tmp_path) -> None:
    """Issue #465 stream safety: mid-run CUDA re-capture succeeds alongside ovrtx and a serving Rerun viewer."""
    import importlib.util

    if importlib.util.find_spec("ovrtx") is None:
        pytest.skip("ovrtx is not installed")
    pytest.importorskip("pymavlink")
    pytest.importorskip("rerun")
    from nexus_uav import Sim
    from nexus_uav._src.logging.rerun_logging import RerunRecordingSink
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    sink = RerunRecordingSink(serve=True)
    with Sim(
        "astro_max_fpv",
        scene="empty",
        preset="sitl",
        device="cuda",
        log=False,
        sink=sink,
        peers=[Px4Fake()],
        run_dir=tmp_path / "rtx_run",
    ) as sim:
        sim.start()
        assert sim._orch.engine.captured
        px4 = next(p for p in sim._orch.peers if isinstance(p, Px4Fake))
        for _ in range(15):
            sim.step()
        sim.inject("vehicle/sensors/gps/gps", "offset", bias={"alt": 10.0})
        for _ in range(25):
            sim.step()
        gps_alt = px4.last["HIL_GPS"].alt / 1000.0
        truth_alt = px4.last["HIL_STATE_QUATERNION"].alt / 1000.0
        assert gps_alt - truth_alt == pytest.approx(10.0, abs=0.2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_fault_preload_and_inject_isolate_distinct_structs_sharing_a_name(device: str) -> None:
    """Two distinct ``@wp.struct`` classes with the same unqualified name warm-compile and fault without colliding."""
    from nexus_uav._src.core.faults import FaultTable, validate_fault_args
    from tests.core.test_loop_estimator import Count as LoopCount
    from tests.core.test_signals import Count as SignalCount

    with wp.ScopedDevice(device):
        s1 = Signal("count", LoopCount, shape=(1,))
        s2 = Signal("count", SignalCount, shape=(1,))
        s1.buffer = wp.zeros(1, dtype=LoopCount, device=device)
        s2.buffer = wp.zeros(1, dtype=SignalCount, device=device)
        sim_time = wp.zeros(1, dtype=wp.float64, device=device)
        table = FaultTable(["a/count", "b/count"], sim_time, device=device)
        signals = {"a/count": s1, "b/count": s2}
        writers = {"a/count": Stage("w1", "device", lambda _t: None), "b/count": Stage("w2", "device", lambda _t: None)}
        table.preload(signals, writers)
        for path, sig in signals.items():
            slot, _ = table.attach(path, sig, has_writer=True)
            table.apply(path, validate_fault_args(sig, "off"), now=0.1)
            slot._run_restore()
            slot._run_apply()
        wp.synchronize()


@pytest.mark.usefixtures("warp_cpu")
def test_defaulted_input_history_early_consumer_rollback_namedtuple_stuck_and_wide_fault_table(monkeypatch) -> None:
    """Cover defaulted-input history backfill, early stage visibility, tap/warm-compile rollback,
    NamedTuple stuck timestamps, and single-launch recording for >64 fault paths.
    """
    from typing import NamedTuple

    from nexus_uav._src.core.faults import FaultTable
    from nexus_uav._src.recording.recorder import Recorder, record_signal

    # 1. First fault taps a defaulted device input with pre-fault default values preserved, and
    #    applies before an earlier sensor that reads the shared Signal buffer (no 1-tick lag).
    shared_goal = Signal("setpoint", wp.vec3, shape=(1,), default=(1.0, 2.0, 3.0))

    class _EarlyGoalReader(Component):
        name = "obs"

        def __init__(self) -> None:
            self.seen: list[tuple[float, float, float]] = []

        def stages(self) -> list[Stage]:
            def _read(_tick) -> None:
                val = shared_goal.buffer.numpy()[0]
                self.seen.append((float(val[0]), float(val[1]), float(val[2])))

            return [Stage("obs", "host", _read)]

    class _GoalConsumer(Component):
        name = "ctl"

        def __init__(self) -> None:
            self.setpoint = shared_goal
            self.controls = Signal("controls", wp.float32, shape=(1, 1))

        def stages(self) -> list[Stage]:
            return [Stage("act", "device", lambda _t: None, reads=(self.setpoint,), writes=(self.controls,))]

    class _NamedFrame(NamedTuple):
        time: float
        tag: str

    class _NamedProducer(Component):
        name = "ntcam"

        def __init__(self) -> None:
            self.out = Signal("frame", object)
            self._n = 0

        def stages(self) -> list[Stage]:
            def _run(tick) -> None:
                self._n += 1
                self.out.write(_NamedFrame(time=float(tick.t.sim_time), tag=f"f{self._n}"))

            return [Stage("nt", "host", _run, writes=(self.out,))]

    early = _EarlyGoalReader()
    ctl = _GoalConsumer()
    nt = _NamedProducer()
    goal_path = "vehicle/controllers/ctl/setpoint"
    nt_path = "vehicle/sensors/ntcam/frame"
    with _make_sim(extra_sensors=[early, nt], controller=ctl) as sim:
        sim.start()
        for _ in range(3):
            sim.step()
        # Untouched defaulted input isn't in the recorder yet.
        assert goal_path not in sim
        assert early.seen[-1] == pytest.approx((1.0, 2.0, 3.0))

        # Roll back cleanly if recorder.tap or warm_compile raises on the first fault.
        orig_tap = sim._orch.recorder.tap

        def _fail_tap(*args, **kwargs):
            raise RuntimeError("oom during tap")

        monkeypatch.setattr(sim._orch.recorder, "tap", _fail_tap)
        with pytest.raises(RuntimeError, match="oom during tap"):
            sim.inject(goal_path, "set", value=(9.0, 8.0, 7.0))
        assert goal_path not in sim._orch.engine._fault_table.slots
        assert goal_path not in sim
        assert "faults/active" not in sim
        assert not sim._orch.engine._fault_table.tapped
        monkeypatch.setattr(sim._orch.recorder, "tap", orig_tap)

        orig_warm = sim._orch.recorder.warm_compile

        def _fail_warm(*args, **kwargs):
            raise RuntimeError("compile failed")

        monkeypatch.setattr(sim._orch.recorder, "warm_compile", _fail_warm)
        with pytest.raises(RuntimeError, match="compile failed"):
            sim.inject(goal_path, "set", value=(9.0, 8.0, 7.0))
        assert goal_path not in sim._orch.engine._fault_table.slots
        assert goal_path not in sim
        assert "faults/active" not in sim
        assert not sim._orch.engine._fault_table.tapped
        monkeypatch.setattr(sim._orch.recorder, "warm_compile", orig_warm)

        # Retry succeeds: early observer reads the new value on the next tick, and history keeps pre-fault default.
        n_before = len(sim["vehicle/sensors/gps/gps"].history())
        sim.inject(goal_path, "set", value=(9.0, 8.0, 7.0))
        sim.step()
        assert early.seen[-1] == pytest.approx((9.0, 8.0, 7.0))
        hist = sim[goal_path].history()["setpoint"]
        assert hist.shape[0] == n_before + 1
        assert np.allclose(hist[:n_before], [[1.0, 2.0, 3.0]] * n_before)
        assert np.allclose(hist[-1], [9.0, 8.0, 7.0])

        # NamedTuple host signal advances timestamp while holding frozen tag under stuck.
        first_nt = sim.read(nt_path)
        sim.inject(nt_path, "stuck")
        sim.step()
        stuck_nt = sim.read(nt_path)
        assert isinstance(stuck_nt, _NamedFrame)
        assert stuck_nt.tag == first_nt.tag
        assert stuck_nt.time > first_nt.time

    # 2. Single-launch recording for faults/active even when injectable paths exceed 64 (70 paths).
    paths_70 = [f"s/p{i}/v" for i in range(70)]
    sim_time = wp.zeros(1, dtype=wp.float64, device="cpu")
    table = FaultTable(paths_70, sim_time, device="cpu")
    rec = Recorder()
    rec.tap(
        "faults",
        table.signal_for_recorder(),
        source="FaultTable",
        fields=tuple((p, 1) for p in paths_70),
        single_launch=True,
    )
    launches: list[object] = []
    orig_launch = wp.launch

    def _spy_launch(kernel, *args, **kwargs):
        launches.append(kernel)
        return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", _spy_launch)
    rec.record(sim_time)
    assert launches == [record_signal]


@pytest.mark.usefixtures("warp_cpu")
def test_host_fault_slot_keeps_off_identity_across_suppressed_writes_and_preserves_writerless_pending_ok_write() -> (
    None
):
    """Suppressed writes during ``off`` keep published object identity stable, and an intervening ``Signal.write``
    on a writerless host signal while an ``ok`` restore is pending preserves the newly written value.
    """
    cam_path = "vehicle/sensors/cam/camera"
    with _make_sim(camera=True) as sim:
        sim.start()
        sim.step()
        sim.inject(cam_path, "off")
        sim.step()
        first_off = sim.read(cam_path)
        sim.step()
        second_off = sim.read(cam_path)
        sim.step()
        third_off = sim.read(cam_path)
        assert second_off is first_off
        assert third_off is first_off

    class _HostConfigReader(Component):
        name = "cfg_reader"

        def __init__(self) -> None:
            self.cfg = Signal("cfg", object, default={"version": 0})
            self.seen: list[object] = []

        def stages(self) -> list[Stage]:
            return [Stage("read_cfg", "host", lambda _tick: self.seen.append(self.cfg.read()), reads=(self.cfg,))]

    reader = _HostConfigReader()
    cfg_path = "vehicle/sensors/cfg_reader/cfg"
    with _make_sim(extra_sensors=[reader]) as sim:
        sim.start()
        assert reader.seen[-1] == {"version": 0}

        # Write during off so _published_is_clean becomes False and clean_value holds version 1.
        sim.inject(cfg_path, "off")
        sim._orch.engine.signals[cfg_path].write({"version": 1})
        sim.step()
        assert reader.seen[-1] == {"version": 0}

        # Clear to ok (restore pending), then perform an intervening Signal.write(version 2) before stepping.
        sim.inject(cfg_path, "ok")
        fresh = {"version": 2}
        sim._orch.engine.signals[cfg_path].write(fresh)
        sim.step()
        assert reader.seen[-1] is fresh
        assert sim.read(cfg_path) is fresh

        # Same pending-ok intervening write followed immediately by re-faulting to off must latch the new value.
        sim.inject(cfg_path, "off")
        sim._orch.engine.signals[cfg_path].write({"version": 3})
        sim.step()
        assert reader.seen[-1] == {"version": 2}

        sim.inject(cfg_path, "ok")
        newer = {"version": 4}
        sim._orch.engine.signals[cfg_path].write(newer)
        sim.inject(cfg_path, "off")
        sim.step()
        assert reader.seen[-1] == {"version": 4}
        assert sim.read(cfg_path) == {"version": 4}


@pytest.mark.usefixtures("warp_cpu")
def test_host_off_subrate_publishes_detached_identity_without_duplicate_frames() -> None:
    """Entering ``off`` on an idle tick of a sub-rate host writer immediately publishes a detached snapshot
    without incrementing ``writes`` (no duplicate ``iter_frames`` emission) and preserves exact object identity
    when a suppressed write arrives on a later tick.
    """

    class _SubRateFrameWriter(Component):
        name = "subcam"

        def __init__(self) -> None:
            self.frame = Signal("camera", Image)
            self.backing = np.zeros((2, 2, 3), dtype=np.uint8)
            self._tick_n = 0

        def stages(self) -> list[Stage]:
            def _run(tick) -> None:
                self._tick_n += 1
                if self._tick_n % 2 == 1:
                    self.backing[:] = self._tick_n * 10
                    self.frame.write(Image(time=float(tick.t.sim_time), pixels=self.backing))

            return [Stage("subcam", "host", _run, writes=(self.frame,))]

    logged: list[tuple[str, np.ndarray]] = []

    class _FrameCaptureSink:
        def on_start(self, *, settings=None, sensors=()) -> None:
            pass

        def write_block(self, histories, start: int, stop: int | None = None) -> None:
            pass

        def log_frame(self, path: str, frame, *, metadata=None) -> None:
            logged.append((path, np.array(frame.pixels, copy=True)))

        def on_stop(self, *, stats=None, sim_time=None) -> None:
            pass

        def artifacts(self) -> dict:
            return {}

    writer = _SubRateFrameWriter()
    frame_path = "vehicle/sensors/subcam/camera"
    with _make_sim(extra_sensors=[writer], sink=_FrameCaptureSink()) as sim:
        # start() runs tick 0 (odd, _tick_n == 1): writer emits value 10.
        sim.start()
        initial_obj = sim.read(frame_path)
        initial_writes = sim._orch.engine.signals[frame_path].buffer.writes
        assert np.all(initial_obj.pixels == 10)
        assert len(logged) == 1

        # Tick 1 (even, idle): entering off publishes a detached snapshot without bumping writes or logging a frame.
        sim.inject(frame_path, "off")
        sim.step()
        off_idle = sim.read(frame_path)
        assert off_idle is not initial_obj
        assert off_idle.pixels is not writer.backing
        assert np.all(off_idle.pixels == 10)
        assert sim._orch.engine.signals[frame_path].buffer.writes == initial_writes
        assert len(logged) == 1

        # Tick 2 (odd, suppressed write mutating backing array to 30): identity and frozen pixels stay intact.
        sim.step()
        off_suppressed = sim.read(frame_path)
        assert off_suppressed is off_idle
        assert np.all(off_suppressed.pixels == 10)
        assert sim._orch.engine.signals[frame_path].buffer.writes == initial_writes
        assert len(logged) == 1

        # Tick 3 (even, idle restore): ok exposes the newest clean frame (30) and logs it once.
        sim.inject(frame_path, "ok")
        sim.step()
        restored = sim.read(frame_path)
        assert np.all(restored.pixels == 30)
        assert len(logged) == 2
        assert np.all(logged[-1][1] == 30)
