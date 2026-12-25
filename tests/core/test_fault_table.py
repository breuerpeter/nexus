"""Unit and CUDA tests for ``FaultTable``, argument validation, host/device slots, and late ``Recorder`` backfill.

Covers Global Positioning System (GPS) and Inertial Measurement Unit (IMU) struct slots alongside scalar and vector
value slots.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.core.faults import (
    FAULT_OFF,
    FAULT_OFFSET,
    FAULT_OK,
    FAULT_SET,
    FAULT_STUCK,
    FaultTable,
    validate_fault_args,
)
from nexus_uav._src.core.schema import GpsSample, Image, ImuSample
from nexus_uav._src.core.signals import HostBuffer, Signal
from nexus_uav._src.recording import Recorder


def _device_signal(name: str, dtype: object, shape: tuple[int, ...] = (1,), *, device: str | None = None) -> Signal:
    sig = Signal(name, dtype, shape=shape)
    sig.buffer = wp.zeros(shape, dtype=dtype, device=device)
    return sig


def _gps_array(
    *,
    t: float,
    lat: float,
    lon: float,
    alt: float,
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    arr = np.zeros(1, dtype=GpsSample.numpy_dtype())
    arr["time"] = t
    arr["lat"] = lat
    arr["lon"] = lon
    arr["alt"] = alt
    arr["velocity"] = vel
    arr["ground_speed"] = float(np.hypot(vel[0], vel[1]))
    arr["fix_type"] = 3
    return arr


def _imu_array(*, t: float, accel: tuple[float, float, float], gyro: tuple[float, float, float]) -> np.ndarray:
    arr = np.zeros(1, dtype=ImuSample.numpy_dtype())
    arr["time"] = t
    arr["accel"] = accel
    arr["gyro"] = gyro
    return arr


@wp.kernel
def _write_float_step(
    dst: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    src: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
):
    k = wp.tid()
    dst[k] = src[k]


@wp.kernel
def _write_gps_step(
    dst: wp.array(dtype=GpsSample),  # ty: ignore[invalid-type-form]
    src: wp.array(dtype=GpsSample),  # ty: ignore[invalid-type-form]
):
    k = wp.tid()
    dst[k] = src[k]


@wp.kernel
def _write_imu_step(
    dst: wp.array(dtype=ImuSample),  # ty: ignore[invalid-type-form]
    src: wp.array(dtype=ImuSample),  # ty: ignore[invalid-type-form]
):
    k = wp.tid()
    dst[k] = src[k]


@wp.kernel
def _write_vec3_step(
    dst: wp.array(dtype=wp.vec3),  # ty: ignore[invalid-type-form]
    src: wp.array(dtype=wp.vec3),  # ty: ignore[invalid-type-form]
):
    k = wp.tid()
    dst[k] = src[k]


@pytest.mark.usefixtures("warp_cpu")
def test_validate_fault_args_checks_modes_types_and_shapes() -> None:
    """Validation rejects unknown modes, mismatched args, unsupported types, and bad shapes."""
    gps = _device_signal("gps", GpsSample)
    imu = _device_signal("imu", ImuSample)
    bus = _device_signal("bus_voltage", wp.float32, shape=(1,))
    vec = _device_signal("wind", wp.vec3, shape=(2,))
    cam = Signal("camera", Image)
    cam.buffer = HostBuffer()

    parsed_gps = validate_fault_args(gps, "offset", bias={"alt": 3.5}, rate={"vz": -0.25})
    assert parsed_gps.mode_code == FAULT_OFFSET
    assert parsed_gps.bias is not None and parsed_gps.bias[2] == pytest.approx(3.5)
    assert parsed_gps.rate is not None and parsed_gps.rate[5] == pytest.approx(-0.25)

    parsed_bus = validate_fault_args(bus, "set", value=12.5)
    assert parsed_bus.mode_code == FAULT_SET
    assert parsed_bus.value is not None and float(parsed_bus.value[0]) == pytest.approx(12.5)

    parsed_vec = validate_fault_args(vec, "set", value=[1.0, 2.0, 3.0])
    assert parsed_vec.mode_code == FAULT_SET
    assert parsed_vec.value is not None and parsed_vec.value.shape == (2, 3)

    assert validate_fault_args(cam, "off").mode_code == FAULT_OFF
    assert validate_fault_args(cam, "stuck").mode_code == FAULT_STUCK

    with pytest.raises(ValueError, match="unknown fault mode"):
        validate_fault_args(gps, "bogus")
    with pytest.raises(ValueError, match="does not accept bias"):
        validate_fault_args(gps, "off", bias={"alt": 1.0})
    with pytest.raises(ValueError, match="does not accept value"):
        validate_fault_args(bus, "ok", value=1.0)
    with pytest.raises(ValueError, match="requires value"):
        validate_fault_args(bus, "set")
    with pytest.raises(ValueError, match="cannot broadcast"):
        validate_fault_args(bus, "set", value=np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(TypeError, match="ImuSample"):
        validate_fault_args(imu, "offset", bias={"accel": 1.0})
    with pytest.raises(TypeError, match="ImuSample"):
        validate_fault_args(imu, "set", value=1.0)
    with pytest.raises(TypeError, match="Image"):
        validate_fault_args(cam, "offset", bias=1.0)
    with pytest.raises(ValueError, match="unknown offset field"):
        validate_fault_args(gps, "offset", bias={"missing": 1.0})

    # Signal(..., time_signal=...) rejects non-Signals, host signals, and non-float timestamps.
    t_sig = Signal("t_out", wp.float64, shape=(1,))
    with pytest.raises(TypeError, match="time_signal"):
        Signal("img", wp.uint32, shape=(1, 2, 2), time_signal="t_out")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device signals"):
        Signal("camera", Image, time_signal=t_sig)
    with pytest.raises(ValueError, match=r"wp\.float32 or wp\.float64"):
        Signal("img", wp.uint32, shape=(1, 2, 2), time_signal=Signal("idx", wp.int32, shape=(1,)))


@pytest.mark.usefixtures("warp_cpu")
def test_fault_table_float_signal_modes_and_restore() -> None:
    """Device float slot applies offset, set, stuck, off, and ok while preserving clean values."""
    sim_time = wp.array([0.0], dtype=wp.float64)
    bus = _device_signal("bus_voltage", wp.float32, shape=(1,))
    bus.buffer.assign(np.array([24.0], dtype=np.float32))

    table = FaultTable(["vehicle/commands/esc/bus_voltage"], sim_time)
    slot, created = table.attach("vehicle/commands/esc/bus_voltage", bus, has_writer=False)
    assert created is True
    assert slot.pre_stage is None

    table.apply("vehicle/commands/esc/bus_voltage", validate_fault_args(bus, "offset", bias=-2.0, rate=-1.0), now=1.0)
    sim_time.assign(np.array([3.0], dtype=np.float64))
    slot.post_stage.run(None)
    assert float(bus.buffer.numpy()[0]) == pytest.approx(20.0, abs=1e-5)
    assert int(table.modes.numpy()[0, 0]) == FAULT_OFFSET

    table.apply("vehicle/commands/esc/bus_voltage", validate_fault_args(bus, "set", value=0.0), now=3.0)
    slot.post_stage.run(None)
    assert float(bus.buffer.numpy()[0]) == pytest.approx(0.0, abs=1e-6)
    assert int(table.modes.numpy()[0, 0]) == FAULT_SET

    table.apply("vehicle/commands/esc/bus_voltage", validate_fault_args(bus, "stuck"), now=3.5)
    slot.post_stage.run(None)
    assert float(bus.buffer.numpy()[0]) == pytest.approx(24.0, abs=1e-5)
    assert int(table.modes.numpy()[0, 0]) == FAULT_STUCK

    table.apply("vehicle/commands/esc/bus_voltage", validate_fault_args(bus, "off"), now=3.8)
    slot.post_stage.run(None)
    assert float(bus.buffer.numpy()[0]) == pytest.approx(24.0, abs=1e-5)
    assert int(table.modes.numpy()[0, 0]) == FAULT_OFF

    table.apply("vehicle/commands/esc/bus_voltage", validate_fault_args(bus, "ok"), now=4.0)
    slot.post_stage.run(None)
    assert float(bus.buffer.numpy()[0]) == pytest.approx(24.0, abs=1e-5)
    assert int(table.modes.numpy()[0, 0]) == FAULT_OK


@pytest.mark.usefixtures("warp_cpu")
def test_fault_table_gps_offset_stuck_off_with_and_without_writer() -> None:
    """GPS slot applies offset, stuck, and off for writer-backed and writerless signals without drift accumulation."""
    sim_time = wp.array([0.0], dtype=wp.float64)
    gps_w = _device_signal("gps", GpsSample)
    gps_w.buffer.assign(_gps_array(t=1.0, lat=47.0, lon=-122.0, alt=100.0, vel=(3.0, 4.0, 0.0)))
    gps_ro = _device_signal("gps_ro", GpsSample)
    gps_ro.buffer.assign(_gps_array(t=1.0, lat=47.0, lon=-122.0, alt=100.0, vel=(3.0, 4.0, 0.0)))

    table = FaultTable(["s/gps", "s/gps_ro"], sim_time)
    slot_w, _ = table.attach("s/gps", gps_w, has_writer=True)
    slot_ro, _ = table.attach("s/gps_ro", gps_ro, has_writer=False)
    assert slot_w.pre_stage is not None
    assert slot_ro.pre_stage is None

    # Writerless GPS offset must use the clean baseline across repeated ticks (no +5, +10, +15 drift).
    table.apply("s/gps_ro", validate_fault_args(gps_ro, "offset", bias={"alt": 5.0}), now=1.0)
    for _ in range(3):
        slot_ro.post_stage.run(None)
    assert float(gps_ro.buffer.numpy()["alt"][0]) == pytest.approx(105.0, abs=1e-6)
    table.apply("s/gps_ro", validate_fault_args(gps_ro, "ok"), now=2.0)
    slot_ro.post_stage.run(None)
    assert float(gps_ro.buffer.numpy()["alt"][0]) == pytest.approx(100.0, abs=1e-6)

    # Writer-backed GPS: restore -> writer -> apply for offset, stuck, off, and ok.
    table.apply(
        "s/gps",
        validate_fault_args(gps_w, "offset", bias={"alt": 3.0, "vx": 1.0}, rate={"alt": 0.5}),
        now=1.0,
    )
    slot_w.pre_stage.run(None)
    gps_w.buffer.assign(_gps_array(t=3.0, lat=47.1, lon=-122.1, alt=110.0, vel=(3.0, 4.0, 0.0)))
    slot_w.post_stage.run(None)
    out = gps_w.buffer.numpy()[0]
    assert float(out["alt"]) == pytest.approx(114.0, abs=1e-6)
    assert float(out["velocity"][0]) == pytest.approx(4.0, abs=1e-5)
    assert float(out["ground_speed"]) == pytest.approx(np.hypot(4.0, 4.0), abs=1e-5)

    # Stuck latches clean (alt=110, t=3.0) and forwards fresh writer timestamp (t=4.0).
    table.apply("s/gps", validate_fault_args(gps_w, "stuck"), now=3.0)
    slot_w.pre_stage.run(None)
    assert float(gps_w.buffer.numpy()["alt"][0]) == pytest.approx(110.0, abs=1e-6)
    gps_w.buffer.assign(_gps_array(t=4.0, lat=47.2, lon=-122.2, alt=125.0))
    slot_w.post_stage.run(None)
    stuck = gps_w.buffer.numpy()[0]
    assert float(stuck["alt"]) == pytest.approx(110.0, abs=1e-6)
    assert float(stuck["time"]) == pytest.approx(4.0, abs=1e-6)

    # Off latches the most recent clean sample (alt=125, t=4.0) and freezes timestamp too.
    table.apply("s/gps", validate_fault_args(gps_w, "off"), now=4.0)
    slot_w.pre_stage.run(None)
    gps_w.buffer.assign(_gps_array(t=5.0, lat=47.3, lon=-122.3, alt=140.0))
    slot_w.post_stage.run(None)
    off = gps_w.buffer.numpy()[0]
    assert float(off["alt"]) == pytest.approx(125.0, abs=1e-6)
    assert float(off["time"]) == pytest.approx(4.0, abs=1e-6)

    table.apply("s/gps", validate_fault_args(gps_w, "ok"), now=5.0)
    slot_w.pre_stage.run(None)
    gps_w.buffer.assign(_gps_array(t=6.0, lat=47.4, lon=-122.4, alt=150.0))
    slot_w.post_stage.run(None)
    assert float(gps_w.buffer.numpy()["alt"][0]) == pytest.approx(150.0, abs=1e-6)


@pytest.mark.usefixtures("warp_cpu")
def test_fault_table_timed_struct_and_batched_vec3_value_slots() -> None:
    """Timed struct slots (IMU) and batched ``wp.vec3`` value slots exercise ``_apply_timed`` and ``_apply_value``."""
    sim_time = wp.array([0.0], dtype=wp.float64)
    imu = _device_signal("imu", ImuSample)
    imu.buffer.assign(_imu_array(t=1.0, accel=(0.0, 0.0, -9.8), gyro=(0.1, 0.0, 0.0)))
    vec = _device_signal("wind", wp.vec3, shape=(2,))
    vec.buffer.assign(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))

    table = FaultTable(["s/imu", "s/wind"], sim_time)
    imu_slot, _ = table.attach("s/imu", imu, has_writer=True)
    vec_slot, _ = table.attach("s/wind", vec, has_writer=True)
    assert imu_slot.pre_stage is not None and vec_slot.pre_stage is not None

    # Timed struct stuck and off modes.
    table.apply("s/imu", validate_fault_args(imu, "stuck"), now=1.0)
    imu_slot.pre_stage.run(None)
    imu.buffer.assign(_imu_array(t=2.0, accel=(5.0, 0.0, -9.8), gyro=(0.5, 0.0, 0.0)))
    imu_slot.post_stage.run(None)
    imu_out = imu.buffer.numpy()[0]
    assert float(imu_out["time"]) == pytest.approx(2.0)
    np.testing.assert_allclose(imu_out["accel"], [0.0, 0.0, -9.8], atol=1e-5)

    table.apply("s/imu", validate_fault_args(imu, "off"), now=2.0)
    imu_slot.pre_stage.run(None)
    imu.buffer.assign(_imu_array(t=3.0, accel=(9.0, 0.0, -9.8), gyro=(1.0, 0.0, 0.0)))
    imu_slot.post_stage.run(None)
    imu_off = imu.buffer.numpy()[0]
    assert float(imu_off["time"]) == pytest.approx(2.0)
    np.testing.assert_allclose(imu_off["accel"], [5.0, 0.0, -9.8], atol=1e-5)

    # Batched (2,) wp.vec3 value slot: set, stuck, and ok.
    table.apply("s/wind", validate_fault_args(vec, "set", value=[9.0, 8.0, 7.0]), now=1.0)
    vec_slot.pre_stage.run(None)
    vec.buffer.assign(np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float32))
    vec_slot.post_stage.run(None)
    np.testing.assert_allclose(vec.buffer.numpy(), [[9.0, 8.0, 7.0], [9.0, 8.0, 7.0]], atol=1e-5)

    table.apply("s/wind", validate_fault_args(vec, "stuck"), now=2.0)
    vec_slot.pre_stage.run(None)
    vec.buffer.assign(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32))
    vec_slot.post_stage.run(None)
    np.testing.assert_allclose(vec.buffer.numpy(), [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], atol=1e-5)

    table.apply("s/wind", validate_fault_args(vec, "ok"), now=3.0)
    vec_slot.pre_stage.run(None)
    vec.buffer.assign(np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]], dtype=np.float32))
    vec_slot.post_stage.run(None)
    np.testing.assert_allclose(vec.buffer.numpy(), [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]], atol=1e-5)


@pytest.mark.usefixtures("warp_cpu")
def test_fault_table_host_slot_off_stuck_nowrite_and_pre_first_sample() -> None:
    """Host slot keeps the most recent stuck timestamp on no-write ticks and waits to latch before the first sample."""
    sim_time = wp.array([0.0], dtype=wp.float64)
    cam = Signal("camera", Image)
    cam.buffer = HostBuffer()

    table = FaultTable(["vehicle/sensors/cam/camera"], sim_time)
    slot, created = table.attach("vehicle/sensors/cam/camera", cam, has_writer=True)
    assert created is True

    # Stuck before any sample must not advance writes or expose None as a newly written frame.
    table.apply("vehicle/sensors/cam/camera", validate_fault_args(cam, "stuck"), now=0.0)
    slot.post_stage.run(None)
    assert cam.read() is None and cam.buffer.writes == 0

    # First real sample becomes the latched frame; mutating the writer's array in place must not alter latched pixels.
    pixel_buf = np.full((2, 2, 3), 10, dtype=np.uint8)
    cam.write(Image(time=1.0, pixels=pixel_buf))
    slot.post_stage.run(None)
    pixel_buf.fill(99)
    first = cam.read()
    assert first is not None and first.time == pytest.approx(1.0) and int(first.pixels[0, 0, 0]) == 10
    assert cam.buffer.writes == 1

    # Second sample updates timestamp while keeping frozen pixels, and a no-write tick must not rewind time.
    pixel_buf_b = np.full((2, 2, 3), 20, dtype=np.uint8)
    cam.write(Image(time=2.0, pixels=pixel_buf_b))
    slot.post_stage.run(None)
    pixel_buf_b.fill(88)
    stuck_frame = cam.read()
    assert stuck_frame is not None and stuck_frame.time == pytest.approx(2.0) and int(stuck_frame.pixels[0, 0, 0]) == 10
    slot.post_stage.run(None)
    idle_frame = cam.read()
    assert idle_frame is not None and idle_frame.time == pytest.approx(2.0) and int(idle_frame.pixels[0, 0, 0]) == 10

    # Off freezes both pixels and writes at the most recent clean sample, unaffected by buffer reuse.
    table.apply("vehicle/sensors/cam/camera", validate_fault_args(cam, "off"), now=2.0)
    cam.write(Image(time=3.0, pixels=np.full((2, 2, 3), 30, dtype=np.uint8)))
    slot.post_stage.run(None)
    off_frame = cam.read()
    assert off_frame is not None and off_frame.time == pytest.approx(2.0) and int(off_frame.pixels[0, 0, 0]) == 20
    assert cam.buffer.writes == 2

    # Mode ok restores the live clean sample and write count.
    table.apply("vehicle/sensors/cam/camera", validate_fault_args(cam, "ok"), now=3.0)
    slot.post_stage.run(None)
    live_frame = cam.read()
    assert live_frame is not None and live_frame.time == pytest.approx(3.0) and int(live_frame.pixels[0, 0, 0]) == 30
    assert cam.buffer.writes == 3


@pytest.mark.usefixtures("warp_cpu")
def test_recorder_late_tap_backfills_scalar_and_batched_vec3_across_blocks() -> None:
    """Late-tapped scalar and batched ``wp.vec3`` histories preserve shapes and align times from tick 0."""
    rec = Recorder(staging=4)
    sim_time = wp.zeros(1, dtype=wp.float64)
    sig_a = _device_signal("a", wp.float32, shape=(1,))
    rec.tap("vehicle/a", sig_a)

    for tick in range(6):
        sim_time.assign(np.array([0.1 * tick], dtype=np.float64))
        sig_a.buffer.assign(np.array([float(tick)], dtype=np.float32))
        rec.record(sim_time)
        rec.commit()

    table = FaultTable(["vehicle/a/a"], sim_time)
    late_h = rec.tap("faults", table.signal_for_recorder(), fields=(("vehicle/a/a", 1),))
    rec.warm_compile(late_h)

    vec_sig = _device_signal("wind", wp.vec3, shape=(2,))
    late_vec = rec.tap("vehicle/env", vec_sig)
    rec.warm_compile(late_vec)

    table._host_modes[0] = FAULT_OFF
    table.modes.assign(table._host_modes.reshape((1, -1)))
    for tick in range(6, 10):
        sim_time.assign(np.array([0.1 * tick], dtype=np.float64))
        sig_a.buffer.assign(np.array([float(tick)], dtype=np.float32))
        vec_sig.buffer.assign(np.full((2, 3), float(tick), dtype=np.float32))
        rec.record(sim_time)
        rec.commit()

    rows_a = rec.histories["vehicle/a/a"].history()
    rows_f = rec.histories["faults/active"].history()
    rows_v = rec.histories["vehicle/env/wind"].history()
    assert len(rows_f) == len(rows_a) == len(rows_v) == 10
    np.testing.assert_allclose(rows_f["t"], rows_a["t"])
    np.testing.assert_allclose(rows_v["t"], rows_a["t"])
    assert list(rows_f["vehicle/a/a"][:6]) == [FAULT_OK] * 6
    assert list(rows_f["vehicle/a/a"][6:]) == [FAULT_OFF] * 4
    assert rows_v["wind"].shape == (10, 2, 3)
    np.testing.assert_allclose(rows_v["wind"][:6], 0.0)
    np.testing.assert_allclose(rows_v["wind"][6], 6.0)

    # First history tapped after earlier commits on an empty Recorder still backfills timestamps and aligns drains.
    empty_rec = Recorder(staging=2)
    for tick in range(2):
        sim_time.assign(np.array([0.25 * tick], dtype=np.float64))
        empty_rec.record(sim_time)
        assert empty_rec.commit() is None
    first_table = FaultTable(["vehicle/sensors/cam/camera"], sim_time)
    first_h = empty_rec.tap("faults", first_table.signal_for_recorder(), fields=(("vehicle/sensors/cam/camera", 1),))
    empty_rec.warm_compile(first_h)
    first_table._host_modes[0] = FAULT_STUCK
    first_table.modes.assign(first_table._host_modes.reshape((1, -1)))
    drained = None
    for tick in range(2, 4):
        sim_time.assign(np.array([0.25 * tick], dtype=np.float64))
        empty_rec.record(sim_time)
        drained = empty_rec.commit()
    assert drained == (2, 4)
    block = first_h.arrays(2, 4)
    np.testing.assert_allclose(block["t"], [0.5, 0.75])
    assert list(block["vehicle/sensors/cam/camera"]) == [FAULT_STUCK, FAULT_STUCK]
    all_rows = first_h.history()
    np.testing.assert_allclose(all_rows["t"], [0.0, 0.25, 0.5, 0.75])
    assert list(all_rows["vehicle/sensors/cam/camera"]) == [FAULT_OK, FAULT_OK, FAULT_STUCK, FAULT_STUCK]


@pytest.mark.gpu
def test_fault_table_cuda_graph_capture_replay_and_mid_run_updates() -> None:
    """Captured CUDA graph replays all device fault kernels cleanly across live mode updates without re-capture."""
    device = "cuda:0"
    with wp.ScopedDevice(device):
        sim_time = wp.array([1.0], dtype=wp.float64, device=device)
        bus = _device_signal("bus_voltage", wp.float32, shape=(1,), device=device)
        gps = _device_signal("gps", GpsSample, shape=(1,), device=device)
        imu = _device_signal("imu", ImuSample, shape=(1,), device=device)
        wind = _device_signal("wind", wp.vec3, shape=(2,), device=device)

        src_bus = wp.array([24.0], dtype=wp.float32, device=device)
        src_gps = wp.array(
            _gps_array(t=1.0, lat=47.0, lon=-122.0, alt=100.0, vel=(3.0, 4.0, 0.0)), dtype=GpsSample, device=device
        )
        src_imu = wp.array(
            _imu_array(t=1.0, accel=(0.0, 0.0, -9.8), gyro=(0.0, 0.0, 0.0)), dtype=ImuSample, device=device
        )
        src_wind = wp.array(
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32), dtype=wp.vec3, device=device
        )

        bus.buffer.assign(src_bus)
        gps.buffer.assign(src_gps)
        imu.buffer.assign(src_imu)
        wind.buffer.assign(src_wind)

        table = FaultTable(["s/bus", "s/gps", "s/imu", "s/wind"], sim_time, device=device)
        s_bus, _ = table.attach("s/bus", bus, has_writer=True)
        s_gps, _ = table.attach("s/gps", gps, has_writer=True)
        s_imu, _ = table.attach("s/imu", imu, has_writer=True)
        s_wind, _ = table.attach("s/wind", wind, has_writer=True)

        # Warm-compile writer kernels outside capture, then capture one full restore -> write -> apply graph.
        wp.launch(_write_float_step, dim=1, inputs=(bus.buffer, src_bus), device=device)
        wp.launch(_write_gps_step, dim=1, inputs=(gps.buffer, src_gps), device=device)
        wp.launch(_write_imu_step, dim=1, inputs=(imu.buffer, src_imu), device=device)
        wp.launch(_write_vec3_step, dim=2, inputs=(wind.buffer, src_wind), device=device)
        wp.synchronize()

        with wp.ScopedCapture(device=device) as cap:
            for slot in (s_bus, s_gps, s_imu, s_wind):
                assert slot.pre_stage is not None
                slot.pre_stage.run(None)
            wp.launch(_write_float_step, dim=1, inputs=(bus.buffer, src_bus), device=device)
            wp.launch(_write_gps_step, dim=1, inputs=(gps.buffer, src_gps), device=device)
            wp.launch(_write_imu_step, dim=1, inputs=(imu.buffer, src_imu), device=device)
            wp.launch(_write_vec3_step, dim=2, inputs=(wind.buffer, src_wind), device=device)
            for slot in (s_bus, s_gps, s_imu, s_wind):
                slot.post_stage.run(None)

        # Replay 1: all ok.
        wp.capture_launch(cap.graph)
        wp.synchronize()
        assert float(bus.buffer.numpy()[0]) == pytest.approx(24.0, abs=1e-5)
        assert float(gps.buffer.numpy()["alt"][0]) == pytest.approx(100.0, abs=1e-5)

        # Mutate device fault parameters WITHOUT re-capturing the graph, then replay.
        table.apply("s/bus", validate_fault_args(bus, "offset", bias=-2.0, rate=-1.0), now=1.0)
        table.apply("s/gps", validate_fault_args(gps, "offset", bias={"alt": 5.0}, rate={"alt": 1.0}), now=1.0)
        table.apply("s/imu", validate_fault_args(imu, "stuck"), now=1.0)
        table.apply("s/wind", validate_fault_args(wind, "set", value=[7.0, 8.0, 9.0]), now=1.0)

        sim_time.assign(np.array([3.0], dtype=np.float64))
        src_gps.assign(_gps_array(t=3.0, lat=47.0, lon=-122.0, alt=110.0, vel=(3.0, 4.0, 0.0)))
        src_imu.assign(_imu_array(t=3.0, accel=(4.0, 0.0, -9.8), gyro=(0.2, 0.0, 0.0)))
        wp.capture_launch(cap.graph)
        wp.synchronize()

        assert float(bus.buffer.numpy()[0]) == pytest.approx(20.0, abs=1e-5)
        assert float(gps.buffer.numpy()["alt"][0]) == pytest.approx(117.0, abs=1e-5)
        imu_out = imu.buffer.numpy()[0]
        assert float(imu_out["time"]) == pytest.approx(3.0, abs=1e-6)
        np.testing.assert_allclose(imu_out["accel"], [0.0, 0.0, -9.8], atol=1e-5)
        np.testing.assert_allclose(wind.buffer.numpy(), [[7.0, 8.0, 9.0], [7.0, 8.0, 9.0]], atol=1e-5)

        # Replay 3: restore all to ok without re-capturing.
        for path, sig in (("s/bus", bus), ("s/gps", gps), ("s/imu", imu), ("s/wind", wind)):
            table.apply(path, validate_fault_args(sig, "ok"), now=3.0)
        wp.capture_launch(cap.graph)
        wp.synchronize()
        assert float(bus.buffer.numpy()[0]) == pytest.approx(24.0, abs=1e-5)
        assert float(gps.buffer.numpy()["alt"][0]) == pytest.approx(110.0, abs=1e-5)
        np.testing.assert_allclose(imu.buffer.numpy()[0]["accel"], [4.0, 0.0, -9.8], atol=1e-5)
        np.testing.assert_allclose(wind.buffer.numpy(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], atol=1e-5)
