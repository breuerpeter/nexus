"""Unit tests for ``FaultTable``, argument validation, offset registration, and late ``Recorder`` backfill."""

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


def _device_signal(name: str, dtype: object, shape: tuple[int, ...] = (1,)) -> Signal:
    sig = Signal(name, dtype, shape=shape)
    sig.buffer = wp.zeros(shape, dtype=dtype)
    return sig


@pytest.mark.usefixtures("warp_cpu")
def test_validate_fault_args_checks_modes_types_and_shapes() -> None:
    """Validation rejects unknown modes, mismatched args, unsupported types, and bad shapes."""
    gps = _device_signal("gps", GpsSample)
    imu = _device_signal("imu", ImuSample)
    bus = _device_signal("bus_voltage", wp.float32, shape=(1,))
    cam = Signal("camera", Image)
    cam.buffer = HostBuffer()

    parsed_gps = validate_fault_args(gps, "offset", bias={"alt": 3.5}, rate={"vz": -0.25})
    assert parsed_gps.mode_code == FAULT_OFFSET
    assert parsed_gps.bias is not None and parsed_gps.bias[2] == pytest.approx(3.5)
    assert parsed_gps.rate is not None and parsed_gps.rate[5] == pytest.approx(-0.25)

    parsed_bus = validate_fault_args(bus, "set", value=12.5)
    assert parsed_bus.mode_code == FAULT_SET
    assert parsed_bus.value is not None and float(parsed_bus.value[0]) == pytest.approx(12.5)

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


@pytest.mark.usefixtures("warp_cpu")
def test_fault_table_float_signal_offset_set_and_restore() -> None:
    """Device float slot applies offset, set, off, and ok while tracking clean values."""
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

    table.apply("vehicle/commands/esc/bus_voltage", validate_fault_args(bus, "ok"), now=4.0)
    slot.post_stage.run(None)
    assert float(bus.buffer.numpy()[0]) == pytest.approx(24.0, abs=1e-5)
    assert int(table.modes.numpy()[0, 0]) == FAULT_OK


@pytest.mark.usefixtures("warp_cpu")
def test_fault_table_host_slot_off_and_stuck() -> None:
    """Host slot suppresses writes on off and keeps frozen pixels with fresh timestamps on stuck."""
    sim_time = wp.array([0.0], dtype=wp.float64)
    cam = Signal("camera", Image)
    cam.buffer = HostBuffer()
    cam.write(Image(time=1.0, pixels=np.full((2, 2, 3), 10, dtype=np.uint8)))

    table = FaultTable(["vehicle/sensors/cam/camera"], sim_time)
    slot, created = table.attach("vehicle/sensors/cam/camera", cam, has_writer=True)
    assert created is True

    table.apply("vehicle/sensors/cam/camera", validate_fault_args(cam, "stuck"), now=1.0)
    cam.write(Image(time=2.0, pixels=np.full((2, 2, 3), 20, dtype=np.uint8)))
    slot.post_stage.run(None)
    stuck_frame = cam.read()
    assert stuck_frame.time == pytest.approx(2.0)
    assert int(stuck_frame.pixels[0, 0, 0]) == 10

    table.apply("vehicle/sensors/cam/camera", validate_fault_args(cam, "off"), now=2.0)
    cam.write(Image(time=3.0, pixels=np.full((2, 2, 3), 30, dtype=np.uint8)))
    slot.post_stage.run(None)
    off_frame = cam.read()
    assert off_frame.time == pytest.approx(2.0)
    assert int(off_frame.pixels[0, 0, 0]) == 20


@pytest.mark.usefixtures("warp_cpu")
def test_recorder_late_tap_backfills_across_staging_blocks() -> None:
    """A history tapped after a drained staging block stays row- and time-aligned from tick 0."""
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

    table._host_modes[0] = FAULT_OFF
    table.modes.assign(table._host_modes.reshape((1, -1)))
    for tick in range(6, 10):
        sim_time.assign(np.array([0.1 * tick], dtype=np.float64))
        sig_a.buffer.assign(np.array([float(tick)], dtype=np.float32))
        rec.record(sim_time)
        rec.commit()

    rows_a = rec.histories["vehicle/a/a"].history()
    rows_f = rec.histories["faults/active"].history()
    assert len(rows_f) == len(rows_a) == 10
    np.testing.assert_allclose(rows_f["t"], rows_a["t"])
    assert list(rows_f["vehicle/a/a"][:6]) == [FAULT_OK] * 6
    assert list(rows_f["vehicle/a/a"][6:]) == [FAULT_OFF] * 4
