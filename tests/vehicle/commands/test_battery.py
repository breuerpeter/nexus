"""Tests for the Newton ``PowerSupplyBattery``-backed ``Battery`` component and ESC bus current (#387)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from newton.actuators import PowerSupplyBattery

from nexus_uav._src.core import Component, Loop
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.interfaces import Stage
from nexus_uav._src.core.schema import PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.recording import Recorder
from nexus_uav._src.vehicle.commands import Battery, Esc


@wp.kernel
def _const_current(val: float, out: wp.array(dtype=wp.float32)):
    out[wp.tid()] = val


@wp.kernel
def _array_current(vals: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
    e = wp.tid()
    out[e] = vals[e]


@wp.kernel
def _const_controls(val: float, out: wp.array2d(dtype=wp.float32)):
    out[wp.tid(), 0] = val


@wp.kernel
def _array_controls(vals: wp.array(dtype=wp.float32), out: wp.array2d(dtype=wp.float32)):
    e = wp.tid()
    out[e, 0] = vals[e]


@wp.kernel
def _zero_pose(out: wp.array(dtype=PoseTwist)):
    p = PoseTwist()
    p.orientation = wp.quat_identity()
    out[wp.tid()] = p


class _StubPhysics:
    base_body = "body"

    def __init__(self, num_envs: int = 1) -> None:
        self.num_envs = num_envs
        self.body = Signal("body/body", PoseTwist, shape=(num_envs,))

    def reset(self):
        return object()

    def stages(self) -> list[Stage]:
        return [
            Stage("clear", "device", lambda _tick: None),
            Stage("step", "device", lambda _tick: None),
            Stage(
                "state",
                "device",
                lambda _tick: wp.launch(_zero_pose, dim=self.num_envs, inputs=(self.body.buffer,)),
                writes=(self.body,),
            ),
        ]


class _LoadController(Component):
    name = "ctrl"

    def __init__(self, throttle: float | list[float], *, num_envs: int = 1) -> None:
        self.num_envs = num_envs
        if isinstance(throttle, list):
            self._per_env: wp.array | None = wp.array(np.asarray(throttle, dtype=np.float32), dtype=wp.float32)
            self.throttle = float(throttle[0])
        else:
            self._per_env = None
            self.throttle = float(throttle)
        self.controls = Signal("controls", wp.float32, shape=(num_envs, 1))

    def _run(self, _t) -> None:
        if self._per_env is not None:
            wp.launch(_array_controls, dim=self.num_envs, inputs=(self._per_env, self.controls.buffer))
        else:
            wp.launch(_const_controls, dim=self.num_envs, inputs=(self.throttle, self.controls.buffer))

    def stages(self) -> list[Stage]:
        return [Stage("ctrl", "device", self._run, writes=(self.controls,))]


class _LoadMotor(Component):
    name = "motor"

    def __init__(self, motor_current: float | list[float], *, num_envs: int = 1) -> None:
        self.num_envs = num_envs
        if isinstance(motor_current, list):
            self._per_env: wp.array | None = wp.array(np.asarray(motor_current, dtype=np.float32), dtype=wp.float32)
            self.motor_current = float(motor_current[0])
        else:
            self._per_env = None
            self.motor_current = float(motor_current)
        self.voltage = Signal("voltage", wp.float32, shape=(num_envs,))
        self.current = Signal("current", wp.float32, shape=(num_envs,))

    def _run(self, _t) -> None:
        if self._per_env is not None:
            wp.launch(_array_current, dim=self.num_envs, inputs=(self._per_env, self.current.buffer))
        else:
            wp.launch(_const_current, dim=self.num_envs, inputs=(self.motor_current, self.current.buffer))

    def stages(self) -> list[Stage]:
        return [Stage("motor", "device", self._run, reads=(self.voltage,), writes=(self.current,))]


def _make_battery(
    *,
    capacity: float = 10.0,
    resistance: float = 0.03,
    initial_charge: float = 1.0,
    min_voltage: float = 0.0,
    num_envs: int = 1,
    ocv_curve: tuple[tuple[float, float], ...] = ((0.0, 19.8), (0.5, 22.8), (1.0, 25.2)),
) -> Battery:
    return Battery(
        None,
        "/Vehicle/Battery",
        capacity=capacity,
        internal_resistance=resistance,
        ocv_curve=ocv_curve,
        initial_charge=initial_charge,
        min_voltage=min_voltage,
        num_envs=num_envs,
    )


def _make_loop(
    bat: Battery, esc: Esc, motor: _LoadMotor, ctrl: _LoadController, *, dt: float, num_envs: int = 1
) -> Loop:
    return Loop(
        clock=Clock(dt=dt),
        physics=_StubPhysics(num_envs=num_envs),
        commands=[bat, esc],
        actuators=[motor],
        sensors=[],
        controllers=[ctrl],
        recorder=Recorder(),
        num_envs=num_envs,
    )


@pytest.mark.usefixtures("warp_cpu")
def test_battery_sags_by_exact_r_int_step_and_discharges_over_ticks() -> None:
    """A throttle step dips bus voltage by exact ``R_int * delta_I`` (accounting for open-circuit drop) and discharges."""
    ocv = ((0.0, 19.8), (0.5, 22.8), (1.0, 25.2))
    r_int = 0.05
    bat = _make_battery(capacity=1.0, resistance=r_int, initial_charge=0.5, ocv_curve=ocv)
    esc = Esc(None, "/Vehicle/rotor", channel=0, idle_duty=0.0, max_duty=1.0, bus_voltage=24.0, efficiency=0.8)
    ctrl = _LoadController(0.2)
    motor = _LoadMotor(40.0)
    # At duty=0.2, I_bus = 0.2 * 40 / 0.8 = 10 A; stepping duty to 0.8 raises I_bus to 0.8 * 40 / 0.8 = 40 A (delta_I = 30 A).
    loop = _make_loop(bat, esc, motor, ctrl, dt=1.0)
    try:
        for _ in range(3):
            assert loop.step()
        v_before = float(bat.bus_voltage.read())
        i_before = float(bat.pack_current.read())
        s_before = float(bat.state_of_charge.read())
        assert i_before == pytest.approx(10.0, abs=1e-4)

        # Apply throttle step to 0.8 and advance past the 1-step ESC/motor lag.
        ctrl.throttle = 0.8
        for _ in range(3):
            assert loop.step()
        v_after = float(bat.bus_voltage.read())
        i_after = float(bat.pack_current.read())
        s_after = float(bat.state_of_charge.read())
        assert i_after == pytest.approx(40.0, abs=1e-4)

        # Isolate exact R_int * delta_I sag from open-circuit voltage change across the step.
        ocv_c, ocv_v = [p[0] for p in ocv], [p[1] for p in ocv]
        ocv_delta = float(np.interp(s_before, ocv_c, ocv_v) - np.interp(s_after, ocv_c, ocv_v))
        measured_sag_delta = (v_before - v_after) - ocv_delta
        assert measured_sag_delta == pytest.approx(r_int * (i_after - i_before), rel=1e-3, abs=1e-3)

        hist_v = loop.recorder.histories["vehicle/commands/battery/bus_voltage"].history()
        rows_v = hist_v["bus_voltage"]
        rows_i = loop.recorder.histories["vehicle/commands/battery/pack_current"].history()["pack_current"]
        rows_s = loop.recorder.histories["vehicle/commands/battery/state_of_charge"].history()["state_of_charge"]
        rows_m = loop.recorder.histories["vehicle/commands/battery/discharged_mah"].history()["discharged_mah"]
        # Row 0 at t = 0 reflects initial state of charge, open-circuit voltage, and consumed mAh from full.
        assert (hist_v["t"][0], rows_v[0], rows_s[0], rows_i[0], rows_m[0]) == (
            pytest.approx(0.0),
            pytest.approx(22.8, abs=1e-4),
            pytest.approx(0.5, abs=1e-5),
            pytest.approx(0.0, abs=1e-6),
            pytest.approx(500.0, abs=1e-3),
        )
        assert (rows_s[-2] - rows_s[-1]) == pytest.approx(40.0 / 3600.0, abs=1e-5)
        assert (rows_m[-1] - rows_m[-2]) == pytest.approx(40.0 / 3.6, abs=1e-3)
    finally:
        loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_single_substep_throttle_pulse_charges_battery_with_producing_duty() -> None:
    """A one-substep full-throttle pulse followed by zero duty still reflects its motor current onto the battery."""

    class _PulseController(Component):
        name = "ctrl"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 1))
            self._calls = 0

        def _run(self, _tick) -> None:
            # Start runs once at t=0 (sets tick-1 command=1.0); tick 1 sets tick-2 command=0.0.
            cmd = 1.0 if self._calls == 0 else 0.0
            self._calls += 1
            self.controls.write(np.array([[cmd]], dtype=np.float32))

        def stages(self) -> list[Stage]:
            return [Stage("ctrl", "host", self._run, writes=(self.controls,))]

    class _ProportionalMotor(Component):
        name = "motor"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1,))
            self.current = Signal("current", wp.float32, shape=(1,))

        def _run(self, _tick) -> None:
            v = float(self.voltage.read())
            self.current.write(np.array([v / 0.5], dtype=np.float32))  # 0.5 ohm winding

        def stages(self) -> list[Stage]:
            return [Stage("motor", "host", self._run, reads=(self.voltage,), writes=(self.current,))]

    bat = _make_battery(capacity=1.0, resistance=0.05, initial_charge=0.5)  # 22.8 V
    esc = Esc(None, "/Vehicle/rotor", channel=0, idle_duty=0.0, max_duty=1.0, bus_voltage=24.0, efficiency=1.0)
    loop = Loop(
        clock=Clock(dt=1.0),
        physics=_StubPhysics(),
        commands=[bat, esc],
        actuators=[_ProportionalMotor()],
        sensors=[],
        controllers=[_PulseController()],
        recorder=Recorder(),
    )
    try:
        # Tick 1 applies duty=1.0 (V=22.8 V -> motor draws 45.6 A); Tick 2 applies duty=0.0 and must reflect 1.0 * 45.6 A.
        assert loop.step()
        assert loop.step()
        rows_i = loop.recorder.histories["vehicle/commands/battery/pack_current"].history()["pack_current"]
        rows_s = loop.recorder.histories["vehicle/commands/battery/state_of_charge"].history()["state_of_charge"]
        assert rows_i[-1] == pytest.approx(22.8 / 0.5, rel=1e-4)
        assert rows_s[-1] < 0.5
        # Tick 3 observes zero motor current from tick 2's zero duty.
        assert loop.step()
        assert float(bat.pack_current.read()) == pytest.approx(0.0, abs=1e-6)
    finally:
        loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_battery_declared_between_escs_matches_all_orders_identically() -> None:
    """Electrical outputs are independent of command-role declaration order (Battery before, between, or after ESCs)."""

    def _run_order(order: str):
        bat = _make_battery(capacity=1.0, resistance=0.08, initial_charge=0.5)
        esc0 = Esc(None, "/Vehicle/r0", channel=0, bus_voltage=24.0, efficiency=0.85)
        esc0.name = "r0"
        esc1 = Esc(None, "/Vehicle/r1", channel=0, bus_voltage=24.0, efficiency=0.85)
        esc1.name = "r1"
        m0 = _LoadMotor(25.0)
        m0.path = "/Vehicle/r0"
        m0.name = "m0"
        m1 = _LoadMotor(25.0)
        m1.path = "/Vehicle/r1"
        m1.name = "m1"
        cmds = {"before": [bat, esc0, esc1], "between": [esc0, bat, esc1], "after": [esc0, esc1, bat]}[order]
        loop = Loop(
            clock=Clock(dt=0.5),
            physics=_StubPhysics(),
            commands=cmds,
            actuators=[m0, m1],
            sensors=[],
            controllers=[_LoadController(0.6)],
            connections=[(esc0, "current", m0, "current"), (esc1, "current", m1, "current")],
            recorder=Recorder(),
        )
        try:
            for _ in range(5):
                assert loop.step()
            return (
                loop.recorder.histories["vehicle/commands/battery/bus_voltage"].history()["bus_voltage"].copy(),
                loop.recorder.histories["vehicle/commands/battery/pack_current"].history()["pack_current"].copy(),
                loop.recorder.histories["vehicle/commands/r0/voltage"].history()["voltage"].copy(),
                loop.recorder.histories["vehicle/commands/r1/voltage"].history()["voltage"].copy(),
            )
        finally:
            loop.close()

    before = _run_order("before")
    between = _run_order("between")
    after = _run_order("after")
    for other in (between, after):
        for a, b in zip(before, other, strict=True):
            np.testing.assert_array_equal(a, b)
    # Both matching ESCs read the same voltage on every tick.
    np.testing.assert_array_equal(between[2], between[3])


@pytest.mark.usefixtures("warp_cpu")
def test_initially_disconnected_pack_starts_at_zero_voltage_before_substep_one_and_after_reset() -> None:
    """A pack starting below ``min_voltage`` or at zero charge delivers 0 V from substep 0 and after partial reset."""
    bat = _make_battery(
        capacity=1.0, resistance=0.05, initial_charge=0.5, min_voltage=23.0, num_envs=2
    )  # open-circuit voltage 22.8 V < 23.0 V
    esc = Esc(None, "/Vehicle/rotor", channel=0, bus_voltage=24.0, num_envs=2)
    esc.name = "rotor"
    loop = _make_loop(bat, esc, _LoadMotor(20.0, num_envs=2), _LoadController(1.0, num_envs=2), dt=0.1, num_envs=2)
    try:
        assert loop.step()
        v_esc = loop.recorder.histories["vehicle/commands/rotor/voltage"].history()["voltage"]
        v_bat = loop.recorder.histories["vehicle/commands/battery/bus_voltage"].history()["bus_voltage"]
        assert np.allclose(v_bat, 0.0, atol=1e-6)
        assert np.allclose(v_esc, 0.0, atol=1e-6)
        assert np.array_equal(bat._state_cur.cutoff.numpy(), [int(PowerSupplyBattery.Cutoff.UNDERVOLTAGE)] * 2)
        loop.reset_envs([0])
        assert np.allclose(bat.bus_voltage.read(), [0.0, 0.0], atol=1e-6)
        assert int(bat._state_cur.cutoff.numpy()[0]) == int(PowerSupplyBattery.Cutoff.UNDERVOLTAGE)
        assert loop.step()
        assert np.allclose(esc.voltage.read(), [0.0, 0.0], atol=1e-6)
    finally:
        loop.close()

    empty_bat = _make_battery(capacity=1.0, resistance=0.05, initial_charge=0.0, min_voltage=0.0)
    assert float(empty_bat.bus_voltage.default[0]) == pytest.approx(0.0, abs=1e-6)
    assert int(empty_bat._state_cur.cutoff.numpy()[0]) == int(PowerSupplyBattery.Cutoff.EMPTY)


@pytest.mark.usefixtures("warp_cpu")
def test_battery_undervoltage_cutoff_and_reset_before_and_after_wiring() -> None:
    """Battery resets cleanly before wiring, after wiring, and via ``reset_envs`` for partial environments."""
    bat = _make_battery(capacity=1.0, resistance=0.5, initial_charge=0.8, min_voltage=22.0, num_envs=2)
    bat._state_cur.state_of_charge.assign(np.array([0.2, 0.3], dtype=np.float64))
    bat._state_cur.cutoff.assign(np.array([1, 1], dtype=np.int32))
    bat.on_reset([])
    np.testing.assert_allclose(bat._state_cur.state_of_charge.numpy(), [0.2, 0.3])
    bat.on_reset([0])
    np.testing.assert_allclose(bat._state_cur.state_of_charge.numpy(), [0.8, 0.3])
    np.testing.assert_array_equal(bat._state_cur.cutoff.numpy(), [0, 1])
    bat.on_reset()
    np.testing.assert_allclose(bat._state_cur.state_of_charge.numpy(), [0.8, 0.8])
    np.testing.assert_allclose(bat._state_next.state_of_charge.numpy(), [0.8, 0.8])
    np.testing.assert_array_equal(bat._state_cur.cutoff.numpy(), [0, 0])
    with pytest.raises(IndexError, match="out of range"):
        bat.on_reset([2])

    esc = Esc(None, "/Vehicle/rotor", channel=0, bus_voltage=25.2, num_envs=2)
    with pytest.raises(IndexError, match="out of range"):
        esc.on_reset([2])
    with pytest.raises(TypeError, match="integer indices"):
        esc.on_reset([True])
    esc.on_reset([0])

    loop = _make_loop(bat, esc, _LoadMotor(20.0, num_envs=2), _LoadController(0.5, num_envs=2), dt=0.1, num_envs=2)
    try:
        for _ in range(3):
            assert loop.step()
        # On the cutoff-tripping step, both bus_voltage and reported pack_current reflect the open circuit (0).
        assert np.allclose(bat.bus_voltage.read(), [0.0, 0.0], atol=1e-6)
        assert np.allclose(bat.pack_current.read(), [0.0, 0.0], atol=1e-6)
        assert np.array_equal(bat._state_cur.cutoff.numpy(), [int(PowerSupplyBattery.Cutoff.UNDERVOLTAGE)] * 2)
        soc_at_trip = bat.state_of_charge.read().copy()

        # Stepping again while already disconnected keeps pack_current and bus_voltage at 0 and stops discharge.
        assert loop.step()
        assert np.allclose(bat.bus_voltage.read(), [0.0, 0.0], atol=1e-6)
        assert np.allclose(bat.pack_current.read(), [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(bat.state_of_charge.read(), soc_at_trip, atol=1e-6)

        loop.reset_envs([0])
        v, i, s = bat.bus_voltage.read(), bat.pack_current.read(), bat.state_of_charge.read()
        expected_v = float(np.interp(0.8, (0.0, 0.5, 1.0), (19.8, 22.8, 25.2)))
        assert v[0] == pytest.approx(expected_v, abs=1e-4) and v[1] == pytest.approx(0.0, abs=1e-6)
        assert np.allclose(i, [0.0, 0.0], atol=1e-6)
        assert s[0] == pytest.approx(0.8, abs=1e-5) and s[1] < 0.8
    finally:
        loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_battery_empty_cutoff_latches_and_zeroes_pack_current_with_min_voltage_zero() -> None:
    """Discharging to zero state of charge latches the empty cutoff and zeroes voltage and current even when ``min_voltage=0``."""
    bat = _make_battery(capacity=10.0 / 3600.0, resistance=0.01, initial_charge=0.25, min_voltage=0.0)
    esc = Esc(None, "/Vehicle/rotor", channel=0, bus_voltage=25.2)
    motor = _LoadMotor(20.0)  # duty 0.5 * 20 A = 10 A; drains 2.5 A*s in 0.25 s
    loop = _make_loop(bat, esc, motor, _LoadController(0.5), dt=1.0)
    try:
        for _ in range(4):
            assert loop.step()
        assert int(bat._state_cur.cutoff.numpy()[0]) == int(PowerSupplyBattery.Cutoff.EMPTY)
        assert float(bat.state_of_charge.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(bat.bus_voltage.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(bat.pack_current.read()) == pytest.approx(0.0, abs=1e-6)

        # Dropping load doesn't unlatch the empty cutoff; pack remains open-circuit until reset.
        motor.motor_current = 0.0
        assert loop.step()
        assert int(bat._state_cur.cutoff.numpy()[0]) == int(PowerSupplyBattery.Cutoff.EMPTY)
        assert float(bat.bus_voltage.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(bat.pack_current.read()) == pytest.approx(0.0, abs=1e-6)
    finally:
        loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_esc_nan_command_and_negative_motor_current_clamp_bus_current() -> None:
    """A NaN command zeroes ESC voltage and bus current, and negative motor current clamps bus current at zero."""
    bat = _make_battery(capacity=5.0, resistance=0.05, initial_charge=0.5)
    esc = Esc(None, "/Vehicle/rotor", channel=0, bus_voltage=25.2, efficiency=0.8)
    ctrl = _LoadController(float("nan"))
    motor = _LoadMotor(40.0)
    loop = _make_loop(bat, esc, motor, ctrl, dt=0.1)
    try:
        for _ in range(4):
            assert loop.step()
        assert float(esc.voltage.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(esc.bus_current.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(bat.pack_current.read()) == pytest.approx(0.0, abs=1e-6)

        # Positive command with negative (braking) motor current drives terminal voltage but clamps bus_current >= 0.
        ctrl.throttle = 0.5
        motor.motor_current = -30.0
        for _ in range(4):
            assert loop.step()
        assert float(esc.voltage.read()) == pytest.approx(0.5 * 22.8, abs=1e-4)
        assert float(esc.bus_current.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(bat.pack_current.read()) == pytest.approx(0.0, abs=1e-6)
    finally:
        loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_zero_esc_battery_and_root_path_name_fallback() -> None:
    """A battery with no connected ESCs holds open-circuit voltage and zero pack current, and guards empty leaf names."""
    bat = Battery(
        None,
        "/",
        capacity=5.0,
        internal_resistance=0.05,
        ocv_curve=((0.0, 19.8), (0.5, 22.8), (1.0, 25.2)),
        initial_charge=0.5,
    )
    assert bat.name == "battery"
    assert [s.name for s in bat.stages()] == ["battery"]
    loop = Loop(
        clock=Clock(dt=0.5),
        physics=_StubPhysics(),
        commands=[bat],
        actuators=[],
        sensors=[],
        controllers=[],
        recorder=Recorder(),
    )
    try:
        for _ in range(4):
            assert loop.step()
        assert float(bat.pack_current.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(bat.bus_voltage.read()) == pytest.approx(22.8, abs=1e-4)
        assert float(bat.state_of_charge.read()) == pytest.approx(0.5, abs=1e-5)
    finally:
        loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_battery_min_voltage_zero_disables_undervoltage_cutoff_under_overload() -> None:
    """Setting ``min_voltage=0`` never latches cutoff even when ``I_bus * R_int > U_oc``."""
    bat = _make_battery(capacity=1.0, resistance=1.0, initial_charge=1.0, min_voltage=0.0)
    esc = Esc(None, "/Vehicle/rotor", channel=0, bus_voltage=25.2)
    motor = _LoadMotor(30.0)  # full duty * 30 A = 30 A; sag 30 V > 25.2 V open-circuit voltage
    loop = _make_loop(bat, esc, motor, _LoadController(1.0), dt=0.01)
    try:
        for _ in range(3):
            assert loop.step()
        assert int(bat._state_cur.cutoff.numpy()[0]) == 0
        assert float(bat.bus_voltage.read()) == pytest.approx(0.0, abs=1e-6)
        # Drop load back to zero: because cutoff never latched, bus voltage recovers to open-circuit voltage.
        motor.motor_current = 0.0
        for _ in range(3):
            assert loop.step()
        assert int(bat._state_cur.cutoff.numpy()[0]) == 0 and float(bat.bus_voltage.read()) > 25.0
    finally:
        loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_usd_quad_battery_after_rotors_substep0_voltage_and_flight(tmp_path) -> None:
    """A Universal Scene Description (USD) quad with ``NexusBatteryAPI`` after its rotors starts at pack voltage."""
    pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.core.registry import Registry
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    path = quad.author(tmp_path / "quad_battery.usda")
    stage = pxr.Usd.Stage.Open(str(path))
    pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Controller").GetPrim().AddAppliedSchema("NexusPx4API_1")
    # Declare Battery after all four rotors so ESC stages precede Battery in command order.
    bat_prim = pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Battery").GetPrim()
    bat_prim.ApplyAPI("NexusBatteryAPI")
    for attr, val in (
        ("nexus:capacity", 2.0),
        ("nexus:internalResistance", 0.05),
        ("nexus:ocvCurve", [pxr.Gf.Vec2f(0.0, 19.8), pxr.Gf.Vec2f(0.5, 22.8), pxr.Gf.Vec2f(1.0, 25.2)]),
        ("nexus:initialCharge", 0.5),  # 22.8 V, distinct from ESC busVoltage 24.0 V
    ):
        bat_prim.GetAttribute(attr).Set(val)
    stage.GetRootLayer().Save()

    # RotorPropulsion explicitly rejects battery-equipped stages rather than silently running at constant fallback V_bus.
    from nexus_uav._src.build.assembly import build_physics, build_scenario
    from nexus_uav._src.physics.vehicle import VehicleUsd
    from nexus_uav._src.vehicle.propulsion import RotorPropulsion

    vusd = VehicleUsd({"usd_path": str(path)})
    cfg = build_scenario()
    cfg["physics"]["force_cpu"] = True
    cfg["physics"]["scene"] = sv.SCENE
    phys = build_physics("quad_battery", cfg, vusd)
    with pytest.raises(ValueError, match="NexusBatteryAPI"):
        RotorPropulsion(phys.model, vusd)

    class _FullThrottle(quad.Commands):
        def __init__(self, **kwargs):
            super().__init__((1.0, 1.0, 1.0, 1.0))

    with Sim(
        str(path), scene=sv.SCENE, device="cpu", max_steps=20, registry=Registry({"NexusPx4API_1": _FullThrottle})
    ) as sim:
        assert [c.name for c in sim._loop().commands][-1] == "battery"
        sim.run()
        v_hist = sim["vehicle/commands/battery/bus_voltage"].history()
        s_hist = sim["vehicle/commands/battery/state_of_charge"].history()
        i_hist = sim["vehicle/commands/battery/pack_current"].history()
        esc0_v = sim["vehicle/commands/rotor_0/voltage"].history()["voltage"]
        total_esc_i = sum(sim[f"vehicle/commands/rotor_{k}/bus_current"].history()["bus_current"][-1] for k in range(4))

    assert (v_hist["t"][0], v_hist["bus_voltage"][0], s_hist["state_of_charge"][0], i_hist["pack_current"][0]) == (
        pytest.approx(0.0),
        pytest.approx(22.8, abs=1e-4),
        pytest.approx(0.5, abs=1e-5),
        pytest.approx(0.0, abs=1e-6),
    )
    # Tick 1 substep 0 runs rotor_0 ESC before Battery and still reads 22.8 V, not 0 V or ESC fallback 24 V.
    assert esc0_v[1] == pytest.approx(22.8, abs=1e-4)
    assert total_esc_i > 1.0 and i_hist["pack_current"][-1] == pytest.approx(total_esc_i, rel=1e-4, abs=1e-4)
    ocv_end = float(np.interp(s_hist["state_of_charge"][-1], (0.0, 0.5, 1.0), (19.8, 22.8, 25.2)))
    assert v_hist["bus_voltage"][-1] == pytest.approx(ocv_end - 0.05 * total_esc_i, rel=1e-2, abs=5e-2)
    assert s_hist["state_of_charge"][-1] < 0.5


@pytest.mark.usefixtures("warp_cpu")
def test_hover_drifts_down_as_pack_empties_and_altitude_controller_raises_command(tmp_path) -> None:
    """Constant hover throttle sinks as a small pack discharges, while an altitude-hold controller raises command."""
    pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.vehicle.rotors import command_lines
    from nexus_uav._src.vehicle.rotors import rotors as read_rotors
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    def _author_hover_quad(name: str, capacity_ah: float) -> str:
        p = quad.author(tmp_path / name)
        st = pxr.Usd.Stage.Open(str(p))
        pxr.UsdGeom.Scope.Define(st, f"{quad.ROOT}/Controller").GetPrim().AddAppliedSchema("NexusPx4API_1")
        bp = pxr.UsdGeom.Scope.Define(st, f"{quad.ROOT}/Battery").GetPrim()
        bp.ApplyAPI("NexusBatteryAPI")
        bp.GetAttribute("nexus:capacity").Set(float(capacity_ah))
        bp.GetAttribute("nexus:internalResistance").Set(0.05)
        bp.GetAttribute("nexus:ocvCurve").Set([pxr.Gf.Vec2f(0.0, 14.0), pxr.Gf.Vec2f(1.0, 24.0)])
        bp.GetAttribute("nexus:initialCharge").Set(1.0)
        st.GetRootLayer().Save()
        return str(p)

    full_path = _author_hover_quad("hover_large.usda", capacity_ah=500.0)
    drain_path = _author_hover_quad("hover_drain.usda", capacity_ah=0.018)

    # Compute exact open-loop hover throttle at initial 24 V bus for the 1.08 kg quad fixture (1.0 + 4 * 0.02 kg).
    declared = read_rotors(full_path)
    lines = command_lines(declared)
    omega_hover = np.sqrt((1.08 * 9.81 / 4.0) / declared[0].propeller["ct"]) * (2.0 * np.pi / 60.0)
    u_hover = float(np.clip(lines[0, 0] * omega_hover + lines[0, 1] * omega_hover**2 - lines[0, 2], 0.0, 1.0))

    # Climb smoothly to z = 1.5 m under altitude hold, settle, then compare fixed hover throttle against active hold.
    class _ClimbThenHover(Component):
        def __init__(self, *, hold_after: bool, fixed_u: float | None = None) -> None:
            self.hold_after = hold_after
            self.fixed_u = fixed_u
            self.pose = Signal("pose", PoseTwist, shape=(1,))
            self.controls = Signal("controls", wp.float32, shape=(1, 4))
            self._step = 0
            self._z_ref = 1.5
            self._err_int = 0.0
            self._locked_u = u_hover

        def _run(self, _tick) -> None:
            p = self.pose.read()
            z, vz = float(p.position[2]), float(p.linear_velocity[2])
            err = self._z_ref - z
            u_pid = float(np.clip(u_hover + 0.6 * err - 0.30 * vz, 0.0, 1.0))
            if self._step < 500 or self.hold_after:
                u = u_pid
                if self._step == 499:
                    self._locked_u = u_pid if self.fixed_u is None else self.fixed_u
            else:
                u = self._locked_u
            self._step += 1
            self.controls.write(np.array([[u, u, u, u]], dtype=np.float32))

        def stages(self) -> list[Stage]:
            return [Stage("ctrl", "host", self._run, reads=(self.pose,), writes=(self.controls,))]

    def _fly(
        vehicle_path: str, *, hold_after: bool, fixed_u: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        class _Ctrl(_ClimbThenHover):
            def __init__(self, **kwargs):
                super().__init__(hold_after=hold_after, fixed_u=fixed_u)

        with Sim(
            vehicle_path,
            scene=sv.SCENE,
            device="cpu",
            max_steps=950,
            registry=Registry({"NexusPx4API_1": _Ctrl}),
        ) as sim:
            sim.run()
            z = sim[f"vehicle/body/{sim.base_body}"].history()["position"][:, 2].copy()
            u = sim["vehicle/controllers/controller/controls"].history()["controls"][:, 0].copy()
            v = sim["vehicle/commands/battery/bus_voltage"].history()["bus_voltage"].copy()
            return z, u, v

    _, u_hold_large, _ = _fly(full_path, hold_after=True)
    hover_trim = float(np.mean(u_hold_large[-50:]))
    z_const_large, _, v_large = _fly(full_path, hold_after=False, fixed_u=hover_trim)
    z_const_drain, _, v_drain = _fly(drain_path, hold_after=False, fixed_u=hover_trim)
    z_hold_drain, u_hold_drain, v_hold = _fly(drain_path, hold_after=True)

    # Constant hover trim holds altitude on the full pack, but sinks on the draining pack as voltage falls.
    assert abs(float(z_const_large[-1]) - float(z_const_large[500])) < 0.15
    assert v_drain[-1] < v_large[-1] - 2.0
    assert float(z_const_drain[-1]) < float(z_const_large[-1]) - 0.30
    # Closed-loop altitude hold on the same draining pack keeps altitude while raising throttle command.
    assert v_hold[-1] < v_hold[500] - 2.0
    assert float(z_hold_drain[-1]) > float(z_const_drain[-1]) + 0.30
    assert float(np.mean(u_hold_drain[-50:])) > float(np.mean(u_hold_drain[500:550])) + 0.05


@pytest.mark.usefixtures("warp_cpu")
def test_usd_two_batteries_explicit_bus_current_and_bus_voltage_subset_wiring(tmp_path) -> None:
    """Multi-battery USD vehicles wire disjoint ESC subsets via ``nexus:inputs:bus_current`` and ``nexus:inputs:bus_voltage``."""
    pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.core.registry import Registry
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    path = quad.author(tmp_path / "quad_two_batteries.usda")
    stage = pxr.Usd.Stage.Open(str(path))
    pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Controller").GetPrim().AddAppliedSchema("NexusPx4API_1")

    for bat_name, init_soc, rotors in (
        ("BatteryA", 1.0, (0, 1)),
        ("BatteryB", 0.25, (2, 3)),
    ):
        bat_path = f"{quad.ROOT}/{bat_name}"
        bat_prim = pxr.UsdGeom.Scope.Define(stage, bat_path).GetPrim()
        bat_prim.ApplyAPI("NexusBatteryAPI")
        for attr, val in (
            ("nexus:capacity", 2.0),
            ("nexus:internalResistance", 0.05),
            ("nexus:ocvCurve", [pxr.Gf.Vec2f(0.0, 19.8), pxr.Gf.Vec2f(0.5, 22.8), pxr.Gf.Vec2f(1.0, 25.2)]),
            ("nexus:initialCharge", init_soc),
        ):
            bat_prim.GetAttribute(attr).Set(val)
        rotor_paths = [pxr.Sdf.Path(f"{quad.ROOT}/rotor_{k}") for k in rotors]
        bat_prim.GetRelationship("nexus:inputs:bus_current").SetTargets(rotor_paths)
        for r_path in rotor_paths:
            stage.GetPrimAtPath(r_path).GetRelationship("nexus:inputs:bus_voltage").SetTargets([pxr.Sdf.Path(bat_path)])
    stage.GetRootLayer().Save()

    # assembly.elements() used by example controllers also resolves authored two-pack connections cleanly.
    from nexus_uav._src.build.assembly import build_physics, build_scenario, elements
    from nexus_uav._src.physics.vehicle import VehicleUsd

    vusd = VehicleUsd({"usd_path": str(path)})
    cfg = build_scenario()
    cfg["physics"]["force_cpu"] = True
    cfg["physics"]["scene"] = sv.SCENE
    phys = build_physics("two_bat_elements", cfg, vusd)
    cmds, acts, forces, conns = elements(phys, vusd)
    el_loop = Loop(
        clock=Clock(dt=0.004),
        physics=phys,
        commands=cmds,
        actuators=acts,
        forces=forces,
        sensors=[],
        controllers=[quad.Commands((1.0, 1.0, 1.0, 1.0))],
        connections=conns,
        recorder=Recorder(),
    )
    try:
        for _ in range(3):
            assert el_loop.step()
    finally:
        el_loop.close()

    class _FullThrottle(quad.Commands):
        def __init__(self, **kwargs):
            super().__init__((1.0, 1.0, 1.0, 1.0))

    with Sim(
        str(path), scene=sv.SCENE, device="cpu", max_steps=15, registry=Registry({"NexusPx4API_1": _FullThrottle})
    ) as sim:
        bats = [c for c in sim._loop().commands if isinstance(c, Battery)]
        assert [b.stages()[0].name for b in bats] == ["battery", "battery"]
        sim.run()
        v_a = sim["vehicle/commands/batterya/bus_voltage"].history()["bus_voltage"]
        v_b = sim["vehicle/commands/batteryb/bus_voltage"].history()["bus_voltage"]
        i_a = sim["vehicle/commands/batterya/pack_current"].history()["pack_current"]
        i_b = sim["vehicle/commands/batteryb/pack_current"].history()["pack_current"]
        esc_v = [sim[f"vehicle/commands/rotor_{k}/voltage"].history()["voltage"] for k in range(4)]
        esc_i = [sim[f"vehicle/commands/rotor_{k}/bus_current"].history()["bus_current"][-1] for k in range(4)]

    # Tick 1 ESC voltages follow their explicitly wired battery's initial open-circuit voltage (25.2 V and 21.3 V).
    assert esc_v[0][1] == pytest.approx(25.2, abs=1e-4) and esc_v[1][1] == pytest.approx(25.2, abs=1e-4)
    assert esc_v[2][1] == pytest.approx(21.3, abs=1e-4) and esc_v[3][1] == pytest.approx(21.3, abs=1e-4)
    # Each pack carries only its wired pair of ESCs, not all four rotors.
    sum_a, sum_b = esc_i[0] + esc_i[1], esc_i[2] + esc_i[3]
    assert sum_a > 0.5 and sum_b > 0.5
    assert i_a[-1] == pytest.approx(sum_a, rel=1e-4, abs=1e-4)
    assert i_b[-1] == pytest.approx(sum_b, rel=1e-4, abs=1e-4)
    assert v_a[-1] < 25.2 and v_b[-1] < 21.3


@pytest.mark.gpu
def test_battery_runs_inside_cuda_graph_capture() -> None:
    """Batched Battery + ESC + Motor inside a captured CUDA graph match CPU and support partial CUDA tensor resets."""

    def _run(device: str):
        with wp.ScopedDevice(device):
            bat = _make_battery(capacity=1.0, resistance=0.05, initial_charge=0.8, num_envs=2)
            esc = Esc(None, "/Vehicle/rotor", channel=0, bus_voltage=25.2, efficiency=0.8, num_envs=2)
            loop = _make_loop(
                bat,
                esc,
                _LoadMotor([30.0, 50.0], num_envs=2),
                _LoadController([0.4, 0.8], num_envs=2),
                dt=0.5,
                num_envs=2,
            )
            try:
                for _ in range(4):
                    assert loop.step()
                captured = loop.engine.captured
                before = (
                    bat.bus_voltage.read().copy(),
                    bat.pack_current.read().copy(),
                    bat.state_of_charge.read().copy(),
                )
                reset_ids = wp.array([0], dtype=wp.int32, device=device) if device == "cuda" else [0]
                loop.reset_envs(reset_ids)
                at_reset = (
                    bat.bus_voltage.read().copy(),
                    bat.pack_current.read().copy(),
                    bat.state_of_charge.read().copy(),
                )
                for _ in range(2):
                    assert loop.step()
                after = (
                    bat.bus_voltage.read().copy(),
                    bat.pack_current.read().copy(),
                    bat.state_of_charge.read().copy(),
                )
                return captured, before, at_reset, after
            finally:
                loop.close()

    _, cpu_before, cpu_reset, cpu_after = _run("cpu")
    cuda_captured, cuda_before, cuda_reset, cuda_after = _run("cuda")

    assert cuda_captured
    for cuda_stage, cpu_stage in ((cuda_before, cpu_before), (cuda_reset, cpu_reset), (cuda_after, cpu_after)):
        for cuda_arr, cpu_arr in zip(cuda_stage, cpu_stage, strict=True):
            np.testing.assert_allclose(cuda_arr, cpu_arr, rtol=1e-5, atol=1e-5)
    # Env 0 reset to initial state while env 1 retained its discharged state across the partial CUDA reset.
    expected_init_v = float(np.interp(0.8, (0.0, 0.5, 1.0), (19.8, 22.8, 25.2)))
    assert cuda_reset[0][0] == pytest.approx(expected_init_v, abs=1e-4)
    assert cuda_reset[1][0] == pytest.approx(0.0, abs=1e-6)
    assert cuda_reset[2][0] == pytest.approx(0.8, abs=1e-5) and cuda_reset[2][1] < 0.8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capacity": 0.0},
        {"capacity": -1.0},
        {"capacity": float("nan")},
        {"capacity": float("inf")},
        {"capacity": float("-inf")},
        {"capacity": True},
        {"capacity": False},
        {"internal_resistance": -0.1},
        {"internal_resistance": float("nan")},
        {"internal_resistance": float("inf")},
        {"internal_resistance": True},
        {"internal_resistance": False},
        {"min_voltage": -1.0},
        {"min_voltage": float("nan")},
        {"min_voltage": float("inf")},
        {"min_voltage": True},
        {"min_voltage": False},
        {"initial_charge": -0.01},
        {"initial_charge": 1.01},
        {"initial_charge": float("nan")},
        {"initial_charge": float("inf")},
        {"initial_charge": True},
        {"initial_charge": False},
        {"ocv_curve": ((0.1, 20.0), (1.0, 25.2))},
        {"ocv_curve": ((0.0, 20.0), (0.9, 25.2))},
        {"ocv_curve": ((0.0, 20.0), (0.5, 22.0), (0.5, 23.0), (1.0, 25.2))},
        {"ocv_curve": ((0.0, 20.0), (0.6, 22.0), (0.4, 23.0), (1.0, 25.2))},
        {"ocv_curve": ((0.0, 20.0), (float("nan"), 22.0), (1.0, 25.2))},
        {"ocv_curve": ((0.0, 20.0),)},
        {"ocv_curve": ((0.0, 20.0, 1.0), (1.0, 25.2))},
        {"ocv_curve": ((False, 20.0), (True, 25.2))},
        {"ocv_curve": ((0.0, 20.0), (True, 25.2))},
        {"ocv_curve": ((0.0, 0.0), (1.0, 25.2))},
        {"ocv_curve": ((0.0, -1.0), (1.0, 25.2))},
        {"ocv_curve": ((0.0, 25.2), (1.0, 22.0))},
        {"ocv_curve": ((0.0, 20.0), (1.0, float("nan")))},
        {"ocv_curve": ((0.0, 20.0), (1.0, float("inf")))},
        {"ocv_curve": ((0.0, 20.0), (1.0, True))},
        {"ocv_curve": ((0.0, False), (1.0, 25.2))},
        {"num_envs": 0},
        {"num_envs": -1},
        {"num_envs": True},
        {"num_envs": False},
    ],
)
def test_battery_parameter_validation_matrix(kwargs: dict) -> None:
    """Every invalid battery parameter, curve pair, or boolean input raises ``ValueError``."""
    base = {
        "capacity": 5.0,
        "internal_resistance": 0.03,
        "ocv_curve": ((0.0, 20.0), (1.0, 25.2)),
        "initial_charge": 1.0,
        "min_voltage": 0.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        Battery(None, "/Vehicle/Battery", **base)


@pytest.mark.parametrize("efficiency", [0.0, -0.5, 1.5, float("nan"), float("inf"), float("-inf"), True, False])
def test_esc_efficiency_validation(efficiency) -> None:
    """Invalid ESC efficiency values (out of range, non-finite, or bool) raise ``ValueError``."""
    with pytest.raises(ValueError, match="efficiency"):
        Esc(None, "/Vehicle/rotor", channel=0, bus_voltage=25.2, efficiency=efficiency)


@pytest.mark.usefixtures("warp_cpu")
def test_esc_terminal_voltage_reflects_sag_and_cutoff_with_one_substep_lag() -> None:
    """Motor terminal voltage reflects sag and cutoff on the next substep (exact one-substep lag)."""
    bat = Battery(
        None,
        "/Vehicle/Battery",
        capacity=100.0,
        internal_resistance=0.05,
        ocv_curve=((0.0, 24.0), (1.0, 24.0)),
        initial_charge=1.0,
        min_voltage=0.0,
    )
    esc = Esc(None, "/Vehicle/rotor", channel=0, idle_duty=0.0, max_duty=1.0, bus_voltage=24.0, efficiency=1.0)
    esc.name = "rotor"
    motor = _LoadMotor(40.0)
    ctrl = _LoadController(1.0)
    loop = _make_loop(bat, esc, motor, ctrl, dt=0.01)
    try:
        # Substep 1: motor draws 40 A after receiving full 24.0 V terminal voltage.
        assert loop.step()
        assert float(bat.bus_voltage.read()) == pytest.approx(24.0, abs=1e-4)
        assert float(esc.voltage.read()) == pytest.approx(24.0, abs=1e-4)
        # Substep 2: sagged 22.0 V bus immediately reaches motor terminal voltage on the next substep.
        assert loop.step()
        assert float(bat.pack_current.read()) == pytest.approx(40.0, abs=1e-4)
        assert float(bat.bus_voltage.read()) == pytest.approx(22.0, abs=1e-3)
        assert float(esc.voltage.read()) == pytest.approx(22.0, abs=1e-3)
    finally:
        loop.close()

    # Cutoff trips on substep 2 (22.0 V < 22.5 V min_voltage) and cuts motor terminal voltage to 0 V on substep 2 itself.
    cut_bat = Battery(
        None,
        "/Vehicle/Battery",
        capacity=100.0,
        internal_resistance=0.05,
        ocv_curve=((0.0, 24.0), (1.0, 24.0)),
        initial_charge=1.0,
        min_voltage=22.5,
    )
    cut_esc = Esc(None, "/Vehicle/rotor", channel=0, idle_duty=0.0, max_duty=1.0, bus_voltage=24.0, efficiency=1.0)
    cut_esc.name = "rotor"
    cut_loop = _make_loop(cut_bat, cut_esc, _LoadMotor(40.0), _LoadController(1.0), dt=0.01)
    try:
        assert cut_loop.step()
        assert float(cut_esc.voltage.read()) == pytest.approx(24.0, abs=1e-4)
        assert cut_loop.step()
        assert float(cut_bat.bus_voltage.read()) == pytest.approx(0.0, abs=1e-6)
        assert float(cut_esc.voltage.read()) == pytest.approx(0.0, abs=1e-6)
    finally:
        cut_loop.close()


@pytest.mark.usefixtures("warp_cpu")
def test_substep_role_ordering_preserves_multistage_component_order() -> None:
    """``build_ring`` runs cross-component writers before a list reader without inverting that component's own stages."""
    from nexus_uav._src.core.stages import build_ring

    order: list[str] = []

    class _LoadWriter(Component):
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.load = Signal("load", wp.float32, shape=(1,))

        def stages(self) -> list[Stage]:
            return [Stage(f"write_{self.tag}", "device", lambda t: order.append(self.tag), writes=(self.load,))]

    class _Limiter(Component):
        def __init__(self) -> None:
            self.loads = Signal("load", list[wp.float32], shape=(1,), default=())
            self.out = Signal("limited", wp.float32, shape=(1,))

        def stages(self) -> list[Stage]:
            return [
                Stage("aggregate", "device", lambda t: order.append("aggregate"), reads=(self.loads,)),
                Stage("apply", "device", lambda t: order.append("apply"), writes=(self.out,)),
            ]

    class _DummyClock(Component):
        def stages(self) -> list[Stage]:
            return [Stage("clock", "device", lambda t: None)]

    ring = build_ring(
        clock=_DummyClock(),
        physics=_StubPhysics(),
        roles={"command": [_Limiter(), _LoadWriter("w0"), _LoadWriter("w1")]},
        record=Stage("record", "device", lambda t: None),
        substeps=1,
    )
    cmd_names = [b.stage.name for b in ring if b.role == "command"]
    assert cmd_names == ["write_w0", "write_w1", "aggregate", "apply"]


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_px4_schema_accepts_explicit_battery_input_relationships_in_usd(tmp_path) -> None:
    """``NexusPx4API_1`` authors ``nexus:inputs:bus_voltage`` (and companion signals) to select one pack in a two-pack vehicle."""
    pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    path = quad.author(tmp_path / "px4_select_pack.usda")
    stage = pxr.Usd.Stage.Open(str(path))
    ctrl_prim = pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Controller").GetPrim()
    ctrl_prim.AddAppliedSchema("NexusPx4API_1")
    sitl_prim = pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Px4Sitl").GetPrim()
    sitl_prim.ApplyAPI("NexusPx4SitlAPI")
    sitl_prim.GetAttribute("nexus:airframe").Set("astro_max")
    for bat_name, init_soc, rotors in (("BatteryA", 0.9, (0, 1)), ("BatteryB", 0.3, (2, 3))):
        bp = pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/{bat_name}").GetPrim()
        bp.ApplyAPI("NexusBatteryAPI")
        bp.GetAttribute("nexus:capacity").Set(2.0)
        bp.GetAttribute("nexus:internalResistance").Set(0.05)
        bp.GetAttribute("nexus:ocvCurve").Set([pxr.Gf.Vec2f(0.0, 20.0), pxr.Gf.Vec2f(1.0, 25.2)])
        bp.GetAttribute("nexus:initialCharge").Set(init_soc)
        rotor_paths = [pxr.Sdf.Path(f"{quad.ROOT}/rotor_{k}") for k in rotors]
        bp.GetRelationship("nexus:inputs:bus_current").SetTargets(rotor_paths)
        for rp in rotor_paths:
            stage.GetPrimAtPath(rp).GetRelationship("nexus:inputs:bus_voltage").SetTargets(
                [pxr.Sdf.Path(f"{quad.ROOT}/{bat_name}")]
            )
    bat_a = [pxr.Sdf.Path(f"{quad.ROOT}/BatteryA")]
    for sig in ("bus_voltage", "pack_current", "state_of_charge", "discharged_mah"):
        ctrl_prim.GetRelationship(f"nexus:inputs:{sig}").SetTargets(bat_a)
    stage.GetRootLayer().Save()

    with Sim(
        str(path),
        scene=sv.SCENE,
        device="cpu",
        max_steps=1,
        registry=Registry({"NexusPx4SitlAPI": Px4Fake}),
    ) as sim:
        sim.run()
        px4_ctrl = next(c for c in sim._orch.controllers if isinstance(c, Px4MavlinkController))
        assert px4_ctrl.bus_voltage.writers == ("batterya",)
        assert px4_ctrl.pack_current.writers == ("batterya",)
        assert px4_ctrl.state_of_charge.writers == ("batterya",)
        assert px4_ctrl.discharged_mah.writers == ("batterya",)
