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
) -> Battery:
    return Battery(
        None,
        "/Vehicle/Battery",
        capacity=capacity,
        internal_resistance=resistance,
        ocv_charge=(0.0, 0.5, 1.0),
        ocv_voltage=(19.8, 22.8, 25.2),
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
def test_battery_sags_by_r_int_and_discharges_over_ticks() -> None:
    """Initial row holds open-circuit voltage and initial charge; load induces sag and coulomb discharge."""
    bat = _make_battery(capacity=1.0, resistance=0.05, initial_charge=0.5)  # open-circuit voltage is 22.8 V
    esc = Esc(None, "/Vehicle/rotor", channel=0, idle_duty=0.0, max_duty=1.0, bus_voltage=24.0, efficiency=0.8)
    # Reflected bus current = duty (0.5) * I_motor (40 A) / efficiency (0.8) = 25 A.
    loop = _make_loop(bat, esc, _LoadMotor(40.0), _LoadController(0.5), dt=1.0)
    try:
        for _ in range(5):
            assert loop.step()
        hist_v = loop.recorder.histories["vehicle/commands/battery/bus_voltage"].history()
        rows_v = hist_v["bus_voltage"]
        rows_i = loop.recorder.histories["vehicle/commands/battery/pack_current"].history()["pack_current"]
        rows_s = loop.recorder.histories["vehicle/commands/battery/state_of_charge"].history()["state_of_charge"]
        # Row 0 at t = 0 reflects initial state of charge and open-circuit voltage, not 0 or ESC fallback 24 V.
        assert (hist_v["t"][0], rows_v[0], rows_s[0], rows_i[0]) == (
            pytest.approx(0.0),
            pytest.approx(22.8, abs=1e-4),
            pytest.approx(0.5, abs=1e-5),
            pytest.approx(0.0, abs=1e-6),
        )
        # After lag settles, pack current is 25 A, sag is 0.05 * 25 = 1.25 V, and charge drops 25 / 3600 per s.
        assert rows_i[-1] == pytest.approx(25.0, abs=1e-4)
        assert rows_v[-1] < 22.8 - 1.25 and rows_s[-1] < rows_s[-2] < 0.5
        assert (rows_s[-2] - rows_s[-1]) == pytest.approx(25.0 / 3600.0, abs=1e-5)
    finally:
        loop.close()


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
        ocv_charge=(0.0, 0.5, 1.0),
        ocv_voltage=(19.8, 22.8, 25.2),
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
        ("nexus:ocvCharge", [0.0, 0.5, 1.0]),
        ("nexus:ocvVoltage", [19.8, 22.8, 25.2]),
        ("nexus:initialCharge", 0.5),  # 22.8 V, distinct from ESC busVoltage 24.0 V
    ):
        bat_prim.GetAttribute(attr).Set(val)
    stage.GetRootLayer().Save()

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
    assert v_hist["bus_voltage"][-1] < 22.8 - 0.05 * total_esc_i + 1e-3 and s_hist["state_of_charge"][-1] < 0.5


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
            ("nexus:ocvCharge", [0.0, 0.5, 1.0]),
            ("nexus:ocvVoltage", [19.8, 22.8, 25.2]),
            ("nexus:initialCharge", init_soc),
        ):
            bat_prim.GetAttribute(attr).Set(val)
        rotor_paths = [pxr.Sdf.Path(f"{quad.ROOT}/rotor_{k}") for k in rotors]
        bat_prim.GetRelationship("nexus:inputs:bus_current").SetTargets(rotor_paths)
        for r_path in rotor_paths:
            stage.GetPrimAtPath(r_path).GetRelationship("nexus:inputs:bus_voltage").SetTargets([pxr.Sdf.Path(bat_path)])
    stage.GetRootLayer().Save()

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
        {"ocv_charge": (0.1, 1.0)},
        {"ocv_charge": (0.0, 0.9)},
        {"ocv_charge": (0.0, 0.5, 0.5, 1.0), "ocv_voltage": (20.0, 22.0, 23.0, 25.2)},
        {"ocv_charge": (0.0, 0.6, 0.4, 1.0), "ocv_voltage": (20.0, 22.0, 23.0, 25.2)},
        {"ocv_charge": (0.0, float("nan"), 1.0), "ocv_voltage": (20.0, 22.0, 25.2)},
        {"ocv_charge": (0.0,), "ocv_voltage": (20.0,)},
        {"ocv_charge": (0.0, 0.5, 1.0), "ocv_voltage": (20.0, 25.2)},
        {"ocv_charge": (False, True)},
        {"ocv_charge": (0.0, True)},
        {"ocv_voltage": (0.0, 25.2)},
        {"ocv_voltage": (-1.0, 25.2)},
        {"ocv_voltage": (25.2, 22.0)},
        {"ocv_voltage": (20.0, float("nan"))},
        {"ocv_voltage": (20.0, float("inf"))},
        {"ocv_voltage": (20.0, True)},
        {"ocv_voltage": (False, 25.2)},
        {"num_envs": 0},
        {"num_envs": -1},
        {"num_envs": True},
        {"num_envs": False},
    ],
)
def test_battery_parameter_validation_matrix(kwargs: dict) -> None:
    """Every invalid battery parameter, curve breakpoint/voltage, or boolean input raises ``ValueError``."""
    base = {
        "capacity": 5.0,
        "internal_resistance": 0.03,
        "ocv_charge": (0.0, 1.0),
        "ocv_voltage": (20.0, 25.2),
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
