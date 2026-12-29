"""The rotors' Electronic Speed Controllers (ESCs): open-loop duty and voltage-compensated throttle modes.

PYTEST_DONT_REWRITE: this module defines a ``@wp.kernel``; pytest's assertion rewriting feeds Warp's
codegen an exec()-compiled module, which Warp refuses.
"""

import math

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.vehicle.commands.esc import Esc, Escs

pytestmark = pytest.mark.usefixtures("warp_cpu")


@wp.kernel
def _sum_voltage_2d(voltage: wp.array2d(dtype=float), out: wp.array(dtype=float)):
    v, i = wp.tid()
    wp.atomic_add(out, 0, voltage[v, i])


def test_each_rotor_of_each_vehicle_takes_its_own_command_from_its_channel_with_its_own_duty_map():
    """Each rotor of each vehicle takes its own command from its channel, with its own duty map.

    Given the rotors of two vehicles, the first rotor on channel 1 with a duty map from 0.1 to 1, the second on
    channel 0 with one from 0.2 to 0.8, the first vehicle's bus at 24 V and the second's at 12 V, when the ESCs
    write the commands [[0.5, 2.0], [-1.0, 0.25]], then the voltages are 24, 12, 3.9 and 2.4 V.
    """
    voltage = wp.zeros((2, 2), dtype=float)
    escs = Escs(channels=[1, 0], idle_duty=[0.1, 0.2], max_duty=[1.0, 0.8])

    escs.write(
        wp.array([[0.5, 2.0], [-1.0, 0.25]], dtype=float), wp.array([[24.0, 24.0], [12.0, 12.0]], dtype=float), voltage
    )

    np.testing.assert_allclose(voltage.numpy(), [[24.0, 12.0], [3.9, 2.4]], rtol=1e-5)


def test_a_nan_command_switches_no_voltage_onto_its_motor():
    """A NaN command, an autopilot's no output, switches no voltage onto the rotor's motor, whatever its idle duty.

    Given a rotor on channel 0 with a duty map from 0.1 to 1 on a 24 V bus, when the ESC writes the command NaN, then
    the voltage is 0 V, where a command of 0 gives the idle's 2.4 V.
    """
    voltage = wp.zeros((1, 1), dtype=float)
    escs = Escs(channels=[0], idle_duty=[0.1], max_duty=[1.0])

    escs.write(wp.array([[np.nan]], dtype=float), wp.array([[24.0]], dtype=float), voltage)

    assert voltage.numpy()[0, 0] == 0.0


def test_voltage_compensated_escs_hold_terminal_voltage_across_sag_and_saturate():
    """Voltage-compensated mode holds ``duty * nominal_voltage`` across bus sag and saturates at ``V_bus``."""
    # Rotor 0: voltage_compensated at 24.8 V; Rotor 1: open_loop for direct side-by-side comparison.
    escs = Escs(
        channels=[0, 1],
        idle_duty=[0.1, 0.1],
        max_duty=[0.9, 0.9],
        throttle_mode=["voltage_compensated", "open_loop"],
        nominal_voltage=[24.8, 0.0],
    )
    # At u = 0.5, duty = 0.5, so V_cmd = 0.5 * 24.8 = 12.4 V.
    cmd = wp.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], dtype=float)
    bus = wp.array(
        [[25.2, 25.2], [24.8, 24.8], [18.0, 18.0], [10.0, 10.0], [0.0, 0.0]],
        dtype=float,
    )
    voltage = wp.zeros((5, 2), dtype=float)
    escs.write(cmd, bus, voltage)
    got = voltage.numpy()

    # Rotor 0 holds 12.4 V at 25.2, 24.8, and 18.0 V, saturates at 10.0 V, and outputs 0 V at 0 V bus.
    np.testing.assert_allclose(got[:, 0], [12.4, 12.4, 12.4, 10.0, 0.0], rtol=1e-5, atol=1e-5)
    # Rotor 1 scales linearly with bus voltage in default open-loop mode.
    np.testing.assert_allclose(got[:, 1], [12.6, 12.4, 9.0, 5.0, 0.0], rtol=1e-5, atol=1e-5)

    # NaN command still outputs 0 V in voltage-compensated mode.
    nan_v = wp.zeros((1, 2), dtype=float)
    escs.write(wp.array([[np.nan, np.nan]], dtype=float), wp.array([[24.8, 24.8]], dtype=float), nan_v)
    np.testing.assert_array_equal(nan_v.numpy(), [[0.0, 0.0]])


def test_voltage_compensated_escs_tape_gradients_match_analytical_and_stay_finite():
    """``wp.Tape`` gradients through ``Escs.write`` are exact in unsaturated, saturated, and zero-bus regimes."""
    escs = Escs(
        channels=[0, 1],
        idle_duty=[0.1, 0.1],
        max_duty=[0.9, 0.9],
        throttle_mode=["voltage_compensated", "open_loop"],
        nominal_voltage=[24.8, 0.0],
    )
    # Env 0: unsaturated (V_cmd = 12.4 < 20.0); Env 1: saturated (V_cmd = 18.352 > 12.0); Env 2: zero bus.
    cmd = wp.array([[0.5, 0.5], [0.8, 0.8], [0.5, 0.5]], dtype=float, requires_grad=True)
    bus = wp.array([[20.0, 20.0], [12.0, 12.0], [0.0, 0.0]], dtype=float, requires_grad=True)
    voltage = wp.zeros((3, 2), dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)
    tape = wp.Tape()
    with tape:
        escs.write(cmd, bus, voltage)
        wp.launch(_sum_voltage_2d, dim=(3, 2), inputs=(voltage,), outputs=(loss,))
    tape.backward(loss=loss)

    dcmd = cmd.grad.numpy()
    dbus = bus.grad.numpy()
    assert np.all(np.isfinite(dcmd)) and np.all(np.isfinite(dbus))
    # Rotor 0 (voltage_compensated): unsaturated dV/du = 0.8 * 24.8, dV/dV_bus = 0; saturated dV/du = 0, dV/dV_bus = 1.
    np.testing.assert_allclose(dcmd[:, 0], [0.8 * 24.8, 0.0, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dbus[:, 0], [0.0, 1.0, 0.0], rtol=1e-5, atol=1e-5)
    # Rotor 1 (open_loop): dV/du = 0.8 * V_bus, dV/dV_bus = duty.
    np.testing.assert_allclose(dcmd[:, 1], [0.8 * 20.0, 0.8 * 12.0, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dbus[:, 1], [0.5, 0.74, 0.5], rtol=1e-5, atol=1e-5)


def test_esc_validation_rejects_bad_throttle_mode_and_nominal_voltage():
    """``Esc`` and ``Escs`` reject unknown modes and non-positive or invalid ``nominal_voltage``."""
    for bad_mode in ("closed_loop", "", "OPEN_LOOP", 1):
        with pytest.raises(ValueError, match="nexus:throttleMode"):
            Esc(None, "/Vehicle/rotor_0", bus_voltage=24.0, throttle_mode=bad_mode)
        with pytest.raises(ValueError, match="nexus:throttleMode"):
            Escs(channels=[0], idle_duty=[0.1], max_duty=[1.0], throttle_mode=[bad_mode])

    for bad_nom in (0.0, -24.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="nexus:nominalVoltage"):
            Esc(
                None,
                "/Vehicle/rotor_0",
                bus_voltage=24.0,
                throttle_mode="voltage_compensated",
                nominal_voltage=bad_nom,
            )
        with pytest.raises(ValueError, match="nexus:nominalVoltage"):
            Escs(
                channels=[0],
                idle_duty=[0.1],
                max_duty=[1.0],
                throttle_mode=["voltage_compensated"],
                nominal_voltage=[bad_nom],
            )

    # Open-loop mode rejects negative, non-finite, or boolean nominal_voltage while accepting 0.0.
    Esc(None, "/Vehicle/rotor_0", bus_voltage=24.0, throttle_mode="open_loop", nominal_voltage=0.0)
    Esc(None, "/Vehicle/rotor_0", bus_voltage=24.0, throttle_mode="open_loop", nominal_voltage=24.8)
    for bad_open in (-1.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="nexus:nominalVoltage"):
            Esc(None, "/Vehicle/rotor_0", bus_voltage=24.0, throttle_mode="open_loop", nominal_voltage=bad_open)


def test_voltage_compensated_esc_conserves_bus_power_under_battery_sag():
    """In voltage-compensated mode, reflected DC bus current increases as bus voltage sags to conserve power."""
    from nexus_uav._src.core import Component, Loop
    from nexus_uav._src.core.clock import Clock
    from nexus_uav._src.core.interfaces import Stage
    from nexus_uav._src.core.schema import PoseTwist
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.recording import Recorder
    from nexus_uav._src.vehicle.commands import Battery

    @wp.kernel
    def _zero_pose(out: wp.array(dtype=PoseTwist)):
        p = PoseTwist()
        p.orientation = wp.quat_identity()
        out[wp.tid()] = p

    class _StubPhysics:
        base_body = "body"

        def __init__(self) -> None:
            self.body = Signal("body/body", PoseTwist, shape=(1,))

        def reset(self):
            return object()

        def stages(self) -> list[Stage]:
            return [
                Stage("clear", "device", lambda _t: None),
                Stage("step", "device", lambda _t: None),
                Stage(
                    "state",
                    "device",
                    lambda _t: wp.launch(_zero_pose, dim=1, inputs=(self.body.buffer,)),
                    writes=(self.body,),
                ),
            ]

    class _ConstHost(Component):
        def __init__(self, name: str, sig: Signal, value: np.ndarray) -> None:
            self.name = name
            self._sig = sig
            self._val = value

        def stages(self) -> list[Stage]:
            return [Stage(self.name, "host", lambda _t: self._sig.write(self._val), writes=(self._sig,))]

    def _run_at_bus(ocv_v: float, *, mode: str, nominal_v: float, u: float, i_motor: float, eff: float):
        bat = Battery(
            None,
            "/Vehicle/Battery",
            capacity=100.0,
            internal_resistance=0.0,
            ocv_curve=((0.0, ocv_v), (1.0, ocv_v)),
            initial_charge=1.0,
        )
        esc = Esc(
            None,
            "/Vehicle/rotor",
            channel=0,
            idle_duty=0.0,
            max_duty=1.0,
            bus_voltage=24.8,
            efficiency=eff,
            throttle_mode=mode,
            nominal_voltage=nominal_v,
        )
        ctrl = _ConstHost("ctrl", Signal("controls", wp.float32, shape=(1, 1)), np.array([[u]], dtype=np.float32))
        motor = _ConstHost("motor", Signal("current", wp.float32, shape=(1,)), np.array([i_motor], dtype=np.float32))
        loop = Loop(
            clock=Clock(dt=0.01),
            physics=_StubPhysics(),
            commands=[bat, esc],
            actuators=[motor],
            sensors=[],
            controllers=[ctrl],
            recorder=Recorder(),
        )
        try:
            for _ in range(4):
                assert loop.step()
            return float(esc.voltage.read()), float(esc.bus_current.read())
        finally:
            loop.close()

    # Unsaturated at 24.8 V and 18.0 V: V_term stays at 0.5 * 24.8 = 12.4 V, while bus current rises as 12.4 / V_bus.
    eff = 0.8
    i_motor = 20.0
    v_hi, i_hi = _run_at_bus(24.8, mode="voltage_compensated", nominal_v=24.8, u=0.5, i_motor=i_motor, eff=eff)
    v_lo, i_lo = _run_at_bus(18.0, mode="voltage_compensated", nominal_v=24.8, u=0.5, i_motor=i_motor, eff=eff)
    v_sat, i_sat = _run_at_bus(10.0, mode="voltage_compensated", nominal_v=24.8, u=0.5, i_motor=i_motor, eff=eff)

    assert v_hi == pytest.approx(12.4, rel=1e-5)
    assert v_lo == pytest.approx(12.4, rel=1e-5)
    assert i_hi == pytest.approx((12.4 / 24.8) * i_motor / eff, rel=1e-4)
    assert i_lo == pytest.approx((12.4 / 18.0) * i_motor / eff, rel=1e-4)
    # Electrical power balance: V_bus * I_bus == V_term * I_motor / efficiency.
    assert 24.8 * i_hi == pytest.approx(v_hi * i_motor / eff, rel=1e-4)
    assert 18.0 * i_lo == pytest.approx(v_lo * i_motor / eff, rel=1e-4)
    # Saturated below 12.4 V: V_term = 10.0 V, effective duty = 1.0, I_bus = I_motor / efficiency.
    assert v_sat == pytest.approx(10.0, rel=1e-5)
    assert i_sat == pytest.approx(i_motor / eff, rel=1e-4)


def test_voltage_compensated_quad_holds_rpm_across_battery_sag_and_saturates_cleanly(tmp_path):
    """Steady-state rotor speed stays invariant across bus sag while unsaturated and drops cleanly on saturation."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import nexus_uav as nx
    from nexus_uav._src.vehicle.actuators.motor import motor_constant
    from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, command_lines, loaded_speed, rotor_speeds, rotors
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    nom_v = 24.8
    idle_d, max_d = 0.088, 0.624
    esc_comp = {
        "nexus:idleDuty": idle_d,
        "nexus:maxDuty": max_d,
        "nexus:busVoltage": nom_v,
        "nexus:throttleMode": "voltage_compensated",
        "nexus:nominalVoltage": nom_v,
    }
    esc_open = {
        "nexus:idleDuty": idle_d,
        "nexus:maxDuty": max_d,
        "nexus:busVoltage": nom_v,
        "nexus:throttleMode": "open_loop",
    }
    comp_usd = quad.author(tmp_path / "quad_comp.usda", esc=esc_comp)
    open_usd = quad.author(tmp_path / "quad_open.usda", esc=esc_open)

    # Check rotor_speeds and command_lines on voltage_compensated rotors (both unsaturated and saturated bus).
    comp_rotors = rotors(comp_usd)
    ke = motor_constant(quad.MOTOR["nexus:kv"])
    exp_full_rpm = loaded_speed(max_d * nom_v, ke, quad.MOTOR["nexus:resistance"], 0.05, quad.LIFT_CT) * RPM_PER_RADS
    np.testing.assert_allclose(rotor_speeds(comp_rotors), exp_full_rpm, rtol=1e-5)
    lines = command_lines(comp_rotors)
    assert math.isclose(lines[0, 0], ke / (nom_v * (max_d - idle_d)), rel_tol=1e-6)

    # Bus below max_duty * nominal_voltage saturates rotor_speeds at bus_voltage.
    low_bus_usd = quad.author(tmp_path / "quad_comp_low_bus.usda", esc={**esc_comp, "nexus:busVoltage": 10.0})
    exp_sat_rpm = loaded_speed(10.0, ke, quad.MOTOR["nexus:resistance"], 0.05, quad.LIFT_CT) * RPM_PER_RADS
    np.testing.assert_allclose(rotor_speeds(rotors(low_bus_usd)), exp_sat_rpm, rtol=1e-5)

    # Roll out 4 environments at bus voltages [24.8, 20.0, 18.0, 10.0] V under constant command u = 0.75.
    # At u = 0.75, duty = 0.088 + 0.536 * 0.75 = 0.490, so V_cmd = 0.490 * 24.8 = 12.152 V.
    # Environments 0, 1, and 2 (24.8, 20.0, 18.0 V) stay unsaturated; env 3 (10.0 V) saturates at 10.0 V.
    u_cmd = 0.75
    steps = 120
    bus_levels = np.array([24.8, 20.0, 18.0, 10.0], dtype=np.float32)
    bus_trace = np.broadcast_to(bus_levels[:, None], (4, steps)).copy()
    init = nx.RolloutState(
        position=np.tile([0.0, 0.0, 20.0], (4, 1)).astype(np.float32),
        orientation=np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
        linear_velocity=np.zeros((4, 3), dtype=np.float32),
        angular_velocity=np.zeros((4, 3), dtype=np.float32),
    )
    cmds = np.full((4, steps, 4), u_cmd, dtype=np.float32)

    res_comp = nx.rollout_open_loop(comp_usd, init, cmds, dt=0.004, scene=sv.SCENE, device="cpu", bus_voltage=bus_trace)
    res_open = nx.rollout_open_loop(open_usd, init, cmds, dt=0.004, scene=sv.SCENE, device="cpu", bus_voltage=bus_trace)

    rpm_comp = res_comp.rotor_speeds[:, -1, 0] * RPM_PER_RADS
    rpm_open = res_open.rotor_speeds[:, -1, 0] * RPM_PER_RADS

    duty = idle_d + (max_d - idle_d) * u_cmd
    v_cmd = duty * nom_v
    exp_unsat = loaded_speed(v_cmd, ke, quad.MOTOR["nexus:resistance"], 0.05, quad.LIFT_CT) * RPM_PER_RADS
    exp_sat = loaded_speed(10.0, ke, quad.MOTOR["nexus:resistance"], 0.05, quad.LIFT_CT) * RPM_PER_RADS

    # Voltage-compensated mode holds the same steady-state Revolutions Per Minute (RPM) across 24.8, 20.0, and 18.0 V.
    np.testing.assert_allclose(rpm_comp[:3], exp_unsat, rtol=5e-3)
    np.testing.assert_allclose(rpm_comp[0], rpm_comp[1], rtol=1e-5)
    np.testing.assert_allclose(rpm_comp[0], rpm_comp[2], rtol=1e-5)
    # At 10.0 V (< 12.152 V), voltage-compensated mode saturates cleanly at full bus voltage.
    assert rpm_comp[3] == pytest.approx(exp_sat, rel=5e-3)
    assert rpm_comp[3] < rpm_comp[0] - 200.0

    # Open-loop mode matches at 24.8 V and drops steadily with every bus-voltage drop.
    assert rpm_open[0] == pytest.approx(rpm_comp[0], rel=1e-5)
    assert rpm_open[0] > rpm_open[1] + 250.0 > rpm_open[2] + 400.0 > rpm_open[3] + 900.0


def test_sim_with_draining_battery_holds_rpm_in_voltage_compensated_mode(tmp_path):
    """In live ``Sim`` with a draining ``NexusBatteryAPI``, voltage-compensated ESC holds rotor speed across sag."""
    pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.vehicle.rotors import RPM_PER_RADS
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    def _fly_with_battery(name: str, esc_attrs: dict) -> tuple[np.ndarray, np.ndarray]:
        path = quad.author(tmp_path / name, esc=esc_attrs)
        stage = pxr.Usd.Stage.Open(str(path))
        pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Controller").GetPrim().AddAppliedSchema("NexusPx4API_1")
        bat = pxr.UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Battery").GetPrim()
        bat.ApplyAPI("NexusBatteryAPI")
        bat.GetAttribute("nexus:capacity").Set(0.0008)
        bat.GetAttribute("nexus:internalResistance").Set(0.05)
        bat.GetAttribute("nexus:ocvCurve").Set([pxr.Gf.Vec2f(0.0, 17.0), pxr.Gf.Vec2f(1.0, 24.8)])
        bat.GetAttribute("nexus:initialCharge").Set(1.0)
        stage.GetRootLayer().Save()

        class _FixedCtrl(quad.Commands):
            def __init__(self, **_kwargs):
                super().__init__((0.7, 0.7, 0.7, 0.7))

        with Sim(
            str(path), scene=sv.SCENE, device="cpu", max_steps=180, registry=Registry({"NexusPx4API_1": _FixedCtrl})
        ) as sim:
            sim.run()
            v_bus = sim["vehicle/commands/battery/bus_voltage"].history()["bus_voltage"].copy()
            rpm = sim["vehicle/joints/rotor_0_joint"].history()["qd"][:, 0].copy() * RPM_PER_RADS
            return v_bus, rpm

    base_esc = {"nexus:idleDuty": 0.088, "nexus:maxDuty": 0.624, "nexus:busVoltage": 24.8}
    v_comp, rpm_comp = _fly_with_battery(
        "sim_comp.usda", {**base_esc, "nexus:throttleMode": "voltage_compensated", "nexus:nominalVoltage": 24.8}
    )
    v_open, rpm_open = _fly_with_battery("sim_open.usda", {**base_esc, "nexus:throttleMode": "open_loop"})

    # Both packs sag by more than 2 V while remaining over V_cmd (~11.5 V).
    assert v_comp[-1] < v_comp[1] - 2.0 and v_comp[-1] > 14.0
    assert v_open[-1] < v_open[1] - 2.0
    # After initial rotor spin-up (tick 60 onward), voltage-compensated rotor speed stays flat while open-loop sags.
    assert abs(float(rpm_comp[-1]) - float(rpm_comp[60])) < 10.0
    assert float(rpm_open[60]) - float(rpm_open[-1]) > 100.0
