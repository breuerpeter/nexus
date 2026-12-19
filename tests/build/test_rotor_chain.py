"""The rotor chain splits into a command element, an actuator and a force element per rotor, physics runs the
solver alone, and the shipped vehicle flies as before. Controls that a reader can't take stop the run before any stage runs.

Real builds on the Warp CPU backend: the fixture quad of ``tests/vehicle/quad.py`` around a stand-in
controller, with stand-in command elements and force elements beside the rotors' where a test needs them,
and the hosted ``astro_max_base`` for the trajectory ``main`` flew. Skipped without newton or pxr.
"""

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

import warp as wp

from nexus_uav._src.api.sim import Sim
from nexus_uav._src.build.assembly import assemble, build_loop, resolve_device, same_prim_links
from nexus_uav._src.build.launch import resolve_vehicle_usd
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.loop import Loop
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.physics.vehicle import VehicleUsd
from nexus_uav._src.scene.world import GRAVITY
from tests.usd.sensor_vehicle import HostController, scenario
from tests.vehicle import quad

pytestmark = pytest.mark.usefixtures("warp_cpu")

# The body poses main flew for the stream, per tick: `fly_shipped()` at `b5a1fb1`, before the split, recorded on the
# float32 `mujoco-warp` 3.8.1 backend. Never re-record it after a change. On `newton 1.9.0` / `mujoco-warp 4.1.0`
# (`use_mujoco_cpu=False`), the airframe body (`body[0]`) still matches within the original `1e-5` gate (measured max
# diff `8.65e-6` pos, `9.76e-6` quat), while spinning rotor quaternions (`bodies[1:]`) shift by `1.76e-5` across the
# 200-tick flight (gated at `2.5e-5`). The default CPU solver steps native float64 `mujoco-core 4.1.0`
# (`use_mujoco_cpu=True`), which matches the untouched baseline within `2.97e-5` (well inside `5e-3`, down from
# `3.25e-3` on `mujoco 3.8.1`) and repeats bit for bit across CPU runs.
MAIN_TRAJECTORY = Path(__file__).with_name("rotor_chain_main.npz")
STREAM_TICKS = 200
MUJOCO_WARP_AIRFRAME_ATOL = 1e-5
MUJOCO_WARP_ALL_BODIES_ATOL = 2.5e-5
MUJOCO_CPU_BASELINE_ATOL = 5e-3


def stream(step: int) -> np.ndarray:
    """The fixed per-rotor command stream: rest, climb, a slight tilt, then ease off."""
    if step < 40:
        return np.zeros(4, dtype=np.float32)
    if step < 120:
        return np.full(4, 0.8, dtype=np.float32)
    if step < 160:
        return np.array([0.82, 0.78, 0.82, 0.78], dtype=np.float32)
    return np.full(4, 0.6, dtype=np.float32)


class _Stream(HostController):
    """Answers at once and sends the command the stream holds for the tick it drives: the controls an exchange
    writes on one tick drive the next tick's physics step.
    """

    def exchange(self, t, timeout=None):
        return stream(min(t.step_index + 1, STREAM_TICKS - 1))


class _Narrow(Component):
    """A device-native controller whose controls hold three values, one short of the quad's four rotors."""

    def __init__(self):
        self.controls = Signal("controls", wp.float32, shape=(1, 3))

    def connect(self, links):
        pass

    def stages(self):
        return [Stage("act", "device", lambda tick: None, writes=(self.controls,))]

    def close(self):
        pass


class _Silent(Component):
    """A device-native controller that writes no controls."""

    def connect(self, links):
        pass

    def stages(self):
        return [Stage("idle", "device", lambda tick: None)]

    def close(self):
        pass


@wp.kernel
def _add_lift(bodies: wp.array(dtype=wp.int32), fz: float, body_f: wp.array(dtype=wp.spatial_vector)):
    wp.atomic_add(body_f, bodies[wp.tid()], wp.spatial_vector(0.0, 0.0, fz, 0.0, 0.0, 0.0))


class _Lift(Component):
    """A force element that adds an upward world force of `fz` newtons on each of `bodies`, every tick."""

    def __init__(self, bodies, fz: float):
        self.bodies = wp.array(list(bodies), dtype=wp.int32)
        self.fz = float(fz)

    def stages(self):
        return [Stage("lift", "device", self._add)]

    def _add(self, tick):
        wp.launch(_add_lift, dim=len(self.bodies), inputs=(self.bodies, self.fz), outputs=(tick.state.body_f,))


def _weight(physics) -> float:
    """The vehicle's weight [N]."""
    return float(physics.model.body_mass.numpy().sum()) * GRAVITY


def _bodies(physics, name: str) -> list[int]:
    """The indices of the bodies whose label ends with `name`."""
    return [i for i, label in enumerate(physics.model.body_label) if label.endswith(name)]


def _rotor_bodies(physics) -> list[int]:
    """The indices of the quad's four rotor bodies."""
    return [i for i, label in enumerate(physics.model.body_label) if "/rotor_" in label]


def _loop(path, controller, *, commands=(), forces=()):
    """The run the quad at `path` builds around `controller`, with stand-in command elements and force
    elements built by `commands` and `forces`, each a callable of the physics, beside the rotors' own.
    """
    cfg = scenario()
    cfg["physics"]["force_cpu"] = True
    resolve_device(cfg)
    vehicle_usd = VehicleUsd({"usd_path": str(path)})
    physics = NewtonPhysics(vehicle_usd=vehicle_usd, cfg=cfg)
    a = assemble(physics, vehicle_usd, cfg, controllers=[controller])
    return Loop(
        clock=a.clock,
        physics=a.physics,
        commands=[*a.commands, *(make(physics) for make in commands)],
        actuators=a.actuators,
        forces=[*a.forces, *(make(physics) for make in forces)],
        sensors=a.sensors,
        controllers=[a.controllers[0]],
        connections=same_prim_links(a.prims),  # each motor reads the ESC on its own prim
        max_steps=quad.FLIGHT_STEPS,
    )


def _flown(orch) -> tuple[float, float | None]:
    """The airframe's climb over the flight [m], and the gimbal joint's final angle [rad] when it has one."""
    with wp.ScopedDevice("cpu"), Sim._from_loop(orch) as sim:
        sim.run()
        rows = sim["vehicle/body/body"].history_arrays()["position"]
        gimbal = sim["vehicle/joints/gimbal_joint"] if "vehicle/joints/gimbal_joint" in sim else None
        joint = float(gimbal.history()[-1]["q"][0]) if gimbal is not None else None
    return float(rows[-1][2] - rows[0][2]), joint


def fly_shipped(steps: int = STREAM_TICKS, *, use_mujoco_cpu: bool | None = None) -> np.ndarray:
    """Fly `astro_max_base` through the command stream on the CPU device: every body's pose per tick,
    ``(steps, bodies, 7)``. ``use_mujoco_cpu`` overrides the default CPU solver backend when given.
    """
    cfg = scenario()
    cfg["physics"]["force_cpu"] = True
    if use_mujoco_cpu is not None:
        cfg["physics"]["use_mujoco_cpu"] = use_mujoco_cpu
    vehicle_usd, _ = resolve_vehicle_usd(LaunchConfig().set_vehicle("astro_max_base").set_scene("empty"))
    orch = build_loop("astro_max_base", cfg, vehicle_usd, controllers=[_Stream()], max_steps=steps)
    poses = []
    orch.on_tick = lambda view, t, n: poses.append(orch.physics.state0.body_q.numpy().copy())
    orch.run()
    return np.array(poses, dtype=np.float32)


def test_the_shipped_vehicle_flies_the_same_trajectory_for_the_same_commands():
    """The shipped vehicle preserves the regression gate against `b5a1fb1` on `mujoco-warp`.

    Given `astro_max_base` on the CPU device with `use_mujoco_cpu=False` (`mujoco-warp`, the solver that recorded
    `b5a1fb1`) and the fixed 200-tick per-rotor command stream, when the run flies it, then the airframe body matches
    the untouched `b5a1fb1` baseline within `1e-5` and all bodies (including spinning rotors) match within `2.5e-5`
    (measured `1.76e-5` on `newton 1.9.0` / `mujoco-warp 4.1.0`).
    """
    flown = fly_shipped(use_mujoco_cpu=False)
    main = np.load(MAIN_TRAJECTORY)["body_q"]
    np.testing.assert_allclose(flown[:, 0], main[:, 0], rtol=0, atol=MUJOCO_WARP_AIRFRAME_ATOL)
    np.testing.assert_allclose(flown, main, rtol=0, atol=MUJOCO_WARP_ALL_BODIES_ATOL)


def test_the_shipped_vehicle_repeats_bit_exact_on_mujoco_cpu_and_matches_baseline():
    """The default CPU MuJoCo-C solver matches the `b5a1fb1` baseline physically and repeats bit for bit.

    Given `astro_max_base` on the CPU device with the default `use_mujoco_cpu=True` (native float64 MuJoCo-C)
    and the fixed 200-tick per-rotor command stream, when the run flies it twice, then both trajectories are
    finite, agree with the untouched `b5a1fb1` float32 baseline within 5e-3 (measured max diff 2.97e-5 across all
    bodies, down from 3.25e-3 on mujoco 3.8.1), and match bit for bit as raw float32 bit patterns (`uint32` views)
    across the two runs.
    """
    first = fly_shipped()
    second = fly_shipped()
    main = np.load(MAIN_TRAJECTORY)["body_q"]
    assert np.all(np.isfinite(first)) and np.all(np.isfinite(second))
    np.testing.assert_allclose(first, main, rtol=0, atol=MUJOCO_CPU_BASELINE_ATOL)
    assert np.array_equal(first.view(np.uint32), second.view(np.uint32))


@pytest.mark.parametrize(("outside", "bound"), [(2.0, 1.0), (-1.0, 0.0)], ids=["above 1", "below 0"])
def test_a_rotor_command_outside_0_to_1_flies_as_the_nearest_bound(tmp_path, outside, bound):
    """A rotor command outside 0 to 1 flies as the nearest bound.

    Given a fixture quad, when one run commands 2.0 on every rotor and another 1.0, then the two
    trajectories are equal, and the same holds for -1.0 and 0.0.
    """
    path = quad.author(tmp_path / "quad.usda")
    flights = [quad.fly(quad.build(path, quad.FLIGHT_STEPS, quad.Commands([value] * 4))) for value in (outside, bound)]
    assert np.array_equal(flights[0], flights[1])


def test_a_controller_whose_controls_are_narrower_than_a_reader_needs_fails_the_run_naming_both(tmp_path):
    """A controller whose controls hold fewer values than a reader needs fails the run before any stage
    runs, and the error names both components and both widths.

    Given the fixture quad with four rotors and a controller whose controls hold three values, when the run
    starts, then it fails before any stage runs, and the error names the controller, the command element of the
    rotor on channel 3 by its instance name, 3 and 4. No stage ran, so the recording holds no history.
    """
    path = quad.author(tmp_path / "quad.usda")
    orch = quad.build(path, quad.FLIGHT_STEPS, _Narrow())
    with wp.ScopedDevice("cpu"), Sim._from_loop(orch) as sim:
        with pytest.raises(ValueError) as e:
            sim.run()
        histories = len(sim)
    named = all(re.search(rf"\b{word}\b", str(e.value)) for word in ("_Narrow", "rotor_3", "3", "4"))
    assert (named, histories) == (True, 0)


def test_an_input_no_component_writes_fails_the_run_naming_the_reader_and_the_signal(tmp_path):
    """An input that no component writes, and whose component gives it no default, fails the run before any
    stage runs, and the error names the reader and the signal.

    Given the fixture quad and a controller that writes no controls, when the run starts, then it fails before
    any stage runs, and the error names rotor 0's command element by its instance name and the controls. No stage ran, so the
    recording holds no history.
    """
    orch = quad.build(quad.author(tmp_path / "quad.usda"), quad.FLIGHT_STEPS, _Silent())
    with wp.ScopedDevice("cpu"), Sim._from_loop(orch) as sim:
        with pytest.raises(ValueError) as e:
            sim.run()
        histories = len(sim)
    named = all(word in str(e.value) for word in ("rotor_0", "controls"))
    assert (named, histories) == (True, 0)


def test_any_newton_actuator_prim_in_the_vehicles_file_fails_the_build_and_names_the_prim(tmp_path):
    """Any `NewtonActuator` prim in the vehicle's file fails the build, naming the prim, since a nexus actuator
    component is the one way to drive a joint.

    Given a fixture quad with a fifth revolute joint and a `NewtonActuator` position servo prim on it, when the run
    builds, then it fails and the error names that prim.
    """
    message = quad.build_error(quad.author(tmp_path / "quad.usda", servo=True))
    assert f"{quad.ROOT}/gimbal_motor" in message, message


def test_a_force_element_beside_the_propellers_adds_its_wrench_to_the_body_it_acts_on(tmp_path):
    """A force element beside the propellers adds its wrench to the body it acts on.

    Given a fixture quad at zero throttle and a stand-in force element that adds twice the vehicle's weight,
    upward, on the airframe, when the run flies 125 ticks, then the airframe climbs more than 0.5 m.
    """
    path = quad.author(tmp_path / "quad.usda")
    lift = lambda physics: _Lift(_bodies(physics, "/body"), 2.0 * _weight(physics))  # noqa: E731
    climb, _ = _flown(_loop(path, quad.Commands([0.0] * 4), forces=[lift]))
    assert climb > 0.5


def test_a_force_element_on_a_rotors_body_acts_with_the_propeller(tmp_path):
    """A force element on a rotor's body acts with the propeller: the body takes the sum.

    Given a fixture quad at full throttle and a stand-in force element that adds a quarter of the vehicle's
    weight, upward, on each rotor body, when the run flies 125 ticks, then it climbs higher than it does
    without the stand-in.
    """
    path = quad.author(tmp_path / "quad.usda")
    lift = lambda physics: _Lift(_rotor_bodies(physics), 0.25 * _weight(physics))  # noqa: E731
    climb, _ = _flown(_loop(path, quad.Commands(), forces=[lift]))
    assert climb > quad.climb(path)
