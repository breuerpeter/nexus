"""The device-native control path, the capture and autodiff prerequisite: with the Warp signal ``observation``
the Proportional Integral Derivative (PID) loop has no per-tick host hop. WarpObservationSensor
-> PidController.exchange, the law + moment mixer, -> the rotors' ESCs all stay on-device, so
the whole tick is one graph. A NumPy observation still takes the host path.

The moment mixer needs rotor geometry for the allocation, so the fixture builds a real rotored vehicle, the
local fixture vehicle of ``tests/usd/sensor_vehicle.py``.
"""

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("warp")

import newton
import warp as wp

from nexus_uav._src.build.launch import resolve_vehicle_usd
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.core.schema import SimTime
from nexus_uav._src.core.signals import wire
from nexus_uav._src.core.stages import Bound
from nexus_uav._src.vehicle.actuators import Motors
from nexus_uav._src.vehicle.commands import Escs
from nexus_uav._src.vehicle.rotors import rotor_of, rotors
from nexus_uav.examples._lib import build_rotor_mixer_from_model
from nexus_uav.examples._lib.observation import WarpObservationSensor
from nexus_uav.examples.controllers.pid import PidController
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")


def _is_warp_array(x) -> bool:
    return not isinstance(x, np.ndarray) and hasattr(x, "numpy")


def _rotored_model(tmp_path):
    """A real rotored vehicle, the fixture, + its settled rest pose: the geometry the allocation needs."""
    b = newton.ModelBuilder()
    vehicle_usd, _ = resolve_vehicle_usd(LaunchConfig().set_vehicle(sv.vehicle(tmp_path)).set_scene(sv.SCENE))
    vehicle_usd.build(b)
    model = b.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)  # populate body_q, the rotor offsets
    mass = float(np.sum(model.body_mass.numpy()))
    return model, rotors(vehicle_usd), state, mass


def test_a_warp_observation_keeps_the_pid_path_on_the_device(tmp_path):
    model, rotors, state, mass = _rotored_model(tmp_path)
    mixer = build_rotor_mixer_from_model(model, rotors, state.body_q.numpy())

    # 1. obs sensor writes the signal observation, a Warp array that PID reads, not numpy
    sensor = WarpObservationSensor(goal_w=(0.0, 0.0, 1.5))
    pid = PidController(goal_w=(0.0, 0.0, 1.5), thrust_to_weight=1.9, mixer=mixer, weight=mass * 9.81)
    pairs = ((sensor, "sensor"), (pid, "controller"))
    wire([Bound(stage, component, role) for component, role in pairs for stage in component.stages()])
    sensor.sample_wp(state, sensor.out.buffer.flatten())
    assert _is_warp_array(pid.observation.buffer)
    assert pid.observation.read().shape == (12,)

    # 2. exchange runs the law + moment mixer on-device -> Warp Controls = nr per-rotor commands, no host hop
    controls = pid.exchange(SimTime(0, 0))
    assert _is_warp_array(controls.command)
    assert controls.command.numpy().reshape(-1).shape == (mixer.nr,)

    # 3. the rotors' ESCs and motors take the Warp command buffer to the actuators' targets directly, no H2D
    control = model.control()
    dofs = [rotor_of(model, rotor.body)[0] for rotor in rotors]
    voltage, current = wp.zeros((1, mixer.nr), dtype=float), wp.zeros((1, mixer.nr), dtype=float)
    escs = Escs(
        channels=[rotor.channel for rotor in rotors],
        idle_duty=[rotor.esc["idle_duty"] for rotor in rotors],
        max_duty=[rotor.esc["max_duty"] for rotor in rotors],
    )
    bus = wp.array([[rotor.esc["bus_voltage"] for rotor in rotors]], dtype=float)
    escs.write(controls.command.reshape((1, mixer.nr)), bus, voltage)
    Motors(
        rotor_vel_dofs=wp.array([dofs], dtype=wp.int32),
        **{key: [rotor.motor[key] for rotor in rotors] for key in ("kv", "resistance", "current_limit")},
    ).step(voltage, state, control, 0.004, current)
    wp.synchronize()
    targets = control.joint_target_qd.numpy()[dofs]
    assert np.isfinite(targets).all() and np.all(targets > 0.0)


def test_numpy_observation_takes_host_path():
    pid = PidController(
        goal_w=(0.0, 0.0, 1.5), thrust_to_weight=1.9
    )  # law-only, no mixer: the host path returns the raw moments
    # The provider's state builds a NumPy observation: level, at rest, at the goal's height.
    pid.bind_state_provider(lambda: ((0.0, 0.0, 1.5), (1.0, 0.0, 0.0, 0.0), (0, 0, 0), (0, 0, 0)))
    controls = pid.exchange(SimTime(0, 0))
    assert isinstance(controls.command, np.ndarray)  # host path preserved: numpy per-rotor commands
    assert controls.command.shape == (4,)
