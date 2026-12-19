"""The Proportional Integral Derivative (PID) example on the stage loop: the trajectory main recorded,
the start's row ``Sim.start()`` returns with, and the run a guidance of another setpoint type stops. The
CUDA tests are `gpu`; each test scopes the device it uses, so the default device is the same after it.
"""

import hashlib

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("warp")

import warp as wp

from nexus_uav._src.api.sim import Sim
from nexus_uav._src.build.launch import resolve_vehicle_usd
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.guidance import TrackingGuidance
from nexus_uav.examples.controllers.pid.assembly import build_pid_loop
from tests.usd import sensor_vehicle as sv

# The Secure Hash Algorithm (SHA) 256 digest of main's 200-tick PID body poses, float32 (200, 5, 7),
# per GPU model, flown through main's captured loop before the change: a CUDA trajectory repeats to the
# byte on one model and can differ across models. A local run recorded the RTX 5080's, and a gpu-pytest
# run the A10G's. The same two runs recorded both again when the rotor speed at full command became
# the motor's no-load speed, a 32-bit float that reads 3e-8 below 3800 rpm, and again when the example
# came to fly the vehicle's Newton motors, which had stood idle under its summed base wrench, and again
# when the ESC came to emit a terminal voltage and the motor to droop under load, #386, and again when
# `astro_max_base` came to weigh the Astro Max's 5593 g, and again on the Newton 1.9 / Warp 1.20 upgrade.
# Since the second, the RTX 5080 and A10G flew the same bytes until Newton 1.9 and Warp 1.20, where
# they diverge again and each GPU model keeps its own digest.
_MAIN_TRAJECTORY = {
    "NVIDIA GeForce RTX 5080": "71b5e7db2c292ac4929213f1401d16439b5378114cd0e76f59e3130bc1d2351a",
    "NVIDIA GeForce RTX 4050 Laptop GPU": "5717c50ed82120acf16b11aa3fb5b6768883ed0b8fcc5a64102b7405d7ebb975",
    "NVIDIA A10G": "5717c50ed82120acf16b11aa3fb5b6768883ed0b8fcc5a64102b7405d7ebb975",
}


def _pid(*, cpu: bool, max_steps: int, vehicle: str = "astro_max_base"):
    """The PID example's loop flying `vehicle`, a catalog name or a path, toward 1.5 m up."""
    cfg = sv.scenario()
    cfg["physics"]["force_cpu"] = cpu
    vehicle_usd, _ = resolve_vehicle_usd(LaunchConfig().set_vehicle(vehicle).set_scene(sv.SCENE))
    return build_pid_loop(cfg, goal_w=(0.0, 0.0, 1.5), max_steps=max_steps, vehicle_usd=vehicle_usd)


@pytest.mark.gpu
def test_pid_on_cuda_flies_the_trajectory_main_recorded():
    """The PID example on CUDA flies its whole tick as one graph, and its trajectory matches today's
    captured path: 200 ticks of body poses equal, to the byte, the ones main recorded through ``run()``
    before the change, on each GPU model main flew it on.
    """
    gpu = wp.get_device("cuda:0").name
    if gpu not in _MAIN_TRAJECTORY:
        pytest.skip(f"main's trajectory was never recorded on {gpu!r}")
    with wp.ScopedDevice("cuda:0"):
        orch = _pid(cpu=False, max_steps=200)
        q = []
        orch.on_tick = lambda view, t, n: q.append(orch.physics.state0.body_q.numpy().copy())
        orch.run()
    body_q = np.ascontiguousarray(np.array(q, dtype=np.float32))
    assert hashlib.sha256(body_q.tobytes()).hexdigest() == _MAIN_TRAJECTORY[gpu]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_start_returns_with_the_seed_row_and_the_first_tick_recorded(device, tmp_path):
    """``Sim.start()`` returns with one observation row recorded and the capture done, for every
    controller kind: the pid example's base body holds two rows after ``start()``, the start's row
    and the first tick's. It flies the local fixture vehicle of ``tests/usd/sensor_vehicle.py``.
    """
    with (
        wp.ScopedDevice(device),
        Sim._from_loop(_pid(cpu=device == "cpu", max_steps=50, vehicle=sv.vehicle(tmp_path))) as sim,
    ):
        sim.start()
        rows = len(sim[f"vehicle/body/{sim.base_body}"].history())
    assert rows == 2


class _Reference:
    """A planned reference, the shape a tracking guidance writes."""

    duration = 4.0

    def set_start(self, p0):
        pass

    def reference_path(self):
        return []


def test_a_guidance_whose_setpoint_type_its_controller_does_not_read_fails_the_run_naming_both(tmp_path):
    """A guidance that writes a setpoint of another type than its controller reads fails the run before any
    stage runs, and the error names both components and both types.

    Given the PID example's run and a `TrackingGuidance`, which writes a `ReferenceTrajectory`, when the run
    starts, then it fails before any stage runs, and the error names `TrackingGuidance`, `PidController`,
    `ReferenceTrajectory` and `vec3f`, Warp's name for the `wp.vec3` a position goal travels as. No stage
    ran, so the recording holds no history.
    """
    guidance = TrackingGuidance(planner=lambda waypoints: _Reference())
    guidance.set_mission([(1.0, 0.0, 1.5)])
    with (
        wp.ScopedDevice("cpu"),
        Sim._from_loop(_pid(cpu=True, max_steps=50, vehicle=sv.vehicle(tmp_path)), guidance=guidance) as sim,
    ):
        with pytest.raises(ValueError) as e:
            sim.run()
        histories = len(sim)
    words = ("TrackingGuidance", "PidController", "ReferenceTrajectory", "vec3f")
    assert (all(word in str(e.value) for word in words), histories) == (True, 0)
