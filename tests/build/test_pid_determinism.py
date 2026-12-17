"""Complete-determinism gate with the Proportional Integral Derivative (PID) controller.

Newton CPU physics is bit-exact, but real-PX4 *armed* flight isn't
bit-reproducible, because of its multi-threaded work-queue interleaving. The built-in PID is the
deterministic controller that closes that gap: flown through the unchanged
``Loop.run()`` over the bit-exact Newton CPU backend, two runs of the same setup produce
**bit-for-bit the same** trajectories: the determinism CI gate that doesn't wait on PX4.

It flies the local fixture vehicle of ``tests/usd/sensor_vehicle.py``, built and settled twice; skipped
if ``newton`` isn't importable.
"""

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("warp")

from nexus_uav._src.build.launch import resolve_vehicle_usd
from nexus_uav._src.config import LaunchConfig
from nexus_uav.examples.controllers.pid.assembly import build_pid_loop
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")  # the build's force_cpu sets the device; the scope puts it back


def _run(steps: int, vehicle: str, *, cpu: bool = True, use_mujoco_cpu: bool | None = None, deterministic=None):
    cfg = sv.scenario()
    cfg["physics"]["force_cpu"] = cpu
    if use_mujoco_cpu is not None:
        cfg["physics"]["use_mujoco_cpu"] = use_mujoco_cpu
    if deterministic is not None:
        cfg["physics"]["deterministic"] = deterministic
    vehicle_usd, _ = resolve_vehicle_usd(LaunchConfig().set_vehicle(vehicle).set_scene(sv.SCENE))
    orch = build_pid_loop(
        cfg,
        goal_w=(0.0, 0.0, 1.5),
        max_steps=steps,
        vehicle_usd=vehicle_usd,
    )
    # Capture per-tick body_q/body_qd via the post-step observer, with no Recorder: step() mutates
    # physics.state0 in place, so it's the current state at the same per-tick point logging would see.
    q, qd = [], []

    def _capture(view, t, n):
        st = orch.physics.state0
        q.append(st.body_q.numpy().copy())
        qd.append(st.body_qd.numpy().copy())

    orch.on_tick = _capture
    orch.run()
    return np.array(q), np.array(qd)


@pytest.mark.parametrize("use_mujoco_cpu", [True, False], ids=["mujoco_cpu", "mujoco_warp"])
def test_pid_loop_is_bit_identical(tmp_path, use_mujoco_cpu):
    steps = 120
    vehicle = sv.vehicle(tmp_path)
    q1, qd1 = _run(steps, vehicle, use_mujoco_cpu=use_mujoco_cpu)
    q2, qd2 = _run(steps, vehicle, use_mujoco_cpu=use_mujoco_cpu)
    assert q1.shape[0] == steps and qd1.shape[0] == steps
    assert np.all(np.isfinite(q1)) and np.all(np.isfinite(qd1))
    # bit-for-bit the same (matching float32 bit patterns) on both CPU MuJoCo-C and CPU mujoco-warp
    assert np.array_equal(q1.view(np.uint32), q2.view(np.uint32)), f"body_q diverged: max|Δ|={np.abs(q1 - q2).max()}"
    assert np.array_equal(qd1.view(np.uint32), qd2.view(np.uint32)), (
        f"body_qd diverged: max|Δ|={np.abs(qd1 - qd2).max()}"
    )


@pytest.mark.gpu
def test_pid_loop_on_cuda_is_bit_identical_in_run_to_run_mode(tmp_path):
    """On CUDA, enabling ``wp.DeterministicMode.RUN_TO_RUN`` keeps CUDA-graph capture working and repeats
    bit for bit across runs.
    """
    import warp as wp

    steps = 120
    vehicle = sv.vehicle(tmp_path)
    with wp.ScopedDevice("cuda:0"):
        q1, qd1 = _run(steps, vehicle, cpu=False, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        q2, qd2 = _run(steps, vehicle, cpu=False, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    assert q1.shape[0] == steps and qd1.shape[0] == steps
    assert np.all(np.isfinite(q1)) and np.all(np.isfinite(qd1))
    assert np.array_equal(q1.view(np.uint32), q2.view(np.uint32)), f"body_q diverged: max|Δ|={np.abs(q1 - q2).max()}"
    assert np.array_equal(qd1.view(np.uint32), qd2.view(np.uint32)), (
        f"body_qd diverged: max|Δ|={np.abs(qd1 - qd2).max()}"
    )
