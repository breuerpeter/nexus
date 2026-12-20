"""Batched ``(N, ...)`` core signals, ``Outputs``, ``NewtonPhysics``, ``Recorder``, and ``TickEngine``."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.core import SessionRunner, TickEngine
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids, wire
from nexus_uav._src.core.stages import Bound
from nexus_uav._src.recording import Recorder

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


@wp.struct
class _BatchTick:
    count: wp.int32


@wp.kernel
def _inc_batch(
    state: wp.array(dtype=wp.int32),
    out: wp.array(dtype=_BatchTick),
    vec: wp.array2d(dtype=float),
    pos: wp.array(dtype=wp.vec3),
):
    e = wp.tid()
    n = state[e] + 1
    state[e] = n
    item = _BatchTick()
    item.count = n
    out[e] = item
    pos[e] = wp.vec3(float(e), float(n), float(e + n))
    for k in range(vec.shape[1]):
        vec[e, k] = float(e * 100 + n * 10 + k)


@wp.kernel
def _reset_int(env_ids: wp.array(dtype=wp.int32), state: wp.array(dtype=wp.int32)):
    state[env_ids[wp.tid()]] = 0


class _BatchedPhysics:
    base_index = 0
    base_body = "body"

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.resets: list = []

    def reset(self) -> dict:
        return {}

    def on_reset(self, env_ids=None) -> None:
        self.resets.append(env_ids)

    def stages(self) -> list[Stage]:
        return [
            Stage("clear", "device", lambda tick: None),
            Stage("step", "device", lambda tick: None),
            Stage("state", "device", lambda tick: None),
        ]


class _BatchedCounter(Component):
    name = "counter"

    def __init__(self, num_envs: int, width: int = 4) -> None:
        self.num_envs = num_envs
        self._counts = wp.zeros(num_envs, dtype=wp.int32)
        self.tick_struct = Signal("tick_struct", _BatchTick, shape=(num_envs,))
        self.values = Signal("values", wp.float32, shape=(num_envs, width))
        self.pos = Signal("pos", wp.vec3, shape=(num_envs,))

    def on_reset(self, env_ids=None) -> None:
        ids = as_env_ids(env_ids, device=self._counts.device)
        if ids is None:
            self._counts.zero_()
        elif len(ids) > 0:
            wp.launch(_reset_int, dim=len(ids), inputs=(ids,), outputs=(self._counts,), device=self._counts.device)

    def stages(self) -> list[Stage]:
        def _run(tick) -> None:
            wp.launch(
                _inc_batch,
                dim=self.num_envs,
                inputs=(self._counts,),
                outputs=(self.tick_struct.buffer, self.values.buffer, self.pos.buffer),
                device=self._counts.device,
            )

        return [Stage("count", "device", _run, writes=(self.tick_struct, self.values, self.pos))]


class _BatchedReader(Component):
    name = "reader"

    def __init__(self, num_envs: int, width: int) -> None:
        self.values = Signal("values", wp.float32, shape=(num_envs, width))

    def stages(self) -> list[Stage]:
        return [Stage("read", "device", lambda tick: None, reads=(self.values,))]


@pytest.mark.usefixtures("warp_cpu")
def test_signal_wiring_allows_batched_shapes_and_validates_env_indexing() -> None:
    """Device signals accept N >= 1, match leading batch axes, allow trailing narrowing, and bound env slicing."""
    writer = _BatchedCounter(num_envs=4, width=8)
    ok_reader = _BatchedReader(num_envs=4, width=4)
    wire(
        [
            *(Bound(s, writer, "sensor") for s in writer.stages()),
            *(Bound(s, ok_reader, "controller") for s in ok_reader.stages()),
        ]
    )
    assert writer.values.num_envs == 4 and ok_reader.values.buffer is writer.values.buffer

    with pytest.raises(IndexError, match="out of range"):
        writer.values.read(env=4)
    with pytest.raises(IndexError, match="out of range"):
        writer.values.read(env=True)

    bad_reader = _BatchedReader(num_envs=2, width=4)
    with pytest.raises(ValueError, match="leading batch axes must match"):
        wire(
            [
                *(Bound(s, writer, "sensor") for s in writer.stages()),
                *(Bound(s, bad_reader, "controller") for s in bad_reader.stages()),
            ]
        )

    zero_sig = Signal("bad", wp.float32, shape=(0, 4))
    with pytest.raises(ValueError, match="at least one"):
        wire([Bound(Stage("w", "device", lambda tick: None, writes=(zero_sig,)), object(), "sensor")])


@pytest.mark.usefixtures("warp_cpu")
def test_as_env_ids_accepts_none_sequences_numpy_warp_and_torch() -> None:
    """as_env_ids normalizes None, Python lists, NumPy arrays, Warp arrays, and PyTorch tensors."""
    assert as_env_ids(None) is None
    for raw in ([1, 3], np.array([1, 3], dtype=np.int64), wp.array([1, 3], dtype=wp.int32)):
        ids = as_env_ids(raw, device="cpu")
        assert ids is not None and ids.dtype == wp.int32 and ids.numpy().tolist() == [1, 3]
    torch = pytest.importorskip("torch")
    t_ids = as_env_ids(torch.tensor([2, 0], dtype=torch.int64), device="cpu")
    assert t_ids is not None and t_ids.numpy().tolist() == [2, 0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_envs", [4, 64])
def test_batched_tick_engine_recorder_and_partial_on_reset(device: str, num_envs: int) -> None:
    """TickEngine, Recorder, and partial reset_envs run batched on CPU and captured on CUDA."""
    with wp.ScopedDevice(device):
        physics = _BatchedPhysics(num_envs=num_envs)
        counter = _BatchedCounter(num_envs=num_envs, width=4)
        recorder = Recorder(staging=4)
        engine = TickEngine(clock=Clock(0.01), physics=physics, sensors=[counter], recorder=recorder, num_envs=num_envs)
        tick = engine.build()
        assert tick.num_envs == num_envs
        engine.run_start()
        engine.capture()

        for _ in range(4):
            assert engine.step_once().answered is True
        engine.reset_envs([1, 3])
        assert physics.resets == [[1, 3]]
        for _ in range(5):
            assert engine.step_once().answered is True

        live_structs = counter.tick_struct.read()
        assert len(live_structs) == num_envs
        assert [int(live_structs[i].count) for i in range(4)] == [10, 5, 10, 5]
        assert int(counter.tick_struct.read(env=1).count) == 5

        live_vals = counter.values.read()
        assert live_vals.shape == (num_envs, 4)
        np.testing.assert_allclose(live_vals[0], [100.0, 101.0, 102.0, 103.0])
        np.testing.assert_allclose(counter.values.read(env=3), [350.0, 351.0, 352.0, 353.0])

        h_struct = recorder.histories["vehicle/sensors/counter/tick_struct"]
        h_vals = recorder.histories["vehicle/sensors/counter/values"]
        assert (h_struct.num_envs, h_vals.num_envs, recorder.recorded_rows()) == (num_envs, num_envs, 10)
        arr_struct = h_struct.arrays()
        assert (arr_struct["t"].shape, arr_struct["count"].shape) == ((10,), (10, num_envs))
        np.testing.assert_array_equal(arr_struct["count"][:, 0], np.arange(1, 11))
        np.testing.assert_array_equal(arr_struct["count"][:, 1], [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(h_struct.arrays(env=3)["count"], [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        assert h_vals.history()["values"].shape == (10, num_envs, 4)
        assert h_vals.history(env=2)["values"].shape == (10, 4)
        np.testing.assert_allclose(h_vals.arrays(3, 8, env=1)["values"][:, 0], [140.0, 150.0, 110.0, 120.0, 130.0])
        h_pos = recorder.histories["vehicle/sensors/counter/pos"]
        assert h_pos.arrays()["pos"].shape == (10, num_envs, 3)
        np.testing.assert_allclose(h_pos.arrays(env=1)["pos"][-1], [1.0, 5.0, 6.0])
        with pytest.raises(IndexError, match="out of range"):
            h_vals.arrays(env=num_envs)


@pytest.mark.parametrize("device", DEVICES)
def test_batched_newton_physics_and_outputs_step_independently(device: str, tmp_path) -> None:
    """Replicated NewtonPhysics, Outputs, and SessionRunner step N articulated worlds with distinct forces."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
    from tests.usd import sensor_vehicle as sv

    num_envs = 4
    vehicle_path = sv.vehicle(tmp_path)
    cfg = {
        "physics": {"dt": 0.004, "solver": "mujoco", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}},
        "scene_usd_path": sv.SCENE,
    }

    @wp.kernel
    def _apply_lift(
        body_indices: wp.array(dtype=wp.int32), lifts: wp.array(dtype=float), body_f: wp.array(dtype=wp.spatial_vector)
    ):
        e = wp.tid()
        body_f[body_indices[e]] = wp.spatial_vector(0.0, 0.0, lifts[e], 0.0, 0.0, 0.0)

    class _LiftForce(Component):
        name = "lift"

        def __init__(self, body_indices: wp.array, lifts: np.ndarray) -> None:
            self._idx = body_indices
            self._lifts = wp.array(lifts, dtype=float, device=body_indices.device)

        def stages(self) -> list[Stage]:
            return [
                Stage(
                    "lift",
                    "device",
                    lambda tick: wp.launch(
                        _apply_lift,
                        dim=num_envs,
                        inputs=(self._idx, self._lifts),
                        outputs=(tick.state.body_f,),
                        device=self._idx.device,
                    ),
                )
            ]

    with wp.ScopedDevice(device):
        vehicle_usd = VehicleUsd({"usd_path": vehicle_path})
        physics = NewtonPhysics(vehicle_usd=vehicle_usd, cfg=cfg, num_envs=num_envs, env_spacing=(4.0, 4.0, 0.0))
        assert (physics.num_envs, physics.outputs.num_envs, physics.articulated) == (num_envs, num_envs, True)
        assert physics.model.nexus.geodetic_origin.numpy().shape[0] >= num_envs
        assert np.all(physics.model.nexus.geodetic_origin.numpy()[:num_envs, 0] > 40.0)
        with pytest.raises(ValueError, match="world_count"):
            NewtonPhysics(model=physics.model, cfg=cfg, num_envs=2)
        if device == "cpu":
            with pytest.raises(ValueError, match="single-world"):
                NewtonPhysics(model=physics.model, cfg=cfg, use_mujoco_cpu=True)

        body_indices = physics.outputs._bodies[physics.base_index][1]
        lifts = np.array([0.0, 15.0, 30.0, 45.0], dtype=np.float32)
        rec = Recorder(staging=8)
        runner = SessionRunner(
            clock=Clock(0.004),
            physics=physics,
            forces=[_LiftForce(body_indices, lifts)],
            sensors=[],
            controllers=[],
            recorder=rec,
            max_steps=12,
        )
        assert runner.num_envs == num_envs
        runner.run()

        pos = rec.histories[f"vehicle/body/{physics.base_body}"].arrays()["position"]
        assert pos.shape == (13, num_envs, 3)
        # World spacing preserved at start (t=0) and distinct Z lifts diverge across environments.
        assert np.linalg.norm(pos[0, 1, :2] - pos[0, 0, :2]) == pytest.approx(4.0, abs=1e-4)
        z_final = pos[-1, :, 2]
        assert z_final[3] > z_final[2] > z_final[1] > z_final[0]
