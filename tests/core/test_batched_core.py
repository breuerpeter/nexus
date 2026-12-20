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

    def __init__(self, num_envs: int, width: int, *, default=None) -> None:
        self.values = Signal("values", wp.float32, shape=(num_envs, width), default=default)

    def stages(self) -> list[Stage]:
        return [Stage("read", "device", lambda tick: None, reads=(self.values,))]


@pytest.mark.usefixtures("warp_cpu")
def test_signal_wiring_allows_batched_shapes_and_validates_env_indexing() -> None:
    """Device signals accept N >= 1, match leading batch axes, apply trailing narrowing, and bound env slicing."""
    writer = _BatchedCounter(num_envs=4, width=8)
    default_vals = np.arange(16, dtype=np.float32).reshape(4, 4) + 1.0
    ok_reader = _BatchedReader(num_envs=4, width=4, default=default_vals)
    wire(
        [
            *(Bound(s, writer, "sensor") for s in writer.stages()),
            *(Bound(s, ok_reader, "controller") for s in ok_reader.stages()),
        ]
    )
    assert writer.values.num_envs == 4 and ok_reader.values.buffer is writer.values.buffer
    assert Signal("joints", list[wp.float32], shape=(4,)).num_envs == 4
    assert ok_reader.values.read().shape == (4, 4)
    np.testing.assert_allclose(ok_reader.values.read(), default_vals)
    np.testing.assert_allclose(ok_reader.values.read(env=2), default_vals[2])
    writer_env2 = writer.values.read(env=2)
    assert writer_env2.shape == (8,)
    np.testing.assert_allclose(writer_env2[:4], default_vals[2])
    np.testing.assert_allclose(writer_env2[4:], 0.0)

    with pytest.raises(ValueError, match=r"disagrees with physics\.num_envs"):
        TickEngine(clock=Clock(0.01), physics=_BatchedPhysics(4), num_envs=8)

    with pytest.raises(ValueError, match="batch size 2, expected 4"):
        TickEngine(clock=Clock(0.01), physics=_BatchedPhysics(4), sensors=[_BatchedCounter(2)]).build()

    class _ClockReader(Component):
        name = "clock_reader"

        def __init__(self) -> None:
            self.time = Signal("time", wp.float64, shape=(1,))
            self.times = Signal("time", list[wp.float64], shape=(1,))

        def stages(self) -> list[Stage]:
            return [Stage("clk", "device", lambda tick: None, reads=(self.time, self.times))]

    assert TickEngine(clock=Clock(0.01), physics=_BatchedPhysics(4), sensors=[_ClockReader()]).build().num_envs == 4

    # 2-D struct trailing narrowing applies to both batched read() and indexed read(env=...).
    s_writer = Signal("ticks2d", _BatchTick, shape=(4, 8))
    s_reader = Signal("ticks2d", _BatchTick, shape=(4, 2))
    wire(
        [
            Bound(Stage("sw", "device", lambda tick: None, writes=(s_writer,)), object(), "sensor"),
            Bound(Stage("sr", "device", lambda tick: None, reads=(s_reader,)), object(), "controller"),
        ]
    )
    raw_structs = np.zeros((4, 8), dtype=_BatchTick.numpy_dtype())
    for e in range(4):
        for col in range(8):
            raw_structs[e, col]["count"] = e * 10 + col
    s_writer.write(raw_structs)
    batched_narrow = s_reader.read()
    assert len(batched_narrow) == 4 and all(len(row) == 2 for row in batched_narrow)
    assert [[int(item.count) for item in row] for row in batched_narrow] == [[0, 1], [10, 11], [20, 21], [30, 31]]
    assert [int(item.count) for item in s_reader.read(env=1)] == [10, 11]

    unwritten_list = Signal("samples", list[wp.float32], shape=(4,), default=())
    wire([Bound(Stage("ul", "device", lambda tick: None, reads=(unwritten_list,)), object(), "controller")])
    assert unwritten_list.read(env=0) == ()
    with pytest.raises(IndexError, match="out of range"):
        unwritten_list.read(env=4)
    with pytest.raises(IndexError, match="out of range"):
        unwritten_list.read(env=True)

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

    zero_list = Signal("values", list[wp.float32], shape=(4, 0))
    with pytest.raises(ValueError, match="at least one"):
        wire(
            [
                *(Bound(s, writer, "sensor") for s in writer.stages()),
                Bound(Stage("rl", "device", lambda tick: None, reads=(zero_list,)), object(), "controller"),
            ]
        )


@pytest.mark.usefixtures("warp_cpu")
def test_as_env_ids_accepts_integers_and_rejects_masks_floats_and_oob() -> None:
    """as_env_ids normalizes 1-D integer selectors and rejects bool masks, floats, 2-D arrays, and out-of-range indices."""
    assert as_env_ids(None) is None
    for raw in ([1, 3], np.array([1, 3], dtype=np.int64), wp.array([1, 3], dtype=wp.int32)):
        ids = as_env_ids(raw, device="cpu", num_envs=4)
        assert ids is not None and ids.dtype == wp.int32 and ids.numpy().tolist() == [1, 3]
    strided = wp.array([0, 1, 2, 3], dtype=wp.int32, device="cpu")[::2]
    assert not strided.is_contiguous
    contig = as_env_ids(strided, device="cpu", num_envs=4)
    assert contig is not None and contig.is_contiguous and contig.numpy().tolist() == [0, 2]

    for bad_type in (
        [False, False, True, False],
        [0, True],
        [1.0],
        np.array([False, True]),
        np.array([0.0, 1.0], dtype=np.float32),
        wp.array([0.0], dtype=wp.float32, device="cpu"),
        wp.array([True], dtype=wp.bool, device="cpu"),
        "01",
    ):
        with pytest.raises(TypeError, match="integer"):
            as_env_ids(bad_type, device="cpu")
    with pytest.raises(ValueError, match="1-D"):
        as_env_ids(np.zeros((2, 2), dtype=np.int32), device="cpu")
    with pytest.raises(IndexError, match="out of range"):
        as_env_ids([4], device="cpu", num_envs=4)
    with pytest.raises(IndexError, match="out of range"):
        as_env_ids([-1], device="cpu", num_envs=4)

    torch = pytest.importorskip("torch")
    t_ids = as_env_ids(torch.tensor([2, 0], dtype=torch.int64), device="cpu", num_envs=4)
    assert t_ids is not None and t_ids.numpy().tolist() == [2, 0]
    with pytest.raises(TypeError, match="integer"):
        as_env_ids(torch.tensor([False, False, True, False]), device="cpu")
    with pytest.raises(TypeError, match="integer"):
        as_env_ids(torch.tensor([0.0, 1.0]), device="cpu")
    with pytest.raises(IndexError, match="out of range"):
        as_env_ids(torch.tensor([5], dtype=torch.int64), device="cpu", num_envs=4)
    with pytest.raises(OverflowError, match="int32"):
        as_env_ids(torch.tensor([2**32], dtype=torch.int64), device="cpu")


@pytest.mark.gpu
def test_as_env_ids_cuda_overflow_and_cross_stream_reset() -> None:
    """CUDA as_env_ids rejects int64 overflow and orders non-default PyTorch stream writes before Warp resets."""
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()
    with wp.ScopedDevice("cuda:0"):
        with pytest.raises(OverflowError, match="int32"):
            as_env_ids(torch.tensor([2**32], dtype=torch.int64, device="cuda:0"), device="cuda:0")

        counter = _BatchedCounter(num_envs=8, width=2)
        engine = TickEngine(clock=Clock(0.01), physics=_BatchedPhysics(8), sensors=[counter], num_envs=8)
        engine.build()
        engine.run_start()
        engine.capture()
        for _ in range(3):
            assert engine.step_once().answered is True

        torch_stream = torch.cuda.Stream(device="cuda:0")
        warp_stream = wp.Stream("cuda:0")
        with torch.cuda.stream(torch_stream):
            # Same-stream int32 selector retains zero-copy storage without bounds checks.
            same = torch.tensor([0, 2], dtype=torch.int32, device="cuda:0")
            with wp.ScopedStream(wp.stream_from_torch(torch_stream)):
                same_ids = as_env_ids(same, device="cuda:0")
                assert same_ids is not None and same_ids.ptr == same.data_ptr()

            # Cross-stream int32 selector with no bounds sync copies asynchronously and stays isolated if overwritten.
            work = torch.arange(1_000_000, dtype=torch.int32, device="cuda:0")
            direct_sel = (work[:3] * 2) + 1  # [1, 3, 5] produced asynchronously on torch_stream
            with wp.ScopedStream(warp_stream):
                cross_ids = as_env_ids(direct_sel, device="cuda:0")
                assert cross_ids is not None and cross_ids.ptr != direct_sel.data_ptr()
            direct_sel.fill_(0)  # overwrite producer storage on torch_stream after handoff
            with wp.ScopedStream(warp_stream):
                wp.synchronize_stream(warp_stream)
                assert cross_ids.numpy().tolist() == [1, 3, 5]

            # Cross-stream int64 selector through TickEngine.reset_envs resets only the indexed environments.
            selector = ((work[:3].to(torch.int64)) * 2) + 1
            with wp.ScopedStream(warp_stream):
                engine.reset_envs(selector)
                wp.synchronize_stream(warp_stream)
        assert engine.step_once().answered is True
        counts = [int(item.count) for item in counter.tick_struct.read()]
        assert counts == [5, 1, 5, 1, 5, 1, 5, 5]


@pytest.mark.usefixtures("warp_cpu")
def test_reset_envs_runs_in_ring_order_substeps_before_tick_roles() -> None:
    """reset_envs dispatches substep roles (command/actuator/force) before tick roles (sensor/controller)."""
    order: list[str] = []

    class _Tracked(Component):
        def __init__(self, label: str) -> None:
            self.name = label

        def on_reset(self, env_ids=None) -> None:
            order.append(self.name)

        def stages(self) -> list[Stage]:
            return [Stage(self.name, "device", lambda tick: None)]

    engine = TickEngine(
        clock=Clock(0.01),
        physics=_BatchedPhysics(2),
        commands=[_Tracked("cmd")],
        actuators=[_Tracked("act")],
        forces=[_Tracked("frc")],
        sensors=[_Tracked("sns")],
        controllers=[_Tracked("ctl")],
    )
    engine.reset_envs([0])
    assert order == ["cmd", "act", "frc", "sns", "ctl"]
    with pytest.raises(IndexError, match="out of range"):
        engine.reset_envs([2])
    with pytest.raises(TypeError, match="integer"):
        engine.reset_envs([False, True])
    assert order == ["cmd", "act", "frc", "sns", "ctl"]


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
        assert len(physics.resets) == 1 and physics.resets[0].numpy().tolist() == [1, 3]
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
        np.testing.assert_allclose(physics.model.gravity.numpy()[:num_envs, 2], -9.81, atol=1e-4)
        with pytest.raises(ValueError, match="world_count"):
            NewtonPhysics(model=physics.model, cfg=cfg, num_envs=2)
        if device == "cpu":
            with pytest.raises(ValueError, match="single-world"):
                NewtonPhysics(model=physics.model, cfg=cfg, use_mujoco_cpu=True)

        body_indices = physics.outputs._bodies[physics.base_index][1]
        lifts = np.array([0.0, 60.0, 150.0, 220.0], dtype=np.float32)
        rec = Recorder(staging=8)
        runner = SessionRunner(
            clock=Clock(0.004),
            physics=physics,
            forces=[_LiftForce(body_indices, lifts)],
            sensors=[],
            controllers=[],
            recorder=rec,
            max_steps=18,
        )
        assert runner.num_envs == num_envs
        try:
            for _ in range(12):
                assert runner.step() is True
            pos = rec.histories[f"vehicle/body/{physics.base_body}"].arrays()["position"]
            assert pos.shape == (13, num_envs, 3)
            # World spacing preserved at start (t=0) and distinct Z lifts diverge across environments.
            assert np.linalg.norm(pos[0, 1, :2] - pos[0, 0, :2]) == pytest.approx(4.0, abs=1e-4)
            z_final = pos[-1, :, 2]
            assert z_final[3] > z_final[2] > z_final[1] > z_final[0]

            # Partial physics reset restores envs 1 & 3 on captured buffers and live signals with no extra row.
            z_before = physics.state0.body_q.numpy()[body_indices.numpy(), 2].copy()
            v_before = physics.state0.body_qd.numpy()[body_indices.numpy(), 2].copy()
            rows_before = rec.recorded_rows()
            runner.reset_envs([1, 3])
            assert rec.recorded_rows() == rows_before
            z_after = physics.state0.body_q.numpy()[body_indices.numpy(), 2]
            v_after = physics.state0.body_qd.numpy()[body_indices.numpy(), 2]
            np.testing.assert_allclose(z_after[[1, 3]], [pos[0, 1, 2], pos[0, 3, 2]], atol=1e-5)
            np.testing.assert_allclose(v_after[[1, 3]], [0.0, 0.0], atol=1e-5)
            np.testing.assert_allclose(z_after[[0, 2]], z_before[[0, 2]], atol=1e-6)
            np.testing.assert_allclose(v_after[[0, 2]], v_before[[0, 2]], atol=1e-6)
            live_sig = runner.signals[f"vehicle/body/{physics.base_body}"]
            assert live_sig.read(env=1).position[2] == pytest.approx(pos[0, 1, 2], abs=1e-5)
            assert live_sig.read(env=1).linear_velocity[2] == pytest.approx(0.0, abs=1e-5)
            assert live_sig.read(env=0).position[2] == pytest.approx(z_before[0], abs=1e-6)

            for _ in range(6):
                assert runner.step() is True
            assert runner.step() is False
        finally:
            runner.close()

        pos_all = rec.histories[f"vehicle/body/{physics.base_body}"].arrays()["position"]
        assert pos_all.shape == (19, num_envs, 3)
        # Env 0 kept falling monotonically across reset; env 2 kept climbing; env 3 restarted near z=5.0.
        assert pos_all[-1, 0, 2] < z_before[0]
        assert pos_all[-1, 2, 2] > z_before[2]
        assert abs(pos_all[13, 3, 2] - pos[0, 3, 2]) < 0.05 and pos_all[-1, 3, 2] > pos[0, 3, 2]


@pytest.mark.usefixtures("warp_cpu")
def test_outputs_rejects_unequal_per_world_body_counts() -> None:
    """Outputs rejects worlds with mismatched body counts instead of falling back to contiguous slicing."""
    from types import SimpleNamespace

    from nexus_uav._src.physics.outputs import Outputs

    fake_model = SimpleNamespace(
        world_count=2,
        device=wp.get_device("cpu"),
        body_label=["b0", "b1", "b2", "b3"],
        body_world=wp.array([0, 0, 0, 1], dtype=wp.int32, device="cpu"),
        joint_count=0,
    )
    with pytest.raises(ValueError, match="same positive number"):
        Outputs(fake_model, SimpleNamespace(joint_q=None))

    swapped_model = SimpleNamespace(
        world_count=2,
        device=wp.get_device("cpu"),
        body_label=["/env0/vehicle", "/env0/prop", "/env1/prop", "/env1/vehicle"],
        body_world=wp.array([0, 0, 1, 1], dtype=wp.int32, device="cpu"),
        joint_count=0,
    )
    with pytest.raises(ValueError, match="does not match world 0 layout"):
        Outputs(swapped_model, SimpleNamespace(joint_q=None))

    # Prefixed replicas with colliding leaf names match when ordered identically and fail when swapped.
    colliding_ok = SimpleNamespace(
        world_count=2,
        device=wp.get_device("cpu"),
        body_label=["/env0/vehicle/body", "/env0/vehicle/Mast/body", "/env1/vehicle/body", "/env1/vehicle/Mast/body"],
        body_world=wp.array([0, 0, 1, 1], dtype=wp.int32, device="cpu"),
        joint_count=0,
    )
    out_ok = Outputs(colliding_ok, SimpleNamespace(joint_q=None))
    assert out_ok.body_keys == ["/env0/vehicle/body", "/env0/vehicle/Mast/body"]

    colliding_swapped = SimpleNamespace(
        world_count=2,
        device=wp.get_device("cpu"),
        body_label=["/env0/arm_a/link", "/env0/arm_b/link", "/env1/arm_b/link", "/env1/arm_a/link"],
        body_world=wp.array([0, 0, 1, 1], dtype=wp.int32, device="cpu"),
        joint_count=0,
    )
    with pytest.raises(ValueError, match="does not match world 0 layout"):
        Outputs(colliding_swapped, SimpleNamespace(joint_q=None))


@pytest.mark.usefixtures("warp_cpu")
def test_replicated_free_single_body_and_unrelated_free_scene_body() -> None:
    """Single-body free joints sync with body_q, and articulated placement leaves unrelated free objects alone."""
    newton = pytest.importorskip("newton")
    from nexus_uav._src.physics import NewtonPhysics

    # Case 1: two replicated single-body vehicles with free root joints.
    vb = newton.ModelBuilder()
    b = vb.add_link(label="/vehicle/body")
    vb.add_shape_box(b, hx=0.1, hy=0.1, hz=0.05)
    j = vb.add_joint_free(b, label="/vehicle/free")
    vb.add_articulation([j])
    mb = newton.ModelBuilder()
    mb.replicate(vb, 2, spacing=(4.0, 0.0, 0.0))
    cfg = {"physics": {"dt": 0.004, "solver": "mujoco", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}}}
    phys = NewtonPhysics(model=mb.finalize(), cfg=cfg)
    with pytest.raises(RuntimeError, match=r"reset\(\) must run before partial on_reset"):
        phys.on_reset([1])
    rec = Recorder(staging=8)
    SessionRunner(clock=Clock(0.004), physics=phys, sensors=[], controllers=[], recorder=rec, max_steps=2).run()
    body_z = rec.histories["vehicle/body/body"].arrays()["position"][:, :, 2]
    joint_z = rec.histories["vehicle/joints/free"].arrays()["q"][:, :, 2]
    np.testing.assert_allclose(body_z[0], [5.0, 5.0], atol=1e-5)
    np.testing.assert_allclose(joint_z[0], [5.0, 5.0], atol=1e-5)
    np.testing.assert_allclose(body_z[-1], joint_z[-1], atol=1e-5)

    # Case 2: articulated vehicle at z=1 plus an unrelated free box at z=0 with nonzero initial velocity.
    # Selecting base_index=1 (child arm) still translates the vehicle's free root while leaving the box untouched.
    mb2 = newton.ModelBuilder()
    base = mb2.add_link(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label="/drone/body")
    mb2.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05)
    j_root = mb2.add_joint_free(base, label="/drone/root")
    arm = mb2.add_link(xform=wp.transform((0.2, 0.0, 1.0), wp.quat_identity()), label="/drone/arm")
    mb2.add_shape_box(arm, hx=0.05, hy=0.05, hz=0.02)
    j_hinge = mb2.add_joint_revolute(parent=base, child=arm, axis=(0.0, 0.0, 1.0), label="/drone/hinge")
    mb2.add_articulation([j_root, j_hinge])
    box = mb2.add_link(xform=wp.transform((2.0, 0.0, 0.0), wp.quat_identity()), label="/scene/box")
    mb2.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    j_box = mb2.add_joint_free(box, label="/scene/box_free")
    mb2.add_articulation([j_box])
    model2 = mb2.finalize()
    jqd_init = model2.joint_qd.numpy().copy()
    box_qd_start = int(model2.joint_qd_start.numpy()[j_box])
    jqd_init[box_qd_start + 2] = 2.5
    model2.joint_qd.assign(jqd_init)
    phys2 = NewtonPhysics(model=model2, cfg=cfg, base_index=1)
    state = phys2.reset()
    bq = state.body_q.numpy()
    bqd = state.body_qd.numpy()
    assert bq[0, 2] == pytest.approx(5.0, abs=1e-5)
    assert bq[2, 2] == pytest.approx(0.0, abs=1e-5)
    assert bqd[2, 2] == pytest.approx(2.5, abs=1e-5)

    # Case 3: single-world model with two free bodies rejects claiming num_envs=2.
    mb3 = newton.ModelBuilder()
    for i in range(2):
        link = mb3.add_link(xform=wp.transform((i * 3.0, 0.0, 0.5), wp.quat_identity()), label=f"/b{i}")
        mb3.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        mb3.add_articulation([mb3.add_joint_free(link, label=f"/j{i}")])
    single_world = mb3.finalize()
    with pytest.raises(ValueError, match="world_count"):
        NewtonPhysics(model=single_world, cfg=cfg, num_envs=2)
    from nexus_uav._src.physics.outputs import Outputs

    with pytest.raises(ValueError, match="world_count"):
        Outputs(single_world, single_world.state(), num_envs=2)

    # Case 4: global scene body (world -1) before replicated environments maps Tick.base to env-0 model body index
    # and keeps single-body classification so reset() applies the default upright flip only to the vehicle replicas.
    mb4 = newton.ModelBuilder()
    prop = mb4.add_link(xform=wp.transform((5.0, 0.0, 0.5), wp.quat_identity()), label="/scene/prop")
    mb4.add_shape_box(prop, hx=0.1, hy=0.1, hz=0.1)
    mb4.add_articulation([mb4.add_joint_free(prop, label="/scene/prop_free")])
    mb4.replicate(vb, 2, spacing=(4.0, 0.0, 0.0))
    cfg_semi = {
        "physics": {"dt": 0.004, "solver": "semi_implicit", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}}
    }
    phys4 = NewtonPhysics(model=mb4.finalize(), cfg=cfg_semi)
    assert (phys4.base_index, phys4.base_body_index, phys4.articulated) == (0, 1, False)
    tick4 = TickEngine(clock=Clock(0.004), physics=phys4).build()
    assert tick4.base == 1
    bq4 = phys4.state0.body_q.numpy()
    np.testing.assert_allclose(bq4[0, :3], [5.0, 0.0, 0.5], atol=1e-5)
    np.testing.assert_allclose(bq4[0, 3:7], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(bq4[1:3, 2], [5.0, 5.0], atol=1e-5)
    np.testing.assert_allclose(bq4[1:3, 3:7], [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], atol=1e-5)


@pytest.mark.usefixtures("warp_cpu")
def test_rerun_sink_records_env0_body_transform_and_trail_for_prefixed_replicas(tmp_path) -> None:
    """RerunRecordingSink maps multi-world replicas with distinct prefixes to env-0 keys and poses."""
    newton = pytest.importorskip("newton")
    rr = pytest.importorskip("rerun")
    from nexus_uav._src.logging import RerunRecordingSink
    from nexus_uav._src.physics import NewtonPhysics

    mb = newton.ModelBuilder()
    for env in range(2):
        mb.begin_world()
        body = mb.add_link(xform=wp.transform((env * 4.0, 0.0, 0.5), wp.quat_identity()), label=f"/env{env}/body")
        mb.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05)
        j = mb.add_joint_free(body, label=f"/env{env}/root")
        mb.add_articulation([j])
        mb.end_world()
    cfg = {"physics": {"dt": 0.004, "solver": "mujoco", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}}}
    phys = NewtonPhysics(model=mb.finalize(), cfg=cfg)
    rrd = tmp_path / "batched.rrd"
    sink = RerunRecordingSink(phys.model, base=phys.base_index, serve=False, record_to_rrd=str(rrd))
    assert sink._body_labels == ["body"]
    assert all(int(p) == 0 for b in sink._batches if not b.static for p in b.parents)
    SessionRunner(
        clock=Clock(0.004), physics=phys, sensors=[], controllers=[], sink=sink, recorder=Recorder(), max_steps=3
    ).run()

    reader = rr.chunk.RrdReader(str(rrd)) if hasattr(rr, "chunk") else rr.experimental.RrdReader(str(rrd))
    entities = {c.entity_path for c in reader.stream()} if hasattr(reader, "stream") else set()
    if not entities and hasattr(reader, "all_chunks"):
        entities = {c.entity_path for c in reader.all_chunks()}
    assert "/sim/vehicle/body" in entities and "/sim/vehicle/trajectory" in entities
