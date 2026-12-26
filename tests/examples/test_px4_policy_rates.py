"""Tests for streaming a Collective Thrust and Body Rates (CTBR) policy to PX4 Offboard mode in Forward Right Down (FRD) and Forward Left Up (FLU) coordinates, including Open Neural Network Exchange (ONNX) loading and safety guards."""

from __future__ import annotations

import logging
import math
import select
import socket
import sys
import threading
import time
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from nexus_uav.examples._lib.policy_rates import (
    CtbrPolicyOffboard,
    PolicySafetyGuard,
    SafetyGuardConfig,
    build_ctbr_observation,
    ctbr_to_px4_rates,
    fly_policy_offboard,
)

ESTIMATE_PATH = "vehicle/estimators/estimator/estimate"


@dataclass
class _PoseSnapshot:
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    linear_velocity: tuple[float, float, float]
    angular_velocity: tuple[float, float, float]


class _FakeClient:
    def __init__(
        self,
        *,
        initial_mode: str = "Hold",
        confirm_after: int = 0,
        exit_confirm_after: int = 0,
        drop_to_mode_on_rate: tuple[int, str] | None = None,
    ) -> None:
        self.events: list[tuple[str, object]] = []
        self._mode = initial_mode
        self._want_mode: str | None = None
        self._confirm_after = confirm_after
        self._exit_confirm_after = exit_confirm_after
        self._pending_needed = 0
        self._rates_since_mode = 0
        self._rate_count = 0
        self._drop_to_mode_on_rate = drop_to_mode_on_rate

    def mode(self) -> str:
        return self._mode

    def set_body_rates(
        self,
        *,
        roll_rate: float = 0.0,
        pitch_rate: float = 0.0,
        yaw_rate: float = 0.0,
        thrust: float = 0.0,
    ) -> None:
        self._rate_count += 1
        self.events.append(("rates", (roll_rate, pitch_rate, yaw_rate, thrust)))
        if self._drop_to_mode_on_rate is not None:
            drop_at, recovery_mode = self._drop_to_mode_on_rate
            if self._rate_count == drop_at:
                self._mode = recovery_mode
                self._want_mode = None
                return
        if self._want_mode is not None:
            self._rates_since_mode += 1
            if self._rates_since_mode >= self._pending_needed:
                self._mode = self._want_mode
                self._want_mode = None

    def set_mode(self, mode: str) -> None:
        self.events.append(("mode", mode))
        needed = self._confirm_after if mode == "Offboard" else self._exit_confirm_after
        if needed == 0:
            self._mode = mode
            self._want_mode = None
        else:
            self._want_mode = mode
            self._pending_needed = needed
            self._rates_since_mode = 0

    def cancel_mode(self) -> None:
        self._want_mode = None

    def stop_body_rates(self) -> None:
        self.events.append(("stop", None))


class _FakeSim:
    base_body = "body_frd"

    def __init__(
        self,
        pose: _PoseSnapshot,
        *,
        tick_dt: float = 0.004,
        max_steps: int | None = None,
        estimate_paths: tuple[str, ...] = (ESTIMATE_PATH,),
        on_step: object | None = None,
    ) -> None:
        self._pose = pose
        self._tick_dt = tick_dt
        self._max_steps = max_steps
        self._estimate_paths = estimate_paths
        self._on_step = on_step
        self.steps = 0
        self.time = 0.0
        self.read_paths: list[str] = []

    def __iter__(self) -> Iterator[str]:
        return iter((*self._estimate_paths, f"vehicle/body/{self.base_body}"))

    def read(self, path: str) -> _PoseSnapshot:
        if path not in self._estimate_paths and path != f"vehicle/body/{self.base_body}":
            raise KeyError(path)
        self.read_paths.append(path)
        return self._pose

    def step(self) -> bool:
        if self._max_steps is not None and self.steps >= self._max_steps:
            return False
        self.steps += 1
        self.time = round(self.steps * self._tick_dt, 9)
        if callable(self._on_step):
            self._on_step(self.steps)
        return True


def _level_pose() -> _PoseSnapshot:
    return _PoseSnapshot(
        position=(0.0, 0.0, 1.0),
        orientation=(1.0, 0.0, 0.0, 0.0),  # FRD level (180 deg about X)
        linear_velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
    )


def test_ctbr_to_px4_rates_matches_hover_and_bounds() -> None:
    """Action mapping matches hover calibration and clamps thrust and body rates."""
    # Exact hover occurs when (a0 + 1) / 2 * thrust_to_weight == 1 -> a0 = 2 / 1.9 - 1.
    hover_a0 = 2.0 / 1.9 - 1.0
    roll, pitch, yaw, thrust = ctbr_to_px4_rates(
        [hover_a0, 0.5, -0.25, 1.0],
        omega_max=6.0,
        thrust_to_weight=1.9,
        hover_thrust=0.45,
    )
    assert roll == pytest.approx(3.0)
    assert pitch == pytest.approx(-1.5)
    assert yaw == pytest.approx(6.0)
    assert thrust == pytest.approx(0.45)

    # Clamping beyond [-1, 1] keeps rates within +/-omega_max and thrust inside [0, 1].
    lo = ctbr_to_px4_rates([-3.0, -2.0, 2.0, -5.0], omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.6)
    assert lo == pytest.approx((-4.0, 4.0, -4.0, 0.0))
    hi = ctbr_to_px4_rates([3.0, 2.0, -2.0, 5.0], omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.6)
    assert hi == pytest.approx((4.0, -4.0, 4.0, 1.0))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_non_finite_action_rejected_without_poisoning_prev_action(bad: float, index: int) -> None:
    """Non-finite actions raise ``ValueError`` before mutating ``_prev_action`` or calling the client."""
    pytest.importorskip("torch")
    bad_action = [0.1, 0.2, -0.3, 0.4]
    bad_action[index] = bad
    with pytest.raises(ValueError, match="finite"):
        ctbr_to_px4_rates(bad_action)

    outputs = [
        np.array([0.2, -0.1, 0.3, 0.0], dtype=np.float32),
        np.array(bad_action, dtype=np.float32),
    ]
    call_idx = 0

    def _policy(_obs: np.ndarray) -> np.ndarray:
        nonlocal call_idx
        out = outputs[call_idx]
        call_idx += 1
        return out

    driver = CtbrPolicyOffboard(_policy)
    client = _FakeClient()
    pose = _level_pose()

    driver.step(pose, (0.0, 0.0, 2.0), client)
    saved_prev = driver._prev_action.copy()
    events_before = len(client.events)

    with pytest.raises(ValueError, match="finite"):
        driver.step(pose, (0.0, 0.0, 2.0), client)

    np.testing.assert_array_equal(driver._prev_action, saved_prev)
    assert len(client.events) == events_before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"omega_max": 0.0},
        {"omega_max": -1.0},
        {"omega_max": float("nan")},
        {"omega_max": float("inf")},
        {"thrust_to_weight": 1.0},
        {"thrust_to_weight": 0.5},
        {"thrust_to_weight": float("nan")},
        {"thrust_to_weight": float("inf")},
        {"hover_thrust": 0.0},
        {"hover_thrust": 1.0},
        {"hover_thrust": -0.2},
        {"hover_thrust": float("nan")},
        {"action_clip": 0.0},
        {"action_clip": -0.5},
        {"action_clip": 1.01},
        {"action_clip": 2.0},
        {"action_clip": float("inf")},
        {"omega_max": True},
        {"omega_max": False},
        {"thrust_to_weight": True},
        {"hover_thrust": True},
        {"action_clip": True},
        {"action_clip": False},
    ],
)
def test_driver_validates_constructor_parameters(kwargs: dict[str, float | bool]) -> None:
    """Out-of-range, boolean, or non-finite constructor parameters raise ``ValueError``."""
    with pytest.raises(ValueError):
        CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32), **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"omega_max": True},
        {"thrust_to_weight": True},
        {"hover_thrust": True},
    ],
)
def test_ctbr_to_px4_rates_rejects_bool_scaling_parameters(kwargs: dict[str, bool]) -> None:
    """Boolean scaling parameters raise ``ValueError`` in ``ctbr_to_px4_rates``."""
    with pytest.raises(ValueError):
        ctbr_to_px4_rates([0.0, 0.0, 0.0, 0.0], **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration_s": -0.1},
        {"duration_s": float("nan")},
        {"duration_s": float("inf")},
        {"duration_s": True},
        {"duration_s": False},
        {"prestream_s": -0.1},
        {"prestream_s": float("nan")},
        {"prestream_s": True},
        {"prestream_s": False},
        {"policy_dt": 0.0},
        {"policy_dt": -0.02},
        {"policy_dt": float("nan")},
        {"policy_dt": True},
        {"offboard_timeout_s": 0.0},
        {"offboard_timeout_s": -1.0},
        {"offboard_timeout_s": float("inf")},
        {"offboard_timeout_s": True},
        {"exit_mode": "Loiter"},
        {"exit_mode": "hold"},
        {"exit_mode": "Offboard"},
        {"exit_mode": 123},
    ],
)
def test_fly_policy_offboard_validates_timing_parameters(kwargs: dict[str, object]) -> None:
    """Invalid timing or ``exit_mode`` arguments fail fast before touching the sim or client."""
    sim = _FakeSim(_level_pose())
    client = _FakeClient()
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))
    params: dict[str, object] = {
        "duration_s": 0.04,
        "policy_dt": 0.02,
        "prestream_s": 0.02,
        "offboard_timeout_s": 1.0,
    }
    params.update(kwargs)
    with pytest.raises(ValueError):
        fly_policy_offboard(sim, client, driver, (0.0, 0.0, 2.0), **params)  # type: ignore[arg-type]
    assert not client.events
    assert sim.steps == 0


@pytest.mark.parametrize(
    "bad_action",
    [
        [True, True, False, False],
        [True, 0.0, 0.0, 0.0],
        np.array([True, False, False, False], dtype=np.bool_),
        np.array([0.0, True, 0.0, 0.0], dtype=object),
    ],
)
def test_driver_step_rejects_boolean_policy_outputs_before_conversion(bad_action: object) -> None:
    """Boolean policy outputs raise ``ValueError`` without reaching the client or mutating ``_prev_action``."""
    pytest.importorskip("torch")
    outputs: list[object] = [np.array([0.2, -0.1, 0.3, 0.0], dtype=np.float32), bad_action]
    idx = 0

    def _policy(_obs: np.ndarray) -> object:
        nonlocal idx
        out = outputs[idx]
        idx += 1
        return out

    driver = CtbrPolicyOffboard(_policy)  # type: ignore[arg-type]
    client = _FakeClient()
    pose = _level_pose()

    driver.step(pose, (0.0, 0.0, 2.0), client)
    saved_prev = driver._prev_action.copy()
    events_before = len(client.events)

    with pytest.raises(ValueError, match="bool"):
        driver.step(pose, (0.0, 0.0, 2.0), client)

    np.testing.assert_array_equal(driver._prev_action, saved_prev)
    assert len(client.events) == events_before


def test_build_ctbr_observation_matches_torch_reference_bit_for_bit() -> None:
    """Observation builder matches ``observation.build_observation`` and torch ``observation_from_state``."""
    pytest.importorskip("torch")
    from nexus_uav.examples._lib.observation import build_observation, observation_from_state

    # 90 deg rotation around Z combined with an FRD 180 deg roll about X.
    q = np.array([0.5, 0.5, -0.5, 0.5], dtype=np.float32)
    q = q / np.linalg.norm(q)
    pos = (1.2, -0.4, 2.5)
    lin = (0.3, -0.7, 0.1)
    ang = (0.05, -0.1, 0.2)
    goal = (2.0, 1.0, 3.0)
    prev = (0.1, -0.2, 0.3, -0.4)

    actual = build_ctbr_observation(pos, q, lin, ang, goal, prev_action=prev)
    expected = build_observation(pos, q, lin, ang, goal, prev_action=prev)
    torch_ref = observation_from_state(pos, q, lin, ang, goal, prev_action=prev).numpy()
    assert actual.shape == (16,)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(actual, torch_ref, atol=1e-6)


def test_build_ctbr_observation_zero_norm_quat_falls_back_to_identity() -> None:
    """A zero-norm quaternion falls back to the identity rotation matrix."""
    pytest.importorskip("torch")
    obs = build_ctbr_observation(
        pos_w=(1.0, 2.0, 3.0),
        quat_xyzw=(0.0, 0.0, 0.0, 0.0),
        lin_vel_w=(0.5, -0.25, 0.75),
        ang_vel_w=(0.1, -0.2, 0.3),
        goal_w=(4.0, 6.0, 8.0),
    )
    assert obs.shape == (12,)
    assert obs.dtype == np.float32
    np.testing.assert_allclose(obs[0:3], [0.5, -0.25, 0.75], atol=1e-6)
    np.testing.assert_allclose(obs[3:6], [0.1, -0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(obs[6:9], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(obs[9:12], [3.0, 4.0, 5.0], atol=1e-6)


@pytest.mark.parametrize(
    "field,bad_vec",
    [
        ("pos_w", (float("nan"), 0.0, 1.0)),
        ("quat_xyzw", (0.0, float("inf"), 0.0, 1.0)),
        ("lin_vel_w", (0.0, float("-inf"), 0.0)),
        ("ang_vel_w", (0.0, 0.0, float("nan"))),
        ("goal_w", (float("inf"), 0.0, 2.0)),
        ("gravity_dir_w", (0.0, 0.0, float("nan"))),
        ("prev_action", (0.0, 0.0, float("inf"), 0.0)),
    ],
)
def test_build_ctbr_observation_rejects_non_finite_inputs(field: str, bad_vec: tuple[float, ...]) -> None:
    """Any non-finite state, quaternion, gravity, goal, or prior action raises ``ValueError``."""
    kwargs: dict[str, object] = {
        "pos_w": (0.0, 0.0, 1.0),
        "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
        "lin_vel_w": (0.0, 0.0, 0.0),
        "ang_vel_w": (0.0, 0.0, 0.0),
        "goal_w": (0.0, 0.0, 2.0),
        "gravity_dir_w": (0.0, 0.0, -1.0),
        "prev_action": (0.0, 0.0, 0.0, 0.0),
    }
    kwargs[field] = bad_vec
    with pytest.raises(ValueError, match=field):
        build_ctbr_observation(**kwargs)  # type: ignore[arg-type]


def test_driver_include_prev_action_false_emits_12d_observation() -> None:
    """Setting ``include_prev_action=False`` feeds a 12-D observation without prior action."""
    pytest.importorskip("torch")
    seen_obs: list[np.ndarray] = []

    def _policy(obs: np.ndarray) -> np.ndarray:
        seen_obs.append(obs.copy())
        return np.array([0.1, 0.2, -0.2, 0.0], dtype=np.float32)

    driver = CtbrPolicyOffboard(_policy, include_prev_action=False)
    client = _FakeClient()
    pose = _level_pose()

    driver.step(pose, (0.0, 0.0, 2.0), client)
    driver.step(pose, (0.0, 0.0, 2.0), client)

    assert len(seen_obs) == 2
    assert all(obs.shape == (12,) and obs.dtype == np.float32 for obs in seen_obs)
    np.testing.assert_array_equal(seen_obs[0], seen_obs[1])


def test_fly_policy_offboard_requires_estimator_and_rejects_ground_truth() -> None:
    """A run with no estimator fails, ambiguous estimators need selection, and physics ground truth raises."""
    pytest.importorskip("torch")
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    # No estimator configured -> KeyError before sending any command.
    sim_none = _FakeSim(_level_pose(), estimate_paths=())
    client_none = _FakeClient()
    with pytest.raises(KeyError, match="estimator"):
        fly_policy_offboard(sim_none, client_none, driver, (0.0, 0.0, 2.0), duration_s=0.04, prestream_s=0.0)
    assert not client_none.events

    # Two estimators -> ValueError unless state_path selects one.
    sim_multi = _FakeSim(
        _level_pose(),
        estimate_paths=("vehicle/estimators/a/estimate", "vehicle/estimators/b/estimate"),
    )
    client_multi = _FakeClient()
    with pytest.raises(ValueError, match="two or more estimator"):
        fly_policy_offboard(sim_multi, client_multi, driver, (0.0, 0.0, 2.0), duration_s=0.04, prestream_s=0.0)
    fly_policy_offboard(
        sim_multi,
        client_multi,
        driver,
        (0.0, 0.0, 2.0),
        duration_s=0.02,
        prestream_s=0.0,
        state_path="vehicle/estimators/b/estimate",
    )
    assert sim_multi.read_paths == ["vehicle/estimators/b/estimate"]

    # Explicit physics ground-truth path raises ValueError.
    sim_ok = _FakeSim(_level_pose())
    client_ok = _FakeClient()
    with pytest.raises(ValueError, match="physics state"):
        fly_policy_offboard(
            sim_ok,
            client_ok,
            driver,
            (0.0, 0.0, 2.0),
            duration_s=0.02,
            prestream_s=0.0,
            state_path="vehicle/body/body_frd",
        )
    assert not client_ok.events

    # Explicit sensor signal outside vehicle/estimators/*/estimate fails both with and without an estimator.
    with pytest.raises(KeyError, match="estimator"):
        fly_policy_offboard(
            sim_none,
            client_none,
            driver,
            (0.0, 0.0, 2.0),
            duration_s=0.02,
            prestream_s=0.0,
            state_path="vehicle/sensors/navigation/estimate",
        )
    with pytest.raises(ValueError, match="registered estimator signal"):
        fly_policy_offboard(
            sim_ok,
            client_ok,
            driver,
            (0.0, 0.0, 2.0),
            duration_s=0.02,
            prestream_s=0.0,
            state_path="vehicle/sensors/navigation/estimate",
        )
    assert not client_none.events
    assert not client_ok.events


def test_driver_tracks_prev_action_and_fly_policy_prestreams_resets_and_exits_cleanly() -> None:
    """Helper reads the estimator signal, resets around pre-stream, confirms Offboard, and exits into Hold."""
    pytest.importorskip("torch")
    seen_obs: list[np.ndarray] = []

    def _policy(obs: np.ndarray) -> np.ndarray:
        seen_obs.append(obs.copy())
        return np.array([0.2, 0.5, -0.5, 0.0], dtype=np.float32)

    pose = _level_pose()
    sim = _FakeSim(pose, tick_dt=0.004)
    client = _FakeClient(confirm_after=0)
    driver = CtbrPolicyOffboard(_policy, omega_max=6.0, thrust_to_weight=1.9, hover_thrust=0.5)
    # Seed stale prev_action to prove fly_policy_offboard resets at start.
    driver._prev_action[:] = [0.9, -0.9, 0.9, -0.9]

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.06,
        policy_dt=0.02,
        prestream_s=0.04,
    )

    assert len(commands) == 5  # 2 prestream + 3 flight steps
    assert sim.read_paths == [ESTIMATE_PATH] * 5
    assert sim.steps == 25  # 5 policy steps * 5 ticks at 250 Hz
    # Pre-streamed 2 rate commands, entered Offboard, flew 3 steps, switched to Hold, then stopped stream.
    assert [ev[0] for ev in client.events] == ["rates", "rates", "mode", "rates", "rates", "rates", "mode", "stop"]
    assert client.events[2] == ("mode", "Offboard")
    assert client.events[-2] == ("mode", "Hold")
    # Prestream step 0 starts clean; prestream step 1 gets step 0; flight step 0 resets clean again.
    np.testing.assert_allclose(seen_obs[0][12:16], [0.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(seen_obs[1][12:16], [0.2, 0.5, -0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(seen_obs[2][12:16], [0.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(seen_obs[3][12:16], [0.2, 0.5, -0.5, 0.0], atol=1e-6)
    # In FRD level orientation, +Z world goal delta (+1 m up) is -1 m along body +Z (down).
    np.testing.assert_allclose(seen_obs[0][9:12], [0.0, 0.0, -1.0], atol=1e-6)


def test_fly_policy_offboard_schedules_cumulatively_without_drift() -> None:
    """Non-divisor ``policy_dt`` schedules on cumulative deadlines so 1.0 s at 100 Hz on 4 ms ticks takes 1.0 s."""
    pytest.importorskip("torch")
    sim = _FakeSim(_level_pose(), tick_dt=0.004)
    client = _FakeClient(confirm_after=0)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=1.0,
        policy_dt=0.01,
        prestream_s=0.0,
    )

    assert len(commands) == 100
    assert sim.steps == 250
    assert sim.time == pytest.approx(1.0)


def test_fly_policy_offboard_waits_for_confirmation_and_supports_exit_mode_none() -> None:
    """Helper streams while waiting for Offboard confirmation and skips exit mode when ``exit_mode=None``."""
    pytest.importorskip("torch")
    sim = _FakeSim(_level_pose(), tick_dt=0.01)
    client = _FakeClient(initial_mode="Hold", confirm_after=2)
    driver = CtbrPolicyOffboard(lambda _obs: np.array([0.1, 0.0, 0.0, 0.0], dtype=np.float32))

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.04,
        policy_dt=0.02,
        prestream_s=0.02,
        offboard_timeout_s=0.5,
        exit_mode=None,
    )

    # 1 prestream + 2 confirmation wait steps + 2 flight steps.
    assert len(commands) == 5
    assert client.mode() == "Offboard"
    assert client.events[1] == ("mode", "Offboard")
    assert client.events[-1] == ("stop", None)
    assert all(ev != ("mode", "Hold") for ev in client.events)


def test_fly_policy_offboard_times_out_when_px4_never_confirms_offboard() -> None:
    """Raises ``TimeoutError`` when Offboard mode never confirms and still transitions out cleanly."""
    pytest.importorskip("torch")
    sim = _FakeSim(_level_pose(), tick_dt=0.01)
    client = _FakeClient(initial_mode="Hold", confirm_after=999)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    with pytest.raises(TimeoutError, match="Offboard"):
        fly_policy_offboard(
            sim,
            client,
            driver,
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.1,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.04,
        )

    assert client.events[-2:] == [("mode", "Hold"), ("stop", None)]


def test_fly_policy_offboard_stops_early_when_sim_ends() -> None:
    """Exits at once without spinning when ``sim.step()`` returns ``False`` before ``duration_s``."""
    pytest.importorskip("torch")
    # Allow only 3 ticks of 0.02 s (1 prestream + 2 flight ticks), far below duration_s=10.0.
    sim = _FakeSim(_level_pose(), tick_dt=0.02, max_steps=3)
    client = _FakeClient(confirm_after=0)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=10.0,
        policy_dt=0.02,
        prestream_s=0.02,
    )

    # 1 prestream + 3 flight attempts (the third exits right away when sim.step() returns False).
    assert len(commands) == 4
    assert sim.steps == 3
    assert client.events[-2:] == [("mode", "Hold"), ("stop", None)]


def test_fly_policy_offboard_supports_zero_prestream_zero_duration_and_sub_step_duration() -> None:
    """Zero prestream, zero duration, and positive sub-step duration run the expected step counts."""
    pytest.importorskip("torch")
    # prestream_s=0.0 skips straight to Offboard mode before flying 2 flight steps.
    sim_no_pre = _FakeSim(_level_pose(), tick_dt=0.02)
    client_no_pre = _FakeClient(confirm_after=0)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))
    cmds_no_pre = fly_policy_offboard(
        sim_no_pre,
        client_no_pre,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.04,
        policy_dt=0.02,
        prestream_s=0.0,
    )
    assert len(cmds_no_pre) == 2
    assert [ev[0] for ev in client_no_pre.events] == ["mode", "rates", "rates", "mode", "stop"]
    assert client_no_pre.events[0] == ("mode", "Offboard")

    # duration_s=0.0 runs 0 flight steps after prestream and Offboard confirmation.
    sim_zero_dur = _FakeSim(_level_pose(), tick_dt=0.02)
    client_zero_dur = _FakeClient(confirm_after=0)
    cmds_zero_dur = fly_policy_offboard(
        sim_zero_dur,
        client_zero_dur,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.0,
        policy_dt=0.02,
        prestream_s=0.02,
    )
    assert len(cmds_zero_dur) == 1
    assert [ev[0] for ev in client_zero_dur.events] == ["rates", "mode", "mode", "stop"]

    # 0 < duration_s < 0.5 * policy_dt runs 1 flight step rather than rounding down to 0.
    sim_tiny_dur = _FakeSim(_level_pose(), tick_dt=0.02)
    client_tiny_dur = _FakeClient(confirm_after=0)
    cmds_tiny_dur = fly_policy_offboard(
        sim_tiny_dur,
        client_tiny_dur,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.005,
        policy_dt=0.02,
        prestream_s=0.0,
    )
    assert len(cmds_tiny_dur) == 1
    assert [ev[0] for ev in client_tiny_dur.events] == ["mode", "rates", "mode", "stop"]


def test_fly_policy_offboard_stops_early_during_prestream_without_requesting_exit_mode() -> None:
    """When ``sim.step()`` ends during prestream, the helper skips ``exit_mode`` and stops streaming."""
    pytest.importorskip("torch")
    sim = _FakeSim(_level_pose(), tick_dt=0.02, max_steps=0)
    client = _FakeClient(initial_mode="Hold", confirm_after=0)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.1,
        policy_dt=0.02,
        prestream_s=0.04,
        exit_mode="Land",
    )

    assert len(commands) == 1
    assert client.events == [("rates", commands[0]), ("stop", None)]
    assert client.mode() == "Hold"


def test_fly_policy_offboard_stops_early_during_offboard_wait_and_requests_exit_mode() -> None:
    """When ``sim.step()`` ends while waiting for Offboard, the helper requests ``exit_mode`` before stopping."""
    pytest.importorskip("torch")
    # Allow 1 tick for prestream; the first Offboard wait tick returns False.
    sim = _FakeSim(_level_pose(), tick_dt=0.02, max_steps=1)
    client = _FakeClient(initial_mode="Hold", confirm_after=5)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.1,
        policy_dt=0.02,
        prestream_s=0.02,
        exit_mode="Hold",
    )

    assert len(commands) == 2
    assert [ev[0] for ev in client.events] == ["rates", "mode", "rates", "mode", "stop"]
    assert client.events[1] == ("mode", "Offboard")
    assert client.events[-2] == ("mode", "Hold")


def test_fly_policy_offboard_detects_mid_flight_mode_loss_without_overriding_recovery_mode() -> None:
    """If PX4 drops out of Offboard to Return To Launch (RTL) mid-flight, stop without replacing RTL with Hold."""
    pytest.importorskip("torch")
    # Prestream sends rate #1; active flight step 0 sends rate #2, which triggers Return To Launch.
    client = _FakeClient(initial_mode="Hold", confirm_after=0, drop_to_mode_on_rate=(2, "RTL"))
    sim = _FakeSim(_level_pose(), tick_dt=0.02)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    with pytest.raises(RuntimeError, match="RTL"):
        fly_policy_offboard(
            sim,
            client,
            driver,
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.1,
            policy_dt=0.02,
            prestream_s=0.02,
            exit_mode="Hold",
        )

    assert client.mode() == "RTL"
    assert ("mode", "Hold") not in client.events
    assert client.events[-1] == ("stop", None)


@pytest.mark.parametrize(
    "exit_mode,max_steps",
    [
        ("Hold", None),
        (None, None),
        ("Hold", 2),
    ],
)
def test_fly_policy_offboard_detects_mode_loss_on_final_flight_tick(
    exit_mode: str | None, max_steps: int | None
) -> None:
    """If PX4 enters Land on the final flight tick, raise and leave Land untouched regardless of exit settings."""
    pytest.importorskip("torch")
    client = _FakeClient(initial_mode="Hold", confirm_after=0)

    def _drop_on_last_tick(step_num: int) -> None:
        if step_num == 2:
            client._mode = "Land"

    sim = _FakeSim(_level_pose(), tick_dt=0.02, max_steps=max_steps, on_step=_drop_on_last_tick)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    with pytest.raises(RuntimeError, match="Land"):
        fly_policy_offboard(
            sim,
            client,
            driver,
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.04,
            policy_dt=0.02,
            prestream_s=0.0,
            exit_mode=exit_mode,
        )

    assert client.mode() == "Land"
    assert ("mode", "Hold") not in client.events
    assert client.events[-1] == ("stop", None)


def test_fly_policy_offboard_exception_during_exit_wait_continues_handoff() -> None:
    """If inference fails during the ``exit_mode`` wait, ``finally`` finishes the handoff with the last command."""
    pytest.importorskip("torch")
    calls = 0

    def _fail_on_exit_wait(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 3:  # 1 prestream + 1 flight + fail on first Hold-wait step
            raise RuntimeError("exit wait inference failed")
        return np.array([0.2, 0.1, -0.1, 0.0], dtype=np.float32)

    sim = _FakeSim(_level_pose(), tick_dt=0.02)
    client = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=2)
    with pytest.raises(RuntimeError, match="exit wait inference failed"):
        fly_policy_offboard(
            sim,
            client,
            CtbrPolicyOffboard(_fail_on_exit_wait),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.02,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.2,
            exit_mode="Hold",
        )
    assert client.mode() == "Hold"
    assert client._want_mode is None
    assert client.events.count(("mode", "Hold")) == 1
    assert client.events[-1] == ("stop", None)


def test_fly_policy_offboard_entry_failure_settles_cancellation_and_handles_exit_mode_none() -> None:
    """Failed Offboard entry settles cancellation instead of clearing on stale Hold, even with ``exit_mode=None``."""
    pytest.importorskip("torch")
    calls = 0

    def _fail_during_entry(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 2:  # 1 prestream + fail on first Offboard-wait step while mode() is still Hold
            raise RuntimeError("entry inference failed")
        return np.array([0.1, 0.0, 0.0, 0.0], dtype=np.float32)

    # Case 1: mode() is still Hold, but Hold cancellation requires 2 rate sends to clear _want_mode.
    sim = _FakeSim(_level_pose(), tick_dt=0.02)
    client = _FakeClient(initial_mode="Hold", confirm_after=999, exit_confirm_after=2)
    with pytest.raises(RuntimeError, match="entry inference failed"):
        fly_policy_offboard(
            sim,
            client,
            CtbrPolicyOffboard(_fail_during_entry),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.04,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.2,
            exit_mode="Hold",
        )
    assert client.mode() == "Hold"
    assert client._want_mode is None
    hold_idx = client.events.index(("mode", "Hold"))
    cleanup_rates = [ev for ev in client.events[hold_idx + 1 : -1] if ev[0] == "rates"]
    assert len(cleanup_rates) == 2
    assert client.events[-1] == ("stop", None)

    # Case 2: entry timeout with exit_mode=None still cancels the pending Offboard request back to Hold.
    sim_none = _FakeSim(_level_pose(), tick_dt=0.02)
    client_none = _FakeClient(initial_mode="Hold", confirm_after=999, exit_confirm_after=1)
    with pytest.raises(TimeoutError, match="Offboard"):
        fly_policy_offboard(
            sim_none,
            client_none,
            CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32)),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.04,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.04,
            exit_mode=None,
        )
    assert client_none.mode() == "Hold"
    assert client_none._want_mode is None
    assert ("mode", "Hold") in client_none.events
    assert client_none.events[-1] == ("stop", None)


def test_fly_policy_offboard_exception_cleanup_completes_async_exit_handoff_and_preserves_error() -> None:
    """An inference exception runs a bounded async ``exit_mode`` handoff and still raises the original error."""
    pytest.importorskip("torch")

    def _make_flaky_driver() -> CtbrPolicyOffboard:
        calls = 0

        def _flaky_policy(_obs: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("policy inference failed")
            return np.array([0.2, 0.1, -0.1, 0.0], dtype=np.float32)

        return CtbrPolicyOffboard(_flaky_policy)

    # Async Hold confirmation after 2 cleanup rate sends: Hold confirms and original error surfaces.
    sim = _FakeSim(_level_pose(), tick_dt=0.02)
    client = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=2)
    with pytest.raises(RuntimeError, match="policy inference failed"):
        fly_policy_offboard(
            sim,
            client,
            _make_flaky_driver(),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.06,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.2,
            exit_mode="Hold",
        )
    assert client.mode() == "Hold"
    assert ("mode", "Hold") in client.events
    assert client.events[-1] == ("stop", None)
    hold_idx = client.events.index(("mode", "Hold"))
    cleanup_rates = [ev for ev in client.events[hold_idx + 1 : -1] if ev[0] == "rates"]
    assert len(cleanup_rates) == 2

    # When Hold never confirms during exception cleanup, wait stays bounded and preserves the original error.
    sim_unconfirmed = _FakeSim(_level_pose(), tick_dt=0.02)
    client_unconfirmed = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=999)
    with pytest.raises(RuntimeError, match="policy inference failed"):
        fly_policy_offboard(
            sim_unconfirmed,
            client_unconfirmed,
            _make_flaky_driver(),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.06,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.04,
            exit_mode="Hold",
        )
    assert client_unconfirmed.events[-1] == ("stop", None)
    assert client_unconfirmed._want_mode is None
    # 1 prestream + 1 flight + 2 bounded cleanup steps.
    assert sim_unconfirmed.steps == 4


def test_fly_policy_offboard_inference_exception_during_rtl_leaves_recovery_untouched() -> None:
    """If Return To Launch (RTL) arrives during a failing inference, cleanup leaves RTL untouched."""
    pytest.importorskip("torch")
    client = _FakeClient(initial_mode="Hold", confirm_after=0)
    calls = 0

    def _rtl_then_fail(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 2:
            client._mode = "RTL"
            raise RuntimeError("inference failed after recovery")
        return np.zeros(4, dtype=np.float32)

    sim = _FakeSim(_level_pose(), tick_dt=0.02)
    with pytest.raises(RuntimeError, match="inference failed after recovery"):
        fly_policy_offboard(
            sim,
            client,
            CtbrPolicyOffboard(_rtl_then_fail),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.06,
            policy_dt=0.02,
            prestream_s=0.02,
            exit_mode="Hold",
        )
    assert client.mode() == "RTL"
    assert ("mode", "Hold") not in client.events
    assert client.events[-1] == ("stop", None)


def test_fly_policy_offboard_sub_tick_policy_dt_skips_missed_deadlines() -> None:
    """Sub-tick ``policy_dt`` advances at least one tick per inference without repeating the same time."""
    pytest.importorskip("torch")
    seen_times: list[float] = []
    sim = _FakeSim(_level_pose(), tick_dt=0.004)
    client = _FakeClient(confirm_after=0)

    def _record_time(_obs: np.ndarray) -> np.ndarray:
        seen_times.append(sim.time)
        return np.zeros(4, dtype=np.float32)

    commands = fly_policy_offboard(
        sim,
        client,
        CtbrPolicyOffboard(_record_time),
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.012,
        policy_dt=0.002,
        prestream_s=0.0,
    )
    assert len(commands) == 3
    assert seen_times == pytest.approx([0.0, 0.004, 0.008])
    assert sim.steps == 3
    assert sim.time == pytest.approx(0.012)


def test_fly_policy_offboard_bounds_phase_end_without_overshooting_by_full_policy_dt() -> None:
    """Fractional ``duration_s`` and ``prestream_s`` end at the exact phase end instead of overshooting."""
    pytest.importorskip("torch")
    sim = _FakeSim(_level_pose(), tick_dt=0.004)
    client = _FakeClient(confirm_after=0)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.044,
        policy_dt=0.02,
        prestream_s=0.024,
    )
    # Prestream: 0.000 -> 0.020 -> 0.024 (6 ticks); flight: 0.024 -> 0.044 -> 0.064 -> 0.068 (11 ticks).
    assert len(commands) == 5
    assert sim.steps == 17
    assert sim.time == pytest.approx(0.068)


def test_fly_policy_offboard_recovery_during_entry_or_exit_wait_cancels_pending_mode() -> None:
    """If Return To Launch (RTL) takes over during entry or exit waits, cancel pending mode and leave RTL alone."""
    pytest.importorskip("torch")

    # Case 1: RTL arrives while an entry-wait inference raises.
    client_entry = _FakeClient(initial_mode="Hold", confirm_after=999, exit_confirm_after=2)
    calls = 0

    def _entry_rtl_fail(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 2:
            client_entry._mode = "RTL"
            raise RuntimeError("entry failure under recovery")
        return np.zeros(4, dtype=np.float32)

    sim_entry = _FakeSim(_level_pose(), tick_dt=0.02)
    with pytest.raises(RuntimeError, match="entry failure under recovery"):
        fly_policy_offboard(
            sim_entry,
            client_entry,
            CtbrPolicyOffboard(_entry_rtl_fail),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.04,
            policy_dt=0.02,
            prestream_s=0.02,
            exit_mode="Hold",
        )
    assert client_entry.mode() == "RTL"
    assert client_entry._want_mode is None
    assert ("mode", "Hold") not in client_entry.events

    # Case 2: RTL arrives while an exit-wait inference raises.
    client_exit = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=999)
    calls2 = 0

    def _exit_rtl_fail(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls2
        calls2 += 1
        if calls2 == 2:  # 1 flight step + fail on first exit-wait step
            client_exit._mode = "RTL"
            raise RuntimeError("exit failure under recovery")
        return np.zeros(4, dtype=np.float32)

    sim_exit = _FakeSim(_level_pose(), tick_dt=0.02)
    with pytest.raises(RuntimeError, match="exit failure under recovery"):
        fly_policy_offboard(
            sim_exit,
            client_exit,
            CtbrPolicyOffboard(_exit_rtl_fail),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.02,
            policy_dt=0.02,
            prestream_s=0.0,
            exit_mode="Hold",
        )
    assert client_exit.mode() == "RTL"
    assert client_exit._want_mode is None
    assert client_exit.events[-1] == ("stop", None)

    # Case 3: RTL arrives mid-cleanup loop after an inference failure while still Offboard.
    client_mid = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=999)
    calls3 = 0

    def _fail_then_rtl_in_cleanup(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls3
        calls3 += 1
        if calls3 == 2:
            raise RuntimeError("flight failure before mid-cleanup recovery")
        return np.zeros(4, dtype=np.float32)

    def _switch_rtl_on_cleanup_tick(step_num: int) -> None:
        if step_num == 2:  # first cleanup step after prestream tick
            client_mid._mode = "RTL"

    sim_mid = _FakeSim(_level_pose(), tick_dt=0.02, on_step=_switch_rtl_on_cleanup_tick)
    with pytest.raises(RuntimeError, match="flight failure before mid-cleanup recovery"):
        fly_policy_offboard(
            sim_mid,
            client_mid,
            CtbrPolicyOffboard(_fail_then_rtl_in_cleanup),
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.04,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.5,
            exit_mode="Hold",
        )
    assert client_mid.mode() == "RTL"
    assert client_mid._want_mode is None
    assert sim_mid.steps == 2  # exited cleanup right away on RTL instead of waiting out 0.5 s timeout
    assert client_mid.events[-1] == ("stop", None)


def test_fly_policy_offboard_streams_until_exit_mode_confirmed_and_raises_on_exit_timeout() -> None:
    """Normal exit keeps streaming until ``exit_mode`` confirms, and raises ``TimeoutError`` if it never does."""
    pytest.importorskip("torch")
    sim = _FakeSim(_level_pose(), tick_dt=0.02)
    client = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=2)
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    commands = fly_policy_offboard(
        sim,
        client,
        driver,
        goal_w=(0.0, 0.0, 2.0),
        duration_s=0.04,
        policy_dt=0.02,
        prestream_s=0.02,
        offboard_timeout_s=0.5,
        exit_mode="Hold",
    )

    # 1 prestream + 2 flight + 2 exit-handoff wait steps.
    assert len(commands) == 5
    assert client.mode() == "Hold"
    assert [ev[0] for ev in client.events] == ["rates", "mode", "rates", "rates", "mode", "rates", "rates", "stop"]
    assert client.events[4] == ("mode", "Hold")

    # When exit_mode never confirms, raise TimeoutError after bounded wait and still stop body rates.
    sim_timeout = _FakeSim(_level_pose(), tick_dt=0.02)
    client_timeout = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=999)
    with pytest.raises(TimeoutError, match="Hold"):
        fly_policy_offboard(
            sim_timeout,
            client_timeout,
            driver,
            goal_w=(0.0, 0.0, 2.0),
            duration_s=0.02,
            policy_dt=0.02,
            prestream_s=0.0,
            offboard_timeout_s=0.04,
            exit_mode="Hold",
        )
    # 1 flight + 2 bounded exit wait steps (0.04 s / 0.02 s), and pending Hold request clears.
    assert sim_timeout.steps == 3
    assert client_timeout._want_mode is None
    assert client_timeout.events[-1] == ("stop", None)


@pytest.mark.parametrize(("max_steps", "expected_steps"), [(None, 2), (1, 1)])
def test_fly_policy_offboard_fails_promptly_on_unexpected_mode_during_entry_or_exit_wait(
    max_steps: int | None, expected_steps: int
) -> None:
    """An unexpected recovery mode during entry or exit waits raises promptly, including when the sim ends."""
    pytest.importorskip("torch")
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    # Case 1: Return To Launch (RTL) takes over during ordinary Offboard entry wait (long 0.5 s timeout).
    # With max_steps=1, step 1 finishes prestream and the first entry wait step hits _advance_step == False.
    client_entry = _FakeClient(initial_mode="Hold", confirm_after=999, drop_to_mode_on_rate=(2, "RTL"))
    sim_entry = _FakeSim(_level_pose(), tick_dt=0.02, max_steps=max_steps)
    with pytest.raises(RuntimeError, match="RTL"):
        fly_policy_offboard(
            sim_entry, client_entry, driver, (0.0, 0.0, 2.0), duration_s=0.1, prestream_s=0.02, offboard_timeout_s=0.5
        )
    assert (
        client_entry.mode() == "RTL" and client_entry._want_mode is None and ("mode", "Hold") not in client_entry.events
    )
    assert sim_entry.steps == expected_steps and client_entry.events[-1] == ("stop", None)

    # Case 2: RTL takes over during ordinary exit wait (long 0.5 s timeout).
    # With max_steps=1, step 1 finishes active flight and the first exit wait step hits _advance_step == False.
    client_exit = _FakeClient(
        initial_mode="Hold", confirm_after=0, exit_confirm_after=999, drop_to_mode_on_rate=(2, "RTL")
    )
    sim_exit = _FakeSim(_level_pose(), tick_dt=0.02, max_steps=max_steps)
    with pytest.raises(RuntimeError, match="RTL"):
        fly_policy_offboard(
            sim_exit, client_exit, driver, (0.0, 0.0, 2.0), duration_s=0.02, prestream_s=0.0, offboard_timeout_s=0.5
        )
    assert client_exit.mode() == "RTL" and client_exit._want_mode is None
    assert sim_exit.steps == expected_steps and client_exit.events[-1] == ("stop", None)


def test_fly_policy_offboard_enforces_expected_initial_mode_before_and_during_prestream() -> None:
    """``expected_initial_mode`` stops without requesting Offboard if PX4 flips mode before or during pre-stream."""
    pytest.importorskip("torch")
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))

    # Reject unknown mode names up front.
    with pytest.raises(ValueError, match="expected_initial_mode"):
        fly_policy_offboard(
            _FakeSim(_level_pose()),
            _FakeClient(initial_mode="Hold"),
            driver,
            (0.0, 0.0, 2.0),
            duration_s=0.02,
            expected_initial_mode="NotAMode",
        )

    # Mode already flipped to RTL before pre-stream starts -> fail immediately, zero rates, zero Offboard requests.
    client_before = _FakeClient(initial_mode="RTL", confirm_after=0)
    with pytest.raises(RuntimeError, match="RTL"):
        fly_policy_offboard(
            _FakeSim(_level_pose(), tick_dt=0.02),
            client_before,
            driver,
            (0.0, 0.0, 2.0),
            duration_s=0.04,
            prestream_s=0.04,
            expected_initial_mode="Hold",
        )
    assert ("mode", "Offboard") not in client_before.events
    assert client_before.events == [("stop", None)]

    # Mode flips to RTL mid-pre-stream (rate #1 of a 2-tick pre-stream) -> stop before tick 2 and never request Offboard.
    client_mid = _FakeClient(initial_mode="Hold", confirm_after=0, drop_to_mode_on_rate=(1, "RTL"))
    sim_mid = _FakeSim(_level_pose(), tick_dt=0.02)
    with pytest.raises(RuntimeError, match="RTL"):
        fly_policy_offboard(
            sim_mid,
            client_mid,
            driver,
            (0.0, 0.0, 2.0),
            duration_s=0.04,
            prestream_s=0.04,
            expected_initial_mode="Hold",
        )
    assert ("mode", "Offboard") not in client_mid.events
    assert sim_mid.steps == 1 and client_mid.events[-1] == ("stop", None)

    # Mode flips to RTL on the final pre-stream tick right before set_mode("Offboard"), including when sim ends.
    for max_steps in (None, 0):
        client_end = _FakeClient(initial_mode="Hold", confirm_after=0, drop_to_mode_on_rate=(1, "RTL"))
        with pytest.raises(RuntimeError, match="RTL"):
            fly_policy_offboard(
                _FakeSim(_level_pose(), tick_dt=0.02, max_steps=max_steps),
                client_end,
                driver,
                (0.0, 0.0, 2.0),
                duration_s=0.04,
                prestream_s=0.02,
                expected_initial_mode="Hold",
            )
        assert ("mode", "Offboard") not in client_end.events and client_end.events[-1] == ("stop", None)


def test_from_torchscript_validates_params_before_loading(tmp_path) -> None:
    """Invalid scaling or clip parameters raise ``ValueError`` before touching ``policy_path``."""
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(ValueError, match="omega_max"):
        CtbrPolicyOffboard.from_torchscript(missing, omega_max=-1.0)
    with pytest.raises(ValueError, match="action_clip"):
        CtbrPolicyOffboard.from_torchscript(missing, action_clip=1.5)
    with pytest.raises(ValueError, match="hover_thrust"):
        CtbrPolicyOffboard.from_torchscript(missing, hover_thrust=True)  # type: ignore[arg-type]


def test_from_torchscript_loads_and_streams(tmp_path) -> None:
    """CtbrPolicyOffboard.from_torchscript runs an exported module end-to-end."""
    torch = pytest.importorskip("torch")

    class _ConstPolicy(torch.nn.Module):
        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((obs.shape[0], 4), dtype=obs.dtype, device=obs.device)
            out[:, 0] = 0.0
            out[:, 1] = 0.25
            return out

    pt = tmp_path / "policy.pt"
    torch.jit.script(_ConstPolicy()).save(str(pt))

    driver = CtbrPolicyOffboard.from_torchscript(pt, omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.5)
    client = _FakeClient()
    roll, pitch, yaw, thrust = driver.step(_level_pose(), (0.0, 0.0, 1.0), client)
    assert (roll, pitch, yaw, thrust) == pytest.approx((1.0, 0.0, 0.0, 0.5))
    assert client.events == [("rates", (roll, pitch, yaw, thrust))]


@pytest.mark.usefixtures("warp_cpu")
@pytest.mark.xdist_group("px4_ports")
def test_fly_policy_offboard_integration_with_real_sim_biased_estimator_and_offboard_client(tmp_path) -> None:
    """End-to-end Central Processing Unit (CPU) check with real ``Sim``, biased estimator, and ``OffboardClient``."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    pytest.importorskip("pymavlink")
    pytest.importorskip("torch")

    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Stage
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav.px4 import OffboardClient
    from tests.usd import sensor_vehicle as sv

    pos_bias = np.array([10.0, -4.0, 2.0], dtype=np.float32)

    class _BiasedEstimator(GroundTruthEstimator):
        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            return cls(num_envs=ctx.num_envs)

        def _apply_bias(self) -> None:
            if self.pose.buffer is None or self.estimate.buffer is None:
                return
            arr = self.pose.buffer.numpy().copy()
            arr["position"] += pos_bias
            self.estimate.buffer.assign(arr)

        def on_reset(self, env_ids=None) -> None:
            super().on_reset(env_ids)
            self._apply_bias()

        def stages(self) -> list[Stage]:
            return [Stage("estimate", "host", self._run, reads=(self.pose,), writes=(self.estimate,))]

        def _run(self, tick) -> None:
            del tick
            self._apply_bias()

    # First confirm a real Sim with no estimator fails fast instead of reading ground truth.
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    bare_vehicle = sv.vehicle(bare_dir, px4=True)
    with nx.Sim(
        bare_vehicle,
        scene=sv.SCENE,
        device="cpu",
        max_steps=10,
        registry=nx.Registry({"NexusPx4SitlAPI": Px4Fake}),
    ) as bare_sim:
        bare_sim.start(timeout=30.0)
        with pytest.raises(KeyError, match="estimator"):
            fly_policy_offboard(
                bare_sim,
                _FakeClient(),
                CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32)),
                goal_w=(0.0, 0.0, 2.0),
                duration_s=0.02,
                prestream_s=0.0,
            )

    stop_peer = threading.Event()
    wire_events: list[tuple[str, tuple]] = []
    wire_lock = threading.Lock()

    # Import mavutil after OffboardClient sets MAVLINK20=1 and MAVLINK_DIALECT=common.
    from pymavlink import mavutil

    def _serve_offboard_peer(port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))
        mav = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
        custom_mode = (4 << 16) | (3 << 24)  # Hold (auto loiter)
        base_mode = mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED

        def _send_hb() -> None:
            pkt = mav.heartbeat_encode(
                mavutil.mavlink.MAV_TYPE_QUADROTOR,
                mavutil.mavlink.MAV_AUTOPILOT_PX4,
                base_mode,
                custom_mode,
                mavutil.mavlink.MAV_STATE_ACTIVE,
            ).pack(mav)
            sock.sendto(pkt, ("127.0.0.1", port))

        last_hb = 0.0
        try:
            while not stop_peer.is_set():
                now = time.monotonic()
                if now - last_hb >= 0.02:
                    _send_hb()
                    last_hb = now
                if not select.select([sock], [], [], 0.01)[0]:
                    continue
                data, _addr = sock.recvfrom(65536)
                for msg in mav.parse_buffer(data) or []:
                    kind = msg.get_type()
                    if kind == "SET_ATTITUDE_TARGET":
                        with wire_lock:
                            wire_events.append(
                                (
                                    "rates",
                                    (
                                        msg.type_mask,
                                        msg.body_roll_rate,
                                        msg.body_pitch_rate,
                                        msg.body_yaw_rate,
                                        msg.thrust,
                                    ),
                                )
                            )
                    elif kind == "COMMAND_LONG" and msg.command == mavutil.mavlink.MAV_CMD_DO_SET_MODE:
                        main_mode = round(msg.param2)
                        sub_mode = round(msg.param3)
                        custom_mode = (main_mode << 16) | (sub_mode << 24)
                        with wire_lock:
                            wire_events.append(("mode", (main_mode, sub_mode)))
                        _send_hb()
        finally:
            sock.close()

    seen_obs: list[np.ndarray] = []

    def _hover_policy(obs: np.ndarray) -> np.ndarray:
        seen_obs.append(obs.copy())
        return np.array([0.0, 0.25, -0.125, 0.0], dtype=np.float32)

    est_dir = tmp_path / "est"
    est_dir.mkdir()
    vehicle = sv.vehicle(est_dir, px4=True, estimator="")
    registry = nx.Registry({"NexusPx4SitlAPI": Px4Fake, "StandInEstimatorAPI": _BiasedEstimator})
    driver = CtbrPolicyOffboard(_hover_policy, omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.5)
    goal_w = (0.0, 0.0, 2.0)

    with nx.Sim(vehicle, scene=sv.SCENE, device="cpu", max_steps=400, registry=registry) as sim:
        sim.start(timeout=30.0)
        truth0 = sim.read(f"vehicle/body/{sim.base_body}")
        est0 = sim.read("vehicle/estimators/estimator/estimate")
        np.testing.assert_allclose(np.asarray(est0.position) - np.asarray(truth0.position), pos_bias, atol=1e-4)

        with OffboardClient("udpin:127.0.0.1:0", system_id=1) as client:
            port = client._mav.port.getsockname()[1]
            peer = threading.Thread(target=_serve_offboard_peer, args=(port,), daemon=True)
            peer.start()
            try:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not (client.connected and client.mode() == "Hold"):
                    time.sleep(0.01)
                assert client.connected and client.mode() == "Hold"

                commands = fly_policy_offboard(
                    sim,
                    client,
                    driver,
                    goal_w=goal_w,
                    duration_s=0.06,
                    policy_dt=0.02,
                    prestream_s=0.04,
                    offboard_timeout_s=2.0,
                )
                assert client.mode() == "Hold"

                # Drain any already-queued User Datagram Protocol (UDP) datagram before measuring silence.
                time.sleep(0.03)
                with wire_lock:
                    events_snapshot = list(wire_events)
                    rates_after_exit = sum(1 for k, _ in events_snapshot if k == "rates")
                time.sleep(0.08)
                with wire_lock:
                    assert sum(1 for k, _ in wire_events if k == "rates") == rates_after_exit
            finally:
                stop_peer.set()
                peer.join(timeout=2.0)

    assert len(commands) >= 5
    assert len(seen_obs) == len(commands)
    assert all(obs.shape == (16,) and obs.dtype == np.float32 and np.all(np.isfinite(obs)) for obs in seen_obs)
    # First observation reflects the biased estimate (~10 m away in X), not physics ground truth (~0 m in X).
    expected_obs0 = build_ctbr_observation(
        est0.position, est0.orientation, est0.linear_velocity, est0.angular_velocity, goal_w, prev_action=(0, 0, 0, 0)
    )
    truth_obs0 = build_ctbr_observation(
        truth0.position,
        truth0.orientation,
        truth0.linear_velocity,
        truth0.angular_velocity,
        goal_w,
        prev_action=(0, 0, 0, 0),
    )
    np.testing.assert_allclose(seen_obs[0], expected_obs0, atol=1e-4)
    assert float(np.linalg.norm(seen_obs[0][9:12] - truth_obs0[9:12])) > 5.0

    mode_indices = [(idx, payload) for idx, (kind, payload) in enumerate(events_snapshot) if kind == "mode"]
    assert mode_indices[0][1] == (6, 0)  # Offboard
    assert mode_indices[-1][1] == (4, 3)  # Hold (auto loiter)
    offboard_idx = mode_indices[0][0]
    pre_rates = [payload for kind, payload in events_snapshot[:offboard_idx] if kind == "rates"]
    post_rates = [payload for kind, payload in events_snapshot[offboard_idx + 1 :] if kind == "rates"]
    assert len(pre_rates) >= 2
    assert len(post_rates) >= 3
    mask, rr, pr, yr, thr = post_rates[-1]
    assert mask == mavutil.mavlink.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE
    assert (rr, pr, yr, thr) == pytest.approx((1.0, -0.5, 0.0, 0.5))


@dataclass
class _TimedPoseSnapshot(_PoseSnapshot):
    time: float = 0.0


def _pose(
    pos=(0.0, 0.0, 2.0), quat=(1.0, 0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0), ts: float | None = None
) -> _PoseSnapshot:
    return _PoseSnapshot(pos, quat, vel, ang) if ts is None else _TimedPoseSnapshot(pos, quat, vel, ang, time=ts)


def _make_linear_onnx(weights: np.ndarray, bias: np.ndarray, *, dynamic_batch: bool = False) -> bytes:
    """Build a minimal IR7 opset-13 linear ONNX graph ``y = x @ W + b`` without external packages."""

    def _vi(n: int) -> bytes:
        out = bytearray()
        while n > 0x7F:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        out.append(n)
        return bytes(out)

    def _ld(field: int, payload: bytes) -> bytes:
        return _vi((field << 3) | 2) + _vi(len(payload)) + payload

    def _vf(field: int, val: int) -> bytes:
        return _vi(field << 3) + _vi(val)

    def _vinfo(name: str, dims: list[int | str]) -> bytes:
        shape = b"".join(_ld(1, _ld(2, d.encode()) if isinstance(d, str) else _vf(1, d)) for d in dims)
        return _ld(1, name.encode()) + _ld(2, _ld(1, _vf(1, 1) + _ld(2, shape)))

    def _tensor(name: str, arr: np.ndarray) -> bytes:
        raw = np.ascontiguousarray(arr, dtype="<f4")
        return b"".join(_vf(1, d) for d in raw.shape) + _vf(2, 1) + _ld(8, name.encode()) + _ld(9, raw.tobytes())

    bdim: int | str = "batch" if dynamic_batch else 1
    graph = (
        _ld(1, _ld(1, b"obs") + _ld(1, b"W") + _ld(2, b"mm") + _ld(4, b"MatMul"))
        + _ld(1, _ld(1, b"mm") + _ld(1, b"B") + _ld(2, b"action") + _ld(4, b"Add"))
        + _ld(2, b"linear")
        + _ld(5, _tensor("W", weights))
        + _ld(5, _tensor("B", bias))
        + _ld(11, _vinfo("obs", [bdim, weights.shape[0]]))
        + _ld(12, _vinfo("action", [bdim, weights.shape[1]]))
    )
    return _vf(1, 7) + _ld(8, _ld(1, b"") + _vf(2, 13)) + _ld(7, graph)


def test_from_onnx_params_missing_ort_and_fake_session_without_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates params, missing ``onnxruntime`` hint, 16-D/12-D probing, bad shapes, and zero ``torch`` import."""
    missing = tmp_path / "missing.onnx"
    for kw in ({"omega_max": -1.0}, {"providers": "CPUExecutionProvider"}, {"providers": []}):
        with pytest.raises(ValueError):
            CtbrPolicyOffboard.from_onnx(missing, **kw)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match="onnxruntime"):
        CtbrPolicyOffboard.from_onnx(missing)

    monkeypatch.setitem(sys.modules, "torch", None)
    seen_providers, specs = [], {}

    class _FakeSession:
        def __init__(self, path: str, providers: list[str] | None = None) -> None:
            seen_providers.append(list(providers or []))
            self._spec = specs[Path(path).name]

        def get_inputs(self):
            return self._spec["inputs"]

        def get_outputs(self):
            return self._spec["outputs"]

        def run(self, _outs, feed):
            return [self._spec["fn"](next(iter(feed.values())))]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=_FakeSession))

    def _w(name: str, ins, outs, fn) -> Path:
        p = tmp_path / name
        p.write_bytes(b"fake")
        specs[name] = {
            "inputs": [types.SimpleNamespace(name=f"i{k}", shape=s) for k, s in enumerate(ins)],
            "outputs": [types.SimpleNamespace(name=f"o{k}", shape=s) for k, s in enumerate(outs)],
            "fn": fn,
        }
        return p

    p16 = _w(
        "p16.onnx", [("b", 16)], [("b", 4)], lambda x: np.array([[float(x[0, 12]) + 0.2, 0.25, 0.0, 0.0]], np.float32)
    )
    d16 = CtbrPolicyOffboard.from_onnx(p16, omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.5)
    assert d16.include_prev_action is True and seen_providers[-1] == ["CPUExecutionProvider"]
    client = _FakeClient()
    assert d16.step(_level_pose(), (0.0, 0.0, 1.0), client) == pytest.approx((1.0, 0.0, 0.0, 0.6))
    assert d16.step(_level_pose(), (0.0, 0.0, 1.0), client) == pytest.approx((1.0, 0.0, 0.0, 0.7))

    p12 = _w("p12.onnx", [(1, 12)], [(1, 4)], lambda _x: np.array([[0.0, 0.0, -0.5, 0.0]], np.float32))
    d12 = CtbrPolicyOffboard.from_onnx(p12, omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.5)
    assert d12.include_prev_action is False and d12.step(_level_pose(), (0.0, 0.0, 1.0), client) == pytest.approx(
        (0.0, -2.0, 0.0, 0.5)
    )

    def _only12(x: np.ndarray) -> np.ndarray:
        if x.shape[1] != 12:
            raise ValueError("need 12")
        return np.zeros((1, 4), np.float32)

    assert CtbrPolicyOffboard.from_onnx(_w("dyn.onnx", [("b", None)], [("b", 4)], _only12)).include_prev_action is False
    for name, ins, outs, fn in (
        ("b1.onnx", [(1, 10)], [(1, 4)], lambda _x: np.zeros((1, 4), np.float32)),
        ("b2.onnx", [(1, 16)], [(1, 3)], lambda _x: np.zeros((1, 3), np.float32)),
        ("b3.onnx", [(1, 16), (1, 4)], [(1, 4)], lambda _x: np.zeros((1, 4), np.float32)),
        ("b4.onnx", [(1, 16)], [(1, 4)], lambda _x: np.array([[np.nan, 0.0, 0.0, 0.0]], np.float32)),
    ):
        with pytest.raises(ValueError):
            CtbrPolicyOffboard.from_onnx(_w(name, ins, outs, fn))
    with pytest.raises(ValueError, match="12"):
        CtbrPolicyOffboard.from_onnx(p12, include_prev_action=True)
    with pytest.raises(FileNotFoundError):
        CtbrPolicyOffboard.from_onnx(missing)


def test_from_onnx_real_onnxruntime_round_trip_without_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real ``onnxruntime.InferenceSession`` executes 16-D and 12-D models end-to-end without importing ``torch``."""
    pytest.importorskip("onnxruntime")
    monkeypatch.setitem(sys.modules, "torch", None)
    w16 = np.zeros((16, 4), dtype=np.float32)
    w16[12, 0] = 0.5
    p16, p12 = tmp_path / "m16.onnx", tmp_path / "m12.onnx"
    p16.write_bytes(_make_linear_onnx(w16, np.array([0.2, 0.25, -0.5, 0.0], np.float32), dynamic_batch=True))
    p12.write_bytes(_make_linear_onnx(np.zeros((12, 4), np.float32), np.array([0.0, 0.5, 0.0, 0.0], np.float32)))
    d16 = CtbrPolicyOffboard.from_onnx(p16, omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.5)
    d12 = CtbrPolicyOffboard.from_onnx(p12, omega_max=4.0, thrust_to_weight=2.0, hover_thrust=0.5)
    client = _FakeClient()
    assert d16.include_prev_action is True and d12.include_prev_action is False
    assert d16.step(_level_pose(), (0.0, 0.0, 1.0), client) == pytest.approx((1.0, -2.0, 0.0, 0.6))
    assert d16.step(_level_pose(), (0.0, 0.0, 1.0), client) == pytest.approx((1.0, -2.0, 0.0, 0.65))
    assert d12.step(_level_pose(), (0.0, 0.0, 1.0), client) == pytest.approx((2.0, 0.0, 0.0, 0.5))


def test_safety_guard_config_slew_clamping_and_all_failure_modes() -> None:
    """Validates config, nominal pass-through, slew clamping, latching, and every individual breach mode."""
    for bad in (
        {"min_xyz": (2.0, 0.0, 0.0), "max_xyz": (1.0, 5.0, 5.0)},
        {"min_xyz": (float("nan"), 0.0, 0.0)},
        {"max_tilt_deg": 0.0},
        {"max_tilt_deg": 180.0},
        {"max_speed_m_s": 0.0},
        {"max_estimate_age_s": -0.01},
        {"max_rate_slew_rad_s2": 0.0},
        {"max_thrust_slew_per_s": -1.0},
        {"max_tilt_deg": True},
    ):
        with pytest.raises(ValueError):
            SafetyGuardConfig(**bad)  # type: ignore[arg-type]

    cfg = SafetyGuardConfig(
        min_xyz=(-2.0, -3.0, 0.5),
        max_xyz=(2.0, 3.0, 4.0),
        max_tilt_deg=45.0,
        max_speed_m_s=5.0,
        max_estimate_age_s=0.05,
        max_rate_slew_rad_s2=20.0,
        max_thrust_slew_per_s=2.0,
    )
    ok_cmd = (0.0, 0.0, 0.0, 0.5)
    # Nominal pass-through and exact slew clamping (dt=0.02 -> max_d_rate=0.4 rad/s, max_d_thrust=0.04).
    g = PolicySafetyGuard(cfg)
    assert g.check(_pose(ts=0.0), ok_cmd, sim_time_s=0.0, dt_s=0.02) == (pytest.approx(ok_cmd), None)
    assert g.check(_pose(ts=0.02), (2.0, -1.0, 0.2, 0.8), sim_time_s=0.02, dt_s=0.02) == (
        pytest.approx((0.4, -0.4, 0.2, 0.54)),
        None,
    )
    assert g.slew_clamps == 1
    assert g.check(_pose(ts=0.04), (0.5, -0.5, 0.2, 0.55), sim_time_s=0.04, dt_s=0.02) == (
        pytest.approx((0.5, -0.5, 0.2, 0.55)),
        None,
    )
    assert g.slew_clamps == 1

    # Non-finite state/action, zero-norm attitude, latching, and reset().
    for bad_pose, reason in (
        (_pose(pos=(float("nan"), 0.0, 2.0)), "non_finite"),
        (_pose(vel=(float("inf"), 0.0, 0.0)), "non_finite"),
        (_pose(quat=(float("nan"), 0.0, 0.0, 0.0)), "non_finite"),
        (_pose(quat=(0.0, 0.0, 0.0, 0.0)), "invalid_attitude"),
    ):
        cmd, br = PolicySafetyGuard(cfg).check(bad_pose, ok_cmd, sim_time_s=0.1, dt_s=0.02)
        assert cmd is None and br is not None and br.reason == reason and br.sim_time_s == 0.1
    g_cmd = PolicySafetyGuard(cfg)
    cmd, br = g_cmd.check(_pose(), (0.0, float("inf"), 0.0, 0.5), sim_time_s=0.2, dt_s=0.02)
    assert cmd is None and br is not None and br.reason == "non_finite"
    assert g_cmd.check(_pose(), ok_cmd, sim_time_s=0.22, dt_s=0.02) == (None, br)
    g_cmd.reset()
    assert g_cmd.breach is None and g_cmd.check(_pose(), ok_cmd, sim_time_s=0.24, dt_s=0.02)[1] is None

    # Stale estimate: aged timestamp, frozen timestamp (offset epoch), and stalled untimed clock.
    assert PolicySafetyGuard(cfg).check(_pose(ts=0.0), ok_cmd, sim_time_s=0.06, dt_s=0.02)[1].reason == "stale_estimate"  # type: ignore[union-attr]
    g_st, g_ck = PolicySafetyGuard(cfg), PolicySafetyGuard(cfg)
    assert g_st.check(_pose(ts=10.0), ok_cmd, sim_time_s=0.0, dt_s=0.02)[1] is None
    assert g_st.check(_pose(ts=10.0), ok_cmd, sim_time_s=0.06, dt_s=0.02)[1].reason == "stale_estimate"  # type: ignore[union-attr]
    assert g_ck.check(_pose(), ok_cmd, sim_time_s=1.0, dt_s=0.04)[1] is None
    assert g_ck.check(_pose(), ok_cmd, sim_time_s=1.0, dt_s=0.06)[1].reason == "stale_estimate"  # type: ignore[union-attr]

    # Geofence all 6 faces (world FLU), tilt (40 deg pass, 60 deg & 180 deg breach), speed (5.0 pass, 5.08 breach).
    for pos in ((-2.1, 0, 2), (2.1, 0, 2), (0, -3.1, 2), (0, 3.1, 2), (0, 0, 0.4), (0, 0, 4.1)):
        assert PolicySafetyGuard(cfg).check(_pose(pos=pos), ok_cmd, sim_time_s=0.1)[1].reason == "geofence"  # type: ignore[union-attr]
    q40 = (math.cos(math.radians(20.0)), 0.0, 0.0, -math.sin(math.radians(20.0)))
    q60 = (math.cos(math.radians(30.0)), 0.0, math.sin(math.radians(30.0)), 0.0)
    assert PolicySafetyGuard(cfg).check(_pose(quat=q40), ok_cmd, sim_time_s=0.1)[1] is None
    for q_bad in (q60, (0.0, 0.0, 0.0, 1.0)):
        assert PolicySafetyGuard(cfg).check(_pose(quat=q_bad), ok_cmd, sim_time_s=0.1)[1].reason == "max_tilt"  # type: ignore[union-attr]
    assert PolicySafetyGuard(cfg).check(_pose(vel=(3.0, 4.0, 0.0)), ok_cmd, sim_time_s=0.1)[1] is None
    assert PolicySafetyGuard(cfg).check(_pose(vel=(3.0, 4.1, 0.0)), ok_cmd, sim_time_s=0.1)[1].reason == "max_speed"  # type: ignore[union-attr]


def test_fly_policy_offboard_safety_guard_clamps_slew_and_holds_on_breach(caplog: pytest.LogCaptureFixture) -> None:
    """Guard clamps slew rates in flight; on geofence or non-finite action breach it skips send, commands Hold, and logs."""
    # Geofence breach on active tick 1 + slew clamping on active tick 0.
    sim = _FakeSim(_level_pose(), tick_dt=0.02)
    sim._on_step = lambda s: setattr(sim, "_pose", _pose(pos=(9.0, 0.0, 1.0))) if s == 2 else None
    client = _FakeClient(initial_mode="Hold", confirm_after=0)
    guard = PolicySafetyGuard(SafetyGuardConfig(min_xyz=(-5, -5, 0.2), max_xyz=(5, 5, 5), max_rate_slew_rad_s2=20.0))
    step_i = 0

    def _jump(_obs: np.ndarray) -> np.ndarray:
        nonlocal step_i
        step_i += 1
        return np.array([0.0, 0.0 if step_i == 1 else 1.0, 0.0, 0.0], dtype=np.float32)

    with caplog.at_level(logging.WARNING, logger="nexus"):
        res = fly_policy_offboard(
            sim,
            client,
            CtbrPolicyOffboard(_jump, omega_max=4.0),
            (0, 0, 2),
            duration_s=0.1,
            prestream_s=0.02,
            safety_guard=guard,
        )
    assert len(res) == 2 and res[1][0] == pytest.approx(0.4) and guard.slew_clamps == 1
    assert res.safety_breach is not None and res.safety_breach == guard.breach
    assert res.safety_breach.reason == "geofence" and res.safety_breach.sim_time_s == pytest.approx(0.04)
    assert client.mode() == "Hold" and [ev[0] for ev in client.events] == ["rates", "mode", "rates", "stop", "mode"]
    assert client.events[-1] == ("mode", "Hold") and any("geofence" in r.getMessage() for r in caplog.records)

    # Non-finite policy output on active tick 0 -> never sent, stops stream, commands Hold without raising.
    calls = 0

    def _nan_active(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.array([float("nan") if calls == 2 else 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    c_nan = _FakeClient(initial_mode="Hold", confirm_after=0)
    r_nan = fly_policy_offboard(
        _FakeSim(_level_pose(), tick_dt=0.02),
        c_nan,
        CtbrPolicyOffboard(_nan_active),
        (0, 0, 2),
        duration_s=0.06,
        prestream_s=0.02,
        safety_guard=PolicySafetyGuard(SafetyGuardConfig()),
    )
    assert len(r_nan) == 1 and r_nan.safety_breach is not None and r_nan.safety_breach.reason == "non_finite"
    assert c_nan.mode() == "Hold" and c_nan.events[-2:] == [("stop", None), ("mode", "Hold")]


def test_safety_guard_edge_cases_slew_prev_action_phase_boundary_stalled_clock_and_cleanup() -> None:
    """Covers slew-clamped prev_action sync, phase-boundary timestamp timing, stalled clock, and cleanup gating."""
    # 1. Slew clamp updates 16-D prev_action to the applied rate (0.4/4.0 = 0.1, not unclamped 1.0).
    seen_prev: list[np.ndarray] = []

    def _record_and_jump(obs: np.ndarray) -> np.ndarray:
        seen_prev.append(obs[12:16].copy())
        return np.array([0.0, 0.0 if len(seen_prev) == 1 else 1.0, 0.0, 0.0], dtype=np.float32)

    g_slew = PolicySafetyGuard(SafetyGuardConfig(max_rate_slew_rad_s2=20.0))
    res_slew = fly_policy_offboard(
        _FakeSim(_level_pose(), tick_dt=0.02),
        _FakeClient(initial_mode="Hold", confirm_after=0),
        CtbrPolicyOffboard(_record_and_jump, omega_max=4.0),
        (0.0, 0.0, 2.0),
        duration_s=0.04,
        policy_dt=0.02,
        prestream_s=0.02,
        safety_guard=g_slew,
    )
    assert res_slew.safety_breach is None and g_slew.slew_clamps >= 1
    # Step 0 prestream (0.0) -> active step 0 clamped to 0.4 rad/s (a1=0.1) -> active step 1 receives prev_action[1]==0.1.
    assert seen_prev[2][1] == pytest.approx(0.1, abs=1e-6)

    # 2. Shortened phase-boundary step (24 ms prestream, 50 ms limit) and float-rounding boundary (1.02 - 1.0 == 0.02).
    g_bound = PolicySafetyGuard(SafetyGuardConfig(max_estimate_age_s=0.05))
    for t_s in (0.0, 0.02, 0.024, 0.044):
        assert g_bound.check(_pose(ts=0.0), (0.0, 0.0, 0.0, 0.5), sim_time_s=t_s, dt_s=0.02)[1] is None
    assert g_bound.check(_pose(ts=0.0), (0.0, 0.0, 0.0, 0.5), sim_time_s=0.052, dt_s=0.02)[1].reason == "stale_estimate"  # type: ignore[union-attr]
    g_eps = PolicySafetyGuard(SafetyGuardConfig(max_estimate_age_s=0.02))
    assert g_eps.check(_pose(ts=1.0), (0.0, 0.0, 0.0, 0.5), sim_time_s=1.02, dt_s=0.02)[1] is None
    assert g_eps.check(_pose(ts=1.0), (0.0, 0.0, 0.0, 0.5), sim_time_s=1.021, dt_s=0.02)[1].reason == "stale_estimate"  # type: ignore[union-attr]

    # 3. Stalled sim clock trips stale_estimate even with advancing estimate.time, and raises without a guard.
    class _StallingSim(_FakeSim):
        def __init__(self, pose: _PoseSnapshot, *, advance_ts: bool = False) -> None:
            super().__init__(pose, tick_dt=0.02)
            self._advance_ts = advance_ts

        def step(self) -> bool:
            self.steps += 1
            if self.steps == 1:
                self.time = 0.02
            if self._advance_ts:
                self._pose = _pose(ts=float(self.steps) * 0.02)
            return True  # time freezes at 0.02 from step 2 onward

    for advance_ts in (False, True):
        c_stall = _FakeClient(initial_mode="Hold", confirm_after=0)
        r_stall = fly_policy_offboard(
            _StallingSim(_pose(ts=0.0) if advance_ts else _level_pose(), advance_ts=advance_ts),
            c_stall,
            CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32)),
            (0.0, 0.0, 2.0),
            duration_s=0.2,
            policy_dt=0.02,
            prestream_s=0.02,
            safety_guard=PolicySafetyGuard(SafetyGuardConfig(max_estimate_age_s=0.05)),
        )
        assert r_stall.safety_breach is not None and r_stall.safety_breach.reason == "stale_estimate"
        assert c_stall.mode() == "Hold" and c_stall.events[-2:] == [("stop", None), ("mode", "Hold")]
    with pytest.raises(RuntimeError, match="clock stalled"):
        fly_policy_offboard(
            _StallingSim(_level_pose()),
            _FakeClient(initial_mode="Hold", confirm_after=0),
            CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32)),
            (0.0, 0.0, 2.0),
            duration_s=0.2,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.06,
        )

    # 4. Exception cleanup routes breach through Hold (even with exit_mode="Position") and avoids false stall at same t.
    sim_clean = _FakeSim(_level_pose(), tick_dt=0.02)
    calls = 0

    def _fail_after_roll(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 3:
            sim_clean._pose = _pose(pos=(20.0, 0.0, 1.0))
            raise RuntimeError("inference boom")
        return np.array([0.0, 0.5, 0.0, 0.0], dtype=np.float32)

    c_clean = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=5)
    g_clean = PolicySafetyGuard(SafetyGuardConfig(min_xyz=(-5, -5, 0.2), max_xyz=(5, 5, 5)))
    with pytest.raises(RuntimeError, match="inference boom"):
        fly_policy_offboard(
            sim_clean,
            c_clean,
            CtbrPolicyOffboard(_fail_after_roll),
            (0.0, 0.0, 2.0),
            duration_s=0.06,
            policy_dt=0.02,
            prestream_s=0.02,
            offboard_timeout_s=0.06,
            exit_mode="Position",
            safety_guard=g_clean,
        )
    assert g_clean.breach is not None and g_clean.breach.reason == "geofence"
    pos_idx = c_clean.events.index(("mode", "Position"))
    assert [ev for ev in c_clean.events[pos_idx + 1 :] if ev[0] == "rates"] == []
    assert c_clean.events[-2:] == [("stop", None), ("mode", "Hold")]

    # First cleanup check at same sim.time passes dt_s=0 so max_estimate_age_s < policy_dt doesn't false-trip.
    calls_ok = 0

    def _fail_clean_state(_obs: np.ndarray) -> np.ndarray:
        nonlocal calls_ok
        calls_ok += 1
        if calls_ok == 2:
            raise RuntimeError("transient inference error")
        return np.array([0.0, 0.1, 0.0, 0.0], dtype=np.float32)

    c_ok = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=1)
    g_ok = PolicySafetyGuard(SafetyGuardConfig(max_estimate_age_s=0.01))
    with pytest.raises(RuntimeError, match="transient inference error"):
        fly_policy_offboard(
            _FakeSim(_level_pose(), tick_dt=0.02),
            c_ok,
            CtbrPolicyOffboard(_fail_clean_state),
            (0.0, 0.0, 2.0),
            duration_s=0.04,
            policy_dt=0.02,
            prestream_s=0.02,
            safety_guard=g_ok,
        )
    assert g_ok.breach is None and c_ok.mode() == "Hold"

    # 5. Non-clamping guard preserves float64 commands without float32-rounding prev_action drift.
    seen_unclamped: list[np.ndarray] = []

    def _echo_017(obs: np.ndarray) -> np.ndarray:
        seen_unclamped.append(obs[12:16].copy())
        return np.array([0.0, 0.17, 0.0, 0.0], dtype=np.float32)

    g_noop = PolicySafetyGuard(SafetyGuardConfig())
    fly_policy_offboard(
        _FakeSim(_level_pose(), tick_dt=0.02),
        _FakeClient(initial_mode="Hold", confirm_after=0),
        CtbrPolicyOffboard(_echo_017, omega_max=6.0),
        (0.0, 0.0, 2.0),
        duration_s=0.04,
        policy_dt=0.02,
        prestream_s=0.0,
        safety_guard=g_noop,
    )
    assert g_noop.slew_clamps == 0 and seen_unclamped[1][1] == np.float32(0.17)
