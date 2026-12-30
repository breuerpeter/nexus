"""Tests for the ``px4_policy`` example streaming Collective Thrust and Body Rates (CTBR) policies
through stock PX4 Software In The Loop (SITL) in Forward Right Down (FRD) and Forward Left Up (FLU) frames,
including Open Neural Network Exchange (ONNX) loading and safety guards.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nexus_uav import examples
from nexus_uav.examples._lib.policy_rates import CtbrPolicyOffboard, build_ctbr_observation, ctbr_to_px4_rates
from nexus_uav.examples.controllers.px4 import policy_flight as pf
from tests.examples.test_px4_policy_rates import ESTIMATE_PATH, _FakeClient, _FakeSim, _PoseSnapshot


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _q_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _q_mul(_q_mul(q, np.array([v[0], v[1], v[2], 0.0])), np.array([-q[0], -q[1], -q[2], q[3]]))[:3]


def test_analytic_ctbr_policy_bounds_signs_and_reduces_position_error() -> None:
    """Analytic policy produces bounded 4-D CTBR actions and drives 3D error down under yawed hover."""
    pytest.importorskip("torch")
    policy, level_q = pf.AnalyticCtbrPolicy(), (1.0, 0.0, 0.0, 0.0)
    obs12 = build_ctbr_observation((0.0, 0.0, 2.0), level_q, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0))
    obs16 = build_ctbr_observation(
        (0.0, 0.0, 2.0), level_q, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0), prev_action=(0.1, 0.0, 0.0, 0.0)
    )
    a12, a16 = policy(obs12), policy(obs16)
    hover_a0 = 2.0 / policy.thrust_to_weight - 1.0
    assert a12.shape == (4,) and a12.dtype == np.float32 and np.all(np.isfinite(a12)) and np.all(np.abs(a12) <= 1.0)
    np.testing.assert_allclose(a12, a16, atol=1e-6)
    assert a12[0] == pytest.approx(hover_a0, abs=1e-5) and tuple(a12[1:4]) == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)

    # Goal higher, forward (+X), and right (-Y in FLU world) -> thrust > hover, roll > 0, pitch < 0 (nose down).
    a_step = policy(
        build_ctbr_observation((0.0, 0.0, 2.0), level_q, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, -1.0, 3.0))
    )
    assert np.all(np.abs(a_step) <= 1.0) and a_step[0] > hover_a0 and a_step[1] > 0.0 and a_step[2] < 0.0

    # Closed-loop 6-DoF rigid-body hover check starting with 0.7 rad yaw offset.
    q = _q_mul(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, math.sin(0.35), math.cos(0.35)]))
    pos, vel, ang_w, goal, dt = np.array([0.0, 0.0, 2.5]), np.zeros(3), np.zeros(3), np.array([1.5, -1.2, 3.2]), 0.02
    for _ in range(250):
        rr, pr, yr, thr = ctbr_to_px4_rates(policy(build_ctbr_observation(pos, q, vel, ang_w, goal)), hover_thrust=0.5)
        ang_w = _q_rot(q, np.array([rr, pr, yr]))
        q = _q_mul(q, np.array([0.5 * rr * dt, 0.5 * pr * dt, 0.5 * yr * dt, 1.0]))
        q = q / np.linalg.norm(q)
        vel = vel + (_q_rot(q, np.array([0.0, 0.0, -(thr / 0.5) * 9.81])) + np.array([0.0, 0.0, -9.81])) * dt
        pos = pos + vel * dt
    assert float(np.linalg.norm(goal - pos)) < 0.05


def test_load_policy_driver_wraps_16d_and_12d_torchscript_and_drives_tour(tmp_path: Path) -> None:
    """TorchScript loader checks 16-D and 12-D exports, rejects bad shapes, and drives a mocked tour."""
    torch = pytest.importorskip("torch")

    driver_analytic = pf.load_policy_driver(None, hover_thrust=pf.default_hover_thrust("quad"))
    assert driver_analytic.include_prev_action is True and driver_analytic.hover_thrust == pytest.approx(0.586)

    # 16-D Multi-Layer Perceptron (MLP) matching Nexus-Quad-GoTo-Direct-v0 (obs[16] -> action[4]).
    torch.manual_seed(0)
    pt16 = tmp_path / "policy_16d.pt"
    torch.jit.script(
        torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4), torch.nn.Tanh())
    ).save(str(pt16))
    driver16 = pf.load_policy_driver(pt16, device="cpu", hover_thrust=0.586)
    assert driver16.include_prev_action is True

    # 12-D kinematic-only MLP (obs[12] -> action[4]) auto-selects include_prev_action=False.
    pt12 = tmp_path / "policy_12d.pt"
    torch.jit.script(
        torch.nn.Sequential(torch.nn.Linear(12, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4), torch.nn.Tanh())
    ).save(str(pt12))
    assert pf.load_policy_driver(pt12, device="cpu", hover_thrust=0.586).include_prev_action is False

    # 12-D scripted policy with explicit width guard (raises torch.jit.Error on 16-D) selects 12-D.
    class _Guarded12(torch.nn.Module):
        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            if obs.shape[1] != 12:
                raise RuntimeError("expected 12-D observation")
            return torch.zeros((obs.shape[0], 4), dtype=obs.dtype, device=obs.device)

    pt_guarded = tmp_path / "policy_guarded_12d.pt"
    torch.jit.script(_Guarded12()).save(str(pt_guarded))
    assert pf.load_policy_driver(pt_guarded, device="cpu").include_prev_action is False

    # Width-dependent shape export returning bad width on 16-D and (1, 4) on 12-D falls back to 12-D.
    class _ShapeSwitch12(torch.nn.Module):
        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            cols = 4 if obs.shape[1] == 12 else 3
            return torch.zeros((obs.shape[0], cols), dtype=obs.dtype, device=obs.device)

    pt_switch = tmp_path / "policy_switch_12d.pt"
    torch.jit.script(_ShapeSwitch12()).save(str(pt_switch))
    assert pf.load_policy_driver(pt_switch, device="cpu").include_prev_action is False

    bad_out = tmp_path / "bad_out.pt"
    torch.jit.script(torch.nn.Linear(16, 3)).save(str(bad_out))
    with pytest.raises(ValueError, match="expected"):
        pf.load_policy_driver(bad_out)
    with pytest.raises(FileNotFoundError):
        pf.load_policy_driver(tmp_path / "missing.pt")

    pose = _PoseSnapshot((1.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sim, client = _FakeSim(pose, tick_dt=0.02), _FakeClient(initial_mode="Hold", confirm_after=0)
    tour = pf.fly_waypoint_tour(
        sim,
        client,
        driver16,
        ((1.0, 0.0, 2.5), (1.2, 0.0, 2.5)),
        leg_duration_s=0.04,
        prestream_s=0.02,
        arrival_tol_m=0.5,
    )
    assert tour["reached"] == 2 and tour["commands_sent"] == 5
    assert client.events.count(("mode", "Offboard")) == 1
    assert client.mode() == "Hold" and client.events[-1] == ("stop", None) and set(sim.read_paths) == {ESTIMATE_PATH}


def test_fly_waypoint_tour_preserves_prev_action_detects_rtl_and_aligns_arrival_times() -> None:
    """Continuous tour keeps prev_action across legs, stops on Return To Launch (RTL), and aligns prefix arrivals."""
    pytest.importorskip("torch")
    seen_prev: list[np.ndarray] = []
    seen_goal_b: list[np.ndarray] = []

    def _spy_policy(obs: np.ndarray) -> np.ndarray:
        seen_goal_b.append(obs[9:12].copy())
        seen_prev.append(obs[12:16].copy())
        return np.array([0.25, 0.1, -0.1, 0.0], dtype=np.float32)

    # (a) Continuous Offboard rollout preserves non-zero prev_action across the leg 0 -> leg 1 switch,
    #     records exact early first-arrival sim timestamps, and holds the final goal during exit wait.
    waypoints = ((1.0, 0.0, 2.5), (2.0, 0.0, 2.5))
    sim = _FakeSim(_PoseSnapshot((0.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02)

    def _move_pose(step: int) -> None:
        # Prestream is step 1 (t=0.02). Active leg 0 runs t=0.02..0.08 (steps 2..4); arrive early at step 2 (t=0.04).
        # Active leg 1 runs t=0.08..0.14 (steps 5..7); arrive early at step 5 (t=0.10). Exit wait follows at steps 8..9.
        if step in (2, 3, 4):
            sim._pose = _PoseSnapshot((1.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        elif step >= 5:
            sim._pose = _PoseSnapshot((2.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    sim._on_step = _move_pose
    client = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=2)
    tour = pf.fly_waypoint_tour(
        sim,
        client,
        CtbrPolicyOffboard(_spy_policy),
        waypoints,
        leg_duration_s=0.06,
        prestream_s=0.02,
        arrival_tol_m=0.2,
    )
    assert client.events.count(("mode", "Offboard")) == 1
    assert tour["reached"] == 2
    assert tour["arrival_times"] == pytest.approx([0.04, 0.10])
    # Active step 0 (seen_prev[1]) starts clean after prestream; leg-1 step 0 (seen_prev[4]) preserves non-zero prev_action.
    np.testing.assert_allclose(seen_prev[1], [0.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(seen_prev[4], [0.25, 0.1, -0.1, 0.0], atol=1e-6)
    # Exit wait (last two calls) holds waypoints[-1] (zero relative goal error), not waypoints[0].
    assert len(seen_goal_b) == 9
    np.testing.assert_allclose(seen_goal_b[-2], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(seen_goal_b[-1], [0.0, 0.0, 0.0], atol=1e-6)

    # (b) RTL drop at the leg boundary raises RuntimeError immediately without re-requesting Offboard.
    client_rtl = _FakeClient(initial_mode="Hold", confirm_after=0, drop_to_mode_on_rate=(3, "RTL"))
    sim_rtl = _FakeSim(
        _PoseSnapshot((1.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )
    with pytest.raises(RuntimeError, match="RTL"):
        pf.fly_waypoint_tour(
            sim_rtl,
            client_rtl,
            CtbrPolicyOffboard(_spy_policy),
            waypoints,
            leg_duration_s=0.04,
            prestream_s=0.02,
            arrival_tol_m=0.2,
        )
    assert client_rtl.mode() == "RTL" and client_rtl.events.count(("mode", "Offboard")) == 1
    assert ("mode", "Hold") not in client_rtl.events and client_rtl.events[-1] == ("stop", None)

    # (c) Missing waypoint 0 while hitting waypoint 1 keeps arrival_times empty (contiguous prefix alignment).
    sim_miss = _FakeSim(
        _PoseSnapshot((2.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )
    client_miss = _FakeClient(initial_mode="Hold", confirm_after=0)
    tour_miss = pf.fly_waypoint_tour(
        sim_miss,
        client_miss,
        CtbrPolicyOffboard(_spy_policy),
        waypoints,
        leg_duration_s=0.04,
        prestream_s=0.0,
        arrival_tol_m=0.2,
    )
    assert tour_miss["waypoint_errors_m"] == pytest.approx([1.0, 0.0])
    assert tour_miss["arrival_times"] == [] and tour_miss["reached"] == 0


def test_fly_waypoint_tour_scores_active_boundary_separates_drift_and_keeps_partial_progress() -> None:
    """Final leg scores before Hold handback, early arrival survives drift, and partial progress survives RTL."""
    pytest.importorskip("torch")

    def _const_policy(_obs: np.ndarray) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # (a) Vehicle stays 0.9 m away through active flight and moves to 0.1 m during Hold handback -> recorded error is 0.9 m.
    sim_hold = _FakeSim(
        _PoseSnapshot((0.1, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )

    def _move_during_hold(step: int) -> None:
        # Step 1 finishes prestream; steps 2..3 run active flight; Hold handback runs at steps 4..5.
        if step >= 4:
            sim_hold._pose = _PoseSnapshot((0.9, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    sim_hold._on_step = _move_during_hold
    client_hold = _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=2)
    tour_hold = pf.fly_waypoint_tour(
        sim_hold,
        client_hold,
        CtbrPolicyOffboard(_const_policy),
        ((1.0, 0.0, 2.5),),
        leg_duration_s=0.04,
        prestream_s=0.02,
        arrival_tol_m=0.5,
    )
    assert tour_hold["waypoint_errors_m"] == pytest.approx([0.9])
    assert tour_hold["final_tracking_error_m"] == pytest.approx(0.9)
    assert tour_hold["reached"] == 0 and tour_hold["arrival_times"] == []

    # (b) Waypoint 0 arrives early at 0.2 m then drifts to 0.8 m at leg end -> arrival_times keeps wp0, errors reports 0.8 m.
    sim_drift = _FakeSim(
        _PoseSnapshot((0.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )

    def _arrive_then_drift(step: int) -> None:
        if step == 1:
            sim_drift._pose = _PoseSnapshot((0.8, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        elif step == 3:
            sim_drift._pose = _PoseSnapshot((0.2, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        elif step >= 4:
            sim_drift._pose = _PoseSnapshot((2.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    sim_drift._on_step = _arrive_then_drift
    tour_drift = pf.fly_waypoint_tour(
        sim_drift,
        _FakeClient(initial_mode="Hold", confirm_after=0),
        CtbrPolicyOffboard(_const_policy),
        ((1.0, 0.0, 2.5), (2.0, 0.0, 2.5)),
        leg_duration_s=0.06,
        prestream_s=0.0,
        arrival_tol_m=0.5,
    )
    assert tour_drift["arrival_times"] == pytest.approx([0.02, 0.08])
    assert tour_drift["reached"] == 2
    assert tour_drift["waypoint_errors_m"] == pytest.approx([0.8, 0.0])
    assert tour_drift["max_waypoint_error_m"] == pytest.approx(0.8)

    # (c) RTL during leg 2 after leg 0 completed still populates progress with partial arrival and streamed command count.
    sim_part = _FakeSim(
        _PoseSnapshot((1.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )

    def _move_for_leg1(step: int) -> None:
        if step >= 4:
            sim_part._pose = _PoseSnapshot((1.5, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    sim_part._on_step = _move_for_leg1
    # Rate 1: prestream; rates 2..3: leg 0; rate 4: leg 1 tick 0 (closes leg 0 at 0 m); rate 5: leg 1 tick 1 drops to RTL.
    client_part = _FakeClient(initial_mode="Hold", confirm_after=0, drop_to_mode_on_rate=(5, "RTL"))
    progress: dict[str, object] = {}
    with pytest.raises(RuntimeError, match="RTL"):
        pf.fly_waypoint_tour(
            sim_part,
            client_part,
            CtbrPolicyOffboard(_const_policy),
            ((1.0, 0.0, 2.5), (2.0, 0.0, 2.5), (3.0, 0.0, 2.5)),
            leg_duration_s=0.04,
            prestream_s=0.02,
            arrival_tol_m=0.2,
            progress=progress,
        )
    assert progress["reached"] == 1
    assert progress["arrival_times"] == pytest.approx([0.02])
    assert progress["waypoint_errors_m"] == pytest.approx([0.0, 0.5])
    assert progress["commands_sent"] == 5
    json.dumps(progress, allow_nan=False)

    # (d) Final active step moves the vehicle onto the goal before Hold drifts away -> final leg scores the
    #     post-step active pose (0.15 m, reached=1 at t=0.06) rather than pre-step (0.9 m) or Hold (1.0 m).
    sim_last = _FakeSim(
        _PoseSnapshot((0.1, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )

    def _move_on_final_active_step(step: int) -> None:
        # Step 1: prestream; step 2: active tick 0; step 3: final active step -> arrives; steps 4..5: Hold drifts.
        if step == 3:
            sim_last._pose = _PoseSnapshot((0.85, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        elif step >= 4:
            sim_last._pose = _PoseSnapshot((0.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    sim_last._on_step = _move_on_final_active_step
    tour_last = pf.fly_waypoint_tour(
        sim_last,
        _FakeClient(initial_mode="Hold", confirm_after=0, exit_confirm_after=2),
        CtbrPolicyOffboard(_const_policy),
        ((1.0, 0.0, 2.5),),
        leg_duration_s=0.04,
        prestream_s=0.02,
        arrival_tol_m=0.5,
    )
    assert tour_last["waypoint_errors_m"] == pytest.approx([0.15])
    assert tour_last["final_tracking_error_m"] == pytest.approx(0.15)
    assert tour_last["reached"] == 1 and tour_last["arrival_times"] == pytest.approx([0.06])

    # (e) Synthetic NaN estimator coordinate mid-flight raises ValueError but leaves progress strictly JSON-finite.
    sim_nan = _FakeSim(
        _PoseSnapshot((1.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )

    def _inject_nan(step: int) -> None:
        if step == 2:
            sim_nan._pose = _PoseSnapshot(
                (float("nan"), 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            )

    sim_nan._on_step = _inject_nan
    nan_progress: dict[str, object] = {}
    with pytest.raises(ValueError, match="finite"):
        pf.fly_waypoint_tour(
            sim_nan,
            _FakeClient(initial_mode="Hold", confirm_after=0),
            CtbrPolicyOffboard(_const_policy),
            ((1.0, 0.0, 2.5), (2.0, 0.0, 2.5)),
            leg_duration_s=0.04,
            prestream_s=0.02,
            arrival_tol_m=0.5,
            progress=nan_progress,
        )
    assert nan_progress["reached"] == 1 and nan_progress["waypoint_errors_m"] == pytest.approx([0.0])
    json.dumps(nan_progress, allow_nan=False)

    # NaN on the first active tick leaves progress empty and strictly JSON-finite too.
    sim_nan0 = _FakeSim(
        _PoseSnapshot((float("nan"), 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )
    nan0_progress: dict[str, object] = {}
    with pytest.raises(ValueError, match="finite"):
        pf.fly_waypoint_tour(
            sim_nan0,
            _FakeClient(initial_mode="Hold", confirm_after=0),
            CtbrPolicyOffboard(_const_policy),
            ((1.0, 0.0, 2.5),),
            leg_duration_s=0.04,
            prestream_s=0.0,
            arrival_tol_m=0.5,
            progress=nan0_progress,
        )
    assert nan0_progress["reached"] == 0 and nan0_progress["waypoint_errors_m"] == []
    assert nan0_progress["max_waypoint_error_m"] is None and nan0_progress["final_tracking_error_m"] is None
    json.dumps(nan0_progress, allow_nan=False)

    # (f) Mode flip to RTL during on_active_end raises RuntimeError without requesting Hold over recovery.
    from nexus_uav.examples._lib.policy_rates import fly_policy_offboard

    sim_cb_rtl = _FakeSim(
        _PoseSnapshot((1.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tick_dt=0.02
    )
    client_cb_rtl = _FakeClient(initial_mode="Hold", confirm_after=0)
    with pytest.raises(RuntimeError, match="RTL"):
        fly_policy_offboard(
            sim_cb_rtl,
            client_cb_rtl,
            CtbrPolicyOffboard(_const_policy),
            (1.0, 0.0, 2.5),
            duration_s=0.04,
            prestream_s=0.0,
            exit_mode="Hold",
            on_active_end=lambda _t, _est: setattr(client_cb_rtl, "_mode", "RTL"),
        )
    assert client_cb_rtl.mode() == "RTL" and ("mode", "Hold") not in client_cb_rtl.events
    assert client_cb_rtl.events[-1] == ("stop", None)

    # (g) Non-finite waypoint coordinates fail upfront before writing invalid JSON to progress.
    bad_progress: dict[str, object] = {}
    with pytest.raises(ValueError, match="finite"):
        pf.fly_waypoint_tour(
            sim_cb_rtl,
            _FakeClient(initial_mode="Hold", confirm_after=0),
            CtbrPolicyOffboard(_const_policy),
            ((float("nan"), 0.0, 2.5),),
            leg_duration_s=0.04,
            progress=bad_progress,
        )
    assert bad_progress == {}


def test_px4_policy_registered_and_help_exits_zero() -> None:
    """``px4_policy`` sits in ``_EXAMPLES`` and ``--help`` exits cleanly."""
    assert examples.get_examples()["px4_policy"] == "nexus_uav.examples.controllers.px4.policy_flight"
    res = subprocess.run(
        [sys.executable, "-m", "nexus_uav.examples", "px4_policy", "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0 and "--policy" in res.stdout and "--vehicle" in res.stdout, res.stderr


def test_load_policy_driver_dispatches_onnx_and_torchscript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``load_policy_driver`` routes ``.onnx`` to ``from_onnx`` without torch and ``.pt``/``.jit`` to ``from_torchscript``."""
    calls: list[tuple[str, str]] = []
    stub = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))
    monkeypatch.setattr(
        CtbrPolicyOffboard, "from_onnx", classmethod(lambda _c, p, **_: calls.append(("onnx", Path(p).suffix)) or stub)
    )
    monkeypatch.setattr(
        CtbrPolicyOffboard,
        "from_torchscript",
        classmethod(lambda _c, p, **_: calls.append(("ts", Path(p).suffix)) or stub),
    )
    paths = [tmp_path / name for name in ("p.onnx", "p.pt", "p.jit")]
    for p in paths:
        p.write_bytes(b"stub")
    monkeypatch.setitem(sys.modules, "torch", None)
    assert [pf.load_policy_driver(p, device="cpu") for p in paths] == [stub, stub, stub]
    assert calls == [("onnx", ".onnx"), ("ts", ".pt"), ("ts", ".jit")]


def test_fly_waypoint_tour_records_safety_breach_and_commands_hold() -> None:
    """``fly_waypoint_tour`` with ``default_safety_guard`` passes nominal legs and commands Hold on geofence breach."""
    wps = ((1.5, 0.0, 2.5), (1.5, 1.5, 3.0))
    driver = CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32))
    pose_ok = _PoseSnapshot((1.5, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    c_ok = _FakeClient(initial_mode="Hold", confirm_after=0)
    ok = pf.fly_waypoint_tour(
        _FakeSim(pose_ok, tick_dt=0.02),
        c_ok,
        driver,
        wps,
        leg_duration_s=0.04,
        prestream_s=0.02,
        safety_guard=pf.default_safety_guard(wps),
    )
    assert ok["safety_breach"] is None and c_ok.mode() == "Hold"

    sim_bad = _FakeSim(pose_ok, tick_dt=0.02)
    pose_far = _PoseSnapshot((20.0, 0.0, 2.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sim_bad._on_step = lambda s: setattr(sim_bad, "_pose", pose_far) if s == 2 else None
    c_bad, progress = _FakeClient(initial_mode="Hold", confirm_after=0), {}
    tour = pf.fly_waypoint_tour(
        sim_bad,
        c_bad,
        driver,
        wps,
        leg_duration_s=0.06,
        prestream_s=0.02,
        safety_guard=pf.default_safety_guard(wps),
        progress=progress,
    )
    assert tour["safety_breach"] is not None and tour["safety_breach"]["reason"] == "geofence"
    assert (
        tour["safety_breach"]["sim_time_s"] == pytest.approx(0.04)
        and progress["safety_breach"] == tour["safety_breach"]
    )
    assert (
        c_bad.mode() == "Hold"
        and c_bad.events[-2:] == [("stop", None), ("mode", "Hold")]
        and tour["commands_sent"] == 2
    )
    json.dumps(tour, allow_nan=False)

    # _land_after_tour preserves external RTL recovery instead of overwriting it with op.land().
    class _LandOp:
        def __init__(self, mode: str) -> None:
            self._mode = mode
            self.land_called = False

        def mode(self) -> str:
            return self._mode

        def land(self) -> None:
            self.land_called = True

        def landed_state(self) -> str:
            return "ON_GROUND"

    class _NoopSim:
        def wait_until(self, cond, sim_timeout: float) -> None:
            assert cond() and sim_timeout > 0.0

    op_rtl, op_hold = _LandOp("RTL"), _LandOp("Hold")
    assert pf._land_after_tour(_NoopSim(), op_rtl, {"safety_breach": {"reason": "geofence"}}) is False
    assert op_rtl.land_called is False
    assert pf._land_after_tour(_NoopSim(), op_hold, {"safety_breach": None}) is True and op_hold.land_called is True

    # _land_after_tour exits with RuntimeError instead of hanging when sim.time stalls while airborne.
    class _AirborneOp(_LandOp):
        def landed_state(self) -> str:
            return "IN_AIR"

    class _StalledWaitSim:
        time = 1.0

        def wait_until(self, cond, sim_timeout: float) -> None:
            for _ in range(100):
                if cond():
                    return
            raise AssertionError("wait_until never exited on stalled clock")

    with pytest.raises(RuntimeError, match="clock stalled"):
        pf._land_after_tour(_StalledWaitSim(), _AirborneOp("Hold"), {"safety_breach": None}, timeout_s=0.1)

    # TimedGroundTruthEstimator.on_reset([0]) updates only slot 0's estimate_time, leaving slot 1 intact.
    import warp as wp

    est2 = pf.TimedGroundTruthEstimator(num_envs=2)
    est2.pose.buffer = wp.zeros(2, dtype=est2.pose.type, device="cpu")
    est2.estimate.buffer = wp.zeros(2, dtype=est2.estimate.type, device="cpu")
    est2.time.buffer = wp.array([5.0], dtype=wp.float64, device="cpu")
    est2.estimate_time.buffer = wp.array([1.0, 2.0], dtype=wp.float64, device="cpu")
    est2.on_reset([0])
    np.testing.assert_allclose(est2.estimate_time.buffer.numpy(), [5.0, 2.0])


@pytest.mark.usefixtures("warp_cpu")
def test_timed_estimator_fault_off_trips_stale_estimate_in_real_sim(tmp_path: Path) -> None:
    """Injecting ``"off"`` on ``TimedGroundTruthEstimator`` freezes ``estimate_time`` and trips ``stale_estimate``."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import nexus_uav as nx
    from nexus_uav.examples._lib.policy_rates import PolicySafetyGuard, SafetyGuardConfig, fly_policy_offboard
    from tests.usd import sensor_vehicle as sv

    veh_dir = tmp_path / "veh"
    veh_dir.mkdir()
    vehicle = sv.vehicle(veh_dir)
    with nx.Sim(vehicle, scene=sv.SCENE, device="cpu", max_steps=400, components=[sv.Controller()]) as sim:
        pf.attach_default_estimator(sim)
        sim.start(timeout=30.0)
        est_path = pf._find_estimate_path(sim, None)
        client = _FakeClient(initial_mode="Hold", confirm_after=0)
        guard = PolicySafetyGuard(SafetyGuardConfig(max_tilt_deg=None, max_speed_m_s=None, max_estimate_age_s=0.05))
        injected = False

        def _inject_off(elapsed_s: float | None, _est) -> tuple[float, float, float]:
            nonlocal injected
            if elapsed_s is not None and not injected:
                sim.inject(est_path, "off")
                injected = True
            return (0.0, 0.0, 2.0)

        res = fly_policy_offboard(
            sim,
            client,
            CtbrPolicyOffboard(lambda _obs: np.zeros(4, dtype=np.float32)),
            _inject_off,
            duration_s=0.3,
            policy_dt=0.02,
            prestream_s=0.02,
            state_path=est_path,
            safety_guard=guard,
        )
    assert injected and res.safety_breach is not None and res.safety_breach.reason == "stale_estimate"
    assert client.mode() == "Hold" and client.events[-2:] == [("stop", None), ("mode", "Hold")]


def _export_analytic_torchscript(path: Path) -> Path:
    """Export a 16-D -> 4-D TorchScript CTBR policy matching ``Nexus-Quad-GoTo-Direct-v0``."""
    import torch

    class _AnalyticScriptPolicy(torch.nn.Module):
        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            if obs.shape[1] != 16:
                raise RuntimeError(f"expected 16-D observation, got {obs.shape[1]}")
            lin, grav, goal = obs[:, 0:3], obs[:, 6:9], obs[:, 9:12]
            roll = torch.atan2(grav[:, 1], grav[:, 2])
            pitch = torch.atan2(-grav[:, 0], torch.sqrt(grav[:, 1] ** 2 + grav[:, 2] ** 2))
            cr, sr, cp, sp = torch.cos(roll), torch.sin(roll), torch.cos(pitch), torch.sin(pitch)
            # Rotate FRD body vectors into level heading frame: R_y(pitch) @ R_x(roll) @ v.
            g_hx = cp * goal[:, 0] + sp * (sr * goal[:, 1] + cr * goal[:, 2])
            g_hy = cr * goal[:, 1] - sr * goal[:, 2]
            g_hz = -sp * goal[:, 0] + cp * (sr * goal[:, 1] + cr * goal[:, 2])
            v_hx = cp * lin[:, 0] + sp * (sr * lin[:, 1] + cr * lin[:, 2])
            v_hy = cr * lin[:, 1] - sr * lin[:, 2]
            v_hz = -sp * lin[:, 0] + cp * (sr * lin[:, 1] + cr * lin[:, 2])
            scale = torch.clamp(1.5 / torch.sqrt(g_hx * g_hx + g_hy * g_hy).clamp(min=1e-6), max=1.0)
            ax, ay = 2.0 * (g_hx * scale - v_hx), 2.0 * (g_hy * scale - v_hy)
            roll_des = torch.clamp(torch.atan2(ay, torch.full_like(ay, 9.81)), -0.35, 0.35)
            pitch_des = torch.clamp(-torch.atan2(ax, torch.full_like(ax, 9.81)), -0.35, 0.35)
            az = 2.5 * (torch.clamp(1.2 * g_hz, -1.0, 1.0) - v_hz)
            thrust_ratio = (1.0 - az / 9.81) / torch.clamp(grav[:, 2], min=0.5)
            a0 = torch.clamp(2.0 * thrust_ratio / 1.9 - 1.0, -1.0, 1.0)
            a1 = torch.clamp(4.0 * (roll_des - roll) / 6.0, -1.0, 1.0)
            a2 = torch.clamp(4.0 * (pitch_des - pitch) / 6.0, -1.0, 1.0)
            return torch.stack((a0, a1, a2, torch.zeros_like(a0)), dim=1)

    torch.jit.script(_AnalyticScriptPolicy()).save(str(path))
    return path


@pytest.mark.px4_sitl
@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_torchscript_ctbr_policy_flies_quad_through_real_px4_sitl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real exported TorchScript CTBR policy flies ``quad`` through stock PX4 SITL: takeoff, Offboard tour, Hold, Land."""
    for mod in ("newton", "pxr", "pymavlink", "torch"):
        pytest.importorskip(mod)

    import nexus_uav as nx
    from nexus_uav._src.peers.px4_sitl import checkout
    from nexus_uav.examples.controllers.px4.log_warnings import px4_warnings
    from nexus_uav.px4 import OffboardClient

    tree = checkout.tree(fetch_missing=False)
    airframes = None if tree is None else tree / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes"
    if airframes is None or not list(airframes.glob("*_none_iris")):
        pytest.skip("needs docker and a local PX4 tree carrying the none_iris airframe")

    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(tree))
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    pt = _export_analytic_torchscript(tmp_path / "policy.pt")
    driver = pf.load_policy_driver(pt, device="cpu", hover_thrust=pf.default_hover_thrust("quad"))
    assert driver.include_prev_action is True

    with nx.Sim("quad", scene="empty", preset="sitl", device="cpu", clean=True, run_dir=tmp_path / "run") as sim:
        pf.attach_default_estimator(sim)
        sim.start(timeout=180.0)
        est_path = pf._find_estimate_path(sim, None)
        with OffboardClient.connect(sim, 120.0) as op:
            op.takeoff(pf.TAKEOFF_ALT)
            sim.wait_until(op.at_target, sim_timeout=120.0)
            sim.wait_until(lambda: op.mode() == "Hold", sim_timeout=pf.HOLD_TIMEOUT_S)
            sim.sleep(0.5)

            anchor = np.asarray(sim.read(est_path).position, dtype=float)
            waypoints = (
                (anchor[0] + 1.5, anchor[1], pf.TAKEOFF_ALT),
                (anchor[0] + 1.5, anchor[1] + 1.5, pf.TAKEOFF_ALT + 0.5),
            )
            tour = pf.fly_waypoint_tour(
                sim,
                op,
                driver,
                waypoints,
                leg_duration_s=5.0,
                state_path=est_path,
                safety_guard=pf.default_safety_guard(waypoints),
            )
            post_tour_pos = np.asarray(sim.read(est_path).position, dtype=float)
            assert tour["safety_breach"] is None and op.mode() == "Hold"

            op.land()
            sim.wait_until(lambda: op.landed_state() == "ON_GROUND", sim_timeout=pf.LAND_TIMEOUT_S)
            landed = op.landed_state()
        px4_log = Path(sim.artifacts()["px4_log"])

    assert tour["reached"] == len(waypoints) and tour["max_waypoint_error_m"] <= pf.WAYPOINT_TOL_M, tour
    assert tour["commands_sent"] >= 400 and float(np.linalg.norm(post_tour_pos - anchor)) > 1.5
    assert landed == "ON_GROUND" and px4_log.is_file() and px4_log.read_text().strip()
    assert px4_warnings(px4_log) == []
