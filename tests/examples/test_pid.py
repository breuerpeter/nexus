"""PidController + the shared Proportional Integral Derivative (PID) law, the built-in simple controller.

Covers the controller plumbing, on CPU with no Newton needed, and the load-bearing invariant that the
Warp ``pid_law`` kernel and the NumPy ``pid_action_np`` mirror compute the same action: they
are the single source of truth shared by the eager controller and the differentiable rollout.
"""

import numpy as np
import pytest

from nexus_uav.examples._lib.mixer import Controls
from nexus_uav.examples.controllers.pid import (
    DEFAULT_GAINS,
    NUM_GAINS,
    PidController,
    hover_action,
    pid_action_np,
)


class _FakeState:
    """State-like: body_q = [p, q_xyzw], xyzw with 180°-X = a level Forward Right Down (FRD) body, body_qd = [lin, ang]."""

    def __init__(self, pos=(0.0, 0.0, 1.0)):
        import warp as wp

        bq = np.array([[*pos, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        self.body_q = wp.array(bq, dtype=wp.transform)
        self.body_qd = wp.array(np.zeros((1, 6), dtype=np.float32), dtype=wp.spatial_vector)


def test_act_shape_and_hover_bias():
    c = PidController(goal_w=(0, 0, 1), thrust_to_weight=1.9)
    # at the goal, level, at rest -> action is pure hover bias on thrust, zero moments
    obs = np.zeros(12, np.float32)
    obs[6:9] = [0, 0, 1]  # level gravity for an FRD body: gravity along +body-z, which points down
    ctrl = c.act(obs)
    assert isinstance(ctrl, Controls)
    a = np.asarray(ctrl.command)
    assert a.shape == (4,)
    assert a[0] == pytest.approx(hover_action(1.9), abs=1e-6)
    np.testing.assert_allclose(a[1:], 0.0, atol=1e-6)


def test_altitude_error_increases_thrust():
    c = PidController(goal_w=(0, 0, 2), thrust_to_weight=1.9)
    # FRD body, below the goal: level gravity is +body-z, and a goal 1 m up is along −body-z → thrust > hover
    obs = np.zeros(12, np.float32)
    obs[6:9] = [0, 0, 1]
    obs[9:12] = [0, 0, -1.0]  # goal 1 m up, −body-z for the FRD body
    a = np.asarray(c.act(obs).command)
    assert a[0] > hover_action(1.9)


@pytest.mark.usefixtures("warp_cpu")
def test_exchange_reads_observation_or_provider():
    import warp as wp

    c = PidController(goal_w=(0, 0, 1), thrust_to_weight=1.9)
    with pytest.raises(RuntimeError):
        c.exchange(None, None)  # no observation, no provider
    c.bind_state_provider(lambda: ((0, 0, 1), (0, 0, 0, 1), (0, 0, 0), (0, 0, 0)))
    assert np.asarray(c.exchange(None, None).command).shape == (4,)
    # and via the signal observation, which the WarpObservationSensor writes: the buffer the loop hands it
    obs = np.zeros(12, np.float32)
    obs[6:9] = [0, 0, 1]  # FRD level gravity
    c.observation.buffer = wp.array(obs, dtype=wp.float32)
    assert c.exchange(None, None).command.numpy().shape == (4,)


def test_act_from_state_matches_obs():
    c = PidController(goal_w=(0, 0, 2), thrust_to_weight=1.9)
    a = np.asarray(c.act_from_state(_FakeState(pos=(0, 0, 1))).command)
    assert a.shape == (4,) and a[0] > hover_action(1.9)  # 1 m below goal -> climb


def test_default_gains_shape():
    assert DEFAULT_GAINS.shape == (NUM_GAINS,)


@pytest.mark.usefixtures("warp_cpu")
def test_law_warp_matches_numpy():
    """The Warp kernel and the NumPy mirror *must* agree: single source of truth."""
    wp = pytest.importorskip("warp")
    from nexus_uav.examples.controllers.pid import pid_law

    rng = np.random.default_rng(0)
    hover = hover_action(1.9)
    for _ in range(20):
        obs = rng.standard_normal(12).astype(np.float32)
        gains = np.abs(rng.standard_normal(NUM_GAINS)).astype(np.float32)
        ref = pid_action_np(obs, gains, hover)
        obs_wp = wp.array(obs, dtype=float)
        g_wp = wp.array(gains, dtype=float)
        out = wp.zeros(4, dtype=float)
        wp.launch(pid_law, dim=1, inputs=(obs_wp, g_wp, hover), outputs=(out,))
        np.testing.assert_allclose(out.numpy(), ref, rtol=1e-5, atol=1e-6)


@pytest.mark.usefixtures("warp_cpu")
def test_pid_controller_rebinds_across_runs_and_records_gains_in_tested_config():
    """Reusing one ``PidController`` re-applies hover pre-spin, switches airframes cleanly, and records gains."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav as nx
    from nexus_uav._src.guidance import MissionGuidance
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav._src.vehicle.rotors import single_controller_rotors, vehicle_rotors
    from nexus_uav.examples._lib.observation import WarpObservationSensor

    ctrl = PidController(goal_w=(0.0, 0.0, 1.5), pre_spin_hover=True)
    orig_setpoint = ctrl.setpoint
    orig_observation = ctrl.observation

    # Run 1: quad with WarpObservationSensor holding ctrl.setpoint before Sim calls bind() (matches pid/flight.py).
    obs1 = WarpObservationSensor(goal_w=(0.0, 0.0, 1.5), setpoint=ctrl.setpoint)
    guidance1 = MissionGuidance(reached_m=0.3, final_hold_s=0.0)
    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), guidance1, obs1, ctrl],
        device="cpu",
        log=False,
    ) as sim1:
        assert ctrl.setpoint is orig_setpoint
        assert ctrl.observation is orig_observation
        assert obs1._setpoint is ctrl.setpoint
        guidance1.set_mission([(1.0, 0.0, 1.5)])
        sim1.start()
        assert obs1._setpoint.buffer is not None
        quad_weight = ctrl.weight
        quad_twr = ctrl.thrust_to_weight
        quad_mixer = ctrl._rotor_mixer
        quad_controls = ctrl.controls
        rotors1 = single_controller_rotors(sim1._orch.physics.vehicle_usd.stage_source(), consumer="test")
        dofs1 = vehicle_rotors(sim1._orch.physics.model, [r.joint for r in rotors1])[0][0]
        assert float(np.abs(sim1._orch.physics.state0.joint_qd.numpy()[dofs1]).min()) > 10.0
        ctrl.goal_w[:] = (9.0, 9.0, 9.0)
        sim1.step()

    # Run 2: same controller reused on quad still re-applies hover pre-spin, resets goal_w, and keeps Signal identity.
    obs2 = WarpObservationSensor(goal_w=(0.0, 0.0, 1.5), setpoint=ctrl.setpoint)
    with nx.Sim(
        "quad",
        scene="empty",
        components=[obs2, ctrl],
        device="cpu",
        log=False,
    ) as sim2:
        assert ctrl.setpoint is orig_setpoint
        assert ctrl.observation is orig_observation
        assert ctrl.controls is quad_controls
        sim2.start()
        assert obs2._setpoint.buffer is not None
        np.testing.assert_allclose(ctrl.goal_w, (0.0, 0.0, 1.5))
        rotors2 = single_controller_rotors(sim2._orch.physics.vehicle_usd.stage_source(), consumer="test")
        dofs2 = vehicle_rotors(sim2._orch.physics.model, [r.joint for r in rotors2])[0][0]
        assert float(np.abs(sim2._orch.physics.state0.joint_qd.numpy()[dofs2]).min()) > 10.0
        sim2.step()

    # Run 3: same controller reused on astro_max_base rebuilds mixer, weight, T/W, and pre-spin while keeping Signals.
    obs3 = WarpObservationSensor(goal_w=(0.0, 0.0, 1.5), setpoint=ctrl.setpoint)
    with nx.Sim(
        "astro_max_base",
        scene="empty",
        components=[obs3, ctrl],
        device="cpu",
        log=False,
    ) as sim3:
        assert ctrl.setpoint is orig_setpoint
        assert ctrl.observation is orig_observation
        sim3.start()
        assert obs3._setpoint.buffer is not None
        assert ctrl._rotor_mixer is not quad_mixer
        assert ctrl.weight != pytest.approx(quad_weight, rel=0.1)
        assert ctrl.thrust_to_weight != pytest.approx(quad_twr, rel=0.05)
        rotors3 = single_controller_rotors(sim3._orch.physics.vehicle_usd.stage_source(), consumer="test")
        dofs3 = vehicle_rotors(sim3._orch.physics.model, [r.joint for r in rotors3])[0][0]
        assert float(np.abs(sim3._orch.physics.state0.joint_qd.numpy()[dofs3]).min()) > 10.0
        sim3.step()

    # TestedConfig distinguishes two runs differing only in PID gains.
    ctrl_a = PidController(gains=DEFAULT_GAINS)
    ctrl_b = PidController(gains=DEFAULT_GAINS * 1.25)
    with nx.Sim("quad", scene="empty", components=[WarpObservationSensor(), ctrl_a], device="cpu", log=False) as sim_a:
        decl_a = sim_a._orch.settings["declarations"]
    with nx.Sim("quad", scene="empty", components=[WarpObservationSensor(), ctrl_b], device="cpu", log=False) as sim_b:
        decl_b = sim_b._orch.settings["declarations"]

    assert decl_a != decl_b
    pid_a = next(d for d in decl_a if d.get("schema") == "python:controller")
    pid_b = next(d for d in decl_b if d.get("schema") == "python:controller")
    assert pid_a["values"]["gains"] != pid_b["values"]["gains"]
    assert pid_a["values"]["moment_scale"] == pytest.approx(0.01)


@pytest.mark.usefixtures("warp_cpu")
def test_sampling_mpc_controller_rebinds_across_runs_and_records_receipt_config(tmp_path):
    """Reusing one ``SamplingMPCController`` rebuilds its planner model and pre-spin, and receipts record settings."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav as nx
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav._src.vehicle.rotors import single_controller_rotors, vehicle_rotors
    from nexus_uav.examples.controllers.sampling_mpc.controller import SamplingMPCController
    from tests.vehicle import quad

    ctrl = SamplingMPCController(num_rollouts=2, control_points=2, point_step=2, optim_steps=1, pre_spin_hover=True)
    orig_setpoint = ctrl.setpoint
    orig_estimate = ctrl.estimate
    q1 = str(quad.author(tmp_path / "mpc_q1.usda"))
    q2 = str(quad.author(tmp_path / "mpc_q2.usda", odd_ct=2 * quad.LIFT_CT))

    with nx.Sim(q1, scene="empty", components=[GroundTruthEstimator(), ctrl], device="cpu", log=False) as sim1:
        assert ctrl.setpoint is orig_setpoint and ctrl.estimate is orig_estimate
        sim1.start()
        model1 = ctrl.model
        hover1 = ctrl.hover.copy()
        controls1 = ctrl.controls
        ctrl._k = 3
        ctrl._step = 9
        rotors1 = single_controller_rotors(sim1._orch.physics.vehicle_usd.stage_source(), consumer="test")
        dofs1 = vehicle_rotors(sim1._orch.physics.model, [r.joint for r in rotors1])[0][0]
        assert float(np.abs(sim1._orch.physics.state0.joint_qd.numpy()[dofs1]).min()) > 10.0

    with nx.Sim(q2, scene="empty", components=[GroundTruthEstimator(), ctrl], device="cpu", log=False) as sim2:
        assert ctrl.setpoint is orig_setpoint and ctrl.estimate is orig_estimate and ctrl.controls is controls1
        assert ctrl.model is not model1
        assert not np.allclose(ctrl.hover, hover1)
        assert ctrl._k == 0 and ctrl._step == 0
        sim2.start()
        rotors2 = single_controller_rotors(sim2._orch.physics.vehicle_usd.stage_source(), consumer="test")
        dofs2 = vehicle_rotors(sim2._orch.physics.model, [r.joint for r in rotors2])[0][0]
        assert float(np.abs(sim2._orch.physics.state0.joint_qd.numpy()[dofs2]).min()) > 10.0

    ctrl_a = SamplingMPCController(num_rollouts=2, control_points=2, point_step=2, optim_steps=1)
    ctrl_b = SamplingMPCController(num_rollouts=2, control_points=3, point_step=2, optim_steps=2)
    with nx.Sim(q1, scene="empty", components=[GroundTruthEstimator(), ctrl_a], device="cpu", log=False) as sim_a:
        decl_a = sim_a._orch.settings["declarations"]
    with nx.Sim(q1, scene="empty", components=[GroundTruthEstimator(), ctrl_b], device="cpu", log=False) as sim_b:
        decl_b = sim_b._orch.settings["declarations"]
    assert decl_a != decl_b
    mpc_a = next(d for d in decl_a if d.get("schema") == "python:controller")
    mpc_b = next(d for d in decl_b if d.get("schema") == "python:controller")
    assert mpc_a["values"]["horizon"] == 4
    assert mpc_b["values"]["horizon"] == 6
    assert mpc_a["values"]["optim_steps"] == 1
    assert mpc_b["values"]["optim_steps"] == 2


@pytest.mark.usefixtures("warp_cpu")
def test_preset_synthesized_pid_controller_binds_and_custom_from_usd_binds_once(tmp_path, monkeypatch):
    """Preset controllers synthesized through ``Component.from_usd`` run ``bind(ctx)`` exactly once."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import warp as wp

    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.core.signals import Signal
    from nexus_uav.examples._lib.observation import WarpObservationSensor

    proj = tmp_path / "preset_pid_proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  pid_demo:\n"
        "    controllers:\n"
        "      - name: pid_ctrl\n"
        "        kwargs:\n"
        "          moment_scale: 0.05\n"
        "  custom_once:\n"
        "    controllers: [once_ctrl]\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)

    # 1) PidController registered in Registry and launched by preset binds its mixer and steps cleanly.
    with nx.Sim(
        "quad",
        scene="empty",
        preset="pid_demo",
        registry=Registry({"pid_ctrl": PidController}),
        components=[WarpObservationSensor()],
        device="cpu",
        log=False,
    ) as sim:
        pid = sim._orch.controllers[0]
        assert isinstance(pid, PidController)
        assert pid._rotor_mixer is not None
        assert pid.moment_scale == pytest.approx(0.05)
        sim.start()
        sim.step()

    # 2) A controller overriding from_usd and calling bind(ctx) itself still binds exactly once.
    bind_calls = 0

    class _BindOnceController(Component):
        role = "controller"
        name = "once_ctrl"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            inst = cls()
            inst.bind(ctx)
            return inst

        def bind(self, ctx) -> None:
            nonlocal bind_calls
            del ctx
            bind_calls += 1

        def stages(self) -> list[Stage]:
            return [
                Stage(
                    "act",
                    "host",
                    lambda _t: self.controls.write(np.zeros((1, 4), dtype=np.float32)),
                    writes=(self.controls,),
                )
            ]

    with nx.Sim(
        "quad",
        scene="empty",
        preset="custom_once",
        registry=Registry({"once_ctrl": _BindOnceController}),
        device="cpu",
        log=False,
    ) as sim2:
        sim2.start()
    assert bind_calls == 1


def test_pid_explicit_mixer_derives_thrust_to_weight_and_rejects_missing_weight(tmp_path):
    """``PidController(mixer=..., weight=...)`` derives ``thrust_to_weight`` and rejects zero weight with a mixer."""
    import nexus_uav as nx
    from nexus_uav._src.vehicle.rotors import single_controller_rotors
    from nexus_uav.examples._lib import build_rotor_mixer_from_model
    from nexus_uav.examples._lib.observation import WarpObservationSensor
    from nexus_uav.examples.controllers.pid import PidController

    # Build a real RotorMixer from the bundled quad plant.
    with nx.Sim(
        "quad",
        scene="empty",
        components=[PidController()],
        device="cpu",
        log=False,
    ) as probe:
        model = probe._orch.physics.model
        declared_rotors = single_controller_rotors(probe._orch.physics.vehicle_usd.stage_source(), consumer="test")
        body_q = probe._orch.physics.state0.body_q.numpy()
        mixer = build_rotor_mixer_from_model(model, declared_rotors, body_q)
        mass = float(np.sum(model.body_mass.numpy()))

    # 1) Explicit mixer without positive weight fails loudly at construction.
    with pytest.raises(ValueError, match="positive weight"):
        PidController(mixer=mixer)

    # 2) Explicit mixer + positive weight derives thrust_to_weight cleanly and connects/steps through Sim.
    ctrl = PidController(mixer=mixer, weight=mass * 9.81)
    assert ctrl.thrust_to_weight == pytest.approx(mixer.thrust_to_weight(mass))
    obs = WarpObservationSensor(setpoint=ctrl.setpoint)
    with nx.Sim(
        "quad",
        scene="empty",
        components=[obs, ctrl],
        device="cpu",
        log=False,
        run_dir=tmp_path / "run_pid_explicit_mixer",
    ) as sim:
        sim.start()
        sim.step()
        assert ctrl.thrust_to_weight == pytest.approx(mixer.thrust_to_weight(mass))


def test_sampling_mpc_honors_motor_tau_override_and_rejects_partial_plant(tmp_path):
    """``SamplingMPCController`` honors explicit ``motor_tau`` across ``bind()`` and rejects partial plant args."""
    import nexus_uav as nx
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav.examples._lib import motor_alpha
    from nexus_uav.examples.controllers.sampling_mpc.controller import SamplingMPCController

    # 1) Partial structural plant parameters fail loudly at construction.
    with pytest.raises(ValueError, match="partial explicit plant parameters"):
        SamplingMPCController(mass=2.0)

    # 2) Explicit motor_tau and rotor_inertia overrides survive bind(ctx) and appear in receipt_config().
    ctrl = SamplingMPCController(
        num_rollouts=2,
        control_points=2,
        point_step=2,
        plan_dt=0.01,
        optim_steps=1,
        motor_tau=0.1,
        rotor_inertia=5.0e-5,
    )
    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), ctrl],
        device="cpu",
        log=False,
        run_dir=tmp_path / "run_sampling_override",
    ):
        assert ctrl.motor_alpha == pytest.approx(motor_alpha(0.1, 0.01))
        assert ctrl.rotor_inertia == pytest.approx(5.0e-5)
        cfg = ctrl.receipt_config()
        assert cfg["motor_tau"] == pytest.approx(0.1)
        assert cfg["rotor_inertia"] == pytest.approx(5.0e-5)
