"""TrainedPolicyController plumbing: uses a small scripted stand-in policy, with no GPU/Newton."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nexus_uav.examples._lib.mixer import Controls  # noqa: E402
from nexus_uav.examples.controllers.policy.controller import TrainedPolicyController  # noqa: E402


def _make_stub_policy(tmp_path):
    """A scripted obs[1,12] -> action[1,4] policy that doubles the first 4 obs, to exercise clamp."""

    class Stub(torch.nn.Module):
        def forward(self, x):
            return x[:, :4] * 2.0

    path = tmp_path / "stub_policy.pt"
    torch.jit.script(Stub()).save(str(path))
    return str(path)


class _FakeState:
    """State-like: body_q = [p, q_xyzw], an xyzw identity, body_qd = [lin, ang]."""

    def __init__(self):
        import warp as wp

        self.body_q = wp.array(np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32), dtype=wp.transform)
        self.body_qd = wp.array(np.zeros((1, 6), dtype=np.float32), dtype=wp.spatial_vector)


def test_act_shape_and_clamp(tmp_path):
    c = TrainedPolicyController(policy_path=_make_stub_policy(tmp_path), goal_w=(0, 0, 1))
    c.connect({})
    obs = np.zeros(12, np.float32)
    obs[0] = 10.0  # stub doubles -> 20 -> must clamp to 1.0
    ctrl = c.act(obs)
    assert isinstance(ctrl, Controls)
    a = np.asarray(ctrl.command)
    assert a.shape == (4,)
    assert a.max() <= 1.0 and a.min() >= -1.0
    assert a[0] == pytest.approx(1.0)


def test_obs_from_state_goal_relative(tmp_path):
    c = TrainedPolicyController(policy_path=_make_stub_policy(tmp_path), goal_w=(0, 0, 2))
    o = c.obs_from_state(_FakeState())
    assert o.shape == (16,)  # complete obs: 12-D kinematic + 4-D prev_action, folded in one place
    # goal (0,0,2) - pos (0,0,1) = (0,0,1); level attitude -> body == world
    np.testing.assert_allclose(o[9:12], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(o[12:16], 0.0, atol=1e-6)  # prev_action zeros at construction


def test_prev_action_folded_into_obs_by_the_obs_function(tmp_path):
    """The obs function folds the last Collective Thrust and Body Rates (CTBR) action into the obs at
    [12:16]. That's the single obs-construction site, obs_from_view / the sensor; act() does *not* reshape
    it in, and act() updates the shared prev_action buffer *in place*. An echo policy returns obs[12:16],
    proving the prev action landed where training places it: the deploy twin of
    observation_from_state(..., prev_action=self._actions).
    """

    class Echo(torch.nn.Module):
        def forward(self, x):
            return x[:, 12:16]

    path = tmp_path / "echo.pt"
    torch.jit.script(Echo()).save(str(path))
    c = TrainedPolicyController(policy_path=str(path), goal_w=(0, 0, 1))
    c.connect({})
    c._prev_action[:] = [0.5, -0.5, 0.25, 0.1]  # in place, the shared buffer
    obs = c.obs_from_state(_FakeState())  # the obs function folds prev_action into [12:16]
    np.testing.assert_allclose(obs[12:16], [0.5, -0.5, 0.25, 0.1], atol=1e-6)
    out = np.asarray(c.act(obs).command)  # Echo returns obs[12:16] -> the prev action
    np.testing.assert_allclose(out, [0.5, -0.5, 0.25, 0.1], atol=1e-6)
    np.testing.assert_allclose(c._prev_action, [0.5, -0.5, 0.25, 0.1], atol=1e-6)  # updated in place


def test_controller_builds_observation_from_state():
    c = TrainedPolicyController(policy_path="unused.pt", goal_w=(0, 0, 2))
    obs = c.obs_from_state(_FakeState())
    assert obs.shape == (16,)  # complete policy obs: kinematic + prev_action
    # level attitude, pos (0,0,1), goal (0,0,2) -> goal_rel_b (0,0,1)
    np.testing.assert_allclose(obs[9:12], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(obs[12:16], 0.0, atol=1e-6)  # default prev_action zeros


def test_exchange_builds_obs_from_the_estimate(tmp_path):
    """The exchange builds the observation from the estimate the loop hands the controller, the last action
    folded in: an echo policy returns obs[12:16], the last action.
    """
    import warp as wp

    from nexus_uav._src.core.schema import PoseTwist

    class Echo(torch.nn.Module):
        def forward(self, x):
            return x[:, 12:16]

    path = tmp_path / "echo.pt"
    torch.jit.script(Echo()).save(str(path))
    c = TrainedPolicyController(policy_path=str(path), goal_w=(0.0, 0.0, 2.0))
    c.connect({})
    c._prev_action[:] = [0.5, -0.5, 0.25, 0.1]
    # The buffer the builder hands the controller: pos (0,0,1), an xyzw identity, at rest.
    c.estimate.buffer = wp.zeros(1, dtype=PoseTwist, device="cpu")
    c.estimate.write([((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))])

    out = c.exchange(t=0.0)
    np.testing.assert_allclose(np.asarray(out.command), [0.5, -0.5, 0.25, 0.1], atol=1e-6)


def test_the_policy_acts_at_its_training_rate_and_holds_its_action_between(tmp_path):
    """The policy acts at its training rate and holds its action between.

    Given the stub policy, which doubles the observation's first four values, and a period of 5 ticks, when the
    controller acts on ten observations whose first value is the tick over 100, then its actions are 0.0 for ticks
    0 to 4 and 0.1 for ticks 5 to 9: the policy ran at ticks 0 and 5 alone.
    """
    ctrl = TrainedPolicyController(policy_path=_make_stub_policy(tmp_path), policy_period=5)
    ctrl.connect({})

    actions = [float(ctrl.act(np.r_[tick / 100.0, np.zeros(11)]).command[0]) for tick in range(10)]

    np.testing.assert_allclose(actions, [0.0] * 5 + [0.1] * 5, atol=1e-6)


@pytest.mark.usefixtures("warp_cpu")
def test_trained_policy_controller_rebinds_across_airframes_and_records_policy_path(tmp_path):
    """Reusing ``TrainedPolicyController`` rebuilds CTBR mixer across airframes, and receipts record ``policy_path``."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav as nx
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator

    run_a_dir = tmp_path / "run_a"
    run_b_dir = tmp_path / "run_b"
    run_a_dir.mkdir()
    run_b_dir.mkdir()
    policy_a = _make_stub_policy(run_a_dir)
    policy_b = _make_stub_policy(run_b_dir)

    ctrl = TrainedPolicyController(policy_path=policy_a, goal_w=(0.0, 0.0, 1.5), policy_dt=0.02)
    orig_setpoint = ctrl.setpoint
    orig_estimate = ctrl.estimate
    orig_controls = ctrl.controls

    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), ctrl],
        device="cpu",
        log=False,
    ) as sim1:
        assert ctrl.setpoint is orig_setpoint and ctrl.estimate is orig_estimate and ctrl.controls is orig_controls
        sim1.start()
        quad_weight = ctrl._ctbr_params.weight
        quad_mixer = ctrl._rotor_mixer
        assert ctrl.policy_period == 5
        sim1.step()
        assert ctrl._tick > 0
        ctrl.policy_period = 99
        ctrl.goal_w[:] = (9.0, 9.0, 9.0)

    with nx.Sim(
        "astro_max_base",
        scene="empty",
        components=[GroundTruthEstimator(), ctrl],
        device="cpu",
        log=False,
    ) as sim2:
        assert ctrl.setpoint is orig_setpoint and ctrl.estimate is orig_estimate and ctrl.controls is orig_controls
        assert ctrl._rotor_mixer is not quad_mixer
        assert ctrl._ctbr_params.weight != pytest.approx(quad_weight, rel=0.1)
        assert ctrl.policy_period == 5
        assert ctrl._tick == 0
        np.testing.assert_allclose(ctrl.goal_w, (0.0, 0.0, 1.5))
        np.testing.assert_allclose(ctrl._prev_action, 0.0)
        sim2.start()
        sim2.step()

    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), TrainedPolicyController(policy_path=policy_a)],
        device="cpu",
        log=False,
    ) as sim_a:
        decl_a = sim_a._orch.settings["declarations"]
    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), TrainedPolicyController(policy_path=policy_b)],
        device="cpu",
        log=False,
    ) as sim_b:
        decl_b = sim_b._orch.settings["declarations"]

    assert decl_a != decl_b
    pol_a = next(d for d in decl_a if d.get("schema") == "python:controller")
    pol_b = next(d for d in decl_b if d.get("schema") == "python:controller")
    assert pol_a["values"]["policy_path"] == policy_a
    assert pol_b["values"]["policy_path"] == policy_b


def test_trained_policy_receipt_reflects_explicit_ctbr_params_and_rejects_partial_mixer(tmp_path):
    """Explicit ``ctbr_params`` fields appear in ``receipt_config()`` and ``TestedConfig``, and mismatched pairs fail."""
    import nexus_uav as nx
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav._src.vehicle.rotors import single_controller_rotors
    from nexus_uav.examples._lib import CtbrParams, build_rotor_mixer_from_model

    policy_path = _make_stub_policy(tmp_path)
    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), TrainedPolicyController(policy_path=policy_path)],
        device="cpu",
        log=False,
    ) as probe:
        model = probe._orch.physics.model
        declared_rotors = single_controller_rotors(probe._orch.physics.vehicle_usd.stage_source(), consumer="test")
        body_q = probe._orch.physics.state0.body_q.numpy()
        mixer = build_rotor_mixer_from_model(model, declared_rotors, body_q)

    params = CtbrParams()
    params.thrust_to_weight = 2.4
    params.weight = 14.0
    params.thrust_sign = -1.0
    params.omega_max = 8.5
    params.rate_gain = 7.0

    # 1) Passing only mixer or only ctbr_params fails loudly at construction.
    with pytest.raises(ValueError, match="both mixer and ctbr_params"):
        TrainedPolicyController(policy_path=policy_path, mixer=mixer)
    with pytest.raises(ValueError, match="both mixer and ctbr_params"):
        TrainedPolicyController(policy_path=policy_path, ctbr_params=params)

    # 2) Passing both reflects explicit CtbrParams values in receipt_config() and TestedConfig declarations.
    ctrl = TrainedPolicyController(policy_path=policy_path, mixer=mixer, ctbr_params=params)
    rc = ctrl.receipt_config()
    assert rc["rate_gain"] == pytest.approx(7.0)
    assert rc["thrust_to_weight"] == pytest.approx(2.4)
    assert rc["omega_max"] == pytest.approx(8.5)

    with nx.Sim(
        "quad",
        scene="empty",
        components=[GroundTruthEstimator(), ctrl],
        device="cpu",
        log=False,
        run_dir=tmp_path / "run_policy_ctbr_receipt",
    ) as sim:
        decls = sim._orch.settings["declarations"]
        pol = next(d for d in decls if d.get("schema") == "python:controller")
        assert pol["values"]["rate_gain"] == pytest.approx(7.0)
        assert pol["values"]["thrust_to_weight"] == pytest.approx(2.4)
        assert pol["values"]["omega_max"] == pytest.approx(8.5)
