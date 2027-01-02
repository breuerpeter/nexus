"""TrainedPolicyController: the trained-policy controller.

Loads a policy exported by `nexus-rl`, Isaac Lab on the Newton backend, and runs it
*in place of external PX4*, closing the loop from training on Isaac Lab on Newton to
deployment on core. A trained policy is a **state-feedback** controller: it consumes the vehicle's
kinematics as a 12-D observation, not the MAVLink Hardware in the Loop (HIL) sensor bundle. It
builds that observation itself from the estimate, the base body's pose and twist an estimator writes,
with no observation sensor, using the single train↔deploy obs source
``nexus_uav.examples._lib.observation``.

The exported policy maps ``obs[16] -> action[4]`` = ``[thrust, ωx_cmd, ωy_cmd, ωz_cmd]``, the
Isaac-Lab quadcopter **Collective Thrust and Body Rate (CTBR)** action of collective thrust plus
body-rate setpoints, not raw moments. The observation is the 12-D kinematic obs optionally plus the
policy's last action, the per-rotor convergence fix. Whether a policy expects the augmented 16-D
form or the legacy 12-D form is a property **of the policy**, its input width, so the controller
**infers it from the loaded policy**; there is no deploy obs flag, because deploy conforms to the
trained policy.

The controller is **airframe-aware**, as a real flight controller is: its CTBR **mixer**,
:class:`~nexus_uav.examples._lib.mixer.CtbrMixer`, an inner rate loop → ``B⁻¹`` allocation,
turns the policy's CTBR action into the ``nr`` per-rotor commands ``Controls.command`` carries, which
the rotor chain then flies. The policy acts at its training rate, every ``policy_period`` ticks, and holds
its action between, while the rate loop and mixer run every tick, as in training. The mixer
is the same ``ctbr_to_cmd_batched`` op the training env launches with ``dim = N``, the byte-shared
train↔deploy parity surface. The rate loop needs only the body-frame rate ``ω_b``, which is exactly
``obs[3:6]``, which equals ``Rᵀ·ω_w``, so the controller needs no extra state plumbing.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Role, Stage
from nexus_uav._src.core.schema import PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav.examples._lib.mixer import Controls
from nexus_uav.examples._lib.observation import ACTION_DIM, build_observation


class TrainedPolicyController(Component):
    """Run an exported TorchScript RL policy as a Controller.

    Args:
        policy_path: path to the exported TorchScript ``policy.pt``.
        goal_w: target world position [m], the hover/move-to-position goal.
        action_clip: clamp applied to policy outputs; Isaac Lab clamps actions to [-1, 1].
        device: torch device for inference; ``"cpu"`` keeps the host stage on the CPU.
        mixer: the airframe :class:`~nexus_uav.examples._lib.mixer.RotorMixer`, ``B⁻¹`` plus the thrust
            map. With it the controller emits ``nr`` per-rotor commands; ``None`` emits the raw CTBR action,
            the legacy form.
        ctbr_params: the :class:`~nexus_uav.examples._lib.mixer.CtbrParams` for the inner rate loop, required iff
            ``mixer``. Must match the training env's CTBR params diluted to the deploy step: T/W and rate gain.
        body_index: the articulation body :meth:`obs_from_state` reads; 0 = base. In the loop the
            observation comes from the estimate, the base body's pose and twist.
        policy_period: the control ticks per inference, the policy's training step over the tick: the policy
            runs every ``policy_period`` ticks and holds its action between, and the mixer runs every tick.
    """

    role: ClassVar[Role] = "controller"

    def __init__(
        self,
        *,
        policy_path: str,
        goal_w=(0.0, 0.0, 1.0),
        action_clip: float = 1.0,
        device: str = "cpu",
        mixer=None,
        ctbr_params=None,
        body_index: int | None = None,
        policy_period: int = 1,
        policy_dt: float | None = None,
        thrust_to_weight: float = 1.9,
        omega_max: float = 6.0,
        rate_gain: float = 3.0,
        thrust_sign: float = -1.0,
    ):
        self.policy_path = str(policy_path)
        self._init_goal_w = np.array(goal_w, dtype=np.float64)
        self._init_policy_period = int(policy_period)
        if (mixer is None) != (ctbr_params is None):
            raise ValueError(
                "TrainedPolicyController requires both mixer and ctbr_params together; "
                "pass both or omit both to bind them from USD"
            )
        self._init_mixer = mixer
        self._init_ctbr_params = ctbr_params
        # The goal the goal-relative observation reads, an owned, mutable buffer: `np.array`, not asarray.
        # In the loop each exchange copies it from the setpoint, which a guidance writes, `goal_w` until
        # one does.
        self.goal_w = self._init_goal_w.copy()
        self.setpoint = Signal("setpoint", wp.vec3, shape=(1,), default=[tuple(self._init_goal_w)])
        # The vehicle's estimate, the base body's pose and twist an estimator writes: the observation's source.
        self.estimate = Signal("estimate", PoseTwist, shape=(1,))
        self.action_clip = float(action_clip)
        self.device = device
        self._explicit_body_index = body_index
        self.body_index = 0 if body_index is None else int(body_index)
        self.policy_period = self._init_policy_period
        self._policy_dt = None if policy_dt is None else float(policy_dt)
        self._thrust_to_weight = float(thrust_to_weight)
        self._omega_max = float(omega_max)
        self._rate_gain = float(rate_gain)
        self._thrust_sign = float(thrust_sign)
        self._tick = 0  # the ticks since connect: the policy runs on every period-th tick
        # The airframe CTBR mixer, rate loop + B⁻¹ → per-rotor command, built on connect from the supplied
        # RotorMixer + CtbrParams (or bound from the vehicle plant in bind()). None ⇒ emit the raw CTBR action.
        self._rotor_mixer = mixer
        self._ctbr_params = ctbr_params
        self._mixer = None
        # The trained policy's obs is the 12-D kinematic obs + its own last action, POLICY_OBS_DIM wide,
        # the per-rotor convergence fix: the rotor speed lags the command and no observation carries it.
        # The controller owns the action history, the single augmentation site: obs_from_state folds
        # self._prev_action into the kinematic obs and act() stores the new action, assembled in one
        # place, the obs function, exactly as in training. Updated in place each act().
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._policy = None
        self._torch = None
        # The controls this controller writes: one command per rotor through the airframe mixer, else the raw
        # CTBR action, the width the stage declares.
        width = int(mixer.nr) if mixer is not None else ACTION_DIM
        self.controls = Signal("controls", wp.float32, shape=(1, width))
        self._cmd = np.zeros((1, width), dtype=np.float32)

    def _reset_controls(self, width: int) -> None:
        if self.controls is not None and self.controls.shape == (1, width):
            self.controls.buffer = None
            self.controls.writers = ()
        else:
            self.controls = Signal("controls", wp.float32, shape=(1, width))
        self._cmd = np.zeros((1, width), dtype=np.float32)

    def bind(self, ctx) -> None:
        """Bind the airframe CTBR mixer, inertia parameters, and inference period from the build context."""
        from nexus_uav._src.core import logger
        from nexus_uav._src.vehicle.rotors import single_controller_rotors
        from nexus_uav.examples._lib import CtbrParams, build_rotor_mixer_from_model

        self.goal_w[:] = self._init_goal_w
        # Preserve Signal object identities for any caller holding references before bind().
        self.setpoint.buffer = None
        self.setpoint.writers = ()
        self.estimate.buffer = None
        self.estimate.writers = ()
        self._prev_action[:] = 0.0
        self._tick = 0
        self._mixer = None
        if self._explicit_body_index is None:
            self.body_index = int(ctx.physics.base_index) if ctx.physics is not None else 0
        else:
            self.body_index = int(self._explicit_body_index)
        if self._policy_dt is not None and ctx.dt > 0:
            self.policy_period = max(1, round(self._policy_dt / ctx.dt))
        else:
            self.policy_period = self._init_policy_period

        if self._init_mixer is not None:
            self._rotor_mixer = self._init_mixer
            self._ctbr_params = self._init_ctbr_params
            self._reset_controls(int(self._init_mixer.nr))
            return

        if ctx.model is None or ctx.stage is None:
            self._rotor_mixer = None
            self._ctbr_params = self._init_ctbr_params
            self._reset_controls(ACTION_DIM)
            return

        declared_rotors = single_controller_rotors(ctx.stage, consumer="TrainedPolicyController")
        robot_mass = float(np.sum(ctx.model.body_mass.numpy()))
        base_idx = ctx.physics.base_index if ctx.physics is not None else self.body_index
        base_inertia = np.asarray(ctx.model.body_inertia.numpy()[base_idx]).reshape(3, 3)
        inertia_diag = (float(base_inertia[0, 0]), float(base_inertia[1, 1]), float(base_inertia[2, 2]))
        logger.info(
            f"policy-loop: robot_mass={robot_mass:.4f} kg, inertia_diag={inertia_diag}, goal={tuple(self.goal_w)}"
        )
        body_q = ctx.physics.state0.body_q.numpy() if ctx.physics is not None else ctx.model.state().body_q.numpy()
        self._rotor_mixer = build_rotor_mixer_from_model(ctx.model, declared_rotors, body_q)
        ctbr_params = CtbrParams()
        ctbr_params.thrust_to_weight = self._thrust_to_weight
        ctbr_params.weight = float(robot_mass) * 9.81
        ctbr_params.thrust_sign = self._thrust_sign
        ctbr_params.omega_max = self._omega_max
        ctbr_params.rate_gain = self._rate_gain
        ctbr_params.inertia = wp.vec3(*inertia_diag)
        ctbr_params.gyro_ff = 0.0
        self._ctbr_params = ctbr_params
        self._reset_controls(int(self._rotor_mixer.nr))

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive policy controller settings for ``TestedConfig`` receipts."""
        params = self._ctbr_params
        cfg: dict[str, Any] = {
            "policy_path": self.policy_path,
            "goal_w": [float(x) for x in self._init_goal_w.reshape(-1)],
            "action_clip": float(self.action_clip),
            "device": str(self.device),
            "policy_period": int(self.policy_period),
            "thrust_to_weight": float(params.thrust_to_weight) if params is not None else float(self._thrust_to_weight),
            "omega_max": float(params.omega_max) if params is not None else float(self._omega_max),
            "rate_gain": float(params.rate_gain) if params is not None else float(self._rate_gain),
            "thrust_sign": float(params.thrust_sign) if params is not None else float(self._thrust_sign),
        }
        if self._policy_dt is not None:
            cfg["policy_dt"] = float(self._policy_dt)
        if self._explicit_body_index is not None:
            cfg["body_index"] = int(self._explicit_body_index)
        return cfg

    # -- lifecycle ---------------------------------------------------------------
    def connect(self, links) -> None:
        import torch  # lazy: keep obs/actuator import-light and CPU-testable

        self._torch = torch
        self._policy = torch.jit.load(self.policy_path, map_location=self.device)
        self._policy.eval()
        self._prev_action[:] = 0.0  # fresh action history per rollout, in place: the sensor shares it
        self._tick = 0
        if self._rotor_mixer is not None and self._mixer is None:
            from nexus_uav.examples._lib import CtbrMixer

            self._mixer = CtbrMixer(self._rotor_mixer, self._ctbr_params)

    def close(self) -> None:
        self._policy = None
        self._mixer = None

    def stages(self):
        """The ``exchange`` host stage: inference runs on the host between replays, over the
        estimate and toward the setpoint the exchange reads, and writes the controls.
        """
        return [
            Stage("exchange", "host", self._exchange, reads=(self.setpoint, self.estimate), writes=(self.controls,))
        ]

    def _exchange(self, tick) -> bool:
        self._cmd[0, :] = np.asarray(self.exchange(tick.t, tick.timeout).command, dtype=np.float32).reshape(-1)
        self.controls.write(self._cmd)
        return True

    # -- inference ---------------------------------------------------------------
    def act(self, obs: np.ndarray) -> Controls:
        """Run the policy on the **complete** observation -> ``Controls`` carrying ``action[4]``.

        The obs function, :meth:`obs_from_state`, builds the observation whole and folds in this
        controller's last action; the controller doesn't reshape or augment it. The policy runs on every
        ``policy_period``-th call and its action holds between; after inference the new action lands **in
        place** in ``_prev_action``, so the next inference's observation carries it, the deploy twin of the
        training env's ``observation_from_state(..., prev_action=self._actions)``.
        """
        if self._policy is None:
            raise RuntimeError("TrainedPolicyController.connect must be called before act().")
        net_obs = np.asarray(obs, dtype=np.float32).reshape(-1)  # the complete obs the obs function built
        omega_b = net_obs[3:6]  # body-frame angular velocity, = Rᵀ·ω_w: the rate loop's only state input
        if self._tick % self.policy_period == 0:
            with self._torch.no_grad():
                action = self._policy(self._torch.from_numpy(net_obs.reshape(1, -1)).to(self.device))
            action = np.clip(action.cpu().numpy().reshape(ACTION_DIM), -self.action_clip, self.action_clip)
            self._prev_action[:] = action.astype(np.float32)  # in place -> the next inference's obs reads it
        self._tick += 1
        action = self._prev_action.copy()  # the held action
        if self._mixer is None:
            return Controls(command=action.astype(np.float32))  # raw CTBR action, for a legacy / raw-action consumer
        # The airframe CTBR mixer: action + body rate → nr per-rotor commands, the deploy half of the
        # byte-shared train↔deploy mixer. Host path, because the policy runs in a host stage on the CPU, so read back numpy.
        cmd = self._mixer.cmd(action, omega_b)
        return Controls(command=cmd.numpy().reshape(-1).astype(np.float32))

    def obs_from_state(self, state, goal_w=None) -> np.ndarray:
        """Build the complete observation from the live ground-truth ``newton.State``: the kinematic obs
        with this controller's last action folded in, the single train↔deploy obs function.
        """
        i = self.body_index
        goal = self.goal_w if goal_w is None else np.asarray(goal_w, dtype=np.float64)
        bq = state.body_q.numpy()[i]  # [px,py,pz, qx,qy,qz,qw], xyzw order, world frame
        bqd = state.body_qd.numpy()[i]  # [lin(0:3), ang(3:6)], world frame, at the Center of Mass (COM)
        return build_observation(
            pos_w=bq[0:3],
            quat_xyzw=bq[3:7],
            lin_vel_w=bqd[0:3],
            ang_vel_w=bqd[3:6],
            goal_w=goal,
            prev_action=self._prev_action,
        )

    def act_from_state(self, state, goal_w=None) -> Controls:
        """Primary entry: ground-truth state -> observation -> policy -> Controls."""
        return self.act(self.obs_from_state(state, goal_w))

    # -- Controller Protocol conformance ----------------------------------------
    def exchange(self, t, timeout=None) -> Controls | None:
        """Protocol-conforming step: flies through ``Loop.run()`` exactly as PX4 does.

        Builds the complete observation from the estimate, the base body's pose and twist an estimator
        writes, through :func:`~nexus_uav.examples._lib.observation.build_observation`, the single
        train↔deploy obs source, last action folded in. In the loop, the goal is the setpoint's: the
        exchange copies it to the host first.
        """
        if self.setpoint.buffer is not None:  # wired by the loop: fly to the goal the guidance writes
            self.goal_w[:] = self.setpoint.read()
        est = self.estimate.read()  # world frame
        obs = build_observation(
            pos_w=np.asarray(est.position),
            quat_xyzw=np.asarray(est.orientation),
            lin_vel_w=np.asarray(est.linear_velocity),
            ang_vel_w=np.asarray(est.angular_velocity),
            goal_w=self.goal_w,
            prev_action=self._prev_action,
        )
        return self.act(obs)
