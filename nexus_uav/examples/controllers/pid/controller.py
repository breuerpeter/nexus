"""PidController: the **built-in simple controller**, a fully deterministic
Proportional Integral Derivative (PID) flown *in place of external PX4*.

Two roles, one control law, ``law.pid_action_np`` and ``law.pid_law``:

1. **Determinism authority.** A deterministic controller over the bit-exact
   Newton CPU physics is what closes the bit-reproducibility gap left open with real PX4,
   whose multi-threaded work-queue interleaving isn't the same bit for bit. Flown through the unchanged
   :class:`~nexus_uav._src.core.loop.Loop` it gives a CI determinism gate that does
   not wait on PX4.

2. **The design-optimization controller.** Its gains are the differentiable design parameters the
   design-optimization example tunes: the *same* law, in Warp.

It's a state-feedback controller, as :class:`TrainedPolicyController` is: it reads the 12-D observation the
:class:`~nexus_uav.examples._lib.observation.WarpObservationSensor` writes to the signal ``observation``. The
control law emits a
direct-moment action ``[thrust, m_x, m_y, m_z]``; the controller's **moment mixer**, ``B⁻¹`` allocation
with no rate loop, :class:`~nexus_uav.examples._lib.mixer.MomentMixer`, then turns it into the ``nr``
per-rotor commands the rotors' command element consumes. So PID, policy, and PX4 all fly through the same
loop tick, all emitting
``Controls.command`` = per-rotor commands; only where the control law runs differs.

The mixer is optional: the differentiable design-optimization rollout configures the controller with no
mixer and consumes the raw moment action, ``act_wp``, directly, composing the shared mixer + motor-model
kernels on its own tape, so the gains stay the differentiable leaf.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Role, Stage
from nexus_uav._src.core.signals import Signal
from nexus_uav.examples._lib.mixer import Controls
from nexus_uav.examples._lib.observation import OBS_DIM

from .law import DEFAULT_GAINS, hover_action, pid_action_np


class PidController(Component):
    """Deterministic PID controller, built-in.

    Args:
        gains: the PID gain vector, see ``law.GAIN_NAMES``; defaults to ``law.DEFAULT_GAINS``.
        goal_w: target world position [m], the waypoint to fly to from hover.
        thrust_to_weight: the action scale, the plant's true T/W, derived from the Universal Scene
            Description (USD) via ``RotorMixer.thrust_to_weight``. Sets the hover thrust bias so
            ``action[0]`` holds altitude at the gravity-balancing thrust. Must match the paired actuator +
            the mixer.
        mixer: the airframe :class:`~nexus_uav.examples._lib.mixer.RotorMixer`, ``B⁻¹`` + thrust map.
            When given, the deploy path, the controller emits ``nr`` per-rotor commands; when ``None``, the
            differentiable design-opt rollout, it emits the raw moment action and the caller mixes.
        weight: vehicle weight ``m·g`` [N] for the moment mixer's collective scale; required iff ``mixer``.
        moment_scale: N·m per unit moment action; must match the design-opt and deploy convention.
        body_index: articulation body whose state drives the observation; 0 = base.
    """

    role: ClassVar[Role] = "controller"

    def __init__(
        self,
        *,
        gains=DEFAULT_GAINS,
        goal_w=(0.0, 0.0, 1.0),
        thrust_to_weight: float | None = None,
        mixer=None,
        weight: float = 0.0,
        moment_scale: float = 0.01,
        body_index: int | None = None,
        pre_spin_hover: bool = True,
    ):
        self.gains = np.asarray(gains, dtype=np.float32)
        self._init_goal_w = np.array(goal_w, dtype=np.float64)
        self._init_mixer = mixer
        self._init_weight = float(weight)
        if self._init_weight < 0.0:
            raise ValueError(f"PidController weight must be non-negative, got {self._init_weight!r}")
        if mixer is not None:
            if self._init_weight <= 0.0:
                raise ValueError(
                    "PidController requires a positive weight when an explicit mixer is supplied; "
                    "pass weight=mass * 9.81 or omit mixer to bind both from USD"
                )
            resolved_t2w = (
                float(thrust_to_weight)
                if thrust_to_weight is not None
                else float(mixer.thrust_to_weight(self._init_weight / 9.81))
            )
            self._init_thrust_to_weight: float | None = resolved_t2w
        else:
            self._init_thrust_to_weight = None if thrust_to_weight is None else float(thrust_to_weight)
        # Owned goal on the host: obs_from_state and the exchange fallback read it.
        self.goal_w = self._init_goal_w.copy()
        # The goal the loop flies to: the setpoint a guidance writes, `goal_w` until one does. The
        # observation sensor's kernel reads it, since the observation is still a sensor of its own.
        self.setpoint = Signal("setpoint", wp.vec3, shape=(1,), default=[tuple(self._init_goal_w)])
        # The 12-D observation the law reads, which the observation sensor writes, until #40 folds the sensor
        # into PID's stage.
        self.observation = Signal("observation", wp.float32, shape=(1, OBS_DIM))
        self.thrust_to_weight = self._init_thrust_to_weight
        self.hover = hover_action(self.thrust_to_weight) if self.thrust_to_weight is not None else 0.0
        self._explicit_body_index = body_index
        self.body_index = 0 if body_index is None else int(body_index)
        self._pre_spin_hover = bool(pre_spin_hover)
        # The airframe moment mixer, B⁻¹ → per-rotor command, built lazily on first device use from the
        # supplied RotorMixer (or bound from the vehicle plant in bind()). None ⇒ law-only; design-opt
        # composes the mixer itself.
        self._rotor_mixer = mixer
        self.weight = self._init_weight
        self.moment_scale = float(moment_scale)
        self._moment_mixer = None
        # The per-rotor commands the loop flies, which the moment mixer writes: one per rotor of the airframe.
        self.controls = Signal("controls", wp.float32, shape=(1, mixer.nr)) if mixer is not None else None
        # Device-native state, lazily allocated on first Warp use; keeps the host/eager-numpy path
        # warp-free to import. ``gains_wp`` is the differentiable leaf the optimizer descends,
        # and can replace; ``_action_wp`` is a persistent moment buffer, static address -> graph-safe.
        self.gains_wp = None
        self._action_wp = None

    def _reset_controls(self, nr: int | None) -> None:
        if nr is None:
            self.controls = None
        elif self.controls is not None and self.controls.shape == (1, nr):
            self.controls.buffer = None
            self.controls.writers = ()
        else:
            self.controls = Signal("controls", wp.float32, shape=(1, nr))

    def bind(self, ctx) -> None:
        """Bind airframe mixer, weight, thrust-to-weight, and optional hover pre-spin from the build context."""
        from nexus_uav._src.core import logger
        from nexus_uav._src.vehicle.rotors import hover_joint_velocities, single_controller_rotors
        from nexus_uav.examples._lib import build_rotor_mixer_from_model

        self.goal_w[:] = self._init_goal_w
        # Preserve Signal object identities: callers such as WarpObservationSensor hold ctrl.setpoint before bind().
        self.setpoint.buffer = None
        self.setpoint.writers = ()
        self.observation.buffer = None
        self.observation.writers = ()
        self._moment_mixer = None
        self._action_wp = None
        self.gains_wp = None
        if self._explicit_body_index is None:
            self.body_index = int(ctx.physics.base_index) if ctx.physics is not None else 0
        else:
            self.body_index = int(self._explicit_body_index)

        if ctx.model is None or ctx.stage is None:
            self._rotor_mixer = self._init_mixer
            self.weight = self._init_weight
            self.thrust_to_weight = self._init_thrust_to_weight
            self.hover = hover_action(self.thrust_to_weight) if self.thrust_to_weight is not None else 0.0
            self._reset_controls(self._init_mixer.nr if self._init_mixer is not None else None)
            return

        declared_rotors = single_controller_rotors(ctx.stage, consumer="PidController")
        if self._pre_spin_hover and ctx.physics is not None:
            ctx.physics.set_initial_joint_qd(hover_joint_velocities(ctx.model, declared_rotors))

        if self._init_mixer is not None:
            self._rotor_mixer = self._init_mixer
            self.weight = self._init_weight
            self.thrust_to_weight = self._init_thrust_to_weight
            self.hover = hover_action(self.thrust_to_weight) if self.thrust_to_weight is not None else 0.0
            self._reset_controls(self._init_mixer.nr)
            return

        robot_mass = float(np.sum(ctx.model.body_mass.numpy()))
        body_q = ctx.physics.state0.body_q.numpy() if ctx.physics is not None else ctx.model.state().body_q.numpy()
        self._rotor_mixer = build_rotor_mixer_from_model(ctx.model, declared_rotors, body_q)
        self.weight = robot_mass * 9.81
        self.thrust_to_weight = (
            self._init_thrust_to_weight
            if self._init_thrust_to_weight is not None
            else self._rotor_mixer.thrust_to_weight(robot_mass)
        )
        self.hover = hover_action(self.thrust_to_weight)
        self._reset_controls(self._rotor_mixer.nr)
        logger.info(
            f"pid-loop: robot_mass={robot_mass:.4f} kg, goal={tuple(self.goal_w)}, t2w={self.thrust_to_weight:.3f}"
        )

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive PID tunables for ``TestedConfig`` receipts."""
        cfg: dict[str, Any] = {
            "gains": [float(g) for g in np.asarray(self.gains, dtype=np.float64).reshape(-1)],
            "goal_w": [float(x) for x in self._init_goal_w.reshape(-1)],
            "moment_scale": float(self.moment_scale),
            "pre_spin_hover": bool(self._pre_spin_hover),
        }
        if self.thrust_to_weight is not None:
            cfg["thrust_to_weight"] = float(self.thrust_to_weight)
        if self.weight:
            cfg["weight"] = float(self.weight)
        if self._explicit_body_index is not None:
            cfg["body_index"] = int(self._explicit_body_index)
        return cfg

    # -- lifecycle; no I/O: a controller with no peer has nothing to connect to --
    def connect(self, links) -> None:
        """Reserve the device buffers before the run starts; ``connect`` runs before any
        CUDA-graph capture. Creating them lazily in the first ``exchange`` put the allocations
        inside the captured graph, graph-owned memory that nothing must ever reference across replays;
        it read as stable until some other consumer allocated GPU memory between replays,
        then the mixer's buffers silently diverged from the graph's and the flight froze.
        """
        self._ensure_wp()

    def close(self) -> None:
        pass

    # -- inference --------------------------------------------------------------
    def act(self, obs: np.ndarray) -> Controls:
        """Run the PID law on a 12-D observation -> ``Controls``. With an airframe mixer the controls are
        the ``nr`` per-rotor commands, mixed via the device-native moment mixer; without one, the
        design-opt law-only path, they're the raw moment action ``[thrust, m_x, m_y, m_z]``.
        """
        moments = pid_action_np(obs, self.gains, self.hover)
        if self._rotor_mixer is None:
            return Controls(command=moments.astype(np.float32))  # law-only; the differentiable rollout mixes
        self._ensure_wp()
        self._action_wp.assign(moments.astype(np.float32))
        cmd = self._moment_mixer.cmd_wp(self._action_wp)
        return Controls(command=cmd.numpy().reshape(-1).astype(np.float32))

    def _ensure_wp(self):
        """Create the Warp gains leaf + persistent moment buffer + the moment mixer on first device use."""
        from nexus_uav.examples._lib import MomentMixer

        if self.gains_wp is None:
            self.gains_wp = wp.array(self.gains, dtype=float, requires_grad=True)
        if self._action_wp is None:
            self._action_wp = wp.zeros(4, dtype=float)
        if self._moment_mixer is None and self._rotor_mixer is not None:
            self._moment_mixer = MomentMixer(
                self._rotor_mixer,
                thrust_to_weight=self.thrust_to_weight,
                weight=self.weight,
                moment_scale=self.moment_scale,
            )

    def act_wp(self, obs_wp, out_action_wp):
        """Device-native step: launch the shared ``pid_law`` kernel on Warp arrays, with no host
        round-trip, so the controller records on a ``wp.Tape`` or joins a CUDA graph. Uses
        ``self.gains_wp``, the differentiable leaf; the optimizer reads its ``.grad`` and can
        swap the array. ``out_action_wp`` is caller-provided, so the eager loop passes a persistent
        buffer, graph-safe, and the differentiable rollout passes a per-step buffer, the tape history.
        """
        from .law import pid_law

        self._ensure_wp()
        wp.launch(pid_law, dim=1, inputs=(obs_wp, self.gains_wp, self.hover), outputs=(out_action_wp,))
        return out_action_wp

    def obs_from_state(self, state, goal_w=None) -> np.ndarray:
        from nexus_uav.examples._lib.observation import build_observation

        i = self.body_index
        goal = self.goal_w if goal_w is None else np.asarray(goal_w, dtype=np.float64)
        bq = state.body_q.numpy()[i]  # [px,py,pz, qx,qy,qz,qw], xyzw order, world
        bqd = state.body_qd.numpy()[i]  # [lin(0:3), ang(3:6)], world, at the Center Of Mass (COM)
        return build_observation(
            pos_w=bq[0:3],
            quat_xyzw=bq[3:7],
            lin_vel_w=bqd[0:3],
            ang_vel_w=bqd[3:6],
            goal_w=goal,
        )

    def act_from_state(self, state, goal_w=None) -> Controls:
        return self.act(self.obs_from_state(state, goal_w))

    # -- Controller Protocol conformance ----------------------------------------
    def exchange(self, t, timeout=None) -> Controls | None:
        """Protocol step, for a caller that steps the controller on the host itself.

        Reads the 12-D observation ``WarpObservationSensor`` writes to the signal ``observation``, once the
        loop has wired it; else builds it from a bound state provider. Never returns ``None``, since a
        controller with no peer doesn't time out.

        **Device-native when the observation is the signal's Warp array**: runs ``act_wp`` into the
        persistent action buffer and returns Warp ``Controls``, with no host hop. The provider's NumPy
        observation takes the host ``act`` path.
        """
        obs = None if self.observation.buffer is None else self.observation.buffer.flatten()
        if obs is None:
            provider = getattr(self, "_state_provider", None)
            if provider is None:
                raise RuntimeError(
                    "PidController.exchange() needs the 12-D observation. Add an observation sensor, which "
                    "writes the signal observation, or bind_state_provider(fn), or call act_from_state(state)."
                )
            from nexus_uav.examples._lib.observation import build_observation

            pos_w, quat_xyzw, lin_w, ang_w = provider()
            obs = build_observation(pos_w, quat_xyzw, lin_w, ang_w, self.goal_w)
        if isinstance(obs, np.ndarray):
            return self.act(obs)  # host path, numpy obs
        self._ensure_wp()  # device-native path, Warp obs: no host round-trip
        self.act_wp(obs, self._action_wp)  # law → moments, device-native
        if self._moment_mixer is None:
            return Controls(command=self._action_wp)  # law-only; no airframe mixer configured
        # Mix moments → per-rotor commands on-device, so the whole tick stays one graph.
        return Controls(command=self._moment_mixer.cmd_wp(self._action_wp))

    def stages(self) -> list[Stage]:
        """One device stage, ``act``: the law over the observation, the signal the observation sensor writes,
        then the moment mixer into the controls, the ``(1, nr)`` per-rotor commands the actuator reads. It
        reads the setpoint too, the goal of that observation. The whole tick stays one graph.

        Raises:
            RuntimeError: The controller has no airframe mixer, so it has no per-rotor commands to fly.
        """
        if self._rotor_mixer is None:
            raise RuntimeError("PidController flies through the loop only with an airframe mixer")
        return [
            Stage("act", "device", self._act_stage, reads=(self.setpoint, self.observation), writes=(self.controls,))
        ]

    def _act_stage(self, tick) -> None:
        self._ensure_wp()
        self.act_wp(self.observation.buffer.flatten(), self._action_wp)  # law → moments, device-native
        self._moment_mixer.cmd_wp(self._action_wp, out=self.controls.buffer)  # moments → per-rotor commands

    def bind_state_provider(self, fn) -> None:
        """Bind a callable returning ``(pos_w, quat_xyzw, lin_vel_w, ang_vel_w)`` for :meth:`exchange`."""
        self._state_provider = fn
