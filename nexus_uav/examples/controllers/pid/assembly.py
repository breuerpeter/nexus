"""Assemble the core Loop around the Proportional Integral Derivative (PID)
:class:`PidController`.

This example-owned assembly, moved out of core because PX4 is the one first-class control path, wires
the same core components as the PX4 assembly: ``NewtonPhysics`` and the rotor chain PX4 flies, the
device-native observation sensor, the passthrough estimator, whose estimate the guidance reads, and the
core ``Loop``. The rotors' motors and propellers come from the vehicle's Universal Scene Description (USD)
file.
``Sim._from_loop`` hosts the built loop.

This is also the **determinism authority**: a deterministic controller over the
bit-exact Newton CPU physics gives the bit-reproducible CI gate that real PX4, with its
non-deterministic work-queue interleaving, can't. The core determinism/capture tests import
this assembly from here, because examples ship in the wheel.
"""

from __future__ import annotations

from nexus_uav._src.build.assembly import resolve_device
from nexus_uav._src.build.launch import required_sensors
from nexus_uav._src.core import Clock, Loop, logger
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
from nexus_uav._src.vehicle.rotors import base_body_index, hover_joint_velocities, single_controller_rotors


def build_pid_loop(
    cfg: dict,
    *,
    goal_w=(0.0, 0.0, 1.0),
    gains=None,
    thrust_to_weight: float | None = None,  # None -> the plant's true T/W, derived from the USD thrust map
    moment_scale: float = 0.01,
    spawn=(0.0, 0.0, 2.0),  # where free flight starts, the rotors at hover speed, as the tuning rollout starts
    max_steps: int | None = 2000,
    physics_substeps: int = 1,
    sink=None,
    rerun: bool = False,
    viewer: bool = False,  # serve or file, one only: False records the .rrd, the demo's artifact, as every example does
    record_to_rrd: str | None = None,
    debug: bool = False,
    vehicle_usd=None,
    components=None,
) -> Loop:
    """Assemble the core Loop with the :class:`PidController`.

    The control law's gains are the differentiable design parameters tuned offline by the
    design-optimization example, on the articulated plant this run flies: the vehicle's Newton motors spin
    its rotor joints, and its propellers turn each rotor's speed into its force. The flight starts where the
    caller places it, in free flight with the rotors at hover speed, as the tuning rollout starts. `components` is
    the registry that resolves the vehicle's RTX sensors and what they require, ``None`` for the install's, so a
    test sends the render stage to its fake.
    """
    import numpy as np

    from nexus_uav._src.build.assembly import elements
    from nexus_uav.examples._lib import build_rotor_mixer_from_model
    from nexus_uav.examples._lib.observation import WarpObservationSensor
    from nexus_uav.examples.controllers.pid.controller import PidController
    from nexus_uav.examples.controllers.pid.law import DEFAULT_GAINS

    logger.info(f"device: {resolve_device(cfg)}")
    dt = cfg["physics"]["dt"]
    rtf = cfg["physics"].get("rtf", 0)

    if vehicle_usd is None:
        raise ValueError("vehicle_usd is required (resolve it via build.launch.resolve_scenario)")
    declared_rotors = single_controller_rotors(vehicle_usd, consumer="PidController")
    physics_cfg = {**cfg["physics"], "spawn": {"pos": tuple(spawn), "attitude": "native"}}
    physics = NewtonPhysics(vehicle_usd=vehicle_usd, cfg={**cfg, "physics": physics_cfg})
    physics.set_base_index(base_body_index(physics.model, declared_rotors))
    physics.set_initial_joint_qd(hover_joint_velocities(physics.model, declared_rotors))
    robot_mass = float(np.sum(physics.model.body_mass.numpy()))
    # The airframe mixer built from the model rotor geometry at its start pose and each rotor's thrust map, from
    # the vehicle USD, hash-pinned and not in cfg.
    mixer = build_rotor_mixer_from_model(physics.model, declared_rotors, physics.state0.body_q.numpy())
    commands, actuators, forces, connections = elements(
        physics, vehicle_usd
    )  # each rotor's ESC and propeller, the chain PX4 flies
    if thrust_to_weight is None:
        # The action scale = the plant's true thrust-to-weight, from the USD-authored thrust map, not a
        # declared constant: action = +1 means the plant's real max thrust. DEFAULT_GAINS' altitude
        # gains use this scale, see law.py.
        thrust_to_weight = mixer.thrust_to_weight(robot_mass)
    logger.info(f"pid-loop: robot_mass={robot_mass:.4f} kg, goal={tuple(goal_w)}, t2w={thrust_to_weight:.3f}")

    # The PID law emits direct moments [thrust, m_x, m_y, m_z]; the controller's moment mixer, B⁻¹ with no
    # Collective Thrust and Body Rate (CTBR) rate loop, turns them into per-rotor commands, and the rotor
    # chain flies them: each rotor's ESC sets its motor's speed target, physics steps the
    # motors, and each propeller adds its rotor's force.
    controller = PidController(
        gains=DEFAULT_GAINS if gains is None else gains,
        goal_w=goal_w,
        thrust_to_weight=thrust_to_weight,
        mixer=mixer,
        weight=robot_mass * 9.81,
        moment_scale=moment_scale,
    )
    # Device-native obs sensor: writes the signal observation, which the PID's device stage reads, so the
    # whole tick is one graph / tape-able. Its kernel reads the controller's setpoint, the goal a guidance
    # writes, until the observation moves into PID's stage.
    sensors = [WarpObservationSensor(goal_w=goal_w, body_index=physics.base_index, setpoint=controller.setpoint)]
    # The sensors whose class requires something by name, such as the RTX sensors, and what they require, such
    # as the render stage, which the loop hands each at connect and stops with the run.
    extra_sensors, required, started = required_sensors(physics, vehicle_usd, cfg, components=components)
    sensors += extra_sensors
    if sink is None and rerun:  # central Rerun recording, §10: the .rrd of a standard PID run
        from nexus_uav._src.logging import build_rerun_sink

        sink = build_rerun_sink(
            physics.model, viewer=viewer, base=physics.base_index, record_to_rrd=record_to_rrd, debug=debug,
            # The viewer's Settings tab: the scenario cfg + this example's effective tunables.
            settings={"scenario": cfg, "example": {
                "goal_w": goal_w, "gains": DEFAULT_GAINS if gains is None else gains,
                "thrust_to_weight": thrust_to_weight, "moment_scale": moment_scale, "spawn": spawn,
                "max_steps": max_steps, "physics_substeps": physics_substeps,
            }},
        )  # fmt: skip
    return Loop(
        clock=Clock(dt, rtf=rtf),
        physics=physics,
        commands=commands,
        actuators=actuators,
        forces=forces,
        connections=connections,  # each motor reads the ESC on its own prim
        sensors=sensors,
        estimators=[GroundTruthEstimator()],  # the guidance reads its estimate
        controllers=[controller],
        links=required,  # each RTX sensor takes the render stage at connect
        peers=started,
        sink=sink,
        max_steps=max_steps,
        physics_substeps=physics_substeps,
    )
