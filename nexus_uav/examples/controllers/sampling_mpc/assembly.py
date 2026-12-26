"""Assemble the core Loop around the :class:`SamplingMPCController`.

This example-owned assembly, moved out of core since PX4 is the one first-class control path, flies the
**catalog vehicle** from its Universal Scene Description (USD) file as every run does, its Newton motors on
the rotor joints and the rotor chain PX4 flies, through the resolved scene USD, whose cost-only obstacle
shapes, for example the ``slalom`` pillars, the planner avoids. The planner keeps a model of its own: the
vehicle collapsed to a single rigid body, ``num_rollouts`` differentiable drones it back-props through,
with a motor lag derived from the vehicle's motors. The controller's per-tick optimization runs in a
host stage; everything else captures, the captured-host-exchange strategy.
"""

from __future__ import annotations

from nexus_uav._src.build.assembly import resolve_device
from nexus_uav._src.build.launch import required_sensors
from nexus_uav._src.core import Clock, Loop, logger
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
from nexus_uav._src.vehicle.rotors import base_body_index, hover_joint_velocities, single_controller_rotors


def build_sampling_mpc_loop(
    cfg: dict,
    *,
    goal_w=(0.0, 0.0, 2.0),
    spawn=(0.0, 0.0, 2.0),
    num_rollouts: int = 16,
    max_steps: int | None = 3400,
    rerun: bool = False,
    viewer: bool = False,
    record_to_rrd: str | None = None,
    debug: bool = False,
    sink=None,
    vehicle_usd=None,
) -> Loop:
    """Assemble the core Loop with the sampling + gradient diffsim Model Predictive Control (MPC).

    Needs a scene with obstacles threaded into ``cfg``: ``resolve_scenario`` with
    ``set_scene("slalom")``; the controller discovers the scene's shapes from its planning model.
    The guidance sequences the mission and writes each goal to the setpoint the controller reads.
    """
    from nexus_uav._src.build.assembly import elements
    from nexus_uav.examples._lib.motor import motor_time_constant, rotor_spin_inertia
    from nexus_uav.examples._lib.single_body import collapse_to_single_body
    from nexus_uav.examples.controllers.sampling_mpc.controller import SamplingMPCController

    logger.info(f"device: {resolve_device(cfg)}")
    dt = cfg["physics"]["dt"]
    if vehicle_usd is None:
        raise ValueError("vehicle_usd is required (resolve it via build.launch.resolve_scenario)")
    if not cfg.get("scene_usd_path"):
        raise ValueError("the sampling MPC needs a scene with obstacles (resolve with scene='slalom')")

    # The plant: the articulated vehicle every run flies, from free flight at its start point with its rotors at
    # hover speed, through the rotor chain PX4 flies.
    declared_rotors = single_controller_rotors(vehicle_usd, consumer="SamplingMPCController")
    physics_cfg = {**cfg["physics"], "spawn": {"pos": tuple(spawn), "attitude": "native"}}
    physics = NewtonPhysics(vehicle_usd=vehicle_usd, cfg={**cfg, "physics": physics_cfg})
    physics.set_base_index(base_body_index(physics.model, declared_rotors))
    physics.set_initial_joint_qd(hover_joint_velocities(physics.model, declared_rotors))
    commands, actuators, forces, connections = elements(
        physics, vehicle_usd
    )  # each rotor's ESC and propeller, the chain PX4 flies
    # The planner's own model: the vehicle collapsed to a single body, num_rollouts of them for the batched
    # differentiable rollout. The collapse loads the scene USD exactly as the full build path does; its
    # authored semantics ride with it: the slalom pillars ship ``physics:collisionEnabled = false``, so
    # they're cost-only. The collapse reads the rotor layout/params from the articulated USD before it
    # merges the joints. The planner's motor lag is the time constant of the vehicle's motors.
    batch = collapse_to_single_body(vehicle_usd, count=num_rollouts, requires_grad=True, cfg=cfg)
    mass, offsets, dirs, rotors = batch.mass, batch.offsets, batch.dirs, batch.rotors
    tau = motor_time_constant(physics.model, rotors)
    inertia = rotor_spin_inertia(physics.model, [rotor.joint for rotor in rotors])
    logger.info(
        f"sampling-mpc-loop: mass={mass:.4f} kg, goal={tuple(goal_w)}, num_rollouts={num_rollouts}, "
        f"motor time constant {tau * 1000:.1f} ms"
    )
    controller = SamplingMPCController(
        batch_model=batch.model, mass=mass, rotor_offsets=offsets, turning_dirs=dirs,
        rotors=rotors, goal_w=goal_w, dt=dt, num_rollouts=num_rollouts,
        motor_tau=tau,  # plan with the time constant of the vehicle's motors
        rotor_inertia=inertia,  # and with the reaction each rotor's speed change pushes on the airframe
    )  # fmt: skip
    if sink is None and rerun:
        from nexus_uav._src.logging import build_rerun_sink

        # The Rerun sink logs the articulated plant, whose model carries the slalom's cost-only pillar
        # capsules: the scene shows the vehicle, its props turning with its rotor joints, + the pillars.
        sink = build_rerun_sink(
            physics.model, viewer=viewer, base=physics.base_index, record_to_rrd=record_to_rrd, debug=debug,
            # The viewer's Settings tab: the scenario cfg + this example's effective tunables.
            settings={"scenario": cfg, "example": {
                "goal_w": goal_w, "spawn": spawn, "num_rollouts": num_rollouts, "max_steps": max_steps,
            }},
        )  # fmt: skip
    # The sensors whose class requires something by name, such as the RTX sensors, and what they require, such
    # as the render stage, which the loop hands each at connect and stops with the run.
    extra_sensors, required, started = required_sensors(physics, vehicle_usd, cfg)
    return Loop(
        clock=Clock(dt),
        physics=physics,
        commands=commands,
        actuators=actuators,
        forces=forces,
        connections=connections,  # each motor reads the ESC on its own prim
        sensors=extra_sensors,
        estimators=[GroundTruthEstimator()],
        controllers=[controller],
        links=required,  # each RTX sensor takes the render stage at connect
        peers=started,
        sink=sink,
        max_steps=max_steps,
        physics_substeps=1,
    )
