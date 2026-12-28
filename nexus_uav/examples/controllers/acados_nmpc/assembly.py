"""Assemble the core Loop around the :class:`AcadosNMPCController`, the acados
Nonlinear Model Predictive Control (NMPC).

This example-owned assembly, moved out of core because PX4 is the one first-class control path,
wires the **catalog vehicle** Universal Scene Description (USD), the full articulated model, and
the core rotor chain. The NMPC is a pure *tracking* controller, and the min-snap/flatness
planner lives with the **guidance**: the flight file hands it to a ``TrackingGuidance``, which plans
the whole-path ``ReferenceTrajectory`` and writes it to the setpoint the NMPC reads. The NMPC's per-tick Sequential Quadratic
Programming (SQP) Real-Time Iteration (RTI) solve runs in a host stage; everything else captures,
the captured-host-exchange strategy. acados needs provisioning first: ``python -m nexus_uav.examples acados_nmpc --provision``.
"""

from __future__ import annotations

from nexus_uav._src.build.assembly import elements, resolve_device
from nexus_uav._src.build.launch import required_sensors
from nexus_uav._src.core import Clock, Loop, logger
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
from nexus_uav._src.vehicle.forces import AirframeDrag


def build_acados_loop(
    cfg: dict,
    *,
    spawn=(0.0, 0.0, 2.0),
    max_steps: int | None = 1700,
    rerun: bool = False,
    viewer: bool = False,
    record_to_rrd: str | None = None,
    debug: bool = False,
    sink=None,
    vehicle_usd=None,
) -> Loop:
    """Assemble the core Loop with the real-time NMPC."""
    import newton
    import numpy as np

    from nexus_uav._src.vehicle.rotors import (
        base_body_index,
        hover_joint_velocities,
        rotor_of,
        single_controller_rotors,
    )
    from nexus_uav.examples.controllers.acados_nmpc.controller import AcadosNMPCController

    logger.info(f"device: {resolve_device(cfg)}")
    dt = cfg["physics"]["dt"]
    if vehicle_usd is None:
        raise ValueError("vehicle_usd is required (resolve it via build.launch.resolve_scenario)")
    declared_rotors = single_controller_rotors(vehicle_usd, consumer="AcadosNMPCController")

    # Flown sim: the real articulated astro-max USD. Free articulated regime: spawned in free
    # flight, with no ground-settle, at its native Forward Right Down (FRD) orientation with rotors
    # pre-spun to hover. The DC-motor servos then hold Ω; the pre-spin seeds the solver-integrated
    # rotor state.
    physics = NewtonPhysics(
        vehicle_usd=vehicle_usd,
        cfg={"physics": {"dt": dt, "solver": "mujoco", "contacts": True,
                         "spawn": {"pos": tuple(spawn), "attitude": "native"}}},
    )  # fmt: skip
    physics.set_base_index(base_body_index(physics.model, declared_rotors))
    physics.set_initial_joint_qd(hover_joint_velocities(physics.model, declared_rotors))
    # The core rotor chain, the same one PX4 flies: each rotor's ESC, the USD-authored newton.actuators rotor
    # motors physics steps, and each propeller's airflow-aware force element from the solver-integrated Ω. Real
    # motor lag, spinning props.
    commands, actuators, forces, connections = elements(physics, vehicle_usd, seed=cfg.get("seed", 42))

    # NMPC rigid-body params, read from the real model in the NMPC's upright frame. Spawned at FRD, the NMPC
    # frame coincides with world, q_nmpc = identity, so the body-frame moment arms = the world-frame rotor
    # offsets at the authored rest pose; the yaw reaction sign matches the aero kernel's drag, ∝ −rotor_z·z.
    # The rotors come in channel order, so the controller's throttles land on the controls' entries.
    found = [rotor_of(physics.model, rotor.body) for rotor in declared_rotors]
    bodies, base = [body for _dof, _coord, body, _base in found], found[0][3]
    rest = physics.model.state()
    newton.eval_fk(physics.model, physics.model.joint_q, physics.model.joint_qd, rest)
    bq = rest.body_q.numpy()
    mass = float(physics.model.body_mass.numpy().sum())
    base_inertia = np.asarray(physics.model.body_inertia.numpy()[base]).reshape(3, 3)
    rotor_offsets = (bq[bodies, :3] - bq[base, :3]).astype(np.float32)  # (n,3) body-frame moment arms
    rotor_zz = 1.0 - 2.0 * (bq[bodies, 3] ** 2 + bq[bodies, 4] ** 2)  # rotor body +z, world z-component
    turning_dirs = (-np.sign(rotor_zz)).astype(np.float32)  # clockwise/counter-clockwise yaw-reaction sign
    # Feed airframe-body NexusDragAPI drag into the single-body NMPC model; non-airframe drag bodies aren't modeled.
    airframe_path = declared_rotors[0].parent
    drags = [f for f in forces if isinstance(f, AirframeDrag) and f.path == airframe_path]
    linear_drag = tuple(float(sum(d.linear_drag[i] for d in drags)) for i in range(3))
    drag_area = tuple(float(sum(d.drag_area[i] for d in drags)) for i in range(3))
    logger.info(f"acados-loop: mass={mass:.4f} kg")
    controller = AcadosNMPCController(
        mass=mass, inertia=base_inertia, rotor_offsets=rotor_offsets, turning_dirs=turning_dirs,
        rotors=declared_rotors, linear_drag=linear_drag, drag_area=drag_area, dt=dt,
    )  # fmt: skip

    if sink is None and rerun:
        from nexus_uav._src.logging import build_rerun_sink

        sink = build_rerun_sink(
            physics.model, viewer=viewer, base=physics.base_index, record_to_rrd=record_to_rrd, debug=debug,
            # The viewer's Settings tab: the scenario cfg + this example's effective tunables.
            settings={"scenario": cfg, "example": {"spawn": spawn, "max_steps": max_steps}},
        )  # fmt: skip
    # The sensors whose class requires something by name, such as the RTX sensors, and what they require, such
    # as the render stage, which the loop hands each at connect and stops with the run.
    extra_sensors, required, started = required_sensors(physics, vehicle_usd, cfg)
    orch = Loop(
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
    return orch
