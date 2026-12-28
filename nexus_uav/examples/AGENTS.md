Every example here is a self-contained, **zero-arg** script: its vehicle, scene, and waypoints live
in the script, and it records its flight `.rrd`. The launcher map is `_EXAMPLES` in [`__init__.py`](__init__.py).

- A non-PX4 controller example, `controllers/<name>/`, self-assembles its loop in its own
  `assembly.py`, which passes `estimators=[GroundTruthEstimator()]`, and enters via `Sim._from_loop`.
- Its flight file constructs its guidance, a `MissionGuidance` or a `TrackingGuidance` from
  `nexus_uav._src.guidance`, hands it over as `guidance=` and sets the mission on the object it
  holds. The policy example's `GeofenceGuidance` is the worked example of a guidance an example
  specialises.
- The guidance and every controller that reads the vehicle's state read it from the `estimate`
  signal, never from the physics state, and a run with no estimator fails.
- A controller that solves on the host states its own host stage, `exchange`, over its
  `exchange(t, timeout)`: the Model Predictive Control (MPC), acados, and policy examples. The loop
  never calls `exchange` itself. A device-native law, the Proportional Integral Derivative (PID)
  example, states a device stage that reads the signal `observation`.
- Every example flies the articulated vehicle on the core rotor chain: its assembly passes the loop
  the `commands`, `actuators`, `forces` and `connections` that `elements(physics, vehicle_usd)` from
  `nexus_uav._src.build.assembly` returns. The sampling MPC planner alone keeps a single-body model,
  to plan on.
- An example's controller has no prim to take a name from, so one that logs, as the MPC examples
  do, names itself with a `name` class attribute.
- [`nexus-rl/`](../../nexus-rl/) imports from [`_lib/`](_lib/) and [`_lib/observation.py`](_lib/observation.py), so a rename
  there changes [`nexus-rl/`](../../nexus-rl/) too.
- The PX4 examples, [`controllers/px4/`](controllers/px4/), are plain scripts against `nexus_uav.px4.OffboardClient`,
  with no separate flight driver. Shared Collective Thrust and Body Rates (CTBR) policy-streaming helpers live under
  [`_lib/policy_rates.py`](_lib/policy_rates.py). CI flies [`flight.py`](controllers/px4/flight.py) as `px4_sitl`, while
  `px4_policy` in [`policy_flight.py`](controllers/px4/policy_flight.py) wires `CtbrPolicyOffboard`,
  `PolicySafetyGuard`, and `TimedGroundTruthEstimator` and sits outside `evaluate_examples.py`'s `DEFAULT_SET`.
- **Examples CI**: an example dumps its trajectory and stats with [`_lib/eval_dump.py`](_lib/eval_dump.py), and
  [`evaluate_examples.py`](../../scripts/ci/evaluate_examples.py) scores each example in its `DEFAULT_SET` against
  [`examples_baselines.json`](../../scripts/ci/examples_baselines.json).
