Every example here is a self-contained, **zero-arg** script: its vehicle, scene, and waypoints live
in the script, and it records its flight `.rrd`. The launcher map is `_EXAMPLES` in [`__init__.py`](__init__.py).

- Every non-PX4 controller example, `controllers/<name>/`, flies through the public `Sim(..., components=[...])`
  API by passing its controller, `GroundTruthEstimator()`, and guidance such as `MissionGuidance`,
  `TrackingGuidance`, or `GeofenceGuidance` directly to `Sim` with zero Universal Scene Description (USD)
  controller schemas.
- Its flight file constructs its guidance from `nexus_uav._src.guidance`, sets the mission on the object it holds,
  and includes that guidance in `Sim(components=[...])`. The policy example's `GeofenceGuidance` is the worked
  example of a guidance an example specializes.
- The guidance and every controller that reads the vehicle's state read it from the `estimate`
  signal, never from the physics state, and a run with no estimator fails.
- A controller that solves on the host states its own host stage, `exchange`, over its
  `exchange(t, timeout)`: the Model Predictive Control (MPC), acados, and policy examples. The loop
  never calls `exchange` itself. A device-native law, the Proportional Integral Derivative (PID)
  example, states a device stage that reads the signal `observation`.
- Every example flies the articulated Pure Plant vehicle on the core rotor chain via `Sim`, with open rotor
  ESCs binding automatically to the attached flight controller. The sampling MPC planner alone keeps a
  single-body model for planning.
- An example's controller has no prim to take a name from, so one that logs, as the MPC examples
  do, names itself with a `name` class attribute and declares `role = "controller"`.
- [`nexus-rl/`](../../nexus-rl/) imports from [`_lib/`](_lib/) and [`_lib/observation.py`](_lib/observation.py), so a rename
  there changes [`nexus-rl/`](../../nexus-rl/) too.
- The PX4 examples, [`controllers/px4/`](controllers/px4/), fly Pure Plant vehicles with `Sim(..., preset="sitl")`
  against `nexus_uav.px4.OffboardClient`, with no separate flight driver. Shared
  Collective Thrust and Body Rates (CTBR) policy-streaming helpers live under [`_lib/policy_rates.py`](_lib/policy_rates.py). CI flies
  [`flight.py`](controllers/px4/flight.py) as `px4_sitl`, while `px4_policy` in
  [`policy_flight.py`](controllers/px4/policy_flight.py) wires `CtbrPolicyOffboard`, `PolicySafetyGuard`, and
  `TimedGroundTruthEstimator` and sits outside `evaluate_examples.py`'s `DEFAULT_SET`.
- **Examples CI**: an example dumps its trajectory and stats with [`_lib/eval_dump.py`](_lib/eval_dump.py), and
  [`evaluate_examples.py`](../../scripts/ci/evaluate_examples.py) scores each example in its `DEFAULT_SET` against
  [`examples_baselines.json`](../../scripts/ci/examples_baselines.json).
