---
description: "A PX4 Software In The Loop (SITL) flight on the newton.actuators rotor motors, DC-motor servos authored in Universal Scene Description (USD) on real rotor joints, with the with-PX4 real-time factor reported."
---

# PX4 software-in-the-loop flight on the core rotor chain

The Astro Max flown **closed-loop by PX4** over the decoupled SITL link, on the core
rotor chain. Each rotor's ESC turns PX4's command into a terminal voltage from its duty map. Each
rotor's motor, a first-order DC motor over Newton's actuator on the real rotor joint, turns that voltage
into torque. So the rotor speed Ω is a solver-integrated joint state with physical lag, it droops
under load, and the props spin for real. The aerodynamics stay a Warp `body_f`
kernel over that solver-integrated Ω: airflow-aware thrust, H-force, and reaction drag, from the
propeller each rotor's rigid body declares with `NexusPropellerAPI`. PX4 runs its real flight stack. The only thing it talks to is the
Hardware In The Loop (HIL) link on `:4560`.

<iframe src="https://app.rerun.io/version/0.41.0/?url=https://d2msnygk1eldx3.cloudfront.net/public/ci/logs/px4_sitl.rrd" width="100%" height="600" frameborder="0"></iframe>

## Key stats

| Metric | Value |
| --- | --- |
| Flight | PX4 closed-loop: `AUTO.TAKEOFF` → arm → climb → 4 yaw sweeps, the one flight profile |
| Takeoff | **confirmed**, climbed **+5.0 m**, yawed 90/180/270/0° |
| PX4 warnings | **0**, gated: the run fails on any `WARN` or `ERROR` line about the sim |
| Rotor chain | Each rotor's ESC from its body's `NexusEscAPI`, its motor from its `NexusMotorAPI`, a DC motor over Newton's actuator on the real rotor joint, and its propeller from its `NexusPropellerAPI` |
| **Sim speed with PX4** | **~3.7×** real-time on the GPU with the captured strategy, RTX 5080, for the full takeoff+yaw profile with recording on |

**Clean log gate.** The flight asserts **zero PX4 warnings**, the `px4_warnings` metric gated to 0.
A healthy closed-loop SITL run must not log a single `WARN` or `ERROR` line about the sim. Four
known-benign lines are content-allowlisted. The first is the boot-time `Parameter <name> not found.`
line for a parameter the airframe sets and this PX4 build lacks, and every other `param` failure
still gates. The second is the pre-arm "no heading reference" transient while PX4's EKF2 estimator
converges, and the takeoff script's failure-free wait rides it out. The third is the logger's
`Too many subscriptions, failed to add: <topic>` line. PX4's default logging in SITL asks for more
topics than the logger's 255-entry cap. The logger then refuses the topics it adds last, and which
ones changes from boot to boot. A refused topic is a logging limit, not a sim problem, so the gate
forgives the line whatever topic it names. The fourth is the logger's
`No log directories found to clean up` warning on a fresh run folder when the host volume sits
under PX4's free-space cleanup threshold and holds no old log folders to delete. The gate caught a real fidelity bug. The environment
fed the magnetometer a *Zurich* World Magnetic Model (WMM) field while the
Global Positioning System (GPS) origin is *Seattle*, so PX4's strict mag check, `EKF2_MAG_CHK_STR`,
intermittently failed with `Strong magnetic interference`. The fix computes the field at the GPS
origin from PX4's own coarse WMM table, `nexus_uav._src.core.geomag`, ported from PX4's
`geo_mag_declination.cpp` as PegasusSimulator and `PX4-SITL_gazebo` do, plus a realistic
magnetometer σ. The warning is now gone and arming is faster.

**DC-motor servos are effectively free.** The `newton.actuators` motor step plus aero kernel cost ~2%
Real Time Factor (RTF) versus the old lumped first-order-lag wrench model. The mujoco-warp solver
dominates the step. The fidelity gain is real: the rotor speed is a solver-integrated joint state, and
the props spin physically in every renderer. The tracking error of the `acados` Nonlinear Model
Predictive Control (NMPC) example **halved** when it switched to the same actuator.

The sim speed is the **real-time factor of the flight itself**: sim-time advanced divided by wall-time,
with PX4 in the lockstep loop. The loop reports it on exit. The loop runs on the
**GPU**, which `--device auto` takes when one is present: one CUDA graph replays the device stages,
and PX4's `truth` and `exchange` host stages run between replays. The per-tick
budget is roughly **53% GPU step**, **20% PX4 MAVLink exchange**, and **27% `.rrd` logging**. The GPU
step is mujoco-warp at `batch=1`: a single drone is latency-bound, not throughput-bound, so this is the
floor for one env on this solver. Logging decimates to 50 Hz. Logging the full scene at the 250 Hz sim
rate was the dominant cost before and capped the loop at ~2.3×. For reference, the earlier CPU-eager
default ran at ~1.03×. The Proportional Integral Derivative (PID) loop has no host stage. It captures the whole tick and runs far
faster still, ~19× on `quad_x`. Pass `--profile` to log the per-tick breakdown. See
[Execution](../design/execution.md#stages-and-segments) for the stage model.

**Throughput compared to flight pacing.** `--no-rerun` drops all recording and the raw loop hits
**~6.3×**, then 71% GPU, 23% PX4, and 6% actuator write: pure compute. But the *closed-loop takeoff*
doesn't complete that fast. PX4's intermittent "magnetic interference" pre-arm check needs a sustained
wall-clock window of being clear for the external Ground Control Station (GCS) to command arm. Faster
than ~5×, sim-time races past those windows so it never arms. So ~6.3× is the **throughput** ceiling
and ~4.7× is the reliable **closed-loop-flight** ceiling, gated by the GCS and PX4 arming handshake,
not compute. The example keeps recording on: it flies and produces the `.rrd`. Use `--no-rerun` only
for non-flight throughput runs.

## Run it

This is the decoupled workflow, headless and end-to-end. [Running a SITL flight](../guide/running.md) has the interactive
QGroundControl version:

```bash
# closed-loop flight, one nx.Sim run: nexus serves the HIL :4560 itself + records the .rrd +
# reports the with-PX4 RTF; PX4 SITL connects; the harness flies THE one PX4 flight profile
# (a script against nexus_uav.px4.OffboardClient over MAVLink :14540: arm + AUTO.TAKEOFF + yaw sweeps). Zero-arg.
uv run -m nexus_uav.examples px4_sitl

# or the example + the evaluation/regression gates at once
uv run --group ci python scripts/ci/evaluate_examples.py --only px4_sitl
```

Prerequisites, per [Running a SITL flight](../guide/running.md): docker and a CUDA host. The first
run fetches and builds the PX4 tree the peer pins, and `NEXUS_PX4_SITL_REF` names a checkout of your own instead.

## Streaming a policy to PX4 offboard

The `px4_policy` example flies a Collective Thrust and Body Rates (CTBR) policy through stock PX4 SITL on the openly licensed `quad` vehicle on its `none_iris` airframe. PX4 handles arming and initial takeoff, `fly_policy_offboard` switches to Offboard body-rate setpoints to track a short waypoint tour, and PX4 takes over again for Hold and Land:

```bash
# Built-in deterministic analytic CTBR fallback, zero required arguments
uv run --extra px4 --extra policy -m nexus_uav.examples px4_policy

# Train and export a quad policy with nexus-rl
uv run --project nexus-rl python nexus-rl/scripts/rsl_rl/train.py \
  --task Nexus-Quad-GoTo-Direct-v0 --num_envs 2048 --max_iterations 500 \
  --log_dir .rl-artifacts/quad-rl

# Deploy the exported TorchScript policy on quad through stock PX4 SITL
uv run --extra px4 --extra policy -m nexus_uav.examples px4_policy \
  --policy .rl-artifacts/quad-rl/exported/policy.pt --vehicle quad
```

## Regression gate

`scripts/ci/evaluate_examples.py` gates this example in `.github/workflows/ci.yml` via the shared `gpu-runner.yml`. On pull requests, `gpu-examples-pr` runs all examples with `--shared` on one GPU box and gates closed-loop correctness, `takeoff_confirmed`, `climb_m`, `px4_warnings`, `east_leg_reached`, and `east_err_m`, against `scripts/ci/examples_baselines.json`. On `main` pushes, `gpu-examples-main` runs each example on its own box and gates the same correctness rows plus speed, `rtf`. Each box fetches and builds the PX4 tree from `nexus_uav/_src/peers/px4_sitl/pin.ref` and caches the tree and `px4-sitl` image under that pin. The same harness evaluates every example. See [Benchmarking](../reference/benchmarking.md).

CI-measured on the pinned runner:

<!-- example-stats: px4_sitl -->
