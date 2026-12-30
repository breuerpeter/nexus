# `nexus-rl`, Astro Max reinforcement learning with Isaac Lab on standalone Newton

Trains a **multi-rotor RL hover policy** for the Freefly **Astro Max** on **Isaac Lab over the standalone
Newton physics backend**. It runs without Kit and headless, with *no Isaac Sim and no PhysX*, and records
the training as a Rerun `.rrd` showing the swarm of agents learning. The exported policy,
`policy.pt`, is what the `TrainedPolicyController` example in
`nexus_uav/examples/controllers/policy/controller.py` loads. Deploy it with
[`nexus_uav/examples/controllers/policy/goto/flight.py`](../nexus_uav/examples/controllers/policy/goto/flight.py).

This is a **separate `uv` project** with its own virtual environment. It keeps the heavy Isaac Lab
stack **out of the core `nexus` environment**, while both share Newton 1.9.0 and Warp 1.20.1. It depends on `nexus-uav` via an
editable path source, so training and deploy share the same plant code, observation builder, and mixer. A
trained policy then flies the dynamics it trained on. It follows the Isaac Lab external-project layout: a
registered task package under `src/nexus_rl/tasks/direct/<task>/`, holding the env, the config, and `agents/`,
and task-agnostic runner scripts under `scripts/`.

There is no shipped Isaac-Lab-on-Newton multi-rotor direct task to copy, since Newton's task set is cart-pole,
ant, and locomotion. `QuadcopterNewtonEnv` subclasses `DirectRLEnv` directly on Isaac Lab 3.1 over the
standalone Newton backend.

## Layout

```
nexus-rl/
├── pyproject.toml                         # nexus-rl: deps nexus-uav (path) + isaaclab==3.1.0
├── config/extension.toml                  # Isaac Lab extension metadata
├── src/nexus_rl/
│   ├── action_adapters.py                 # selectable CTBR, SRT, force_torque, and velocity adapters
│   ├── curriculum.py                      # pure-Python EMA difficulty curriculum manager
│   ├── dagger.py                          # pure-PyTorch teacher-student DAgger and export
│   └── tasks/direct/
│       ├── goto/                          # GoTo hover task + DomainRandomizationCfg
│       │   ├── quadcopter_newton.py       # reusable Newton-backend base + DomainRandomizationCfg
│       │   ├── goto_env.py                # GoToEnv/Cfg: articulated plant + randomization
│       │   ├── agents/rsl_rl_ppo_cfg.py   # GoToPPORunnerCfg (entropy_coef reliability fix)
│       │   └── config/                    # Astro Max and quad vehicle configs + gym.register
│       └── forest/                        # Forest canopy avoidance task (Nexus-Quad-Forest-Direct-v0)
│           ├── contact_oracle.py          # swept-volume ContactOracle and layout sampler
│           ├── forest_env.py              # ForestAvoidanceEnv with batched Warp depth
│           ├── agents/rsl_rl_ppo_cfg.py   # ForestPPORunnerCfg with asymmetric critic
│           └── config/quad.py             # quad vehicle config registering Nexus-Quad-Forest-Direct-v0
└── scripts/
    ├── rsl_rl/train.py                    # kitless PPO trainer; exports policy.pt + policy.onnx
    ├── rsl_rl/dagger.py                   # kitless teacher-student DAgger distillation + export
    └── rsl_rl/record_demo.py              # records the swarm-improving Rerun .rrd (the demo below)
```

## Environment

Everything runs on the host via the project's own virtual environment: no container, no Isaac Sim
install. `uv run --project nexus-rl <cmd>` resolves and installs Isaac Lab on the Newton backend,
plus Newton, Warp, rsl_rl, and torch, on first use, then runs `<cmd>` in that environment. It needs a
CUDA GPU, and runs on Linux-x86_64 only. When upgrading an existing `nexus-rl/.venv` that had
`usd-core` installed alongside `usd-exchange`, run `uv sync --locked --project nexus-rl --reinstall-package usd-exchange`
once so `usd-exchange` restores its `pxr` files.

The Astro Max Universal Scene Description (USD) file is a content-addressed catalog asset. It
**auto-resolves** on the host, since the framework's pydantic and catalog dependencies are present,
caching under `assets/cache/` in the repo, which `$NEXUS_ASSET_CACHE` overrides. Pass
`--vehicle_usd /path/to/astro_max.usdz` to train.py only to override the lookup.

## Train

```bash
uv run --project nexus-rl python nexus-rl/scripts/rsl_rl/train.py \
  --num_envs 2048 --max_iterations 500 --log_dir .rl-artifacts/rl
# -> kitless (needs_kit=false), physics=NewtonCfg; writes .rl-artifacts/rl/exported/policy.{pt,onnx}
```

**Result:** trains to a clean hover, with `success_rate` 0.99 to 1.0 and reward 124 to 128 at iteration
500. It does so **reliably across seeds**: 8 of 8 seeds at 2048 envs on an RTX 5080, about 95 s each.
Reliability comes from a small entropy bonus, `GoToPPORunnerCfg.entropy_coef`, plus start-state randomization, the
config field `init_randomize`. See [How it works](#how-it-works) #5.

## Record the demo `.rrd`

```bash
uv run --project nexus-rl python nexus-rl/scripts/rsl_rl/record_demo.py \
  --log_dir .rl-artifacts/rl --out astromax_rl.rrd
```

This loads the checkpoints `train.py` saved and replays the policy at a set of iterations. It logs the
**real Astro Max meshes** for a swarm of agents to a Rerun recording through `nexus_uav.RerunRecordingSink`. Scrub `time` to watch the swarm fly. The hover-success
and mean-distance curves rise over `train_iter`. Upload it next to the other example recordings:

```bash
aws s3 cp astromax_rl.rrd "s3://$NEXUS_BUCKET/public/ci/logs/astromax_rl.rrd" \
  --content-type application/octet-stream --cache-control max-age=300
# (what scripts/ci/run_rl_example.sh does with UPLOAD=1)
```

## How it works

`QuadcopterNewtonEnv` and `GoToEnv` subclass `DirectRLEnv` directly on standalone Newton, vehicle-agnostically:

1. **Newton MJWarp physics and hygiene without Kit**: sets `physics=NewtonCfg` directly, disables
   visualizers, and pulls in no `omni.kit` path, so `launch_simulation()` never boots Isaac Sim.
2. **Collective Thrust and Body Rates (CTBR) action**: `action[0]` is collective thrust, and
   `action[1:4]` are the commanded body rates, which an inner proportional rate loop tracks with
   `τ = I · gain · (ω_des − ω)`. Newton has no angular-velocity clamp, so raw-torque actuation spins to
   `NaN` and won't learn. The rate loop's error term *is* the damping. The body inertia, read from the
   model, scales the loop gain, so it transfers unchanged across airframes. The params on the config
   are `omega_max`, `rate_gain`, and `gyro_ff`.
3. **The plant every run flies**: the articulated vehicle, its rotor joints turned by the motors
   the USD declares. Physics steps at the core's 4 ms, one solver step each, and the policy acts every
   fifth step, at 50 Hz. Before each solver substep, Isaac Lab's state-force callback runs the CTBR mixer and
   then the core's unified `RotorPropulsion` from `nexus_uav`, in the order a run steps
   them. Isaac Lab drives no joint and applies no body wrench.
4. **`NaN` robustness**: a finite-state termination and reward sanitize, so the inevitable early-
   training crashes can't poison rsl_rl's `check_nan` and end the run.
5. **Reliable convergence**: a small entropy bonus, `GoToPPORunnerCfg.entropy_coef`, which the stock
   config ships as `0`, plus **start-state randomization** in `_reset_idx`, since the stock reset starts
   every env at the *identical* default pose. Without both, a bad seed settles into hovering in place
   and stops improving: full-length episodes, distance stuck at ~1.4 m, `success ≈ 0`. With them,
   `success → 1.0` reliably across seeds. Tunable via the config `init_*` fields and `--entropy`.

The vehicle config, `config/astro_max.py`, supplies the Astro-Max-specific bits: the robot USD, the
Forward Right Down (FRD) frame with `base_body="body_frd"` and `thrust_sign=-1`, and a custom spawner
`func`. That `func` disables the world→base `PhysicsFixedJoint` the catalog USD bakes in, which would
otherwise pin the base, so thrust moves nothing. The thrust map, `ct`, `cd`, and `rpm_max`, comes from
the rotors the USD declares, each rotor's propeller, its ESC's duty map and its motor's constants, the same
source the core uses. A
different vehicle is just another `config/<vehicle>.py`.

## Deploy, the train-to-flight round trip

The `TrainedPolicyController` example loads the exported `policy.pt`, and
[`nexus_uav/examples/controllers/policy/goto/flight.py`](../nexus_uav/examples/controllers/policy/goto/flight.py)
flies it in the **standalone** runtime. That closes the loop: train on Isaac-Lab-on-Newton → deploy on
the core. Two shared "single source of truth" pieces make it transfer with no convention change:

- **Observation**: the same `observation_from_state`, in `nexus_uav.examples._lib.observation`, builds
  the 12-D kinematic obs plus the last action, and training and deploy both call it.
- **Action and plant**: the policy's action is **CTBR**, collective thrust plus commanded body rates. The
  deploy controller runs the same mixer kernel, with the same values, into the same rotor chain on the same
  articulated vehicle. `tests/examples/test_rl_plant_parity.py` gates that the RL task and the core answer
  one command alike.

```bash
uv run --extra policy python nexus_uav/examples/controllers/policy/goto/flight.py \
  --policy .rl-artifacts/rl/exported/policy.pt   # the waypoint tour is WAYPOINTS in the script
# -> ~/.cache/nexus/logs/<stamp>-<pid>/nexus.rrd  (open with `rerun <path>`)
```

## Forest avoidance, domain randomization, and `DAgger` distillation

- **`Nexus-Quad-Forest-Direct-v0`**: `ForestAvoidanceEnv` adds procedural vertical tree trunks,
  `ContactOracle` exact 3D signed clearance and swept-volume collision termination, and batched
  `WarpCameraSensor` depth on `quad`. The `"policy"` view appends normalized depth to 16-D
  kinematics, while `"critic"` supplies nearest trunk offsets and clearances.
- **`ActionModeCfg` and `ActionAdapter`**: selects among the default `ctbr`, `srt` for single-rotor
  thrust, `force_torque`, and `velocity` setpoint control on the shared `RotorPropulsion` plant by
  setting `cfg.action_mode.mode` before `gym.make`. For non-quad `srt` airframes, set
  `cfg.action_space = num_rotors` and call `cfg.sync_derived()` so observation and critic widths
  match the rotor count.
- **`DomainRandomizationCfg` and `CurriculumCfg`**: randomizes per-episode thrust, propeller drag,
  motor torque, body mass, base-body inertia, airframe drag, 3D wind force, disturbance torque,
  observation and gravity noise, observation dropout, and command delay on `GoToEnv` and
  `ForestAvoidanceEnv`. Setting `privileged_critic=True` exposes the 7-D base privileged vector, or
  13-D when mass, inertia, airframe drag, or disturbance torque randomization is active.
  `CurriculumCfg` scales target distance, disturbance amplitude, and per-environment active obstacle
  density from an Exponential Moving Average (EMA) of completed episode success at the current level.
- **Teacher-student `DAgger` distillation**: `nexus_rl.dagger` implements pure PyTorch Dataset
  Aggregation and policy export without Isaac Lab. `scripts/rsl_rl/dagger.py` distills a trained
  `rsl_rl` teacher checkpoint from the same task into `exported/policy.pt` and Open Neural Network
  Exchange (ONNX) `exported/policy.onnx`. Policies from 16-D `ctbr` `GoTo` tasks load directly in
  `CtbrPolicyOffboard.from_onnx` and `TrainedPolicyController`. Non-`ctbr` modes (`srt`,
  `force_torque`, `velocity`) need a matching mode-aware controller rather than those CTBR
  loaders. Passing `--student_obs_dim 16` on `Nexus-Quad-Forest-Direct-v0` feeds the teacher its
  full 400-D depth view while training a 16-D CTBR kinematic student for those loaders. Default
  `Nexus-Quad-Forest-Direct-v0` exports a 400-D depth student for `TorchScript` and ONNX Runtime,
  which 12-D or 16-D `CtbrPolicyOffboard` rejects.

```bash
# Train and distill a 16-D policy compatible with CtbrPolicyOffboard.from_onnx:
uv run --project nexus-rl python nexus-rl/scripts/rsl_rl/train.py \
  --task Nexus-Quad-GoTo-Direct-v0 --num_envs 2048 --max_iterations 500 \
  --log_dir .rl-artifacts/quad_goto
uv run --project nexus-rl python nexus-rl/scripts/rsl_rl/dagger.py \
  --task Nexus-Quad-GoTo-Direct-v0 \
  --teacher_checkpoint .rl-artifacts/quad_goto/model_<iter>.pt \
  --out_dir .rl-artifacts/dagger
```
