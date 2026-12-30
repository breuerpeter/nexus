# C++ policy runtime

Self-contained C++17 runtime for Collective Thrust and Body Rates (CTBR) policies exported to Open Neural Network Exchange (ONNX) format.
It targets `amd64` containers beside PX4 Software In The Loop (SITL) and `arm64` embedded Linux boards with no Python or PyTorch dependency.

## Safety envelope

One unified `PositionGuard` arms once an armed airborne vehicle hovers in Hold inside the fence and stays latched until disarm.
Pre-streamed `SET_ATTITUDE_TARGET` frames carry slew continuity into Offboard while resetting 16-D prior actions on entry:

- 3D box fence in world Forward Left Up (FLU) meters using `--origin-xyz` from the local origin, plus vector stopping-path veto using `v^2 / (2 * a_max)`.
- Tilt, speed, action-clip, scaling, and slew limits via `--min-xyz`, `--max-xyz`, `--origin-xyz`, `--max-tilt`, `--max-speed`, `--max-brake`, `--omega-max`, `--thrust-to-weight`, `--hover-thrust`, `--action-clip`, `--max-rate-slew`, and `--max-thrust-slew`.
- Single-stream position and attitude checks, non-finite and zero-norm quaternion rejection, required `SO_TIMESTAMP` receive timestamps, cross-stream skew, and 50 ms watchdog checks cover startup and inference latency. Fallback issues MAVLink `COMMAND_LONG` Hold while preserving Return To Launch (RTL), Land, and expired-heartbeat recovery.

## Build and test

```bash
cmake -S runtime/policy_cpp -B /tmp/build-policy-cpp && cmake --build /tmp/build-policy-cpp && (cd /tmp/build-policy-cpp && ctest --output-on-failure)
```

Pass `-DONNXRUNTIME_ROOT=/path/to/onnxruntime` to also compile `nexus_policy_runner` and run ONNX Runtime C API tests.

## Multi-arch container

The `Dockerfile` pins official Microsoft ONNX Runtime C archives for `amd64` and `arm64`, checks each digest, builds `nexus_policy_runner`, and runs `ctest`:

```bash
docker build -t nexus-policy-cpp runtime/policy_cpp
```

Set `NEXUS_PX4_OFFBOARD_URL` or `NEXUS_PORT_OFFBOARD` and pass `--policy /path/to/policy.onnx` to stream over PX4 offboard User Datagram Protocol (UDP).
Pass `--sysid` to override the default derived from `NEXUS_INSTANCE`, and raise `--watchdog-s` for sub-realtime lockstep simulations.
