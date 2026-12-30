# C++ policy runtime

Self-contained C++17 runtime for Collective Thrust and Body Rates (CTBR) policies exported to Open Neural Network Exchange (ONNX) format.
It targets `amd64` containers beside PX4 Software In The Loop (SITL) and `arm64` embedded Linux boards with no Python or PyTorch dependency.

## Safety envelope

`PositionGuard` arms when PX4 reports Offboard mode and checks every estimate and action before any `SET_ATTITUDE_TARGET` frame leaves the process:

- 3D box fence in world Forward Left Up (FLU) meters and vector stopping-path veto using `v^2 / (2 * a_max)`.
- Tilt, speed, action-range, and optional rate and thrust slew limits, configurable via `--min-xyz`, `--max-xyz`, `--max-tilt`, `--max-speed`, and `--max-brake`.
- Non-finite value, zero-norm quaternion, and 50 ms observation watchdog rejection including inference latency, with MAVLink `COMMAND_LONG` Hold fallback that preserves Return To Launch (RTL) and Land modes.

## Build and test

```bash
cmake -S runtime/policy_cpp -B /tmp/build-policy-cpp && cmake --build /tmp/build-policy-cpp && ctest --test-dir /tmp/build-policy-cpp --output-on-failure
```

Pass `-DONNXRUNTIME_ROOT=/path/to/onnxruntime` to also compile `nexus_policy_runner` and run ONNX Runtime C API tests.

## Multi-arch container

The `Dockerfile` pins official Microsoft ONNX Runtime C archives for `amd64` and `arm64`, checks each digest, builds `nexus_policy_runner`, and runs `ctest`:

```bash
docker build -t nexus-policy-cpp runtime/policy_cpp
```

Set `NEXUS_PX4_OFFBOARD_URL` or `NEXUS_PORT_OFFBOARD` and pass `--policy /path/to/policy.onnx` to stream over PX4 offboard User Datagram Protocol (UDP).
Pass `--sysid` to override the default derived from `NEXUS_INSTANCE`, and raise `--watchdog-s` when running sub-realtime lockstep simulations.
