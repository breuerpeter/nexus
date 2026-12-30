---
description: "Install nexus and fly your first drone with PX4 in a couple of minutes."
---

# Quickstart

Install nexus and fly your first drone with PX4 in a couple of minutes.

## Requirements

The framework requires **Python 3.12** on **Linux `x86_64`**, or headless CPU on **macOS `arm64`**.
Linux runs use a **CUDA-capable GPU** when available and fall back to CPU, where a PX4 flight runs
slower than real time in the [benchmark](../reference/benchmarking.md#real-time-factor-matrix).
GPU runs and the `rtx` extra require Linux `x86_64` with a Turing-architecture or newer GPU and an
NVIDIA R580-series or newer driver, as required by Warp 1.18 and later. On macOS, the `companion`
peer needs a local `mavp2p` binary through `NEXUS_COMPANION_REF`.

## Install

From PyPI, with `uv`, which fetches Python 3.12 if the machine lacks it.
If you don't have `uv`, [install it](https://docs.astral.sh/uv/getting-started/installation/) first:

```bash
uv venv --python 3.12
uv pip install 'nexus-uav[px4,rerun]'
```

Base `nexus-uav` ships the headless physics and simulation core. Optional extras add transport,
recording, and rendering stacks on demand.
`px4` adds `pymavlink` and Docker peers for PX4 Software In The Loop (SITL), and `rerun` adds
Rerun `.rrd` recording and ULog merging.
`rtx` adds in-process RTX sensors, `policy` adds PyTorch, `examples` adds jerk-limited
trajectories, `acados` adds Nonlinear Model Predictive Control (NMPC) code generation, and `s3`
adds boto3 to fetch [`s3://` assets](your-own-assets.md#what-a-catalog-looks-like).
The `all` extra installs `px4`, `rerun`, `policy`, and `examples`.
Install the core without optional extras with `uv pip install nexus-uav`.

For development, clone the repo and sync it:

```bash
git clone https://github.com/breuerpeter/nexus.git
cd nexus
uv sync                 # install the framework
```

## Run the simulator

Run the command-line tool with a vehicle, a scene, and the `sitl` preset. `quad` is the openly licensed generic quadrotor, `empty` is flat ground, and `--preset sitl` attaches PX4 Software In The Loop (SITL):

```bash
uv run nexus run --vehicle quad --scene empty --preset sitl
```

This starts PX4 Software In The Loop (SITL) and the physics simulation, and PX4
connects back over TCP port 4560. Add `--view` to serve the Rerun recording on gRPC port 9876,
or `--log` to write it to an `.rrd` file. One command,
no second terminal. On Linux, PX4 runs in a Docker container by default, needing the `px4` extra and
Docker. The first run fetches the pinned PX4-Autopilot commit into `~/.cache/nexus/px4_sitl/`, in the
[cache root](running.md#the-cache-root), builds the small `px4-sitl` image, and builds PX4 once. On
macOS, PX4 builds and runs natively on the host by default with no container runtime, see
[PX4 as a peer](running.md#px4-as-a-peer). Set `NEXUS_PX4_BACKEND` to `docker` or `native` to
override the platform default. Set `NEXUS_PX4_SITL_REF` to the path of a PX4 checkout of your own to
fly it instead.
List the available vehicles and scenes with `uv run nexus list`, and pick a different vehicle with `--vehicle`. PX4 is the first-class flight controller, and the other
flight controllers are self-contained examples.

## Run an example

Fly the sampling Model Predictive Control (MPC) obstacle slalom with `nexus-uav[examples]` or `nexus-uav[all]` installed, then open its recording in the
[Rerun](https://rerun.io) viewer:

```bash
uv run -m nexus_uav.examples sampling_mpc
uv run rerun ~/.cache/nexus/logs/*/nexus.rrd
```

List every example with `uv run -m nexus_uav.examples --list`. Each example is zero-arg, its
configuration lives in the script, and it records an interactive `.rrd` of its flight.

## Next steps

<div class="grid cards" markdown>

-   **Fly a full SITL flight**, nexus + PX4 SITL + QGroundControl, with the
    port map and gotchas.

    [:octicons-arrow-right-24: Running](running.md)

-   **Work through the examples**: differentiable optimization, MPC, and RL.

    [:octicons-arrow-right-24: Examples](../examples/index.md)

-   **Look up the API**: `Sim`, `Loop`, and the rest of the public surface.

    [:octicons-arrow-right-24: API reference](../reference/index.md)

</div>
