---
description: "How to log from examples and user code: the framework logger, which routes to the console and the Rerun recording."
---

# Logging

Log from examples and user code through the framework logger, `nx.logger`, which is the standard-library logger named `nexus`:

```python
import nexus_uav as nx

nx.logger.info("reached the waypoint")
nx.logger.warning("flight degraded")
```

It always writes to the **console**, on stderr. When a recording is active, through `--log` or `--view`,
or `Sim(log=…)` or `Sim(view=…)`, it **also** tees every record into the recording as a Rerun
`TextLog`, at `sim/logs/<module>`, where `<module>` is the module that logged it. So a result shows up
in the terminal, including in headless CI where no recording exists, *and* in the `.rrd` for review.
No bare `print` needed.

The framework itself logs the same way, so example output sits alongside the framework's own
`[sim/…]` lines.

## What the recording holds

Every value with a fixed width comes from the Recorder's histories, one row per tick. Those are
each body's and joint's state, and each device signal a component writes unless declared with
`Signal(..., record=False)`: a sensor's sample, the estimate, a setpoint, or the controls.
High-bandwidth device buffers such as batched `camera_rgba` frames opt out with `record=False` to
skip staging allocation, while compact paired timestamps such as `camera_time` still record. No
component records itself: the Recorder taps the plant's state and each recorded signal's buffer. A signal's row is a record of `t`, the tick's sim time, then the
quantities the signal's type declares. Those are the fields of a struct, or one quantity named after
a value-typed signal. The active `RecordingSink` receives them in blocks through `write_block`. Each time the Recorder's
staging buffers drain, every 4096 ticks, `RerunRecordingSink` appends that block of every history to
the file as columns. A block holds each quantity's series, the base body's pose, non-base dynamic
shape poses, and the flown path. The last block goes out at
teardown. `RerunRecordingSink` logs each mesh once at construction and logs trajectory color once
statically. In single-world recordings, all-base shape batches and leaf all-base color sub-entities
attach statically to `sim/vehicle/body` so they add zero per-tick pose traffic. When a color-split
batch mixes base and non-base bodies, group 0 keeps world-frame poses so child color sub-entities on
other bodies don't inherit the base transform. A viewer that follows a live run shows each block as
it lands.

With default 4096-row drains at 250 Hz and analytic scalar sensors across about 60 series with zero
dropped rows, `RerunRecordingSink` targets a steady-state on-disk growth budget of
`RECORDING_BYTES_PER_SECOND_BOUND`. That bound is `480_000` bytes per second and regression tests
verify it. It excludes one-time static meshes, live camera or lidar `log_frame` streams, and
post-close peer ULog appends.

The loop forwards host `Image` and `PointCloud` signals to the sink through `log_frame`, so cameras
and lidar sensors stay decoupled from any recording backend. For live overlays, a component can use the
`ScopedLogger` that `RerunRecordingSink` hands it via `set_logger`, such as a guidance logging
waypoints and reference paths or a controller logging its horizon.

Every stop that reaches Python writes the recording. Teardown writes the last block and closes the
file before it closes the controller and stops the peers. SIGTERM and SIGHUP stop a run as Ctrl-C
does, and a Ctrl-C that lands during the write waits until the file closes. A stop that reaches no
handler loses the rows since the last drain, about 16 s at 250 Hz, plus the block a writer thread
still has in flight. The writer sends a block within tens of milliseconds of its drain. The loop
hands it the next one only once that block is in the file, so a stalled disk costs a second block at
most. Such a stop is a SIGKILL, the kernel ending the process for lack of memory, or a crash in native
code.

When a recording is active and an exception ends a run, the framework logs it at error level under
`sim/logs/outcome` at the last tick's sim time. It writes the row before teardown closes the file,
or appends it to the `.rrd` when the loop already finished. That covers loop exceptions, exceptions
leaving `with Sim(...)`, and failing pytest tests whose fixtures own an open `Sim` via the
auto-loaded `pytest11` plugin. Assertions log as `Failed: ...`, `RunError` as `No verdict: ...`,
and other exceptions as `Error: <type>: ...`. Interrupts and pytest skip or expected-failure
outcomes emit no row. Each exception logs once per run even across loop, `Sim.__exit__`, and pytest.

## Entity paths

A row's entity path names who wrote it. It has three parts, in this order:

1. The process: `sim`, the name of a peer's folder under `nexus_uav/_src/peers/`, or `real` for the source flight ULog appended by `nexus_uav.px4.replay`.
2. The component's role folder, as the source tree names it: `vehicle/sensors`,
   `vehicle/controllers` or `guidance`.
3. The instance: the name of the prim that declares it, in lower case. A component a script builds
   with no prim goes by its own `name`, else by the name of its class.

For example, `sim/vehicle/sensors/imu` says that the sim wrote the row, that a sensor produced it,
and that the instance is `imu`. A vehicle's Universal Scene Description (USD) file, the source tree,
and the recording read the same.

A component names only its own row, such as `horizon` or `reference`. The loop resolves the
component's path once, when it wires the component, and puts that path before the row's name. A
signal's row takes the signal's name. The Recorder keeps a device signal's history at
`sim/<path>/<signal>`, with one child per quantity. A component logs a value with no fixed width
at the same row, a camera's frames at `sim/vehicle/sensors/<name>/camera`.

A path says who wrote a row. It doesn't say where the row sits in space: the row's transform does.
A camera at `sim/vehicle/sensors/<name>` rides the vehicle through one static transform that names
the body's frame as its parent. The camera's pose parent reads from its transform, not from its
path.

| Path | Rows |
|---|---|
| `sim/logs/<module>` | The log records of one module |
| `sim/run/settings`, `sim/run/profile`, `sim/run/rtf` | The run's settings, its end-of-run profile and its live Real Time Factor (RTF) |
| `sim/vehicle/body` | The base body's pose, every tick |
| `sim/vehicle/body/<name>/<field>` | A body's recorded series, `position`, `orientation`, `linear_velocity` and `angular_velocity`: the plant writes its outputs under `vehicle`, named `body/<name>` |
| `sim/vehicle/joints/<name>/<field>` | A joint's recorded series, `q` and `qd`: the plant's output `joints/<name>` |
| `sim/<path>/<signal>/<field>` | A signal's recorded series, one per quantity, under its writer's path: `sim/vehicle/sensors/imu/imu/accel`, `sim/vehicle/controllers/<name>/controls/controls` |
| `sim/vehicle/sensors/<name>` | A camera's frustum |
| `sim/vehicle/sensors/<name>/camera`, `.../thermal_camera`, `.../lidar` | A camera's frames, a thermal camera's frames, or a lidar's points: the signal logged live |
| `sim/vehicle/controllers/<name>/<row>` | A controller's own rows, such as its `horizon` |
| `sim/vehicle/trajectory` | The flown path |
| `sim/guidance/<name>/waypoints/wp_<i>`, `sim/guidance/<name>/reference` | A guidance's mission: its waypoints and its tracked reference |
| `sim/model/shapes/…` | Each shape's mesh once. All-base batches and leaf base color groups attach statically to `sim/vehicle/body`. Other dynamic shapes take world poses from body histories |
| `<peer>/logs` | A peer's own rows, under the name of its folder. PX4's flight log, which the peer appends at teardown: `px4_sitl/logs/vehicle` and the rest of what [ulog-rrd](https://github.com/breuerpeter/ulog-rrd) draws in 3D, its text log at `px4_sitl/logs/log`, and each topic as a series under `px4_sitl/logs/timeseries` |
| `px4_sitl/comparison/*` | World-frame PX4 comparison series extracted at teardown: `estimate_position`, `setpoint_position`, and `flight_mode` |
| `real/logs` | Source flight ULog appended by `nexus_uav.px4.replay` beside `px4_sitl/logs` when `log=True` on the replay timeline and vehicle origin |

## Default viewer layout

The default Rerun blueprint puts the live RTF readout over the 3D `Scene` on the top left, and `Logs`, `Settings`, and `Profile` on the top right. The full-width bottom row holds `Physics`, `Sensors`, and any other recorded role. Components and peers extend that layout through optional `recording_blueprint_tabs`, `recording_scene_exclusions`, and `recording_series` hooks, and can set `recording_file_only = True` for file-only teardown data. In file recordings with `log=True`, an active PX4 Software In The Loop (SITL) peer adds a `PX4` tab containing `Truth vs. PX4` and `ULog` views from `ulog_rrd.views("px4_sitl/logs")`, appended at teardown beside PX4's estimated vehicle in the 3D `Scene`. Live serve sessions with `view=True` and runs without that peer keep the standard tabs unchanged.

## Custom recording sinks

Pass any `RecordingSink` implementation through `Sim(..., sink=...)` to receive
run metadata, Recorder history blocks, and sensor frames without loading Rerun. With `log=False`,
`view=False`, and `sink=None`, a headless run never imports `rerun`.

::: nexus_uav.logger

::: nexus_uav.RecordingSink

::: nexus_uav.RerunRecordingSink
