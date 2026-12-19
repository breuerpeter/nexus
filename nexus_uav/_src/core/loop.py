"""The fixed-order, deterministic loop.

A tick is an ordered ring of stages, per docs/design/execution.md. Every component states its
per-tick work as a list of ``Stage``: a device stage joins a CUDA graph, a host stage runs between
graph replays. The loop lays the stages out in the canonical order, clock -> [clear -> the command elements
-> the actuators -> the force elements -> step] per physics substep -> state -> sensors -> estimator -> guidance ->
controller -> record, and cuts the ring at its host stages, so each maximal run of device stages becomes
one CUDA graph, the Real Time Factor (RTF) lever, and the host stages run between replays. The physics
step opens a tick, so every row the tick records describes the state at the tick's time. One partition
and one loop serve every arrangement: PX4, whose ``exchange`` host stage blocks on its peer, a Model
Predictive Control (MPC) solver that runs on the host, and a device-native Proportional Integral
Derivative (PID) law whose whole ring is one graph. On a CPU device (``--device cpu``) the same segments run
stage by stage alongside native float64 MuJoCo-C (``use_mujoco_cpu=True``), which is bit-exact across CPU runs.
On CUDA (``--device cuda``) physics steps float32 ``mujoco-warp`` inside captured graphs and is tolerance-gated,
so capture is an RTF optimization layered over the same component semantics.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import warp as wp

from nexus_uav._src.diagnostics import diagnostics

from .clock import DeviceClock
from .errors import RunError
from .interfaces import Stage, Tick
from .interrupts import hold_interrupts, stop_signals
from .logging import logger
from .ports import PortMap
from .profiling import LoopProfiler
from .schema import Image, PointCloud, PoseTwist
from .signals import HostBuffer, Signal, _declared, wire
from .stages import SUBSTEP_ROLES, TICK_ROLES, Bound, build_ring, partition, plan_line, start_stages

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    import newton

    from nexus_uav._src.peers import Peer
    from nexus_uav._src.recording import Recorder

    from .interfaces import Clock, Component, Physics
    from .sink import RecordingSink


def _on_cuda() -> bool:
    """Whether the active Warp device captures graphs: a CUDA device."""
    return bool(wp.get_device().is_cuda)


def _instance(component) -> str:
    """A component's instance name, the leaf of its path: its ``name``, else its class's name."""
    return str(component.name or type(component).__name__)


def _label(component) -> str:
    """How an error names a component: its instance name, then its class when the two differ, as
    ``controller (Px4MavlinkController)``.
    """
    name, cls = _instance(component), type(component).__name__
    return name if name == cls else f"{name} ({cls})"


def _peer_name(peer) -> str:
    """A peer's name, which is optional: its ``name``, else its class's name."""
    return str(getattr(peer, "name", None) or type(peer).__name__)


# The folder each role's components record under, below the sim's root, as the source tree names it: a
# component's path is its role's folder, then its instance name. The loop end of a peer's inputs records nothing.
ROLE_FOLDERS = {
    "command": "vehicle/commands",
    "actuator": "vehicle/actuators",
    "force": "vehicle/forces",
    "estimator": "vehicle/estimators",
    "guidance": "guidance",
    "controller": "vehicle/controllers",
    "sensor": "vehicle/sensors",
}


class _DeferredScope:
    """Buffers scoped overlay calls made before a waiting sensor lets ``on_start`` run."""

    def __init__(self, path: str, *, debug: bool = False) -> None:
        self.path = path
        self.debug = debug
        self._calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str):
        def _record(*args, **kwargs):
            self._calls.append((name, args, kwargs))

        return _record

    def flush(self, target) -> None:
        for name, args, kwargs in self._calls:
            getattr(target, name)(*args, **kwargs)
        self._calls.clear()


class Loop:
    """Fixed-order, deterministic per-tick driver over typed component boundaries.

    Runs the ring of stages every component states, actuate and step -> sensors -> estimator -> guidance ->
    controller -> record, per docs/design/execution.md. Before any stage runs, it wires the signals the stages
    declare: each input meets the one output of its name, and a pair that disagrees on the type or
    the shape stops the run. On a CUDA device each maximal run of device stages
    replays as one CUDA graph and the host stages run between replays; on a CPU device the same
    segments run stage by stage. The partition is component-agnostic: it reads each stage's stated
    kind, never a component's type.

    Attributes:
        sensors: The configured sensors as a ``list``, because the constructor copies the
            ``sensors`` iterable, each reading the live ``newton.State`` per tick.
        run_stats: Set when a run finishes: ``{"control_steps", "rtf",
            "full_rtf"}``: total control steps, the steady-window real-time factor,
            sim-time advanced / wall-time, post-warmup and compilation-free, and
            the full RTF including warmup/compile. Missing until ``run()`` has looped.
    """

    def __init__(
        self,
        *,
        clock: Clock,
        physics: Physics,
        sensors: Iterable[Component],
        controllers: Iterable[Component],
        estimators: Iterable[Component] = (),
        guidances: Iterable[Component] = (),
        commands: Iterable[Component] = (),
        forces: Iterable[Component] = (),
        actuators: Iterable[Component] = (),
        links: Mapping[str, object] | None = None,
        peers: Iterable[Peer] = (),
        peer_inputs: Iterable[Component] = (),
        connections: Iterable[tuple[Component, str, Component]] | None = None,
        sink: RecordingSink | None = None,
        recorder: Recorder | None = None,
        on_tick: Callable[[newton.State, float, int], None] | None = None,
        preroll_timeout: float = 2.0,
        exchange_timeout: float = 2.0,
        max_steps: int | None = None,
        physics_substeps: int = 1,
        settings: dict | None = None,
    ):
        """Wire the components and run options into a single tick driver.

        Args:
            clock: Simulation clock. ``advance()`` advances and returns the sim
                time ``t``; ``dt`` is the control timestep; ``throttle()`` paces the
                loop to wall-time, a no-op unless real-time throttling is on.
            physics: Physics component. ``reset()`` builds and settles the vehicle at
                the North East Down (NED) origin and returns the initial state; its ``clear``
                and ``step`` stages zero the shared ``body_f`` and integrate: collide + solver step
                + double-buffer.
            sensors: Iterable of sensors, each a device stage that writes its sample to a signal of its
                own type, or a host stage for a sensor whose work leaves the process. Stored as a list.
            controllers: The controllers, one or more, in the order their stages run: each one's stages write
                its own controls, which a command element or an actuator reads. With two or more, each reader
                names its controller by a connection. One with a peer reads ``attached`` false until the peer
                dials in, which holds the sim clock, as any component that waits on a peer does.
            estimators: The estimators, for a guidance or a controller that reads the vehicle's state:
                their stages run each tick after the sensors' and before the guidances', and each writes
                its estimate, the base body's pose and twist, which a guidance and a controller read in
                place of the physics state. A run whose guidance or controller reads the estimate fails
                without one. The loop reads the list when it builds the ring, at the first step, so a flight
                can add one before then. Empty for PX4, whose estimator runs in its peer.
            guidances: The guidances, for a controller that reads a setpoint: their stages run each
                tick after the estimators' and before the controllers', and read the vehicle's
                position from the estimate. A guidance holds no controller: its
                stage writes the setpoint signal a controller reads, so the controller reads a new
                setpoint on the tick the guidance writes it. Its stage marks the tick done when its
                mission is over, which ends the run. A flight can also add one to the list
                before the first step. Empty for PX4, which flies its own missions.
            commands: The command elements: each turns the controls a controller writes into a signal
                the chain takes on, the rotors' ESCs' terminal voltage, in its device stages.
            actuators: The actuators: each turns a signal into torque on a joint, the rotors' motors into
                ``control.joint_f``, in its device stages, after the command elements.
            forces: The force elements: each adds its body wrenches to the shared ``state.body_f``
                from the current state, the propellers' thrust and drag, in its device stages.
            links: What the run made for the names a class requires, by name, such as the render stage the RTX
                sensors require under ``ovrtx``, or a peer's link: the loop hands a component
                the links of the peers its ``requires`` names when it connects it, and fails a component
                that requires a peer with no link here. ``None`` holds no link.
            peers: The peers the build started for this run, for example the PX4 Software In The
                Loop (SITL) container. The loop stops each when the run ends, whether it ran out,
                stopped early or never stepped; it starts none, since a peer boots while the build
                goes on.
            peer_inputs: The loop end of each declared peer's wired inputs, a
                :class:`~nexus_uav._src.core.peer_inputs.PeerInputs` per peer the vehicle plugs a writer into:
                its one host stage runs after every writer of the tick, in the ``link`` role, and hands the peer
                each value. The builder makes them from the vehicle's connections; empty for a run that wires
                none.
            connections: Quadruples of a reader, an input's name, the writer it reads that input from and
                the name of the writer's output, which the build resolves from the vehicle's
                ``nexus:inputs:`` relationships: where more than one component writes a signal, a reader
                takes the one its connection names, and a reader of a body's or joint's prim takes that
                output of the plant. An input of the vehicle's pose type that no component writes and no
                connection names takes the plant's base body. ``None`` connects nothing.
            sink: Optional :class:`~nexus_uav.RecordingSink` receiving history blocks, sensor
                frames, and lifecycle events. ``None`` disables recording for top speed.
            recorder: The run's :class:`~nexus_uav._src.recording.Recorder`, which keeps every row of
                each device signal a component writes, the plant's outputs among them. The loop reads the
                attribute at the first step, so a host can set it after construction; ``None`` records nothing.
            on_tick: Optional post-step observer called as ``on_tick(state, t, steps)``
                after recording: an output-only hook for demos and tests to read the live state,
                for example to capture a trajectory.
            preroll_timeout: Seconds to wait for a peer to dial in, and again for its first answer,
                before raising ``RunError``.
            exchange_timeout: Per-tick timeout in seconds for the blocking
                ``controller.exchange`` in the steady loop.
            max_steps: Bound on control steps for the steady loop. ``None`` runs until
                a controller ends the run, the PX4 default, or a guidance's mission is over; a
                finite run, test/demo/episode, sets it.
            physics_substeps: Physics steps per control exchange, zero-order-hold over
                finer physics, cf. multi-rate. ``1`` is lockstep, the PX4 default;
                ``>1`` lets a policy control at a coarse rate over finer integration.
            settings: The run's effective configuration as plain data, what a caller reads
                back to know what flew and what the viewer's Settings tab shows: the build
                passes the tested-config receipt. ``None`` records nothing.
        """
        self.clock = clock
        self.physics = physics
        self.commands = list(commands)
        self.actuators = list(actuators)
        self.forces = list(forces)
        self.sensors = list(sensors)
        self.controllers = list(controllers)
        # The loop reads both lists when it builds the ring, at the first step, so a flight can add to them.
        self.estimators = list(estimators)
        self.guidances = list(guidances)
        self.links = dict(links or {})
        self.peers = list(peers)
        self.peer_inputs = list(peer_inputs)
        self.connections = list(connections or ())
        self.run_stats: dict = {}  # set when a run finishes; empty until then
        self._connected: list = []  # the components the run connected, which the teardown closes
        # The single recording switch: a RecordingSink or None for top headless speed.
        self.sink = sink
        self._sink_started = False
        self._suppress_sink_errors = False
        self._frame_signals: list[tuple[object, str, Signal]] = []
        self._frame_writes: dict[str, int] = {}
        self._sensor_meta: dict[int, dict] = {}
        # Each component's path under the sim's root, resolved once, where the loop wires it: its role's
        # folder, then its instance name. A recorded row's path starts with it, a signal's history sits
        # under it, so two components of one role that share a name fail the build. Physics is a fixed
        # part, not a component: the plant's outputs sit under `vehicle`, and it logs nothing itself.
        self._paths = {id(physics): "vehicle"}
        # The loop hands each component a scoped overlay view for its path when the active sink provides one, so no
        # call site names an entity; None when off, the single switch. A component logs a value with no
        # fixed width live, in its own code: a guidance its markers at a mission event, an MPC
        # controller its horizon when it refreshes, a camera its frames. The scene and every fixed-width
        # value come from the Recorder's histories, which the loop writes a block at a time.
        self._loggables: list = []
        self._wire_paths()
        # Live-RTF anchors, wall and sim: a rolling window the width of the ~1 s emission interval.
        # Distinct from _last_log_t, the sim-time scene decimation, and from run_stats' post-hoc RTF.
        self._rtf_wall_prev: float | None = None
        self._rtf_sim_prev = 0.0
        # The peers that keep their own wall clock, which only a run paced at 1 keeps up with: the loop warns
        # once when its live real-time factor falls below 0.95, since pacing can't stop it falling behind.
        self._free_peers = [_peer_name(peer) for peer in self.peers if getattr(peer, "clock", None) == "free"]
        self._pace_warned = False
        # The Recorder records everything itself: every device signal a component writes, the plant's
        # outputs among them, which the loop hands it once it wires the ring. Its taps are device launches in the record
        # stage, so recording never adds a host stage. The loop reads the attribute at the first step, so
        # `Sim` can hand a self-assembled loop its Recorder after construction.
        self.recorder = recorder
        self._written = 0  # rows of every history written to the sink so far
        # Every signal a component writes, device and host, by its path: the writer's path then the signal's
        # name, as its history's key. The loop fills it once it wires the ring, and a script reads a live value
        # through it.
        self.signals: dict[str, Signal] = {}
        # Hosting hooks; Sim drives these. on_tick is the per-tick observer,
        # post-step, fired as on_tick(state, t, steps) after recording: a demo and test hook to read the
        # live state, output-only. _stop is the cooperative teardown the host sets to end the steady loop.
        self.on_tick = on_tick
        self._stop = False
        # The tick generator backing run()/step(), lazily created on the
        # first step(), None between runs. run() exhausts it; Sim.step() advances it one tick.
        self._ticks_iter = None
        self._stepped = False  # a first step() ran, or close() tore down a run that never stepped
        self.preroll_timeout = preroll_timeout
        self.exchange_timeout = exchange_timeout
        # Bound the steady loop; None = run until a controller ends it, the PX4 default.
        # A controller with no peer, for example the trained policy, never returns None, so a
        # finite run, test/demo/episode, sets this.
        self.max_steps = max_steps
        # Physics steps per control exchange, zero-order-hold control over finer physics,
        # cf. multi-rate: 1 = lockstep, the PX4 default. >1 lets a policy control at a
        # coarse rate, for example 50 Hz, over finer physics integration, matching its training.
        self.physics_substeps = int(physics_substeps)
        self.settings = settings
        # The tick's sim time on the device, which the ring's first stage advances and the record stage stamps.
        self._device_clock = DeviceClock(self.clock.dt)

    # -- component-owned logging --------------------------------------------------
    def _scoped(self, path: str):
        """Return the sink's scoped overlay view for ``path``, or ``None`` when off or unsupported."""
        scoped = getattr(self.sink, "scoped", None)
        return scoped(path) if callable(scoped) else None

    def _wire_paths(self) -> None:
        """Resolve the path of each component the loop hasn't wired yet, its role's folder then its instance
        name, and hand it any scoped overlay view. At construction, and again at the first step, since a flight can
        add an estimator or a guidance after construction.

        Raises:
            ValueError: Two sensors, estimators, guidances or controllers share a name; the message names the
                role and the class of each. The builder checks the same for the sensors a vehicle declares, and
                names their prims. The elements of a substep role on one body share its name by design.
        """
        roles = self.roles()
        for role, folder in ROLE_FOLDERS.items():
            first: dict[str, object] = {}
            for component in roles[role]:
                name = _instance(component)
                if name in first and role not in SUBSTEP_ROLES:
                    declared = [type(c).__name__ for c in (first[name], component)]
                    raise ValueError(
                        f"{role}s {declared[0]} and {declared[1]} share the name {name!r}: a recorded row's path "
                        f"ends in its {role}'s name, so name one apart"
                    )
                first[name] = component
                if id(component) not in self._paths:
                    self.add_loggable(component, f"{folder}/{name}")

    def add_loggable(self, component, path: str) -> None:
        """Register a component and hand it any scoped overlay view for ``path``, the component's path
        under the sim's root: ``_logger``, None when off, the gate for its event-driven logging. Idempotent.
        """
        if component not in self._loggables:
            self._loggables.append(component)
        self._paths[id(component)] = path
        component.set_logger(self._scoped(path))

    # -- recording, the read-side twin of logging -----------------------------------
    def _tap_signals(self, ring: list[Bound]) -> None:
        """Key every signal a component's stage writes by its path, the writer's path then the signal's name, and
        hand the Recorder each device one, so it registers one history each. After the loop wires the ring and
        before the start, so every history's buffer exists before any capture. The loop's own clock has no
        path, so its ``time`` keeps no history: every row carries the tick's time.
        """
        self._frame_signals, self._frame_writes = [], {}
        seen: set[int] = set()
        for bound in ring:
            path = self._paths.get(id(bound.component))
            if path is None or id(bound.stage) in seen:  # the ring repeats the stages of each physics substep
                continue
            seen.add(id(bound.stage))
            for signal in bound.stage.writes:
                full = f"{path}/{signal.name}"
                self.signals[full] = signal
                if signal.device and self.recorder is not None:
                    self.recorder.tap(path, signal, source=type(bound.component).__name__)
                elif not signal.device and signal.type in (Image, PointCloud):
                    self._frame_signals.append((bound.component, full, signal))
                    buf = signal.buffer
                    self._frame_writes[full] = buf.writes if isinstance(buf, HostBuffer) else 0

    def _start_sink(self) -> None:
        """Tell the recording sink once components connect and sensor descriptors exist."""
        if self.sink is None:
            return
        self._sensor_meta = {}
        descriptors = []
        for sensor in self.sensors:
            meta = sensor.recording_metadata()
            if meta is not None:
                entry = {**meta, "path": self._paths[id(sensor)]}
                self._sensor_meta[id(sensor)] = entry
                descriptors.append(entry)
        self.sink.on_start(settings=self.settings, sensors=descriptors)
        self._sink_started = True

    def _forward_frames(self, *, suppress_errors: bool = False) -> None:
        """Forward newly written camera frames and point clouds to the active recording sink."""
        if self.sink is None or not self._sink_started or not self._frame_signals:
            return
        for component, full, signal in self._frame_signals:
            buf = signal.buffer
            if isinstance(buf, HostBuffer) and buf.writes != self._frame_writes.get(full, 0):
                self._frame_writes[full] = buf.writes
                if buf.value is not None:
                    try:
                        self.sink.log_frame(full, buf.value, metadata=self._sensor_meta.get(id(component)))
                    except Exception as exc:
                        if not suppress_errors:
                            raise
                        logger.warning(f"forwarding frame {full} to recording sink failed ({exc})")

    def _default_links(self, ring: list[Bound]) -> list[tuple]:
        """The links a reader with no connection takes by default: for an input of the vehicle's pose type that
        no component writes, the plant's base body output, ``body/<label>``, so a component that reads the
        vehicle's pose, the passthrough estimator or PX4's ground truth, needs no connection on its prim, and a
        run that hands its estimator over with no prim, as the examples do, reads the base body. A connection on
        the reader's prim overrides it. The builder resolves the writer on a reader's own prim, since the loop
        knows no prim.
        """
        writes, reads = _declared(ring)
        named = {(id(reader), name) for reader, name, *_ in self.connections}
        return [
            (bound.component, name, self.physics, f"body/{self.physics.base_body}")
            for name, readers in reads.items()
            if name not in writes
            for bound, signal in readers
            if signal.type is PoseTwist and (id(bound.component), name) not in named
        ]

    def _record_tick(self) -> None:
        """The record stage: the Recorder snapshots every tapped signal into its history, stamped with the
        device clock's time. A device stage, no D2H, so it replays with its graph. A no-op with no Recorder,
        leaving that graph the same byte for byte.
        """
        if self.recorder is None:
            return
        self.recorder.record(self._device_clock.time.buffer)

    def _commit(self) -> None:
        """Count the row the record stage wrote this tick. When that fills the staging buffers, the
        Recorder drains them onto its host blocks, and the sink writes the drained block.
        """
        if self.recorder is None:
            return
        block = self.recorder.commit()
        if block is not None and self.sink is not None and self._sink_started:
            with hold_interrupts():
                start = self._written
                self._written = block[1]
                self.sink.write_block(self.recorder.histories, start, block[1])

    def _begin_log(self, t) -> None:
        """Set the shared ``time`` timeline once at the start of each tick, right after the clock advances
        and BEFORE ``exchange``, so every component's overlay this tick, the controller's horizon in
        ``exchange``, the guidance's markers in its stage, physics' scene, lands at the same timestamp,
        and no component touches ``set_time`` itself. A no-op when not recording or before ``on_start``.
        """
        if self._sink_started and callable(set_time := getattr(self.sink, "set_time", None)):
            set_time(float(t.sim_time))

    def _log_rtf(self, st: float) -> None:
        """Take the live real-time factor ~1 Hz wall-clock: sim seconds over wall seconds since the
        last reading, a rolling window exactly one interval wide. Only completed ticks reach
        this call, so a stalled exchange shows as a *low* next reading, not a live countdown. The reading
        goes to the recording when there is one, and a run with a free-running peer warns once when it
        falls below 0.95, naming the peer: sim time then trails that peer's wall clock.
        """
        log_rtf = getattr(self.sink, "log_rtf", None)
        has_rtf = callable(log_rtf)
        if not has_rtf and (not self._free_peers or self._pace_warned):
            return
        now = time.monotonic()
        if self._rtf_wall_prev is None:
            self._rtf_wall_prev, self._rtf_sim_prev = now, st
            return
        wall = now - self._rtf_wall_prev
        if wall < 1.0:
            return
        rtf = (st - self._rtf_sim_prev) / wall
        if has_rtf:
            log_rtf(rtf)
        if self._free_peers and rtf < 0.95 and not self._pace_warned:
            self._pace_warned = True
            logger.warning(
                f"the live real-time factor fell to {rtf:.2f}, and {' and '.join(self._free_peers)} runs free on "
                "its own clock: sim time now trails it"
            )
        self._rtf_wall_prev, self._rtf_sim_prev = now, st

    def _close_logs(self) -> None:
        """Teardown: flush pending frames and staged history rows, *then* stop the sink so every row lands
        before the recording finalizes. When ``on_start`` never completed, skip ``write_block`` and
        ``on_stop`` and call an optional ``close()`` cleanup hook instead. When teardown runs after a
        run error, log sink cleanup failures instead of masking the originating exception.
        """
        if self.sink is None:
            return
        suppress_errors = self._suppress_sink_errors
        if not self._sink_started:
            if callable(close := getattr(self.sink, "close", None)):
                try:
                    close()
                except Exception as exc:
                    if not suppress_errors:
                        raise
                    logger.warning(f"closing recording sink failed ({exc})")
            return
        stats = self.run_stats  # empty until a run has looped
        sim_time = self.clock.now().sim_time if stats else None
        write_error: Exception | None = None
        try:
            self._forward_frames(suppress_errors=True)
            if self.recorder is not None:
                pending = self.recorder.recorded_rows()
                if pending > self._written:
                    start = self._written
                    self._written = pending
                    try:
                        self.sink.write_block(self.recorder.histories, start)  # the last block: the staged rows
                    except Exception as exc:
                        if suppress_errors:
                            logger.warning(f"flushing final recording block failed ({exc})")
                        else:
                            write_error = exc
        finally:
            self._sink_started = False
            try:
                self.sink.on_stop(stats=stats or None, sim_time=sim_time)
            except Exception as exc:
                if suppress_errors or write_error is not None:
                    logger.warning(f"stopping recording sink failed ({exc})")
                else:
                    raise
        if write_error is not None:
            raise write_error

    def _record_rtf(self, steps: int, t0: float, t_warm: float | None, steps_warm: int) -> None:
        """Stamp ``run_stats`` and log the live RTF, the sim speed, sim-time advanced / wall-time,
        shared by the eager and captured loops. The steady window, post-``warmup_steps``, excludes lazy
        kernel compilation + initial settle; the full RTF, including warmup/compile, lands alongside.
        For the decoupled PX4 flight this is the speed *with* PX4 in the lockstep loop.
        """
        now = time.monotonic()
        dt = self.clock.dt
        full_rtf = round(steps * dt / (now - t0), 3) if now > t0 else 0.0
        if t_warm is not None and now > t_warm:
            rtf = round((steps - steps_warm) * dt / (now - t_warm), 3)
            window = steps - steps_warm
        else:  # never reached the warmup window
            rtf, window = full_rtf, steps
        self.run_stats = {"control_steps": steps, "rtf": rtf, "full_rtf": full_rtf}
        if steps:
            logger.info(
                f"sim RTF {rtf:.2f}x (steady, over {window} steps); full {full_rtf:.2f}x incl. warmup/compile",
                extra={"console_only": True},  # in-viewer this lives in the RTF pane + Profile tab
            )

    def _make_profiler(self, label: str) -> LoopProfiler:
        """Always-on loop profiler, integer-ns marks, noise at 250 Hz. The shared ``--profile``
        flag, ``diagnostics.profile``, adds periodic reports; ``--trace <path>`` buffers a
        Chrome/Perfetto trace exported at the end of the run.
        """
        deep = diagnostics.profile
        prof = LoopProfiler(
            label,
            dt=self.clock.dt,
            report_every_s=5.0 if deep else 0.0,
            trace_path=diagnostics.trace,
        )
        return prof

    def stop(self) -> None:
        """Cooperatively end the steady loop; checked at the top of each tick.

        ``Sim`` sets this to tear a run down: its lifecycle verb. Takes effect within one ``exchange_timeout``, since the loop might be
        waiting in ``controller.exchange``.
        """
        self._stop = True

    def _ticks(self):
        """The single execution path, as a generator that yields once per control tick, driving both
        ``run()``, which exhausts it, and ``Sim.step()``, which advances it one tick.

        Resets physics, which builds and settles the vehicle at the NED origin, builds the ring of
        stages and partitions it, runs the start over the settled state at sim time zero, which records the
        first row, captures each device segment on CUDA, waits for a peer to dial in, then loops. Every
        controller advances one tick per ``next()``, but the first, which runs a peer's preroll ticks too.
        Teardown, logs, controller
        and peers, runs in the ``finally``, whether the generator runs out, on run to
        completion, raises, on a peer lost, or closes early, via :meth:`close` on ``stop()`` mid-step.
        The live RTF lands in ``run_stats``. For the span of the run SIGTERM and SIGHUP end it as
        Ctrl-C does, so each reaches this teardown.
        """
        with stop_signals():
            yield from self._run()

    def _run(self):
        run_failed = False
        try:
            # Inside the try from the first line: the peers started at build, so a reset or a peer start that
            # fails must still reach the `finally`, which stops them, and from the connect on the controller owns
            # a live peer too, the PX4 container it launches.
            state = self.physics.reset()  # build + settle the vehicle at the NED origin
            record = Stage("record", "device", lambda tick: self._record_tick())
            self._wire_paths()  # here too, since a flight can add an estimator or a guidance after construction
            ring = build_ring(
                clock=self._device_clock,
                physics=self.physics,
                roles=self.roles(),
                record=record,
                substeps=self.physics_substeps,
            )
            self._check_estimator(ring)
            # Every signal a stage declares gets its buffer before any stage runs.
            wire(ring, [*self.connections, *self._default_links(ring)])
            self._tap_signals(ring)  # every written signal by its path, and one history per device one
            self._check_guidance(ring)
            segments = partition(ring)
            captured = _on_cuda()
            logger.info(plan_line(segments, captured))
            tick = Tick(
                state=state,
                t=self.clock.now(),
                dt=self.clock.dt / self.physics_substeps,
                period=self.clock.dt,
                timeout=self.exchange_timeout,  # the start's host stages wait on a peer no longer than a tick's
                base=getattr(self.physics, "base_index", 0),  # a physics that finds none has body 0 as base
                control=getattr(self.physics, "control", None),  # the control inputs a command element writes
            )
            self._device_clock.set(tick.t)
            # A component attached from the start has no peer: it connects first, which reserves its
            # device buffers before the start. One that waits on a peer connects after the capture,
            # so every kernel the loop launches has loaded before the peer is up: from the moment PX4
            # dials in, it logs a ``poll timeout`` error for each second of wall time that brings no
            # message. The component's own ``attached`` says which.
            components = self.components()
            self._owners = {id(b.stage): b.component for b in ring}
            waiting = [c for c in components if not c.attached]
            waiting_sensors = any(any(s is w for w in waiting) for s in self.sensors)
            deferred_scopes: list[tuple[object, _DeferredScope]] = []
            if waiting_sensors and self.sink is not None and callable(getattr(self.sink, "scoped", None)):
                debug = bool(getattr(self.sink, "debug", False))
                for comp in self._loggables:
                    if (path := self._paths.get(id(comp))) is not None:
                        proxy = _DeferredScope(path, debug=debug)
                        comp.set_logger(proxy)
                        deferred_scopes.append((comp, proxy))
            for c in components:
                if not any(c is w for w in waiting):
                    c.connect(self._links_for(c))
                    self._connected.append(c)
            if not waiting_sensors:
                self._start_sink()
            # The start: the ring without the clock and the physics substeps, once, over the settled state at
            # sim time zero, so the first tick's step applies the controls it computes and its row is the first.
            # The log opens at the settled state's time, so the markers a guidance logs here sit on the timeline.
            self._begin_log(tick.t)
            failed = False
            try:
                for st in start_stages(ring, waiting):
                    st.run(tick)
                self._commit()
            except BaseException:
                failed = True
                raise
            finally:
                self._forward_frames(suppress_errors=failed)
            graphs = self._capture(segments, tick) if captured else None
            for c in waiting:
                c.connect(self._links_for(c))  # bind the peer's port and start listening
                self._connected.append(c)
            if waiting_sensors:
                self._start_sink()
                self._begin_log(tick.t)
                for comp, proxy in deferred_scopes:
                    real = self._scoped(proxy.path)
                    comp.set_logger(real)
                    if real is not None:
                        proxy.flush(real)
                self._forward_frames()
            self._attach(ring, tick, waiting)
            yield from self._loop(segments, graphs, tick, waiting)
        except GeneratorExit:
            raise
        except BaseException:
            run_failed = True
            raise
        finally:
            self._teardown(suppress_errors=run_failed)

    def _teardown(self, *, suppress_errors: bool = False) -> None:
        """The recording first: write the last block of every history and close the file, with a stop
        that lands meanwhile held until the file closes, then close the controller and stop the
        peers. The recording is what a failed run is *for*, so a controller or a peer that raises on
        the way out never costs it, and a second Ctrl-C never cuts it.
        """
        try:
            self._suppress_sink_errors = self._suppress_sink_errors or suppress_errors
            try:
                with hold_interrupts():
                    self._close_logs()
            finally:
                self._suppress_sink_errors = False
        finally:
            try:
                self._close_components()
            finally:
                self._stop_peers()
                self._record_peers()

    def _peer_report(self) -> str:
        """What each peer the run started says about itself, as a clause to end an error with: the files it leaves,
        such as its console log, each after the peer's name, then its own error lines, one a line after the peer's
        name; empty for a run whose peers leave neither. A peer's ``name``, its ``artifacts`` and its ``errors`` are
        optional, so a peer with no name goes by its class's, and an artifact the peer didn't write, ``None``, names
        no file.
        """
        files = [
            f"{_peer_name(peer)}'s {key} {path}"
            for peer in self.peers
            for key, path in getattr(peer, "artifacts", dict)().items()
            if path is not None
        ]
        said = [f"\n{_peer_name(peer)}: {line}" for peer in self.peers for line in getattr(peer, "errors", list)()]
        return ("; see " + ", ".join(files) if files else "") + "".join(said)

    def _check_peers_alive(self, names: str | None = None, *, confirm: bool = False) -> None:
        """Fail the run at once when a peer the run started has exited or lost monitoring, during setup or mid-run.

        With ``confirm=True``, calls ``confirm_alive()`` on peers that define it so container watchers perform one
        bounded fresh check before the run declares clean completion.

        Raises:
            RunError: A peer exited or lost monitoring; the message names it and ends with the report of every peer.
        """
        failed = [
            peer
            for peer in self.peers
            if not (
                peer.confirm_alive() if confirm and callable(getattr(peer, "confirm_alive", None)) else peer.alive()
            )
        ]
        if not failed:
            return
        when = f"while {names} waited on it" if names else "mid-run"
        lost = [_peer_name(peer) for peer in failed if getattr(peer, "lost_reason", None)]
        exited = [_peer_name(peer) for peer in failed if not getattr(peer, "lost_reason", None)]
        parts = []
        if exited:
            parts.append(f"{' and '.join(exited)} exited {when}")
        if lost:
            parts.append(f"monitoring lost for {' and '.join(lost)} {when}")
        raise RunError(f"{'; '.join(parts)}{self._peer_report()}")

    def _links_for(self, component) -> dict:
        """The link of each peer `component` requires, by the peer's name, which its ``connect`` takes.

        Raises:
            ValueError: The component requires a peer this run holds no link to; the message names both.
        """
        missing = [name for name in component.requires if name not in self.links]
        if missing:
            raise ValueError(
                f"{_instance(component)} requires the peer {' and '.join(missing)}, and this run holds no link to it"
            )
        return {name: self.links[name] for name in component.requires}

    @property
    def ports(self) -> PortMap:
        """The run's port map: each link that leaves the run, by name, to the address a script opens its client
        on, as each component and then each peer states it, so a fake peer keeps out a link its component names.
        The run owns every address: the build hands each its share.
        """
        stated = [*self.components(), *self.peers]
        return PortMap.merge(source.ports() for source in stated if callable(getattr(source, "ports", None)))

    def roles(self) -> dict[str, list]:
        """Each role's components, by role, each list in the order its components run."""
        return {
            "sensor": list(self.sensors),
            "estimator": list(self.estimators),
            "guidance": list(self.guidances),
            "controller": list(self.controllers),
            "link": list(self.peer_inputs),
            "command": list(self.commands),
            "actuator": list(self.actuators),
            "force": list(self.forces),
        }

    def components(self) -> list:
        """Every component of the run, in ring order: the sensors, the estimators, the guidances, the controllers,
        the loop end of each declared peer's inputs, the command elements, the actuators and the force
        elements.
        """
        roles = self.roles()
        return [c for role in (*TICK_ROLES, *SUBSTEP_ROLES) for c in roles[role]]

    def _close_components(self) -> None:
        """Close every component the run connected, in reverse order, each even when an earlier one raises:
        the first error propagates after the last close.
        """
        components = list(reversed(self._connected))
        self._connected = []

        def close(i: int) -> None:
            if i == len(components):
                return
            try:
                components[i].close()
            finally:
                close(i + 1)

        close(0)

    def _check_estimator(self, ring) -> None:
        """Check that the run has an estimator when a guidance or a controller reads the estimate: a run takes
        an estimator for a guidance or a controller that reads the vehicle's state, and the estimate is the
        estimator's, whatever other component writes a signal of its type.

        Raises:
            ValueError: A stage reads the estimate, and the run has no estimator, as on a run built with none.
                The message names each reader's class and the estimator.
        """
        if any(b.role == "estimator" for b in ring):
            return
        readers = list(
            dict.fromkeys(type(b.component).__name__ for b in ring for s in b.stage.reads if s.name == "estimate")
        )
        if readers:
            raise ValueError(
                f"{' and '.join(readers)} read the estimate, and no estimator writes it: a run whose guidance or "
                "controller reads the vehicle's state takes an estimator, and PX4 estimates in its own peer"
            )

    def _check_guidance(self, ring) -> None:
        """Check that a controller reads a signal a guidance writes, when the run has a guidance: a
        run takes a guidance only for a controller that reads a setpoint.

        Raises:
            TypeError: No controller reads what a guidance writes, as on a PX4 run, whose controller
                reads no setpoint, whatever other component reads it. The message names each controller's class.
        """
        if not self.guidances:
            return
        written = {s.name for b in ring if b.role == "guidance" for s in b.stage.writes}
        if not written & {s.name for b in ring if b.role == "controller" for s in b.stage.reads}:
            names = " and ".join(dict.fromkeys(type(c).__name__ for c in self.controllers))
            raise TypeError(
                f"{names} reads no setpoint, so this run takes no guidance: a guidance "
                "writes the setpoint a controller reads, and PX4 flies its own missions"
            )

    def _stop_peers(self) -> None:
        """Stop each peer the build started. A peer whose stop fails, a docker daemon that went
        away, must not cost the rest of the teardown: the recording still has to flush.
        """
        for peer in self.peers:
            try:
                peer.stop()
            except Exception as exc:
                logger.warning(f"stopping a peer failed ({exc})")

    def _record_peers(self) -> None:
        """After the peers stopped, let each that keeps rows of its own append them to the recording:
        PX4's peer adds its flight log, which is whole once PX4 has stopped. ``record`` is optional on
        a peer, and a served recording has no file to append to. A peer whose rows fail must not cost
        the rest: the recording is already whole.
        """
        recording = [record for peer in self.peers if (record := getattr(peer, "record", None)) is not None]
        rrd = getattr(self.sink, "rrd_path", None) if recording and self.sink is not None else None
        if rrd is None:
            return
        for record in recording:
            try:
                record(
                    rrd,
                    application_id=self.sink.application_id,
                    recording_id=self.sink.recording_id,
                    timeline=self.sink.timeline,
                    origin=self.sink.origin,
                )
            except Exception as exc:
                logger.warning(f"adding a peer's rows to the recording failed ({exc})")

    def _attach(self, ring, tick, waiting: list) -> None:
        """Hold the sim clock until every component in ``waiting`` has attached, running each one's host stages
        meanwhile, its way to its peer: time spent waiting would start a peer's clock late, and PX4 times its
        boot checks from its first stamp.

        Raises:
            RunError: A component never attached within ``preroll_timeout``, or a peer exited before it did.
        """
        if not waiting:
            return
        names = " and ".join(_label(c) for c in waiting)
        logger.info(f"Waiting for {names} to attach...")
        tick.timeout = 0.05
        polls = [b.stage for b in ring if b.stage.kind == "host" and any(b.component is c for c in waiting)]
        deadline = time.monotonic() + self.preroll_timeout
        while not all(c.attached for c in waiting):
            if time.monotonic() > deadline:
                if self.peers:
                    self._check_peers_alive(names, confirm=True)
                raise RunError(f"{names} did not attach within {self.preroll_timeout}s{self._peer_report()}")
            self._check_peers_alive(names)
            failed = False
            try:
                for st in polls:
                    st.run(tick)
            except BaseException:
                failed = True
                raise
            finally:
                self._forward_frames(suppress_errors=failed)
        logger.info(f"{names} attached")

    def _open_tick(self, tick) -> bool:
        """Advance the clock and open the tick's log, before any host stage, so the Model Predictive
        Control (MPC) example can log its horizon inside ``exchange``. On a graph the loop calls this
        once it has launched the tick's first replay, so the host work overlaps the device work.
        """
        tick.t = self.clock.advance()
        self._begin_log(tick.t)
        return True

    def _capture(self, segments, tick) -> list:
        """Capture each device segment into its own CUDA graph, serially, before the first tick. Any
        other stream operation during a capture kills it, so the start completes first, and nothing else
        touches the device until the loop replays.
        """
        wp.synchronize()  # complete the start before a capture opens
        graphs = []
        for seg in segments:
            if seg.kind != "device":
                graphs.append(None)
                continue
            with wp.ScopedCapture() as cap:
                for st in seg.stages:
                    st.run(tick)
            graphs.append(cap.graph)
        return graphs

    def _loop(self, segments, graphs, tick, waiting: list):
        """The steady loop as a generator: one control tick per ``yield``, which step() drives.
        Each tick advances the clock, opens its log, then runs the segments in ring order: a device
        segment replays its graph, or runs stage by stage without one, and a host stage runs on the
        host between replays. A host stage that reports its peer gone fails the run, and a tick a stage
        marked done ends it once the tick completes. While the peers of ``waiting`` boot, the preroll, a tick
        whose host stage gets no answer still steps, records its row and moves on, with no ``yield``, until
        the first tick that every host stage answers, within ``preroll_timeout``, or until a peer exits. The ``finally``
        stamps the RTF, so it runs whether the generator runs out or closes early on stop.

        Raises:
            RunError: A peer gave no first answer within ``preroll_timeout``, exited before or during the run,
                or stopped answering after it.
        """
        count = 0
        t0 = time.monotonic()  # for the end-to-end RTF, sim-time advanced / wall-time, of the live run
        # Steady-state window: the RTF measurement starts here so it excludes lazy kernel compilation and
        # the initial settle.
        warmup_steps = 250
        t_warm = None
        steps_warm = 0
        prerolling = bool(waiting)
        tick.timeout = 0.05 if prerolling else self.exchange_timeout
        deadline = time.monotonic() + self.preroll_timeout
        replay = wp.capture_launch if graphs is not None else None
        prof = self._make_profiler("graph" if graphs is not None else "eager")
        try:
            while not self._stop and not tick.done and (self.max_steps is None or count < self.max_steps):
                if not prerolling and self.peers:
                    self._check_peers_alive()
                count += 1
                prof.tick_begin()
                if count == warmup_steps:
                    t_warm, steps_warm = time.monotonic(), count
                opened = False
                answered = True
                failed = False
                try:
                    for i, seg in enumerate(segments):
                        if seg.kind == "host":
                            if not opened:
                                opened = self._open_tick(tick)
                            st = seg.stages[0]
                            if st.run(tick) is False:
                                answered = False
                                if not prerolling:  # the peer stopped answering: the run lost it
                                    count -= 1  # the lost tick didn't advance the sim
                                    if self.peers:
                                        self._check_peers_alive(confirm=True)
                                    owner = _label(self._owners[id(st)])
                                    raise RunError(
                                        f"{owner} lost its peer: no answer in its {st.name} stage within "
                                        f"{tick.timeout}s{self._peer_report()}"
                                    )
                            prof.mark(st.name)
                        elif replay is not None:
                            prof.gpu_begin()
                            replay(graphs[i])
                            prof.gpu_end()
                            if not opened:  # the clock advances while the first graph runs on the device
                                opened = self._open_tick(tick)
                            prof.mark("graph")
                        else:
                            if not opened:
                                opened = self._open_tick(tick)
                            for st in seg.stages:
                                st.run(tick)
                            prof.mark("stages")
                    self._commit()  # the tick's row landed in every history; a full staging buffer drains
                except BaseException:
                    failed = True
                    raise
                finally:
                    self._forward_frames(suppress_errors=failed)
                self._log_rtf(float(tick.t.sim_time))  # the live RTF, about once a second of wall time
                if self.on_tick is not None:
                    self.on_tick(tick.state, tick.t, count)  # post-step observer, a demo and test hook
                self.clock.throttle()  # no-op unless rtf>0, the interactive real-time throttle
                prof.mark("log")
                prof.tick_end()
                terminal = tick.done or (self.max_steps is not None and count >= self.max_steps)
                if prerolling:
                    names = " and ".join(_label(c) for c in waiting)
                    if not answered:
                        if time.monotonic() > deadline:
                            if self.peers:
                                self._check_peers_alive(names, confirm=True)
                            raise RunError(
                                f"{names} did not answer within {self.preroll_timeout}s{self._peer_report()}"
                            )
                        self._check_peers_alive(names, confirm=terminal)
                        continue  # a preroll tick: the peer is still booting
                    if self.peers:
                        self._check_peers_alive(confirm=terminal)
                    prerolling = False
                    tick.timeout = self.exchange_timeout
                    logger.info(f"{names}: lockstep established")
                elif terminal and self.peers:
                    self._check_peers_alive(confirm=True)
                yield  # one control tick complete: step() returns here
            if count == 0 and not self._stop and self.peers:
                self._check_peers_alive(confirm=True)
        finally:
            self._record_rtf(count, t0, t_warm, steps_warm)
            prof.close()
            self.run_stats["profile"] = prof.stats()

    def step(self) -> bool:
        """Advance the run one control tick, returning ``True`` if a tick ran or ``False`` when the run has
        ended: mission complete / ``max_steps`` / ``stop()``. Setup, reset, connect and
        graph capture, runs on the first call; teardown runs automatically when the run ends.
        ``Sim.step`` drives this for every controller, PX4 included. Deterministic:
        no wall-clock.

        Raises:
            RunError: The setup failed, for example a peer that never answered, or the run lost a peer;
                teardown has run.
        """
        if self._ticks_iter is None:
            self._stepped = True
            self._ticks_iter = self._ticks()
        try:
            next(self._ticks_iter)
            return True
        except StopIteration:  # the generator ran its finally, the teardown, on the way out
            self._ticks_iter = None
            return False

    def run(self) -> None:
        """Drive the full run to completion: exhaust the tick generator, setup, loop and teardown.

        Side effects only: advances the simulation and populates ``run_stats``. The same as stepping
        until :meth:`step` returns ``False``; every non-stepped run uses it: ``nexus run``, the
        examples' ``sim.run()``.

        Raises:
            RunError: The setup failed, for example a peer that never answered, or the run lost a peer;
                teardown has run.
        """
        while self.step():
            pass

    def close(self, *, suppress_sink_errors: bool = False) -> None:
        """Tear down the run, ``Sim.stop()``. A partially stepped run closes its tick generator, running
        its ``finally``, RTF stamp + logs/controller/peers teardown. A run that never stepped
        closes the logs, then stops the peers, which started at build, and lets them record. Idempotent:
        a no-op once the run has finished, ``run()`` completed / ``step()`` returned ``False``, or closed.
        """
        if self._ticks_iter is not None:
            self._suppress_sink_errors = suppress_sink_errors
            try:
                self._ticks_iter.close()  # GeneratorExit → the loop's finally, RTF, + _ticks' finally, close
            finally:
                self._suppress_sink_errors = False
                self._ticks_iter = None
        elif not self._stepped:
            self._stepped = True  # torn down: a later close() is a no-op
            self._suppress_sink_errors = suppress_sink_errors
            try:
                with hold_interrupts():
                    self._close_logs()
            finally:
                self._suppress_sink_errors = False
                self._stop_peers()
                self._record_peers()
