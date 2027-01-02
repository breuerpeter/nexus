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
stage by stage alongside native float64 MuJoCo-C (``use_mujoco_cpu=True``) for single-world models, which is
bit-exact across CPU runs, and float32 ``mujoco-warp`` for multi-world models.
On CUDA (``--device cuda``) physics steps float32 ``mujoco-warp`` inside captured graphs and is tolerance-gated,
so capture is an RTF optimization layered over the same component semantics.
"""

from __future__ import annotations

import math
import numbers
import signal
import socket
import threading
import time
from collections import deque
from collections.abc import Mapping as MappingABC
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from nexus_uav._src.diagnostics import diagnostics

from .engine import ROLE_FOLDERS, TickEngine, _check_exchange_timeout, instance_label
from .errors import RunError
from .interrupts import STOP_SIGNALS, hold_interrupts
from .locks import PushPortClaim, try_claim_push_port
from .logging import logger
from .outcome import log_run_exception
from .ports import PortMap, effective_bind_host, hosts_overlap, normalize_bind_host, port_endpoint
from .profiling import LoopProfiler
from .relay import LinkFaultRelay, _SerialLinkBase

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    import newton

    from nexus_uav._src.peers import Peer
    from nexus_uav._src.recording import Recorder

    from .interfaces import Clock, Component, Physics
    from .sink import RecordingSink


def _label(component) -> str:
    """How an error names a component: its instance name, then its class when the two differ, as
    ``controller (Px4MavlinkController)``.
    """
    name, cls = instance_label(component), type(component).__name__
    return name if name == cls else f"{name} ({cls})"


def _peer_name(peer) -> str:
    """A peer's name, which is optional: its ``name``, else its class's name."""
    return str(getattr(peer, "name", None) or type(peer).__name__)


_PUSH_PORT_MAX_ATTEMPTS = 1024
_BOUNDARY_CANCEL = object()


class NotPausedError(RuntimeError):
    """Raised when interactive ``step(n)`` runs while the loop isn't paused."""


@dataclass(slots=True)
class _LoopReq:
    fn: Callable[[], Any] | None = None
    remaining: int = 0
    ran: int = 0
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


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


class _EngineAttr:
    """Descriptor delegating a ``SessionRunner`` attribute directly to ``self.engine``."""

    def __init__(self, name: str, coerce=None) -> None:
        self.name = name
        self.coerce = coerce

    def __get__(self, obj, objtype=None):
        return self if obj is None else getattr(obj.engine, self.name)

    def __set__(self, obj, value) -> None:
        setattr(obj.engine, self.name, self.coerce(value) if self.coerce is not None else value)


class SessionRunner:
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

    clock = _EngineAttr("clock")
    physics = _EngineAttr("physics")
    commands = _EngineAttr("commands", list)
    actuators = _EngineAttr("actuators", list)
    forces = _EngineAttr("forces", list)
    sensors = _EngineAttr("sensors", list)
    controllers = _EngineAttr("controllers", list)
    estimators = _EngineAttr("estimators", list)
    guidances = _EngineAttr("guidances", list)
    peer_inputs = _EngineAttr("peer_inputs", list)
    connections = _EngineAttr("connections", list)
    signals = _EngineAttr("signals")
    recorder = _EngineAttr("recorder")
    exchange_timeout = _EngineAttr("exchange_timeout", _check_exchange_timeout)
    physics_substeps = _EngineAttr("physics_substeps", int)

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
        fault_links: Mapping[str, object] | None = None,
        peers: Iterable[Peer] = (),
        deferred_peers: Iterable[Any] = (),
        peer_inputs: Iterable[Component] = (),
        connections: Iterable[tuple[Component, str, Component]] | None = None,
        sink: RecordingSink | None = None,
        recorder: Recorder | None = None,
        on_tick: Callable[[newton.State, float, int], None] | None = None,
        preroll_timeout: float = 2.0,
        exchange_timeout: float | None = 2.0,
        max_steps: int | None = None,
        physics_substeps: int = 1,
        num_envs: int | None = None,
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
            fault_links: Optional mapping from link name to a faultable relay exposing ``cut``,
                ``restore``, ``set_delay_ms``, ``set_drop_rate``, and ``set_rate_kbps`` for
                :meth:`inject`. ``None`` registers no extra links beyond peer-exposed ones.
            peers: The peers the build started for this run, for example the PX4 Software In The
                Loop (SITL) container. The loop stops each when the run ends, whether it ran out,
                stopped early or never stepped; pass-one peers boot during the build, while
                ``deferred_peers`` start here after components connect and fault proxies bind.
            deferred_peers: Pass-two peers exposing ``set_peer_ports`` that start after components
                connect and fault proxies bind so they receive live post-proxy sibling ports.
            peer_inputs: The loop end of each configured peer's wired inputs, a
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
            num_envs: Number of parallel environments in the batch; defaults to
                ``physics.num_envs`` when present, else ``1``.
            settings: The run's effective configuration as plain data, what a caller reads
                back to know what flew and what the viewer's Settings tab shows: the build
                passes the tested-config receipt. ``None`` records nothing.
        """
        self.engine = TickEngine(
            clock=clock,
            physics=physics,
            sensors=sensors,
            controllers=controllers,
            estimators=estimators,
            guidances=guidances,
            commands=commands,
            actuators=actuators,
            forces=forces,
            peer_inputs=peer_inputs,
            connections=connections,
            recorder=recorder,
            exchange_timeout=exchange_timeout,
            physics_substeps=physics_substeps,
            num_envs=num_envs,
        )
        self.links = dict(links or {})
        self._explicit_fault_links = dict(fault_links or {})
        self._port_proxies: dict[str, Any] = {}
        self._proxied_ports: dict[str, tuple[int, str]] = {}
        self._port_proxy_owners: dict[str, Any] = {}
        self._push_port_claims: list[PushPortClaim] = []
        self._link_slots: dict[int, tuple[int, str]] = {}
        self._link_canonical: list[str] = []
        self._link_disambig: dict[int, str] = {}
        self._link_state: dict[int, tuple[str, float, float, float | None]] = {}
        self.peers = list(peers)
        self._deferred_peers: list[Any] = list(deferred_peers)
        self._cleanup_deferred: list[Any] = []
        self._deferred_peer_ids: frozenset[int] = frozenset(id(peer) for peer in self._deferred_peers)
        for peer in (*self._deferred_peers, *self.peers):
            if callable(getattr(peer, "warm_up", None)) and (
                id(peer) in self._deferred_peer_ids or callable(getattr(peer, "set_peer_ports", None))
            ):
                raise ValueError(
                    f"deferred peer {_peer_name(peer)} cannot define both set_peer_ports and warm_up: "
                    "warm_up runs before deferred peers start"
                )
        self.run_stats: dict = {}  # set when a run finishes; empty until then
        self._connected: list = []  # the components the run connected, which the teardown closes
        # The single recording switch: a RecordingSink or None for top headless speed.
        self.sink = sink
        self._sink_started = False
        self._suppress_sink_errors = False
        self._sensor_meta: dict[int, dict] = {}
        self._loggables: list = []
        self._written = 0  # rows of every history written to the sink so far
        self._written_keys: set[str] = set()  # history keys already flushed up to self._written
        self.engine.resolve_paths(on_new=self.add_loggable)
        # Live-RTF anchors, wall and sim: a rolling window the width of the ~1 s emission interval.
        self._rtf_wall_prev: float | None = None
        self._rtf_sim_prev = 0.0
        # The peers that keep their own wall clock, which only a run paced at 1 keeps up with: the loop warns
        # once when its live real-time factor falls below 0.95, since pacing can't stop it falling behind.
        self._free_peers = [
            _peer_name(peer) for peer in (*self.peers, *self._deferred_peers) if getattr(peer, "clock", None) == "free"
        ]
        self._pace_warned = False
        self.on_tick = on_tick
        self.on_teardown_start: Callable[[], None] | None = None
        self._stop = False
        self._close_pending = False
        self._terminal = False
        self._ticks_iter = None
        self._ended = False  # set once the run completes, fails, or closes so step() never restarts it
        self._ctrl_cond = threading.Condition()
        self._loop_tid: int | None = None
        self._pace_gen = 0
        self._paused = False
        self._pause_waiting = False
        self._in_run = False
        self._stepping = False
        self._direct_busy = False
        self._closing = False
        self._active_step: _LoopReq | None = None
        self._stepping_req: _LoopReq | None = None
        self._saved_signals: dict[int, Any] | None = None
        self._pending_actions: deque[_LoopReq] = deque()
        self._pending_steps: deque[_LoopReq] = deque()
        self.preroll_timeout = preroll_timeout
        self.max_steps = max_steps
        self.settings = settings

    # -- component-owned logging --------------------------------------------------
    def _scoped(self, path: str):
        """Return the sink's scoped overlay view for ``path``, or ``None`` when off or unsupported."""
        scoped = getattr(self.sink, "scoped", None)
        return scoped(path) if callable(scoped) else None

    def add_loggable(self, component, path: str) -> None:
        """Register a component and hand it any scoped overlay view for ``path``, the component's path
        under the sim's root: ``_logger``, None when off, the gate for its event-driven logging. Idempotent.
        """
        if component not in self._loggables:
            self._loggables.append(component)
        self.engine.register_path(component, path)
        component.set_logger(self._scoped(path))

    # -- recording, the read-side twin of logging -----------------------------------
    def _start_sink(self) -> None:
        """Tell the recording sink once components connect and sensor descriptors exist."""
        if self.sink is None:
            return
        self._sensor_meta = {}
        descriptors = []
        for sensor in self.sensors:
            meta = sensor.recording_metadata()
            if meta is not None:
                entry = {**meta, "path": self.engine.path_of(sensor)}
                self._sensor_meta[id(sensor)] = entry
                descriptors.append(entry)
        self.sink.on_start(settings=self.settings, sensors=descriptors)
        if callable(register := getattr(self.sink, "register_blueprint_sources", None)):
            scopes = {id(c): p for c in self.components() if (p := self.engine.path_of(c))}
            register(
                (*self.components(), *self.peers, *self._deferred_peers),
                base_body=getattr(self.physics, "base_body", None),
                scopes=scopes,
            )
        self._sink_started = True

    def _forward_frames(self, *, suppress_errors: bool = False) -> None:
        """Forward newly written camera frames and point clouds to the active recording sink."""
        if self.sink is None or not self._sink_started:
            return
        for component, full, value in self.engine.iter_frames():
            try:
                self.sink.log_frame(full, value, metadata=self._sensor_meta.get(id(component)))
            except Exception as exc:
                if not suppress_errors:
                    raise
                logger.warning(f"forwarding frame {full} to recording sink failed ({exc})")

    def _write_sink_block(self, start: int, stop: int | None) -> None:
        """Flush ``[start, stop)`` to the active sink, backfilling ``[0, start)`` for any late-tapped histories."""
        assert self.sink is not None and self.recorder is not None
        histories = self.recorder.histories
        late_err: Exception | None = None
        if start > 0:
            late = {k: h for k, h in histories.items() if k not in self._written_keys}
            if late:
                self._written_keys.update(late)
                try:
                    self.sink.write_block(late, 0, start)
                except Exception as exc:
                    late_err = exc
        self._written_keys.update(histories)
        self.sink.write_block(histories, start, stop)
        if late_err is not None:
            raise late_err

    def _flush_block(self, block: tuple[int, int] | None) -> None:
        """Write a drained recorder staging block to the active recording sink under held interrupts."""
        if block is not None and self.sink is not None and self._sink_started and self.recorder is not None:
            with hold_interrupts():
                start = self._written
                self._written = block[1]
                self._write_sink_block(start, block[1])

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
                try:
                    pending = self.recorder.recorded_rows()
                    if pending > self._written:
                        start = self._written
                        self._written = pending
                        self._write_sink_block(start, None)  # the last block: the staged rows
                    elif self._written > 0:
                        late = {k: h for k, h in self.recorder.histories.items() if k not in self._written_keys}
                        if late:
                            self._written_keys.update(late)
                            self.sink.write_block(late, 0, self._written)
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

    def _install_stop_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        with self._ctrl_cond:
            if self._saved_signals is not None:
                return
            self._saved_signals = {sig: signal.signal(sig, signal.default_int_handler) for sig in STOP_SIGNALS}

    def _restore_stop_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        with self._ctrl_cond:
            previous = self._saved_signals
            self._saved_signals = None
        if previous is not None:
            for sig, handler in previous.items():
                signal.signal(sig, signal.SIG_DFL if handler is None else handler)

    @property
    def paused(self) -> bool:
        """Whether interactive pause is active."""
        with self._ctrl_cond:
            return self._paused

    def pause(self) -> None:
        """Pause cleanly at the next tick boundary without tearing down peers."""
        tid = threading.get_ident()
        with self._ctrl_cond:
            if self._ended or self._closing or self._stop:
                return
            self._paused = True
            self._ctrl_cond.notify_all()
            while (
                (self._in_run or self._stepping)
                and tid != self._loop_tid
                and self._paused
                and not self._pause_waiting
                and not self._ended
                and not self._closing
                and not self._stop
            ):
                self._ctrl_cond.wait(timeout=0.05)
            if self._ended or self._closing or self._stop:
                self._paused = False

    def resume(self) -> None:
        """Resume a paused loop and re-anchor pacing without catch-up burst."""
        with self._ctrl_cond:
            if self._paused:
                self._paused = False
                self._pace_gen += 1
                while self._pending_steps:
                    req = self._pending_steps.popleft()
                    req.remaining = 0
                    if req is not self._active_step:
                        req.done.set()
                self._ctrl_cond.notify_all()

    def set_rtf(self, rtf: float | None) -> None:
        """Update live Real-Time Factor (RTF) pacing (``None`` = unpaced, finite ``> 0`` = target) and re-anchor."""
        if rtf is not None and (
            isinstance(rtf, bool)
            or not isinstance(rtf, numbers.Real)
            or not math.isfinite(float(rtf))
            or float(rtf) <= 0.0
        ):
            raise ValueError(f"rtf must be a finite positive number or None, got {rtf!r}")
        if self._free_peers and (rtf is None or float(rtf) != 1.0):
            raise ValueError(
                f"{' and '.join(self._free_peers)} runs free on its own clock and requires rtf=1, got {rtf!r}"
            )
        clk: Any = self.clock
        if not hasattr(clk, "rtf"):
            raise NotImplementedError("clock does not support live RTF updates")
        with self._ctrl_cond:
            clk.rtf = 0.0 if rtf is None else float(rtf)
            if hasattr(clk, "_deadline"):
                clk._deadline = None
            self._pace_gen += 1
            self._ctrl_cond.notify_all()

    def _run_action(self, act: _LoopReq) -> None:
        try:
            assert act.fn is not None
            act.fn()
        except Exception as exc:
            act.error = exc
        except BaseException:
            act.error = RuntimeError("simulation interrupted while executing control request")
            raise
        finally:
            act.done.set()

    def _submit_physics(self, attr: str, *args: Any, **kwargs: Any) -> None:
        if not callable(fn := getattr(self.physics, attr, None)):
            raise NotImplementedError(f"physics backend does not support {attr}")
        tid = threading.get_ident()
        req: _LoopReq | None = None
        with self._ctrl_cond:
            while True:
                if (
                    self._ended
                    or self._closing
                    or (self.engine.tick is None and not self._in_run and not self._stepping)
                ):
                    raise RuntimeError("simulation must be active to update state")
                if (self._in_run or self._stepping) and tid != self._loop_tid:
                    req = _LoopReq(fn=lambda: fn(*args, **kwargs))
                    self._pending_actions.append(req)
                    self._ctrl_cond.notify_all()
                    break
                if not self._direct_busy:
                    self._direct_busy = True
                    break
                self._ctrl_cond.wait(timeout=0.05)
        if req is None:
            try:
                fn(*args, **kwargs)
            finally:
                with self._ctrl_cond:
                    self._direct_busy = False
                    self._ctrl_cond.notify_all()
            return
        req.done.wait()
        if req.error is not None:
            raise req.error

    def _fail_pending_controls(self, message: str) -> None:
        self._pause_waiting = False
        active = self._active_step
        self._active_step = None
        reqs = [*self._pending_steps, *self._pending_actions]
        if active is not None and active not in reqs:
            reqs.append(active)
        for req in reqs:
            if req.ran == 0:
                req.error = RuntimeError(message)
            req.done.set()
        self._pending_steps.clear()
        self._pending_actions.clear()
        self._ctrl_cond.notify_all()

    def _commit_step(self, req: _LoopReq | None) -> None:
        if req is None:
            return
        with self._ctrl_cond:
            req.ran += 1
            if self._active_step is req:
                self._active_step = None
            if req.remaining <= 0:
                req.done.set()
                self._ctrl_cond.notify_all()

    def _wait_at_tick_boundary(self) -> _LoopReq | object | None:
        while True:
            act: _LoopReq | None = None
            with self._ctrl_cond:
                if self._stop:
                    self._pause_waiting = False
                    self._ctrl_cond.notify_all()
                    return None
                if self._pending_actions:
                    act = self._pending_actions.popleft()
                elif not self._in_run and self._stepping_req is not None and self._stepping_req.done.is_set():
                    self._pause_waiting = False
                    self._ctrl_cond.notify_all()
                    return _BOUNDARY_CANCEL
                elif not self._paused:
                    self._pause_waiting = False
                    self._ctrl_cond.notify_all()
                    return None
                elif self._pending_steps and self._pending_steps[0].remaining > 0:
                    sreq = self._pending_steps[0]
                    sreq.remaining -= 1
                    if sreq.remaining <= 0:
                        self._pending_steps.popleft()
                    self._active_step = sreq
                    self._pause_waiting = False
                    return sreq
                else:
                    self._pause_waiting = True
                    self._ctrl_cond.notify_all()
                    self._ctrl_cond.wait(timeout=0.05)
            if act is not None:
                self._run_action(act)
            elif not self._stop and self.peers:
                self._check_peers_alive()

    def _pace_tick(self, seen: int) -> int:
        clk: Any = self.clock
        if not (hasattr(clk, "rtf") and hasattr(clk, "_deadline")):
            self.clock.throttle()
            with self._ctrl_cond:
                if self._pace_gen != seen:
                    seen = self._pace_gen
                    self._rtf_wall_prev = None
            return seen
        with self._ctrl_cond:
            if self._pace_gen != seen:
                seen = self._pace_gen
                self._rtf_wall_prev = None
                clk._deadline = None
            if clk.rtf <= 0:
                return seen
            now = time.time()
            dl = (now if clk._deadline is None else clk._deadline) + clk.dt / clk.rtf
            clk._deadline = now - 0.25 if now - dl > 0.25 else dl
            deadline = clk._deadline
        if getattr(time, "__name__", None) != "time":
            if (rem := deadline - now) > 0.0:
                time.sleep(rem)
            with self._ctrl_cond:
                if self._pace_gen != seen:
                    seen = self._pace_gen
                    self._rtf_wall_prev = None
                    clk._deadline = None
            return seen
        while True:
            act: _LoopReq | None = None
            with self._ctrl_cond:
                if self._stop or self._paused or self._pace_gen != seen:
                    if self._pace_gen != seen:
                        seen = self._pace_gen
                        self._rtf_wall_prev = None
                        clk._deadline = None
                    return seen
                if self._pending_actions:
                    act = self._pending_actions.popleft()
                else:
                    if (rem := clk._deadline - time.time()) <= 0.0:
                        return seen
                    self._ctrl_cond.wait(timeout=min(rem, 0.05) if self.peers else rem)
                    if not self._stop and self.peers and any(not p.alive() for p in self.peers):
                        return seen
            if act is not None:
                self._run_action(act)

    def reset_state(
        self,
        position: Sequence[float],
        orientation: Sequence[float] | None = None,
        linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        env_id: int = 0,
    ) -> None:
        """Schedule a world-frame base pose and twist reset on the loop thread and wait for completion."""
        self._submit_physics(
            "set_base_pose_twist",
            position,
            orientation,
            linear_velocity,
            angular_velocity,
            env_id=env_id,
        )

    def apply_wrench(
        self,
        force: Sequence[float],
        torque: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        duration_s: float = 0.05,
        env_id: int = 0,
    ) -> None:
        """Schedule a transient world-frame base-body disturbance wrench for ``duration_s`` of sim time."""
        self._submit_physics("apply_wrench", force, torque, duration_s=duration_s, env_id=env_id)

    def stop(self) -> None:
        """Cooperatively end the steady loop; checked at the top of each tick.

        ``Sim`` sets this to tear a run down: its lifecycle verb. Takes effect within one poll slice,
        since the loop might be waiting in ``controller.exchange``.
        """
        with self._ctrl_cond:
            self._stop = True
            self._ctrl_cond.notify_all()
        if self._ended:
            self._restore_stop_signals()

    def _should_cancel_wait(self) -> bool:
        """Return whether a blocking host stage should cancel its wait because the run stopped or a peer exited."""
        return self._stop or any(not peer.alive() for peer in self.peers)

    def _ticks(self):
        """The single execution path, as a generator that yields once per control tick, driving both
        ``run()``, which exhausts it, and ``Sim.step()``, which advances it one tick.

        Resets physics, which builds and settles the vehicle at the NED origin, builds the ring of
        stages and partitions it, runs the start over the settled state at sim time zero, which records the
        first row, captures each device segment on CUDA, warms up links and peers that expose ``warm_up``,
        connects waiting components and waits for each peer to dial in, then loops. Every
        controller advances one tick per ``next()``, but the first, which runs a peer's preroll ticks too.
        Teardown, logs, controller
        and peers, runs in the ``finally``, whether the generator runs out, on run to
        completion, raises, on a peer lost, or closes early, via :meth:`close` on ``stop()`` mid-step.
        The live RTF lands in ``run_stats``. For the span of the run SIGTERM and SIGHUP end it as
        Ctrl-C does, so each reaches this teardown.
        """
        self._install_stop_signals()
        try:
            yield from self._run()
        finally:
            self._restore_stop_signals()

    def _run(self):
        run_failed = False
        try:
            # Inside the try from the first line: peers started at build must still stop in finally.
            tick = self.engine.build(on_new_path=self.add_loggable)
            tick.should_stop = self._should_cancel_wait
            logger.info(self.engine.plan_summary())
            components = self.components()
            waiting = [c for c in components if not c.attached]
            deferred_links = [
                c for c in self.engine.peer_inputs if any(getattr(c, "peer", None) is p for p in self._deferred_peers)
            ]
            waiting_sensors = any(any(s is w for w in waiting) for s in self.sensors)
            deferred_scopes: list[tuple[Any, _DeferredScope]] = []
            if waiting_sensors and self.sink is not None and callable(getattr(self.sink, "scoped", None)):
                debug = bool(getattr(self.sink, "debug", False))
                for comp in self._loggables:
                    if (path := self.engine.path_of(comp)) is not None:
                        proxy = _DeferredScope(path, debug=debug)
                        comp.set_logger(proxy)
                        deferred_scopes.append((comp, proxy))
            for c in components:
                if not any(c is w for w in waiting):
                    c.connect(self._links_for(c))
                    self._connected.append(c)
            if not waiting_sensors:
                self._start_sink()
            self._begin_log(tick.t)
            failed = False
            try:
                self._flush_block(self.engine.run_start([*waiting, *deferred_links]))
            except BaseException:
                failed = True
                raise
            finally:
                self._forward_frames(suppress_errors=failed)
            self.engine.capture()
            self._warm_up(tick.state)
            to_connect = [c for c in waiting if any(s is c for s in self.sensors)] if self._stop else waiting
            for c in to_connect:
                c.connect(self._links_for(c))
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
            if self._stop:
                return
            self._setup_port_proxies()
            if self._deferred_peers:
                self._start_deferred_peers()
            if self._stop:
                return
            self._attach(tick, waiting)
            if self._stop:
                return
            if waiting:
                self._setup_port_proxies()
            yield from self._loop(tick, waiting)
        except GeneratorExit:
            raise
        except BaseException as exc:
            run_failed = True
            if self.sink is not None:
                log_run_exception(exc, run=self, sink=self.sink, sim_time=float(self.clock.now().sim_time))
            raise
        finally:
            self._teardown(suppress_errors=run_failed)

    def _teardown(self, *, suppress_errors: bool = False) -> None:
        """The recording first: write the last block of every history and close the file, with a stop
        that lands meanwhile held until the file closes, then close each connected component in reverse
        connect order and stop each peer separately through one ``ExitStack``.
        """
        if self.on_teardown_start is not None:
            try:
                self.on_teardown_start()
            except Exception as exc:
                logger.warning(f"on_teardown_start callback failed ({exc})")
        with self._ctrl_cond:
            self._fail_pending_controls("simulation ended before control request completed")
        connected = list(self._connected)
        self._connected = []
        proxies = list(self._port_proxies.values())
        self._port_proxies = {}
        self._proxied_ports = {}
        self._port_proxy_owners = {}
        claims = list(self._push_port_claims)
        self._push_port_claims = []
        cleanup_deferred = list(self._cleanup_deferred)
        self._cleanup_deferred = []
        self._deferred_peers = []
        self._close_pending = False
        self._link_state = {}
        stopped_peers: list = []

        def close_logs() -> None:
            self._suppress_sink_errors = self._suppress_sink_errors or suppress_errors
            try:
                with hold_interrupts():
                    self._close_logs()
            finally:
                self._suppress_sink_errors = False

        def stop_proxy(proxy) -> None:
            try:
                proxy.stop()
            except Exception as exc:
                logger.warning(f"stopping a port fault proxy failed ({exc})")

        def release_claim(claim: PushPortClaim) -> None:
            try:
                claim.release()
            except Exception as exc:
                logger.warning(f"releasing a push port claim failed ({exc})")

        def stop_peer(peer) -> None:
            try:
                peer.stop()
            except Exception as exc:
                logger.warning(f"stopping a peer failed ({exc})")
            else:
                stopped_peers.append(peer)

        with ExitStack() as stack:
            stack.callback(self.engine.release)
            stack.callback(lambda: self._record_component_series(connected))
            stack.callback(lambda: self._record_peers(stopped_peers))
            for peer in reversed(self.peers):
                stack.callback(stop_peer, peer)
            for peer in cleanup_deferred:
                stack.callback(stop_peer, peer)
            for claim in claims:
                stack.callback(release_claim, claim)
            for proxy in proxies:
                stack.callback(stop_proxy, proxy)
            for component in connected:
                stack.callback(component.close)
            stack.callback(close_logs)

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

    def _check_peers_alive(self, names: str | None = None, *, confirm: bool = False, when: str | None = None) -> None:
        """Fail the run at once when a peer the run started has exited or lost monitoring, during setup or mid-run.

        With ``confirm=True``, calls ``confirm_alive()`` on peers that define it so container watchers perform one
        bounded fresh check during setup before warm-up, on terminal ticks, or when a host stage reports loss.
        Pass ``when`` to set the phase wording in the error message (for example ``"before warm-up"``) instead of
        ``"mid-run"`` or ``"while <names> waited on it"``.

        Raises:
            RunError: A peer exited or lost monitoring; the message names it and ends with the report of every peer.
        """
        failed = []
        for peer in self.peers:
            confirm_alive = getattr(peer, "confirm_alive", None) if confirm else None
            alive = confirm_alive() if callable(confirm_alive) else peer.alive()
            if not alive:
                failed.append(peer)
        if not failed:
            return
        phase = when if when is not None else (f"while {names} waited on it" if names else "mid-run")
        lost = [_peer_name(peer) for peer in failed if getattr(peer, "lost_reason", None)]
        exited = [_peer_name(peer) for peer in failed if not getattr(peer, "lost_reason", None)]
        parts = []
        if exited:
            parts.append(f"{' and '.join(exited)} exited {phase}")
        if lost:
            parts.append(f"monitoring lost for {' and '.join(lost)} {phase}")
        raise RunError(f"{'; '.join(parts)}{self._peer_report()}")

    def _warm_up(self, state) -> None:
        """Warm up links and peers that expose a ``warm_up`` hook before waiting components connect.

        Runs after non-waiting components connect (so every render product exists) and after graph capture,
        while waiting peers haven't yet entered lockstep. Checks peer liveness before invoking any hook so an
        already-exited peer fails promptly, and attaches the peer report to any raised :class:`RunError` or
        wrapped hook error.
        """
        seen: set[int] = set()
        hooks: list[tuple[str, Any]] = []
        for name, target in (
            *((k, v) for k, v in self.links.items()),
            *((_peer_name(peer), peer) for peer in self.peers),
        ):
            tid = id(target)
            if tid in seen:
                continue
            seen.add(tid)
            warm_up = getattr(target, "warm_up", None)
            if callable(warm_up):
                hooks.append((name, warm_up))
        if not hooks:
            return
        self._check_peers_alive(confirm=True, when="before warm-up")
        for name, warm_up in hooks:
            try:
                warm_up(state)
            except RunError as exc:
                report = self._peer_report()
                if report and report not in str(exc):
                    raise RunError(f"{exc}{report}") from exc
                raise
            except Exception as exc:
                raise RunError(f"{name} failed during warm-up: {exc}{self._peer_report()}") from exc

    def _links_for(self, component) -> dict:
        """The link of each peer `component` requires, by the peer's name, which its ``connect`` takes.

        Raises:
            ValueError: The component requires a peer this run holds no link to; the message names both.
        """
        missing = [name for name in component.requires if name not in self.links]
        if missing:
            raise ValueError(
                f"{instance_label(component)} requires the peer {' and '.join(missing)}, "
                "and this run holds no link to it"
            )
        return {name: self.links[name] for name in component.requires}

    def _ordered_peers(self) -> list[Any]:
        """Return started peers in port-precedence order: pass-one peers, then started pass-two peers in start order."""
        pass1 = [peer for peer in self.peers if id(peer) not in self._deferred_peer_ids]
        pass2 = [peer for peer in reversed(self.peers) if id(peer) in self._deferred_peer_ids]
        return [*pass1, *pass2]

    def _raw_ports_with_owners(self, *, pending_deferred: Any = None) -> tuple[PortMap, dict[str, Any]]:
        """Collect the merged raw port map and the component or peer owning each exported key.

        Pass-one peers run after components and can override or suppress a component's entry. Pass-two
        (deferred) peers can publish new port keys of their own, but can't override or suppress any
        component or peer port key. Duplicate port names within components or within peers (across live
        ``ports()`` and optional ``reserved_ports()``) raise ``ValueError``. Endpoint overlap checks run
        after all live entries and ``missing`` suppressions have merged.
        """
        merged = PortMap()
        owners: dict[str, Any] = {}
        owner_groups: dict[str, int] = {}
        reserved_by_group: list[list[tuple[str, Any, str, int, str]]] = [[], []]
        components = list(self.components())
        ordered_peers = self._ordered_peers()
        if pending_deferred is not None:
            ordered_peers.append(pending_deferred)
        component_keys: dict[str, Any] = {}

        def _forbid(source: Any, key: str, action: str, owners_map: dict[str, Any], kind: str) -> None:
            if (owner := owners_map.get(key)) is not None and owner is not source:
                raise ValueError(
                    f"deferred peer {_peer_name(source)} cannot {action} {kind} port {key!r} owned by {_peer_name(owner)}"
                )

        for group_idx, group in enumerate((components, ordered_peers)):
            group_reserved_owners: dict[str, Any] = {}
            for source in group:
                reserved_fn = getattr(source, "reserved_ports", None)
                if not callable(reserved_fn) or not isinstance(reserved := reserved_fn(), MappingABC):
                    continue
                is_def = group_idx == 1 and id(source) in self._deferred_peer_ids
                for r_key, r_entry in reserved.items():
                    if is_def:
                        _forbid(source, r_key, "override", component_keys, "component")
                    if r_key in group_reserved_owners and group_reserved_owners[r_key] is not source:
                        raise ValueError(
                            f"duplicate port name {r_key!r} published by both "
                            f"{_peer_name(group_reserved_owners[r_key])} and {_peer_name(source)}"
                        )
                    group_reserved_owners[r_key] = source
                    if group_idx == 0:
                        component_keys.setdefault(r_key, source)
                    if (r_ep := port_endpoint(r_entry)) is not None:
                        reserved_by_group[group_idx].append((r_key, source, *r_ep))
            group_live_owners: dict[str, Any] = {}
            deferred_missing_owners: dict[str, Any] = {}
            for source in group:
                if source is pending_deferred and not getattr(source, "static_ports", False):
                    continue
                ports_fn = getattr(source, "ports", None)
                if not callable(ports_fn):
                    continue
                mapping = ports_fn()
                is_def = group_idx == 1 and id(source) in self._deferred_peer_ids
                for key, reason in getattr(mapping, "_missing", {}).items():
                    if is_def:
                        _forbid(source, key, "suppress", component_keys, "component")
                        deferred_missing_owners.setdefault(key, source)
                    if key in group_live_owners and group_live_owners[key] is not source:
                        if group_reserved_owners.get(key) is source:
                            raise ValueError(
                                f"duplicate port name {key!r} published by both "
                                f"{_peer_name(group_live_owners[key])} and {_peer_name(source)}"
                            )
                        continue
                    if group_idx == 1 and owner_groups.get(key) == 0:
                        merged.pop(key, None)
                        owners.pop(key, None)
                        owner_groups.pop(key, None)
                    if key not in merged:
                        merged._missing[key] = reason
                for key, entry in mapping.items():
                    if is_def:
                        _forbid(source, key, "override", component_keys, "component")
                    if key in group_live_owners and group_live_owners[key] is not source:
                        raise ValueError(
                            f"duplicate port name {key!r} published by both "
                            f"{_peer_name(group_live_owners[key])} and {_peer_name(source)}"
                        )
                    if key in group_reserved_owners and group_reserved_owners[key] is not source:
                        raise ValueError(
                            f"duplicate port name {key!r} published by both "
                            f"{_peer_name(group_reserved_owners[key])} and {_peer_name(source)}"
                        )
                    merged[key] = entry
                    owners[key] = source
                    owner_groups[key] = group_idx
                    group_live_owners[key] = source
                    if group_idx == 0:
                        component_keys.setdefault(key, source)
                    merged._missing.pop(key, None)
            for key, sup_owner in deferred_missing_owners.items():
                _forbid(sup_owner, key, "suppress", group_live_owners, "peer")
                _forbid(sup_owner, key, "suppress", group_reserved_owners, "peer")
        live_by_group: list[list[tuple[str, Any, str, int, str]]] = [[], []]
        for key, entry in merged.items():
            if (ep := port_endpoint(entry)) is not None:
                live_by_group[owner_groups[key]].append((key, owners[key], *ep))
        seen: list[tuple[int, str, Any, str, int, str]] = []
        for group_idx in (0, 1):
            for key, owner, proto, port, host in (*live_by_group[group_idx], *reserved_by_group[group_idx]):
                for o_group, other_key, o_owner, o_proto, o_port, o_host in seen:
                    if o_owner is owner:
                        continue
                    if other_key == key and o_group != group_idx:
                        continue
                    if o_proto == proto and o_port == port and hosts_overlap(o_host, host):
                        raise ValueError(
                            f"port {key!r} ({proto} {port}) on {_peer_name(owner)} conflicts with "
                            f"{other_key!r} on {_peer_name(o_owner)}"
                        )
                seen.append((group_idx, key, owner, proto, port, host))
        return merged, owners

    def _raw_ports(self) -> PortMap:
        """Collect the merged raw port map stated by components and peers with no socket side effects."""
        return self._raw_ports_with_owners()[0]

    def _setup_port_proxies(self) -> None:
        """Start fault-injection socket proxies for faultable Transmission Control Protocol (TCP) and
        User Datagram Protocol (UDP) links published in :attr:`ports`.

        Idempotent across repeated calls (such as once before and once after waiting components attach):
        already-proxied entries keep their live proxy and reconcile updated ``peer_host`` constraints on
        UDP push proxies, while newly published ports receive fresh proxies.
        """
        raw, owners = self._raw_ports_with_owners()
        reserved_ports: set[int] = {
            entry["port"]
            for entry in raw.values()
            if isinstance(entry, MappingABC)
            and isinstance(entry.get("port"), int)
            and not isinstance(entry.get("port"), bool)
        }
        reserved_ports.update(published_port for published_port, _ in self._proxied_ports.values())
        for existing_proxy in self._port_proxies.values():
            local_addr = getattr(existing_proxy, "local_addr", None)
            if isinstance(local_addr, tuple) and len(local_addr) >= 2 and isinstance(local_addr[1], int):
                reserved_ports.add(local_addr[1])
        started_names: list[str] = []
        started_proxies: list[Any] = []
        started_claims: list[PushPortClaim] = []
        started_notifications: list[tuple[Any, str, str, int]] = []
        try:
            with ExitStack() as probe_stack:
                for name, entry in raw.items():
                    if name == "hil" or not isinstance(entry, MappingABC):
                        continue
                    if entry.get("faultable") is False:
                        continue
                    if name in self._explicit_fault_links:
                        continue
                    owner = owners.get(name)
                    owner_fault_links = getattr(owner, "fault_links", None)
                    if callable(owner_fault_links) and name in owner_fault_links():
                        continue
                    proto = entry.get("protocol")
                    if not isinstance(proto, str):
                        continue
                    proto_l = proto.lower()
                    if proto_l not in ("tcp", "udp"):
                        continue
                    port = entry.get("port")
                    if isinstance(port, bool) or not isinstance(port, int) or not (0 < port <= 65535):
                        continue
                    if name in self._port_proxies:
                        existing = self._port_proxies[name]
                        if (
                            self._port_proxy_owners.get(name) is owner
                            and proto_l == "udp"
                            and entry.get("direction") == "push"
                            and callable(getattr(existing, "set_peer_host", None))
                        ):
                            peer_host_str = normalize_bind_host(entry.get("peer_host"))
                            if peer_host_str and peer_host_str not in ("0.0.0.0", "::"):
                                try:
                                    existing.set_peer_host(peer_host_str)
                                except (OSError, ValueError) as exc:
                                    raise RunError(
                                        f"cannot restrict link {name!r} to peer host {peer_host_str!r}: {exc}"
                                    ) from exc
                        continue
                    host_str = normalize_bind_host(entry.get("host"))
                    if proto_l == "tcp":
                        upstream_host = (
                            "127.0.0.1" if host_str in ("", "0.0.0.0") else "::1" if host_str == "::" else host_str
                        )
                        bind_host = (
                            "0.0.0.0"
                            if host_str == "0.0.0.0"
                            else "::"
                            if host_str == "::"
                            else "::1"
                            if ":" in upstream_host
                            else "127.0.0.1"
                        )
                        try:
                            proxy: Any = LinkFaultRelay.tcp_proxy(
                                (upstream_host, port),
                                bind=(bind_host, 0),
                                name=f"port-proxy-{name}",
                            )
                        except OSError as exc:
                            raise RunError(f"cannot proxy link {name!r} on {bind_host}:{port}: {exc}") from exc
                        started_proxies.append(proxy)
                        published_port = int(proxy.local_addr[1])
                        published_host = bind_host
                        reserved_ports.add(published_port)
                    elif entry.get("direction") == "push":
                        peer_host_str = normalize_bind_host(entry.get("peer_host"))
                        raw_peer_port = entry.get("peer_port")
                        peer_port_val: int | None = None
                        if raw_peer_port is not None:
                            if (
                                isinstance(raw_peer_port, bool)
                                or not isinstance(raw_peer_port, int)
                                or not (0 < raw_peer_port <= 65535)
                            ):
                                raise ValueError(f"invalid peer_port for link {name!r}: {raw_peer_port!r}")
                            peer_port_val = raw_peer_port
                        bind_host = effective_bind_host(entry)
                        effective_peer_host = peer_host_str or bind_host
                        client_host = "::1" if ":" in bind_host else "127.0.0.1"
                        family = socket.AF_INET6 if ":" in client_host else socket.AF_INET
                        try:
                            # Hold rejected probes open until bind returns a free, unreserved, claimable port.
                            rejected: list[socket.socket] = []
                            probe: socket.socket | None = None
                            claim: PushPortClaim | None = None
                            published_port = 0
                            try:
                                for _ in range(_PUSH_PORT_MAX_ATTEMPTS):
                                    cand = socket.socket(family, socket.SOCK_DGRAM)
                                    try:
                                        cand.bind((client_host, 0))
                                        cand_port = int(cand.getsockname()[1])
                                    except BaseException:
                                        cand.close()
                                        raise
                                    if cand_port in reserved_ports:
                                        rejected.append(cand)
                                        continue
                                    cand_claim = try_claim_push_port(cand_port)
                                    if cand_claim is None:
                                        rejected.append(cand)
                                        continue
                                    probe = cand
                                    claim = cand_claim
                                    published_port = cand_port
                                    break
                                else:
                                    raise OSError("no free UDP push client port available")
                            finally:
                                for sock in rejected:
                                    sock.close()
                            assert probe is not None and claim is not None
                            started_claims.append(claim)
                            self._push_port_claims.append(claim)
                            probe_stack.enter_context(probe)
                            reserved_ports.add(published_port)
                            published_host = host_str if host_str in ("0.0.0.0", "::") else client_host
                            proxy = LinkFaultRelay.udp_push(
                                (bind_host, port),
                                (client_host, published_port),
                                peer_host=effective_peer_host,
                                peer_port=peer_port_val,
                                name=f"port-proxy-{name}",
                            )
                        except (OSError, ValueError) as exc:
                            raise RunError(f"cannot proxy link {name!r} on {bind_host}:{port}: {exc}") from exc
                        started_proxies.append(proxy)
                    else:
                        upstream_host = (
                            "127.0.0.1" if host_str in ("", "0.0.0.0") else "::1" if host_str == "::" else host_str
                        )
                        bind_host = (
                            "0.0.0.0"
                            if host_str == "0.0.0.0"
                            else "::"
                            if host_str == "::"
                            else "::1"
                            if ":" in upstream_host
                            else "127.0.0.1"
                        )
                        try:
                            proxy = LinkFaultRelay.udp_server(
                                (upstream_host, port),
                                bind=(bind_host, 0),
                                name=f"port-proxy-{name}",
                            )
                        except OSError as exc:
                            raise RunError(f"cannot proxy link {name!r} on {bind_host}:{port}: {exc}") from exc
                        started_proxies.append(proxy)
                        published_port = int(proxy.local_addr[1])
                        published_host = bind_host
                        reserved_ports.add(published_port)
                    self._port_proxies[name] = proxy
                    self._proxied_ports[name] = (published_port, published_host)
                    self._port_proxy_owners[name] = owner
                    started_names.append(name)
                    started_notifications.append((owner, name, published_host, published_port))
            for owner, name, published_host, published_port in started_notifications:
                notify = getattr(owner, "on_port_proxied", None)
                if callable(notify):
                    notify(name, published_host, published_port)
        except BaseException:
            for started_name in started_names:
                self._port_proxies.pop(started_name, None)
                self._proxied_ports.pop(started_name, None)
                self._port_proxy_owners.pop(started_name, None)
            started_claim_ids = {id(c) for c in started_claims}
            self._push_port_claims = [c for c in self._push_port_claims if id(c) not in started_claim_ids]
            with ExitStack() as cleanup:
                for claim in started_claims:
                    cleanup.callback(claim.release)
                for proxy in started_proxies:
                    cleanup.callback(proxy.stop)
            raise
        self._sync_port_validators()

    def _validate_peer_port(self, owner: Any, proto: str, port: int, host: str) -> None:
        """Reject a runtime port change on ``owner`` that overlaps a sibling's live, reserved, or proxied port."""
        target_proto = proto.strip().lower()
        suppressed: set[str] = set()
        for peer in (*self.peers, *self._deferred_peers):
            if peer is owner:
                continue
            ports_fn = getattr(peer, "ports", None)
            if callable(ports_fn):
                suppressed.update(getattr(ports_fn(), "_missing", ()))
        for is_component, group in ((True, self.components()), (False, (*self.peers, *self._deferred_peers))):
            for source in group:
                if source is owner:
                    continue
                for fn_name in ("ports", "reserved_ports"):
                    fn = getattr(source, fn_name, None)
                    if not callable(fn):
                        continue
                    mapping = fn()
                    if not isinstance(mapping, MappingABC):
                        continue
                    for other_key, entry in mapping.items():
                        if is_component and fn_name == "ports" and other_key in suppressed:
                            continue
                        if (ep := port_endpoint(entry)) is None:
                            continue
                        o_proto, o_port, o_host = ep
                        if o_proto == target_proto and o_port == port and hosts_overlap(o_host, host):
                            raise ValueError(
                                f"port ({target_proto} {port}) on {_peer_name(owner)} conflicts with "
                                f"{other_key!r} on {_peer_name(source)}"
                            )
        for name, (p_port, p_host) in list(self._proxied_ports.items()):
            proxy_owner = self._port_proxy_owners.get(name)
            if proxy_owner is owner:
                continue
            proxy = self._port_proxies.get(name)
            p_proto = "tcp" if bool(getattr(proxy, "is_stream", False)) else "udp"
            if p_proto == target_proto and p_port == port and hosts_overlap(p_host, host):
                raise ValueError(
                    f"port ({target_proto} {port}) on {_peer_name(owner)} conflicts with "
                    f"proxied link {name!r} on {_peer_name(proxy_owner)}"
                )

    def _sync_port_validators(self) -> None:
        """Install sibling-port overlap validators on peers that support runtime port reconfiguration."""
        for peer in self.peers:
            setter = getattr(peer, "set_port_validator", None)
            if callable(setter):
                setter(lambda proto, port, host, _owner=peer: self._validate_peer_port(_owner, proto, port, host))

    @property
    def ports(self) -> PortMap:
        """The run's port map: each link that leaves the run, by name, to the address a script opens its client
        on, as each component and then each peer states it, so a fake peer keeps out a link its component names.
        The run owns every address: the build hands each its share, and active runs rewrite faultable links to
        their fault-proxy endpoints.
        """
        raw = self._raw_ports()
        rewritten: dict[str, Any] = {}
        for name, entry in raw.items():
            if not isinstance(entry, MappingABC):
                rewritten[name] = entry
                continue
            copied = dict(entry)
            if name in self._proxied_ports:
                published_port, published_host = self._proxied_ports[name]
                copied["port"] = published_port
                if "host" in copied:
                    copied["host"] = published_host
            rewritten[name] = copied
        return PortMap(rewritten, missing=raw._missing)

    def _sibling_ports_snapshot(self) -> MappingABC[str, MappingABC[str, Any]]:
        """Collect a frozen snapshot of live post-proxy ports and non-suppressed reserved ports."""
        live = self.ports
        merged: dict[str, Any] = {}
        for key, entry in live.items():
            if not isinstance(entry, MappingABC):
                continue
            copied = dict(entry)
            if key in self._proxied_ports and not copied.get("host"):
                _, published_host = self._proxied_ports[key]
                if published_host:
                    copied["host"] = published_host
            merged[key] = copied
        suppressed = set(live._missing)
        reserved: dict[str, dict[str, Any]] = {}
        for source in (*self.components(), *self._ordered_peers()):
            res_fn = getattr(source, "reserved_ports", None)
            if callable(res_fn) and isinstance(res := res_fn(), MappingABC):
                for key, entry in res.items():
                    if isinstance(entry, MappingABC):
                        reserved[key] = dict(entry)
        for key, entry in reserved.items():
            if key not in merged and key not in suppressed:
                merged[key] = entry
        return _freeze_port_value(merged)

    def _start_deferred_peers(self) -> None:
        """Deliver live sibling ports to each pass-two peer in order, start each, and bind its fault proxies."""
        while self._deferred_peers:
            if self._stop:
                return
            snapshot = self._sibling_ports_snapshot()
            if self._stop:
                return
            peer = self._deferred_peers.pop(0)
            # Track cleanup ownership from the first hook call so teardown stops resources acquired before start().
            self._cleanup_deferred.append(peer)
            set_ports = getattr(peer, "set_peer_ports", None)
            if callable(set_ports):
                set_ports(snapshot)
            if self._stop:
                return
            self._raw_ports_with_owners(pending_deferred=peer)
            if self._stop:
                return
            # Promote into self.peers before start() for liveness, port discovery, and reverse-order teardown.
            self._cleanup_deferred.remove(peer)
            self.peers.insert(0, peer)
            try:
                peer.start()
            except RunError:
                raise
            except Exception as exc:
                raise RunError(f"the {_peer_name(peer)} peer couldn't start: {exc}{self._peer_report()}") from exc
            if self._stop:
                return
            # Check and proxy any faultable ports published by the newly started pass-two peer.
            self._setup_port_proxies()

    def roles(self) -> dict[str, list]:
        """Each role's components, by role, each list in the order its components run."""
        return self.engine.roles()

    def components(self) -> list:
        """Every component of the run, in ring order: the sensors, the estimators, the guidances, the controllers,
        the loop end of each configured peer's inputs, the command elements, the actuators and the force
        elements.
        """
        return self.engine.components()

    @property
    def num_envs(self) -> int:
        """Number of parallel environments in the batch."""
        return self.engine.num_envs

    def reset_envs(self, env_ids=None) -> None:
        """Reset per-environment state on physics and every component in ring order."""
        self.engine.reset_envs(env_ids)

    def _record_peers(self, peers: list | None = None) -> None:
        """After the peers stopped, let the active sink append peer-owned logs when it exposes ``record_peers``."""
        targets = self.peers if peers is None else peers
        record_peers = getattr(self.sink, "record_peers", None)
        if not targets or not callable(record_peers):
            return
        try:
            record_peers(targets)
        except Exception as exc:
            logger.warning(f"adding a peer's rows to the recording failed ({exc})")

    def _record_component_series(self, components: list) -> None:
        """After teardown closes the recording, append scoped derived series from opting-in components."""
        sources = [c for c in components if callable(getattr(c, "recording_series", None))]
        record_series = getattr(self.sink, "record_component_series", None)
        if not sources or not callable(record_series):
            return
        scopes = {id(c): p for c in sources if (p := self.engine.path_of(c))}
        try:
            record_series(sources, scopes=scopes)
        except Exception as exc:
            logger.warning(f"adding a component's derived series to the recording failed ({exc})")

    def _attach(self, tick, waiting: list) -> None:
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
        polls = self.engine.poll_stages(waiting)
        deadline = time.monotonic() + self.preroll_timeout
        while not all(c.attached for c in waiting):
            if self._stop:
                return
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

    def _loop(self, tick, waiting: list):
        """The steady loop as a generator: one control tick per ``yield``, which step() drives.
        Each tick advances the clock, opens its log, then delegates segment stepping to :attr:`engine`.
        A host stage that reports its peer gone fails the run, and a tick a stage marked done ends it
        once the tick completes. While the peers of ``waiting`` boot, the preroll, a tick whose host stage
        gets no answer still steps, records its row and moves on, with no ``yield``, until the first tick
        that every host stage answers, within ``preroll_timeout``, or until a peer exits. The ``finally``
        stamps the RTF, so it runs whether the generator runs out or closes early on stop.

        Raises:
            RunError: A peer gave no first answer within ``preroll_timeout``, exited before or during the run,
                or stopped answering after it.
        """
        count = 0
        self._terminal = False
        t0 = time.monotonic()  # for the end-to-end RTF, sim-time advanced / wall-time, of the live run
        # Steady-state window: the RTF measurement starts here so it excludes lazy kernel compilation and
        # the initial settle.
        warmup_steps = 250
        t_warm = None
        steps_warm = 0
        prerolling = bool(waiting)
        tick.timeout = 0.05 if prerolling else self.exchange_timeout
        deadline = time.monotonic() + self.preroll_timeout
        prof = self._make_profiler("graph" if self.engine.graphs is not None else "eager")
        with self._ctrl_cond:
            seen_pace_gen = self._pace_gen
        try:
            while not self._stop and not tick.done and (self.max_steps is None or count < self.max_steps):
                was_prerolling = prerolling
                if prerolling:
                    with self._ctrl_cond:
                        cancelled = (
                            not self._in_run and self._stepping_req is not None and self._stepping_req.done.is_set()
                        )
                    if cancelled:
                        yield
                        continue
                    active_step = None
                else:
                    boundary = self._wait_at_tick_boundary()
                    if boundary is _BOUNDARY_CANCEL:
                        yield
                        continue
                    active_step = boundary if isinstance(boundary, _LoopReq) else None
                if self._stop:
                    break
                if not prerolling and self.peers:
                    self._check_peers_alive()
                count += 1
                prof.tick_begin()
                if count == warmup_steps:
                    t_warm, steps_warm = time.monotonic(), count
                failed = False
                stepped = False
                try:
                    outcome = self.engine.step_once(
                        on_tick_open=self._begin_log,
                        on_gpu_begin=prof.gpu_begin,
                        on_gpu_end=prof.gpu_end,
                        on_mark=prof.mark,
                        allow_unanswered=prerolling,
                    )
                    stepped = True
                    if not outcome.answered and not prerolling:
                        count -= 1  # the lost tick didn't advance the sim
                        if self._stop:
                            break
                        if self.peers:
                            self._check_peers_alive(confirm=True)
                        owner = _label(outcome.unanswered_owner)
                        stage_name = (
                            outcome.unanswered_stage.name if outcome.unanswered_stage is not None else "<unknown>"
                        )
                        within = f" within {tick.timeout}s" if tick.timeout is not None else ""
                        raise RunError(
                            f"{owner} lost its peer: no answer in its {stage_name} stage{within}{self._peer_report()}"
                        )
                    self._flush_block(outcome.drained_block)
                except BaseException:
                    if not stepped and getattr(self.engine, "last_tick_rewound", False):
                        count -= 1
                    failed = True
                    raise
                finally:
                    self._forward_frames(suppress_errors=failed)
                self._log_rtf(float(tick.t.sim_time))  # the live RTF, about once a second of wall time
                if was_prerolling and outcome.answered and active_step is None:
                    with self._ctrl_cond:
                        if self._paused and self._pending_steps and self._pending_steps[0].remaining > 0:
                            active_step = self._pending_steps[0]
                            active_step.remaining -= 1
                            if active_step.remaining <= 0:
                                self._pending_steps.popleft()
                            self._active_step = active_step
                if self.on_tick is not None:
                    self.on_tick(tick.state, tick.t, count)  # post-step observer, a demo and test hook
                if active_step is None:
                    seen_pace_gen = self._pace_tick(seen_pace_gen)
                prof.mark("log")
                prof.tick_end()
                terminal = tick.done or (self.max_steps is not None and count >= self.max_steps)
                self._terminal = terminal
                if prerolling:
                    names = " and ".join(_label(c) for c in waiting)
                    if not outcome.answered:
                        if self._stop:
                            break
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
                self._commit_step(active_step)
                if self._close_pending:
                    break
                yield  # one control tick complete: step() returns here
            if count == 0 and not self._stop and self.peers:
                self._check_peers_alive(confirm=True)
        finally:
            with self._ctrl_cond:
                self._fail_pending_controls("simulation ended before control request completed")
            self._record_rtf(count, t0, t_warm, steps_warm)
            prof.close()
            self.run_stats["profile"] = prof.stats()

    def _fault_link_registry(self) -> tuple[dict[str, tuple[Any, int]], tuple[str, ...], dict[str, list[str]]]:
        """Collect all faultable link relays from explicit mappings, port proxies, components, and peers exposing ``fault_links()``."""
        sources: list[Mapping[str, Any]] = [self._explicit_fault_links, self._port_proxies]
        for source in (*self.components(), *self.peers):
            fn = getattr(source, "fault_links", None)
            if callable(fn):
                sources.append(fn())
        relay_names: dict[int, list[str]] = {}
        relay_objs: dict[int, Any] = {}
        name_owners: dict[str, list[int]] = {}
        for mapping in sources:
            for name, raw_relay in mapping.items():
                relay = raw_relay.relay if isinstance(raw_relay, _SerialLinkBase) else raw_relay
                rid = id(relay)
                relay_objs[rid] = relay
                names = relay_names.setdefault(rid, [])
                if name not in names:
                    names.append(name)
                owners = name_owners.setdefault(name, [])
                if rid not in owners:
                    owners.append(rid)

        taken = set(name_owners) | set(self._link_canonical) | set(self._link_disambig.values())
        reserved_canon = set(self._link_canonical) | set(self._link_disambig.values())
        for rid, names in relay_names.items():
            if rid in self._link_slots:
                continue
            unique = [n for n in names if len(name_owners[n]) == 1]
            if unique and unique[0] not in reserved_canon:
                canon = unique[0]
            else:
                k = 0
                while (cand := f"{names[0]}#{k}") in taken:
                    k += 1
                canon = cand
            slot = len(self._link_canonical)
            self._link_canonical.append(canon)
            self._link_slots[rid] = (slot, canon)
            taken.add(canon)
            reserved_canon.add(canon)

        ambiguous_names = {name for name, owners in name_owners.items() if len(owners) > 1}
        primary_alias: dict[int, str] = {}
        for rid, names in relay_names.items():
            _slot, canon = self._link_slots[rid]
            canon_ok = canon not in ambiguous_names and (canon not in name_owners or name_owners[canon] == [rid])
            if canon_ok:
                primary_alias[rid] = canon
                continue
            alt = next((n for n in names if n not in ambiguous_names and len(name_owners[n]) == 1), None)
            if alt is not None:
                primary_alias[rid] = alt
                continue
            existing = self._link_disambig.get(rid)
            if existing is not None and existing not in name_owners:
                primary_alias[rid] = existing
                continue
            k = 0
            while (cand := f"{canon}#{k}") in taken:
                k += 1
            self._link_disambig[rid] = cand
            taken.add(cand)
            primary_alias[rid] = cand

        aliases: dict[str, tuple[Any, int]] = {}
        for rid, names in relay_names.items():
            slot, canon = self._link_slots[rid]
            aliases[primary_alias[rid]] = (relay_objs[rid], slot)
            if canon not in ambiguous_names and (canon not in name_owners or name_owners[canon] == [rid]):
                aliases[canon] = (relay_objs[rid], slot)
            for n in names:
                if len(name_owners[n]) == 1:
                    aliases[n] = (relay_objs[rid], slot)
        ambiguous = {
            name: [primary_alias[rid] for rid in owners] for name, owners in name_owners.items() if len(owners) > 1
        }
        return aliases, tuple(self._link_canonical), ambiguous

    def inject(
        self,
        path: str,
        mode: str,
        *,
        bias: Any = None,
        rate: Any = None,
        value: Any = None,
        delay_ms: float | None = None,
        loss: float | None = None,
        rate_kbps: float | None = None,
    ) -> None:
        """Inject or clear a signal fault or link fault on ``path``."""
        if self.engine.tick is None:
            raise RuntimeError("sim.inject() requires a started run (call sim.start() first)")
        link_map, canonical, ambiguous = self._fault_link_registry()
        force_kind: str | None = None
        target = path
        if path.startswith("signal:"):
            force_kind, target = "signal", path.removeprefix("signal:")
        elif path.startswith("link:"):
            force_kind, target = "link", path.removeprefix("link:")
        if force_kind != "signal" and target in ambiguous:
            raise ValueError(f"ambiguous link name {target!r}; specify one of {ambiguous[target]}")
        in_links = force_kind != "signal" and target in link_map
        in_signals = force_kind != "link" and target in self.engine.signals
        if in_links and in_signals:
            raise ValueError(
                f"ambiguous target {path!r}: matches both a signal and a link; "
                f"prefix with 'signal:{target}' or 'link:{target}'"
            )
        if in_links:
            if bias is not None or rate is not None or value is not None:
                raise ValueError(f"link fault on {target!r} does not accept signal arguments bias=, rate=, or value=")
            if mode not in ("ok", "off", "degrade"):
                raise ValueError(f"unknown link fault mode {mode!r}; expected 'ok', 'off', or 'degrade'")
            relay, slot = link_map[target]
            if mode in ("ok", "off"):
                if delay_ms is not None or loss is not None or rate_kbps is not None:
                    raise ValueError(f"link fault mode {mode!r} does not accept delay_ms=, loss=, or rate_kbps=")
                mode_code = 0 if mode == "ok" else 1
                delay_f, loss_f, rate_opt = 0.0, 0.0, None
            else:
                delay_val = 0.0 if delay_ms is None else delay_ms
                loss_val = 0.0 if loss is None else loss
                if (
                    isinstance(delay_val, bool)
                    or not isinstance(delay_val, int | float)
                    or not math.isfinite(delay_val)
                    or delay_val < 0.0
                ):
                    raise ValueError(f"delay_ms must be non-negative and finite, got {delay_ms!r}")
                if (
                    isinstance(loss_val, bool)
                    or not isinstance(loss_val, int | float)
                    or not math.isfinite(loss_val)
                    or not 0.0 <= loss_val <= 1.0
                ):
                    raise ValueError(f"loss must be in [0.0, 1.0], got {loss!r}")
                if loss_val > 0.0 and getattr(relay, "is_stream", None) is not False:
                    raise ValueError(
                        f"stream link {target!r} can't drop bytes (loss={loss!r}); use delay_ms= or rate_kbps="
                    )
                if rate_kbps is not None and (
                    isinstance(rate_kbps, bool)
                    or not isinstance(rate_kbps, int | float)
                    or not math.isfinite(rate_kbps)
                    or rate_kbps <= 0.0
                ):
                    raise ValueError(f"rate_kbps must be positive and finite (or None), got {rate_kbps!r}")
                mode_code = 2
                delay_f = float(delay_val)
                loss_f = float(loss_val)
                rate_opt = None if rate_kbps is None else float(rate_kbps)

            # Prepare fallible recording setup (first-fault tapping and CUDA re-capture) before mutating the live relay.
            self.engine.prepare_link_fault(canonical, slot)

            rid = id(relay)
            if rid in self._link_state:
                prev_mode, prev_delay, prev_loss, prev_rate = self._link_state[rid]
            else:
                raw_cut = getattr(relay, "is_cut", None)
                raw_delay = getattr(relay, "delay_ms", None)
                raw_drop = getattr(relay, "drop_rate", None)
                raw_rate = getattr(relay, "rate_kbps", None) if hasattr(relay, "rate_kbps") else None
                prev_delay = (
                    float(raw_delay) if isinstance(raw_delay, int | float) and not isinstance(raw_delay, bool) else 0.0
                )
                prev_loss = (
                    float(raw_drop) if isinstance(raw_drop, int | float) and not isinstance(raw_drop, bool) else 0.0
                )
                prev_rate = (
                    float(raw_rate)
                    if isinstance(raw_rate, int | float) and not isinstance(raw_rate, bool) and raw_rate > 0.0
                    else None
                )
                if raw_cut is True:
                    prev_mode = "off"
                elif prev_delay > 0.0 or prev_loss > 0.0 or prev_rate is not None:
                    prev_mode = "degrade"
                else:
                    prev_mode = "ok"

            # Commit recording writes BEFORE mutating the live relay so a failed buffer write never cuts
            # the relay or discards delayed frames queued in flight; roll back both if the relay rejects it.
            prev_rec_mode, prev_rec_delay, prev_rec_loss, prev_rec_rate = self.engine.read_link_fault(slot)
            self.engine.write_link_fault(
                slot,
                mode_code,
                delay_ms=delay_f,
                loss=loss_f,
                rate_kbps=0.0 if rate_opt is None else rate_opt,
            )

            def _rollback_all() -> None:
                try:
                    self.engine.write_link_fault(
                        slot,
                        prev_rec_mode,
                        delay_ms=prev_rec_delay,
                        loss=prev_rec_loss,
                        rate_kbps=prev_rec_rate,
                    )
                except Exception as exc:
                    logger.warning(f"rolling back recorded link fault for {target!r} failed ({exc})")
                steps: list[Callable[[], Any]] = [
                    lambda: relay.set_delay_ms(prev_delay),
                    lambda: relay.set_drop_rate(prev_loss),
                    lambda: relay.set_rate_kbps(prev_rate),
                    relay.cut if prev_mode == "off" else relay.restore,
                ]
                for step in steps:
                    try:
                        step()
                    except Exception as exc:
                        logger.warning(f"rolling back relay state for {target!r} failed ({exc})")

            try:
                if mode == "ok":
                    relay.set_delay_ms(0.0)
                    relay.set_drop_rate(0.0)
                    relay.set_rate_kbps(None)
                    relay.restore()
                elif mode == "off":
                    relay.cut()
                else:
                    relay.set_delay_ms(delay_f)
                    relay.set_drop_rate(loss_f)
                    relay.set_rate_kbps(rate_opt)
                    relay.restore()
            except BaseException:
                _rollback_all()
                raise
            if mode == "off":
                self._link_state[rid] = ("off", prev_delay, prev_loss, prev_rate)
            else:
                self._link_state[rid] = (mode, delay_f, loss_f, rate_opt)
            return
        if not in_signals:
            raise KeyError(path)
        if delay_ms is not None or loss is not None or rate_kbps is not None:
            raise ValueError(
                f"signal fault on {target!r} does not accept link arguments delay_ms=, loss=, or rate_kbps="
            )
        self.engine.inject(target, mode, bias=bias, rate=rate, value=value)

    def step(self, n: int | None = None) -> bool:
        """Advance the run one control tick, returning ``True`` if a tick ran or ``False`` when the run has
        ended: mission complete / ``max_steps`` / ``stop()``. Once ended or closed, further calls return
        ``False`` immediately without restarting setup.

        Raises:
            RunError: The setup failed, for example a peer that never answered, or the run lost a peer;
                teardown has run.
        """
        tid = threading.get_ident()
        with self._ctrl_cond:
            if n is None and (self._ended or self._closing):
                ended_zero_arg = True
                req = None
                steps = 1
            elif n is None and not (self._in_run and tid != self._loop_tid):
                ended_zero_arg = False
                req = None
                steps = 1
            else:
                ended_zero_arg = False
                steps = 1 if n is None else n
                if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                    raise ValueError(f"steps must be a positive integer, got {n!r}")
                if self._ended or self._closing:
                    raise RuntimeError("cannot step after the run has ended")
                if not self._paused:
                    raise NotPausedError("step(n) can only be called while the loop is paused")
                if (self._in_run or self._stepping) and tid == self._loop_tid:
                    raise RuntimeError("cannot call step(n) from the active loop thread")
                req = _LoopReq(remaining=steps)
                self._pending_steps.append(req)
                self._ctrl_cond.notify_all()
        if ended_zero_arg:
            if self._ended:
                self._restore_stop_signals()
            return False
        if req is None:
            return self._step_one()
        while not req.done.is_set() and self._step_one(stop_if=req):
            pass
        if self._ended:
            self._restore_stop_signals()
        if req.error is not None:
            raise req.error
        return req.ran == steps

    def _step_one(self, *, stop_if: _LoopReq | None = None) -> bool:
        tid = threading.get_ident()
        with self._ctrl_cond:
            while ((self._in_run or self._stepping) and self._loop_tid != tid) or self._direct_busy or self._closing:
                if self._ended or self._closing or (stop_if is not None and stop_if.done.is_set()):
                    return False
                self._ctrl_cond.wait(timeout=0.05)
            if self._ended or self._closing or (stop_if is not None and stop_if.done.is_set()):
                return False
            self._stepping = True
            prev_tid = self._loop_tid
            self._loop_tid = tid
            self._stepping_req = stop_if
            if self._ticks_iter is None:
                self._ticks_iter = self._ticks()
            it = self._ticks_iter
        self._install_stop_signals()
        ended = False
        try:
            next(it)
            return True
        except BaseException as exc:
            ended = True
            if isinstance(exc, StopIteration):
                return False
            raise
        finally:
            released = False
            need_close = False
            try:
                while True:
                    with self._ctrl_cond:
                        if not ended and not self._in_run and not self._stop and self._pending_actions:
                            act = self._pending_actions.popleft()
                        else:
                            self._stepping = False
                            self._stepping_req = None
                            self._loop_tid = prev_tid if self._in_run else None
                            if ended or self._stop:
                                if ended:
                                    self._ticks_iter = None
                                    self._ended = True
                                self._fail_pending_controls("simulation ended before control request completed")
                            need_close = not ended and not self._in_run and self._close_pending
                            self._ctrl_cond.notify_all()
                            released = True
                            break
                    self._run_action(act)
            finally:
                if not released:
                    with self._ctrl_cond:
                        self._stepping = False
                        self._stepping_req = None
                        self._loop_tid = prev_tid if self._in_run else None
                        self._fail_pending_controls("simulation interrupted before control request completed")
            if need_close:
                self.close()

    def run(self) -> None:
        """Drive the full run to completion: exhaust the tick generator, setup, loop and teardown.

        Side effects only: advances the simulation and populates ``run_stats``. The same as stepping
        until :meth:`step` returns ``False``; every non-stepped run uses it: ``nexus run``, the
        examples' ``sim.run()``.

        Raises:
            RunError: The setup failed, for example a peer that never answered, or the run lost a peer;
                teardown has run.
        """
        tid = threading.get_ident()
        with self._ctrl_cond:
            while self._stepping or self._direct_busy or self._in_run or self._closing:
                if self._ended or self._closing:
                    return
                self._ctrl_cond.wait(timeout=0.05)
            if self._ended or self._closing:
                return
            self._in_run = True
            self._loop_tid = tid
        self._install_stop_signals()
        try:
            while self._step_one():
                pass
        except BaseException:
            if self._ticks_iter is not None:
                self.close(suppress_sink_errors=True)
            raise
        finally:
            with self._ctrl_cond:
                self._in_run = False
                self._loop_tid = None
                self._fail_pending_controls("simulation ended before control request completed")
            self._restore_stop_signals()

    def close(self, *, suppress_sink_errors: bool = False) -> None:
        """Tear down the run, ``Sim.stop()``. A partially stepped run closes its tick generator, running
        its ``finally``, RTF stamp + logs/controller/peers teardown. A run that never stepped runs the
        same single ``ExitStack`` teardown path. Idempotent once the run has ended or closed.
        """
        tid = threading.get_ident()
        prev_tid: int | None = None
        with self._ctrl_cond:
            self._suppress_sink_errors = self._suppress_sink_errors or suppress_sink_errors
            if self._ended:
                done_now = True
                it = None
                run_teardown = False
            elif self._closing:
                self._stop = True
                self._paused = False
                self._ctrl_cond.notify_all()
                while self._closing and self._loop_tid != tid:
                    self._ctrl_cond.wait(timeout=0.05)
                done_now = True
                it = None
                run_teardown = False
            elif (self._stepping or self._in_run) and self._loop_tid != tid:
                self._stop = True
                self._paused = False
                self._close_pending = True
                self._ctrl_cond.notify_all()
                done_now = True
                it = None
                run_teardown = False
            elif self._ticks_iter is not None and getattr(self._ticks_iter, "gi_running", False):
                self._stop = True
                self._paused = False
                self._close_pending = True
                self._ctrl_cond.notify_all()
                done_now = True
                it = None
                run_teardown = False
            else:
                self._closing = True
                self._stop = True
                self._paused = False
                self._fail_pending_controls("simulation closed before control request completed")
                while self._direct_busy and self._loop_tid != tid:
                    self._ctrl_cond.wait(timeout=0.05)
                prev_tid = self._loop_tid
                self._loop_tid = tid
                it = self._ticks_iter
                run_teardown = it is None and not self._ended
                done_now = False
        if done_now:
            if self._ended:
                self._restore_stop_signals()
            return
        busy = False
        try:
            if it is not None:
                try:
                    it.close()  # GeneratorExit → the loop's finally, RTF, + _ticks' finally, close
                except ValueError as exc:
                    if "generator already executing" not in str(exc):
                        raise
                    busy = True
                    with self._ctrl_cond:
                        self._close_pending = True
                        self._stop = True
                        self._ctrl_cond.notify_all()
            elif run_teardown:
                self._teardown(suppress_errors=self._suppress_sink_errors)
        finally:
            with self._ctrl_cond:
                self._closing = False
                if not busy:
                    self._suppress_sink_errors = False
                    self._ticks_iter = None
                    self._ended = True
                self._loop_tid = prev_tid if self._in_run else None
                self._ctrl_cond.notify_all()
            if not busy:
                self._restore_stop_signals()


def _freeze_port_value(value: Any) -> Any:
    if isinstance(value, MappingABC):
        return MappingProxyType({k: _freeze_port_value(v) for k, v in value.items()})
    return tuple(_freeze_port_value(v) for v in value) if isinstance(value, (list, tuple)) else value


Loop = SessionRunner

__all__ = ["ROLE_FOLDERS", "Loop", "NotPausedError", "SessionRunner", "TickEngine"]
