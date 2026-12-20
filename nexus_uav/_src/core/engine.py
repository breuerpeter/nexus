"""Pure deterministic tick engine: ring assembly, signal wiring, graph capture, and recording.

:class:`TickEngine` owns deterministic per-tick simulation mechanics with no wall-clock,
peer management, signal handlers, or recording-sink callbacks. Wall-clock pacing, peer lifecycle,
recording-sink streaming, and ``ExitStack`` teardown live in
:class:`~nexus_uav._src.core.loop.SessionRunner`.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import warp as wp

from .clock import DeviceClock
from .interfaces import Stage, Tick
from .schema import Image, PointCloud, PoseTwist
from .signals import HostBuffer, Signal, _declared, _device_list, as_env_ids, wire
from .stages import SUBSTEP_ROLES, TICK_ROLES, Bound, Segment, build_ring, partition, plan_line, start_stages

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from nexus_uav._src.recording import Recorder

    from .interfaces import Clock, Component, Physics

ROLE_FOLDERS = {
    "command": "vehicle/commands",
    "actuator": "vehicle/actuators",
    "force": "vehicle/forces",
    "estimator": "vehicle/estimators",
    "guidance": "guidance",
    "controller": "vehicle/controllers",
    "sensor": "vehicle/sensors",
}


def _on_cuda() -> bool:
    """Whether the active Warp device captures graphs: a CUDA device."""
    return bool(wp.get_device().is_cuda)


def instance_label(component: Any) -> str:
    """Return a component's instance name, the leaf of its path: its ``name``, else its class's name."""
    return str(component.name or type(component).__name__)


@dataclass(frozen=True, slots=True)
class TickOutcome:
    """Deterministic result of one :meth:`TickEngine.step_once` execution."""

    answered: bool
    unanswered_stage: Stage | None = None
    unanswered_owner: Any = None
    drained_block: tuple[int, int] | None = None


class TickEngine:
    """Pure deterministic stepping, signal-bus, CUDA-graph capture, and recorder engine."""

    def __init__(
        self,
        *,
        clock: Clock,
        physics: Physics,
        sensors: Iterable[Component] = (),
        controllers: Iterable[Component] = (),
        estimators: Iterable[Component] = (),
        guidances: Iterable[Component] = (),
        commands: Iterable[Component] = (),
        actuators: Iterable[Component] = (),
        forces: Iterable[Component] = (),
        peer_inputs: Iterable[Component] = (),
        connections: Iterable[tuple] | None = None,
        recorder: Recorder | None = None,
        exchange_timeout: float = 2.0,
        physics_substeps: int = 1,
        num_envs: int | None = None,
    ) -> None:
        self.clock = clock
        self.physics = physics
        self.commands = list(commands)
        self.actuators = list(actuators)
        self.forces = list(forces)
        self.sensors = list(sensors)
        self.controllers = list(controllers)
        self.estimators = list(estimators)
        self.guidances = list(guidances)
        self.peer_inputs = list(peer_inputs)
        self.connections = list(connections or ())
        self.recorder = recorder
        self.exchange_timeout = exchange_timeout
        self.physics_substeps = int(physics_substeps)
        phys_envs = getattr(physics, "num_envs", None)
        raw_envs = (1 if phys_envs is None else phys_envs) if num_envs is None else num_envs
        if isinstance(raw_envs, bool) or not isinstance(raw_envs, int) or raw_envs < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {raw_envs!r}")
        if phys_envs is not None and raw_envs != int(phys_envs):
            raise ValueError(f"num_envs={raw_envs} disagrees with physics.num_envs={phys_envs}")
        self.num_envs = raw_envs

        self._paths: dict[int, str] = {id(physics): "vehicle"}
        self.signals: dict[str, Signal] = {}
        self._frame_signals: list[tuple[object, str, Signal]] = []
        self._frame_writes: dict[str, int] = {}
        self._device_clock = DeviceClock(self.clock.dt)

        self.ring: list[Bound] = []
        self.segments: list[Segment] = []
        self.graphs: list[Any] | None = None
        self.captured: bool = False
        self.tick: Tick | None = None
        self.owners: dict[int, Any] = {}

    def roles(self) -> dict[str, list]:
        """Return each role's components, by role, each list in the order its components run."""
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
        """Return every component of the run, in ring order."""
        roles = self.roles()
        return [c for role in (*TICK_ROLES, *SUBSTEP_ROLES) for c in roles[role]]

    def path_of(self, component: Any) -> str | None:
        """Return the resolved entity path for ``component``, or ``None`` if unregistered."""
        return self._paths.get(id(component))

    def register_path(self, component: Any, path: str) -> None:
        """Record ``path`` as the entity path for ``component``."""
        self._paths[id(component)] = path

    def resolve_paths(self, on_new: Callable[[Any, str], None] | None = None) -> None:
        """Resolve entity paths for all components and check uniqueness per non-substep role."""
        roles = self.roles()
        for role, folder in ROLE_FOLDERS.items():
            first: dict[str, object] = {}
            for component in roles[role]:
                name = instance_label(component)
                if name in first and role not in SUBSTEP_ROLES:
                    declared = [type(c).__name__ for c in (first[name], component)]
                    raise ValueError(
                        f"{role}s {declared[0]} and {declared[1]} share the name {name!r}: a recorded row's path "
                        f"ends in its {role}'s name, so name one apart"
                    )
                first[name] = component
                if id(component) not in self._paths:
                    path = f"{folder}/{name}"
                    self._paths[id(component)] = path
                    if on_new is not None:
                        on_new(component, path)

    def _default_links(self, ring: list[Bound]) -> list[tuple]:
        """Return default base-body pose links for readers with no explicit connection."""
        writes, reads = _declared(ring)
        named = {(id(reader), name) for reader, name, *_ in self.connections}
        return [
            (bound.component, name, self.physics, f"body/{self.physics.base_body}")
            for name, readers in reads.items()
            if name not in writes
            for bound, signal in readers
            if signal.type is PoseTwist and (id(bound.component), name) not in named
        ]

    def _tap_signals(self, ring: list[Bound]) -> None:
        """Index written signals by path, tap device signals into the recorder, and track media signals."""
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

    def _check_estimator(self, ring: list[Bound]) -> None:
        """Verify an estimator exists whenever a guidance or controller reads ``estimate``."""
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

    def _check_guidance(self, ring: list[Bound]) -> None:
        """Verify at least one controller reads a signal written by guidance when guidances exist."""
        if not self.guidances:
            return
        written = {s.name for b in ring if b.role == "guidance" for s in b.stage.writes}
        if not written & {s.name for b in ring if b.role == "controller" for s in b.stage.reads}:
            names = " and ".join(dict.fromkeys(type(c).__name__ for c in self.controllers))
            raise TypeError(
                f"{names} reads no setpoint, so this run takes no guidance: a guidance "
                "writes the setpoint a controller reads, and PX4 flies its own missions"
            )

    def _check_signal_batches(self, ring: list[Bound]) -> None:
        """Verify every non-clock device signal and component batch size matches ``self.num_envs``."""
        clock_buffers = {id(self._device_clock.time.buffer), id(self._device_clock.time_ns.buffer)}
        seen: set[int] = set()
        for bound in ring:
            if id(bound) in seen or bound.component is self._device_clock:
                continue
            seen.add(id(bound))
            for signal in (*bound.stage.reads, *bound.stage.writes):
                if signal.device:
                    if id(signal.buffer) in clock_buffers:
                        continue
                    if signal.num_envs != self.num_envs:
                        raise ValueError(
                            f"{type(bound.component).__name__} signal {signal.name!r} has batch size "
                            f"{signal.num_envs}, expected {self.num_envs}"
                        )
                elif _device_list(signal):
                    buffers = [buf for buf in (signal.buffer or ()) if isinstance(buf, wp.array)]
                    all_clock = bool(buffers) and all(id(buf) in clock_buffers for buf in buffers)
                    if not all_clock and signal.shape is not None and signal.num_envs != self.num_envs:
                        raise ValueError(
                            f"{type(bound.component).__name__} signal {signal.name!r} has batch size "
                            f"{signal.num_envs}, expected {self.num_envs}"
                        )
                    for buf in buffers:
                        if id(buf) not in clock_buffers and buf.shape[0] != self.num_envs:
                            raise ValueError(
                                f"{type(bound.component).__name__} signal {signal.name!r} reads buffer with batch "
                                f"size {buf.shape[0]}, expected {self.num_envs}"
                            )
        for component in self.components():
            comp_envs = getattr(component, "num_envs", None)
            if comp_envs is not None and not isinstance(comp_envs, bool) and int(comp_envs) != self.num_envs:
                raise ValueError(
                    f"{type(component).__name__}.num_envs={comp_envs} disagrees with engine num_envs={self.num_envs}"
                )

    def _record_tick(self) -> None:
        """Record stage: snapshot tapped device signals stamped with the device clock's time."""
        if self.recorder is not None:
            self.recorder.record(self._device_clock.time.buffer)

    def iter_frames(self) -> Iterator[tuple[object, str, Any]]:
        """Yield newly written host camera frames and point clouds one signal at a time."""
        for component, full, signal in self._frame_signals:
            buf = signal.buffer
            if isinstance(buf, HostBuffer) and buf.writes != self._frame_writes.get(full, 0):
                self._frame_writes[full] = buf.writes
                if buf.value is not None:
                    yield (component, full, buf.value)

    def collect_frames(self) -> list[tuple[object, str, Any]]:
        """Return the newest written host frame or point cloud per signal since the earlier call.

        Host signals keep only their newest value in :class:`HostBuffer`, so callers must collect
        once per tick to observe every frame from a sensor that writes each tick.
        """
        return list(self.iter_frames())

    def commit(self) -> tuple[int, int] | None:
        """Commit one recorded row and return any drained staging block ``(start, stop)``."""
        return None if self.recorder is None else self.recorder.commit()

    def build(self, *, on_new_path: Callable[[Any, str], None] | None = None) -> Tick:
        """Reset physics, build and wire the stage ring, tap signals, partition segments, and create ``Tick``."""
        state = self.physics.reset()
        record = Stage("record", "device", lambda tick: self._record_tick())
        self.resolve_paths(on_new=on_new_path)
        ring = build_ring(
            clock=self._device_clock,
            physics=self.physics,
            roles=self.roles(),
            record=record,
            substeps=self.physics_substeps,
        )
        self._check_estimator(ring)
        wire(ring, [*self.connections, *self._default_links(ring)])
        self._check_signal_batches(ring)
        self._tap_signals(ring)
        self._check_guidance(ring)
        segments = partition(ring)
        captured = _on_cuda()
        tick = Tick(
            state=state,
            t=self.clock.now(),
            dt=self.clock.dt / self.physics_substeps,
            period=self.clock.dt,
            timeout=self.exchange_timeout,
            base=getattr(self.physics, "base_body_index", getattr(self.physics, "base_index", 0)),
            control=getattr(self.physics, "control", None),
            num_envs=self.num_envs,
        )
        self._device_clock.set(tick.t)
        self.ring, self.segments, self.captured = ring, segments, captured
        self.graphs, self.tick = None, tick
        self.owners = {id(b.stage): b.component for b in ring}
        return tick

    def plan_summary(self) -> str:
        """Return the human-readable execution plan line for the built segments."""
        return plan_line(self.segments, self.captured)

    def run_start(self, waiting: Sequence[Component] = ()) -> tuple[int, int] | None:
        """Run the start pass over the initial state at sim time zero and commit its row."""
        assert self.tick is not None
        for st in start_stages(self.ring, waiting):
            st.run(self.tick)
        return self.commit()

    def _preload_cpu_modules(self) -> None:
        """Compile Warp kernel modules owned or imported by device stages before peers attach on CPU."""
        kernel_type = getattr(wp, "Kernel", None)
        if kernel_type is None:
            return
        seen_ids: set[int] = set()
        seen_mods: set[str] = set()
        found_modules: dict[str, Any] = {}

        def _add_wp_module(mod_obj: Any) -> None:
            if mod_obj is not None and getattr(mod_obj, "kernels", None):
                found_modules.setdefault(mod_obj.name, mod_obj)

        def _scan_namespace(ns: dict[str, Any], pkg_root: str | None, *, follow_submodules: bool) -> None:
            for val in ns.values():
                if isinstance(val, kernel_type):
                    _add_wp_module(getattr(val, "module", None))
                elif (
                    follow_submodules
                    and isinstance(val, types.ModuleType)
                    and pkg_root
                    and (val.__name__ == pkg_root or val.__name__.startswith(f"{pkg_root}."))
                    and val.__name__ not in seen_mods
                ):
                    seen_mods.add(val.__name__)
                    _scan_namespace(vars(val), pkg_root, follow_submodules=False)

        def _collect_module(name: str | None) -> None:
            if not isinstance(name, str) or name in seen_mods:
                return
            seen_mods.add(name)
            py_mod = sys.modules.get(name)
            if py_mod is None:
                return
            pkg_root = name.split(".", 1)[0] if "." in name else name
            _scan_namespace(vars(py_mod), pkg_root, follow_submodules=True)

        def _collect_callable(fn: Any) -> None:
            target = getattr(fn, "__func__", fn)
            _collect_module(getattr(target, "__module__", None))
            globs = getattr(target, "__globals__", None)
            if isinstance(globs, dict):
                mod_name = getattr(target, "__module__", "")
                pkg_root = mod_name.split(".", 1)[0] if isinstance(mod_name, str) and mod_name else None
                _scan_namespace(globs, pkg_root, follow_submodules=True)
            for cell in getattr(target, "__closure__", None) or ():
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(val, kernel_type):
                    _add_wp_module(getattr(val, "module", None))
                else:
                    _collect(val, 1)

        def _collect(obj: Any, depth: int = 0) -> None:
            if obj is None or isinstance(obj, bool | int | float | str | bytes | dict | set):
                return
            if isinstance(obj, kernel_type):
                _add_wp_module(getattr(obj, "module", None))
                return
            oid = id(obj)
            if oid in seen_ids:
                return
            seen_ids.add(oid)
            if callable(obj) and (hasattr(obj, "__globals__") or hasattr(obj, "__func__")):
                _collect_callable(obj)
            explicit = getattr(obj, "warp_modules", None)
            if isinstance(explicit, list | tuple | set | frozenset):
                for entry in explicit:
                    if isinstance(entry, str):
                        _add_wp_module(wp.get_module(entry))
                    elif isinstance(entry, types.ModuleType):
                        _add_wp_module(wp.get_module(entry.__name__))
                    else:
                        _add_wp_module(entry)
            _collect_module(getattr(obj, "__module__", None))
            if depth >= 4:
                return
            if isinstance(obj, list | tuple):
                for item in obj:
                    _collect(item, depth + 1)
                return
            attrs = getattr(obj, "__dict__", None)
            if attrs is not None:
                for val in attrs.values():
                    _collect(val, depth + 1)

        for seg in self.segments:
            if seg.kind != "device":
                continue
            for st in seg.stages:
                _collect(st.run)
                owner = self.owners.get(id(st))
                if owner is not None and owner is not self.physics:
                    _collect(owner)

        if found_modules:
            wp.force_load(device=wp.get_device(), modules=list(found_modules.values()))

    def capture(self) -> None:
        """Capture each device segment into a CUDA graph, or compile CPU Warp kernels before peers connect."""
        if not self.captured:
            self.graphs = None
            self._preload_cpu_modules()
            return
        assert self.tick is not None
        wp.synchronize()  # complete the start before a capture opens
        graphs: list[Any] = []
        for seg in self.segments:
            if seg.kind != "device":
                graphs.append(None)
                continue
            with wp.ScopedCapture() as cap:
                for st in seg.stages:
                    st.run(self.tick)
            graphs.append(cap.graph)
        self.graphs = graphs

    def poll_stages(self, waiting: Sequence[Component]) -> list[Stage]:
        """Return host stages owned by ``waiting`` components for peer attachment polling."""
        return [b.stage for b in self.ring if b.stage.kind == "host" and any(b.component is c for c in waiting)]

    def reset_envs(self, env_ids: Any = None) -> None:
        """Check ``env_ids`` and reset physics when supported and each component once in ring order."""
        ids = as_env_ids(env_ids, num_envs=self.num_envs)
        if ids is not None and len(ids) == 0:
            return
        reset_physics = getattr(self.physics, "on_reset", None)
        if callable(reset_physics):
            reset_physics(ids)
        roles = self.roles()
        seen: set[int] = set()
        for role in (*SUBSTEP_ROLES, *TICK_ROLES):
            for component in roles[role]:
                if id(component) not in seen:
                    seen.add(id(component))
                    component.on_reset(ids)

    def release(self) -> None:
        """Release execution-only state (ring, segments, graphs, tick, owners) after teardown."""
        self.ring = []
        self.segments = []
        self.graphs = None
        self.tick = None
        self.owners = {}

    def step_once(
        self,
        *,
        on_tick_open: Callable[[Any], None] | None = None,
        on_gpu_begin: Callable[[], None] | None = None,
        on_gpu_end: Callable[[], None] | None = None,
        on_mark: Callable[[str], None] | None = None,
        allow_unanswered: bool = False,
    ) -> TickOutcome:
        """Run one deterministic control tick across all segments."""
        assert self.tick is not None
        tick, graphs = self.tick, self.graphs
        replay = wp.capture_launch if graphs is not None else None
        opened, answered = False, True

        def open_tick() -> bool:
            tick.t = self.clock.advance()
            if on_tick_open is not None:
                on_tick_open(tick.t)
            return True

        for i, seg in enumerate(self.segments):
            if seg.kind == "host":
                if not opened:
                    opened = open_tick()
                st = seg.stages[0]
                if st.run(tick) is False:
                    answered = False
                    if not allow_unanswered:
                        return TickOutcome(
                            answered=False,
                            unanswered_stage=st,
                            unanswered_owner=self.owners[id(st)],
                            drained_block=None,
                        )
                if on_mark is not None:
                    on_mark(st.name)
            elif replay is not None:
                if on_gpu_begin is not None:
                    on_gpu_begin()
                replay(graphs[i])
                if on_gpu_end is not None:
                    on_gpu_end()
                if not opened:  # advance clock while the first graph runs on the device
                    opened = open_tick()
                if on_mark is not None:
                    on_mark("graph")
            else:
                if not opened:
                    opened = open_tick()
                for st in seg.stages:
                    st.run(tick)
                if on_mark is not None:
                    on_mark("stages")

        return TickOutcome(answered=answered, drained_block=self.commit())


__all__ = ["ROLE_FOLDERS", "TickEngine", "TickOutcome", "instance_label"]
