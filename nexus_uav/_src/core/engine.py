"""Pure deterministic tick engine: ring assembly, signal wiring, graph capture, and recording.

:class:`TickEngine` owns deterministic per-tick simulation mechanics with no wall-clock,
peer management, signal handlers, or recording-sink callbacks. Wall-clock pacing, peer lifecycle,
recording-sink streaming, and ``ExitStack`` teardown live in
:class:`~nexus_uav._src.core.loop.SessionRunner`.
"""

from __future__ import annotations

import dis
import functools
import math
import numbers
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, get_origin

import warp as wp

from .clock import DeviceClock
from .faults import FaultTable, validate_fault_args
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


def _check_exchange_timeout(value: float | None) -> float | None:
    """Return ``None`` or a finite positive ``float``, raising ``ValueError`` otherwise."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"exchange_timeout must be a finite positive number or None, got {value!r}")
    return float(value)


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
        exchange_timeout: float | None = 2.0,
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
        self.exchange_timeout: float | None = _check_exchange_timeout(exchange_timeout)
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
        self._signal_writers: dict[str, Stage | None] = {}
        self._signal_readers: dict[str, Stage] = {}
        self._fault_table: FaultTable | None = None
        self._link_modes: wp.array | None = None
        self._host_link_modes: Any = None
        self._link_delay_ms: wp.array | None = None
        self._host_link_delay_ms: Any = None
        self._link_loss: wp.array | None = None
        self._host_link_loss: Any = None
        self._link_rate_kbps: wp.array | None = None
        self._host_link_rate_kbps: Any = None
        self._link_modes_tapped = False
        self._late_link_buffers: dict[int, tuple[wp.array, wp.array, wp.array, wp.array]] = {}
        self._late_link_values: dict[int, tuple[int, float, float, float]] = {}
        self._frame_signals: list[tuple[object, str, Signal]] = []
        self._frame_writes: dict[str, int] = {}
        self._pending_frames: list[tuple[object, str, Any]] = []
        self._host_buffers: list[HostBuffer] = []
        self.last_tick_rewound = False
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
        """Return default base-body pose links and same-prim links for unconnected readers."""
        writes, reads = _declared(ring)
        named = {(id(reader), name) for reader, name, *_ in self.connections}
        links: list[tuple] = [
            (bound.component, name, self.physics, f"body/{self.physics.base_body}")
            for name, readers in reads.items()
            if name not in writes
            for bound, signal in readers
            if signal.type is PoseTwist and (id(bound.component), name) not in named
        ]
        for name, readers in reads.items():
            writers = writes.get(name, ())
            if len(writers) <= 1:
                continue
            for bound, signal in readers:
                if get_origin(signal.type) is list or (id(bound.component), name) in named:
                    continue
                reader_path = getattr(bound.component, "path", None)
                if not reader_path:
                    continue
                same_prim = list(
                    {
                        id(w.component): w.component
                        for w, _ in writers
                        if w.component is not bound.component and getattr(w.component, "path", None) == reader_path
                    }.values()
                )
                if len(same_prim) == 1:
                    links.append((bound.component, name, same_prim[0], name))
                    named.add((id(bound.component), name))
        return links

    def _tap_signals(self, ring: list[Bound]) -> None:
        """Index written and defaulted-input signals by path, tap device signals into the recorder, and track media signals."""
        self._frame_signals, self._frame_writes = [], {}
        self._signal_writers, self._signal_readers = {}, {}
        written_buffers: set[int] = set()
        sig_paths: dict[int, str] = {}
        seen: set[int] = set()
        for bound in ring:
            for signal in bound.stage.writes:
                if signal.buffer is not None:
                    written_buffers.add(id(signal.buffer))
            path = self._paths.get(id(bound.component))
            if path is None or id(bound.stage) in seen:  # the ring repeats the stages of each physics substep
                continue
            seen.add(id(bound.stage))
            for signal in bound.stage.writes:
                full = f"{path}/{signal.name}"
                self.signals[full] = signal
                sig_paths[id(signal)] = full
                if bound.component is not self.physics and bound.role != "clock":
                    self._signal_writers[full] = bound.stage
                if signal.device and signal.record and self.recorder is not None:
                    self.recorder.tap(path, signal, source=type(bound.component).__name__)
                elif not signal.device and signal.type in (Image, PointCloud):
                    self._frame_signals.append((bound.component, full, signal))
                    buf = signal.buffer
                    self._frame_writes[full] = buf.writes if isinstance(buf, HostBuffer) else 0
        # Index unwritten defaulted inputs (for example, an ESC's bus_voltage) so scripts can fault them.
        seen_read: set[int] = set()
        for bound in ring:
            path = self._paths.get(id(bound.component))
            if path is None or bound.component is self.physics or bound.role == "clock" or id(bound.stage) in seen_read:
                continue
            seen_read.add(id(bound.stage))
            for signal in bound.stage.reads:
                if signal.buffer is None or id(signal.buffer) in written_buffers or signal.default is None:
                    continue
                if isinstance(signal.buffer, list):
                    continue
                full = f"{path}/{signal.name}"
                if full not in self.signals:
                    self.signals[full] = signal
                    self._signal_writers[full] = None
                    self._signal_readers[full] = bound.stage
        time_pairs: dict[str, str] = {}
        paired_targets: dict[str, str] = {}
        for full, signal in self.signals.items():
            tsig = signal.time_signal
            if tsig is None or full not in self._signal_writers:
                continue
            writer = self._signal_writers[full]
            tpath = sig_paths.get(id(tsig))
            if writer is None or tpath is None or tpath == full or self._signal_writers.get(tpath) is not writer:
                raise ValueError(
                    f"{full}: time_signal {tsig.name!r} must be a distinct signal written by the same stage"
                )
            if tpath in paired_targets:
                raise ValueError(f"{full} and {paired_targets[tpath]} cannot share time_signal {tpath!r}")
            time_pairs[full] = tpath
            paired_targets[tpath] = full
        injectable = sorted(self._signal_writers)
        if injectable:
            self._fault_table = FaultTable(
                injectable,
                self._device_clock.time.buffer,
                device=self._device_clock.time.buffer.device,
                time_pairs=time_pairs,
            )
            self._fault_table.preload(self.signals, self._signal_writers, recorder=self.recorder)
        else:
            self._fault_table = None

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
        while self._pending_frames:
            yield self._pending_frames.pop(0)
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
        self._host_buffers = [sig.buffer for sig in self.signals.values() if isinstance(sig.buffer, HostBuffer)]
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
        """Compile Warp kernel modules referenced by device stages before peers attach on CPU."""
        kernel_type = getattr(wp, "Kernel", None)
        if kernel_type is None:
            return
        seen_fns: set[tuple[int, int]] = set()
        found_modules: dict[str, Any] = {}

        def _add_wp_module(mod_obj: Any) -> None:
            if mod_obj is not None and getattr(mod_obj, "kernels", None):
                found_modules.setdefault(mod_obj.name, mod_obj)

        def _extract_accesses(code: types.CodeType) -> tuple[dict[str, set[tuple[str, ...]]], set[str]]:
            """Collect ``LOAD_GLOBAL`` attribute chains and non-global ``LOAD_ATTR`` names from ``code``."""
            global_chains: dict[str, set[tuple[str, ...]]] = {}
            attr_names: set[str] = set()

            def _scan_code(co: types.CodeType) -> None:
                active_global: str | None = None
                chain: list[str] = []

                def _flush_global() -> None:
                    nonlocal active_global, chain
                    if active_global is not None:
                        global_chains.setdefault(active_global, set()).add(tuple(chain))
                        active_global = None
                        chain = []

                for ins in dis.get_instructions(co):
                    op = ins.opname
                    if op in ("LOAD_GLOBAL", "LOAD_NAME") and isinstance(ins.argval, str):
                        _flush_global()
                        active_global = ins.argval
                        chain = []
                    elif op in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR") and isinstance(ins.argval, str):
                        if active_global is not None:
                            chain.append(ins.argval)
                        else:
                            attr_names.add(ins.argval)
                    else:
                        _flush_global()
                _flush_global()
                for const in co.co_consts:
                    if isinstance(const, types.CodeType):
                        _scan_code(const)

            _scan_code(code)
            return global_chains, attr_names

        def _skip_module(mod_name: str | None) -> bool:
            if not isinstance(mod_name, str) or not mod_name:
                return False
            if mod_name == "warp" or mod_name.startswith("warp."):
                return True
            return mod_name == "newton" or (
                mod_name.startswith("newton.") and not mod_name.startswith("newton._src.actuators.")
            )

        def _visit_chain(val: Any, chain: tuple[str, ...], attr_names: set[str], seen_vals: set[int]) -> None:
            if not chain:
                _visit_value(val, attr_names, seen_vals)
                return
            if val is None or isinstance(val, bool | int | float | str | bytes):
                return
            if isinstance(val, types.ModuleType) and _skip_module(val.__name__):
                return
            head, *rest = chain
            rest_tuple = tuple(rest)
            if isinstance(val, types.ModuleType):
                mod_dict = vars(val)
                if head in mod_dict:
                    _visit_chain(mod_dict[head], rest_tuple, attr_names, seen_vals)
                return
            owner_cls = val if isinstance(val, type) else type(val)
            if _skip_module(getattr(owner_cls, "__module__", None)):
                return
            inst_dict = getattr(val, "__dict__", None)
            if isinstance(inst_dict, dict) and head in inst_dict:
                _visit_chain(inst_dict[head], rest_tuple, attr_names, seen_vals)
                return
            for cls in owner_cls.__mro__:
                if _skip_module(getattr(cls, "__module__", None)):
                    continue
                if head not in cls.__dict__:
                    continue
                member = cls.__dict__[head]
                if not rest_tuple:
                    _visit_member(val, owner_cls, head, member, attr_names, seen_vals)
                elif isinstance(member, types.MemberDescriptorType) and not isinstance(val, type):
                    try:
                        slot_val = getattr(val, head)
                    except AttributeError:
                        return
                    _visit_chain(slot_val, rest_tuple, attr_names, seen_vals)
                else:
                    _visit_chain(member, rest_tuple, attr_names, seen_vals)
                return

        def _visit_member(
            val: Any,
            owner_cls: type,
            name: str,
            member: Any,
            names: set[str],
            seen_vals: set[int],
        ) -> None:
            if isinstance(member, types.FunctionType):
                _visit_callable(member, bound_self=None if isinstance(val, type) else val)
            elif isinstance(member, classmethod):
                _visit_callable(member.__func__, bound_self=owner_cls)
            elif isinstance(member, staticmethod):
                _visit_callable(member.__func__)
            elif isinstance(member, property) and isinstance(member.fget, types.FunctionType):
                _visit_callable(member.fget, bound_self=None if isinstance(val, type) else val)
            elif isinstance(member, types.MemberDescriptorType) and not isinstance(val, type):
                try:
                    slot_val = getattr(val, name)
                except AttributeError:
                    return
                _visit_value(slot_val, names, seen_vals)
            else:
                _visit_value(member, names, seen_vals)

        def _visit_value(val: Any, names: set[str], seen_vals: set[int]) -> None:
            if val is None or isinstance(val, bool | int | float | str | bytes):
                return
            if isinstance(val, kernel_type):
                _add_wp_module(getattr(val, "module", None))
                return
            vid = id(val)
            if vid in seen_vals:
                return
            seen_vals.add(vid)
            if isinstance(val, functools.partial):
                _visit_callable(val)
                return
            if isinstance(val, types.FunctionType | types.MethodType):
                _visit_callable(val)
                return
            if isinstance(val, types.ModuleType):
                if _skip_module(val.__name__):
                    return
                mod_dict = vars(val)
                for name in names:
                    if name in mod_dict:
                        _visit_value(mod_dict[name], names, seen_vals)
                return
            if isinstance(val, list | tuple | set | frozenset):
                for item in val:
                    _visit_value(item, names, seen_vals)
                return
            if isinstance(val, dict):
                for item in val.values():
                    _visit_value(item, names, seen_vals)
                return
            owner_cls = val if isinstance(val, type) else type(val)
            if _skip_module(getattr(owner_cls, "__module__", None)):
                return
            inst_dict = getattr(val, "__dict__", None)
            if isinstance(inst_dict, dict):
                for name in names:
                    if name in inst_dict:
                        _visit_value(inst_dict[name], names, seen_vals)
            for cls in owner_cls.__mro__:
                if _skip_module(getattr(cls, "__module__", None)):
                    continue
                cls_dict = cls.__dict__
                for name in names:
                    if name in cls_dict:
                        _visit_member(val, owner_cls, name, cls_dict[name], names, seen_vals)
            if callable(val) and not isinstance(val, type):
                call_fn = type(val).__call__
                if isinstance(call_fn, types.FunctionType):
                    _visit_callable(call_fn, bound_self=val)

        def _visit_callable(fn: Any, *, bound_self: Any = None) -> None:
            if isinstance(fn, functools.partial):
                _visit_callable(fn.func)
                target = fn.func.__func__ if isinstance(fn.func, types.MethodType) else fn.func
                _, partial_attrs = (
                    _extract_accesses(target.__code__) if isinstance(target, types.FunctionType) else ({}, set())
                )
                seen_partial: set[int] = set()
                for item in (*fn.args, *fn.keywords.values()):
                    _visit_value(item, partial_attrs, seen_partial)
                return
            if isinstance(fn, types.MethodType):
                bound_self = fn.__self__
                fn = fn.__func__
            if not isinstance(fn, types.FunctionType):
                if callable(fn) and not isinstance(fn, type):
                    call_fn = type(fn).__call__
                    if isinstance(call_fn, types.FunctionType):
                        _visit_callable(call_fn, bound_self=fn)
                return
            if _skip_module(fn.__module__):
                return
            key = (id(fn), id(bound_self))
            if key in seen_fns:
                return
            seen_fns.add(key)
            global_chains, attr_names = _extract_accesses(fn.__code__)
            seen_vals: set[int] = set()
            globs = fn.__globals__
            for root_name, chains in global_chains.items():
                if root_name not in globs:
                    continue
                root_val = globs[root_name]
                for chain in chains:
                    _visit_chain(root_val, chain, attr_names, seen_vals)
            if bound_self is not None:
                _visit_value(bound_self, attr_names, seen_vals)
            for default_val in fn.__defaults__ or ():
                _visit_value(default_val, attr_names, seen_vals)
            for default_val in (fn.__kwdefaults__ or {}).values():
                _visit_value(default_val, attr_names, seen_vals)
            for cell in fn.__closure__ or ():
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                _visit_value(val, attr_names, seen_vals)

        def _collect_explicit(obj: Any) -> None:
            explicit = getattr(obj, "warp_modules", None)
            if isinstance(explicit, list | tuple | set | frozenset):
                for entry in explicit:
                    if isinstance(entry, str):
                        _add_wp_module(wp.get_module(entry))
                    elif isinstance(entry, types.ModuleType):
                        _add_wp_module(wp.get_module(entry.__name__))
                    else:
                        _add_wp_module(entry)

        for seg in self.segments:
            if seg.kind != "device":
                continue
            for st in seg.stages:
                _visit_callable(st.run)
                owner = self.owners.get(id(st))
                if owner is not None:
                    _collect_explicit(owner)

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
            with wp.ScopedCapture(device=self._device_clock.time.buffer.device) as cap:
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

    def inject(
        self,
        path: str,
        mode: str,
        *,
        bias: Any = None,
        rate: Any = None,
        value: Any = None,
    ) -> None:
        """Inject or clear a fault on ``path`` starting on the next tick.

        Attaches the signal's restore and apply stages and taps ``faults/active`` on the first
        fault, re-capturing only the changed CUDA graph segments. Later calls on the same
        signal only update device fault-table arrays with no graph re-capture.
        """
        if self.tick is None:
            raise RuntimeError("start the engine before injecting faults")
        if path not in self.signals:
            raise KeyError(path)
        if path not in self._signal_writers:
            raise ValueError(f"{path!r} is a plant truth or clock signal and cannot be faulted")
        assert self._fault_table is not None
        signal = self.signals[path]
        parsed = validate_fault_args(signal, mode, bias=bias, rate=rate, value=value)
        if self.captured:
            wp.synchronize_device(self._device_clock.time.buffer.device)
        writer_stage = self._signal_writers[path]
        device = self._device_clock.time.buffer.device
        was_fault_tapped = self._fault_table.tapped
        added = False
        time_path = self._fault_table.companion_time(path)
        added_time = False
        tapped_keys: list[str] = []
        tapped_hists: list[Any] = []
        try:
            slot, added = self._fault_table.attach(path, signal, has_writer=writer_stage is not None)
            time_slot = None
            if time_path is not None:
                time_slot, added_time = self._fault_table.attach(
                    time_path,
                    self.signals[time_path],
                    has_writer=self._signal_writers[time_path] is not None,
                )
            new_ring = self.ring
            needs_recapture = False
            to_wrap = [s for s, is_new in ((slot, added), (time_slot, added_time)) if s is not None and is_new]
            if to_wrap:
                built_ring: list[Bound] = []
                if writer_stage is not None:
                    for bound in self.ring:
                        if bound.stage is writer_stage:
                            for s in to_wrap:
                                if s.pre_stage is not None:
                                    built_ring.append(Bound(s.pre_stage, self._fault_table, "fault"))
                            built_ring.append(bound)
                            for s in reversed(to_wrap):
                                built_ring.append(Bound(s.post_stage, self._fault_table, "fault"))
                        else:
                            built_ring.append(bound)
                elif slot.post_stage.kind == "device":
                    # Defaulted device inputs have no writer; apply right after the clock stage so every
                    # consumer in the ring (including observation sensors reading a shared Signal buffer)
                    # reads the faulted value on the same tick with no extra device/host segment split.
                    inserted = False
                    for bound in self.ring:
                        if not inserted and bound.role != "clock":
                            built_ring.append(Bound(slot.post_stage, self._fault_table, "fault"))
                            inserted = True
                        built_ring.append(bound)
                    if not inserted:
                        built_ring.append(Bound(slot.post_stage, self._fault_table, "fault"))
                else:
                    reader_stage = self._signal_readers[path]
                    inserted = False
                    for bound in self.ring:
                        if not inserted and bound.stage is reader_stage:
                            built_ring.append(Bound(slot.post_stage, self._fault_table, "fault"))
                            inserted = True
                        built_ring.append(bound)
                new_ring = built_ring
                needs_recapture = True
            if (
                writer_stage is None
                and signal.device
                and signal.record
                and self.recorder is not None
                and path not in self.recorder.histories
            ):
                parent_path = path.rsplit("/", 1)[0]
                reader_stage = self._signal_readers[path]
                reader_comp = self.owners.get(id(reader_stage))
                source_name = type(reader_comp).__name__ if reader_comp is not None else None
                pre_fault_val = signal.buffer.numpy().copy()
                with wp.ScopedDevice(device):
                    sig_hist = self.recorder.tap(
                        parent_path,
                        signal,
                        source=source_name,
                        initial=pre_fault_val,
                    )
                    tapped_keys.append(path)
                    tapped_hists.append(sig_hist)
                    self.recorder.warm_compile(sig_hist)
                needs_recapture = True
            if not self._fault_table.tapped and self.recorder is not None:
                fields = tuple((p, 1) for p in self._fault_table.paths)
                with wp.ScopedDevice(device):
                    fault_hist = self.recorder.tap(
                        "faults",
                        self._fault_table.signal_for_recorder(),
                        source="FaultTable",
                        fields=fields,
                        single_launch=True,
                    )
                    tapped_keys.append("faults/active")
                    tapped_hists.append(fault_hist)
                    self.recorder.warm_compile(fault_hist)
                self._fault_table.tapped = True
                needs_recapture = True
            if needs_recapture:
                new_segments, new_graphs = self._capture_segments(new_ring, recapture_record=bool(tapped_keys))
                self.ring = new_ring
                self.owners = {id(b.stage): b.component for b in self.ring}
                self.segments = new_segments
                self.graphs = new_graphs
        except Exception:
            if added:
                self._fault_table.slots.pop(path, None)
            if added_time and time_path is not None:
                self._fault_table.slots.pop(time_path, None)
            if tapped_keys and self.recorder is not None:
                for key in tapped_keys:
                    self.recorder.histories.pop(key, None)
                removed_ids = {id(h) for h in tapped_hists}
                self.recorder._taps = [pair for pair in self.recorder._taps if id(pair[0]) not in removed_ids]
            self._fault_table.tapped = was_fault_tapped
            raise
        self._fault_table.apply(path, parsed, float(self.tick.t.sim_time))

    def prepare_link_fault(self, link_names: tuple[str, ...], slot: int) -> None:
        """Create and tap link fault recording buffers and re-capture device segments before mutating a relay."""
        import numpy as np

        if self.tick is None:
            raise RuntimeError("sim.inject() requires a started run (call sim.start() first)")
        device = self._device_clock.time.buffer.device
        if self.captured:
            wp.synchronize_device(device)

        if self._link_modes is None:
            width = max(len(link_names), 1)
            modes_dev = wp.zeros((1, width), dtype=wp.int32, device=device)
            modes_host = np.zeros(width, dtype=np.int32)
            delay_dev = wp.zeros((1, width), dtype=wp.float32, device=device)
            delay_host = np.zeros(width, dtype=np.float32)
            loss_dev = wp.zeros((1, width), dtype=wp.float32, device=device)
            loss_host = np.zeros(width, dtype=np.float32)
            rate_dev = wp.zeros((1, width), dtype=wp.float32, device=device)
            rate_host = np.zeros(width, dtype=np.float32)
        else:
            modes_dev = self._link_modes
            modes_host = self._host_link_modes
            delay_dev = self._link_delay_ms
            delay_host = self._host_link_delay_ms
            loss_dev = self._link_loss
            loss_host = self._host_link_loss
            rate_dev = self._link_rate_kbps
            rate_host = self._host_link_rate_kbps
            assert delay_dev is not None and loss_dev is not None and rate_dev is not None

        if not self._link_modes_tapped and self.recorder is not None:
            width = len(modes_host)
            field_names: list[str] = []
            used_fields: set[str] = {"t"}
            for name in link_names:
                field = name if name not in used_fields else f"link:{name}"
                k = 0
                while field in used_fields:
                    field = f"link:{name}#{k}"
                    k += 1
                used_fields.add(field)
                field_names.append(field)
            fields = tuple((field, 1) for field in field_names)
            specs = (
                ("links", wp.int32, modes_dev),
                ("link_delay_ms", wp.float32, delay_dev),
                ("link_loss", wp.float32, loss_dev),
                ("link_rate_kbps", wp.float32, rate_dev),
            )
            tapped_keys: list[str] = []
            tapped_hists: list[Any] = []
            try:
                with wp.ScopedDevice(device):
                    for sig_name, dtype, buf in specs:
                        sig = Signal(sig_name, dtype, shape=(1, width))
                        sig.buffer = buf
                        hist = self.recorder.tap(
                            "faults",
                            sig,
                            source="LinkFaults",
                            fields=fields,
                            single_launch=True,
                        )
                        tapped_keys.append(f"faults/{sig_name}")
                        tapped_hists.append(hist)
                        self.recorder.warm_compile(hist)
                new_segments, new_graphs = self._capture_segments(self.ring, recapture_record=True)
            except BaseException:
                for key in tapped_keys:
                    self.recorder.histories.pop(key, None)
                removed_ids = {id(h) for h in tapped_hists}
                self.recorder._taps = [pair for pair in self.recorder._taps if id(pair[0]) not in removed_ids]
                raise
            self._link_modes_tapped = True
            self.segments = new_segments
            self.graphs = new_graphs

        if self._link_modes is None:
            self._link_modes = modes_dev
            self._host_link_modes = modes_host
            self._link_delay_ms = delay_dev
            self._host_link_delay_ms = delay_host
            self._link_loss = loss_dev
            self._host_link_loss = loss_host
            self._link_rate_kbps = rate_dev
            self._host_link_rate_kbps = rate_host

        if slot >= len(self._host_link_modes) and slot not in self._late_link_buffers:
            # Dynamic peer link added after tapping faults/links: record in its own 1-wide histories
            # so the already-tapped faults/links schemas stay fixed and never raise IndexError.
            m_buf = wp.zeros((1, 1), dtype=wp.int32, device=device)
            d_buf = wp.zeros((1, 1), dtype=wp.float32, device=device)
            l_buf = wp.zeros((1, 1), dtype=wp.float32, device=device)
            r_buf = wp.zeros((1, 1), dtype=wp.float32, device=device)
            if self.recorder is not None:
                name = link_names[slot] if slot < len(link_names) else f"link_{slot}"
                field = "link:t" if name == "t" else name
                extra_specs = (
                    (f"links_extra_{slot}", wp.int32, m_buf),
                    (f"link_delay_ms_extra_{slot}", wp.float32, d_buf),
                    (f"link_loss_extra_{slot}", wp.float32, l_buf),
                    (f"link_rate_kbps_extra_{slot}", wp.float32, r_buf),
                )
                extra_keys: list[str] = []
                extra_hists: list[Any] = []
                try:
                    with wp.ScopedDevice(device):
                        for sig_name, dtype, buf in extra_specs:
                            sig = Signal(sig_name, dtype, shape=(1, 1))
                            sig.buffer = buf
                            hist = self.recorder.tap(
                                "faults",
                                sig,
                                source="LinkFaults",
                                fields=((field, 1),),
                                single_launch=True,
                            )
                            extra_keys.append(f"faults/{sig_name}")
                            extra_hists.append(hist)
                            self.recorder.warm_compile(hist)
                    new_segments, new_graphs = self._capture_segments(self.ring, recapture_record=True)
                except BaseException:
                    for key in extra_keys:
                        self.recorder.histories.pop(key, None)
                    removed_ids = {id(h) for h in extra_hists}
                    self.recorder._taps = [pair for pair in self.recorder._taps if id(pair[0]) not in removed_ids]
                    raise
                self.segments = new_segments
                self.graphs = new_graphs
            self._late_link_buffers[slot] = (m_buf, d_buf, l_buf, r_buf)
            self._late_link_values[slot] = (0, 0.0, 0.0, 0.0)

    def read_link_fault(self, slot: int) -> tuple[int, float, float, float]:
        """Return the current recorded ``(mode_code, delay_ms, loss, rate_kbps)`` for ``slot``."""
        if self.tick is None:
            raise RuntimeError("sim.inject() requires a started run (call sim.start() first)")
        assert self._host_link_modes is not None
        assert self._host_link_delay_ms is not None
        assert self._host_link_loss is not None
        assert self._host_link_rate_kbps is not None
        if slot >= len(self._host_link_modes):
            return self._late_link_values[slot]
        return (
            int(self._host_link_modes[slot]),
            float(self._host_link_delay_ms[slot]),
            float(self._host_link_loss[slot]),
            float(self._host_link_rate_kbps[slot]),
        )

    def write_link_fault(
        self,
        slot: int,
        mode_code: int,
        *,
        delay_ms: float = 0.0,
        loss: float = 0.0,
        rate_kbps: float = 0.0,
    ) -> None:
        """Atomically write all four link fault buffers for ``slot``, rolling back every buffer on failure."""
        import numpy as np

        if self.tick is None:
            raise RuntimeError("sim.inject() requires a started run (call sim.start() first)")
        assert self._link_modes is not None and self._host_link_modes is not None
        assert self._link_delay_ms is not None and self._host_link_delay_ms is not None
        assert self._link_loss is not None and self._host_link_loss is not None
        assert self._link_rate_kbps is not None and self._host_link_rate_kbps is not None

        if slot >= len(self._host_link_modes):
            m_buf, d_buf, l_buf, r_buf = self._late_link_buffers[slot]
            prev_m, prev_d, prev_l, prev_r = self._late_link_values[slot]
            try:
                m_buf.assign(np.array([[int(mode_code)]], dtype=np.int32))
                d_buf.assign(np.array([[float(delay_ms)]], dtype=np.float32))
                l_buf.assign(np.array([[float(loss)]], dtype=np.float32))
                r_buf.assign(np.array([[float(rate_kbps)]], dtype=np.float32))
            except BaseException:
                for buf, prev_arr in (
                    (m_buf, np.array([[int(prev_m)]], dtype=np.int32)),
                    (d_buf, np.array([[float(prev_d)]], dtype=np.float32)),
                    (l_buf, np.array([[float(prev_l)]], dtype=np.float32)),
                    (r_buf, np.array([[float(prev_r)]], dtype=np.float32)),
                ):
                    try:
                        buf.assign(prev_arr)
                    except Exception:
                        pass
                raise
            self._late_link_values[slot] = (int(mode_code), float(delay_ms), float(loss), float(rate_kbps))
            return

        prev_mode = int(self._host_link_modes[slot])
        prev_delay = float(self._host_link_delay_ms[slot])
        prev_loss = float(self._host_link_loss[slot])
        prev_rate = float(self._host_link_rate_kbps[slot])
        try:
            self._host_link_modes[slot] = int(mode_code)
            self._link_modes.assign(self._host_link_modes.reshape((1, -1)))
            self._host_link_delay_ms[slot] = float(delay_ms)
            self._link_delay_ms.assign(self._host_link_delay_ms.reshape((1, -1)))
            self._host_link_loss[slot] = float(loss)
            self._link_loss.assign(self._host_link_loss.reshape((1, -1)))
            self._host_link_rate_kbps[slot] = float(rate_kbps)
            self._link_rate_kbps.assign(self._host_link_rate_kbps.reshape((1, -1)))
        except BaseException:
            self._host_link_modes[slot] = prev_mode
            self._host_link_delay_ms[slot] = prev_delay
            self._host_link_loss[slot] = prev_loss
            self._host_link_rate_kbps[slot] = prev_rate
            for dev_buf, host_buf in (
                (self._link_modes, self._host_link_modes),
                (self._link_delay_ms, self._host_link_delay_ms),
                (self._link_loss, self._host_link_loss),
                (self._link_rate_kbps, self._host_link_rate_kbps),
            ):
                try:
                    dev_buf.assign(host_buf.reshape((1, -1)))
                except Exception:
                    pass
            raise

    def record_link_fault(
        self,
        link_names: tuple[str, ...],
        slot: int,
        mode_code: int,
        *,
        delay_ms: float = 0.0,
        loss: float = 0.0,
        rate_kbps: float = 0.0,
    ) -> None:
        """Record a link fault mode code and degradation parameters, lazily tapping histories on first link fault."""
        self.prepare_link_fault(link_names, slot)
        self.write_link_fault(slot, mode_code, delay_ms=delay_ms, loss=loss, rate_kbps=rate_kbps)

    def _capture_segments(
        self, ring: list[Bound], *, recapture_record: bool = False
    ) -> tuple[list[Any], list[Any] | None]:
        """Partition ``ring`` and re-capture only changed device segments on CUDA without mutating live state."""
        new_segments = partition(ring)
        if not self.captured or self.graphs is None:
            return new_segments, self.graphs
        assert self.tick is not None
        old_by_ids = {
            tuple(id(st) for st in seg.stages): graph for seg, graph in zip(self.segments, self.graphs, strict=True)
        }
        device = self._device_clock.time.buffer.device
        wp.synchronize_device(device)
        new_graphs: list[Any] = []
        with wp.ScopedDevice(device):
            for seg in new_segments:
                if seg.kind != "device":
                    new_graphs.append(None)
                    continue
                stage_ids = tuple(id(st) for st in seg.stages)
                has_record = any(st.name == "record" for st in seg.stages)
                if stage_ids in old_by_ids and not (recapture_record and has_record):
                    new_graphs.append(old_by_ids[stage_ids])
                    continue
                with wp.ScopedCapture(device=device) as cap:
                    for st in seg.stages:
                        st.run(self.tick)
                new_graphs.append(cap.graph)
        return new_segments, new_graphs

    def _rebuild_segments(self, *, recapture_record: bool = False) -> None:
        """Re-partition ``self.ring`` and re-capture only changed device segments on CUDA."""
        new_segments, new_graphs = self._capture_segments(self.ring, recapture_record=recapture_record)
        self.segments = new_segments
        self.graphs = new_graphs

    def release(self) -> None:
        """Release execution-only state (ring, segments, graphs, tick, owners) after teardown."""
        self.ring = []
        self.segments = []
        self.graphs = None
        self.tick = None
        self.owners = {}
        self._fault_table = None
        self._link_modes = None
        self._host_link_modes = None
        self._link_delay_ms = None
        self._host_link_delay_ms = None
        self._link_loss = None
        self._host_link_loss = None
        self._link_rate_kbps = None
        self._host_link_rate_kbps = None
        self._link_modes_tapped = False
        self._late_link_buffers = {}
        self._late_link_values = {}
        self._pending_frames = []
        self._host_buffers = []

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
        prev_t = tick.t
        host_snaps = [(buf, buf.value, buf.writes) for buf in self._host_buffers]
        opened, recorded, answered = False, False, True
        self.last_tick_rewound = False

        def open_tick() -> bool:
            tick.t = self.clock.advance()
            if on_tick_open is not None:
                on_tick_open(tick.t)
            return True

        def rewind() -> None:
            if not opened or recorded:
                return
            for component, full, signal in self._frame_signals:
                buf = signal.buffer
                if (
                    isinstance(buf, HostBuffer)
                    and buf.writes != self._frame_writes.get(full, 0)
                    and buf.value is not None
                ):
                    self._pending_frames.append((component, full, buf.value))
            tick.t = prev_t
            if callable(clock_rewind := getattr(self.clock, "rewind", None)):
                clock_rewind(prev_t)
            self._device_clock.set(prev_t)
            for buf, val, writes in host_snaps:
                buf.value, buf.writes = val, writes
            if self.recorder is not None:
                self.recorder.restore_last()
            self.last_tick_rewound = True

        try:
            for i, seg in enumerate(self.segments):
                if seg.kind == "host":
                    if not opened:
                        opened = open_tick()
                    st = seg.stages[0]
                    if st.run(tick) is False:
                        answered = False
                        if not allow_unanswered:
                            rewind()
                            return TickOutcome(
                                answered=False,
                                unanswered_stage=st,
                                unanswered_owner=self.owners[id(st)],
                                drained_block=None,
                            )
                    if on_mark is not None:
                        on_mark(st.name)
                elif replay is not None and graphs is not None:
                    if any(st.name == "record" for st in seg.stages):
                        recorded = True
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
                        if st.name == "record":
                            recorded = True
                        st.run(tick)
                    if on_mark is not None:
                        on_mark("stages")
        except KeyboardInterrupt:
            rewind()
            raise

        return TickOutcome(answered=answered, drained_block=self.commit())


__all__ = ["ROLE_FOLDERS", "TickEngine", "TickOutcome", "instance_label"]
