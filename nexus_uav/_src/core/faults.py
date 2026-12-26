"""Signal fault injection: a device-side fault table applied behind any component signal.

A script injects a fault on a signal between ticks with ``sim.inject(path, mode, ...)``. Until the
first fault on a signal, the run pays no per-tick cost: no apply stage joins the ring and no fault
history joins the recorder. At a signal's first fault, the engine inserts restore and apply stages
around the signal's writer, seeds its clean buffer from the live value, and re-captures only the
changed CUDA graph segments. Later changes to that signal only update the fault table's device
arrays with no graph re-capture.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from .interfaces import Stage
from .schema import GpsSample
from .signals import HostBuffer, Signal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

FAULT_OK = 0
FAULT_OFF = 1
FAULT_STUCK = 2
FAULT_OFFSET = 3
FAULT_SET = 4

FAULT_MODES: dict[str, int] = {
    "ok": FAULT_OK,
    "off": FAULT_OFF,
    "stuck": FAULT_STUCK,
    "offset": FAULT_OFFSET,
    "set": FAULT_SET,
}
_FLOAT_TYPES = (wp.float32, wp.float64)


_STRUCT_MODULE_OWNERS: dict[str, Any] = {}
_STRUCT_KERNELS: dict[tuple[str, Any], Any] = {}


def _struct_module(prefix: str, dtype: Any) -> str:
    """Return a Warp module name unique to ``dtype`` even when two ``@wp.struct`` classes share a name."""
    cls = getattr(dtype, "cls", None)
    fq = f"{cls.__module__}.{cls.__qualname__}" if cls is not None else repr(dtype)
    name = f"{prefix}_{hashlib.sha1(fq.encode()).hexdigest()[:12]}"
    owner = _STRUCT_MODULE_OWNERS.get(name)
    if owner is None:
        _STRUCT_MODULE_OWNERS[name] = dtype
        return name
    if owner is dtype:
        return name
    return f"{name}_{id(dtype)}"


def _struct_kernel(kind: str, dtype: Any) -> Any:
    """Compile a concrete ``_apply_value`` or ``_apply_timed`` kernel isolated to ``dtype``'s Warp module."""
    key = (kind, dtype)
    if (cached := _STRUCT_KERNELS.get(key)) is not None:
        return cached
    arr_t = wp.array(dtype=dtype)
    mod = _struct_module(f"nexus_fault_{kind}", dtype)
    if kind == "timed":

        def _timed_fn(buf, clean, latched, modes, slot, has_writer, restore):
            k = wp.tid()
            m = modes[slot]
            sample = buf[k]
            if has_writer != 0:
                clean[k] = sample
            elif m == 0:
                if restore[k] != 0:
                    sample = clean[k]
                    buf[k] = sample
                    restore[k] = 0
                else:
                    clean[k] = sample
            else:
                sample = clean[k]
            if m == 1:
                buf[k] = latched[k]
            elif m == 2:
                out = latched[k]
                out.time = sample.time
                buf[k] = out

        _timed_fn.__annotations__ = {
            "buf": arr_t,
            "clean": arr_t,
            "latched": arr_t,
            "modes": wp.array(dtype=wp.int32),
            "slot": int,
            "has_writer": int,
            "restore": wp.array(dtype=wp.int32),
        }
        kernel = wp.kernel(_timed_fn, enable_backward=False, module=mod)
    else:

        def _value_fn(buf, clean, latched, modes, slot, has_writer, restore, set_val):
            k = wp.tid()
            m = modes[slot]
            if has_writer != 0:
                clean[k] = buf[k]
            elif m == 0:
                if restore[k] != 0:
                    buf[k] = clean[k]
                    restore[k] = 0
                else:
                    clean[k] = buf[k]
            if m == 1 or m == 2:
                buf[k] = latched[k]
            elif m == 4:
                buf[k] = set_val[k]

        _value_fn.__annotations__ = {
            "buf": arr_t,
            "clean": arr_t,
            "latched": arr_t,
            "modes": wp.array(dtype=wp.int32),
            "slot": int,
            "has_writer": int,
            "restore": wp.array(dtype=wp.int32),
            "set_val": arr_t,
        }
        kernel = wp.kernel(_value_fn, enable_backward=False, module=mod)
    _STRUCT_KERNELS[key] = kernel
    return kernel


@wp.kernel
def _apply_value(
    buf: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
    clean: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
    latched: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
    modes: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    slot: int,
    has_writer: int,
    restore: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    set_val: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
):
    """Apply ``ok``, ``off``, ``stuck``, or ``set`` on any non-timed device signal."""
    k = wp.tid()
    m = modes[slot]
    if has_writer != 0:
        clean[k] = buf[k]
    elif m == 0:
        if restore[k] != 0:
            buf[k] = clean[k]
            restore[k] = 0
        else:
            clean[k] = buf[k]
    if m == 1 or m == 2:
        buf[k] = latched[k]
    elif m == 4:
        buf[k] = set_val[k]


@wp.kernel
def _apply_gps(
    buf: wp.array(dtype=GpsSample),  # ty: ignore[invalid-type-form]
    clean: wp.array(dtype=GpsSample),  # ty: ignore[invalid-type-form]
    latched: wp.array(dtype=GpsSample),  # ty: ignore[invalid-type-form]
    modes: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    slot: int,
    has_writer: int,
    restore: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    t_start: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    bias: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    rate: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
):
    """Apply ``ok``, ``off``, ``stuck``, or ``offset`` on a Global Positioning System (GPS) sample."""
    k = wp.tid()
    m = modes[slot]
    sample = buf[k]
    if has_writer != 0:
        clean[k] = sample
    elif m == 0:
        if restore[k] != 0:
            sample = clean[k]
            buf[k] = sample
            restore[k] = 0
        else:
            clean[k] = sample
    else:
        sample = clean[k]
    if m == 1:
        buf[k] = latched[k]
    elif m == 2:
        out = latched[k]
        out.time = sample.time
        buf[k] = out
    elif m == 3:
        dt = wp.max(wp.float64(0.0), sample.time - t_start[0])
        out = sample
        out.lat = sample.lat + bias[0] + rate[0] * dt
        out.lon = sample.lon + bias[1] + rate[1] * dt
        out.alt = sample.alt + bias[2] + rate[2] * dt
        vx = wp.float32(wp.float64(sample.velocity[0]) + bias[3] + rate[3] * dt)
        vy = wp.float32(wp.float64(sample.velocity[1]) + bias[4] + rate[4] * dt)
        vz = wp.float32(wp.float64(sample.velocity[2]) + bias[5] + rate[5] * dt)
        out.velocity = wp.vec3(vx, vy, vz)
        out.ground_speed = wp.sqrt(vx * vx + vy * vy)
        buf[k] = out


@wp.kernel
def _apply_float_value(
    buf: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
    clean: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
    latched: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
    modes: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    slot: int,
    has_writer: int,
    restore: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    sim_time: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    t_start: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    bias: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    rate: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    set_val: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
    off_slot: int,
    off_latched: wp.array(dtype=Any),  # ty: ignore[invalid-type-form]
):
    """Apply ``ok``, ``off``, ``stuck``, ``offset``, or ``set`` on a scalar float device signal."""
    k = wp.tid()
    m = modes[slot]
    if has_writer != 0:
        clean[k] = buf[k]
    elif m == 0:
        if restore[k] != 0:
            buf[k] = clean[k]
            restore[k] = 0
        else:
            clean[k] = buf[k]
    if m == 1:
        buf[k] = latched[k]
    elif off_slot >= 0 and modes[off_slot] == 1:
        buf[k] = off_latched[k]
    elif m == 2:
        buf[k] = latched[k]
    elif m == 3:
        dt = wp.max(wp.float64(0.0), sim_time[0] - t_start[0])
        buf[k] = buf.dtype(wp.float64(clean[k]) + bias[k] + rate[k] * dt)
    elif m == 4:
        buf[k] = set_val[k]


@dataclass(frozen=True, slots=True)
class OffsetSpec:
    """Registration entry describing how a struct signal applies a bias and drift rate."""

    fields: tuple[str, ...]
    kernel: Any


@dataclass(frozen=True, slots=True)
class ParsedFault:
    """Checked fault mode code and packed host arrays ready to write to a slot."""

    mode_code: int
    bias: np.ndarray | None = None
    rate: np.ndarray | None = None
    value: np.ndarray | None = None


_OFFSET_SPECS: dict[Any, OffsetSpec] = {
    GpsSample: OffsetSpec(fields=("lat", "lon", "alt", "vx", "vy", "vz"), kernel=_apply_gps),
}


def register_offset(signal_type: Any, fields: Sequence[str], kernel: Any) -> None:
    """Register a per-type offset kernel alongside a Warp struct sample type."""
    _OFFSET_SPECS[signal_type] = OffsetSpec(fields=tuple(fields), kernel=kernel)


def _type_name(signal_type: Any) -> str:
    return getattr(signal_type, "__name__", str(signal_type))


def _broadcast_numeric(value: Any, shape: tuple[int, ...], dtype: Any, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=dtype)
    try:
        return np.broadcast_to(arr, shape).copy()
    except ValueError as exc:
        raise ValueError(f"{label} with shape {arr.shape} cannot broadcast to signal shape {shape}") from exc


def _pack_struct_offset(spec: OffsetSpec, mapping: Any, label: str) -> np.ndarray:
    out = np.zeros(len(spec.fields), dtype=np.float64)
    if mapping is None:
        return out
    if not isinstance(mapping, dict):
        raise TypeError(
            f"{label} for struct offset must be a dict mapping field names to numbers, got {type(mapping).__name__}"
        )
    index = {name: i for i, name in enumerate(spec.fields)}
    for key, val in mapping.items():
        if key not in index:
            raise ValueError(f"unknown offset field {key!r}; expected one of {spec.fields}")
        out[index[key]] = float(val)
    return out


def validate_fault_args(
    signal: Signal,
    mode: str,
    *,
    bias: Any = None,
    rate: Any = None,
    value: Any = None,
) -> ParsedFault:
    """Check fault mode and arguments for ``signal`` before mutating the ring or fault table."""
    if mode not in FAULT_MODES:
        raise ValueError(f"unknown fault mode {mode!r}; expected one of {', '.join(FAULT_MODES)}")
    mode_code = FAULT_MODES[mode]
    if mode_code != FAULT_OFFSET and (bias is not None or rate is not None):
        raise ValueError(f"fault mode {mode!r} does not accept bias= or rate=")
    if mode_code != FAULT_SET and value is not None:
        raise ValueError(f"fault mode {mode!r} does not accept value=")
    if not signal.device:
        if mode_code in (FAULT_OFFSET, FAULT_SET):
            raise TypeError(f"signal type {_type_name(signal.type)} does not define fault mode {mode!r}")
        return ParsedFault(mode_code)
    shape = tuple(int(n) for n in signal.buffer.shape)
    size = int(np.prod(shape, dtype=int))
    if mode_code == FAULT_OFFSET:
        spec = _OFFSET_SPECS.get(signal.type)
        if spec is not None:
            return ParsedFault(
                mode_code,
                bias=_pack_struct_offset(spec, bias, "bias"),
                rate=_pack_struct_offset(spec, rate, "rate"),
            )
        if signal.type in _FLOAT_TYPES:
            return ParsedFault(
                mode_code,
                bias=_broadcast_numeric(0.0 if bias is None else bias, shape, np.float64, "bias").reshape((size,)),
                rate=_broadcast_numeric(0.0 if rate is None else rate, shape, np.float64, "rate").reshape((size,)),
            )
        raise TypeError(f"signal type {_type_name(signal.type)} does not define fault mode 'offset'")
    if mode_code == FAULT_SET:
        if not wp.types.type_is_value(signal.type):
            raise TypeError(f"signal type {_type_name(signal.type)} does not define fault mode 'set'")
        if value is None:
            raise ValueError("fault mode 'set' requires value=...")
        np_dtype = wp.dtype_to_numpy(getattr(signal.type, "_wp_scalar_type_", signal.type))
        elem_shape = tuple(getattr(signal.type, "_shape_", ()) or ())
        target_shape = (*shape, *elem_shape)
        packed = _broadcast_numeric(value, target_shape, np_dtype, "value")
        return ParsedFault(mode_code, value=packed.reshape((size, *elem_shape)))
    return ParsedFault(mode_code)


class _DeviceFaultSlot:
    """Device-resident state and stages for one faulted Warp signal."""

    def __init__(
        self,
        path: str,
        signal: Signal,
        slot_index: int,
        modes_flat: wp.array,
        sim_time: wp.array,
        *,
        has_writer: bool,
        off_slot: int = -1,
    ) -> None:
        self.signal, self.has_writer = signal, has_writer
        buf = signal.buffer
        assert isinstance(buf, wp.array)
        self.device = buf.device
        self.size = int(np.prod(buf.shape, dtype=int))
        self.flat_buf = buf if buf.ndim == 1 else buf.reshape((self.size,))
        self.clean = wp.empty(self.size, dtype=signal.type, device=self.device)
        self.latched = wp.empty(self.size, dtype=signal.type, device=self.device)
        wp.copy(self.clean, self.flat_buf)
        wp.copy(self.latched, self.flat_buf)
        self._t_start = wp.zeros(1, dtype=wp.float64, device=self.device)
        self._restore = wp.zeros(self.size, dtype=wp.int32, device=self.device)
        self._bias: wp.array | None = None
        self._rate: wp.array | None = None
        self._set_val: wp.array | None = None
        self._off_latched: wp.array | None = None
        self._mode_code = FAULT_OK

        has_w = 1 if has_writer else 0
        base = (self.flat_buf, self.clean, self.latched, modes_flat, slot_index, has_w, self._restore)
        spec = _OFFSET_SPECS.get(signal.type)
        if spec is not None:
            w = len(spec.fields)
            self._bias = wp.zeros(w, dtype=wp.float64, device=self.device)
            self._rate = wp.zeros(w, dtype=wp.float64, device=self.device)
            self._kernel, self._inputs = spec.kernel, (*base, self._t_start, self._bias, self._rate)
        elif signal.type in _FLOAT_TYPES:
            self._bias = wp.zeros(self.size, dtype=wp.float64, device=self.device)
            self._rate = wp.zeros(self.size, dtype=wp.float64, device=self.device)
            self._set_val = wp.zeros(self.size, dtype=signal.type, device=self.device)
            if off_slot >= 0:
                self._off_latched = wp.empty(self.size, dtype=signal.type, device=self.device)
                wp.copy(self._off_latched, self.flat_buf)
            self._kernel = _apply_float_value
            self._inputs = (
                *base,
                sim_time,
                self._t_start,
                self._bias,
                self._rate,
                self._set_val,
                off_slot,
                self._off_latched or self.latched,
            )
        elif wp.types.type_is_struct(signal.type) and "time" in getattr(signal.type, "vars", {}):
            self._kernel, self._inputs = _struct_kernel("timed", signal.type), base
        else:
            if wp.types.type_is_value(signal.type):
                self._set_val = wp.zeros(self.size, dtype=signal.type, device=self.device)
            kernel = _struct_kernel("value", signal.type) if wp.types.type_is_struct(signal.type) else _apply_value
            self._kernel, self._inputs = kernel, (*base, self._set_val or self.latched)

        self.pre_stage: Stage | None = (
            Stage(f"fault_restore:{path}", "device", lambda _tick: self._run_restore()) if has_writer else None
        )
        self.post_stage = Stage(f"fault_apply:{path}", "device", lambda _tick: self._run_apply())

    def _run_restore(self) -> None:
        wp.copy(self.flat_buf, self.clean)

    def _run_apply(self) -> None:
        wp.launch(self._kernel, dim=self.size, inputs=self._inputs, device=self.device)

    def warm_compile(self) -> None:
        """Load and compile the slot's kernels outside CUDA graph capture."""
        if self.has_writer:
            self._run_restore()
        self._run_apply()
        wp.synchronize()

    def latch_off(self, *, preserve_latched: bool = False) -> None:
        """Freeze the paired ``off`` latch from the active freeze or current clean value."""
        assert self._off_latched is not None
        wp.copy(self._off_latched, self.latched if preserve_latched else self.clean)

    def apply_parsed(self, parsed: ParsedFault, now: float, *, preserve_off_latched: bool = False) -> None:
        """Write checked fault parameters into device arrays, deferring writerless ``ok`` restore to the next tick."""
        if not self.has_writer:
            if self._mode_code == FAULT_OK and parsed.mode_code != FAULT_OK:
                # Only refresh clean from buf if no prior fault->ok restore is still pending on device.
                if int(self._restore.numpy()[0]) == 0:
                    wp.copy(self.clean, self.flat_buf)
                else:
                    self._restore.zero_()
            elif self._mode_code != FAULT_OK and parsed.mode_code == FAULT_OK:
                self._restore.fill_(1)
        if parsed.mode_code == FAULT_OFFSET:
            assert self._bias is not None and self._rate is not None
            assert parsed.bias is not None and parsed.rate is not None
            self._bias.assign(parsed.bias)
            self._rate.assign(parsed.rate)
            self._t_start.assign(np.array([now], dtype=np.float64))
        elif parsed.mode_code == FAULT_SET:
            assert self._set_val is not None and parsed.value is not None
            self._set_val.assign(parsed.value)
        elif parsed.mode_code in (FAULT_OFF, FAULT_STUCK) and parsed.mode_code != self._mode_code:
            src = self._off_latched if (preserve_off_latched and self._off_latched is not None) else self.clean
            wp.copy(self.latched, src)
        self._mode_code = parsed.mode_code


def _snapshot_host_value(value: Any) -> Any:
    """Detach mutable NumPy payloads inside a host sample so buffer reuse can't mutate latched frames."""
    if value is None or isinstance(value, int | float | str | bytes | bool):
        return value
    if isinstance(value, np.ndarray):
        return value.copy()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(
            value,
            **{f.name: _snapshot_host_value(getattr(value, f.name)) for f in dataclasses.fields(value)},
        )
    return copy.deepcopy(value)


def _with_time(value: Any, new_time: Any) -> Any:
    """Return a shallow copy of ``value`` with its ``time`` field updated to ``new_time``."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(value, time=new_time)
    if (
        isinstance(value, tuple)
        and hasattr(value, "_replace")
        and hasattr(value, "_fields")
        and "time" in value._fields
    ):
        return value._replace(time=new_time)
    if hasattr(value, "time"):
        cloned = copy.copy(value)
        cloned.time = new_time
        return cloned
    return value


class _HostFaultSlot:
    """Host-resident state and stage for one faulted host signal (for example, a camera frame)."""

    def __init__(self, path: str, signal: Signal) -> None:
        self.signal = signal
        buf = signal.buffer
        assert isinstance(buf, HostBuffer)
        self.buf = buf
        initial = _snapshot_host_value(buf.value)
        self.clean_value, self.clean_writes = initial, buf.writes
        self.latched_value, self.latched_writes = _snapshot_host_value(initial), buf.writes
        self._off_published = _snapshot_host_value(self.latched_value)
        self._emitted_value = self.latched_value
        self._last_out_writes = buf.writes
        self._published_is_clean = True
        self.mode_code = FAULT_OK
        self._mode_dirty = False
        self.pre_stage: Stage | None = None
        self.post_stage = Stage(f"fault_apply:{path}", "host", lambda _tick: self._run_apply())

    def _run_apply(self) -> None:
        buf = self.buf
        wrote = buf.writes != self._last_out_writes
        if wrote:
            self.clean_value = _snapshot_host_value(buf.value)
            self.clean_writes = max(self.clean_writes + 1, buf.writes)
            self._published_is_clean = True
        dirty = self._mode_dirty
        self._mode_dirty = False
        if self.mode_code == FAULT_OK:
            if dirty and not wrote:
                buf.value, buf.writes = _snapshot_host_value(self.clean_value), self.clean_writes
                self._emitted_value = self.clean_value
                self._published_is_clean = True
            elif wrote:
                buf.writes = self.clean_writes
                self._emitted_value = self.clean_value
                self._published_is_clean = True
        elif self.mode_code == FAULT_OFF:
            if wrote or dirty:
                buf.value, buf.writes = self._off_published, self.latched_writes
                self._emitted_value = self.latched_value
                self._published_is_clean = False
        elif self.mode_code == FAULT_STUCK:
            if self.latched_value is None:
                if wrote and self.clean_value is not None:
                    self.latched_value = _snapshot_host_value(self.clean_value)
                    self.latched_writes = self.clean_writes
                    self._emitted_value = self.latched_value
                    buf.value, buf.writes = _snapshot_host_value(self._emitted_value), self.clean_writes
                    self._published_is_clean = True
                elif wrote or dirty:
                    buf.value, buf.writes = None, self.latched_writes
                    self._published_is_clean = False
            elif wrote or dirty:
                if (
                    wrote
                    and self.clean_value is not None
                    and hasattr(self.clean_value, "time")
                    and hasattr(self.latched_value, "time")
                ):
                    self._emitted_value = _with_time(self.latched_value, self.clean_value.time)
                buf.value, buf.writes = _snapshot_host_value(self._emitted_value), self.clean_writes
                self._published_is_clean = False
        self._last_out_writes = buf.writes

    def apply_parsed(self, parsed: ParsedFault, _now: float) -> None:
        if self.mode_code == FAULT_OK and self.buf.writes != self._last_out_writes:
            self.clean_value = _snapshot_host_value(self.buf.value)
            self.clean_writes = max(self.clean_writes + 1, self.buf.writes)
            self.buf.writes = self.clean_writes
            self._last_out_writes = self.buf.writes
            self._emitted_value = self.clean_value
            self._published_is_clean = True
            self._mode_dirty = False
        if parsed.mode_code in (FAULT_OFF, FAULT_STUCK) and parsed.mode_code != self.mode_code:
            self.latched_value, self.latched_writes = _snapshot_host_value(self.clean_value), self.clean_writes
            self._emitted_value = self.latched_value
            if parsed.mode_code == FAULT_OFF:
                self._off_published = _snapshot_host_value(self.latched_value)
        if parsed.mode_code != self.mode_code:
            if parsed.mode_code == FAULT_OFF:
                self._mode_dirty = True
            elif parsed.mode_code == FAULT_STUCK:
                self._mode_dirty = not (self.mode_code == FAULT_OK and self._published_is_clean)
            else:
                self._mode_dirty = not self._published_is_clean
        self.mode_code = parsed.mode_code


class FaultTable:
    """Run-wide fault table backing ``sim.inject(path, mode, ...)`` and recording active modes."""

    def __init__(
        self,
        slot_paths: Sequence[str],
        sim_time: wp.array,
        *,
        device: Any = None,
        time_pairs: Mapping[str, str] | None = None,
    ) -> None:
        self.paths: tuple[str, ...] = tuple(slot_paths)
        self._index: dict[str, int] = {p: i for i, p in enumerate(self.paths)}
        self._sim_time = sim_time
        self.device = wp.get_device(device)
        width = max(len(self.paths), 1)
        self.modes = wp.zeros((1, width), dtype=wp.int32, device=self.device)
        self._modes_flat = self.modes.reshape((width,))
        self._host_modes = np.zeros(width, dtype=np.int32)
        self.slots: dict[str, _DeviceFaultSlot | _HostFaultSlot] = {}
        self.tapped = False
        self._time_of: dict[str, str] = dict(time_pairs or ())
        self._off_source_of: dict[str, str] = {time_path: src for src, time_path in self._time_of.items()}

    def companion_time(self, path: str) -> str | None:
        """Return the companion timestamp signal path coupled to ``path``, or ``None``."""
        return self._time_of.get(path)

    def signal_for_recorder(self) -> Signal:
        """Build the ``faults/active`` signal referencing the shared device modes array."""
        sig = Signal("active", wp.int32, shape=(1, len(self.paths)))
        sig.buffer = self.modes
        return sig

    def preload(self, signals: dict[str, Signal], writers: dict[str, Any], *, recorder: Any = None) -> None:
        """Warm-compile fault kernel specializations and recorder tap before the run starts."""
        seen: set[tuple[Any, bool]] = set()
        for path, writer in writers.items():
            sig = signals[path]
            if not sig.device:
                continue
            key = (sig.type, writer is not None)
            if key in seen:
                continue
            seen.add(key)
            dummy = Signal(sig.name, sig.type, shape=(1,))
            dummy.buffer = wp.zeros((1,), dtype=sig.type, device=self.device)
            slot = _DeviceFaultSlot(
                f"preload:{path}",
                dummy,
                0,
                self._modes_flat,
                self._sim_time,
                has_writer=writer is not None,
            )
            slot.warm_compile()
        if recorder is not None:
            recorder.warm_compile_dtype(wp.int32, width=len(self.paths), device=self.device, single_launch=True)

    def attach(self, path: str, signal: Signal, *, has_writer: bool) -> tuple[_DeviceFaultSlot | _HostFaultSlot, bool]:
        """Return the fault slot for ``path``, creating and warm-compiling it on first fault."""
        existing = self.slots.get(path)
        if existing is not None:
            return existing, False
        if signal.device:
            off_src = self._off_source_of.get(path)
            off_slot = self._index[off_src] if off_src is not None else -1
            slot: _DeviceFaultSlot | _HostFaultSlot = _DeviceFaultSlot(
                path,
                signal,
                self._index[path],
                self._modes_flat,
                self._sim_time,
                has_writer=has_writer,
                off_slot=off_slot,
            )
            slot.warm_compile()
        else:
            slot = _HostFaultSlot(path, signal)
        self.slots[path] = slot
        return slot, True

    def apply(self, path: str, parsed: ParsedFault, now: float) -> None:
        """Apply a checked fault update on an already-attached slot."""
        prev_mode = int(self._host_modes[self._index[path]])
        slot = self.slots[path]
        off_src = self._off_source_of.get(path)
        preserve_off = off_src is not None and int(self._host_modes[self._index[off_src]]) == FAULT_OFF
        if isinstance(slot, _DeviceFaultSlot):
            slot.apply_parsed(parsed, now, preserve_off_latched=preserve_off)
        else:
            slot.apply_parsed(parsed, now)
        if parsed.mode_code == FAULT_OFF and prev_mode != FAULT_OFF:
            time_path = self._time_of.get(path)
            if time_path is not None and isinstance(time_slot := self.slots.get(time_path), _DeviceFaultSlot):
                time_frozen = int(self._host_modes[self._index[time_path]]) in (FAULT_OFF, FAULT_STUCK)
                time_slot.latch_off(preserve_latched=time_frozen)
        self._host_modes[self._index[path]] = parsed.mode_code
        self.modes.assign(self._host_modes.reshape((1, -1)))


__all__ = [
    "FAULT_MODES",
    "FAULT_OFF",
    "FAULT_OFFSET",
    "FAULT_OK",
    "FAULT_SET",
    "FAULT_STUCK",
    "FaultTable",
    "OffsetSpec",
    "ParsedFault",
    "register_offset",
    "validate_fault_args",
]
