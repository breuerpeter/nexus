"""Signals: the typed values that pass between the loop's components on the tick.

A stage declares each signal it reads and each signal it writes, by name and type. The builder wires
every input to an output of its name before the capture, checks that the two agree, and hands the writer
and each reader one buffer. Where more than one component writes a signal, a reader takes the one a
connection on its prim names, or every writer as a list. A signal whose type is Warp's own, a struct or a value type
such as ``wp.float32`` or ``wp.vec3``, lives on the device: its buffer is a Warp array, which device stages
read and write in their kernels and a host stage reads with a copy. Any other type is a host type, whose
buffer holds one object. A device stage reads a list input too, when the list's type is a device type: it takes
one device buffer per writer.
"""

from __future__ import annotations

import sys
import typing
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from .interfaces import Component

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .stages import Bound


class HostBuffer:
    """A host signal's buffer: one object, which the writer replaces and each reader reads, and the count of its
    writes, which a reader that takes each value once, a peer's end, compares.
    """

    __slots__ = ("value", "writes")

    def __init__(self, value: Any = None):
        self.value = value
        self.writes = 0


class Signal:
    """One value a stage reads or writes: a name, a type and, for a device type, a shape.

    Args:
        name: The name that wires a reader to its writer.
        type: A Warp struct or value type, whose buffer lives on the device, or any other class, whose
            buffer holds one object on the host. A reader that takes every writer of the signal declares
            ``list[T]`` and reads a list, one value per writer.
        shape: The device buffer's shape. A reader reads the leading part of a wider buffer.
        default: Initial value for an output buffer at wiring, or the value a reader takes until a
            component writes the signal (and for good when no component writes it). A writer's
            default takes precedence over a reader's default. ``None`` gives no default.
        item_default: Initial value for each writer's buffer when a list reader wires to writers that
            state no default of their own. ``None`` leaves writer buffers zero-initialized.
        record: Whether :class:`~nexus_uav._src.recording.recorder.Recorder` taps this device
            signal automatically. Set ``False`` on high-bandwidth buffers such as batched images.
        time_signal: Optional companion device timestamp signal (``wp.float32`` or ``wp.float64``)
            written by the same stage. Injecting an ``"off"`` fault on this signal freezes the
            companion timestamp alongside it, while ``"stuck"`` lets the timestamp keep advancing.
    """

    buffer: Any
    """The one buffer the builder hands the writer and every reader, before the capture; for a list input,
    the buffer of each writer."""

    writers: tuple[str, ...]
    """For a list input, the instance name of each writer whose buffer it holds, in the same order, which the
    builder sets when it wires the ring, so a reader of two or more writers has each one's name; empty otherwise."""

    def __init__(
        self,
        name: str,
        type: Any,
        *,
        shape: tuple[int, ...] | None = None,
        default: Any = None,
        item_default: Any = None,
        record: bool = True,
        time_signal: Signal | None = None,
    ):
        if item_default is not None and typing.get_origin(type) is not list:
            raise ValueError(f"signal {name!r}: item_default is only supported on list signals")
        if time_signal is not None:
            if not isinstance(time_signal, Signal):
                raise TypeError(f"time_signal must be a Signal or None, got {time_signal.__class__.__name__}")
            if not (wp.types.type_is_struct(type) or wp.types.type_is_value(type)):
                raise ValueError(f"signal {name!r}: time_signal is only supported on device signals")
            if time_signal.type not in (wp.float32, wp.float64):
                raise ValueError(
                    f"signal {name!r}: time_signal must be a wp.float32 or wp.float64 device signal, "
                    f"got {time_signal.type!r}"
                )
        self.name = name
        self.type = type
        self.shape = None if shape is None else tuple(int(n) for n in shape)
        self.default = default
        self.item_default = item_default
        self.record = bool(record)
        self.time_signal: Signal | None = time_signal
        self.buffer = None
        self.writers = ()

    @property
    def device(self) -> bool:
        """Whether the signal's buffer lives on the device: its type is a Warp struct or value type."""
        return wp.types.type_is_struct(self.type) or wp.types.type_is_value(self.type)

    @property
    def num_envs(self) -> int:
        """Leading batch axis size for a device signal or list of device signals, or ``1`` for a host signal."""
        return self.shape[0] if (self.device or _device_list(self)) and self.shape else 1

    def read(self, env: int | None = None) -> Any:
        """Read the signal's value on the host, typed by the signal.

        For a single-environment device buffer or when ``env`` picks one environment, drops the
        leading axis and returns one struct instance or a NumPy array copy of the trailing axes
        sliced to this signal's declared ``shape``. For a batched device buffer with ``env=None``,
        returns a list of struct instances or a batched NumPy array copy. A host buffer returns its
        stored object, and a list input returns one value per writer or its default when unwritten.

        Args:
            env: Optional environment index to slice from a batched device buffer. ``None`` drops a
                leading axis of ``1`` and keeps ``N > 1``.
        """
        if typing.get_origin(self.type) is list:
            if not self.buffer:
                if env is not None and _device_list(self) and self.shape is not None:
                    _check_env_index(env, self.shape[0])
                return self.default
            return [_value(buffer, env=env, shape=self.shape) for buffer in self.buffer]
        return _value(self.buffer, env=env, shape=self.shape)

    def write(self, value: Any) -> None:
        """Write the signal's value from the host, in place: a device buffer takes a copy of ``value``, an
        array of the signal's shape, so the next graph replay reads it, and a host buffer holds ``value``.
        A struct's value is a record per element, its fields in order, such as ``[(time, accel, gyro)]``.
        When a reader shares a wider writer buffer with narrowed trailing axes, this writes only this
        signal's declared leading slice.
        """
        if self.device:
            dtype = self.type.numpy_dtype() if wp.types.type_is_struct(self.type) else None
            arr = np.asarray(value, dtype=dtype)
            if self.shape is not None and self.buffer.shape != self.shape:
                full = self.buffer.numpy().copy()
                expected = self.shape + full.shape[len(self.shape) :]
                if arr.shape != expected:
                    raise ValueError(f"signal {self.name!r} expects shape {expected}, got {arr.shape}")
                full[tuple(slice(0, n) for n in self.shape)] = arr
                self.buffer.assign(full)
            else:
                self.buffer.assign(arr)
        else:
            self.buffer.value = value
            self.buffer.writes += 1

    def _allocate(self) -> Any:
        """A new buffer from the signal's type: zeros on the current Warp device, or an empty host buffer."""
        return wp.zeros(self.shape, dtype=self.type) if self.device else HostBuffer()


def _nest(items: list[Any], shape: tuple[int, ...]) -> list[Any]:
    """Reshape a flat row-major list of Warp struct instances into nested lists matching ``shape``."""
    if len(shape) <= 1:
        return items
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [_nest(items[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _check_env_index(env: int, batch_size: int) -> None:
    """Reject non-integer or out-of-range environment selectors."""
    if isinstance(env, bool) or not isinstance(env, int) or not (0 <= env < batch_size):
        raise IndexError(f"env index {env!r} out of range for batch size {batch_size}")


def _value(buffer: Any, env: int | None = None, *, shape: tuple[int, ...] | None = None) -> Any:
    """Copy a buffer's value to the host, narrowed to ``shape`` when set.

    Drops the leading axis when the caller passes ``env`` or when the leading batch axis has size ``1``, and
    returns all ``N`` entries when ``env is None`` and ``buffer.shape[0] > 1``. Always copies Warp
    arrays because ``numpy()`` shares memory on the CPU device.
    """
    if not isinstance(buffer, wp.array):
        return buffer.value
    if env is not None:
        _check_env_index(env, buffer.shape[0])
    if wp.types.type_is_struct(buffer.dtype):
        view = buffer[tuple(slice(0, n) for n in shape)] if shape is not None and buffer.shape != shape else buffer
        items = _nest(view.list(), view.shape)
        if env is not None:
            return items[env]
        return items[0] if view.shape[0] == 1 else items
    arr = buffer.numpy()
    if shape is not None and buffer.shape != shape:
        arr = arr[tuple(slice(0, n) for n in shape)]
    if env is not None:
        return arr[env].copy()
    return arr[0].copy() if arr.shape[0] == 1 else arr.copy()


_WP_INT_DTYPES = frozenset((wp.int8, wp.uint8, wp.int16, wp.uint16, wp.int32, wp.uint32, wp.int64, wp.uint64))
_TORCH_INT_DTYPES = frozenset(("int8", "uint8", "int16", "int32", "int64"))
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def _check_env_bounds(arr: np.ndarray, num_envs: int | None) -> None:
    """Check that integer environment indices fit ``[0, num_envs)`` or ``int32`` range."""
    if arr.size == 0:
        return
    lo, hi = int(arr.min()), int(arr.max())
    if num_envs is not None:
        if lo < 0 or hi >= num_envs:
            raise IndexError(f"env_ids values [{lo}..{hi}] out of range for num_envs={num_envs}")
    elif lo < _INT32_MIN or hi > _INT32_MAX:
        raise OverflowError(f"env_ids values [{lo}..{hi}] exceed int32 range")


def as_env_ids(env_ids: Any, *, device: Any = None, num_envs: int | None = None) -> wp.array | None:
    """Normalize an integer environment index selector to a 1-D ``wp.int32`` array, or ``None`` for all.

    Accepts ``None``, a 1-D integer Warp array, a 1-D integer PyTorch tensor, or any 1-D NumPy
    integer array or Python integer sequence. Rejects boolean masks, floating-point values,
    non-1-D inputs, and out-of-range indices when the caller passes ``num_envs``.

    Args:
        env_ids: 1-D integer environment indices to reset, or ``None`` for every environment.
        device: Target Warp device; defaults to the active device.
        num_envs: Optional batch size; when set, checks that every index lies in ``[0, num_envs)``.

    Returns:
        A contiguous 1-D ``wp.int32`` Warp array on ``device``, or ``None`` if ``env_ids`` is ``None``.

    Raises:
        TypeError: ``env_ids`` is a boolean mask, floating-point array, or has non-integer elements.
        ValueError: ``env_ids`` isn't 1-D.
        IndexError: An index lies outside ``[0, num_envs)``.
        OverflowError: An integer index exceeds signed 32-bit range.
    """
    if env_ids is None:
        return None
    target = wp.get_device(device)
    if isinstance(env_ids, wp.array):
        if env_ids.dtype not in _WP_INT_DTYPES:
            raise TypeError(f"env_ids must contain integer indices, got Warp dtype {env_ids.dtype}")
        if env_ids.ndim != 1:
            raise ValueError(f"env_ids must be 1-D, got shape {env_ids.shape}")
        if num_envs is not None and len(env_ids) > 0:
            _check_env_bounds(env_ids.numpy(), num_envs)
        if env_ids.dtype == wp.int32 and env_ids.is_contiguous and env_ids.device == target:
            return env_ids
        host = env_ids.numpy()
        if num_envs is None:
            _check_env_bounds(host, None)
        return wp.array(host.astype(np.int32), dtype=wp.int32, device=target)
    if hasattr(env_ids, "detach") and hasattr(env_ids, "dtype") and hasattr(env_ids, "ndim"):
        dtype_name = str(env_ids.dtype).removeprefix("torch.")
        if dtype_name not in _TORCH_INT_DTYPES:
            raise TypeError(f"env_ids must contain integer indices, got {env_ids.dtype}")
        if env_ids.ndim != 1:
            raise ValueError(f"env_ids must be 1-D, got shape {tuple(env_ids.shape)}")
        tensor = env_ids.detach()
        if num_envs is not None and tensor.numel() > 0:
            lo = int(tensor.min().item())
            hi = int(tensor.max().item())
            if lo < 0 or hi >= num_envs:
                raise IndexError(f"env_ids values [{lo}..{hi}] out of range for num_envs={num_envs}")
        if target.is_cuda and getattr(tensor, "is_cuda", False) and (tensor.device.index or 0) == target.ordinal:
            if num_envs is None and dtype_name == "int64" and tensor.numel() > 0:
                lo = int(tensor.min().item())
                hi = int(tensor.max().item())
                if lo < _INT32_MIN or hi > _INT32_MAX:
                    raise OverflowError(f"env_ids values [{lo}..{hi}] exceed int32 range")
            converted = tensor.int().contiguous()
            if converted.numel() == 0:
                return wp.empty(0, dtype=wp.int32, device=target)
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                wp_stream = wp.get_stream(target)
                torch_stream = wp.stream_from_torch(torch_mod.cuda.current_stream(tensor.device))
                if wp_stream.cuda_stream != torch_stream.cuda_stream:
                    wp_stream.wait_stream(torch_stream)
                    out = wp.empty(converted.numel(), dtype=wp.int32, device=target)
                    wp.copy(out, wp.from_torch(converted, dtype=wp.int32), stream=wp_stream)
                    torch_stream.wait_stream(wp_stream)
                    return out
            return wp.from_torch(converted, dtype=wp.int32)
        host = tensor.cpu().numpy()
        if num_envs is None:
            _check_env_bounds(host, None)
        return wp.array(host.astype(np.int32), dtype=wp.int32, device=target)
    if isinstance(env_ids, (bool, str, bytes)):
        raise TypeError(f"env_ids must be a 1-D sequence of integer indices, got {type(env_ids).__name__}")
    if isinstance(env_ids, np.ndarray):
        if not np.issubdtype(env_ids.dtype, np.integer):
            raise TypeError(f"env_ids must contain integer indices, got NumPy dtype {env_ids.dtype}")
        if env_ids.ndim != 1:
            raise ValueError(f"env_ids must be 1-D, got shape {env_ids.shape}")
        _check_env_bounds(env_ids, num_envs)
        return wp.array(env_ids.astype(np.int32, copy=False), dtype=wp.int32, device=target)
    try:
        items = list(env_ids)
    except TypeError as exc:
        raise TypeError(f"env_ids must be a 1-D sequence of integer indices, got {type(env_ids).__name__}") from exc
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise TypeError(f"env_ids must contain integer indices, got element {item!r} ({type(item).__name__})")
    if not items:
        return wp.empty(0, dtype=wp.int32, device=target)
    arr = np.array(items, dtype=np.int64)
    _check_env_bounds(arr, num_envs)
    return wp.array(arr.astype(np.int32), dtype=wp.int32, device=target)


def _device_list(signal: Signal) -> bool:
    """Whether the signal is a list input of a device type: each buffer it takes lives on the device, so a device
    stage reads it, one array per writer.
    """
    if typing.get_origin(signal.type) is not list:
        return False
    (element,) = typing.get_args(signal.type)
    return wp.types.type_is_struct(element) or wp.types.type_is_value(element)


def _name(component: object) -> str:
    """The instance name of a component, its ``name``, else its class's name, as for a fixed part."""
    name = component.name if isinstance(component, Component) else None
    return str(name or type(component).__name__)


def _owner(bound: Bound) -> str:
    """The instance name of what states a stage."""
    return _name(bound.component)


def _type(signal_type: Any) -> str:
    """The name of a signal's type, as an error names it."""
    if typing.get_origin(signal_type) is list:
        return f"list of {_type(typing.get_args(signal_type)[0])}"
    return getattr(signal_type, "__name__", str(signal_type))


def _seed_default(signal: Signal, value: Any) -> None:
    """Populate a signal's initial default buffer without advancing a host buffer's write count."""
    if signal.device:
        signal.write(value)
    else:
        signal.buffer.value = value


def wire(ring: list[Bound], connections: Iterable[tuple[object, str, object, str]] | None = None) -> None:
    """Wire every signal the ring's stages declare, before any stage runs, and check each pair.

    The builder allocates one buffer per output, fills any output that states a default, and hands it to
    its writer. An input takes the buffer of the one writer of its name, or of the writer its reader's
    connection names; a list input takes every writer's buffer, or the buffers of the writers its
    connections name, in ring order, and learns their names. When a writer states no default, a reader's
    default fills the buffer it takes until its writer first writes. An input that no component writes
    reads its own buffer, which holds its default.

    Args:
        ring: The stages of one tick.
        connections: Quadruples of a reader, an input's name, the writer the reader takes it from and the
            name of that writer's output: the input's own name for a component's signal, and ``body/<label>`` or
            ``joints/<label>`` for the plant's, which the builder resolves from the relationships
            ``nexus:inputs:<signal>`` the vehicle authors, a body's or joint's prim among the targets.

    Raises:
        ValueError: A device stage declares a host signal, a device signal has no shape or a non-positive
            axis, two components write one signal that a third reads through neither a connection
            nor a list, two connections name writers for an input of one value, a connection names a writer
            that writes no such signal, a reader and its writer disagree on the type or leading batch axis,
            a reader needs more of a trailing axis than its writer's buffer holds, or an input has neither
            a writer nor a default. The message names both ends, or the stage or the reader and the signal.
    """
    writes, _ = _declared(ring)
    defaulted: set[int] = set()  # the outputs a writer's or reader's default already fills
    for written in writes.values():
        for _, output in written:
            output.buffer = output._allocate()
            if output.default is not None:
                _seed_default(output, output.default)
                defaulted.add(id(output))
    links, seen = list(connections or ()), set()
    for bound in ring:
        if id(bound) in seen:
            continue
        seen.add(id(bound))
        for signal in bound.stage.reads:
            name = signal.name
            named = [link for link in links if link[0] is bound.component and link[1] == name]
            if typing.get_origin(signal.type) is list:
                _take_all(bound, signal, writes, named, defaulted)
            elif len(named) > 1:
                raise ValueError(
                    f"{_owner(bound)} connects {name!r} to {' and '.join(_name(link[2]) for link in named)}: a "
                    "connection on an input of one value names one writer, and a list input takes several"
                )
            else:
                link = named[0] if named else None
                writer, output = (link[2], link[3]) if link is not None else (None, name)
                _take_one(bound, signal, output, writes.get(output, []), writer, defaulted)


def _declared(ring: list[Bound]) -> tuple[dict, dict]:
    """Every signal the ring's stages write and read, by name, each beside the stage that declares it.

    Raises:
        ValueError: A device stage declares a host signal, or a device signal has no shape or a
            non-positive axis.
    """
    writes: dict[str, list[tuple[Bound, Signal]]] = {}
    reads: dict[str, list[tuple[Bound, Signal]]] = {}
    seen: set[int] = set()
    for bound in ring:
        if id(bound) in seen:  # the ring repeats the stages of each physics substep
            continue
        seen.add(id(bound))
        for verb, table, signals in (("reads", reads, bound.stage.reads), ("writes", writes, bound.stage.writes)):
            for signal in signals:
                if bound.stage.kind == "device" and not (signal.device or _device_list(signal)):
                    raise ValueError(
                        f"{_owner(bound)}'s device stage {bound.stage.name!r} {verb} {signal.name!r}, a "
                        f"{_type(signal.type)}, which lives on the host: a device stage reads and writes device "
                        "signals only"
                    )
                if signal.device and signal.shape is None:
                    raise ValueError(f"{_owner(bound)} declares the device signal {signal.name!r} with no shape")
                if (
                    (signal.device or _device_list(signal))
                    and signal.shape is not None
                    and (len(signal.shape) == 0 or any(n < 1 for n in signal.shape))
                ):
                    raise ValueError(
                        f"{_owner(bound)} declares the device signal {signal.name!r} with shape {signal.shape}: every "
                        "axis of a device signal, including its leading batch axis, must be at least one"
                    )
                table.setdefault(signal.name, []).append((bound, signal))
    return writes, reads


def _take_one(
    bound: Bound, signal: Signal, output: str, written: list, connected: object | None, defaulted: set[int]
) -> None:
    """Hand an input the buffer of its writer: the one its connection names, else the one there is, else a
    buffer of its own that holds its default. ``written`` are the writers of ``output``, the input's own name
    or the output its connection names.
    """
    name = signal.name
    if connected is not None:
        picked = [(writer, written) for writer, written in written if writer.component is connected]
        if not picked:
            raise ValueError(
                f"{_owner(bound)} connects {name!r} to {_name(connected)}, which writes no {output!r}: a connection "
                "names a component that writes the signal"
            )
        writer, output = picked[0]
    elif len(written) == 1:
        writer, output = written[0]
    elif written:
        raise ValueError(
            f"{' and '.join(_owner(w) for w, _ in written)} all write {name!r}, which {_owner(bound)} "
            f"reads: a connection on the reader's prim, the relationship nexus:inputs:{name} its schema declares, "
            "picks one, or a list input takes them all"
        )
    else:
        _unwritten(bound, signal)
        signal.buffer = signal._allocate()
        _seed_default(signal, signal.default)
        return
    _check(writer, output, bound, signal, signal.type)
    signal.buffer = output.buffer
    if signal.default is not None and id(output) not in defaulted:
        defaulted.add(id(output))
        _seed_default(signal, signal.default)


def _take_all(bound: Bound, signal: Signal, writes: dict, named: list, defaulted: set[int]) -> None:
    """Hand a list input every writer's buffer, in ring order, or the buffers of the writers its connections
    ``named`` name, in ring order too, or none when no component writes it, and each writer's name beside it.
    """
    if named:
        for _, _, writer, output in named:
            if not any(w.component is writer for w, _ in writes.get(output, [])):
                raise ValueError(
                    f"{_owner(bound)} connects {signal.name!r} to {_name(writer)}, which writes no {output!r}: a "
                    "connection names a component that writes the signal"
                )
        wanted = {(id(writer), output) for _, _, writer, output in named}
        outputs = list(dict.fromkeys(output for _, _, _, output in named))
        written = [
            (w, o) for output in outputs for w, o in writes.get(output, []) if (id(w.component), output) in wanted
        ]
    else:
        written = writes.get(signal.name, [])
    if not written:
        _unwritten(bound, signal)
    (element,) = typing.get_args(signal.type)
    for writer, output in written:
        _check(writer, output, bound, signal, element)
        if signal.item_default is not None and id(output) not in defaulted:
            defaulted.add(id(output))
            view = Signal(signal.name, element, shape=signal.shape)
            view.buffer = output.buffer
            _seed_default(view, signal.item_default)
    signal.buffer = [output.buffer for _, output in written]
    signal.writers = tuple(_owner(writer) for writer, _ in written)


def _unwritten(bound: Bound, signal: Signal) -> None:
    """Check that an input no component writes gives a default.

    Raises:
        ValueError: It gives none; the message names the reader and the signal.
    """
    if signal.default is None:
        raise ValueError(
            f"{_owner(bound)} reads {signal.name!r}, a {_type(signal.type)}, which no component writes, and it "
            "gives no default"
        )


def _check(writer: Bound, output: Signal, bound: Bound, signal: Signal, expected: Any) -> None:
    """Check that a reader takes what its writer writes: a value of type ``expected``, and no more of an axis
    than the writer's buffer holds.

    Raises:
        ValueError: The two disagree; the message names both ends and the signal.
    """
    name = output.name
    if output.type is not expected:
        raise ValueError(
            f"{_owner(writer)} writes {name!r} as {_type(output.type)}, and {_owner(bound)} reads {signal.name!r} "
            f"as {_type(signal.type)}: a reader and its writer agree on the type"
        )
    if output.device and not _fits(output.shape or (), signal.shape or ()):
        raise ValueError(
            f"{_owner(writer)} writes {name!r} with shape {output.shape}, and {_owner(bound)} reads "
            f"{signal.name!r} as {signal.shape}: leading batch axes must match and a reader reads the "
            "leading part of its writer's trailing axes"
        )


def _fits(written: tuple[int, ...], read: tuple[int, ...]) -> bool:
    """Whether ``read`` matches ``written`` on the leading batch axis and fits within each trailing axis."""
    return (
        len(written) == len(read)
        and len(written) > 0
        and written[0] == read[0]
        and all(w >= r for w, r in zip(written[1:], read[1:], strict=True))
    )


__all__ = ["HostBuffer", "Signal", "as_env_ids", "wire"]
