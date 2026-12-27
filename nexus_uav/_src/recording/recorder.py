"""Recorder and History: every row a run records, with a fixed footprint on the device.

A :class:`History` is one signal's rows over a run. A device kernel writes one row per tick into its staging
buffers, the row's values and the device clock's sim time, at the slot the device counter names, so the write joins the
captured graph with no host readback. The loop commits one row per tick on the host, and each time the
staging buffers fill they drain: the rows copy onto the end of the host blocks, which grow with the run,
and the kernel writes slot 0 again. So device memory stays at ``staging`` rows per history and the Recorder
drops no row. The host reads a history on demand: ``history`` reads every row, the blocks then the rows still
staged, as one structured array.

The :class:`Recorder` holds the histories by key and records everything itself: :meth:`tap` registers one
history per device signal a component writes, under the writer's path then the signal's name, the plant's
bodies and joints among them, :meth:`record` snapshots them all in the record stage, and :meth:`commit`
counts the tick's row and drains the staging buffers when full. No component states a recording member.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.signals import Signal

STAGING = 4096  # rows a staging buffer holds: about 16 s at 250 Hz, the most a SIGKILL can lose


@wp.kernel
def record_signal(
    src: wp.array(dtype=Any),
    time: wp.array(dtype=wp.float64),
    staging: int,
    values: wp.array2d(dtype=Any),
    times: wp.array(dtype=wp.float64),
    counter: wp.array(dtype=int),
):
    """Copy a signal's buffer, flat, into the row the device counter names, and stamp the row with the tick's
    sim time, ``time``. One generic kernel serves every signal type: a struct, a value type or a row of floats.
    """
    c = counter[0]  # rows written so far; advances per graph replay, on the device, not a frozen kernel arg
    s = c % staging  # the staging slot: the host drains the buffer before the slot comes round again
    times[s] = time[0]
    for k in range(src.shape[0]):
        values[s, k] = src[k]
    counter[0] = c + 1


@wp.kernel
def _record_values(
    src: wp.array(dtype=Any),
    staging: int,
    values: wp.array2d(dtype=Any),
    counter: wp.array(dtype=int),
):
    """Copy a flattened batched signal buffer into the active staging slot across all elements."""
    k = wp.tid()
    s = counter[0] % staging
    values[s, k] = src[k]


@wp.kernel
def _record_meta(
    time: wp.array(dtype=wp.float64),
    staging: int,
    times: wp.array(dtype=wp.float64),
    counter: wp.array(dtype=int),
):
    """Stamp the active staging slot's sim time and advance the device row counter."""
    c = counter[0]
    times[c % staging] = time[0]
    counter[0] = c + 1


class History:
    """One signal's rows over a run.

    A row is ``width`` values of ``dtype``, a Warp element type, and its sim time. The writing kernel takes
    :attr:`values`, the device staging buffer of ``staging`` rows, :attr:`times`, their sim times,
    :attr:`counter`, the rows written so far, which advances on the device, and the device clock's time, which
    stamps the row: a kernel argument freezes at capture, and the counter and the clock don't. The host
    reconstructs nothing.

    ``fields`` is the declared row schema: ordered ``(name, n_values)`` pairs that cover the row, a struct's
    fields for a struct signal, such as ``(("position", 3), ("orientation", 4), …)`` for a body, or one
    quantity named after a value-typed signal. It's the one declaration everything downstream derives from:
    the records a row reads as, :meth:`arrays`, the per-quantity readback, and the series a recording sink writes.
    ``source`` names the writing class, ``ImuSensor`` say: kind metadata for tools. ``path`` is the writer's
    path below the process root and ``row`` the signal's name under it.
    """

    def __init__(
        self,
        width: int,
        fields: tuple[tuple[str, int], ...],
        *,
        staging: int = STAGING,
        dtype: Any = float,
        num_envs: int = 1,
        source: str | None = None,
        path: str | None = None,
        row: str | None = None,
        single_launch: bool = False,
    ):
        self.width = int(width)
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
        self.num_envs = num_envs
        self.staging = int(staging)
        self.dtype = dtype
        self.fields = tuple((str(n), int(w)) for n, w in fields)
        self.source = source
        self.path = path
        self.row = row
        self._single_launch = bool(single_launch)
        self._total_width = self.num_envs * self.width
        self.values = wp.zeros((self.staging, self._total_width), dtype=dtype)  # the staged rows' values
        self.times = wp.zeros(self.staging, dtype=wp.float64)  # the staged rows' sim times
        self.counter = wp.zeros(1, dtype=int)  # rows written so far; advances IN the graph
        self.rows = 0  # rows the loop has committed: the host's count, which decides the drains
        self._blocks: list[tuple[np.ndarray, np.ndarray]] = []  # the drained (times, values), oldest first
        self._lock = threading.Lock()  # serialise the readback: one consistent (counter, buffers) per reader
        if not self._structured and sum(w for _, w in self.fields) != self._columns:
            raise ValueError(
                f"fields {self.fields} cover {sum(w for _, w in self.fields)} values but width is {self.width}"
            )

    @property
    def _structured(self) -> bool:
        """Whether a value is a Warp struct, whose fields name the quantities."""
        return wp.types.type_is_struct(self.dtype)

    @property
    def _columns(self) -> int:
        """The floats one row holds once flattened: ``width`` values of ``length`` elements each."""
        return self.width * (1 if self._structured else int(wp.types.type_size(self.dtype)))

    @property
    def _drained(self) -> int:
        return len(self._blocks) * self.staging

    def commit(self) -> bool:
        """Count the row the record stage wrote this tick, and drain the staging buffers when full.

        Returns:
            Whether a drain happened: the last ``staging`` rows are now a host block.
        """
        self.rows += 1
        if self.rows - self._drained < self.staging:
            return False
        with self._lock:
            self._blocks.append((self.times.numpy().copy(), self.values.numpy().copy()))  # one copy per drain
        return True

    def _snapshot(self) -> tuple[int, np.ndarray, np.ndarray]:
        with self._lock:  # one consistent readback; .numpy() syncs, so it's the last completed tick's rows
            return int(self.counter.numpy()[0]), self.times.numpy(), self.values.numpy()

    def backfill_zeros(self, times: np.ndarray, *, initial: np.ndarray | None = None) -> None:
        """Align a newly tapped history to ``len(times)`` earlier rows filled with zeros or ``initial``."""
        n = len(times)
        if n == 0:
            return
        with self._lock:
            full_blocks = n // self.staging
            val_view = self.values.numpy()
            block_shape = (self.staging, *val_view.shape[1:])
            val_dtype = val_view.dtype
            fill_row = None if initial is None else np.asarray(initial, dtype=val_dtype).reshape(val_view.shape[1:])
            for b in range(full_blocks):
                lo, hi = b * self.staging, (b + 1) * self.staging
                if fill_row is None:
                    block_vals = np.zeros(block_shape, dtype=val_dtype)
                else:
                    block_vals = np.broadcast_to(fill_row, block_shape).copy()
                self._blocks.append((times[lo:hi].astype(np.float64, copy=True), block_vals))
            rem = n - full_blocks * self.staging
            if rem > 0:
                staged_t = np.zeros(self.staging, dtype=np.float64)
                staged_t[:rem] = times[full_blocks * self.staging : n]
                self.times.assign(staged_t)
                if fill_row is None:
                    self.values.zero_()
                else:
                    staged_v = np.zeros(block_shape, dtype=val_dtype)
                    staged_v[:rem] = fill_row
                    self.values.assign(staged_v)
            self.rows = n
            self.counter.assign(np.array([n], dtype=np.int32))

    def _times_only(self, start: int, stop: int) -> np.ndarray:
        """Read timestamps ``[start, stop)`` without copying or concatenating value blocks."""
        with self._lock:
            c = int(self.counter.numpy()[0])
            staged_times = self.times.numpy()
            blocks = [bt for bt, _ in self._blocks]
        drained = len(blocks) * self.staging
        stop = min(int(stop), c)
        parts = []
        for i, bt in enumerate(blocks):
            lo, hi = i * self.staging, (i + 1) * self.staging
            if hi > start and lo < stop:
                parts.append(bt[max(start, lo) - lo : min(stop, hi) - lo])
        if stop > drained:
            parts.append(staged_times[max(start, drained) - drained : stop - drained])
        if not parts:
            return np.empty(0, dtype=np.float64)
        return np.concatenate(parts)

    def history(self, *, env: int | None = None) -> np.ndarray:
        """Return every row, oldest first, as one structured array: ``t`` then each declared quantity, with the
        value's own type, ``rows["position"][:, 2]``.

        Args:
            env: Optional environment index to slice from a batched history. ``None`` keeps the
                environment axis when ``num_envs > 1`` and drops it when ``num_envs == 1``.
        """
        return self._records(*self._rows(0, None), env=env)

    def _records(self, times: np.ndarray, values: np.ndarray, *, env: int | None = None) -> np.ndarray:
        """The rows as one structured array: ``t`` then each declared quantity, with the value's own type."""
        split = self._split(values, env=env)
        dtype = [("t", np.float64)] + [(name, split[name].dtype, split[name].shape[1:]) for name, _ in self.fields]
        out = np.empty(len(times), dtype=dtype)
        out["t"] = times
        for name, _ in self.fields:
            out[name] = split[name]
        return out

    def _rows(self, start: int, stop: int | None) -> tuple[np.ndarray, np.ndarray]:
        """The raw rows ``[start, stop)`` as ``(times, values)``, oldest first: the host blocks that overlap
        the range, then the rows still on the device, read with one locked device-to-host copy.
        """
        c, times, values = self._snapshot()
        drained = self._drained
        stop = c if stop is None else min(int(stop), c)
        parts = []
        for i, (bt, bv) in enumerate(self._blocks):
            lo, hi = i * self.staging, (i + 1) * self.staging
            if hi > start and lo < stop:
                parts.append(
                    (bt[max(start, lo) - lo : min(stop, hi) - lo], bv[max(start, lo) - lo : min(stop, hi) - lo])
                )
        if stop > drained:
            parts.append(
                (
                    times[max(start, drained) - drained : stop - drained],
                    values[max(start, drained) - drained : stop - drained],
                )
            )
        if not parts:
            return np.empty(0, dtype=np.float64), np.empty((0, *values.shape[1:]), dtype=values.dtype)
        return np.concatenate([t for t, _ in parts]), np.concatenate([v for _, v in parts])

    def _split(self, values: np.ndarray, *, env: int | None = None) -> dict[str, np.ndarray]:
        """The rows' values as one array per declared quantity.

        For ``num_envs == 1`` or an explicit ``env`` index, returns 1-D for a width-1 quantity and
        trailing width axes otherwise. For ``num_envs > 1`` with ``env=None``, keeps the
        environment axis second.
        """
        if env is not None and (isinstance(env, bool) or not isinstance(env, int) or not (0 <= env < self.num_envs)):
            raise IndexError(f"env index {env!r} out of range for num_envs={self.num_envs}")
        n = len(values)
        out = {}
        single = env is not None or self.num_envs == 1
        idx = 0 if env is None else env
        if self._structured:
            flat = values.reshape(n, self.num_envs, self.width)
            for name, _ in self.fields:
                field = flat[name]  # (T, N, width, *shape)
                if single:
                    sliced = field[:, idx]
                    out[name] = sliced[:, 0] if self.width == 1 else sliced
                else:
                    out[name] = field[:, :, 0] if self.width == 1 else field
        else:
            flat = values.reshape(n, self.num_envs, self._columns)
            col = 0
            if single:
                sel = flat[:, idx, :]
                for name, w in self.fields:
                    out[name] = sel[:, col].copy() if w == 1 else sel[:, col : col + w].copy()
                    col += w
            else:
                for name, w in self.fields:
                    out[name] = flat[:, :, col].copy() if w == 1 else flat[:, :, col : col + w].copy()
                    col += w
        return out

    def arrays(self, start: int = 0, stop: int | None = None, *, env: int | None = None) -> dict[str, np.ndarray]:
        """The rows ``[start, stop)`` as one array per declared quantity, oldest first, straight off the rows
        with no per-row decode and the value's own type. Width-1 quantities drop their trailing axis.
        ``T == 0`` before the first tick.

        Args:
            start: First row index to read.
            stop: One past the last row index to read; ``None`` reads through the newest row.
            env: Optional environment index to slice from a batched history.
        """
        times, values = self._rows(start, stop)
        return {"t": times.copy(), **self._split(values, env=env)}

    def history_arrays(self, *, env: int | None = None) -> dict[str, np.ndarray]:
        """Every row as one array per declared quantity, as :meth:`arrays` over the whole run."""
        return self.arrays(env=env)


def _quantities(signal: Signal, width: int) -> tuple[tuple[str, int], ...]:
    """The quantities a signal's type declares: a struct's fields, each with its number of values, or one
    quantity named after the signal, of the flat buffer's width.
    """
    if wp.types.type_is_struct(signal.type):
        dtype = np.dtype(signal.type.numpy_dtype())
        return tuple((name, int(np.prod(dtype[name].shape, dtype=int))) for name in dtype.names)
    return ((signal.name, width * int(wp.types.type_size(signal.type))),)


class Recorder:
    """The histories of a run, by key, and the record taps.

    A history's key is its writer's path below the process root, the path its rows take in a recording,
    then its signal's name: ``vehicle/body/<label>`` and ``vehicle/joints/<label>`` for the plant's outputs,
    which the physics writes under its path ``vehicle``, and ``vehicle/sensors/imu/imu`` for a sensor's
    sample, each of which :meth:`tap` registers.
    """

    def __init__(self, staging: int = STAGING):
        self.staging = int(staging)
        self.histories: dict[str, History] = {}
        self.rows = 0  # rows committed so far, the same for every history
        self._taps: list[tuple[History, wp.array]] = []
        self._last_time_buf: wp.array | None = None
        self._empty_times: list[float] = []

    def recorded_rows(self) -> int:
        """Return the highest row count recorded on device or committed across all tapped histories."""
        count = self.rows
        for history in self.histories.values():
            with history._lock:
                count = max(count, int(history.counter.numpy()[0]))
        return count

    def tap(
        self,
        path: str,
        signal: Signal,
        *,
        source: str | None = None,
        fields: tuple[tuple[str, int], ...] | None = None,
        initial: np.ndarray | None = None,
        single_launch: bool = False,
    ) -> History:
        """Register the history of a device signal a component writes, keyed ``<path>/<signal>``, and tap its
        buffer: each :meth:`record` copies what the signal holds into the history. The rows read as records
        of ``t`` then the quantities the signal's type declares, with the type's own dtypes.

        Args:
            path: The writer's path below the process root, such as ``vehicle/sensors/imu``.
            signal: The signal, wired: its buffer exists.
            source: The writing class's name, kind metadata for tools.
            fields: Optional explicit ``(name, width)`` column schema overriding the default derived
                from ``signal``.
            initial: Optional constant row value used to backfill earlier rows when tapping mid-run.
            single_launch: When ``True``, always record via a single kernel launch regardless of width.

        Raises:
            ValueError: The key is already registered.
        """
        key = f"{path}/{signal.name}"
        if key in self.histories:
            raise ValueError(f"history {key!r} is already registered: one component writes {signal.name!r} once")
        num_envs = int(signal.buffer.shape[0])
        width = int(np.prod(signal.buffer.shape[1:], dtype=int)) if signal.buffer.ndim > 1 else 1
        src = signal.buffer if signal.buffer.ndim == 1 else signal.buffer.flatten()
        resolved_fields = _quantities(signal, width) if fields is None else fields
        if fields is not None and wp.types.type_is_struct(signal.type):
            struct_dtype = np.dtype(signal.type.numpy_dtype())
            expected = {
                name: int(np.prod(struct_dtype[name].shape, dtype=int)) * width for name in struct_dtype.names or ()
            }
            seen_names: set[str] = set()
            for name, field_width in fields:
                if name in seen_names:
                    raise ValueError(f"duplicate structured field override {name!r}")
                seen_names.add(name)
                if name not in expected:
                    raise ValueError(
                        f"unknown structured field override {name!r}; expected subset of {sorted(expected)}"
                    )
                if int(field_width) != expected[name]:
                    raise ValueError(
                        f"structured field override {name!r} has width {field_width}, expected {expected[name]}"
                    )
        h = History(
            width,
            resolved_fields,
            staging=self.staging,
            dtype=signal.type,
            num_envs=num_envs,
            source=source,
            path=path,
            row=signal.name,
            single_launch=single_launch,
        )
        if self.rows > 0:
            if self.histories:
                ref = next(iter(self.histories.values()))
                ref_times = ref._times_only(0, self.rows)
            else:
                ref_times = np.asarray(self._empty_times[: self.rows], dtype=np.float64)
                if len(ref_times) < self.rows:
                    ref_times = np.pad(ref_times, (0, self.rows - len(ref_times)))
            h.backfill_zeros(ref_times, initial=initial)
        self.histories[key] = h
        self._taps.append((h, src))
        return h

    def warm_compile_dtype(
        self, dtype: Any, *, width: int = 1, device: Any = None, single_launch: bool = False
    ) -> None:
        """Compile the recorder kernel specialization for ``(dtype, width)`` outside CUDA graph capture."""
        dev = wp.get_device(device)
        total = max(int(width), 1)
        dummy_src = wp.zeros(total, dtype=dtype, device=dev)
        dummy_vals = wp.zeros((1, total), dtype=dtype, device=dev)
        dummy_times = wp.zeros(1, dtype=wp.float64, device=dev)
        dummy_time = wp.zeros(1, dtype=wp.float64, device=dev)
        dummy_counter = wp.zeros(1, dtype=int, device=dev)
        if single_launch or total <= 64:
            wp.launch(
                record_signal,
                dim=1,
                inputs=(dummy_src, dummy_time, 1, dummy_vals, dummy_times, dummy_counter),
                device=dev,
            )
        else:
            wp.launch(
                _record_values,
                dim=total,
                inputs=(dummy_src, 1, dummy_vals, dummy_counter),
                device=dev,
            )
            wp.launch(
                _record_meta,
                dim=1,
                inputs=(dummy_time, 1, dummy_times, dummy_counter),
                device=dev,
            )
        wp.synchronize_device(dev)

    def warm_compile(self, history: History) -> None:
        """Compile the recorder kernel specialization for ``history.dtype`` outside CUDA graph capture."""
        self.warm_compile_dtype(
            history.dtype,
            width=history._total_width,
            device=history.values.device,
            single_launch=history._single_launch,
        )

    def record(self, time: wp.array) -> None:
        """The record taps: snapshot every tapped signal into its history, device-only, so the launches join
        the captured graph. The loop's record stage runs this each tick.

        Args:
            time: The tick's sim time on the device, the device clock's signal ``time``, which stamps each row.
        """
        if not self._taps:
            self._last_time_buf = time
            return
        for h, src in self._taps:
            device = h.values.device
            if h._single_launch or h._total_width <= 64:
                wp.launch(
                    record_signal,
                    dim=1,
                    inputs=(src, time, h.staging, h.values, h.times, h.counter),
                    device=device,
                )
            else:
                wp.launch(
                    _record_values,
                    dim=h._total_width,
                    inputs=(src, h.staging, h.values, h.counter),
                    device=device,
                )
                wp.launch(
                    _record_meta,
                    dim=1,
                    inputs=(time, h.staging, h.times, h.counter),
                    device=device,
                )

    def commit(self) -> tuple[int, int] | None:
        """Count the row every history gained this tick, and drain the staging buffers when full.

        Returns:
            The drained block as a row range ``(start, stop)``, or ``None`` when nothing drained.
        """
        self.rows += 1
        if not self.histories:
            t_val = float(self._last_time_buf.numpy()[0]) if self._last_time_buf is not None else 0.0
            self._empty_times.append(t_val)
            return None
        drained = [h.commit() for h in self.histories.values()]
        if not any(drained):
            return None
        return (self.rows - self.staging, self.rows)

    def restore_last(self) -> None:
        """Restore each tapped signal buffer to the last committed tick row when an uncommitted tick cancels."""
        for h, src in self._taps:
            if h.rows <= 0:
                continue
            last = h.rows - 1
            with h._lock:
                if last < h._drained:
                    row = h._blocks[-1][1][-1]
                else:
                    row = h.values.numpy()[last % h.staging]
                src.assign(np.ascontiguousarray(row))
