"""Bidirectional fault-injection relay for byte streams and datagrams.

A :class:`LinkFaultRelay` copies chunks between two selectable endpoints (file descriptors, connected sockets,
or User Datagram Protocol (UDP) sockets) while supporting deterministic, thread-safe link cuts, restoration,
one-way latency, and packet drops.
"""

from __future__ import annotations

import heapq
import math
import os
import random
import select
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

_CHUNK = 65536
_IDLE_POLL_S = 0.02


class LinkFaultRelay:
    """Bidirectional byte-stream and datagram relay with live fault injection.

    Supports live :meth:`cut`, :meth:`restore`, :meth:`set_delay_ms`, and :meth:`set_drop_rate` from any thread.
    Passing a fixed ``seed`` makes probabilistic drops reproducible across runs.

    Args:
        left: Optional first endpoint: a file descriptor (``int``) or a connected :class:`socket.socket`.
        right: Optional second endpoint paired with ``left``.
        seed: Optional random seed for deterministic drops under :meth:`set_drop_rate`.
        name: Relay thread name.
    """

    def __init__(
        self,
        left: int | socket.socket | None = None,
        right: int | socket.socket | None = None,
        *,
        seed: int | None = None,
        name: str = "link-fault-relay",
    ) -> None:
        if (left is None) != (right is None):
            raise ValueError("left and right endpoints must both be provided or both omitted")
        self.name = name
        self._lock = threading.Lock()
        self._cut = False
        self._delay_s = 0.0
        self._drop_rate = 0.0
        self._rng = random.Random(seed)
        self._queue: list[tuple[float, int, int, bytes]] = []
        self._last_due = [0.0, 0.0]
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._owned_sockets: list[socket.socket] = []
        self.local_addr: tuple[str, int] | None = None
        if left is not None and right is not None:
            self.attach(left, right, name=name)

    @classmethod
    def udp(
        cls,
        remote: tuple[str, int],
        *,
        bind: tuple[str, int] = ("127.0.0.1", 0),
        seed: int | None = None,
        name: str = "udp-fault-relay",
    ) -> LinkFaultRelay:
        """Create and start a UDP datagram fault relay forwarding between a local port and ``remote``.

        The relay binds ``bind`` as its client-facing endpoint (exposed on :attr:`local_addr`), learns the client
        address from incoming datagrams, and forwards bidirectionally to ``remote``.

        Args:
            remote: Target ``(host, port)`` receiving forwarded datagrams.
            bind: Local ``(host, port)`` the client sends to; port ``0`` picks an ephemeral port.
            seed: Optional random seed for deterministic drops under :meth:`set_drop_rate`.
            name: Relay thread name.

        Returns:
            A running :class:`LinkFaultRelay` owning both UDP sockets.
        """
        relay = cls(seed=seed, name=name)
        left_family = socket.AF_INET6 if ":" in bind[0] else socket.AF_INET
        right_family = socket.AF_INET6 if ":" in remote[0] else socket.AF_INET
        left = socket.socket(left_family, socket.SOCK_DGRAM)
        right = socket.socket(right_family, socket.SOCK_DGRAM)
        try:
            left.bind(bind)
            right.bind(("::" if right_family == socket.AF_INET6 else "", 0))
            left.setblocking(False)
            right.setblocking(False)
        except BaseException:
            left.close()
            right.close()
            raise
        relay._owned_sockets = [left, right]
        relay.local_addr = left.getsockname()[:2]
        client_addr: list[Any] = [None]

        def read_left() -> bytes:
            data, addr = left.recvfrom(_CHUNK)
            client_addr[0] = addr
            return data

        def write_left(data: bytes) -> None:
            addr = client_addr[0]
            if addr is not None:
                left.sendto(data, addr)

        def read_right() -> bytes:
            data, _ = right.recvfrom(_CHUNK)
            return data

        def write_right(data: bytes) -> None:
            right.sendto(data, remote)

        relay._start_loop((left, right), (read_left, read_right), (write_left, write_right), name=name, stream=False)
        return relay

    def attach(self, left: int | socket.socket, right: int | socket.socket, *, name: str | None = None) -> None:
        """Attach two file descriptors or connected sockets and start relaying between them."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("relay is already running")
        readers = (self._make_reader(left), self._make_reader(right))
        writers = (self._make_writer(left), self._make_writer(right))
        is_stream = not (isinstance(left, socket.socket) and left.type == socket.SOCK_DGRAM)
        self._start_loop((left, right), readers, writers, name=name or self.name, stream=is_stream)

    def cut(self) -> None:
        """Block all traffic in both directions and discard any pending delayed chunks."""
        with self._lock:
            self._cut = True
            self._queue.clear()
            self._last_due = [0.0, 0.0]

    def restore(self) -> None:
        """Resume forwarding traffic after :meth:`cut`."""
        with self._lock:
            self._cut = False

    def set_delay_ms(self, ms: float) -> None:
        """Set one-way propagation delay in milliseconds.

        Args:
            ms: Finite non-negative delay in milliseconds.

        Raises:
            ValueError: ``ms`` is negative, boolean, or non-finite.
        """
        if isinstance(ms, bool) or not isinstance(ms, int | float) or not math.isfinite(ms) or ms < 0:
            raise ValueError(f"delay must be finite and non-negative, got {ms!r}")
        with self._lock:
            self._delay_s = float(ms) / 1000.0

    def set_drop_rate(self, rate: float) -> None:
        """Set the probability of dropping each forwarded chunk or datagram.

        Args:
            rate: Finite drop probability in ``[0.0, 1.0]``.

        Raises:
            ValueError: ``rate`` is outside ``[0.0, 1.0]``, boolean, or non-finite.
        """
        if (
            isinstance(rate, bool)
            or not isinstance(rate, int | float)
            or not math.isfinite(rate)
            or not 0.0 <= rate <= 1.0
        ):
            raise ValueError(f"drop rate must be in [0.0, 1.0], got {rate!r}")
        with self._lock:
            self._drop_rate = float(rate)

    @property
    def is_cut(self) -> bool:
        """True while :meth:`cut` blocks traffic on this relay."""
        with self._lock:
            return self._cut

    @property
    def delay_ms(self) -> float:
        """Current one-way propagation delay in milliseconds."""
        with self._lock:
            return self._delay_s * 1000.0

    @property
    def drop_rate(self) -> float:
        """Current chunk or datagram drop probability."""
        with self._lock:
            return self._drop_rate

    def alive(self) -> bool:
        """Return whether the relay thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """Stop the relay thread and close any sockets this relay created. Idempotent."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        for sock in self._owned_sockets:
            try:
                sock.close()
            except OSError:
                pass
        self._owned_sockets = []

    def __enter__(self) -> LinkFaultRelay:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _start_loop(
        self,
        handles: tuple[Any, Any],
        readers: tuple[Callable[[], bytes], Callable[[], bytes]],
        writers: tuple[Callable[[bytes], None], Callable[[bytes], None]],
        *,
        name: str,
        stream: bool,
    ) -> None:
        with self._lock:
            self._queue.clear()
            self._last_due = [0.0, 0.0]
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(handles, readers, writers, stream), name=name, daemon=True
        )
        self._thread.start()

    def _make_reader(self, endpoint: int | socket.socket) -> Callable[[], bytes]:
        if isinstance(endpoint, int):
            return lambda: os.read(endpoint, _CHUNK)
        return lambda: endpoint.recv(_CHUNK)

    def _make_writer(self, endpoint: int | socket.socket) -> Callable[[bytes], None]:
        if isinstance(endpoint, int):
            return lambda data: self._write_all(endpoint, lambda view: os.write(endpoint, view), data)
        if endpoint.type == socket.SOCK_DGRAM:
            return lambda data: (endpoint.send(data), None)[1]
        return lambda data: self._write_all(endpoint, endpoint.send, data)

    def _write_all(self, handle: int | socket.socket, send_fn: Callable[[memoryview], int], data: bytes) -> None:
        view = memoryview(data)
        while view and not self._stop.is_set() and not self.is_cut:
            try:
                written = send_fn(view)
            except BlockingIOError:
                select.select([], [handle], [], _IDLE_POLL_S)
                continue
            if written <= 0:
                return
            view = view[written:]

    def _run(
        self,
        handles: tuple[Any, Any],
        readers: tuple[Callable[[], bytes], Callable[[], bytes]],
        writers: tuple[Callable[[bytes], None], Callable[[bytes], None]],
        stream: bool,
    ) -> None:
        index = {handles[0]: 0, handles[1]: 1}
        while not self._stop.is_set():
            timeout = self._flush_due(writers)
            try:
                ready, _, _ = select.select(handles, [], [], timeout)
            except (OSError, ValueError):
                return
            for handle in ready:
                src = index[handle]
                dst = 1 - src
                try:
                    data = readers[src]()
                except BlockingIOError:
                    continue
                except OSError:
                    if not stream:
                        continue  # transient datagram errors such as port unreachable must not stop the relay
                    return
                if stream and not data:
                    return
                self._forward(dst, data, writers[dst])
            self._flush_due(writers)

    def _forward(self, dst: int, data: bytes, writer: Callable[[bytes], None]) -> None:
        now = time.monotonic()
        with self._lock:
            if self._cut:
                return
            if self._drop_rate > 0.0 and (self._drop_rate >= 1.0 or self._rng.random() < self._drop_rate):
                return
            delay_s = self._delay_s
            if delay_s > 0.0 or self._last_due[dst] > now or any(item[2] == dst for item in self._queue):
                # Keep chunks in arrival order per direction even if delay decreases or expires mid-stream.
                due = max(now + delay_s, self._last_due[dst])
                self._last_due[dst] = due
                self._seq += 1
                heapq.heappush(self._queue, (due, self._seq, dst, data))
                return
        try:
            writer(data)
        except OSError:
            pass

    def _flush_due(self, writers: tuple[Callable[[bytes], None], Callable[[bytes], None]]) -> float:
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                if not self._queue:
                    return _IDLE_POLL_S
                due, _, dst, data = self._queue[0]
                if due > now:
                    return min(_IDLE_POLL_S, due - now)
                heapq.heappop(self._queue)
                cut = self._cut
            if not cut:
                try:
                    writers[dst](data)
                except OSError:
                    pass
        return 0.0


__all__ = ["LinkFaultRelay"]
