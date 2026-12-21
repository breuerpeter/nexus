"""Bidirectional fault-injection relay for byte streams and datagrams.

A :class:`LinkFaultRelay` copies chunks between two selectable endpoints (file descriptors, connected sockets,
or User Datagram Protocol (UDP) sockets) while supporting thread-safe link cuts, restoration, one-way latency,
and packet drops.
"""

from __future__ import annotations

import array
import fcntl
import heapq
import math
import os
import random
import select
import socket
import termios
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

_CHUNK = 65536
_IDLE_POLL_S = 0.02
_MAX_PENDING_DGRAMS = 64
_MIN_RESTORE_DRAIN_BUDGET = 262144
_MIN_DGRAM_BUDGET_STEP = 64
_REVERSE_SEED_MASK = 0x9E3779B97F4A7C15


class LinkFaultRelay:
    """Bidirectional byte-stream and datagram relay with live fault injection.

    Supports live :meth:`cut`, :meth:`restore`, :meth:`set_delay_ms`, and :meth:`set_drop_rate` from any thread.
    Passing a fixed ``seed`` gives each direction an independent deterministic drop stream: drops are reproducible
    per datagram on datagram relays and per read chunk on byte streams (for the same OS read boundaries).

    Args:
        left: Optional first endpoint: a file descriptor (``int``) or a connected :class:`socket.socket`.
        right: Optional second endpoint paired with ``left``.
        seed: Optional random seed for deterministic per-direction drops under :meth:`set_drop_rate`.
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
        self._rate_bps: float | None = None
        self._next_send_t = [0.0, 0.0]
        reverse_seed = None if seed is None else seed ^ _REVERSE_SEED_MASK
        self._rng: tuple[random.Random, random.Random] = (random.Random(seed), random.Random(reverse_seed))
        self._queue: list[tuple[float, int, int, bytes, Any]] = []
        self._queued_bytes = [0, 0]
        self._queued_dgrams = [0, 0]
        self._pending_stream: list[bytearray] = [bytearray(), bytearray()]
        self._pending_dgrams: list[deque[tuple[bytes, Any]]] = [deque(), deque()]
        self._eof: list[bool] = [False, False]
        self._write_closed: list[bool] = [False, False]
        self._shutdown_sent: list[bool] = [False, False]
        self._last_due = [0.0, 0.0]
        self._seq = 0
        self._readers: tuple[Callable[[], tuple[bytes, Any]], Callable[[], tuple[bytes, Any]]] | None = None
        self._handles: tuple[Any, Any] | None = None
        self._stream = True
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._owned_sockets: list[socket.socket] = []
        self._saved_fd_blocking: list[tuple[int, bool]] = []
        self._saved_sock_timeouts: list[tuple[socket.socket, float | None]] = []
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

        The relay binds ``bind`` as its client-facing endpoint (exposed on :attr:`local_addr`), connects its
        remote-facing socket directly to ``remote`` so unrelated senders can't inject replies, learns the client
        address from accepted client datagrams, and binds each delayed reply to its recipient at arrival time.

        Args:
            remote: Target ``(host, port)`` receiving forwarded datagrams.
            bind: Local ``(host, port)`` the client sends to; port ``0`` picks an ephemeral port.
            seed: Optional random seed for deterministic per-direction drops under :meth:`set_drop_rate`.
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
            right.connect(remote)
            left.setblocking(False)
            right.setblocking(False)
        except BaseException:
            left.close()
            right.close()
            raise
        relay._owned_sockets = [left, right]
        relay.local_addr = left.getsockname()[:2]
        client_addr: list[Any] = [None]

        def read_left() -> tuple[bytes, Any]:
            data, addr = left.recvfrom(_CHUNK)
            return data, addr

        def read_right() -> tuple[bytes, Any]:
            return right.recv(_CHUNK), None

        def write_left(data: bytes, target: Any) -> int:
            if target is None:
                return len(data)
            return left.sendto(data, target)

        def write_right(data: bytes, _target: Any) -> int:
            return right.send(data)

        def resolve_target(src: int, sender: Any) -> tuple[bool, Any]:
            if src == 0:
                client_addr[0] = sender
                return True, None
            if client_addr[0] is None:
                return False, None
            return True, client_addr[0]

        relay._start_loop(
            (left, right),
            (read_left, read_right),
            (write_left, write_right),
            name=name,
            stream=False,
            resolve_target=resolve_target,
        )
        return relay

    def attach(self, left: int | socket.socket, right: int | socket.socket, *, name: str | None = None) -> None:
        """Attach two compatible file descriptors or connected sockets and start relaying between them.

        Both endpoints switch to nonblocking mode while attached (preventing stalls on blocking or timeout-mode
        sockets and descriptors) and restore their earlier blocking/timeout settings on :meth:`stop`.

        Raises:
            RuntimeError: The relay is already running.
            ValueError: One endpoint is a datagram socket while the other is a byte stream.
        """
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("relay is already running")
        left_dgram = isinstance(left, socket.socket) and left.type == socket.SOCK_DGRAM
        right_dgram = isinstance(right, socket.socket) and right.type == socket.SOCK_DGRAM
        if left_dgram != right_dgram:
            raise ValueError("cannot pair a datagram endpoint with a byte-stream endpoint")

        # Restore any earlier stopped pair before saving/configuring the new endpoints (handles overlapping fds).
        if self._saved_fd_blocking or self._saved_sock_timeouts:
            self._restore_endpoints(self._saved_fd_blocking, self._saved_sock_timeouts)
            self._saved_fd_blocking = []
            self._saved_sock_timeouts = []

        saved_fds: list[tuple[int, bool]] = []
        saved_socks: list[tuple[socket.socket, float | None]] = []
        try:
            for endpoint in (left, right):
                if isinstance(endpoint, int):
                    saved_fds.append((endpoint, os.get_blocking(endpoint)))
                    os.set_blocking(endpoint, False)
                else:
                    saved_socks.append((endpoint, endpoint.gettimeout()))
                    endpoint.setblocking(False)
        except BaseException:
            self._restore_endpoints(saved_fds, saved_socks)
            raise
        self._saved_fd_blocking = saved_fds
        self._saved_sock_timeouts = saved_socks
        readers = (self._make_reader(left), self._make_reader(right))
        writers = (self._make_writer(left), self._make_writer(right))
        self._start_loop((left, right), readers, writers, name=name or self.name, stream=not left_dgram)

    def cut(self) -> None:
        """Block all traffic in both directions and discard queued and pending chunks atomically."""
        with self._lock:
            self._cut = True
            self._queue.clear()
            self._queued_bytes = [0, 0]
            self._queued_dgrams = [0, 0]
            self._pending_stream[0].clear()
            self._pending_stream[1].clear()
            self._pending_dgrams[0].clear()
            self._pending_dgrams[1].clear()
            self._last_due = [0.0, 0.0]
            self._next_send_t = [0.0, 0.0]

    def restore(self) -> None:
        """Discard queued cut-period input from both endpoints (bounded) and resume forwarding."""
        with self._lock:
            if self._cut and self._readers is not None:
                for src in (0, 1):
                    if self._eof[src]:
                        continue
                    budget = self._drain_budget(src)
                    drained = 0
                    while drained < budget:
                        if self._stop.is_set():
                            break
                        try:
                            data, _ = self._readers[src]()
                        except BlockingIOError:
                            break
                        except OSError:
                            if self._stream:
                                self._eof[src] = True
                            break
                        if self._stream and not data:
                            self._eof[src] = True
                            break
                        drained += len(data) if self._stream else max(len(data), _MIN_DGRAM_BUDGET_STEP)
            self._cut = False

    def _drain_budget(self, src: int) -> int:
        budget = _MIN_RESTORE_DRAIN_BUDGET
        if self._handles is None:
            return budget
        handle = self._handles[src]
        if isinstance(handle, socket.socket):
            try:
                budget = max(budget, int(handle.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)))
            except OSError:
                pass
        if self._stream:
            fd = handle if isinstance(handle, int) else handle.fileno()
            try:
                queued = array.array("i", [0])
                fcntl.ioctl(fd, termios.FIONREAD, queued)
                budget = max(budget, int(queued[0]))
            except OSError:
                pass
        return budget

    def set_delay_ms(self, ms: float) -> None:
        """Set one-way propagation delay in milliseconds.

        Args:
            ms: Finite non-negative delay in milliseconds.

        Raises:
            ValueError: ``ms`` is negative, boolean, non-numeric, or non-finite.
        """
        if isinstance(ms, bool) or not isinstance(ms, int | float) or not math.isfinite(ms) or ms < 0:
            raise ValueError(f"delay must be finite and non-negative, got {ms!r}")
        with self._lock:
            self._delay_s = float(ms) / 1000.0

    def set_drop_rate(self, rate: float) -> None:
        """Set the probability of dropping each forwarded datagram or stream read chunk.

        Each direction draws from its own deterministic seeded stream. Reproducibility applies per datagram on
        datagram relays and per read chunk on byte streams (where read boundaries follow OS framing).

        Args:
            rate: Finite drop probability in ``[0.0, 1.0]``.

        Raises:
            ValueError: ``rate`` is outside ``[0.0, 1.0]``, boolean, non-numeric, or non-finite.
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

    def set_rate_kbps(self, kbps: float | None) -> None:
        """Limit throughput in each direction to ``kbps`` kilobits per second, or ``None`` for unlimited.

        Args:
            kbps: Positive finite rate in kilobits per second, or ``None`` to clear rate limiting.

        Raises:
            ValueError: ``kbps`` is non-positive, boolean, non-numeric, or non-finite.
        """
        if kbps is None:
            with self._lock:
                self._rate_bps = None
                self._next_send_t = [0.0, 0.0]
            return
        if isinstance(kbps, bool) or not isinstance(kbps, int | float) or not math.isfinite(kbps) or kbps <= 0:
            raise ValueError(f"rate_kbps must be positive and finite (or None), got {kbps!r}")
        new_bps = float(kbps) * 1000.0 / 8.0
        with self._lock:
            prev_bps = self._rate_bps
            self._rate_bps = new_bps
            if prev_bps is not None and new_bps > prev_bps:
                self._next_send_t = [0.0, 0.0]

    @property
    def rate_kbps(self) -> float | None:
        """Current per-direction rate limit in kilobits per second, or ``None`` when unlimited."""
        with self._lock:
            return None if self._rate_bps is None else self._rate_bps * 8.0 / 1000.0

    @property
    def is_stream(self) -> bool:
        """True for byte-stream endpoints (serial/TCP) and False for datagram endpoints (UDP)."""
        with self._lock:
            return self._stream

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
        """Current datagram or stream-chunk drop probability."""
        with self._lock:
            return self._drop_rate

    def alive(self) -> bool:
        """Return whether the relay thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """Stop the relay thread, restore endpoint blocking modes, and close owned sockets. Idempotent."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        with self._lock:
            self._readers = None
            self._handles = None
            saved_fds, self._saved_fd_blocking = self._saved_fd_blocking, []
            saved_socks, self._saved_sock_timeouts = self._saved_sock_timeouts, []
        self._restore_endpoints(saved_fds, saved_socks)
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

    @staticmethod
    def _restore_endpoints(
        saved_fds: list[tuple[int, bool]],
        saved_socks: list[tuple[socket.socket, float | None]],
    ) -> None:
        for fd, was_blocking in saved_fds:
            try:
                os.set_blocking(fd, was_blocking)
            except OSError:
                pass
        for sock, timeout in saved_socks:
            try:
                sock.settimeout(timeout)
            except OSError:
                pass

    def _start_loop(
        self,
        handles: tuple[Any, Any],
        readers: tuple[Callable[[], tuple[bytes, Any]], Callable[[], tuple[bytes, Any]]],
        writers: tuple[Callable[[bytes, Any], int], Callable[[bytes, Any], int]],
        *,
        name: str,
        stream: bool,
        resolve_target: Callable[[int, Any], tuple[bool, Any]] | None = None,
    ) -> None:
        with self._lock:
            self._queue.clear()
            self._queued_bytes = [0, 0]
            self._queued_dgrams = [0, 0]
            self._pending_stream = [bytearray(), bytearray()]
            self._pending_dgrams = [deque(), deque()]
            self._eof = [False, False]
            self._write_closed = [False, False]
            self._shutdown_sent = [False, False]
            self._last_due = [0.0, 0.0]
            self._next_send_t = [0.0, 0.0]
            self._readers = readers
            self._handles = handles
            self._stream = stream
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(handles, readers, writers, stream, resolve_target),
            name=name,
            daemon=True,
        )
        self._thread.start()

    @staticmethod
    def _make_reader(endpoint: int | socket.socket) -> Callable[[], tuple[bytes, Any]]:
        if isinstance(endpoint, int):
            return lambda: (os.read(endpoint, _CHUNK), None)
        return lambda: (endpoint.recv(_CHUNK), None)

    @staticmethod
    def _make_writer(endpoint: int | socket.socket) -> Callable[[bytes, Any], int]:
        if isinstance(endpoint, int):
            return lambda data, _target: os.write(endpoint, data)
        return lambda data, _target: endpoint.send(data)

    def _run(
        self,
        handles: tuple[Any, Any],
        readers: tuple[Callable[[], tuple[bytes, Any]], Callable[[], tuple[bytes, Any]]],
        writers: tuple[Callable[[bytes, Any], int], Callable[[bytes, Any], int]],
        stream: bool,
        resolve_target: Callable[[int, Any], tuple[bool, Any]] | None,
    ) -> None:
        index = {handles[0]: 0, handles[1]: 1}
        try:
            while not self._stop.is_set():
                timeout, done = self._flush_due_and_pending(handles, writers, stream)
                if done:
                    return
                rlist, wlist = self._select_sets(handles, stream)
                try:
                    ready_r, ready_w, _ = select.select(rlist, wlist, [], timeout)
                except (OSError, ValueError):
                    return
                for handle in ready_r:
                    src = index[handle]
                    dst = 1 - src
                    self._read_and_accept(src, dst, readers[src], stream, resolve_target)
                if ready_w or ready_r:
                    _, done = self._flush_due_and_pending(handles, writers, stream)
                    if done:
                        return
        finally:
            with self._lock:
                self._readers = None
                self._handles = None
                saved_fds, self._saved_fd_blocking = self._saved_fd_blocking, []
                saved_socks, self._saved_sock_timeouts = self._saved_sock_timeouts, []
            self._restore_endpoints(saved_fds, saved_socks)

    def _select_sets(self, handles: tuple[Any, Any], stream: bool) -> tuple[list[Any], list[Any]]:
        rlist: list[Any] = []
        wlist: list[Any] = []
        with self._lock:
            for src in (0, 1):
                dst = 1 - src
                has_room = (
                    (len(self._pending_stream[dst]) + self._queued_bytes[dst]) < _CHUNK
                    if stream
                    else (len(self._pending_dgrams[dst]) + self._queued_dgrams[dst]) < _MAX_PENDING_DGRAMS
                )
                if not self._eof[src] and (self._cut or has_room):
                    rlist.append(handles[src])
            if not self._cut:
                now = time.monotonic()
                for dst in (0, 1):
                    if self._write_closed[dst]:
                        continue
                    if self._rate_bps is not None and now < self._next_send_t[dst]:
                        continue
                    has_pending = bool(self._pending_stream[dst] if stream else self._pending_dgrams[dst])
                    if has_pending:
                        wlist.append(handles[dst])
        return rlist, wlist

    def _read_and_accept(
        self,
        src: int,
        dst: int,
        reader: Callable[[], tuple[bytes, Any]],
        stream: bool,
        resolve_target: Callable[[int, Any], tuple[bool, Any]] | None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            if self._eof[src]:
                return
            try:
                data, sender = reader()
            except BlockingIOError:
                return
            except OSError:
                if stream:
                    self._eof[src] = True
                return
            if stream and not data:
                self._eof[src] = True
                return
            if self._cut or self._write_closed[dst]:
                return
            if self._drop_rate > 0.0 and (self._drop_rate >= 1.0 or self._rng[src].random() < self._drop_rate):
                return
            target: Any = None
            if resolve_target is not None:
                ok, target = resolve_target(src, sender)
                if not ok:
                    return
            delay_s = self._delay_s
            if delay_s > 0.0 or self._last_due[dst] > now or any(item[2] == dst for item in self._queue):
                # Keep chunks in arrival order per direction even if delay decreases or expires mid-stream.
                due = max(now + delay_s, self._last_due[dst])
                self._last_due[dst] = due
                self._seq += 1
                heapq.heappush(self._queue, (due, self._seq, dst, data, target))
                self._queued_bytes[dst] += len(data)
                self._queued_dgrams[dst] += 1
                return
            if stream:
                self._pending_stream[dst].extend(data)
            else:
                self._pending_dgrams[dst].append((data, target))

    def _flush_due_and_pending(
        self,
        handles: tuple[Any, Any],
        writers: tuple[Callable[[bytes, Any], int], Callable[[bytes, Any], int]],
        stream: bool,
    ) -> tuple[float, bool]:
        now = time.monotonic()
        with self._lock:
            while self._queue and self._queue[0][0] <= now:
                _, _, dst, data, target = heapq.heappop(self._queue)
                self._queued_bytes[dst] -= len(data)
                self._queued_dgrams[dst] -= 1
                if self._cut or self._write_closed[dst]:
                    continue
                if stream:
                    self._pending_stream[dst].extend(data)
                else:
                    self._pending_dgrams[dst].append((data, target))

            if not self._cut:
                for dst in (0, 1):
                    if self._write_closed[dst]:
                        self._pending_stream[dst].clear()
                        self._pending_dgrams[dst].clear()
                        continue
                    if stream:
                        buf = self._pending_stream[dst]
                        while buf:
                            if self._rate_bps is not None and now < self._next_send_t[dst]:
                                break
                            if self._rate_bps is not None:
                                max_bytes = max(1, min(len(buf), int(max(1.0, self._rate_bps * _IDLE_POLL_S))))
                                chunk = bytes(buf[:max_bytes])
                            else:
                                chunk = bytes(buf)
                            try:
                                written = writers[dst](chunk, None)
                            except BlockingIOError:
                                break
                            except OSError:
                                buf.clear()
                                self._write_closed[dst] = True
                                break
                            if written <= 0:
                                buf.clear()
                                self._write_closed[dst] = True
                                break
                            del buf[:written]
                            if self._rate_bps is not None:
                                self._next_send_t[dst] = max(now, self._next_send_t[dst]) + written / self._rate_bps
                                now = time.monotonic()
                    else:
                        q = self._pending_dgrams[dst]
                        while q:
                            if self._rate_bps is not None and now < self._next_send_t[dst]:
                                break
                            data, target = q[0]
                            try:
                                writers[dst](data, target)
                            except BlockingIOError:
                                break
                            except OSError:
                                q.popleft()
                                continue
                            q.popleft()
                            if self._rate_bps is not None:
                                self._next_send_t[dst] = (
                                    max(now, self._next_send_t[dst]) + max(len(data), 1) / self._rate_bps
                                )
                                now = time.monotonic()

            if stream:
                if not self._cut:
                    for src in (0, 1):
                        dst = 1 - src
                        if (
                            self._eof[src]
                            and not self._shutdown_sent[dst]
                            and not self._pending_stream[dst]
                            and not any(item[2] == dst for item in self._queue)
                        ):
                            self._shutdown_sent[dst] = True
                            if isinstance(handles[dst], socket.socket):
                                try:
                                    handles[dst].shutdown(socket.SHUT_WR)
                                except OSError:
                                    pass
                done = (
                    not self._cut
                    and self._eof[0]
                    and self._eof[1]
                    and not self._queue
                    and not self._pending_stream[0]
                    and not self._pending_stream[1]
                )
            else:
                done = False

            timeout = _IDLE_POLL_S
            now_after = time.monotonic()
            if self._queue:
                timeout = max(0.0, min(timeout, self._queue[0][0] - now_after))
            if self._rate_bps is not None and not self._cut:
                for dst in (0, 1):
                    has_pending = bool(self._pending_stream[dst] if stream else self._pending_dgrams[dst])
                    if has_pending and self._next_send_t[dst] > now_after:
                        timeout = max(0.0, min(timeout, self._next_send_t[dst] - now_after))

        return timeout, done


__all__ = ["LinkFaultRelay"]
