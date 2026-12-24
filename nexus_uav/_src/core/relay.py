"""Bidirectional fault-injection relays and proxies for byte streams and datagrams.

A :class:`LinkFaultRelay` copies chunks between two selectable endpoints (file descriptors, connected sockets,
or User Datagram Protocol (UDP) sockets) while supporting thread-safe link cuts, restoration, one-way latency,
rate limiting, and packet drops. :class:`TcpFaultProxy` and :class:`UdpServerFaultProxy` layer live fault
injection over multi-client Transmission Control Protocol (TCP) and UDP server ports.
"""

from __future__ import annotations

import array
import errno
import fcntl
import heapq
import ipaddress
import math
import os
import random
import select
import socket
import termios
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Any

from .locks import bind_unclaimed_udp

_CHUNK = 65536
_IDLE_POLL_S = 0.02
_MAX_PENDING_DGRAMS = 64
_DEFAULT_UDP_MAX_CLIENTS = 64
_MAX_INFLIGHT_CONNECTS = 64
_MIN_RESTORE_DRAIN_BUDGET = 262144
_MIN_DGRAM_BUDGET_STEP = 64
_REVERSE_SEED_MASK = 0x9E3779B97F4A7C15
_TCP_CHILD_SEED_STEP = 0x517CC1B727220A95


def _validate_delay_ms(ms: float) -> float:
    if isinstance(ms, bool) or not isinstance(ms, int | float) or not math.isfinite(ms) or ms < 0:
        raise ValueError(f"delay must be finite and non-negative, got {ms!r}")
    return float(ms)


def _validate_drop_rate(rate: float) -> float:
    if isinstance(rate, bool) or not isinstance(rate, int | float) or not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError(f"drop rate must be in [0.0, 1.0], got {rate!r}")
    return float(rate)


def _validate_rate_kbps(kbps: float | None) -> float | None:
    if kbps is None:
        return None
    if isinstance(kbps, bool) or not isinstance(kbps, int | float) or not math.isfinite(kbps) or kbps <= 0:
        raise ValueError(f"rate_kbps must be positive and finite (or None), got {kbps!r}")
    return float(kbps)


def _set_ipv6_only(sock: socket.socket) -> None:
    """Bind ``AF_INET6`` sockets strictly to IPv6 so ``::`` never collides with IPv4 listeners on the same port."""
    ipv6_v6only = getattr(socket, "IPV6_V6ONLY", None)
    if ipv6_v6only is not None:
        try:
            sock.setsockopt(socket.IPPROTO_IPV6, ipv6_v6only, 1)
        except OSError:
            pass


def _normalize_dial_addr(addr: tuple[str, int]) -> tuple[str, int]:
    """Map wildcard listener hosts (``""``, ``"0.0.0.0"``, ``"::"``) to their loopback dial targets."""
    host, port = addr[0], int(addr[1])
    if host in ("", "0.0.0.0"):
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    return (host, port)


def _ephemeral_bind_host(target: tuple[str, int], family: int) -> str:
    """Return a loopback or wildcard local bind host compatible with ``target`` and ``family``."""
    host = target[0]
    try:
        is_loopback = ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        try:
            resolved = socket.getaddrinfo(host, target[1], family, socket.SOCK_DGRAM)[0][4]
            is_loopback = ipaddress.ip_address(str(resolved[0]).split("%", 1)[0]).is_loopback
        except (OSError, ValueError):
            is_loopback = host == "localhost"
    if family == socket.AF_INET6:
        return "::1" if is_loopback else "::"
    return "127.0.0.1" if is_loopback else "0.0.0.0"


class _SharedRateLimiter:
    """Thread-safe directional pacer shared across one relay or all connections of a proxy."""

    def __init__(self, rate_bps: float | None = None) -> None:
        self._lock = threading.Lock()
        self._rate_bps: float | None = rate_bps
        self._next_send_t: float = 0.0

    @property
    def rate_bps(self) -> float | None:
        with self._lock:
            return self._rate_bps

    @property
    def next_send_t(self) -> float:
        with self._lock:
            return self._next_send_t

    @next_send_t.setter
    def next_send_t(self, value: float) -> None:
        with self._lock:
            self._next_send_t = float(value)

    def set_rate_bps(self, new_bps: float | None) -> None:
        with self._lock:
            if new_bps is None:
                self._rate_bps = None
                self._next_send_t = 0.0
                return
            prev_bps = self._rate_bps
            self._rate_bps = new_bps
            if prev_bps is not None and new_bps > prev_bps:
                self._next_send_t = 0.0

    def reset(self) -> None:
        with self._lock:
            self._next_send_t = 0.0

    def wait_time(self, now: float) -> float:
        """Return seconds until the limiter permits the next send, or ``0.0`` when ready or unlimited."""
        with self._lock:
            if self._rate_bps is None or now >= self._next_send_t:
                return 0.0
            return self._next_send_t - now

    def reserve_stream(self, now: float, available: int) -> tuple[int, float | None]:
        """Reserve up to one pacing slice of bytes for a stream write."""
        with self._lock:
            rate = self._rate_bps
            if rate is None:
                return available, None
            if now < self._next_send_t:
                return 0, rate
            max_bytes = max(1, min(available, int(max(1.0, rate * _IDLE_POLL_S))))
            self._next_send_t = max(now, self._next_send_t) + max_bytes / rate
            return max_bytes, rate

    def reserve_dgram(self, now: float, length: int) -> tuple[bool, float | None]:
        """Reserve pacing budget for one datagram of ``length`` bytes."""
        with self._lock:
            rate = self._rate_bps
            if rate is None:
                return True, None
            if now < self._next_send_t:
                return False, rate
            self._next_send_t = max(now, self._next_send_t) + max(length, 1) / rate
            return True, rate

    def refund(self, unused_bytes: int, reserved_rate_bps: float | None, now: float) -> None:
        """Return unused pacing budget when a write sent fewer bytes than reserved."""
        if unused_bytes <= 0 or reserved_rate_bps is None:
            return
        with self._lock:
            if self._rate_bps == reserved_rate_bps and self._next_send_t > now:
                self._next_send_t = max(now, self._next_send_t - unused_bytes / reserved_rate_bps)


class _SerialLinkBase:
    """Internal marker base for serial-link wrappers that own one :class:`LinkFaultRelay`."""

    relay: LinkFaultRelay


class LinkFaultRelay:
    """Bidirectional byte-stream and datagram relay with live fault injection.

    Supports live :meth:`cut`, :meth:`restore`, :meth:`set_delay_ms`, :meth:`set_drop_rate`, and
    :meth:`set_rate_kbps` from any thread. Passing a fixed ``seed`` gives each direction an independent
    deterministic drop stream: drops are reproducible per datagram on datagram relays and per read chunk on
    byte streams (for the same OS read boundaries).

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
        _rate_limiters: tuple[_SharedRateLimiter, _SharedRateLimiter] | None = None,
    ) -> None:
        if (left is None) != (right is None):
            raise ValueError("left and right endpoints must both be provided or both omitted")
        self.name = name
        self._lock = threading.Lock()
        self._cut = False
        self._delay_s = 0.0
        self._drop_rate = 0.0
        self._owns_limiters = _rate_limiters is None
        self._rate_limiters: tuple[_SharedRateLimiter, _SharedRateLimiter] = (
            _rate_limiters if _rate_limiters is not None else (_SharedRateLimiter(), _SharedRateLimiter())
        )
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
        self._peer_host_updater: Callable[[str | None], None] | None = None
        self.local_addr: tuple[str, int] | None = None
        if left is not None and right is not None:
            self.attach(left, right, name=name)

    def set_peer_host(self, peer_host: str | None) -> None:
        """Update the allowed peer IP or host on a UDP push relay.

        If an existing pinned peer sender doesn't match the new ``peer_host``, the pin clears so only
        datagrams from the updated host can establish the return address.

        Args:
            peer_host: Allowed peer IP or host, or ``None`` / wildcard (``""``, ``"0.0.0.0"``, ``"::"``)
                to accept any host until the first valid peer sender pins the return address.

        Raises:
            RuntimeError: This relay wasn't created with :meth:`udp_push`.
            ValueError: ``peer_host`` uses an IP address family incompatible with this relay's bound socket.
        """
        updater = self._peer_host_updater
        if updater is None:
            raise RuntimeError("set_peer_host() is only supported on relays created with LinkFaultRelay.udp_push()")
        updater(peer_host)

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

        Raises:
            ValueError: ``peer_port`` is out of range, or ``peer_host`` uses an IP address family incompatible with
                ``bind``.
        """
        relay = cls(seed=seed, name=name)
        remote_addr = _normalize_dial_addr(remote)
        left_family = socket.AF_INET6 if ":" in bind[0] else socket.AF_INET
        right_family = socket.AF_INET6 if ":" in remote_addr[0] else socket.AF_INET
        left: socket.socket | None = None
        right: socket.socket | None = None
        try:
            if bind[1] == 0:
                left = bind_unclaimed_udp(bind[0])
            else:
                left = socket.socket(left_family, socket.SOCK_DGRAM)
                if left_family == socket.AF_INET6:
                    _set_ipv6_only(left)
                left.bind(bind)
            right = bind_unclaimed_udp(_ephemeral_bind_host(remote_addr, right_family))
            right.connect(remote_addr)
            left.setblocking(False)
            right.setblocking(False)
            relay._owned_sockets = [left, right]
            relay.local_addr = left.getsockname()[:2]
            client_addr: list[Any] = [None]
            left_sock, right_sock = left, right

            def read_left() -> tuple[bytes, Any]:
                data, addr = left_sock.recvfrom(_CHUNK)
                return data, addr

            def read_right() -> tuple[bytes, Any]:
                return right_sock.recv(_CHUNK), None

            def write_left(data: bytes, target: Any) -> int:
                if target is None:
                    return len(data)
                return left_sock.sendto(data, target)

            def write_right(data: bytes, _target: Any) -> int:
                return right_sock.send(data)

            def resolve_target(src: int, _sender: Any) -> tuple[bool, Any]:
                if src == 0:
                    return True, None
                if client_addr[0] is None:
                    return False, None
                return True, client_addr[0]

            def commit_sender(src: int, sender: Any) -> None:
                if src == 0:
                    client_addr[0] = sender

            relay._start_loop(
                (left_sock, right_sock),
                (read_left, read_right),
                (write_left, write_right),
                name=name,
                stream=False,
                resolve_target=resolve_target,
                commit_sender=commit_sender,
            )
        except BaseException:
            relay._owned_sockets = []
            for sock in (left, right):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            raise
        return relay

    @classmethod
    def udp_push(
        cls,
        bind: tuple[str, int],
        client_addr: tuple[str, int],
        *,
        peer_host: str | None = None,
        peer_port: int | None = None,
        seed: int | None = None,
        name: str = "udp-push-fault-relay",
    ) -> LinkFaultRelay:
        """Create and start a UDP push fault relay forwarding peer-pushed datagrams to ``client_addr``.

        Socket A binds ``bind`` (exposed on :attr:`local_addr`), receives peer-pushed datagrams, and pins the
        peer's sender address. When you pass ``peer_port``, only datagrams from ``(peer_host, peer_port)`` pass.
        When ``peer_port`` is ``None``, datagrams must arrive from ``peer_host`` (unless wildcard) and the first
        valid peer sender pins the return address so later unrelated senders can't redirect client replies.
        Socket B binds an ephemeral local port (loopback for loopback clients, wildcard otherwise), forwards peer
        datagrams to ``client_addr``, and forwards replies from ``client_addr`` back to the pinned peer sender.

        Args:
            bind: Local ``(host, port)`` where the peer pushes datagrams.
            client_addr: Client ``(host, port)`` receiving forwarded peer datagrams.
            peer_host: Optional peer IP or host allowed to push to ``bind``; defaults to ``bind[0]``. Wildcards
                (``""``, ``"0.0.0.0"``, ``"::"``) allow any IP on the first datagram before pinning.
            peer_port: Optional exact peer source port. When set, the relay accepts only datagrams from this port.
            seed: Optional random seed for deterministic per-direction drops under :meth:`set_drop_rate`.
            name: Relay thread name.

        Returns:
            A running :class:`LinkFaultRelay` owning both UDP sockets.

        Raises:
            ValueError: ``peer_port`` is out of range, or ``peer_host`` uses an IP address family incompatible with
                ``bind``.
        """
        if peer_port is not None and (
            isinstance(peer_port, bool) or not isinstance(peer_port, int) or not 1 <= peer_port <= 65535
        ):
            raise ValueError(f"peer_port must be an integer in 1..65535, got {peer_port!r}")
        relay = cls(seed=seed, name=name)
        norm_client = _normalize_dial_addr(client_addr)
        left_family = socket.AF_INET6 if ":" in bind[0] else socket.AF_INET
        right_family = socket.AF_INET6 if ":" in norm_client[0] else socket.AF_INET
        resolved_client = socket.getaddrinfo(norm_client[0], norm_client[1], right_family, socket.SOCK_DGRAM)[0][4]
        target_client: tuple[str, int] = (str(resolved_client[0]), int(resolved_client[1]))
        target_scope: int | None = int(resolved_client[3]) if len(resolved_client) >= 4 else None
        is_loopback = ipaddress.ip_address(target_client[0].split("%", 1)[0]).is_loopback
        if right_family == socket.AF_INET6:
            right_bind_host = "::1" if is_loopback else "::"
        else:
            right_bind_host = "127.0.0.1" if is_loopback else "0.0.0.0"

        effective_peer_host = bind[0] if peer_host is None else peer_host

        def _resolve_peer_filter(host: str | None) -> tuple[str | None, int | None, Any]:
            if host is None or host in ("", "0.0.0.0", "::"):
                return None, None, None
            try:
                parsed = ipaddress.ip_address(host.split("%", 1)[0])
            except ValueError:
                parsed = None
            if parsed is not None:
                if left_family == socket.AF_INET6:
                    if isinstance(parsed, ipaddress.IPv4Address) or parsed.ipv4_mapped is not None:
                        raise ValueError(
                            f"peer_host {host!r} is an IPv4 address and cannot match IPv6-only bind {bind[0]!r}"
                        )
                elif isinstance(parsed, ipaddress.IPv6Address):
                    raise ValueError(f"peer_host {host!r} is an IPv6 address and cannot match IPv4 bind {bind[0]!r}")
            resolved_peer = socket.getaddrinfo(host, peer_port or 0, left_family, socket.SOCK_DGRAM)[0][4]
            ip_str = str(resolved_peer[0])
            scope = int(resolved_peer[3]) if len(resolved_peer) >= 4 else None
            initial = resolved_peer if peer_port is not None else None
            return ip_str, scope, initial

        expected_peer_ip, expected_peer_scope, initial_peer_addr = _resolve_peer_filter(effective_peer_host)

        left: socket.socket | None = None
        right: socket.socket | None = None
        try:
            if bind[1] == 0:
                left = bind_unclaimed_udp(bind[0])
            else:
                left = socket.socket(left_family, socket.SOCK_DGRAM)
                if left_family == socket.AF_INET6:
                    _set_ipv6_only(left)
                left.bind(bind)
            right = bind_unclaimed_udp(right_bind_host)
            left.setblocking(False)
            right.setblocking(False)
            relay._owned_sockets = [left, right]
            relay.local_addr = left.getsockname()[:2]
            peer_filter: list[Any] = [expected_peer_ip, expected_peer_scope]
            peer_addr: list[Any] = [initial_peer_addr]
            left_sock, right_sock = left, right

            def _update_peer_host(new_host: str | None) -> None:
                new_ip, new_scope, new_initial = _resolve_peer_filter(new_host)
                with relay._lock:
                    peer_filter[0] = new_ip
                    peer_filter[1] = new_scope
                    if new_initial is not None:
                        peer_addr[0] = new_initial
                    elif new_ip is not None and peer_addr[0] is not None:
                        pinned = peer_addr[0]
                        pinned_scope = int(pinned[3]) if len(pinned) >= 4 else None
                        if str(pinned[0]) != new_ip or (
                            new_scope is not None and pinned_scope is not None and pinned_scope != new_scope
                        ):
                            peer_addr[0] = None

            relay._peer_host_updater = _update_peer_host

            def read_left() -> tuple[bytes, Any]:
                return left_sock.recvfrom(_CHUNK)

            def read_right() -> tuple[bytes, Any]:
                return right_sock.recvfrom(_CHUNK)

            def write_left(data: bytes, target: Any) -> int:
                if target is None:
                    return len(data)
                return left_sock.sendto(data, target)

            def write_right(data: bytes, target: Any) -> int:
                if target is None:
                    return len(data)
                return right_sock.sendto(data, target)

            def resolve_target(src: int, sender: Any) -> tuple[bool, Any]:
                if src == 0:
                    sender_ip, sender_port = str(sender[0]), int(sender[1])
                    sender_scope = int(sender[3]) if len(sender) >= 4 else None
                    exp_ip, exp_scope = peer_filter[0], peer_filter[1]
                    if exp_ip is not None and sender_ip != exp_ip:
                        return False, None
                    if exp_scope is not None and sender_scope is not None and sender_scope != exp_scope:
                        return False, None
                    if peer_port is not None and sender_port != peer_port:
                        return False, None
                    pinned = peer_addr[0]
                    if pinned is not None:
                        pinned_scope = int(pinned[3]) if len(pinned) >= 4 else None
                        if (sender_ip, sender_port) != (str(pinned[0]), int(pinned[1])) or (
                            pinned_scope is not None and sender_scope is not None and sender_scope != pinned_scope
                        ):
                            return False, None
                    return True, resolved_client
                if sender[:2] != target_client:
                    return False, None
                if target_scope is not None and len(sender) >= 4 and int(sender[3]) != target_scope:
                    return False, None
                if peer_addr[0] is None:
                    return False, None
                return True, peer_addr[0]

            def commit_sender(src: int, sender: Any) -> None:
                if src == 0 and peer_addr[0] is None:
                    peer_addr[0] = sender

            relay._start_loop(
                (left_sock, right_sock),
                (read_left, read_right),
                (write_left, write_right),
                name=name,
                stream=False,
                resolve_target=resolve_target,
                commit_sender=commit_sender,
            )
        except BaseException:
            relay._owned_sockets = []
            for sock in (left, right):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            raise
        return relay

    @classmethod
    def udp_server(
        cls,
        remote: tuple[str, int],
        *,
        bind: tuple[str, int] = ("127.0.0.1", 0),
        max_clients: int = _DEFAULT_UDP_MAX_CLIENTS,
        seed: int | None = None,
        name: str = "udp-server-fault-proxy",
    ) -> UdpServerFaultProxy:
        """Create and start a multi-client UDP server fault proxy with one upstream socket per client.

        Args:
            remote: Upstream ``(host, port)`` UDP server address.
            bind: Local ``(host, port)`` listening address; port ``0`` picks an ephemeral port.
            max_clients: Limit on concurrent client associations kept before evicting the least recently used.
            seed: Optional random seed for deterministic per-direction drops under :meth:`set_drop_rate`.
            name: Proxy worker thread name.

        Returns:
            A running :class:`UdpServerFaultProxy` exposing :attr:`UdpServerFaultProxy.local_addr`.
        """
        return UdpServerFaultProxy(remote, bind=bind, max_clients=max_clients, seed=seed, name=name)

    @classmethod
    def tcp_proxy(
        cls,
        remote: tuple[str, int],
        *,
        bind: tuple[str, int] = ("127.0.0.1", 0),
        seed: int | None = None,
        name: str = "tcp-fault-proxy",
    ) -> TcpFaultProxy:
        """Create and start a multi-client TCP fault-injection proxy forwarding to ``remote``.

        Args:
            remote: Upstream ``(host, port)`` server address (``"0.0.0.0"`` and ``""`` map to ``"127.0.0.1"``;
                ``"::"`` maps to ``"::1"``).
            bind: Local ``(host, port)`` listening address; port ``0`` picks an ephemeral port.
            seed: Optional random seed derived per accepted connection.
            name: Proxy acceptor thread name.

        Returns:
            A running :class:`TcpFaultProxy` exposing :attr:`TcpFaultProxy.local_addr`.
        """
        return TcpFaultProxy(remote, bind=bind, seed=seed, name=name)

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
            self._saved_fd_blocking = saved_fds
            self._saved_sock_timeouts = saved_socks
            readers = (self._make_reader(left), self._make_reader(right))
            writers = (self._make_writer(left), self._make_writer(right))
            self._start_loop((left, right), readers, writers, name=name or self.name, stream=not left_dgram)
        except BaseException:
            with self._lock:
                self._readers = None
                self._handles = None
                self._saved_fd_blocking = []
                self._saved_sock_timeouts = []
            self._restore_endpoints(saved_fds, saved_socks)
            raise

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
            if self._owns_limiters:
                self._rate_limiters[0].reset()
                self._rate_limiters[1].reset()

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
        checked = _validate_delay_ms(ms)
        with self._lock:
            self._delay_s = checked / 1000.0

    def set_drop_rate(self, rate: float) -> None:
        """Set the probability of dropping each forwarded datagram or stream read chunk.

        Each direction draws from its own deterministic seeded stream. Reproducibility applies per datagram on
        datagram relays and per read chunk on byte streams (where read boundaries follow OS framing).

        Args:
            rate: Finite drop probability in ``[0.0, 1.0]``.

        Raises:
            ValueError: ``rate`` is outside ``[0.0, 1.0]``, boolean, non-numeric, or non-finite.
        """
        checked = _validate_drop_rate(rate)
        with self._lock:
            self._drop_rate = checked

    def set_rate_kbps(self, kbps: float | None) -> None:
        """Limit throughput in each direction to ``kbps`` kilobits per second, or ``None`` for unlimited.

        Args:
            kbps: Positive finite rate in kilobits per second, or ``None`` to clear rate limiting.

        Raises:
            ValueError: ``kbps`` is non-positive, boolean, non-numeric, or non-finite.
        """
        checked = _validate_rate_kbps(kbps)
        new_bps = None if checked is None else checked * 1000.0 / 8.0
        with self._lock:
            self._rate_limiters[0].set_rate_bps(new_bps)
            self._rate_limiters[1].set_rate_bps(new_bps)

    @property
    def _next_send_t(self) -> list[float]:
        return [self._rate_limiters[0].next_send_t, self._rate_limiters[1].next_send_t]

    @_next_send_t.setter
    def _next_send_t(self, values: list[float]) -> None:
        self._rate_limiters[0].next_send_t = values[0]
        self._rate_limiters[1].next_send_t = values[1]

    @property
    def rate_kbps(self) -> float | None:
        """Current per-direction rate limit in kilobits per second, or ``None`` when unlimited."""
        rate_bps = self._rate_limiters[0].rate_bps
        return None if rate_bps is None else rate_bps * 8.0 / 1000.0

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
        commit_sender: Callable[[int, Any], None] | None = None,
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
            if self._owns_limiters:
                self._rate_limiters[0].reset()
                self._rate_limiters[1].reset()
            self._readers = readers
            self._handles = handles
            self._stream = stream
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(handles, readers, writers, stream, resolve_target, commit_sender),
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
        commit_sender: Callable[[int, Any], None] | None,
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
                    self._read_and_accept(src, dst, readers[src], stream, resolve_target, commit_sender)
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
                    if self._rate_limiters[dst].wait_time(now) > 0.0:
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
        commit_sender: Callable[[int, Any], None] | None,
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
            target: Any = None
            if resolve_target is not None:
                ok, target = resolve_target(src, sender)
                if not ok:
                    return
            if self._drop_rate > 0.0 and (self._drop_rate >= 1.0 or self._rng[src].random() < self._drop_rate):
                return
            if commit_sender is not None:
                commit_sender(src, sender)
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
                    limiter = self._rate_limiters[dst]
                    if stream:
                        buf = self._pending_stream[dst]
                        while buf:
                            max_bytes, reserved_rate = limiter.reserve_stream(now, len(buf))
                            if max_bytes <= 0:
                                break
                            chunk = bytes(buf[:max_bytes])
                            try:
                                written = writers[dst](chunk, None)
                            except BlockingIOError:
                                limiter.refund(max_bytes, reserved_rate, now)
                                break
                            except OSError:
                                limiter.refund(max_bytes, reserved_rate, now)
                                buf.clear()
                                self._write_closed[dst] = True
                                break
                            if written <= 0:
                                limiter.refund(max_bytes, reserved_rate, now)
                                buf.clear()
                                self._write_closed[dst] = True
                                break
                            del buf[:written]
                            if reserved_rate is not None:
                                if written < max_bytes:
                                    limiter.refund(max_bytes - written, reserved_rate, now)
                                now = time.monotonic()
                    else:
                        q = self._pending_dgrams[dst]
                        while q:
                            data, target = q[0]
                            dgram_len = max(len(data), 1)
                            ok, reserved_rate = limiter.reserve_dgram(now, dgram_len)
                            if not ok:
                                break
                            try:
                                writers[dst](data, target)
                            except BlockingIOError:
                                limiter.refund(dgram_len, reserved_rate, now)
                                break
                            except OSError:
                                limiter.refund(dgram_len, reserved_rate, now)
                                q.popleft()
                                continue
                            q.popleft()
                            if reserved_rate is not None:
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
                endpoints_done = (
                    (self._eof[0] and self._eof[1])
                    or (self._eof[0] and self._write_closed[0])
                    or (self._eof[1] and self._write_closed[1])
                )
                done = (
                    not self._cut
                    and endpoints_done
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
            if not self._cut:
                for dst in (0, 1):
                    has_pending = bool(self._pending_stream[dst] if stream else self._pending_dgrams[dst])
                    if has_pending:
                        wait_s = self._rate_limiters[dst].wait_time(now_after)
                        if wait_s > 0.0:
                            timeout = max(0.0, min(timeout, wait_s))

        return timeout, done


class UdpServerFaultProxy:
    """Multi-client UDP server fault proxy mapping each client address to its own upstream UDP socket.

    Listens on ``bind`` (exposed on :attr:`local_addr`), opens a connected upstream UDP socket per client address
    (bounded by ``max_clients`` with least recently used eviction), and routes replies from each upstream socket
    strictly back to its owning client so concurrent clients never receive each other's responses.

    Args:
        remote: Upstream ``(host, port)`` server address (``"0.0.0.0"`` and ``""`` map to ``"127.0.0.1"``;
            ``"::"`` maps to ``"::1"``).
        bind: Local ``(host, port)`` listening address; port ``0`` picks an ephemeral port.
        max_clients: Limit on concurrent client associations kept before evicting the least recently used.
        seed: Optional random seed for deterministic per-direction drops under :meth:`set_drop_rate`.
        name: Proxy worker thread name.
    """

    def __init__(
        self,
        remote: tuple[str, int],
        *,
        bind: tuple[str, int] = ("127.0.0.1", 0),
        max_clients: int = _DEFAULT_UDP_MAX_CLIENTS,
        seed: int | None = None,
        name: str = "udp-server-fault-proxy",
    ) -> None:
        if isinstance(max_clients, bool) or not isinstance(max_clients, int) or max_clients < 1:
            raise ValueError(f"max_clients must be a positive integer, got {max_clients!r}")
        self.name = name
        self._remote = _normalize_dial_addr(remote)
        self._max_clients = max_clients
        self._left_family = socket.AF_INET6 if ":" in bind[0] else socket.AF_INET
        self._right_family = socket.AF_INET6 if ":" in self._remote[0] else socket.AF_INET
        self._right_bind_host = _ephemeral_bind_host(self._remote, self._right_family)
        self._lock = threading.Lock()
        self._cut = False
        self._delay_s = 0.0
        self._drop_rate = 0.0
        self._rate_limiters: tuple[_SharedRateLimiter, _SharedRateLimiter] = (
            _SharedRateLimiter(),
            _SharedRateLimiter(),
        )
        reverse_seed = None if seed is None else seed ^ _REVERSE_SEED_MASK
        self._rng: tuple[random.Random, random.Random] = (random.Random(seed), random.Random(reverse_seed))
        self._queue: list[tuple[float, int, int, bytes, Any]] = []
        self._queued_dgrams = [0, 0]
        self._pending: list[deque[tuple[bytes, Any]]] = [deque(), deque()]
        self._last_due = [0.0, 0.0]
        self._seq = 0
        self._clients: OrderedDict[Any, socket.socket] = OrderedDict()
        self._sock_to_client: dict[socket.socket, Any] = {}
        self._stop = threading.Event()
        self._left: socket.socket | None = None

        left: socket.socket | None = None
        try:
            if bind[1] == 0:
                left = bind_unclaimed_udp(bind[0])
            else:
                left = socket.socket(self._left_family, socket.SOCK_DGRAM)
                if self._left_family == socket.AF_INET6:
                    _set_ipv6_only(left)
                left.bind(bind)
            left.setblocking(False)
            self._left = left
            self.local_addr: tuple[str, int] = left.getsockname()[:2]
            self._thread = threading.Thread(target=self._run, name=name, daemon=True)
            self._thread.start()
        except BaseException:
            self._left = None
            if left is not None:
                left.close()
            raise

    def cut(self) -> None:
        """Block traffic in both directions and discard queued and pending datagrams atomically."""
        with self._lock:
            self._cut = True
            self._queue.clear()
            self._queued_dgrams = [0, 0]
            self._pending[0].clear()
            self._pending[1].clear()
            self._last_due = [0.0, 0.0]
            self._rate_limiters[0].reset()
            self._rate_limiters[1].reset()

    def restore(self) -> None:
        """Drain cut-period input (bounded) from the listener and active upstream sockets and resume forwarding."""
        with self._lock:
            if self._cut:
                sockets: list[socket.socket] = []
                if self._left is not None:
                    sockets.append(self._left)
                sockets.extend(self._clients.values())
                for sock in sockets:
                    budget = _MIN_RESTORE_DRAIN_BUDGET
                    try:
                        budget = max(budget, int(sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)))
                    except OSError:
                        pass
                    drained = 0
                    while drained < budget and not self._stop.is_set():
                        try:
                            data, _ = sock.recvfrom(_CHUNK)
                        except BlockingIOError:
                            break
                        except OSError:
                            break
                        drained += max(len(data), _MIN_DGRAM_BUDGET_STEP)
            self._cut = False

    def set_delay_ms(self, ms: float) -> None:
        """Set one-way propagation delay in milliseconds."""
        checked = _validate_delay_ms(ms)
        with self._lock:
            self._delay_s = checked / 1000.0

    def set_drop_rate(self, rate: float) -> None:
        """Set the probability of dropping each forwarded datagram."""
        checked = _validate_drop_rate(rate)
        with self._lock:
            self._drop_rate = checked

    def set_rate_kbps(self, kbps: float | None) -> None:
        """Limit total throughput in each direction to ``kbps`` kilobits per second, or ``None`` for unlimited."""
        checked = _validate_rate_kbps(kbps)
        new_bps = None if checked is None else checked * 1000.0 / 8.0
        with self._lock:
            self._rate_limiters[0].set_rate_bps(new_bps)
            self._rate_limiters[1].set_rate_bps(new_bps)

    @property
    def is_stream(self) -> bool:
        """UDP server proxies forward datagrams, not byte streams."""
        return False

    @property
    def is_cut(self) -> bool:
        """True while :meth:`cut` blocks traffic on this proxy."""
        with self._lock:
            return self._cut

    @property
    def delay_ms(self) -> float:
        """Current one-way propagation delay in milliseconds."""
        with self._lock:
            return self._delay_s * 1000.0

    @property
    def drop_rate(self) -> float:
        """Current datagram drop probability."""
        with self._lock:
            return self._drop_rate

    @property
    def rate_kbps(self) -> float | None:
        """Current per-direction rate limit in kilobits per second, or ``None`` when unlimited."""
        rate_bps = self._rate_limiters[0].rate_bps
        return None if rate_bps is None else rate_bps * 8.0 / 1000.0

    def alive(self) -> bool:
        """Return whether the proxy worker thread is running."""
        return self._thread.is_alive()

    def stop(self) -> None:
        """Stop the worker thread and close the listener and all per-client upstream sockets. Idempotent."""
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        with self._lock:
            left, self._left = self._left, None
            socks = list(self._clients.values())
            self._clients.clear()
            self._sock_to_client.clear()
        for sock in ([left] if left is not None else []) + socks:
            try:
                sock.close()
            except OSError:
                pass

    def __enter__(self) -> UdpServerFaultProxy:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _get_or_create_upstream(self, client_addr: Any) -> socket.socket | None:
        sock = self._clients.get(client_addr)
        if sock is not None:
            self._clients.move_to_end(client_addr)
            return sock
        new_sock: socket.socket | None = None
        try:
            new_sock = bind_unclaimed_udp(self._right_bind_host)
            new_sock.connect(self._remote)
            new_sock.setblocking(False)
        except OSError:
            if new_sock is not None:
                try:
                    new_sock.close()
                except OSError:
                    pass
            return None
        self._clients[client_addr] = new_sock
        self._sock_to_client[new_sock] = client_addr
        while len(self._clients) > self._max_clients:
            _old_client, old_sock = self._clients.popitem(last=False)
            self._sock_to_client.pop(old_sock, None)
            try:
                old_sock.close()
            except OSError:
                pass
        return new_sock

    def _enqueue(self, now: float, dst: int, data: bytes, target: Any) -> None:
        delay_s = self._delay_s
        if delay_s > 0.0 or self._last_due[dst] > now or any(item[2] == dst for item in self._queue):
            due = max(now + delay_s, self._last_due[dst])
            self._last_due[dst] = due
            self._seq += 1
            heapq.heappush(self._queue, (due, self._seq, dst, data, target))
            self._queued_dgrams[dst] += 1
            return
        self._pending[dst].append((data, target))

    def _select_sets(self) -> tuple[list[socket.socket], list[socket.socket]]:
        rlist: list[socket.socket] = []
        wlist: list[socket.socket] = []
        with self._lock:
            left = self._left
            if left is None:
                return rlist, wlist
            can_read_client = self._cut or (len(self._pending[1]) + self._queued_dgrams[1]) < _MAX_PENDING_DGRAMS
            if can_read_client:
                rlist.append(left)
            can_read_upstream = self._cut or (len(self._pending[0]) + self._queued_dgrams[0]) < _MAX_PENDING_DGRAMS
            if can_read_upstream:
                rlist.extend(self._clients.values())
            if not self._cut:
                now = time.monotonic()
                if self._pending[0] and self._rate_limiters[0].wait_time(now) <= 0.0:
                    wlist.append(left)
                if self._pending[1] and self._rate_limiters[1].wait_time(now) <= 0.0:
                    head_sock = self._pending[1][0][1]
                    if head_sock in self._sock_to_client:
                        wlist.append(head_sock)
        return rlist, wlist

    def _read_from_client(self) -> None:
        now = time.monotonic()
        with self._lock:
            left = self._left
            if left is None:
                return
            try:
                data, client_addr = left.recvfrom(_CHUNK)
            except (BlockingIOError, OSError):
                return
            if self._cut:
                return
            if self._drop_rate > 0.0 and (self._drop_rate >= 1.0 or self._rng[0].random() < self._drop_rate):
                return
            upstream = self._get_or_create_upstream(client_addr)
            if upstream is None:
                return
            self._enqueue(now, 1, data, upstream)

    def _read_from_upstream(self, upstream: socket.socket) -> None:
        now = time.monotonic()
        with self._lock:
            client_addr = self._sock_to_client.get(upstream)
            if client_addr is None:
                return
            try:
                data = upstream.recv(_CHUNK)
            except (BlockingIOError, OSError):
                return
            if client_addr in self._clients:
                self._clients.move_to_end(client_addr)
            if self._cut:
                return
            if self._drop_rate > 0.0 and (self._drop_rate >= 1.0 or self._rng[1].random() < self._drop_rate):
                return
            self._enqueue(now, 0, data, client_addr)

    def _flush_due_and_pending(self) -> float:
        now = time.monotonic()
        with self._lock:
            left = self._left
            if left is None:
                return _IDLE_POLL_S
            while self._queue and self._queue[0][0] <= now:
                _, _, dst, data, target = heapq.heappop(self._queue)
                self._queued_dgrams[dst] -= 1
                if self._cut:
                    continue
                self._pending[dst].append((data, target))

            if not self._cut:
                # dst 0: upstream -> client via left.sendto
                q0 = self._pending[0]
                lim0 = self._rate_limiters[0]
                while q0:
                    data, client_addr = q0[0]
                    dgram_len = max(len(data), 1)
                    ok, reserved_rate = lim0.reserve_dgram(now, dgram_len)
                    if not ok:
                        break
                    try:
                        left.sendto(data, client_addr)
                    except BlockingIOError:
                        lim0.refund(dgram_len, reserved_rate, now)
                        break
                    except OSError:
                        lim0.refund(dgram_len, reserved_rate, now)
                        q0.popleft()
                        continue
                    q0.popleft()
                    if reserved_rate is not None:
                        now = time.monotonic()

                # dst 1: client -> upstream via per-client upstream.send
                q1 = self._pending[1]
                lim1 = self._rate_limiters[1]
                while q1:
                    data, upstream = q1[0]
                    if upstream not in self._sock_to_client:
                        q1.popleft()
                        continue
                    dgram_len = max(len(data), 1)
                    ok, reserved_rate = lim1.reserve_dgram(now, dgram_len)
                    if not ok:
                        break
                    try:
                        upstream.send(data)
                    except BlockingIOError:
                        lim1.refund(dgram_len, reserved_rate, now)
                        break
                    except OSError:
                        lim1.refund(dgram_len, reserved_rate, now)
                        q1.popleft()
                        continue
                    q1.popleft()
                    if reserved_rate is not None:
                        now = time.monotonic()

            timeout = _IDLE_POLL_S
            now_after = time.monotonic()
            if self._queue:
                timeout = max(0.0, min(timeout, self._queue[0][0] - now_after))
            if not self._cut:
                for dst in (0, 1):
                    if self._pending[dst]:
                        wait_s = self._rate_limiters[dst].wait_time(now_after)
                        if wait_s > 0.0:
                            timeout = max(0.0, min(timeout, wait_s))
        return timeout

    def _run(self) -> None:
        while not self._stop.is_set():
            timeout = self._flush_due_and_pending()
            if self._left is None:
                return
            rlist, wlist = self._select_sets()
            try:
                ready_r, ready_w, _ = select.select(rlist, wlist, [], timeout)
            except (OSError, ValueError):
                return
            for sock in ready_r:
                if sock is self._left:
                    self._read_from_client()
                else:
                    self._read_from_upstream(sock)
            if ready_w or ready_r:
                self._flush_due_and_pending()


class TcpFaultProxy:
    """Multi-client TCP fault-injection proxy backed by one :class:`LinkFaultRelay` per connection.

    Listens on ``bind`` (exposed on :attr:`local_addr`), accepts incoming client connections, dials
    ``remote``, and attaches a child :class:`LinkFaultRelay` that tracks live :meth:`cut`, :meth:`restore`,
    :meth:`set_delay_ms`, :meth:`set_drop_rate`, and :meth:`set_rate_kbps` updates. While cut, existing
    connections drop traffic immediately and new client connections close cleanly without dialing upstream.

    Args:
        remote: Upstream ``(host, port)`` server address (``"0.0.0.0"`` and ``""`` map to ``"127.0.0.1"``;
            ``"::"`` maps to ``"::1"``).
        bind: Local ``(host, port)`` listening address; port ``0`` picks an ephemeral port.
        seed: Optional random seed derived per accepted connection.
        name: Proxy acceptor thread name.
    """

    def __init__(
        self,
        remote: tuple[str, int],
        *,
        bind: tuple[str, int] = ("127.0.0.1", 0),
        seed: int | None = None,
        name: str = "tcp-fault-proxy",
    ) -> None:
        self.name = name
        self._remote = _normalize_dial_addr(remote)
        self._seed = seed
        self._lock = threading.Lock()
        self._cut = False
        self._cut_epoch = 0
        self._delay_ms = 0.0
        self._drop_rate = 0.0
        self._rate_kbps: float | None = None
        self._rate_limiters: tuple[_SharedRateLimiter, _SharedRateLimiter] = (
            _SharedRateLimiter(),
            _SharedRateLimiter(),
        )
        self._children: list[tuple[LinkFaultRelay, socket.socket, socket.socket]] = []
        self._pending_clients: dict[int, socket.socket] = {}
        self._connect_threads: set[threading.Thread] = set()
        self._conn_seq = 0
        self._stop = threading.Event()
        self._server: socket.socket | None = None

        family = socket.AF_INET6 if ":" in bind[0] else socket.AF_INET
        server = socket.socket(family, socket.SOCK_STREAM)
        try:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                _set_ipv6_only(server)
            server.bind(bind)
            server.listen(64)
            server.setblocking(False)
            self._server = server
            self.local_addr: tuple[str, int] = server.getsockname()[:2]
            self._thread = threading.Thread(target=self._accept_loop, name=name, daemon=True)
            self._thread.start()
        except BaseException:
            self._server = None
            server.close()
            raise

    def _drain_backlog_locked(self) -> list[socket.socket]:
        rejected: list[socket.socket] = []
        server = self._server
        if server is not None:
            while True:
                try:
                    client_sock, _ = server.accept()
                except (BlockingIOError, OSError):
                    break
                rejected.append(client_sock)
        return rejected

    def cut(self) -> None:
        """Drop traffic on active connections immediately and reject queued, connecting, and new clients until restored."""
        rejected: list[socket.socket] = []
        with self._lock:
            self._cut = True
            self._cut_epoch += 1
            self._rate_limiters[0].reset()
            self._rate_limiters[1].reset()
            for child, _, _ in self._children:
                child.cut()
            rejected.extend(self._pending_clients.values())
            self._pending_clients.clear()
            rejected.extend(self._drain_backlog_locked())
        for sock in rejected:
            try:
                sock.close()
            except OSError:
                pass

    def restore(self) -> None:
        """Discard queued cut-period connections, resume active connections, and allow new connections."""
        rejected: list[socket.socket] = []
        with self._lock:
            if self._cut:
                rejected.extend(self._drain_backlog_locked())
            self._cut = False
            for child, _, _ in self._children:
                child.restore()
        for sock in rejected:
            try:
                sock.close()
            except OSError:
                pass

    def set_delay_ms(self, ms: float) -> None:
        """Set one-way propagation delay in milliseconds for active and future connections."""
        checked = _validate_delay_ms(ms)
        with self._lock:
            self._delay_ms = checked
            for child, _, _ in self._children:
                child.set_delay_ms(checked)

    def set_drop_rate(self, rate: float) -> None:
        """Set the stream-chunk drop probability for active and future connections."""
        checked = _validate_drop_rate(rate)
        with self._lock:
            self._drop_rate = checked
            for child, _, _ in self._children:
                child.set_drop_rate(checked)

    def set_rate_kbps(self, kbps: float | None) -> None:
        """Limit total per-direction throughput in kilobits per second across active and future connections."""
        checked = _validate_rate_kbps(kbps)
        new_bps = None if checked is None else checked * 1000.0 / 8.0
        with self._lock:
            self._rate_kbps = checked
            self._rate_limiters[0].set_rate_bps(new_bps)
            self._rate_limiters[1].set_rate_bps(new_bps)

    @property
    def is_stream(self) -> bool:
        """TCP proxies are byte streams."""
        return True

    @property
    def is_cut(self) -> bool:
        """True while :meth:`cut` blocks traffic on this proxy."""
        with self._lock:
            return self._cut

    @property
    def delay_ms(self) -> float:
        """Current one-way propagation delay in milliseconds."""
        with self._lock:
            return self._delay_ms

    @property
    def drop_rate(self) -> float:
        """Current stream-chunk drop probability."""
        with self._lock:
            return self._drop_rate

    @property
    def rate_kbps(self) -> float | None:
        """Current per-direction rate limit in kilobits per second, or ``None`` when unlimited."""
        with self._lock:
            return self._rate_kbps

    def alive(self) -> bool:
        """Return whether the proxy acceptor thread is running."""
        return self._thread.is_alive()

    def stop(self) -> None:
        """Stop the acceptor thread, close the listening socket, and stop all child connection relays. Idempotent."""
        self._stop.set()
        with self._lock:
            self._cut_epoch += 1
            pending = list(self._pending_clients.values())
            self._pending_clients.clear()
        for sock in pending:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        server, self._server = self._server, None
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        with self._lock:
            workers = list(self._connect_threads)
        deadline = time.monotonic() + 2.5
        current = threading.current_thread()
        for worker in workers:
            if worker.is_alive() and worker is not current:
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._lock:
            children, self._children = self._children, []
        for child, c_sock, u_sock in children:
            self._close_child(child, c_sock, u_sock)

    def __enter__(self) -> TcpFaultProxy:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @staticmethod
    def _close_child(child: LinkFaultRelay, c_sock: socket.socket, u_sock: socket.socket) -> None:
        child.stop()
        for sock in (c_sock, u_sock):
            try:
                sock.close()
            except OSError:
                pass

    def _reap_children(self) -> None:
        dead: list[tuple[LinkFaultRelay, socket.socket, socket.socket]] = []
        with self._lock:
            alive_list: list[tuple[LinkFaultRelay, socket.socket, socket.socket]] = []
            for entry in self._children:
                if entry[0].alive():
                    alive_list.append(entry)
                else:
                    dead.append(entry)
            self._children = alive_list
        for child, c_sock, u_sock in dead:
            self._close_child(child, c_sock, u_sock)

    def _accept_loop(self) -> None:
        server = self._server
        if server is None:
            return
        while not self._stop.is_set():
            self._reap_children()
            try:
                ready, _, _ = select.select([server], [], [], _IDLE_POLL_S)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            while not self._stop.is_set():
                rejected_sock: socket.socket | None = None
                conn_id = -1
                epoch = 0
                with self._lock:
                    try:
                        client_sock, _ = server.accept()
                    except BlockingIOError:
                        break
                    except OSError as exc:
                        if exc.errno in (errno.ECONNABORTED, errno.ECONNRESET, errno.EPROTO, errno.EINTR):
                            continue
                        return
                    if self._stop.is_set() or self._cut or len(self._connect_threads) >= _MAX_INFLIGHT_CONNECTS:
                        rejected_sock = client_sock
                    else:
                        conn_id = self._conn_seq
                        self._conn_seq += 1
                        epoch = self._cut_epoch
                        self._pending_clients[conn_id] = client_sock
                if rejected_sock is not None:
                    try:
                        rejected_sock.close()
                    except OSError:
                        pass
                    continue
                self._spawn_connect(client_sock, conn_id, epoch)

    def _spawn_connect(self, client_sock: socket.socket, conn_id: int, epoch: int) -> None:
        worker = threading.Thread(
            target=self._connect_client,
            args=(client_sock, conn_id, epoch),
            name=f"{self.name}-connect-{conn_id}",
            daemon=True,
        )
        with self._lock:
            if self._stop.is_set() or self._cut or self._cut_epoch != epoch:
                self._pending_clients.pop(conn_id, None)
                rejected = True
            else:
                self._connect_threads.add(worker)
                rejected = False
        if rejected:
            try:
                client_sock.close()
            except OSError:
                pass
            return
        try:
            worker.start()
        except BaseException:
            with self._lock:
                self._connect_threads.discard(worker)
                self._pending_clients.pop(conn_id, None)
            try:
                client_sock.close()
            except OSError:
                pass
            raise

    def _connect_client(self, client_sock: socket.socket, conn_id: int, epoch: int) -> None:
        current = threading.current_thread()
        upstream_sock: socket.socket | None = None
        child: LinkFaultRelay | None = None
        attached = False
        try:
            with self._lock:
                if self._stop.is_set() or self._cut or self._cut_epoch != epoch:
                    self._pending_clients.pop(conn_id, None)
                    return

            try:
                upstream_sock = socket.create_connection(self._remote, timeout=2.0)
            except OSError:
                return

            for sock in (client_sock, upstream_sock):
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            with self._lock:
                self._pending_clients.pop(conn_id, None)
                if self._stop.is_set() or self._cut or self._cut_epoch != epoch:
                    return
                child_seed = None if self._seed is None else self._seed ^ ((conn_id + 1) * _TCP_CHILD_SEED_STEP)
                child = LinkFaultRelay(
                    seed=child_seed,
                    name=f"{self.name}-{conn_id}",
                    _rate_limiters=self._rate_limiters,
                )
                if self._delay_ms > 0.0:
                    child.set_delay_ms(self._delay_ms)
                if self._drop_rate > 0.0:
                    child.set_drop_rate(self._drop_rate)
                try:
                    child.attach(client_sock, upstream_sock)
                except Exception:
                    return
                self._children.append((child, client_sock, upstream_sock))
                attached = True
        finally:
            with self._lock:
                self._pending_clients.pop(conn_id, None)
                self._connect_threads.discard(current)
            if not attached:
                if child is not None:
                    child.stop()
                for sock in (client_sock, upstream_sock):
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass


__all__ = ["LinkFaultRelay", "TcpFaultProxy", "UdpServerFaultProxy"]
