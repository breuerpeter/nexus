"""Pure-Python standard-library TCP-to-serial bridge peer on the ``Peer`` contract."""

from __future__ import annotations

import contextlib
import errno
import os
import select
import socket
import threading
import time
import tty
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nexus_uav._src.peers.instance import port_free

NAME, DEFAULT_PORT, DEFAULT_PORT_NAME, HOST = "serial_bridge", 5890, "controller", "0.0.0.0"
_CHUNK, _MAX_BUF, _PTY_BACKOFF_S, _SELECT_TIMEOUT_S, _JOIN_TIMEOUT_S = 65536, 262144, 0.05, 0.25, 5.0
_TRANSIENT_PTY = frozenset({errno.EIO, errno.ENXIO})
_RETRY = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR})


def _check_port(port: int, instance: int) -> int:
    """Check base ``port`` and non-negative ``instance`` and return ``port + instance``."""
    if isinstance(instance, bool) or not isinstance(instance, int) or instance < 0:
        raise ValueError(f"instance must be a non-negative integer, got {instance!r}")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"port must be an integer in 1..65535, got {port!r}")
    if (effective := port + instance) > 65535:
        raise ValueError(f"port + instance must not exceed 65535, got {port} + {instance} = {effective}")
    return effective


def _check_port_name(port_name: str) -> str:
    """Check and strip ``port_name``, rejecting empty or non-string values."""
    if not isinstance(port_name, str) or not port_name.strip():
        raise ValueError(f"port_name must be a non-empty string, got {port_name!r}")
    return port_name.strip()


class _InstanceFreeDescriptor:
    def __get__(self, obj: SerialBridge | None, owner: type[SerialBridge] | None = None):
        base = DEFAULT_PORT if obj is None else obj.base_port

        def instance_free(instance: int) -> bool:
            try:
                return port_free(HOST, _check_port(base, instance))
            except ValueError:
                return False

        return instance_free


class SerialBridge:
    """Pure-Python Transmission Control Protocol (TCP) to serial byte bridge on the ``Peer`` contract."""

    name, clock, instance_free = NAME, "on_request", _InstanceFreeDescriptor()

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> SerialBridge:
        """Construct the serial bridge peer from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(**attrs, instance=ctx.run_instance, log_dir=ctx.run_dir, serial=dict(ctx.serial))

    def __init__(
        self,
        *,
        port: int = DEFAULT_PORT,
        port_name: str = DEFAULT_PORT_NAME,
        instance: int = 0,
        log_dir: str | os.PathLike[str] | None = None,
        serial: Mapping[str, str] | None = None,
        pin: Any = None,
        **run: Any,
    ) -> None:
        del pin, run
        self.port, self.base_port, self.instance = _check_port(port, instance), port, instance
        self.port_name = _check_port_name(port_name)
        ends = dict(serial or ())
        if len(ends) != 1:
            msg = (
                "NexusSerialBridgeAPI wires no serial line; author one nexus:serial:<name> relationship"
                if not ends
                else f"NexusSerialBridgeAPI supports one wired serial line, got {len(ends)}: {', '.join(sorted(ends))}"
            )
            raise ValueError(msg)
        ((line_name, serial_end),) = ends.items()
        if not isinstance(serial_end, str) or not serial_end:
            raise ValueError(f"serial line {line_name!r} resolved to an empty device path")
        self.line_name, self.serial_end = line_name, serial_end
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._server: socket.socket | None = None
        self._pty_fd: int | None = None
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def ports(self) -> dict[str, dict[str, Any]]:
        """Return the bridge's served TCP port under :attr:`port_name`, faultable by default."""
        return {self.port_name: {"protocol": "tcp", "host": HOST, "port": self.port}}

    def artifacts(self) -> dict[str, str]:
        return {}

    def start(self) -> None:
        """Bind the TCP listener, open the wired pseudo-terminal, and launch the bridge thread. Idempotent."""
        if self.alive():
            return
        self.stop()
        self._stop_event.clear()
        try:
            self._wake_r, self._wake_w = os.pipe()
            os.set_blocking(self._wake_r, False)
            os.set_blocking(self._wake_w, False)
            self._pty_fd = os.open(self.serial_end, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            if os.isatty(self._pty_fd):
                tty.setraw(self._pty_fd)
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((HOST, self.port))
            server.listen(16)
            server.setblocking(False)
            self._server = server
            self._thread = threading.Thread(
                target=self._serve, name=f"serial-bridge-{self.port_name}-{self.instance}", daemon=True
            )
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Signal the bridge thread to exit, join it, and close all sockets and descriptors. Idempotent."""
        self._stop_event.set()
        if self._wake_w is not None:
            with contextlib.suppress(OSError):
                os.write(self._wake_w, b"\x01")
        if (thread := self._thread) is not None:
            thread.join(timeout=_JOIN_TIMEOUT_S)
            self._thread = None
        server, fds = self._server, (self._pty_fd, self._wake_r, self._wake_w)
        self._server = self._pty_fd = self._wake_r = self._wake_w = None
        if server is not None:
            with contextlib.suppress(OSError):
                server.close()
        for fd in fds:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

    def alive(self) -> bool:
        """Return whether the listener is open and the bridge worker thread is running."""
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def _serve(self) -> None:
        server, pty_fd, wake_r = self._server, self._pty_fd, self._wake_r
        assert server is not None and pty_fd is not None and wake_r is not None
        clients: dict[socket.socket, bytearray] = {}
        pty_out, pty_retry_at = bytearray(), 0.0

        def drop(conn: socket.socket) -> None:
            clients.pop(conn, None)
            with contextlib.suppress(OSError):
                conn.close()

        def flush_client(conn: socket.socket) -> None:
            if not (buf := clients.get(conn)):
                return
            try:
                sent = conn.send(buf)
            except OSError as exc:
                if exc.errno not in _RETRY:
                    drop(conn)
                return
            if sent > 0:
                del buf[:sent]
            else:
                drop(conn)

        def flush_pty() -> None:
            nonlocal pty_retry_at
            while pty_out:
                try:
                    n = os.write(pty_fd, pty_out[:_CHUNK])
                except OSError as exc:
                    if exc.errno in _TRANSIENT_PTY:
                        pty_out.clear()
                        pty_retry_at = time.monotonic() + _PTY_BACKOFF_S
                    elif exc.errno not in _RETRY:
                        raise
                    return
                if n <= 0:
                    return
                del pty_out[:n]

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                pty_ready = now >= pty_retry_at
                rlist: list[Any] = [wake_r, server] + ([pty_fd] if pty_ready else [])
                if len(pty_out) < _MAX_BUF:
                    rlist.extend(clients)
                wlist: list[Any] = [c for c, b in clients.items() if b] + ([pty_fd] if pty_out and pty_ready else [])
                timeout = _SELECT_TIMEOUT_S if pty_ready else min(_SELECT_TIMEOUT_S, max(0.005, pty_retry_at - now))
                try:
                    readable, writable, _ = select.select(rlist, wlist, [], timeout)
                except InterruptedError:
                    continue
                except (OSError, ValueError):
                    if self._stop_event.is_set() or not (bad := [c for c in list(clients) if c.fileno() < 0]):
                        return
                    for conn in bad:
                        drop(conn)
                    continue
                if wake_r in readable:
                    with contextlib.suppress(OSError):
                        os.read(wake_r, 64)
                    if self._stop_event.is_set():
                        return
                if server in readable:
                    while True:
                        try:
                            conn, _ = server.accept()
                        except OSError as exc:
                            if exc.errno in _RETRY or exc.errno == errno.ECONNABORTED:
                                break
                            raise
                        try:
                            conn.setblocking(False)
                            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            clients[conn] = bytearray()
                        except OSError:
                            drop(conn)
                if pty_fd in readable:
                    data: bytes | None = None
                    try:
                        data = os.read(pty_fd, _CHUNK)
                    except OSError as exc:
                        if exc.errno in _TRANSIENT_PTY:
                            pty_retry_at = time.monotonic() + _PTY_BACKOFF_S
                        elif exc.errno not in _RETRY:
                            raise
                    if data == b"":
                        pty_retry_at = time.monotonic() + _PTY_BACKOFF_S
                    elif data:
                        for conn in list(clients):
                            if (buf := clients.get(conn)) is not None:
                                if len(buf) + len(data) > _MAX_BUF:
                                    drop(conn)
                                else:
                                    buf.extend(data)
                                    flush_client(conn)
                for conn in readable:
                    if conn in clients:
                        try:
                            data = conn.recv(_CHUNK)
                        except OSError as exc:
                            if exc.errno not in _RETRY:
                                drop(conn)
                            continue
                        pty_out.extend(data) if data else drop(conn)
                if pty_out and (pty_fd in writable or time.monotonic() >= pty_retry_at):
                    flush_pty()
                for conn in writable:
                    if conn in clients:
                        flush_client(conn)
        except OSError:
            return
        finally:
            for conn in list(clients):
                drop(conn)


__all__ = ["DEFAULT_PORT", "DEFAULT_PORT_NAME", "HOST", "NAME", "SerialBridge"]
