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
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from nexus_uav._src.core import logger
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.instance import check_instance, port_free

NAME, DEFAULT_PORT, DEFAULT_PORT_NAME, HOST = "serial_bridge", 5890, "controller", "0.0.0.0"
RESERVED_PORT_NAMES = frozenset({"hil", "offboard", "gcs", "rtsp", "http", "xrce"})
_CHUNK, _MAX_CLIENT_BUF, _MAX_PTY_BUF = 65536, 262144, 1024 * 1024
_PTY_BACKOFF_S, _SELECT_TIMEOUT_S, _JOIN_TIMEOUT_S = 0.05, 0.25, 5.0
_HALF_CLOSE_IDLE_S, _HALF_CLOSE_POLL_S, _MAX_CLIENTS = 1.0, 0.05, 64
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


def _check_port_name(port_name: str, *, line_name: str | None = None) -> str:
    """Check and strip ``port_name``, rejecting empty, reserved, or serial-line-colliding names."""
    if not isinstance(port_name, str) or not port_name.strip():
        raise ValueError(f"port_name must be a non-empty string, got {port_name!r}")
    cleaned = port_name.strip()
    if cleaned in RESERVED_PORT_NAMES:
        reserved = ", ".join(sorted(RESERVED_PORT_NAMES))
        raise ValueError(f"port_name {cleaned!r} is reserved; choose a name outside ({reserved})")
    if line_name is not None and cleaned == line_name:
        raise ValueError(
            f"port_name {cleaned!r} collides with wired serial line name {line_name!r}; "
            "use distinct names so fault injection targets each link unambiguously"
        )
    return cleaned


def _check_serial(serial: Mapping[str, str] | None) -> tuple[str, str]:
    """Check that ``serial`` holds one non-empty wired serial endpoint and return ``(line_name, path)``."""
    ends = dict(serial or ())
    if len(ends) != 1:
        msg = (
            "serial_bridge has no wired serial line; set target=<peer> or pass one serial endpoint"
            if not ends
            else f"serial_bridge supports one wired serial line, got {len(ends)}: {', '.join(sorted(ends))}"
        )
        raise ValueError(msg)
    ((line_name, serial_end),) = ends.items()
    if not isinstance(serial_end, str) or not serial_end:
        raise ValueError(f"serial line {line_name!r} resolved to an empty device path")
    return line_name, serial_end


def _make_instance_probe(base: int) -> Callable[[int], bool]:
    def instance_free(instance: int) -> bool:
        try:
            return port_free(HOST, _check_port(base, instance))
        except ValueError:
            return False

    return instance_free


class _InstanceFreeDescriptor:
    def __get__(self, obj: SerialBridge | None, owner: type[SerialBridge] | None = None) -> Callable[[int], bool]:
        return _make_instance_probe(DEFAULT_PORT if obj is None else obj.base_port)


class SerialBridge:
    """Pure-Python Transmission Control Protocol (TCP) to serial byte bridge on the ``Peer`` contract."""

    name, clock, static_ports = NAME, "on_request", True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset({"port", "port_name", "target", "line", "label"})
    instance_free = _InstanceFreeDescriptor()

    @classmethod
    def instance_free_for(cls, attrs: Mapping[str, Any]) -> Callable[[int], bool]:
        """Return an instance-availability predicate probing the authored ``port`` from ``attrs``."""
        port = _check_port(attrs.get("port", DEFAULT_PORT), 0)
        return _make_instance_probe(port)

    @classmethod
    def default_serial_links(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, str]:
        """Return requested serial link for a preset or command-line serial bridge peer."""
        cfg = dict(attrs or {})
        target = cfg.get("target", "px4_sitl")
        line = str(cfg.get("line", "link")).strip() or "link"
        return {line: str(target)} if target else {}

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> SerialBridge:
        """Construct the serial bridge peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        merged: dict[str, Any] = {
            **attrs,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "serial": dict(ctx.serial),
        }
        return cls(**merged)

    def peer_serial_links(self) -> dict[str, str]:
        """Return the serial link requested by this serial bridge peer."""
        return {self._requested_line: self.target} if self.target else {}

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> SerialBridge:
        """Bind a Python-constructed :class:`SerialBridge` to the run's instance, log dir, and serial link."""
        serial = (
            dict(ctx.serial) if ctx.serial else (dict(self._init_serial) if self._init_serial is not None else None)
        )
        bound = check_instance(ctx.run_instance, owner="serial_bridge")
        assert bound is not None
        self.instance = bound
        self.port = _check_port(self.base_port, self.instance)
        self.line_name, self.serial_end = _check_serial(serial)
        self.port_name = _check_port_name(self._init_port_name, line_name=self.line_name)
        self.log_dir = (
            Path(self._init_log_dir)
            if self._init_log_dir is not None
            else (Path(ctx.run_dir) if ctx.run_dir is not None else None)
        )
        return self

    def __init__(
        self,
        *,
        port: int = DEFAULT_PORT,
        port_name: str = DEFAULT_PORT_NAME,
        target: str | None = None,
        line: str = "link",
        label: str | None = None,
        instance: int | None = None,
        log_dir: str | os.PathLike[str] | None = None,
        serial: Mapping[str, str] | None = None,
        pin: Any = None,
    ) -> None:
        del pin
        self._explicit_instance = check_instance(instance, owner="serial_bridge")
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        self.target: str | None = None if target is None else (str(target).strip() or None)
        self._requested_line = str(line).strip() or "link"
        self.label: str | None = None if label is None else (str(label).strip() or None)
        self._init_serial = dict(serial) if serial is not None else None
        self._init_port_name = port_name
        self._init_log_dir = log_dir
        self.port, self.base_port, self.instance = _check_port(port, resolved_instance), port, resolved_instance
        if serial is not None or self.target is None:
            self.line_name, self.serial_end = _check_serial(serial)
        else:
            self.line_name, self.serial_end = self._requested_line, ""
        self.port_name = _check_port_name(port_name, line_name=self.line_name)
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._server: socket.socket | None = None
        self._pty_fd: int | None = None
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._clients: set[socket.socket] = set()
        self._half_close_idle_s = _HALF_CLOSE_IDLE_S
        self._max_clients = _MAX_CLIENTS
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    @property
    def line(self) -> str:
        """Resolved serial line name bridged to the TCP listener."""
        return self.line_name

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive serial bridge settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "port": self.base_port,
            "port_name": self.port_name,
            "line": self.line_name,
        }
        if self.target is not None:
            out["target"] = self.target
        if self.label is not None:
            out["label"] = self.label
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    def ports(self) -> dict[str, dict[str, Any]]:
        """Return the bridge's served TCP port under :attr:`port_name`, faultable by default."""
        return {self.port_name: {"protocol": "tcp", "host": HOST, "port": self.port}}

    def artifacts(self) -> dict[str, str]:
        return {}

    def errors(self) -> list[str]:
        """Return any fatal worker error recorded before exit."""
        return [self._error] if self._error is not None else []

    def start(self) -> None:
        """Bind the TCP listener, open the wired pseudo-terminal, and launch the bridge thread. Idempotent."""
        if self.alive():
            return
        self.stop()
        self._error = None
        self._stop_event.clear()
        try:
            wake_r, wake_w = os.pipe()
            self._wake_r, self._wake_w = wake_r, wake_w
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
            pty_fd = os.open(self.serial_end, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            self._pty_fd = pty_fd
            if os.isatty(pty_fd):
                tty.setraw(pty_fd)
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server = server
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((HOST, self.port))
            server.listen(16)
            server.setblocking(False)
            thread = threading.Thread(
                target=self._serve,
                args=(server, pty_fd, wake_r),
                name=f"serial-bridge-{self.port_name}-{self.instance}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        except BaseException:
            self.stop()
            raise

    @staticmethod
    def _close_fd(fd: int) -> None:
        with contextlib.suppress(OSError):
            os.close(fd)

    @staticmethod
    def _close_socket(sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.close()

    def _close_remaining_clients(self) -> None:
        for conn in list(self._clients):
            self._clients.discard(conn)
            self._close_socket(conn)

    def _release_resources(self) -> None:
        self._thread = None
        server, self._server = self._server, None
        pty_fd, wake_r, wake_w = self._pty_fd, self._wake_r, self._wake_w
        self._pty_fd = self._wake_r = self._wake_w = None
        with contextlib.ExitStack() as stack:
            for fd in (wake_w, wake_r, pty_fd):
                if fd is not None:
                    stack.callback(self._close_fd, fd)
            if server is not None:
                stack.callback(self._close_socket, server)
            stack.callback(self._close_remaining_clients)

    def stop(self) -> None:
        """Signal the bridge thread to exit, join it, and then close all sockets and descriptors. Idempotent."""
        self._stop_event.set()
        thread = self._thread
        wake_w = self._wake_w
        with contextlib.ExitStack() as stack:
            stack.callback(self._release_resources)
            if wake_w is not None:
                with contextlib.suppress(OSError):
                    os.write(wake_w, b"\x01")
            if thread is not None and thread.ident is not None:
                thread.join(timeout=_JOIN_TIMEOUT_S)

    def alive(self) -> bool:
        """Return whether the listener is open and the bridge worker thread is running."""
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def _record_fatal(self, exc: BaseException) -> None:
        message = f"bridge on port {self.port} ({self.port_name}) failed: {exc}"
        self._error = message
        logger.error(f"serial_bridge: {message}")

    def _serve(self, server: socket.socket, pty_fd: int, wake_r: int) -> None:
        clients: dict[socket.socket, bytearray] = {}
        read_closed: dict[socket.socket, float] = {}
        pty_out, pty_retry_at = bytearray(), 0.0
        client_cursor = 0

        def drop(conn: socket.socket) -> None:
            clients.pop(conn, None)
            read_closed.pop(conn, None)
            self._clients.discard(conn)
            self._close_socket(conn)

        def reap_idle(now: float) -> None:
            for conn in [
                c
                for c, closed_at in read_closed.items()
                if not clients.get(c) and (now - closed_at) >= self._half_close_idle_s
            ]:
                drop(conn)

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
                if conn in read_closed:
                    read_closed[conn] = time.monotonic()
            else:
                drop(conn)

        def flush_pty() -> None:
            nonlocal pty_retry_at
            while pty_out:
                try:
                    n = os.write(pty_fd, pty_out[:_CHUNK])
                except OSError as exc:
                    if exc.errno in _TRANSIENT_PTY:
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
                if read_closed:
                    reap_idle(now)
                pty_ready = now >= pty_retry_at
                rlist: list[Any] = [wake_r, server] + ([pty_fd] if pty_ready else [])
                if len(pty_out) < _MAX_PTY_BUF:
                    rlist.extend(c for c in clients if c not in read_closed)
                wlist: list[Any] = [c for c, b in clients.items() if b] + ([pty_fd] if pty_out and pty_ready else [])
                timeout = _SELECT_TIMEOUT_S if pty_ready else min(_SELECT_TIMEOUT_S, max(0.005, pty_retry_at - now))
                if read_closed:
                    timeout = min(timeout, _HALF_CLOSE_POLL_S)
                try:
                    readable, writable, _ = select.select(rlist, wlist, [], timeout)
                except InterruptedError:
                    continue
                except (OSError, ValueError) as exc:
                    if self._stop_event.is_set():
                        return
                    if not (bad := [c for c in list(clients) if c.fileno() < 0]):
                        self._record_fatal(exc)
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
                        if len(clients) >= self._max_clients:
                            reap_idle(time.monotonic())
                            if len(clients) >= self._max_clients:
                                idle_closed = [(ts, c) for c, ts in read_closed.items() if not clients.get(c)]
                                if idle_closed:
                                    drop(min(idle_closed, key=lambda item: item[0])[1])
                            if len(clients) >= self._max_clients:
                                self._close_socket(conn)
                                continue
                        try:
                            conn.setblocking(False)
                            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            clients[conn] = bytearray()
                            self._clients.add(conn)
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
                                if len(buf) + len(data) > _MAX_CLIENT_BUF:
                                    drop(conn)
                                else:
                                    buf.extend(data)
                                    flush_client(conn)
                if clients:
                    readable_set = set(readable)
                    ordered = list(clients)
                    start = client_cursor % len(ordered)
                    rotated = ordered[start:] + ordered[:start]
                    ready_clients = [c for c in rotated if c in readable_set and c not in read_closed]
                    if ready_clients:
                        client_cursor = (start + 1) % len(ordered)
                        for idx, conn in enumerate(ready_clients):
                            budget = _MAX_PTY_BUF - len(pty_out)
                            if budget <= 0:
                                break
                            remaining = len(ready_clients) - idx
                            share = min(_CHUNK, (budget + remaining - 1) // remaining)
                            try:
                                data = conn.recv(share)
                            except OSError as exc:
                                if exc.errno not in _RETRY:
                                    drop(conn)
                                continue
                            if not data:
                                read_closed[conn] = time.monotonic()
                            else:
                                pty_out.extend(data)
                if pty_out and (pty_fd in writable or time.monotonic() >= pty_retry_at):
                    flush_pty()
                for conn in writable:
                    if conn in clients:
                        flush_client(conn)
        except (OSError, ValueError) as exc:
            if not self._stop_event.is_set():
                self._record_fatal(exc)
        finally:
            for conn in list(clients):
                drop(conn)


__all__ = ["DEFAULT_PORT", "DEFAULT_PORT_NAME", "HOST", "NAME", "RESERVED_PORT_NAMES", "SerialBridge"]
