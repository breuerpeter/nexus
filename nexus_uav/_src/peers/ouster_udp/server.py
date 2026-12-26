"""Hypertext Transfer Protocol (HTTP) and legacy Transmission Control Protocol (TCP) servers for Ouster OS1 emulation.

Serves Firmware 3.x sensor metadata, firmware version, and live runtime User Datagram Protocol (UDP)
reconfiguration over HTTP, alongside an optional line-oriented TCP command server matching legacy
port 7501 clients.
"""

from __future__ import annotations

import contextlib
import errno
import ipaddress
import json
import os
import re
import select
import socket
import threading
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from .protocol import (
    COLUMNS_PER_PACKET,
    DEFAULT_PROD_LINE,
    DEFAULT_PROD_SN,
    FIRMWARE_REV,
    build_sensor_metadata,
    parse_prod_sn,
)

METADATA_SECTIONS = frozenset(
    {
        "sensor_info",
        "calibration_status",
        "config_params",
        "lidar_data_format",
        "beam_intrinsics",
        "lidar_intrinsics",
        "imu_intrinsics",
    }
)
_MAX_HTTP_BODY_BYTES = 65536
_MAX_TCP_LINE_BYTES = 4096
_MAX_TCP_CLIENTS = 32
_SELECT_TIMEOUT_S = 0.25
_JOIN_TIMEOUT_S = 5.0
_RETRY_ERRNOS = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR})
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")


def validate_udp_dest(host: Any) -> str:
    """Check an Ouster destination IP address or hostname.

    Raises:
        ValueError: ``host`` isn't a valid IP literal or hostname string.
    """
    if not isinstance(host, str) or not host.strip():
        raise ValueError(f"udp_dest must be a non-empty host or IP address, got {host!r}")
    cleaned = host.strip()
    if any(ch in cleaned for ch in ("\x00", "\n", "\r", " ", "\t")):
        raise ValueError(f"udp_dest contains invalid whitespace or control characters: {host!r}")
    try:
        ipaddress.ip_address(cleaned.split("%", 1)[0])
        return cleaned
    except ValueError:
        pass
    if _HOSTNAME_RE.fullmatch(cleaned):
        return cleaned
    raise ValueError(f"udp_dest must be a valid IP address or hostname, got {host!r}")


def validate_port(port: Any, *, name: str = "port", allow_zero: bool = False) -> int:
    """Check a network port integer (``1..65535``, or ``0..65535`` when ``allow_zero`` is true).

    Raises:
        ValueError: ``port`` is boolean, non-integer, or out of range.
    """
    if isinstance(port, bool) or not isinstance(port, int):
        if isinstance(port, str) and port.strip().isdigit():
            port = int(port.strip())
        else:
            raise ValueError(f"{name} must be an integer, got {port!r}")
    lo = 0 if allow_zero else 1
    if not lo <= port <= 65535:
        raise ValueError(f"{name} must be in {lo}..65535, got {port!r}")
    return int(port)


class OusterConfigState:
    """Thread-safe active configuration and metadata state shared by the peer and its servers."""

    def __init__(
        self,
        *,
        udp_dest: str = "127.0.0.1",
        udp_port_lidar: int = 7502,
        udp_port_imu: int = 7503,
        prod_line: str = DEFAULT_PROD_LINE,
        prod_sn: str = DEFAULT_PROD_SN,
        pixels_per_column: int = 64,
        columns_per_frame: int = 1024,
        fps: int = 10,
        beam_altitude_angles: Sequence[float] | None = None,
        beam_azimuth_angles: Sequence[float] | None = None,
        initialization_id: int = 1,
        firmware_rev: str = FIRMWARE_REV,
        on_config_changed: Callable[[str, int, int], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._udp_dest = validate_udp_dest(udp_dest)
        self._udp_port_lidar = validate_port(udp_port_lidar, name="udp_port_lidar")
        self._udp_port_imu = validate_port(udp_port_imu, name="udp_port_imu")
        if self._udp_port_lidar == self._udp_port_imu:
            raise ValueError(f"udp_port_lidar and udp_port_imu must differ, both got {self._udp_port_lidar}")
        if not isinstance(prod_line, str) or not prod_line.strip():
            raise ValueError(f"prod_line must be a non-empty string, got {prod_line!r}")
        self._prod_line = prod_line.strip()
        self._prod_sn = prod_sn.strip() if isinstance(prod_sn, str) else ""
        self._prod_sn_int = parse_prod_sn(self._prod_sn)
        self._pixels_per_column = int(pixels_per_column)
        self._columns_per_frame = int(columns_per_frame)
        self._fps = max(1, int(fps))
        self._beam_altitude_angles = (
            None if beam_altitude_angles is None else tuple(float(v) for v in beam_altitude_angles)
        )
        self._beam_azimuth_angles = (
            None if beam_azimuth_angles is None else tuple(float(v) for v in beam_azimuth_angles)
        )
        self._initialization_id = max(1, int(initialization_id) & 0xFFFFFF)
        self._firmware_rev = str(firmware_rev)
        self._on_config_changed = on_config_changed
        # Check initial geometry eagerly through build_sensor_metadata.
        self.metadata()

    @property
    def firmware_rev(self) -> str:
        with self._lock:
            return self._firmware_rev

    @property
    def prod_sn_int(self) -> int:
        with self._lock:
            return self._prod_sn_int

    @property
    def initialization_id(self) -> int:
        with self._lock:
            return self._initialization_id

    def transport(self) -> tuple[str, int, int]:
        """Return the current ``(udp_dest, udp_port_lidar, udp_port_imu)`` triple."""
        with self._lock:
            return self._udp_dest, self._udp_port_lidar, self._udp_port_imu

    def header_identity(self) -> tuple[int, int]:
        """Return ``(initialization_id, prod_sn_int)`` atomically for packet header packing."""
        with self._lock:
            return self._initialization_id, self._prod_sn_int

    def metadata(self) -> dict[str, Any]:
        """Build a fresh snapshot of the complete seven-section sensor metadata dictionary."""
        with self._lock:
            return build_sensor_metadata(
                pixels_per_column=self._pixels_per_column,
                columns_per_frame=self._columns_per_frame,
                fps=self._fps,
                beam_altitude_angles=self._beam_altitude_angles,
                beam_azimuth_angles=self._beam_azimuth_angles,
                udp_dest=self._udp_dest,
                udp_port_lidar=self._udp_port_lidar,
                udp_port_imu=self._udp_port_imu,
                prod_line=self._prod_line,
                prod_sn=self._prod_sn,
                initialization_id=self._initialization_id,
                columns_per_packet=COLUMNS_PER_PACKET,
                firmware_rev=self._firmware_rev,
            )

    def metadata_section(self, section: str) -> dict[str, Any] | None:
        """Return one top-level metadata sub-object, or ``None`` if ``section`` isn't recognized."""
        if section not in METADATA_SECTIONS:
            return None
        return self.metadata()[section]

    def active_config(self) -> dict[str, Any]:
        """Return the active ``config_params`` dictionary."""
        return self.metadata()["config_params"]

    def update_geometry(
        self,
        *,
        pixels_per_column: int,
        columns_per_frame: int,
        beam_altitude_angles: Sequence[float],
        beam_azimuth_angles: Sequence[float],
        fps: int | None = None,
    ) -> None:
        """Synchronize metadata intrinsics with the live scan shape and beam tables."""
        alt = tuple(float(v) for v in beam_altitude_angles)
        az = tuple(float(v) for v in beam_azimuth_angles)
        with self._lock:
            new_fps = self._fps if fps is None else max(1, int(fps))
            if (
                self._pixels_per_column == pixels_per_column
                and self._columns_per_frame == columns_per_frame
                and self._fps == new_fps
                and self._beam_altitude_angles == alt
                and self._beam_azimuth_angles == az
            ):
                return
            self._pixels_per_column = int(pixels_per_column)
            self._columns_per_frame = int(columns_per_frame)
            self._fps = new_fps
            self._beam_altitude_angles = alt
            self._beam_azimuth_angles = az

    def update_config(
        self,
        updates: Mapping[str, Any],
        *,
        client_ip: str | None = None,
        reinit: bool = False,
    ) -> dict[str, Any]:
        """Check and apply runtime UDP transport updates thread-safely.

        Supports ``udp_dest`` (including ``"@auto"`` resolved from ``client_ip``),
        ``udp_port_lidar``, and ``udp_port_imu``. Increments ``initialization_id`` when ``reinit``
        is true.

        Raises:
            ValueError: Any transport parameter is invalid or collides with the companion port.
        """
        if not isinstance(updates, Mapping):
            raise ValueError("config payload must be a JSON object")
        callback: Callable[[str, int, int], None] | None = None
        new_transport: tuple[str, int, int] | None = None
        with self._lock:
            dest = self._udp_dest
            lidar_port = self._udp_port_lidar
            imu_port = self._udp_port_imu

            if "udp_dest" in updates and updates["udp_dest"] is not None:
                raw_dest = updates["udp_dest"]
                if raw_dest == "@auto":
                    if not client_ip:
                        raise ValueError("udp_dest='@auto' requires a client IP address")
                    dest = validate_udp_dest(client_ip)
                else:
                    dest = validate_udp_dest(raw_dest)

            if "udp_port_lidar" in updates and updates["udp_port_lidar"] is not None:
                lidar_port = validate_port(updates["udp_port_lidar"], name="udp_port_lidar")

            if "udp_port_imu" in updates and updates["udp_port_imu"] is not None:
                imu_port = validate_port(updates["udp_port_imu"], name="udp_port_imu")

            if lidar_port == imu_port:
                raise ValueError(f"udp_port_lidar and udp_port_imu must differ, both got {lidar_port}")

            changed = (dest, lidar_port, imu_port) != (
                self._udp_dest,
                self._udp_port_lidar,
                self._udp_port_imu,
            )
            self._udp_dest = dest
            self._udp_port_lidar = lidar_port
            self._udp_port_imu = imu_port
            if reinit:
                self._bump_init_id_locked()
            if changed and self._on_config_changed is not None:
                callback = self._on_config_changed
                new_transport = (dest, lidar_port, imu_port)
            result = self.active_config()

        if callback is not None and new_transport is not None:
            callback(*new_transport)
        return result

    def set_udp_dest_auto(self, client_ip: str) -> dict[str, Any]:
        """Point ``udp_dest`` at ``client_ip`` and return the updated active configuration."""
        return self.update_config({"udp_dest": validate_udp_dest(client_ip)})

    def _bump_init_id_locked(self) -> int:
        next_id = (self._initialization_id + 1) & 0xFFFFFF
        self._initialization_id = 1 if next_id == 0 else next_id
        return self._initialization_id

    def reinitialize(self) -> int:
        """Increment the 24-bit ``initialization_id`` cleanly and return the new value."""
        with self._lock:
            return self._bump_init_id_locked()


class _OusterThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        state: OusterConfigState,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        self.ouster_state = state
        super().__init__(server_address, handler_cls)


class _OusterHttpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def _ouster_state(self) -> OusterConfigState:
        return cast(_OusterThreadingHTTPServer, self.server).ouster_state

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default stderr request logging."""

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Any:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"invalid Content-Length header: {raw_len!r}") from exc
        if length < 0 or length > _MAX_HTTP_BODY_BYTES:
            raise ValueError(f"request body length {length} exceeds limit {_MAX_HTTP_BODY_BYTES}")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON request body: {exc}") from exc

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        state = self._ouster_state

        if path == "/api/v1/system/firmware":
            self._send_json(200, {"fw": state.firmware_rev})
            return
        if path == "/api/v1/sensor/metadata":
            self._send_json(200, state.metadata())
            return
        if path.startswith("/api/v1/sensor/metadata/"):
            section = path.removeprefix("/api/v1/sensor/metadata/")
            data = state.metadata_section(section)
            if data is None:
                self._send_json(404, {"error": f"unknown metadata section {section!r}"})
                return
            self._send_json(200, data)
            return
        if path == "/api/v1/sensor/config":
            self._send_json(200, state.active_config())
            return
        self._send_json(404, {"error": f"unknown endpoint {path!r}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        state = self._ouster_state
        client_ip = str(self.client_address[0])

        if path == "/api/v1/sensor/config":
            try:
                body = self._read_json_body()
                reinit = any(v.lower() == "true" for v in query.get("reinit", ()))
                updated = state.update_config(body, client_ip=client_ip, reinit=reinit)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, updated)
            return

        if path == "/api/v1/sensor/cmd/set_udp_dest_auto":
            try:
                self._read_json_body()
                updated = state.set_udp_dest_auto(client_ip)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, updated)
            return

        if path == "/api/v1/sensor/cmd/reinitialize":
            try:
                self._read_json_body()
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            init_id = state.reinitialize()
            self._send_json(200, {"status": "ok", "initialization_id": init_id})
            return

        self._send_json(404, {"error": f"unknown endpoint {path!r}"})


class OusterHttpServer:
    """Background daemon HTTP server exposing the Ouster Firmware 3.x HTTP API."""

    def __init__(self, host: str, port: int, state: OusterConfigState) -> None:
        self.host = host
        self.port = int(port)
        self._state = state
        self._httpd: _OusterThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    def start(self) -> None:
        """Bind the HTTP listener and start its daemon server thread. Idempotent."""
        if self.alive():
            return
        self.stop()
        httpd = _OusterThreadingHTTPServer((self.host, self.port), _OusterHttpHandler, self._state)
        thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name=f"ouster-http-{self.port}",
            daemon=True,
        )
        self._httpd = httpd
        self._thread = thread
        thread.start()

    def stop(self) -> None:
        """Shut down the HTTP server, close its socket, and join its daemon thread. Idempotent."""
        httpd, self._httpd = self._httpd, None
        thread, self._thread = self._thread, None
        if httpd is not None:
            with contextlib.suppress(OSError):
                httpd.shutdown()
            with contextlib.suppress(OSError):
                httpd.server_close()
        if thread is not None and thread.ident is not None:
            thread.join(timeout=_JOIN_TIMEOUT_S)

    def alive(self) -> bool:
        """Return whether the HTTP server socket is open and its worker thread is alive."""
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()


def handle_tcp_command(line: str, state: OusterConfigState, client_ip: str) -> str:
    """Run one legacy Ouster TCP text command and return a single response line (without trailing newline)."""
    cmd = line.strip()
    if not cmd:
        return "error: empty command"
    if cmd == "get_sensor_info":
        return json.dumps(state.metadata_section("sensor_info"))
    if cmd == "get_lidar_data_format":
        return json.dumps(state.metadata_section("lidar_data_format"))
    if cmd == "get_beam_intrinsics":
        return json.dumps(state.metadata_section("beam_intrinsics"))
    if cmd == "get_lidar_intrinsics":
        return json.dumps(state.metadata_section("lidar_intrinsics"))
    if cmd == "get_imu_intrinsics":
        return json.dumps(state.metadata_section("imu_intrinsics"))
    if cmd == "get_calibration_status":
        return json.dumps(state.metadata_section("calibration_status"))
    if cmd in ("get_config_param active", "get_config_param staged"):
        return json.dumps(state.active_config())
    if cmd == "get_metadata":
        return json.dumps(state.metadata())
    if cmd == "set_udp_dest_auto":
        state.set_udp_dest_auto(client_ip)
        return "set_udp_dest_auto"
    if cmd == "reinitialize":
        state.reinitialize()
        return "reinitialize"
    if cmd.startswith("set_config_param "):
        parts = cmd.split(None, 2)
        if len(parts) != 3:
            return "error: set_config_param requires key and value"
        key, raw_val = parts[1], parts[2].strip()
        try:
            parsed: Any = json.loads(raw_val)
        except json.JSONDecodeError:
            parsed = raw_val
        try:
            state.update_config({key: parsed}, client_ip=client_ip)
        except ValueError as exc:
            return f"error: {exc}"
        return "set_config_param"
    return f"error: unknown command {cmd!r}"


class OusterTcpServer:
    """Optional non-blocking legacy Ouster TCP text command server on a single daemon thread."""

    def __init__(self, host: str, port: int, state: OusterConfigState) -> None:
        self.host = host
        self.port = int(port)
        self._state = state
        self._server: socket.socket | None = None
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> None:
        """Bind the TCP listener and launch the non-blocking select loop. Idempotent."""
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
            family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
            server = socket.socket(family, socket.SOCK_STREAM)
            self._server = server
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((self.host, self.port))
            server.listen(16)
            server.setblocking(False)
            thread = threading.Thread(
                target=self._serve,
                args=(server, wake_r),
                name=f"ouster-tcp-{self.port}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Wake and join the TCP command thread, then close all descriptors and sockets. Idempotent."""
        self._stop_event.set()
        thread = self._thread
        wake_w = self._wake_w
        if wake_w is not None:
            with contextlib.suppress(OSError):
                os.write(wake_w, b"\x01")
        if thread is not None and thread.ident is not None:
            thread.join(timeout=_JOIN_TIMEOUT_S)
        self._thread = None
        server, self._server = self._server, None
        wake_r, wake_w = self._wake_r, self._wake_w
        self._wake_r = self._wake_w = None
        if server is not None:
            with contextlib.suppress(OSError):
                server.close()
        for fd in (wake_w, wake_r):
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

    def alive(self) -> bool:
        """Return whether the TCP listener is open and its worker thread is alive."""
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def _serve(self, server: socket.socket, wake_r: int) -> None:
        clients: dict[socket.socket, tuple[str, bytearray, bytearray]] = {}

        def drop(conn: socket.socket) -> None:
            clients.pop(conn, None)
            with contextlib.suppress(OSError):
                conn.close()

        try:
            while not self._stop_event.is_set():
                rlist: list[Any] = [wake_r, server, *clients]
                wlist: list[Any] = [c for c, (_ip, _rbuf, wbuf) in clients.items() if wbuf]
                try:
                    readable, writable, _ = select.select(rlist, wlist, [], _SELECT_TIMEOUT_S)
                except InterruptedError:
                    continue
                except (OSError, ValueError) as exc:
                    if self._stop_event.is_set():
                        return
                    self._error = f"ouster TCP server failed: {exc}"
                    return
                if wake_r in readable:
                    with contextlib.suppress(OSError):
                        os.read(wake_r, 64)
                    if self._stop_event.is_set():
                        return
                if server in readable:
                    while True:
                        try:
                            conn, addr = server.accept()
                        except OSError as exc:
                            if exc.errno in _RETRY_ERRNOS or exc.errno == errno.ECONNABORTED:
                                break
                            raise
                        if len(clients) >= _MAX_TCP_CLIENTS:
                            with contextlib.suppress(OSError):
                                conn.close()
                            continue
                        try:
                            conn.setblocking(False)
                            clients[conn] = (str(addr[0]), bytearray(), bytearray())
                        except OSError:
                            with contextlib.suppress(OSError):
                                conn.close()
                for conn in list(readable):
                    if conn not in clients:
                        continue
                    client_ip, rbuf, wbuf = clients[conn]
                    try:
                        chunk = conn.recv(4096)
                    except OSError as exc:
                        if exc.errno not in _RETRY_ERRNOS:
                            drop(conn)
                        continue
                    if not chunk:
                        drop(conn)
                        continue
                    rbuf.extend(chunk)
                    if len(rbuf) > _MAX_TCP_LINE_BYTES and b"\n" not in rbuf:
                        wbuf.extend(b"error: command too long\n")
                        rbuf.clear()
                        continue
                    while (nl := rbuf.find(b"\n")) != -1:
                        raw_line = bytes(rbuf[:nl])
                        del rbuf[: nl + 1]
                        text = raw_line.decode("utf-8", errors="replace")
                        reply = handle_tcp_command(text, self._state, client_ip)
                        wbuf.extend(reply.encode("utf-8") + b"\n")
                for conn in list(writable):
                    if conn not in clients:
                        continue
                    _ip, _rbuf, wbuf = clients[conn]
                    if not wbuf:
                        continue
                    try:
                        sent = conn.send(wbuf)
                    except OSError as exc:
                        if exc.errno not in _RETRY_ERRNOS:
                            drop(conn)
                        continue
                    if sent <= 0:
                        drop(conn)
                    else:
                        del wbuf[:sent]
        except OSError as exc:
            if not self._stop_event.is_set():
                self._error = f"ouster TCP server failed: {exc}"
        finally:
            for conn in list(clients):
                drop(conn)


__all__ = [
    "METADATA_SECTIONS",
    "OusterConfigState",
    "OusterHttpServer",
    "OusterTcpServer",
    "handle_tcp_command",
    "validate_port",
    "validate_udp_dest",
]
