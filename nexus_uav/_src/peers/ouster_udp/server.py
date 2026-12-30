"""Hypertext Transfer Protocol (HTTP) and legacy Transmission Control Protocol (TCP) servers for Ouster OS1 emulation.

Serves Firmware 3.x sensor metadata, firmware version, and live or staged reconfiguration over
HTTP with cross-origin and media-type protection for User Datagram Protocol (UDP) streaming,
alongside an optional line-oriented legacy TCP command server with bounded per-client buffers and
half-close draining.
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
import time
from collections.abc import Callable, Mapping, Sequence
from email.message import Message
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from nexus_uav._src.core.schema import LidarScan

from .protocol import (
    COLUMNS_PER_PACKET,
    DEFAULT_PROD_LINE,
    DEFAULT_PROD_SN,
    FIRMWARE_REV,
    LIDAR_PROFILE,
    LIDAR_PROFILE_DUAL,
    LIDAR_PROFILES,
    _normalize_dual_cw,
    _pack_normalized_lidar_packets,
    build_sensor_metadata,
    lidar_packet_size,
    normalize_scan_to_cw,
    parse_prod_sn,
    validate_lidar_profile,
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
_HTTP_REQUEST_TIMEOUT_S = 2.0
_MAX_TCP_LINE_BYTES = 4096
_MAX_TCP_WRITE_BUF = 262144
_MAX_TCP_CLIENTS = 32
_MAX_UDP_PAYLOAD_BYTES = 65507
_SELECT_TIMEOUT_S = 0.25
_JOIN_TIMEOUT_S = 5.0
_MAX_PREPARE_RETRIES = 8
_HTTP_SMUGGLE_PREFIXES = (
    "GET ",
    "POST ",
    "PUT ",
    "DELETE ",
    "HEAD ",
    "OPTIONS ",
    "PATCH ",
    "CONNECT ",
    "TRACE ",
)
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


def _validate_cpp(value: Any) -> int:
    """Check ``columns_per_packet`` is a positive non-boolean integer (or decimal digit string)."""
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, str) and value.strip().isdigit():
            value = int(value.strip())
        else:
            raise ValueError(f"columns_per_packet must be a positive integer, got {value!r}")
    if value < 1:
        raise ValueError(f"columns_per_packet must be >= 1, got {value!r}")
    return int(value)


def _check_packet_fit(pixels_per_column: int, columns_per_frame: int, columns_per_packet: int, profile: str) -> None:
    """Ensure ``columns_per_packet`` divides ``columns_per_frame`` and fits within the IPv4 UDP payload limit."""
    if columns_per_frame < columns_per_packet or columns_per_frame % columns_per_packet != 0:
        raise ValueError(
            f"columns_per_frame ({columns_per_frame}) must be a positive multiple of columns_per_packet ({columns_per_packet})"
        )
    pkt_bytes = lidar_packet_size(pixels_per_column, columns_per_packet, udp_profile_lidar=profile)
    if pkt_bytes > _MAX_UDP_PAYLOAD_BYTES:
        raise ValueError(
            f"lidar packet size ({pkt_bytes} bytes) exceeds UDP payload limit ({_MAX_UDP_PAYLOAD_BYTES} bytes)"
        )


def is_loopback_host(host: str) -> bool:
    """Return whether ``host`` targets a loopback interface."""
    cleaned = host.strip().lower().strip("[]").split("%", 1)[0]
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _check_origin_headers(headers: Message, *, bind_host: str, port: int) -> str | None:
    """Reject browser cross-origin requests and mismatched loopback ``Host`` headers."""
    if headers.get_all("Origin"):
        return "Origin header is not allowed"
    for sfs in headers.get_all("Sec-Fetch-Site") or ():
        if sfs.strip().lower() not in ("none", "same-origin"):
            return "cross-site requests are not allowed"
    hosts = headers.get_all("Host") or []
    if len(hosts) > 1:
        return "duplicate Host header is not allowed"
    if hosts and is_loopback_host(bind_host):
        allowed = {
            "127.0.0.1",
            f"127.0.0.1:{port}",
            "localhost",
            f"localhost:{port}",
            "[::1]",
            f"[::1]:{port}",
            "::1",
        }
        cleaned = bind_host.strip().lower().strip("[]").split("%", 1)[0]
        if cleaned:
            try:
                ip = ipaddress.ip_address(cleaned)
            except ValueError:
                allowed.update({cleaned, f"{cleaned}:{port}"})
            else:
                ip_s = str(ip)
                if ip.version == 6:
                    allowed.update({ip_s, f"[{ip_s}]", f"[{ip_s}]:{port}"})
                else:
                    allowed.update({ip_s, f"{ip_s}:{port}"})
        if hosts[0].strip().lower() not in allowed:
            return "Host header must target loopback"
    return None


class OusterConfigState:
    """Thread-safe active and staged configuration and metadata state shared by the peer and its servers.

    Runs optional ``prepare_transport`` outside the internal lock so Domain Name System (DNS)
    resolution never stalls tick-thread readers, then invokes ``commit_transport`` under the lock
    only if the peer stays open and no concurrent update superseded the prepared revision.
    """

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
        columns_per_packet: int = COLUMNS_PER_PACKET,
        fps: int = 10,
        beam_altitude_angles: Sequence[float] | None = None,
        beam_azimuth_angles: Sequence[float] | None = None,
        imu_to_sensor_transform: Sequence[float] | None = None,
        initialization_id: int = 1,
        firmware_rev: str = FIRMWARE_REV,
        udp_profile_lidar: str = LIDAR_PROFILE,
        supported_profiles: Sequence[str] | None = None,
        allow_columns_per_packet_reconfig: bool = False,
        prepare_transport: Callable[[str, int, int], Any] | None = None,
        commit_transport: Callable[[Any, str, int, int, int], None] | None = None,
        on_generation_change: Callable[[int], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        dest = validate_udp_dest(udp_dest)
        lidar_p = validate_port(udp_port_lidar, name="udp_port_lidar")
        imu_p = validate_port(udp_port_imu, name="udp_port_imu")
        if lidar_p == imu_p:
            raise ValueError(f"udp_port_lidar and udp_port_imu must differ, both got {lidar_p}")
        self._active_dest = dest
        self._active_port_lidar = lidar_p
        self._active_port_imu = imu_p
        self._staged_dest = dest
        self._staged_port_lidar = lidar_p
        self._staged_port_imu = imu_p
        if not isinstance(prod_line, str) or not prod_line.strip():
            raise ValueError(f"prod_line must be a non-empty string, got {prod_line!r}")
        self._prod_line = prod_line.strip()
        self._prod_sn = prod_sn.strip() if isinstance(prod_sn, str) else ""
        self._prod_sn_int = parse_prod_sn(self._prod_sn)
        self._pixels_per_column = int(pixels_per_column)
        self._columns_per_frame = int(columns_per_frame)
        self._active_cpp = self._staged_cpp = _validate_cpp(columns_per_packet)
        self._allow_cpp_reconfig = bool(allow_columns_per_packet_reconfig)
        self._fps = max(1, int(fps))
        self._beam_altitude_angles = (
            None if beam_altitude_angles is None else tuple(float(v) for v in beam_altitude_angles)
        )
        self._beam_azimuth_angles = (
            None if beam_azimuth_angles is None else tuple(float(v) for v in beam_azimuth_angles)
        )
        self._imu_to_sensor_transform = (
            None if imu_to_sensor_transform is None else tuple(float(v) for v in imu_to_sensor_transform)
        )
        self._initialization_id = max(1, int(initialization_id) & 0xFFFFFF)
        self._firmware_rev = str(firmware_rev)
        profile = validate_lidar_profile(udp_profile_lidar)
        allowed = (
            (profile,)
            if supported_profiles is None
            else tuple(dict.fromkeys(validate_lidar_profile(p) for p in supported_profiles))
        )
        if profile not in allowed:
            raise ValueError(f"udp_profile_lidar {profile!r} not in supported_profiles {allowed}")
        self._supported_profiles = allowed
        self._active_profile = self._staged_profile = profile
        _check_packet_fit(self._pixels_per_column, self._columns_per_frame, self._active_cpp, profile)
        self._prepare_transport = prepare_transport
        self._commit_transport = commit_transport
        self._on_generation_change = on_generation_change
        self._config_rev = 0
        self._transport_gen = 0
        self._closed = False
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

    @property
    def udp_profile_lidar(self) -> str:
        """Active Ouster Firmware 3.x lidar UDP packet profile."""
        with self._lock:
            return self._active_profile

    def transport(self) -> tuple[str, int, int]:
        """Return the active ``(udp_dest, udp_port_lidar, udp_port_imu)`` triple."""
        with self._lock:
            return self._active_dest, self._active_port_lidar, self._active_port_imu

    def send_snapshot(self) -> tuple[str, int, int, int, int, str, int, int]:
        """Return ``(dest, lidar_port, imu_port, init_id, prod_sn, profile, columns_per_packet, gen)`` atomically."""
        with self._lock:
            return (self._active_dest, self._active_port_lidar, self._active_port_imu, self._initialization_id, self._prod_sn_int, self._active_profile, self._active_cpp, self._transport_gen)  # fmt: skip

    def staged_transport(self) -> tuple[str, int, int]:
        """Return the staged ``(udp_dest, udp_port_lidar, udp_port_imu)`` triple."""
        with self._lock:
            return self._staged_dest, self._staged_port_lidar, self._staged_port_imu

    def close(self) -> None:
        """Mark the state closed so in-flight configuration requests can't commit after shutdown."""
        with self._lock:
            self._closed = True
            self._config_rev += 1
            self._transport_gen += 1

    def reopen(self) -> None:
        """Reopen state mutations when starting or restarting the peer."""
        with self._lock:
            self._closed = False

    def header_identity(self) -> tuple[int, int, int]:
        """Return ``(initialization_id, prod_sn_int, transport_gen)`` atomically for packet packing."""
        with self._lock:
            return self._initialization_id, self._prod_sn_int, self._transport_gen

    def _metadata_locked(self, *, staged: bool = False) -> dict[str, Any]:
        dest = self._staged_dest if staged else self._active_dest
        lidar_p = self._staged_port_lidar if staged else self._active_port_lidar
        imu_p = self._staged_port_imu if staged else self._active_port_imu
        profile = self._staged_profile if staged else self._active_profile
        cpp = self._staged_cpp if staged else self._active_cpp
        return build_sensor_metadata(
            pixels_per_column=self._pixels_per_column,
            columns_per_frame=self._columns_per_frame,
            fps=self._fps,
            beam_altitude_angles=self._beam_altitude_angles,
            beam_azimuth_angles=self._beam_azimuth_angles,
            imu_to_sensor_transform=self._imu_to_sensor_transform,
            udp_dest=dest,
            udp_port_lidar=lidar_p,
            udp_port_imu=imu_p,
            prod_line=self._prod_line,
            prod_sn=self._prod_sn,
            initialization_id=self._initialization_id,
            columns_per_packet=cpp,
            firmware_rev=self._firmware_rev,
            udp_profile_lidar=profile,
        )

    def metadata(self) -> dict[str, Any]:
        """Build a fresh snapshot of the complete seven-section active sensor metadata dictionary."""
        with self._lock:
            return self._metadata_locked(staged=False)

    def metadata_section(self, section: str) -> dict[str, Any] | None:
        """Return one top-level metadata sub-object, or ``None`` if ``section`` isn't recognized."""
        if section not in METADATA_SECTIONS:
            return None
        return self.metadata()[section]

    def active_config(self) -> dict[str, Any]:
        """Return the active ``config_params`` dictionary."""
        with self._lock:
            return self._metadata_locked(staged=False)["config_params"]

    def staged_config(self) -> dict[str, Any]:
        """Return the staged ``config_params`` dictionary."""
        with self._lock:
            return self._metadata_locked(staged=True)["config_params"]

    def update_geometry(
        self,
        *,
        pixels_per_column: int,
        columns_per_frame: int,
        beam_altitude_angles: Sequence[float],
        beam_azimuth_angles: Sequence[float],
        fps: int | None = None,
        columns_per_packet: int | None = None,
        expected_generation: int | None = None,
    ) -> bool:
        """Synchronize metadata intrinsics with the live scan shape and beam tables."""
        alt = tuple(float(v) for v in beam_altitude_angles)
        az = tuple(float(v) for v in beam_azimuth_angles)
        with self._lock:
            if expected_generation is not None and (self._closed or self._transport_gen != expected_generation):
                return False
            new_fps = self._fps if fps is None else max(1, int(fps))
            new_cpp = self._active_cpp if columns_per_packet is None else _validate_cpp(columns_per_packet)
            if not self._allow_cpp_reconfig and new_cpp != self._active_cpp:
                raise ValueError(f"columns_per_packet reconfiguration is not supported (fixed at {self._active_cpp})")
            h, w = int(pixels_per_column), int(columns_per_frame)
            _check_packet_fit(h, w, new_cpp, self._active_profile)
            if (
                self._pixels_per_column == h
                and self._columns_per_frame == w
                and self._active_cpp == new_cpp
                and self._fps == new_fps
                and self._beam_altitude_angles == alt
                and self._beam_azimuth_angles == az
            ):
                return True
            if self._staged_cpp != self._active_cpp and w % self._staged_cpp != 0:
                raise ValueError(
                    f"columns_per_frame ({w}) conflicts with staged columns_per_packet ({self._staged_cpp})"
                )
            if self._staged_cpp == self._active_cpp:
                self._staged_cpp = new_cpp
            self._pixels_per_column = h
            self._columns_per_frame = w
            self._active_cpp = new_cpp
            self._fps = new_fps
            self._beam_altitude_angles = alt
            self._beam_azimuth_angles = az
            self._config_rev += 1
            return True

    def _parse_transport_updates_locked(
        self, updates: Mapping[str, Any], *, base: tuple[str, int, int, str, int], client_ip: str | None
    ) -> tuple[str, int, int, str, int]:
        dest, lidar_port, imu_port, profile, cpp = base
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
        if "udp_profile_lidar" in updates and updates["udp_profile_lidar"] is not None:
            profile = validate_lidar_profile(updates["udp_profile_lidar"])
            if profile not in self._supported_profiles:
                raise ValueError(f"udp_profile_lidar {profile!r} is not supported; allowed: {self._supported_profiles}")
        if "columns_per_packet" in updates and updates["columns_per_packet"] is not None:
            cpp = _validate_cpp(updates["columns_per_packet"])
            if not self._allow_cpp_reconfig and cpp != self._active_cpp:
                raise ValueError(f"columns_per_packet reconfiguration is not supported (fixed at {self._active_cpp})")
        if lidar_port == imu_port:
            raise ValueError(f"udp_port_lidar and udp_port_imu must differ, both got {lidar_port}")
        _check_packet_fit(self._pixels_per_column, self._columns_per_frame, cpp, profile)
        return dest, lidar_port, imu_port, profile, cpp

    def _apply_config_update(
        self,
        updates: Mapping[str, Any],
        *,
        client_ip: str | None = None,
        staging: bool = False,
        reinit: bool = False,
    ) -> tuple[dict[str, Any], int]:
        if not isinstance(updates, Mapping):
            raise ValueError("config payload must be a JSON object")
        for _ in range(_MAX_PREPARE_RETRIES):
            with self._lock:
                if self._closed:
                    raise RuntimeError("ouster_udp peer is stopped")
                base = (
                    (self._staged_dest, self._staged_port_lidar, self._staged_port_imu, self._staged_profile, self._staged_cpp)
                    if staging
                    else (self._active_dest, self._active_port_lidar, self._active_port_imu, self._active_profile, self._active_cpp)
                )  # fmt: skip
                dest, lidar_port, imu_port, profile, cpp = self._parse_transport_updates_locked(
                    updates, base=base, client_ip=client_ip
                )
                if staging and not reinit:
                    self._staged_dest = dest
                    self._staged_port_lidar = lidar_port
                    self._staged_port_imu = imu_port
                    self._staged_profile, self._staged_cpp = profile, cpp
                    self._config_rev += 1
                    return self._metadata_locked(staged=True)["config_params"], self._initialization_id

                unchanged = (dest, lidar_port, imu_port) == (
                    self._active_dest,
                    self._active_port_lidar,
                    self._active_port_imu,
                )
                if unchanged:
                    fmt_changed = profile != self._active_profile or cpp != self._active_cpp
                    self._staged_dest = dest
                    self._staged_port_lidar = lidar_port
                    self._staged_port_imu = imu_port
                    self._active_profile = self._staged_profile = profile
                    self._active_cpp = self._staged_cpp = cpp
                    if reinit:
                        self._bump_init_id_locked()
                    if reinit or fmt_changed:
                        self._transport_gen += 1
                        if self._on_generation_change is not None:
                            self._on_generation_change(self._transport_gen)
                    self._config_rev += 1
                    return self._metadata_locked(staged=False)["config_params"], self._initialization_id

                rev = self._config_rev
                prepare = self._prepare_transport

            # Prepare (for example DNS resolution) outside the lock so ticks never block.
            prepared = prepare(dest, lidar_port, imu_port) if prepare is not None else None

            with self._lock:
                if self._closed:
                    raise RuntimeError("ouster_udp peer is stopped")
                if self._config_rev != rev:
                    continue
                _check_packet_fit(self._pixels_per_column, self._columns_per_frame, cpp, profile)
                next_gen = self._transport_gen + 1
                if self._commit_transport is not None:
                    self._commit_transport(prepared, dest, lidar_port, imu_port, next_gen)
                self._active_dest = dest
                self._active_port_lidar = lidar_port
                self._active_port_imu = imu_port
                self._staged_dest = dest
                self._staged_port_lidar = lidar_port
                self._staged_port_imu = imu_port
                self._active_profile = self._staged_profile = profile
                self._active_cpp = self._staged_cpp = cpp
                if reinit:
                    self._bump_init_id_locked()
                self._transport_gen = next_gen
                self._config_rev += 1
                return self._metadata_locked(staged=False)["config_params"], self._initialization_id
        raise RuntimeError("concurrent configuration updates did not settle")

    def update_config(
        self,
        updates: Mapping[str, Any],
        *,
        client_ip: str | None = None,
        staging: bool = False,
        reinit: bool = False,
    ) -> dict[str, Any]:
        """Check and apply staged or active UDP transport updates cleanly with off-lock preparation.

        When ``staging=True`` and ``reinit=False``, updates remain staged without changing live
        UDP streams until promoted by :meth:`reinitialize` or a ``reinit=True`` request. When
        ``staging=False`` (direct active update) or ``reinit=True``, resolves transport targets
        outside the lock and commits atomically under the lock.

        Raises:
            ValueError: Any transport parameter is invalid, collides, or fails endpoint resolution.
            RuntimeError: The peer stopped before the update could commit.
        """
        cfg, _ = self._apply_config_update(updates, client_ip=client_ip, staging=staging, reinit=reinit)
        return cfg

    def set_udp_dest_auto(self, client_ip: str, *, staging: bool = False) -> dict[str, Any]:
        """Point ``udp_dest`` at ``client_ip`` (active by default, or staged when ``staging=True``)."""
        return self.update_config({"udp_dest": validate_udp_dest(client_ip)}, staging=staging)

    def _bump_init_id_locked(self) -> int:
        next_id = (self._initialization_id + 1) & 0xFFFFFF
        self._initialization_id = 1 if next_id == 0 else next_id
        return self._initialization_id

    def reinitialize(self) -> int:
        """Promote staged transport to active, increment ``initialization_id``, and return the new id."""
        _, init_id = self._apply_config_update({}, staging=True, reinit=True)
        return init_id


class _OusterThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_timeout = _HTTP_REQUEST_TIMEOUT_S

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        state: OusterConfigState,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        self.ouster_state = state
        self.bind_host = str(server_address[0])
        self._conn_lock = threading.Lock()
        self._closing = False
        self._active_sockets: set[socket.socket] = set()
        self._active_threads: set[threading.Thread] = set()
        super().__init__(server_address, handler_cls)

    @property
    def closing(self) -> bool:
        with self._conn_lock:
            return self._closing

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._conn_lock:
            if self._closing:
                self.shutdown_request(request)
                return
            request.settimeout(self.request_timeout)
            self._active_sockets.add(request)
            thread = threading.Thread(
                target=self._run_request,
                args=(request, client_address),
                name="ouster-http-req",
                daemon=True,
            )
            try:
                thread.start()
            except BaseException:
                self._active_sockets.discard(request)
                self.shutdown_request(request)
                raise
            self._active_threads.add(thread)

    def _run_request(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            with self._conn_lock:
                self._active_sockets.discard(request)
                self._active_threads.discard(threading.current_thread())

    def close_active_connections(self, timeout: float = 2.0) -> None:
        with self._conn_lock:
            self._closing = True
            sockets, threads = list(self._active_sockets), list(self._active_threads)
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        deadline = time.monotonic() + timeout
        for thread in threads:
            if (left := deadline - time.monotonic()) > 0:
                thread.join(timeout=left)


class _OusterHttpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def _httpd(self) -> _OusterThreadingHTTPServer:
        return cast(_OusterThreadingHTTPServer, self.server)

    @property
    def _ouster_state(self) -> OusterConfigState:
        return self._httpd.ouster_state

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default stderr request logging."""

    def _send_json(self, status: int, payload: Any) -> None:
        if self._httpd.closing:
            self.close_connection = True
            return
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            if not self._httpd.closing:
                raise
            self.close_connection = True

    def _check_origin(self) -> bool:
        port = int(self._httpd.server_address[1])
        if origin_err := _check_origin_headers(self.headers, bind_host=self._httpd.bind_host, port=port):
            self._send_json(int(HTTPStatus.FORBIDDEN), {"error": origin_err})
            return False
        return True

    def _read_json_body(self, *, require_json_ct: bool) -> tuple[Any, int | None, str]:
        if self.headers.get("Transfer-Encoding") is not None:
            return None, int(HTTPStatus.BAD_REQUEST), "Transfer-Encoding is not supported"
        len_values = self.headers.get_all("Content-Length") or []
        if len(len_values) > 1:
            return None, int(HTTPStatus.BAD_REQUEST), "duplicate Content-Length header"
        if not len_values:
            length = 0
        else:
            raw_len = len_values[0].strip()
            if not raw_len or not raw_len.isascii() or not raw_len.isdigit():
                return None, int(HTTPStatus.BAD_REQUEST), f"invalid Content-Length header: {raw_len!r}"
            significant = raw_len.lstrip("0") or "0"
            if len(significant) > 10 or int(significant) > _MAX_HTTP_BODY_BYTES:
                return (
                    None,
                    int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
                    f"request body exceeds {_MAX_HTTP_BODY_BYTES} bytes",
                )
            length = int(significant)

        ctypes = self.headers.get_all("Content-Type") or []
        if len(ctypes) > 1:
            return None, int(HTTPStatus.UNSUPPORTED_MEDIA_TYPE), "Content-Type must be application/json"
        if (require_json_ct or length > 0 or ctypes) and (
            not ctypes or self.headers.get_content_type().lower() != "application/json"
        ):
            return None, int(HTTPStatus.UNSUPPORTED_MEDIA_TYPE), "Content-Type must be application/json"

        if length == 0:
            return {}, None, ""
        try:
            raw = self.rfile.read(length)
        except OSError:
            return None, int(HTTPStatus.BAD_REQUEST), "failed reading request body"
        if len(raw) != length:
            return None, int(HTTPStatus.BAD_REQUEST), "incomplete request body"
        try:
            parsed = json.loads(
                raw.decode("utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"unsupported JSON constant {c!r}")),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            return None, int(HTTPStatus.BAD_REQUEST), f"invalid JSON request body: {exc}"
        return parsed, None, ""

    def do_GET(self) -> None:
        if self._httpd.closing:
            self.close_connection = True
            return
        if not self._check_origin():
            return
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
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
            staging = any(v.lower() == "true" for v in query.get("staging", ()))
            self._send_json(200, state.staged_config() if staging else state.active_config())
            return
        self._send_json(404, {"error": f"unknown endpoint {path!r}"})

    def do_POST(self) -> None:
        if self._httpd.closing:
            self.close_connection = True
            return
        if not self._check_origin():
            return
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        state = self._ouster_state
        client_ip = str(self.client_address[0])

        if path == "/api/v1/sensor/config":
            body, err_code, err_msg = self._read_json_body(require_json_ct=True)
            if err_code is not None:
                self._send_json(err_code, {"error": err_msg})
                return
            if self._httpd.closing:
                self.close_connection = True
                return
            staging = any(v.lower() == "true" for v in query.get("staging", ()))
            reinit = any(v.lower() == "true" for v in query.get("reinit", ()))
            try:
                updated = state.update_config(body, client_ip=client_ip, staging=staging, reinit=reinit)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(503, {"error": str(exc)})
                return
            self._send_json(200, updated)
            return

        if path == "/api/v1/sensor/cmd/set_udp_dest_auto":
            _body, err_code, err_msg = self._read_json_body(require_json_ct=False)
            if err_code is not None:
                self._send_json(err_code, {"error": err_msg})
                return
            if self._httpd.closing:
                self.close_connection = True
                return
            try:
                updated = state.set_udp_dest_auto(client_ip, staging=False)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(503, {"error": str(exc)})
                return
            self._send_json(200, updated)
            return

        if path == "/api/v1/sensor/cmd/reinitialize":
            _body, err_code, err_msg = self._read_json_body(require_json_ct=False)
            if err_code is not None:
                self._send_json(err_code, {"error": err_msg})
                return
            if self._httpd.closing:
                self.close_connection = True
                return
            try:
                init_id = state.reinitialize()
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(503, {"error": str(exc)})
                return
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
        """Close active HTTP clients, shut down the server, and join every request thread. Idempotent."""
        httpd, self._httpd = self._httpd, None
        thread, self._thread = self._thread, None
        if httpd is not None:
            try:
                httpd.close_active_connections()
                with contextlib.suppress(OSError):
                    httpd.shutdown()
                if thread is not None and thread.ident is not None:
                    thread.join(timeout=_JOIN_TIMEOUT_S)
                httpd.close_active_connections()
            finally:
                with contextlib.suppress(OSError):
                    httpd.server_close()
        elif thread is not None and thread.ident is not None:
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
    if cmd == "get_config_param active":
        return json.dumps(state.active_config())
    if cmd == "get_config_param staged":
        return json.dumps(state.staged_config())
    if cmd == "get_metadata":
        return json.dumps(state.metadata())
    if cmd == "set_udp_dest_auto":
        try:
            state.set_udp_dest_auto(client_ip, staging=True)
        except (ValueError, RuntimeError) as exc:
            return f"error: {exc}"
        return "set_udp_dest_auto"
    if cmd == "reinitialize":
        try:
            state.reinitialize()
        except (ValueError, RuntimeError) as exc:
            return f"error: {exc}"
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
            state.update_config({key: parsed}, client_ip=client_ip, staging=True)
        except (ValueError, RuntimeError) as exc:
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
        read_closed: set[socket.socket] = set()

        def drop(conn: socket.socket) -> None:
            clients.pop(conn, None)
            read_closed.discard(conn)
            with contextlib.suppress(OSError):
                conn.close()

        try:
            while not self._stop_event.is_set():
                rlist: list[Any] = [wake_r, server]
                rlist.extend(
                    c
                    for c, (_ip, _rbuf, wbuf) in clients.items()
                    if c not in read_closed and len(wbuf) < _MAX_TCP_WRITE_BUF
                )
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
                        # Keep half-closed connections alive until pending replies finish draining.
                        if wbuf:
                            read_closed.add(conn)
                        else:
                            drop(conn)
                        continue
                    rbuf.extend(chunk)
                    if len(rbuf) > _MAX_TCP_LINE_BYTES and b"\n" not in rbuf:
                        prefix = bytes(rbuf[:16]).decode("utf-8", errors="replace").lstrip().upper()
                        if prefix.startswith(_HTTP_SMUGGLE_PREFIXES):
                            drop(conn)
                            continue
                        err_reply = b"error: command too long\n"
                        if len(wbuf) + len(err_reply) > _MAX_TCP_WRITE_BUF:
                            drop(conn)
                            continue
                        wbuf.extend(err_reply)
                        rbuf.clear()
                        read_closed.add(conn)
                        continue
                    dropped = False
                    while (nl := rbuf.find(b"\n")) != -1:
                        raw_line = bytes(rbuf[:nl]).rstrip(b"\r")
                        del rbuf[: nl + 1]
                        text = raw_line.decode("utf-8", errors="replace")
                        upper = text.lstrip().upper()
                        # Drop browser HTTP smuggling attempts immediately before parsing later lines.
                        if upper.startswith(_HTTP_SMUGGLE_PREFIXES) or "HTTP/" in upper:
                            drop(conn)
                            dropped = True
                            break
                        reply_text = handle_tcp_command(text, self._state, client_ip)
                        reply_bytes = reply_text.encode("utf-8") + b"\n"
                        if len(wbuf) + len(reply_bytes) > _MAX_TCP_WRITE_BUF:
                            drop(conn)
                            dropped = True
                            break
                        wbuf.extend(reply_bytes)
                        if reply_text.startswith("error:"):
                            # Close invalid protocol sessions after flushing the single error line.
                            rbuf.clear()
                            read_closed.add(conn)
                            break
                    if dropped:
                        continue
                for conn in list(writable):
                    if conn not in clients:
                        continue
                    _ip, _rbuf, wbuf = clients[conn]
                    if not wbuf:
                        if conn in read_closed:
                            drop(conn)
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
                        if not wbuf and conn in read_closed:
                            drop(conn)
        except OSError as exc:
            if not self._stop_event.is_set():
                self._error = f"ouster TCP server failed: {exc}"
        finally:
            for conn in list(clients):
                drop(conn)


class OusterUdpServer:
    """Standalone Ouster Firmware 3.x HTTP metadata and UDP lidar packet server.

    Composes :class:`OusterConfigState` and :class:`OusterHttpServer` with an outbound UDP socket,
    propagating ``udp_profile_lidar`` (single- or dual-return) to both metadata endpoints and
    packed lidar datagrams.
    """

    def __init__(
        self, *, udp_dest: str = "127.0.0.1", udp_port_lidar: int = 7502, udp_port_imu: int = 7503,
        http_host: str = "127.0.0.1", http_port: int = 0, udp_profile_lidar: str = LIDAR_PROFILE,
        pixels_per_column: int = 64, columns_per_frame: int = 1024, columns_per_packet: int = COLUMNS_PER_PACKET,
        fps: int = 10, prod_line: str = DEFAULT_PROD_LINE, prod_sn: str = DEFAULT_PROD_SN,
    ) -> None:  # fmt: skip
        self._scan_lock, self._tx_lock, self._target, self._tx_gen = threading.Lock(), threading.Lock(), None, 0
        self._sock: socket.socket | None = None
        self._sock_family: int | None = None
        self._frame_id = 0
        self._state = OusterConfigState(
            udp_dest=udp_dest, udp_port_lidar=udp_port_lidar, udp_port_imu=udp_port_imu, prod_line=prod_line,
            prod_sn=prod_sn, pixels_per_column=pixels_per_column, columns_per_frame=columns_per_frame,
            columns_per_packet=columns_per_packet, fps=fps, udp_profile_lidar=udp_profile_lidar,
            supported_profiles=LIDAR_PROFILES, allow_columns_per_packet_reconfig=True,
            prepare_transport=self._prepare_udp_target, commit_transport=self._commit_udp_target,
            on_generation_change=self._on_generation_change,
        )  # fmt: skip
        self._http = OusterHttpServer(
            validate_udp_dest(http_host), validate_port(http_port, name="http_port", allow_zero=True), self._state
        )

    @staticmethod
    def _prepare_udp_target(dest: str, lidar_port: int, _imu_port: int) -> tuple[int, Any]:
        try:
            family, _, _, _, sockaddr = socket.getaddrinfo(dest, lidar_port, type=socket.SOCK_DGRAM)[0]
        except OSError as exc:
            raise ValueError(f"failed resolving udp_dest {dest!r}: {exc}") from exc
        return family, sockaddr

    def _commit_udp_target(self, prepared: Any, _dest: str, _lidar_port: int, _imu_port: int, gen: int) -> None:
        with self._tx_lock:
            self._target, self._tx_gen = prepared, gen

    def _on_generation_change(self, gen: int) -> None:
        with self._tx_lock:
            self._tx_gen = gen

    @property
    def state(self) -> OusterConfigState:
        """Shared configuration and metadata state."""
        return self._state

    @property
    def udp_profile_lidar(self) -> str:
        """Active Ouster lidar UDP packet profile."""
        return self._state.udp_profile_lidar

    @property
    def bound_http_port(self) -> int:
        """Bound TCP port of the HTTP metadata and configuration server."""
        return self._http.bound_port

    def start(self) -> None:
        """Open the outbound UDP socket and start the HTTP metadata server. Idempotent."""
        if self.alive():
            return
        self.stop()
        self._state.reopen()
        try:
            dest, lidar_port, _, _, _, _, _, gen = self._state.send_snapshot()
            family, sockaddr = self._prepare_udp_target(dest, lidar_port, 0)
            sock = socket.socket(family, socket.SOCK_DGRAM)
            with self._tx_lock:
                self._sock, self._sock_family, self._target, self._tx_gen = sock, family, (family, sockaddr), gen
            self._http.start()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Stop the HTTP server and close the outbound UDP socket. Idempotent."""
        self._state.close()
        self._http.stop()
        with self._tx_lock:
            sock, self._sock, self._sock_family, self._target = self._sock, None, None, None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

    def alive(self) -> bool:
        """Return whether the HTTP server and UDP socket are open."""
        with self._tx_lock:
            has_sock = self._sock is not None
        return has_sock and self._http.alive()

    def send_scan(self, scan: LidarScan, *, columns_per_packet: int | None = None) -> list[bytes]:
        """Pack ``scan`` under the active profile/grouping and send datagrams if the config generation still matches."""
        if not self.alive():
            raise RuntimeError("OusterUdpServer is not started")
        with self._scan_lock:
            _, _, _, init_id, prod_sn_int, profile, active_cpp, gen = self._state.send_snapshot()
            eff_cpp = active_cpp if columns_per_packet is None else _validate_cpp(columns_per_packet)
            ranges_cw, col_ts_cw, intensity_cw, near_ir_cw, beam_alt, beam_az = normalize_scan_to_cw(
                scan, columns_per_packet=eff_cpp
            )
            h, w = ranges_cw.shape
            _check_packet_fit(h, w, eff_cpp, profile)
            r2_cw, i2_cw, s2_cw = (
                _normalize_dual_cw(scan, h, w) if profile == LIDAR_PROFILE_DUAL else (None, None, None)
            )
            next_frame_id = (self._frame_id + 1) & 0xFFFF
            packets = _pack_normalized_lidar_packets(
                ranges_cw, col_ts_cw, intensity_cw, near_ir_cw, frame_id=next_frame_id, init_id=init_id,
                prod_sn=prod_sn_int, columns_per_packet=eff_cpp, udp_profile_lidar=profile,
                ranges2_cw=r2_cw, intensities2_cw=i2_cw, signals2_cw=s2_cw,
            )  # fmt: skip
            if not self._state.update_geometry(
                pixels_per_column=h, columns_per_frame=w, beam_altitude_angles=beam_alt, beam_azimuth_angles=beam_az,
                columns_per_packet=eff_cpp, expected_generation=gen,
            ):  # fmt: skip
                return []
            with self._tx_lock:
                if self._sock is None or self._target is None or self._tx_gen != gen:
                    return []
                family, sockaddr = self._target
                if self._sock_family != family:
                    new_sock = socket.socket(family, socket.SOCK_DGRAM)
                    old_sock, self._sock, self._sock_family = self._sock, new_sock, family
                    with contextlib.suppress(OSError):
                        old_sock.close()
                for idx, pkt in enumerate(packets):
                    self._sock.sendto(pkt, sockaddr)
                    if idx == 0:
                        self._frame_id = next_frame_id
            return packets

    def __enter__(self) -> OusterUdpServer:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


__all__ = [
    "METADATA_SECTIONS",
    "OusterConfigState",
    "OusterHttpServer",
    "OusterTcpServer",
    "OusterUdpServer",
    "handle_tcp_command",
    "is_loopback_host",
    "validate_port",
    "validate_udp_dest",
]
