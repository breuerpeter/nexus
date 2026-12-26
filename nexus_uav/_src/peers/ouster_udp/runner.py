"""Pure-Python Ouster OS1 User Datagram Protocol (UDP) streaming peer on the ``Peer`` contract.

Consumes wired ``lidar`` (:class:`~nexus_uav.PointCloud` with :class:`~nexus_uav.LidarScan`) and
optional Inertial Measurement Unit (IMU) ``imu`` (:class:`~nexus_uav.ImuSample`) signals from the
tick loop, streams Firmware 3.x UDP packets without blocking ticks, exposes Hypertext Transfer
Protocol (HTTP) and optional legacy Transmission Control Protocol (TCP) configuration servers, and
supports live link fault injection on ``ouster_lidar`` and ``ouster_imu``.
"""

from __future__ import annotations

import contextlib
import heapq
import math
import os
import random
import socket
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.schema import LidarScan
from nexus_uav._src.peers.instance import port_free

from .protocol import (
    DEFAULT_PROD_LINE,
    DEFAULT_PROD_SN,
    _pack_normalized_lidar_packets,
    normalize_scan_to_cw,
    pack_imu_packet,
    parse_prod_sn,
)
from .server import OusterConfigState, OusterHttpServer, OusterTcpServer, validate_port, validate_udp_dest

NAME = "ouster_udp"
"""Peer folder name and schema peer identifier."""
DEFAULT_UDP_DEST = "127.0.0.1"
"""Default destination address for outbound lidar and Inertial Measurement Unit (IMU) UDP packets."""
DEFAULT_LIDAR_PORT = 7502
"""Default base UDP destination port for lidar packets at instance 0."""
DEFAULT_IMU_PORT = 7503
"""Default base UDP destination port for IMU packets at instance 0."""
DEFAULT_HTTP_PORT = 7580
"""Default base TCP port for the Firmware 3.x HTTP metadata and configuration server at instance 0."""
DEFAULT_TCP_PORT = 7501
"""Default base TCP port for the optional legacy Ouster command server at instance 0 (0 disables)."""
DEFAULT_BIND_HOST = "127.0.0.1"
"""Default bind host for the peer's HTTP and optional legacy TCP listeners."""

_SIGNAL_LIDAR = "lidar"
_SIGNAL_IMU = "imu"
_UDP_SNDBUF_BYTES = 4 * 1024 * 1024
_BURST_PACE_THRESHOLD_BYTES = 131_072
_BURST_PACKET_SPACING_S = 0.00015
_MAX_QUEUED_PACKETS = 4096
_JOIN_TIMEOUT_S = 5.0
_IMU_SEED_MASK = 0x517CC1B7


def _check_instance_port(base_port: int, instance: int, *, name: str, allow_zero: bool = False) -> int:
    """Check ``base_port`` and non-negative ``instance`` and return ``base_port + instance`` (or 0)."""
    if isinstance(instance, bool) or not isinstance(instance, int) or instance < 0:
        raise ValueError(f"instance must be a non-negative integer, got {instance!r}")
    checked = validate_port(base_port, name=name, allow_zero=allow_zero)
    if checked == 0:
        return 0
    effective = checked + instance
    if effective > 65535:
        raise ValueError(f"{name} + instance must not exceed 65535, got {checked} + {instance} = {effective}")
    return effective


def _check_inputs(inputs: Mapping[str, tuple[str, ...]] | None, *, require_lidar: bool) -> dict[str, tuple[str, ...]]:
    """Check wired ``lidar`` (1 writer when required) and optional ``imu`` (at most 1 writer) inputs."""
    resolved = {str(k): tuple(str(w) for w in v) for k, v in (inputs or {}).items()}
    lidar_writers = resolved.get(_SIGNAL_LIDAR, ())
    if require_lidar and len(lidar_writers) != 1:
        msg = (
            "NexusOusterUdpAPI wires no lidar input; author one nexus:inputs:lidar relationship"
            if not lidar_writers
            else f"NexusOusterUdpAPI supports one wired lidar input, got {len(lidar_writers)}"
        )
        raise ValueError(msg)
    if not require_lidar and len(lidar_writers) > 1:
        raise ValueError(f"NexusOusterUdpAPI supports one wired lidar input, got {len(lidar_writers)}")
    imu_writers = resolved.get(_SIGNAL_IMU, ())
    if len(imu_writers) > 1:
        raise ValueError(f"NexusOusterUdpAPI supports at most one wired imu input, got {len(imu_writers)}")
    return resolved


def _authored_attr(prim: Any, name: str) -> Any:
    """Return the authored value of ``name`` on a Universal Scene Description (USD) prim, or ``None``."""
    attr = prim.GetAttribute(name)
    if not attr or not attr.HasAuthoredValueOpinion():
        return None
    return attr.Get()


def _read_lidar_intrinsics_from_stage(stage: Any, prim_path: str) -> dict[str, Any]:
    """Read optional ``OmniLidar`` beam geometry directly from ``stage`` without importing vehicle modules."""
    if stage is None or not prim_path:
        return {}
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        return {}
    out: dict[str, Any] = {}
    n_channels = _authored_attr(prim, "omni:sensor:Core:numberOfChannels")
    el_raw = _authored_attr(prim, "omni:sensor:Core:emitterState:s001:elevationDeg")
    az_raw = _authored_attr(prim, "omni:sensor:Core:emitterState:s001:azimuthDeg")
    start_az_raw = _authored_attr(prim, "omni:sensor:Core:startAzimuthOffsetDeg")
    report_hz = _authored_attr(prim, "omni:sensor:Core:reportRateBaseHz")
    scan_hz = _authored_attr(prim, "omni:sensor:Core:scanRateBaseHz")
    rate_hz = _authored_attr(prim, "nexus:rate")

    channels: int | None = int(n_channels) if n_channels is not None else None
    if el_raw is not None:
        elev = [float(v) for v in np.asarray(el_raw, dtype=np.float64).reshape(-1)]
        if elev:
            out["beam_altitude_angles"] = elev
            channels = len(elev)
    start_az = 0.0 if start_az_raw is None else float(start_az_raw)
    if az_raw is not None:
        az_off = [float(v) for v in np.asarray(az_raw, dtype=np.float64).reshape(-1)]
        if az_off:
            out["beam_azimuth_angles"] = [-(start_az + off) for off in az_off]
            if channels is None:
                channels = len(az_off)
    elif start_az != 0.0 and channels is not None:
        out["beam_azimuth_angles"] = [-start_az] * channels
    if channels is not None and channels > 0:
        out["pixels_per_column"] = channels

    if report_hz is not None and scan_hz is not None:
        r_hz, s_hz = float(report_hz), float(scan_hz)
        if math.isfinite(r_hz) and math.isfinite(s_hz) and r_hz > 0.0 and s_hz > 0.0:
            cols = max(1, round(r_hz / s_hz))
            if cols >= 16 and cols % 16 == 0:
                out["columns_per_frame"] = cols
    if rate_hz is not None and math.isfinite(float(rate_hz)) and float(rate_hz) > 0.0:
        out["fps"] = max(1, round(float(rate_hz)))
    elif scan_hz is not None and math.isfinite(float(scan_hz)) and float(scan_hz) > 0.0:
        out["fps"] = max(1, round(float(scan_hz)))
    return out


class _UdpFaultSender:
    """Thread-safe outbound UDP datagram sender implementing the ``LinkFaultRelay`` fault interface.

    Supports live :meth:`cut`, :meth:`restore`, :meth:`set_delay_ms`, :meth:`set_drop_rate`, and
    :meth:`set_rate_kbps` while allowing runtime destination changes from HTTP or TCP config commands
    without altering the relay object identity registered in ``SessionRunner``.
    """

    is_stream = False

    def __init__(self, dest: tuple[str, int], *, seed: int = 0, name: str = "ouster-udp-link") -> None:
        self.name = name
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._dest: tuple[str, int] = dest
        self._sock: socket.socket | None = None
        self._cut = False
        self._delay_s = 0.0
        self._drop_rate = 0.0
        self._rate_bps: float | None = None
        self._next_send_t = 0.0
        self._rng = random.Random(seed)
        self._heap: list[tuple[float, int, bytes, tuple[str, int]]] = []
        self._seq = 0
        self._stop = False
        self._worker: threading.Thread | None = None

    @property
    def is_cut(self) -> bool:
        with self._lock:
            return self._cut

    @property
    def delay_ms(self) -> float:
        with self._lock:
            return self._delay_s * 1000.0

    @property
    def drop_rate(self) -> float:
        with self._lock:
            return self._drop_rate

    @property
    def rate_kbps(self) -> float | None:
        with self._lock:
            return None if self._rate_bps is None else self._rate_bps * 8.0 / 1000.0

    def set_socket(self, sock: socket.socket | None) -> None:
        with self._cond:
            self._sock = sock
            if sock is not None:
                self._stop = False
            self._cond.notify_all()

    def set_destination(self, host: str, port: int) -> None:
        with self._lock:
            self._dest = (host, int(port))

    def cut(self) -> None:
        with self._cond:
            self._cut = True
            self._heap.clear()
            self._next_send_t = 0.0
            self._cond.notify_all()

    def restore(self) -> None:
        with self._cond:
            self._cut = False
            self._cond.notify_all()

    def set_delay_ms(self, ms: float) -> None:
        if isinstance(ms, bool) or not isinstance(ms, int | float) or not math.isfinite(ms) or ms < 0.0:
            raise ValueError(f"delay must be finite and non-negative, got {ms!r}")
        with self._cond:
            self._delay_s = float(ms) / 1000.0
            self._cond.notify_all()

    def set_drop_rate(self, rate: float) -> None:
        if (
            isinstance(rate, bool)
            or not isinstance(rate, int | float)
            or not math.isfinite(rate)
            or not 0.0 <= rate <= 1.0
        ):
            raise ValueError(f"drop rate must be in [0.0, 1.0], got {rate!r}")
        with self._cond:
            self._drop_rate = float(rate)

    def set_rate_kbps(self, kbps: float | None) -> None:
        if kbps is not None and (
            isinstance(kbps, bool) or not isinstance(kbps, int | float) or not math.isfinite(kbps) or kbps <= 0.0
        ):
            raise ValueError(f"rate_kbps must be positive and finite (or None), got {kbps!r}")
        with self._cond:
            self._rate_bps = None if kbps is None else float(kbps) * 1000.0 / 8.0
            if self._rate_bps is None:
                self._next_send_t = 0.0
            self._cond.notify_all()

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop = False
        worker = threading.Thread(target=self._drain_loop, name=self.name, daemon=True)
        self._worker = worker
        worker.start()

    def send(self, payload: bytes) -> None:
        """Send one UDP datagram honoring active cut, drop, delay, and rate-limit faults."""
        direct: tuple[socket.socket, tuple[str, int]] | None = None
        with self._cond:
            sock = self._sock
            if sock is None or self._cut:
                return
            if self._drop_rate > 0.0 and self._rng.random() < self._drop_rate:
                return
            dest = self._dest
            if self._delay_s == 0.0 and self._rate_bps is None and not self._heap:
                direct = (sock, dest)
            else:
                now = time.monotonic()
                due = now + self._delay_s
                if self._rate_bps is not None:
                    due = max(due, self._next_send_t)
                    self._next_send_t = due + max(len(payload), 1) / self._rate_bps
                if len(self._heap) >= _MAX_QUEUED_PACKETS:
                    heapq.heappop(self._heap)
                self._seq += 1
                heapq.heappush(self._heap, (due, self._seq, payload, dest))
                self._ensure_worker_locked()
                self._cond.notify_all()
        if direct is not None:
            sock_ref, target = direct
            with contextlib.suppress(OSError):
                sock_ref.sendto(payload, target)

    def send_batch(self, payloads: list[bytes]) -> None:
        """Send a sequence of UDP datagrams, micro-pacing large bursts to avoid loopback buffer drops."""
        if not payloads:
            return
        total_bytes = sum(len(p) for p in payloads)
        if len(payloads) == 1 or total_bytes <= _BURST_PACE_THRESHOLD_BYTES:
            for payload in payloads:
                self.send(payload)
            return
        with self._cond:
            if self._sock is None or self._cut:
                return
            dest = self._dest
            now = time.monotonic()
            base_due = max(now + self._delay_s, self._next_send_t)
            for idx, payload in enumerate(payloads):
                if self._drop_rate > 0.0 and self._rng.random() < self._drop_rate:
                    continue
                if self._rate_bps is not None:
                    due = max(now + self._delay_s, self._next_send_t)
                    self._next_send_t = due + max(len(payload), 1) / self._rate_bps
                else:
                    due = base_due + idx * _BURST_PACKET_SPACING_S
                    self._next_send_t = due + _BURST_PACKET_SPACING_S
                if len(self._heap) >= _MAX_QUEUED_PACKETS:
                    heapq.heappop(self._heap)
                self._seq += 1
                heapq.heappush(self._heap, (due, self._seq, payload, dest))
            self._ensure_worker_locked()
            self._cond.notify_all()

    def _drain_loop(self) -> None:
        while True:
            item: tuple[socket.socket, bytes, tuple[str, int]] | None = None
            with self._cond:
                while not self._stop:
                    if not self._heap:
                        self._cond.wait(timeout=0.25)
                        continue
                    due, _seq, payload, dest = self._heap[0]
                    wait = due - time.monotonic()
                    if wait > 0.0:
                        self._cond.wait(timeout=min(wait, 0.25))
                        continue
                    heapq.heappop(self._heap)
                    if not self._cut and self._sock is not None:
                        item = (self._sock, payload, dest)
                    break
                if self._stop:
                    return
            if item is not None:
                sock_ref, payload, dest = item
                with contextlib.suppress(OSError):
                    sock_ref.sendto(payload, dest)

    def stop(self) -> None:
        """Stop any deferred-send worker thread, clear queued packets, and detach the socket."""
        with self._cond:
            self._stop = True
            self._sock = None
            self._heap.clear()
            self._next_send_t = 0.0
            worker, self._worker = self._worker, None
            self._cond.notify_all()
        if worker is not None and worker.ident is not None:
            worker.join(timeout=_JOIN_TIMEOUT_S)


def _make_instance_probe(
    http_port: int, tcp_port: int, lidar_port: int, imu_port: int, bind_host: str = DEFAULT_BIND_HOST
) -> Callable[[int], bool]:
    def instance_free(instance: int) -> bool:
        try:
            eff_http = _check_instance_port(http_port, instance, name="http_port")
            eff_tcp = _check_instance_port(tcp_port, instance, name="tcp_port", allow_zero=True)
            _check_instance_port(lidar_port, instance, name="lidar_port")
            _check_instance_port(imu_port, instance, name="imu_port")
        except ValueError:
            return False
        if not port_free(bind_host, eff_http, proto="tcp"):
            return False
        if eff_tcp > 0 and not port_free(bind_host, eff_tcp, proto="tcp"):
            return False
        return True

    return instance_free


class _InstanceFreeDescriptor:
    def __get__(self, obj: OusterUdpPeer | None, owner: type[OusterUdpPeer] | None = None) -> Callable[[int], bool]:
        if obj is None:
            return _make_instance_probe(DEFAULT_HTTP_PORT, DEFAULT_TCP_PORT, DEFAULT_LIDAR_PORT, DEFAULT_IMU_PORT)
        return _make_instance_probe(
            obj.base_http_port,
            obj.base_tcp_port,
            obj.base_lidar_port,
            obj.base_imu_port,
            obj.bind_host,
        )


class OusterUdpPeer:
    """Pure-Python Ouster OS1 UDP lidar and IMU streaming peer with HTTP and legacy TCP servers.

    Publishes ``ouster_http``, ``ouster_lidar``, ``ouster_imu``, and (when ``tcp_port > 0``)
    ``ouster_tcp`` through :meth:`ports`, so pass-two peers such as :class:`~nexus_uav.app_container.AppContainerPeer`
    discover live endpoints automatically. Exposes ``ouster_lidar`` and ``ouster_imu`` relays via
    :meth:`fault_links` for ``sim.inject(...)`` cuts, drops, latency, and rate limiting.

    Args:
        udp_dest: Initial destination IP address or hostname for lidar and IMU UDP packets.
        lidar_port: Base destination UDP port for lidar packets at instance 0 (offset by ``+ instance``).
        imu_port: Base destination UDP port for IMU packets at instance 0 (offset by ``+ instance``).
        http_port: Base TCP port for the Firmware 3.x HTTP server at instance 0 (offset by ``+ instance``).
        tcp_port: Base TCP port for the legacy Ouster command server at instance 0 (offset by ``+ instance``;
            ``0`` disables the TCP command server).
        prod_line: Product line identifier reported in ``sensor_info`` (default ``"OS-1-64"``).
        prod_sn: Decimal serial number reported in ``sensor_info`` and packet headers.
        bind_host: Local bind address for the HTTP and optional legacy TCP listeners (default ``"127.0.0.1"``).
        instance: Run instance index offsetting ports.
        log_dir: Optional run output directory.
        inputs: Optional mapping of wired signal names to writer instance names.
        seed: Deterministic random seed for datagram drop faults.
        initial_intrinsics: Optional initial ``OmniLidar`` beam geometry before the first scan arrives.
        pin: Optional resolved peer pin (unused by this pure-Python peer).
        **run: Extra run context values ignored by this peer.
    """

    name = NAME
    clock = "on_request"
    static_ports = True
    instance_free = _InstanceFreeDescriptor()

    @classmethod
    def instance_free_for(cls, attrs: Mapping[str, Any]) -> Callable[[int], bool]:
        """Return an instance-availability predicate probing authored listener ports from ``attrs``."""
        http_port = _check_instance_port(attrs.get("http_port", DEFAULT_HTTP_PORT), 0, name="http_port")
        tcp_port = _check_instance_port(attrs.get("tcp_port", DEFAULT_TCP_PORT), 0, name="tcp_port", allow_zero=True)
        lidar_port = _check_instance_port(attrs.get("lidar_port", DEFAULT_LIDAR_PORT), 0, name="lidar_port")
        imu_port = _check_instance_port(attrs.get("imu_port", DEFAULT_IMU_PORT), 0, name="imu_port")
        return _make_instance_probe(http_port, tcp_port, lidar_port, imu_port)

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> OusterUdpPeer:
        """Construct the Ouster UDP peer from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        _check_inputs(ctx.inputs, require_lidar=True)
        lidar_prim = ctx.inputs[_SIGNAL_LIDAR][0]
        intrinsics = _read_lidar_intrinsics_from_stage(ctx.stage, lidar_prim)
        return cls(
            **attrs,
            instance=ctx.run_instance,
            log_dir=ctx.run_dir,
            inputs=ctx.input_names,
            seed=ctx.seed,
            initial_intrinsics=intrinsics,
        )

    def __init__(
        self,
        *,
        udp_dest: str = DEFAULT_UDP_DEST,
        lidar_port: int = DEFAULT_LIDAR_PORT,
        imu_port: int = DEFAULT_IMU_PORT,
        http_port: int = DEFAULT_HTTP_PORT,
        tcp_port: int = DEFAULT_TCP_PORT,
        prod_line: str = DEFAULT_PROD_LINE,
        prod_sn: str = DEFAULT_PROD_SN,
        bind_host: str = DEFAULT_BIND_HOST,
        instance: int = 0,
        log_dir: str | os.PathLike[str] | None = None,
        inputs: Mapping[str, tuple[str, ...]] | None = None,
        seed: int = 0,
        initial_intrinsics: Mapping[str, Any] | None = None,
        pin: Any = None,
        **run: Any,
    ) -> None:
        del pin, run
        self.base_lidar_port = validate_port(lidar_port, name="lidar_port")
        self.base_imu_port = validate_port(imu_port, name="imu_port")
        self.base_http_port = validate_port(http_port, name="http_port")
        self.base_tcp_port = validate_port(tcp_port, name="tcp_port", allow_zero=True)
        eff_lidar = _check_instance_port(self.base_lidar_port, instance, name="lidar_port")
        eff_imu = _check_instance_port(self.base_imu_port, instance, name="imu_port")
        eff_http = _check_instance_port(self.base_http_port, instance, name="http_port")
        eff_tcp = _check_instance_port(self.base_tcp_port, instance, name="tcp_port", allow_zero=True)
        self.instance = instance
        if eff_lidar == eff_imu:
            raise ValueError(f"lidar_port and imu_port must differ, both resolved to {eff_lidar}")
        if eff_tcp > 0 and eff_tcp == eff_http:
            raise ValueError(f"http_port and tcp_port must differ, both resolved to {eff_http}")

        self.bind_host = validate_udp_dest(bind_host)
        self.http_port = eff_http
        self.tcp_port = eff_tcp
        self.prod_line = prod_line.strip() if isinstance(prod_line, str) else ""
        self.prod_sn = prod_sn.strip() if isinstance(prod_sn, str) else ""
        parse_prod_sn(self.prod_sn)
        self.inputs = _check_inputs(inputs, require_lidar=inputs is not None)
        self.log_dir = Path(log_dir) if log_dir is not None else None

        checked_dest = validate_udp_dest(udp_dest)
        self._lidar_sender = _UdpFaultSender(
            (checked_dest, eff_lidar),
            seed=int(seed),
            name=f"ouster-lidar-{self.instance}",
        )
        self._imu_sender = _UdpFaultSender(
            (checked_dest, eff_imu),
            seed=int(seed) ^ _IMU_SEED_MASK,
            name=f"ouster-imu-{self.instance}",
        )

        init_kw: dict[str, Any] = dict(initial_intrinsics or ())
        self._state = OusterConfigState(
            udp_dest=checked_dest,
            udp_port_lidar=eff_lidar,
            udp_port_imu=eff_imu,
            prod_line=self.prod_line,
            prod_sn=self.prod_sn,
            pixels_per_column=int(init_kw.get("pixels_per_column", 64)),
            columns_per_frame=int(init_kw.get("columns_per_frame", 1024)),
            fps=int(init_kw.get("fps", 10)),
            beam_altitude_angles=init_kw.get("beam_altitude_angles"),
            beam_azimuth_angles=init_kw.get("beam_azimuth_angles"),
            on_config_changed=self._on_config_changed,
        )
        self._udp_sock: socket.socket | None = None
        self._http_server: OusterHttpServer | None = None
        self._tcp_server: OusterTcpServer | None = None
        self._frame_id = 0
        self._last_imu_time: float | None = None
        self._error: str | None = None

    def _on_config_changed(self, udp_dest: str, lidar_port: int, imu_port: int) -> None:
        self._lidar_sender.set_destination(udp_dest, lidar_port)
        self._imu_sender.set_destination(udp_dest, imu_port)

    @property
    def udp_dest(self) -> str:
        """Current destination IP or hostname for outbound lidar and IMU UDP packets."""
        return self._state.transport()[0]

    @property
    def lidar_port(self) -> int:
        """Current destination UDP port for outbound lidar packets."""
        return self._state.transport()[1]

    @property
    def imu_port(self) -> int:
        """Current destination UDP port for outbound IMU packets."""
        return self._state.transport()[2]

    @property
    def config_state(self) -> OusterConfigState:
        """Thread-safe configuration and metadata state backing the HTTP and TCP servers."""
        return self._state

    def ports(self) -> dict[str, dict[str, Any]]:
        """Return published endpoints for HTTP metadata, lidar/IMU UDP streams, and optional TCP."""
        dest, lidar_p, imu_p = self._state.transport()
        out: dict[str, dict[str, Any]] = {
            "ouster_http": {
                "protocol": "tcp",
                "host": self.bind_host,
                "port": self.http_port,
                "faultable": False,
            },
            "ouster_lidar": {
                "protocol": "udp",
                "host": dest,
                "port": lidar_p,
                "direction": "push",
            },
            "ouster_imu": {
                "protocol": "udp",
                "host": dest,
                "port": imu_p,
                "direction": "push",
            },
        }
        if self.tcp_port > 0:
            out["ouster_tcp"] = {
                "protocol": "tcp",
                "host": self.bind_host,
                "port": self.tcp_port,
                "faultable": False,
            }
        return out

    def fault_links(self) -> dict[str, Any]:
        """Expose faultable datagram relays for ``ouster_lidar`` and ``ouster_imu``."""
        return {
            "ouster_lidar": self._lidar_sender,
            "ouster_imu": self._imu_sender,
        }

    def artifacts(self) -> dict[str, str]:
        return {}

    def errors(self) -> list[str]:
        """Return any fatal server error recorded before exit."""
        errs: list[str] = []
        if self._error is not None:
            errs.append(self._error)
        if self._tcp_server is not None and self._tcp_server.error is not None:
            errs.append(self._tcp_server.error)
        return errs

    def start(self) -> None:
        """Open the outbound UDP socket and start the HTTP and optional legacy TCP servers. Idempotent."""
        if self.alive():
            return
        self.stop()
        self._error = None
        try:
            family = socket.AF_INET6 if ":" in self.udp_dest else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_DGRAM)
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _UDP_SNDBUF_BYTES)
            sock.setblocking(False)
            self._udp_sock = sock
            self._lidar_sender.set_socket(sock)
            self._imu_sender.set_socket(sock)

            http_server = OusterHttpServer(self.bind_host, self.http_port, self._state)
            self._http_server = http_server
            http_server.start()

            if self.tcp_port > 0:
                tcp_server = OusterTcpServer(self.bind_host, self.tcp_port, self._state)
                self._tcp_server = tcp_server
                tcp_server.start()

            logger.info(
                f"ouster_udp: HTTP {self.bind_host}:{self.http_port}, "
                f"UDP -> {self.udp_dest}:{self.lidar_port} (lidar) / {self.imu_port} (imu)"
                + (f", TCP {self.bind_host}:{self.tcp_port}" if self.tcp_port > 0 else "")
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Shut down the HTTP server, optional TCP server, fault workers, and UDP socket. Idempotent."""
        with contextlib.ExitStack() as stack:
            if (sock := self._udp_sock) is not None:
                self._udp_sock = None
                stack.callback(self._close_socket, sock)
            stack.callback(self._imu_sender.stop)
            stack.callback(self._lidar_sender.stop)
            if (tcp := self._tcp_server) is not None:
                self._tcp_server = None
                stack.callback(tcp.stop)
            if (http := self._http_server) is not None:
                self._http_server = None
                stack.callback(http.stop)

    close = stop

    @staticmethod
    def _close_socket(sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.close()

    def alive(self) -> bool:
        """Return whether the UDP socket, HTTP server, and optional TCP server are running."""
        if self._udp_sock is None or self._http_server is None or not self._http_server.alive():
            return False
        if self.tcp_port > 0 and (self._tcp_server is None or not self._tcp_server.alive()):
            return False
        return True

    def take(self, signal: str, writer: str, value: Any) -> None:
        """Consume one wired ``lidar`` scan or ``imu`` sample and stream Ouster UDP packets.

        Raises:
            RuntimeError: The peer isn't started.
            ValueError: A ``lidar`` value lacks a structured :class:`~nexus_uav.LidarScan`.
        """
        if signal == _SIGNAL_LIDAR:
            if not self.alive():
                raise RuntimeError("ouster_udp peer is not started")
            scan = value if isinstance(value, LidarScan) else getattr(value, "scan", None)
            if not isinstance(scan, LidarScan):
                raise ValueError(
                    f"ouster_udp received {writer!r}'s lidar output without a structured LidarScan "
                    "(PointCloud.scan is None)"
                )
            ranges_cw, col_ts_cw, intensity_cw, near_ir_cw, beam_alt, beam_az = normalize_scan_to_cw(scan)
            h, w = ranges_cw.shape
            self._state.update_geometry(
                pixels_per_column=h,
                columns_per_frame=w,
                beam_altitude_angles=beam_alt,
                beam_azimuth_angles=beam_az,
            )
            self._frame_id = (self._frame_id + 1) & 0xFFFF
            init_id, prod_sn_int = self._state.header_identity()
            packets = _pack_normalized_lidar_packets(
                ranges_cw,
                col_ts_cw,
                intensity_cw,
                near_ir_cw,
                frame_id=self._frame_id,
                init_id=init_id,
                prod_sn=prod_sn_int,
            )
            self._lidar_sender.send_batch(packets)
            return

        if signal == _SIGNAL_IMU:
            if not self.alive():
                raise RuntimeError("ouster_udp peer is not started")
            ts_s = float(value.time)
            if self._last_imu_time is not None and ts_s == self._last_imu_time:
                return
            self._last_imu_time = ts_s
            accel = (float(value.accel[0]), float(value.accel[1]), float(value.accel[2]))
            gyro = (float(value.gyro[0]), float(value.gyro[1]), float(value.gyro[2]))
            pkt = pack_imu_packet(round(ts_s * 1_000_000_000), accel, gyro)
            self._imu_sender.send(pkt)

    def __enter__(self) -> OusterUdpPeer:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


__all__ = [
    "DEFAULT_BIND_HOST",
    "DEFAULT_HTTP_PORT",
    "DEFAULT_IMU_PORT",
    "DEFAULT_LIDAR_PORT",
    "DEFAULT_TCP_PORT",
    "DEFAULT_UDP_DEST",
    "NAME",
    "OusterUdpPeer",
]
