"""Pure-Python Ouster OS1 User Datagram Protocol (UDP) streaming peer on the ``Peer`` contract.

Consumes wired ``lidar`` (:class:`~nexus_uav.PointCloud` with :class:`~nexus_uav.LidarScan`) and
optional Inertial Measurement Unit (IMU) ``imu`` (:class:`~nexus_uav.ImuSample`) signals from the
tick loop, rotates Forward Right Down (FRD) body frames to Ouster Forward Left Up (FLU) axes,
streams Firmware 3.x UDP packets via a First-In First-Out (FIFO) fault-injected queue without
blocking ticks on Domain Name System (DNS) lookups, and exposes Hypertext Transfer Protocol (HTTP)
and optional legacy Transmission Control Protocol (TCP) configuration servers.
"""

from __future__ import annotations

import contextlib
import math
import os
import random
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.locks import PushPortClaim, is_push_port_claimed, try_claim_push_port
from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.core.schema import LidarScan
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.instance import check_instance, port_free
from nexus_uav._src.usd.reader import ancestor_paths, relative_mount_transform, resolve_enclosing_body

from .protocol import (
    COLUMNS_PER_PACKET,
    DEFAULT_PROD_LINE,
    DEFAULT_PROD_SN,
    _pack_normalized_lidar_packets,
    normalize_scan_to_cw,
    pack_imu_packet,
    parse_prod_sn,
)
from .server import (
    OusterConfigState,
    OusterHttpServer,
    OusterTcpServer,
    is_loopback_host,
    validate_port,
    validate_udp_dest,
)

NAME = "ouster_udp"
"""Peer folder name and schema peer identifier."""
DEFAULT_UDP_DEST = "127.0.0.1"
"""Default destination address for outbound lidar and IMU UDP packets."""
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
UDP_PORT_STRIDE = 2
"""Per-instance stride applied to ``lidar_port`` and ``imu_port`` so adjacent instances never collide."""

_SIGNAL_LIDAR = "lidar"
_SIGNAL_IMU = "imu"
_DEFAULT_CHANNELS = 64
_DEFAULT_FPS = 10
_UDP_SNDBUF_BYTES = 4 * 1024 * 1024
_BURST_PACE_THRESHOLD_BYTES = 131_072
_BURST_PACKET_SPACING_S = 0.00015
_MAX_QUEUED_PACKETS = 4096
_JOIN_TIMEOUT_S = 5.0
_IMU_SEED_MASK = 0x517CC1B7
_FRD_TO_FLU = np.diag([1.0, -1.0, -1.0])


def _check_instance_port(base_port: int, instance: int, *, name: str, allow_zero: bool = False, stride: int = 1) -> int:
    """Check ``base_port`` and non-negative ``instance`` and return ``base_port + stride * instance`` (or 0)."""
    if isinstance(instance, bool) or not isinstance(instance, int) or instance < 0:
        raise ValueError(f"instance must be a non-negative integer, got {instance!r}")
    checked = validate_port(base_port, name=name, allow_zero=allow_zero)
    if checked == 0:
        return 0
    effective = checked + stride * instance
    if effective > 65535:
        raise ValueError(
            f"{name} + {stride} * instance must not exceed 65535, got {checked} + {stride} * {instance} = {effective}"
        )
    return effective


def _check_inputs(inputs: Mapping[str, tuple[str, ...]] | None, *, require_lidar: bool) -> dict[str, tuple[str, ...]]:
    """Check wired ``lidar`` (1 writer when required) and optional ``imu`` (at most 1 writer) inputs."""
    resolved = {str(k): tuple(str(w) for w in v) for k, v in (inputs or {}).items()}
    lidar_writers = resolved.get(_SIGNAL_LIDAR, ())
    if require_lidar and len(lidar_writers) != 1:
        msg = (
            "ouster_udp has no bound lidar input; declare a NexusLidarAPI sensor on the vehicle or pass lidar=<name>"
            if not lidar_writers
            else f"ouster_udp supports one bound lidar input, got {len(lidar_writers)}"
        )
        raise ValueError(msg)
    if not require_lidar and len(lidar_writers) > 1:
        raise ValueError(f"ouster_udp supports one bound lidar input, got {len(lidar_writers)}")
    imu_writers = resolved.get(_SIGNAL_IMU, ())
    if len(imu_writers) > 1:
        raise ValueError(f"ouster_udp supports at most one bound imu input, got {len(imu_writers)}")
    return resolved


def _resolve_udp_endpoints(host: str, lidar_port: int, imu_port: int) -> tuple[int, tuple[Any, ...], tuple[Any, ...]]:
    """Resolve ``host`` off the tick thread and return ``(socket_family, lidar_sockaddr, imu_sockaddr)``."""
    try:
        infos = socket.getaddrinfo(host, lidar_port, 0, socket.SOCK_DGRAM)
    except OSError as exc:
        raise ValueError(f"cannot resolve udp_dest {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"cannot resolve udp_dest {host!r}: no UDP address found")
    # Prefer IPv4 when a hostname resolves to both IPv4 and IPv6 addresses.
    chosen = next((info for info in infos if info[0] == socket.AF_INET), infos[0])
    family = int(chosen[0])
    sockaddr = chosen[4]
    ip_literal = str(sockaddr[0])
    if family == socket.AF_INET6 and len(sockaddr) >= 4:
        lidar_addr: tuple[Any, ...] = (ip_literal, int(lidar_port), int(sockaddr[2]), int(sockaddr[3]))
        imu_addr: tuple[Any, ...] = (ip_literal, int(imu_port), int(sockaddr[2]), int(sockaddr[3]))
    else:
        lidar_addr = (ip_literal, int(lidar_port))
        imu_addr = (ip_literal, int(imu_port))
    return family, lidar_addr, imu_addr


def _resolved_is_loopback(host: str) -> bool:
    """Return whether ``host`` resolves to a loopback IP address using the same lookup order as sends."""
    if is_loopback_host(host):
        return True
    try:
        _, lidar_addr, _ = _resolve_udp_endpoints(host, DEFAULT_LIDAR_PORT, DEFAULT_IMU_PORT)
    except ValueError:
        return False
    return is_loopback_host(str(lidar_addr[0]))


def _authored_attr(prim: Any, name: str) -> Any:
    """Return the authored value of ``name`` on a Universal Scene Description (USD) prim, or ``None``."""
    attr = prim.GetAttribute(name)
    if not attr or not attr.HasAuthoredValueOpinion():
        return None
    return attr.Get()


def _read_lidar_identity_from_stage(stage: Any, prim_path: str) -> tuple[str | None, str | None]:
    """Read optional hardware identity (``nexus:prodLine``, ``nexus:prodSn``) from a ``NexusLidarAPI`` prim."""
    if stage is None or not prim_path:
        return None, None
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None, None
    raw_line = _authored_attr(prim, "nexus:prodLine")
    raw_sn = _authored_attr(prim, "nexus:prodSn")
    prod_line = raw_line.strip() if isinstance(raw_line, str) and raw_line.strip() else None
    prod_sn = raw_sn.strip() if isinstance(raw_sn, str) and raw_sn.strip() else None
    return prod_line, prod_sn


def _read_lidar_intrinsics_from_stage(stage: Any, prim_path: str) -> dict[str, Any]:
    """Read ``OmniLidar`` beam geometry directly from ``stage`` matching ``WarpLidarSensor`` defaults."""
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

    channels = int(n_channels) if n_channels is not None else _DEFAULT_CHANNELS
    if el_raw is not None:
        elev = [float(v) for v in np.asarray(el_raw, dtype=np.float64).reshape(-1)]
        if elev:
            if n_channels is not None and int(n_channels) != len(elev):
                raise ValueError(
                    f"{prim_path}: OmniLidar numberOfChannels ({int(n_channels)}) disagrees with "
                    f"elevationDeg length ({len(elev)})"
                )
            out["beam_altitude_angles"] = elev
            channels = len(elev)
    start_az = 0.0 if start_az_raw is None else float(start_az_raw)
    if az_raw is not None:
        az_off = [float(v) for v in np.asarray(az_raw, dtype=np.float64).reshape(-1)]
        if az_off:
            if (n_channels is not None or el_raw is not None) and len(az_off) != channels:
                raise ValueError(
                    f"{prim_path}: OmniLidar azimuthDeg length ({len(az_off)}) disagrees with "
                    f"channel count ({channels})"
                )
            channels = len(az_off)
            out["beam_azimuth_angles"] = [-(start_az + off) for off in az_off]
    elif start_az != 0.0:
        out["beam_azimuth_angles"] = [-start_az] * channels
    out["pixels_per_column"] = channels

    if report_hz is not None and scan_hz is not None:
        r_hz, s_hz = float(report_hz), float(scan_hz)
        if not (math.isfinite(r_hz) and math.isfinite(s_hz) and r_hz > 0.0 and s_hz > 0.0):
            raise ValueError(
                f"{prim_path}: OmniLidar reportRateBaseHz ({report_hz!r}) and scanRateBaseHz ({scan_hz!r}) "
                "must be positive and finite"
            )
        cols = max(1, round(r_hz / s_hz))
        if cols < COLUMNS_PER_PACKET or cols % COLUMNS_PER_PACKET != 0:
            raise ValueError(
                f"{prim_path}: OmniLidar columns per revolution ({cols}) must be evenly divisible by "
                f"{COLUMNS_PER_PACKET} for OusterUdpPeer"
            )
        out["columns_per_frame"] = cols

    # Match WarpLidarSensor's rate source: NexusLidarAPI nexus:rate (default 10 Hz), never scanRateBaseHz.
    if rate_hz is None:
        out["fps"] = _DEFAULT_FPS
    else:
        rate_val = float(rate_hz)
        if not (math.isfinite(rate_val) and rate_val > 0.0):
            raise ValueError(
                f"{prim_path}: OusterUdpPeer requires a positive finite nexus:rate (got {rate_hz!r}); "
                "author an explicit scan rate in hertz instead of 0"
            )
        out["fps"] = max(1, round(rate_val))
    return out


def _enclosing_rigid_body_on_stage(stage: Any, prim_path: str) -> str | None:
    """Return the nearest ancestor prim path with an enabled ``UsdPhysics.RigidBodyAPI``, or ``None``."""
    from pxr import UsdPhysics

    usd_physics = cast(Any, UsdPhysics)
    for ancestor_path in ancestor_paths(prim_path):
        ancestor = stage.GetPrimAtPath(ancestor_path)
        if ancestor and ancestor.IsValid() and ancestor.HasAPI(usd_physics.RigidBodyAPI):
            enabled = usd_physics.RigidBodyAPI(ancestor).GetRigidBodyEnabledAttr().Get()
            if enabled is not False:
                return ancestor_path
    return None


def _check_seed(seed: int | None) -> int | None:
    """Check an optional integer seed, rejecting booleans and non-integer values."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    return int(seed)


def _plain_receipt_value(value: Any) -> Any:
    """Convert numpy scalars, arrays, and nested containers into plain JSON-serializable Python values."""
    if isinstance(value, np.ndarray):
        return [_plain_receipt_value(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _plain_receipt_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, list | tuple):
        return [_plain_receipt_value(v) for v in value]
    return value


def _read_imu_mount_from_stage(
    stage: Any,
    lidar_prim_path: str,
    imu_prim_path: str,
    *,
    model: Any = None,
) -> tuple[np.ndarray | None, list[float] | None]:
    """Derive ``(imu_rot_body, imu_to_sensor_transform_mm)`` from USD lidar and IMU mounts.

    When both prims live on ``stage``, verifies they sit on one shared enclosing rigid body, checks rigid
    mount transforms, and returns ``(imu_rot_body, imu_to_sensor_transform_mm)``. When only ``imu_prim``
    lives on ``stage`` (for example, a Python lidar paired with a USD IMU), returns ``(imu_rot_body, None)``
    so callers preserve the USD IMU's mount rotation while requiring explicit ``imu_to_sensor_transform``.
    When ``imu_prim`` isn't on ``stage``, returns ``(None, None)``.
    """
    lidar_prim = stage.GetPrimAtPath(lidar_prim_path)
    imu_prim = stage.GetPrimAtPath(imu_prim_path)
    has_lidar = bool(lidar_prim and lidar_prim.IsValid())
    has_imu = bool(imu_prim and imu_prim.IsValid())
    if not has_imu:
        return None, None

    def _rigid_rot_trans(prim_path: str, body_path: str, label: str) -> tuple[np.ndarray, np.ndarray]:
        xform = relative_mount_transform(stage, prim_path, body_path)
        t = xform.ExtractTranslation()
        # Transpose the row-vector 3x3 linear block for column-vector rotation while keeping scale/shear visible.
        rot = np.array(xform, dtype=np.float64)[:3, :3].T
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-4) or float(np.linalg.det(rot)) < 0.0:
            raise ValueError(
                f"OusterUdpPeer requires rigid {label} mount transforms ({prim_path}); "
                "scaling, shearing, and reflection are not supported"
            )
        return rot, np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float64)

    bodies_attr = getattr(model, "body_label", None) if model is not None else None
    if not has_lidar:
        if bodies_attr is not None:
            bodies = [str(label) for label in bodies_attr]
            world_count = max(int(getattr(model, "world_count", 1)), 1)
            imu_body, _ = resolve_enclosing_body(imu_prim_path, bodies, world_count=world_count)
        else:
            imu_body = _enclosing_rigid_body_on_stage(stage, imu_prim_path)
            if imu_body is None:
                imu_body = str(imu_prim.GetParent().GetPath())
        if imu_body is None:
            raise ValueError(f"OusterUdpPeer can't resolve enclosing rigid body for wired imu prim ({imu_prim_path})")
        r_imu, _ = _rigid_rot_trans(imu_prim_path, imu_body, "imu")
        return r_imu, None

    if bodies_attr is not None:
        bodies = [str(label) for label in bodies_attr]
        world_count = max(int(getattr(model, "world_count", 1)), 1)
        lidar_body, _ = resolve_enclosing_body(lidar_prim_path, bodies, world_count=world_count)
        imu_body, _ = resolve_enclosing_body(imu_prim_path, bodies, world_count=world_count)
    else:
        lidar_body = _enclosing_rigid_body_on_stage(stage, lidar_prim_path)
        imu_body = _enclosing_rigid_body_on_stage(stage, imu_prim_path)
        if lidar_body is None and imu_body is None:
            lidar_body = str(lidar_prim.GetParent().GetPath())
            imu_body = str(imu_prim.GetParent().GetPath())

    if lidar_body is None or imu_body is None or lidar_body != imu_body:
        raise ValueError(
            f"OusterUdpPeer requires wired lidar ({lidar_prim_path}) and imu ({imu_prim_path}) "
            "prims to sit on the same parent rigid body"
        )

    r_lidar, t_lidar = _rigid_rot_trans(lidar_prim_path, lidar_body, "lidar")
    r_imu, t_imu = _rigid_rot_trans(imu_prim_path, lidar_body, "imu")

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_lidar.T @ _FRD_TO_FLU
    mat[:3, 3] = (r_lidar.T @ (t_imu - t_lidar)) * 1000.0
    return r_imu, [float(v) for v in mat.reshape(-1)]


class _UdpFaultSender:
    """Thread-safe outbound UDP datagram sender implementing the ``LinkFaultRelay`` fault interface.

    Preserves strict FIFO arrival order when delay decreases, applies rate limiting and large-burst
    micro-pacing at dequeue without advancing schedules on tail-dropped overflow frames, and sends
    only to pre-resolved numeric socket addresses so ``take()`` never blocks on DNS.
    """

    is_stream = False

    def __init__(self, dest: tuple[Any, ...], *, seed: int = 0, name: str = "ouster-udp-link") -> None:
        self.name = name
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._dest: tuple[Any, ...] = dest
        self._sock: socket.socket | None = None
        self._cut = False
        self._delay_s = 0.0
        self._drop_rate = 0.0
        self._rate_bps: float | None = None
        self._last_due = 0.0
        self._next_send_t = 0.0
        self._generation = 0
        self._rng = random.Random(seed)
        # FIFO queue of (delay_due_time, payload, numeric_dest, burst_pace_s).
        self._queue: deque[tuple[float, bytes, tuple[Any, ...], float]] = deque()
        self._overflow_warned = False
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

    def reconfigure(self, sock: socket.socket | None, dest: tuple[Any, ...], *, generation: int) -> None:
        """Atomically clear stale queued datagrams and swap socket, numeric destination, and generation."""
        with self._cond:
            self._queue.clear()
            self._last_due = 0.0
            self._next_send_t = 0.0
            self._sock = sock
            self._dest = dest
            self._generation = int(generation)
            if sock is not None:
                self._stop = False
            self._cond.notify_all()

    def set_generation(self, generation: int) -> None:
        """Advance the accepted transport generation so ``send_batch`` drops stale frames packed before reinit."""
        with self._cond:
            self._generation = int(generation)

    def cut(self) -> None:
        with self._cond:
            self._cut = True
            self._queue.clear()
            self._last_due = 0.0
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
            new_bps = None if kbps is None else float(kbps) * 1000.0 / 8.0
            prev_bps = self._rate_bps
            self._rate_bps = new_bps
            if new_bps is None or (prev_bps is not None and new_bps > prev_bps):
                self._next_send_t = 0.0
            self._cond.notify_all()

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop = False
        worker = threading.Thread(target=self._drain_loop, name=self.name, daemon=True)
        self._worker = worker
        worker.start()

    def _warn_overflow_locked(self) -> None:
        if not self._overflow_warned:
            self._overflow_warned = True
            logger.warning(
                f"{self.name}: outbound UDP queue reached {_MAX_QUEUED_PACKETS} packets; "
                "dropping excess frames until queued traffic drains"
            )

    def send(self, payload: bytes) -> None:
        """Send one UDP datagram honoring active cut, drop, FIFO delay, and rate-limit faults."""
        self.send_batch([payload])

    def send_batch(self, payloads: list[bytes], *, expected_generation: int | None = None) -> None:
        """Send or enqueue a complete frame atomically, micro-pacing large bursts and tail-dropping overflow frames."""
        if not payloads:
            return
        total_bytes = sum(len(p) for p in payloads)
        pace_s = _BURST_PACKET_SPACING_S if (len(payloads) > 1 and total_bytes > _BURST_PACE_THRESHOLD_BYTES) else 0.0
        with self._cond:
            sock = self._sock
            if sock is None or self._cut:
                return
            if expected_generation is not None and expected_generation != self._generation:
                return
            if self._drop_rate > 0.0:
                if self._drop_rate >= 1.0:
                    return
                accepted = [payload for payload in payloads if self._rng.random() >= self._drop_rate]
                if not accepted:
                    return
            else:
                accepted = payloads
            now = time.monotonic()
            dest = self._dest
            must_queue = (
                bool(self._queue)
                or self._delay_s > 0.0
                or self._rate_bps is not None
                or pace_s > 0.0
                or now < self._last_due
                or now < self._next_send_t
            )
            if not must_queue:
                for payload in accepted:
                    with contextlib.suppress(OSError):
                        sock.sendto(payload, dest)
                return
            if len(self._queue) + len(accepted) > _MAX_QUEUED_PACKETS:
                self._warn_overflow_locked()
                return
            due = max(now + self._delay_s, self._last_due)
            self._last_due = due
            for payload in accepted:
                self._queue.append((due, payload, dest, pace_s))
            self._ensure_worker_locked()
            self._cond.notify_all()

    def _drain_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop:
                    if not self._queue:
                        self._cond.wait(timeout=0.25)
                        continue
                    due, payload, dest, pace_s = self._queue[0]
                    now = time.monotonic()
                    ready_at = max(due, self._next_send_t)
                    wait = ready_at - now
                    if wait > 0.0:
                        self._cond.wait(timeout=min(wait, 0.25))
                        continue
                    self._queue.popleft()
                    if not self._cut and self._sock is not None:
                        with contextlib.suppress(OSError):
                            self._sock.sendto(payload, dest)
                        if self._rate_bps is not None:
                            self._next_send_t = max(now, self._next_send_t) + max(len(payload), 1) / self._rate_bps
                        elif pace_s > 0.0:
                            self._next_send_t = now + pace_s
                        else:
                            self._next_send_t = 0.0
                    break
                if self._stop:
                    return

    def stop(self) -> None:
        """Stop any deferred-send worker thread, clear queued packets, and detach the socket."""
        with self._cond:
            self._stop = True
            self._sock = None
            self._queue.clear()
            self._last_due = 0.0
            self._next_send_t = 0.0
            worker, self._worker = self._worker, None
            self._cond.notify_all()
        if worker is not None and worker.ident is not None:
            worker.join(timeout=_JOIN_TIMEOUT_S)


def _make_instance_probe(
    http_port: int,
    tcp_port: int,
    lidar_port: int,
    imu_port: int,
    *,
    bind_host: str = DEFAULT_BIND_HOST,
    udp_dest: str = DEFAULT_UDP_DEST,
) -> Callable[[int], bool]:
    def instance_free(instance: int) -> bool:
        try:
            eff_http = _check_instance_port(http_port, instance, name="http_port")
            eff_tcp = _check_instance_port(tcp_port, instance, name="tcp_port", allow_zero=True)
            eff_lidar = _check_instance_port(lidar_port, instance, name="lidar_port", stride=UDP_PORT_STRIDE)
            eff_imu = _check_instance_port(imu_port, instance, name="imu_port", stride=UDP_PORT_STRIDE)
        except ValueError:
            return False
        if not port_free(bind_host, eff_http, proto="tcp"):
            return False
        if eff_tcp > 0 and not port_free(bind_host, eff_tcp, proto="tcp"):
            return False
        if _resolved_is_loopback(udp_dest) and (is_push_port_claimed(eff_lidar) or is_push_port_claimed(eff_imu)):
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
            bind_host=obj.bind_host,
            udp_dest=obj.udp_dest,
        )


class OusterUdpPeer:
    """Pure-Python Ouster OS1 UDP lidar and IMU streaming peer with HTTP and legacy TCP servers.

    Publishes ``ouster_http``, ``ouster_lidar``, ``ouster_imu``, and (when ``tcp_port > 0``)
    ``ouster_tcp`` through :meth:`ports`, so pass-two peers such as
    :class:`~nexus_uav.app_container.AppContainerPeer` discover live endpoints automatically.
    Exposes ``ouster_lidar`` and ``ouster_imu`` relays via :meth:`fault_links` for
    ``sim.inject(...)`` cuts, drops, latency, and rate limiting.

    Args:
        udp_dest: Initial destination IP address or hostname for lidar and IMU UDP packets.
        lidar_port: Base destination UDP port for lidar packets at instance 0 (offset by ``2 * instance``).
        imu_port: Base destination UDP port for IMU packets at instance 0 (offset by ``2 * instance``).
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
        imu_mount_rotation: Optional 3x3 rotation matrix transforming raw ``ImuSample`` readings from
            the IMU mount frame into the parent body FRD axes.
        imu_to_sensor_transform: Optional 16-element row-major 4x4 transform (mm) from packed IMU FLU
            to lidar sensor FLU axes.
        pin: Optional resolved peer pin (unused by this pure-Python peer).
        **run: Extra run context values ignored by this peer.
    """

    name = NAME
    clock = "on_request"
    static_ports = True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {
            "udp_dest",
            "lidar_port",
            "imu_port",
            "http_port",
            "tcp_port",
            "prod_line",
            "prod_sn",
            "bind_host",
            "lidar",
            "imu",
        }
    )
    instance_free = _InstanceFreeDescriptor()

    @classmethod
    def instance_free_for(cls, attrs: Mapping[str, Any]) -> Callable[[int], bool]:
        """Return an instance-availability predicate probing authored listener and UDP push ports."""
        http_port = _check_instance_port(attrs.get("http_port", DEFAULT_HTTP_PORT), 0, name="http_port")
        tcp_port = _check_instance_port(attrs.get("tcp_port", DEFAULT_TCP_PORT), 0, name="tcp_port", allow_zero=True)
        lidar_port = _check_instance_port(
            attrs.get("lidar_port", DEFAULT_LIDAR_PORT), 0, name="lidar_port", stride=UDP_PORT_STRIDE
        )
        imu_port = _check_instance_port(
            attrs.get("imu_port", DEFAULT_IMU_PORT), 0, name="imu_port", stride=UDP_PORT_STRIDE
        )
        bind_host = validate_udp_dest(attrs.get("bind_host", DEFAULT_BIND_HOST))
        udp_dest = validate_udp_dest(attrs.get("udp_dest", DEFAULT_UDP_DEST))
        return _make_instance_probe(
            http_port,
            tcp_port,
            lidar_port,
            imu_port,
            bind_host=bind_host,
            udp_dest=udp_dest,
        )

    @classmethod
    def default_sensor_inputs(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, tuple[str, ...]]:
        """Return requested sensor inputs for a preset or command-line Ouster UDP peer."""
        cfg = dict(attrs or {})
        lidar = cfg.get("lidar")
        imu = cfg.get("imu")
        out: dict[str, tuple[str, ...]] = {_SIGNAL_LIDAR: (str(lidar),) if lidar else ("*",)}
        if imu:
            out[_SIGNAL_IMU] = (str(imu),)
        return out

    def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
        """Return requested lidar (explicit or sole) and optional IMU sensor targets."""
        out: dict[str, tuple[str, ...]] = {_SIGNAL_LIDAR: (self.lidar,) if self.lidar else ("*",)}
        if self.imu:
            out[_SIGNAL_IMU] = (self.imu,)
        return out

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> OusterUdpPeer:
        """Construct the Ouster UDP peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        _check_inputs(ctx.inputs, require_lidar=True)
        lidar_prim = ctx.inputs[_SIGNAL_LIDAR][0]
        intrinsics = _read_lidar_intrinsics_from_stage(ctx.stage, lidar_prim)
        stage_line, stage_sn = _read_lidar_identity_from_stage(ctx.stage, lidar_prim)
        merged: dict[str, Any] = dict(attrs)
        if merged.get("prod_line") is None and stage_line is not None:
            merged["prod_line"] = stage_line
        if merged.get("prod_sn") is None and stage_sn is not None:
            merged["prod_sn"] = stage_sn
        imu_rot: np.ndarray | None = None
        imu_xform: list[float] | None = None
        if imu_targets := ctx.inputs.get(_SIGNAL_IMU, ()):
            if ctx.stage is not None:
                imu_rot, imu_xform = _read_imu_mount_from_stage(ctx.stage, lidar_prim, imu_targets[0], model=ctx.model)
            if imu_rot is None:
                raise ValueError(
                    f"OusterUdpPeer IMU input {imu_targets[0]!r} has no USD mount geometry on the stage; "
                    "pass explicit imu_mount_rotation=... to OusterUdpPeer"
                )
            if imu_xform is None:
                raise ValueError(
                    f"OusterUdpPeer lidar/IMU relative mount geometry for {lidar_prim!r} and {imu_targets[0]!r} "
                    "is unavailable on the stage; pass explicit imu_to_sensor_transform=... to OusterUdpPeer"
                )
        merged.update(
            instance=ctx.run_instance,
            log_dir=ctx.run_dir,
            inputs=ctx.input_names,
            seed=ctx.seed,
            initial_intrinsics=intrinsics,
            imu_mount_rotation=imu_rot,
            imu_to_sensor_transform=imu_xform,
        )
        peer = cls(**merged)
        peer._init_initial_intrinsics = None
        peer._init_imu_mount_rotation = None
        peer._init_imu_to_sensor_transform = None
        peer._explicit_seed = None
        return peer

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> OusterUdpPeer:
        """Bind a Python-constructed :class:`OusterUdpPeer` to the vehicle's lidar/IMU prims and run instance."""
        init_state = (
            self._explicit_prod_line,
            self._explicit_prod_sn,
            self._explicit_instance,
            self._explicit_seed,
            self._init_initial_intrinsics,
            self._init_imu_mount_rotation,
            self._init_imu_to_sensor_transform,
        )
        explicit_line, explicit_sn = self._explicit_prod_line, self._explicit_prod_sn
        _check_inputs(ctx.inputs, require_lidar=True)
        lidar_prim = ctx.inputs[_SIGNAL_LIDAR][0]
        stage_intrinsics = _read_lidar_intrinsics_from_stage(ctx.stage, lidar_prim)
        intrinsics = (
            {**stage_intrinsics, **self._init_initial_intrinsics}
            if self._init_initial_intrinsics is not None
            else stage_intrinsics
        )
        stage_line, stage_sn = _read_lidar_identity_from_stage(ctx.stage, lidar_prim)
        prod_line = explicit_line if explicit_line is not None else (stage_line or DEFAULT_PROD_LINE)
        prod_sn = explicit_sn if explicit_sn is not None else (stage_sn or DEFAULT_PROD_SN)
        stage_imu_rot: np.ndarray | None = None
        stage_imu_xform: list[float] | None = None
        imu_targets = ctx.inputs.get(_SIGNAL_IMU, ())
        if imu_targets and ctx.stage is not None:
            stage_imu_rot, stage_imu_xform = _read_imu_mount_from_stage(
                ctx.stage, lidar_prim, imu_targets[0], model=ctx.model
            )
        imu_rot = self._init_imu_mount_rotation if self._init_imu_mount_rotation is not None else stage_imu_rot
        imu_xform = (
            list(self._init_imu_to_sensor_transform)
            if self._init_imu_to_sensor_transform is not None
            else stage_imu_xform
        )
        if imu_targets:
            if imu_rot is None:
                raise ValueError(
                    f"OusterUdpPeer IMU input {imu_targets[0]!r} has no USD mount geometry on the stage; "
                    "pass explicit imu_mount_rotation=... to OusterUdpPeer"
                )
            if imu_xform is None:
                raise ValueError(
                    f"OusterUdpPeer lidar/IMU relative mount geometry for {lidar_prim!r} and {imu_targets[0]!r} "
                    "is unavailable on the stage; pass explicit imu_to_sensor_transform=... to OusterUdpPeer"
                )
        eff_seed = self._explicit_seed if self._explicit_seed is not None else int(ctx.seed)
        self.__init__(
            udp_dest=self._initial_udp_dest,
            lidar_port=self.base_lidar_port,
            imu_port=self.base_imu_port,
            http_port=self.base_http_port,
            tcp_port=self.base_tcp_port,
            prod_line=prod_line,
            prod_sn=prod_sn,
            lidar=self.lidar,
            imu=self.imu,
            bind_host=self.bind_host,
            instance=int(ctx.run_instance),
            log_dir=ctx.run_dir,
            inputs=ctx.input_names,
            seed=eff_seed,
            initial_intrinsics=intrinsics,
            imu_mount_rotation=imu_rot,
            imu_to_sensor_transform=imu_xform,
        )
        (
            self._explicit_prod_line,
            self._explicit_prod_sn,
            self._explicit_instance,
            self._explicit_seed,
            self._init_initial_intrinsics,
            self._init_imu_mount_rotation,
            self._init_imu_to_sensor_transform,
        ) = init_state
        return self

    def __init__(
        self,
        *,
        udp_dest: str = DEFAULT_UDP_DEST,
        lidar_port: int = DEFAULT_LIDAR_PORT,
        imu_port: int = DEFAULT_IMU_PORT,
        http_port: int = DEFAULT_HTTP_PORT,
        tcp_port: int = DEFAULT_TCP_PORT,
        prod_line: str | None = None,
        prod_sn: str | None = None,
        lidar: str | None = None,
        imu: str | None = None,
        bind_host: str = DEFAULT_BIND_HOST,
        instance: int | None = None,
        log_dir: str | os.PathLike[str] | None = None,
        inputs: Mapping[str, tuple[str, ...]] | None = None,
        seed: int | None = None,
        initial_intrinsics: Mapping[str, Any] | None = None,
        imu_mount_rotation: np.ndarray | None = None,
        imu_to_sensor_transform: list[float] | None = None,
        pin: Any = None,
        **run: Any,
    ) -> None:
        del pin, run
        self._explicit_instance = check_instance(instance, owner="ouster_udp")
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        self._explicit_seed = _check_seed(seed)
        eff_seed = 0 if self._explicit_seed is None else self._explicit_seed
        self.lidar: str | None = None if lidar is None else (str(lidar).strip() or None)
        self.imu: str | None = None if imu is None else (str(imu).strip() or None)
        self._explicit_prod_line = prod_line
        self._explicit_prod_sn = prod_sn
        self._init_initial_intrinsics: dict[str, Any] | None = (
            dict(initial_intrinsics) if initial_intrinsics is not None else None
        )
        self._init_imu_mount_rotation: np.ndarray | None = (
            np.asarray(imu_mount_rotation, dtype=np.float64).reshape(3, 3).copy()
            if imu_mount_rotation is not None
            else None
        )
        self._init_imu_to_sensor_transform: list[float] | None = (
            list(imu_to_sensor_transform) if imu_to_sensor_transform is not None else None
        )
        self._initial_udp_dest = udp_dest
        eff_prod_line = DEFAULT_PROD_LINE if prod_line is None else prod_line
        eff_prod_sn = DEFAULT_PROD_SN if prod_sn is None else prod_sn
        self.base_lidar_port = validate_port(lidar_port, name="lidar_port")
        self.base_imu_port = validate_port(imu_port, name="imu_port")
        self.base_http_port = validate_port(http_port, name="http_port")
        self.base_tcp_port = validate_port(tcp_port, name="tcp_port", allow_zero=True)
        eff_lidar = _check_instance_port(
            self.base_lidar_port, resolved_instance, name="lidar_port", stride=UDP_PORT_STRIDE
        )
        eff_imu = _check_instance_port(self.base_imu_port, resolved_instance, name="imu_port", stride=UDP_PORT_STRIDE)
        eff_http = _check_instance_port(self.base_http_port, resolved_instance, name="http_port")
        eff_tcp = _check_instance_port(self.base_tcp_port, resolved_instance, name="tcp_port", allow_zero=True)
        self.instance = resolved_instance
        if eff_lidar == eff_imu:
            raise ValueError(f"lidar_port and imu_port must differ, both resolved to {eff_lidar}")
        if eff_tcp > 0 and eff_tcp == eff_http:
            raise ValueError(f"http_port and tcp_port must differ, both resolved to {eff_http}")

        self.bind_host = validate_udp_dest(bind_host)
        self.http_port = eff_http
        self.tcp_port = eff_tcp
        self.prod_line = eff_prod_line.strip() if isinstance(eff_prod_line, str) else ""
        self.prod_sn = eff_prod_sn.strip() if isinstance(eff_prod_sn, str) else ""
        parse_prod_sn(self.prod_sn)
        self.inputs = _check_inputs(inputs, require_lidar=inputs is not None)
        self._has_imu = inputs is None or bool(self.inputs.get(_SIGNAL_IMU))
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._imu_mount_rot = (
            np.eye(3, dtype=np.float64)
            if imu_mount_rotation is None
            else np.asarray(imu_mount_rotation, dtype=np.float64).reshape(3, 3)
        )

        checked_dest = validate_udp_dest(udp_dest)
        self._lidar_sender = _UdpFaultSender(
            (checked_dest, eff_lidar),
            seed=eff_seed,
            name=f"ouster-lidar-{self.instance}",
        )
        self._imu_sender = _UdpFaultSender(
            (checked_dest, eff_imu),
            seed=eff_seed ^ _IMU_SEED_MASK,
            name=f"ouster-imu-{self.instance}",
        )

        init_kw: dict[str, Any] = dict(initial_intrinsics or ())
        self._port_validator: Callable[[str, int, str], None] | None = None
        self._state = OusterConfigState(
            udp_dest=checked_dest,
            udp_port_lidar=eff_lidar,
            udp_port_imu=eff_imu,
            prod_line=self.prod_line,
            prod_sn=self.prod_sn,
            pixels_per_column=int(init_kw.get("pixels_per_column", _DEFAULT_CHANNELS)),
            columns_per_frame=int(init_kw.get("columns_per_frame", 1024)),
            fps=int(init_kw.get("fps", _DEFAULT_FPS)),
            beam_altitude_angles=init_kw.get("beam_altitude_angles"),
            beam_azimuth_angles=init_kw.get("beam_azimuth_angles"),
            imu_to_sensor_transform=imu_to_sensor_transform,
            prepare_transport=_resolve_udp_endpoints,
            commit_transport=self._commit_transport_locked,
            on_generation_change=self._on_generation_change_locked,
        )
        self._udp_sock: socket.socket | None = None
        self._udp_family: int | None = None
        self._udp_claims: dict[int, PushPortClaim] = {}
        self._http_server: OusterHttpServer | None = None
        self._tcp_server: OusterTcpServer | None = None
        self._frame_id = 0
        self._last_imu_time: float | None = None
        self._error: str | None = None

    def set_port_validator(self, validator: Callable[[str, int, str], None] | None) -> None:
        """Install a sibling-port overlap validator used to check runtime UDP reconfigurations."""
        self._port_validator = validator

    @staticmethod
    def _open_udp_socket(family: int) -> socket.socket:
        sock = socket.socket(family, socket.SOCK_DGRAM)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _UDP_SNDBUF_BYTES)
        sock.setblocking(False)
        return sock

    def _wanted_claim_ports(self, resolved_ip: str, lidar_port: int, imu_port: int) -> set[int]:
        if not is_loopback_host(resolved_ip):
            return set()
        return {lidar_port, imu_port} if self._has_imu else {lidar_port}

    def _acquire_new_udp_claims(self, wanted: set[int]) -> dict[int, PushPortClaim]:
        """Claim newly targeted loopback UDP push ports without releasing old claims yet."""
        new_claims: dict[int, PushPortClaim] = {}
        try:
            for port in sorted(wanted - set(self._udp_claims)):
                claim = try_claim_push_port(port)
                if claim is None:
                    raise ValueError(f"UDP destination port {port} is already claimed by another active run")
                new_claims[port] = claim
        except BaseException:
            for claim in new_claims.values():
                claim.release()
            raise
        return new_claims

    def _release_stale_udp_claims(self, wanted: set[int]) -> None:
        for port in sorted(set(self._udp_claims) - wanted):
            with contextlib.suppress(OSError):
                self._udp_claims.pop(port).release()

    def _release_udp_claims(self) -> None:
        for claim in list(self._udp_claims.values()):
            with contextlib.suppress(OSError):
                claim.release()
        self._udp_claims.clear()

    def _on_generation_change_locked(self, generation: int) -> None:
        self._lidar_sender.set_generation(generation)
        self._imu_sender.set_generation(generation)

    def _commit_transport_locked(
        self,
        prepared: Any,
        udp_dest: str,
        lidar_port: int,
        imu_port: int,
        generation: int,
    ) -> None:
        """Check sibling reservations, claim new ports, swap socket/senders, then release old resources."""
        family, lidar_addr, imu_addr = prepared
        resolved_ip = str(lidar_addr[0])
        if self._port_validator is not None:
            checked_ports = (lidar_port, imu_port) if self._has_imu else (lidar_port,)
            checked_hosts = (udp_dest, resolved_ip) if udp_dest != resolved_ip else (resolved_ip,)
            for port in checked_ports:
                for host in checked_hosts:
                    self._port_validator("udp", port, host)

        if self._udp_sock is None:
            self._lidar_sender.reconfigure(None, lidar_addr, generation=generation)
            self._imu_sender.reconfigure(None, imu_addr, generation=generation)
            return

        new_sock: socket.socket | None = None
        old_sock: socket.socket | None = None
        if self._udp_family != family:
            try:
                new_sock = self._open_udp_socket(family)
            except OSError as exc:
                raise ValueError(f"cannot open UDP socket for destination {udp_dest!r}: {exc}") from exc
            old_sock = self._udp_sock

        wanted = self._wanted_claim_ports(resolved_ip, lidar_port, imu_port)
        try:
            new_claims = self._acquire_new_udp_claims(wanted)
        except BaseException:
            if new_sock is not None:
                self._close_socket(new_sock)
            raise

        self._udp_claims.update(new_claims)
        active_sock = new_sock if new_sock is not None else self._udp_sock
        self._udp_sock = active_sock
        self._udp_family = family
        # Reconfigure senders (dropping stale queued datagrams) BEFORE closing old_sock or releasing old claims.
        self._lidar_sender.reconfigure(active_sock, lidar_addr, generation=generation)
        self._imu_sender.reconfigure(active_sock, imu_addr, generation=generation)
        if old_sock is not None:
            self._close_socket(old_sock)
        self._release_stale_udp_claims(wanted)

    @property
    def udp_dest(self) -> str:
        """Current active destination IP or hostname for outbound lidar and IMU UDP packets."""
        return self._state.transport()[0]

    @property
    def lidar_port(self) -> int:
        """Current active destination UDP port for outbound lidar packets."""
        return self._state.transport()[1]

    @property
    def imu_port(self) -> int:
        """Current active destination UDP port for outbound IMU packets."""
        return self._state.transport()[2]

    @property
    def config_state(self) -> OusterConfigState:
        """Thread-safe configuration and metadata state backing the HTTP and TCP servers."""
        return self._state

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive Ouster UDP streaming settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "udp_dest": self.udp_dest,
            "lidar_port": self.base_lidar_port,
            "imu_port": self.base_imu_port,
            "http_port": self.base_http_port,
            "tcp_port": self.base_tcp_port,
            "prod_line": self.prod_line,
            "prod_sn": self.prod_sn,
            "bind_host": self.bind_host,
        }
        if self.lidar is not None:
            out["lidar"] = self.lidar
        if self.imu is not None:
            out["imu"] = self.imu
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        if self._explicit_seed is not None:
            out["seed"] = self._explicit_seed
        if self._init_initial_intrinsics is not None:
            out["initial_intrinsics"] = _plain_receipt_value(self._init_initial_intrinsics)
        if self._init_imu_mount_rotation is not None:
            out["imu_mount_rotation"] = [[float(v) for v in row] for row in self._init_imu_mount_rotation.tolist()]
        if self._init_imu_to_sensor_transform is not None:
            out["imu_to_sensor_transform"] = [float(v) for v in self._init_imu_to_sensor_transform]
        return out

    def ports(self) -> PortMap:
        """Return published endpoints for HTTP metadata, lidar UDP, wired IMU UDP, and optional TCP."""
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
        }
        missing: dict[str, str] = {}
        if self._has_imu:
            out["ouster_imu"] = {
                "protocol": "udp",
                "host": dest,
                "port": imu_p,
                "direction": "push",
            }
        else:
            missing["ouster_imu"] = "this OusterUdpPeer binds no imu sensor"
        if self.tcp_port > 0:
            out["ouster_tcp"] = {
                "protocol": "tcp",
                "host": self.bind_host,
                "port": self.tcp_port,
                "faultable": False,
            }
        return PortMap(out, missing=missing)

    def fault_links(self) -> dict[str, Any]:
        """Expose faultable datagram relays for ``ouster_lidar`` and (when wired) ``ouster_imu``."""
        links: dict[str, Any] = {"ouster_lidar": self._lidar_sender}
        if self._has_imu:
            links["ouster_imu"] = self._imu_sender
        return links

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
        """Resolve UDP endpoints, open the outbound UDP socket, and start the HTTP and TCP servers. Idempotent."""
        if self.alive():
            return
        self.stop()
        self._error = None
        try:
            self._state.reopen()
            dest, lidar_p, imu_p = self._state.transport()
            _, _, gen = self._state.header_identity()
            family, lidar_addr, imu_addr = _resolve_udp_endpoints(dest, lidar_p, imu_p)
            wanted = self._wanted_claim_ports(str(lidar_addr[0]), lidar_p, imu_p)
            new_claims = self._acquire_new_udp_claims(wanted)
            self._udp_claims.update(new_claims)
            sock = self._open_udp_socket(family)
            self._udp_sock = sock
            self._udp_family = family
            self._lidar_sender.reconfigure(sock, lidar_addr, generation=gen)
            self._imu_sender.reconfigure(sock, imu_addr, generation=gen)

            http_server = OusterHttpServer(self.bind_host, self.http_port, self._state)
            self._http_server = http_server
            http_server.start()

            if self.tcp_port > 0:
                tcp_server = OusterTcpServer(self.bind_host, self.tcp_port, self._state)
                self._tcp_server = tcp_server
                tcp_server.start()

            logger.info(
                f"ouster_udp: HTTP {self.bind_host}:{self.http_port}, "
                f"UDP -> {dest}:{lidar_p} (lidar) / {imu_p} (imu)"
                + (f", TCP {self.bind_host}:{self.tcp_port}" if self.tcp_port > 0 else "")
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Shut down the HTTP server, optional TCP server, fault workers, claims, and UDP socket. Idempotent."""
        self._state.close()
        with contextlib.ExitStack() as stack:
            stack.callback(self._release_udp_claims)
            if (sock := self._udp_sock) is not None:
                self._udp_sock = None
                self._udp_family = None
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
            init_id, prod_sn_int, gen = self._state.header_identity()
            packets = _pack_normalized_lidar_packets(
                ranges_cw,
                col_ts_cw,
                intensity_cw,
                near_ir_cw,
                frame_id=self._frame_id,
                init_id=init_id,
                prod_sn=prod_sn_int,
            )
            self._lidar_sender.send_batch(packets, expected_generation=gen)
            return

        if signal == _SIGNAL_IMU:
            if not self.alive():
                raise RuntimeError("ouster_udp peer is not started")
            ts_s = float(value.time)
            if self._last_imu_time is not None and ts_s == self._last_imu_time:
                return
            self._last_imu_time = ts_s
            raw_acc = np.array([float(value.accel[0]), float(value.accel[1]), float(value.accel[2])], dtype=np.float64)
            raw_gyro = np.array([float(value.gyro[0]), float(value.gyro[1]), float(value.gyro[2])], dtype=np.float64)
            acc_body = self._imu_mount_rot @ raw_acc
            gyro_body = self._imu_mount_rot @ raw_gyro
            pkt = pack_imu_packet(
                round(ts_s * 1_000_000_000),
                (float(acc_body[0]), float(acc_body[1]), float(acc_body[2])),
                (float(gyro_body[0]), float(gyro_body[1]), float(gyro_body[2])),
            )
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
    "UDP_PORT_STRIDE",
    "OusterUdpPeer",
]
