"""In-process fake for :class:`~nexus_uav._src.peers.ouster_udp.runner.OusterUdpPeer`.

Records lidar scans and Inertial Measurement Unit (IMU) samples without binding sockets.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping
from typing import Any, ClassVar

from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.core.schema import LidarScan
from nexus_uav._src.peers import check_peer_attrs

from .protocol import DEFAULT_PROD_LINE, DEFAULT_PROD_SN, parse_prod_sn
from .runner import (
    DEFAULT_BIND_HOST,
    DEFAULT_HTTP_PORT,
    DEFAULT_IMU_PORT,
    DEFAULT_LIDAR_PORT,
    DEFAULT_TCP_PORT,
    DEFAULT_UDP_DEST,
    NAME,
    UDP_PORT_STRIDE,
    _check_inputs,
    _check_instance_port,
    _read_imu_mount_from_stage,
    _read_lidar_intrinsics_from_stage,
)
from .server import validate_port, validate_udp_dest


class OusterUdpFake:
    """In-process stand-in for :class:`OusterUdpPeer` without sockets or server threads.

    Checks authored ports, serial number, and wired ``lidar`` / ``imu`` inputs identically to
    :class:`OusterUdpPeer`, records delivered scans and deduplicated IMU samples in memory, and
    binds no network sockets.
    """

    name = NAME
    clock = "on_request"
    static_ports = True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {"udp_dest", "lidar_port", "imu_port", "http_port", "tcp_port", "prod_line", "prod_sn", "bind_host"}
    )

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> OusterUdpFake:
        """Construct the fake Ouster User Datagram Protocol (UDP) peer from its build context and attributes."""
        check_peer_attrs(cls, attrs)
        _check_inputs(ctx.inputs, require_lidar=True)
        lidar_prim = ctx.inputs["lidar"][0]
        _read_lidar_intrinsics_from_stage(ctx.stage, lidar_prim)
        if (imu_targets := ctx.inputs.get("imu", ())) and ctx.stage is not None:
            _read_imu_mount_from_stage(ctx.stage, lidar_prim, imu_targets[0], model=ctx.model)
        return cls(**attrs, instance=ctx.run_instance, log_dir=ctx.run_dir, inputs=ctx.input_names)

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
        inputs: Mapping[str, tuple[str, ...]] | None = None,
        **run: Any,
    ) -> None:
        del run
        self.udp_dest = validate_udp_dest(udp_dest)
        self.bind_host = validate_udp_dest(bind_host)
        self.lidar_port = _check_instance_port(
            validate_port(lidar_port, name="lidar_port"), instance, name="lidar_port", stride=UDP_PORT_STRIDE
        )
        self.imu_port = _check_instance_port(
            validate_port(imu_port, name="imu_port"), instance, name="imu_port", stride=UDP_PORT_STRIDE
        )
        self.http_port = _check_instance_port(validate_port(http_port, name="http_port"), instance, name="http_port")
        self.tcp_port = _check_instance_port(
            validate_port(tcp_port, name="tcp_port", allow_zero=True),
            instance,
            name="tcp_port",
            allow_zero=True,
        )
        self.instance = instance
        if self.lidar_port == self.imu_port:
            raise ValueError(f"lidar_port and imu_port must differ, both resolved to {self.lidar_port}")
        if self.tcp_port > 0 and self.tcp_port == self.http_port:
            raise ValueError(f"http_port and tcp_port must differ, both resolved to {self.http_port}")
        if not isinstance(prod_line, str) or not prod_line.strip():
            raise ValueError(f"prod_line must be a non-empty string, got {prod_line!r}")
        self.prod_line = prod_line.strip()
        self.prod_sn = prod_sn.strip() if isinstance(prod_sn, str) else ""
        parse_prod_sn(self.prod_sn)
        self.inputs = _check_inputs(inputs, require_lidar=inputs is not None)
        self.received: collections.Counter[tuple[str, str]] = collections.Counter()
        self.last: dict[tuple[str, str], Any] = {}
        self.lidar_scans: list[tuple[str, Any]] = []
        self.imu_samples: list[tuple[str, Any]] = []
        self._last_imu_time: float | None = None
        self._up = False

    def ports(self) -> PortMap:
        """Return no live Hypertext Transfer Protocol (HTTP), TCP, or UDP endpoints."""
        reason = "this run flies OusterUdpFake, which starts no Ouster HTTP, TCP, or UDP servers"
        missing = {
            "ouster_http": reason,
            "ouster_lidar": reason,
            "ouster_imu": reason,
        }
        if self.tcp_port > 0:
            missing["ouster_tcp"] = reason
        return PortMap(missing=missing)

    def reserved_ports(self) -> dict[str, dict[str, Any]]:
        """Return static listener ports reserved for pre-start conflict validation."""
        out: dict[str, dict[str, Any]] = {
            "ouster_http": {"protocol": "tcp", "host": self.bind_host, "port": self.http_port},
        }
        if self.tcp_port > 0:
            out["ouster_tcp"] = {"protocol": "tcp", "host": self.bind_host, "port": self.tcp_port}
        return out

    def artifacts(self) -> dict[str, str]:
        return {}

    def start(self) -> None:
        self._up = True

    def stop(self) -> None:
        self._up = False

    close = stop

    def alive(self) -> bool:
        return self._up

    def take(self, signal: str, writer: str, value: Any) -> None:
        """Record delivered lidar scans and deduplicated IMU samples in memory.

        Raises:
            ValueError: A ``lidar`` value carries no structured :class:`~nexus_uav.LidarScan`.
        """
        if signal == "imu":
            ts = float(value.time)
            if self._last_imu_time is not None and ts == self._last_imu_time:
                return
            self._last_imu_time = ts
            self.imu_samples.append((writer, value))
        elif signal == "lidar":
            scan = value if isinstance(value, LidarScan) else getattr(value, "scan", None)
            if not isinstance(scan, LidarScan):
                raise ValueError(
                    f"ouster_udp received {writer!r}'s lidar output without a structured LidarScan "
                    "(PointCloud.scan is None)"
                )
            self.lidar_scans.append((writer, value))
        key = (signal, writer)
        self.received[key] += 1
        self.last[key] = value


__all__ = ["OusterUdpFake"]
