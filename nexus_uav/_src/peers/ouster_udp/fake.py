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
from nexus_uav._src.peers.instance import check_instance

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
    _read_lidar_identity_from_stage,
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

    @classmethod
    def default_sensor_inputs(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, tuple[str, ...]]:
        """Return requested sensor inputs for a preset or command-line fake Ouster User Datagram Protocol (UDP) peer."""
        cfg = dict(attrs or {})
        lidar = cfg.get("lidar")
        imu = cfg.get("imu")
        out: dict[str, tuple[str, ...]] = {"lidar": (str(lidar),) if lidar else ("*",)}
        if imu:
            out["imu"] = (str(imu),)
        return out

    def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
        """Return requested lidar (explicit or sole) and optional IMU sensor targets."""
        out: dict[str, tuple[str, ...]] = {"lidar": (self.lidar,) if self.lidar else ("*",)}
        if self.imu:
            out["imu"] = (self.imu,)
        return out

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> OusterUdpFake:
        """Construct the fake Ouster User Datagram Protocol (UDP) peer from its build context and attributes."""
        check_peer_attrs(cls, attrs)
        _check_inputs(ctx.inputs, require_lidar=True)
        lidar_prim = ctx.inputs["lidar"][0]
        _read_lidar_intrinsics_from_stage(ctx.stage, lidar_prim)
        stage_line, stage_sn = _read_lidar_identity_from_stage(ctx.stage, lidar_prim)
        merged: dict[str, Any] = dict(attrs)
        if merged.get("prod_line") is None and stage_line is not None:
            merged["prod_line"] = stage_line
        if merged.get("prod_sn") is None and stage_sn is not None:
            merged["prod_sn"] = stage_sn
        if (imu_targets := ctx.inputs.get("imu", ())) and ctx.stage is not None:
            _read_imu_mount_from_stage(ctx.stage, lidar_prim, imu_targets[0], model=ctx.model)
        merged.update(instance=ctx.run_instance, log_dir=ctx.run_dir, inputs=ctx.input_names)
        return cls(**merged)

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> OusterUdpFake:
        """Bind a Python-constructed :class:`OusterUdpFake` to the vehicle's lidar/IMU prims and run instance."""
        _check_inputs(ctx.inputs, require_lidar=True)
        lidar_prim = ctx.inputs["lidar"][0]
        _read_lidar_intrinsics_from_stage(ctx.stage, lidar_prim)
        stage_line, stage_sn = _read_lidar_identity_from_stage(ctx.stage, lidar_prim)
        if (imu_targets := ctx.inputs.get("imu", ())) and ctx.stage is not None:
            _read_imu_mount_from_stage(ctx.stage, lidar_prim, imu_targets[0], model=ctx.model)
        prod_line = (
            self._explicit_prod_line if self._explicit_prod_line is not None else (stage_line or DEFAULT_PROD_LINE)
        )
        prod_sn = self._explicit_prod_sn if self._explicit_prod_sn is not None else (stage_sn or DEFAULT_PROD_SN)
        bound = check_instance(ctx.run_instance, owner="ouster_udp")
        assert bound is not None
        self.instance = bound
        self.lidar_port = _check_instance_port(
            self._base_lidar_port, self.instance, name="lidar_port", stride=UDP_PORT_STRIDE
        )
        self.imu_port = _check_instance_port(
            self._base_imu_port, self.instance, name="imu_port", stride=UDP_PORT_STRIDE
        )
        self.http_port = _check_instance_port(self._base_http_port, self.instance, name="http_port")
        self.tcp_port = _check_instance_port(self._base_tcp_port, self.instance, name="tcp_port", allow_zero=True)
        if not isinstance(prod_line, str) or not prod_line.strip():
            raise ValueError(f"prod_line must be a non-empty string, got {prod_line!r}")
        self.prod_line = prod_line.strip()
        self.prod_sn = prod_sn.strip() if isinstance(prod_sn, str) else ""
        parse_prod_sn(self.prod_sn)
        self.inputs = _check_inputs(ctx.input_names, require_lidar=True)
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
        inputs: Mapping[str, tuple[str, ...]] | None = None,
        **run: Any,
    ) -> None:
        del run
        self._explicit_instance = check_instance(instance, owner="ouster_udp")
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        self.lidar: str | None = None if lidar is None else (str(lidar).strip() or None)
        self.imu: str | None = None if imu is None else (str(imu).strip() or None)
        self._explicit_prod_line = prod_line
        self._explicit_prod_sn = prod_sn
        eff_prod_line = DEFAULT_PROD_LINE if prod_line is None else prod_line
        eff_prod_sn = DEFAULT_PROD_SN if prod_sn is None else prod_sn
        self._base_lidar_port = validate_port(lidar_port, name="lidar_port")
        self._base_imu_port = validate_port(imu_port, name="imu_port")
        self._base_http_port = validate_port(http_port, name="http_port")
        self._base_tcp_port = validate_port(tcp_port, name="tcp_port", allow_zero=True)
        self.udp_dest = validate_udp_dest(udp_dest)
        self.bind_host = validate_udp_dest(bind_host)
        self.lidar_port = _check_instance_port(
            self._base_lidar_port, resolved_instance, name="lidar_port", stride=UDP_PORT_STRIDE
        )
        self.imu_port = _check_instance_port(
            self._base_imu_port, resolved_instance, name="imu_port", stride=UDP_PORT_STRIDE
        )
        self.http_port = _check_instance_port(self._base_http_port, resolved_instance, name="http_port")
        self.tcp_port = _check_instance_port(
            self._base_tcp_port,
            resolved_instance,
            name="tcp_port",
            allow_zero=True,
        )
        self.instance = resolved_instance
        if self.lidar_port == self.imu_port:
            raise ValueError(f"lidar_port and imu_port must differ, both resolved to {self.lidar_port}")
        if self.tcp_port > 0 and self.tcp_port == self.http_port:
            raise ValueError(f"http_port and tcp_port must differ, both resolved to {self.http_port}")
        if not isinstance(eff_prod_line, str) or not eff_prod_line.strip():
            raise ValueError(f"prod_line must be a non-empty string, got {eff_prod_line!r}")
        self.prod_line = eff_prod_line.strip()
        self.prod_sn = eff_prod_sn.strip() if isinstance(eff_prod_sn, str) else ""
        parse_prod_sn(self.prod_sn)
        self.inputs = _check_inputs(inputs, require_lidar=inputs is not None)
        self.received: collections.Counter[tuple[str, str]] = collections.Counter()
        self.last: dict[tuple[str, str], Any] = {}
        self.lidar_scans: list[tuple[str, Any]] = []
        self.imu_samples: list[tuple[str, Any]] = []
        self._last_imu_time: float | None = None
        self._up = False

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive fake Ouster UDP settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "udp_dest": self.udp_dest,
            "lidar_port": self._base_lidar_port,
            "imu_port": self._base_imu_port,
            "http_port": self._base_http_port,
            "tcp_port": self._base_tcp_port,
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
        return out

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
