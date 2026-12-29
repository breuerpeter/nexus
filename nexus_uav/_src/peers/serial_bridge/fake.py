"""In-process fake for the serial bridge peer: speaks the peer contract with no sockets or pseudo-terminals."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.peers import check_peer_attrs

from .runner import DEFAULT_PORT, DEFAULT_PORT_NAME, HOST, NAME, _check_port, _check_port_name, _check_serial


class SerialBridgeFake:
    """In-process stand-in for :class:`~nexus_uav._src.peers.serial_bridge.runner.SerialBridge`."""

    name, clock, static_ports = NAME, "on_request", True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset({"port", "port_name"})

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> SerialBridgeFake:
        """Construct the fake serial bridge from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        check_peer_attrs(cls, attrs)
        return cls(**attrs, instance=ctx.run_instance, log_dir=ctx.run_dir, serial=dict(ctx.serial))

    def __init__(
        self,
        *,
        port: int = DEFAULT_PORT,
        port_name: str = DEFAULT_PORT_NAME,
        instance: int = 0,
        serial: Mapping[str, str] | None = None,
        **run: Any,
    ) -> None:
        del run
        self.port, self.base_port, self.instance = _check_port(port, instance), port, instance
        self.line_name, self.serial_end = _check_serial(serial)
        self.port_name = _check_port_name(port_name, line_name=self.line_name)
        self.serial: dict[str, str] = {self.line_name: self.serial_end}
        self._up = False

    def ports(self) -> PortMap:
        """Return no live Transmission Control Protocol (TCP) listener."""
        return PortMap(missing={self.port_name: "this run flies SerialBridgeFake, which starts no TCP serial bridge"})

    def reserved_ports(self) -> dict[str, dict[str, Any]]:
        """Return the static TCP listener port reserved for pre-start conflict validation."""
        return {self.port_name: {"protocol": "tcp", "host": HOST, "port": self.port}}

    def artifacts(self) -> dict[str, str]:
        return {}

    def start(self) -> None:
        self._up = True

    def stop(self) -> None:
        self._up = False

    def alive(self) -> bool:
        return self._up


__all__ = ["SerialBridgeFake"]
