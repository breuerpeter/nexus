"""In-process fake for the serial bridge peer: speaks the peer contract with no sockets or pseudo-terminals."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.instance import check_instance

from .runner import DEFAULT_PORT, DEFAULT_PORT_NAME, HOST, NAME, _check_port, _check_port_name, _check_serial


class SerialBridgeFake:
    """In-process stand-in for :class:`~nexus_uav._src.peers.serial_bridge.runner.SerialBridge`."""

    name, clock, static_ports = NAME, "on_request", True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset({"port", "port_name", "target", "line", "label"})

    @classmethod
    def default_serial_links(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, str]:
        """Return requested serial link for a preset or command-line fake serial bridge."""
        cfg = dict(attrs or {})
        target = cfg.get("target", "px4_sitl")
        line = str(cfg.get("line", "link")).strip() or "link"
        return {line: str(target)} if target else {}

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> SerialBridgeFake:
        """Construct the fake serial bridge from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        merged: dict[str, Any] = {
            **attrs,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "serial": dict(ctx.serial),
        }
        return cls(**merged)

    def peer_serial_links(self) -> dict[str, str]:
        """Return the serial link requested by this fake serial bridge."""
        return {self._requested_line: self.target} if self.target else {}

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> SerialBridgeFake:
        """Bind a Python-constructed :class:`SerialBridgeFake` to the run's instance and serial link."""
        serial = (
            dict(ctx.serial) if ctx.serial else (dict(self._init_serial) if self._init_serial is not None else None)
        )
        bound = check_instance(ctx.run_instance, owner="serial_bridge")
        assert bound is not None
        self.instance = bound
        self.port = _check_port(self.base_port, self.instance)
        self.line_name, self.serial_end = _check_serial(serial)
        self.port_name = _check_port_name(self._init_port_name, line_name=self.line_name)
        self.serial = {self.line_name: self.serial_end}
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
        log_dir: Any = None,
        serial: Mapping[str, str] | None = None,
        pin: Any = None,
    ) -> None:
        del log_dir, pin
        self._explicit_instance = check_instance(instance, owner="serial_bridge")
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        self.target: str | None = None if target is None else (str(target).strip() or None)
        self._requested_line = str(line).strip() or "link"
        self.label: str | None = None if label is None else (str(label).strip() or None)
        self._init_serial = dict(serial) if serial is not None else None
        self._init_port_name = port_name
        self.port, self.base_port, self.instance = _check_port(port, resolved_instance), port, resolved_instance
        if serial is not None or self.target is None:
            self.line_name, self.serial_end = _check_serial(serial)
            self.serial: dict[str, str] = {self.line_name: self.serial_end}
        else:
            self.line_name, self.serial_end = self._requested_line, ""
            self.serial = {}
        self.port_name = _check_port_name(port_name, line_name=self.line_name)
        self._up = False

    def ports(self) -> PortMap:
        """Return no live Transmission Control Protocol (TCP) listener."""
        return PortMap(missing={self.port_name: "this run flies SerialBridgeFake, which starts no TCP serial bridge"})

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive fake serial bridge settings for ``TestedConfig`` receipts."""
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
