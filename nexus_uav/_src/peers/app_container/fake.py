"""In-process fake for :class:`~nexus_uav._src.peers.app_container.runner.AppContainerPeer`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar

from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.instance import check_instance
from nexus_uav._src.peers.pins import PeerPin

from .runner import NAME, _check_command, _check_mount_run_dir, _check_network, _check_platform, _freeze, _parse_env


class AppContainerFake:
    """In-process stand-in for :class:`AppContainerPeer` without Docker or wall-clock pacing."""

    name, clock, static_ports, unique_per_run = NAME, "on_request", True, True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {"image", "command", "platform", "env", "network", "mount_run_dir"}
    )

    @staticmethod
    def check_pin(pin: PeerPin) -> PeerPin:
        """Accept any resolved peer pin without checking local directories or Docker."""
        return pin

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> AppContainerFake:
        """Construct the fake peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        merged: dict[str, Any] = {**attrs, "pin": ctx.pin, "instance": ctx.run_instance, "log_dir": ctx.run_dir}
        return cls(**merged)

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> AppContainerFake:
        """Bind a Python-constructed :class:`AppContainerFake` to the run's pin and instance."""
        bound = check_instance(ctx.run_instance, owner="app_container")
        assert bound is not None
        self.instance = bound
        if self._init_pin is not None:
            self.pin = ctx.pin if ctx.pin is not None else self._init_pin
        elif self._init_image:
            self.pin = None
        else:
            self.pin = ctx.pin
        self.image = self.pin.ref if self.pin is not None else self._init_image
        return self

    def __init__(
        self,
        *,
        image: str = "",
        command: Sequence[str] = (),
        platform: str = "",
        env: Sequence[str] = (),
        network: str = "host",
        mount_run_dir: bool = True,
        pin: PeerPin | None = None,
        instance: int | None = None,
        **run: Any,
    ) -> None:
        del run
        self._explicit_instance = check_instance(instance, owner="app_container")
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        self._init_image = image
        self._init_pin = pin
        self.image, self.pin, self.instance = (pin.ref if pin is not None else image), pin, resolved_instance
        self.network, self.platform = _check_network(network), _check_platform(platform)
        self.command, self.env, self.mount_run_dir = (
            _check_command(command),
            _parse_env(env),
            _check_mount_run_dir(mount_run_dir),
        )
        self._peer_ports: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
        self._up = False

    @property
    def peer_ports(self) -> Mapping[str, Mapping[str, Any]]:
        """Frozen snapshot of sibling ports delivered by :meth:`set_peer_ports`."""
        return self._peer_ports

    def set_peer_ports(self, ports: Mapping[str, Mapping[str, Any]]) -> None:
        self._peer_ports = _freeze(ports)

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive container settings for ``TestedConfig`` receipts, omitting ``env``."""
        out: dict[str, Any] = {
            "image": self.image,
            "command": list(self.command),
            "platform": self.platform,
            "network": self.network,
            "mount_run_dir": self.mount_run_dir,
        }
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    def ports(self) -> dict[str, dict[str, Any]]:
        return {}

    def artifacts(self) -> dict[str, str]:
        return {}

    def start(self) -> None:
        self._up = True

    def stop(self) -> None:
        self._up = False

    def alive(self) -> bool:
        return self._up


__all__ = ["AppContainerFake"]
