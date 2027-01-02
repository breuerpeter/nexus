"""The runner of the Micro XRCE-DDS agent peer: one agent in a container, for one run.

The image builds the agent from the commit the pin names, once per machine and per pin. The container runs on
host networking, as PX4's does, so PX4 reaches the agent on the loopback address, and a writer on the host
finds the agent's topics on the Data Distribution Service (DDS).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from nexus_uav._src.peers import check_peer_attrs, pins
from nexus_uav._src.peers.containers import ContainerPeer, ensure_image
from nexus_uav._src.peers.instance import check_instance, port_free
from nexus_uav._src.peers.pins import PeerPin

from . import AGENT_PORT

if TYPE_CHECKING:
    from nexus_uav._src.config.catalog import CatalogSource

NAME = "xrce_agent"  # the peer's folder name, which names its bundled pin folder, its variable, and its container
IMAGE = "nexus-xrce-agent"
IMAGE_DIR = Path(__file__).with_name("image")
TRANSPORTS = ("udp4", "udp6")
_PIN = re.compile(r"[\w.-]+/[\w.-]+@[0-9a-f]{7,40}")


def check(pin: PeerPin) -> PeerPin:
    """``pin``, checked: it names a commit of a GitHub repository, ``owner/name@<commit>``.

    Raises:
        ValueError: The pin has another form; the message names its source and the form it takes.
    """
    if not _PIN.fullmatch(pin.ref):
        raise ValueError(
            f"{pin.source}: the agent's pin {pin.ref!r} isn't repo@sha, such as eProsima/Micro-XRCE-DDS-Agent@<commit>"
        )
    return pin


def resolve(sources: Sequence[CatalogSource] = ()) -> PeerPin:
    """The peer's pin, checked, through :func:`nexus_uav._src.peers.pins.resolve`.

    Args:
        sources: The catalog sources the run loaded, in load order; none for a run handed its catalog.

    Raises:
        ValueError: The pin isn't in the form :func:`check` takes, or two installed plugins pin it.
    """
    return check(pins.resolve(NAME, sources))


def _image(pin: PeerPin) -> str:
    """The tag of the image that holds the agent ``pin`` names, built when this machine lacks it."""
    repo, sha = pin.ref.split("@", 1)
    return ensure_image(IMAGE_DIR, IMAGE, {"REPO": repo, "SHA": sha})


def prepare(pin: PeerPin | None = None) -> str:
    """Build the agent's image the way a run's first start does, and return its tag.

    For a caller that wants the cold work done outside a run's budget: CI before a flight or a test, or a
    machine's first setup. ``None`` takes the pin with no project catalog.
    """
    return _image(pin or resolve())


class XrceAgent(ContainerPeer):
    """One Micro XRCE-DDS agent container for one run, a :class:`ContainerPeer`.

    Args:
        transport: The transport the agent listens on, ``udp4`` or ``udp6`` (defaults to ``"udp4"``).
        pin: The peer's pin, checked by :meth:`check_pin`.
        instance: The run's instance: the agent listens on ``AGENT_PORT + instance``.
        log_dir: The run's folder: the agent's console is ``xrce_agent/console.log`` there.
        **run: The run's other values, which the peer needs none of.

    Raises:
        ValueError: The transport is none the agent's port takes; raised as the build makes the peer.
    """

    name = NAME
    check_pin = staticmethod(check)
    clock = "on_request"  # the agent keeps no time of its own: it forwards a message when one end sends it
    static_ports = True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset({"transport"})

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the Micro XRCE-DDS agent peer from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        check_peer_attrs(cls, attrs)
        return super().from_usd(ctx, attrs)

    def __init__(
        self,
        *,
        transport: str = "udp4",
        pin: PeerPin | None = None,
        instance: int | None = None,
        log_dir: Path | None = None,
        **run: Any,
    ) -> None:
        if not isinstance(transport, str) or transport not in TRANSPORTS:
            raise ValueError(f"xrce_agent transport {transport!r} is invalid; expected one of {TRANSPORTS}")
        explicit_instance = check_instance(instance, owner="xrce_agent")
        resolved_instance = 0 if explicit_instance is None else explicit_instance
        if log_dir is not None:
            super().__init__(instance=resolved_instance, log_dir=log_dir)
        else:
            self.instance = resolved_instance
            self.dir = None
            self.log_path = None
            self._container = None
            self._log_file = None
        self._explicit_instance = explicit_instance
        self._init_pin = pin
        self.pin = pin
        self.transport = transport

    def bind_run(self, ctx) -> XrceAgent:
        """Bind a Python-constructed :class:`XrceAgent` to the run's pin, instance, and log directory."""
        init_pin = self._init_pin
        explicit_instance = self._explicit_instance
        pin = ctx.pin if ctx.pin is not None else init_pin
        self.__init__(transport=self.transport, pin=pin, instance=int(ctx.run_instance), log_dir=ctx.run_dir)
        self._init_pin = init_pin
        self._explicit_instance = explicit_instance
        return self

    def reserved_ports(self) -> dict[str, dict[str, object]]:
        """Return the internal User Datagram Protocol (UDP) port reserved for the agent before startup."""
        host = "::" if self.transport == "udp6" else "0.0.0.0"
        return {"xrce": {"protocol": "udp", "host": host, "port": AGENT_PORT + self.instance}}

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive Micro XRCE-DDS agent settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {"transport": self.transport}
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    def run_options(self) -> dict:
        """The agent on its instance's port, on host networking."""
        return {
            "image": _image(self.pin),
            "command": ["MicroXRCEAgent", self.transport, "-p", str(AGENT_PORT + self.instance)],
            "network_mode": "host",
        }

    @staticmethod
    def instance_free(instance: int) -> bool:
        """Whether ``instance`` is free for the agent: no process holds its port."""
        return port_free("0.0.0.0", AGENT_PORT + instance, proto="udp")
