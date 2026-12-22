"""A serial link between two peers: two pseudo-terminals wired by a byte relay.

A vehicle's Universal Scene Description (USD) file wires a serial line between two peers with a relationship,
``nexus:serial:<name>``, on one peer's prim targeting the other's. The run opens a :class:`SerialLink` for each
such line, hands one end's path to each peer, and stops the link when it stops the peers. The link speaks the
peer contract for that alone: ``start``, ``stop``, ``alive``, ``artifacts``, and ``name``.
"""

from __future__ import annotations

import os
import tty

from nexus_uav._src.core.relay import _SerialLinkBase
from nexus_uav._src.peers.relay import LinkFaultRelay


def _extract_link_name(line: str) -> str:
    """Extract the short link name from a USD serial relationship path, preserving multi-segment suffixes."""
    _, sep, suffix = line.partition(".nexus:serial:")
    if sep:
        return suffix
    if line.startswith("nexus:serial:"):
        return line.removeprefix("nexus:serial:")
    return line.rsplit(":", 1)[-1]


class SerialLink(_SerialLinkBase):
    """Two pseudo-terminals whose bytes cross over a live relay, standing for one serial line the run owns.

    The link's ``name`` is ``serial link <line>``, where ``line`` is the USD property path of the
    relationship that wires it, such as ``/vehicle/Companion.nexus:serial:autopilot``.

    ``ends`` holds the two paths, each a ``/dev/pts/N`` a peer opens as a serial device: the first for the peer
    whose prim wires the line, the second for the peer at its other end. A :class:`LinkFaultRelay` copies bytes
    between the two ends from the moment the run makes the link, so link cuts, latency, and drops inject directly
    with no duplicate pseudo-terminal code.

    Args:
        line: The USD name of the line the link stands for, which names the relay's thread.
        relay: Optional :class:`LinkFaultRelay` to attach; creates a fresh one when omitted.
        link_name: Optional short link name overriding the suffix parsed from ``line``.
    """

    def __init__(
        self,
        line: str,
        *,
        relay: LinkFaultRelay | None = None,
        link_name: str | None = None,
    ) -> None:
        self.line = line
        self.link_name = _extract_link_name(line) if link_name is None else link_name
        self.name = f"serial link {line}"
        self._masters: list[int] = []
        self._slaves: list[int] = []
        ends: list[str] = []
        try:
            for _ in range(2):
                master, slave = os.openpty()
                self._masters.append(master)
                self._slaves.append(slave)
                tty.setraw(slave)
                os.set_blocking(master, False)
                ends.append(os.ttyname(slave))
            self.ends: tuple[str, str] = (ends[0], ends[1])
            self.relay = relay if relay is not None else LinkFaultRelay(name=self.name)
            self.relay.attach(self._masters[0], self._masters[1], name=self.name)
        except BaseException:
            self._close_fds()
            raise

    def start(self) -> None:
        """Nothing: the link relays from the moment the run makes it."""

    def stop(self) -> None:
        """End the relay and close both ends, so neither path is a device any more. Idempotent."""
        self.relay.stop()
        self._close_fds()

    def alive(self) -> bool:
        """Whether the relay still runs."""
        return self.relay.alive()

    def cut(self) -> None:
        """Cut the serial link in both directions."""
        self.relay.cut()

    def restore(self) -> None:
        """Restore the serial link after :meth:`cut`."""
        self.relay.restore()

    def set_delay_ms(self, ms: float) -> None:
        """Set one-way propagation delay in milliseconds on the serial link."""
        self.relay.set_delay_ms(ms)

    def set_drop_rate(self, rate: float) -> None:
        """Set the chunk drop probability on the serial link."""
        self.relay.set_drop_rate(rate)

    def set_rate_kbps(self, kbps: float | None) -> None:
        """Limit per-direction serial throughput in kilobits per second, or ``None`` for unlimited."""
        self.relay.set_rate_kbps(kbps)

    @property
    def is_stream(self) -> bool:
        """Serial lines are byte streams and can't drop individual datagrams."""
        return self.relay.is_stream

    def fault_links(self) -> dict[str, LinkFaultRelay]:
        """Expose this serial link's relay under its short USD name and full relationship path."""
        return {self.link_name: self.relay, self.line: self.relay}

    def artifacts(self) -> dict:
        """No file: the link writes none."""
        return {}

    def _close_fds(self) -> None:
        for fd in [*self._masters, *self._slaves]:
            try:
                os.close(fd)
            except OSError:
                pass
        self._masters.clear()
        self._slaves.clear()
