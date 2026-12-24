"""The run's port map: each link that leaves the run, by name, to the address its client opens.

The run owns every address. The builder builds a link's end inside the run from those addresses,
the Hardware In The Loop (HIL) server the PX4 controller listens on, and names the links whose
other end sits outside the run here: the offboard link a script opens a client on. A link the run
could name but has nothing behind, the offboard link of a fake PX4 that answers it not, stays out
of the map with the reason, so a lookup fails at once naming it, and a script opens no client on a
link nothing answers.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable, Mapping
from typing import Any


def normalize_bind_host(host: str | None) -> str:
    """Canonicalize a bind host: ``"localhost"`` -> ``"127.0.0.1"`` and ``"*"`` -> ``"0.0.0.0"``."""
    cleaned = host.strip() if isinstance(host, str) else ""
    lowered = cleaned.lower()
    if lowered == "localhost":
        return "127.0.0.1"
    if lowered == "*":
        return "0.0.0.0"
    return cleaned


def effective_bind_host(entry: Mapping[str, Any]) -> str:
    """Return the effective listener bind host for a network port entry.

    Matches :meth:`~nexus_uav._src.core.loop.SessionRunner._setup_port_proxies`: an explicit non-empty ``host``
    wins (canonicalized via :func:`normalize_bind_host`); a User Datagram Protocol (UDP) push entry omitting
    ``host`` derives its bind address from ``peer_host``; otherwise an omitted host defaults to ``"127.0.0.1"``.
    """
    host_str = normalize_bind_host(entry.get("host"))
    if host_str:
        return host_str
    proto = entry.get("protocol")
    if isinstance(proto, str) and proto.strip().lower() == "udp" and entry.get("direction") == "push":
        peer_host_str = normalize_bind_host(entry.get("peer_host"))
        if not peer_host_str:
            return "127.0.0.1"
        if peer_host_str in ("0.0.0.0", "::"):
            return peer_host_str
        try:
            parsed_ip = ipaddress.ip_address(peer_host_str.split("%", 1)[0])
        except ValueError:
            return "0.0.0.0"
        return peer_host_str if parsed_ip.is_loopback else ("::" if parsed_ip.version == 6 else "0.0.0.0")
    return "127.0.0.1"


def port_endpoint(entry: Any) -> tuple[str, int, str] | None:
    """Return ``(protocol, port, host)`` for a live network port entry, or ``None`` for non-network entries."""
    if not isinstance(entry, Mapping):
        return None
    proto = entry.get("protocol")
    port = entry.get("port")
    if not isinstance(proto, str) or not proto.strip():
        return None
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        return None
    return proto.strip().lower(), port, effective_bind_host(entry)


def _normalize_host(host: str | None) -> tuple[int | None, str, bool]:
    """Return ``(ip_version, canonical_host, is_wildcard)`` matching proxy socket bind semantics.

    An omitted or empty host resolves to IPv4 loopback (``127.0.0.1``), ``0.0.0.0`` and ``*`` are IPv4
    wildcards, and ``::`` is the IPv6 wildcard.
    """
    cleaned = normalize_bind_host(host).lower()
    if not cleaned:
        return 4, "127.0.0.1", False
    bare, sep, zone = cleaned.partition("%")
    try:
        addr = ipaddress.ip_address(bare)
    except ValueError:
        return None, cleaned, False
    canonical = f"{addr}%{zone}" if sep and zone else str(addr)
    return addr.version, canonical, addr.is_unspecified


def hosts_overlap(host_a: str | None, host_b: str | None) -> bool:
    """Return whether two bind addresses overlap on the same protocol and port.

    An omitted or empty host resolves to IPv4 loopback (``127.0.0.1``), ``0.0.0.0`` and ``*`` match IPv4
    addresses only, ``::`` matches IPv6 addresses only, and IPv4 and IPv6 families stay disjoint.
    """
    ver_a, norm_a, wild_a = _normalize_host(host_a)
    ver_b, norm_b, wild_b = _normalize_host(host_b)
    if ver_a is not None and ver_b is not None:
        return ver_a == ver_b and (wild_a or wild_b or norm_a == norm_b)
    return wild_a or wild_b or norm_a == norm_b


class PortMap(dict):
    """The links that leave the run, by name, each to the address its client opens: a mapping of
    plain entries, ``{"protocol": "udp", "port": 14540, "system_id": 1}`` for PX4's offboard link.

    Args:
        links: The links the run names, by name, each to its entry.
        missing: The links the run could have named but keeps out of the map, by name, each to the
            reason, which a lookup of it raises with.
    """

    def __init__(self, links: Mapping[str, dict] | None = None, *, missing: Mapping[str, str] | None = None):
        super().__init__(links or {})
        self._missing = dict(missing or {})

    @classmethod
    def merge(cls, maps: Iterable[Mapping[str, dict]]) -> PortMap:
        """One port map of the links `maps` name, in order: a later map's entry replaces an earlier one's, and a
        link a later map keeps out of its map with a reason leaves the merged map with that reason, as a fake
        peer keeps out a link its component names.
        """
        merged = cls()
        for m in maps:
            for key, reason in getattr(m, "_missing", {}).items():
                merged.pop(key, None)
                merged._missing[key] = reason
            for key, entry in m.items():
                merged[key] = entry
                merged._missing.pop(key, None)
        return merged

    def __missing__(self, key: str):
        if key in self._missing:
            raise KeyError(f"no {key!r} link in this run's port map: {self._missing[key]}")
        raise KeyError(f"no {key!r} link in this run's port map; the links are {sorted(self)}")
