"""The instance a run holds on this machine, which numbers every address its peers use.

A run owns every address its peers use, so it picks one instance for every peer: the lowest one no other run
holds and that each peer it starts finds free. A peer's class states what makes an instance busy for it in an
optional ``instance_free(instance)``, such as a port of its own that another process holds. A run holds its
instance with a lock on a file of its own, taken without waiting, which the run releases when it stops its
peers. So two runs that start at once take two instances.

The lock folder lives under the system temporary directory, ``<tempdir>/nexus/instances/``, shared across
different home directories and users on the same host. Set ``NEXUS_INSTANCE_LOCK_DIR`` to isolate locks
in tests or custom deployments.
"""

from __future__ import annotations

import fcntl
import os
import socket
from collections.abc import Callable, Iterable
from typing import IO, Literal

from nexus_uav._src.core.locks import (
    _is_trusted_system_symlink,
    is_push_port_claimed,
    lock_dir,
    open_lock_dir,
    open_lock_in,
)

COUNT = 255  # instances 0..254 so 1-byte MAVLink system identifiers (instance + 1) stay in 1..255


def check_instance(instance: int | None, *, owner: str = "peer") -> int | None:
    """Check an optional explicit run instance index (0 through 254) and return it or ``None``."""
    if instance is None:
        return None
    if isinstance(instance, bool) or not isinstance(instance, int) or not 0 <= instance < COUNT:
        raise ValueError(f"{owner} instance must be an integer in 0..{COUNT - 1}, got {instance!r}")
    return instance


def port_free(host: str, port: int, *, proto: Literal["tcp", "udp"] = "tcp") -> bool:
    """Return whether a socket can bind ``host:port`` for ``proto`` (``"tcp"`` or ``"udp"``).

    For Transmission Control Protocol (TCP), sets ``SO_REUSEADDR`` so connections in ``TIME_WAIT`` don't mark
    a port busy while active listeners still block it. For User Datagram Protocol (UDP), binds without
    ``SO_REUSEADDR`` so any active listener on the port marks it busy.

    Args:
        host: Host address to bind, such as ``"0.0.0.0"`` or ``"127.0.0.1"``.
        port: Port number to probe (1 through 65535).
        proto: Transport protocol, ``"tcp"`` or ``"udp"``.

    Returns:
        ``True`` if the port is free to bind, else ``False``.

    Raises:
        ValueError: ``proto`` is neither ``"tcp"`` nor ``"udp"``, or ``port`` is outside ``1..65535``.
    """
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"port must be an integer in 1..65535, got {port!r}")
    if proto == "tcp":
        kind = socket.SOCK_STREAM
    elif proto == "udp":
        if is_push_port_claimed(port):
            return False
        kind = socket.SOCK_DGRAM
    else:
        raise ValueError(f"unsupported protocol {proto!r}; expected 'tcp' or 'udp'")
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, kind) as sock:
        if proto == "tcp":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


class InstanceClaim:
    """The run's hold on its instance: a lock file, which ``stop`` closes, freeing the instance.

    The run stops it with its peers, after them, so the instance stays held while any of them runs. It speaks the
    peer contract for that alone: it starts no process.
    """

    def __init__(self, instance: int, lock: IO) -> None:
        self.instance = instance
        self._lock: IO | None = lock

    def start(self) -> None:
        """Nothing: the claim holds its instance from the moment the run makes it."""

    def stop(self) -> None:
        """Release the instance. Idempotent."""
        if self._lock is not None:
            self._lock.close()  # closing the file releases its lock, and the instance is free again
            self._lock = None

    def alive(self) -> bool:
        """Whether the claim still holds its instance."""
        return self._lock is not None

    def artifacts(self) -> dict:
        """No file: the claim writes none."""
        return {}

    def __enter__(self) -> InstanceClaim:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def claim_instance(peers: Iterable[type] = (), *, instance: int | None = None) -> InstanceClaim:
    """Return a claim on the lowest free instance (or a specific ``instance``) for every peer class in ``peers``.

    Args:
        peers: Peer classes whose optional ``instance_free(instance)`` predicate must return ``True``.
        instance: Optional specific instance index to claim instead of scanning from ``0``.

    Returns:
        An :class:`InstanceClaim` holding the exclusive lock until :meth:`InstanceClaim.stop`.

    Raises:
        ValueError: ``instance`` isn't an integer from ``0`` through ``254``.
        RuntimeError: The requested instance or all 255 instances are in use.
    """
    if instance is not None:
        if isinstance(instance, bool) or not isinstance(instance, int) or not 0 <= instance < COUNT:
            raise ValueError(f"instance must be an integer in 0..{COUNT - 1}, got {instance!r}")
        candidates: Iterable[int] = (instance,)
    else:
        candidates = range(COUNT)
    checks: list[Callable[[int], bool]] = []
    for peer in peers:
        check = getattr(peer, "instance_free", None)
        if callable(check):
            checks.append(check)
    locks = lock_dir()
    dir_fd = open_lock_dir(
        locks,
        shared_default=not os.environ.get("NEXUS_INSTANCE_LOCK_DIR"),
        is_trusted=_is_trusted_system_symlink,
    )
    try:
        for cand in candidates:
            lock = open_lock_in(dir_fd, f"{cand}.lock")  # the claim closes it at its stop
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lock.close()
                continue
            try:
                free = all(check(cand) for check in checks)
            except BaseException:
                lock.close()
                raise
            if free:
                return InstanceClaim(cand, lock)
            lock.close()
    finally:
        os.close(dir_fd)
    if instance is not None:
        raise RuntimeError(f"requested run instance {instance} is already in use")
    raise RuntimeError(f"no free instance on this machine: {COUNT} are in use")


__all__ = ["COUNT", "InstanceClaim", "check_instance", "claim_instance", "lock_dir", "port_free"]
