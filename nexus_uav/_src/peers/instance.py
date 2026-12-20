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

import contextlib
import fcntl
import os
import socket
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import IO, Literal

COUNT = 256  # the instances a machine holds


def lock_dir() -> Path:
    """Return the instance lock directory: ``$NEXUS_INSTANCE_LOCK_DIR`` or ``<tempdir>/nexus/instances``."""
    if env := os.environ.get("NEXUS_INSTANCE_LOCK_DIR"):
        return Path(env).expanduser().absolute()
    return Path(tempfile.gettempdir()) / "nexus" / "instances"


def _ensure_lock_dir(path: Path, *, shared: bool) -> None:
    """Create ``path``; for the shared default namespace, set sticky ``0o1777`` so different users share it."""
    missing: list[Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    path.mkdir(parents=True, exist_ok=True)
    if shared:
        for directory in (*reversed(missing), path):
            with contextlib.suppress(OSError):
                os.chmod(directory, 0o1777)


def _open_lock(path: Path) -> IO[bytes]:
    """Open ``path`` for ``flock`` safely across users without truncating or failing on another owner."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    except PermissionError:
        # On Linux with fs.protected_regular, O_CREAT fails on another user's lock file inside a sticky
        # directory; opening O_RDONLY succeeds and BSD flock(LOCK_EX) works on read-only descriptors.
        fd = os.open(path, os.O_RDONLY)
    else:
        with contextlib.suppress(OSError):
            os.chmod(fd, 0o666)
    return os.fdopen(fd, "rb")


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


def claim_instance(peers: Iterable[type] = ()) -> InstanceClaim:
    """Return a claim on the lowest instance free on this machine for every peer class in ``peers``.

    Args:
        peers: Peer classes whose optional ``instance_free(instance)`` predicate must return ``True``.

    Returns:
        An :class:`InstanceClaim` holding the exclusive lock until :meth:`InstanceClaim.stop`.

    Raises:
        RuntimeError: Every one of 256 instances is in use.
    """
    checks: list[Callable[[int], bool]] = [
        c.instance_free for c in peers if callable(getattr(c, "instance_free", None))
    ]
    locks = lock_dir()
    _ensure_lock_dir(locks, shared=not os.environ.get("NEXUS_INSTANCE_LOCK_DIR"))
    for instance in range(COUNT):
        lock = _open_lock(locks / f"{instance}.lock")  # the claim closes it at its stop
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            continue
        try:
            free = all(check(instance) for check in checks)
        except BaseException:
            lock.close()
            raise
        if free:
            return InstanceClaim(instance, lock)
        lock.close()
    raise RuntimeError(f"no free instance on this machine: {COUNT} are in use")


__all__ = ["COUNT", "InstanceClaim", "claim_instance", "lock_dir", "port_free"]
