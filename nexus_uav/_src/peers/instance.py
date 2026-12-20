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
import stat
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import IO, Literal

COUNT = 256  # the instances a machine holds
_RACE_ATTEMPTS = 20
_RACE_DELAY_S = 0.01


def lock_dir() -> Path:
    """Return the instance lock directory: ``$NEXUS_INSTANCE_LOCK_DIR`` or ``<tempdir>/nexus/instances``."""
    if env := os.environ.get("NEXUS_INSTANCE_LOCK_DIR"):
        return Path(env).expanduser().absolute()
    return Path(tempfile.gettempdir()) / "nexus" / "instances"


def _open_or_create_subdir(parent_fd: int, name: str, *, sticky: bool) -> int:
    """Open or create ``name`` inside ``parent_fd`` without following symlinks; set ``0o1777`` only if newly created and ``sticky``."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    mkdir_mode = 0o1777 if sticky else 0o755
    for attempt in range(_RACE_ATTEMPTS):
        created = False
        try:
            os.mkdir(name, mkdir_mode, dir_fd=parent_fd)
            created = True
        except FileExistsError:
            pass
        except PermissionError:
            # Another user might have just created parent_fd before finishing its fchmod(0o1777).
            try:
                return os.open(name, dir_flags, dir_fd=parent_fd)
            except (FileNotFoundError, PermissionError):
                if attempt + 1 < _RACE_ATTEMPTS:
                    time.sleep(_RACE_DELAY_S)
                    continue
                raise
        try:
            fd = os.open(name, dir_flags, dir_fd=parent_fd)
        except PermissionError:
            if attempt + 1 < _RACE_ATTEMPTS:
                time.sleep(_RACE_DELAY_S)
                continue
            raise
        if created and sticky:
            try:
                os.fchmod(fd, 0o1777)
            except BaseException:
                os.close(fd)
                raise
        return fd
    raise PermissionError(f"could not open lock subdirectory {name!r}")


def _open_lock_dir(path: Path, *, shared_default: bool) -> int:
    """Open ``path`` as a verified non-symlink directory descriptor, creating missing components safely."""
    if shared_default:
        # Step through both default components via dir_fd + O_NOFOLLOW so neither can be a symlink.
        cur_fd = os.open(Path(tempfile.gettempdir()), os.O_RDONLY | os.O_DIRECTORY)
        steps: list[tuple[str, bool]] = [("nexus", True), ("instances", True)]
    else:
        if not path.name:
            raise ValueError("lock directory path must name a folder")
        # Resolve existing ancestors before the final lock folder so system symlinks such as /var/lock work,
        # while still opening the final lock folder and any created folders via dir_fd + O_NOFOLLOW.
        ancestors: list[str] = []
        base = path.parent
        while not base.exists() and not base.is_symlink() and base != base.parent:
            ancestors.append(base.name)
            base = base.parent
        resolved_base = base.resolve()
        cur_fd = os.open(resolved_base, os.O_RDONLY | os.O_DIRECTORY)
        steps = [*((part, False) for part in reversed(ancestors)), (path.name, True)]
    try:
        for part, sticky in steps:
            next_fd = _open_or_create_subdir(cur_fd, part, sticky=sticky)
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _open_lock_in(dir_fd: int, name: str) -> IO[bytes]:
    """Open regular lock file ``name`` in ``dir_fd`` without following symlinks, hanging on named pipes, or chmodding existing files."""
    create_flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW
    # O_NONBLOCK prevents hanging on a stray named pipe before the S_ISREG check rejects it.
    readonly_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    for attempt in range(_RACE_ATTEMPTS):
        try:
            fd = os.open(name, create_flags, 0o666, dir_fd=dir_fd)
        except FileExistsError:
            try:
                # BSD flock(LOCK_EX) works on O_RDONLY descriptors, avoiding O_CREAT under fs.protected_regular.
                fd = os.open(name, readonly_flags, dir_fd=dir_fd)
            except FileNotFoundError:
                continue
            except PermissionError:
                if attempt + 1 < _RACE_ATTEMPTS:
                    time.sleep(_RACE_DELAY_S)
                    continue
                raise
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError(f"instance lock {name!r} is not a regular file")
            except BaseException:
                os.close(fd)
                raise
            return os.fdopen(fd, "rb")
        except PermissionError:
            try:
                fd = os.open(name, readonly_flags, dir_fd=dir_fd)
            except (FileNotFoundError, PermissionError):
                if attempt + 1 < _RACE_ATTEMPTS:
                    time.sleep(_RACE_DELAY_S)
                    continue
                raise
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError(f"instance lock {name!r} is not a regular file")
            except BaseException:
                os.close(fd)
                raise
            return os.fdopen(fd, "rb")
        else:
            try:
                os.fchmod(fd, 0o666)
            except BaseException:
                os.close(fd)
                raise
            return os.fdopen(fd, "rb")
    raise PermissionError(f"could not open instance lock {name!r}")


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
    dir_fd = _open_lock_dir(locks, shared_default=not os.environ.get("NEXUS_INSTANCE_LOCK_DIR"))
    try:
        for instance in range(COUNT):
            lock = _open_lock_in(dir_fd, f"{instance}.lock")  # the claim closes it at its stop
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
    finally:
        os.close(dir_fd)
    raise RuntimeError(f"no free instance on this machine: {COUNT} are in use")


__all__ = ["COUNT", "InstanceClaim", "claim_instance", "lock_dir", "port_free"]
