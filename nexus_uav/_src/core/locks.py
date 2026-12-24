"""Symlink-safe, multi-user advisory lock directory and User Datagram Protocol (UDP) push-port claims.

Both instance locks (:mod:`nexus_uav._src.peers.instance`) and published UDP push client-port reservations
(:mod:`nexus_uav._src.core.loop`) share one verified lock directory, ``$NEXUS_INSTANCE_LOCK_DIR`` or
``<tempdir>/nexus/instances``, created with ``0o755`` on ``nexus`` and sticky ``0o1777`` on ``instances``.
Every traversal uses directory-descriptor-relative ``O_NOFOLLOW`` opens so symlinks and named pipes in
shared temporary directories can't redirect opens or permission updates.
"""

from __future__ import annotations

import errno
import fcntl
import os
import socket
import stat
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import IO

_RACE_ATTEMPTS = 20
_RACE_DELAY_S = 0.01
_MAX_SYMLINK_HOPS = 40
_DEFAULT_EPHEMERAL_ATTEMPTS = 64

_PUSH_PORT_LOCK = threading.Lock()
_CLAIMED_PUSH_PORTS: set[int] = set()


def lock_dir() -> Path:
    """Return the shared lock directory: ``$NEXUS_INSTANCE_LOCK_DIR`` or ``<tempdir>/nexus/instances``."""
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
        if created:
            try:
                os.fchmod(fd, mkdir_mode)
            except BaseException:
                os.close(fd)
                raise
        return fd
    raise PermissionError(f"could not open lock subdirectory {name!r}")


def _is_trusted_system_symlink(parent_st: os.stat_result, link_st: os.stat_result) -> bool:
    """Return whether a symlink belongs to root inside a root-owned directory not writable by group or others."""
    return link_st.st_uid == 0 and parent_st.st_uid == 0 and (parent_st.st_mode & 0o022) == 0


def _read_trusted_symlink(
    parent_fd: int,
    part: str,
    *,
    is_trusted: Callable[[os.stat_result, os.stat_result], bool] = _is_trusted_system_symlink,
) -> str:
    """Verify symlink ``part`` inside ``parent_fd`` and read its target from the same inode when ``O_PATH`` exists."""
    o_path = getattr(os, "O_PATH", None)
    if o_path is not None:
        link_fd = os.open(part, o_path | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            link_st = os.fstat(link_fd)
            if not stat.S_ISLNK(link_st.st_mode):
                raise OSError(errno.ENOTDIR, "not a directory or symlink", part)
            if not is_trusted(os.fstat(parent_fd), link_st):
                raise OSError(errno.ELOOP, "refusing to follow untrusted symlink in lock path", part)
            return os.readlink("", dir_fd=link_fd)
        finally:
            os.close(link_fd)
    link_st = os.lstat(part, dir_fd=parent_fd)
    if not stat.S_ISLNK(link_st.st_mode):
        raise OSError(errno.ENOTDIR, "not a directory or symlink", part)
    if not is_trusted(os.fstat(parent_fd), link_st):
        raise OSError(errno.ELOOP, "refusing to follow untrusted symlink in lock path", part)
    return os.readlink(part, dir_fd=parent_fd)


def _open_lock_dir_fd(
    path: Path,
    *,
    shared_default: bool,
    create: bool,
    is_trusted: Callable[[os.stat_result, os.stat_result], bool] = _is_trusted_system_symlink,
) -> int | None:
    """Traverse and open ``path`` as a verified non-symlink directory descriptor, optionally creating missing folders."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if shared_default:
        # Step through both default components via dir_fd + O_NOFOLLOW so neither can be a symlink.
        cur_fd = os.open(Path(tempfile.gettempdir()), os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part, sticky in (("nexus", False), ("instances", True)):
                if create:
                    next_fd = _open_or_create_subdir(cur_fd, part, sticky=sticky)
                else:
                    try:
                        next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                    except FileNotFoundError:
                        os.close(cur_fd)
                        return None
                os.close(cur_fd)
                cur_fd = next_fd
        except BaseException:
            os.close(cur_fd)
            raise
        return cur_fd

    if not path.is_absolute():
        path = path.absolute()
    if path.name in ("", ".", ".."):
        raise ValueError("lock directory path must name a folder")

    # Use search-only O_PATH traversal on existing ancestors so search-only dirs (such as 0o711) stay reachable.
    traverse_flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    cur_fd = os.open("/", getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY)
    pending = deque(path.parts[1:-1])
    hops = 0
    try:
        while pending:
            part = pending.popleft()
            if part in ("", "."):
                continue
            if part == "..":
                next_fd = os.open("..", traverse_flags, dir_fd=cur_fd)
                os.close(cur_fd)
                cur_fd = next_fd
                continue
            try:
                next_fd = os.open(part, traverse_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create:
                    os.close(cur_fd)
                    return None
                if pending and pending[0] == "..":
                    raise
                next_fd = _open_or_create_subdir(cur_fd, part, sticky=False)
            except OSError as exc:
                if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
                    raise
                target = Path(_read_trusted_symlink(cur_fd, part, is_trusted=is_trusted))
                hops += 1
                if hops > _MAX_SYMLINK_HOPS:
                    raise OSError(errno.ELOOP, "too many symlink levels in lock path", part) from None
                if target.is_absolute():
                    next_fd = os.open("/", getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY)
                    pending.extendleft(reversed(target.parts[1:]))
                else:
                    pending.extendleft(reversed(target.parts))
                    continue
            os.close(cur_fd)
            cur_fd = next_fd
        if create:
            final_fd = _open_or_create_subdir(cur_fd, path.name, sticky=True)
        else:
            try:
                final_fd = os.open(path.name, dir_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                os.close(cur_fd)
                return None
        os.close(cur_fd)
        return final_fd
    except BaseException:
        os.close(cur_fd)
        raise


def open_lock_dir(
    path: Path | None = None,
    *,
    shared_default: bool | None = None,
    is_trusted: Callable[[os.stat_result, os.stat_result], bool] = _is_trusted_system_symlink,
) -> int:
    """Open ``path`` (defaulting to :func:`lock_dir`) as a verified non-symlink directory descriptor, creating missing folders."""
    resolved_path = lock_dir() if path is None else path
    is_default = (not os.environ.get("NEXUS_INSTANCE_LOCK_DIR")) if shared_default is None else shared_default
    dir_fd = _open_lock_dir_fd(resolved_path, shared_default=is_default, create=True, is_trusted=is_trusted)
    assert dir_fd is not None
    return dir_fd


def open_existing_lock_dir(
    path: Path | None = None,
    *,
    shared_default: bool | None = None,
    is_trusted: Callable[[os.stat_result, os.stat_result], bool] = _is_trusted_system_symlink,
) -> int | None:
    """Open existing ``path`` (defaulting to :func:`lock_dir`) as a verified directory descriptor, or ``None`` if missing."""
    resolved_path = lock_dir() if path is None else path
    is_default = (not os.environ.get("NEXUS_INSTANCE_LOCK_DIR")) if shared_default is None else shared_default
    return _open_lock_dir_fd(resolved_path, shared_default=is_default, create=False, is_trusted=is_trusted)


def open_lock_in(dir_fd: int, name: str, *, label: str = "instance lock") -> IO[bytes]:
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
                    raise OSError(f"{label} {name!r} is not a regular file")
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
                    raise OSError(f"{label} {name!r} is not a regular file")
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
    raise PermissionError(f"could not open {label} {name!r}")


class PushPortClaim:
    """Run-wide in-process and cross-process advisory reservation for a published UDP push client port."""

    def __init__(self, port: int, lock_file: IO[bytes]) -> None:
        self.port = port
        self._lock_file: IO[bytes] | None = lock_file

    def release(self) -> None:
        """Release the advisory file lock and in-process claim for :attr:`port`. Idempotent."""
        lock_file = self._lock_file
        if lock_file is None:
            return
        self._lock_file = None
        try:
            lock_file.close()
        finally:
            with _PUSH_PORT_LOCK:
                _CLAIMED_PUSH_PORTS.discard(self.port)


def try_claim_push_port(port: int) -> PushPortClaim | None:
    """Claim ``port`` without blocking across threads and processes, or return ``None`` if already held."""
    with _PUSH_PORT_LOCK:
        if port in _CLAIMED_PUSH_PORTS:
            return None
        _CLAIMED_PUSH_PORTS.add(port)
    lock_file: IO[bytes] | None = None
    try:
        dir_fd = open_lock_dir()
        try:
            lock_file = open_lock_in(dir_fd, f"push-port-{port}.lock", label="push port lock")
        finally:
            os.close(dir_fd)
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                lock_file.close()
                with _PUSH_PORT_LOCK:
                    _CLAIMED_PUSH_PORTS.discard(port)
                return None
            raise
        return PushPortClaim(port, lock_file)
    except BaseException:
        if lock_file is not None:
            try:
                lock_file.close()
            except OSError:
                pass
        with _PUSH_PORT_LOCK:
            _CLAIMED_PUSH_PORTS.discard(port)
        raise


def is_push_port_claimed(port: int) -> bool:
    """Return whether a live UDP push-port claim holds ``port`` in this or another process.

    Checks the in-process claimed set first, then probes an existing ``push-port-<port>.lock`` file
    inside the verified :func:`lock_dir` without creating directories or lockfiles.
    """
    with _PUSH_PORT_LOCK:
        if port in _CLAIMED_PUSH_PORTS:
            return True
    try:
        dir_fd = open_existing_lock_dir()
    except OSError:
        return False
    if dir_fd is None:
        return False
    readonly_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    name = f"push-port-{port}.lock"
    try:
        for attempt in range(_RACE_ATTEMPTS):
            try:
                fd = os.open(name, readonly_flags, dir_fd=dir_fd)
            except FileNotFoundError:
                return False
            except PermissionError:
                if attempt + 1 < _RACE_ATTEMPTS:
                    time.sleep(_RACE_DELAY_S)
                    continue
                return True
            except OSError:
                # Never follow symlinks or special entries; skip the port conservatively.
                return True
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    return True
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        return True
                    raise
                fcntl.flock(fd, fcntl.LOCK_UN)
                return False
            finally:
                os.close(fd)
        return True
    finally:
        os.close(dir_fd)


def bind_unclaimed_udp(host: str, *, max_attempts: int = _DEFAULT_EPHEMERAL_ATTEMPTS) -> socket.socket:
    """Bind an ephemeral UDP socket on ``host`` avoiding any port reserved by a live push-port claim."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    ipv6_v6only = getattr(socket, "IPV6_V6ONLY", None) if family == socket.AF_INET6 else None
    rejected: list[socket.socket] = []
    try:
        for _ in range(max_attempts):
            sock = socket.socket(family, socket.SOCK_DGRAM)
            try:
                if ipv6_v6only is not None:
                    try:
                        sock.setsockopt(socket.IPPROTO_IPV6, ipv6_v6only, 1)
                    except OSError:
                        pass
                sock.bind((host, 0))
                port = int(sock.getsockname()[1])
            except BaseException:
                sock.close()
                raise
            if is_push_port_claimed(port):
                rejected.append(sock)
                continue
            return sock
        raise OSError(f"no unclaimed ephemeral UDP port available on {host!r}")
    finally:
        for sock in rejected:
            try:
                sock.close()
            except OSError:
                pass


__all__ = [
    "PushPortClaim",
    "bind_unclaimed_udp",
    "is_push_port_claimed",
    "lock_dir",
    "open_existing_lock_dir",
    "open_lock_dir",
    "open_lock_in",
    "try_claim_push_port",
]
