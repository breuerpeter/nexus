"""Native host backend for the PX4 Software In The Loop (SITL) peer.

Runs PX4 directly on the host through :class:`~nexus_uav._src.peers.process.ProcessPeer` without a container runtime,
supporting Apple Silicon macOS and container-free Linux hosts.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import platform as platform_mod
import shutil
import subprocess
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from nexus_uav._src.core import logger
from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.peers.process import ProcessPeer
from nexus_uav._src.peers.xrce_agent import AGENT_PORT

from . import checkout

Backend = Literal["docker", "native"]
BackendMode = Literal["auto", "docker", "native"]
BACKEND_ENV = "NEXUS_PX4_BACKEND"
BACKENDS: tuple[str, ...] = ("auto", "docker", "native")
BUILD_STAMP_NAME = ".nexus_build_stamp"
DOCKER_BUILD_STAMP = "docker"
LOCK_DIR = Path("/tmp")


def backend_mode(backend: str | None = None) -> BackendMode:
    """Return the normalized PX4 backend selector, ``"auto"``, ``"docker"``, or ``"native"``."""
    if backend is None:
        raw = os.environ.get(BACKEND_ENV)
        source, choice = BACKEND_ENV, ("auto" if raw is None else raw.strip().lower())
    else:
        if not isinstance(backend, str):
            raise ValueError(f"backend must be one of {', '.join(BACKENDS)}, got {backend!r}")
        raw, source, choice = backend, "backend", backend.strip().lower()
    if choice == "auto":
        return "auto"
    if choice == "docker":
        return "docker"
    if choice == "native":
        return "native"
    raise ValueError(f"{source}: unsupported PX4 backend {raw!r}; expected one of {', '.join(BACKENDS)}")


def resolve_backend(backend: str | None = None, *, platform: str | None = None) -> Backend:
    """Resolve the effective PX4 SITL backend, ``"docker"`` or ``"native"``.

    Explicit ``backend`` overrides :data:`BACKEND_ENV`. Under ``"auto"``, macOS picks ``"native"`` and
    every other platform picks ``"docker"``. Raises ``ValueError`` for values outside :data:`BACKENDS`.
    """
    choice = backend_mode(backend)
    if choice == "auto":
        return "native" if (sys.platform if platform is None else platform) == "darwin" else "docker"
    return choice


def px4_binary(tree: Path) -> Path:
    """Return the built native ``px4`` executable path under ``tree``."""
    return tree / "build/px4_sitl_default/bin/px4"


def native_build_stamp(tree: Path) -> str:
    """Return the build stamp identifying native host output for ``tree``."""
    return f"native:{sys.platform}:{platform_mod.machine()}:{tree.resolve()}"


def build_lock_path(tree: Path) -> Path:
    """Return the cache-side build lock path for ``tree``, keeping the checkout clean."""
    digest = hashlib.sha256(str(tree.resolve()).encode()).hexdigest()[:16]
    return cache_root() / checkout.NAME / "build_locks" / f"{digest}.lock"


@contextmanager
def build_lock(tree: Path) -> Generator[None]:
    """Serialize PX4 container and native builds sharing ``tree`` across processes."""
    lock_path = build_lock_path(tree)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def prepare_build_dir(tree: Path, expected_stamp: str) -> Path:
    """Clear unstamped or foreign output under ``build/px4_sitl_default`` while preserving ``rootfs``."""
    build_dir = tree / "build/px4_sitl_default"
    if build_dir.is_symlink():
        build_dir.unlink()
    elif build_dir.exists():
        if not build_dir.is_dir():
            build_dir.unlink()
        else:
            stamp_file = build_dir / BUILD_STAMP_NAME
            current_stamp = stamp_file.read_text().strip() if stamp_file.is_file() else None
            if current_stamp != expected_stamp:
                logger.info(f"clearing unstamped or foreign PX4 build output in {build_dir} while keeping rootfs")
                for entry in build_dir.iterdir():
                    if entry.name == "rootfs":
                        continue
                    if entry.is_symlink() or not entry.is_dir():
                        entry.unlink()
                    else:
                        shutil.rmtree(entry)
    return build_dir


def write_build_stamp(tree: Path, stamp: str) -> None:
    """Record ``stamp`` inside ``build/px4_sitl_default`` after a build succeeds."""
    build_dir = tree / "build/px4_sitl_default"
    if build_dir.is_dir():
        (build_dir / BUILD_STAMP_NAME).write_text(f"{stamp}\n")


def _clean_host_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy ``base_env`` without ambient ``PX4_*`` variables so shell state never leaks into builds or runs."""
    source = os.environ if base_env is None else base_env
    return {k: v for k, v in source.items() if not k.startswith("PX4_")}


def build_native(tree: Path, *, rebuild: bool = False) -> Path:
    """Build or verify the native ``px4`` binary for ``tree``.

    Source checkouts, trees with a ``Makefile``, always run incremental ``make px4_sitl_default`` under
    :func:`build_lock` so local edits and commit switches rebuild cleanly, first clearing any foreign build output
    while keeping ``rootfs``. Prebuilt-only trees without a ``Makefile`` reuse an existing executable
    ``build/px4_sitl_default/bin/px4`` unless ``rebuild`` is true.
    """
    binary = px4_binary(tree)
    if not (tree / "Makefile").is_file():
        if not rebuild and binary.is_file() and os.access(binary, os.X_OK):
            return binary
        raise RuntimeError(f"no PX4 tree at {tree}: point the PX4 pin at a checkout, or at a commit to fetch")

    expected_stamp = native_build_stamp(tree)
    with build_lock(tree):
        prepare_build_dir(tree, expected_stamp)
        logger.info(f"building native PX4 SITL in {tree} (incremental; a cold build takes minutes) ...")
        env = {**_clean_host_env(), "NO_PX4_CONTAINERS": "1"}
        try:
            result = subprocess.run(["make", "px4_sitl_default"], cwd=tree, env=env, check=False)
        except FileNotFoundError as exc:
            raise RuntimeError(f"cannot build PX4 SITL natively in {tree}: 'make' was not found on PATH") from exc
        if result.returncode != 0:
            raise RuntimeError(f"native PX4 SITL build failed in {tree} (exit code {result.returncode})")
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            raise RuntimeError(f"native PX4 SITL build in {tree} produced no executable {binary}")
        write_build_stamp(tree, expected_stamp)
    return binary


def stage_etc(source_etc: Path, dest_etc: Path, overlays: Mapping[Path, str] | None = None) -> Path:
    """Stage a per-run startup overlay at ``dest_etc`` backed by symlinks to ``source_etc``."""
    if not source_etc.is_dir():
        raise RuntimeError(f"PX4 build lacks {source_etc}: build PX4 SITL before launching")
    normalized: dict[Path, str] = {}
    expanded_dirs: set[Path] = {Path(".")}
    for raw_rel, content in (overlays or {}).items():
        rel = Path(raw_rel)
        if rel.is_absolute() or ".." in rel.parts or rel == Path("."):
            raise ValueError(f"overlay path {raw_rel!r} must stay relative inside startup tree")
        normalized[rel] = content
        parent = rel.parent
        while parent != Path("."):
            expanded_dirs.add(parent)
            parent = parent.parent
    if dest_etc.is_symlink():
        dest_etc.unlink()
    elif dest_etc.exists():
        shutil.rmtree(dest_etc)
    dest_etc.mkdir(parents=True, exist_ok=True)
    for rel_dir in sorted(expanded_dirs, key=lambda p: len(p.parts)):
        src_dir = source_etc if rel_dir == Path(".") else source_etc / rel_dir
        dst_dir = dest_etc if rel_dir == Path(".") else dest_etc / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        if src_dir.is_dir():
            for entry in sorted(src_dir.iterdir()):
                rel_entry = Path(entry.name) if rel_dir == Path(".") else rel_dir / entry.name
                if rel_entry not in normalized and rel_entry not in expanded_dirs:
                    (dst_dir / entry.name).symlink_to(entry.resolve())
    for rel_path, content in normalized.items():
        target = dest_etc / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return dest_etc


def resolve_log_path(work: Path, storage_root: str) -> Path:
    """Check ``storage_root`` and return ``<work>/<storage_root>/log`` inside ``work``.

    Rejects absolute paths, ``..`` segments, and any existing ancestor symlink or non-directory inside ``work``
    before the caller creates directories or unlinks anything.
    """
    root_path = Path(storage_root)
    if root_path.is_absolute():
        raise ValueError(f"PX4 storage root {storage_root!r} must stay relative inside working store {work}")
    if ".." in root_path.parts:
        raise ValueError(f"PX4 storage root {storage_root!r} escapes working store {work}")
    work_resolved = work.resolve()
    cur = work_resolved
    for part in root_path.parts:
        if part == ".":
            continue
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"PX4 storage root {storage_root!r} traverses symlink {cur} inside working store {work}")
        if cur.exists():
            if not cur.is_dir():
                raise ValueError(
                    f"PX4 storage root {storage_root!r} traverses non-directory {cur} inside working store {work}"
                )
            if not cur.resolve().is_relative_to(work_resolved):
                raise ValueError(f"PX4 storage root {storage_root!r} escapes working store {work}")
    return cur / "log"


def prepare_work_dir(work: Path, *, log_dir: Path, storage_root: str, clean: bool) -> Path:
    """Prepare the native PX4 working store and symlink ``<work>/<storage_root>/log`` to ``log_dir``.

    Checks that ``storage_root`` and all existing ancestors stay inside ``work`` before changing the filesystem, and
    refuses to delete an existing non-empty log directory or regular file at the log path.
    """
    resolve_log_path(work, storage_root)
    if clean:
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    for entry in work.iterdir():
        if entry.is_symlink():
            entry.unlink()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_link = resolve_log_path(work, storage_root)
    log_link.parent.mkdir(parents=True, exist_ok=True)
    if log_link.is_symlink():
        log_link.unlink()
    elif log_link.exists():
        if log_link.is_dir():
            try:
                log_link.rmdir()
            except OSError as exc:
                raise RuntimeError(
                    f"refusing to replace non-empty PX4 log directory {log_link}; clear it or pass clean=True"
                ) from exc
        else:
            raise RuntimeError(
                f"refusing to replace existing file at PX4 log path {log_link}; remove it or pass clean=True"
            )
    log_link.symlink_to(log_dir.resolve())
    return work


def build_native_env(
    *,
    airframe: str,
    instance: int,
    params: Mapping[str, str] | None = None,
    use_param_env: bool = False,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the subprocess environment for a native PX4 SITL launch."""
    env = _clean_host_env(base_env)
    # Force loopback address so TCP connect works identically on macOS and Linux (stock SITL connects to 0.0.0.0).
    env["PX4_SIM_MODEL"] = f"none_{airframe}"
    env["PX4_SIM_HOSTNAME"] = "127.0.0.1"
    env["PX4_UXRCE_DDS_PORT"] = str(AGENT_PORT + instance)
    if instance:
        env["PX4_UXRCE_DDS_NS"] = f"px4_{instance}"
    if use_param_env and params:
        env.update({f"PX4_PARAM_{key}": value for key, value in params.items()})
    return env


def native_lock_free(instance: int, *, lock_dir: Path | None = None) -> bool:
    """Return whether PX4's own ``px4_lock-<instance>`` file lock is free on the host.

    Returns ``True`` only when the lock file doesn't exist or an exclusive non-blocking lock probe succeeds. Treats
    ``PermissionError`` and any other ``OSError`` on an existing lock file as busy.
    """
    base = LOCK_DIR if lock_dir is None else lock_dir
    try:
        fd = os.open(base / f"px4_lock-{instance}", os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        try:
            fcntl.lockf(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return True
    finally:
        os.close(fd)


class NativePx4Process(ProcessPeer):
    """Host subprocess wrapper running one native PX4 SITL instance on :class:`ProcessPeer`."""

    name = checkout.NAME
    clock = "stepped"

    def __init__(
        self,
        *,
        instance: int,
        log_dir: Path,
        cmd: Sequence[str],
        cwd: Path,
        env: Mapping[str, str],
        stop_grace: float = 10.0,
    ) -> None:
        super().__init__(instance=instance, log_dir=log_dir)
        self._cmd, self._cwd, self._env, self.stop_grace = [str(p) for p in cmd], str(cwd), dict(env), stop_grace

    def command(self) -> Sequence[str]:
        return self._cmd

    def popen_kwargs(self) -> dict[str, Any]:
        return {"cwd": self._cwd, "env": self._env}


__all__ = [
    "BACKENDS",
    "BACKEND_ENV",
    "BUILD_STAMP_NAME",
    "DOCKER_BUILD_STAMP",
    "LOCK_DIR",
    "Backend",
    "BackendMode",
    "NativePx4Process",
    "backend_mode",
    "build_lock",
    "build_lock_path",
    "build_native",
    "build_native_env",
    "native_build_stamp",
    "native_lock_free",
    "prepare_build_dir",
    "prepare_work_dir",
    "px4_binary",
    "resolve_backend",
    "resolve_log_path",
    "stage_etc",
    "write_build_stamp",
]
