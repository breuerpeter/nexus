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
import stat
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
LOCK_DIR = Path("/tmp")
LOCK_DIR_ENV = "NEXUS_PX4_LOCK_DIR"
PERSISTED_STORE_FILES: tuple[str, ...] = (
    "parameters.bson",
    "parameters_backup.bson",
    "dataman",
    "dataman.backup",
)


def native_lock_dir() -> Path:
    """Return the host directory holding PX4's ``px4_lock-<instance>`` files."""
    override = (os.environ.get(LOCK_DIR_ENV) or "").strip()
    return Path(override) if override else LOCK_DIR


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


def px4_binary(build_dir: Path) -> Path:
    """Return the built native ``px4`` executable path inside ``build_dir``."""
    return build_dir / "bin/px4"


def native_build_dir(tree: Path) -> Path:
    """Return the out-of-tree native CMake build folder under the cache root for ``tree``."""
    digest = hashlib.sha256(str(tree.resolve()).encode()).hexdigest()[:16]
    return cache_root() / checkout.NAME / "native_build" / f"{digest}-{sys.platform}-{platform_mod.machine()}"


def native_build_lock_path(build_dir: Path) -> Path:
    """Return the sibling lock path paired with out-of-tree ``build_dir``."""
    return build_dir.parent / f"{build_dir.name}.lock"


@contextmanager
def native_build_lock(build_dir: Path, *, exclusive: bool = True) -> Generator[None]:
    """Hold an exclusive or shared flock on ``build_dir``'s sibling lock file."""
    lock_path = native_build_lock_path(build_dir)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), mode)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _clean_host_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy ``base_env`` without ambient ``PX4_*`` variables so shell state never leaks into builds or runs."""
    source = os.environ if base_env is None else base_env
    return {k: v for k, v in source.items() if not k.startswith("PX4_")}


def _decode_output(stream: bytes | str | None) -> str:
    """Decode a captured subprocess stream to text."""
    if not stream:
        return ""
    return stream.decode(errors="replace") if isinstance(stream, bytes) else stream


def _format_command_output(proc: subprocess.CompletedProcess[Any]) -> str:
    """Combine captured stdout and stderr from a completed command into plain text."""
    parts = [text for stream in (proc.stdout, proc.stderr) if (text := _decode_output(stream).strip())]
    return "\n".join(parts)


def build_native(tree: Path, *, rebuild: bool = False) -> Path:
    """Build or verify the native ``px4`` output folder for ``tree`` and return that folder.

    Source checkouts with a ``CMakeLists.txt`` configure and build out-of-tree under
    ``<cache_root>/px4_sitl/native_build/`` using ``cmake``, leaving ``tree`` and any Docker
    ``build/px4_sitl_default`` output untouched. Prebuilt-only trees without ``CMakeLists.txt``
    reuse an existing executable ``build/px4_sitl_default/bin/px4`` unless ``rebuild`` is true.
    """
    if not (tree / "CMakeLists.txt").is_file():
        prebuilt_dir = tree / "build/px4_sitl_default"
        binary = px4_binary(prebuilt_dir)
        if not rebuild and binary.is_file() and os.access(binary, os.X_OK):
            return prebuilt_dir
        raise RuntimeError(f"no PX4 tree at {tree}: point the PX4 pin at a checkout, or at a commit to fetch")

    build_dir = native_build_dir(tree)
    binary = px4_binary(build_dir)
    with native_build_lock(build_dir, exclusive=True):
        if rebuild:
            if build_dir.is_symlink():
                build_dir.unlink()
            elif build_dir.exists():
                shutil.rmtree(build_dir)
        env = {**_clean_host_env(), "NO_PX4_CONTAINERS": "1"}
        configured = (build_dir / "CMakeCache.txt").is_file() and (
            (build_dir / "build.ninja").is_file() or (build_dir / "Makefile").is_file()
        )
        if not configured:
            if build_dir.is_symlink():
                build_dir.unlink()
            elif build_dir.exists():
                shutil.rmtree(build_dir)
            configure_cmd = ["cmake", "-S", str(tree.resolve()), "-B", str(build_dir)]
            if shutil.which("ninja"):
                configure_cmd.extend(["-G", "Ninja"])
            configure_cmd.append("-DCONFIG=px4_sitl_default")
            logger.info(f"configuring native PX4 SITL in {build_dir} from {tree} ...")
            try:
                cfg = subprocess.run(
                    configure_cmd,
                    env=env,
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(f"cannot build PX4 SITL natively in {tree}: 'cmake' was not found on PATH") from exc
            if cfg.returncode != 0:
                shutil.rmtree(build_dir, ignore_errors=True)
                detail = _format_command_output(cfg)
                suffix = f":\n{detail}" if detail else ""
                raise RuntimeError(
                    f"native PX4 SITL CMake configure failed for {tree} (exit code {cfg.returncode}){suffix}"
                )
            if out := _decode_output(cfg.stdout):
                print(out, end="", flush=True)
        logger.info(f"building native PX4 SITL in {build_dir} (incremental; a cold build takes minutes) ...")
        try:
            result = subprocess.run(
                ["cmake", "--build", str(build_dir), "--parallel"],
                env=env,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"cannot build PX4 SITL natively in {tree}: 'cmake' was not found on PATH") from exc
        if result.returncode != 0:
            detail = _format_command_output(result)
            suffix = f":\n{detail}" if detail else ""
            raise RuntimeError(f"native PX4 SITL build failed in {build_dir} (exit code {result.returncode}){suffix}")
        if out := _decode_output(result.stdout):
            print(out, end="", flush=True)
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            raise RuntimeError(f"native PX4 SITL build in {build_dir} produced no executable {binary}")
    return build_dir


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


def validate_work_dir(work: Path, *, store_root: Path | None = None) -> Path:
    """Check that ``work`` and every ancestor under ``store_root`` stay inside ``store_root`` with no symlinks."""
    if store_root is not None:
        if store_root.exists() and not store_root.is_dir():
            raise ValueError(f"PX4 store root {store_root} must be a directory")
        try:
            rel = work.relative_to(store_root)
        except ValueError as exc:
            raise ValueError(f"PX4 working store {work} escapes store root {store_root}") from exc
        if ".." in rel.parts:
            raise ValueError(f"PX4 working store {work} escapes store root {store_root}")
        root_resolved = store_root.resolve()
        cur = root_resolved
        for part in rel.parts:
            if part == ".":
                continue
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"PX4 working store {work} traverses symlink {cur} inside store root {store_root}")
            if cur.exists():
                if not cur.is_dir():
                    raise ValueError(
                        f"PX4 working store {work} traverses non-directory {cur} inside store root {store_root}"
                    )
                if not cur.resolve().is_relative_to(root_resolved):
                    raise ValueError(f"PX4 working store {work} escapes store root {store_root}")
        return cur
    if work.is_symlink():
        raise ValueError(f"PX4 working store {work} must not be a symlink")
    if work.exists() and not work.is_dir():
        raise ValueError(f"PX4 working store {work} must be a directory")
    return work.resolve()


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


def _is_regular_file(path: Path) -> bool:
    """Return whether ``path`` is a regular file without following symlinks."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def migrate_store_layout(work: Path, storage_root: str) -> None:
    """Migrate persisted PX4 state files between root and nested storage layouts.

    Checks ``work`` and ``storage_root`` for symlink escapes before changing the filesystem, and acts
    only on regular non-symlink files in :data:`PERSISTED_STORE_FILES`.

    When ``storage_root`` resolves below ``work`` (such as ``"./fs"``), moves allowlisted legacy files
    from the root of ``work`` into the target folder without overwriting existing targets. When
    ``storage_root`` resolves to ``work`` itself (such as ``"."``), warns if ``work/fs`` holds
    allowlisted files missing from the root without moving them back.

    Args:
        work: PX4 working store directory for one airframe and instance.
        storage_root: Relative storage root inside ``work`` from PX4's ``CONFIG_BOARD_ROOT_PATH``.

    Raises:
        ValueError: ``work`` is a symlink or non-directory, or ``storage_root`` escapes ``work`` or
            traverses a symlink or non-directory.
    """
    work_resolved = validate_work_dir(work)
    target = resolve_log_path(work, storage_root).parent
    if not work_resolved.exists():
        return
    if target == work_resolved:
        fs_dir = work_resolved / "fs"
        if fs_dir.is_symlink() or not fs_dir.is_dir():
            return
        ignored = [
            name
            for name in PERSISTED_STORE_FILES
            if _is_regular_file(fs_dir / name) and not os.path.lexists(work_resolved / name)
        ]
        if ignored:
            logger.warning(
                f"PX4 storage root is '.' in {work_resolved}; persisted files under {fs_dir} "
                f"will be ignored by this PX4 pin: {', '.join(ignored)}"
            )
        return

    to_move: list[tuple[str, Path, Path]] = []
    conflicts: list[str] = []
    for name in PERSISTED_STORE_FILES:
        src = work_resolved / name
        if src.is_symlink():
            logger.warning(f"skipping symlinked PX4 store entry {src} during layout migration")
            continue
        if not _is_regular_file(src):
            continue
        dst = target / name
        if os.path.lexists(dst):
            conflicts.append(name)
        else:
            to_move.append((name, src, dst))

    if to_move:
        target.mkdir(parents=True, exist_ok=True)
        for _, src, dst in to_move:
            src.rename(dst)
        rel_target = target.relative_to(work_resolved).as_posix()
        migrated = ", ".join(name for name, _, _ in to_move)
        logger.info(f"migrated PX4 store files into {rel_target}/ in {work_resolved}: {migrated}")

    for name in conflicts:
        logger.warning(
            f"leaving legacy PX4 store file {work_resolved / name} in place because {target / name} already exists"
        )


def prepare_work_dir(
    work: Path, *, log_dir: Path, storage_root: str, clean: bool, store_root: Path | None = None
) -> Path:
    """Prepare the native PX4 working store and symlink ``<work>/<storage_root>/log`` to ``log_dir``.

    Checks that ``work`` (and its ancestors under ``store_root``) plus ``storage_root`` stay symlink-free
    before changing the filesystem, and refuses to delete an existing non-empty log directory or regular file.
    """
    validate_work_dir(work, store_root=store_root)
    resolve_log_path(work, storage_root)
    if clean:
        try:
            shutil.rmtree(work)
        except FileNotFoundError:
            pass
    work.mkdir(parents=True, exist_ok=True)
    for entry in work.iterdir():
        if entry.is_symlink():
            entry.unlink()
    if not clean:
        migrate_store_layout(work, storage_root)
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
    base = native_lock_dir() if lock_dir is None else lock_dir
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
    "LOCK_DIR",
    "LOCK_DIR_ENV",
    "PERSISTED_STORE_FILES",
    "Backend",
    "BackendMode",
    "NativePx4Process",
    "backend_mode",
    "build_native",
    "build_native_env",
    "migrate_store_layout",
    "native_build_dir",
    "native_build_lock",
    "native_build_lock_path",
    "native_lock_dir",
    "native_lock_free",
    "prepare_work_dir",
    "px4_binary",
    "resolve_backend",
    "resolve_log_path",
    "stage_etc",
    "validate_work_dir",
]
