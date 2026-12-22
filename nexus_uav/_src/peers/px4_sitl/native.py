"""Native host backend for the PX4 Software In The Loop (SITL) peer.

Runs PX4 directly on the host through :class:`~nexus_uav._src.peers.process.ProcessPeer` without a container runtime,
supporting Apple Silicon macOS and container-free Linux hosts.
"""

from __future__ import annotations

import errno
import fcntl
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from nexus_uav._src.core import logger
from nexus_uav._src.peers.process import ProcessPeer
from nexus_uav._src.peers.xrce_agent import AGENT_PORT

from . import checkout

Backend = Literal["docker", "native"]
BACKEND_ENV = "NEXUS_PX4_BACKEND"
BACKENDS: tuple[str, ...] = ("auto", "docker", "native")
_CONTROLLED_ENV_KEYS = frozenset(
    {
        "PX4_SIM_MODEL",
        "PX4_SYS_AUTOSTART",
        "PX4_SIMULATOR",
        "PX4_SIM_HOSTNAME",
        "PX4_SIM_HOST_ADDR",
        "PX4_UXRCE_DDS_PORT",
        "PX4_UXRCE_DDS_NS",
    }
)


def resolve_backend(backend: str | None = None, *, platform: str | None = None) -> Backend:
    """Resolve the effective PX4 SITL backend (``"docker"`` or ``"native"``).

    Explicit ``backend`` overrides :data:`BACKEND_ENV`. Under ``"auto"``, macOS (``darwin``) picks ``"native"`` and
    every other platform picks ``"docker"``. Raises ``ValueError`` for values outside :data:`BACKENDS`.
    """
    if backend is None:
        raw = os.environ.get(BACKEND_ENV)
        source, choice = BACKEND_ENV, ("auto" if raw is None else raw.strip().lower())
    else:
        if not isinstance(backend, str):
            raise ValueError(f"backend must be one of {', '.join(BACKENDS)}, got {backend!r}")
        raw, source, choice = backend, "backend", backend.strip().lower()
    if choice not in BACKENDS:
        raise ValueError(f"{source}: unsupported PX4 backend {raw!r}; expected one of {', '.join(BACKENDS)}")
    if choice == "auto":
        return "native" if (sys.platform if platform is None else platform) == "darwin" else "docker"
    return "native" if choice == "native" else "docker"


def px4_binary(tree: Path) -> Path:
    """Return the built native ``px4`` executable path under ``tree``."""
    return tree / "build/px4_sitl_default/bin/px4"


def _clean_host_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if base_env is None else base_env
    return {k: v for k, v in source.items() if k not in _CONTROLLED_ENV_KEYS and not k.startswith("PX4_PARAM_")}


def build_native(tree: Path, *, rebuild: bool = False) -> Path:
    """Return an executable native ``px4`` binary for ``tree``, running ``make px4_sitl_default`` when missing."""
    binary = px4_binary(tree)
    if not rebuild and binary.is_file() and os.access(binary, os.X_OK):
        return binary
    if not (tree / "Makefile").is_file():
        raise RuntimeError(f"no PX4 tree at {tree}: point the PX4 pin at a checkout, or at a commit to fetch")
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


def prepare_work_dir(work: Path, *, log_dir: Path, storage_root: str, clean: bool) -> Path:
    """Prepare the native PX4 working store and symlink ``<work>/<storage_root>/log`` to ``log_dir``."""
    if clean:
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    for entry in work.iterdir():
        if entry.is_symlink():
            entry.unlink()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_link = work / Path(storage_root) / "log"
    log_link.parent.mkdir(parents=True, exist_ok=True)
    if log_link.is_symlink() or log_link.is_file():
        log_link.unlink()
    elif log_link.is_dir():
        shutil.rmtree(log_link)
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


def native_lock_free(instance: int, *, lock_dir: Path = Path("/tmp")) -> bool:
    """Return whether PX4's own ``px4_lock-<instance>`` file lock is free on the host."""
    try:
        fd = os.open(lock_dir / f"px4_lock-{instance}", os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return True
    try:
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            return exc.errno not in (errno.EAGAIN, errno.EACCES)
        fcntl.lockf(fd, fcntl.LOCK_UN)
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
    "Backend",
    "NativePx4Process",
    "build_native",
    "build_native_env",
    "native_lock_free",
    "prepare_work_dir",
    "px4_binary",
    "resolve_backend",
    "stage_etc",
]
