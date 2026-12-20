"""Base class for host subprocess peers on the :class:`~nexus_uav._src.peers.Peer` contract.

A host subprocess peer starts one child process directly on the machine rather than in a container. It captures
standard output and standard error into ``<log_dir>/<name>/console.log``, polls a readiness probe until
``start_timeout`` while failing fast if the child exits early, checks liveness without blocking, and stops the
process idempotently with a cooperative stop, wait, and forced fallback.
"""

from __future__ import annotations

import math
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers import Peer
from nexus_uav._src.peers.pins import PeerPin


def _validate_timing(name: str, value: Any, *, strictly_positive: bool = False) -> float:
    """Check that a timing attribute is a finite non-boolean number within bounds."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        bound = "positive" if strictly_positive else "non-negative"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    if (value <= 0) if strictly_positive else (value < 0):
        bound = "positive" if strictly_positive else "non-negative"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    return float(value)


class ProcessPeer(Peer):
    """A peer whose process runs directly on the host via :class:`subprocess.Popen`.

    A subclass declares ``name``, ``clock``, and :meth:`command`, and overrides :meth:`ready` when the process
    needs a readiness probe before the run steps. Subclasses constructed via :meth:`from_usd` accept
    ``(*, instance, log_dir, **run)`` alongside any schema attributes. :meth:`start` creates the peer's folder,
    redirects standard output and standard error into ``console.log``, and polls :meth:`ready` up to
    :attr:`start_timeout`. If the process exits early or times out, :meth:`start` cleans up and raises
    :class:`~nexus_uav.RunError` naming ``log_path``.

    Args:
        instance: The run's instance index, used by subclasses to number ports.
        log_dir: The run's folder, which holds ``<name>/console.log``.
    """

    name: str = ""
    """The peer's kind: names its folder under the run directory and its log artifact."""
    start_timeout: float = 30.0
    """Maximum seconds :meth:`start` waits for :meth:`ready` before failing."""
    ready_poll_interval: float = 0.05
    """Seconds between :meth:`ready` probes during :meth:`start`."""
    stop_grace: float = 5.0
    """Seconds :meth:`stop` waits after signaling the child before forcing an immediate stop."""

    def __init__(self, *, instance: int, log_dir: str | os.PathLike) -> None:
        self.instance = instance
        self.dir = Path(log_dir) / self.name if self.name else Path(log_dir)
        self.log_path = self.dir / "console.log"
        self._proc: subprocess.Popen[bytes] | None = None

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the process peer from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        extra: dict[str, Any] = {
            "pin": ctx.pin,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "files": list(ctx.files),
            "vehicle_file": ctx.vehicle_file,
            "scene_file": ctx.scene_file,
            "scene_start": ctx.scene_start,
            "cache_dir": ctx.cache_dir,
            "clean": ctx.clean,
        }
        if ctx.serial:
            extra["serial"] = dict(ctx.serial)
        if ctx.inputs:
            extra["inputs"] = ctx.input_names
        return cls(**attrs, **extra)

    @staticmethod
    def check_pin(pin: PeerPin) -> PeerPin:
        """Check ``pin``; subclasses override this to enforce a peer-specific pin format."""
        return pin

    def command(self) -> Sequence[str]:
        """Return the argument vector passed to :class:`subprocess.Popen`."""
        raise NotImplementedError(f"{type(self).__name__} states no command")

    def popen_kwargs(self) -> dict[str, Any]:
        """Return extra keyword arguments for :class:`subprocess.Popen`, such as ``env`` or ``cwd``."""
        return {}

    def ready(self) -> bool:
        """Return whether the started process is ready to serve the run."""
        return True

    def start(self) -> None:
        """Start the subprocess, capture its output into ``log_path``, and wait for :meth:`ready`.

        Raises:
            RuntimeError: The peer is already running.
            TypeError: :meth:`command` returned a string or bytes instead of an argument sequence.
            ValueError: :meth:`command` returned an empty sequence, or timing attributes aren't valid finite numbers.
            RunError: The process exited before becoming ready, or didn't become ready within
                :attr:`start_timeout`. The error message names ``log_path``.
        """
        label = self.name or type(self).__name__
        if self.alive():
            raise RuntimeError(f"{label} is already running")
        start_timeout = _validate_timing("start_timeout", self.start_timeout)
        poll_interval = _validate_timing("ready_poll_interval", self.ready_poll_interval, strictly_positive=True)
        _validate_timing("stop_grace", self.stop_grace)

        raw_cmd = self.command()
        if isinstance(raw_cmd, str | bytes):
            raise TypeError(f"{label} command() must return a sequence of arguments, not {type(raw_cmd).__name__}")
        cmd = [str(part) for part in raw_cmd]
        if not cmd:
            raise ValueError(f"{label} command() returned an empty argument vector")

        self.dir.mkdir(parents=True, exist_ok=True)
        kwargs = dict(self.popen_kwargs())
        kwargs.setdefault("stdin", subprocess.DEVNULL)
        with open(self.log_path, "wb", buffering=0) as log_file:
            kwargs["stdout"] = log_file
            kwargs["stderr"] = subprocess.STDOUT
            self._proc = subprocess.Popen(cmd, **kwargs)

        deadline = time.monotonic() + start_timeout
        try:
            while True:
                rc = self._proc.poll()
                if rc is not None:
                    raise RunError(f"{label} exited with code {rc} before becoming ready; see {self.log_path}")
                if self.ready():
                    rc = self._proc.poll()
                    if rc is not None:
                        raise RunError(f"{label} exited with code {rc} before becoming ready; see {self.log_path}")
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RunError(f"{label} did not become ready within {start_timeout:g}s; see {self.log_path}")
                time.sleep(min(poll_interval, remaining))
        except BaseException:
            self.stop()
            raise

    def alive(self) -> bool:
        """Return whether the subprocess is still running, without blocking."""
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> None:
        """Stop the subprocess with a forced fallback after :attr:`stop_grace`. Idempotent."""
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            grace = _validate_timing("stop_grace", self.stop_grace)
        except ValueError:
            grace = 5.0
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait(timeout=max(grace, 1.0))

    def artifacts(self) -> dict[str, str]:
        """Expose the peer's console log path in the run's artifacts."""
        key = f"{self.name}_log" if self.name else "console_log"
        return {key: str(self.log_path)}

    def __enter__(self) -> ProcessPeer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


__all__ = ["ProcessPeer"]
