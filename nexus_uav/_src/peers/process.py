"""Base class for host subprocess peers on the :class:`~nexus_uav._src.peers.Peer` contract.

A host subprocess peer starts one child process directly on the machine rather than in a container. It captures
standard output and standard error into ``<log_dir>/<name>/console.log``, polls a readiness probe until
``start_timeout`` while waking immediately if the child exits early, checks liveness without blocking, and stops
the process idempotently with a cooperative stop, wait, and forced fallback.
"""

from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers import Peer, pins
from nexus_uav._src.peers.instance import check_instance
from nexus_uav._src.peers.pins import PeerPin

_ACTIVE_LOGS_LOCK = threading.Lock()
_ACTIVE_LOGS: dict[Path, ProcessPeer] = {}


def _check_timing(name: str, value: Any, *, strictly_positive: bool = False) -> float:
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
    :attr:`start_timeout` (keeping :meth:`ready` probes quick and non-blocking). If the process exits early or
    exceeds :attr:`start_timeout`, :meth:`start` cleans up and raises :class:`~nexus_uav.RunError` naming
    ``log_path``.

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
    _explicit_instance: int | None = None
    _explicit_log_dir: bool = False
    _init_pin: PeerPin | None = None

    def __init__(
        self,
        *,
        instance: int | None = None,
        log_dir: str | os.PathLike | None = None,
        pin: PeerPin | None = None,
    ) -> None:
        self._explicit_instance: int | None = check_instance(instance, owner=self.name or type(self).__name__)
        self.instance = 0 if self._explicit_instance is None else self._explicit_instance
        self._init_pin: PeerPin | None = pin
        self.pin: PeerPin | None = pin
        self._explicit_log_dir = log_dir is not None
        self.dir: Path | None = None
        self.log_path: Path | None = None
        if log_dir is not None:
            self._set_log_dir(log_dir)
        self._proc: subprocess.Popen[Any] | None = None
        self._claimed_log: Path | None = None
        self._starting = False
        self._stop_requested = False
        self._stop_lock = threading.Lock()

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def receipt_config(self) -> dict[str, Any]:
        """Return explicit non-sensitive process peer settings for ``TestedConfig`` receipts."""
        return {"instance": self._explicit_instance} if self._explicit_instance is not None else {}

    def _set_log_dir(self, log_dir: str | os.PathLike) -> None:
        self.dir = Path(log_dir) / self.name if self.name else Path(log_dir)
        self.log_path = self.dir / "console.log"

    def bind_run(self, ctx: Any) -> None:
        """Bind the run's instance index, pin, and log directory when passed directly to ``Sim(peers=[...])``."""
        bound = check_instance(ctx.run_instance, owner=self.name or type(self).__name__)
        assert bound is not None
        self.instance = bound
        ctx_pin = getattr(ctx, "pin", None)
        self.pin = ctx_pin if ctx_pin is not None else self._init_pin
        if not self._explicit_log_dir and ctx.run_dir is not None:
            self._set_log_dir(ctx.run_dir)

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
        merged: dict[str, Any] = {**attrs, **extra}
        peer = cls(**merged)
        if ctx.pin is not None and getattr(peer, "pin", None) is None:
            peer.pin = ctx.pin
        return peer

    @staticmethod
    def check_pin(pin: PeerPin) -> PeerPin:
        """Check ``pin``; subclasses override this to enforce a peer-specific pin format."""
        return pin

    @classmethod
    def check_launch_trust(cls, pin: PeerPin | None, attrs: Mapping[str, Any] | None = None) -> None:
        """Refuse untrusted project-selected host subprocess pins before any peer starts."""
        del attrs
        if pin is not None and pin.from_project and not pins.project_pins_trusted():
            label = cls.name or cls.__name__
            override = f"{pins.variable(cls.name)} or --peer {cls.name}=..." if cls.name else "--peer"
            raise RunError(
                f"refusing to run project-selected {label} peer from {pin.source}: "
                f"set {pins.TRUST_PROJECT_PINS_ENV}=1 explicitly for trusted projects, or override via {override}"
            )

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
            RunError: A project-selected pin isn't explicitly trusted, another running peer already owns
                ``log_path``, the process exited before becoming ready, or readiness exceeded :attr:`start_timeout`.
                The error message names ``log_path`` on startup failures.
        """
        self.check_launch_trust(getattr(self, "pin", None))
        label = self.name or type(self).__name__
        if self.dir is None or self.log_path is None:
            raise ValueError(f"{label} requires log_dir before start() (pass log_dir=... or bind via Sim(peers=[...]))")
        start_timeout = _check_timing("start_timeout", self.start_timeout)
        poll_interval = _check_timing("ready_poll_interval", self.ready_poll_interval, strictly_positive=True)
        _check_timing("stop_grace", self.stop_grace)

        log_key = self.log_path.resolve()
        with _ACTIVE_LOGS_LOCK:
            if self._starting or self.alive():
                raise RuntimeError(f"{label} is already running")
            owner = _ACTIVE_LOGS.get(log_key)
            if owner is not None and owner is not self and (owner._starting or owner.alive()):
                raise RunError(f"{label} log destination {self.log_path} is already in use by another running peer")
            _ACTIVE_LOGS[log_key] = self
            self._claimed_log = log_key
            self._starting = True
            self._stop_requested = False

        try:
            raw_cmd = self.command()
            if isinstance(raw_cmd, str | bytes):
                raise TypeError(f"{label} command() must return a sequence of arguments, not {type(raw_cmd).__name__}")
            cmd = [str(part) for part in raw_cmd]
            if not cmd:
                raise ValueError(f"{label} command() returned an empty argument vector")

            self.dir.mkdir(parents=True, exist_ok=True)
            kwargs = dict(self.popen_kwargs())
            kwargs.setdefault("stdin", subprocess.DEVNULL)
            with _ACTIVE_LOGS_LOCK:
                if self._stop_requested:
                    raise RunError(f"{label} start was cancelled by stop()")
            with open(self.log_path, "wb", buffering=0) as log_file:
                kwargs["stdout"] = log_file
                kwargs["stderr"] = subprocess.STDOUT
                proc = subprocess.Popen(cmd, **kwargs)
                self._proc = proc
            with _ACTIVE_LOGS_LOCK:
                if self._stop_requested:
                    raise RunError(f"{label} start was cancelled by stop()")

            deadline = time.monotonic() + start_timeout
            first_probe = True
            while True:
                with _ACTIVE_LOGS_LOCK:
                    if self._stop_requested:
                        raise RunError(f"{label} start was cancelled by stop()")
                rc = proc.poll()
                if rc is not None:
                    raise RunError(f"{label} exited with code {rc} before becoming ready; see {self.log_path}")
                if not first_probe and time.monotonic() > deadline:
                    raise RunError(f"{label} did not become ready within {start_timeout:g}s; see {self.log_path}")
                first_probe = False
                if self.ready():
                    with _ACTIVE_LOGS_LOCK:
                        if self._stop_requested:
                            raise RunError(f"{label} start was cancelled by stop()")
                    rc = proc.poll()
                    if rc is not None:
                        raise RunError(f"{label} exited with code {rc} before becoming ready; see {self.log_path}")
                    if start_timeout > 0.0 and time.monotonic() > deadline:
                        raise RunError(f"{label} did not become ready within {start_timeout:g}s; see {self.log_path}")
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RunError(f"{label} did not become ready within {start_timeout:g}s; see {self.log_path}")
                try:
                    rc = proc.wait(timeout=min(poll_interval, remaining))
                except subprocess.TimeoutExpired:
                    continue
                with _ACTIVE_LOGS_LOCK:
                    if self._stop_requested:
                        raise RunError(f"{label} start was cancelled by stop()")
                raise RunError(f"{label} exited with code {rc} before becoming ready; see {self.log_path}")
        except BaseException as exc:
            try:
                self.stop()
            except Exception as stop_exc:
                exc.add_note(
                    f"cleanup stop() also failed ({type(stop_exc).__name__}: {stop_exc}); child handle kept for retry"
                )
            raise
        finally:
            with _ACTIVE_LOGS_LOCK:
                self._starting = False
                self._stop_requested = False
                if self._proc is None and self._claimed_log is not None:
                    if _ACTIVE_LOGS.get(self._claimed_log) is self:
                        _ACTIVE_LOGS.pop(self._claimed_log, None)
                    self._claimed_log = None

    def alive(self) -> bool:
        """Return whether the subprocess is still running, without blocking."""
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> None:
        """Stop the subprocess with a forced fallback after :attr:`stop_grace`. Idempotent.

        Keeps the child handle if forced reaping times out so :meth:`alive` stays true and a later :meth:`stop`
        can retry reaping.
        """
        with _ACTIVE_LOGS_LOCK:
            if self._starting:
                self._stop_requested = True
                if self._proc is None:
                    return
            target = self._proc
            if target is None:
                self._release_log_claim_locked()
                return
        with self._stop_lock:
            with _ACTIVE_LOGS_LOCK:
                if self._proc is not target:
                    return
                proc = target
            if proc.poll() is not None:
                with _ACTIVE_LOGS_LOCK:
                    if self._proc is proc:
                        self._proc = None
                        self._release_log_claim_locked()
                return
            try:
                grace = _check_timing("stop_grace", self.stop_grace)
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
            with _ACTIVE_LOGS_LOCK:
                if self._proc is proc:
                    self._proc = None
                    self._release_log_claim_locked()

    def artifacts(self) -> dict[str, str]:
        """Expose the peer's console log path in the run's artifacts."""
        if self.log_path is None:
            return {}
        key = f"{self.name}_log" if self.name else "console_log"
        return {key: str(self.log_path)}

    def _release_log_claim_locked(self) -> None:
        if self._starting:
            return
        key = self._claimed_log
        if key is None:
            return
        if _ACTIVE_LOGS.get(key) is self:
            _ACTIVE_LOGS.pop(key, None)
        self._claimed_log = None

    def __enter__(self) -> ProcessPeer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


__all__ = ["ProcessPeer"]
