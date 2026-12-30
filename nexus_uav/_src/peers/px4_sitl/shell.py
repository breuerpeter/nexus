"""Standalone interactive ``pxh>`` MAVLink shell session over ``SERIAL_CONTROL``."""

from __future__ import annotations

import contextlib
import sys
import time
from typing import TextIO

from pymavlink import mavutil

from . import OFFBOARD_PORT
from .offboard import _SERIAL_CONTROL_MAX_BYTES, OffboardClient, _check_timeout


class Px4ShellSession:
    """Thin single-command and interactive ``pxh>`` MAVLink shell session over :class:`OffboardClient`."""

    def __init__(self, client: OffboardClient, *, owns_client: bool = True, prompt: str = "pxh> ", command_timeout: float = 5.0, echo: bool = True) -> None:  # fmt: skip
        self._client, self._owns_client, self._prompt = client, bool(owns_client), str(prompt)
        self._command_timeout, self._echo, self._closed, self._used = _check_timeout(command_timeout, "command_timeout"), bool(echo), False, False  # fmt: skip

    @classmethod
    def connect(cls, conn: str = f"udpin:0.0.0.0:{OFFBOARD_PORT}", *, system_id: int = 1, connect_timeout: float = 10.0, command_timeout: float = 5.0, prompt: str = "pxh> ", echo: bool = True) -> Px4ShellSession:  # fmt: skip
        """Open a MAVLink link, wait for PX4's heartbeat, and return an active shell session."""
        budget, cmd_t = _check_timeout(connect_timeout, "connect_timeout"), _check_timeout(command_timeout, "command_timeout")  # fmt: skip
        client, deadline = OffboardClient(conn, system_id=system_id).open(), time.monotonic() + budget
        try:
            while not client.connected:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"no PX4 heartbeat on {conn!r} within {budget}s")
                time.sleep(0.01)
        except BaseException:
            client.close()
            raise
        return cls(client, owns_client=True, prompt=prompt, command_timeout=cmd_t, echo=echo)

    @property
    def connected(self) -> bool:
        return not self._closed and self._client.connected

    def run_command(self, command: str, timeout: float | None = None) -> str:
        """Run one PX4 shell command over ``SERIAL_CONTROL`` and return its cleaned output."""
        if self._closed:
            raise RuntimeError("Px4ShellSession is closed")
        t = self._command_timeout if timeout is None else _check_timeout(timeout, "timeout")
        self._used = True
        return self._client.shell_command(command, timeout=t, echo=self._echo)

    def interactive(self, stdin: TextIO | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None, *, timeout: float | None = None) -> int:  # fmt: skip
        """Stream commands from ``stdin`` to PX4 until end of input, Ctrl-D, or ``exit``."""
        inp, out = sys.stdin if stdin is None else stdin, sys.stdout if stdout is None else stdout
        err, is_tty = (sys.stderr if out is sys.stdout else out) if stderr is None else stderr, bool(getattr(inp, "isatty", lambda: False)())  # fmt: skip
        try:
            while True:
                if is_tty:
                    out.write(self._prompt)
                    out.flush()
                try:
                    line = inp.readline()
                except (EOFError, KeyboardInterrupt):
                    line = ""
                if line == "" or line.strip() == "\x04":
                    if is_tty:
                        out.write("\n")
                        out.flush()
                    return 0
                if not (cmd := line.strip()) or cmd in ("exit", "quit"):
                    if cmd:
                        return 0
                    continue
                try:
                    if reply := self.run_command(cmd, timeout=timeout):
                        out.write(reply if reply.endswith("\n") else f"{reply}\n")
                        out.flush()
                except (TimeoutError, ValueError, RuntimeError) as exc:
                    err.write(f"error: {exc}\n")
                    err.flush()
                    if not isinstance(exc, TimeoutError) and not self.connected:
                        return 1
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            self._client.close()
        elif self._used:
            with self._client._lock:
                if self._client._mav is not None and self._client._sysid is not None and mavutil.mavlink is not None:
                    with contextlib.suppress(Exception):
                        self._client._mav.mav.serial_control_send(mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL, 0, 0, 0, 0, [0] * _SERIAL_CONTROL_MAX_BYTES)  # fmt: skip
                    self._client._shell_synced = False
                    self._client._shell_used = False

    def __enter__(self) -> Px4ShellSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["Px4ShellSession"]
