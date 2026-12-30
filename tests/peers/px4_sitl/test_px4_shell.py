"""Tests for the standalone interactive ``pxh>`` MAVLink shell session over ``SERIAL_CONTROL``."""

from __future__ import annotations

import io
import time

import pytest

pytest.importorskip("pymavlink")

from nexus_uav._src.peers.px4_sitl.offboard import OffboardClient, mavutil
from nexus_uav._src.peers.px4_sitl.shell import Px4ShellSession
from tests.peers.px4_sitl.test_px4_offboard_protocol import _FakeMavlinkAutopilot, _free_udp_port


class _TtyIO(io.StringIO):
    def isatty(self) -> bool:
        return True


def _wait_release(ap: _FakeMavlinkAutopilot, prev_count: int) -> None:
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not (
        len(ap.shell_packets_seen) > prev_count and ap.shell_packets_seen[-1][1] == 0
    ):
        time.sleep(0.01)
    assert ap.shell_packets_seen[-1][:3] == (mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL, 0, 0)


def test_shell_single_command_and_interactive_repl() -> None:
    """Single-command mode, piped input, terminal prompts, borrowed client release, Ctrl-D, and exit work cleanly."""
    port = _free_udp_port()
    with _FakeMavlinkAutopilot(port) as ap:
        ap.shell_handler = lambda cmd: f"ok:{cmd}\n"
        with Px4ShellSession.connect(f"udpin:127.0.0.1:{port}", connect_timeout=3.0, command_timeout=2.0) as sh:
            assert sh.connected
            assert sh.run_command("ver all") == "ok:ver all"
        assert not sh.connected
        with pytest.raises(RuntimeError, match="closed"):
            sh.run_command("ver")

        sh2 = Px4ShellSession.connect(f"udpin:127.0.0.1:{port}", connect_timeout=3.0, command_timeout=2.0)
        out2 = io.StringIO()
        n0 = len(ap.shell_packets_seen)
        assert sh2.interactive(stdin=io.StringIO("ver\n\nparam show A\n"), stdout=out2) == 0
        assert out2.getvalue() == "ok:ver\nok:param show A\n"
        assert not sh2.connected
        _wait_release(ap, n0)

        # Borrowed client (owns_client=False) releases remote exclusive shell only when this session owns it.
        with OffboardClient(f"udpin:127.0.0.1:{port}").open() as borrowed:
            deadline = time.monotonic() + 3.0
            while not borrowed.connected and time.monotonic() < deadline:
                time.sleep(0.01)
            assert borrowed.connected
            n1 = len(ap.shell_packets_seen)
            with Px4ShellSession(borrowed, owns_client=False, command_timeout=2.0) as bsh:
                assert bsh.run_command("ver") == "ok:ver"
            _wait_release(ap, n1)
            assert borrowed.connected

            # A borrowed session that times out waiting for _shell_owner must not release another caller's shell.
            n2 = len(ap.shell_packets_seen)
            sentinel = object()
            with borrowed._lock:
                borrowed._shell_owner = sentinel
                borrowed._shell_synced = True
                borrowed._shell_used = True
            try:
                with Px4ShellSession(borrowed, owns_client=False, command_timeout=0.05) as busy_sh:
                    with pytest.raises(TimeoutError, match="busy"):
                        busy_sh.run_command("ver")
                time.sleep(0.05)
                assert len(ap.shell_packets_seen) == n2
                assert borrowed._shell_synced is True and borrowed._shell_used is True
            finally:
                with borrowed._lock:
                    borrowed._shell_owner = None
                    borrowed._shell_synced = False
                    borrowed._shell_used = False

        for stream, expected in (
            (_TtyIO("first\nexit\nignored\n"), "pxh> ok:first\npxh> "),
            (_TtyIO("\x04\n"), "pxh> \n"),
        ):
            buf = io.StringIO()
            sh_tty = Px4ShellSession.connect(f"udpin:127.0.0.1:{port}", connect_timeout=3.0, command_timeout=2.0)
            assert sh_tty.interactive(stdin=stream, stdout=buf) == 0
            assert buf.getvalue() == expected
            assert not sh_tty.connected
