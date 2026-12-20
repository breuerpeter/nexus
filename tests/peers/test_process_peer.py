"""Contract tests for :class:`nexus_uav._src.peers.process.ProcessPeer`."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers import Peer
from nexus_uav._src.peers.process import ProcessPeer


class _ScriptPeer(ProcessPeer):
    """Minimal host subprocess peer that runs an inline Python snippet."""

    name = "worker"
    clock = "free"

    def __init__(
        self,
        code: str,
        *,
        instance: int = 0,
        log_dir: Path,
        ready_file: Path | None = None,
        start_timeout: float = 5.0,
        stop_grace: float = 2.0,
    ) -> None:
        super().__init__(instance=instance, log_dir=log_dir)
        self._code = code
        self._ready_file = ready_file
        self.start_timeout = start_timeout
        self.ready_poll_interval = 0.02
        self.stop_grace = stop_grace

    def command(self) -> list[str]:
        return [sys.executable, "-u", "-c", self._code]

    def ready(self) -> bool:
        return True if self._ready_file is None else self._ready_file.exists()


def test_process_peer_starts_waits_for_ready_logs_output_and_stops_idempotently(tmp_path):
    """A ``ProcessPeer`` starts, polls ``ready()``, captures output, reads alive, and stops idempotently."""
    marker = tmp_path / "ready.flag"
    code = (
        "import pathlib, sys, time\n"
        "print('stdout hello')\n"
        "print('stderr hello', file=sys.stderr)\n"
        "time.sleep(0.08)\n"
        f"pathlib.Path({str(marker)!r}).write_text('ok')\n"
        "time.sleep(30)\n"
    )
    peer = _ScriptPeer(code, log_dir=tmp_path / "run", ready_file=marker)
    assert isinstance(peer, Peer)
    assert not peer.alive()

    peer.start()
    try:
        assert peer.alive()
        assert marker.exists()
        assert peer.artifacts() == {"worker_log": str(peer.log_path)}
        with pytest.raises(RuntimeError, match="already running"):
            peer.start()
    finally:
        peer.stop()
        peer.stop()  # idempotent

    assert not peer.alive()
    console = peer.log_path.read_text()
    assert "stdout hello" in console and "stderr hello" in console


def test_process_peer_fails_fast_on_early_exit_naming_log_path(tmp_path):
    """An immediate child exit fails ``start()`` quickly with ``RunError`` naming ``log_path``."""
    marker = tmp_path / "never.flag"
    code = "import sys; print('fatal startup error', file=sys.stderr); sys.exit(7)"
    peer = _ScriptPeer(code, log_dir=tmp_path / "run", ready_file=marker, start_timeout=10.0)

    t0 = time.monotonic()
    with pytest.raises(RunError) as exc_info:
        peer.start()
    elapsed = time.monotonic() - t0

    assert elapsed < 3.0
    assert str(peer.log_path) in str(exc_info.value)
    assert "7" in str(exc_info.value)
    assert not peer.alive()
    assert "fatal startup error" in peer.log_path.read_text()


def test_process_peer_times_out_when_never_ready_and_cleans_up(tmp_path):
    """If ``ready()`` stays ``False`` past ``start_timeout``, ``start()`` stops the child and names ``log_path``."""
    marker = tmp_path / "never.flag"
    peer = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run", ready_file=marker, start_timeout=0.15)

    with pytest.raises(RunError) as exc_info:
        peer.start()

    assert str(peer.log_path) in str(exc_info.value)
    assert not peer.alive()


def test_process_peer_stop_falls_back_to_kill_when_child_ignores_sigterm(tmp_path):
    """``stop()`` escalates from cooperative stop to forced stop even when ``stop_grace`` is zero."""
    marker = tmp_path / "armed.flag"
    code = (
        "import pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(marker)!r}).write_text('armed')\n"
        "time.sleep(30)\n"
    )
    with _ScriptPeer(code, log_dir=tmp_path / "run", ready_file=marker, stop_grace=0.0) as peer:
        peer.start()
        assert peer.alive()
        t0 = time.monotonic()
        peer.stop()
        elapsed = time.monotonic() - t0

    assert not peer.alive()
    assert elapsed < 3.0


def test_process_peer_rejects_empty_command_string_command_and_invalid_timings(tmp_path):
    """An empty command, bare string command, or invalid timing raises before spawning."""

    class _EmptyCmdPeer(ProcessPeer):
        name = "empty"
        clock = "free"

        def command(self) -> list[str]:
            return []

    class _StrCmdPeer(ProcessPeer):
        name = "strcmd"
        clock = "free"

        def command(self):  # type: ignore[override]
            return "echo oops"

    peer = _EmptyCmdPeer(instance=0, log_dir=tmp_path / "run")
    with pytest.raises(ValueError, match="empty argument vector"):
        peer.start()

    str_peer = _StrCmdPeer(instance=0, log_dir=tmp_path / "run_str")
    with pytest.raises(TypeError, match="sequence of arguments"):
        str_peer.start()

    for attr, bad_val in (
        ("start_timeout", -1.0),
        ("start_timeout", True),
        ("start_timeout", "5"),
        ("ready_poll_interval", 0.0),
        ("ready_poll_interval", False),
        ("stop_grace", -0.5),
        ("stop_grace", True),
    ):
        bad = _ScriptPeer("pass", log_dir=tmp_path / "run2")
        setattr(bad, attr, bad_val)
        with pytest.raises(ValueError, match=attr):
            bad.start()
