"""Contract tests for :class:`nexus_uav._src.peers.process.ProcessPeer`."""

from __future__ import annotations

import signal
import subprocess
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


def test_process_peer_fails_fast_on_early_exit_even_with_long_poll_interval(tmp_path):
    """An early child exit wakes ``start()`` promptly via ``wait()`` even when ``ready_poll_interval`` is large."""
    marker = tmp_path / "never.flag"
    code = "import sys, time; time.sleep(0.05); print('fatal startup error', file=sys.stderr); sys.exit(7)"
    peer = _ScriptPeer(code, log_dir=tmp_path / "run", ready_file=marker, start_timeout=10.0)
    peer.ready_poll_interval = 10.0

    t0 = time.monotonic()
    with pytest.raises(RunError) as exc_info:
        peer.start()
    elapsed = time.monotonic() - t0

    assert elapsed < 3.0
    assert str(peer.log_path) in str(exc_info.value)
    assert "7" in str(exc_info.value)
    assert not peer.alive()
    assert "fatal startup error" in peer.log_path.read_text()


def test_process_peer_times_out_when_never_ready_or_probe_overruns_deadline(tmp_path):
    """Timeout or late-returning ``ready()`` stops the child process and names ``log_path``."""
    marker = tmp_path / "never.flag"
    peer = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run", ready_file=marker, start_timeout=0.15)
    spawned: list[subprocess.Popen[bytes]] = []
    orig_ready = peer.ready

    def _capture_ready() -> bool:
        if peer._proc is not None and not spawned:
            spawned.append(peer._proc)
        return orig_ready()

    peer.ready = _capture_ready  # type: ignore[method-assign]
    with pytest.raises(RunError) as exc_info:
        peer.start()

    assert str(peer.log_path) in str(exc_info.value)
    assert not peer.alive()
    assert spawned and spawned[0].poll() is not None

    # A readiness probe that succeeds only after start_timeout has already elapsed fails and cleans up the child.
    late = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_late", start_timeout=0.05)
    late_proc: list[subprocess.Popen[bytes]] = []

    def _late_ready() -> bool:
        if late._proc is not None and not late_proc:
            late_proc.append(late._proc)
        time.sleep(0.12)
        return True

    late.ready = _late_ready  # type: ignore[method-assign]
    with pytest.raises(RunError, match="did not become ready"):
        late.start()
    assert not late.alive()
    assert late_proc and late_proc[0].poll() is not None


def test_process_peer_stop_falls_back_to_kill_context_exit_retry_and_log_conflict(tmp_path, monkeypatch):
    """``stop()`` escalates to ``SIGKILL``, preserves handle on reap timeout, context-exits cleanly, and rejects live log collisions."""
    marker = tmp_path / "armed.flag"
    code = (
        "import pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(marker)!r}).write_text('armed')\n"
        "time.sleep(30)\n"
    )
    # 1. Forced SIGKILL verified directly on the retained Popen handle with stop_grace=0.0.
    peer = _ScriptPeer(code, log_dir=tmp_path / "run", ready_file=marker, stop_grace=0.0)
    peer.start()
    proc = peer._proc
    assert proc is not None and peer.alive()
    t0 = time.monotonic()
    peer.stop()
    assert time.monotonic() - t0 < 3.0
    assert not peer.alive()
    assert proc.poll() == -signal.SIGKILL

    # 2. Context manager exit stops the child without an explicit stop() call.
    ctx_marker = tmp_path / "ctx.flag"
    ctx_code = (
        "import pathlib, time\n"
        "print('ctx-live', flush=True)\n"
        f"pathlib.Path({str(ctx_marker)!r}).write_text('ok')\n"
        "time.sleep(30)\n"
    )
    with _ScriptPeer(ctx_code, log_dir=tmp_path / "run_ctx", ready_file=ctx_marker) as ctx_peer:
        ctx_peer.start()
        ctx_proc = ctx_peer._proc
        assert ctx_proc is not None and ctx_peer.alive()
        # 3. A second peer targeting the same live log destination fails before spawning or truncating.
        colliding = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_ctx")
        with pytest.raises(RunError, match="already in use"):
            colliding.start()
        assert not colliding.alive()
    assert not ctx_peer.alive()
    assert ctx_proc.poll() is not None
    assert "ctx-live" in ctx_peer.log_path.read_text()

    # 4. If forced reap times out, stop() preserves _proc so alive() stays true and a retry can reap it.
    retry_peer = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_retry", stop_grace=0.05)
    retry_peer.start()
    retry_proc = retry_peer._proc
    assert retry_proc is not None
    real_wait = retry_proc.wait
    calls = {"n": 0}

    def _flaky_wait(timeout=None):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout or 0.0)
        return real_wait(timeout=timeout)

    monkeypatch.setattr(retry_proc, "wait", _flaky_wait)
    with pytest.raises(subprocess.TimeoutExpired):
        retry_peer.stop()
    assert retry_peer._proc is retry_proc
    retry_peer.stop()
    assert not retry_peer.alive()
    assert retry_proc.poll() is not None

    # 5. Concurrent startup reserves log_path before Popen returns, rejecting competing starts on same or rival peer.
    import threading

    entered = threading.Event()
    release = threading.Event()

    class _PausedStartPeer(_ScriptPeer):
        def popen_kwargs(self):
            entered.set()
            release.wait(timeout=5.0)
            return {}

    first = _PausedStartPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_race")
    rival = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_race")
    err_holder: list[BaseException] = []

    def _run_first() -> None:
        try:
            first.start()
        except BaseException as exc:
            err_holder.append(exc)

    t = threading.Thread(target=_run_first)
    t.start()
    try:
        assert entered.wait(timeout=2.0)
        with pytest.raises(RuntimeError, match="already running"):
            first.start()
        with pytest.raises(RunError, match="already in use"):
            rival.start()
    finally:
        release.set()
        t.join(timeout=5.0)
        first.stop()
    assert err_holder == []

    # 5b. Calling stop() while start() waits in popen_kwargs() cancels spawning without dropping the log claim early.
    cancel_entered = threading.Event()
    cancel_release = threading.Event()

    class _CancelStartPeer(_ScriptPeer):
        def popen_kwargs(self):
            cancel_entered.set()
            cancel_release.wait(timeout=5.0)
            return {}

    cancelling = _CancelStartPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_cancel")
    rival_cancel = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_cancel")
    cancel_errs: list[BaseException] = []

    def _run_cancel() -> None:
        try:
            cancelling.start()
        except BaseException as exc:
            cancel_errs.append(exc)

    ct = threading.Thread(target=_run_cancel)
    ct.start()
    try:
        assert cancel_entered.wait(timeout=2.0)
        cancelling.stop()
        # Claim remains held until the cancelled start() exits; rival can't slip in and collide.
        with pytest.raises(RunError, match="already in use"):
            rival_cancel.start()
    finally:
        cancel_release.set()
        ct.join(timeout=5.0)
    assert len(cancel_errs) == 1 and isinstance(cancel_errs[0], RunError)
    assert not cancelling.alive()
    # Once the cancelled start() finishes, a new peer can claim the log path cleanly.
    rival_cancel.start()
    rival_cancel.stop()

    # 5c. Calling stop() while subprocess.Popen is in flight cancels and reaps the child before start() returns.
    popen_entered = threading.Event()
    popen_release = threading.Event()
    real_popen = subprocess.Popen
    spawned_during_cancel: list[subprocess.Popen[bytes]] = []

    def _paused_popen(*args, **kwargs):
        popen_entered.set()
        popen_release.wait(timeout=5.0)
        proc = real_popen(*args, **kwargs)
        spawned_during_cancel.append(proc)
        return proc

    popen_peer = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_popen_cancel")
    popen_errs: list[BaseException] = []

    def _run_popen_cancel() -> None:
        try:
            popen_peer.start()
        except BaseException as exc:
            popen_errs.append(exc)

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "Popen", _paused_popen)
        pt = threading.Thread(target=_run_popen_cancel)
        pt.start()
        try:
            assert popen_entered.wait(timeout=2.0)
            popen_peer.stop()
        finally:
            popen_release.set()
            pt.join(timeout=5.0)
    assert len(popen_errs) == 1 and isinstance(popen_errs[0], RunError)
    assert not popen_peer.alive()
    assert spawned_during_cancel and spawned_during_cancel[0].poll() is not None
    # Cancelling start() reaps the child and releases the log claim for later peers.
    after_cancel = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_popen_cancel")
    after_cancel.start()
    after_cancel.stop()

    # 7. Calling stop() while ready() runs raises RunError instead of AttributeError and keeps log claim until exit.
    ready_entered = threading.Event()
    ready_release = threading.Event()

    class _SlowReadyPeer(_ScriptPeer):
        def ready(self) -> bool:
            ready_entered.set()
            ready_release.wait(timeout=5.0)
            return True

    ready_peer = _SlowReadyPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_ready_cancel")
    ready_errs: list[BaseException] = []

    def _run_ready_cancel() -> None:
        try:
            ready_peer.start()
        except BaseException as exc:
            ready_errs.append(exc)

    rt = threading.Thread(target=_run_ready_cancel)
    rt.start()
    try:
        assert ready_entered.wait(timeout=2.0)
        ready_peer.stop()
        # Rival stays blocked while start() is still unwinding ready().
        rival_ready = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_ready_cancel")
        with pytest.raises(RunError, match="already in use"):
            rival_ready.start()
    finally:
        ready_release.set()
        rt.join(timeout=5.0)
    assert len(ready_errs) == 1 and isinstance(ready_errs[0], RunError)
    assert not ready_peer.alive()

    # 8. Cancelling startup sends SIGTERM once so a child that resets SIG_DFL mid-flush finishes cleanly.
    flushed = tmp_path / "flushed.flag"
    armed = tmp_path / "slow_term.armed"
    slow_code = (
        "import pathlib, signal, sys, time\n"
        "def _on_term(_sig, _frame):\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
        "    time.sleep(0.25)\n"
        f"    pathlib.Path({str(flushed)!r}).write_text('flushed')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        f"pathlib.Path({str(armed)!r}).write_text('armed')\n"
        "time.sleep(30)\n"
    )
    slow_peer = _ScriptPeer(
        slow_code,
        log_dir=tmp_path / "run_slow_term",
        ready_file=tmp_path / "never_slow.flag",
        start_timeout=5.0,
        stop_grace=5.0,
    )
    slow_errs: list[BaseException] = []

    def _run_slow() -> None:
        try:
            slow_peer.start()
        except BaseException as exc:
            slow_errs.append(exc)

    st = threading.Thread(target=_run_slow)
    st.start()
    try:
        deadline = time.monotonic() + 5.0
        while not armed.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert armed.exists()
        slow_peer.stop()
    finally:
        st.join(timeout=5.0)
    assert len(slow_errs) == 1 and isinstance(slow_errs[0], RunError)
    assert flushed.exists() and flushed.read_text() == "flushed"

    # 9. A queued stop() aimed at an earlier child doesn't stop a newer child restarted after the first exits.
    from nexus_uav._src.peers.process import _ACTIVE_LOGS, _ACTIVE_LOGS_LOCK

    reused = _ScriptPeer("import time; time.sleep(30)", log_dir=tmp_path / "run_reused")
    waiting_on_lock = threading.Event()
    real_stop_lock = reused._stop_lock

    class _ObservedLock:
        def __enter__(self):
            waiting_on_lock.set()
            real_stop_lock.acquire()
            return self

        def __exit__(self, *args):
            real_stop_lock.release()
            return False

    reused._stop_lock = _ObservedLock()  # type: ignore[assignment]
    reused.start()
    proc_a = reused._proc
    assert proc_a is not None
    real_stop_lock.acquire()
    stale_stopper = threading.Thread(target=reused.stop)
    stale_stopper.start()
    try:
        assert waiting_on_lock.wait(timeout=2.0)
        proc_a.terminate()
        proc_a.wait(timeout=5.0)
        with _ACTIVE_LOGS_LOCK:
            reused._proc = None
            if reused._claimed_log is not None:
                _ACTIVE_LOGS.pop(reused._claimed_log, None)
                reused._claimed_log = None
        reused.start()
        proc_b = reused._proc
        assert proc_b is not None and proc_b is not proc_a
    finally:
        real_stop_lock.release()
    stale_stopper.join(timeout=5.0)
    try:
        assert reused.alive() and proc_b.poll() is None
    finally:
        reused._stop_lock = real_stop_lock
        reused.stop()

    # 6. If cleanup stop() raises during a startup failure, the original RunError propagates with a note and keeps _proc.
    fail_peer = _ScriptPeer(
        "import time; time.sleep(30)",
        log_dir=tmp_path / "run_fail_reap",
        ready_file=tmp_path / "never_exists.flag",
        start_timeout=0.05,
        stop_grace=0.05,
    )
    orig_stop = fail_peer.stop

    def _failing_stop() -> None:
        raise subprocess.TimeoutExpired(cmd="worker", timeout=0.05)

    monkeypatch.setattr(fail_peer, "stop", _failing_stop)
    with pytest.raises(RunError, match="did not become ready") as exc_info:
        fail_peer.start()
    assert any("cleanup stop() also failed" in note for note in getattr(exc_info.value, "__notes__", ()))
    assert fail_peer._proc is not None and fail_peer.alive()
    monkeypatch.setattr(fail_peer, "stop", orig_stop)
    fail_peer.stop()
    assert not fail_peer.alive()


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
