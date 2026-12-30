"""Every stop that reaches Python writes the recording, #111.

Real end-to-end on the Warp CPU backend: a short flight of ``tests/recording/_flight.py``, ended by a
component that raises, or run as a script and ended by a signal, then the ``.rrd`` it wrote. Skipped if
rerun, newton or pxr are missing.
"""

import os
import signal
import sys

import pytest

pytest.importorskip("rerun")
pytest.importorskip("newton")
pytest.importorskip("pxr")

from tests.conftest import sim_from_loop
from tests.recording import _flight
from tests.recording._flight import POSITION, rows

pytestmark = pytest.mark.usefixtures("warp_cpu")

TICKS = 50


class _Peer:
    """A peer the build started, whose stop fails as a container's does without a docker daemon."""

    def start(self):
        raise AssertionError("the loop starts no peer; the build does")

    def stop(self):
        raise RuntimeError("docker daemon went away")

    def alive(self):
        return True


def test_teardown_writes_the_last_block_and_closes_the_file_before_the_controller_closes_and_the_peers_stop(
    tmp_path,
):
    """Teardown writes the last block and closes the file before the controller closes and the peers stop.

    Given a recorded run whose controller's `close` raises and whose peer's `stop` raises, when it ends
    after 50 ticks, then the `.rrd` holds all 51 rows of the base body's history, the start and the 50
    ticks. The controller reads the `.rrd` as its `close` runs, so it reads the rows written before it.
    """
    seen: list[int] = []

    class _Controller(_flight.Controller):
        def close(self):
            seen.append(rows(rrd, POSITION))
            raise RuntimeError("docker daemon went away")

    orch, rrd = _flight.build(tmp_path, staging=8, max_steps=TICKS, controller=_Controller(), peers=[_Peer()])
    with pytest.raises(RuntimeError, match="docker daemon went away"):
        orch.run()

    assert seen == [TICKS + 1]


def test_a_python_exception_in_a_stage_still_writes_the_recording(tmp_path):
    """A Python exception in a stage still writes the recording.

    Given a recorded run whose controller's stage raises on tick 20, when the run ends, then the
    exception propagates and the `.rrd` holds the 20 rows before it, the start and 19 ticks.
    """

    def act(tick):
        if tick.t.step_index == 20:
            raise ValueError("the controller's stage failed")

    orch, rrd = _flight.build(tmp_path, staging=None, controller=_flight.Controller(act))
    with sim_from_loop(orch) as sim, pytest.raises(ValueError, match="stage failed"):
        sim.run()

    assert rows(rrd, POSITION) == 20


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_sigterm_and_sighup_stop_a_run_as_ctrl_c_does_and_the_recording_holds_every_row(tmp_path, sig):
    """SIGTERM and SIGHUP stop a run as Ctrl-C does, and the recording holds every row.

    Given a recorded run in a subprocess, when `SIGTERM`, and in a second run `SIGHUP`, lands after 50
    ticks, then the process exits 0 within 30 s and the `.rrd` holds every row of the base body's
    history. The script catches the `KeyboardInterrupt` a Ctrl-C raises and exits 0 on it, and prints
    the rows its history holds as it lands.
    """
    flight = _flight.run_until_ready(tmp_path, sig, timeout=30.0)

    assert (flight.returncode, rows(flight.rrd, POSITION)) == (0, flight.history)


def test_a_ctrl_c_during_the_write_waits_until_the_file_is_closed(tmp_path):
    """A Ctrl-C during the write waits until the file closes.

    Given a recorded run in a subprocess with a write slowed to 2 s, when `SIGINT` lands after 50 ticks
    and a second `SIGINT` lands during the write, then the process exits and the `.rrd` opens with every
    row of the base body's history.
    """
    flight = _flight.run_until_ready(tmp_path, signal.SIGINT, mode="slow-write", then=signal.SIGINT, timeout=30.0)

    assert (flight.returncode, rows(flight.rrd, POSITION)) == (0, flight.history)


def test_a_hung_subprocess_is_killed_and_reports_stderr_and_stdout_on_timeout(tmp_path):
    """A timeout ends a hung subprocess and reports its stderr and stdout tails.

    Given a dummy subprocess that catches `SIGTERM` without exiting after printing `ready`, when
    `run_until_ready` times out waiting for exit, then it ends and reaps the child process and
    includes captured `stderr` plus `stdout` written both before and after the signal in the
    failure message.
    """
    pid_file = tmp_path / "child.pid"
    script = (
        "import os, pathlib, signal, time\n"
        "def ignore(_signum, _frame):\n"
        "    os.write(1, b'stdout after signal\\n')\n"
        "    os.write(2, b'stderr after signal\\n')\n"
        "signal.signal(signal.SIGTERM, ignore)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "os.write(2, b'stderr marker before hang\\n')\n"
        "os.write(1, b'stdout before ready\\nready\\nstdout after ready\\n')\n"
        "while True:\n"
        "    time.sleep(60)\n"
    )
    with pytest.raises(AssertionError) as exc_info:
        _flight.run_until_ready(
            tmp_path,
            signal.SIGTERM,
            timeout=1.0,
            cmd=[sys.executable, "-c", script],
        )

    message = str(exc_info.value)
    assert "did not exit within 1.0 s" in message
    assert "stderr marker before hang" in message
    assert "stderr after signal" in message
    assert "stdout before ready" in message
    assert "stdout after ready" in message
    assert "stdout after signal" in message
    child_pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_a_subprocess_that_exits_before_ready_reports_stderr_and_stdout(tmp_path):
    """A subprocess that exits before printing `ready` reports its stderr and stdout tails.

    Given a dummy subprocess that prints diagnostics to `stderr` and `stdout` and exits without
    printing `ready`, when `run_until_ready` waits for `ready`, then it fails with both captured
    tails and reaps the child process.
    """
    pid_file = tmp_path / "child.pid"
    script = (
        "import os, pathlib, sys; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "print('stderr before exit', file=sys.stderr, flush=True); "
        "print('stdout before exit', flush=True)"
    )
    with pytest.raises(AssertionError) as exc_info:
        _flight.run_until_ready(
            tmp_path,
            signal.SIGTERM,
            timeout=0.3,
            cmd=[sys.executable, "-c", script],
        )

    message = str(exc_info.value)
    assert "never printed 'ready'" in message
    assert "stderr before exit" in message
    assert "stdout before exit" in message
    child_pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_a_writing_wait_timeout_ends_the_subprocess_and_reports_diagnostics(tmp_path):
    """A timeout waiting for `writing` ends a hung subprocess and reports its stderr and stdout tails.

    Given a dummy subprocess that prints `ready` and ignores `SIGTERM` without printing `writing`,
    when `run_until_ready` runs with a second signal and times out waiting for `writing`, then it
    ends and reaps the child process and includes both captured `stderr` and `stdout` tails in the
    failure message.
    """
    pid_file = tmp_path / "child.pid"
    script = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "print('stderr missing writing', file=sys.stderr, flush=True); "
        "sys.stdout.write('stdout before ready\\nready\\nstdout without writing\\n'); "
        "sys.stdout.flush(); "
        "time.sleep(60)"
    )
    with pytest.raises(AssertionError) as exc_info:
        _flight.run_until_ready(
            tmp_path,
            signal.SIGTERM,
            then=signal.SIGINT,
            timeout=0.3,
            cmd=[sys.executable, "-c", script],
        )

    message = str(exc_info.value)
    assert "never printed 'writing'" in message
    assert "stderr missing writing" in message
    assert "stdout before ready" in message
    assert "stdout without writing" in message
    child_pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
