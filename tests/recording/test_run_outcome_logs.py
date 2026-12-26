"""The recording holds what ended a run, in a script, inside the loop, and under pytest, #462."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")
pytest.importorskip("rerun")

import pyarrow as pa
from rerun.chunk import RrdReader

import nexus_uav as nx
from tests.recording import _flight
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")


def _outcome_logs(rrd: str) -> list[tuple[float, str, str]]:
    """Return ``(sim_time_s, level, text)`` rows written to ``/sim/logs/outcome``."""
    entries: list[tuple[float, str, str]] = []
    for chunk in RrdReader(rrd).stream():
        if chunk.entity_path == "/sim/logs/outcome" and not chunk.is_static:
            b = chunk.to_record_batch()
            t = [ns / 1e9 for ns in b.column("time").cast(pa.int64()).to_pylist()]
            lv = [r[0] for r in b.column("TextLog:level").to_pylist()]
            tx = [r[0] for r in b.column("TextLog:text").to_pylist()]
            entries.extend(zip(t, lv, tx, strict=True))
    return entries


@pytest.mark.parametrize(
    ("exc_type", "exc_factory", "expected"),
    [
        (AssertionError, lambda: AssertionError("drift too large"), "Failed: drift too large"),
        (AssertionError, AssertionError, "Failed: AssertionError"),
        (RuntimeError, lambda: RuntimeError("sensor timeout"), "Error: RuntimeError: sensor timeout"),
        (RuntimeError, RuntimeError, "Error: RuntimeError"),
        (nx.RunError, lambda: nx.RunError("peer lost"), "No verdict: peer lost"),
        (KeyboardInterrupt, KeyboardInterrupt, None),
    ],
)
def test_script_exceptions_land_in_recording_at_last_tick_time(tmp_path, exc_type, exc_factory, expected):
    """An exception leaving ``with Sim(...)`` logs at error level at the last tick's sim time."""
    vehicle, expected_time, rrd = sv.vehicle(tmp_path), 0.0, ""
    sim = nx.Sim(vehicle, scene=sv.SCENE, device="cpu", registry=sv.components(), log=True, run_dir=tmp_path / "run")
    with pytest.raises(exc_type), sim:
        sim.start()
        for _ in range(4):
            assert sim.step()
        expected_time, rrd = sim.time, sim.artifacts()["rrd"]
        raise exc_factory()
    logs = _outcome_logs(rrd)
    if expected is None:
        assert logs == []
    else:
        assert len(logs) == 1 and logs[0] == (pytest.approx(expected_time, abs=1e-6), "ERROR", expected)


@pytest.mark.parametrize(
    ("exc_type", "exc_factory", "expected"),
    [
        (nx.RunError, lambda: nx.RunError("autopilot exited"), "No verdict: autopilot exited"),
        (RuntimeError, lambda: RuntimeError("stage boom"), "Error: RuntimeError: stage boom"),
    ],
)
def test_loop_exception_lands_once_before_teardown_closes_recording(tmp_path, exc_type, exc_factory, expected):
    """An exception raised inside ``Loop._run()`` lands once in the ``.rrd`` before teardown closes it."""
    ticks, failed_at = 0, []

    def fail_on_fourth(tick) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 4:
            failed_at.append(float(tick.t.sim_time))
            raise exc_factory()

    # Propagated out of both Loop._run() and Sim.__exit__: call 1 is run_start() at t=0, call 4 is tick 3.
    orch, rrd = _flight.build(tmp_path / "prop", controller=_flight.Controller(act=fail_on_fourth), max_steps=10)
    with pytest.raises(exc_type), nx.Sim._from_loop(orch) as sim:
        while sim.step():
            pass
    logs = _outcome_logs(rrd)
    assert len(logs) == 1 and failed_at == [pytest.approx(3 * _flight.DT, abs=1e-6)]
    assert logs[0][0] == pytest.approx(failed_at[0], abs=1e-6) and logs[0][1:] == ("ERROR", expected)

    # Caught inside the with block: the closed recording still holds the outcome.
    ticks = 0
    orch2, rrd2 = _flight.build(tmp_path / "caught", controller=_flight.Controller(act=fail_on_fourth), max_steps=10)
    with nx.Sim._from_loop(orch2) as sim, pytest.raises(exc_type):
        while sim.step():
            pass
    assert [(lv, tx) for _, lv, tx in _outcome_logs(rrd2)] == [("ERROR", expected)]


_CONFTEST = """\
import json, logging
from pathlib import Path
import pytest, nexus_uav as nx
REC = Path({records!r})
def _put(k, v):
    d = json.loads(REC.read_text()) if REC.exists() else {{}}; d[k] = v; REC.write_text(json.dumps(d))
def pytest_configure(config): config.addinivalue_line("markers", "skip_on_run_error: skip")
@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except nx.RunError as e:
        if item.get_closest_marker("skip_on_run_error"):
            pytest.skip(str(e))
        raise
def pytest_runtest_logreport(report):
    if report.when == "call" and report.nodeid.endswith("test_policy_skip"): _put("policy", report.outcome)
@pytest.fixture
def capture_errors():
    msgs = []
    class _H(logging.Handler):
        def emit(self, r): r.levelno >= logging.ERROR and msgs.append(r.getMessage())
    h = _H(); nx.logger.addHandler(h)
    try:
        yield
    finally:
        nx.logger.removeHandler(h); _put("no_sim_errors", msgs)
"""

_SUITE = """\
import contextlib, json
from pathlib import Path
import pytest, warp as wp, nexus_uav as nx
from tests.recording import _flight
REC = Path({records!r})
@contextlib.contextmanager
def _stepped(tmp_path, name):
    with wp.ScopedDevice("cpu"):
        orch, rrd = _flight.build(tmp_path, max_steps=20)
        with nx.Sim._from_loop(orch) as sim:
            for _ in range(3): assert sim.step()
            d = json.loads(REC.read_text()) if REC.exists() else {{}}; d[name] = {{"rrd": rrd, "t": sim.time}}; REC.write_text(json.dumps(d))
            yield sim
@pytest.fixture
def open_sim(tmp_path, request):
    with _stepped(tmp_path, request.node.name) as sim: yield sim
@pytest.fixture
def bad_setup(open_sim): raise nx.RunError("arming failed")
def test_assert(open_sim): assert False, "altitude dropped"
def test_fail(open_sim): pytest.fail("mission aborted")
def test_error(open_sim): raise ValueError("bad telemetry")
def test_run_error(open_sim): raise nx.RunError("radio lost")
def test_setup_error(bad_setup): pass
@pytest.mark.skip_on_run_error
def test_policy_skip(open_sim): raise nx.RunError("skipped by policy")
def test_direct_once(tmp_path, request):
    with _stepped(tmp_path, request.node.name): assert False, "direct failure"
def test_skip(open_sim): pytest.skip("not applicable")
def test_xfail(open_sim): pytest.xfail("known issue")
@pytest.mark.xfail(reason="known issue")
def test_mark_xfail(open_sim): assert False, "expected failure"
def test_no_sim(capture_errors): assert False, "unrelated unit failure"
"""


def test_pytest_plugin_records_fixture_outcomes_without_double_logs(tmp_path):
    """The auto-loaded ``pytest11`` plugin logs fixture-held ``Sim`` failures once and ignores skips and xfails."""
    suite, records = tmp_path / "suite", tmp_path / "records.json"
    suite.mkdir()
    (suite / "conftest.py").write_text(_CONFTEST.format(records=str(records)))
    (suite / "test_outcomes.py").write_text(_SUITE.format(records=str(records)))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:xdist", "--strict-markers", str(suite)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1 and records.is_file(), proc.stdout + proc.stderr
    data = json.loads(records.read_text())
    assert data["policy"] == "skipped" and data["no_sim_errors"] == [], proc.stdout + proc.stderr
    for name, text in {
        "test_assert": "Failed: altitude dropped\nassert False",
        "test_fail": "Failed: mission aborted",
        "test_error": "Error: ValueError: bad telemetry",
        "test_run_error": "No verdict: radio lost",
        "test_setup_error": "No verdict: arming failed",
        "test_policy_skip": "No verdict: skipped by policy",
        "test_direct_once": "Failed: direct failure\nassert False",
    }.items():
        assert _outcome_logs(data[name]["rrd"]) == [(pytest.approx(data[name]["t"], abs=1e-6), "ERROR", text)], name
    for silent in ("test_skip", "test_xfail", "test_mark_xfail"):
        assert _outcome_logs(data[silent]["rrd"]) == [], silent


def test_pytest_plugin_stays_import_light_without_optional_extras():
    """Importing the pytest plugin and outcome helper loads no heavy or optional stacks."""
    code = (
        "import sys; opts = ('rerun', 'pymavlink', 'docker', 'boto3', 'torch')\n"
        "for m in opts: sys.modules[m] = None\n"
        "import nexus_uav._src.api.pytest_plugin as p; from nexus_uav._src.core.outcome import has_active_sim\n"
        "assert has_active_sim() is False and callable(p.pytest_runtest_call)\n"
        "assert [m for m in ('warp', 'newton', *opts) if sys.modules.get(m) is not None] == []\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
