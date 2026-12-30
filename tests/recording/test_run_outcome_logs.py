"""The recording holds what ended a run, in a script, inside the loop, and under pytest, #462."""

from __future__ import annotations

import gc
import json
import logging
import subprocess
import sys
import threading
import weakref
from dataclasses import dataclass

import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")
pytest.importorskip("rerun")

import pyarrow as pa
import rerun as rr
from rerun.chunk import ChunkStore, RrdReader

import nexus_uav as nx
from nexus_uav._src.logging import RerunRecordingSink
from tests.conftest import sim_from_loop
from tests.recording import _flight
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")


@dataclass
class _UnhashableError(Exception):
    """Weak-referenceable, unhashable exception (dataclass default ``__hash__ = None``)."""

    code: int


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


def _snapshot_rrd(rrd: str) -> tuple[dict[str, list], dict[str, list]]:
    """Return normalized recording and blueprint store snapshots (chunks, properties, and layouts)."""

    def _norm(chunk):
        batch = chunk.to_record_batch()
        cols = {}
        for name in batch.schema.names:
            col = batch.column(name)
            if pa.types.is_temporal(col.type):
                col = col.cast(pa.int64())
            cols[name] = col.to_pylist()
        return (chunk.entity_path, chunk.is_static, cols)

    reader = RrdReader(rrd)
    recs = {
        s.recording_id: sorted([_norm(c) for c in reader.stream(store=s)], key=lambda x: (x[0], x[1], str(x[2])))
        for s in reader.recordings()
    }
    bps = {
        s.recording_id: sorted([_norm(c) for c in reader.stream(store=s)], key=lambda x: (x[0], x[1], str(x[2])))
        for s in reader.blueprints()
    }
    return recs, bps


@pytest.mark.parametrize(
    ("exc_type", "exc_factory", "expected"),
    [
        (AssertionError, lambda: AssertionError("drift too large"), "Failed: drift too large"),
        (AssertionError, AssertionError, "Failed: AssertionError"),
        (RuntimeError, lambda: RuntimeError("sensor timeout"), "Error: RuntimeError: sensor timeout"),
        (RuntimeError, RuntimeError, "Error: RuntimeError"),
        (nx.RunError, lambda: nx.RunError("peer lost"), "No verdict: peer lost"),
        (_UnhashableError, lambda: _UnhashableError(7), "Error: _UnhashableError: 7"),
        (KeyboardInterrupt, KeyboardInterrupt, None),
    ],
)
def test_script_exceptions_land_in_recording_at_last_tick_time(tmp_path, exc_type, exc_factory, expected):
    """An exception leaving ``with Sim(...)`` logs at error level at the last tick's sim time."""
    vehicle, expected_time, rrd = sv.vehicle(tmp_path), 0.0, ""
    sim = nx.Sim(
        vehicle, scene=sv.SCENE, device="cpu", components=[sv.Controller()], log=True, run_dir=tmp_path / "run"
    )
    with pytest.raises(exc_type), sim:
        sim.start()
        for _ in range(4):
            assert sim.step()
        expected_time, rrd = sim.time, sim.artifacts()["rrd"]
        raise exc_factory()
    assert sim._stopped is True
    logs = _outcome_logs(rrd)
    if expected is None:
        assert logs == []
    else:
        assert logs == [(pytest.approx(expected_time, abs=1e-6), "ERROR", expected)]


def test_post_completion_stop_and_chdir_preserve_all_chunks_properties_and_layouts(tmp_path, monkeypatch):
    """Post-run, post-stop, and ``wait_until`` failures append losslessly, even after changing directory."""

    class _PeerLog:
        name = "px4_sitl"

        def alive(self) -> bool:
            return True

        def stop(self) -> None:
            pass

        def record(self, rrd: str, *, application_id: str, recording_id: str, timeline: str, origin=None) -> None:
            del origin
            delta = tmp_path / "peer_delta.rrd"
            merged = tmp_path / "peer_merged.rrd"
            s = rr.RecordingStream(
                application_id=application_id,
                recording_id=recording_id,
                make_default=False,
                make_thread_default=False,
            )
            try:
                s.save(str(delta))
                s.set_time(timeline, duration=0.008)
                s.log("px4_sitl/logs/status", rr.TextLog("armed", level="INFO"))
            finally:
                s.disconnect()
            ch = [c for c in RrdReader(str(delta)).stream() if c.entity_path != "/__properties"]
            ChunkStore.from_chunks(ch).write_rrd(str(delta), application_id=application_id, recording_id=recording_id)
            subprocess.run(
                [sys.executable, "-m", "rerun", "rrd", "merge", "-o", str(merged), rrd, str(delta)],
                check=True,
                capture_output=True,
            )
            merged.replace(rrd)

    orch1, rrd1 = _flight.build(tmp_path / "post_run", max_steps=5, peers=[_PeerLog()])
    t_end = 0.0
    before_recs: dict[str, list] = {}
    before_bps: dict[str, list] = {}
    with pytest.raises(AssertionError), sim_from_loop(orch1) as sim:
        sim.run()
        t_end = sim.time
        before_recs, before_bps = _snapshot_rrd(rrd1)
        raise AssertionError("never climbed")
    after_recs, after_bps = _snapshot_rrd(rrd1)
    assert len(before_bps) >= 2 and after_bps == before_bps
    assert all(chunk in after_recs["nexus"] for chunk in before_recs["nexus"])
    assert any(c[0] == "/px4_sitl/logs/status" for c in after_recs["nexus"])
    assert any(c[0] == "/__properties" for c in before_recs["nexus"])
    assert [c[0] for c in after_recs["nexus"] if c not in before_recs["nexus"]] == ["/sim/logs/outcome"]
    assert _outcome_logs(rrd1) == [(pytest.approx(t_end, abs=1e-6), "ERROR", "Failed: never climbed")]

    orch2, rrd2 = _flight.build(tmp_path / "wait_end", max_steps=5)
    with pytest.raises(TimeoutError), sim_from_loop(orch2) as sim:
        sim.wait_until(lambda: False, sim_timeout=60.0)
    assert _outcome_logs(rrd2) == [
        (
            pytest.approx(5 * _flight.DT, abs=1e-6),
            "ERROR",
            "Error: TimeoutError: the run ended before the condition was met",
        )
    ]

    # Explicit sim.stop() + bare filename + chdir still appends to the original .rrd.
    dir_a, dir_b = tmp_path / "dir_a", tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    monkeypatch.chdir(dir_a)
    orch3, _ = _flight.build(dir_a, max_steps=10)
    orch3.sink.close()
    orch3.sink = RerunRecordingSink(model=None, serve=False, record_to_rrd="bare.rrd")
    with pytest.raises(AssertionError), sim_from_loop(orch3) as sim:
        assert sim.step()
        assert sim.step()
        t_stop = sim.time
        sim.stop()
        monkeypatch.chdir(dir_b)
        raise AssertionError("post-stop after chdir")
    assert not (dir_b / "bare.rrd").exists()
    assert _outcome_logs(str(dir_a / "bare.rrd")) == [
        (pytest.approx(t_stop, abs=1e-6), "ERROR", "Failed: post-stop after chdir")
    ]


def test_worker_thread_stepping_stamps_main_thread_exception_at_last_tick_time(tmp_path):
    """Stepping on a worker thread and failing on the main thread stamps the outcome at the worker's last tick."""
    orch, rrd = _flight.build(tmp_path, max_steps=20)
    expected_time = 0.0
    with pytest.raises(AssertionError), sim_from_loop(orch) as sim:

        def _step_worker() -> None:
            for _ in range(4):
                assert sim.step()

        worker = threading.Thread(target=_step_worker)
        worker.start()
        worker.join()
        expected_time = sim.time
        assert expected_time == pytest.approx(4 * _flight.DT, abs=1e-6)
        raise AssertionError("worker drift")
    assert _outcome_logs(rrd) == [(pytest.approx(expected_time, abs=1e-6), "ERROR", "Failed: worker drift")]


def test_reused_exception_logs_once_per_recorded_run_and_standalone_loop_releases(tmp_path, caplog):
    """Each recorded run deduplicates independently, headless runs emit nothing, and standalone loops collect."""
    shared = nx.RunError("reused peer failure")
    vehicle = sv.vehicle(tmp_path)
    with caplog.at_level(logging.ERROR, logger="nexus"):
        with (
            pytest.raises(nx.RunError),
            nx.Sim(vehicle, scene=sv.SCENE, device="cpu", components=[sv.Controller()]) as sim,
        ):
            sim.start()
            raise shared
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []

    for name in ("run1", "run2"):
        orch, rrd = _flight.build(tmp_path / name, max_steps=10)
        with pytest.raises(nx.RunError), sim_from_loop(orch) as sim:
            assert sim.step()
            raise shared
        assert _outcome_logs(rrd) == [(pytest.approx(_flight.DT, abs=1e-6), "ERROR", "No verdict: reused peer failure")]

    def _run_standalone() -> tuple[weakref.ReferenceType[object], str]:
        ticks = 0

        def boom(_tick) -> None:
            nonlocal ticks
            ticks += 1
            if ticks == 2:
                raise nx.RunError("standalone loop failed")

        loop, rrd = _flight.build(tmp_path / "standalone", controller=_flight.Controller(act=boom), max_steps=5)
        ref = weakref.ref(loop)
        with pytest.raises(nx.RunError):
            loop.run()
        return ref, rrd

    loop_ref, standalone_rrd = _run_standalone()
    gc.collect()
    assert loop_ref() is None
    assert _outcome_logs(standalone_rrd) == [
        (pytest.approx(_flight.DT, abs=1e-6), "ERROR", "No verdict: standalone loop failed")
    ]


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
    with pytest.raises(exc_type), sim_from_loop(orch) as sim:
        while sim.step():
            pass
    logs = _outcome_logs(rrd)
    assert len(logs) == 1 and failed_at == [pytest.approx(3 * _flight.DT, abs=1e-6)]
    assert logs[0] == (pytest.approx(failed_at[0], abs=1e-6), "ERROR", expected)

    # Caught inside the with block: the closed recording still holds the outcome.
    ticks = 0
    orch2, rrd2 = _flight.build(tmp_path / "caught", controller=_flight.Controller(act=fail_on_fourth), max_steps=10)
    with sim_from_loop(orch2) as sim, pytest.raises(exc_type):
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
def pytest_configure(config):
    config.addinivalue_line("markers", "skip_on_run_error: skip")
    config.addinivalue_line("markers", "use_mod: request mod_sim dynamically")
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
import contextlib, json, threading
from pathlib import Path
import pytest, warp as wp, nexus_uav as nx
from tests.conftest import sim_from_loop
from tests.recording import _flight
from tests.usd import sensor_vehicle as sv
REC = Path({records!r})
def _save(name, rrd, t):
    d = json.loads(REC.read_text()) if REC.exists() else {{}}; d[name] = {{"rrd": rrd, "t": t}}; REC.write_text(json.dumps(d))
@contextlib.contextmanager
def _stepped(tmp_path, name, *, controller=None, max_steps=20, steps=3):
    with wp.ScopedDevice("cpu"):
        orch, rrd = _flight.build(tmp_path, controller=controller, max_steps=max_steps)
        with sim_from_loop(orch) as sim:
            for _ in range(steps): assert sim.step()
            _save(name, rrd, sim.time)
            yield sim
class _MemorySink:
    def on_start(self, *, settings=None, sensors=()): pass
    def write_block(self, histories, start, stop=None): pass
    def log_frame(self, path, frame, *, metadata=None): pass
    def on_stop(self, *, stats=None, sim_time=None): pass
    def artifacts(self): return {{}}
@pytest.fixture
def open_sim(tmp_path, request):
    with _stepped(tmp_path, request.node.name) as sim: yield sim
@pytest.fixture
def bad_setup(open_sim): raise nx.RunError("arming failed")
@pytest.fixture
def post_run_sim(tmp_path, request):
    with _stepped(tmp_path, request.node.name, max_steps=4, steps=0) as sim: yield sim
@pytest.fixture(scope="module")
def mod_sim(tmp_path_factory):
    with _stepped(tmp_path_factory.mktemp("mod"), "mod_sim") as sim: yield sim
@pytest.fixture
def maybe_sim(request):
    return request.getfixturevalue("mod_sim") if request.node.get_closest_marker("use_mod") else None
@pytest.fixture
def loop_fail_sim(tmp_path, request):
    ticks = 0
    def boom(_tick):
        nonlocal ticks; ticks += 1
        if ticks == 3: raise RuntimeError("expected loop boom")
    with _stepped(tmp_path, request.node.name, controller=_flight.Controller(act=boom), steps=0) as sim: yield sim
def test_assert(open_sim): assert False, "altitude dropped"
def test_fail(open_sim): pytest.fail("mission aborted")
def test_error(open_sim): raise ValueError("bad telemetry")
def test_run_error(open_sim): raise nx.RunError("radio lost")
def test_setup_error(bad_setup): pass
def test_post_run_fixture(post_run_sim, request):
    post_run_sim.run(); _save(request.node.name, post_run_sim.artifacts()["rrd"], post_run_sim.time); assert False, "post-run fail"
@pytest.mark.skip_on_run_error
def test_policy_skip(open_sim): raise nx.RunError("skipped by policy")
def test_direct_once(tmp_path, request):
    with _stepped(tmp_path, request.node.name): assert False, "direct failure"
def test_skip(open_sim): pytest.skip("not applicable")
def test_xfail(open_sim): pytest.xfail("known issue")
@pytest.mark.xfail(reason="known issue")
def test_mark_xfail_fixture(open_sim): assert False, "expected failure"
@pytest.mark.xfail(reason="known issue")
def test_mark_xfail_direct(tmp_path, request):
    with _stepped(tmp_path, request.node.name): assert False, "expected direct"
@pytest.mark.xfail(reason="known issue", raises=RuntimeError)
def test_mark_xfail_loop(loop_fail_sim):
    while loop_fail_sim.step(): pass
def test_mod_pass(mod_sim): assert mod_sim.time > 0
def test_mod_unrelated_fail(): assert False, "unrelated module failure"
def test_mod_unrelated_custom_sink_no_leak(tmp_path):
    with wp.ScopedDevice("cpu"), nx.Sim(sv.vehicle(tmp_path), scene=sv.SCENE, device="cpu", components=[sv.Controller()], sink=_MemorySink()) as s:
        s.start(); assert False, "custom sink failure"
@pytest.mark.use_mod
def test_maybe_sim_uses_mod(maybe_sim): assert maybe_sim.time > 0
def test_maybe_sim_drops_mod(maybe_sim): assert maybe_sim is None; assert False, "stale dep failure"
def test_mod_owner_fail(mod_sim): assert False, "owned module failure"
def test_no_sim(capture_errors): assert False, "unrelated unit failure"
"""

_BG_XFAIL_SUITE = """\
import json, threading
from pathlib import Path
import pytest, warp as wp, nexus_uav as nx
from tests.conftest import sim_from_loop
from tests.recording import _flight
REC = Path({records!r})
GATE = threading.Event()
DONE = threading.Event()
@pytest.fixture(scope="module")
def bg_sim(tmp_path_factory):
    ticks = 0
    def boom(_tick):
        nonlocal ticks; ticks += 1
        if ticks == 2: raise nx.RunError("bg worker lost peer")
    with wp.ScopedDevice("cpu"):
        orch, rrd = _flight.build(tmp_path_factory.mktemp("bg"), controller=_flight.Controller(act=boom), max_steps=10)
        with sim_from_loop(orch) as sim:
            REC.write_text(json.dumps({{"rrd": rrd}}))
            def _worker():
                GATE.wait(timeout=10.0)
                try:
                    while sim.step(): pass
                except nx.RunError:
                    pass
                finally:
                    DONE.set()
            t = threading.Thread(target=_worker)
            t.start()
            yield sim
            GATE.set()
            t.join(timeout=10.0)
def test_bg_starts(bg_sim): pass
@pytest.mark.xfail(reason="unrelated xfail")
def test_unrelated_xfail():
    GATE.set()
    assert DONE.wait(timeout=10.0)
    assert False, "unrelated expected failure"
"""


def test_pytest_plugin_records_owned_outcomes_and_respects_xfail_and_isolation(tmp_path):
    """The auto-loaded ``pytest11`` plugin records owned failures, isolates fixtures, and scopes xfail suppression."""
    suite, records = tmp_path / "suite", tmp_path / "records.json"
    suite.mkdir()
    (suite / "conftest.py").write_text(_CONFTEST.format(records=str(records)))
    (suite / "test_outcomes.py").write_text(_SUITE.format(records=str(records)))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:xdist",
            "--strict-markers",
            f"--basetemp={tmp_path / 'sub_tmp'}",
            str(suite),
        ],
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
        "test_post_run_fixture": "Failed: post-run fail\nassert False",
        "test_policy_skip": "No verdict: skipped by policy",
        "test_direct_once": "Failed: direct failure\nassert False",
        "mod_sim": "Failed: owned module failure\nassert False",
    }.items():
        assert _outcome_logs(data[name]["rrd"]) == [(pytest.approx(data[name]["t"], abs=1e-6), "ERROR", text)], name
    for silent in (
        "test_skip",
        "test_xfail",
        "test_mark_xfail_fixture",
        "test_mark_xfail_direct",
        "test_mark_xfail_loop",
    ):
        assert _outcome_logs(data[silent]["rrd"]) == [], silent

    # Unrelated @pytest.mark.xfail test must not suppress a module fixture worker thread's genuine RunError.
    bg_dir, bg_rec = tmp_path / "bg_suite", tmp_path / "bg_records.json"
    bg_dir.mkdir()
    (bg_dir / "test_bg.py").write_text(_BG_XFAIL_SUITE.format(records=str(bg_rec)))
    bg_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:xdist",
            f"--basetemp={tmp_path / 'bg_tmp'}",
            str(bg_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bg_proc.returncode == 0 and bg_rec.is_file(), bg_proc.stdout + bg_proc.stderr
    bg_rrd = json.loads(bg_rec.read_text())["rrd"]
    assert _outcome_logs(bg_rrd) == [(pytest.approx(_flight.DT, abs=1e-6), "ERROR", "No verdict: bg worker lost peer")]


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
