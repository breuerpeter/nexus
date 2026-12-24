"""Tests for the loopback Hypertext Transfer Protocol (HTTP) control server and ``--control-port``."""

from __future__ import annotations

import argparse
import contextlib
import http.client
import importlib
import json
import logging
import os
import signal
import socket
import threading
import time
from typing import Any

import pytest

import nexus_uav as nx
from nexus_uav._src.cli.control import LOOPBACK_HOST, MAX_BODY_BYTES, ControlServer
from nexus_uav._src.core import Component, Loop
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.interfaces import Stage
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.recording import Recorder
from tests.core.test_fault_injection import _FakeEsc, _FakeGps, _NoopController, _StubPhysics
from tests.core.test_link_fault_injection import _UdpEchoPeer

cli = importlib.import_module("nexus_uav._src.cli.main")


def _req(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    default_json_ctype: bool = False,
):
    conn = http.client.HTTPConnection(LOOPBACK_HOST, port, timeout=5.0)
    try:
        hdrs = dict(headers or {})
        lower = {k.lower() for k in hdrs}
        if default_json_ctype and "content-type" not in lower:
            hdrs["Content-Type"] = "application/json"
        if body is not None and "content-length" not in lower and "transfer-encoding" not in lower:
            hdrs["Content-Length"] = str(len(body))
        conn.putrequest(method, path, skip_host=("host" in lower))
        for k, v in hdrs.items():
            conn.putheader(k, v)
        conn.endheaders()
        if body is not None:
            conn.send(body)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, (json.loads(raw.decode("utf-8")) if raw else {}), resp.headers
    finally:
        conn.close()


def _inject(port: int, payload: dict[str, Any] | bytes, *, headers: dict[str, str] | None = None) -> int:
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return _req(port, "POST", "/inject", body=body, headers=headers, default_json_ctype=True)[0]


def _assert_clean(port: int) -> None:
    with pytest.raises(OSError), socket.create_connection((LOOPBACK_HOST, port), timeout=1.0):
        pass
    assert not [t for t in threading.enumerate() if t.name.startswith("nexus-control-") and t.is_alive()]


def _patch_control(monkeypatch) -> tuple[list[ControlServer], threading.Event]:
    import nexus_uav._src.cli.control as control_mod

    servers: list[ControlServer] = []
    ready, base = threading.Event(), ControlServer

    class _Tracking(base):
        def start(self) -> None:
            super().start()
            servers.append(self)
            ready.set()

    monkeypatch.setattr(control_mod, "ControlServer", _Tracking)
    return servers, ready


def _sim_stub(*, on_enter=None, on_step=None, on_run=None, on_exit=None):
    class _Stub:
        def __init__(self) -> None:
            self.ports: dict[str, Any] = {}
            self.time, self.steps = 0.01, 0

        def __enter__(self):
            return (on_enter(), self)[1] if on_enter else self

        def __exit__(self, *_exc):
            if on_exit:
                on_exit()

        def run(self):
            if on_run:
                on_run()

        def step(self) -> bool:
            self.steps += 1
            return True if on_step is None else bool(on_step(self.steps))

    return _Stub()


def _udp_echo(port: int, payload: bytes, timeout: float = 0.25) -> bytes | None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        sock.sendto(payload, (LOOPBACK_HOST, port))
        try:
            return sock.recvfrom(4096)[0]
        except TimeoutError:
            return None


def test_cli_control_port_validation_and_default(monkeypatch, capsys, tmp_path):
    """The command-line tool rejects out-of-range ``--control-port``, rejects ``--control``, and defaults to off."""
    import nexus_uav._src.api.sim as sim_mod

    missing = str(tmp_path / "missing.usda")
    for flag in (("--control-port", "-1"), ("--control-port", "70000"), ("--control-port", "abc"), ("--control", "px4")):  # fmt: skip
        monkeypatch.setattr("sys.argv", ["nexus", "run", "--vehicle", missing, "--scene", "empty", *flag])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        if flag[0] == "--control":
            assert "unrecognized arguments: --control" in capsys.readouterr().err

    ran: list[str] = []
    stub = _sim_stub(on_run=lambda: ran.append("run"))
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: stub))
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--vehicle", missing, "--scene", "empty"])
    cli.main()
    assert ran == ["run"]


def test_status_ports_and_http_validation(caplog):
    """Verify loopback binding, startup log line, status and ports transitions, origin and type checks, and errors."""
    for bad_port in (-1, 65536, True):
        with pytest.raises(ValueError):
            ControlServer(port=bad_port)
    with caplog.at_level(logging.INFO, logger="nexus"), ControlServer(port=0, inject_timeout=0.05) as server:
        assert server._server.server_address[0] == LOOPBACK_HOST
        assert any(f"http://{LOOPBACK_HOST}:{server.port}" in rec.message for rec in caplog.records)
        valid = {"path": "gps", "mode": "off"}
        assert _req(server.port, "GET", "/status")[:2] == (200, {"state": "starting", "running": False, "sim_time": 0.0, "steps": 0, "control_port": server.port})  # fmt: skip
        assert (_req(server.port, "GET", "/ports")[0], _inject(server.port, valid)) == (503, 503)

        server.mark_running(ports={"telem": {"protocol": "udp", "port": 14550}}, sim_time=0.04, steps=10)
        assert _req(server.port, "GET", "/status")[:2] == (200, {"state": "running", "running": True, "sim_time": 0.04, "steps": 10, "control_port": server.port})  # fmt: skip
        assert _req(server.port, "GET", "/ports", headers={"Host": f"LOCALHOST:{server.port}"})[:2] == (200, {"telem": {"protocol": "udp", "port": 14550}})  # fmt: skip
        assert _req(server.port, "GET", "/status", headers={"Sec-Fetch-Site": "none"})[0] == 200
        assert _req(server.port, "GET", "/status", headers={"Sec-Fetch-Site": "same-origin"})[0] == 200

        # Origin, Sec-Fetch-Site, Host, and Content-Type hardening leave the running state untouched.
        for hdrs in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}, {"Host": "evil.example"}, {"Host": f"{LOOPBACK_HOST}:1"}):  # fmt: skip
            assert _req(server.port, "GET", "/ports", headers=hdrs)[0] == 403
            assert _inject(server.port, valid, headers=hdrs) == 403
            assert _req(server.port, "POST", "/stop", headers=hdrs)[0] == 403
        assert _req(server.port, "POST", "/inject", body=b'{"path":"g","mode":"off"}')[0] == 415
        assert _req(server.port, "POST", "/inject", body=b'{"path":"g","mode":"off"}', headers={"Content-Type": "text/plain"})[0] == 415  # fmt: skip
        for bad_ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
            assert _req(server.port, "POST", "/stop", headers={"Content-Type": bad_ctype})[0] == 415
        assert not server.stop_requested

        assert (_req(server.port, "GET", "/nope")[0], _req(server.port, "POST", "/nope", body=b"{}")[0]) == (404, 404)
        for m, p, allow in (("POST", "/status", "GET"), ("GET", "/inject", "POST"), ("GET", "/stop", "POST"), ("DELETE", "/status", "GET")):  # fmt: skip
            code, _, hdrs = _req(server.port, m, p)
            assert (code, hdrs.get("Allow")) == (405, allow)

        j = {"Content-Type": "application/json"}
        for hdrs, code in ((j, 400), ({**j, "Content-Length": "-1"}, 400), ({**j, "Content-Length": "+10"}, 400), ({**j, "Content-Length": "x"}, 400), ({**j, "Transfer-Encoding": "chunked"}, 400), ({**j, "Content-Length": str(MAX_BODY_BYTES + 1)}, 413), ({**j, "Content-Length": "9" * 5000}, 413)):  # fmt: skip
            got, body, _ = _req(server.port, "POST", "/inject", headers=hdrs)
            assert got == code and "error" in body
        for bad in (
            b"{bad",
            b"[]",
            b"{}",
            b'{"path":"","mode":"off"}',
            b'{"path":"g","mode":1}',
            b'{"path":"g","mode":"off","x":1}',
            b'{"path":"g","mode":"offset","bias":NaN}',
            b'{"path":"g","mode":"offset","bias":{"alt":1e999}}',
            b'{"path":"g","mode":"offset","bias":{"alt":"NaN"}}',
            b'{"path":"g","mode":"offset","bias":{"alt":"inf"}}',
            b'{"path":"g","mode":"offset","bias":{"alt":"1.0"}}',
            b'{"path":"g","mode":"offset","bias":{"alt":true}}',
            b'{"path":"g","mode":"offset","bias":{"alt":null}}',
            b'{"path":"g","mode":"set","value":"1.0"}',
            b'{"path":"g","mode":"set","value":true}',
            b'{"path":"g","mode":"set","value":{"a":1.0}}',
            b'{"path":"telem","mode":"degrade","delay_ms":true}',
            b'{"path":"telem","mode":"degrade","delay_ms":' + str(10**400).encode() + b"}",
            b'{"path":"g","mode":"offset","bias":{"alt":' + str(10**400).encode() + b"}}",
            b'{"path":"telem","mode":"degrade","loss":"0.1"}',
            b'{"path":"telem","mode":"degrade","rate_kbps":[10]}',
            b"[" * 2000 + b"]" * 2000,
        ):
            code, body, _ = _req(server.port, "POST", "/inject", body=bad, default_json_ctype=True)
            assert code == 400 and "error" in body
        assert _inject(server.port, valid, headers={"Content-Type": "application/json; charset=utf-8"}) == 504

        server.mark_stopping()
        code, body, _ = _req(server.port, "GET", "/status")
        assert (code, body["state"], body["running"]) == (200, "stopping", False)
        assert (_req(server.port, "GET", "/ports")[0], _inject(server.port, valid)) == (503, 503)
        assert _req(server.port, "POST", "/stop", headers={"Content-Type": "application/json"})[:2] == (
            200,
            {"ok": True},
        )
        bound = server.port
    _assert_clean(bound)


def test_in_flight_inject_timeout_and_stop_wakeup():
    """Verify in-flight inject waits for real completion past timeout and wakes immediately with 503 on stop."""
    # Case 1: inject starts before timeout and completes after timeout -> returns 200, not 504.
    entered, release = threading.Event(), threading.Event()

    class _SlowSim:
        def inject(self, *_args, **_kw) -> None:
            entered.set()
            assert release.wait(timeout=5.0)

    with ControlServer(port=0, inject_timeout=0.05) as server:
        server.mark_running(ports={}, sim_time=0.01, steps=1)
        got: list[int] = []
        client = threading.Thread(target=lambda: got.append(_inject(server.port, {"path": "g", "mode": "off"})), daemon=True)  # fmt: skip
        client.start()
        deadline = time.monotonic() + 2.0
        while not server._pending and time.monotonic() < deadline:
            time.sleep(0.002)
        drainer = threading.Thread(target=server.drain, args=(_SlowSim(),), daemon=True)
        drainer.start()
        assert entered.wait(timeout=2.0)
        time.sleep(0.08)  # past inject_timeout=0.05 while request is in flight
        release.set()
        client.join(timeout=5.0)
        drainer.join(timeout=5.0)
        assert got == [200]

    # Case 2: POST /stop while sim.inject is in flight immediately wakes the waiter with 503.
    entered2, release2 = threading.Event(), threading.Event()

    class _BlockedSim:
        def inject(self, *_args, **_kw) -> None:
            entered2.set()
            release2.wait(timeout=5.0)

    with ControlServer(port=0, inject_timeout=10.0) as server:
        server.mark_running(ports={}, sim_time=0.01, steps=1)
        got2: list[int] = []
        client = threading.Thread(target=lambda: got2.append(_inject(server.port, {"path": "g", "mode": "off"})), daemon=True)  # fmt: skip
        client.start()
        deadline = time.monotonic() + 2.0
        while not server._pending and time.monotonic() < deadline:
            time.sleep(0.002)
        drainer = threading.Thread(target=server.drain, args=(_BlockedSim(),), daemon=True)
        drainer.start()
        assert entered2.wait(timeout=2.0)
        assert _req(server.port, "POST", "/stop")[:2] == (200, {"ok": True})
        client.join(timeout=2.0)
        assert not client.is_alive() and got2 == [503]
        release2.set()
        drainer.join(timeout=2.0)

    # Case 3: unexpected RuntimeError inside sim.inject maps to 500 without crashing drain().
    class _RuntimeErrorSim:
        def inject(self, *_args, **_kw) -> None:
            raise RuntimeError("graph recapture failed")

    with ControlServer(port=0, inject_timeout=5.0) as server:
        server.mark_running(ports={}, sim_time=0.01, steps=1)
        got3: list[int] = []
        client = threading.Thread(target=lambda: got3.append(_inject(server.port, {"path": "g", "mode": "off"})), daemon=True)  # fmt: skip
        client.start()
        deadline = time.monotonic() + 2.0
        while not server._pending and time.monotonic() < deadline:
            time.sleep(0.002)
        server.drain(_RuntimeErrorSim())
        client.join(timeout=2.0)
        assert got3 == [500]

    # Case 4: drain() defers a request appended during sim.inject() to the next call so writers can't starve the loop.
    calls: list[tuple[str, str]] = []
    got_second: list[int] = []
    second_thread: list[threading.Thread] = []

    with ControlServer(port=0, inject_timeout=5.0) as server:
        server.mark_running(ports={}, sim_time=0.01, steps=1)

        class _EnqueueDuringInjectSim:
            def inject(self, path: str, mode: str, **_kw) -> None:
                calls.append((path, mode))
                if path == "first":
                    t = threading.Thread(
                        target=lambda: got_second.append(_inject(server.port, {"path": "second", "mode": "off"})),
                        daemon=True,
                    )
                    second_thread.append(t)
                    t.start()
                    deadline = time.monotonic() + 2.0
                    while not server._pending and time.monotonic() < deadline:
                        time.sleep(0.002)
                    assert len(server._pending) == 1

        got_first: list[int] = []
        first_thread = threading.Thread(
            target=lambda: got_first.append(_inject(server.port, {"path": "first", "mode": "off"})),
            daemon=True,
        )
        first_thread.start()
        deadline = time.monotonic() + 2.0
        while not server._pending and time.monotonic() < deadline:
            time.sleep(0.002)

        sim_stub = _EnqueueDuringInjectSim()
        server.drain(sim_stub)
        first_thread.join(timeout=2.0)
        assert got_first == [200]
        assert calls == [("first", "off")]
        assert len(server._pending) == 1 and got_second == []

        server.drain(sim_stub)
        second_thread[0].join(timeout=2.0)
        assert got_second == [200]
        assert calls == [("first", "off"), ("second", "off")]
        assert not server._pending

    # Case 5: if a queued entry B times out while A runs, a newly enqueued C still waits for the next drain() call.
    a_entered, a_release = threading.Event(), threading.Event()
    seq_calls: list[tuple[str, str]] = []

    class _BlockFirstSim:
        def inject(self, path: str, mode: str, **_kw) -> None:
            seq_calls.append((path, mode))
            if path == "first":
                a_entered.set()
                assert a_release.wait(timeout=5.0)

    with ControlServer(port=0, inject_timeout=0.08) as server:
        server.mark_running(ports={}, sim_time=0.01, steps=1)
        got_a: list[int] = []
        got_b: list[int] = []
        got_c: list[int] = []
        t_a = threading.Thread(target=lambda: got_a.append(_inject(server.port, {"path": "first", "mode": "off"})), daemon=True)  # fmt: skip
        t_a.start()
        deadline = time.monotonic() + 2.0
        while len(server._pending) < 1 and time.monotonic() < deadline:
            time.sleep(0.002)
        t_b = threading.Thread(target=lambda: got_b.append(_inject(server.port, {"path": "timed_out", "mode": "off"})), daemon=True)  # fmt: skip
        t_b.start()
        deadline = time.monotonic() + 2.0
        while len(server._pending) < 2 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert len(server._pending) == 2

        seq_sim = _BlockFirstSim()
        drainer = threading.Thread(target=server.drain, args=(seq_sim,), daemon=True)
        drainer.start()
        assert a_entered.wait(timeout=2.0)

        # Let B time out and remove itself from _pending while A stays in flight, then enqueue C.
        t_b.join(timeout=2.0)
        assert not t_b.is_alive() and got_b == [504] and not server._pending
        server._inject_timeout = 5.0
        t_c = threading.Thread(target=lambda: got_c.append(_inject(server.port, {"path": "replacement", "mode": "off"})), daemon=True)  # fmt: skip
        t_c.start()
        deadline = time.monotonic() + 2.0
        while len(server._pending) < 1 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert len(server._pending) == 1

        a_release.set()
        drainer.join(timeout=2.0)
        t_a.join(timeout=2.0)
        assert got_a == [200]
        assert seq_calls == [("first", "off")]
        assert len(server._pending) == 1 and got_c == []

        server.drain(seq_sim)
        t_c.join(timeout=2.0)
        assert got_c == [200]
        assert seq_calls == [("first", "off"), ("replacement", "off")]
        assert not server._pending


def test_real_sim_signal_and_link_fault_injection_and_stop(warp_cpu, monkeypatch):
    """Drive a real CPU ``Sim`` with Global Positioning System (GPS) signal faults, User Datagram Protocol (UDP) link faults, and ``POST /stop``."""
    import nexus_uav._src.api.sim as sim_mod

    class _Sink:
        started, stopped, rows = False, False, 0

        def on_start(self, **_kw):
            self.started = True

        def write_block(self, histories, _start, _stop):
            self.rows = max((len(hist.history()) for hist in histories.values()), default=0)

        def log_frame(self, *_args, **_kw):
            pass

        def on_stop(self, **_kw):
            self.stopped = True

        def artifacts(self):
            return {"rrd": None}

    peer, sink, lock = _UdpEchoPeer("telem"), _Sink(), threading.Lock()
    latest, sim_ref, errors = {"steps": 0, "gps_alt": 0.0, "voltage": 0.0}, [], []

    def _on_tick(_s, _t, steps: int) -> None:
        with lock:
            latest.update(
                steps=steps,
                gps_alt=float(sim_ref[0].read("vehicle/sensors/gps/gps").alt),
                voltage=float(sim_ref[0].read("vehicle/commands/esc/voltage")),
            )

    sim = nx.Sim._from_loop(
        Loop(
            clock=Clock(0.01, rtf=10.0),
            physics=_StubPhysics(),
            sensors=[_FakeGps()],
            commands=[_FakeEsc()],
            controllers=[_NoopController()],
            peers=[peer],
            sink=sink,
            recorder=Recorder(),
            on_tick=_on_tick,
            max_steps=2000,
        )
    )
    sim_ref.append(sim)
    servers, ready = _patch_control(monkeypatch)
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sim))

    def _wait(delta: int = 3) -> dict[str, Any]:
        with lock:
            target = latest["steps"] + delta
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with lock:
                if latest["steps"] >= target:
                    return dict(latest)
            time.sleep(0.005)
        raise AssertionError("sim did not advance")

    def _client() -> None:
        cport: int | None = None
        try:
            assert ready.wait(timeout=5.0)
            cport, st, deadline = servers[0].port, {}, time.monotonic() + 5.0
            while time.monotonic() < deadline and not st.get("running"):
                _, st, _ = _req(cport, "GET", "/status")
                time.sleep(0.01)
            assert st["running"] is True and st["steps"] >= 1 and st["sim_time"] > 0.0
            code, ports, _ = _req(cport, "GET", "/ports")
            assert code == 200 and "telem" in ports
            tport = int(ports["telem"]["port"])
            assert _udp_echo(tport, b"hi") == b"echo:hi"

            assert _inject(cport, {"path": "vehicle/sensors/gps/gps", "mode": "off"}) == 200
            s1, s2 = _wait(3), _wait(3)
            assert s2["gps_alt"] == pytest.approx(s1["gps_alt"])
            assert _inject(cport, {"path": "vehicle/sensors/gps/gps", "mode": "ok"}) == 200
            assert _wait(3)["gps_alt"] > s2["gps_alt"]

            assert _inject(cport, {"path": "vehicle/commands/esc/bus_voltage", "mode": "set", "value": 12.5}) == 200
            assert _wait(2)["voltage"] == pytest.approx(6.25, abs=1e-4)
            assert _inject(cport, {"path": "vehicle/commands/esc/bus_voltage", "mode": "ok"}) == 200
            assert _wait(2)["voltage"] == pytest.approx(11.1, abs=1e-4)

            assert _inject(cport, {"path": "telem", "mode": "off"}) == 200
            assert _udp_echo(tport, b"drop", timeout=0.15) is None
            assert _inject(cport, {"path": "telem", "mode": "ok"}) == 200
            assert _udp_echo(tport, b"back") == b"echo:back"

            assert _inject(cport, {"path": "no/such/sig", "mode": "off"}) == 400
            assert _inject(cport, {"path": "vehicle/sensors/gps/gps", "mode": "bogus"}) == 400
            assert _inject(cport, b'{"path":"vehicle/sensors/gps/gps","mode":"offset","bias":{"alt":1e999}}') == 400
            assert _inject(cport, {"path": "vehicle/sensors/gps/gps", "mode": "offset", "bias": {"alt": "NaN"}}) == 400
            assert _inject(cport, {"path": "vehicle/sensors/gps/gps", "mode": "offset", "bias": {"alt": "inf"}}) == 400
            _wait(2)
            assert _req(cport, "POST", "/stop")[:2] == (200, {"ok": True})
        except BaseException as exc:
            errors.append(exc)
        finally:
            if cport is not None:
                with contextlib.suppress(Exception):
                    _req(cport, "POST", "/stop")

    worker = threading.Thread(target=_client, daemon=True)
    worker.start()
    cli._run(argparse.Namespace(control_port=0))
    worker.join(timeout=5.0)
    assert not worker.is_alive() and not errors, errors
    assert sink.started and sink.stopped and sink.rows > 0
    _assert_clean(servers[0].port)


def test_startup_failure_mid_wait_unblock_and_sigterm(monkeypatch):
    """Verify server cleanup on startup failure, deterministic 503 wakeup on mid-step failure, and ``SIGTERM`` handling."""
    import nexus_uav._src.api.sim as sim_mod

    servers, ready = _patch_control(monkeypatch)
    fail_enter = _sim_stub(on_enter=lambda: (_ for _ in ()).throw(RunError("peer failed to boot")))
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: fail_enter))
    with pytest.raises(RunError, match="peer failed to boot"):
        cli._run(argparse.Namespace(control_port=0))
    _assert_clean(servers[-1].port)

    step_entered, release_step, result = threading.Event(), threading.Event(), []
    ready.clear()

    def _fail_step(n: int) -> bool:
        if n == 1:
            return True
        step_entered.set()
        release_step.wait(timeout=5.0)
        raise RunError("peer exited mid-run")

    def _release_when_queued() -> None:
        assert ready.wait(timeout=5.0) and step_entered.wait(timeout=5.0)
        ctrl = servers[-1]
        deadline = time.monotonic() + 5.0
        while not ctrl._pending and time.monotonic() < deadline:
            time.sleep(0.002)
        assert len(ctrl._pending) == 1
        release_step.set()

    def _blocked_inject() -> None:
        assert ready.wait(timeout=5.0) and step_entered.wait(timeout=5.0)
        t0 = time.monotonic()
        result.append((_inject(servers[-1].port, {"path": "gps", "mode": "off"}), time.monotonic() - t0))

    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: _sim_stub(on_step=_fail_step)))
    releaser = threading.Thread(target=_release_when_queued, daemon=True)
    worker = threading.Thread(target=_blocked_inject, daemon=True)
    releaser.start()
    worker.start()
    with pytest.raises(RunError, match="peer exited mid-run"):
        cli._run(argparse.Namespace(control_port=0))
    releaser.join(timeout=5.0)
    worker.join(timeout=5.0)
    assert result and result[0][0] == 503 and result[0][1] < 2.0
    _assert_clean(servers[-1].port)

    exited: list[bool] = []
    sig_sim = _sim_stub(
        on_step=lambda n: (os.kill(os.getpid(), signal.SIGTERM), True)[1] if n == 2 else True,
        on_exit=lambda: exited.append(True),
    )
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sig_sim))
    with pytest.raises(KeyboardInterrupt):
        cli._run(argparse.Namespace(control_port=0))
    assert exited == [True]
    _assert_clean(servers[-1].port)


def test_teardown_stopping_preroll_steps_and_stop_during_attach_or_preroll(warp_cpu, monkeypatch):
    """Verify immediate stopping during peer teardown, preroll step accuracy, and ``POST /stop`` during attach or preroll."""
    import nexus_uav._src.api.sim as sim_mod

    servers, ready = _patch_control(monkeypatch)

    # 1. Delayed peer teardown: /status is stopping and /ports + /inject return 503 while peer.stop() blocks.
    td_entered, td_release, td_seen = threading.Event(), threading.Event(), []

    class _SlowStopPeer:
        name, clock = "slow_peer", "stepped"

        def start(self):
            pass

        def stop(self):
            td_entered.set()
            td_release.wait(timeout=5.0)

        def alive(self):
            return True

    sim1 = nx.Sim._from_loop(
        Loop(
            clock=Clock(0.01),
            physics=_StubPhysics(),
            sensors=[_FakeGps()],
            controllers=[_NoopController()],
            peers=[_SlowStopPeer()],
            recorder=Recorder(),
            max_steps=3,
        )
    )
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sim1))

    def _probe_teardown() -> None:
        try:
            assert ready.wait(timeout=5.0) and td_entered.wait(timeout=5.0)
            cport = servers[-1].port
            td_seen.append(
                (
                    _req(cport, "GET", "/status")[:2],
                    _req(cport, "GET", "/ports")[0],
                    _inject(cport, {"path": "vehicle/sensors/gps/gps", "mode": "off"}),
                )
            )
        finally:
            td_release.set()

    t1 = threading.Thread(target=_probe_teardown, daemon=True)
    t1.start()
    cli._run(argparse.Namespace(control_port=0))
    t1.join(timeout=5.0)
    assert td_seen and td_seen[0][0][0] == 200 and td_seen[0][0][1]["state"] == "stopping"
    assert (td_seen[0][0][1]["running"], td_seen[0][1], td_seen[0][2]) == (False, 503, 503)
    _assert_clean(servers[-1].port)

    # 2. Preroll ticks: 2 unanswered ticks then answered on tick 3 -> /status reports steps == 3.
    class _WaitingController(Component):
        name = "wait_ctrl"

        def __init__(
            self,
            *,
            attach_after: int = 1,
            answer_after: int = 3,
            hold_tick: int | None = None,
            release: threading.Event | None = None,
        ) -> None:
            self.controls = Signal("controls", None)
            self._attached = False
            self._polls, self._ticks = 0, 0
            self._attach_after, self._answer_after = attach_after, answer_after
            self._hold_tick, self._release = hold_tick, release
            self.polled = threading.Event()
            self.prerolled = threading.Event()

        @property
        def attached(self) -> bool:
            return self._attached

        def _exchange(self, _tick) -> bool:
            if not self._attached:
                self._polls += 1
                self.polled.set()
                if self._polls >= self._attach_after:
                    self._attached = True
                return False
            self._ticks += 1
            if self._hold_tick is not None and self._ticks == self._hold_tick and self._release is not None:
                self._release.wait(timeout=5.0)
            self.prerolled.set()
            return self._ticks >= self._answer_after

        def stages(self) -> list[Stage]:
            return [Stage("exchange", "host", self._exchange, writes=(self.controls,))]

    ready.clear()
    release_tick4 = threading.Event()
    sim2 = nx.Sim._from_loop(
        Loop(
            clock=Clock(0.01),
            physics=_StubPhysics(),
            sensors=[_FakeGps()],
            controllers=[_WaitingController(attach_after=1, answer_after=3, hold_tick=4, release=release_tick4)],
            recorder=Recorder(),
            max_steps=50,
            preroll_timeout=5.0,
        )
    )
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sim2))
    preroll_status: list[dict[str, Any]] = []

    def _read_preroll() -> None:
        cport: int | None = None
        try:
            assert ready.wait(timeout=5.0)
            cport, deadline = servers[-1].port, time.monotonic() + 5.0
            while time.monotonic() < deadline:
                _, st, _ = _req(cport, "GET", "/status")
                if st.get("running"):
                    preroll_status.append(st)
                    break
                time.sleep(0.002)
        finally:
            if cport is not None:
                with contextlib.suppress(Exception):
                    _req(cport, "POST", "/stop")
            release_tick4.set()

    t2 = threading.Thread(target=_read_preroll, daemon=True)
    t2.start()
    cli._run(argparse.Namespace(control_port=0))
    t2.join(timeout=5.0)
    assert preroll_status and preroll_status[0]["steps"] == 3
    assert preroll_status[0]["sim_time"] == pytest.approx(0.03)
    _assert_clean(servers[-1].port)

    # 3. POST /stop interrupts _attach() (never attaches) and preroll (never answers) promptly without RunError.
    for attach_after, wait_attr in ((10**9, "polled"), (1, "prerolled")):
        ready.clear()
        ctrl = _WaitingController(attach_after=attach_after, answer_after=10**9)
        sim_wait = nx.Sim._from_loop(
            Loop(
                clock=Clock(0.01),
                physics=_StubPhysics(),
                sensors=[_FakeGps()],
                controllers=[ctrl],
                recorder=Recorder(),
                preroll_timeout=30.0,
            )
        )
        monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args, s=sim_wait: s))
        stop_code: list[int] = []

        def _send_stop(ev: threading.Event, out: list[int]) -> None:
            assert ready.wait(timeout=5.0) and ev.wait(timeout=5.0)
            out.append(_req(servers[-1].port, "POST", "/stop")[0])

        t3 = threading.Thread(target=_send_stop, args=(getattr(ctrl, wait_attr), stop_code), daemon=True)
        t3.start()
        t0 = time.monotonic()
        cli._run(argparse.Namespace(control_port=0))
        elapsed = time.monotonic() - t0
        t3.join(timeout=5.0)
        assert stop_code == [200] and elapsed < 5.0
        _assert_clean(servers[-1].port)

    # 4. Terminal tick (max_steps=2): injection queued during tick 2 receives 503 and isn't applied; max_steps=1 exits cleanly.
    t2_entered, t2_release = threading.Event(), threading.Event()
    td2_entered, td2_release = threading.Event(), threading.Event()
    term_seen: list[tuple[int, dict[str, Any]]] = []

    class _TermPeer:
        name, clock = "term_peer", "stepped"

        def start(self):
            pass

        def stop(self):
            td2_entered.set()
            td2_release.wait(timeout=5.0)

        def alive(self):
            return True

    def _hold_tick2(_s, _t, steps: int) -> None:
        if steps == 2:
            t2_entered.set()
            t2_release.wait(timeout=5.0)

    ready.clear()
    sim_term = nx.Sim._from_loop(
        Loop(
            clock=Clock(0.01),
            physics=_StubPhysics(),
            sensors=[_FakeGps()],
            controllers=[_NoopController()],
            peers=[_TermPeer()],
            recorder=Recorder(),
            on_tick=_hold_tick2,
            max_steps=2,
        )
    )
    inject_calls: list[tuple[Any, ...]] = []
    orig_inject = sim_term.inject

    def _spy_inject(*a, **kw):
        inject_calls.append(a)
        return orig_inject(*a, **kw)

    monkeypatch.setattr(sim_term, "inject", _spy_inject)
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sim_term))

    def _queue_on_terminal_tick() -> None:
        assert ready.wait(timeout=5.0) and t2_entered.wait(timeout=5.0)
        ctrl = servers[-1]
        got_code: list[int] = []
        poster = threading.Thread(
            target=lambda: got_code.append(_inject(ctrl.port, {"path": "vehicle/sensors/gps/gps", "mode": "off"})),
            daemon=True,
        )
        poster.start()
        deadline = time.monotonic() + 5.0
        while not ctrl._pending and time.monotonic() < deadline:
            time.sleep(0.002)
        t2_release.set()
        try:
            assert td2_entered.wait(timeout=5.0)
            _, st, _ = _req(ctrl.port, "GET", "/status")
            poster.join(timeout=5.0)
            term_seen.append((got_code[0], st))
        finally:
            td2_release.set()

    t4 = threading.Thread(target=_queue_on_terminal_tick, daemon=True)
    t4.start()
    cli._run(argparse.Namespace(control_port=0))
    t4.join(timeout=5.0)
    assert term_seen and term_seen[0][0] == 503
    assert term_seen[0][1]["state"] == "stopping" and term_seen[0][1]["steps"] == 2
    assert inject_calls == []
    _assert_clean(servers[-1].port)

    # Single-step run (max_steps=1) finishes without entering running or draining.
    ready.clear()
    sim_one = nx.Sim._from_loop(
        Loop(
            clock=Clock(0.01),
            physics=_StubPhysics(),
            sensors=[_FakeGps()],
            controllers=[_NoopController()],
            recorder=Recorder(),
            max_steps=1,
        )
    )
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sim_one))
    cli._run(argparse.Namespace(control_port=0))
    _assert_clean(servers[-1].port)

    # 5. Unanswered preroll ticks update /status while state stays starting and preserve progress on POST /stop.
    p3_entered, p3_release = threading.Event(), threading.Event()
    pre_stop_entered, pre_stop_release = threading.Event(), threading.Event()
    preroll_mid: list[tuple[dict[str, Any], dict[str, Any]]] = []

    class _PrerollHoldCtrl(_WaitingController):
        def _exchange(self, tick) -> bool:
            if self._attached and self._ticks == 2:
                p3_entered.set()
                p3_release.wait(timeout=5.0)
            return super()._exchange(tick)

    class _PrerollPeer:
        name, clock = "preroll_peer", "stepped"

        def start(self):
            pass

        def stop(self):
            pre_stop_entered.set()
            pre_stop_release.wait(timeout=5.0)

        def alive(self):
            return True

    ready.clear()
    sim_pre = nx.Sim._from_loop(
        Loop(
            clock=Clock(0.01),
            physics=_StubPhysics(),
            sensors=[_FakeGps()],
            controllers=[_PrerollHoldCtrl(attach_after=1, answer_after=10**9)],
            peers=[_PrerollPeer()],
            recorder=Recorder(),
            preroll_timeout=30.0,
        )
    )
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sim_pre))

    def _probe_preroll_progress() -> None:
        try:
            assert ready.wait(timeout=5.0) and p3_entered.wait(timeout=5.0)
            cport = servers[-1].port
            _, st_during, _ = _req(cport, "GET", "/status")
            assert _req(cport, "POST", "/stop")[0] == 200
            p3_release.set()
            assert pre_stop_entered.wait(timeout=5.0)
            _, st_stopping, _ = _req(cport, "GET", "/status")
            preroll_mid.append((st_during, st_stopping))
        finally:
            p3_release.set()
            pre_stop_release.set()

    t5 = threading.Thread(target=_probe_preroll_progress, daemon=True)
    t5.start()
    cli._run(argparse.Namespace(control_port=0))
    t5.join(timeout=5.0)
    assert preroll_mid
    st_during, st_stopping = preroll_mid[0]
    assert (st_during["state"], st_during["running"], st_during["steps"]) == ("starting", False, 2)
    assert st_during["sim_time"] == pytest.approx(0.02)
    assert (st_stopping["state"], st_stopping["running"]) == ("stopping", False)
    assert st_stopping["steps"] >= 2 and st_stopping["sim_time"] >= 0.02
    _assert_clean(servers[-1].port)
