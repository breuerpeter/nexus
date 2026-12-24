"""Tests for the loopback Hypertext Transfer Protocol (HTTP) control server and ``--control-port``."""

from __future__ import annotations

import argparse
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
from nexus_uav._src.core import Loop
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.recording import Recorder
from tests.core.test_fault_injection import _FakeEsc, _FakeGps, _NoopController, _StubPhysics
from tests.core.test_link_fault_injection import _UdpEchoPeer

cli = importlib.import_module("nexus_uav._src.cli.main")


def _req(port: int, method: str, path: str, *, body: bytes | None = None, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection(LOOPBACK_HOST, port, timeout=5.0)
    try:
        hdrs = dict(headers or {})
        if body is not None and "Content-Length" not in hdrs and "Transfer-Encoding" not in hdrs:
            hdrs["Content-Length"] = str(len(body))
        conn.putrequest(method, path)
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


def _inject(port: int, payload: dict[str, Any] | bytes) -> int:
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return _req(port, "POST", "/inject", body=body)[0]


def _assert_clean(port: int) -> None:
    with pytest.raises(OSError), socket.create_connection((LOOPBACK_HOST, port), timeout=1.0):
        pass
    assert not [t for t in threading.enumerate() if t.name.startswith("nexus-control-") and t.is_alive()]


def _patch_control(monkeypatch) -> tuple[list[int], threading.Event]:
    import nexus_uav._src.cli.control as control_mod

    ports, ready, base = [], threading.Event(), ControlServer

    class _Tracking(base):
        def start(self) -> None:
            super().start()
            ports.append(self.port)
            ready.set()

    monkeypatch.setattr(control_mod, "ControlServer", _Tracking)
    return ports, ready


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
    """Verify loopback binding, startup log line, status and ports transitions, and HTTP error responses."""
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
        assert _req(server.port, "GET", "/ports")[:2] == (200, {"telem": {"protocol": "udp", "port": 14550}})
        assert (_req(server.port, "GET", "/nope")[0], _req(server.port, "POST", "/nope", body=b"{}")[0]) == (404, 404)
        for m, p, allow in (("POST", "/status", "GET"), ("GET", "/inject", "POST"), ("GET", "/stop", "POST"), ("DELETE", "/status", "GET")):  # fmt: skip
            code, _, hdrs = _req(server.port, m, p)
            assert (code, hdrs.get("Allow")) == (405, allow)
        for hdrs, code in (({}, 400), ({"Content-Length": "-1"}, 400), ({"Content-Length": "+10"}, 400), ({"Content-Length": "x"}, 400), ({"Transfer-Encoding": "chunked"}, 400), ({"Content-Length": str(MAX_BODY_BYTES + 1)}, 413)):  # fmt: skip
            assert _req(server.port, "POST", "/inject", headers=hdrs)[0] == code
        for bad in (b"{bad", b"[]", b"{}", b'{"path":"","mode":"off"}', b'{"path":"g","mode":1}', b'{"path":"g","mode":"off","x":1}', b'{"path":"g","mode":"offset","bias":NaN}'):  # fmt: skip
            assert _inject(server.port, bad) == 400
        assert _inject(server.port, valid) == 504

        server.mark_stopping()
        code, body, _ = _req(server.port, "GET", "/status")
        assert (code, body["state"], body["running"]) == (200, "stopping", False)
        assert (_req(server.port, "GET", "/ports")[0], _inject(server.port, valid)) == (503, 503)
        bound = server.port
    _assert_clean(bound)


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
        )
    )
    sim_ref.append(sim)
    cports, ready = _patch_control(monkeypatch)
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
        try:
            assert ready.wait(timeout=5.0)
            cport, st, deadline = cports[0], {}, time.monotonic() + 5.0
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
            _wait(2)
            assert _req(cport, "POST", "/stop")[:2] == (200, {"ok": True})
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=_client, daemon=True)
    worker.start()
    cli._run(argparse.Namespace(control_port=0))
    worker.join(timeout=5.0)
    assert not worker.is_alive() and not errors, errors
    assert sink.started and sink.stopped and sink.rows > 0
    _assert_clean(cports[0])


def test_startup_failure_mid_wait_unblock_and_sigterm(monkeypatch):
    """Verify server cleanup on startup failure, immediate 503 wakeup on mid-step failure, and ``SIGTERM`` handling."""
    import nexus_uav._src.api.sim as sim_mod

    ports, ready = _patch_control(monkeypatch)
    fail_enter = _sim_stub(on_enter=lambda: (_ for _ in ()).throw(RunError("peer failed to boot")))
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: fail_enter))
    with pytest.raises(RunError, match="peer failed to boot"):
        cli._run(argparse.Namespace(control_port=0))
    _assert_clean(ports[-1])

    step_entered, release_step, result = threading.Event(), threading.Event(), []
    ready.clear()

    def _fail_step(n: int) -> bool:
        if n == 1:
            return True
        step_entered.set()
        release_step.wait(timeout=5.0)
        raise RunError("peer exited mid-run")

    def _blocked_inject() -> None:
        assert ready.wait(timeout=5.0) and step_entered.wait(timeout=5.0)
        t0 = time.monotonic()
        threading.Timer(0.05, release_step.set).start()
        result.append((_inject(ports[-1], {"path": "gps", "mode": "off"}), time.monotonic() - t0))

    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: _sim_stub(on_step=_fail_step)))
    worker = threading.Thread(target=_blocked_inject, daemon=True)
    worker.start()
    with pytest.raises(RunError, match="peer exited mid-run"):
        cli._run(argparse.Namespace(control_port=0))
    worker.join(timeout=5.0)
    assert result and result[0][0] == 503 and result[0][1] < 2.0
    _assert_clean(ports[-1])

    exited: list[bool] = []
    sig_sim = _sim_stub(
        on_step=lambda n: (os.kill(os.getpid(), signal.SIGTERM), True)[1] if n == 2 else True,
        on_exit=lambda: exited.append(True),
    )
    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(lambda cls, args: sig_sim))
    with pytest.raises(KeyboardInterrupt):
        cli._run(argparse.Namespace(control_port=0))
    assert exited == [True]
    _assert_clean(ports[-1])
