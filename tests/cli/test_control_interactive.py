"""Hypertext Transfer Protocol (HTTP) tests for interactive ControlServer loop endpoints."""

from __future__ import annotations

import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from nexus_uav._src.cli.control import LOOPBACK_HOST, ControlServer
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.loop import Loop
from tests.core.test_interactive_loop import _free_box_physics, _NoopCtrl


def _post(
    port: int, path: str, payload: dict[str, Any] | bytes | None = None, *, headers: dict[str, str] | None = None
):
    conn = http.client.HTTPConnection(LOOPBACK_HOST, port, timeout=5.0)
    try:
        hdrs = dict(headers or {})
        body = payload if isinstance(payload, bytes) else (None if payload is None else json.dumps(payload).encode())
        if body is not None:
            hdrs.setdefault("Content-Type", "application/json")
            hdrs.setdefault("Content-Length", str(len(body)))
        conn.request("POST", path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, (json.loads(raw.decode("utf-8")) if raw else {})
    finally:
        conn.close()


def test_interactive_endpoints_validation_and_live_loop(warp_cpu) -> None:
    """Verify 501/503/400/403/409/415 status codes and end-to-end HTTP round trips against a live Loop."""
    with ControlServer(port=0) as srv:
        srv.mark_running(ports={}, sim_time=0.0, steps=0)
        for path, body in (
            ("/pause", None),
            ("/resume", None),
            ("/step", {"steps": 1}),
            ("/rtf", {"rtf": 1.0}),
            ("/reset_state", {"position": [0, 0, 1]}),
            ("/wrench", {"force": [1, 0, 0]}),
        ):
            assert _post(srv.port, path, body)[0] == 501

    noop = lambda *_a, **_kw: None  # noqa: E731
    hooks = {**dict.fromkeys(("pause", "resume", "set_rtf", "reset_state", "apply_wrench"), noop), "step": lambda _n: False}  # fmt: skip
    with ControlServer(port=0, loop_controls=hooks) as srv:
        assert _post(srv.port, "/pause")[0] == 503
        srv.mark_running(ports={}, sim_time=0.0, steps=1)
        assert _post(srv.port, "/step", {"steps": 2})[0] == 409
        for path, bad in (
            ("/pause", {"x": 1}),
            ("/step", {"steps": 0}),
            ("/step", {"steps": True}),
            ("/rtf", {}),
            ("/rtf", {"rtf": 0.0}),
            ("/rtf", b'{"rtf": NaN}'),
            ("/reset_state", {}),
            ("/reset_state", {"position": [1, 2]}),
            ("/reset_state", {"position": [0, 0, 1], "orientation": [0, 0, 0, 0]}),
            ("/wrench", {}),
            ("/wrench", {"force": [1, 0, 0], "duration_s": 0.0}),
            ("/wrench", {"force": [1, 0, 0], "env_id": -1}),
        ):
            assert _post(srv.port, path, bad)[0] == 400
        assert _post(srv.port, "/rtf", b'{"rtf": 1.0}', headers={"Content-Type": "text/plain"})[0] == 415
        assert _post(srv.port, "/pause", headers={"Origin": "https://evil.example"})[0] == 403

    clock, phys = Clock(0.004, rtf=1.0), _free_box_physics("cpu", dt=0.004)
    started = threading.Event()
    loop = Loop(clock=clock, physics=phys, sensors=[], controllers=[_NoopCtrl()], max_steps=1000)
    loop.on_tick = lambda _s, _t, n: started.set() if n >= 2 else None
    t = threading.Thread(target=loop.run, daemon=True)
    t.start()
    try:
        assert started.wait(timeout=5.0)
        with ControlServer(port=0, loop_controls=loop) as srv:
            srv.mark_running(ports={}, sim_time=clock.now().sim_time, steps=clock.now().step_index)
            assert _post(srv.port, "/step", {"steps": 1})[0] == 409
            assert _post(srv.port, "/pause") == (200, {"ok": True, "paused": True})
            s0 = clock.now().step_index
            assert _post(srv.port, "/step", {"steps": 3}) == (200, {"ok": True, "steps": 3})
            assert clock.now().step_index == s0 + 3
            assert _post(srv.port, "/rtf", {"rtf": 2.0}) == (200, {"ok": True, "rtf": 2.0})
            assert clock.rtf == 2.0
            assert _post(srv.port, "/rtf", {"rtf": None}) == (200, {"ok": True, "rtf": None})
            assert clock.rtf == 0.0
            assert _post(srv.port, "/reset_state", {"position": [2.0, 1.0, 5.0]}) == (200, {"ok": True})
            body = f"vehicle/body/{phys.base_body}"
            assert loop.signals[body].read().position[0] == pytest.approx(2.0, abs=1e-4)
            assert _post(srv.port, "/wrench", {"force": [15.0, 0.0, 0.0], "torque": [0.0, 0.0, 1.0], "duration_s": 0.02}) == (200, {"ok": True})  # fmt: skip
            assert _post(srv.port, "/step", {"steps": 5}) == (200, {"ok": True, "steps": 5})
            assert float(loop.signals[body].read().linear_velocity[0]) > 0.01
            assert _post(srv.port, "/resume") == (200, {"ok": True, "paused": False})
            time.sleep(0.02)
            assert clock.now().step_index > s0 + 8
    finally:
        loop.stop()
        t.join(timeout=5.0)
        assert not t.is_alive()


def test_pause_returns_503_when_stop_interrupts_before_boundary(warp_cpu) -> None:
    """POST /pause returns 503 rather than 200 when POST /stop interrupts a blocking tick before pause."""
    in_tick = threading.Event()
    release_tick = threading.Event()

    class _BlockingCtrl(Component):
        name = "ctrl"

        def stages(self) -> list[Stage]:
            def _hold(_t) -> bool:
                in_tick.set()
                release_tick.wait(timeout=5.0)
                return True

            return [Stage("ctrl", "host", _hold)]

    loop = Loop(clock=Clock(0.01), physics=_free_box_physics("cpu", dt=0.01), sensors=[], controllers=[_BlockingCtrl()], max_steps=10)  # fmt: skip
    t = threading.Thread(target=loop.run, daemon=True)
    t.start()
    try:
        assert in_tick.wait(timeout=5.0)
        with ControlServer(port=0, loop_controls=loop) as srv:
            srv.set_stop_callback(loop.stop)
            srv.mark_running(ports={}, sim_time=0.0, steps=0)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pause_fut = pool.submit(_post, srv.port, "/pause")
                deadline = time.monotonic() + 5.0
                while not loop.paused and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert _post(srv.port, "/stop") == (200, {"ok": True})
                release_tick.set()
                status, _ = pause_fut.result(timeout=5.0)
                assert status == 503
    finally:
        release_tick.set()
        loop.stop()
        t.join(timeout=5.0)
        assert not t.is_alive()
