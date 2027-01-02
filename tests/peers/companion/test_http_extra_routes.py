"""Tests for custom ``extra_routes`` on :class:`CameraHttpServer`."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from nexus_uav._src.peers.companion.http_server import CameraHttpServer


def _get(port: int, path: str) -> tuple[int, str, bytes]:
    status, headers, body = _get_full(port, path)
    return status, headers.get("Content-Type", ""), body


def _get_full(port: int, path: str) -> tuple[int, Any, bytes]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2.0) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def test_extra_routes_serve_static_dynamic_and_isolate_errors():
    """Static dicts return JSON, callables return custom responses, and handler errors isolate as HTTP 500."""
    calls = 0

    def _counter() -> tuple[int, str, bytes]:
        nonlocal calls
        calls += 1
        return (201, "text/plain; charset=utf-8", f"count={calls}".encode())

    def _boom() -> tuple[int, str, bytes]:
        raise RuntimeError("boom")

    routes = {
        "/custom/status": {"ready": True},
        "/custom/n": _counter,
        "/custom/quoted-param": lambda: (200, 'application/vnd.custom+json; charset="utf-8"', b"{}"),
        "/custom/empty-param": lambda: (200, "text/plain; charset=utf-8;", b"ok"),
        "/custom/no-content": lambda: (204, "text/plain", b""),
        "/custom/boom": _boom,
        "/custom/bad-status": lambda: (999, "text/plain", b"bad"),
        "/custom/informational": lambda: (100, "text/plain", b""),
        "/custom/bad-204": lambda: (204, "text/plain", b"ok"),
        "/custom/bad-205": lambda: (205, "text/plain", b"ok"),
        "/custom/bad-304": lambda: (304, "text/plain", b"ok"),
        "/custom/bad-type": lambda: (200, "json", b"{}"),
        "/custom/bad-param": lambda: (200, "text/plain; badparam", b"{}"),
        "/custom/ctl-header": lambda: (200, "text/plain\x07", b"bad"),
        "/custom/bad-header": lambda: (200, "text/plain\r\nX-Bad: 1", b"bad"),
        "/custom/non-latin1": lambda: (200, 'text/plain; name="温度"', b"ok"),
    }
    server = CameraHttpServer("127.0.0.1", 0, cameras=lambda: [], extra_routes=routes)
    server.start()
    try:
        st, ct, body = _get(server.port, "/custom/status")
        assert (st, ct, json.loads(body)) == (200, "application/json", {"ready": True})
        assert [_get(server.port, "/custom/n") for _ in range(2)] == [
            (201, "text/plain; charset=utf-8", b"count=1"),
            (201, "text/plain; charset=utf-8", b"count=2"),
        ]
        assert _get(server.port, "/custom/quoted-param") == (200, 'application/vnd.custom+json; charset="utf-8"', b"{}")
        assert _get(server.port, "/custom/empty-param") == (200, "text/plain; charset=utf-8;", b"ok")
        st204, hdr204, body204 = _get_full(server.port, "/custom/no-content")
        assert st204 == 204 and body204 == b"" and hdr204.get("Content-Type") == "text/plain"
        assert "Content-Length" not in hdr204
        bad_paths = (
            "/custom/boom",
            "/custom/bad-status",
            "/custom/informational",
            "/custom/bad-204",
            "/custom/bad-205",
            "/custom/bad-304",
            "/custom/bad-type",
            "/custom/bad-param",
            "/custom/ctl-header",
            "/custom/bad-header",
            "/custom/non-latin1",
        )
        assert [_get(server.port, p)[0] for p in bad_paths] == [500] * len(bad_paths)
        assert _get(server.port, "/info")[0] == 200 and _get(server.port, "/missing")[0] == 404 and server.alive()
    finally:
        server.stop()


def test_extra_routes_rejects_invalid_and_colliding_definitions():
    """Invalid, noncanonical, or colliding route paths and unsupported handlers raise ``ValueError``."""
    bad = (
        {"no-slash": {"ok": True}},
        {"//info": {"ok": True}},
        {"/custom/with space": {"ok": True}},
        {"/custom/./dot": {"ok": True}},
        {"/custom/trailing/": {"ok": True}},
        {"/custom?q=1": {"ok": True}},
        {"/custom/../esc": {"ok": True}},
        {"/info": {"ok": True}},
        {"/camera_definition.xml": {"ok": True}},
        {"/captures": {"ok": True}},
        {"/captures/shot.png": {"ok": True}},
        {"/cameras/100/definition.xml": {"ok": True}},
        {"/custom/bad": 123},
        {"/custom/nonjson": {"x": object()}},
        {"/custom/nan": {"altitude": float("nan")}},
        {"/custom/inf": {"altitude": float("inf")}},
    )
    for routes in bad:
        with pytest.raises(ValueError):
            CameraHttpServer("127.0.0.1", 0, cameras=lambda: [], extra_routes=routes)
