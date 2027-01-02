"""Loopback Hypertext Transfer Protocol (HTTP) control server for ``nexus run``.

Exposes opt-in JavaScript Object Notation (JSON) endpoints on ``127.0.0.1`` so external harnesses
can poll run readiness, read the ``sim.ports`` snapshot, queue fault injections between control ticks, and
request a clean stop without touching ``Sim`` from worker threads.
"""

from __future__ import annotations

import contextlib
import json
import math
import socket
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from email.message import Message
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal, cast

from nexus_uav._src.core.logging import logger
from nexus_uav._src.core.loop import NotPausedError

LOOPBACK_HOST, MAX_BODY_BYTES, SOCKET_TIMEOUT_S, INJECT_TIMEOUT_S = "127.0.0.1", 65536, 10.0, 10.0
_MAX_PENDING, _JSON_CTYPE = 64, "application/json; charset=utf-8"
_INJECT_KWARGS = frozenset({"bias", "rate", "value", "delay_ms", "loss", "rate_kbps"})
_INJECT_KEYS = frozenset({"path", "mode"}) | _INJECT_KWARGS
_INTERACTIVE = {"/pause": "pause", "/resume": "resume", "/step": "step", "/rtf": "set_rtf", "/reset_state": "reset_state", "/wrench": "apply_wrench"}  # fmt: skip
_ALLOWED_KEYS = {"/pause": set(), "/resume": set(), "/step": {"steps"}, "/rtf": {"rtf"}, "/reset_state": {"position", "orientation", "linear_velocity", "angular_velocity", "env_id"}, "/wrench": {"force", "torque", "duration_s", "env_id"}}  # fmt: skip
_BODY_REQUIRED = frozenset({"/inject", "/rtf", "/reset_state", "/wrench"})
_ROUTES: dict[str, str] = {"/status": "GET", "/ports": "GET", "/inject": "POST", "/stop": "POST", **dict.fromkeys(_INTERACTIVE, "POST")}  # fmt: skip
_State = Literal["starting", "running", "stopping"]


def _reply(status: HTTPStatus, payload: Mapping[str, Any], allow: str | None = None) -> tuple[HTTPStatus, bytes, str | None]:  # fmt: skip
    return status, json.dumps(payload).encode("utf-8"), allow


def _join(threads: list[threading.Thread], budget: float) -> None:
    deadline = time.monotonic() + budget
    for thread in threads:
        if (left := deadline - time.monotonic()) > 0:
            thread.join(timeout=left)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, int | float):
        return False
    try:
        return math.isfinite(val)
    except OverflowError:
        return False


def _valid_nested_numbers(root: Any, *, allow_dicts: bool) -> bool:
    stack = [root]
    while stack:
        item = stack.pop()
        if _is_finite_number(item):
            continue
        if isinstance(item, list):
            stack.extend(item)
        elif allow_dicts and isinstance(item, dict):
            if not all(isinstance(k, str) for k in item):
                return False
            stack.extend(item.values())
        else:
            return False
    return True


def _validate_inject_kwargs(kwargs: Mapping[str, Any]) -> str | None:
    for key, val in kwargs.items():
        if val is None:
            continue
        if key in ("bias", "rate"):
            if not _valid_nested_numbers(val, allow_dicts=True):
                return f"'{key}' must contain only finite numeric values"
        elif key == "value":
            if not _valid_nested_numbers(val, allow_dicts=False):
                return "'value' must contain only finite numeric values"
        elif not _is_finite_number(val):
            return f"'{key}' must be a finite number"
    return None


def _check_origin_headers(headers: Message, port: int) -> str | None:
    if headers.get_all("Origin"):
        return "Origin header is not allowed"
    for sfs in headers.get_all("Sec-Fetch-Site") or ():
        if sfs.strip().lower() not in ("none", "same-origin"):
            return "cross-site requests are not allowed"
    allowed_hosts = {LOOPBACK_HOST, f"{LOOPBACK_HOST}:{port}", "localhost", f"localhost:{port}"}
    hosts = headers.get_all("Host") or []
    if len(hosts) > 1 or (hosts and hosts[0].strip().lower() not in allowed_hosts):
        return "Host header must target loopback"
    return None


def _read_body(headers: Message, rfile: Any, *, required: bool) -> tuple[bytes | None, HTTPStatus | None, str]:
    if headers.get("Transfer-Encoding") is not None:
        return None, HTTPStatus.BAD_REQUEST, "Transfer-Encoding is not supported"
    values = headers.get_all("Content-Length") or []
    if len(values) > 1:
        return None, HTTPStatus.BAD_REQUEST, "duplicate Content-Length header"
    if not values:
        return (None, HTTPStatus.BAD_REQUEST, "missing Content-Length header") if required else (b"", None, "")
    raw_len = values[0].strip()
    if not raw_len or not raw_len.isascii() or not raw_len.isdigit():
        return None, HTTPStatus.BAD_REQUEST, "invalid Content-Length header"
    significant = raw_len.lstrip("0") or "0"
    if len(significant) > 10 or int(significant) > MAX_BODY_BYTES:
        return None, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"request body exceeds {MAX_BODY_BYTES} bytes"
    length = int(significant)
    try:
        raw = b"" if length == 0 else rfile.read(length)
    except OSError:
        return None, HTTPStatus.BAD_REQUEST, "failed reading request body"
    return (raw, None, "") if len(raw) == length else (None, HTTPStatus.BAD_REQUEST, "incomplete request body")


@dataclass
class _PendingInject:
    path: str
    mode: str
    kwargs: dict[str, Any]
    seq: int = 0
    done: threading.Event = field(default_factory=threading.Event)
    status: HTTPStatus = HTTPStatus.SERVICE_UNAVAILABLE
    body: dict[str, Any] = field(default_factory=lambda: {"error": "simulation interrupted"})


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def __getattr__(self, name: str) -> Any:
        if name.startswith("do_"):
            return self._handle
        raise AttributeError(name)

    def _handle(self) -> None:
        owner = cast(_ControlHTTPServer, self.server).owner
        status, body, allow = owner._dispatch(self.command, self.path, self.headers, self.rfile)
        with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
            self.send_response(int(status))
            self.send_header("Content-Type", _JSON_CTYPE)
            self.send_header("Content-Length", str(len(body)))
            if allow is not None:
                self.send_header("Allow", allow)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)


class _ControlHTTPServer(ThreadingHTTPServer):
    allow_reuse_address, daemon_threads, address_family = True, True, socket.AF_INET

    def __init__(self, server_address: tuple[str, int], owner: ControlServer) -> None:
        self.owner, self._conn_lock, self._closing = owner, threading.Lock(), False
        self._active_sockets: set[socket.socket] = set()
        self._active_threads: set[threading.Thread] = set()
        super().__init__(server_address, _Handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._conn_lock:
            if self._closing:
                self.shutdown_request(request)
                return
            request.settimeout(SOCKET_TIMEOUT_S)
            self._active_sockets.add(request)
            thread = threading.Thread(
                target=self._run_request, args=(request, client_address), name="nexus-control-req", daemon=True
            )
            try:
                thread.start()
            except BaseException:
                self._active_sockets.discard(request)
                self.shutdown_request(request)
                raise
            self._active_threads.add(thread)

    def _run_request(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            with self._conn_lock:
                self._active_sockets.discard(request)
                self._active_threads.discard(threading.current_thread())

    def close_active_connections(self, *, grace: float = 0.2, timeout: float = 2.0) -> None:
        with self._conn_lock:
            self._closing, threads = True, list(self._active_threads)
        # Let freshly unblocked handlers (such as POST /inject returning 503) flush replies first.
        _join(threads, grace)
        with self._conn_lock:
            sockets, remaining = list(self._active_sockets), list(self._active_threads)
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        _join(remaining, timeout)


class ControlServer:
    """Loopback HTTP server exposing run status, ports, fault injection, and graceful stop."""

    def __init__(self, port: int = 0, *, inject_timeout: float = INJECT_TIMEOUT_S, loop_controls: Any | None = None) -> None:  # fmt: skip
        if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
            raise ValueError(f"control port must be between 0 and 65535, got {port!r}")
        self._lock = threading.Lock()
        self._state: _State = "starting"
        self._stop_requested, self._sim_time, self._steps = False, 0.0, 0
        self._ports_body: bytes | None = None
        self._pending: deque[_PendingInject] = deque()
        self._next_seq = 0
        self._in_flight: _PendingInject | None = None
        self._stop_callback: Callable[[], None] | None = None
        self._loop_controls: Any | None = loop_controls
        self._inject_timeout, self._closed = float(inject_timeout), False
        self._thread: threading.Thread | None = None
        self._server = _ControlHTTPServer((LOOPBACK_HOST, port), self)
        self.port: int = int(self._server.server_address[1])

    def set_loop_controls(self, controls: Any | None) -> None:
        """Register or clear interactive loop-control callbacks (object or mapping)."""
        with self._lock:
            self._loop_controls = controls

    @property
    def url(self) -> str:
        return f"http://{LOOPBACK_HOST}:{self.port}"

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    def set_stop_callback(self, callback: Callable[[], None] | None) -> None:
        """Register a callback invoked on ``POST /stop`` (runs immediately if stop was already requested)."""
        with self._lock:
            self._stop_callback = callback
            fire = callback is not None and self._stop_requested
        if fire and callback is not None:
            try:
                callback()
            except Exception as exc:
                logger.warning(f"control stop callback failed: {exc}")

    def start(self) -> None:
        """Start serving requests on a background daemon thread. Idempotent."""
        if self._thread is not None or self._closed:
            return
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, name="nexus-control-http", daemon=True
        )
        self._thread.start()
        logger.info(f"control server listening on {self.url}")

    def mark_running(self, *, ports: Mapping[str, Any], sim_time: float, steps: int) -> None:
        """Snapshot ``ports`` on the loop thread and enter ``running`` unless stopping."""
        encoded = json.dumps(dict(ports), default=str).encode("utf-8")
        with self._lock:
            self._sim_time, self._steps = float(sim_time), int(steps)
            if not self._stop_requested and self._state != "stopping":
                self._ports_body, self._state = encoded, "running"

    def update_progress(self, *, sim_time: float, steps: int) -> None:
        with self._lock:
            self._sim_time, self._steps = float(sim_time), int(steps)

    def mark_stopping(self, *, requested: bool = False) -> None:
        """Enter ``stopping`` and unblock queued or in-flight ``POST /inject`` requests with 503."""
        stop_cb: Callable[[], None] | None = None
        with self._lock:
            self._stop_requested = self._stop_requested or requested
            self._state, self._ports_body = "stopping", None
            if self._in_flight is not None and not self._in_flight.done.is_set():
                self._in_flight.status = HTTPStatus.SERVICE_UNAVAILABLE
                self._in_flight.body = {"error": "simulation is stopping"}
                self._in_flight.done.set()
            while self._pending:
                req = self._pending.popleft()
                req.status, req.body = HTTPStatus.SERVICE_UNAVAILABLE, {"error": "simulation is stopping"}
                req.done.set()
            if requested:
                stop_cb = self._stop_callback
        if stop_cb is not None:
            try:
                stop_cb()
            except Exception as exc:
                logger.warning(f"control stop callback failed: {exc}")

    def drain(self, sim: Any) -> None:
        """Run fault injections queued before entry on the simulation loop thread."""
        with self._lock:
            if self._stop_requested or not self._pending:
                return
            cutoff = self._next_seq
        while True:
            with self._lock:
                if self._stop_requested or not self._pending or self._pending[0].seq >= cutoff:
                    return
                req = self._pending.popleft()
                self._in_flight = req
            status: HTTPStatus = HTTPStatus.SERVICE_UNAVAILABLE
            body: dict[str, Any] = {"error": "simulation interrupted"}
            try:
                sim.inject(req.path, req.mode, **req.kwargs)
            except (ValueError, KeyError, TypeError) as exc:
                status, body = HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            except Exception as exc:
                logger.warning(f"control POST /inject failed: {exc}")
                status, body = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
            else:
                status, body = HTTPStatus.OK, {"ok": True}
            finally:
                with self._lock:
                    if not req.done.is_set():
                        req.status, req.body = status, body
                        req.done.set()
                    if self._in_flight is req:
                        self._in_flight = None

    def stop(self) -> None:
        """Stop the server, unblock waiters, close active sockets, and join threads. Idempotent."""
        if self._closed:
            return
        self._closed, thread, self._thread = True, self._thread, None
        self.mark_stopping()
        try:
            if thread is not None:
                self._server.shutdown()
                thread.join(timeout=5.0)
            self._server.close_active_connections()
        finally:
            self._server.server_close()

    def __enter__(self) -> ControlServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _dispatch(self, method: str, target: str, headers: Message, rfile: Any) -> tuple[HTTPStatus, bytes, str | None]:
        try:
            path = urllib.parse.urlsplit(target).path
        except ValueError:
            return _reply(HTTPStatus.BAD_REQUEST, {"error": "invalid request path"})
        if origin_err := _check_origin_headers(headers, self.port):
            return _reply(HTTPStatus.FORBIDDEN, {"error": origin_err})
        if (allowed := _ROUTES.get(path)) is None:
            return _reply(HTTPStatus.NOT_FOUND, {"error": "not found"})
        if method != allowed:
            return _reply(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed"}, allow=allowed)
        if path == "/status":
            with self._lock:
                return _reply(HTTPStatus.OK, {"state": self._state, "running": self._state == "running", "sim_time": self._sim_time, "steps": self._steps, "control_port": self.port})  # fmt: skip
        if path == "/ports":
            with self._lock:
                if self._state == "running" and self._ports_body is not None:
                    return HTTPStatus.OK, self._ports_body, None
                msg = "simulation is not ready yet" if self._state == "starting" else "simulation is stopping"
            return _reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": msg})
        ctypes, req_body = headers.get_all("Content-Type") or [], path in _BODY_REQUIRED
        if len(ctypes) > 1 or (
            (req_body and (not ctypes or headers.get_content_type().lower() != "application/json"))
            or (not req_body and ctypes and headers.get_content_type().lower() != "application/json")
        ):
            return _reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json"})
        raw, err_status, err_msg = _read_body(headers, rfile, required=req_body)
        if err_status is not None or raw is None:
            return _reply(err_status or HTTPStatus.BAD_REQUEST, {"error": err_msg or "invalid request"})
        if raw and not ctypes and path in _INTERACTIVE:
            return _reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json"})
        if path == "/stop":
            self.mark_stopping(requested=True)
            return _reply(HTTPStatus.OK, {"ok": True})
        if not raw and path in _INTERACTIVE:
            payload: Any = {}
        else:
            try:
                payload = json.loads(raw.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
                return _reply(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON body: {exc}"})
        if not isinstance(payload, dict):
            return _reply(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
        if path in _INTERACTIVE:
            return self._handle_interactive(path, payload)
        if unknown := sorted(set(payload) - _INJECT_KEYS):
            return _reply(HTTPStatus.BAD_REQUEST, {"error": f"unknown field(s): {', '.join(unknown)}"})
        fpath, mode = payload.get("path"), payload.get("mode")
        if not isinstance(fpath, str) or not fpath or not isinstance(mode, str) or not mode:
            return _reply(HTTPStatus.BAD_REQUEST, {"error": "'path' and 'mode' must be non-empty strings"})
        kwargs = {k: payload[k] for k in _INJECT_KWARGS if k in payload}
        if kw_err := _validate_inject_kwargs(kwargs):
            return _reply(HTTPStatus.BAD_REQUEST, {"error": kw_err})
        req = _PendingInject(path=fpath, mode=mode, kwargs=kwargs)
        with self._lock:
            if self._state != "running":
                msg = "simulation is not ready yet" if self._state == "starting" else "simulation is stopping"
                return _reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": msg})
            if len(self._pending) >= _MAX_PENDING:
                return _reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "too many pending control requests"})
            req.seq = self._next_seq
            self._next_seq += 1
            self._pending.append(req)
        if not req.done.wait(timeout=self._inject_timeout):
            in_flight = False
            with self._lock:
                if req.done.is_set():
                    return _reply(req.status, req.body)
                if self._in_flight is req:
                    in_flight = True
                else:
                    with contextlib.suppress(ValueError):
                        self._pending.remove(req)
                    return _reply(HTTPStatus.GATEWAY_TIMEOUT, {"error": "timed out waiting for simulation tick"})
            if in_flight:
                req.done.wait()
        return _reply(req.status, req.body)

    def _handle_interactive(self, path: str, payload: dict[str, Any]) -> tuple[HTTPStatus, bytes, str | None]:
        with self._lock:
            controls = self._loop_controls
        name = _INTERACTIVE[path]
        hook = (controls.get(name) if isinstance(controls, Mapping) else getattr(controls, name, None)) if controls is not None else None  # fmt: skip
        if not callable(hook):
            return _reply(HTTPStatus.NOT_IMPLEMENTED, {"error": f"{path} is not enabled for this run"})

        def _vec(key: str, n: int, default: tuple[float, ...] | None = None) -> tuple[float, ...] | None:
            if key not in payload or (default is None and payload[key] is None):
                return default
            if not isinstance(val := payload[key], list) or len(val) != n or not all(_is_finite_number(x) for x in val):  # fmt: skip
                raise ValueError(f"'{key}' must be a {n}-element list of finite numbers")
            return tuple(float(x) for x in val)

        try:
            if unknown := sorted(set(payload) - _ALLOWED_KEYS[path]):
                raise ValueError(f"unknown field(s): {', '.join(unknown)}")
            ok_body: dict[str, Any] = {"ok": True}
            if path in ("/pause", "/resume"):
                call, ok_body = hook, {"ok": True, "paused": path == "/pause"}
            elif path == "/step":
                if isinstance(steps := payload.get("steps", 1), bool) or not isinstance(steps, int) or steps < 1:
                    raise ValueError("'steps' must be a positive integer")
                call, ok_body = (lambda: hook(steps)), {"ok": True, "steps": steps}
            elif path == "/rtf":
                raw_rtf = payload.get("rtf", _ROUTES)
                if raw_rtf is _ROUTES or (raw_rtf is not None and (not _is_finite_number(raw_rtf) or float(raw_rtf) <= 0.0)):  # fmt: skip
                    raise ValueError("'rtf' must be a finite positive number or null")
                rtf_val = None if raw_rtf is None else float(raw_rtf)
                call, ok_body = (lambda: hook(rtf_val)), {"ok": True, "rtf": rtf_val}
            else:
                env_kw = {}
                if "env_id" in payload:
                    if isinstance(raw_env := payload["env_id"], bool) or not isinstance(raw_env, int) or raw_env < 0:
                        raise ValueError("'env_id' must be a non-negative integer")
                    env_kw["env_id"] = raw_env
                if path == "/reset_state":
                    if (pos := _vec("position", 3)) is None:
                        raise ValueError("missing 'position'")
                    if (ori := _vec("orientation", 4)) is not None and sum(c * c for c in ori) == 0.0:
                        raise ValueError("'orientation' must have non-zero norm")
                    lin, ang = _vec("linear_velocity", 3, (0.0, 0.0, 0.0)), _vec("angular_velocity", 3, (0.0, 0.0, 0.0))
                    call = lambda: hook(pos, ori, lin, ang, **env_kw)  # noqa: E731
                else:
                    if (force := _vec("force", 3)) is None:
                        raise ValueError("missing 'force'")
                    torque, raw_dur = _vec("torque", 3, (0.0, 0.0, 0.0)), payload.get("duration_s", 0.05)
                    if not _is_finite_number(raw_dur) or float(raw_dur) <= 0.0:
                        raise ValueError("'duration_s' must be a finite positive number")
                    call = lambda: hook(force, torque, duration_s=float(raw_dur), **env_kw)  # noqa: E731
            with self._lock:
                if self._state != "running":
                    return _reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": f"simulation is {self._state}"})
            res = call()
            if path == "/step" and res is False:
                with self._lock:
                    code = HTTPStatus.SERVICE_UNAVAILABLE if self._state != "running" else HTTPStatus.CONFLICT
                return _reply(code, {"error": "step did not complete all requested ticks"})
            if path == "/pause":
                with self._lock:
                    stopping = self._state != "running"
                if stopping or (not isinstance(controls, Mapping) and getattr(controls, "paused", True) is False):
                    return _reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "simulation stopped before pausing"})
        except (ValueError, TypeError) as exc:
            return _reply(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except NotImplementedError as exc:
            return _reply(HTTPStatus.NOT_IMPLEMENTED, {"error": str(exc)})
        except RuntimeError as exc:
            with self._lock:
                stopping = self._state != "running"
            is_pause_err = isinstance(exc, NotPausedError) or (path == "/step" and "paused" in str(exc).lower())
            if is_pause_err:
                code = HTTPStatus.CONFLICT
            elif stopping or "ended" in str(exc).lower():
                code = HTTPStatus.SERVICE_UNAVAILABLE
            else:
                code = HTTPStatus.CONFLICT
            return _reply(code, {"error": str(exc)})
        except Exception as exc:
            logger.warning(f"control POST {path} failed: {exc}")
            return _reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        return _reply(HTTPStatus.OK, ok_body)


__all__ = ["INJECT_TIMEOUT_S", "LOOPBACK_HOST", "MAX_BODY_BYTES", "SOCKET_TIMEOUT_S", "ControlServer"]
