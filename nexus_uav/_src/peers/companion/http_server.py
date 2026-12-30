"""Camera parameter metadata, Extensible Markup Language (XML) definitions, and Hypertext Transfer Protocol (HTTP) server.

Provides the typed MAVLink ``PARAM_EXT`` camera settings table, MAVLink Camera Definition XML generation, and a
lightweight standard-library HTTP server exposing camera definitions, companion metadata, and captured Portable
Network Graphics (PNG) still images.
"""

from __future__ import annotations

import contextlib
import errno
import ipaddress
import json
import math
import os
import re
import socket
import stat
import struct
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from nexus_uav._src.core import logger

PARAM_TYPE_UINT8, PARAM_TYPE_REAL32, PARAM_VALUE_BYTES = 1, 9, 128
MAX_MODEL_NAME_BYTES = 32
"""Maximum UTF-8 byte length of camera model names in MAVLink ``CAMERA_INFORMATION`` and XML."""
_PARAM_FMTS = {PARAM_TYPE_UINT8: "<B", PARAM_TYPE_REAL32: "<f"}
_SAFE_CAPTURE_NAME = re.compile(r"^[A-Za-z0-9_~:-][A-Za-z0-9_.~:-]*\.png$")
_CAMERA_DEF_PATH = re.compile(r"^/cameras/([0-9]+)/definition\.xml$")
_PLAIN, _XML, _JSON = "text/plain; charset=utf-8", "application/xml; charset=utf-8", "application/json"
_IPV6_UNSUPPORTED = {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.ENOPROTOOPT}
_RESERVED_ROUTES = frozenset({"/camera_definition.xml", "/captures", "/info"})
_NO_BODY_STATUSES = frozenset({204, 205, 304})
_EXTRA_ROUTE_PATH = re.compile(r"^/(?:[A-Za-z0-9._~:@!$&'()*+,;=-]+(?:/[A-Za-z0-9._~:@!$&'()*+,;=-]+)*)?$")
_TCHAR = r"[!#$%&'*+\-.^_`|~0-9A-Za-z]"
_MEDIA_PARAM = (
    rf'[ \t]*;[ \t]*(?:{_TCHAR}+=(?:{_TCHAR}+|"(?:[\t \x21\x23-\x5b\x5d-\x7e\x80-\xff]|\\[\t \x21-\x7e\x80-\xff])*"))?'
)
_MEDIA_TYPE = re.compile(rf"^{_TCHAR}+/{_TCHAR}+(?:{_MEDIA_PARAM})*$")
_RouteHandler = Callable[[], tuple[int, str, bytes]]


def _validate_extra_routes(
    extra_routes: Mapping[str, _RouteHandler | dict[str, Any]] | None,
) -> dict[str, bytes | _RouteHandler]:
    """Check and normalize custom read-only GET routes for :class:`CameraHttpServer`."""
    if extra_routes is None:
        return {}
    if not isinstance(extra_routes, Mapping):
        raise ValueError("extra_routes must be a mapping or None")
    routes: dict[str, bytes | _RouteHandler] = {}
    for path, handler in extra_routes.items():
        if (
            not isinstance(path, str)
            or _EXTRA_ROUTE_PATH.fullmatch(path) is None
            or any(seg in (".", "..") for seg in path.split("/"))
            or _has_unsafe_path_tokens(path)
        ):
            raise ValueError(f"invalid extra route path: {path!r}")
        if path in _RESERVED_ROUTES or path.startswith("/captures/") or _CAMERA_DEF_PATH.fullmatch(path) is not None:
            raise ValueError(f"extra route {path!r} collides with a built-in route")
        if isinstance(handler, dict):
            try:
                routes[path] = json.dumps(handler, allow_nan=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"extra route {path!r} dict is not JSON-serializable") from exc
        elif callable(handler):
            routes[path] = handler
        else:
            raise ValueError(f"extra route {path!r} handler must be a dict or callable")
    return routes


@dataclass(frozen=True)
class CameraParamSpec:
    """Definition of one camera ``PARAM_EXT`` setting shared by MAVLink and the XML descriptor."""

    name: str
    param_type: int
    default: int | float
    minimum: int | float
    maximum: int | float
    description: str
    step: float | None = None
    options: tuple[tuple[int, str], ...] = ()


_WB_OPTIONS = (
    (0, "Auto"), (1, "Incandescent"), (2, "Sunrise"), (3, "Sunset"), (4, "Sunny"), (5, "Cloudy"), (6, "Fluorescent"),
)  # fmt: skip
CAMERA_PARAMS: tuple[CameraParamSpec, ...] = (
    CameraParamSpec("CAM_MODE", PARAM_TYPE_UINT8, 0, 0, 1, "Camera mode", options=((0, "Photo"), (1, "Video"))),
    CameraParamSpec("CAM_WBMODE", PARAM_TYPE_UINT8, 0, 0, 6, "White balance mode", options=_WB_OPTIONS),
    CameraParamSpec("CAM_EXPMODE", PARAM_TYPE_UINT8, 0, 0, 1, "Exposure mode", options=((0, "Auto"), (1, "Manual"))),
    CameraParamSpec("CAM_EV", PARAM_TYPE_REAL32, 0.0, -3.0, 3.0, "Exposure compensation", step=0.5),
    CameraParamSpec("CAM_SHUTTERSPD", PARAM_TYPE_REAL32, 0.01, 0.0001, 1.0, "Shutter speed in seconds"),
)
"""Ordered camera ``PARAM_EXT`` definitions advertised by every companion camera."""
PARAM_BY_NAME: dict[str, CameraParamSpec] = {spec.name: spec for spec in CAMERA_PARAMS}
PARAM_INDEX: dict[str, int] = {spec.name: idx for idx, spec in enumerate(CAMERA_PARAMS)}


def default_camera_params() -> dict[str, int | float]:
    """Return a mutable mapping initialized to each camera parameter's default value."""
    return {spec.name: spec.default for spec in CAMERA_PARAMS}


def pack_param_value(param_type: int, value: int | float) -> bytes:
    """Pack ``value`` into a 128-byte little-endian MAVLink ``PARAM_EXT`` byte buffer."""
    if (fmt := _PARAM_FMTS.get(param_type)) is None:
        raise ValueError(f"unsupported PARAM_EXT type {param_type}")
    return struct.pack(fmt, int(value) if param_type == PARAM_TYPE_UINT8 else float(value)).ljust(PARAM_VALUE_BYTES, b"\x00")  # fmt: skip


def unpack_param_value(param_type: int, raw: bytes) -> int | float:
    """Unpack a little-endian MAVLink ``PARAM_EXT`` value from ``raw``, padding MAVLink v2 zero truncation."""
    if (fmt := _PARAM_FMTS.get(param_type)) is None:
        raise ValueError(f"unsupported PARAM_EXT type {param_type}")
    val = struct.unpack_from(fmt, raw.ljust(PARAM_VALUE_BYTES, b"\x00"), 0)[0]
    return int(val) if param_type == PARAM_TYPE_UINT8 else float(val)


def validate_param_value(spec: CameraParamSpec, param_type: int, raw: bytes) -> int | float | None:
    """Decode and check ``raw`` against ``spec``; return the typed value or ``None`` if invalid."""
    if param_type != spec.param_type:
        return None
    value = unpack_param_value(param_type, raw)
    if param_type == PARAM_TYPE_REAL32:
        fval = float(value)
        low, high = (struct.unpack("<f", struct.pack("<f", float(b)))[0] for b in (spec.minimum, spec.maximum))
        return fval if math.isfinite(fval) and low <= fval <= high else None
    ival, allowed = int(value), {v for v, _ in spec.options}
    return ival if int(spec.minimum) <= ival <= int(spec.maximum) and (not allowed or ival in allowed) else None


def camera_model_name(mount: str) -> str:
    """Return ``mount`` truncated to at most 32 UTF-8 bytes on a valid character boundary."""
    return mount.encode("utf-8")[:MAX_MODEL_NAME_BYTES].decode("utf-8", errors="ignore")


def camera_definition_xml(model: str = "companion", vendor: str = "nexus") -> bytes:
    """Return a MAVLink Camera Definition XML document describing :data:`CAMERA_PARAMS`."""
    root = ET.Element("mavlinkcamera")
    defn = ET.SubElement(root, "definition", version="1")
    ET.SubElement(defn, "model").text = camera_model_name(model)
    ET.SubElement(defn, "vendor").text = vendor
    params_el = ET.SubElement(root, "parameters")
    for spec in CAMERA_PARAMS:
        xtype = "uint8" if spec.param_type == PARAM_TYPE_UINT8 else "float"
        attrs = {"name": spec.name, "type": xtype, "default": str(spec.default)}
        if not spec.options:
            attrs["min"], attrs["max"] = str(spec.minimum), str(spec.maximum)
        if spec.step is not None:
            attrs["step"] = str(spec.step)
        param_el = ET.SubElement(params_el, "parameter", attrs)
        ET.SubElement(param_el, "description").text = spec.description
        if spec.options:
            opts = ET.SubElement(param_el, "options")
            for opt_val, opt_name in spec.options:
                ET.SubElement(opts, "option", name=opt_name, value=str(opt_val))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _has_unsafe_path_tokens(raw_path: str) -> bool:
    candidate = raw_path
    for _ in range(3):
        if ".." in candidate or "\\" in candidate or "\x00" in candidate:
            return True
        if (decoded := urllib.parse.unquote(candidate)) == candidate:
            break
        candidate = decoded
    return False


def _open_captures_dir(captures_dir: Path | None) -> int | None:
    if captures_dir is None or captures_dir.is_symlink():
        return None
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(captures_dir, flags)
    except OSError:
        return None


def _normalize_local_host(raw: str) -> str | None:
    host = raw.strip().strip("[]").split("%", 1)[0]
    if not host:
        return None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    if ip.is_unspecified:
        return None
    mapped = getattr(ip, "ipv4_mapped", None)
    return str(mapped or ip)


class _CompanionHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_timeout = 1.0
    write_timeout = 10.0

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        family: int = socket.AF_INET,
        require_dual_stack: bool = False,
    ) -> None:
        self.address_family = family
        self._require_dual_stack = require_dual_stack
        self._conn_lock = threading.Lock()
        self._closing = False
        self._active_sockets: set[socket.socket] = set()
        self._active_threads: set[threading.Thread] = set()
        super().__init__(server_address, handler_cls)

    def server_bind(self) -> None:
        if self.address_family == socket.AF_INET6 and self.server_address[0] in ("", "::"):
            if self._require_dual_stack:
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            else:
                with contextlib.suppress(OSError):
                    self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._conn_lock:
            if self._closing:
                self.shutdown_request(request)
                return
            request.settimeout(self.request_timeout)
            self._active_sockets.add(request)
            thread = threading.Thread(
                target=self._run_request, args=(request, client_address), name="companion-http-req", daemon=True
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

    def close_active_connections(self, timeout: float = 2.0) -> None:
        with self._conn_lock:
            self._closing = True
            sockets, threads = list(self._active_sockets), list(self._active_threads)
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        deadline = time.monotonic() + timeout
        for thread in threads:
            if (left := deadline - time.monotonic()) > 0:
                thread.join(timeout=left)


class CameraHttpServer:
    """Lightweight read-only HTTP server for camera XML definitions, companion info, and PNG captures.

    Args:
        host: Interface address to bind, such as ``"0.0.0.0"``, ``"::"``, ``"127.0.0.1"``, or ``"::1"``.
        port: Transmission Control Protocol (TCP) port to bind (``0`` picks an ephemeral free port).
        cameras: Zero-argument callable returning the active camera metadata entries.
        captures_dir: Optional directory holding captured PNG files served under ``/captures``.
        camera_info: Optional callable turning a camera entry into a JavaScript Object Notation (JSON)
            dictionary for ``GET /info``.
        dual_stack: When true and ``host == "0.0.0.0"``, bind dual-stack ``"::"`` (IPv4 and IPv6) when supported.
        extra_routes: Optional mapping of custom ``GET`` paths (starting with ``"/"``) to static JSON dictionaries
            or zero-argument callables returning ``(status, content_type, body)``. Paths colliding with built-in
            routes raise ``ValueError``.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        cameras: Callable[[], Sequence[Any]],
        captures_dir: Path | None = None,
        camera_info: Callable[[Any, str | None], dict[str, Any]] | None = None,
        dual_stack: bool = False,
        extra_routes: Mapping[str, _RouteHandler | dict[str, Any]] | None = None,
    ) -> None:
        self._extra_routes = _validate_extra_routes(extra_routes)
        self._cameras, self._captures_dir, self._camera_info = cameras, captures_dir, camera_info
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if owner._closed:
                    self.close_connection = True
                    return
                local_host: str | None = None
                with contextlib.suppress(OSError, IndexError):
                    local_host = _normalize_local_host(str(self.request.getsockname()[0]))
                status, ctype, body = owner._dispatch(self.path, local_host=local_host)
                with contextlib.suppress(OSError):
                    self.request.settimeout(owner._server.write_timeout)
                try:
                    code = int(status)
                    self.send_response(code)
                    self.send_header("Content-Type", ctype)
                    if code not in _NO_BODY_STATUSES:
                        self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    if code not in _NO_BODY_STATUSES and body:
                        self.wfile.write(body)
                finally:
                    with contextlib.suppress(OSError):
                        self.request.settimeout(owner._server.request_timeout)

        self._server = self._bind_server(host, port, _Handler, dual_stack=dual_stack)
        self.port: int = int(self._server.server_address[1])
        self._thread: threading.Thread | None = None
        self._closed = False

    @staticmethod
    def _bind_server(
        host: str, port: int, handler_cls: type[BaseHTTPRequestHandler], *, dual_stack: bool
    ) -> _CompanionHTTPServer:
        if ":" in host:
            return _CompanionHTTPServer((host, port), handler_cls, family=socket.AF_INET6)
        if dual_stack and host == "0.0.0.0" and socket.has_ipv6:
            try:
                return _CompanionHTTPServer(("::", port), handler_cls, family=socket.AF_INET6, require_dual_stack=True)
            except OSError as exc:
                if exc.errno not in _IPV6_UNSUPPORTED:
                    raise
        return _CompanionHTTPServer((host, port), handler_cls, family=socket.AF_INET)

    def _dispatch(self, target: str, *, local_host: str | None = None) -> tuple[int | HTTPStatus, str, bytes]:
        try:
            raw_path = urllib.parse.urlsplit(target).path
        except ValueError:
            return HTTPStatus.BAD_REQUEST, _PLAIN, b"invalid path"
        if _has_unsafe_path_tokens(raw_path):
            return HTTPStatus.BAD_REQUEST, _PLAIN, b"invalid path"
        if raw_path == "/camera_definition.xml":
            cams = list(self._cameras())
            return HTTPStatus.OK, _XML, camera_definition_xml(model=cams[0].mount if cams else "companion")
        if (match := _CAMERA_DEF_PATH.fullmatch(raw_path)) is not None:
            cam = next((c for c in self._cameras() if c.component == int(match.group(1))), None)
            return (HTTPStatus.OK, _XML, camera_definition_xml(model=cam.mount)) if cam else (HTTPStatus.NOT_FOUND, _PLAIN, b"not found")  # fmt: skip
        if raw_path == "/captures":
            return HTTPStatus.OK, _JSON, json.dumps({"captures": self._list_captures()}).encode("utf-8")
        if raw_path.startswith("/captures/"):
            return self._read_capture(raw_path[len("/captures/") :])
        if raw_path == "/info":
            entries = [
                self._camera_info(c, local_host)
                if self._camera_info
                else {"component": c.component, "mount": c.mount, "width": c.width, "height": c.height}
                for c in self._cameras()
            ]
            body = {"cameras": entries, "endpoints": {"definition": "/camera_definition.xml", "captures": "/captures", "info": "/info"}}  # fmt: skip
            return HTTPStatus.OK, _JSON, json.dumps(body).encode("utf-8")
        if (extra := self._extra_routes.get(raw_path)) is not None:
            if isinstance(extra, bytes):
                return HTTPStatus.OK, _JSON, extra
            try:
                status, ctype, payload = extra()
                if isinstance(status, bool) or not isinstance(status, int) or not 200 <= status <= 599:
                    raise ValueError(f"invalid status {status!r}")
                if not isinstance(ctype, str) or _MEDIA_TYPE.fullmatch(ctype) is None:
                    raise ValueError(f"invalid media type {ctype!r}")
                ctype.encode("latin-1")
                if not isinstance(payload, (bytes, bytearray, memoryview)):
                    raise TypeError("body must be bytes")
                body = bytes(payload)
                if status in _NO_BODY_STATUSES and body:
                    raise ValueError(f"status {status} forbids a response body")
                return status, ctype, body
            except Exception:
                logger.warning("companion: extra HTTP route %r raised an error", raw_path, exc_info=True)
                return HTTPStatus.INTERNAL_SERVER_ERROR, _PLAIN, b"internal server error"
        return HTTPStatus.NOT_FOUND, _PLAIN, b"not found"

    def _list_captures(self) -> list[str]:
        if (dir_fd := _open_captures_dir(self._captures_dir)) is None:
            return []
        try:
            files: list[str] = []
            for name in sorted(os.listdir(dir_fd)):
                if not _SAFE_CAPTURE_NAME.fullmatch(name):
                    continue
                try:
                    if stat.S_ISREG(os.lstat(name, dir_fd=dir_fd).st_mode):
                        files.append(name)
                except OSError:
                    continue
            return files
        except OSError:
            return []
        finally:
            os.close(dir_fd)

    def _read_capture(self, raw_name: str) -> tuple[HTTPStatus, str, bytes]:
        decoded = urllib.parse.unquote(raw_name)
        if "/" in raw_name or "/" in decoded or not _SAFE_CAPTURE_NAME.fullmatch(decoded):
            return HTTPStatus.BAD_REQUEST, _PLAIN, b"invalid capture filename"
        if (dir_fd := _open_captures_dir(self._captures_dir)) is None:
            return HTTPStatus.NOT_FOUND, _PLAIN, b"not found"
        try:
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(decoded, flags, dir_fd=dir_fd)
            except OSError:
                return HTTPStatus.NOT_FOUND, _PLAIN, b"not found"
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    return HTTPStatus.NOT_FOUND, _PLAIN, b"not found"
                with os.fdopen(fd, "rb", closefd=False) as fh:
                    return HTTPStatus.OK, "image/png", fh.read()
            finally:
                os.close(fd)
        finally:
            os.close(dir_fd)

    def start(self) -> None:
        """Start serving HTTP requests on a background daemon thread. Idempotent."""
        if self._thread is None and not self._closed:
            thread = threading.Thread(target=self._server.serve_forever, name="companion-http", daemon=True)
            thread.start()
            self._thread = thread

    def alive(self) -> bool:
        """Return whether the background HTTP server thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """Shut down the HTTP server, close active clients and listening socket, and join threads. Idempotent."""
        if self._closed:
            return
        self._closed, thread, self._thread = True, self._thread, None
        try:
            self._server.close_active_connections()
            if thread is not None:
                self._server.shutdown()
                thread.join(timeout=5.0)
            self._server.close_active_connections()
        finally:
            self._server.server_close()


__all__ = [
    "CAMERA_PARAMS", "MAX_MODEL_NAME_BYTES", "PARAM_BY_NAME", "PARAM_INDEX", "PARAM_TYPE_REAL32", "PARAM_TYPE_UINT8",
    "PARAM_VALUE_BYTES", "CameraHttpServer", "CameraParamSpec", "camera_definition_xml", "camera_model_name",
    "default_camera_params", "pack_param_value", "unpack_param_value", "validate_param_value",
]  # fmt: skip
