"""Camera parameter metadata, Extensible Markup Language (XML) definitions, and Hypertext Transfer Protocol (HTTP) server.

Provides the typed MAVLink ``PARAM_EXT`` camera settings table, MAVLink Camera Definition XML generation, and a
lightweight standard-library HTTP server exposing camera definitions, companion metadata, and captured Portable
Network Graphics (PNG) still images.
"""

from __future__ import annotations

import json
import math
import re
import struct
import threading
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PARAM_TYPE_UINT8, PARAM_TYPE_REAL32, PARAM_VALUE_BYTES = 1, 9, 128
_PARAM_FMTS = {PARAM_TYPE_UINT8: "<B", PARAM_TYPE_REAL32: "<f"}
_SAFE_CAPTURE_NAME = re.compile(r"^[A-Za-z0-9_~:-][A-Za-z0-9_.~:-]*\.png$")
_CAMERA_DEF_PATH = re.compile(r"^/cameras/([0-9]+)/definition\.xml$")
_PLAIN, _XML, _JSON = "text/plain; charset=utf-8", "application/xml; charset=utf-8", "application/json"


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


def camera_definition_xml(model: str = "companion", vendor: str = "nexus") -> bytes:
    """Return a MAVLink Camera Definition XML document describing :data:`CAMERA_PARAMS`."""
    root = ET.Element("mavlinkcamera")
    defn = ET.SubElement(root, "definition", version="1")
    ET.SubElement(defn, "model").text = model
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


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class CameraHttpServer:
    """Lightweight read-only HTTP server for camera XML definitions, companion info, and PNG captures.

    Args:
        host: Interface address to bind, such as ``"0.0.0.0"`` or ``"127.0.0.1"``.
        port: Transmission Control Protocol (TCP) port to bind (``0`` picks an ephemeral free port).
        cameras: Zero-argument callable returning the active camera metadata entries.
        captures_dir: Optional directory holding captured PNG files served under ``/captures``.
        camera_info: Optional callable turning a camera entry into a JavaScript Object Notation (JSON)
            dictionary for ``GET /info``.
    """

    def __init__(
        self, host: str, port: int, *, cameras: Callable[[], Sequence[Any]],
        captures_dir: Path | None = None, camera_info: Callable[[Any], dict[str, Any]] | None = None,
    ) -> None:  # fmt: skip
        self._cameras, self._captures_dir, self._camera_info = cameras, captures_dir, camera_info
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                status, ctype, body = owner._dispatch(self.path)
                self.send_response(int(status))
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = _ReuseThreadingHTTPServer((host, port), _Handler)
        self.port, self._thread, self._closed = int(self._server.server_address[1]), None, False

    def _dispatch(self, target: str) -> tuple[HTTPStatus, str, bytes]:
        raw_path = urllib.parse.urlsplit(target).path
        if _has_unsafe_path_tokens(raw_path):
            return HTTPStatus.BAD_REQUEST, _PLAIN, b"invalid path"
        if raw_path == "/camera_definition.xml":
            cams = list(self._cameras())
            return HTTPStatus.OK, _XML, camera_definition_xml(model=cams[0].mount if cams else "companion")
        if (match := _CAMERA_DEF_PATH.fullmatch(raw_path)) is not None:
            cam = next((c for c in self._cameras() if c.component == int(match.group(1))), None)
            return (HTTPStatus.OK, _XML, camera_definition_xml(model=cam.mount)) if cam else (HTTPStatus.NOT_FOUND, _PLAIN, b"not found")  # fmt: skip
        if raw_path == "/captures":
            files = (
                sorted(e.name for e in self._captures_dir.iterdir() if _SAFE_CAPTURE_NAME.fullmatch(e.name) and not e.is_symlink() and e.is_file())
                if self._captures_dir and self._captures_dir.is_dir() else []
            )  # fmt: skip
            return HTTPStatus.OK, _JSON, json.dumps({"captures": files}).encode("utf-8")
        if raw_path.startswith("/captures/"):
            return self._read_capture(raw_path[len("/captures/") :])
        if raw_path == "/info":
            entries = [
                self._camera_info(c) if self._camera_info else {"component": c.component, "mount": c.mount, "width": c.width, "height": c.height}
                for c in self._cameras()
            ]  # fmt: skip
            body = {"cameras": entries, "endpoints": {"definition": "/camera_definition.xml", "captures": "/captures", "info": "/info"}}  # fmt: skip
            return HTTPStatus.OK, _JSON, json.dumps(body).encode("utf-8")
        return HTTPStatus.NOT_FOUND, _PLAIN, b"not found"

    def _read_capture(self, raw_name: str) -> tuple[HTTPStatus, str, bytes]:
        decoded = urllib.parse.unquote(raw_name)
        if "/" in raw_name or "/" in decoded or not _SAFE_CAPTURE_NAME.fullmatch(decoded):
            return HTTPStatus.BAD_REQUEST, _PLAIN, b"invalid capture filename"
        if self._captures_dir and self._captures_dir.is_dir():
            candidate = self._captures_dir / decoded
            try:
                resolved = candidate.resolve(strict=True)
                if not candidate.is_symlink() and resolved.parent == self._captures_dir.resolve() and resolved.is_file():
                    return HTTPStatus.OK, "image/png", resolved.read_bytes()
            except OSError:
                pass
        return HTTPStatus.NOT_FOUND, _PLAIN, b"not found"

    def start(self) -> None:
        """Start serving HTTP requests on a background daemon thread. Idempotent."""
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._server.serve_forever, name="companion-http", daemon=True)
            self._thread.start()

    def alive(self) -> bool:
        """Return whether the background HTTP server thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """Shut down the HTTP server, close its socket, and join its thread. Idempotent."""
        if self._closed:
            return
        self._closed, thread, self._thread = True, self._thread, None
        try:
            if thread is not None:
                self._server.shutdown()
                thread.join(timeout=5.0)
        finally:
            self._server.server_close()


__all__ = [
    "CAMERA_PARAMS", "PARAM_BY_NAME", "PARAM_INDEX", "PARAM_TYPE_REAL32", "PARAM_TYPE_UINT8", "PARAM_VALUE_BYTES",
    "CameraHttpServer", "CameraParamSpec", "camera_definition_xml", "default_camera_params",
    "pack_param_value", "unpack_param_value", "validate_param_value",
]  # fmt: skip
