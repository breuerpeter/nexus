"""The companion peer's camera service: Real Time Streaming Protocol (RTSP) streams and MAVLink camera protocol.

The runner starts ``mediamtx`` as the RTSP server and passes each wired camera's frames to an :class:`Encoder`,
an ``ffmpeg`` subprocess that encodes with ``h264_nvenc``, ``h264_videotoolbox``, or ``libx264`` and publishes to
``mediamtx`` over loopback. The :class:`Advertiser` joins the MAVLink router as a User Datagram Protocol (UDP)
endpoint on loopback. It emits camera heartbeats under the autopilot's system id, records observed MAVLink frames
to a ``.tlog`` file when configured, answers camera discovery, settings, storage, capture-status, and
video-stream requests, and captures still images on ``MAV_CMD_IMAGE_START_CAPTURE``. Each advertised Uniform
Resource Identifier (URI) names the host address a ground station connected to, see :func:`uri_host`.
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.core.locks import bind_unclaimed_udp

from .http_server import (
    CAMERA_PARAMS,
    PARAM_BY_NAME,
    PARAM_INDEX,
    PARAM_VALUE_BYTES,
    camera_model_name,
    default_camera_params,
    pack_param_value,
    validate_param_value,
)
from .media import TlogWriter, write_png

try:
    from pymavlink.dialects.v20 import common as mavlink
except ImportError as exc:
    raise MissingExtraError("Companion peer requires the companion extra; install nexus-uav[companion]") from exc

COMPONENT = mavlink.MAV_COMP_ID_CAMERA
"""Component id of the first wired camera (100); each later camera takes the next id."""
KEYFRAME_INTERVAL = 24
"""Frames between keyframes, roughly one second at 24 Hz."""
HEARTBEAT_PERIOD = 1.0
"""Seconds between camera heartbeats on MAVLink (1 Hz)."""
CODECS = ("h264_nvenc", "h264_videotoolbox", "libx264")
"""Supported H.264 encoder codecs: hardware NVENC, Apple VideoToolbox, or CPU ``libx264``."""
ENCODER_ENV = "NEXUS_COMPANION_ENCODER"
"""Environment variable overriding the selected H.264 encoder codec."""
HOST_ENV = "NEXUS_COMPANION_HOST"
"""Environment variable pinning the host address advertised in RTSP stream URIs."""
CLOCK_ENV = "NEXUS_COMPANION_CLOCK"
"""Environment variable enabling or disabling the wall-clock overlay on streamed and captured frames."""
MAX_RTSP_PATH_BYTES = 80
"""Maximum safe RTSP path length before falling back to a bounded deterministic slug."""
MAX_MAVLINK_URI_BYTES = 160
"""Maximum length of ``VIDEO_STREAM_INFORMATION.uri`` in MAVLink v2."""
MAX_CAM_DEFINITION_URI_BYTES = 140
"""Maximum length of ``CAMERA_INFORMATION.cam_definition_uri`` in MAVLink v2."""
MAX_CAPTURE_URL_BYTES = 205
"""Maximum length of ``CAMERA_IMAGE_CAPTURED.file_url`` in MAVLink v2."""
MAX_CAPTURES = 100
"""Default cap on still images written per camera during one run."""
MAX_PENDING_CAPTURES = 4
"""Maximum queued still captures buffered for the background encoder thread."""

_ENCODER_CACHE: dict[tuple[str, str], bool] = {}
_PASSTHROUGH_CACHE: dict[str, tuple[str, str]] = {}
_SAFE_RTSP_PATH = re.compile(r"^[A-Za-z0-9_.~:-]+$")

# Supported camera protocol requests mapped to the MAVLink message id they ask for.
_INFORMATION = {
    mavlink.MAVLINK_MSG_ID_CAMERA_INFORMATION,
    mavlink.MAVLINK_MSG_ID_CAMERA_SETTINGS,
    mavlink.MAVLINK_MSG_ID_STORAGE_INFORMATION,
    mavlink.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS,
    mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
    mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS,
}
_LEGACY = {
    mavlink.MAV_CMD_REQUEST_CAMERA_INFORMATION: mavlink.MAVLINK_MSG_ID_CAMERA_INFORMATION,
    mavlink.MAV_CMD_REQUEST_CAMERA_SETTINGS: mavlink.MAVLINK_MSG_ID_CAMERA_SETTINGS,
    mavlink.MAV_CMD_REQUEST_STORAGE_INFORMATION: mavlink.MAVLINK_MSG_ID_STORAGE_INFORMATION,
    mavlink.MAV_CMD_REQUEST_CAMERA_CAPTURE_STATUS: mavlink.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS,
    mavlink.MAV_CMD_REQUEST_VIDEO_STREAM_INFORMATION: mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
    mavlink.MAV_CMD_REQUEST_VIDEO_STREAM_STATUS: mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS,
}
_STREAM_MESSAGES = {
    mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
    mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS,
}
_ESTABLISHED = "01"  # Transmission Control Protocol (TCP) ESTABLISHED state in /proc/net/tcp


def end_process(process: subprocess.Popen[Any], timeout: float = 5.0) -> None:
    """Stop ``process``, falling back to a forced stop after ``timeout`` seconds; no-op once exited."""
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        pass
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        process.wait()


def mediamtx_config(port: int) -> str:
    """Return ``mediamtx`` settings: TCP RTSP on ``port``, loopback-only publish, read anywhere.

    Every other protocol server stays off so ``mediamtx`` claims only ``port``.
    """
    return f"""logLevel: info
rtspTransports: [tcp]
rtspAddress: :{port}
rtmp: no
hls: no
webrtc: no
srt: no
authInternalUsers:
  - user: any
    pass:
    ips: []
    permissions:
      - action: read
  - user: any
    pass:
    ips: ['127.0.0.1', '::1']
    permissions:
      - action: publish
paths:
  all_others:
"""


def encoded_dimensions(width: int, height: int) -> tuple[int, int]:
    """Return even H.264 ``yuv420p`` dimensions matching ``width`` and ``height``, rounding odd axes up by 1."""
    return width + (width % 2), height + (height % 2)


def rtsp_path(mount: str) -> str:
    """Return a bounded, MediaMTX-safe RTSP path segment for ``mount``.

    Mounts matching ``[A-Za-z0-9_.~:-]+`` (other than ``"."`` and ``".."``) up to :data:`MAX_RTSP_PATH_BYTES` bytes
    stay unchanged; Unicode, spaces, slashes, ``"."``, ``".."``, and longer mounts hash deterministically to
    ``cam-<sha256[:16]>``.
    """
    if len(mount) <= MAX_RTSP_PATH_BYTES and mount not in (".", "..") and _SAFE_RTSP_PATH.fullmatch(mount):
        return mount
    digest = hashlib.sha256(mount.encode("utf-8")).hexdigest()[:16]
    return f"cam-{digest}"


def _utf8_trunc(text: str, limit: int = 32) -> bytes:
    """Encode ``text`` as UTF-8 truncated to at most ``limit`` bytes on a valid character boundary."""
    return text.encode("utf-8")[:limit].decode("utf-8", errors="ignore").encode("utf-8")


def _codec_args(codec: str) -> list[str]:
    """Return the H.264 encoder flag group for ``codec``."""
    if codec == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-profile:v", "baseline"]
    if codec == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-realtime", "1", "-profile:v", "baseline"]
    if codec == "libx264":
        return ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-profile:v", "baseline"]
    raise ValueError(f"unsupported encoder codec {codec!r}; expected one of {CODECS}")


def _passthrough_args(ffmpeg: str | None = None) -> tuple[str, str]:
    """Return the passthrough sync flag pair supported by ``ffmpeg`` (cached per binary).

    FFmpeg 5.1 introduced ``-fps_mode passthrough`` to replace ``-vsync passthrough``. Older builds such as
    Ubuntu 22.04's FFmpeg 4.4 reject ``-fps_mode``, so probe ``-fps_mode`` once per binary and fall back to
    ``-vsync passthrough`` when ``-fps_mode`` fails.
    """
    binary = ffmpeg if ffmpeg is not None else shutil.which("ffmpeg")
    if binary is None:
        return ("-fps_mode", "passthrough")
    if binary in _PASSTHROUGH_CACHE:
        return _PASSTHROUGH_CACHE[binary]
    probe_cmd = [
        binary, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16",
        "-i", "pipe:0", "-fps_mode", "passthrough", "-f", "null", "-",
    ]  # fmt: skip
    try:
        probe = subprocess.run(
            probe_cmd,
            input=bytes(16 * 16 * 3),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ("-fps_mode", "passthrough")
    args = ("-fps_mode", "passthrough") if probe.returncode == 0 else ("-vsync", "passthrough")
    _PASSTHROUGH_CACHE[binary] = args
    return args


def _encoder_available(codec: str) -> bool:
    """Return whether ``ffmpeg`` on ``PATH`` can encode a raw ``rgb24`` frame with ``codec`` (cached per binary)."""
    if codec not in CODECS:
        return False
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    key = (ffmpeg, codec)
    if key in _ENCODER_CACHE:
        return _ENCODER_CACHE[key]
    probe_cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64",
        "-framerate", "1000", "-use_wallclock_as_timestamps", "1",
        "-i", "pipe:0", *_passthrough_args(ffmpeg), "-enc_time_base", "1:1000",
        *_codec_args(codec),
        "-pix_fmt", "yuv420p", "-f", "null", "-",
    ]  # fmt: skip
    try:
        probe = subprocess.run(
            probe_cmd,
            input=bytes(64 * 64 * 3),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        ok = probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _ENCODER_CACHE[key] = ok
    return ok


def select_codec(device: str | None = None, *, preferred: str | None = None) -> str:
    """Choose the H.264 encoder codec for companion camera streams.

    Honors ``preferred`` or :data:`ENCODER_ENV` first. On macOS, probes ``h264_videotoolbox`` (the built-in
    hardware media engine) once per ``ffmpeg`` binary and falls back to ``libx264``. Elsewhere, uses ``libx264``
    on ``"cpu"`` runs and probes ``h264_nvenc`` on GPU runs with ``libx264`` fallback.

    Raises:
        ValueError: ``preferred`` or :data:`ENCODER_ENV` names an unsupported codec.
    """
    chosen = preferred if preferred is not None else ((os.environ.get(ENCODER_ENV) or "").strip() or None)
    if chosen is not None:
        if chosen not in CODECS:
            raise ValueError(f"unsupported encoder codec {chosen!r}; expected one of {CODECS}")
        return chosen
    if sys.platform == "darwin":
        return "h264_videotoolbox" if _encoder_available("h264_videotoolbox") else "libx264"
    if device == "cpu":
        return "libx264"
    return "h264_nvenc" if _encoder_available("h264_nvenc") else "libx264"


def _rtsp_stream_ready(port: int, mount: str, *, timeout: float = 0.5) -> bool:
    """Return whether ``mediamtx`` on loopback ``port`` answers ``200`` to ``DESCRIBE`` for ``mount``."""
    request = f"DESCRIBE rtsp://127.0.0.1:{port}/{rtsp_path(mount)} RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode("ascii")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(request)
            lines = sock.recv(256).decode("ascii", errors="replace").splitlines()
            return bool(lines) and lines[0].startswith("RTSP/1.0 200")
    except OSError:
        return False


def encoder_command(width: int, height: int, destination: str, *, codec: str = "h264_nvenc") -> list[str]:
    """Return the ``ffmpeg`` command line for low-latency H.264 RTSP streaming.

    Reads raw ``rgb24`` frames of ``width`` by ``height`` from standard input with a 1 kHz input time base so
    wall-clock timestamps preserve 30 Hz and higher rates without 25 Hz quantization. Pads odd dimensions by one
    pixel for ``yuv420p`` compatibility. Encodes with ``codec`` (``h264_nvenc``, ``h264_videotoolbox``, or
    ``libx264``) using baseline profile, 6 megabits per second, and no B-frames, publishing to ``destination`` over
    TCP RTSP.
    """
    codec_args = _codec_args(codec)
    enc_w, enc_h = encoded_dimensions(width, height)
    pad_args = ["-vf", f"pad={enc_w}:{enc_h}:0:0"] if (enc_w, enc_h) != (width, height) else []
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-framerate", "1000", "-use_wallclock_as_timestamps", "1",
        "-i", "pipe:0", *_passthrough_args(), "-enc_time_base", "1:1000",
        *pad_args,
        *codec_args,
        "-pix_fmt", "yuv420p", "-b:v", "6M", "-bf", "0", "-g", str(KEYFRAME_INTERVAL),
        "-f", "rtsp", "-rtsp_transport", "tcp", destination,
    ]  # fmt: skip


def _snapshot(pixels: np.ndarray, *, copy: bool = True) -> np.ndarray:
    """Return a contiguous read-only ``uint8`` frame; copies by default to isolate backing-buffer mutations."""
    if not copy and pixels.dtype == np.uint8 and pixels.flags.c_contiguous:
        return pixels
    snapshot = np.array(pixels, dtype=np.uint8, copy=True, order="C")
    snapshot.setflags(write=False)
    return snapshot


class Encoder:
    """One camera's ``ffmpeg`` subprocess fed from a newest-wins slot on a worker thread.

    A slow encoder drops older queued frames instead of blocking the simulation tick.

    Args:
        argv: Command line for ``ffmpeg``, from :func:`encoder_command`.
        log_path: File that captures encoder output.
    """

    def __init__(self, argv: list[str], log_path: Path) -> None:
        self.log_path = log_path
        self._log = open(log_path, "wb")
        try:
            self._process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=self._log, stderr=subprocess.STDOUT)
        except BaseException:
            self._log.close()
            raise
        self._slot: np.ndarray | None = None
        self._closed = False
        self._ready = threading.Condition()
        self._thread = threading.Thread(target=self._feed, name="companion-encoder", daemon=True)
        self._thread.start()

    def put(self, pixels: np.ndarray, *, copy: bool = True) -> None:
        """Snapshot and queue ``pixels`` for encoding, replacing any frame not yet written to ``ffmpeg``.

        Set ``copy=False`` only when the caller already owns an isolated contiguous ``uint8`` buffer.

        Raises:
            RuntimeError: ``ffmpeg`` exited; the message names its log path.
        """
        if self._process.poll() is not None:
            raise RuntimeError(f"ffmpeg exited with code {self._process.returncode}; see {self.log_path}")
        snapshot = _snapshot(pixels, copy=copy)
        with self._ready:
            self._slot = snapshot
            self._ready.notify()

    def _feed(self) -> None:
        while True:
            with self._ready:
                while self._slot is None and not self._closed:
                    self._ready.wait()
                if self._closed:
                    return
                pixels, self._slot = self._slot, None
            try:
                assert self._process.stdin is not None
                self._process.stdin.write(np.ascontiguousarray(pixels, dtype=np.uint8).data)
                self._process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                return  # ffmpeg exited, which the next put reports

    def alive(self) -> bool:
        """Return whether the ``ffmpeg`` subprocess is still running."""
        return self._process.poll() is None

    def close(self) -> None:
        """Stop ``ffmpeg`` and its feeder thread. Idempotent."""
        with self._ready:
            self._closed = True
            self._ready.notify()
        end_process(self._process)
        self._thread.join(timeout=5.0)
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        self._log.close()


@dataclass
class Camera:
    """Metadata for one advertised camera: component id, stream mount, frame dimensions, rate, and state."""

    component: int
    mount: str
    width: int
    height: int
    framerate: float = 0.0
    running: bool = False
    image_count: int = 0
    last_frame: np.ndarray | None = field(default=None, repr=False)
    params: dict[str, int | float] = field(default_factory=default_camera_params, repr=False)
    capture_sequences: dict[tuple[int, int, int], tuple[int, int, int, str]] = field(default_factory=dict, repr=False)
    pending_sequences: set[tuple[int, int, int]] = field(default_factory=set, repr=False)
    in_flight: int = field(default=0, repr=False)
    queued: int = field(default=0, repr=False)


def _best_effort_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


@dataclass(frozen=True)
class _CaptureJob:
    camera: Camera
    msg: Any
    frame: np.ndarray
    boot_ms: int
    utc_us: int
    seq_key: tuple[int, int, int] | None


def _matches_capture_target(camera: Camera, raw_selector: float) -> bool:
    """Return whether ``MAV_CMD_IMAGE_START_CAPTURE`` ``param1`` selects ``camera`` (0=all, 1..6, or comp id)."""
    if not math.isfinite(raw_selector) or not raw_selector.is_integer():
        return False
    sel = int(raw_selector)
    return sel == 0 or (1 <= sel <= 6 and camera.component == COMPONENT + sel - 1) or (sel >= COMPONENT and camera.component == sel)  # fmt: skip


def _validate_advertise_host(host: str | None, rtsp_port: int) -> None:
    """Check that an explicit ``advertise_host`` leaves room within MAVLink's URI byte limit."""
    if host is None:
        return
    bracketed = f"[{host}]" if ":" in host else host
    if len(f"rtsp://{bracketed}:{rtsp_port}/".encode()) >= MAX_MAVLINK_URI_BYTES:
        raise ValueError(
            f"advertise_host {host!r} leaves no room within MAVLink's {MAX_MAVLINK_URI_BYTES}-byte URI limit"
        )


def resolve_advertise_host(advertise_host: str | None, rtsp_port: int) -> str | None:
    """Resolve and check the advertised RTSP host from an explicit value or :data:`HOST_ENV`."""
    raw = advertise_host if advertise_host is not None else (os.environ.get(HOST_ENV) or "")
    host = raw.strip().strip("[]") or None
    _validate_advertise_host(host, rtsp_port)
    return host


def resolve_overlay_clock(overlay_clock: bool) -> bool:
    """Resolve whether to draw the Coordinated Universal Time (UTC) overlay from :data:`CLOCK_ENV` or ``overlay_clock``."""
    if not isinstance(overlay_clock, bool):
        raise ValueError(f"overlay_clock must be a bool, got {overlay_clock!r}")
    raw = os.environ.get(CLOCK_ENV)
    if raw is None or not raw.strip():
        return overlay_clock
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid {CLOCK_ENV}={raw!r}; expected one of 1, 0, true, false, yes, no, on, off")


class Advertiser:
    """MAVLink camera protocol responder bound on a loopback UDP socket dialed by the router.

    Learns the vehicle system id from the autopilot's heartbeat, then emits camera heartbeats, records observed
    MAVLink frames to ``tlog_path`` when given, and answers camera discovery, status, and image capture requests
    for every registered camera.

    Args:
        gcs_port: TCP port (or ports, including any fault proxy) serving ground stations, used to resolve the
            advertised host address.
        rtsp_port: TCP port on which ``mediamtx`` serves camera streams.
        advertise_host: Explicit host address for advertised RTSP URIs, overriding :data:`HOST_ENV` and automatic
            connection inspection on multi-homed hosts.
        stream_ready: Optional predicate ``(rtsp_port, mount) -> bool`` checking whether a stream is ready for
            playback; defaults to probing ``mediamtx`` with RTSP ``DESCRIBE``.
        tlog_path: Optional path for QGroundControl ``.tlog`` MAVLink telemetry recording.
        captures_dir: Optional directory where ``MAV_CMD_IMAGE_START_CAPTURE`` writes still images in
            Portable Network Graphics (PNG) format.
        max_captures: Cap on still images written per camera (default :data:`MAX_CAPTURES`).
        http_port: Optional Hypertext Transfer Protocol (HTTP) server port advertised in
            ``CAMERA_INFORMATION.cam_definition_uri`` and ``CAMERA_IMAGE_CAPTURED.file_url``.
    """

    def __init__(
        self,
        gcs_port: int | Iterable[int],
        rtsp_port: int,
        *,
        advertise_host: str | None = None,
        stream_ready: Callable[[int, str], bool] | None = None,
        tlog_path: Path | None = None,
        captures_dir: Path | None = None,
        max_captures: int = MAX_CAPTURES,
        http_port: int | None = None,
    ) -> None:
        if max_captures < 0:
            raise ValueError(f"max_captures must be non-negative, got {max_captures}")
        ports = [gcs_port] if isinstance(gcs_port, int) else list(gcs_port)
        self.gcs_port = ports[0]
        self._gcs_ports: list[int] = list(dict.fromkeys(ports))
        self._ports_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._capture_cond = threading.Condition(self._capture_lock)
        self._io_lock = threading.RLock()
        self.rtsp_port = rtsp_port
        self.http_port = http_port
        self._advertise_host = resolve_advertise_host(advertise_host, self.rtsp_port)
        self._stream_ready = stream_ready if stream_ready is not None else _rtsp_stream_ready
        self._tlog_path = tlog_path
        self._tlog: TlogWriter | None = None
        self._captures_dir = Path(captures_dir).resolve() if captures_dir is not None else None
        self._max_captures = int(max_captures)
        self.cameras: list[Camera] = []
        self._sock = bind_unclaimed_udp("127.0.0.1")
        self.port: int = self._sock.getsockname()[1]
        """Loopback UDP port the MAVLink router dials."""
        self._router: tuple[str, int] | None = None
        self._system: int | None = None
        self._links: dict[int, mavlink.MAVLink] = {}
        self._parser = mavlink.MAVLink(None)
        # Forwarded frames can belong to dialects beyond `common`; robust parsing returns `BAD_DATA` without raising.
        self._parser.robust_parsing = True
        self._began = time.monotonic()
        self._heard: set[tuple[int, int, int, str]] = set()
        self._stop = threading.Event()
        self._closed = False
        self._capture_queue: deque[_CaptureJob] = deque()
        self._thread = threading.Thread(target=self._serve, name="companion-advertiser", daemon=True)
        self._capture_thread = threading.Thread(target=self._capture_worker, name="companion-capture", daemon=True)

    def start(self) -> None:
        """Open any configured telemetry log and start the MAVLink responder and capture worker threads."""
        if self._tlog_path is not None and self._tlog is None:
            self._tlog = TlogWriter(self._tlog_path)
        self._capture_thread.start()
        self._thread.start()

    def add(self, mount: str, width: int, height: int, component: int | None = None) -> Camera:
        """Register one camera served at ``mount``.

        Assigns ``component`` when given, or the next id after the highest registered camera.
        """
        if component is None:
            component = max((camera.component + 1 for camera in self.cameras), default=COMPONENT)
        camera = Camera(component, mount, width, height)
        self.cameras.append(camera)
        return camera

    def set_frame(self, camera: Camera, pixels: np.ndarray, *, copy: bool = True) -> None:
        """Store an immutable snapshot of ``camera``'s current Red Green Blue (RGB) frame for still captures."""
        snapshot = _snapshot(pixels, copy=copy)
        with self._frame_lock:
            camera.last_frame = snapshot

    def add_gcs_port(self, port: int) -> None:
        """Register an extra ground station TCP port (such as a fault proxy) for remote host address detection."""
        with self._ports_lock:
            if port not in self._gcs_ports:
                self._gcs_ports.append(port)

    def _resolve_host(self, preferred_host: str | None = None) -> str:
        if self._advertise_host is not None:
            return self._advertise_host
        if preferred_host:
            return preferred_host
        with self._ports_lock:
            ports = tuple(self._gcs_ports)
        return uri_host(ports)

    def _bracketed_host(self, preferred_host: str | None = None) -> str:
        host = self._resolve_host(preferred_host)
        return f"[{host}]" if ":" in host else host

    def uri(self, camera: Camera, *, host: str | None = None) -> str:
        """Return the RTSP stream URI for ``camera``.

        Raises:
            ValueError: The final URI exceeds MAVLink's :data:`MAX_MAVLINK_URI_BYTES` field limit.
        """
        result = f"rtsp://{self._bracketed_host(host)}:{self.rtsp_port}/{rtsp_path(camera.mount)}"
        if len(result.encode("utf-8")) > MAX_MAVLINK_URI_BYTES:
            raise ValueError(f"advertised RTSP URI {result!r} exceeds MAVLink's {MAX_MAVLINK_URI_BYTES}-byte limit")
        return result

    def definition_uri(self, camera: Camera | None = None, *, host: str | None = None) -> str:
        """Return the advertised HTTP camera definition URI, or ``""`` when no HTTP port runs."""
        if self.http_port is None:
            return ""
        path = f"/cameras/{camera.component}/definition.xml" if camera is not None else "/camera_definition.xml"
        return f"http://{self._bracketed_host(host)}:{self.http_port}{path}"

    def _capture_url(self, filename: str, *, host: str | None = None) -> bytes:
        if self.http_port is not None:
            raw = f"http://{self._bracketed_host(host)}:{self.http_port}/captures/{filename}".encode()
        else:
            assert self._captures_dir is not None
            raw = (self._captures_dir / filename).resolve().as_uri().encode("utf-8")
        return raw if len(raw) <= MAX_CAPTURE_URL_BYTES else filename.encode("utf-8")[:MAX_CAPTURE_URL_BYTES]

    def alive(self) -> bool:
        """Return whether the responder and capture worker threads are running."""
        return self._thread.is_alive() and self._capture_thread.is_alive()

    def _release_job(self, job: _CaptureJob) -> None:
        with self._capture_lock:
            job.camera.in_flight = max(0, job.camera.in_flight - 1)
            if job.seq_key is not None:
                job.camera.pending_sequences.discard(job.seq_key)

    def stop(self, *, timeout: float = 5.0) -> None:
        """Stop responder and capture threads, drain pending captures, flush telemetry, and close UDP. Idempotent."""
        self._stop.set()
        try:
            if self._thread.is_alive():
                self._thread.join(timeout=timeout)
            with self._capture_cond:
                while self._capture_queue:
                    job = self._capture_queue.popleft()
                    job.camera.queued = max(0, job.camera.queued - 1)
                    job.camera.in_flight = max(0, job.camera.in_flight - 1)
                    if job.seq_key is not None:
                        job.camera.pending_sequences.discard(job.seq_key)
                self._capture_cond.notify_all()
            if self._capture_thread.is_alive():
                self._capture_thread.join(timeout=timeout)
        finally:
            with self._io_lock:
                self._closed = True
                tlog, self._tlog = self._tlog, None
                try:
                    if tlog is not None:
                        tlog.close()
                finally:
                    self._sock.close()

    def write(self, data: bytes) -> None:
        """Send one encoded MAVLink packet back to the router and record it when telemetry logging runs."""
        with self._io_lock:
            if self._closed or self._router is None:
                return
            self._sock.sendto(data, self._router)
            if self._tlog is not None:
                self._tlog.write(data)

    def _link(self, camera: Camera) -> mavlink.MAVLink:
        if camera.component not in self._links:
            assert self._system is not None
            self._links[camera.component] = mavlink.MAVLink(self, srcSystem=self._system, srcComponent=camera.component)
        return self._links[camera.component]

    def _boot_ms(self) -> int:
        return int((time.monotonic() - self._began) * 1000)

    def _disk_usage_mib(self) -> tuple[float, float, float]:
        probe = self._captures_dir or Path.cwd()
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        usage = shutil.disk_usage(probe)
        mib = 1024.0 * 1024.0
        return usage.total / mib, usage.used / mib, usage.free / mib

    def _serve(self) -> None:
        beat = 0.0
        while not self._stop.is_set():
            try:
                if select.select([self._sock], [], [], 0.1)[0]:
                    data, router = self._sock.recvfrom(65536)
                    with self._io_lock:
                        self._router = router
                    for msg in self._parser.parse_buffer(data) or []:
                        if msg.get_type() != "BAD_DATA" and (raw := msg.get_msgbuf()):
                            with self._io_lock:
                                if not self._closed and self._tlog is not None:
                                    self._tlog.write(bytes(raw))
                        self._handle(msg)
            except (OSError, ValueError):
                if self._stop.is_set():
                    return
                raise
            if self._system is not None and time.monotonic() >= beat:
                beat = time.monotonic() + HEARTBEAT_PERIOD
                for camera in list(self.cameras):
                    with self._io_lock:
                        self._link(camera).heartbeat_send(
                            mavlink.MAV_TYPE_CAMERA, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, mavlink.MAV_STATE_ACTIVE
                        )

    def _handle(self, msg: Any) -> None:
        kind = msg.get_type()
        # Only an autopilot heartbeat on component 1 identifies the vehicle system id; ignore ground station nodes.
        if (
            kind == "HEARTBEAT"
            and self._system is None
            and msg.get_srcComponent() == mavlink.MAV_COMP_ID_AUTOPILOT1
            and msg.autopilot != mavlink.MAV_AUTOPILOT_INVALID
            and msg.type != mavlink.MAV_TYPE_GCS
        ):
            self._system = msg.get_srcSystem()
            logger.info(f"companion: cameras speak as components of system {self._system}, the autopilot's")
        if self._system is None or getattr(msg, "target_system", None) not in (0, self._system):
            return
        resolved_host: list[str] = []

        def resolve_host() -> str:
            if not resolved_host:
                resolved_host.append(self._resolve_host())
            return resolved_host[0]

        for camera in list(self.cameras):
            if getattr(msg, "target_component", None) not in (0, camera.component):
                continue
            if kind == "COMMAND_LONG":
                self._answer(camera, msg, resolve_host=resolve_host)
            elif kind in ("PARAM_EXT_REQUEST_LIST", "PARAM_EXT_REQUEST_READ", "PARAM_EXT_SET"):
                self._handle_param_ext(camera, kind, msg)
            elif getattr(msg, "target_component", None) == camera.component:
                self._log(camera, msg, f"{kind}, which it doesn't answer")

    def _send_param_value(self, link: mavlink.MAVLink, camera: Camera, idx: int) -> None:
        spec = CAMERA_PARAMS[idx]
        link.param_ext_value_send(
            spec.name.encode("ascii"), pack_param_value(spec.param_type, camera.params[spec.name]),
            spec.param_type, len(CAMERA_PARAMS), idx,
        )  # fmt: skip

    def _handle_param_ext(self, camera: Camera, kind: str, msg: Any) -> None:
        with self._io_lock:
            link = self._link(camera)
            if kind == "PARAM_EXT_REQUEST_LIST":
                for idx in range(len(CAMERA_PARAMS)):
                    self._send_param_value(link, camera, idx)
                return
            if kind == "PARAM_EXT_REQUEST_READ":
                idx = PARAM_INDEX.get(str(msg.param_id).rstrip("\x00"), -1) if int(msg.param_index) == -1 else int(msg.param_index)  # fmt: skip
                if 0 <= idx < len(CAMERA_PARAMS):
                    self._send_param_value(link, camera, idx)
                return
            name = str(msg.param_id).rstrip("\x00")
            raw_val = bytes(getattr(msg, "_param_value_raw", b"")).ljust(PARAM_VALUE_BYTES, b"\x00")
            if (spec := PARAM_BY_NAME.get(name)) is None:
                if msg.target_component == camera.component:
                    link.param_ext_ack_send(name.encode("ascii", errors="ignore")[:16], raw_val, int(msg.param_type), mavlink.PARAM_ACK_FAILED)  # fmt: skip
                return
            if (validated := validate_param_value(spec, int(msg.param_type), raw_val)) is None:
                val, result = camera.params[spec.name], mavlink.PARAM_ACK_VALUE_UNSUPPORTED
            else:
                camera.params[spec.name], val, result = validated, validated, mavlink.PARAM_ACK_ACCEPTED
            link.param_ext_ack_send(spec.name.encode("ascii"), pack_param_value(spec.param_type, val), spec.param_type, result)  # fmt: skip

    def _reject(self, camera: Camera, msg: Any, result: int, reason: str) -> None:
        if msg.target_component == camera.component:  # another component owns broadcasts
            self._ack(camera, msg, result)
            self._log(camera, msg, reason)

    def _send_camera_information(self, link: mavlink.MAVLink, camera: Camera, *, host: str | None = None) -> None:
        caps = mavlink.CAMERA_CAP_FLAGS_HAS_VIDEO_STREAM | mavlink.CAMERA_CAP_FLAGS_CAPTURE_IMAGE
        def_uri = self.definition_uri(camera, host=host).encode("utf-8")
        if len(def_uri) > MAX_CAM_DEFINITION_URI_BYTES:
            def_uri = b""
        link.camera_information_send(
            self._boot_ms(), list(b"nexus".ljust(32, b"\0")),
            list(camera_model_name(camera.mount).encode("utf-8").ljust(32, b"\0")),
            0, 0.0, 0.0, 0.0, camera.width, camera.height, 0, caps, 1 if def_uri else 0, def_uri,
        )  # fmt: skip

    def _answer(self, camera: Camera, msg: Any, *, resolve_host: Callable[[], str] | None = None) -> None:
        if msg.command == mavlink.MAV_CMD_IMAGE_START_CAPTURE:
            self._capture_image(camera, msg, resolve_host=resolve_host)
            return
        if msg.command == mavlink.MAV_CMD_REQUEST_MESSAGE:
            # Message ids are whole numbers; ignore NaN, infinity, and fractional values.
            wanted = int(msg.param1) if float(msg.param1).is_integer() else None
        else:
            wanted = _LEGACY.get(msg.command)
        asked_entry = mavlink.enums["MAV_CMD"].get(msg.command)
        asked = f"{asked_entry.name if asked_entry else msg.command}" + (
            f" for {mavlink.mavlink_map[wanted].msgname}" if wanted in mavlink.mavlink_map else ""
        )
        if wanted not in _INFORMATION:
            self._reject(camera, msg, mavlink.MAV_RESULT_UNSUPPORTED, f"{asked}, refused as unsupported")
            return
        if wanted in _STREAM_MESSAGES or wanted == mavlink.MAVLINK_MSG_ID_STORAGE_INFORMATION:
            raw_id = msg.param2 if msg.command == mavlink.MAV_CMD_REQUEST_MESSAGE else msg.param1
            slot_id = int(raw_id) if float(raw_id).is_integer() else None
            if slot_id not in (0, 1):
                kind = "stream" if wanted in _STREAM_MESSAGES else "storage"
                self._reject(camera, msg, mavlink.MAV_RESULT_DENIED, f"{asked}, denied (invalid {kind} id)")
                return
        disk_usage: tuple[float, float, float] | None = None
        if wanted in (mavlink.MAVLINK_MSG_ID_STORAGE_INFORMATION, mavlink.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS):
            try:
                disk_usage = self._disk_usage_mib()
            except OSError as exc:
                logger.warning(f"companion: camera {camera.mount} storage probe failed: {exc}")
                self._reject(camera, msg, mavlink.MAV_RESULT_FAILED, f"{asked}, failed (storage probe)")
                return
        host_fn = resolve_host if resolve_host is not None else self._resolve_host
        stream_uri: str | None = None
        if wanted == mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION:
            try:
                stream_uri = self.uri(camera, host=host_fn())
            except ValueError as exc:
                self._reject(camera, msg, mavlink.MAV_RESULT_DENIED, f"{asked}, denied ({exc})")
                return
        info_host: str | None = None
        if wanted == mavlink.MAVLINK_MSG_ID_CAMERA_INFORMATION and self.http_port is not None:
            info_host = host_fn()
        with self._io_lock:
            self._ack(camera, msg, mavlink.MAV_RESULT_ACCEPTED)
            self._log(camera, msg, f"{asked}, answered" + (f" with {stream_uri}" if stream_uri is not None else ""))
            link = self._link(camera)
            if wanted == mavlink.MAVLINK_MSG_ID_CAMERA_INFORMATION:
                self._send_camera_information(link, camera, host=info_host)
            elif wanted == mavlink.MAVLINK_MSG_ID_CAMERA_SETTINGS:
                mode_id = int(camera.params.get("CAM_MODE", mavlink.CAMERA_MODE_IMAGE))
                link.camera_settings_send(self._boot_ms(), mode_id, 0.0, 0.0)
            elif wanted == mavlink.MAVLINK_MSG_ID_STORAGE_INFORMATION:
                assert disk_usage is not None
                total_mib, used_mib, avail_mib = disk_usage
                link.storage_information_send(
                    self._boot_ms(), 1, 1, mavlink.STORAGE_STATUS_READY,
                    total_mib, used_mib, avail_mib, 0.0, 0.0, mavlink.STORAGE_TYPE_UNKNOWN, b"companion",
                )  # fmt: skip
            elif wanted == mavlink.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS:
                assert disk_usage is not None
                _, _, avail_mib = disk_usage
                with self._capture_lock:
                    image_count = camera.image_count
                    image_status = 1 if camera.in_flight > 0 else 0
                link.camera_capture_status_send(self._boot_ms(), image_status, 0, 0.0, 0, avail_mib, image_count)
            else:
                camera.running = bool(self._stream_ready(self.rtsp_port, camera.mount))
                flags = mavlink.VIDEO_STREAM_STATUS_FLAGS_RUNNING if camera.running else 0
                if wanted == mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS:
                    link.video_stream_status_send(1, flags, camera.framerate, camera.width, camera.height, 0, 0, 0)
                else:
                    assert stream_uri is not None
                    link.video_stream_information_send(
                        1, 1, mavlink.VIDEO_STREAM_TYPE_RTSP, flags, camera.framerate, camera.width, camera.height,
                        0, 0, 0, _utf8_trunc(camera.mount, 32), stream_uri.encode(), mavlink.VIDEO_STREAM_ENCODING_H264,
                    )  # fmt: skip

    def _capture_image(self, camera: Camera, msg: Any, *, resolve_host: Callable[[], str] | None = None) -> None:
        """Check and queue a still capture onto the bounded background PNG encoder worker."""
        if self._stop.is_set():
            return
        if not _matches_capture_target(camera, float(msg.param1)):
            self._reject(camera, msg, mavlink.MAV_RESULT_DENIED, "MAV_CMD_IMAGE_START_CAPTURE, denied (camera id)")
            return
        if self._captures_dir is None:
            self._reject(camera, msg, mavlink.MAV_RESULT_DENIED, "MAV_CMD_IMAGE_START_CAPTURE, denied (no directory)")
            return
        if float(msg.param2) != 0.0 or float(msg.param3) != 1.0:
            self._reject(camera, msg, mavlink.MAV_RESULT_UNSUPPORTED, "MAV_CMD_IMAGE_START_CAPTURE, refused (only single-shot capture supported)")  # fmt: skip
            return
        raw_seq = float(msg.param4)
        seq = int(raw_seq) if math.isfinite(raw_seq) and raw_seq.is_integer() and raw_seq > 0 else 0
        seq_key = (msg.get_srcSystem(), msg.get_srcComponent(), seq) if seq > 0 else None
        cached: tuple[int, int, int, str] | None = None
        in_flight_dup = False
        temp_reason: str | None = None
        rejection: tuple[int, str] | None = None
        with self._capture_cond:
            if seq_key is not None and seq_key in camera.capture_sequences:
                cached = camera.capture_sequences[seq_key]
            elif seq_key is not None and seq_key in camera.pending_sequences:
                in_flight_dup = True
            elif camera.image_count >= self._max_captures:
                rejection = (mavlink.MAV_RESULT_DENIED, "MAV_CMD_IMAGE_START_CAPTURE, denied (capture limit reached)")
            else:
                with self._frame_lock:
                    frame = camera.last_frame
                if frame is None:
                    rejection = (mavlink.MAV_RESULT_TEMPORARILY_REJECTED, "MAV_CMD_IMAGE_START_CAPTURE, rejected (no frame)")  # fmt: skip
                elif camera.queued >= MAX_PENDING_CAPTURES:
                    temp_reason = "capture queue full"
                elif camera.image_count + camera.in_flight >= self._max_captures:
                    temp_reason = "capture capacity reserved by in-flight captures"
                else:
                    job = _CaptureJob(camera, msg, frame, self._boot_ms(), int(time.time() * 1e6), seq_key)
                    self._capture_queue.append(job)
                    camera.queued += 1
                    camera.in_flight += 1
                    if seq_key is not None:
                        camera.pending_sequences.add(seq_key)
                    self._capture_cond.notify()
        if in_flight_dup:
            # Recheck under _io_lock so IN_PROGRESS never races after a worker's terminal ACCEPTED.
            with self._io_lock:
                with self._capture_lock:
                    cached = camera.capture_sequences.get(seq_key) if seq_key is not None else None
                    still_pending = seq_key is not None and seq_key in camera.pending_sequences
                if cached is None and still_pending:
                    self._ack(camera, msg, mavlink.MAV_RESULT_IN_PROGRESS)
        if cached is not None:
            host_fn = resolve_host if resolve_host is not None else self._resolve_host
            url = self._capture_url(cached[3], host=host_fn() if self.http_port is not None else None)
            with self._io_lock:
                self._ack(camera, msg, mavlink.MAV_RESULT_ACCEPTED)
                self._emit_captured(camera, cached[0], cached[1], cached[2], 1, url)
        elif temp_reason is not None:
            logger.warning(f"companion: camera {camera.mount} {temp_reason}; temporarily rejecting request")
            self._ack(camera, msg, mavlink.MAV_RESULT_TEMPORARILY_REJECTED)
            self._log(camera, msg, f"MAV_CMD_IMAGE_START_CAPTURE, rejected ({temp_reason})")
        elif rejection is not None:
            self._reject(camera, msg, *rejection)

    def _emit_captured(self, camera: Camera, boot_ms: int, utc_us: int, index: int, ok: int, url: bytes) -> None:
        self._link(camera).camera_image_captured_send(boot_ms, utc_us, 1, 0, 0, 0, 0, (1.0, 0.0, 0.0, 0.0), index, ok, url)  # fmt: skip

    def _capture_worker(self) -> None:
        while True:
            with self._capture_cond:
                while not self._capture_queue and not self._stop.is_set():
                    self._capture_cond.wait()
                if self._stop.is_set():
                    return
                job = self._capture_queue.popleft()
                job.camera.queued = max(0, job.camera.queued - 1)
            camera = job.camera
            if self._stop.is_set() or self._captures_dir is None:
                self._release_job(job)
                continue
            with self._capture_lock:
                index = camera.image_count
            filename = f"{rtsp_path(camera.mount)}-{index:04d}.png"
            dest, staged = self._captures_dir / filename, self._captures_dir / f".{filename}.pending"
            released = False
            try:
                write_png(staged, job.frame)
                if self._stop.is_set():
                    _best_effort_unlink(staged)
                    continue
                url = self._capture_url(filename)
                if self._stop.is_set():
                    _best_effort_unlink(staged)
                    continue
                os.replace(staged, dest)
                cancelled = False
                with self._io_lock:
                    if self._closed or self._stop.is_set():
                        cancelled = True
                    else:
                        with self._capture_lock:
                            camera.in_flight = max(0, camera.in_flight - 1)
                            camera.image_count += 1
                            if job.seq_key is not None:
                                camera.pending_sequences.discard(job.seq_key)
                                camera.capture_sequences[job.seq_key] = (job.boot_ms, job.utc_us, index, filename)
                        released = True
                        try:
                            self._ack(camera, job.msg, mavlink.MAV_RESULT_ACCEPTED)
                            self._log(camera, job.msg, "MAV_CMD_IMAGE_START_CAPTURE, captured")
                            self._emit_captured(camera, job.boot_ms, job.utc_us, index, 1, url)
                        except (OSError, ValueError) as exc:
                            logger.warning(f"companion: camera {camera.mount} capture confirmation failed: {exc}")
                if cancelled:
                    _best_effort_unlink(dest)
                    continue
            except (OSError, ValueError) as exc:
                _best_effort_unlink(staged)
                self._finish_capture_failure(job, index, exc)
                released = True
            finally:
                if not released:
                    self._release_job(job)

    def _finish_capture_failure(self, job: _CaptureJob, index: int, exc: Exception) -> None:
        logger.warning(f"companion: camera {job.camera.mount} capture failed: {exc}")
        self._release_job(job)
        with self._io_lock:
            if not (self._closed or self._stop.is_set()):
                try:
                    self._ack(job.camera, job.msg, mavlink.MAV_RESULT_FAILED)
                    self._log(job.camera, job.msg, "MAV_CMD_IMAGE_START_CAPTURE, failed")
                    self._emit_captured(job.camera, job.boot_ms, job.utc_us, index, 0, b"")
                except (OSError, ValueError) as send_exc:
                    logger.warning(f"companion: camera {job.camera.mount} failure report failed: {send_exc}")

    def _log(self, camera: Camera, msg: Any, what: str) -> None:
        """Log each unique camera protocol request once for easier stream troubleshooting."""
        key = (msg.get_srcSystem(), msg.get_srcComponent(), camera.component, what)
        with self._io_lock:
            if key not in self._heard:
                self._heard.add(key)
                logger.info(
                    f"companion: camera {camera.mount} heard {msg.get_srcSystem()}/{msg.get_srcComponent()}: {what}"
                )

    def _ack(self, camera: Camera, msg: Any, result: int) -> None:
        with self._io_lock:
            self._link(camera).command_ack_send(
                msg.command, result, target_system=msg.get_srcSystem(), target_component=msg.get_srcComponent()
            )


def uri_host(port: int | Iterable[int]) -> str:
    """Return the host address for RTSP stream URIs.

    Inspects established TCP connections on ``port`` (one port or a collection of ports) and prefers a
    non-loopback Local Area Network (LAN) address so remote and local ground stations can reach the stream.
    Falls back to ``127.0.0.1`` when none exist.
    """
    hosts = list(_local_addresses(port))
    remote = [host for host in hosts if not ipaddress.ip_address(host).is_loopback]
    return remote[0] if remote else "127.0.0.1"


def _darwin_local_addresses(wanted: set[int]) -> Iterator[str]:
    """Yield local addresses for established TCP connections on ``wanted`` ports through ``lsof`` on macOS."""
    for port in sorted(wanted):
        try:
            result = subprocess.run(
                ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:ESTABLISHED", "-F", "n"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        for line in result.stdout.splitlines():
            if not line.startswith("n") or "->" not in line:
                continue
            local = line[1:].partition("->")[0].strip()
            raw_host, sep, port_str = local.rpartition(":")
            if not sep:
                continue
            try:
                if int(port_str) != port:
                    continue
                ip = ipaddress.ip_address(raw_host.strip("[]").split("%", 1)[0])
            except ValueError:
                continue
            mapped = getattr(ip, "ipv4_mapped", None)
            yield str(mapped or ip)


def _local_addresses(port: int | Iterable[int]) -> Iterator[str]:
    """Yield this host's local address for each established TCP connection on ``port``."""
    wanted = {port} if isinstance(port, int) else set(port)
    if sys.platform == "darwin":
        yield from _darwin_local_addresses(wanted)
        return
    for table, size in (("/proc/net/tcp", 4), ("/proc/net/tcp6", 16)):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            address, _, local_port = fields[1].partition(":")
            if fields[3] != _ESTABLISHED or int(local_port, 16) not in wanted:
                continue
            # Linux prints each 32-bit address word in host byte order (little-endian on x86_64).
            packed = b"".join(bytes.fromhex(address[i : i + 8])[::-1] for i in range(0, size * 2, 8))
            ip = ipaddress.ip_address(packed)
            mapped = getattr(ip, "ipv4_mapped", None)
            yield str(mapped or ip)


__all__ = [
    "CLOCK_ENV",
    "CODECS",
    "COMPONENT",
    "ENCODER_ENV",
    "HEARTBEAT_PERIOD",
    "HOST_ENV",
    "KEYFRAME_INTERVAL",
    "MAX_CAM_DEFINITION_URI_BYTES",
    "MAX_CAPTURES",
    "MAX_CAPTURE_URL_BYTES",
    "MAX_MAVLINK_URI_BYTES",
    "MAX_PENDING_CAPTURES",
    "MAX_RTSP_PATH_BYTES",
    "Advertiser",
    "Camera",
    "Encoder",
    "encoded_dimensions",
    "encoder_command",
    "end_process",
    "mediamtx_config",
    "resolve_advertise_host",
    "resolve_overlay_clock",
    "rtsp_path",
    "select_codec",
    "uri_host",
]
