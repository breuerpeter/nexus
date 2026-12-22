"""The companion peer's camera service: Real Time Streaming Protocol (RTSP) streams and MAVLink camera discovery.

The runner starts ``mediamtx`` as the RTSP server and passes each wired camera's frames to an :class:`Encoder`,
an ``ffmpeg`` subprocess that encodes with ``h264_nvenc`` and publishes to ``mediamtx`` over loopback. The
:class:`Advertiser` joins the MAVLink router as a User Datagram Protocol (UDP) endpoint on loopback. It emits
camera heartbeats under the autopilot's system id and answers ground station requests with
``CAMERA_INFORMATION`` and ``VIDEO_STREAM_INFORMATION``. Each advertised Uniform Resource Identifier (URI) names
the host address a ground station connected to, see :func:`uri_host`.
"""

from __future__ import annotations

import ipaddress
import select
import socket
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.errors import MissingExtraError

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

# Supported camera protocol requests mapped to the MAVLink message id they ask for.
_INFORMATION = {mavlink.MAVLINK_MSG_ID_CAMERA_INFORMATION, mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION}
_LEGACY = {
    mavlink.MAV_CMD_REQUEST_CAMERA_INFORMATION: mavlink.MAVLINK_MSG_ID_CAMERA_INFORMATION,
    mavlink.MAV_CMD_REQUEST_VIDEO_STREAM_INFORMATION: mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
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


def encoder_command(width: int, height: int, destination: str, *, codec: str = "h264_nvenc") -> list[str]:
    """Return the ``ffmpeg`` command line for low-latency H.264 RTSP streaming.

    Reads raw ``rgb24`` frames of ``width`` by ``height`` from standard input with a 1 kHz input time base so
    wall-clock timestamps preserve 30 Hz and higher rates without 25 Hz quantization. Encodes with ``codec``
    (``h264_nvenc`` by default, or ``libx264`` on CPU hosts) using baseline profile, 6 megabits per second, and
    no B-frames, publishing to ``destination`` over TCP RTSP.
    """
    if codec == "h264_nvenc":
        codec_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-profile:v", "baseline"]
    elif codec == "libx264":
        codec_args = ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-profile:v", "baseline"]
    else:
        raise ValueError(f"unsupported encoder codec {codec!r}; expected 'h264_nvenc' or 'libx264'")
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-framerate", "1000", "-use_wallclock_as_timestamps", "1",
        "-i", "pipe:0", "-fps_mode", "passthrough", "-enc_time_base", "1:1000",
        *codec_args,
        "-pix_fmt", "yuv420p", "-b:v", "6M", "-bf", "0", "-g", str(KEYFRAME_INTERVAL),
        "-f", "rtsp", "-rtsp_transport", "tcp", destination,
    ]  # fmt: skip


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

    def put(self, pixels: np.ndarray) -> None:
        """Queue ``pixels`` for encoding, replacing any frame not yet written to ``ffmpeg``.

        Raises:
            RuntimeError: ``ffmpeg`` exited; the message names its log path.
        """
        if self._process.poll() is not None:
            raise RuntimeError(f"ffmpeg exited with code {self._process.returncode}; see {self.log_path}")
        with self._ready:
            self._slot = pixels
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
    """Metadata for one advertised camera: component id, stream mount, frame dimensions, and frame rate."""

    component: int
    mount: str
    width: int
    height: int
    framerate: float = 0.0


class Advertiser:
    """MAVLink camera protocol responder bound on a loopback UDP socket dialed by the router.

    Learns the vehicle system id from the autopilot's heartbeat, then emits camera heartbeats and answers
    camera discovery requests for every registered camera.

    Args:
        gcs_port: TCP port (or ports, including any fault proxy) serving ground stations, used to resolve the
            advertised host address.
        rtsp_port: TCP port on which ``mediamtx`` serves camera streams.
    """

    def __init__(self, gcs_port: int | Iterable[int], rtsp_port: int) -> None:
        ports = [gcs_port] if isinstance(gcs_port, int) else list(gcs_port)
        self.gcs_port = ports[0]
        self._gcs_ports: list[int] = list(dict.fromkeys(ports))
        self._ports_lock = threading.Lock()
        self.rtsp_port = rtsp_port
        self.cameras: list[Camera] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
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
        self._thread = threading.Thread(target=self._serve, name="companion-advertiser", daemon=True)

    def start(self) -> None:
        """Start the background thread that answers MAVLink camera requests."""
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

    def add_gcs_port(self, port: int) -> None:
        """Register an extra ground station TCP port (such as a fault proxy) for remote host address detection."""
        with self._ports_lock:
            if port not in self._gcs_ports:
                self._gcs_ports.append(port)

    def uri(self, camera: Camera) -> str:
        """Return the RTSP stream URI for ``camera``."""
        with self._ports_lock:
            ports = tuple(self._gcs_ports)
        host = uri_host(ports)
        return f"rtsp://{f'[{host}]' if ':' in host else host}:{self.rtsp_port}/{camera.mount}"

    def alive(self) -> bool:
        """Return whether the background responder thread is running."""
        return self._thread.is_alive()

    def stop(self) -> None:
        """Stop the responder thread and close the UDP socket. Idempotent."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._sock.close()

    def write(self, data: bytes) -> None:
        """Send one encoded MAVLink packet back to the router."""
        if self._router is not None:
            self._sock.sendto(data, self._router)

    def _link(self, camera: Camera) -> mavlink.MAVLink:
        if camera.component not in self._links:
            assert self._system is not None
            self._links[camera.component] = mavlink.MAVLink(self, srcSystem=self._system, srcComponent=camera.component)
        return self._links[camera.component]

    def _serve(self) -> None:
        beat = 0.0
        while not self._stop.is_set():
            if select.select([self._sock], [], [], 0.1)[0]:
                data, self._router = self._sock.recvfrom(65536)
                for msg in self._parser.parse_buffer(data) or []:
                    self._handle(msg)
            if self._system is not None and time.monotonic() >= beat:
                beat = time.monotonic() + HEARTBEAT_PERIOD
                for camera in list(self.cameras):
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
        for camera in list(self.cameras):
            if getattr(msg, "target_component", None) not in (0, camera.component):
                continue
            if kind == "COMMAND_LONG":
                self._answer(camera, msg)
            elif getattr(msg, "target_component", None) == camera.component:
                self._log(camera, msg, f"{kind}, which it doesn't answer")

    def _answer(self, camera: Camera, msg: Any) -> None:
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
            if msg.target_component == camera.component:  # another component owns broadcasts
                self._ack(camera, msg, mavlink.MAV_RESULT_UNSUPPORTED)
                self._log(camera, msg, f"{asked}, refused as unsupported")
            return
        if wanted == mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION:
            raw_stream_id = msg.param2 if msg.command == mavlink.MAV_CMD_REQUEST_MESSAGE else msg.param1
            stream_id = int(raw_stream_id) if float(raw_stream_id).is_integer() else None
            if stream_id not in (0, 1):
                if msg.target_component == camera.component:
                    self._ack(camera, msg, mavlink.MAV_RESULT_DENIED)
                    self._log(camera, msg, f"{asked} for stream {raw_stream_id}, denied")
                return
        self._ack(camera, msg, mavlink.MAV_RESULT_ACCEPTED)
        stream = wanted == mavlink.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION
        self._log(camera, msg, f"{asked}, answered" + (f" with {self.uri(camera)}" if stream else ""))
        link = self._link(camera)
        if wanted == mavlink.MAVLINK_MSG_ID_CAMERA_INFORMATION:
            link.camera_information_send(
                int((time.monotonic() - self._began) * 1000),
                list(b"nexus".ljust(32, b"\0")),
                list(camera.mount.encode()[:32].ljust(32, b"\0")),
                0, 0.0, 0.0, 0.0, camera.width, camera.height, 0,
                mavlink.CAMERA_CAP_FLAGS_HAS_VIDEO_STREAM, 0, b"",
            )  # fmt: skip
        else:
            link.video_stream_information_send(
                1, 1, mavlink.VIDEO_STREAM_TYPE_RTSP, mavlink.VIDEO_STREAM_STATUS_FLAGS_RUNNING,
                camera.framerate, camera.width, camera.height, 0, 0, 0,
                camera.mount.encode()[:32], self.uri(camera).encode(), mavlink.VIDEO_STREAM_ENCODING_H264,
            )  # fmt: skip

    def _log(self, camera: Camera, msg: Any, what: str) -> None:
        """Log each unique camera protocol request once for easier stream troubleshooting."""
        key = (msg.get_srcSystem(), msg.get_srcComponent(), camera.component, what)
        if key not in self._heard:
            self._heard.add(key)
            logger.info(
                f"companion: camera {camera.mount} heard {msg.get_srcSystem()}/{msg.get_srcComponent()}: {what}"
            )

    def _ack(self, camera: Camera, msg: Any, result: int) -> None:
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


def _local_addresses(port: int | Iterable[int]) -> Iterator[str]:
    """Yield this host's local address for each established TCP connection on ``port`` from ``/proc/net``."""
    wanted = {port} if isinstance(port, int) else set(port)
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
    "COMPONENT",
    "HEARTBEAT_PERIOD",
    "KEYFRAME_INTERVAL",
    "Advertiser",
    "Camera",
    "Encoder",
    "encoder_command",
    "end_process",
    "mediamtx_config",
    "uri_host",
]
