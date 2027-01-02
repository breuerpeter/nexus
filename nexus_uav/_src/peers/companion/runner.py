"""The companion peer runner: host ``mavp2p`` router, :mod:`.camera` service, and Hypertext Transfer Protocol (HTTP) server on the ``Peer`` contract.

``mavp2p`` routes MAVLink between four endpoints: the peer's end of the run's ``autopilot`` serial link, a
Transmission Control Protocol (TCP) server on all interfaces numbered from the run's instance, a loopback User
Datagram Protocol (UDP) client dialing the camera advertiser, and a UDP client pushing vehicle traffic to
:data:`PUSH_HOST` on :data:`PUSH_PORT` for local ground stations. Its own heartbeat stays off and its idle
timeout is :data:`IDLE_TIMEOUT`, so listen-only clients stay connected.

Wired cameras declared through ``nexus:inputs:camera`` reach the peer via :meth:`Companion.take`. Component ids
follow the authored relationship order starting at 100. The first frame of each camera starts its encoder and
MAVLink advertisement at the frame's resolution, while ``mediamtx`` serves Real Time Streaming Protocol (RTSP)
streams and :class:`.http_server.CameraHttpServer` serves camera definitions, companion metadata, and captured
images on ``HTTP_PORT + instance`` from peer start.

Both ``mavp2p`` and ``mediamtx`` pins live in ``pin.ref`` beside this module (``mediamtx`` as a secondary
artifact entry). Each release archive downloads on first use into ``<cache_root>/companion/<sha256>/`` under a
shared lock. Setting ``NEXUS_COMPANION_REF`` overrides the ``mavp2p`` binary while falling back to the shipped
``mediamtx`` pin. Because ``mavp2p`` runs on wall time, ``clock = "free"`` requires ``--rtf 1``.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import functools
import hashlib
import ipaddress
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers import check_peer_attrs, pins
from nexus_uav._src.peers.instance import check_instance, port_free
from nexus_uav._src.peers.pins import PeerPin, _parse_pin_file

from . import GCS_PORT, HTTP_PORT, RTSP_PORT
from .camera import (
    COMPONENT,
    ENCODER_ENV,
    MAX_CAPTURES,
    Advertiser,
    Camera,
    Encoder,
    _encoder_available,
    encoded_dimensions,
    encoder_command,
    end_process,
    mediamtx_config,
    resolve_advertise_host,
    resolve_overlay_clock,
    rtsp_path,
    select_codec,
)
from .http_server import CameraHttpServer
from .media import burn_clock

NAME = "companion"
"""Peer folder name, pin key under ``pins:``, and environment variable token."""
LINE = "autopilot"
"""Serial line name requested toward the flight controller via ``default_serial_links`` / ``peer_serial_links``."""
BAUD = 921600
"""Baud rate passed to ``mavp2p`` for the serial endpoint (ignored by pseudo-terminals)."""
SIGNAL = "camera"
"""Input signal name requested for streamed cameras via ``default_sensor_inputs`` / ``peer_sensor_inputs``."""
HOST = "0.0.0.0"
"""Bind address for the Ground Control Station (GCS), RTSP, and HTTP servers on all interfaces."""
PUSH_HOST = "127.0.0.1"
"""Host address for the local UDP ground station push endpoint."""
PUSH_PORT = 14550
"""Fixed UDP port for local ground station discovery across instances."""
START_TIMEOUT = 10.0
"""Maximum seconds :meth:`Companion.start` waits for each server to answer."""
IDLE_TIMEOUT = "8760h"
"""Router idle timeout for read-only TCP clients (one year, overriding ``mavp2p``'s 60 s default)."""
FETCH_TIMEOUT = 30.0
"""Timeout in seconds for downloading pinned release archives."""
MEDIAMTX_ARTIFACT = "mediamtx"
"""Secondary artifact key in ``pin.ref`` naming the ``mediamtx`` release archive or binary."""
MEDIAMTX_DARWIN_ARM64_ARTIFACT = "mediamtx_darwin_arm64"
"""Secondary artifact key in ``pin.ref`` naming the macOS arm64 ``mediamtx`` release archive or binary."""
FRAMERATE_WINDOW = 16
"""Number of frame timestamps kept per camera for sliding-window framerate estimation."""

_PIN_FILE = Path(__file__).with_name("pin.ref")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SCHEMES = ("https", "file")


def cache_dir() -> Path:
    """Return the companion peer's cache folder under :func:`~nexus_uav._src.core.cache_root.cache_root`."""
    return cache_root() / NAME


def _is_archive_ref(ref: str) -> bool:
    """Return whether ``ref`` uses the ``<URL>@<sha256>`` archive syntax rather than a local path."""
    return "@" in ref and not ref.startswith(("/", "./", "../", "~"))


def _check_ref(ref: str, source: str, program: str, *, require_local: bool = True) -> None:
    """Check one binary pin: ``<URL>@<sha256>`` on ``https://`` or ``file://``, or an executable path."""
    if _is_archive_ref(ref):
        url, _, sha = ref.rpartition("@")
        if urlparse(url).scheme not in _SCHEMES or not _SHA256.match(sha):
            raise ValueError(
                f"{source}: the {program} pin {ref!r} is not in the form <URL>@<sha256>, the URL on "
                f"{', '.join(f'{s}://' for s in _SCHEMES)}"
            )
        return
    if not ref:
        raise ValueError(
            f"{source}: the {program} pin {ref!r} is neither <URL>@<sha256> nor an executable {program} binary"
        )
    if not require_local:
        return
    path = Path(ref).expanduser()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(
            f"{source}: the {program} pin {ref!r} is neither <URL>@<sha256> nor an executable {program} binary"
        )


def _is_darwin_arm64() -> bool:
    """Return whether the active host is macOS on arm64."""
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


@functools.lru_cache(maxsize=1)
def _shipped_linux_digests() -> tuple[str | None, str | None]:
    """Return the shipped Linux ``(mavp2p, mediamtx)`` archive sha256 digests from ``pin.ref``."""
    mavp2p_ref, artifacts = _parse_pin_file(_PIN_FILE.read_text(), _PIN_FILE)
    mavp2p_sha = mavp2p_ref.rpartition("@")[2] if _is_archive_ref(mavp2p_ref) else None
    mediamtx_ref = artifacts.get(MEDIAMTX_ARTIFACT, "")
    mediamtx_sha = mediamtx_ref.rpartition("@")[2] if _is_archive_ref(mediamtx_ref) else None
    return mavp2p_sha, mediamtx_sha


def _check_platform_mavp2p(ref: str, source: str) -> None:
    """Reject Linux ``mavp2p`` release archives on macOS with instructions for a local binary."""
    if sys.platform != "darwin" or not _is_archive_ref(ref):
        return
    url, _, sha = ref.rpartition("@")
    shipped_linux_sha, _ = _shipped_linux_digests()
    if "_linux_" in urlparse(url).path or (shipped_linux_sha is not None and sha == shipped_linux_sha):
        raise ValueError(
            f"{source}: mavp2p archive {ref!r} targets Linux and cannot run on macOS; install a local binary "
            f"(for example `go install github.com/bluenviron/mavp2p@v1.3.4`) and pass its path through "
            f"{pins.variable(NAME)}"
        )


def _check_platform_mediamtx(ref: str, source: str) -> None:
    """Reject Linux ``mediamtx`` release archives on macOS with instructions for a macOS pin or local binary."""
    if sys.platform != "darwin" or not _is_archive_ref(ref):
        return
    url, _, sha = ref.rpartition("@")
    _, shipped_linux_sha = _shipped_linux_digests()
    if "_linux_" in urlparse(url).path or (shipped_linux_sha is not None and sha == shipped_linux_sha):
        raise ValueError(
            f"{source}: mediamtx archive {ref!r} targets Linux and cannot run on macOS; set "
            f"{MEDIAMTX_DARWIN_ARM64_ARTIFACT} or a local macOS mediamtx binary under `pins:` in "
            "`nexus.catalog.yaml` or `NexusPlugin.pins`"
        )


def _selected_mediamtx_key(artifacts: Mapping[str, str]) -> str | None:
    """Return the key in ``artifacts`` that provides ``mediamtx`` on the active platform, or ``None``."""
    if _is_darwin_arm64():
        if MEDIAMTX_DARWIN_ARM64_ARTIFACT in artifacts:
            return MEDIAMTX_DARWIN_ARM64_ARTIFACT
        if MEDIAMTX_ARTIFACT in artifacts:
            return MEDIAMTX_ARTIFACT
        return None
    return MEDIAMTX_ARTIFACT if MEDIAMTX_ARTIFACT in artifacts else None


def check_pin(pin: PeerPin) -> PeerPin:
    """Check the companion pin's ``mavp2p`` reference and resolve the effective ``mediamtx`` artifact pin.

    Validates the active platform's ``mediamtx`` artifact (syntax, local executability, and OS compatibility) and
    checks archive syntax on inactive platform entries without requiring inactive local paths to exist on disk.
    When the active platform's ``mediamtx`` entry is missing (for example, when ``NEXUS_COMPANION_REF`` overrides
    only ``mavp2p``), fills ``mediamtx`` from the shipped ``pin.ref`` so the run receipt records both effective
    binaries.

    Raises:
        ValueError: A reference has an invalid format, points to no executable file on the active platform, or
            targets a Linux ``mavp2p`` or ``mediamtx`` archive on macOS.
    """
    _check_ref(pin.ref, pin.source, "mavp2p")
    _check_platform_mavp2p(pin.ref, pin.source)
    active_key = _selected_mediamtx_key(pin.artifacts)
    for key in (MEDIAMTX_ARTIFACT, MEDIAMTX_DARWIN_ARM64_ARTIFACT):
        if (artifact := pin.artifacts.get(key)) is not None:
            _check_ref(artifact, pin.source, key, require_local=key == active_key)
    if active_key is None:
        shipped = _shipped_mediamtx()
        _check_ref(shipped, str(_PIN_FILE), MEDIAMTX_ARTIFACT)
        _check_platform_mediamtx(shipped, str(_PIN_FILE))
        return pin.model_copy(update={"artifacts": {**pin.artifacts, MEDIAMTX_ARTIFACT: shipped}})
    _check_platform_mediamtx(pin.artifacts[active_key], pin.source)
    return pin


def _shipped_mediamtx() -> str:
    """Read the shipped ``mediamtx`` artifact pin for the active platform from ``pin.ref`` beside this module."""
    _, artifacts = _parse_pin_file(_PIN_FILE.read_text(), _PIN_FILE)
    if _is_darwin_arm64() and (darwin_ref := artifacts.get(MEDIAMTX_DARWIN_ARM64_ARTIFACT)):
        return darwin_ref
    ref = artifacts.get(MEDIAMTX_ARTIFACT)
    if not ref:
        raise RuntimeError(f"{_PIN_FILE}: missing required {MEDIAMTX_ARTIFACT!r} pin entry")
    return ref


def command(router_binary: Path, serial_end: str, instance: int, advertiser: int) -> list[str]:
    """Return the ``mavp2p`` argument vector for one run.

    Bridges ``serial_end`` to the TCP server on ``GCS_PORT + instance``, dials the loopback camera advertiser on
    ``advertiser``, and pushes telemetry to ``PUSH_HOST:PUSH_PORT``.
    """
    return [
        str(router_binary),
        "--hb-disable",
        f"--idle-timeout={IDLE_TIMEOUT}",
        f"serial:{serial_end}:{BAUD}",
        f"tcps:{HOST}:{GCS_PORT + instance}",
        f"udpc:127.0.0.1:{advertiser}",
        f"udpc:{PUSH_HOST}:{PUSH_PORT}",
    ]


def _answers(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1.0)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _ipv6_dual_stack_supported() -> bool:
    """Return whether this host supports IPv6 dual-stack sockets (``IPV6_V6ONLY = 0``)."""
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    except OSError:
        return False
    return True


def _http_port_free(port: int) -> bool:
    """Return whether ``port`` can bind for the Hypertext Transfer Protocol (HTTP) server on IPv4 and IPv6."""
    if not port_free(HOST, port):
        return False
    if socket.has_ipv6:
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                sock.bind(("::", port))
        except OSError as exc:
            if exc.errno not in (errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.ENOPROTOOPT):
                return False
    return True


def _camera_info_entry(advertiser: Advertiser, camera: Camera, *, local_host: str | None = None) -> dict[str, Any]:
    """Build one camera's ``GET /info`` metadata entry, tolerating oversize RTSP URIs."""
    preferred: str | None = None
    if local_host:
        try:
            if not ipaddress.ip_address(local_host).is_loopback:
                preferred = local_host
        except ValueError:
            preferred = local_host
    try:
        rtsp_uri: str | None = advertiser.uri(camera, host=preferred)
    except ValueError:
        rtsp_uri = None
    return {
        "component": camera.component,
        "mount": camera.mount,
        "width": camera.width,
        "height": camera.height,
        "framerate": camera.framerate,
        "image_count": camera.image_count,
        "rtsp_uri": rtsp_uri,
        "definition_uri": advertiser.definition_uri(camera, host=preferred),
    }


def _parse_cameras(raw: Any) -> tuple[str, ...]:
    """Check a companion ``cameras`` selector (``None``, non-empty ``str``, or sequence of non-empty ``str``)."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        value = raw.strip()
        if not value:
            raise ValueError("cameras must be a non-empty string or sequence of non-empty strings, got ''")
        return (value,)
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        out: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"cameras entries must be non-empty strings, got {item!r} in {raw!r}")
            out.append(item.strip())
        return tuple(out)
    raise ValueError(f"cameras must be a non-empty string, sequence of non-empty strings, or None; got {raw!r}")


class Companion:
    """Host MAVLink router, RTSP camera service, and HTTP server on the :class:`~nexus_uav._src.peers.Peer` contract.

    Args:
        pin: Checked companion :class:`~nexus_uav._src.peers.pins.PeerPin` naming ``mavp2p`` and optionally
            ``mediamtx`` in ``pin.artifacts``.
        instance: Run instance index numbering the Ground Control Station (GCS), RTSP, and HTTP
            (``HTTP_PORT + instance``) ports.
        log_dir: Run output directory; peer logs land under ``companion/``.
        serial: Mapping from serial line name to pseudo-terminal path; must include ``autopilot``.
        inputs: Mapping from input signal name to ordered writer names; ``camera`` sets component id order.
        device: Runtime compute device (``"cpu"`` or ``"cuda"``), used to pick ``libx264`` on CPU runs.
        codec: Optional explicit H.264 encoder codec (``"h264_nvenc"``, ``"h264_videotoolbox"``, or ``"libx264"``).
        advertise_host: Optional host address advertised in RTSP URIs on multi-homed machines; pass ``""`` to force
            automatic host detection even when ``NEXUS_COMPANION_HOST`` exists in the environment.
        overlay_clock: When true, burn the Coordinated Universal Time (UTC) wall clock onto streamed and captured
            frames; ``NEXUS_COMPANION_CLOCK`` overrides this flag when set.
        max_captures: Cap on still images written per camera (default :data:`MAX_CAPTURES`).
        **run: Extra run context values ignored by this peer.

    Raises:
        ValueError: No pin exists, ``serial`` lacks an ``autopilot`` line, or ``max_captures`` is negative.
        RunError: ``advertise_host`` (or ``NEXUS_COMPANION_HOST``) leaves no room in the MAVLink URI field, the
            selected ``codec`` (or ``NEXUS_COMPANION_ENCODER``) isn't supported, ``NEXUS_COMPANION_CLOCK`` is
            invalid, or cameras wired via ``cameras=`` (presets, ``--peer``, or ``Sim(peers=[...])``) need
            ``ffmpeg``, which is missing from ``PATH`` or can't encode with the selected codec.
    """

    name = NAME
    check_pin = staticmethod(check_pin)
    clock = "free"
    static_ports = True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {"codec", "advertise_host", "overlay_clock", "max_captures", "cameras", "autopilot", "label"}
    )

    @classmethod
    def default_serial_links(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, str]:
        """Return requested serial links for a preset or command-line companion peer."""
        target = dict(attrs or {}).get("autopilot", "px4_sitl")
        if target is not None and not isinstance(target, str):
            raise ValueError(f"autopilot must be a string or None, got {target!r}")
        target_name = target.strip() if isinstance(target, str) else ""
        return {LINE: target_name} if target_name else {}

    @classmethod
    def default_sensor_inputs(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, tuple[str, ...]]:
        """Return requested sensor inputs (camera prim names/paths) for a preset or command-line companion peer."""
        cams = _parse_cameras(dict(attrs or {}).get("cameras"))
        return {SIGNAL: cams} if cams else {}

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> Companion:
        """Construct the companion peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        merged: dict[str, Any] = {
            **attrs,
            "pin": ctx.pin,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "serial": dict(ctx.serial),
            "inputs": ctx.input_names,
            "device": getattr(ctx, "device", None),
        }
        return cls(**merged)

    def peer_serial_links(self) -> dict[str, str]:
        """Return the autopilot serial link requested by this companion peer."""
        return {LINE: self.autopilot} if self.autopilot else {}

    def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
        """Return requested camera sensor targets for this companion peer."""
        return {SIGNAL: self.cameras} if self.cameras else {}

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> Companion:
        """Bind a Python-constructed :class:`Companion` to the run's pin, instance, log dir, serial link, and inputs."""
        init_state = (self._init_pin, self._init_device, self._init_serial, self._init_inputs, self._explicit_instance)
        pin = ctx.pin if ctx.pin is not None else self._init_pin
        serial = dict(ctx.serial) if ctx.serial else (dict(self._init_serial) if self._init_serial else None)
        inputs = ctx.input_names or self._init_inputs
        device = self._init_device if self._init_device is not None else getattr(ctx, "device", None)
        self.__init__(
            pin=pin,
            instance=int(ctx.run_instance),
            log_dir=ctx.run_dir,
            serial=serial,
            inputs=inputs,
            cameras=self.cameras,
            autopilot=self.autopilot,
            label=self.label,
            device=device,
            codec=self._preferred_codec,
            advertise_host=self._raw_advertise_host,
            overlay_clock=self._raw_overlay_clock,
            max_captures=self._max_captures,
        )
        (
            self._init_pin,
            self._init_device,
            self._init_serial,
            self._init_inputs,
            self._explicit_instance,
        ) = init_state
        return self

    def __init__(
        self,
        *,
        pin: PeerPin | None = None,
        instance: int | None = None,
        log_dir: str | os.PathLike[str] | None = None,
        serial: Mapping[str, str] | None = None,
        inputs: Mapping[str, tuple[str, ...]] | None = None,
        cameras: Sequence[str] | str | None = (),
        autopilot: str | None = "px4_sitl",
        label: str | None = None,
        device: str | None = None,
        codec: str | None = None,
        advertise_host: str | None = None,
        overlay_clock: bool = False,
        max_captures: int = MAX_CAPTURES,
        **run: Any,
    ) -> None:
        self._explicit_instance = check_instance(instance, owner="companion")
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        if not isinstance(overlay_clock, bool):
            raise ValueError(f"overlay_clock must be a bool, got {overlay_clock!r}")
        if isinstance(max_captures, bool) or not isinstance(max_captures, int) or max_captures < 0:
            raise ValueError(f"max_captures must be a non-negative integer, got {max_captures!r}")
        if codec is not None and not isinstance(codec, str):
            raise ValueError(f"codec must be a string or None, got {codec!r}")
        if advertise_host is not None and not isinstance(advertise_host, str):
            raise ValueError(f"advertise_host must be a string or None, got {advertise_host!r}")
        if autopilot is not None and not isinstance(autopilot, str):
            raise ValueError(f"autopilot must be a string or None, got {autopilot!r}")
        if label is not None and not isinstance(label, str):
            raise ValueError(f"label must be a string or None, got {label!r}")
        self.cameras: tuple[str, ...] = _parse_cameras(cameras)
        self.autopilot: str | None = None if autopilot is None else autopilot.strip() or None
        self.label: str | None = None if label is None else (label.strip() or None)
        self._init_pin = pin
        self._init_device = device
        self._init_serial = dict(serial) if serial is not None else None
        self._init_inputs = dict(inputs) if inputs is not None else None
        self._raw_serial = dict(serial) if serial is not None else None
        self._raw_inputs = dict(inputs) if inputs is not None else None
        self._raw_advertise_host = advertise_host
        self._raw_overlay_clock = overlay_clock
        self._preferred_codec = codec
        self._max_captures = max_captures
        self.device = device
        self.pin = pin
        self.instance = resolved_instance
        self._router: subprocess.Popen[Any] | None = None
        self._console: Any = None
        self._mediamtx: subprocess.Popen[Any] | None = None
        self._mediamtx_log: Any = None
        self._advertiser: Advertiser | None = None
        self._http: CameraHttpServer | None = None
        self._cameras: dict[str, tuple[Camera, Encoder, deque[float]]] = {}
        self._encoder_logs: dict[str, Path] = {}
        self._proxied_gcs_ports: list[int] = []
        if log_dir is None:
            self._overlay_clock = bool(overlay_clock)
            self._components = {name: COMPONENT + i for i, name in enumerate(dict(inputs or ()).get(SIGNAL, ()))}
            self._resolved_codec = None
            self._advertise_host = advertise_host or ""
            self.serial_end = dict(serial or ()).get(LINE, "")
            self.dir = None  # type: ignore[assignment]
            self.log_path = None  # type: ignore[assignment]
            return
        if pin is None:
            raise ValueError(
                f"no source pins the companion peer: `pins.{NAME}` in nexus.catalog.yaml, NexusPlugin.pins, "
                f"or {pins.variable(NAME)}, "
                "names the mavp2p it runs"
            )
        ends = dict(serial or ())
        if LINE not in ends:
            raise ValueError(
                f"companion peer has no wired serial line {LINE!r}; attach a target autopilot peer such as 'px4_sitl'"
            )
        try:
            resolved_host = resolve_advertise_host(advertise_host, RTSP_PORT + resolved_instance)
            self._overlay_clock = resolve_overlay_clock(overlay_clock)
        except ValueError as exc:
            raise RunError(str(exc)) from exc
        self._components = {name: COMPONENT + i for i, name in enumerate(dict(inputs or ()).get(SIGNAL, ()))}
        self._resolved_codec: str | None = None
        if self._components:
            try:
                self._resolved_codec = select_codec(device, preferred=codec)
            except ValueError as exc:
                raise RunError(str(exc)) from exc
            if shutil.which("ffmpeg") is None:
                raise RunError("ffmpeg not found on PATH; install ffmpeg to stream companion cameras")
            if not _encoder_available(self._resolved_codec):
                raise RunError(
                    f"ffmpeg on PATH cannot encode with {self._resolved_codec!r}; install an ffmpeg build "
                    f"supporting {self._resolved_codec!r} or set {ENCODER_ENV} to another supported codec"
                )
        elif codec is not None or (os.environ.get(ENCODER_ENV) or "").strip():
            try:
                select_codec(device, preferred=codec)
            except ValueError as exc:
                raise RunError(str(exc)) from exc
        # Keep empty string when resolved to None so Advertiser never re-reads NEXUS_COMPANION_HOST at start().
        self._advertise_host = resolved_host or ""
        self.serial_end = ends[LINE]
        self.dir = Path(log_dir) / NAME
        self.log_path = self.dir / "console.log"

    @property
    def codec(self) -> str | None:
        """Preferred or resolved H.264 encoder codec."""
        return self._resolved_codec or self._preferred_codec

    @property
    def advertise_host(self) -> str:
        """Resolved host address advertised in camera stream URIs."""
        return self._advertise_host

    @property
    def overlay_clock(self) -> bool:
        """Whether the sim-time clock overlay runs on encoded video frames."""
        return self._overlay_clock

    @property
    def max_captures(self) -> int:
        """Limit on still captures kept in the companion run directory."""
        return self._max_captures

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive companion settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "cameras": list(self.cameras),
            "advertise_host": self.advertise_host,
            "overlay_clock": self.overlay_clock,
            "max_captures": self.max_captures,
        }
        if self.autopilot is not None:
            out["autopilot"] = self.autopilot
        if self.label is not None:
            out["label"] = self.label
        if self.codec is not None:
            out["codec"] = self.codec
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    @staticmethod
    def instance_free(instance: int) -> bool:
        """Return whether the GCS, RTSP, and HTTP ports for ``instance`` are free."""
        return (
            port_free(HOST, GCS_PORT + instance)
            and port_free(HOST, RTSP_PORT + instance)
            and _http_port_free(HTTP_PORT + instance)
        )

    def _http_bind_host(self) -> str:
        return "::" if ":" in self._advertise_host else HOST

    def ports(self) -> dict[str, dict[str, Any]]:
        """Return the peer's served TCP ports for Ground Control Station (GCS), RTSP, and HTTP.

        Active runs wrap ``gcs`` in a fault proxy so local fault injection (``sim.inject("gcs", ...)``) works,
        and :meth:`on_port_proxied` registers the proxy port with the camera advertiser so remote ground stations
        connecting through either ``sim.ports["gcs"]`` or ``5790 + instance`` receive the host's
        Local Area Network (LAN) address. ``rtsp`` and ``http`` set ``faultable=False`` so no proxy forwards remote
        traffic over loopback, keeping advertised stream and camera definition addresses direct.
        """
        return {
            "gcs": {"protocol": "tcp", "host": HOST, "port": GCS_PORT + self.instance},
            "rtsp": {"protocol": "tcp", "host": HOST, "port": RTSP_PORT + self.instance, "faultable": False},
            "http": {
                "protocol": "tcp",
                "host": self._http_bind_host(),
                "port": HTTP_PORT + self.instance,
                "faultable": False,
            },
        }

    def reserved_ports(self) -> dict[str, dict[str, Any]]:
        """Return the complementary address-family reservation when the HTTP server binds dual-stack."""
        if not _ipv6_dual_stack_supported():
            return {}
        port = HTTP_PORT + self.instance
        host = HOST if self._http_bind_host() == "::" else "::"
        return {"http": {"protocol": "tcp", "host": host, "port": port}}

    def on_port_proxied(self, name: str, host: str, port: int) -> None:
        """Record a fault-proxied GCS port so camera stream URIs detect remote clients connected through it."""
        if name != "gcs":
            return
        if port not in self._proxied_gcs_ports:
            self._proxied_gcs_ports.append(port)
        if self._advertiser is not None:
            self._advertiser.add_gcs_port(port)

    def _require_dir(self) -> Path:
        if self.dir is None:
            raise RuntimeError("companion peer has no run directory; bind_run() was not called")
        return self.dir

    def artifacts(self) -> dict[str, str]:
        """Return artifact paths for ``mavp2p``, ``mediamtx``, telemetry, started camera encoders, and captures."""
        peer_dir = self._require_dir()
        out = {
            "companion_console": str(self.log_path),
            "companion_mediamtx": str(peer_dir / "mediamtx.log"),
            "companion_tlog": str(peer_dir / "telemetry.tlog"),
        }
        for writer, log_path in self._encoder_logs.items():
            out[f"companion_ffmpeg_{writer}"] = str(log_path)
        captures_dir = peer_dir / "captures"
        if captures_dir.is_dir() and any(captures_dir.iterdir()):
            out["companion_captures"] = str(captures_dir)
        return out

    @classmethod
    def check_launch_trust(cls, pin: PeerPin | None, attrs: Mapping[str, Any] | None = None) -> None:
        """Refuse untrusted project-selected companion binaries before any peer starts."""
        del attrs
        if pin is not None and pin.from_project and not pins.project_pins_trusted():
            raise RunError(
                f"refusing to run project-selected companion binaries from {pin.source}: "
                f"set {pins.TRUST_PROJECT_PINS_ENV}=1 explicitly for trusted projects, or override via "
                f"{pins.variable(NAME)} or --peer {NAME}=..."
            )

    def start(self) -> None:
        """Fetch pinned binaries if needed, start ``mediamtx``, the advertiser, the HTTP server on
        ``HTTP_PORT + instance``, and ``mavp2p``, and wait until ready.

        Raises:
            RunError: Project-selected host binaries aren't explicitly trusted, fetching or verifying a binary failed,
                a process exited early, or a server timed out.
        """
        peer_dir = self._require_dir()
        if self.pin is None:
            raise RuntimeError("companion peer has no resolved pin; bind_run() was not called")
        self.check_launch_trust(self.pin)
        log_path = self.log_path if self.log_path is not None else peer_dir / "console.log"
        router, rtsp = binary(self.pin), mediamtx_binary(self.pin)
        peer_dir.mkdir(parents=True, exist_ok=True)
        self._encoder_logs = {}
        if not self._components:
            self._resolved_codec = None
        try:
            config = peer_dir / "mediamtx.yml"
            config.write_text(mediamtx_config(RTSP_PORT + self.instance))
            logger.info(f"starting mediamtx on {HOST}:{RTSP_PORT + self.instance} -> {peer_dir / 'mediamtx.log'}")
            self._mediamtx_log = open(peer_dir / "mediamtx.log", "wb")
            self._mediamtx = subprocess.Popen(
                [str(rtsp), str(config)],
                stdout=self._mediamtx_log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            _await_server(self._mediamtx, "mediamtx", RTSP_PORT + self.instance, peer_dir / "mediamtx.log")
            self._advertiser = Advertiser(
                [GCS_PORT + self.instance, *self._proxied_gcs_ports],
                RTSP_PORT + self.instance,
                advertise_host=self._advertise_host,
                tlog_path=peer_dir / "telemetry.tlog",
                captures_dir=peer_dir / "captures",
                max_captures=self._max_captures,
                http_port=HTTP_PORT + self.instance,
            )
            self._advertiser.start()
            advertiser = self._advertiser
            self._http = CameraHttpServer(
                self._http_bind_host(),
                HTTP_PORT + self.instance,
                cameras=lambda: list(advertiser.cameras),
                captures_dir=peer_dir / "captures",
                camera_info=lambda c, local_host=None: _camera_info_entry(advertiser, c, local_host=local_host),
                dual_stack=True,
            )
            self._http.start()
            logger.info(
                f"starting mavp2p on {HOST}:{GCS_PORT + self.instance} (instance {self.instance}) -> {log_path}"
            )
            self._console = open(log_path, "wb")
            self._router = subprocess.Popen(
                command(router, self.serial_end, self.instance, self._advertiser.port),
                stdout=self._console,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            _await_server(self._router, "mavp2p", GCS_PORT + self.instance, log_path)
        except BaseException:
            self.stop()
            raise

    def _resolve_codec(self) -> str:
        """Return the H.264 encoder codec for this run, resolving once per start."""
        if self._resolved_codec is None:
            try:
                self._resolved_codec = select_codec(self.device, preferred=self._preferred_codec)
            except ValueError as exc:
                raise RunError(str(exc)) from exc
        return self._resolved_codec

    def take(self, signal: str, writer: str, value: Any) -> None:
        """Deliver one camera frame to its encoder, starting the encoder and advertisement on the first frame.

        Raises:
            RuntimeError: The peer isn't started, or the camera's encoder exited.
        """
        if signal != SIGNAL:
            return
        if self._advertiser is None:
            raise RuntimeError("companion peer is not started")
        height, width = value.pixels.shape[:2]
        enc_w, enc_h = encoded_dimensions(width, height)
        stamp = float(value.time)
        if writer not in self._cameras:
            camera = self._advertiser.add(writer, enc_w, enc_h, self._components.get(writer))
            slug = rtsp_path(writer)
            url = f"rtsp://127.0.0.1:{RTSP_PORT + self.instance}/{slug}"
            log_path = self._require_dir() / f"ffmpeg-{slug}.log"
            codec = self._resolve_codec()
            encoder = Encoder(encoder_command(width, height, url, codec=codec), log_path)
            self._encoder_logs[writer] = log_path
            times: deque[float] = deque((stamp,), maxlen=FRAMERATE_WINDOW)
            self._cameras[writer] = (camera, encoder, times)
            logger.info(f"companion: streaming camera {writer} ({enc_w}x{enc_h}, {codec}) at {url}")
        else:
            camera, encoder, times = self._cameras[writer]
            if not times or stamp > times[-1]:
                times.append(stamp)
                if len(times) >= 2 and times[-1] > times[0]:
                    camera.framerate = (len(times) - 1) / (times[-1] - times[0])
        frame = (
            burn_clock(value.pixels)
            if self._overlay_clock
            else np.array(value.pixels, dtype=np.uint8, copy=True, order="C")
        )
        frame.setflags(write=False)
        self._advertiser.set_frame(camera, frame, copy=False)
        encoder.put(frame, copy=False)

    def stop(self) -> None:
        """Stop ``mavp2p``, the HTTP server, the advertiser, every encoder, and ``mediamtx``. Idempotent."""
        with contextlib.ExitStack() as stack:
            if (log := self._mediamtx_log) is not None:
                self._mediamtx_log = None
                stack.callback(log.close)
            if (mediamtx := self._mediamtx) is not None:
                self._mediamtx = None
                stack.callback(end_process, mediamtx)
            cameras, self._cameras = list(self._cameras.values()), {}
            for _, encoder, _ in reversed(cameras):
                stack.callback(encoder.close)
            self._proxied_gcs_ports = []
            if (advertiser := self._advertiser) is not None:
                self._advertiser = None
                stack.callback(advertiser.stop)
            if (http_server := self._http) is not None:
                self._http = None
                stack.callback(http_server.stop)
            if (console := self._console) is not None:
                self._console = None
                stack.callback(console.close)
            if (router := self._router) is not None:
                self._router = None
                stack.callback(end_process, router)

    def alive(self) -> bool:
        """Return whether ``mavp2p``, ``mediamtx``, the HTTP server, the advertiser, and every encoder are running."""
        running = all(p is not None and p.poll() is None for p in (self._router, self._mediamtx))
        encoders = all(encoder.alive() for _, encoder, _ in self._cameras.values())
        return (
            running
            and encoders
            and self._advertiser is not None
            and self._advertiser.alive()
            and self._http is not None
            and self._http.alive()
        )


def _await_server(process: subprocess.Popen[Any], name: str, port: int, log: Path) -> None:
    """Wait until ``process`` listens on ``port`` or fails within :data:`START_TIMEOUT`.

    Raises:
        RuntimeError: ``process`` exited early or never answered on ``port``; the message names ``log``.
    """
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{name} exited with code {process.returncode} at its start; see {log}")
        if _answers(port):
            return
        time.sleep(0.1)
    raise RuntimeError(f"{name}'s server never answered on port {port} in {START_TIMEOUT:g} s; see {log}")


def binary(pin: PeerPin, *, cache: Path | None = None) -> Path:
    """Resolve the ``mavp2p`` binary from ``pin``, downloading and verifying it on first use."""
    _check_platform_mavp2p(pin.ref, pin.source)
    return _binary(pin.ref, "mavp2p", cache=cache)


def _mediamtx_ref(pin: PeerPin) -> str:
    """Return the active platform's ``mediamtx`` reference from ``pin.artifacts`` or shipped ``pin.ref``."""
    if _is_darwin_arm64():
        if darwin_ref := pin.artifacts.get(MEDIAMTX_DARWIN_ARM64_ARTIFACT):
            return darwin_ref
        if override_ref := pin.artifacts.get(MEDIAMTX_ARTIFACT):
            return override_ref
        return _shipped_mediamtx()
    return pin.artifacts.get(MEDIAMTX_ARTIFACT) or _shipped_mediamtx()


def mediamtx_binary(pin: PeerPin, *, cache: Path | None = None) -> Path:
    """Resolve the ``mediamtx`` binary from ``pin.artifacts``, falling back to the shipped ``pin.ref`` entry."""
    ref = _mediamtx_ref(pin)
    _check_platform_mediamtx(ref, pin.source)
    return _binary(ref, MEDIAMTX_ARTIFACT, cache=cache)


def prepare(pin: PeerPin | None = None, *, cache: Path | None = None) -> tuple[Path, Path]:
    """Download and verify both ``mavp2p`` and ``mediamtx`` outside a run's startup budget."""
    candidate = pin if pin is not None else pins.resolve(NAME)
    if candidate is None:
        raise ValueError(
            f"no source pins the companion peer: `pins.{NAME}` in nexus.catalog.yaml, NexusPlugin.pins, "
            f"or {pins.variable(NAME)}, "
            "names the mavp2p it runs"
        )
    resolved = check_pin(candidate)
    return binary(resolved, cache=cache), mediamtx_binary(resolved, cache=cache)


def _binary(ref: str, program: str, *, cache: Path | None = None) -> Path:
    """Resolve ``program`` from a local executable path or a cached ``<URL>@<sha256>`` archive."""
    if not _is_archive_ref(ref):
        return Path(os.path.abspath(Path(ref).expanduser()))
    url, _, sha = ref.rpartition("@")
    root = cache if cache is not None else cache_dir()
    folder = root / sha
    root.mkdir(parents=True, exist_ok=True)
    # Runs share the cache directory, so coordinate each pin download under one advisory file lock.
    with open(root / f"{sha}.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = folder / program
        if not (target.is_file() and os.access(target, os.X_OK)):
            _fetch(url, sha, folder, program, root=root)
    return folder / program


def _fetch(url: str, sha: str, folder: Path, program: str, *, root: Path) -> None:
    """Download an archive from the given URL, verify its sha256 against ``sha``, and unpack ``program`` into ``folder``.

    Uses partial temporary names before replacing ``folder`` so an interrupted download leaves no corrupt cache.
    """
    archive = root / f"{sha}.tar.gz.partial"
    staging = root / f"{sha}.partial"
    logger.info(f"fetching {program} {url} -> {folder} (once per pin) ...")
    try:
        if urlparse(url).scheme == "https":
            with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT) as response, open(archive, "wb") as sink:
                shutil.copyfileobj(response, sink)
        else:
            shutil.copyfile(urllib.request.url2pathname(urlparse(url).path), archive)
    except Exception as exc:
        archive.unlink(missing_ok=True)
        raise RuntimeError(f"fetching {program} {url} failed: {exc}") from exc
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != sha:
        archive.unlink(missing_ok=True)
        raise RuntimeError(f"{program} {url} has sha256 {digest}, and the pin names {sha}")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(staging, filter="data")
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        archive.unlink(missing_ok=True)
    extracted = staging / program
    if not (extracted.is_file() and os.access(extracted, os.X_OK)):
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(f"{program} {url} holds no executable {program} binary at its top")
    if folder.exists():
        shutil.rmtree(folder)
    os.replace(staging, folder)


__all__ = [
    "BAUD",
    "FETCH_TIMEOUT",
    "FRAMERATE_WINDOW",
    "HOST",
    "IDLE_TIMEOUT",
    "LINE",
    "MEDIAMTX_ARTIFACT",
    "MEDIAMTX_DARWIN_ARM64_ARTIFACT",
    "NAME",
    "PUSH_HOST",
    "PUSH_PORT",
    "SIGNAL",
    "START_TIMEOUT",
    "Companion",
    "binary",
    "cache_dir",
    "check_pin",
    "command",
    "mediamtx_binary",
    "prepare",
]
