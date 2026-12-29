"""Tests for the generic host companion peer: schema, pin resolution, camera advertiser, encoder, and live routing.

Unit tests cover ``NexusCompanionAPI`` registration, multi-artifact ``pin.ref`` validation, port allocation,
``clock = "free"`` enforcement, MAVLink camera discovery, and ``Encoder`` newest-wins frame delivery. Live
integration tests run real ``mavp2p`` and ``mediamtx`` processes on CPU against local fixture Universal Scene
Description (USD) files with a stand-in autopilot peer and synthetic cameras, verifying direct and proxied
Ground Control Station (GCS) links, link fault injection, User Datagram Protocol (UDP) push, unproxied
Real Time Streaming Protocol (RTSP) publish rules, instance bumping, and clean teardown.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import platform
import re
import select
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tarfile
import threading
import time
import tty
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pytest
import warp as wp
from pxr import Usd
from pymavlink.dialects.v20 import common as mavlink2

import nexus_uav as nx
import nexus_uav._src.build.launch as launch_builder
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.locks import is_push_port_claimed, try_claim_push_port
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.peers import pins
from nexus_uav._src.peers.companion import GCS_PORT, HTTP_PORT, RTSP_PORT, CompanionFake, runner
from nexus_uav._src.peers.companion import camera as camera_mod
from nexus_uav._src.peers.companion.camera import (
    COMPONENT,
    Advertiser,
    Encoder,
    encoded_dimensions,
    encoder_command,
    mediamtx_config,
    resolve_overlay_clock,
    select_codec,
)
from nexus_uav._src.peers.companion.fake import CompanionFake as CompanionFakeFromModule
from nexus_uav._src.peers.companion.http_server import (
    CAMERA_PARAMS,
    CameraHttpServer,
    pack_param_value,
    unpack_param_value,
)
from nexus_uav._src.peers.companion.media import TlogWriter, burn_clock, format_utc_timestamp, write_png
from nexus_uav._src.peers.companion.runner import Companion
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.serial import SerialLink
from nexus_uav._src.usd import peer_names
from tests.usd import sensor_vehicle as sv

GCS_SYSID = 255  # MAVLink system id used by ground stations
CAM0_COMP = mavlink2.MAV_COMP_ID_CAMERA  # 100
CAM1_COMP = mavlink2.MAV_COMP_ID_CAMERA2  # 101
LOCAL_EXEC = sys.executable  # portable executable binary present on both Linux and macOS

_RTSP_SDP = (
    b"v=0\r\n"
    b"o=- 0 0 IN IP4 127.0.0.1\r\n"
    b"s=probe\r\n"
    b"c=IN IP4 0.0.0.0\r\n"
    b"t=0 0\r\n"
    b"m=video 0 RTP/AVP 96\r\n"
    b"a=rtpmap:96 H264/90000\r\n"
    b"a=control:trackID=0\r\n"
)


class _StandInController(nx.Component):
    """Stand-in controller emitting zero rotor commands on each tick."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.controls = nx.Signal("controls", wp.float32, shape=(1, 4))

    def stages(self):
        def exchange(tick):
            self.controls.write(np.zeros((1, 4), dtype=np.float32))
            return True

        return [nx.Stage("exchange", "host", exchange, writes=(self.controls,))]


class _StandInCamera(nx.Component):
    """Synthetic CPU camera writing blank color frames at its configured rate without a renderer."""

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(ctx.model, ctx.prim_path, seed=ctx.seed, **attrs)

    def __init__(self, model, path, *, seed=0, width=320, height=240, rate=24.0, **run):
        super().__init__()
        self.camera = nx.Signal("camera", nx.Image)
        self._pixels = np.zeros((int(height), int(width), 3), dtype=np.uint8)
        self._period = 1.0 / float(rate)
        self._due = 0.0

    def stages(self):
        def render(tick):
            if tick.t.sim_time + 1e-9 >= self._due:
                self._due += self._period
                self.camera.write(nx.Image(tick.t.sim_time, self._pixels))
            return True

        return [nx.Stage("camera", "host", render, writes=(self.camera,))]


class _GreenCamera(_StandInCamera):
    """Synthetic CPU camera writing bright green color frames for end-to-end streaming verification."""

    def __init__(self, model, path, **kwargs):
        super().__init__(model, path, **kwargs)
        self._pixels[:, :] = (10, 220, 30)


class _DelayedCam0(_StandInCamera):
    """Stand-in camera whose first camera writes its first frame after the second camera."""

    def __init__(self, model, path, **kwargs):
        super().__init__(model, path, **kwargs)
        if str(path).endswith("/Cam0"):
            self._due = 0.25


class _StandInAutopilot:
    """Stand-in autopilot peer that answers GCS heartbeats over the companion serial link."""

    name = "px4_sitl"
    clock = "stepped"

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(**attrs, serial=dict(ctx.serial))

    def __init__(self, *, serial=(), **run):
        self.serial = dict(serial)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def check_pin(pin):
        return pin

    def start(self) -> None:
        path = self.serial.get("Companion")
        if path:
            self._thread = threading.Thread(target=self._serve, args=(path,), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def alive(self) -> bool:
        return not self._stop.is_set()

    def _serve(self, path: str) -> None:
        fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
        tty.setraw(fd)
        mav = mavlink2.MAVLink(os.fdopen(fd, "wb", buffering=0, closefd=False), srcSystem=1, srcComponent=1)
        try:
            while not self._stop.is_set():
                if not select.select([fd], [], [], 0.1)[0]:
                    continue
                for msg in mav.parse_buffer(os.read(fd, 65536)) or []:
                    if msg.get_type() == "HEARTBEAT" and msg.get_srcSystem() == GCS_SYSID:
                        mav.heartbeat_send(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0)
        except OSError:
            pass
        finally:
            os.close(fd)


def _companion_scope(*camera_prims: str, overlay_clock: bool = False) -> str:
    """Author a ``Companion`` scope wired to ``Px4Sitl`` and any given camera prim paths."""
    rels = [f"        rel nexus:serial:autopilot = <{sv.PX4_PRIM}>"]
    if overlay_clock:
        rels.append("        bool nexus:overlayClock = true")
    if camera_prims:
        targets = ", ".join(f"<{path}>" for path in camera_prims)
        rels.append(f"        rel nexus:inputs:camera = [{targets}]")
    body = "\n".join(rels)
    return f'    def Scope "Companion" (\n        prepend apiSchemas = ["NexusCompanionAPI"]\n    )\n    {{\n{body}\n    }}\n'


def _clear_companion_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear companion environment overrides so unit tests start from a clean environment."""
    for var in ("NEXUS_COMPANION_REF", "NEXUS_COMPANION_ENCODER", "NEXUS_COMPANION_HOST", "NEXUS_COMPANION_CLOCK"):
        monkeypatch.delenv(var, raising=False)


def _prepare_live_companion_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prepare env for live ``mavp2p`` and ``mediamtx`` tests; on macOS keep a local ``NEXUS_COMPANION_REF``."""
    for var in ("NEXUS_COMPANION_ENCODER", "NEXUS_COMPANION_HOST", "NEXUS_COMPANION_CLOCK"):
        monkeypatch.delenv(var, raising=False)
    if sys.platform == "darwin":
        if not os.environ.get("NEXUS_COMPANION_REF"):
            pytest.skip("set NEXUS_COMPANION_REF to a local mavp2p binary to run live companion tests on macOS")
    else:
        monkeypatch.delenv("NEXUS_COMPANION_REF", raising=False)


def _vehicle_with_companion(
    tmp_path: Path, cameras: tuple[str, ...] = (), *, rate: float = 24.0, overlay_clock: bool = False
) -> str:
    """Write a local fixture vehicle declaring ``Px4Sitl``, ``Companion``, and optional cameras."""
    body_prims = "".join(
        sv.prim(
            name,
            "NexusCameraAPI",
            f"int nexus:width = 320\nint nexus:height = 240\nfloat nexus:rate = {rate:g}",
            kind="Camera",
        )
        for name in cameras
    )
    camera_paths = tuple(f"{sv.BODY}/{name}" for name in cameras)
    return sv.vehicle(
        tmp_path, body=body_prims, root=_companion_scope(*camera_paths, overlay_clock=overlay_clock), px4=True
    )


def _listening(port: int) -> bool:
    """Return whether a Transmission Control Protocol (TCP) server answers on loopback ``port``."""
    with socket.socket() as sock:
        sock.settimeout(1.0)
        return sock.connect_ex(("127.0.0.1", port)) == 0


@contextlib.contextmanager
def _held(port: int):
    """Bind and listen on all interfaces for ``port`` until the block exits."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", port))
        sock.listen()
        yield


def _lan_address() -> str | None:
    """Return a non-loopback Local Area Network (LAN) IPv4 address for this host, or ``None``."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))
        except OSError:
            return None
        address = sock.getsockname()[0]
    return None if address.startswith("127.") else address


def _hears_autopilot(port: int, timeout: float = 10.0) -> bool:
    """Return whether a TCP ground station on ``port`` hears an autopilot heartbeat."""
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
    except OSError:
        return False
    with sock:
        out = sock.makefile("wb", buffering=0)
        mav = mavlink2.MAVLink(out, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                mav.heartbeat_send(mavlink2.MAV_TYPE_GCS, mavlink2.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                if not select.select([sock], [], [], 0.3)[0]:
                    continue
                data = sock.recv(65536)
            except OSError:
                return False
            if not data:
                return False
            for msg in mav.parse_buffer(data) or []:
                if msg.get_type() == "HEARTBEAT" and msg.autopilot == mavlink2.MAV_AUTOPILOT_PX4:
                    return True
    return False


def _pushed_autopilot(listener: socket.socket, timeout: float) -> tuple[str, int] | None:
    """Return the source address of an autopilot heartbeat received on ``listener``, or ``None``."""
    mav = mavlink2.MAVLink(None)
    deadline = time.monotonic() + timeout
    while (left := deadline - time.monotonic()) > 0:
        if not select.select([listener], [], [], left)[0]:
            break
        data, source = listener.recvfrom(65536)
        for msg in mav.parse_buffer(data) or []:
            if msg.get_type() == "HEARTBEAT" and msg.autopilot == mavlink2.MAV_AUTOPILOT_PX4:
                return source
    return None


def _request_streams(host: str, port: int, expected: int, timeout: float = 15.0) -> tuple[set[int], dict[int, str]]:
    """Query all cameras heard on ``host:port`` for ``CAMERA_INFORMATION`` and ``VIDEO_STREAM_INFORMATION``."""
    info_ids: set[int] = set()
    uris: dict[int, str] = {}
    try:
        sock = socket.create_connection((host, port), timeout=2.0)
    except OSError:
        return info_ids, uris
    asked: set[tuple[int, int]] = set()
    with sock:
        out = sock.makefile("wb", buffering=0)
        mav = mavlink2.MAVLink(out, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and (len(uris) < expected or len(info_ids) < expected):
            mav.heartbeat_send(mavlink2.MAV_TYPE_GCS, mavlink2.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            if not select.select([sock], [], [], 0.3)[0]:
                continue
            data = sock.recv(65536)
            if not data:
                break
            for msg in mav.parse_buffer(data) or []:
                kind = msg.get_type()
                source = (msg.get_srcSystem(), msg.get_srcComponent())
                if kind == "HEARTBEAT" and msg.type == mavlink2.MAV_TYPE_CAMERA and source not in asked:
                    asked.add(source)
                    for wanted in (
                        mavlink2.MAVLINK_MSG_ID_CAMERA_INFORMATION,
                        mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
                    ):
                        mav.command_long_send(*source, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, wanted, 0, 0, 0, 0, 0, 0)
                elif kind == "CAMERA_INFORMATION":
                    info_ids.add(source[1])
                elif kind == "VIDEO_STREAM_INFORMATION":
                    uris[source[1]] = msg.uri
    return info_ids, uris


def _request_running_stream(host: str, port: int, timeout: float = 15.0) -> str | None:
    """Poll MAVLink ``VIDEO_STREAM_INFORMATION`` until ``VIDEO_STREAM_STATUS_FLAGS_RUNNING`` arrives and return URI."""
    try:
        sock = socket.create_connection((host, port), timeout=2.0)
    except OSError:
        return None
    camera_source: tuple[int, int] | None = None
    with sock:
        out = sock.makefile("wb", buffering=0)
        mav = mavlink2.MAVLink(out, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        deadline = time.monotonic() + timeout
        last_ask = 0.0
        while time.monotonic() < deadline:
            mav.heartbeat_send(mavlink2.MAV_TYPE_GCS, mavlink2.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            if camera_source is not None and time.monotonic() - last_ask >= 0.15:
                last_ask = time.monotonic()
                mav.command_long_send(
                    *camera_source,
                    mavlink2.MAV_CMD_REQUEST_MESSAGE,
                    0,
                    mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            if not select.select([sock], [], [], 0.15)[0]:
                continue
            data = sock.recv(65536)
            if not data:
                break
            for msg in mav.parse_buffer(data) or []:
                kind = msg.get_type()
                if kind == "HEARTBEAT" and msg.type == mavlink2.MAV_TYPE_CAMERA and camera_source is None:
                    camera_source = (msg.get_srcSystem(), msg.get_srcComponent())
                elif kind == "VIDEO_STREAM_INFORMATION" and (msg.flags & mavlink2.VIDEO_STREAM_STATUS_FLAGS_RUNNING):
                    return msg.uri
    return None


def _rtsp_status(host: str, port: int, method: str, path: str = "probe") -> str:
    """Return the first RTSP status line answered by ``mediamtx`` on ``host:port``."""
    headers = f"{method} rtsp://{host}:{port}/{path} RTSP/1.0\r\nCSeq: 1\r\n"
    body = _RTSP_SDP if method == "ANNOUNCE" else b""
    if body:
        headers += f"Content-Type: application/sdp\r\nContent-Length: {len(body)}\r\n"
    with socket.create_connection((host, port), timeout=2.0) as sock:
        sock.settimeout(2.0)
        sock.sendall((headers + "\r\n").encode() + body)
        return sock.recv(4096).decode("ascii", errors="replace").splitlines()[0]


@pytest.fixture
def fake_ffmpeg(tmp_path, monkeypatch):
    """Install a shell ``ffmpeg`` stub on ``PATH`` that drains standard input without requiring a GPU."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    script = bin_dir / "ffmpeg"
    script.write_text("#!/bin/sh\nexec cat > /dev/null\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return script


# --- Schema, entry point, pin resolution, and validation ---


def test_companion_schema_and_entry_point_register_peer():
    """``NexusCompanionAPI`` registers its attributes, relationships, peer name, and bundled plugin class."""
    definition = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition("NexusCompanionAPI")
    assert definition is not None
    assert sorted(definition.GetPropertyNames()) == [
        "nexus:inputs:camera",
        "nexus:overlayClock",
        "nexus:serial:autopilot",
    ]
    assert definition.GetAttributeFallbackValue("nexus:overlayClock") is False
    assert peer_names()["NexusCompanionAPI"] == "companion"
    assert Registry().resolve("NexusCompanionAPI") is Companion


def test_shipped_pin_resolves_mavp2p_and_mediamtx_and_passes_check(monkeypatch):
    """The shipped ``pin.ref`` populates ``mavp2p`` and ``mediamtx`` pins and validates on the active OS."""
    monkeypatch.delenv("NEXUS_COMPANION_REF", raising=False)
    pin = pins.resolve("companion")
    assert pin is not None
    assert "mavp2p" in pin.ref
    assert "mediamtx" in pin.artifacts and "mediamtx" in pin.artifacts["mediamtx"]
    assert "mediamtx_darwin_arm64" in pin.artifacts and "darwin_arm64" in pin.artifacts["mediamtx_darwin_arm64"]
    if sys.platform == "darwin":
        with pytest.raises(ValueError, match="NEXUS_COMPANION_REF"):
            runner.check_pin(pin)
    else:
        assert runner.check_pin(pin) is pin


@pytest.mark.parametrize(
    ("ref", "artifacts"),
    [
        (f"https://example.invalid/mavp2p.tar.gz@{'a' * 64}", {}),
        (f"file:///tmp/mavp2p.tar.gz@{'b' * 64}", {"mediamtx": f"file:///tmp/mediamtx.tar.gz@{'c' * 64}"}),
        (LOCAL_EXEC, {"mediamtx": LOCAL_EXEC}),
    ],
    ids=["https-url", "file-url-with-mediamtx", "local-binaries"],
)
def test_check_pin_accepts_valid_refs_and_artifacts(ref, artifacts):
    """``check_pin`` accepts valid archive references and runnable local paths and fills fallback ``mediamtx``."""
    pin = PeerPin(ref=ref, source="test", artifacts=artifacts)
    checked = runner.check_pin(pin)
    assert checked.ref == ref and checked.source == "test"
    if "mediamtx" in artifacts:
        assert checked is pin
    else:
        assert "mediamtx" in checked.artifacts


@pytest.mark.usefixtures("warp_cpu")
def test_check_pin_and_receipt_record_shipped_mediamtx_when_env_overrides_mavp2p(tmp_path, monkeypatch):
    """Overriding ``mavp2p`` via ``NEXUS_COMPANION_REF`` records the effective shipped ``mediamtx`` pin in the receipt."""
    monkeypatch.delenv("NEXUS_COMPANION_REF", raising=False)
    shipped = pins.resolve("companion")
    assert shipped is not None
    active_key = (
        "mediamtx_darwin_arm64"
        if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
        else "mediamtx"
    )
    expected_mediamtx = shipped.artifacts[active_key]

    override = PeerPin(ref=LOCAL_EXEC, source="NEXUS_COMPANION_REF")
    checked = runner.check_pin(override)
    assert checked.artifacts["mediamtx"] == expected_mediamtx

    class _NoStartCompanion(Companion):
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    monkeypatch.setenv("NEXUS_COMPANION_REF", LOCAL_EXEC)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    vehicle = _vehicle_with_companion(tmp_path)
    launch = LaunchConfig.from_dict({"vehicle": vehicle, "scene": sv.SCENE, "runtime": {"device": "cpu", "rtf": 1.0}})
    registry = nx.Registry(
        {
            "NexusPx4SitlAPI": _StandInAutopilot,
            "NexusPx4API_1": _StandInController,
            "NexusCompanionAPI": _NoStartCompanion,
        }
    )
    loop = launch_builder.build_from_launch(launch, components=registry, run_dir=tmp_path / "run")
    try:
        recorded = loop.settings["peers"]["companion"]
    finally:
        loop.close()
    assert recorded["ref"] == LOCAL_EXEC
    assert recorded["source"] == "NEXUS_COMPANION_REF"
    assert recorded["artifacts"]["mediamtx"] == expected_mediamtx


def test_relative_local_binary_override_resolves_to_absolute_path(tmp_path, monkeypatch):
    """A relative local path such as ``./mavp2p`` passes ``check_pin`` and resolves to an absolute path."""
    local_bin = tmp_path / "mavp2p"
    local_bin.write_text("#!/bin/sh\nexit 0\n")
    local_bin.chmod(0o755)
    monkeypatch.chdir(tmp_path)

    pin = PeerPin(ref="./mavp2p", source="NEXUS_COMPANION_REF")
    checked = runner.check_pin(pin)
    resolved = runner.binary(checked)
    assert resolved.is_absolute()
    assert resolved == local_bin.absolute()


@pytest.mark.parametrize(
    ("ref", "artifacts"),
    [
        (f"http://example.invalid/mavp2p.tar.gz@{'a' * 64}", {}),
        ("https://example.invalid/mavp2p.tar.gz@notasha", {}),
        ("", {}),
        ("/no/such/binary/mavp2p", {}),
        (LOCAL_EXEC, {"mediamtx": f"http://example.invalid/mediamtx.tar.gz@{'a' * 64}"}),
        (LOCAL_EXEC, {"mediamtx": "https://example.invalid/mediamtx.tar.gz@short"}),
        (LOCAL_EXEC, {"mediamtx": "/no/such/binary/mediamtx"}),
        (LOCAL_EXEC, {"mediamtx_darwin_arm64": "https://example.invalid/mediamtx.tar.gz@short"}),
    ],
    ids=[
        "http-scheme",
        "bad-sha",
        "empty-ref",
        "missing-binary",
        "bad-mediamtx-scheme",
        "bad-mediamtx-sha",
        "missing-mediamtx-binary",
        "bad-mediamtx-darwin-sha",
    ],
)
def test_check_pin_rejects_invalid_refs_and_artifacts(ref, artifacts):
    """``check_pin`` rejects malformed archive references, unsupported schemes, and missing binaries."""
    pin = PeerPin(ref=ref, source="test-pin", artifacts=artifacts)
    with pytest.raises(ValueError, match="test-pin"):
        runner.check_pin(pin)


def test_check_pin_rejects_directory_and_non_executable_file(tmp_path):
    """``check_pin`` rejects directories and regular files that lack runnable permission."""
    non_exec = tmp_path / "mavp2p"
    non_exec.write_text("not executable")
    non_exec.chmod(0o644)
    for bad in (str(tmp_path), str(non_exec)):
        with pytest.raises(ValueError, match="test-pin"):
            runner.check_pin(PeerPin(ref=bad, source="test-pin"))


def test_mediamtx_binary_falls_back_to_shipped_pin_when_env_overrides_mavp2p(tmp_path, monkeypatch):
    """Overriding ``mavp2p`` via ``NEXUS_COMPANION_REF`` still resolves ``mediamtx`` from the shipped pin."""
    monkeypatch.delenv("NEXUS_COMPANION_REF", raising=False)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path))
    shipped = pins.resolve("companion")
    assert shipped is not None
    active_key = (
        "mediamtx_darwin_arm64"
        if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
        else "mediamtx"
    )
    mediamtx_sha = shipped.artifacts[active_key].rpartition("@")[2]
    cached_bin = tmp_path / "companion" / mediamtx_sha / "mediamtx"
    cached_bin.parent.mkdir(parents=True)
    cached_bin.write_text("#!/bin/sh\n")
    cached_bin.chmod(0o755)

    monkeypatch.setenv("NEXUS_COMPANION_REF", LOCAL_EXEC)
    override_pin = pins.resolve("companion")
    assert override_pin == PeerPin(ref=LOCAL_EXEC, source="NEXUS_COMPANION_REF", artifacts={})
    assert runner.binary(override_pin) == Path(os.path.abspath(LOCAL_EXEC))
    assert runner.mediamtx_binary(override_pin) == cached_bin


def test_file_archive_fetch_verifies_sha_and_unpacks_binary(tmp_path):
    """Fetching a ``file://`` archive verifies its sha256, unpacks the binary, and rejects mismatches."""
    src_bin = tmp_path / "src" / "mavp2p"
    src_bin.parent.mkdir()
    src_bin.write_text("#!/bin/sh\necho ok\n")
    src_bin.chmod(0o755)
    archive = tmp_path / "mavp2p.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(src_bin, arcname="mavp2p")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    cache = tmp_path / "cache"
    good_pin = PeerPin(ref=f"{archive.as_uri()}@{digest}", source="test")
    unpacked = runner.binary(good_pin, cache=cache)
    assert unpacked.is_file() and unpacked.read_text() == "#!/bin/sh\necho ok\n"

    bad_pin = PeerPin(ref=f"{archive.as_uri()}@{'0' * 64}", source="test")
    with pytest.raises(RuntimeError, match="sha256"):
        runner.binary(bad_pin, cache=cache)


def test_stalled_fetch_times_out_and_releases_cache_lock(tmp_path, monkeypatch):
    """A stalled archive download fails within ``FETCH_TIMEOUT`` and releases the cache lock."""
    monkeypatch.setattr(runner, "FETCH_TIMEOUT", 1.0)
    sha = "0" * 64
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        url = f"https://127.0.0.1:{server.getsockname()[1]}/mavp2p.tar.gz"
        pin = PeerPin(ref=f"{url}@{sha}", source="test")
        began = time.monotonic()
        with pytest.raises(RuntimeError, match=re.escape(url)):
            runner.binary(pin, cache=tmp_path)
        elapsed = time.monotonic() - began
    with open(tmp_path / f"{sha}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert elapsed < 5.0


# --- Companion configuration, ports, command, and clock checks ---


def test_companion_ports_artifacts_command_and_validation(tmp_path):
    """``Companion`` numbers ports from its instance, keeps RTSP unproxied, and validates required args."""
    pin = PeerPin(ref=LOCAL_EXEC, source="test")
    peer = Companion(pin=pin, instance=2, log_dir=tmp_path, serial={"autopilot": "/dev/null"})
    assert peer.ports() == {
        "gcs": {"protocol": "tcp", "host": "0.0.0.0", "port": GCS_PORT + 2},
        "rtsp": {"protocol": "tcp", "host": "0.0.0.0", "port": RTSP_PORT + 2, "faultable": False},
        "http": {"protocol": "tcp", "host": "0.0.0.0", "port": HTTP_PORT + 2, "faultable": False},
    }
    assert peer.artifacts() == {
        "companion_console": str(tmp_path / "companion" / "console.log"),
        "companion_mediamtx": str(tmp_path / "companion" / "mediamtx.log"),
        "companion_tlog": str(tmp_path / "companion" / "telemetry.tlog"),
    }
    assert runner.command(Path("mavp2p"), "/dev/pts/7", 3, 40000) == [
        "mavp2p",
        "--hb-disable",
        "--idle-timeout=8760h",
        "serial:/dev/pts/7:921600",
        f"tcps:0.0.0.0:{GCS_PORT + 3}",
        "udpc:127.0.0.1:40000",
        "udpc:127.0.0.1:14550",
    ]
    assert "rtspAddress: :8556" in mediamtx_config(8556)
    nvenc_cmd = encoder_command(1920, 1080, "rtsp://127.0.0.1:8554/cam0")
    assert "-level" not in nvenc_cmd and "3.1" not in nvenc_cmd
    assert nvenc_cmd[nvenc_cmd.index("-framerate") + 1] == "1000"
    assert nvenc_cmd.index("-framerate") < nvenc_cmd.index("-i")
    assert ("-fps_mode" in nvenc_cmd or "-vsync" in nvenc_cmd) and "h264_nvenc" in nvenc_cmd
    sw_cmd = encoder_command(1920, 1080, "rtsp://127.0.0.1:8554/cam0", codec="libx264")
    assert "libx264" in sw_cmd and "-level" not in sw_cmd
    with pytest.raises(ValueError, match="unsupported encoder codec"):
        encoder_command(640, 480, "rtsp://127.0.0.1:8554/cam0", codec="unknown")

    with pytest.raises(ValueError, match="no source pins"):
        Companion(pin=None, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"})
    with pytest.raises(ValueError, match="nexus:serial:autopilot"):
        Companion(pin=pin, instance=0, log_dir=tmp_path, serial={})


@pytest.mark.usefixtures("warp_cpu")
@pytest.mark.parametrize("rtf", [0.0, 2.0])
def test_free_clock_rejects_non_unit_rtf_before_starting_peers(tmp_path, monkeypatch, rtf):
    """Because ``Companion.clock == "free"``, builds at any real-time factor other than 1 fail before starting."""
    monkeypatch.setenv("NEXUS_COMPANION_REF", LOCAL_EXEC)
    vehicle = _vehicle_with_companion(tmp_path)
    registry = nx.Registry({"NexusPx4SitlAPI": _StandInAutopilot, "NexusPx4API_1": _StandInController})
    with pytest.raises(RunError, match="--rtf 1"):
        with nx.Sim(
            vehicle, scene=sv.SCENE, device="cpu", rtf=rtf, registry=registry, run_dir=str(tmp_path / "run")
        ) as sim:
            sim.start()


# --- Advertiser unit tests ---


def _send_and_collect(advertiser: Advertiser, packets: list[bytes], *, want_types: set[str], expected: int = 1):
    """Send raw MAVLink packets to ``advertiser`` over a local UDP socket and collect parsed replies."""
    parser = mavlink2.MAVLink(None)
    parser.robust_parsing = True
    received = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
        router.bind(("127.0.0.1", 0))
        for packet in packets:
            router.sendto(packet, ("127.0.0.1", advertiser.port))
            time.sleep(0.15)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(received) < expected:
            if not select.select([router], [], [], 0.2)[0]:
                continue
            for msg in parser.parse_buffer(router.recv(65536)) or []:
                if msg.get_type() in want_types:
                    received.append(msg)
    return received


def test_advertiser_heartbeats_and_answers_camera_and_stream_info_in_component_order(monkeypatch):
    """``Advertiser`` emits camera heartbeats and answers discovery for cameras 100 and 101 in order."""
    monkeypatch.delenv("NEXUS_COMPANION_HOST", raising=False)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    cam0 = advertiser.add("cam0", 640, 480)
    cam1 = advertiser.add("cam1", 1280, 720)
    assert (cam0.component, cam1.component) == (COMPONENT, COMPONENT + 1)

    advertiser.start()
    try:
        autopilot = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        ground = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        beat = autopilot.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(
            autopilot
        )
        req_cam0_info = ground.command_long_encode(
            1,
            CAM0_COMP,
            mavlink2.MAV_CMD_REQUEST_MESSAGE,
            0,
            mavlink2.MAVLINK_MSG_ID_CAMERA_INFORMATION,
            0,
            0,
            0,
            0,
            0,
            0,
        ).pack(ground)
        req_cam1_stream = ground.command_long_encode(
            1, CAM1_COMP, mavlink2.MAV_CMD_REQUEST_VIDEO_STREAM_INFORMATION, 0, 0, 0, 0, 0, 0, 0, 0
        ).pack(ground)

        replies = _send_and_collect(
            advertiser,
            [beat, req_cam0_info, req_cam1_stream],
            want_types={"HEARTBEAT", "CAMERA_INFORMATION", "VIDEO_STREAM_INFORMATION"},
            expected=4,
        )
    finally:
        advertiser.stop()

    heartbeats = {m.get_srcComponent() for m in replies if m.get_type() == "HEARTBEAT"}
    infos = [m for m in replies if m.get_type() == "CAMERA_INFORMATION"]
    streams = [m for m in replies if m.get_type() == "VIDEO_STREAM_INFORMATION"]
    assert {CAM0_COMP, CAM1_COMP}.issubset(heartbeats)
    assert len(infos) == 1 and infos[0].get_srcComponent() == CAM0_COMP
    assert bytes(infos[0].vendor_name).rstrip(b"\0") == b"nexus"
    assert bytes(infos[0].model_name).rstrip(b"\0") == b"cam0"
    assert (infos[0].resolution_h, infos[0].resolution_v) == (640, 480)
    assert infos[0].flags == (mavlink2.CAMERA_CAP_FLAGS_HAS_VIDEO_STREAM | mavlink2.CAMERA_CAP_FLAGS_CAPTURE_IMAGE)
    assert len(streams) == 1 and streams[0].get_srcComponent() == CAM1_COMP
    assert streams[0].uri == f"rtsp://127.0.0.1:{RTSP_PORT}/cam1"


def test_advertiser_ignores_non_autopilot_sysid_and_survives_malformed_frames_and_nan(monkeypatch):
    """Non-autopilot heartbeats, corrupt checksums, and NaN/fractional request ids leave ``Advertiser`` answering."""
    monkeypatch.delenv("NEXUS_COMPANION_HOST", raising=False)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    advertiser.add("cam0", 320, 240)
    advertiser.start()
    try:
        other = mavlink2.MAVLink(None, srcSystem=42, srcComponent=191)
        autopilot = mavlink2.MAVLink(None, srcSystem=3, srcComponent=1)
        ground = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)

        stray_beat = other.heartbeat_encode(
            mavlink2.MAV_TYPE_ONBOARD_CONTROLLER, mavlink2.MAV_AUTOPILOT_GENERIC, 0, 0, 0
        ).pack(other)
        autopilot_beat = autopilot.heartbeat_encode(
            mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0
        ).pack(autopilot)
        corrupt = bytearray(autopilot_beat)
        corrupt[-1] ^= 0xFF
        nan_req = ground.command_long_encode(
            3, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, float("nan"), 0, 0, 0, 0, 0, 0
        ).pack(ground)
        frac_req = ground.command_long_encode(
            3, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, 269.5, 0, 0, 0, 0, 0, 0
        ).pack(ground)
        valid_req = ground.command_long_encode(
            3,
            CAM0_COMP,
            mavlink2.MAV_CMD_REQUEST_MESSAGE,
            0,
            mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
            0,
            0,
            0,
            0,
            0,
            0,
        ).pack(ground)

        replies = _send_and_collect(
            advertiser,
            [stray_beat, bytes(corrupt), autopilot_beat, nan_req, frac_req, valid_req],
            want_types={"VIDEO_STREAM_INFORMATION"},
            expected=1,
        )
        still_alive = advertiser.alive()
    finally:
        advertiser.stop()

    assert still_alive is True
    assert advertiser.alive() is False
    assert len(replies) == 1
    assert replies[0].get_srcSystem() == 3
    assert replies[0].uri == f"rtsp://127.0.0.1:{RTSP_PORT}/cam0"


def test_advertiser_stop_is_idempotent_and_reports_not_alive():
    """Stopping an ``Advertiser`` ends its responder thread and tolerates repeated calls."""
    advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    advertiser.start()
    assert advertiser.alive() is True
    advertiser.stop()
    advertiser.stop()
    assert advertiser.alive() is False


def test_advertiser_answers_target_system_zero_broadcast_and_ignores_other_systems():
    """``Advertiser`` answers discovery for ``target_system=0`` and its autopilot id, ignoring other systems."""
    advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    advertiser.add("cam0", 320, 240)
    advertiser.start()
    try:
        autopilot = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        ground = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        beat = autopilot.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(
            autopilot
        )
        req_other = ground.command_long_encode(
            2, 0, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_CAMERA_INFORMATION, 0, 0, 0, 0, 0, 0
        ).pack(ground)
        req_bcast = ground.command_long_encode(
            0, 0, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_CAMERA_INFORMATION, 0, 0, 0, 0, 0, 0
        ).pack(ground)
        req_direct = ground.command_long_encode(
            1,
            CAM0_COMP,
            mavlink2.MAV_CMD_REQUEST_MESSAGE,
            0,
            mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
            0,
            0,
            0,
            0,
            0,
            0,
        ).pack(ground)

        replies = _send_and_collect(
            advertiser,
            [beat, req_other, req_bcast, req_direct],
            want_types={"CAMERA_INFORMATION", "VIDEO_STREAM_INFORMATION"},
            expected=2,
        )
    finally:
        advertiser.stop()

    infos = [m for m in replies if m.get_type() == "CAMERA_INFORMATION"]
    streams = [m for m in replies if m.get_type() == "VIDEO_STREAM_INFORMATION"]
    assert len(infos) == 1 and infos[0].get_srcSystem() == 1
    assert len(streams) == 1 and streams[0].get_srcSystem() == 1


@pytest.mark.parametrize(
    ("command_id", "stream_id", "accepted"),
    [
        (mavlink2.MAV_CMD_REQUEST_VIDEO_STREAM_INFORMATION, 0, True),
        (mavlink2.MAV_CMD_REQUEST_VIDEO_STREAM_INFORMATION, 1, True),
        (mavlink2.MAV_CMD_REQUEST_VIDEO_STREAM_INFORMATION, 2, False),
        (mavlink2.MAV_CMD_REQUEST_VIDEO_STREAM_INFORMATION, float("nan"), False),
        (mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, True),
        (mavlink2.MAV_CMD_REQUEST_MESSAGE, 1, True),
        (mavlink2.MAV_CMD_REQUEST_MESSAGE, 2, False),
        (mavlink2.MAV_CMD_REQUEST_MESSAGE, float("nan"), False),
    ],
    ids=[
        "legacy-all",
        "legacy-stream1",
        "legacy-stream2",
        "legacy-nan",
        "reqmsg-all",
        "reqmsg-stream1",
        "reqmsg-stream2",
        "reqmsg-nan",
    ],
)
def test_advertiser_honors_requested_stream_id(command_id, stream_id, accepted):
    """``Advertiser`` answers stream ids 0 and 1 and denies nonexistent or non-integer stream ids."""
    advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    advertiser.add("cam0", 320, 240)
    advertiser.start()
    try:
        autopilot = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        ground = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        beat = autopilot.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(
            autopilot
        )
        if command_id == mavlink2.MAV_CMD_REQUEST_MESSAGE:
            req = ground.command_long_encode(
                1,
                CAM0_COMP,
                command_id,
                0,
                mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
                stream_id,
                0,
                0,
                0,
                0,
                0,
            ).pack(ground)
        else:
            req = ground.command_long_encode(1, CAM0_COMP, command_id, 0, stream_id, 0, 0, 0, 0, 0, 0).pack(ground)

        replies = _send_and_collect(
            advertiser,
            [beat, req],
            want_types={"COMMAND_ACK", "VIDEO_STREAM_INFORMATION"},
            expected=2 if accepted else 1,
        )
    finally:
        advertiser.stop()

    acks = [m for m in replies if m.get_type() == "COMMAND_ACK"]
    streams = [m for m in replies if m.get_type() == "VIDEO_STREAM_INFORMATION"]
    assert len(acks) == 1
    if accepted:
        assert acks[0].result == mavlink2.MAV_RESULT_ACCEPTED
        assert len(streams) == 1 and streams[0].stream_id == 1
    else:
        assert acks[0].result == mavlink2.MAV_RESULT_DENIED
        assert streams == []


# --- Encoder unit tests ---


def test_encoder_drops_stale_frames_and_closes_idempotently(tmp_path):
    """``Encoder`` overwrites unread frames in its newest-wins slot and shuts down cleanly."""
    gate = tmp_path / "gate"
    out_file = tmp_path / "frames.bin"
    # Frame size exceeds the default Linux pipe buffer (64 KiB) so the feeder blocks while the consumer waits.
    side = 256
    frame_bytes = side * side * 3
    script = tmp_path / "slow_ffmpeg.py"
    script.write_text(
        "import os, sys, time\n"
        f"gate = {str(gate)!r}\n"
        f"frame_bytes = {frame_bytes}\n"
        f"out = open({str(out_file)!r}, 'wb', buffering=0)\n"
        "def read_exact(n):\n"
        "    buf = bytearray()\n"
        "    while len(buf) < n:\n"
        "        chunk = sys.stdin.buffer.read(n - len(buf))\n"
        "        if not chunk:\n"
        "            return None\n"
        "        buf.extend(chunk)\n"
        "    return bytes(buf)\n"
        "first = read_exact(frame_bytes)\n"
        "if first is not None:\n"
        "    out.write(bytes([first[0]]))\n"
        "while not os.path.exists(gate):\n"
        "    time.sleep(0.02)\n"
        "while True:\n"
        "    nxt = read_exact(frame_bytes)\n"
        "    if nxt is None:\n"
        "        break\n"
        "    out.write(bytes([nxt[0]]))\n"
        "out.close()\n"
    )
    encoder = Encoder([sys.executable, str(script)], tmp_path / "ffmpeg.log")
    try:
        frame = lambda val: np.full((side, side, 3), val, dtype=np.uint8)  # noqa: E731
        encoder.put(frame(1))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and (not out_file.exists() or out_file.stat().st_size < 1):
            time.sleep(0.02)
        # Frame 2 blocks the feeder inside the pipe write; frames 3 and 4 get overwritten by frame 5 in the slot.
        encoder.put(frame(2))
        time.sleep(0.05)
        encoder.put(frame(3))
        encoder.put(frame(4))
        encoder.put(frame(5))
        time.sleep(0.05)
        gate.touch()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and out_file.stat().st_size < 3:
            time.sleep(0.02)
    finally:
        encoder.close()
        encoder.close()

    received = list(out_file.read_bytes())
    assert received == [1, 2, 5]


def test_encoder_raises_naming_log_when_ffmpeg_exits(tmp_path):
    """When the encoder subprocess exits early, ``Encoder.put`` raises ``RuntimeError`` naming its log."""
    log_path = tmp_path / "ffmpeg.log"
    encoder = Encoder(["/bin/sh", "-c", "echo boom; exit 7"], log_path)
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and encoder._process.poll() is None:
            time.sleep(0.02)
        assert encoder.alive() is False
        with pytest.raises(RuntimeError, match=re.escape(str(log_path))):
            encoder.put(np.zeros((2, 2, 3), dtype=np.uint8))
    finally:
        encoder.close()


@pytest.mark.xdist_group("companion_ports")
def test_companion_alive_and_artifacts_track_encoder_exit_between_frames(tmp_path, monkeypatch):
    """An encoder exiting between frames makes ``Companion.alive`` false and exposes its log in ``artifacts``."""
    if _listening(GCS_PORT) or _listening(RTSP_PORT) or _listening(HTTP_PORT):
        pytest.skip(f"another process holds {GCS_PORT}, {RTSP_PORT}, or {HTTP_PORT} on this machine")

    _prepare_live_companion_env(monkeypatch)
    gate = tmp_path / "die_gate"
    bin_dir = tmp_path / "exit_bin"
    bin_dir.mkdir()
    script = bin_dir / "ffmpeg"
    script.write_text(
        f'#!/bin/sh\ncase " $* " in *" -f null "*) exit 0 ;; esac\n'
        f"while [ ! -f {str(gate)!r} ]; do sleep 0.05; done\nexit 9\n"
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_listener:
        udp_listener.bind(("127.0.0.1", 0))
        monkeypatch.setattr(runner, "PUSH_PORT", udp_listener.getsockname()[1])
        link = SerialLink("test-encoder-liveness", link_name="autopilot")
        pin = runner.check_pin(pins.resolve("companion"))
        peer = Companion(
            pin=pin,
            instance=0,
            log_dir=tmp_path / "run",
            serial={"autopilot": link.ends[0]},
            inputs={"camera": ("cam0",)},
        )
        try:
            peer.start()
            peer.take("camera", "cam0", nx.Image(0.0, np.zeros((16, 16, 3), dtype=np.uint8)))
            assert peer.alive() is True
            assert peer.artifacts()["companion_ffmpeg_cam0"] == str(tmp_path / "run" / "companion" / "ffmpeg-cam0.log")
            gate.touch()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and peer.alive():
                time.sleep(0.05)
            assert peer.alive() is False
        finally:
            peer.stop()
            link.stop()
    assert peer.artifacts()["companion_ffmpeg_cam0"] == str(tmp_path / "run" / "companion" / "ffmpeg-cam0.log")


def test_select_codec_handles_cpu_env_override_and_nvenc_fallback(tmp_path, monkeypatch):
    """``select_codec`` picks ``libx264`` on CPU, honors env overrides, and falls back when ``h264_nvenc`` fails."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_ENCODER_CACHE", {})
    monkeypatch.setattr(camera_mod, "_PASSTHROUGH_CACHE", {})
    monkeypatch.setattr(sys, "platform", "linux")

    assert select_codec("cpu") == "libx264"

    monkeypatch.setenv("NEXUS_COMPANION_ENCODER", "h264_nvenc")
    assert select_codec("cpu") == "h264_nvenc"

    monkeypatch.setenv("NEXUS_COMPANION_ENCODER", "bogus")
    with pytest.raises(ValueError, match="unsupported encoder codec"):
        select_codec("cpu")
    monkeypatch.delenv("NEXUS_COMPANION_ENCODER")

    fail_dir = tmp_path / "fail_bin"
    fail_dir.mkdir()
    fail_ffmpeg = fail_dir / "ffmpeg"
    fail_ffmpeg.write_text("#!/bin/sh\nexit 1\n")
    fail_ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fail_dir}{os.pathsep}{os.environ['PATH']}")
    assert select_codec("cuda") == "libx264"
    assert select_codec(None) == "libx264"

    ok_dir = tmp_path / "ok_bin"
    ok_dir.mkdir()
    ok_ffmpeg = ok_dir / "ffmpeg"
    ok_ffmpeg.write_text("#!/bin/sh\nexit 0\n")
    ok_ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ok_dir}{os.pathsep}{os.environ['PATH']}")
    assert select_codec("cuda") == "h264_nvenc"


def test_advertiser_binds_udp_through_bind_unclaimed_udp(tmp_path, monkeypatch):
    """``Advertiser`` binds its loopback UDP port via ``bind_unclaimed_udp`` and avoids claimed push ports."""
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    calls: list[str] = []
    real_bind = camera_mod.bind_unclaimed_udp

    def _spy_bind(host: str, **kwargs):
        calls.append(host)
        return real_bind(host, **kwargs)

    monkeypatch.setattr(camera_mod, "bind_unclaimed_udp", _spy_bind)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        claimed_port = probe.getsockname()[1]
    claim = try_claim_push_port(claimed_port)
    assert claim is not None
    advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    try:
        assert calls == ["127.0.0.1"]
        assert advertiser.port != claimed_port
        assert not is_push_port_claimed(advertiser.port)
    finally:
        advertiser.stop()
        claim.release()


def test_advertiser_gates_running_flag_on_stream_readiness():
    """``VIDEO_STREAM_INFORMATION`` rechecks readiness each request so losing a publisher clears ``RUNNING``."""
    ready = [False]
    advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, stream_ready=lambda _port, _mount: ready[0])
    advertiser.add("cam0", 320, 240)
    advertiser.start()
    try:
        autopilot = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        ground = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        beat = autopilot.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(
            autopilot
        )
        req = ground.command_long_encode(
            1,
            CAM0_COMP,
            mavlink2.MAV_CMD_REQUEST_MESSAGE,
            0,
            mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
            0,
            0,
            0,
            0,
            0,
            0,
        ).pack(ground)

        before = _send_and_collect(advertiser, [beat, req], want_types={"VIDEO_STREAM_INFORMATION"}, expected=1)
        ready[0] = True
        while_ready = _send_and_collect(advertiser, [req], want_types={"VIDEO_STREAM_INFORMATION"}, expected=1)
        ready[0] = False
        after_loss = _send_and_collect(advertiser, [req], want_types={"VIDEO_STREAM_INFORMATION"}, expected=1)
    finally:
        advertiser.stop()

    assert len(before) == 1 and before[0].flags == 0
    assert len(while_ready) == 1 and while_ready[0].flags == mavlink2.VIDEO_STREAM_STATUS_FLAGS_RUNNING
    assert len(after_loss) == 1 and after_loss[0].flags == 0


def test_advertiser_and_companion_honor_advertise_host_and_env_including_ipv6(monkeypatch):
    """Explicit ``advertise_host`` and ``NEXUS_COMPANION_HOST`` override ``/proc/net`` host detection."""
    monkeypatch.setattr(camera_mod, "uri_host", lambda _ports: (_ for _ in ()).throw(AssertionError("unexpected call")))

    monkeypatch.setenv("NEXUS_COMPANION_HOST", "10.20.30.40")
    adv_env = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    try:
        cam = adv_env.add("cam0", 320, 240)
        assert adv_env.uri(cam) == f"rtsp://10.20.30.40:{RTSP_PORT}/cam0"
    finally:
        adv_env.stop()

    monkeypatch.setenv("NEXUS_COMPANION_HOST", "fd00::2")
    adv_v6_env = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    try:
        cam = adv_v6_env.add("cam0", 320, 240)
        assert adv_v6_env.uri(cam) == f"rtsp://[fd00::2]:{RTSP_PORT}/cam0"
    finally:
        adv_v6_env.stop()

    for raw in ("fd00::1", "[fd00::1]"):
        adv_explicit = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, advertise_host=raw)
        try:
            cam = adv_explicit.add("cam0", 320, 240)
            assert adv_explicit.uri(cam) == f"rtsp://[fd00::1]:{RTSP_PORT}/cam0"
        finally:
            adv_explicit.stop()


def test_odd_camera_dimensions_pad_for_yuv420p_and_advertise_encoded_size(tmp_path, monkeypatch):
    """Odd camera dimensions pad by one pixel for ``yuv420p`` encoding and advertise the even encoded resolution."""
    assert encoded_dimensions(720, 405) == (720, 406)
    assert encoded_dimensions(721, 405) == (722, 406)
    assert encoded_dimensions(640, 480) == (640, 480)

    even_cmd = encoder_command(640, 480, "rtsp://127.0.0.1:8554/cam0", codec="libx264")
    assert "-vf" not in even_cmd
    odd_cmd = encoder_command(720, 405, "rtsp://127.0.0.1:8554/cam0", codec="libx264")
    assert odd_cmd[odd_cmd.index("-vf") + 1] == "pad=720:406:0:0"

    # Verify Companion.take registers the padded even resolution with Advertiser.
    class _FakeEncoder:
        def __init__(self, argv, log_path):
            self.argv = argv
            self.log_path = log_path

        def put(self, _pixels, *, copy=True):
            pass

        def alive(self):
            return True

        def close(self):
            pass

    monkeypatch.setattr(runner, "Encoder", _FakeEncoder)
    pin = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    peer = Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"}, device="cpu")
    peer._advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    try:
        peer.take("camera", "cam0", nx.Image(0.0, np.zeros((405, 720, 3), dtype=np.uint8)))
        camera, _, _ = peer._cameras["cam0"]
        assert (camera.width, camera.height) == (720, 406)
    finally:
        peer._advertiser.stop()

    if shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None:
        odd_out = tmp_path / "odd.mkv"
        rtsp_flag = odd_cmd.index("-f", odd_cmd.index("-c:v"))
        local_cmd = [*odd_cmd[:rtsp_flag], "-y", str(odd_out)]
        proc = subprocess.Popen(local_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None
        frame = np.full((405, 720, 3), 90, dtype=np.uint8).tobytes()
        for _ in range(3):
            proc.stdin.write(frame)
            proc.stdin.flush()
            time.sleep(0.033)
        proc.stdin.close()
        err = proc.stderr.read()
        proc.wait(timeout=10.0)
        assert proc.returncode == 0, err.decode(errors="replace")
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(odd_out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        stream = json.loads(probe.stdout)["streams"][0]
        assert (stream["width"], stream["height"]) == (720, 406)


def test_companion_framerate_window_stabilizes_decimated_30hz_and_24hz_cadences(tmp_path, monkeypatch):
    """Multi-frame framerate averaging keeps decimated 4 ms sim-tick cadences within 0.5 Hz of 30 Hz and 24 Hz."""

    class _FakeEncoder:
        def __init__(self, argv, log_path):
            self.log_path = log_path

        def put(self, _pixels, *, copy=True):
            pass

        def alive(self):
            return True

        def close(self):
            pass

    monkeypatch.setattr(runner, "Encoder", _FakeEncoder)
    pin = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    pixels = np.zeros((16, 16, 3), dtype=np.uint8)

    for target_hz, pattern in ((30.0, (0.032, 0.032, 0.036)), (24.0, (0.040, 0.044, 0.040, 0.044, 0.040))):
        peer = Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"}, device="cpu")
        peer._advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
        try:
            t = 0.0
            peer.take("camera", "cam0", nx.Image(t, pixels))
            rates: list[float] = []
            for idx in range(30):
                t += pattern[idx % len(pattern)]
                peer.take("camera", "cam0", nx.Image(t, pixels))
                if idx >= 15:
                    rates.append(peer._cameras["cam0"][0].framerate)
            assert all(abs(rate - target_hz) <= 0.5 for rate in rates), (target_hz, rates)
        finally:
            peer._advertiser.stop()


def test_encoder_put_snapshots_pixels_against_caller_mutation(tmp_path):
    """Mutating the caller's array right after ``Encoder.put`` never corrupts bytes written to ``ffmpeg``."""
    gate, out_file, side = tmp_path / "gate", tmp_path / "bounds.bin", 512
    script = tmp_path / "check_snapshot.py"
    script.write_text(
        f"import os, sys, time\ngate, n = {str(gate)!r}, {side * side * 3}\n"
        f"out = open({str(out_file)!r}, 'wb', buffering=0)\n"
        "def read_exact():\n"
        "    buf = bytearray()\n"
        "    while len(buf) < n:\n"
        "        chunk = sys.stdin.buffer.read(n - len(buf))\n"
        "        if not chunk: return None\n"
        "        buf.extend(chunk)\n"
        "    return bytes(buf)\n"
        "if (first := read_exact()) is not None: out.write(bytes([min(first), max(first)]))\n"
        "while not os.path.exists(gate): time.sleep(0.02)\n"
        "while (nxt := read_exact()) is not None: out.write(bytes([min(nxt), max(nxt)]))\n"
        "out.close()\n"
    )
    encoder = Encoder([sys.executable, str(script)], tmp_path / "ffmpeg.log")
    try:
        encoder.put(np.full((side, side, 3), 1, dtype=np.uint8))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and (not out_file.exists() or out_file.stat().st_size < 2):
            time.sleep(0.02)
        # Frame 2 (768 KiB) blocks the feeder inside the pipe write; wait until `_feed` pops it from `_slot`.
        encoder.put(np.full((side, side, 3), 2, dtype=np.uint8))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with encoder._ready:
                if encoder._slot is None:
                    break
            time.sleep(0.005)
        reused = np.full((side, side, 3), 42, dtype=np.uint8)
        encoder.put(reused)
        with encoder._ready:
            assert encoder._slot is not None
        reused.fill(99)
        gate.touch()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and out_file.stat().st_size < 6:
            time.sleep(0.02)
    finally:
        encoder.close()
    assert list(out_file.read_bytes()) == [1, 1, 2, 2, 42, 42]


@pytest.mark.usefixtures("warp_cpu")
def test_companion_validates_codec_and_ffmpeg_eagerly_for_wired_cameras_only(tmp_path, monkeypatch):
    """Wired cameras check codec, ``ffmpeg``, and encoder support at init; router-only skips ``ffmpeg``."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_ENCODER_CACHE", {})
    pin = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    wired = {"pin": pin, "instance": 0, "log_dir": tmp_path, "serial": {"autopilot": "/dev/null"}, "device": "cpu"}

    # Router-only vehicle constructs cleanly without ffmpeg; wired cameras fail eagerly on missing ffmpeg or bad codec.
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    router_only = Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"}, device="cpu")
    assert router_only._components == {}

    with pytest.raises(RunError, match="ffmpeg"):
        Companion(**wired, inputs={"camera": ("cam0",)})
    monkeypatch.setenv("NEXUS_COMPANION_ENCODER", "bogus")
    with pytest.raises(RunError, match="unsupported encoder codec"):
        Companion(**wired, inputs={"camera": ("cam0",)})
    with pytest.raises(RunError, match="unsupported encoder codec"):
        Companion(**wired)
    monkeypatch.delenv("NEXUS_COMPANION_ENCODER")
    with pytest.raises(RunError, match="unsupported encoder codec"):
        Companion(**wired, codec="bogus")

    # Probe feeds one raw rgb24 frame with -fps_mode and no lavfi, falling back to -vsync on older ffmpeg such as 4.4.
    probe_dir = tmp_path / "probe_bin"
    probe_dir.mkdir()
    probe_log = tmp_path / "probe.json"
    probe_ff = probe_dir / "ffmpeg"
    probe_ff.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"open({str(probe_log)!r}, 'w').write(json.dumps({{'argv': sys.argv[1:], 'nbytes': len(sys.stdin.buffer.read())}}))\n"
        "if os.environ.get('REJECT_FPS_MODE') and '-fps_mode' in sys.argv:\n"
        "    sys.exit(1)\n"
        "if os.environ.get('REJECT_VSYNC') and '-vsync' in sys.argv:\n"
        "    sys.exit(1)\n"
        "sys.exit(0)\n"
    )
    probe_ff.chmod(0o755)
    monkeypatch.undo()
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_ENCODER_CACHE", {})
    monkeypatch.setattr(camera_mod, "_PASSTHROUGH_CACHE", {})
    monkeypatch.setenv("PATH", f"{probe_dir}{os.pathsep}{os.environ['PATH']}")
    assert camera_mod._encoder_available("libx264") is True
    probed = json.loads(probe_log.read_text())
    assert probed["nbytes"] == 64 * 64 * 3 and "lavfi" not in probed["argv"]
    assert {"-f", "rawvideo", "-fps_mode", "-enc_time_base"}.issubset(probed["argv"])
    assert "-fps_mode" in encoder_command(64, 64, "rtsp://127.0.0.1:8554/cam0", codec="libx264")

    monkeypatch.setattr(camera_mod, "_ENCODER_CACHE", {})
    monkeypatch.setattr(camera_mod, "_PASSTHROUGH_CACHE", {})
    monkeypatch.setenv("REJECT_FPS_MODE", "1")
    assert camera_mod._encoder_available("libx264") is True
    probed_legacy = json.loads(probe_log.read_text())
    assert probed_legacy["nbytes"] == 64 * 64 * 3 and "lavfi" not in probed_legacy["argv"]
    assert {"-f", "rawvideo", "-vsync", "-enc_time_base"}.issubset(probed_legacy["argv"])
    assert "-fps_mode" not in probed_legacy["argv"]
    legacy_cmd = encoder_command(64, 64, "rtsp://127.0.0.1:8554/cam0", codec="libx264")
    assert "-vsync" in legacy_cmd and "-fps_mode" not in legacy_cmd

    monkeypatch.setattr(camera_mod, "_ENCODER_CACHE", {})
    monkeypatch.setattr(camera_mod, "_PASSTHROUGH_CACHE", {})
    monkeypatch.setenv("REJECT_VSYNC", "1")
    assert camera_mod._encoder_available("libx264") is False
    monkeypatch.delenv("REJECT_FPS_MODE")
    monkeypatch.delenv("REJECT_VSYNC")

    # Even with ffmpeg present, an unavailable explicit encoder fails eagerly before any peer starts.
    fail_dir = tmp_path / "no_vt_bin"
    fail_dir.mkdir()
    fail_ff = fail_dir / "ffmpeg"
    fail_ff.write_text("#!/bin/sh\nexit 1\n")
    fail_ff.chmod(0o755)
    monkeypatch.setattr(camera_mod, "_ENCODER_CACHE", {})
    monkeypatch.setenv("PATH", f"{fail_dir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(RunError, match="h264_videotoolbox"):
        Companion(**wired, inputs={"camera": ("cam0",)}, codec="h264_videotoolbox")

    started: list[bool] = []

    class _GuardedAutopilot(_StandInAutopilot):
        def start(self) -> None:
            started.append(True)
            super().start()

    monkeypatch.setenv("NEXUS_COMPANION_REF", LOCAL_EXEC)
    monkeypatch.setenv("NEXUS_COMPANION_ENCODER", "h264_videotoolbox")
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    launch = LaunchConfig.from_dict(
        {
            "vehicle": _vehicle_with_companion(tmp_path, cameras=("Cam0",)),
            "scene": sv.SCENE,
            "runtime": {"device": "cpu", "rtf": 1.0, "clean": True},
        }
    )
    reg = nx.Registry(
        {"NexusPx4SitlAPI": _GuardedAutopilot, "NexusPx4API_1": _StandInController, "NexusCameraAPI": _StandInCamera}
    )
    with pytest.raises(RunError, match="h264_videotoolbox"):
        launch_builder.build_from_launch(launch, components=reg, run_dir=tmp_path / "run")
    assert started == []
    # Oversize NEXUS_COMPANION_HOST also fails eagerly with RunError before any peer starts or cleans state.
    monkeypatch.delenv("NEXUS_COMPANION_ENCODER")
    monkeypatch.setenv("NEXUS_COMPANION_HOST", "a" * 160)
    with pytest.raises(RunError, match="160-byte"):
        launch_builder.build_from_launch(launch, components=reg, run_dir=tmp_path / "run_host")
    assert started == []


@pytest.mark.parametrize(
    ("mount", "expected_path"),
    [
        ("cam_0.main-1:a~b", "cam_0.main-1:a~b"),
        ("caméra", f"cam-{hashlib.sha256('caméra'.encode()).hexdigest()[:16]}"),
        ("front cam/left", f"cam-{hashlib.sha256(b'front cam/left').hexdigest()[:16]}"),
        ("..", f"cam-{hashlib.sha256(b'..').hexdigest()[:16]}"),
        (
            "机身前方高清可见光防抖云台摄像头",
            f"cam-{hashlib.sha256('机身前方高清可见光防抖云台摄像头'.encode()).hexdigest()[:16]}",
        ),
    ],
    ids=["safe-ascii", "accented", "space-and-slash", "dotdot", "long-multibyte"],
)
def test_unsafe_and_unicode_camera_mounts_hash_to_mediamtx_safe_slugs(tmp_path, monkeypatch, mount, expected_path):
    """Safe mounts stay intact while Unicode, spaces, slashes, dots, and long names hash to MediaMTX-safe slugs."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    uri_host_calls: list[int] = []
    real_uri_host = camera_mod.uri_host

    def _spy_uri_host(ports):
        uri_host_calls.append(1)
        return real_uri_host(ports)

    monkeypatch.setattr(camera_mod, "uri_host", _spy_uri_host)
    requests: list[bytes] = []
    assert camera_mod.rtsp_path(mount) == expected_path
    assert "%" not in expected_path and expected_path.isascii() and len(expected_path) <= camera_mod.MAX_RTSP_PATH_BYTES
    other_long = camera_mod.rtsp_path("机身下方高清可见光防抖云台摄像头")
    assert other_long.isascii() and len(other_long) <= camera_mod.MAX_RTSP_PATH_BYTES and other_long != expected_path

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        rtsp_port = srv.getsockname()[1]

        def _serve() -> None:
            for _ in range(2):
                conn, _ = srv.accept()
                with conn:
                    requests.append(conn.recv(4096))
                    conn.sendall(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n")

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        assert camera_mod._rtsp_stream_ready(rtsp_port, mount) is True

        advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=rtsp_port)
        cam = advertiser.add(mount, 320, 240)
        expected_uri = f"rtsp://127.0.0.1:{rtsp_port}/{expected_path}"
        assert advertiser.uri(cam) == expected_uri and len(expected_uri.encode("ascii")) <= 160
        uri_host_calls.clear()
        advertiser.start()
        try:
            ap = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
            gcs = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
            beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
            req = gcs.command_long_encode(
                1, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
                0, 0, 0, 0, 0, 0,
            ).pack(gcs)  # fmt: skip
            replies = _send_and_collect(advertiser, [beat, req], want_types={"VIDEO_STREAM_INFORMATION"}, expected=1)
        finally:
            advertiser.stop()
        thread.join(timeout=5.0)

    assert len(replies) == 1 and replies[0].uri == expected_uri and len(replies[0].uri.encode("ascii")) <= 160
    assert replies[0].flags == mavlink2.VIDEO_STREAM_STATUS_FLAGS_RUNNING
    assert len(uri_host_calls) == 1
    assert all(req.startswith(f"DESCRIBE {expected_uri} RTSP/1.0\r\n".encode("ascii")) for req in requests)

    seen_argv: list[list[str]] = []
    seen_logs: list[Path] = []

    class _SpyEncoder:
        def __init__(self, argv, log_path):
            seen_argv.append(argv)
            seen_logs.append(log_path)

        def put(self, _pixels, *, copy=True):
            pass

    monkeypatch.setattr(runner, "Encoder", _SpyEncoder)
    pin = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    peer = Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"}, device="cpu")
    peer._advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    try:
        peer.take("camera", mount, nx.Image(0.0, np.zeros((16, 16, 3), dtype=np.uint8)))
    finally:
        peer._advertiser.stop()
    assert seen_argv and seen_argv[0][-1] == f"rtsp://127.0.0.1:{RTSP_PORT}/{expected_path}"
    assert seen_logs and seen_logs[0].name == f"ffmpeg-{expected_path}.log"


def test_advertiser_denies_oversize_uri_without_crashing_and_validates_host(tmp_path, monkeypatch):
    """Oversize stream URIs reply ``MAV_RESULT_DENIED`` without crashing, and bad hosts fail eagerly at init."""
    _clear_companion_env(monkeypatch)
    pin = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    with pytest.raises(ValueError, match="160-byte"):
        Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, advertise_host="a" * 160)
    with pytest.raises(RunError, match="160-byte"):
        Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"}, advertise_host="a" * 160)
    monkeypatch.setenv("NEXUS_COMPANION_HOST", "a" * 160)
    with pytest.raises(RunError, match="160-byte"):
        Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"})
    # Explicit empty advertise_host forces automatic host detection and ignores NEXUS_COMPANION_HOST at init and start.
    auto_peer = Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"}, advertise_host="")
    assert auto_peer._advertise_host == ""
    auto_adv = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, advertise_host=auto_peer._advertise_host)
    try:
        assert auto_adv._advertise_host is None
    finally:
        auto_adv.stop()
    monkeypatch.delenv("NEXUS_COMPANION_HOST")

    # 80-byte host plus 75-byte mount (168-byte URI) exceeds 160 bytes, while "cam0" fits.
    host_80 = "a" * 80
    advertiser = Advertiser(
        gcs_port=GCS_PORT,
        rtsp_port=RTSP_PORT,
        advertise_host=host_80,
        stream_ready=lambda _port, _mount: True,
    )
    advertiser.add("c" * 75, 320, 240)
    advertiser.add("cam0", 320, 240)
    advertiser.start()
    try:
        ap = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        gcs = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
        req_long = gcs.command_long_encode(
            1, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
            0, 0, 0, 0, 0, 0,
        ).pack(gcs)  # fmt: skip
        req_short = gcs.command_long_encode(
            1, CAM1_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_INFORMATION,
            0, 0, 0, 0, 0, 0,
        ).pack(gcs)  # fmt: skip
        denied_replies = _send_and_collect(
            advertiser, [beat, req_long], want_types={"COMMAND_ACK", "VIDEO_STREAM_INFORMATION"}, expected=1
        )
        still_alive = advertiser.alive()
        ok_replies = _send_and_collect(
            advertiser, [req_short], want_types={"COMMAND_ACK", "VIDEO_STREAM_INFORMATION"}, expected=2
        )
    finally:
        advertiser.stop()

    assert still_alive is True
    assert [m.get_type() for m in denied_replies] == ["COMMAND_ACK"]
    assert denied_replies[0].result == mavlink2.MAV_RESULT_DENIED
    acks = [m for m in ok_replies if m.get_type() == "COMMAND_ACK"]
    streams = [m for m in ok_replies if m.get_type() == "VIDEO_STREAM_INFORMATION"]
    assert len(acks) == 1 and acks[0].result == mavlink2.MAV_RESULT_ACCEPTED
    assert len(streams) == 1 and streams[0].uri == f"rtsp://{host_80}:{RTSP_PORT}/cam0"


@pytest.mark.usefixtures("warp_cpu")
def test_companion_fake_wires_into_sim_without_external_binaries(tmp_path, monkeypatch):
    """``CompanionFake`` runs in ``nx.Sim`` at ``rtf=0``, snapshots frames, and filters serial heartbeats."""
    assert CompanionFake is CompanionFakeFromModule and isinstance(CompanionFake(), nx.Peer)
    assert (CompanionFake.name, CompanionFake.clock) == ("companion", "on_request")

    # Frame snapshotting protects recorded frames against caller buffer mutation.
    unit_fake = CompanionFake()
    buf = np.full((4, 4, 3), 77, dtype=np.uint8)
    unit_fake.take("camera", "cam0", nx.Image(1.0, buf))
    unit_fake.take("raw", "cam0", buf)
    buf.fill(11)
    assert int(unit_fake.last[("camera", "cam0")].pixels.min()) == 77
    assert int(unit_fake.last[("raw", "cam0")].min()) == 77

    # Serial heartbeat responder is idempotent on start and ignores non-autopilot heartbeats (component 191).
    serial_link = SerialLink("test-fake-hb-filter", link_name="autopilot")
    hb_fake = CompanionFake(serial={"autopilot": serial_link.ends[0]}, heartbeat=True)
    try:
        hb_fake.start()
        first_thread = hb_fake._thread
        hb_fake.start()
        assert hb_fake._thread is first_thread
        fd = os.open(serial_link.ends[1], os.O_RDWR | os.O_NOCTTY)
        try:
            tty.setraw(fd)
            stray = mavlink2.MAVLink(None, srcSystem=1, srcComponent=191)
            ap = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
            os.write(
                fd,
                stray.heartbeat_encode(
                    mavlink2.MAV_TYPE_ONBOARD_CONTROLLER, mavlink2.MAV_AUTOPILOT_GENERIC, 0, 0, 0
                ).pack(stray),
            )
            time.sleep(0.15)
            assert hb_fake.heartbeats == 0
            os.write(
                fd,
                ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap),
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and hb_fake.heartbeats == 0:
                time.sleep(0.02)
            assert hb_fake.heartbeats == 1
        finally:
            os.close(fd)
    finally:
        hb_fake.stop()
        serial_link.stop()

    _clear_companion_env(monkeypatch)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    created: list[CompanionFake] = []

    class _RecordingFake(CompanionFake):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            created.append(self)

    reg = nx.Registry(
        {
            "NexusPx4SitlAPI": _StandInAutopilot,
            "NexusPx4API_1": _StandInController,
            "NexusCameraAPI": _StandInCamera,
            "NexusCompanionAPI": _RecordingFake.configured(heartbeat=True),
        }
    )
    vehicle = _vehicle_with_companion(tmp_path, cameras=("Cam0",), rate=25.0)
    with nx.Sim(vehicle, scene=sv.SCENE, device="cpu", rtf=0.0, registry=reg, run_dir=str(tmp_path / "run")) as sim:
        sim.start()
        assert "gcs" not in sim.ports and "rtsp" not in sim.ports
        with pytest.raises(KeyError, match="CompanionFake"):
            _ = sim.ports["gcs"]
        for _ in range(15):
            sim.step()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and created[0].heartbeats == 0:
            time.sleep(0.05)

    fake = created[0]
    assert fake.inputs == {"camera": ("cam0",)} and fake.serial_end is not None
    assert fake.received[("camera", "cam0")] >= 1 and fake.last[("camera", "cam0")].pixels.shape == (240, 320, 3)
    assert fake.heartbeats >= 1 and fake.alive() is False


def test_darwin_arm64_pin_resolution_selects_mediamtx_and_guides_local_mavp2p(tmp_path, monkeypatch):
    """Platform-aware pin validation handles inactive local paths and rejects Linux archives on macOS."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path))

    # On Linux, an inactive macOS local path in mediamtx_darwin_arm64 needs no file on disk.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    shipped = pins.resolve("companion")
    assert shipped is not None
    shared_catalog_pin = PeerPin(
        ref=LOCAL_EXEC,
        source="shared-catalog",
        artifacts={
            "mediamtx": shipped.artifacts["mediamtx"],
            "mediamtx_darwin_arm64": "/opt/homebrew/bin/mediamtx",
        },
    )
    assert runner.check_pin(shared_catalog_pin) is shared_catalog_pin

    # Switch to macOS arm64.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")

    darwin_mediamtx = shipped.artifacts["mediamtx_darwin_arm64"]
    cached_darwin = tmp_path / "companion" / darwin_mediamtx.rpartition("@")[2] / "mediamtx"
    cached_darwin.parent.mkdir(parents=True)
    cached_darwin.write_text("#!/bin/sh\n")
    cached_darwin.chmod(0o755)

    with pytest.raises(ValueError, match=r"go install github\.com/bluenviron/mavp2p"):
        runner.check_pin(shipped)
    with pytest.raises(ValueError, match="NEXUS_COMPANION_REF"):
        runner.binary(shipped)

    # Linux-only mediamtx archive without mediamtx_darwin_arm64 fails with guidance on macOS.
    linux_only_mtx = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": shipped.artifacts["mediamtx"]})
    with pytest.raises(ValueError, match="mediamtx_darwin_arm64"):
        runner.check_pin(linux_only_mtx)
    with pytest.raises(ValueError, match="mediamtx_darwin_arm64"):
        runner.mediamtx_binary(linux_only_mtx)

    # Renamed or mirrored URLs carrying the shipped Linux sha256 digests fail on macOS too.
    linux_mavp2p_sha = shipped.ref.rpartition("@")[2]
    linux_mediamtx_sha = shipped.artifacts["mediamtx"].rpartition("@")[2]
    with pytest.raises(ValueError, match="NEXUS_COMPANION_REF"):
        runner.check_pin(PeerPin(ref=f"file:///tmp/mavp2p.tar.gz@{linux_mavp2p_sha}", source="mirror"))
    with pytest.raises(ValueError, match="mediamtx_darwin_arm64"):
        runner.check_pin(
            PeerPin(
                ref=LOCAL_EXEC, source="mirror", artifacts={"mediamtx": f"file:///tmp/mtx.tar.gz@{linux_mediamtx_sha}"}
            )
        )

    local_override = PeerPin(ref=LOCAL_EXEC, source="NEXUS_COMPANION_REF")
    checked = runner.check_pin(local_override)
    assert checked.artifacts["mediamtx"] == darwin_mediamtx
    assert runner.mediamtx_binary(local_override) == cached_darwin
    assert runner.mediamtx_binary(checked) == cached_darwin

    both = PeerPin(ref=LOCAL_EXEC, source="test", artifacts=shipped.artifacts)
    assert runner.check_pin(both) is both and runner.mediamtx_binary(both) == cached_darwin

    explicit = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    assert runner.check_pin(explicit) is explicit and runner.mediamtx_binary(explicit) == Path(
        os.path.abspath(LOCAL_EXEC)
    )


def test_darwin_select_codec_and_videotoolbox_encoder_command(tmp_path, monkeypatch):
    """On macOS, ``select_codec("cpu")`` and ``Companion.from_usd`` auto-select ``h264_videotoolbox``."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_ENCODER_CACHE", {})
    monkeypatch.setattr(sys, "platform", "darwin")

    vt_cmd = encoder_command(1280, 720, "rtsp://127.0.0.1:8554/cam0", codec="h264_videotoolbox")
    idx = vt_cmd.index("-c:v")
    assert vt_cmd[idx : idx + 6] == ["-c:v", "h264_videotoolbox", "-realtime", "1", "-profile:v", "baseline"]

    for name, exit_code, expected in (("vt_ok", 0, "h264_videotoolbox"), ("vt_fail", 1, "libx264")):
        bin_dir = tmp_path / name
        bin_dir.mkdir()
        ff = bin_dir / "ffmpeg"
        ff.write_text(f'#!/bin/sh\ncase " $* " in *" h264_videotoolbox "*) exit {exit_code} ;; esac\nexit 0\n')
        ff.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        assert select_codec("cpu") == expected
        assert select_codec(None) == expected

        ctx = nx.BuildContext(
            pin=PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC}),
            run_instance=0,
            run_dir=tmp_path / f"run_{name}",
            serial={"autopilot": "/dev/null"},
            inputs={"camera": ("/vehicle/body/Cam0",)},
            device="cpu",
        )
        peer = Companion.from_usd(ctx, {})
        assert peer._resolve_codec() == expected

    # Explicit codec and env overrides still force libx264 on macOS even when VideoToolbox succeeds.
    ok_dir = tmp_path / "vt_ok"
    monkeypatch.setenv("PATH", f"{ok_dir}{os.pathsep}{os.environ['PATH']}")
    assert select_codec("cpu", preferred="libx264") == "libx264"
    monkeypatch.setenv("NEXUS_COMPANION_ENCODER", "libx264")
    assert select_codec("cpu") == "libx264"
    monkeypatch.delenv("NEXUS_COMPANION_ENCODER")


def test_darwin_local_addresses_parses_lsof_and_falls_back_when_missing(monkeypatch):
    """On macOS, ``_local_addresses`` queries ``lsof`` and falls back to ``127.0.0.1`` when ``lsof`` is missing."""
    monkeypatch.setattr(sys, "platform", "darwin")
    calls: list[list[str]] = []
    lsof_stdout = (
        "p1234\nf10\n"
        "n127.0.0.1:5790->127.0.0.1:55111\n"
        "n10.0.0.42:5790->10.0.0.99:54321\n"
        "n10.0.0.99:54322->10.0.0.42:5790\n"
        "n[fd00::7]:5790->[fd00::8]:50000\n"
        "n[::ffff:192.168.1.9]:5790->[::ffff:192.168.1.2]:50001\n"
    )

    def _fake_run(argv, **_kwargs):
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout=lsof_stdout, stderr="")

    monkeypatch.setattr(camera_mod.subprocess, "run", _fake_run)
    assert list(camera_mod._local_addresses(5790)) == ["127.0.0.1", "10.0.0.42", "fd00::7", "192.168.1.9"]
    assert calls == [["lsof", "-nP", "-iTCP:5790", "-sTCP:ESTABLISHED", "-F", "n"]]
    assert camera_mod.uri_host(5790) == "10.0.0.42"

    # A timeout or failure on one port still inspects remaining ports.
    def _timeout_first(argv, **_kwargs):
        if "-iTCP:5790" in argv:
            raise subprocess.TimeoutExpired(argv, 2.0)
        return subprocess.CompletedProcess(argv, 0, stdout="n10.0.0.42:5791->10.0.0.99:54321\n", stderr="")

    monkeypatch.setattr(camera_mod.subprocess, "run", _timeout_first)
    assert camera_mod.uri_host((5790, 5791)) == "10.0.0.42"

    monkeypatch.setattr(
        camera_mod.subprocess, "run", lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("lsof"))
    )
    assert camera_mod.uri_host(5790) == "127.0.0.1"


# --- Live mavp2p + mediamtx integration tests on CPU ---


@pytest.mark.xdist_group("companion_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_live_companion_bridges_gcs_faults_udp_push_cameras_and_unproxied_rtsp(tmp_path, monkeypatch, fake_ffmpeg):
    """A CPU run with ``NexusCompanionAPI`` routes GCS TCP, link faults, UDP push, two cameras, and RTSP cleanly."""
    if _listening(GCS_PORT) or _listening(RTSP_PORT) or _listening(HTTP_PORT):
        pytest.skip(f"another process holds {GCS_PORT}, {RTSP_PORT}, or {HTTP_PORT} on this machine")

    _prepare_live_companion_env(monkeypatch)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    vehicle = _vehicle_with_companion(tmp_path, cameras=("Cam0", "Cam1"))
    registry = nx.Registry(
        {
            "NexusPx4SitlAPI": _StandInAutopilot,
            "NexusPx4API_1": _StandInController,
            "NexusCameraAPI": _DelayedCam0,
        }
    )

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_listener:
        udp_listener.bind(("127.0.0.1", 0))
        monkeypatch.setattr(runner, "PUSH_PORT", udp_listener.getsockname()[1])

        with nx.Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            rtf=1.0,
            registry=registry,
            run_dir=str(tmp_path / "run"),
        ) as sim:
            sim.start()
            ports = dict(sim.ports)
            gcs_entry = ports.get("gcs")
            rtsp_entry = ports.get("rtsp")
            assert gcs_entry is not None and gcs_entry["protocol"] == "tcp" and gcs_entry["host"] == "0.0.0.0"
            proxy_port = gcs_entry["port"]
            assert isinstance(proxy_port, int) and proxy_port > 0 and proxy_port != GCS_PORT
            assert rtsp_entry == {"protocol": "tcp", "host": "0.0.0.0", "port": RTSP_PORT, "faultable": False}

            # Direct TCP 5790 and proxied GCS port both bridge to the stand-in autopilot.
            assert _hears_autopilot(GCS_PORT)
            assert _hears_autopilot(proxy_port)

            # Link fault injection cuts and restores the proxied GCS port.
            sim.inject("gcs", "off")
            assert not _hears_autopilot(proxy_port, timeout=1.5)
            sim.inject("gcs", "ok")
            assert _hears_autopilot(proxy_port)

            # Isolated UDP push listener hears the autopilot and reaches it back through mavp2p.
            mav = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
            beat = mav.heartbeat_encode(mavlink2.MAV_TYPE_GCS, mavlink2.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            router_addr = None
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as client:
                deadline = time.monotonic() + 10.0
                while router_addr is None and time.monotonic() < deadline:
                    client.sendall(beat.pack(mav))
                    router_addr = _pushed_autopilot(udp_listener, timeout=0.4)
            assert router_addr is not None
            drain_until = time.monotonic() + 2.0
            while time.monotonic() < drain_until and _pushed_autopilot(udp_listener, timeout=0.25):
                pass
            answered = None
            deadline = time.monotonic() + 10.0
            while answered is None and time.monotonic() < deadline:
                udp_listener.sendto(beat.pack(mav), router_addr)
                answered = _pushed_autopilot(udp_listener, timeout=0.4)
            assert answered == router_addr

            # Step past Cam0's delay (0.25 s) so Cam1 frames arrive first, verifying authored order pins 100 and 101.
            sim.sleep(0.4)
            info_ids, uris = _request_streams("127.0.0.1", GCS_PORT, expected=2)
            assert info_ids == {CAM0_COMP, CAM1_COMP}
            assert uris == {
                CAM0_COMP: f"rtsp://127.0.0.1:{RTSP_PORT}/cam0",
                CAM1_COMP: f"rtsp://127.0.0.1:{RTSP_PORT}/cam1",
            }

            # Connecting from the host's LAN address through the proxied `gcs` port alone advertises the LAN URI.
            lan = _lan_address()
            if lan is not None:
                _, proxied_lan_uris = _request_streams(lan, proxy_port, expected=2)
                assert proxied_lan_uris == {
                    CAM0_COMP: f"rtsp://{lan}:{RTSP_PORT}/cam0",
                    CAM1_COMP: f"rtsp://{lan}:{RTSP_PORT}/cam1",
                }

            # Unproxied RTSP allows loopback ANNOUNCE and blocks LAN ANNOUNCE while allowing LAN DESCRIBE.
            assert _rtsp_status("127.0.0.1", RTSP_PORT, "ANNOUNCE").startswith("RTSP/1.0 200")
            if lan is not None:
                assert _rtsp_status(lan, RTSP_PORT, "ANNOUNCE").startswith("RTSP/1.0 401")
                assert _rtsp_status(lan, RTSP_PORT, "DESCRIBE").startswith("RTSP/1.0 404")

    # Teardown releases served ports cleanly.
    assert not _listening(GCS_PORT)
    assert not _listening(RTSP_PORT)
    assert not _listening(HTTP_PORT)


@pytest.mark.xdist_group("companion_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_live_companion_bumps_instance_when_base_port_is_busy(tmp_path, monkeypatch):
    """When port 5790 is busy, the companion run claims instance 1 and serves 5791, 8555, and 8081."""
    if _listening(GCS_PORT) or _listening(GCS_PORT + 1) or _listening(RTSP_PORT + 1) or _listening(HTTP_PORT + 1):
        pytest.skip("companion instance 0 or 1 ports are busy on this machine")

    _prepare_live_companion_env(monkeypatch)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    vehicle = _vehicle_with_companion(tmp_path)
    registry = nx.Registry({"NexusPx4SitlAPI": _StandInAutopilot, "NexusPx4API_1": _StandInController})

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_listener:
        udp_listener.bind(("127.0.0.1", 0))
        monkeypatch.setattr(runner, "PUSH_PORT", udp_listener.getsockname()[1])
        with _held(GCS_PORT):
            with nx.Sim(
                vehicle,
                scene=sv.SCENE,
                device="cpu",
                rtf=1.0,
                registry=registry,
                run_dir=str(tmp_path / "run"),
            ) as sim:
                sim.start()
                ports = dict(sim.ports)
                proxy_port = ports["gcs"]["port"]
                assert proxy_port not in (GCS_PORT, GCS_PORT + 1)
                assert ports["rtsp"] == {
                    "protocol": "tcp",
                    "host": "0.0.0.0",
                    "port": RTSP_PORT + 1,
                    "faultable": False,
                }
                assert ports["http"] == {
                    "protocol": "tcp",
                    "host": "0.0.0.0",
                    "port": HTTP_PORT + 1,
                    "faultable": False,
                }
                assert _hears_autopilot(GCS_PORT + 1)
                assert _hears_autopilot(proxy_port)
                assert urlparse(f"rtsp://127.0.0.1:{ports['rtsp']['port']}/cam0").port == RTSP_PORT + 1

    assert not _listening(GCS_PORT + 1)
    assert not _listening(RTSP_PORT + 1)
    assert not _listening(HTTP_PORT + 1)


@pytest.mark.xdist_group("companion_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_live_rtsp_software_stream_delivers_playable_30hz_video_and_encodes_1080p(tmp_path, monkeypatch):
    """``nx.Sim(device='cpu')`` naturally selects ``libx264``, gates readiness on MAVLink, and streams 30 Hz video."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required for real RTSP streaming verification")
    if _listening(GCS_PORT) or _listening(RTSP_PORT) or _listening(HTTP_PORT):
        pytest.skip(f"another process holds {GCS_PORT}, {RTSP_PORT}, or {HTTP_PORT} on this machine")

    _prepare_live_companion_env(monkeypatch)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    # Verify 1920x1080 encoding succeeds without a hardcoded H.264 level cap.
    hd_out = tmp_path / "hd.mkv"
    hd_cmd = encoder_command(1920, 1080, str(hd_out), codec="libx264")
    rtsp_flag = hd_cmd.index("-f", hd_cmd.index("-c:v"))
    hd_cmd = [*hd_cmd[:rtsp_flag], "-y", str(hd_out)]
    hd_proc = subprocess.Popen(hd_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert hd_proc.stdin is not None and hd_proc.stderr is not None
    hd_frame = np.full((1080, 1920, 3), 64, dtype=np.uint8).tobytes()
    for _ in range(3):
        hd_proc.stdin.write(hd_frame)
        hd_proc.stdin.flush()
        time.sleep(0.033)
    hd_proc.stdin.close()
    hd_err = hd_proc.stderr.read()
    hd_proc.wait(timeout=10.0)
    assert hd_proc.returncode == 0, hd_err.decode(errors="replace")

    width, height = 320, 240
    vehicle = _vehicle_with_companion(tmp_path, cameras=("Cam0",), rate=30.0)
    registry = nx.Registry(
        {
            "NexusPx4SitlAPI": _StandInAutopilot,
            "NexusPx4API_1": _StandInController,
            "NexusCameraAPI": _GreenCamera,
        }
    )

    clip = tmp_path / "captured.mkv"
    discovered: list[str | None] = []

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_listener:
        udp_listener.bind(("127.0.0.1", 0))
        monkeypatch.setattr(runner, "PUSH_PORT", udp_listener.getsockname()[1])

        with nx.Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            rtf=1.0,
            registry=registry,
            run_dir=str(tmp_path / "run"),
        ) as sim:
            sim.start()
            # Discover URI and wait strictly via MAVLink VIDEO_STREAM_STATUS_FLAGS_RUNNING while stepping sim.
            discover_thread = threading.Thread(
                target=lambda: discovered.append(_request_running_stream("127.0.0.1", GCS_PORT, timeout=15.0)),
                daemon=True,
            )
            discover_thread.start()
            deadline = time.monotonic() + 15.0
            while discover_thread.is_alive() and time.monotonic() < deadline:
                sim.step()
            discover_thread.join(timeout=2.0)
            assert discovered and discovered[0] == f"rtsp://127.0.0.1:{RTSP_PORT}/cam0"
            uri = discovered[0]

            # Immediately pull 32 frames from the advertised URI with no separate MediaMTX readiness loop.
            pull = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-rtsp_transport",
                    "tcp",
                    "-i",
                    uri,
                    "-c",
                    "copy",
                    "-frames:v",
                    "32",
                    str(clip),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                pull_deadline = time.monotonic() + 15.0
                while pull.poll() is None and time.monotonic() < pull_deadline:
                    sim.step()
                if pull.poll() is None:
                    pull.terminate()
                assert pull.stderr is not None
                pull_err = pull.stderr.read()
                pull.wait(timeout=5.0)
                assert pull.returncode == 0, pull_err
            finally:
                if pull.poll() is None:
                    pull.kill()
                    pull.wait(timeout=5.0)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:packet=pts_time",
            "-of",
            "json",
            str(clip),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(probe.stdout)
    stream = meta["streams"][0]
    assert (stream["width"], stream["height"]) == (width, height)
    timestamps = [float(p["pts_time"]) for p in meta["packets"] if "pts_time" in p]
    assert len(timestamps) >= 30
    deltas_ms = [(timestamps[i + 1] - timestamps[i]) * 1000.0 for i in range(len(timestamps) - 1)]
    assert all(delta > 0.0 for delta in deltas_ms), deltas_ms
    median_ms = statistics.median(deltas_ms)
    assert 25.0 <= median_ms <= 37.5, deltas_ms
    avg_fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    assert 26.0 <= avg_fps <= 34.0, (avg_fps, deltas_ms)

    decoded = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(clip),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    frame = np.frombuffer(decoded, dtype=np.uint8).reshape((height, width, 3))
    mean_rgb = frame.mean(axis=(0, 1))
    assert mean_rgb[1] > 180.0 and mean_rgb[0] < 60.0 and mean_rgb[2] < 80.0, mean_rgb


# --- Wall-clock overlay, .tlog recording, and MAVLink Camera Protocol v2 ---


def _decode_png_rgb(path: Path) -> np.ndarray:
    """Decode a filter-0 Red Green Blue (RGB) Portable Network Graphics (PNG) file without extra libraries."""
    raw = path.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    pos, width, height, idat = 8, 0, 0, bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        tag, chunk = raw[pos + 4 : pos + 8], raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height = struct.unpack(">II", chunk[:8])
        elif tag == b"IDAT":
            idat.extend(chunk)
    rows = np.frombuffer(zlib.decompress(bytes(idat)), dtype=np.uint8).reshape((height, width * 3 + 1))
    assert np.all(rows[:, 0] == 0)
    return rows[:, 1:].reshape((height, width, 3))


def _read_tlog(path: Path) -> list[Any]:
    """Read MAVLink records from ``path`` after pinning the MAVLink v2 common dialect."""
    os.environ.setdefault("MAVLINK20", "1")
    os.environ.setdefault("MAVLINK_DIALECT", "common")
    from pymavlink import mavutil

    conn = mavutil.mavlink_connection(str(path))
    try:
        messages: list[Any] = []
        while (msg := conn.recv_match(blocking=False)) is not None:
            messages.append(msg)
        return messages
    finally:
        conn.close()


def test_clock_overlay_stamps_copy_without_mutating_caller_and_honors_usd_and_env(tmp_path, monkeypatch):
    """Wall-clock burn-in modifies only the top-left banner on a copy and honors parameter, env, and USD schema."""
    _clear_companion_env(monkeypatch)
    assert format_utc_timestamp(1700000000.1234) == "2023-11-14 22:13:20.123 UTC"

    src = np.full((240, 320, 3), 120, dtype=np.uint8)
    stamped = burn_clock(src, timestamp=1700000000.1234)
    assert np.all(src == 120) and np.any(stamped[:15, :170] == 255) and np.all(stamped[20:, :] == 120)
    hd = burn_clock(np.zeros((480, 640, 3), dtype=np.uint8), timestamp=1700000000.0)
    assert np.any(hd[:25, :340] == 255) and np.all(hd[30:, :] == 0)
    small = burn_clock(np.full((12, 16, 3), 50, dtype=np.uint8), timestamp=1700000000.0)
    assert small.shape == (12, 16, 3) and np.any(small == 255)

    captured: list[np.ndarray] = []

    class _SpyEncoder:
        def __init__(self, argv, log_path):
            pass

        def put(self, pixels, *, copy=True):
            assert copy is False
            captured.append(pixels)

    monkeypatch.setattr(runner, "Encoder", _SpyEncoder)
    pin = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    raw = np.full((64, 200, 3), 80, dtype=np.uint8)
    for enabled in (False, True):
        captured.clear()
        peer = Companion(
            pin=pin, instance=0, log_dir=tmp_path / f"ov_{enabled}", serial={"autopilot": "/dev/null"},
            device="cpu", overlay_clock=enabled,
        )  # fmt: skip
        peer._advertiser = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
        try:
            peer.take("camera", "cam0", nx.Image(0.0, raw))
            cam_frame = peer._cameras["cam0"][0].last_frame
        finally:
            peer._advertiser.stop()
        assert np.all(raw == 80) and len(captured) == 1
        assert captured[0] is cam_frame and not captured[0].flags.writeable
        if enabled:
            assert np.any(captured[0][:15, :170] == 255) and np.all(captured[0][20:, :] == 80)
        else:
            assert np.array_equal(captured[0], raw)

    ctx = nx.BuildContext(
        pin=pin, run_instance=0, run_dir=tmp_path / "env_on", serial={"autopilot": "/dev/null"}, device="cpu"
    )
    monkeypatch.setenv("NEXUS_COMPANION_CLOCK", "1")
    assert Companion.from_usd(ctx, {"overlay_clock": False})._overlay_clock is True
    monkeypatch.setenv("NEXUS_COMPANION_CLOCK", "0")
    assert Companion.from_usd(ctx, {"overlay_clock": True})._overlay_clock is False
    monkeypatch.setenv("NEXUS_COMPANION_CLOCK", "bogus")
    with pytest.raises(RunError, match="NEXUS_COMPANION_CLOCK"):
        Companion(pin=pin, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"})
    monkeypatch.delenv("NEXUS_COMPANION_CLOCK")

    usd_dir = tmp_path / "usd_clock"
    usd_dir.mkdir()
    from nexus_uav._src.usd.reader import read_declarations

    (kwargs,) = [
        kw for _, sc, kw in read_declarations(_vehicle_with_companion(usd_dir, overlay_clock=True))
        if sc == "NexusCompanionAPI"
    ]  # fmt: skip
    assert kwargs == {"overlay_clock": True}


def test_advertiser_records_valid_tlog_and_answers_camera_protocol_v2_and_capture(tmp_path, monkeypatch):
    """``Advertiser`` writes valid ``.tlog`` packets and answers settings, storage, status, and still captures."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    tlog_path, captures_dir = tmp_path / "telemetry.tlog", tmp_path / "captures"
    advertiser = Advertiser(
        gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, stream_ready=lambda _p, _m: True,
        tlog_path=tlog_path, captures_dir=captures_dir,
    )  # fmt: skip
    cam = advertiser.add("cam0", 64, 48)
    cam.framerate = 30.0
    advertiser.start()
    try:
        ap = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        gcs = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
        beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
        corrupt = bytearray(beat)
        corrupt[-1] ^= 0xFF
        req = lambda mid, p2=0.0: gcs.command_long_encode(  # noqa: E731
            1, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mid, p2, 0, 0, 0, 0, 0
        ).pack(gcs)
        cap_cmd = gcs.command_long_encode(1, CAM0_COMP, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, 0, 0, 1, 0, 0, 0, 0).pack(gcs)  # fmt: skip

        # Concatenated datagram with corrupt bytes filters BAD_DATA; capture before first frame rejects cleanly.
        early = _send_and_collect(advertiser, [beat + bytes(corrupt) + beat, cap_cmd], want_types={"COMMAND_ACK"})
        assert early[0].result == mavlink2.MAV_RESULT_TEMPORARILY_REJECTED and not captures_dir.exists()

        queries = [
            req(mavlink2.MAVLINK_MSG_ID_CAMERA_SETTINGS),
            req(mavlink2.MAVLINK_MSG_ID_STORAGE_INFORMATION, 1),
            req(mavlink2.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS),
            req(mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS, 1),
        ]
        replies = _send_and_collect(
            advertiser, queries,
            want_types={"CAMERA_SETTINGS", "STORAGE_INFORMATION", "CAMERA_CAPTURE_STATUS", "VIDEO_STREAM_STATUS"},
            expected=4,
        )  # fmt: skip
        by_type = {m.get_type(): m for m in replies}
        assert by_type["CAMERA_SETTINGS"].mode_id == mavlink2.CAMERA_MODE_IMAGE
        st = by_type["STORAGE_INFORMATION"]
        assert (st.storage_id, st.storage_count, st.status) == (1, 1, mavlink2.STORAGE_STATUS_READY)
        assert st.total_capacity > 0.0 and st.available_capacity > 0.0
        assert by_type["CAMERA_CAPTURE_STATUS"].image_count == 0
        vs = by_type["VIDEO_STREAM_STATUS"]
        assert (vs.stream_id, vs.resolution_h, vs.resolution_v, vs.flags) == (
            1, 64, 48, mavlink2.VIDEO_STREAM_STATUS_FLAGS_RUNNING,
        )  # fmt: skip

        denied = _send_and_collect(
            advertiser,
            [req(mavlink2.MAVLINK_MSG_ID_STORAGE_INFORMATION, 2), req(mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS, 2)],
            want_types={"COMMAND_ACK"}, expected=2,
        )  # fmt: skip
        assert [m.result for m in denied] == [mavlink2.MAV_RESULT_DENIED, mavlink2.MAV_RESULT_DENIED]

        advertiser.set_frame(cam, np.full((48, 64, 3), (10, 220, 30), dtype=np.uint8))
        cap_replies = _send_and_collect(
            advertiser, [cap_cmd, cap_cmd, req(mavlink2.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS)],
            want_types={"CAMERA_IMAGE_CAPTURED", "CAMERA_CAPTURE_STATUS"}, expected=3,
        )  # fmt: skip
        captured = [m for m in cap_replies if m.get_type() == "CAMERA_IMAGE_CAPTURED"]
        assert [(m.image_index, m.capture_result) for m in captured] == [(0, 1), (1, 1)]
        assert [m for m in cap_replies if m.get_type() == "CAMERA_CAPTURE_STATUS"][-1].image_count == 2
        assert captured[0].file_url.endswith("cam0-0000.png")
        assert tuple(int(c) for c in _decode_png_rgb(captures_dir / "cam0-0000.png")[0, 0]) == (10, 220, 30)
        assert (captures_dir / "cam0-0001.png").is_file()
    finally:
        advertiser.stop()

    recorded_types = [m.get_type() for m in _read_tlog(tlog_path)]
    assert "BAD_DATA" not in recorded_types and recorded_types.count("HEARTBEAT") >= 2
    assert "CAMERA_IMAGE_CAPTURED" in recorded_types
    with pytest.raises(ValueError, match="RGB"):
        write_png(tmp_path / "bad.png", np.zeros((4, 4), dtype=np.uint8))


def test_capture_limits_idempotency_legacy_failures_and_fault_tolerant_teardown(tmp_path, monkeypatch):
    """Capture enforces single-shot mode, sequence idempotency, caps, relative paths, and fault-tolerant teardown."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    monkeypatch.chdir(tmp_path)

    ap = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
    gcs = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
    beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
    cap = lambda p2=0.0, p3=1.0, p4=0.0: gcs.command_long_encode(  # noqa: E731
        1, CAM0_COMP, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, 0, p2, p3, p4, 0, 0, 0
    ).pack(gcs)

    # Relative captures_dir resolves to a valid file URI; cap, single-shot validation, and param4 retries all hold.
    rel_dir = Path("rel_captures")
    adv = Advertiser(
        gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, stream_ready=lambda _p, _m: True,
        captures_dir=rel_dir, max_captures=2,
    )  # fmt: skip
    cam = adv.add("cam0", 32, 24)
    adv.set_frame(cam, np.full((24, 32, 3), (5, 100, 200), dtype=np.uint8))
    adv.start()
    try:
        # Legacy request commands answer identically to MAV_CMD_REQUEST_MESSAGE.
        legacy = [
            gcs.command_long_encode(1, CAM0_COMP, cmd, 0, 0, 0, 0, 0, 0, 0, 0).pack(gcs)
            for cmd in (
                mavlink2.MAV_CMD_REQUEST_CAMERA_SETTINGS,
                mavlink2.MAV_CMD_REQUEST_STORAGE_INFORMATION,
                mavlink2.MAV_CMD_REQUEST_CAMERA_CAPTURE_STATUS,
                mavlink2.MAV_CMD_REQUEST_VIDEO_STREAM_STATUS,
            )
        ]
        got_legacy = _send_and_collect(
            adv, [beat, *legacy],
            want_types={"CAMERA_SETTINGS", "STORAGE_INFORMATION", "CAMERA_CAPTURE_STATUS", "VIDEO_STREAM_STATUS"},
            expected=4,
        )  # fmt: skip
        assert len({m.get_type() for m in got_legacy}) == 4

        # Unsupported multi-image, continuous, interval, and NaN capture modes reject without writing files.
        bad_modes = [cap(p3=5.0), cap(p3=0.0), cap(p2=1.0, p3=1.0), cap(p3=float("nan"))]
        bad_acks = _send_and_collect(adv, bad_modes, want_types={"COMMAND_ACK"}, expected=4)
        assert [m.result for m in bad_acks] == [mavlink2.MAV_RESULT_UNSUPPORTED] * 4
        assert not rel_dir.exists()

        # Sequence param4=7 is idempotent across retries and replays its original capture timestamps, even if cwd moves.
        seq_first = _send_and_collect(adv, [cap(p4=7.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1)
        heard_after_first = len(adv._heard)
        moved_cwd = tmp_path / "moved_cwd"
        moved_cwd.mkdir()
        monkeypatch.chdir(moved_cwd)
        time.sleep(0.02)
        seq_retry = _send_and_collect(adv, [cap(p4=7.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1)
        second = _send_and_collect(adv, [cap(p4=8.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1)
        assert len(adv._heard) == heard_after_first
        assert seq_first[0].file_url.startswith("file:///") and seq_first[0].file_url == seq_retry[0].file_url
        assert (seq_first[0].time_boot_ms, seq_first[0].time_utc) == (seq_retry[0].time_boot_ms, seq_retry[0].time_utc)
        assert (seq_first[0].image_index, seq_retry[0].image_index, second[0].image_index) == (0, 0, 1)
        anchored_dir = tmp_path / rel_dir
        assert (
            cam.image_count == 2 and len(list(anchored_dir.glob("*.png"))) == 2 and not (moved_cwd / rel_dir).exists()
        )

        denied = _send_and_collect(adv, [cap(p4=9.0)], want_types={"COMMAND_ACK"}, expected=1)
        assert denied[0].result == mavlink2.MAV_RESULT_DENIED and cam.image_count == 2
        retry_at_cap = _send_and_collect(adv, [cap(p4=8.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1)
        assert retry_at_cap[0].image_index == 1 and retry_at_cap[0].file_url == second[0].file_url
        assert (retry_at_cap[0].time_boot_ms, retry_at_cap[0].time_utc) == (second[0].time_boot_ms, second[0].time_utc)

        # Invalid storage and stream ids share one constant _heard key regardless of requested id value.
        req_msg = lambda mid, p2: gcs.command_long_encode(  # noqa: E731
            1, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mid, p2, 0, 0, 0, 0, 0
        ).pack(gcs)
        _send_and_collect(
            adv,
            [req_msg(mavlink2.MAVLINK_MSG_ID_STORAGE_INFORMATION, 2), req_msg(mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS, 2)],
            want_types={"COMMAND_ACK"}, expected=2,
        )  # fmt: skip
        heard_after_invalid = len(adv._heard)
        more_denied = _send_and_collect(
            adv,
            [
                req_msg(mavlink2.MAVLINK_MSG_ID_STORAGE_INFORMATION, 3),
                req_msg(mavlink2.MAVLINK_MSG_ID_STORAGE_INFORMATION, 99),
                req_msg(mavlink2.MAVLINK_MSG_ID_VIDEO_STREAM_STATUS, 4),
            ],
            want_types={"COMMAND_ACK"}, expected=3,
        )  # fmt: skip
        assert [m.result for m in more_denied] == [mavlink2.MAV_RESULT_DENIED] * 3
        assert len(adv._heard) == heard_after_invalid

        # Storage probe OSError replies MAV_RESULT_FAILED without MAV_RESULT_ACCEPTED and keeps Advertiser alive.
        with monkeypatch.context() as mp:
            mp.setattr(shutil, "disk_usage", lambda _p: (_ for _ in ()).throw(OSError("stale mount")))
            probe_replies = _send_and_collect(
                adv,
                [
                    req_msg(mavlink2.MAVLINK_MSG_ID_STORAGE_INFORMATION, 0),
                    req_msg(mavlink2.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS, 0),
                ],
                want_types={"COMMAND_ACK", "STORAGE_INFORMATION", "CAMERA_CAPTURE_STATUS"},
                expected=2,
            )
        assert [m.get_type() for m in probe_replies] == ["COMMAND_ACK", "COMMAND_ACK"]
        assert [m.result for m in probe_replies] == [mavlink2.MAV_RESULT_FAILED, mavlink2.MAV_RESULT_FAILED]
        assert adv.alive() is True
    finally:
        adv.stop()

    # Default copy=True copies even read-only views backed by a mutable buffer in both set_frame and Encoder.put.
    backing = np.full((256, 256, 3), 42, dtype=np.uint8)
    ro_view = backing.view()
    ro_view.setflags(write=False)
    iso_adv = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    iso_cam = iso_adv.add("cam0", 256, 256)
    iso_enc = Encoder([sys.executable, "-c", "import time; time.sleep(5)"], tmp_path / "ro_enc.log")
    try:
        iso_adv.set_frame(iso_cam, ro_view)
        # First 192 KiB frame blocks _feed in pipe write so ro_view stays queued in _slot during backing mutation.
        iso_enc.put(np.ones((256, 256, 3), dtype=np.uint8))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with iso_enc._ready:
                if iso_enc._slot is None:
                    break
            time.sleep(0.005)
        iso_enc.put(ro_view)
        backing.fill(99)
        assert iso_cam.last_frame is not None and iso_cam.last_frame is not ro_view
        assert int(iso_cam.last_frame.min()) == 42
        with iso_enc._ready:
            assert iso_enc._slot is not None and iso_enc._slot is not ro_view
            assert int(iso_enc._slot.min()) == 42
    finally:
        iso_enc.close()
        iso_adv.stop()

    # Missing captures_dir replies DENIED; non-3-channel frame replies FAILED + capture_result=0 without crashing.
    no_dir = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT)
    no_dir.add("cam0", 16, 16)
    no_dir.start()
    try:
        acks = _send_and_collect(no_dir, [beat, cap()], want_types={"COMMAND_ACK"}, expected=1)
        assert acks[0].result == mavlink2.MAV_RESULT_DENIED
    finally:
        no_dir.stop()

    bad_img = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / "fail_cap")
    bad_cam = bad_img.add("cam0", 16, 16)
    bad_img.set_frame(bad_cam, np.zeros((16, 16), dtype=np.uint8))
    bad_img.start()
    try:
        fail_replies = _send_and_collect(
            bad_img, [beat, cap()], want_types={"COMMAND_ACK", "CAMERA_IMAGE_CAPTURED"}, expected=2
        )
        ack = next(m for m in fail_replies if m.get_type() == "COMMAND_ACK")
        ev = next(m for m in fail_replies if m.get_type() == "CAMERA_IMAGE_CAPTURED")
        assert ack.result == mavlink2.MAV_RESULT_FAILED and ev.capture_result == 0
        assert bad_cam.image_count == 0 and bad_img.alive() is True
    finally:
        bad_img.stop()

    # TlogWriter handles write errors without crashing; close errors still release socket, encoders, and mediamtx.
    tw = TlogWriter(tmp_path / "diskfull.tlog")
    assert tw._file is not None
    tw._file.close()
    tw_closed: list[bool] = []

    class _FailWriter:
        def write(self, _data: bytes) -> int:
            raise OSError("disk full")

        def close(self) -> None:
            tw_closed.append(True)

    tw._file = _FailWriter()  # type: ignore[assignment]
    tw.write(b"\xfd\x01")
    assert tw._file is None and tw_closed == [True]
    tw.close()

    closed_steps: list[str] = []
    adv_teardown = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, tlog_path=tmp_path / "close_err.tlog")
    adv_teardown.start()
    assert adv_teardown._tlog is not None
    real_close = adv_teardown._tlog.close

    def _boom_close() -> None:
        real_close()
        raise OSError("ENOSPC on close")

    monkeypatch.setattr(adv_teardown._tlog, "close", _boom_close)

    class _StubHandle:
        def __init__(self, label: str) -> None:
            self.label = label

        def close(self) -> None:
            closed_steps.append(self.label)

    pin = PeerPin(ref=LOCAL_EXEC, source="test", artifacts={"mediamtx": LOCAL_EXEC})
    peer = Companion(pin=pin, instance=0, log_dir=tmp_path / "td", serial={"autopilot": "/dev/null"})
    peer._advertiser = adv_teardown
    peer._cameras["cam0"] = (cam, _StubHandle("encoder"), runner.deque())  # type: ignore[assignment]
    peer._mediamtx = object()  # type: ignore[assignment]
    peer._mediamtx_log = _StubHandle("mediamtx_log")
    monkeypatch.setattr(runner, "end_process", lambda _p: closed_steps.append("mediamtx"))
    with pytest.raises(OSError, match="ENOSPC"):
        peer.stop()
    assert adv_teardown._sock.fileno() == -1
    assert closed_steps == ["encoder", "mediamtx", "mediamtx_log"]


def test_live_unicode_mount_publishes_to_real_mediamtx_and_answers_describe(tmp_path, monkeypatch):
    """A Unicode mount hashes to a MediaMTX-safe slug that publishes via real ``ffmpeg`` and answers ``200 OK``."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required for real MediaMTX Unicode streaming verification")
    _prepare_live_companion_env(monkeypatch)
    rtsp_bin = runner.mediamtx_binary(runner.check_pin(pins.resolve("companion")))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    mount = "caméra"
    slug = camera_mod.rtsp_path(mount)
    assert "%" not in slug and slug.startswith("cam-")
    cfg = tmp_path / "mediamtx.yml"
    cfg.write_text(mediamtx_config(port))
    mtx_log = open(tmp_path / "mediamtx.log", "wb")
    mtx = subprocess.Popen(
        [str(rtsp_bin), str(cfg)], stdout=mtx_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
    )
    encoder: Encoder | None = None
    try:
        runner._await_server(mtx, "mediamtx", port, tmp_path / "mediamtx.log")
        encoder = Encoder(
            encoder_command(64, 64, f"rtsp://127.0.0.1:{port}/{slug}", codec="libx264"), tmp_path / "ffmpeg.log"
        )
        frame = np.full((64, 64, 3), (20, 180, 40), dtype=np.uint8)
        deadline, ready = time.monotonic() + 10.0, False
        while time.monotonic() < deadline and not ready:
            encoder.put(frame)
            ready = camera_mod._rtsp_stream_ready(port, mount, timeout=0.3)
            if not ready:
                time.sleep(0.05)
        assert ready is True and _rtsp_status("127.0.0.1", port, "DESCRIBE", slug).startswith("RTSP/1.0 200")
    finally:
        if encoder is not None:
            encoder.close()
        camera_mod.end_process(mtx)
        mtx_log.close()


@pytest.mark.xdist_group("companion_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_live_companion_tlog_and_camera_protocol_v2_capture(tmp_path, monkeypatch, fake_ffmpeg):
    """A live companion run records a parseable ``.tlog`` and answers Camera Protocol v2 queries and image capture."""
    if _listening(GCS_PORT) or _listening(RTSP_PORT) or _listening(HTTP_PORT):
        pytest.skip(f"another process holds {GCS_PORT}, {RTSP_PORT}, or {HTTP_PORT} on this machine")
    _prepare_live_companion_env(monkeypatch)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    vehicle = _vehicle_with_companion(tmp_path, cameras=("Cam0",), rate=25.0)
    registry = nx.Registry(
        {"NexusPx4SitlAPI": _StandInAutopilot, "NexusPx4API_1": _StandInController, "NexusCameraAPI": _GreenCamera}
    )
    want = {
        "CAMERA_SETTINGS", "STORAGE_INFORMATION", "CAMERA_CAPTURE_STATUS",
        "VIDEO_STREAM_STATUS", "CAMERA_IMAGE_CAPTURED",
    }  # fmt: skip
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_listener:
        udp_listener.bind(("127.0.0.1", 0))
        monkeypatch.setattr(runner, "PUSH_PORT", udp_listener.getsockname()[1])
        with nx.Sim(
            vehicle, scene=sv.SCENE, device="cpu", rtf=1.0, registry=registry, run_dir=str(tmp_path / "run")
        ) as sim:
            sim.start()
            sim.sleep(0.2)
            got: dict[str, Any] = {}
            with socket.create_connection(("127.0.0.1", GCS_PORT), timeout=2.0) as sock:
                out = sock.makefile("wb", buffering=0)
                mav = mavlink2.MAVLink(out, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
                cam_src: tuple[int, int] | None = None
                sent, deadline = False, time.monotonic() + 15.0
                while time.monotonic() < deadline and len(got) < len(want):
                    mav.heartbeat_send(mavlink2.MAV_TYPE_GCS, mavlink2.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                    if cam_src is not None and not sent:
                        sent = True
                        for mid in (260, 261, 262, 270):
                            mav.command_long_send(*cam_src, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mid, 0, 0, 0, 0, 0, 0)
                        mav.command_long_send(*cam_src, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, 0, 0, 1, 0, 0, 0, 0)
                    if not select.select([sock], [], [], 0.2)[0]:
                        continue
                    for msg in mav.parse_buffer(sock.recv(65536)) or []:
                        kind = msg.get_type()
                        if kind == "HEARTBEAT" and msg.type == mavlink2.MAV_TYPE_CAMERA and cam_src is None:
                            cam_src = (msg.get_srcSystem(), msg.get_srcComponent())
                        elif kind in want:
                            got[kind] = msg
            with urllib.request.urlopen(f"http://127.0.0.1:{HTTP_PORT}/captures", timeout=3.0) as r:
                assert json.loads(r.read()) == {"captures": ["cam0-0000.png"]}
            artifacts = sim.artifacts()

    assert set(got) == want
    assert got["CAMERA_IMAGE_CAPTURED"].capture_result == 1 and got["CAMERA_IMAGE_CAPTURED"].image_index == 0
    png_file = Path(artifacts["companion_captures"]) / "cam0-0000.png"
    parsed = _decode_png_rgb(png_file)
    assert parsed.shape == (240, 320, 3) and tuple(int(c) for c in parsed[10, 10]) == (10, 220, 30)
    real_path = os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if p != str(fake_ffmpeg.parent))
    if (real_ffmpeg := shutil.which("ffmpeg", path=real_path)) is not None:
        raw_rgb = subprocess.run(
            [real_ffmpeg, "-v", "error", "-i", str(png_file), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
        assert tuple(int(c) for c in np.frombuffer(raw_rgb, dtype=np.uint8).reshape((240, 320, 3))[10, 10]) == (
            10, 220, 30,
        )  # fmt: skip

    tlog_path = Path(artifacts["companion_tlog"])
    assert tlog_path.is_file() and tlog_path.stat().st_size > 0
    ap_hbs = sum(
        1
        for msg in _read_tlog(tlog_path)
        if msg.get_type() == "HEARTBEAT"
        and msg.get_srcComponent() == mavlink2.MAV_COMP_ID_AUTOPILOT1
        and msg.autopilot == mavlink2.MAV_AUTOPILOT_PX4
    )
    assert ap_hbs >= 1


def test_capture_param1_filtering_and_overlay_clock_error_message(tmp_path, monkeypatch):
    """Broadcast capture honors ``param1`` camera selectors, and ``resolve_overlay_clock`` echoes raw values."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    monkeypatch.setenv("NEXUS_COMPANION_CLOCK", "  Maybe  ")
    with pytest.raises(ValueError) as exc_info:
        resolve_overlay_clock(False)
    err = str(exc_info.value)
    assert "'  Maybe  '" in err and all(t in err for t in ("1", "0", "true", "false", "yes", "no", "on", "off"))
    monkeypatch.delenv("NEXUS_COMPANION_CLOCK")

    ap, gcs = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1), mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)  # fmt: skip
    beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
    cap = lambda tgt, p1, p4=0.0: gcs.command_long_encode(1, tgt, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, p1, 0, 1, p4, 0, 0, 0).pack(gcs)  # noqa: E731  # fmt: skip
    adv = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / "caps", max_captures=2)
    cam0, cam1 = adv.add("cam0", 16, 16), adv.add("cam1", 16, 16)
    adv.set_frame(cam0, np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8))
    adv.set_frame(cam1, np.full((16, 16, 3), (40, 50, 60), dtype=np.uint8))
    adv.start()
    try:
        r1 = _send_and_collect(adv, [beat, cap(0, 2.0, 11.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1)
        assert [m.get_srcComponent() for m in r1] == [CAM1_COMP] and (cam0.image_count, cam1.image_count) == (0, 1)
        assert cam0.capture_sequences == {}
        r2 = _send_and_collect(
            adv, [cap(0, 99.0, 12.0), cap(0, float("nan"), 13.0), cap(0, 100.0, 14.0)],
            want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1,
        )  # fmt: skip
        assert [m.get_srcComponent() for m in r2] == [CAM0_COMP] and (cam0.image_count, cam1.image_count) == (1, 1)
        assert _send_and_collect(adv, [cap(CAM0_COMP, 101.0, 15.0)], want_types={"COMMAND_ACK"}, expected=1)[0].result == mavlink2.MAV_RESULT_DENIED  # fmt: skip
        both = _send_and_collect(adv, [cap(0, 0.0, 16.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=2)
        assert {m.get_srcComponent() for m in both} == {CAM0_COMP, CAM1_COMP} and (cam0.image_count, cam1.image_count) == (2, 2)  # fmt: skip
    finally:
        adv.stop()


def test_async_capture_worker_prewrite_timestamp_dedupe_backpressure_and_shutdown(tmp_path, monkeypatch):
    """Slow PNG writes stay off the responder thread, preserve pre-write timestamps, dedupe, and stop safely."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    monkeypatch.setattr(camera_mod, "HEARTBEAT_PERIOD", 0.05)

    real_write_png, started, release, write_calls = camera_mod.write_png, threading.Event(), threading.Event(), []

    def _slow_write(path: Path, pixels: np.ndarray) -> None:
        write_calls.append(path)
        started.set()
        release.wait(timeout=5.0)
        real_write_png(path, pixels)

    def _collect(sock: socket.socket, parser: mavlink2.MAVLink, stop_when: Any, timeout: float = 3.0) -> list[Any]:
        msgs, deadline = [], time.monotonic() + timeout
        while time.monotonic() < deadline and not stop_when(msgs):
            if select.select([sock], [], [], 0.1)[0]:
                msgs.extend(parser.parse_buffer(sock.recv(65536)) or [])
        return msgs

    monkeypatch.setattr(camera_mod, "write_png", _slow_write)
    ap, gcs = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1), mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)  # fmt: skip
    beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
    cap = lambda p4=0.0: gcs.command_long_encode(1, CAM0_COMP, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, 0, 0, 1, p4, 0, 0, 0).pack(gcs)  # noqa: E731  # fmt: skip
    tlog_path = tmp_path / "async.tlog"
    adv = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, tlog_path=tlog_path, captures_dir=tmp_path / "ac", max_captures=10)  # fmt: skip
    adv.set_frame(adv.add("cam0", 16, 16), np.full((16, 16, 3), (7, 88, 199), dtype=np.uint8))
    adv.start()
    try:
        parser = mavlink2.MAVLink(None)
        parser.robust_parsing = True
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
            router.bind(("127.0.0.1", 0))
            dest = ("127.0.0.1", adv.port)
            router.sendto(beat, dest)
            time.sleep(0.05)
            router.sendto(cap(42.0), dest)
            assert started.wait(timeout=3.0)
            shutter_ms, shutter_us = adv._boot_ms(), int(time.time() * 1e6)
            req_status = gcs.command_long_encode(
                1, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_CAMERA_CAPTURE_STATUS, 0, 0, 0, 0, 0, 0
            ).pack(gcs)  # fmt: skip
            for pkt in (req_status, cap(42.0), *(cap(0.0) for _ in range(camera_mod.MAX_PENDING_CAPTURES + 1))):
                router.sendto(pkt, dest)
            blocked = _collect(
                router, parser,
                lambda ms: sum(m.get_type() == "HEARTBEAT" for m in ms) >= 2
                and sum(m.get_type() == "COMMAND_ACK" for m in ms) >= 3
                and any(m.get_type() == "CAMERA_CAPTURE_STATUS" for m in ms),
                timeout=1.5,
            )  # fmt: skip
            assert sum(m.get_type() == "HEARTBEAT" for m in blocked) >= 2
            assert next(m for m in blocked if m.get_type() == "CAMERA_CAPTURE_STATUS").image_status == 1
            assert {mavlink2.MAV_RESULT_IN_PROGRESS, mavlink2.MAV_RESULT_TEMPORARILY_REJECTED}.issubset(m.result for m in blocked if m.get_type() == "COMMAND_ACK")  # fmt: skip
            time.sleep(0.06)
            release.set()
            expected_writes = 1 + camera_mod.MAX_PENDING_CAPTURES
            done = _collect(router, parser, lambda ms: sum(m.get_type() == "CAMERA_IMAGE_CAPTURED" for m in ms) >= expected_writes)  # fmt: skip
            first = next(m for m in done if m.get_type() == "CAMERA_IMAGE_CAPTURED")
            assert (first.image_index, first.capture_result) == (0, 1) and len(write_calls) == expected_writes
            assert first.time_boot_ms <= shutter_ms + 5 and first.time_utc <= shutter_us + 5000
            router.sendto(req_status, dest)
            idle_status = next(m for m in _collect(router, parser, lambda ms: any(m.get_type() == "CAMERA_CAPTURE_STATUS" for m in ms)) if m.get_type() == "CAMERA_CAPTURE_STATUS")  # fmt: skip
            assert idle_status.image_status == 0 and idle_status.image_count == expected_writes
            router.sendto(cap(42.0), dest)
            replayed = next(m for m in _collect(router, parser, lambda ms: any(m.get_type() == "CAMERA_IMAGE_CAPTURED" for m in ms)) if m.get_type() == "CAMERA_IMAGE_CAPTURED")  # fmt: skip
            assert (replayed.time_boot_ms, replayed.time_utc) == (first.time_boot_ms, first.time_utc) and len(write_calls) == expected_writes  # fmt: skip
    finally:
        release.set()
        adv.stop()
    assert len(_read_tlog(tlog_path)) >= 4

    started.clear()
    release.clear()
    stop_dir, thread_errors = tmp_path / "stop_caps", []
    adv2 = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=stop_dir)
    adv2.set_frame(adv2.add("cam0", 16, 16), np.full((16, 16, 3), 55, dtype=np.uint8))
    old_hook, threading.excepthook = threading.excepthook, lambda args: thread_errors.append(args.exc_value)
    adv2.start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
            router.bind(("127.0.0.1", 0))
            router.sendto(beat, ("127.0.0.1", adv2.port))
            time.sleep(0.05)
            router.sendto(cap(99.0), ("127.0.0.1", adv2.port))
            assert started.wait(timeout=3.0)
        adv2.stop(timeout=0.1)
        assert adv2._sock.fileno() == -1
        release.set()
        adv2._capture_thread.join(timeout=3.0)
        assert not adv2._capture_thread.is_alive()
    finally:
        release.set()
        adv2.stop()
        threading.excepthook = old_hook
    assert thread_errors == [] and (not stop_dir.exists() or not list(stop_dir.glob("*.png")))


def test_param_ext_protocol_and_live_http_definition_and_captures_server(tmp_path, monkeypatch):
    """``PARAM_EXT`` matches the served XML definition, updates settings, serves PNGs, and blocks traversal."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    captures_dir, cams_ref = tmp_path / "http_caps", []
    server = CameraHttpServer("127.0.0.1", 0, cameras=lambda: list(cams_ref), captures_dir=captures_dir)
    server.start()
    adv = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=captures_dir, http_port=server.port)
    cam = adv.add("cam0", 32, 24)
    cams_ref[:] = adv.cameras
    adv.set_frame(cam, np.full((24, 32, 3), (33, 144, 211), dtype=np.uint8))
    adv.start()
    try:
        ap, gcs = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1), mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)  # fmt: skip
        beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
        req_msg = lambda mid: gcs.command_long_encode(1, CAM0_COMP, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mid, 0, 0, 0, 0, 0, 0).pack(gcs)  # noqa: E731  # fmt: skip
        replies = _send_and_collect(
            adv, [beat, req_msg(mavlink2.MAVLINK_MSG_ID_CAMERA_INFORMATION), gcs.param_ext_request_list_encode(1, CAM0_COMP).pack(gcs)],
            want_types={"CAMERA_INFORMATION", "PARAM_EXT_VALUE"}, expected=1 + len(CAMERA_PARAMS),
        )  # fmt: skip
        info, base = next(m for m in replies if m.get_type() == "CAMERA_INFORMATION"), f"http://127.0.0.1:{server.port}"
        assert (info.cam_definition_version, info.cam_definition_uri) == (1, f"{base}/cameras/{CAM0_COMP}/definition.xml")  # fmt: skip
        listed = {m.param_id: (m.param_type, unpack_param_value(m.param_type, m._param_value_raw)) for m in replies if m.get_type() == "PARAM_EXT_VALUE"}  # fmt: skip
        with urllib.request.urlopen(info.cam_definition_uri, timeout=3.0) as resp:
            assert resp.status == 200 and "xml" in resp.headers["Content-Type"]
            xml_params = {el.attrib["name"]: (el.attrib["type"], el.attrib["default"]) for el in ET.fromstring(resp.read()).findall("./parameters/parameter")}  # fmt: skip
        assert set(xml_params) == set(listed)
        for name, (ptype, val) in listed.items():
            assert (xml_params[name][0] == "uint8") == (ptype == mavlink2.MAV_PARAM_EXT_TYPE_UINT8) and float(val) == pytest.approx(float(xml_params[name][1]), rel=1e-5)  # fmt: skip
        assert ET.fromstring(urllib.request.urlopen(f"{base}/camera_definition.xml", timeout=3.0).read()).findtext("./definition/model") == "cam0"  # fmt: skip

        reads = _send_and_collect(
            adv, [gcs.param_ext_request_read_encode(1, CAM0_COMP, b"CAM_SHUTTERSPD", -1).pack(gcs), gcs.param_ext_request_read_encode(1, CAM0_COMP, b"", 3).pack(gcs)],
            want_types={"PARAM_EXT_VALUE"}, expected=2,
        )  # fmt: skip
        assert {m.param_id for m in reads} == {"CAM_SHUTTERSPD", "CAM_EV"}

        set_cases = [
            (b"CAM_MODE", 1, 1), (b"CAM_EV", 9, -1.5), (b"CAM_SHUTTERSPD", 9, 0.0001),
            (b"CAM_EV", 9, 9.0), (b"CAM_MODE", 9, 1.0), (b"CAM_NOPE", 1, 0),
        ]  # fmt: skip
        set_pkts = [gcs.param_ext_set_encode(1, CAM0_COMP, k, pack_param_value(t, v), t).pack(gcs) for k, t, v in set_cases]  # fmt: skip
        acks = _send_and_collect(adv, set_pkts, want_types={"PARAM_EXT_ACK"}, expected=6)
        assert [a.param_result for a in acks] == [
            mavlink2.PARAM_ACK_ACCEPTED, mavlink2.PARAM_ACK_ACCEPTED, mavlink2.PARAM_ACK_ACCEPTED,
            mavlink2.PARAM_ACK_VALUE_UNSUPPORTED, mavlink2.PARAM_ACK_VALUE_UNSUPPORTED, mavlink2.PARAM_ACK_FAILED,
        ]  # fmt: skip
        assert unpack_param_value(9, acks[3]._param_value_raw) == pytest.approx(-1.5)
        assert _send_and_collect(adv, [req_msg(mavlink2.MAVLINK_MSG_ID_CAMERA_SETTINGS)], want_types={"CAMERA_SETTINGS"}, expected=1)[0].mode_id == mavlink2.CAMERA_MODE_VIDEO  # fmt: skip

        cap_ev = _send_and_collect(
            adv, [gcs.command_long_encode(1, CAM0_COMP, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, 0, 0, 1, 0, 0, 0, 0).pack(gcs)],
            want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1,
        )[0]  # fmt: skip
        assert cap_ev.file_url == f"{base}/captures/cam0-0000.png"
        assert json.loads(urllib.request.urlopen(f"{base}/captures", timeout=3.0).read()) == {"captures": ["cam0-0000.png"]}  # fmt: skip
        with urllib.request.urlopen(cap_ev.file_url, timeout=3.0) as r:
            assert r.status == 200 and r.headers["Content-Type"] == "image/png"
            (fetched := tmp_path / "fetched.png").write_bytes(r.read())
        assert tuple(int(c) for c in _decode_png_rgb(fetched)[0, 0]) == (33, 144, 211)
        assert ET.fromstring(urllib.request.urlopen(f"{base}/cameras/{CAM0_COMP}/definition.xml", timeout=3.0).read()).findtext("./definition/model") == "cam0"  # fmt: skip
        info_json = json.loads(urllib.request.urlopen(f"{base}/info", timeout=3.0).read())
        assert info_json["cameras"][0]["component"] == CAM0_COMP and "captures" in info_json["endpoints"]

        for bad_path in (
            "/captures/../etc/passwd", "/captures/%2e%2e/etc/passwd", "/captures/%2e%2e%2fetc%2fpasswd",
            "/captures/..%5csecret.png", "/captures/.cam0-0000.png.pending", "/captures/missing.png", "/cameras/105/definition.xml",
        ):  # fmt: skip
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1", server.port, timeout=3.0)) as conn:
                conn.request("GET", bad_path)
                assert conn.getresponse().status in (400, 404), bad_path

        # Symlinked capture file inside captures_dir is neither listed nor served.
        secret_dir = tmp_path / "secret_dir"
        secret_dir.mkdir()
        secret_png = secret_dir / "private.png"
        write_png(secret_png, np.full((8, 8, 3), 99, dtype=np.uint8))
        (captures_dir / "link.png").symlink_to(secret_png)
        assert json.loads(urllib.request.urlopen(f"{base}/captures", timeout=3.0).read()) == {"captures": ["cam0-0000.png"]}  # fmt: skip
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", server.port, timeout=3.0)) as conn:
            conn.request("GET", "/captures/link.png")
            assert conn.getresponse().status == 404
    finally:
        adv.stop()
        server.stop()
    assert not server.alive()

    # Symlinked captures_dir refuses listing and serving files from the target directory.
    link_caps = tmp_path / "link_caps"
    link_caps.symlink_to(tmp_path / "secret_dir")
    sym_server = CameraHttpServer("127.0.0.1", 0, cameras=lambda: [], captures_dir=link_caps)
    sym_server.start()
    try:
        assert json.loads(urllib.request.urlopen(f"http://127.0.0.1:{sym_server.port}/captures", timeout=3.0).read()) == {"captures": []}  # fmt: skip
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", sym_server.port, timeout=3.0)) as conn:
            conn.request("GET", "/captures/private.png")
            assert conn.getresponse().status == 404
    finally:
        sym_server.stop()


def test_capture_worker_resilience_multicam_broadcast_os_replace_and_retry_race(tmp_path, monkeypatch):
    """Capture handles stalled ``os.replace``, 6-camera broadcasts, ``PermissionError`` cleanup, and retry races."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
    monkeypatch.setattr(camera_mod, "HEARTBEAT_PERIOD", 0.05)

    ap, gcs = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1), mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)  # fmt: skip
    beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
    cap = lambda tgt, p1=0.0, p4=0.0: gcs.command_long_encode(1, tgt, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, p1, 0, 1, p4, 0, 0, 0).pack(gcs)  # noqa: E731  # fmt: skip
    frame = np.full((16, 16, 3), (12, 34, 56), dtype=np.uint8)

    # 1. Stalled os.replace never blocks heartbeats/tlog or hangs stop(), and publishes nothing post-stop.
    rep_started, rep_release = threading.Event(), threading.Event()
    real_replace = camera_mod.os.replace

    def _slow_replace(src: Any, dst: Any) -> None:
        if str(dst).endswith(".png"):
            rep_started.set()
            rep_release.wait(timeout=5.0)
        real_replace(src, dst)

    tlog_rep, caps_rep = tmp_path / "rep.tlog", tmp_path / "rep_caps"
    adv_rep = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, tlog_path=tlog_rep, captures_dir=caps_rep)
    adv_rep.set_frame(adv_rep.add("cam0", 16, 16), frame)
    with monkeypatch.context() as mp:
        mp.setattr(camera_mod.os, "replace", _slow_replace)
        adv_rep.start()
        try:
            parser = mavlink2.MAVLink(None)
            parser.robust_parsing = True
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
                router.bind(("127.0.0.1", 0))
                router.sendto(beat, ("127.0.0.1", adv_rep.port))
                time.sleep(0.05)
                router.sendto(cap(CAM0_COMP, 0.0, 5.0), ("127.0.0.1", adv_rep.port))
                assert rep_started.wait(timeout=3.0)
                hbs, deadline = 0, time.monotonic() + 1.0
                while time.monotonic() < deadline and hbs < 2:
                    if select.select([router], [], [], 0.1)[0]:
                        hbs += sum(m.get_type() == "HEARTBEAT" for m in parser.parse_buffer(router.recv(65536)) or [])
                assert hbs >= 2
            t0 = time.monotonic()
            adv_rep.stop(timeout=0.1)
            assert time.monotonic() - t0 < 0.8 and adv_rep._sock.fileno() == -1
            rep_release.set()
            adv_rep._capture_thread.join(timeout=3.0)
            assert not adv_rep._capture_thread.is_alive()
        finally:
            rep_release.set()
            adv_rep.stop()
    assert len(_read_tlog(tlog_rep)) >= 3 and (not caps_rep.exists() or not list(caps_rep.glob("*.png")))

    # 2. Six-camera broadcast captures every camera; saturated broadcast still emits TEMPORARILY_REJECTED.
    adv6 = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / "six_caps", max_captures=10)
    for i in range(6):
        adv6.set_frame(adv6.add(f"cam{i}", 16, 16), frame)
    adv6.start()
    try:
        six = _send_and_collect(adv6, [beat, cap(0, 0.0, 1.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=6)
        assert {m.get_srcComponent() for m in six} == {COMPONENT + i for i in range(6)}

        blk_start, blk_rel, real_write = threading.Event(), threading.Event(), camera_mod.write_png

        def _block_write(p: Path, px: np.ndarray) -> None:
            blk_start.set()
            blk_rel.wait(timeout=5.0)
            real_write(p, px)

        with monkeypatch.context() as mp:
            mp.setattr(camera_mod, "write_png", _block_write)
            parser = mavlink2.MAVLink(None)
            parser.robust_parsing = True
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
                router.bind(("127.0.0.1", 0))
                router.sendto(beat, ("127.0.0.1", adv6.port))
                time.sleep(0.05)
                router.sendto(cap(0, 1.0, 0.0), ("127.0.0.1", adv6.port))
                assert blk_start.wait(timeout=3.0)
                for _ in range(camera_mod.MAX_PENDING_CAPTURES + 1):
                    router.sendto(cap(0, 1.0, 0.0), ("127.0.0.1", adv6.port))
                acks, deadline = [], time.monotonic() + 1.5
                while time.monotonic() < deadline and mavlink2.MAV_RESULT_TEMPORARILY_REJECTED not in acks:
                    if select.select([router], [], [], 0.1)[0]:
                        acks.extend(
                            m.result
                            for m in parser.parse_buffer(router.recv(65536)) or []
                            if m.get_type() == "COMMAND_ACK"
                        )
                assert mavlink2.MAV_RESULT_TEMPORARILY_REJECTED in acks
                blk_rel.set()
    finally:
        adv6.stop()

    # 3. PermissionError in both write_png and staged unlink keeps worker alive and sends MAV_RESULT_FAILED.
    adv_perm = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / "perm_caps")
    cam_perm = adv_perm.add("cam0", 16, 16)
    adv_perm.set_frame(cam_perm, frame)
    adv_perm.start()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(camera_mod, "write_png", lambda _p, _px: (_ for _ in ()).throw(PermissionError("ro")))
            mp.setattr(Path, "unlink", lambda _self, missing_ok=False: (_ for _ in ()).throw(PermissionError("ro")))
            fail_rep = _send_and_collect(
                adv_perm,
                [beat, cap(CAM0_COMP, 0.0, 0.0)],
                want_types={"COMMAND_ACK", "CAMERA_IMAGE_CAPTURED"},
                expected=2,
            )
            assert next(m for m in fail_rep if m.get_type() == "COMMAND_ACK").result == mavlink2.MAV_RESULT_FAILED
            assert next(m for m in fail_rep if m.get_type() == "CAMERA_IMAGE_CAPTURED").capture_result == 0
            assert adv_perm.alive() is True and cam_perm.in_flight == 0
        ok_rep = _send_and_collect(adv_perm, [cap(CAM0_COMP, 0.0, 0.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1)  # fmt: skip
        assert ok_rep[0].capture_result == 1 and cam_perm.image_count == 1
    finally:
        adv_perm.stop()

    # 4. Retry racing with capture completion replays terminal ACCEPTED instead of stale IN_PROGRESS.
    adv_race = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / "race_caps")
    cam_race = adv_race.add("cam0", 16, 16)
    adv_race.set_frame(cam_race, frame)
    adv_race._system = 1
    sent_wire: list[Any] = []
    race_parser = mavlink2.MAVLink(None)
    monkeypatch.setattr(adv_race, "write", lambda data: sent_wire.extend(race_parser.parse_buffer(data) or []))
    seq_key = (GCS_SYSID, mavlink2.MAV_COMP_ID_MISSIONPLANNER, 77)
    cam_race.pending_sequences.add(seq_key)
    retry_msg = race_parser.parse_buffer(cap(CAM0_COMP, 0.0, 77.0))[0]
    with adv_race._io_lock:
        t = threading.Thread(target=adv_race._capture_image, args=(cam_race, retry_msg))
        t.start()
        time.sleep(0.05)  # retry thread has read in_flight_dup=True and now waits on _io_lock
        with adv_race._capture_lock:
            cam_race.pending_sequences.discard(seq_key)
            cam_race.capture_sequences[seq_key] = (123, 456, 0, "cam0-0000.png")
        adv_race._ack(cam_race, retry_msg, mavlink2.MAV_RESULT_ACCEPTED)
        adv_race._emit_captured(cam_race, 123, 456, 0, 1, adv_race._capture_url("cam0-0000.png"))
    t.join(timeout=3.0)
    adv_race.stop()
    ack_seq = [m.result for m in sent_wire if m.get_type() == "COMMAND_ACK"]
    assert ack_seq == [mavlink2.MAV_RESULT_ACCEPTED, mavlink2.MAV_RESULT_ACCEPTED]
    assert sum(m.get_type() == "CAMERA_IMAGE_CAPTURED" for m in sent_wire) == 2

    # 5. Post-publication sendto OSError logs only; never double-decrements in_flight or emits FAILED.
    adv_send = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / "send_err_caps")
    cam_send = adv_send.add("cam0", 16, 16)
    adv_send.set_frame(cam_send, frame)
    adv_send.start()
    try:
        sent_after_commit: list[Any] = []
        send_parser = mavlink2.MAVLink(None)
        real_write = adv_send.write

        def _fail_on_captured(data: bytes) -> None:
            for m in send_parser.parse_buffer(data) or []:
                sent_after_commit.append(m)
                if m.get_type() == "CAMERA_IMAGE_CAPTURED":
                    raise OSError("network unreachable")
            real_write(data)

        monkeypatch.setattr(adv_send, "write", _fail_on_captured)
        _send_and_collect(adv_send, [beat, cap(CAM0_COMP, 0.0, 88.0)], want_types={"COMMAND_ACK"}, expected=1)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not any(
            m.get_type() == "CAMERA_IMAGE_CAPTURED" for m in sent_after_commit
        ):
            time.sleep(0.02)
        time.sleep(0.05)
        assert cam_send.in_flight == 0 and cam_send.image_count == 1
        assert (tmp_path / "send_err_caps" / "cam0-0000.png").is_file()
        assert [m.result for m in sent_after_commit if m.get_type() == "COMMAND_ACK"] == [mavlink2.MAV_RESULT_ACCEPTED]
        assert adv_send.alive() is True
    finally:
        adv_send.stop()


def _ipv6_loopback_available() -> bool:
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.mark.xdist_group("companion_ports")
def test_http_server_per_camera_defs_oversize_info_shutdown_and_ipv6_instance_free(tmp_path, monkeypatch):
    """HTTP server handles per-camera defs, oversize ``/info`` URIs, active client shutdown, IPv6, and ``HTTP_PORT``."""
    _clear_companion_env(monkeypatch)
    monkeypatch.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))

    # Per-camera definition URIs match each truncated UTF-8 model even when Cam1 registers before Cam0.
    long_unicode_mount = "caméra-" + "é" * 20
    adv = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, http_port=0)
    cam1 = adv.add(long_unicode_mount, 32, 24, component=CAM1_COMP)
    cam0 = adv.add("cam0", 32, 24, component=CAM0_COMP)
    srv = CameraHttpServer(
        "127.0.0.1", 0, cameras=lambda: list(adv.cameras),
        camera_info=lambda c, local_host=None: runner._camera_info_entry(adv, c, local_host=local_host),
    )  # fmt: skip
    adv.http_port = srv.port
    srv.start()
    adv.start()
    try:
        ap, gcs = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1), mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)  # fmt: skip
        beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
        req_bcast = gcs.command_long_encode(
            1, 0, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_CAMERA_INFORMATION, 0, 0, 0, 0, 0, 0
        ).pack(gcs)
        infos = {
            m.get_srcComponent(): m
            for m in _send_and_collect(adv, [beat, req_bcast], want_types={"CAMERA_INFORMATION"}, expected=2)
        }
        for comp in (CAM0_COMP, CAM1_COMP):
            assert infos[comp].cam_definition_uri == f"http://127.0.0.1:{srv.port}/cameras/{comp}/definition.xml"
            mav_model = bytes(infos[comp].model_name).rstrip(b"\0").decode("utf-8")
            assert len(mav_model.encode("utf-8")) <= 32
            xml = urllib.request.urlopen(infos[comp].cam_definition_uri, timeout=3.0).read()
            assert ET.fromstring(xml).findtext("./definition/model") == mav_model
        assert bytes(infos[CAM0_COMP].model_name).rstrip(b"\0").decode("utf-8") == cam0.mount
        assert bytes(infos[CAM1_COMP].model_name).rstrip(b"\0").decode("utf-8") != cam1.mount
        alias_xml = urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/camera_definition.xml", timeout=3.0).read()
        assert ET.fromstring(alias_xml).findtext("./definition/model") == bytes(infos[CAM1_COMP].model_name).rstrip(b"\0").decode("utf-8")  # fmt: skip

        # Malformed request target returns 400 cleanly instead of raising in urlsplit.
        status, _, _ = srv._dispatch("//[")
        assert status == 400

        # GET /info uses HTTP local interface host when NEXUS_COMPANION_HOST is unset, yet honors explicit override.
        _, _, info_lan_raw = srv._dispatch("/info", local_host="10.0.0.5")
        info_lan = json.loads(info_lan_raw)
        cam0_lan = next(c for c in info_lan["cameras"] if c["component"] == CAM0_COMP)
        assert cam0_lan["rtsp_uri"] == f"rtsp://10.0.0.5:{RTSP_PORT}/cam0"
        assert cam0_lan["definition_uri"] == f"http://10.0.0.5:{srv.port}/cameras/{CAM0_COMP}/definition.xml"
        adv._advertise_host = "192.168.50.9"
        _, _, info_pin_raw = srv._dispatch("/info", local_host="10.0.0.5")
        cam0_pin = next(c for c in json.loads(info_pin_raw)["cameras"] if c["component"] == CAM0_COMP)
        assert cam0_pin["rtsp_uri"] == f"rtsp://192.168.50.9:{RTSP_PORT}/cam0"

        # Oversize RTSP URI returns 200 JSON on GET /info with rtsp_uri=None instead of 500.
        adv._advertise_host = "h" * 120
        adv.add("m" * 40, 32, 24)
        info_data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/info", timeout=3.0).read())
        assert any(c["rtsp_uri"] is None and c["definition_uri"] for c in info_data["cameras"])
    finally:
        adv.stop()
        srv.stop()

    # Partial slow HTTP client can't stall stop() or fetch captures after stop().
    caps_dir = tmp_path / "slow_http_caps"
    write_png(caps_dir / "cam0-0000.png", np.full((8, 8, 3), 42, dtype=np.uint8))
    slow_srv = CameraHttpServer("127.0.0.1", 0, cameras=lambda: [], captures_dir=caps_dir)
    slow_srv.start()
    try:
        with socket.create_connection(("127.0.0.1", slow_srv.port), timeout=2.0) as client:
            client.settimeout(1.0)
            client.sendall(b"GET /captures/cam0-0000.png ")
            time.sleep(0.05)
            t0 = time.monotonic()
            slow_srv.stop()
            assert time.monotonic() - t0 < 1.0
            try:
                client.sendall(b"HTTP/1.1\r\nHost: localhost\r\n\r\n")
                resp = client.recv(4096)
            except OSError:
                resp = b""
            assert b"\x89PNG" not in resp
    finally:
        slow_srv.stop()

    # IPv6 NEXUS_COMPANION_HOST=::1 dual-stack serving and HTTP_PORT instance_free detection.
    pin = PeerPin(ref=LOCAL_EXEC, source="test")
    monkeypatch.setenv("NEXUS_COMPANION_HOST", "::1")
    v6_peer = Companion(pin=pin, instance=0, log_dir=tmp_path / "v6", serial={"autopilot": "/dev/null"})
    assert v6_peer.ports()["http"]["host"] == "::"
    if _ipv6_loopback_available():
        v6_srv = CameraHttpServer(v6_peer._http_bind_host(), 0, cameras=lambda: [], dual_stack=True)
        v6_adv = Advertiser(
            gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, advertise_host=v6_peer._advertise_host, http_port=v6_srv.port
        )
        v6_srv.start()
        try:
            assert v6_adv.definition_uri() == f"http://[::1]:{v6_srv.port}/camera_definition.xml"
            xml = urllib.request.urlopen(v6_adv.definition_uri(), timeout=3.0).read()
            assert ET.fromstring(xml).tag == "mavlinkcamera"
            assert runner._http_port_free(v6_srv.port) is False
        finally:
            v6_adv.stop()
            v6_srv.stop()
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as v6_held:
            v6_held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            v6_held.bind(("::1", 0))
            v6_held.listen(1)
            assert runner._http_port_free(v6_held.getsockname()[1]) is False
    monkeypatch.delenv("NEXUS_COMPANION_HOST")

    if not (_listening(GCS_PORT) or _listening(RTSP_PORT) or _listening(HTTP_PORT)):
        with _held(HTTP_PORT):
            assert Companion.instance_free(0) is False


def test_http_server_failed_thread_start_and_camera_edge_cases(tmp_path, monkeypatch):
    """Cover thread-start failure, unlink outside ``_io_lock``, broadcast saturation, host fanout, and retry URL."""
    _clear_companion_env(monkeypatch)
    ap = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
    gcs = mavlink2.MAVLink(None, srcSystem=GCS_SYSID, srcComponent=mavlink2.MAV_COMP_ID_MISSIONPLANNER)
    beat = ap.heartbeat_encode(mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_PX4, 0, 0, 0).pack(ap)
    cap = lambda tgt, p1=0.0, p4=0.0: gcs.command_long_encode(  # noqa: E731
        1, tgt, mavlink2.MAV_CMD_IMAGE_START_CAPTURE, 0, p1, 0, 1, p4, 0, 0, 0
    ).pack(gcs)
    frame = np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8)

    # 1. CameraHttpServer.start() failing inside Thread.start() leaves stop() non-blocking.
    srv = CameraHttpServer("127.0.0.1", 0, cameras=lambda: [])
    with monkeypatch.context() as mp:
        mp.setattr(threading.Thread, "start", lambda _self: (_ for _ in ()).throw(RuntimeError("no threads")))
        with pytest.raises(RuntimeError, match="no threads"):
            srv.start()
    assert not srv.alive() and srv._thread is None
    t0 = time.monotonic()
    srv.stop()
    assert time.monotonic() - t0 < 0.5 and srv._server.socket.fileno() == -1

    # 2. Cancelled capture unlinks dest outside _io_lock so a stalled unlink never blocks Advertiser.stop().
    unlink_started, unlink_release = threading.Event(), threading.Event()
    replace_entered, stop_triggered = threading.Event(), threading.Event()
    real_replace, real_unlink = camera_mod.os.replace, Path.unlink

    def _raced_replace(src: Any, dst: Any) -> None:
        if str(dst).endswith(".png"):
            replace_entered.set()
            stop_triggered.wait(timeout=5.0)
        real_replace(src, dst)

    def _stalled_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == "cam0-0000.png":
            unlink_started.set()
            unlink_release.wait(timeout=5.0)
        real_unlink(self, missing_ok=missing_ok)

    caps_unlink = tmp_path / "unlink_caps"
    adv_unlink = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=caps_unlink)
    adv_unlink.set_frame(adv_unlink.add("cam0", 16, 16), frame)
    with monkeypatch.context() as mp:
        mp.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
        mp.setattr(camera_mod.os, "replace", _raced_replace)
        mp.setattr(Path, "unlink", _stalled_unlink)
        adv_unlink.start()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
                router.bind(("127.0.0.1", 0))
                router.sendto(beat, ("127.0.0.1", adv_unlink.port))
                time.sleep(0.05)
                router.sendto(cap(CAM0_COMP, 0.0, 1.0), ("127.0.0.1", adv_unlink.port))
                assert replace_entered.wait(timeout=3.0)
            stopper = threading.Thread(target=lambda: adv_unlink.stop(timeout=0.2))
            t0 = time.monotonic()
            stopper.start()
            deadline = time.monotonic() + 2.0
            while not adv_unlink._stop.is_set() and time.monotonic() < deadline:
                time.sleep(0.005)
            stop_triggered.set()
            assert unlink_started.wait(timeout=3.0)
            stopper.join(timeout=1.5)
            assert not stopper.is_alive() and time.monotonic() - t0 < 1.5 and adv_unlink._sock.fileno() == -1
            unlink_release.set()
            adv_unlink._capture_thread.join(timeout=3.0)
            assert not adv_unlink._capture_thread.is_alive()
        finally:
            stop_triggered.set()
            unlink_release.set()
            adv_unlink.stop()
    assert not (caps_unlink / "cam0-0000.png").exists()

    # 3. max_captures=5 with 1 blocked + 4 queued + 1 matching broadcast returns TEMPORARILY_REJECTED,
    #    and max_captures=2 with 1 blocked + 1 queued also returns TEMPORARILY_REJECTED until completed.
    for limit, extra_queued in ((5, camera_mod.MAX_PENDING_CAPTURES), (2, 1)):
        blk_start, blk_rel, real_write = threading.Event(), threading.Event(), camera_mod.write_png

        def _blk(
            p: Path,
            px: np.ndarray,
            *,
            _s: threading.Event = blk_start,
            _r: threading.Event = blk_rel,
            _w: Any = real_write,
        ) -> None:
            _s.set()
            _r.wait(timeout=5.0)
            _w(p, px)

        adv_q = Advertiser(
            gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / f"sat_{limit}", max_captures=limit
        )
        cam_q = adv_q.add("cam0", 16, 16)
        adv_q.set_frame(cam_q, frame)
        with monkeypatch.context() as mp:
            mp.setattr(camera_mod, "_local_addresses", lambda _ports: iter(()))
            mp.setattr(camera_mod, "write_png", _blk)
            adv_q.start()
            try:
                parser = mavlink2.MAVLink(None)
                parser.robust_parsing = True
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
                    router.bind(("127.0.0.1", 0))
                    dest = ("127.0.0.1", adv_q.port)
                    router.sendto(beat, dest)
                    time.sleep(0.05)
                    router.sendto(cap(0, 1.0, 0.0), dest)
                    assert blk_start.wait(timeout=3.0)
                    for _ in range(extra_queued + 1):
                        router.sendto(cap(0, 1.0, 0.0), dest)
                    acks, deadline = [], time.monotonic() + 1.5
                    while time.monotonic() < deadline and mavlink2.MAV_RESULT_TEMPORARILY_REJECTED not in acks:
                        if select.select([router], [], [], 0.1)[0]:
                            acks.extend(
                                m.result
                                for m in parser.parse_buffer(router.recv(65536)) or []
                                if m.get_type() == "COMMAND_ACK"
                            )
                    assert mavlink2.MAV_RESULT_TEMPORARILY_REJECTED in acks
                    assert mavlink2.MAV_RESULT_DENIED not in acks
                    blk_rel.set()
                    done, deadline = 0, time.monotonic() + 3.0
                    while time.monotonic() < deadline and done < limit:
                        if select.select([router], [], [], 0.1)[0]:
                            done += sum(
                                m.get_type() == "CAMERA_IMAGE_CAPTURED"
                                for m in parser.parse_buffer(router.recv(65536)) or []
                            )
                    assert done == limit and cam_q.image_count == limit
                denied = _send_and_collect(adv_q, [cap(CAM0_COMP, 1.0, 0.0)], want_types={"COMMAND_ACK"}, expected=1)
                assert denied[0].result == mavlink2.MAV_RESULT_DENIED
            finally:
                blk_rel.set()
                adv_q.stop()

    # 4. 6-camera CAMERA_INFORMATION broadcast resolves host once and never under _io_lock.
    adv6 = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, http_port=8080)
    for i in range(6):
        adv6.add(f"cam{i}", 32, 24)
    host_calls: list[bool] = []

    def _probe_local_addresses(_ports: Any) -> Any:
        # Check from a sibling thread because _io_lock is an RLock (re-entrant on the responder thread).
        held: list[bool] = []

        def _check() -> None:
            got = adv6._io_lock.acquire(blocking=False)
            if got:
                adv6._io_lock.release()
            held.append(not got)

        checker = threading.Thread(target=_check)
        checker.start()
        checker.join(timeout=2.0)
        host_calls.append(held[0])
        return iter(("10.0.0.5",))

    with monkeypatch.context() as mp:
        mp.setattr(camera_mod, "_local_addresses", _probe_local_addresses)
        adv6.start()
        try:
            req_bcast = gcs.command_long_encode(
                1, 0, mavlink2.MAV_CMD_REQUEST_MESSAGE, 0, mavlink2.MAVLINK_MSG_ID_CAMERA_INFORMATION, 0, 0, 0, 0, 0, 0
            ).pack(gcs)
            infos = _send_and_collect(adv6, [beat, req_bcast], want_types={"CAMERA_INFORMATION"}, expected=6)
            assert host_calls == [False]
            assert {m.cam_definition_uri for m in infos} == {
                f"http://10.0.0.5:8080/cameras/{COMPONENT + i}/definition.xml" for i in range(6)
            }
        finally:
            adv6.stop()

    # 5. Capture retry preserves index and timestamps while re-resolving file_url against the current advertised host.
    active_hosts: list[str] = []
    adv_retry = Advertiser(gcs_port=GCS_PORT, rtsp_port=RTSP_PORT, captures_dir=tmp_path / "retry_host", http_port=8080)
    cam_retry = adv_retry.add("cam0", 16, 16)
    adv_retry.set_frame(cam_retry, frame)
    with monkeypatch.context() as mp:
        mp.setattr(camera_mod, "_local_addresses", lambda _ports: iter(active_hosts))
        adv_retry.start()
        try:
            first = _send_and_collect(
                adv_retry, [beat, cap(CAM0_COMP, 0.0, 7.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1
            )[0]
            assert first.image_index == 0 and first.file_url == "http://127.0.0.1:8080/captures/cam0-0000.png"
            active_hosts[:] = ["10.0.0.5"]
            time.sleep(0.02)
            retry = _send_and_collect(
                adv_retry, [cap(CAM0_COMP, 0.0, 7.0)], want_types={"CAMERA_IMAGE_CAPTURED"}, expected=1
            )[0]
            assert (retry.image_index, retry.time_boot_ms, retry.time_utc) == (
                first.image_index,
                first.time_boot_ms,
                first.time_utc,
            )
            assert retry.file_url == "http://10.0.0.5:8080/captures/cam0-0000.png"
            assert cam_retry.image_count == 1
        finally:
            adv_retry.stop()


def test_project_catalog_and_preset_companion_pins_require_explicit_trust(tmp_path, monkeypatch):
    """Project catalog and project preset companion pins fail before downloading or executing until trusted."""
    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.companion import runner as companion_runner

    _clear_companion_env(monkeypatch)
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.delenv(pins.variable(companion_runner.NAME), raising=False)

    sha = "a" * 64
    archive_ref = f"https://example.invalid/mavp2p_v1.tar.gz@{sha}"
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(f"pins:\n  companion: {archive_ref}\n")
    project_src = CatalogSource(kind="project", name="project", path=cat_file)

    cat_pin = companion_runner.check_pin(pins.resolve(companion_runner.NAME, [project_src]))
    preset_pin = companion_runner.check_pin(
        pins.resolve(
            companion_runner.NAME,
            [],
            preset_pin=(archive_ref, "preset custom (project)", "project", "project"),
        )
    )

    monkeypatch.setattr(companion_runner, "binary", lambda _pin: pytest.fail("must refuse before binary fetch"))
    monkeypatch.setattr(
        companion_runner, "mediamtx_binary", lambda _pin: pytest.fail("must refuse before mediamtx fetch")
    )

    for idx, pin in enumerate((cat_pin, preset_pin)):
        assert pin.from_project is True
        peer = Companion(
            pin=pin,
            instance=idx,
            log_dir=tmp_path / f"run_{idx}",
            serial={"autopilot": "/dev/null"},
        )
        with pytest.raises(RunError, match=pins.TRUST_PROJECT_PINS_ENV):
            peer.start()

    # Setting NEXUS_TRUST_PROJECT_PINS=1 allows reaching binary resolution.
    reached: list[PeerPin] = []

    class _StopAfterTrust(Exception):
        pass

    def _record_binary(p: PeerPin) -> Path:
        reached.append(p)
        raise _StopAfterTrust

    monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
    monkeypatch.setattr(companion_runner, "binary", _record_binary)
    trusted_peer = Companion(
        pin=cat_pin,
        instance=0,
        log_dir=tmp_path / "run_trusted",
        serial={"autopilot": "/dev/null"},
    )
    with pytest.raises(_StopAfterTrust):
        trusted_peer.start()
    assert reached == [cat_pin]

    # Explicit NEXUS_COMPANION_REF override clears project origin and runs without NEXUS_TRUST_PROJECT_PINS.
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.setenv(pins.variable(companion_runner.NAME), archive_ref)
    env_pin = companion_runner.check_pin(pins.resolve(companion_runner.NAME, [project_src]))
    assert env_pin.from_project is False
    env_peer = Companion(
        pin=env_pin,
        instance=0,
        log_dir=tmp_path / "run_env",
        serial={"autopilot": "/dev/null"},
    )
    with pytest.raises(_StopAfterTrust):
        env_peer.start()
    assert reached[-1] == env_pin
