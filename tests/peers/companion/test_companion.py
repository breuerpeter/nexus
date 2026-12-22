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
import os
import re
import select
import socket
import sys
import tarfile
import threading
import time
import tty
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest
import warp as wp
from pxr import Usd
from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mavlink2

import nexus_uav as nx
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.peers import pins
from nexus_uav._src.peers.companion import GCS_PORT, RTSP_PORT, runner
from nexus_uav._src.peers.companion.camera import COMPONENT, Advertiser, Encoder, encoder_command, mediamtx_config
from nexus_uav._src.peers.companion.runner import Companion
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.usd import peer_names
from tests.usd import sensor_vehicle as sv

GCS_SYSID = 255  # MAVLink system id used by ground stations
CAM0_COMP = mavlink2.MAV_COMP_ID_CAMERA  # 100
CAM1_COMP = mavlink2.MAV_COMP_ID_CAMERA2  # 101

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
            if tick.t.sim_time >= self._due:
                self._due = tick.t.sim_time + self._period
                self.camera.write(nx.Image(tick.t.sim_time, self._pixels))
            return True

        return [nx.Stage("camera", "host", render, writes=(self.camera,))]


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
        mav = mavutil.mavlink.MAVLink(os.fdopen(fd, "wb", buffering=0, closefd=False), srcSystem=1, srcComponent=1)
        try:
            while not self._stop.is_set():
                if not select.select([fd], [], [], 0.1)[0]:
                    continue
                for msg in mav.parse_buffer(os.read(fd, 65536)) or []:
                    if msg.get_type() == "HEARTBEAT" and msg.get_srcSystem() == GCS_SYSID:
                        mav.heartbeat_send(
                            mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_PX4, 0, 0, 0
                        )
        except OSError:
            pass
        finally:
            os.close(fd)


def _companion_scope(*camera_prims: str) -> str:
    """Author a ``Companion`` scope wired to ``Px4Sitl`` and any given camera prim paths."""
    rels = [f"        rel nexus:serial:autopilot = <{sv.PX4_PRIM}>"]
    if camera_prims:
        targets = ", ".join(f"<{path}>" for path in camera_prims)
        rels.append(f"        rel nexus:inputs:camera = [{targets}]")
    body = "\n".join(rels)
    return f'    def Scope "Companion" (\n        prepend apiSchemas = ["NexusCompanionAPI"]\n    )\n    {{\n{body}\n    }}\n'


def _vehicle_with_companion(tmp_path: Path, cameras: tuple[str, ...] = ()) -> str:
    """Write a local fixture vehicle declaring ``Px4Sitl``, ``Companion``, and optional cameras."""
    body_prims = "".join(
        sv.prim(
            name,
            "NexusCameraAPI",
            "int nexus:width = 320\nint nexus:height = 240\nfloat nexus:rate = 24",
            kind="Camera",
        )
        for name in cameras
    )
    camera_paths = tuple(f"{sv.BODY}/{name}" for name in cameras)
    return sv.vehicle(tmp_path, body=body_prims, root=_companion_scope(*camera_paths), px4=True)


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
        mav = mavutil.mavlink.MAVLink(out, srcSystem=GCS_SYSID, srcComponent=mavutil.mavlink.MAV_COMP_ID_MISSIONPLANNER)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                if not select.select([sock], [], [], 0.3)[0]:
                    continue
                data = sock.recv(65536)
            except OSError:
                return False
            if not data:
                return False
            for msg in mav.parse_buffer(data) or []:
                if msg.get_type() == "HEARTBEAT" and msg.autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4:
                    return True
    return False


def _pushed_autopilot(listener: socket.socket, timeout: float) -> tuple[str, int] | None:
    """Return the source address of an autopilot heartbeat received on ``listener``, or ``None``."""
    mav = mavutil.mavlink.MAVLink(None)
    deadline = time.monotonic() + timeout
    while (left := deadline - time.monotonic()) > 0:
        if not select.select([listener], [], [], left)[0]:
            break
        data, source = listener.recvfrom(65536)
        for msg in mav.parse_buffer(data) or []:
            if msg.get_type() == "HEARTBEAT" and msg.autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4:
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
    """``NexusCompanionAPI`` registers its relationships, peer name, and ``nexus.registry`` class."""
    definition = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition("NexusCompanionAPI")
    assert definition is not None
    assert sorted(definition.GetPropertyNames()) == ["nexus:inputs:camera", "nexus:serial:autopilot"]
    assert peer_names()["NexusCompanionAPI"] == "companion"
    assert Registry().resolve("NexusCompanionAPI") is Companion


def test_shipped_pin_resolves_mavp2p_and_mediamtx_and_passes_check(monkeypatch):
    """The shipped ``pin.ref`` populates both ``mavp2p`` and ``mediamtx`` pins and passes ``check_pin``."""
    monkeypatch.delenv("NEXUS_COMPANION_REF", raising=False)
    pin = pins.resolve("companion")
    assert pin is not None
    assert "mavp2p" in pin.ref
    assert "mediamtx" in pin.artifacts
    assert "mediamtx" in pin.artifacts["mediamtx"]
    assert runner.check_pin(pin) is pin


@pytest.mark.parametrize(
    ("ref", "artifacts"),
    [
        (f"https://example.invalid/mavp2p.tar.gz@{'a' * 64}", {}),
        (f"file:///tmp/mavp2p.tar.gz@{'b' * 64}", {"mediamtx": f"file:///tmp/mediamtx.tar.gz@{'c' * 64}"}),
        ("/bin/true", {"mediamtx": "/bin/true"}),
    ],
    ids=["https-url", "file-url-with-mediamtx", "local-binaries"],
)
def test_check_pin_accepts_valid_refs_and_artifacts(ref, artifacts):
    """``check_pin`` accepts valid archive references and executable local paths for both binaries."""
    pin = PeerPin(ref=ref, source="test", artifacts=artifacts)
    assert runner.check_pin(pin) is pin


@pytest.mark.parametrize(
    ("ref", "artifacts"),
    [
        (f"http://example.invalid/mavp2p.tar.gz@{'a' * 64}", {}),
        ("https://example.invalid/mavp2p.tar.gz@notasha", {}),
        ("", {}),
        ("/no/such/binary/mavp2p", {}),
        ("/bin/true", {"mediamtx": f"http://example.invalid/mediamtx.tar.gz@{'a' * 64}"}),
        ("/bin/true", {"mediamtx": "https://example.invalid/mediamtx.tar.gz@short"}),
        ("/bin/true", {"mediamtx": "/no/such/binary/mediamtx"}),
    ],
    ids=[
        "http-scheme",
        "bad-sha",
        "empty-ref",
        "missing-binary",
        "bad-mediamtx-scheme",
        "bad-mediamtx-sha",
        "missing-mediamtx-binary",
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
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path))
    shipped = pins.resolve("companion")
    assert shipped is not None
    mediamtx_sha = shipped.artifacts["mediamtx"].rpartition("@")[2]
    cached_bin = tmp_path / "companion" / mediamtx_sha / "mediamtx"
    cached_bin.parent.mkdir(parents=True)
    cached_bin.write_text("#!/bin/sh\n")
    cached_bin.chmod(0o755)

    monkeypatch.setenv("NEXUS_COMPANION_REF", "/bin/true")
    override_pin = pins.resolve("companion")
    assert override_pin == PeerPin(ref="/bin/true", source="NEXUS_COMPANION_REF", artifacts={})
    assert runner.binary(override_pin) == Path("/bin/true")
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
    pin = PeerPin(ref="/bin/true", source="test")
    peer = Companion(pin=pin, instance=2, log_dir=tmp_path, serial={"autopilot": "/dev/null"})
    assert peer.ports() == {
        "gcs": {"protocol": "tcp", "host": "0.0.0.0", "port": GCS_PORT + 2},
        "rtsp": {"protocol": "tcp", "host": "0.0.0.0", "port": RTSP_PORT + 2, "faultable": False},
    }
    assert peer.artifacts() == {
        "companion_console": str(tmp_path / "companion" / "console.log"),
        "companion_mediamtx": str(tmp_path / "companion" / "mediamtx.log"),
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
    assert "-fps_mode" in encoder_command(640, 480, "rtsp://127.0.0.1:8554/cam0")

    with pytest.raises(ValueError, match="no source pins"):
        Companion(pin=None, instance=0, log_dir=tmp_path, serial={"autopilot": "/dev/null"})
    with pytest.raises(ValueError, match="nexus:serial:autopilot"):
        Companion(pin=pin, instance=0, log_dir=tmp_path, serial={})


@pytest.mark.usefixtures("warp_cpu")
@pytest.mark.parametrize("rtf", [0.0, 2.0])
def test_free_clock_rejects_non_unit_rtf_before_starting_peers(tmp_path, rtf):
    """Because ``Companion.clock == "free"``, builds at any real-time factor other than 1 fail before starting."""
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


def test_advertiser_heartbeats_and_answers_camera_and_stream_info_in_component_order():
    """``Advertiser`` emits camera heartbeats and answers discovery for cameras 100 and 101 in order."""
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
    assert len(streams) == 1 and streams[0].get_srcComponent() == CAM1_COMP
    assert streams[0].uri == f"rtsp://127.0.0.1:{RTSP_PORT}/cam1"


def test_advertiser_ignores_non_autopilot_sysid_and_survives_malformed_frames_and_nan():
    """Non-autopilot heartbeats, corrupt checksums, and NaN/fractional request ids leave ``Advertiser`` answering."""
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
        with pytest.raises(RuntimeError, match=re.escape(str(log_path))):
            encoder.put(np.zeros((2, 2, 3), dtype=np.uint8))
    finally:
        encoder.close()


# --- Live mavp2p + mediamtx integration tests on CPU ---


@pytest.mark.xdist_group("companion_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_live_companion_bridges_gcs_faults_udp_push_cameras_and_unproxied_rtsp(tmp_path, monkeypatch, fake_ffmpeg):
    """A CPU run with ``NexusCompanionAPI`` routes GCS TCP, link faults, UDP push, two cameras, and RTSP cleanly."""
    if _listening(GCS_PORT) or _listening(RTSP_PORT):
        pytest.skip(f"another process holds {GCS_PORT} or {RTSP_PORT} on this machine")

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
            mav = mavutil.mavlink.MAVLink(
                None, srcSystem=GCS_SYSID, srcComponent=mavutil.mavlink.MAV_COMP_ID_MISSIONPLANNER
            )
            beat = mav.heartbeat_encode(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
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

            # Unproxied RTSP allows loopback ANNOUNCE and blocks LAN ANNOUNCE while allowing LAN DESCRIBE.
            assert _rtsp_status("127.0.0.1", RTSP_PORT, "ANNOUNCE").startswith("RTSP/1.0 200")
            lan = _lan_address()
            if lan is not None:
                assert _rtsp_status(lan, RTSP_PORT, "ANNOUNCE").startswith("RTSP/1.0 401")
                assert _rtsp_status(lan, RTSP_PORT, "DESCRIBE").startswith("RTSP/1.0 404")

    # Teardown releases both served ports cleanly.
    assert not _listening(GCS_PORT)
    assert not _listening(RTSP_PORT)


@pytest.mark.xdist_group("companion_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_live_companion_bumps_instance_when_base_port_is_busy(tmp_path, monkeypatch):
    """When port 5790 is busy, the companion run claims instance 1 and serves 5791 and 8555."""
    if _listening(GCS_PORT) or _listening(GCS_PORT + 1) or _listening(RTSP_PORT + 1):
        pytest.skip("companion instance 0 or 1 ports are busy on this machine")

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    vehicle = _vehicle_with_companion(tmp_path)
    registry = nx.Registry({"NexusPx4SitlAPI": _StandInAutopilot, "NexusPx4API_1": _StandInController})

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
            assert ports["rtsp"] == {"protocol": "tcp", "host": "0.0.0.0", "port": RTSP_PORT + 1, "faultable": False}
            assert _hears_autopilot(GCS_PORT + 1)
            assert _hears_autopilot(proxy_port)
            assert urlparse(f"rtsp://127.0.0.1:{ports['rtsp']['port']}/cam0").port == RTSP_PORT + 1

    assert not _listening(GCS_PORT + 1)
    assert not _listening(RTSP_PORT + 1)
