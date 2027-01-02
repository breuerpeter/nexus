"""Unit and integration tests for :class:`OusterUdpPeer`, :class:`OusterUdpFake`, and Ouster OS1 protocol packing.

Covers Firmware 3.x ``RNG19_RFL8_SIG16_NIR16`` User Datagram Protocol (UDP) lidar packet layout,
``LEGACY`` 48-byte Inertial Measurement Unit (IMU) packets with Forward Right Down (FRD) to Forward
Left Up (FLU) axis conversion and deduplication, seven-section metadata generation, live Hypertext
Transfer Protocol (HTTP) and legacy Transmission Control Protocol (TCP) servers (including origin
and media-type guards, staged and active config, half-close draining, bounded buffers, and clean
shutdown), First-In First-Out (FIFO) delay and rate-limit fault injection, IPv4/IPv6 retargeting
with off-tick Domain Name System (DNS) resolution, mount orientation checks, and end-to-end
two-pass Universal Scene Description (USD) sibling port discovery with ``WarpLidarSensor`` and
``AppContainerFake``.
"""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nexus_uav import BuildContext, LidarScan, PointCloud
from nexus_uav._src.peers.ouster_udp.protocol import (
    CHANNEL_BLOCK_BYTES,
    COLUMN_HEADER_BYTES,
    COLUMNS_PER_PACKET,
    IMU_PACKET_BYTES,
    MAX_RANGE_MM,
    PACKET_HEADER_BYTES,
    STANDARD_GRAVITY,
    build_sensor_metadata,
    lidar_packet_size,
    normalize_scan_to_cw,
    pack_imu_packet,
    pack_lidar_packets,
    parse_prod_sn,
)
from nexus_uav._src.peers.ouster_udp.runner import OusterUdpPeer
from nexus_uav.ouster_udp import OusterUdpFake


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _free_consecutive_tcp_ports() -> int:
    """Find a TCP port ``p`` where both ``p`` and ``p + 1`` are bindable on loopback."""
    for _ in range(64):
        base = _free_tcp_port()
        if base >= 65535:
            continue
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1,
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2,
        ):
            try:
                s1.bind(("127.0.0.1", base))
                s2.bind(("127.0.0.1", base + 1))
                return base
            except OSError:
                continue
    raise RuntimeError("could not allocate two consecutive free loopback TCP ports")


def _free_udp_socket(*, family: int = socket.AF_INET) -> tuple[socket.socket, int]:
    host = "::1" if family == socket.AF_INET6 else "127.0.0.1"
    sock = socket.socket(family, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind((host, 0))
    sock.settimeout(2.0)
    return sock, int(sock.getsockname()[1])


def _http_json(
    port: int,
    path: str,
    *,
    method: str = "GET",
    payload: Any = None,
    extra_headers: dict[str, str] | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, Any]]:
    data = raw_body if raw_body is not None else (None if payload is None else json.dumps(payload).encode("utf-8"))
    headers: dict[str, str] = {}
    if raw_body is None and payload is not None:
        headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def _tcp_cmd(port: int, command: str, *, half_close: bool = False) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
        sock.sendall((command + "\n").encode("utf-8"))
        if half_close:
            sock.shutdown(socket.SHUT_WR)
        chunks = bytearray()
        while True:
            part = sock.recv(65536)
            if not part:
                break
            chunks.extend(part)
            if not half_close and b"\n" in chunks:
                break
        return chunks.decode("utf-8").splitlines()[0]


def _synthetic_scan(
    *,
    channels: int = 64,
    width: int = 64,
    clockwise: bool = True,
    start_az_deg: float = 0.0,
) -> LidarScan:
    elev = np.linspace(22.5, -22.5, channels, dtype=np.float32)
    sign = -1.0 if clockwise else 1.0
    az = (start_az_deg + sign * np.linspace(0.0, 360.0, width, endpoint=False, dtype=np.float32)).astype(np.float32)
    ranges = np.zeros((channels, width), dtype=np.float32)
    ranges[0, 0] = 5.0  # +X target
    ranges[1, width // 4] = 12.345  # -Y if clockwise, +Y if counter-clockwise
    ranges[channels - 1, width - 1] = 600.0  # clamps to MAX_RANGE_MM (524,287 mm)
    col_ts = (1_000_000_000 + np.arange(width, dtype=np.int64) * 10_000).astype(np.int64)
    intensity = np.zeros((channels, width), dtype=np.float32)
    intensity[0, 0] = 180.0
    intensity[1, width // 4] = 95.0
    near_ir = np.zeros((channels, width), dtype=np.uint16)
    near_ir[0, 0] = 432
    return LidarScan(
        ranges_m=ranges,
        elevation_deg=elev,
        azimuth_deg=az,
        col_timestamps_ns=col_ts,
        intensity=intensity,
        near_ir=near_ir,
    )


def test_lidar_packet_sizes_and_wire_layout_fields() -> None:
    """``pack_lidar_packets`` matches exact OS1 Firmware 3.x ``RNG19_RFL8_SIG16_NIR16`` byte offsets."""
    assert lidar_packet_size(32) == 6400
    assert lidar_packet_size(64) == 12544
    assert lidar_packet_size(128) == 24832

    scan = _synthetic_scan(channels=64, width=64, clockwise=True)
    init_id = 0x123456
    prod_sn = parse_prod_sn("992200000001")
    packets = pack_lidar_packets(scan, frame_id=0x10005, init_id=init_id, prod_sn=prod_sn)
    assert len(packets) == 64 // COLUMNS_PER_PACKET == 4
    assert all(len(p) == 12544 for p in packets)

    p0 = packets[0]
    pkt_type, frame_id = struct.unpack_from("<HH", p0, 0)
    assert pkt_type == 1 and frame_id == 5
    assert int.from_bytes(p0[4:7], "little") == init_id
    assert int.from_bytes(p0[7:12], "little") == prod_sn
    assert p0[12:32] == bytes(20)

    col_size = 12 + 12 * 64
    ts0, mid0, status0 = struct.unpack_from("<QHH", p0, 32)
    assert (ts0, mid0, status0) == (1_000_000_000, 0, 0x0001)
    rng_mm, rfl, res0, sig, nir, res1 = struct.unpack_from("<IBBHHH", p0, 32 + 12)
    assert (rng_mm, rfl, res0, sig, nir, res1) == (5000, 180, 0, 180, 432, 0)

    miss = struct.unpack_from("<IBBHHH", p0, 32 + 12 + 2 * 12)
    assert miss == (0, 0, 0, 0, 0, 0)

    p1 = packets[1]
    assert struct.unpack_from("<QHH", p1, 32) == (1_000_160_000, 16, 0x0001)
    assert struct.unpack_from("<IBBHHH", p1, 32 + 12 + 12) == (12345, 95, 0, 95, 0, 0)

    p3 = packets[3]
    col15_off = 32 + 15 * col_size
    assert struct.unpack_from("<QHH", p3, col15_off)[1] == 63
    assert struct.unpack_from("<IBBHHH", p3, col15_off + 12 + 63 * 12)[0] == MAX_RANGE_MM

    assert p0[-32:] == bytes(32)
    assert struct.unpack_from("<Q", p0, len(p0) - 8)[0] == 0


def test_ccw_scan_reorders_to_ouster_cw_measurement_ids_and_validates_bad_scans() -> None:
    """Counter-clockwise scans remap ``m -> (-m) % W`` so Ouster CW columns match sensor FLU azimuths."""
    # Counter-clockwise scan with width=16: col 0 is +X (0 deg), col 4 is +Y (+90 deg), col 12 is -Y (+270 deg).
    scan_ccw = _synthetic_scan(channels=4, width=16, clockwise=False, start_az_deg=5.0)
    ranges_cw, ts_cw, _inten, _nir, alt, beam_az = normalize_scan_to_cw(scan_ccw)
    assert ranges_cw[0, 0] == pytest.approx(5.0)
    assert ranges_cw[1, 12] == pytest.approx(12.345)
    assert ranges_cw[1, 4] == 0.0
    assert ts_cw[12] == scan_ccw.col_timestamps_ns[4]
    assert len(alt) == 4 and all(a == pytest.approx(-5.0) for a in beam_az)

    bad_w = LidarScan(
        ranges_m=np.zeros((4, 10), dtype=np.float32),
        elevation_deg=np.zeros(4, dtype=np.float32),
        azimuth_deg=np.zeros(10, dtype=np.float32),
        col_timestamps_ns=np.zeros(10, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="multiple of columns_per_packet"):
        pack_lidar_packets(bad_w, frame_id=1, init_id=1, prod_sn=1)

    # Partial-sector (90 deg) and non-uniform azimuth sweeps fail loudly rather than mapping onto 360 deg.
    sector_90 = LidarScan(
        ranges_m=np.zeros((4, 16), dtype=np.float32),
        elevation_deg=np.linspace(-10.0, 10.0, 4, dtype=np.float32),
        azimuth_deg=np.linspace(0.0, 90.0, 16, endpoint=False, dtype=np.float32),
        col_timestamps_ns=np.arange(16, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="uniform 360-degree encoder grid"):
        normalize_scan_to_cw(sector_90)

    non_uniform = LidarScan(
        ranges_m=np.zeros((4, 16), dtype=np.float32),
        elevation_deg=np.linspace(-10.0, 10.0, 4, dtype=np.float32),
        azimuth_deg=np.array([0.0, -22.5, -45.0, -70.0, *np.linspace(-90.0, -337.5, 12)], dtype=np.float32),
        col_timestamps_ns=np.arange(16, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="uniform 360-degree encoder grid"):
        normalize_scan_to_cw(non_uniform)


def test_imu_packet_frd_to_flu_units_and_metadata_schema() -> None:
    """``pack_imu_packet`` encodes 48-byte ``LEGACY`` packets in FLU g and deg/s; metadata holds 7 sections."""
    pkt = pack_imu_packet(
        2_500_000_000,
        accel_frd_mps2=(STANDARD_GRAVITY * 0.5, STANDARD_GRAVITY * 0.25, -STANDARD_GRAVITY),
        gyro_frd_rads=(math.radians(10.0), math.radians(-20.0), math.radians(30.0)),
    )
    assert len(pkt) == IMU_PACKET_BYTES == 48
    sys_ts, acc_ts, gyro_ts, la_x, la_y, la_z, av_x, av_y, av_z = struct.unpack("<QQQffffff", pkt)
    assert (sys_ts, acc_ts, gyro_ts) == (2_500_000_000, 2_500_000_000, 2_500_000_000)
    assert (la_x, la_y, la_z) == pytest.approx((0.5, -0.25, 1.0), abs=1e-5)
    assert (av_x, av_y, av_z) == pytest.approx((10.0, 20.0, -30.0), abs=1e-4)

    meta = build_sensor_metadata(pixels_per_column=64, columns_per_frame=1024, fps=10)
    assert set(meta) == {
        "sensor_info",
        "calibration_status",
        "config_params",
        "lidar_data_format",
        "beam_intrinsics",
        "lidar_intrinsics",
        "imu_intrinsics",
    }
    assert meta["sensor_info"]["firmware_rev"] == "v3.1.0"
    assert meta["sensor_info"]["udp_profile_lidar"] == "RNG19_RFL8_SIG16_NIR16"
    assert meta["sensor_info"]["udp_profile_imu"] == "LEGACY"
    assert meta["config_params"]["lidar_mode"] == "1024x10"
    assert meta["lidar_data_format"]["columns_per_packet"] == 16
    assert meta["lidar_data_format"]["column_window"] == [0, 1023]
    assert len(meta["beam_intrinsics"]["beam_altitude_angles"]) == 64

    # Non-standard widths or (width, fps) rates advertise "UNKNOWN" rather than inventing invalid Ouster modes.
    for w, fps, expected_mode in (
        (512, 10, "512x10"),
        (512, 20, "512x20"),
        (1024, 10, "1024x10"),
        (1024, 20, "1024x20"),
        (2048, 10, "2048x10"),
        (4096, 5, "4096x5"),
        (1024, 25, "UNKNOWN"),
        (2048, 20, "UNKNOWN"),
        (64, 25, "UNKNOWN"),
    ):
        cfg = build_sensor_metadata(pixels_per_column=16, columns_per_frame=w, fps=fps)
        assert cfg["config_params"]["lidar_mode"] == expected_mode
        assert cfg["lidar_data_format"]["columns_per_frame"] == w


def test_live_http_tcp_staging_security_half_close_and_shutdown(tmp_path: Path, monkeypatch) -> None:
    """Live ``OusterUdpPeer`` enforces HTTP origin/media-type guards, staged and active config, TCP half-close, and clean shutdown."""
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_tcp_port()
    tcp_port = _free_tcp_port()
    while tcp_port == http_port:
        tcp_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()
    lidar_sock2, lidar_port2 = _free_udp_socket()
    lidar_sock3, lidar_port3 = _free_udp_socket()
    baseline_threads = {t.ident for t in threading.enumerate()}

    try:
        peer = OusterUdpPeer(
            udp_dest="127.0.0.1",
            lidar_port=lidar_port,
            imu_port=imu_port,
            http_port=http_port,
            tcp_port=tcp_port,
            prod_line="OS-1-32",
            prod_sn="992200000042",
        )
        peer.start()
        assert peer.alive()
        assert set(peer.ports()) == {"ouster_http", "ouster_lidar", "ouster_imu", "ouster_tcp"}

        # 1. Cross-origin, Host, and media-type protection on HTTP.
        assert (
            _http_json(http_port, "/api/v1/sensor/config", extra_headers={"Origin": "https://evil.example"})[0] == 403
        )
        assert _http_json(http_port, "/api/v1/sensor/config", extra_headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert (
            _http_json(
                http_port,
                "/api/v1/sensor/config",
                method="POST",
                raw_body=b'{"udp_port_lidar": 7999}',
                extra_headers={"Content-Type": "text/plain"},
            )[0]
            == 415
        )
        assert (
            _http_json(http_port, "/api/v1/sensor/config", method="POST", raw_body=b'{"udp_port_lidar": 7999}')[0]
            == 415
        )

        # 2. HTTP GET endpoints.
        status, fw = _http_json(http_port, "/api/v1/system/firmware")
        assert status == 200 and fw == {"fw": "v3.1.0"}

        status, full_meta = _http_json(http_port, "/api/v1/sensor/metadata")
        assert status == 200 and full_meta["sensor_info"]["prod_sn"] == "992200000042"
        for section in (
            "sensor_info",
            "calibration_status",
            "config_params",
            "lidar_data_format",
            "beam_intrinsics",
            "lidar_intrinsics",
            "imu_intrinsics",
        ):
            st, sec_obj = _http_json(http_port, f"/api/v1/sensor/metadata/{section}")
            assert st == 200 and sec_obj == full_meta[section]
        assert _http_json(http_port, "/api/v1/sensor/metadata/nonexistent")[0] == 404

        # 3. Staged and active HTTP config: staging=true&reinit=false must not redirect live traffic.
        status, staged_cfg = _http_json(
            http_port,
            "/api/v1/sensor/config?staging=true&reinit=false",
            method="POST",
            payload={"udp_port_lidar": lidar_port2},
        )
        assert status == 200 and staged_cfg["udp_port_lidar"] == lidar_port2
        assert _http_json(http_port, "/api/v1/sensor/config")[1]["udp_port_lidar"] == lidar_port
        assert _http_json(http_port, "/api/v1/sensor/config?staging=true")[1]["udp_port_lidar"] == lidar_port2

        # Live packets still land on initial lidar_port while lidar_port2 stays quiet.
        scan = _synthetic_scan(channels=32, width=32, clockwise=True)
        peer.take("lidar", "lidar", PointCloud(0.1, np.empty((0, 3), dtype=np.float32), scan=scan))
        got = [lidar_sock.recv(65536) for _ in range(2)]
        assert [len(p) for p in got] == [6400, 6400]
        lidar_sock2.settimeout(0.05)
        with pytest.raises(TimeoutError):
            lidar_sock2.recv(65536)

        # Promoting staged config via reinit=true activates lidar_port2 and bumps initialization_id.
        status, promoted = _http_json(
            http_port, "/api/v1/sensor/config?staging=true&reinit=true", method="POST", payload={}
        )
        assert status == 200 and promoted["udp_port_lidar"] == lidar_port2
        assert _http_json(http_port, "/api/v1/sensor/metadata/sensor_info")[1]["initialization_id"] == 2

        lidar_sock2.settimeout(2.0)
        peer.take("lidar", "lidar", PointCloud(0.2, np.empty((0, 3), dtype=np.float32), scan=scan))
        got2 = [lidar_sock2.recv(65536) for _ in range(2)]
        assert struct.unpack_from("<HH", got2[0], 0) == (1, 2)
        assert int.from_bytes(got2[0][4:7], "little") == 2

        # Direct POST /api/v1/sensor/config (no staging=true) updates active immediately.
        assert (
            _http_json(http_port, "/api/v1/sensor/config", method="POST", payload={"udp_port_lidar": 70000})[0] == 400
        )
        assert (
            _http_json(http_port, "/api/v1/sensor/config", method="POST", payload={"udp_port_lidar": imu_port})[0]
            == 400
        )
        status, direct = _http_json(
            http_port, "/api/v1/sensor/config", method="POST", payload={"udp_port_lidar": lidar_port3}
        )
        assert status == 200 and direct["udp_port_lidar"] == lidar_port3
        assert (
            _http_json(http_port, "/api/v1/sensor/cmd/set_udp_dest_auto", method="POST")[1]["udp_dest"] == "127.0.0.1"
        )
        assert _http_json(http_port, "/api/v1/sensor/cmd/reinitialize", method="POST")[1]["initialization_id"] == 3

        # 4. IMU deduplication by sample.time.
        imu_sample = SimpleNamespace(time=0.25, accel=(0.0, 0.0, -STANDARD_GRAVITY), gyro=(0.1, -0.2, 0.3))
        peer.take("imu", "imu", imu_sample)
        peer.take("imu", "imu", imu_sample)
        assert len(imu_sock.recv(1024)) == 48
        imu_sock.settimeout(0.1)
        with pytest.raises(TimeoutError):
            imu_sock.recv(1024)

        # 5. Legacy TCP command server: staged and active config, write-half-close draining, and bounded slow client.
        assert json.loads(_tcp_cmd(tcp_port, "get_metadata", half_close=True))["sensor_info"]["initialization_id"] == 3
        assert _tcp_cmd(tcp_port, f"set_config_param udp_port_lidar {lidar_port}") == "set_config_param"
        assert json.loads(_tcp_cmd(tcp_port, "get_config_param active"))["udp_port_lidar"] == lidar_port3
        assert json.loads(_tcp_cmd(tcp_port, "get_config_param staged"))["udp_port_lidar"] == lidar_port
        assert _tcp_cmd(tcp_port, "reinitialize") == "reinitialize"
        assert json.loads(_tcp_cmd(tcp_port, "get_config_param active"))["udp_port_lidar"] == lidar_port
        assert json.loads(_tcp_cmd(tcp_port, "get_sensor_info"))["initialization_id"] == 4
        assert _tcp_cmd(tcp_port, "bogus_cmd").startswith("error:")

        # Browser-originated HTTP framing and invalid-first-line pipelining over TCP must not mutate config.
        with socket.create_connection(("127.0.0.1", tcp_port), timeout=2.0) as smuggle:
            smuggle.sendall(
                (
                    f"POST / HTTP/1.1\r\nHost: 127.0.0.1:{tcp_port}\r\nContent-Type: text/plain\r\n\r\n"
                    f"set_config_param udp_port_lidar {lidar_port3}\nreinitialize\n"
                ).encode()
            )
            smuggle.settimeout(1.0)
            assert smuggle.recv(1024) == b""
        with socket.create_connection(("127.0.0.1", tcp_port), timeout=2.0) as bad_pipe:
            bad_pipe.sendall(f"bogus_first\nset_config_param udp_port_lidar {lidar_port3}\nreinitialize\n".encode())
            bad_pipe.settimeout(1.0)
            reply = bad_pipe.recv(4096).decode("utf-8")
            assert reply.startswith("error:")
            assert bad_pipe.recv(1024) == b""
        assert json.loads(_tcp_cmd(tcp_port, "get_config_param active"))["udp_port_lidar"] == lidar_port
        assert json.loads(_tcp_cmd(tcp_port, "get_config_param staged"))["udp_port_lidar"] == lidar_port

        # Slow TCP client pipelining without reading can't grow server memory without bound.
        with socket.create_connection(("127.0.0.1", tcp_port), timeout=2.0) as slow_sock:
            slow_sock.settimeout(1.0)
            try:
                slow_sock.sendall(b"get_metadata\n" * 400)
            except OSError:
                pass
            time.sleep(0.05)
        assert peer.alive()

        # 6. Stalled half-open HTTP POST client must not hang peer.close() or mutate state after stop.
        stalled = socket.create_connection(("127.0.0.1", http_port), timeout=2.0)
        stalled.sendall(
            (
                f"POST /api/v1/sensor/config HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{http_port}\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: 32\r\n\r\n"
                '{"udp_port_lidar":'
            ).encode()
        )
        time.sleep(0.05)
        t_close = time.monotonic()
        peer.close()
        peer.close()
        assert time.monotonic() - t_close < 3.0
        stalled.close()
        assert not peer.alive()
        assert peer.lidar_port == lidar_port  # stalled POST never committed

        # Verify zero leaked threads of any name (including HTTP request threads).
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if not [t for t in threading.enumerate() if t.ident not in baseline_threads]:
                break
            time.sleep(0.02)
        assert [t.name for t in threading.enumerate() if t.ident not in baseline_threads] == []

        # Custom loopback bind_host (127.0.0.2) accepts requests to its canonical Host while rejecting foreign Hosts.
        alt_http = _free_tcp_port()
        with OusterUdpPeer(
            bind_host="127.0.0.2",
            lidar_port=lidar_port,
            imu_port=imu_port,
            http_port=alt_http,
            tcp_port=0,
        ):
            req_ok = urllib.request.Request(f"http://127.0.0.2:{alt_http}/api/v1/system/firmware")
            with urllib.request.urlopen(req_ok, timeout=2.0) as resp:
                assert resp.status == 200 and json.loads(resp.read().decode("utf-8")) == {"fw": "v3.1.0"}
            req_bad = urllib.request.Request(
                f"http://127.0.0.2:{alt_http}/api/v1/system/firmware", headers={"Host": "evil.example"}
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_bad, timeout=2.0)
            assert exc_info.value.code == 403
    finally:
        lidar_sock.close()
        imu_sock.close()
        lidar_sock2.close()
        lidar_sock3.close()


def test_delay_recovery_fifo_rate_limit_no_starvation_ipv6_and_off_tick_dns(tmp_path: Path, monkeypatch) -> None:
    """Covers FIFO delay recovery, non-starving rate limiting, IPv6 retargeting, and zero DNS on ``take()``."""
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()

    try:
        with OusterUdpPeer(
            udp_dest="localhost",
            lidar_port=lidar_port,
            imu_port=imu_port,
            http_port=http_port,
            tcp_port=0,
        ) as peer:
            # 1. Hostname resolved at start(); take() must never invoke socket.getaddrinfo.
            real_getaddrinfo = socket.getaddrinfo
            monkeypatch.setattr(
                socket,
                "getaddrinfo",
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("DNS lookup on tick thread")),
            )
            imu_relay = peer.fault_links()["ouster_imu"]
            imu_relay.set_delay_ms(80.0)
            peer.take("imu", "imu", SimpleNamespace(time=1.0, accel=(0.0, 0.0, -9.80665), gyro=(0.0, 0.0, 0.0)))
            time.sleep(0.01)
            # Clearing delay mid-flight must keep sample 1 ahead of sample 2 (strict FIFO).
            imu_relay.set_delay_ms(0.0)
            peer.take("imu", "imu", SimpleNamespace(time=2.0, accel=(0.0, 0.0, -9.80665), gyro=(0.0, 0.0, 0.0)))
            p1 = imu_sock.recv(1024)
            p2 = imu_sock.recv(1024)
            assert struct.unpack_from("<Q", p1, 0)[0] == 1_000_000_000
            assert struct.unpack_from("<Q", p2, 0)[0] == 2_000_000_000

            # 2. Rate limiting under heavy oversubscription tail-drops excess frames without starving queued packets.
            lidar_relay = peer.fault_links()["ouster_lidar"]
            lidar_relay.set_rate_kbps(10000.0)  # ~100 packets/s for 12.5 KB packets
            big_scan = _synthetic_scan(channels=64, width=1024, clockwise=True)
            for idx in range(70):  # 70 * 64 = 4480 > _MAX_QUEUED_PACKETS (4096)
                peer.take("lidar", "lidar", PointCloud(float(idx), np.empty((0, 3), dtype=np.float32), scan=big_scan))
            got_paced = [lidar_sock.recv(65536) for _ in range(5)]
            assert all(len(p) == 12544 for p in got_paced)
            lidar_relay.cut()
            lidar_relay.set_rate_kbps(None)
            lidar_relay.restore()

            # 2b. Small frames obey whole-frame capacity checks instead of enqueuing partial frames.
            with lidar_relay._cond:
                lidar_relay._queue.clear()
                dummy_dest = lidar_relay._dest
                lidar_relay._queue.extend((time.monotonic() + 10.0, b"x", dummy_dest, 0.0) for _ in range(4095))
            lidar_relay.send_batch([b"a", b"b", b"c", b"d"])
            with lidar_relay._cond:
                assert len(lidar_relay._queue) == 4095
                lidar_relay._queue.clear()
                lidar_relay._last_due = 0.0
                lidar_relay._next_send_t = 0.0

            # 2c. Generation check drops stale frames packed before a concurrent reinitialize.
            _old_id, _sn, old_gen = peer.config_state.header_identity()
            peer.config_state.reinitialize()
            lidar_sock.settimeout(0.05)
            while True:
                try:
                    lidar_sock.recv(65536)
                except TimeoutError:
                    break
            lidar_relay.send_batch([b"stale-frame-pkt"], expected_generation=old_gen)
            with pytest.raises(TimeoutError):
                lidar_sock.recv(65536)
            lidar_sock.settimeout(2.0)

            # 3. Runtime IPv4 -> IPv6 and delayed IPv6 -> IPv4 retargeting clears stale queued traffic safely.
            monkeypatch.setattr(socket, "getaddrinfo", real_getaddrinfo)
            if socket.has_ipv6:
                try:
                    v6_sock, v6_port = _free_udp_socket(family=socket.AF_INET6)
                except OSError:
                    v6_sock = None
                    v6_port = 0
                if v6_sock is not None:
                    try:
                        st, updated = _http_json(
                            http_port,
                            "/api/v1/sensor/config",
                            method="POST",
                            payload={"udp_dest": "::1", "udp_port_imu": v6_port},
                        )
                        assert st == 200 and updated["udp_dest"] == "::1" and updated["udp_port_imu"] == v6_port
                        peer.take(
                            "imu", "imu", SimpleNamespace(time=3.0, accel=(0.0, 0.0, -9.80665), gyro=(0.0, 0.0, 0.0))
                        )
                        assert len(v6_sock.recv(1024)) == 48
                        # Queue a delayed IPv6 IMU packet, then immediately switch back to IPv4.
                        imu_relay.set_delay_ms(200.0)
                        peer.take(
                            "imu", "imu", SimpleNamespace(time=4.0, accel=(0.0, 0.0, -9.80665), gyro=(0.0, 0.0, 0.0))
                        )
                        st_back, updated_back = _http_json(
                            http_port,
                            "/api/v1/sensor/config",
                            method="POST",
                            payload={"udp_dest": "127.0.0.1", "udp_port_imu": imu_port},
                        )
                        assert st_back == 200 and updated_back["udp_dest"] == "127.0.0.1"
                        imu_relay.set_delay_ms(0.0)
                        # Stale IPv6 packet must not leak to v6_sock or crash the IPv4 socket worker.
                        v6_sock.settimeout(0.08)
                        with pytest.raises(TimeoutError):
                            v6_sock.recv(1024)
                        peer.take(
                            "imu", "imu", SimpleNamespace(time=5.0, accel=(0.0, 0.0, -9.80665), gyro=(0.0, 0.0, 0.0))
                        )
                        assert struct.unpack_from("<Q", imu_sock.recv(1024), 0)[0] == 5_000_000_000
                    finally:
                        v6_sock.close()

        # 4. Slow DNS resolution runs off-lock (never stalls take/ports) and can't commit after stop().
        dns_started = threading.Event()
        dns_release = threading.Event()

        def _slow_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
            if host == "slow-dns.test":
                dns_started.set()
                dns_release.wait(timeout=5.0)
                return [(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP, "", ("127.0.0.1", int(port or 0)))]
            return real_getaddrinfo(host, port, *args, **kwargs)

        slow_http = _free_tcp_port()
        monkeypatch.setattr(socket, "getaddrinfo", _slow_getaddrinfo)
        peer_dns = OusterUdpPeer(
            udp_dest="127.0.0.1", lidar_port=lidar_port, imu_port=imu_port, http_port=slow_http, tcp_port=0
        )
        peer_dns.start()
        post_result: list[int] = []

        def _post_slow() -> None:
            try:
                code, _ = _http_json(
                    slow_http, "/api/v1/sensor/config", method="POST", payload={"udp_dest": "slow-dns.test"}
                )
                post_result.append(code)
            except OSError:
                post_result.append(0)

        t_post = threading.Thread(target=_post_slow, daemon=True)
        t_post.start()
        assert dns_started.wait(timeout=2.0)
        # While DNS blocks, both ports() and take() must complete immediately without waiting.
        t0 = time.monotonic()
        assert peer_dns.ports()["ouster_lidar"]["host"] == "127.0.0.1"
        small_scan = _synthetic_scan(channels=16, width=16, clockwise=True)
        peer_dns.take("lidar", "lidar", PointCloud(0.1, np.empty((0, 3), dtype=np.float32), scan=small_scan))
        assert time.monotonic() - t0 < 0.1
        # Stop the peer while DNS still blocks, then unblock DNS and verify no post-close commit occurs.
        peer_dns.stop()
        dns_release.set()
        t_post.join(timeout=3.0)
        assert peer_dns.udp_dest == "127.0.0.1"
        assert peer_dns._udp_claims == {}
        assert peer_dns._udp_sock is None
    finally:
        lidar_sock.close()
        imu_sock.close()


def test_concurrent_udp_port_isolation_usd_intrinsics_and_imu_mounts(tmp_path: Path, monkeypatch) -> None:
    """Checks stride-2 UDP isolation, push-port claims, USD intrinsics parity, and IMU mount orientation handling."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))

    # 1. Default instance 0 (7502/7503) and instance 1 (7504/7505) never collide on UDP destinations.
    p0 = OusterUdpPeer(instance=0, tcp_port=0)
    p1 = OusterUdpPeer(instance=1, tcp_port=0)
    assert (p0.lidar_port, p0.imu_port) == (7502, 7503)
    assert (p1.lidar_port, p1.imu_port) == (7504, 7505)

    # Active push-port claims prevent a second peer from colliding (including via resolved loopback host aliases).
    http_a = _free_tcp_port()
    http_b = _free_consecutive_tcp_ports()
    while http_b == http_a or http_b + 1 == http_a:
        http_b = _free_consecutive_tcp_ports()
    prebound_rx, shared_lidar_port = _free_udp_socket()
    imu_rx_a, imu_a = _free_udp_socket()
    real_getaddrinfo = socket.getaddrinfo

    def _alias_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        if host == "local-alias.test":
            return [(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP, "", ("127.0.0.1", int(port or 0)))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    try:
        with OusterUdpPeer(lidar_port=shared_lidar_port, imu_port=imu_a, http_port=http_a, tcp_port=0) as peer_a:
            assert peer_a.alive()
            probe = OusterUdpPeer.instance_free_for(
                {"lidar_port": shared_lidar_port, "imu_port": imu_a, "http_port": http_b, "tcp_port": 0}
            )
            assert probe(0) is False  # claimed UDP destinations block instance 0
            assert probe(1) is True  # instance 1 strides +2 to unclaimed destinations

            # A hostname alias resolving to 127.0.0.1 is still treated as loopback for push-port isolation.
            monkeypatch.setattr(socket, "getaddrinfo", _alias_getaddrinfo)
            alias_probe = OusterUdpPeer.instance_free_for(
                {
                    "udp_dest": "local-alias.test",
                    "lidar_port": shared_lidar_port,
                    "imu_port": imu_a,
                    "http_port": http_b,
                    "tcp_port": 0,
                }
            )
            assert alias_probe(0) is False
            assert alias_probe(1) is True
            monkeypatch.setattr(socket, "getaddrinfo", real_getaddrinfo)
    finally:
        prebound_rx.close()
        imu_rx_a.close()

    # 2. USD intrinsics parity: startAzimuthOffsetDeg on default 64 channels, fps from nexus:rate only, non-16 & rate=0 rejection.
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/vehicle/body")
    lidar_p = stage.DefinePrim("/vehicle/body/Lidar", "OmniLidar")
    lidar_p.CreateAttribute("omni:sensor:Core:startAzimuthOffsetDeg", Sdf.ValueTypeNames.Float).Set(90.0)
    lidar_p.CreateAttribute("omni:sensor:Core:scanRateBaseHz", Sdf.ValueTypeNames.UInt).Set(25)
    lidar_p.CreateAttribute("omni:sensor:Core:reportRateBaseHz", Sdf.ValueTypeNames.UInt).Set(25 * 512)
    ctx = BuildContext(stage=stage, inputs={"lidar": ("/vehicle/body/Lidar",)})
    peer_usd = OusterUdpPeer.from_usd(ctx, {"tcp_port": 0})
    meta_usd = peer_usd.config_state.metadata()
    assert meta_usd["lidar_data_format"]["pixels_per_column"] == 64
    assert meta_usd["lidar_data_format"]["columns_per_frame"] == 512
    assert meta_usd["lidar_data_format"]["fps"] == 10  # ignores scanRateBaseHz=25 when nexus:rate unauthored
    assert meta_usd["config_params"]["lidar_mode"] == "512x10"
    assert meta_usd["beam_intrinsics"]["beam_azimuth_angles"] == [-90.0] * 64

    # Column counts not divisible by 16 and explicit nexus:rate = 0 fail in both real and fake peers.
    bad_stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(bad_stage, "/vehicle/body")
    bad_l = bad_stage.DefinePrim("/vehicle/body/Lidar", "OmniLidar")
    bad_l.CreateAttribute("omni:sensor:Core:scanRateBaseHz", Sdf.ValueTypeNames.UInt).Set(10)
    bad_l.CreateAttribute("omni:sensor:Core:reportRateBaseHz", Sdf.ValueTypeNames.UInt).Set(10_000)  # 1000 cols
    bad_ctx = BuildContext(stage=bad_stage, inputs={"lidar": ("/vehicle/body/Lidar",)})
    with pytest.raises(ValueError, match="divisible by 16"):
        OusterUdpPeer.from_usd(bad_ctx, {})
    with pytest.raises(ValueError, match="divisible by 16"):
        OusterUdpFake.from_usd(bad_ctx, {})

    zero_rate_stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(zero_rate_stage, "/vehicle/body")
    zero_l = zero_rate_stage.DefinePrim("/vehicle/body/Lidar", "OmniLidar")
    zero_l.CreateAttribute("nexus:rate", Sdf.ValueTypeNames.Float).Set(0.0)
    zero_ctx = BuildContext(stage=zero_rate_stage, inputs={"lidar": ("/vehicle/body/Lidar",)})
    with pytest.raises(ValueError, match="positive finite nexus:rate"):
        OusterUdpPeer.from_usd(zero_ctx, {})
    with pytest.raises(ValueError, match="positive finite nexus:rate"):
        OusterUdpFake.from_usd(zero_ctx, {})

    # 3. IMU-to-lidar extrinsics derive exactly from actual lidar and IMU mount rotations and lever arm.
    # 3a. Identity lidar mount (body FRD) + rotated IMU (+90 deg yaw): rotation is diag(1, -1, -1) and t_y is +20 mm.
    rot_stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(rot_stage, "/vehicle/body")
    l_prim = UsdGeom.Xform.Define(rot_stage, "/vehicle/body/Lidar")
    l_prim.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.1))
    i_prim = UsdGeom.Xform.Define(rot_stage, "/vehicle/body/Imu")
    i_prim.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.02, -0.1))
    i_prim.AddRotateZOp().Set(90.0)
    imu_rx, imu_port_rot = _free_udp_socket()
    lidar_rx_rot, lidar_port_rot = _free_udp_socket()
    try:
        ctx_rot = BuildContext(
            stage=rot_stage,
            inputs={"lidar": ("/vehicle/body/Lidar",), "imu": ("/vehicle/body/Imu",)},
        )
        with OusterUdpPeer.from_usd(
            ctx_rot,
            {"lidar_port": lidar_port_rot, "imu_port": imu_port_rot, "http_port": _free_tcp_port(), "tcp_port": 0},
        ) as peer_rot:
            xform = np.array(
                peer_rot.config_state.metadata()["imu_intrinsics"]["imu_to_sensor_transform"], dtype=np.float64
            ).reshape(4, 4)
            # Identity lidar mount sits in body FRD, so packed FLU -> lidar frame rotates by diag(1, -1, -1).
            assert np.allclose(xform[:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-6)
            assert xform[:3, 3] == pytest.approx([50.0, 20.0, 0.0], abs=1e-3)
            # Body forward (+1 g) + hover (0, 0, -1 g) reads (0, -g, -g) in +90-deg-yawed IMU; maps to (+1, 0, +1) FLU.
            peer_rot.take(
                "imu",
                "imu",
                SimpleNamespace(time=0.5, accel=(0.0, -STANDARD_GRAVITY, -STANDARD_GRAVITY), gyro=(0.0, 0.0, 0.0)),
            )
            _s, _a, _g, la_x, la_y, la_z, _vx, _vy, _vz = struct.unpack("<QQQffffff", imu_rx.recv(1024))
            assert (la_x, la_y, la_z) == pytest.approx((1.0, 0.0, 1.0), abs=1e-4)
            # Transforming packed FLU by imu_to_sensor_transform yields exact lidar-frame (FRD) specific force (1, 0, -1).
            assert (xform[:3, :3] @ np.array([la_x, la_y, la_z])) == pytest.approx([1.0, 0.0, -1.0], abs=1e-4)
    finally:
        imu_rx.close()
        lidar_rx_rot.close()

    # 3b. 180-deg X lidar mount (Ouster FLU on FRD body): rotation is identity and lever arm is (+50, -20, 0) mm.
    flu_stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(flu_stage, "/vehicle/body")
    l_flu = UsdGeom.Xform.Define(flu_stage, "/vehicle/body/Lidar")
    l_flu.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.1))
    l_flu.AddRotateXOp().Set(180.0)
    i_flu = UsdGeom.Xform.Define(flu_stage, "/vehicle/body/Imu")
    i_flu.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.02, -0.1))
    peer_flu = OusterUdpPeer.from_usd(
        BuildContext(stage=flu_stage, inputs={"lidar": ("/vehicle/body/Lidar",), "imu": ("/vehicle/body/Imu",)}),
        {"tcp_port": 0},
    )
    xform_flu = np.array(
        peer_flu.config_state.metadata()["imu_intrinsics"]["imu_to_sensor_transform"], dtype=np.float64
    ).reshape(4, 4)
    assert np.allclose(xform_flu[:3, :3], np.eye(3), atol=1e-6)
    assert xform_flu[:3, 3] == pytest.approx([50.0, -20.0, 0.0], abs=1e-3)

    # 3c. Arbitrary pitched lidar mount (180-deg X then 30-deg Y): exact SO(3) rotation R_y(-30 deg).
    pitch_stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(pitch_stage, "/vehicle/body")
    l_pitch = UsdGeom.Xform.Define(pitch_stage, "/vehicle/body/Lidar")
    l_pitch.AddRotateXOp().Set(180.0)
    l_pitch.AddRotateYOp().Set(30.0)
    UsdGeom.Xform.Define(pitch_stage, "/vehicle/body/Imu")
    peer_pitch = OusterUdpPeer.from_usd(
        BuildContext(stage=pitch_stage, inputs={"lidar": ("/vehicle/body/Lidar",), "imu": ("/vehicle/body/Imu",)}),
        {"tcp_port": 0},
    )
    xform_pitch = np.array(
        peer_pitch.config_state.metadata()["imu_intrinsics"]["imu_to_sensor_transform"], dtype=np.float64
    ).reshape(4, 4)
    c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    expected_rot = np.array([[c30, 0.0, -s30], [0.0, 1.0, 0.0], [s30, 0.0, c30]], dtype=np.float64)
    assert np.allclose(xform_pitch[:3, :3], expected_rot, atol=1e-5)

    # Different parent rigid bodies or non-rigid scaled mounts fail loudly in both real and fake peers.
    diff_stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(diff_stage, "/vehicle/body/Lidar")
    UsdGeom.Xform.Define(diff_stage, "/vehicle/mast/Imu")
    diff_ctx = BuildContext(stage=diff_stage, inputs={"lidar": ("/vehicle/body/Lidar",), "imu": ("/vehicle/mast/Imu",)})
    with pytest.raises(ValueError, match="same parent rigid body"):
        OusterUdpPeer.from_usd(diff_ctx, {})
    with pytest.raises(ValueError, match="same parent rigid body"):
        OusterUdpFake.from_usd(diff_ctx, {})

    scaled_stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(scaled_stage, "/vehicle/body")
    UsdGeom.Xform.Define(scaled_stage, "/vehicle/body/Lidar").AddScaleOp().Set(Gf.Vec3f(2.0, 1.0, 1.0))
    UsdGeom.Xform.Define(scaled_stage, "/vehicle/body/Imu")
    with pytest.raises(ValueError, match="rigid lidar mount"):
        OusterUdpPeer.from_usd(
            BuildContext(stage=scaled_stage, inputs={"lidar": ("/vehicle/body/Lidar",), "imu": ("/vehicle/body/Imu",)}),
            {},
        )


def test_validation_tcp_disabled_and_fake_scan_check(tmp_path: Path, monkeypatch) -> None:
    """Rejects malformed config, supports ``tcp_port=0``, and checks ``OusterUdpFake`` rejects missing scans."""
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()
    try:
        with OusterUdpPeer(lidar_port=lidar_port, imu_port=imu_port, http_port=http_port, tcp_port=0) as peer:
            assert "ouster_tcp" not in peer.ports()
            assert peer.alive()
            probe = OusterUdpPeer.instance_free_for(
                {"lidar_port": lidar_port, "imu_port": imu_port, "http_port": http_port, "tcp_port": 0}
            )
            assert probe(0) is False
    finally:
        lidar_sock.close()
        imu_sock.close()

    fake = OusterUdpFake(tcp_port=0)
    fake.start()
    with pytest.raises(ValueError, match=r"PointCloud\.scan is None"):
        fake.take("lidar", "lidar", PointCloud(0.0, np.empty((0, 3), dtype=np.float32)))

    with pytest.raises(ValueError, match="lidar_port and imu_port must differ"):
        OusterUdpPeer(lidar_port=7502, imu_port=7502)
    with pytest.raises(ValueError, match="http_port and tcp_port must differ"):
        OusterUdpPeer(http_port=7580, tcp_port=7580)
    with pytest.raises(ValueError, match="prod_sn"):
        OusterUdpPeer(prod_sn="not-a-number")
    with pytest.raises(ValueError, match="udp_dest"):
        OusterUdpPeer(udp_dest="bad host name")
    with pytest.raises(ValueError, match="no bound lidar input"):
        OusterUdpPeer(inputs={})
    with pytest.raises(ValueError, match="at most one bound imu"):
        OusterUdpPeer(inputs={"lidar": ("lidar",), "imu": ("imu0", "imu1")})


@pytest.mark.usefixtures("warp_cpu")
def test_e2e_warp_lidar_ouster_udp_app_container_and_fault_injection(tmp_path: Path, monkeypatch) -> None:
    """End-to-end ``WarpLidarSensor`` + ``ImuSensor`` -> ``OusterUdpPeer`` -> ``AppContainerFake`` + ``sim.inject``."""
    import nexus_uav as nx
    from nexus_uav import Sim, WarpLidarSensor
    from nexus_uav.app_container import AppContainerFake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_tcp_port()
    tcp_port = _free_tcp_port()
    while tcp_port == http_port:
        tcp_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    lidar_sock_retarget, lidar_port_retarget = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()

    try:
        elevs = ", ".join(f"{v:.2f}" for v in np.linspace(-15.0, 15.0, 16))
        lidar_attrs = (
            "float nexus:rate = 25.0\n"
            'string nexus:prodLine = "OS-1-16"\n'
            'string nexus:prodSn = "992200000123"\n'
            'token omni:sensor:Core:scanType = "ROTARY"\n'
            'token omni:sensor:Core:rotationDirection = "CW"\n'
            "uint omni:sensor:Core:numberOfChannels = 16\n"
            f"float[] omni:sensor:Core:emitterState:s001:elevationDeg = [{elevs}]\n"
            "uint omni:sensor:Core:reportRateBaseHz = 1600\n"
            "uint omni:sensor:Core:scanRateBaseHz = 25"
        )
        imu_prim = sv.prim("Imu", "NexusImuAPI", "float nexus:rate = 50.0")
        lidar_prim = sv.prim("Lidar", "NexusLidarAPI", lidar_attrs, kind="OmniLidar", translate=(0.0, 0.0, 0.2))
        vehicle = sv.vehicle(tmp_path, imu_prim + lidar_prim)
        reg = sv.components(NexusLidarAPI=WarpLidarSensor)
        with Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            log=False,
            registry=reg,
            components=[sv.Controller()],
            peers=[
                OusterUdpPeer(
                    lidar="/vehicle/body/Lidar",
                    imu="/vehicle/body/Imu",
                    udp_dest="127.0.0.1",
                    lidar_port=lidar_port,
                    imu_port=imu_port,
                    http_port=http_port,
                    tcp_port=tcp_port,
                ),
                AppContainerFake(image="ghcr.io/example/slam:v1"),
            ],
            run_dir=tmp_path / "run",
            max_steps=60,
        ) as sim:
            sim.start()
            # Two-pass AppContainerFake receives live Ouster ports via set_peer_ports.
            app_peer = next(p for p in sim._orch.peers if isinstance(p, AppContainerFake))
            assert app_peer.peer_ports["ouster_http"]["port"] == http_port
            assert app_peer.peer_ports["ouster_lidar"]["port"] == lidar_port
            assert app_peer.peer_ports["ouster_imu"]["port"] == imu_port
            assert app_peer.peer_ports["ouster_tcp"]["port"] == tcp_port
            assert sim.ports["ouster_http"]["port"] == http_port

            # HTTP metadata already matches the authored USD OmniLidar 16x64 geometry before stepping.
            status, meta = _http_json(http_port, "/api/v1/sensor/metadata")
            assert status == 200
            assert meta["lidar_data_format"]["pixels_per_column"] == 16
            assert meta["lidar_data_format"]["columns_per_frame"] == 64
            assert meta["config_params"]["lidar_mode"] == "UNKNOWN"
            assert meta["sensor_info"]["prod_line"] == "OS-1-16"
            assert meta["sensor_info"]["prod_sn"] == "992200000123"

            # Step 15 ticks (60 ms at 250 Hz -> at least 1 complete 25 Hz lidar scan and 3 IMU samples).
            for _ in range(15):
                sim.step()

            expected_pkt_len = lidar_packet_size(16)
            lidar_pkts = [lidar_sock.recv(65536) for _ in range(4)]
            assert all(len(p) == expected_pkt_len for p in lidar_pkts)
            assert struct.unpack_from("<HH", lidar_pkts[0], 0) == (1, 1)

            imu_pkt = imu_sock.recv(1024)
            assert len(imu_pkt) == 48

            # Drain extra packets, cut ouster_lidar via sim.inject, and confirm cut persists across HTTP retargeting.
            lidar_sock.settimeout(0.05)
            while True:
                try:
                    lidar_sock.recv(65536)
                except TimeoutError:
                    break

            sim.inject("ouster_lidar", "off")
            status, cfg = _http_json(
                http_port,
                "/api/v1/sensor/config",
                method="POST",
                payload={"udp_port_lidar": lidar_port_retarget},
            )
            assert status == 200 and cfg["udp_port_lidar"] == lidar_port_retarget
            lidar_sock_retarget.settimeout(0.05)
            for _ in range(11):
                sim.step()
            with pytest.raises(TimeoutError):
                lidar_sock_retarget.recv(65536)

            sim.inject("ouster_lidar", "degrade", loss=1.0)
            for _ in range(11):
                sim.step()
            with pytest.raises(TimeoutError):
                lidar_sock_retarget.recv(65536)

            sim.inject("ouster_lidar", "degrade", delay_ms=20.0, loss=0.0)
            lidar_sock_retarget.settimeout(2.0)
            for _ in range(11):
                sim.step()
            assert len(lidar_sock_retarget.recv(65536)) == expected_pkt_len

            sim.inject("ouster_lidar", "ok")
            sim.inject("ouster_imu", "off")
            imu_sock.settimeout(0.05)
            while True:
                try:
                    imu_sock.recv(1024)
                except TimeoutError:
                    break
            for _ in range(6):
                sim.step()
            with pytest.raises(TimeoutError):
                imu_sock.recv(1024)
            sim.inject("ouster_imu", "ok")
            imu_sock.settimeout(2.0)
            for _ in range(6):
                if not sim.step():
                    break
            assert len(imu_sock.recv(1024)) == 48

        # Verify OusterUdpFake stand-in runs cleanly without binding sockets and reads USD lidar identity.
        fake_reg = sv.components(NexusLidarAPI=WarpLidarSensor)
        with Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            log=False,
            registry=fake_reg,
            components=[sv.Controller()],
            peers=[
                OusterUdpFake(
                    lidar="/vehicle/body/Lidar",
                    imu="/vehicle/body/Imu",
                    udp_dest="127.0.0.1",
                    lidar_port=lidar_port,
                    imu_port=imu_port,
                    http_port=http_port,
                    tcp_port=tcp_port,
                ),
                AppContainerFake(image="ghcr.io/example/slam:v1"),
            ],
            run_dir=tmp_path / "run_fake",
            max_steps=15,
        ) as sim_fake:
            sim_fake.run()
            fake_peer = next(p for p in sim_fake._orch.peers if isinstance(p, OusterUdpFake))
            assert fake_peer.prod_line == "OS-1-16" and fake_peer.prod_sn == "992200000123"
            assert len(fake_peer.lidar_scans) >= 1
            assert len(fake_peer.imu_samples) >= 2
            with pytest.raises(KeyError, match="OusterUdpFake"):
                _ = sim_fake.ports["ouster_http"]
        assert isinstance(nx.LidarScan, type)
    finally:
        lidar_sock.close()
        lidar_sock_retarget.close()
        imu_sock.close()


@pytest.mark.usefixtures("warp_cpu")
def test_lidar_only_port_suppression_and_sibling_reserved_port_guard(tmp_path: Path, monkeypatch) -> None:
    """Lidar-only USD peers suppress ``ouster_imu``, and live HTTP retargeting rejects sibling reserved ports."""
    from nexus_uav import Sim, WarpLidarSensor
    from nexus_uav.app_container import AppContainerFake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    reserved_udp_sock, reserved_udp_port = _free_udp_socket()

    class _ReservedSiblingFake(AppContainerFake):
        def reserved_ports(self) -> dict[str, dict[str, Any]]:
            return {"sibling_udp": {"protocol": "udp", "host": "0.0.0.0", "port": reserved_udp_port}}

    try:
        elevs = ", ".join(f"{v:.2f}" for v in np.linspace(-15.0, 15.0, 16))
        lidar_attrs = (
            "float nexus:rate = 20.0\n"
            'token omni:sensor:Core:scanType = "ROTARY"\n'
            "uint omni:sensor:Core:numberOfChannels = 16\n"
            f"float[] omni:sensor:Core:emitterState:s001:elevationDeg = [{elevs}]\n"
            "uint omni:sensor:Core:reportRateBaseHz = 1280\n"
            "uint omni:sensor:Core:scanRateBaseHz = 20"
        )
        lidar_prim = sv.prim("Lidar", "NexusLidarAPI", lidar_attrs, kind="OmniLidar", translate=(0.0, 0.0, 0.2))
        vehicle = sv.vehicle(tmp_path, lidar_prim)
        reg = sv.components(NexusLidarAPI=WarpLidarSensor)
        with Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            log=False,
            registry=reg,
            components=[sv.Controller()],
            peers=[
                OusterUdpPeer(
                    lidar="/vehicle/body/Lidar",
                    udp_dest="127.0.0.1",
                    lidar_port=lidar_port,
                    http_port=http_port,
                    tcp_port=0,
                ),
                _ReservedSiblingFake(image="ghcr.io/example/slam:v1"),
            ],
            run_dir=tmp_path / "run",
            max_steps=10,
        ) as sim:
            sim.start()
            ouster_peer = next(p for p in sim._orch.peers if isinstance(p, OusterUdpPeer))
            app_peer = next(p for p in sim._orch.peers if isinstance(p, _ReservedSiblingFake))

            # Unwired IMU stays out of sim.ports, sibling peer_ports, and fault_links with an explicit reason.
            assert "ouster_imu" not in sim.ports
            assert "ouster_imu" not in app_peer.peer_ports
            assert "ouster_imu" not in ouster_peer.fault_links()
            with pytest.raises(KeyError, match="imu"):
                _ = sim.ports["ouster_imu"]

            # Runtime reconfiguration onto a sibling's reserved UDP port fails with 400 and leaves sim.ports intact.
            st, err = _http_json(
                http_port,
                "/api/v1/sensor/config",
                method="POST",
                payload={"udp_port_lidar": reserved_udp_port},
            )
            assert st == 400 and "conflicts with 'sibling_udp'" in err["error"]
            assert sim.ports["ouster_lidar"]["port"] == lidar_port
    finally:
        lidar_sock.close()
        reserved_udp_sock.close()


def test_large_os1_64_frame_micro_pacing_and_missing_scan_error(tmp_path: Path, monkeypatch) -> None:
    """Full 64x1024 frames micro-pace cleanly on loopback with zero dropped packets, and missing scans fail loudly."""
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    received: list[bytes] = []
    stop_rx = threading.Event()

    def _rx() -> None:
        lidar_sock.settimeout(0.2)
        while not stop_rx.is_set() and len(received) < 64:
            try:
                received.append(lidar_sock.recv(65536))
            except TimeoutError:
                continue

    rx_thread = threading.Thread(target=_rx, daemon=True)
    rx_thread.start()
    try:
        with OusterUdpPeer(lidar_port=lidar_port, http_port=http_port, tcp_port=0) as peer:
            with pytest.raises(ValueError, match=r"PointCloud\.scan is None"):
                peer.take("lidar", "lidar", PointCloud(0.0, np.empty((0, 3), dtype=np.float32)))

            big_scan = _synthetic_scan(channels=64, width=1024, clockwise=True)
            t0 = time.monotonic()
            peer.take("lidar", "lidar", PointCloud(0.1, np.empty((0, 3), dtype=np.float32), scan=big_scan))
            assert time.monotonic() - t0 < 0.2

            rx_thread.join(timeout=3.0)
            stop_rx.set()
            assert len(received) == 64
            assert all(len(pkt) == 12544 for pkt in received)
    finally:
        stop_rx.set()
        rx_thread.join(timeout=1.0)
        lidar_sock.close()


def _ouster_sdk_http_worker(http_port: int, new_lidar_port: int, out_q: Any) -> None:
    """Drive ``ouster.sdk.sensor.SensorHttp`` in a child process (libcurl holds the Global Interpreter Lock (GIL))."""
    from ouster.sdk.sensor import SensorHttp

    sh = SensorHttp.create(f"127.0.0.1:{http_port}")
    fw = str(sh.firmware_version())
    sh.set_config_param("udp_port_lidar", str(new_lidar_port))
    active_before = json.loads(sh.active_config_params())
    staged_before = json.loads(sh.staged_config_params())
    sh.reinitialize()
    active_after = json.loads(sh.active_config_params())
    meta = sh.metadata()
    out_q.put((fw, active_before, staged_before, active_after, meta))


def test_optional_ouster_sdk_wire_compatibility(tmp_path: Path, monkeypatch) -> None:
    """Optional end-to-end wire check against ``ouster-sdk`` (skips cleanly when ``ouster`` isn't installed)."""
    import multiprocessing

    core = pytest.importorskip("ouster.sdk.core")
    pytest.importorskip("ouster.sdk.sensor")
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))

    http_port = _free_tcp_port()
    lidar_sock1, lidar_port1 = _free_udp_socket()
    lidar_sock2, lidar_port2 = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()
    pkts: list[bytes] = []
    stop_rx = threading.Event()

    def _rx() -> None:
        lidar_sock2.settimeout(0.2)
        while not stop_rx.is_set() and len(pkts) < 256:
            try:
                pkts.append(lidar_sock2.recv(65536))
            except TimeoutError:
                continue

    H, W = 64, 1024
    elev = np.linspace(22.5, -22.5, H, dtype=np.float32)
    elev[32] = 0.0
    rx_thread = threading.Thread(target=_rx, daemon=True)
    rx_thread.start()
    try:
        with OusterUdpPeer(
            lidar_port=lidar_port1,
            imu_port=imu_port,
            http_port=http_port,
            tcp_port=0,
            initial_intrinsics={
                "pixels_per_column": H,
                "columns_per_frame": W,
                "fps": 10,
                "beam_altitude_angles": elev.tolist(),
                "beam_azimuth_angles": [0.0] * H,
            },
        ) as peer:
            # Verify SensorHttp staging, reinitialize promotion, and metadata fetch in a separate process.
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            proc = ctx.Process(target=_ouster_sdk_http_worker, args=(http_port, lidar_port2, q))
            proc.start()
            fw, act0, stg0, act1, meta_str = q.get(timeout=15.0)
            proc.join(timeout=5.0)
            assert proc.exitcode == 0
            assert fw == "3.1.0"
            assert act0["udp_port_lidar"] == lidar_port1
            assert stg0["udp_port_lidar"] == lidar_port2
            assert act1["udp_port_lidar"] == lidar_port2

            # Stream 2 clockwise and 2 counter-clockwise 64x1024 frames onto promoted lidar_port2.
            for idx, cw in enumerate((True, True, False, False)):
                sign = -1.0 if cw else 1.0
                az = (sign * np.linspace(0.0, 360.0, W, endpoint=False, dtype=np.float32)).astype(np.float32)
                ranges = np.zeros((H, W), dtype=np.float32)
                ranges[32, 0] = 5.0
                ranges[32, W // 4] = 4.0 if cw else 3.0
                col_ts = (1_000_000_000 + idx * 100_000_000 + np.arange(W, dtype=np.int64) * 10_000).astype(np.int64)
                scan = LidarScan(ranges_m=ranges, elevation_deg=elev, azimuth_deg=az, col_timestamps_ns=col_ts)
                peer.take("lidar", "lidar", PointCloud(float(idx) * 0.1, np.empty((0, 3), dtype=np.float32), scan=scan))
                time.sleep(0.025)
            peer.take(
                "imu", "imu", SimpleNamespace(time=1.25, accel=(0.0, 0.0, -STANDARD_GRAVITY), gyro=(0.1, -0.2, 0.3))
            )

            rx_thread.join(timeout=5.0)
            stop_rx.set()
            assert len(pkts) == 256

            info, issues = core.parse_and_validate_metadata(meta_str)
            assert len(issues.critical) == 0
            # Verify non-identity imu_to_sensor_transform and UNKNOWN lidar_mode parse cleanly too.
            custom_meta = build_sensor_metadata(
                pixels_per_column=64,
                columns_per_frame=1024,
                fps=25,
                imu_to_sensor_transform=[1, 0, 0, 50, 0, -1, 0, 20, 0, 0, -1, 0, 0, 0, 0, 1],
            )
            _, custom_issues = core.parse_and_validate_metadata(json.dumps(custom_meta))
            assert len(custom_issues.critical) == 0

            pf = core.PacketFormat(info)
            lut = core.XYZLut(info)
            batcher = core.FrameBatcher(info)
            frame = core.LidarFrame(info)
            scans: list[tuple[int, np.ndarray]] = []
            for raw in pkts:
                lp = core.LidarPacket(pf)
                lp.buf[:] = np.frombuffer(raw, dtype=np.uint8)
                if batcher.batch(lp, frame):
                    scans.append((int(frame.frame_id), lut(frame).copy()))
            assert batcher.dropped_packets() == 0
            assert len(scans) >= 3
            cw_xyz = scans[1][1]
            ccw_xyz = scans[2][1]
            assert np.allclose(cw_xyz[32, 0], [5.0, 0.0, 0.0], atol=1e-3)
            assert np.allclose(cw_xyz[32, 256], [0.0, -4.0, 0.0], atol=1e-3)
            assert np.allclose(cw_xyz[0, 0], [0.0, 0.0, 0.0], atol=1e-6)
            assert np.allclose(ccw_xyz[32, 0], [5.0, 0.0, 0.0], atol=1e-3)
            assert np.allclose(ccw_xyz[32, 768], [0.0, 3.0, 0.0], atol=1e-3)

            ip = core.ImuPacket(pf)
            ip.buf[:] = np.frombuffer(imu_sock.recv(1024), dtype=np.uint8)
            assert pf.imu_sys_ts(ip.buf) == 1_250_000_000
            assert np.allclose(
                (pf.imu_la_x(ip.buf), pf.imu_la_y(ip.buf), pf.imu_la_z(ip.buf)), (0.0, 0.0, 1.0), atol=1e-4
            )
    finally:
        stop_rx.set()
        rx_thread.join(timeout=1.0)
        lidar_sock1.close()
        lidar_sock2.close()
        imu_sock.close()


def _stream_ouster_udp(clouds: list[PointCloud], pkts_per_frame: int) -> tuple[list[bytes], dict[str, Any]]:
    """Stream ``clouds`` through a live ``OusterUdpPeer`` and return ``(udp_packets, http_metadata)``."""
    http_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()
    try:
        with OusterUdpPeer(lidar_port=lidar_port, imu_port=imu_port, http_port=http_port, tcp_port=0) as peer:
            peer.take("lidar", "lidar", clouds[0])
            status, meta = _http_json(http_port, "/api/v1/sensor/metadata")
            assert status == 200
            for cloud in clouds[1:]:
                peer.take("lidar", "lidar", cloud)
            pkts = [lidar_sock.recv(65536) for _ in range(len(clouds) * pkts_per_frame)]
    finally:
        lidar_sock.close()
        imu_sock.close()
    return pkts, meta


def _unpack_lidar_frame(packets: list[bytes], channels: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack wire-format Ouster lidar UDP packets into ``(col_timestamps_ns, measurement_ids, ranges_mm)``."""
    col_size = COLUMN_HEADER_BYTES + channels * CHANNEL_BLOCK_BYTES
    timestamps, measurement_ids = np.zeros(width, dtype=np.int64), np.zeros(width, dtype=np.int64)
    ranges_mm = np.zeros((channels, width), dtype=np.uint32)
    col = 0
    for pkt in packets:
        for slot in range(COLUMNS_PER_PACKET):
            off = PACKET_HEADER_BYTES + slot * col_size
            ts, mid, status = struct.unpack_from("<QHH", pkt, off)
            assert status == 0x0001
            timestamps[col], measurement_ids[col] = ts, mid
            for ch in range(channels):
                ch_off = off + COLUMN_HEADER_BYTES + ch * CHANNEL_BLOCK_BYTES
                ranges_mm[ch, col] = struct.unpack_from("<I", pkt, ch_off)[0] & MAX_RANGE_MM
            col += 1
    assert col == width
    return timestamps, measurement_ids, ranges_mm


@pytest.mark.usefixtures("warp_cpu")
def test_ouster_udp_rolling_wall_column_timestamps_and_ccw_permutation(tmp_path: Path, monkeypatch) -> None:
    """UDP lidar packet column timestamps match an analytic rotating wall for clockwise and counter-clockwise sweeps."""
    from tests.vehicle.sensors.test_warp_lidar import _WALL_T0_NS, _rotating_wall_sweep

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    channels, width = 4, 64
    pkt_count, expected_len = width // COLUMNS_PER_PACKET, lidar_packet_size(channels)

    for clockwise, start_az_deg in ((True, 0.0), (False, 10.0)):
        clouds, analytic_range = _rotating_wall_sweep(
            clockwise=clockwise, start_az_deg=start_az_deg, revolutions=1, channels=channels, width=width
        )
        cloud = clouds[0]
        assert cloud.scan is not None
        raw_ts = cloud.scan.col_timestamps_ns
        expected_ts_cw = raw_ts if clockwise else raw_ts[(-np.arange(width, dtype=np.int64)) % width]
        pkts, _ = _stream_ouster_udp([cloud], pkt_count)
        assert all(len(p) == expected_len for p in pkts)

        wire_ts, wire_mid, wire_rng_mm = _unpack_lidar_frame(pkts, channels, width)
        assert np.array_equal(wire_mid, np.arange(width, dtype=np.int64)) and np.array_equal(wire_ts, expected_ts_cw)
        assert int(wire_ts.min()) > (1 << 32)
        if clockwise:
            assert np.all(np.diff(wire_ts) >= 0)
            assert int(wire_ts[0]) == _WALL_T0_NS + 4_000_000 and int(wire_ts[-1]) == _WALL_T0_NS + 100_000_000
        else:
            # Counter-clockwise permutation (-m) % W attaches the late end-of-sweep timestamp to m = 1
            # and the early start-of-sweep timestamp to m = W - 1 so each column keeps its exact firing time.
            assert wire_ts[0] == raw_ts[0] == _WALL_T0_NS + 4_000_000
            assert wire_ts[1] == raw_ts[width - 1] == _WALL_T0_NS + 100_000_000
            assert wire_ts[width - 1] == raw_ts[1] == _WALL_T0_NS + 4_000_000

        az_cw = np.deg2rad(start_az_deg) - 2.0 * np.pi * np.arange(width, dtype=np.float64) / width
        r_exact_mm = analytic_range(az_cw, wire_ts.astype(np.float64) * 1e-9) * 1000.0
        r_static_mm = analytic_range(az_cw, np.full(width, cloud.time)) * 1000.0
        hits, rng_mm = wire_rng_mm > 0, wire_rng_mm.astype(np.float64)
        both_static = hits & (r_static_mm > 0.0)
        assert np.array_equal(hits, r_exact_mm > 0.0) and int(hits.sum()) >= 80 and int(both_static.sum()) >= 40
        assert float(np.max(np.abs(rng_mm[hits] - r_exact_mm[hits]))) <= 1.0
        assert float(np.max(np.abs(rng_mm[both_static] - r_static_mm[both_static]))) > 5000.0
        if not clockwise:
            r_unperm_mm = analytic_range(az_cw, raw_ts.astype(np.float64) * 1e-9) * 1000.0
            both_unperm = hits & (r_unperm_mm > 0.0)
            assert int(both_unperm.sum()) >= 40
            assert float(np.max(np.abs(rng_mm[both_unperm] - r_unperm_mm[both_unperm]))) > 5000.0


@pytest.mark.usefixtures("warp_cpu")
def test_optional_ouster_sdk_rolling_wall_acquisition_timestamps(tmp_path: Path, monkeypatch) -> None:
    """Optional ``ouster-sdk`` check unpacks exact rotating-wall column timestamps and ranges to millimeter precision."""
    core = pytest.importorskip("ouster.sdk.core")
    from tests.vehicle.sensors.test_warp_lidar import _rotating_wall_sweep

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    channels, width = 4, 64
    el_rad = np.deg2rad(np.linspace(-9.0, 9.0, channels, dtype=np.float64))

    for clockwise, start_az_deg in ((True, 0.0), (False, 10.0)):
        clouds, analytic_range = _rotating_wall_sweep(
            clockwise=clockwise, start_az_deg=start_az_deg, revolutions=2, channels=channels, width=width
        )
        assert clouds[0].scan is not None
        raw_ts = clouds[0].scan.col_timestamps_ns
        expected_ts_cw = raw_ts if clockwise else raw_ts[(-np.arange(width, dtype=np.int64)) % width]
        pkts, meta = _stream_ouster_udp(clouds, width // COLUMNS_PER_PACKET)

        info, issues = core.parse_and_validate_metadata(json.dumps(meta))
        assert len(issues.critical) == 0
        pf, batcher = core.PacketFormat(info), core.FrameBatcher(info)
        frame, lut = core.LidarFrame(info), core.XYZLut(info)
        completed: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        for raw in pkts:
            lp = core.LidarPacket(pf)
            lp.buf[:] = np.frombuffer(raw, dtype=np.uint8)
            if batcher.batch(lp, frame):
                rng_f = frame.field(core.ChanField.RANGE).copy()
                completed.append((int(frame.frame_id), frame.timestamp.copy(), rng_f, lut(frame).copy()))

        assert batcher.dropped_packets() == 0 and len(completed) == 1
        fid, sdk_ts, sdk_rng_mm, sdk_xyz = completed[0]
        assert fid == 1 and np.array_equal(sdk_ts, expected_ts_cw) and int(sdk_ts.min()) > (1 << 32)

        az_cw = np.deg2rad(start_az_deg) - 2.0 * np.pi * np.arange(width, dtype=np.float64) / width
        r_exact_m = analytic_range(az_cw, sdk_ts.astype(np.float64) * 1e-9)
        r_static_m = analytic_range(az_cw, np.full(width, clouds[0].time))
        hits, rng_mm = sdk_rng_mm > 0, sdk_rng_mm.astype(np.float64)
        both_static = hits & (r_static_m > 0.0)
        assert np.array_equal(hits, r_exact_m > 0.0) and int(hits.sum()) >= 80 and int(both_static.sum()) >= 40
        assert float(np.max(np.abs(rng_mm[hits] - r_exact_m[hits] * 1000.0))) <= 1.0
        assert float(np.max(np.abs(rng_mm[both_static] - r_static_m[both_static] * 1000.0))) > 5000.0
        cos_el, sin_el = np.cos(el_rad)[:, None], np.sin(el_rad)[:, None]
        exp_xyz = np.stack(
            [r_exact_m * cos_el * np.cos(az_cw), r_exact_m * cos_el * np.sin(az_cw), r_exact_m * sin_el], axis=-1
        )
        assert float(np.max(np.linalg.norm(sdk_xyz[hits] - exp_xyz[hits], axis=-1))) <= 1e-3


def test_ouster_peer_and_fake_compose_intervening_mount_xforms(tmp_path: Path, monkeypatch) -> None:
    """``OusterUdpPeer`` and ``OusterUdpFake`` compose transforms across intervening mount ``Xform`` prims."""
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from nexus_uav._src.core.context import BuildContext

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))

    # 1. Shared 90-degree rotated mount Xform under one rigid body: IMU body-frame packet includes mount rotation.
    stage_shared = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage_shared, "/vehicle/body")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mount = UsdGeom.Xform.Define(stage_shared, "/vehicle/body/PayloadMount")
    mount.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.0, -0.05))
    mount.AddRotateZOp().Set(90.0)
    l_prim = UsdGeom.Xform.Define(stage_shared, "/vehicle/body/PayloadMount/Lidar")
    l_prim.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
    i_prim = UsdGeom.Xform.Define(stage_shared, "/vehicle/body/PayloadMount/Imu")
    i_prim.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.02, -0.05))

    fake_model = SimpleNamespace(body_label=["/vehicle/body"], world_count=1)
    ctx_shared = BuildContext(
        stage=stage_shared,
        model=fake_model,
        inputs={"lidar": ("/vehicle/body/PayloadMount/Lidar",), "imu": ("/vehicle/body/PayloadMount/Imu",)},
    )
    OusterUdpFake.from_usd(ctx_shared, {"tcp_port": 0})

    imu_rx, imu_port = _free_udp_socket()
    lidar_rx, lidar_port = _free_udp_socket()
    try:
        with OusterUdpPeer.from_usd(
            ctx_shared,
            {"lidar_port": lidar_port, "imu_port": imu_port, "http_port": _free_tcp_port(), "tcp_port": 0},
        ) as peer:
            xform = np.array(
                peer.config_state.metadata()["imu_intrinsics"]["imu_to_sensor_transform"], dtype=np.float64
            ).reshape(4, 4)
            # Local lever arm in lidar's own frame is invariant to the shared mount rotation.
            assert xform[:3, 3] == pytest.approx([50.0, 20.0, 0.0], abs=1e-3)
            # Body forward (+1 g) + hover (0, 0, -1 g) reads (0, -g, -g) in the +90-deg-yawed IMU frame.
            peer.take(
                "imu",
                "imu",
                SimpleNamespace(time=0.5, accel=(0.0, -STANDARD_GRAVITY, -STANDARD_GRAVITY), gyro=(0.0, 0.0, 0.0)),
            )
            _s, _a, _g, la_x, la_y, la_z, _vx, _vy, _vz = struct.unpack("<QQQffffff", imu_rx.recv(1024))
            assert (la_x, la_y, la_z) == pytest.approx((1.0, 0.0, 1.0), abs=1e-4)
            # Transforming packed body FLU by imu_to_sensor_transform recovers lidar-frame (0, -1, -1).
            assert (xform[:3, :3] @ np.array([la_x, la_y, la_z])) == pytest.approx([0.0, -1.0, -1.0], abs=1e-4)
    finally:
        imu_rx.close()
        lidar_rx.close()

    # 2. Lidar and IMU under separate mount Xforms on the same rigid body compose cleanly with exact lever arm.
    stage_sep = Usd.Stage.CreateInMemory()
    body_sep = UsdGeom.Xform.Define(stage_sep, "/vehicle/body")
    UsdPhysics.RigidBodyAPI.Apply(body_sep.GetPrim())
    m_lidar = UsdGeom.Xform.Define(stage_sep, "/vehicle/body/LidarMount")
    m_lidar.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.1))
    UsdGeom.Xform.Define(stage_sep, "/vehicle/body/LidarMount/Lidar").AddRotateXOp().Set(180.0)
    m_imu = UsdGeom.Xform.Define(stage_sep, "/vehicle/body/ImuMount")
    m_imu.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.02, -0.1))
    m_imu.AddRotateZOp().Set(90.0)
    UsdGeom.Xform.Define(stage_sep, "/vehicle/body/ImuMount/Imu")

    ctx_sep = BuildContext(
        stage=stage_sep,
        inputs={"lidar": ("/vehicle/body/LidarMount/Lidar",), "imu": ("/vehicle/body/ImuMount/Imu",)},
    )
    OusterUdpFake.from_usd(ctx_sep, {"tcp_port": 0})
    peer_sep = OusterUdpPeer.from_usd(ctx_sep, {"tcp_port": 0})
    xform_sep = np.array(
        peer_sep.config_state.metadata()["imu_intrinsics"]["imu_to_sensor_transform"], dtype=np.float64
    ).reshape(4, 4)
    assert np.allclose(xform_sep[:3, :3], np.eye(3), atol=1e-6)
    assert xform_sep[:3, 3] == pytest.approx([50.0, -20.0, 0.0], abs=1e-3)

    # 3. Sensors under distinct rigid bodies still fail loudly in both peer and fake.
    stage_two = Usd.Stage.CreateInMemory()
    b1 = UsdGeom.Xform.Define(stage_two, "/vehicle/body_a")
    UsdPhysics.RigidBodyAPI.Apply(b1.GetPrim())
    b2 = UsdGeom.Xform.Define(stage_two, "/vehicle/body_b")
    UsdPhysics.RigidBodyAPI.Apply(b2.GetPrim())
    UsdGeom.Xform.Define(stage_two, "/vehicle/body_a/Mount/Lidar")
    UsdGeom.Xform.Define(stage_two, "/vehicle/body_b/Mount/Imu")
    ctx_two = BuildContext(
        stage=stage_two,
        model=SimpleNamespace(body_label=["/vehicle/body_a", "/vehicle/body_b"], world_count=1),
        inputs={"lidar": ("/vehicle/body_a/Mount/Lidar",), "imu": ("/vehicle/body_b/Mount/Imu",)},
    )
    with pytest.raises(ValueError, match="same parent rigid body"):
        OusterUdpPeer.from_usd(ctx_two, {})
    with pytest.raises(ValueError, match="same parent rigid body"):
        OusterUdpFake.from_usd(ctx_two, {})


def test_instance_free_for_honors_bind_host(tmp_path, monkeypatch):
    """``OusterUdpPeer.instance_free_for()`` probes the configured ``bind_host`` instead of hardcoding ``127.0.0.1``."""
    from nexus_uav._src.peers import instance as instance_mod

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_consecutive_tcp_ports()
    alt_host = "127.0.0.2"
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        try:
            blocker.bind((alt_host, http_port))
            blocker.listen(1)
        except OSError as exc:
            pytest.skip(f"loopback alias {alt_host} unavailable on this host: {exc}")

        alt_probe = OusterUdpPeer.instance_free_for({"bind_host": alt_host, "http_port": http_port, "tcp_port": 0})
        default_probe = OusterUdpPeer.instance_free_for({"http_port": http_port, "tcp_port": 0})
        assert default_probe(0) is True
        assert alt_probe(0) is False
        assert alt_probe(1) is True

        probe_cls = type("_Probe", (), {"instance_free": staticmethod(alt_probe)})
        claim = instance_mod.claim_instance([probe_cls])
        try:
            assert claim.instance == 1
        finally:
            claim.stop()
    finally:
        blocker.close()

    with pytest.raises(ValueError, match="udp_dest"):
        OusterUdpPeer.instance_free_for({"bind_host": "bad host"})


def test_bind_run_preserves_usd_imu_mount_with_python_lidar_and_requires_missing_calibration(tmp_path):
    """Pairing a USD IMU with a Python lidar preserves USD IMU rotation and requires explicit relative transform."""
    pxr = pytest.importorskip("pxr")
    Gf, Usd, UsdGeom = pxr.Gf, pxr.Usd, pxr.UsdGeom

    from nexus_uav._src.core.context import BuildContext

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/vehicle/body")
    i_prim = UsdGeom.Xform.Define(stage, "/vehicle/body/Imu")
    i_prim.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.02, -0.1))
    i_prim.AddRotateZOp().Set(90.0)

    explicit_xform = [float(v) for v in np.diag([1.0, -1.0, -1.0, 1.0]).reshape(-1)]
    ctx_py_lidar = BuildContext(
        stage=stage,
        run_instance=0,
        run_dir=tmp_path / "run_py_lidar",
        inputs={"lidar": ("/Python/sensor/py_lidar",), "imu": ("/vehicle/body/Imu",)},
    )

    # 1) USD 90-deg-mounted IMU + Python lidar + explicit imu_to_sensor_transform preserves the 90-deg rotation.
    imu_rx, imu_port = _free_udp_socket()
    lidar_rx, lidar_port = _free_udp_socket()
    try:
        peer = OusterUdpPeer(
            lidar_port=lidar_port,
            imu_port=imu_port,
            http_port=_free_tcp_port(),
            tcp_port=0,
            imu_to_sensor_transform=explicit_xform,
        )
        peer.bind_run(ctx_py_lidar)
        with peer:
            assert peer.config_state.metadata()["imu_intrinsics"]["imu_to_sensor_transform"] == explicit_xform
            peer.take(
                "imu",
                "imu",
                SimpleNamespace(time=0.5, accel=(0.0, -STANDARD_GRAVITY, -STANDARD_GRAVITY), gyro=(0.0, 0.0, 0.0)),
            )
            _s, _a, _g, la_x, la_y, la_z, _vx, _vy, _vz = struct.unpack("<QQQffffff", imu_rx.recv(1024))
            assert (la_x, la_y, la_z) == pytest.approx((1.0, 0.0, 1.0), abs=1e-4)
    finally:
        imu_rx.close()
        lidar_rx.close()

    # 2) Same pairing without explicit imu_to_sensor_transform fails loudly instead of fabricating identity.
    with pytest.raises(ValueError, match="imu_to_sensor_transform"):
        OusterUdpPeer(tcp_port=0).bind_run(ctx_py_lidar)
    with pytest.raises(ValueError, match="imu_to_sensor_transform"):
        OusterUdpPeer.from_usd(ctx_py_lidar, {"tcp_port": 0})

    # 3) Python IMU without explicit imu_mount_rotation fails loudly instead of silently defaulting to identity.
    ctx_py_imu = BuildContext(
        stage=stage,
        run_instance=0,
        run_dir=tmp_path / "run_py_imu",
        inputs={"lidar": ("/Python/sensor/py_lidar",), "imu": ("/Python/sensor/py_imu",)},
    )
    with pytest.raises(ValueError, match="imu_mount_rotation"):
        OusterUdpPeer(tcp_port=0, imu_to_sensor_transform=explicit_xform).bind_run(ctx_py_imu)
    with pytest.raises(ValueError, match="imu_mount_rotation"):
        OusterUdpPeer.from_usd(ctx_py_imu, {"tcp_port": 0})


def test_receipt_config_records_distinct_explicit_calibration_as_plain_json(tmp_path):
    """Explicit ``initial_intrinsics``, ``imu_mount_rotation``, and ``imu_to_sensor_transform`` enter ``receipt_config``."""
    pxr = pytest.importorskip("pxr")
    Usd, UsdGeom = pxr.Usd, pxr.UsdGeom

    from nexus_uav._src.core.context import BuildContext

    p_base = OusterUdpPeer(tcp_port=0)
    assert "initial_intrinsics" not in p_base.receipt_config()
    assert "imu_mount_rotation" not in p_base.receipt_config()
    assert "imu_to_sensor_transform" not in p_base.receipt_config()

    p_intr_a = OusterUdpPeer(
        tcp_port=0,
        initial_intrinsics={
            "pixels_per_column": 32,
            "beam_altitude_angles": np.linspace(-15.0, 15.0, 32, dtype=np.float32),
        },
    )
    p_intr_b = OusterUdpPeer(
        tcp_port=0,
        initial_intrinsics={
            "pixels_per_column": 32,
            "beam_altitude_angles": np.linspace(-20.0, 20.0, 32, dtype=np.float32),
        },
    )
    assert p_intr_a.receipt_config() != p_intr_b.receipt_config()
    assert json.loads(json.dumps(p_intr_a.receipt_config())) == p_intr_a.receipt_config()

    rot_a = np.eye(3, dtype=np.float64)
    rot_b = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    p_rot_a = OusterUdpPeer(tcp_port=0, imu_mount_rotation=rot_a)
    p_rot_b = OusterUdpPeer(tcp_port=0, imu_mount_rotation=rot_b)
    assert p_rot_a.receipt_config() != p_rot_b.receipt_config()
    assert json.loads(json.dumps(p_rot_b.receipt_config()))["imu_mount_rotation"] == rot_b.tolist()

    xf_a = [float(v) for v in np.eye(4).reshape(-1)]
    xf_b = [float(v) for v in np.diag([1.0, -1.0, -1.0, 1.0]).reshape(-1)]
    p_xf_a = OusterUdpPeer(tcp_port=0, imu_to_sensor_transform=xf_a)
    p_xf_b = OusterUdpPeer(tcp_port=0, imu_to_sensor_transform=xf_b)
    assert p_xf_a.receipt_config() != p_xf_b.receipt_config()
    assert json.loads(json.dumps(p_xf_b.receipt_config()))["imu_to_sensor_transform"] == xf_b

    # USD-constructed peers keep stage-derived calibration out of explicit override keys.
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/vehicle/body")
    UsdGeom.Xform.Define(stage, "/vehicle/body/Lidar")
    UsdGeom.Xform.Define(stage, "/vehicle/body/Imu")
    peer_usd = OusterUdpPeer.from_usd(
        BuildContext(
            stage=stage,
            seed=77,
            run_dir=tmp_path / "run_usd",
            inputs={"lidar": ("/vehicle/body/Lidar",), "imu": ("/vehicle/body/Imu",)},
        ),
        {"tcp_port": 0},
    )
    usd_cfg = peer_usd.receipt_config()
    for key in ("initial_intrinsics", "imu_mount_rotation", "imu_to_sensor_transform", "seed"):
        assert key not in usd_cfg


def test_explicit_seed_preserved_across_bind_run_and_recorded_in_receipt(tmp_path):
    """Explicit ``seed`` (including ``0``) survives ``bind_run`` and enters ``receipt_config``; omitted uses ``ctx.seed``."""
    pxr = pytest.importorskip("pxr")
    Usd, UsdGeom = pxr.Usd, pxr.UsdGeom

    from nexus_uav._src.core.context import BuildContext

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/vehicle/body")
    UsdGeom.Xform.Define(stage, "/vehicle/body/Lidar")

    ctx = BuildContext(
        stage=stage,
        seed=999,
        run_instance=0,
        run_dir=tmp_path / "run_seed",
        inputs={"lidar": ("/vehicle/body/Lidar",)},
    )

    def _drop_sequence(peer: OusterUdpPeer) -> list[bool]:
        peer._lidar_sender.set_drop_rate(0.5)
        return [peer._lidar_sender._rng.random() >= 0.5 for _ in range(32)]

    # 1) Explicit seed=1 and seed=2 survive bind_run(ctx.seed=999) with distinct drop sequences and receipts.
    p1 = OusterUdpPeer(tcp_port=0, seed=1)
    p2 = OusterUdpPeer(tcp_port=0, seed=2)
    p1.bind_run(ctx)
    p2.bind_run(ctx)
    assert p1.receipt_config()["seed"] == 1
    assert p2.receipt_config()["seed"] == 2
    assert _drop_sequence(p1) != _drop_sequence(p2)

    # 2) Explicit seed=0 stays 0 across repeated bind_run calls with non-zero ctx.seed and records "seed": 0.
    p0 = OusterUdpPeer(tcp_port=0, seed=0)
    p0.bind_run(ctx)
    p0.bind_run(ctx)
    assert p0.receipt_config()["seed"] == 0
    assert _drop_sequence(p0) == _drop_sequence(OusterUdpPeer(tcp_port=0, seed=0))

    # 3) Omitted seed adopts ctx.seed during bind_run and omits "seed" from receipt_config().
    p_auto = OusterUdpPeer(tcp_port=0)
    assert "seed" not in p_auto.receipt_config()
    p_auto.bind_run(ctx)
    assert "seed" not in p_auto.receipt_config()
    assert _drop_sequence(p_auto) == _drop_sequence(OusterUdpPeer(tcp_port=0, seed=999))

    with pytest.raises(ValueError, match="seed must be an integer"):
        OusterUdpPeer(seed=True)  # type: ignore[arg-type]
